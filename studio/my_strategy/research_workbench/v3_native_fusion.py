"""Sequential V3 mixtures with predeclared policies and first-fold-only search."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from my_strategy.validation.leakage import validate_feature_label_timing

from . import v3_native_experts as experts

LABELS = {
    "V3-01": "连续近邻",
    "V3-02": "多模态",
    "V3-03": "历史案例 RAG",
    "V3-04": "三专家等权",
    "V3-05": "能力动态加权",
    "V3-06": "市场状态加权",
    "V3-07": "在线反馈",
    "V3-08": "PyTorch 门控",
    "V3-09": "动态专家与固定因子预算",
    "V3-10": "动态专家与动态因子",
    "V3-11": "动态融合与风险平价",
    "V3-12": "动态融合与最小方差",
    "V3-13": "多目标组合优化",
    "V3-14": "进化搜索组合",
}
EXPERTS = ["knn", "multi", "rag"]
SOURCES = EXPERTS + experts.FACTORS
NAMES = [name.removeprefix("f_") for name in SOURCES]
WEIGHTS = ["w_" + key for key in NAMES]
CONFIDENCE = [k + "_confidence" for k in EXPERTS]
MIN_HISTORY = 15
REFIT = 21
TRIALS = 48
GENERATIONS = 4


def _normalize(weights):
    total = weights.sum(axis=-1, keepdims=True)
    return np.divide(weights, total, out=np.zeros_like(weights, dtype=float), where=total > 0)


def _feedback(x, y):
    """Per-day paired rank correlations. No replacement for missing or constant factors."""
    valid = np.isfinite(x) & np.isfinite(y[:, None])
    count = valid.sum(axis=0)

    def ranks(values):
        r = pd.DataFrame(np.where(valid, values, np.nan)).rank().to_numpy()
        return np.nan_to_num(r - (count + 1) / 2)

    a, b = ranks(x), ranks(y[:, None])
    denom = np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
    return np.divide(
        (a * b).sum(axis=0), denom, out=np.full(x.shape[1], np.nan), where=(count >= 20) & (denom > 0)
    )


def _search(ic, seed):
    """Optimize mean daily IC, downside dispersion and diversification, never portfolio returns."""
    rng = np.random.default_rng(seed)
    x = np.nan_to_num(ic)
    candidates = rng.dirichlet(np.ones(len(SOURCES)), TRIALS)
    candidates[0] = 1 / len(SOURCES)
    paths = []
    for step in range(GENERATIONS):
        daily = x @ candidates.T
        objectives = np.column_stack(
            (
                daily.mean(axis=0),
                -np.sqrt(np.mean(np.minimum(daily, 0) ** 2, axis=0)),
                -(candidates**2).sum(axis=1),
            )
        )
        dominates = (objectives[:, None, :] >= objectives[None, :, :]).all(axis=-1) & (
            objectives[:, None, :] > objectives[None, :, :]
        ).any(axis=-1)
        frontier = ~dominates.any(axis=0)
        objective = objectives @ np.array([1, 0.35, 0.025])
        rank = np.argsort(-objective, kind="stable")
        elite = candidates[rank[:8]]
        best = int(rank[np.argmax(frontier[rank])])
        if step == 0:
            pareto = candidates[best].copy()
        paths.append(
            {
                "generation": step,
                "pareto": int(frontier.sum()),
                "best": float(objective[best]),
                "weights": candidates[best].tolist(),
                "objectives": objectives[best].tolist(),
            }
        )
        parents = rng.integers(len(elite), size=(TRIALS - len(elite), 2))
        children = (elite[parents[:, 0]] + elite[parents[:, 1]]) / 2
        mutation = rng.normal(0, 0.03, size=children.shape)
        candidates = np.vstack((elite, _normalize(np.maximum(children + mutation, 0.001))))
    return pareto, np.asarray(paths[-1]["weights"]), paths


def _fit(context, ic, seed):
    """Distill the historical market-dependent distribution of the three expert ICs."""
    torch.manual_seed(seed)
    gate = nn.Sequential(nn.Linear(context.shape[1], 12), nn.Tanh(), nn.Linear(12, 3))
    x = torch.tensor(context, dtype=torch.float32)
    y = torch.softmax(torch.tensor(np.nan_to_num(ic[:, :3]), dtype=torch.float32) * 5, dim=1)
    opt = torch.optim.AdamW(gate.parameters(), lr=0.025)
    for _ in range(45):
        loss = -(gate(x).log_softmax(dim=1) * y).sum(dim=1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    p, e, path = _search(ic, seed)
    return (
        gate.eval(),
        p,
        e,
        {
            "network": {k: v.tolist() for k, v in gate.state_dict().items()},
            "pareto": p.tolist(),
            "evolution": path,
            "features": experts.CONTEXT,
            "sources": SOURCES,
        },
    )


def _skill(ic, weights):
    n = weights @ np.isfinite(ic)
    return (weights @ np.nan_to_num(ic)) / (n + 10.0)


def _blend(x, confidence, ability, local, recent, gate, pareto, evolved):
    data = np.nan_to_num(x)
    q = np.nan_to_num(confidence) * np.isfinite(x[:, :3])
    valid = np.isfinite(x[:, 3:]).astype(float)
    available = q > 0

    def blend(scores, raw):
        w = _normalize(raw)
        return np.where(w.any(axis=1), (scores * w).sum(axis=1), np.nan)

    def expert(raw):
        return blend(data[:, :3], raw)

    result = np.full((len(x), len(LABELS)), np.nan)
    result[:, :3] = x[:, :3]
    result[:, 3] = expert(available)
    result[:, 4] = expert(q * np.exp(6 * ability[:3]))
    result[:, 5] = expert(q * np.exp(6 * local[:3]))
    result[:, 6] = expert(q * np.exp(6 * recent[:3]))
    if gate is not None:
        result[:, 7] = expert(q * gate)
        quality = np.column_stack((q, valid))
        result[:, 12] = blend(data, quality * pareto)
        result[:, 13] = blend(data, quality * evolved)
    strength = 0.35 * ability + 0.35 * local + 0.30 * recent
    expert_mix = _normalize(q * np.exp(6 * strength[:3]) * (1 if gate is None else gate))
    factor_mix = _normalize(valid * np.exp(6 * strength[3:]))
    has = expert_mix.any(axis=1)
    enabled = has & factor_mix.any(axis=1)
    difference = factor_mix @ strength[3:] - expert_mix @ strength[:3]
    budget = np.where(enabled, np.clip(0.20 + 1.2 * difference, 0.05, 0.35), 0)[:, None]
    fixed = 0.20 * enabled[:, None]
    result[:, 8] = blend(data, np.hstack((expert_mix * (1 - fixed), _normalize(valid) * fixed)))
    weights = np.hstack((expert_mix * (1 - budget), factor_mix * budget))
    result[:, 9:12] = np.where(has, (data * weights).sum(axis=1), np.nan)[:, None]
    return result, weights


def fuse(panel, labels, *, seed):
    """Fit exclusively on already matured first-fold outputs, and advance feedback by event date."""
    if (
        not panel[experts.KEYS + ["fold"]].equals(labels[experts.KEYS + ["fold"]])
        or not panel.date.is_monotonic_increasing
        or panel.duplicated(experts.KEYS).any()
        or not panel.train_end.lt(panel.date).all()
        or not panel.loc[panel.rag.notna(), "rag_latest_label_end"]
        .lt(panel.date)
        .loc[panel.rag.notna()]
        .all()
    ):
        raise ValueError("预测或检索时点不合法。")
    daily = panel[["date", "fold", *experts.CONTEXT]].drop_duplicates()
    if daily.date.duplicated().any() or tuple(daily.fold.drop_duplicates()) != ("oos_1", "oos_2", "live"):
        raise ValueError("日截面或开发折不完整。")
    dates = pd.DatetimeIndex(daily.date)
    folds = daily.fold.to_numpy()
    context = daily[experts.CONTEXT].to_numpy(dtype=float)
    inputs = panel[SOURCES].to_numpy(dtype=float)
    quality = panel[CONFIDENCE].to_numpy(dtype=float)
    if any(np.isinf(arr).any() or (arr < 0).any() or (arr > 1).any() for arr in (context, inputs, quality)):
        raise ValueError("原生评分和证据值必须在0至1之间。")
    target = labels.y5.to_numpy(dtype=float)
    timing = labels.loc[labels.y5.notna(), ["date", "end5"]].drop_duplicates()
    if (
        timing.date.duplicated().any()
        or not validate_feature_label_timing(timing, label_end_col="end5")["ok"]
    ):
        raise ValueError("同日标签成熟时间无效。")
    ends = dates.to_series().map(timing.set_index("date").end5).to_numpy(dtype="datetime64[ns]")
    ic = np.full((len(dates), len(SOURCES)), np.nan)
    out = np.full((len(panel), len(LABELS) + len(SOURCES)), np.nan)
    models, trace = [], []
    gate = pareto = evolved = None
    before = 0
    groups = list(panel.groupby("date", sort=False).indices.values())
    for i, rows in enumerate(groups):
        now = dates[i]
        # A label arriving on this date is not usable until the next signal.
        known = np.flatnonzero(ends < now.to_datetime64())
        for j in known[before:]:
            idx = groups[j]
            ic[j] = _feedback(inputs[idx], target[idx])
        before = len(known)
        train = known[folds[known] == "oos_1"]
        if len(train) >= MIN_HISTORY and (
            (folds[i] == "oos_1" and (len(train) - MIN_HISTORY) % REFIT == 0)
            or (i > 0 and folds[i - 1] == "oos_1" and folds[i] == "oos_2")
        ):
            gate, pareto, evolved, meta = _fit(context[train], ic[train], seed)
            models.append(
                {
                    **meta,
                    "observations": len(train),
                    "date": str(now.date()),
                    "max_label_end": str(ends[train].max())[:10],
                    "fold": "oos_1",
                }
            )
        prediction = None
        if gate is not None:
            with torch.no_grad():
                prediction = gate(torch.tensor(context[i], dtype=torch.float32)).softmax(dim=0).numpy()
        history = known[-120:]
        strength = _skill(ic[history], np.ones(len(history)))
        local = _skill(ic[history], np.exp(-5 * np.square(context[history] - context[i]).sum(axis=1)))
        recent = _skill(ic[history], np.exp(-np.arange(len(history))[::-1] / 20))
        result, weights = _blend(
            inputs[rows], quality[rows], strength, local, recent, prediction, pareto, evolved
        )
        out[rows] = np.hstack((result, weights))
        trace.append(
            {
                "date": now,
                "fold": folds[i],
                "feedback_days": len(history),
                "feedback_through": pd.Timestamp(ends[history].max()) if len(history) else pd.NaT,
                "fit_through": pd.Timestamp(models[-1]["max_label_end"]) if models else pd.NaT,
                **dict(zip(WEIGHTS, weights.mean(axis=0), strict=True)),
                **{
                    "skill_" + k: float(50 + 50 * np.tanh(5 * v))
                    for k, v in zip(NAMES, strength, strict=True)
                },
            }
        )
    if not models or np.isinf(out).any() or np.nanmax(out) > 1 + 1e-8 or np.nanmin(out) < -1e-8:
        raise ValueError("原生融合未得到有效模型或评分。")
    scores = panel.join(pd.DataFrame(out.clip(0, 1), columns=[*LABELS, *WEIGHTS], index=panel.index))
    return (
        scores,
        pd.DataFrame(trace),
        {
            "models": models,
            "min_history": MIN_HISTORY,
            "refit": REFIT,
            "population": TRIALS,
            "generations": GENERATIONS,
            "objectives": ["mean_rank_ic", "negative_downside_ic", "negative_weight_concentration"],
            "criterion": [1, 0.35, 0.025],
            "target": "T+1 至 T+6 开盘相对沪深300收益",
            "seed": seed,
        },
    )
