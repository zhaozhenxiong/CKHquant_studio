"""Point-in-time research blends. No access to the model registry or future holdout."""

from __future__ import annotations

import itertools
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata

from my_strategy.validation.leakage import (
    validate_feature_columns_no_lookahead,
    validate_feature_label_timing,
)

from . import moe_gate
from .expert_promotion_policy import TIE_LIMIT, TIE_SESSIONS
from .runner import write_json

EXPERTS = ("knn", "multi", "rag")
FACTORS = ("trend", "momentum", "breakout", "reversal", "volume", "industry", "defense", "liquidity")
NAMES = (*EXPERTS, *FACTORS)
SOURCES = ("knn_v2", "multi_v2", "rag_rank", *("f_" + k for k in FACTORS))
EVIDENCE = (
    "knn_confidence",
    "multi_confidence",
    "rag_neighbors",
    "rag_mean_similarity",
    "rag_q10",
    "rag_q90",
    "win_5",
)
CANDIDATES = ("A4", "A5", "A8", "A9", "A10", "A11", "A12", "A13", "A14", "A15", "A16", "A17", "A18", "Ridge")
FOLDS = ("oos_1", "oos_2", "live")
HORIZONS = (5, 14)
WINDOWS = (5, 20, 60, 120)
TOP, SHRINK, MAX_SHIFT = 20, 12, 0.10
FIXED_BUDGET, MAX_BUDGET = 0.20, 0.30
GROUPS = (("trend", "momentum"), ("reversal",), ("industry",), ("defense",))


def _validate(frame):
    features = [*SOURCES, *EVIDENCE, *moe_gate.FEATURES]
    labels = [k + str(h) for h in HORIZONS for k in ("y", "end")]
    required = {"date", "stock", "state", "fold", "base", *features, *labels}
    if (
        frame.empty
        or not frame.columns.is_unique
        or not required.issubset(frame)
        or not frame.index.equals(pd.RangeIndex(len(frame)))
        or not pd.api.types.is_datetime64_any_dtype(frame.date)
        or frame[["date", "stock", "fold", "state"]].isna().any(axis=None)
        or not frame.date.is_monotonic_increasing
        or not frame.date.eq(frame.date.dt.normalize()).all()
        or frame.duplicated(["date", "stock"]).any()
        or not validate_feature_columns_no_lookahead(features, label_columns=labels)["ok"]
    ):
        raise ValueError("自适应融合需要按日期有序且唯一的股票日及可用特征。")
    daily = frame[["date", "fold", "state", *moe_gate.FEATURES]].drop_duplicates()
    if (
        daily.date.duplicated().any()
        or not daily.fold.isin(FOLDS).all()
        or not daily.fold.map(FOLDS.index).is_monotonic_increasing
    ):
        raise ValueError("市场状态冲突、开发折顺序错误或混入封存样本。")
    market = daily[list(moe_gate.FEATURES)].to_numpy(dtype=float)
    if (
        not np.isfinite(market).all()
        or (market < 0).any()
        or (market > 1).any()
        or not np.allclose(market[:, :-1].sum(axis=1), 1.0, atol=1e-6)
        or not frame.base.between(0, 1).fillna(False).all()
    ):
        raise ValueError("市场概率、风险或回退分数无效。")
    dates = pd.DatetimeIndex(daily.date)
    starts = [*daily.index, len(frame)]
    slices = [slice(i, j) for i, j in itertools.pairwise(starts)]
    # A whole signal date becomes observable together. Never silently advance an early label.
    arrivals = np.full((len(dates), len(HORIZONS)), len(dates), dtype=int)
    for col, h in enumerate(HORIZONS):
        end, y = f"end{h}", f"y{h}"
        complete = frame.loc[frame[y].notna(), ["date", end]].drop_duplicates()
        if complete.empty:
            continue
        if (
            complete.date.duplicated().any()
            or np.isinf(frame[y].to_numpy(dtype=float)).any()
            or not validate_feature_label_timing(complete, label_end_col=end, label_horizon_days=h)["ok"]
        ):
            raise ValueError(f"{h} 日标签或到期日无效。")
        arrivals[dates.get_indexer(complete.date), col] = dates.searchsorted(
            pd.DatetimeIndex(complete[end]), side="right"
        )
    return dates, daily.fold.to_numpy(), market, slices, arrivals


def _quality(frame, values):
    """Missing or unreliable evidence cannot be revived by any candidate weight."""
    c, m, count, sim, lo, hi, win = frame[list(EVIDENCE)].to_numpy(dtype=float).T
    if (
        np.isinf(values).any()
        or (values < 0).any()
        or (values > 1).any()
        or np.isinf([c, m, count, sim, lo, hi, win]).any()
        or (count < 0).any()
        or (np.abs(sim) > 1.000001).any()
        or (hi < lo).any()
        or any(((x < 0) | (x > 1)).any() for x in (c, m, win))
    ):
        raise ValueError("专家分位、置信度或 RAG 案例信息无效。")
    q = np.isfinite(values).astype(float)
    q[:, :2] *= np.nan_to_num(np.column_stack((c, m)))
    case = np.minimum(count / 30, 1) * np.clip(sim, 0, 1) * (0.5 + np.abs(win - 0.5)) / (1 + 5 * (hi - lo))
    q[:, 2] *= np.nan_to_num(case)
    return q


def _health(scores, q, bad, good, blocked):
    """Block a single bad cross-section now, latch after five, recover after five healthy dates."""
    valid = q > 0
    counts = valid.sum(axis=0)
    ties = np.zeros(len(NAMES))
    for i in np.flatnonzero(counts):
        ties[i] = np.unique(scores[valid[:, i], i], return_counts=True)[1].max() / counts[i]
    tied = ties >= TIE_LIMIT
    healthy = (counts >= 2) & ~tied
    bad[:] = (bad + 1) * tied
    good[:] = (good + 1) * healthy
    blocked[:] = (blocked | (bad >= TIE_SESSIONS)) & (good < TIE_SESSIONS)
    q[:, ~healthy | blocked] = 0
    coverage = counts / len(q)
    status = np.select(
        [counts < 2, blocked & tied, blocked, tied, coverage < 0.8],
        ["缺少证据", "同分停用", "恢复观察", "同分暂停", "覆盖不足"],
        default="正常",
    )
    q *= 1 - ties
    return dict(zip(NAMES, status.tolist())), ties, coverage


def _evidence(scores, target):
    """Rank IC and tied-boundary top spread. Pick the top group before checking exit availability."""
    ic, reward = np.full((2, len(NAMES)), np.nan)
    for j, x in enumerate(scores.T):
        idx = np.flatnonzero(np.isfinite(x))
        pos = idx[np.isfinite(target[idx])]
        if len(pos) < 5:
            continue
        pair = rankdata(np.column_stack((x[pos], target[pos])), axis=0)
        pair -= pair.mean(axis=0)
        denom = np.sqrt((pair * pair).sum(axis=0).prod())
        if not denom:
            continue
        ic[j] = (pair[:, 0] * pair[:, 1]).sum() / denom
        n = min(TOP, max(1, len(idx) // 5))
        boundary = np.partition(x[idx], -n)[-n]
        above, tied = target[x > boundary], target[x == boundary]
        spread = (above.sum() + (n - len(above)) * tied.mean()) / n - target[pos].mean()
        # Missing top exits remain unscored. They are never replaced by the next name.
        if np.isfinite(spread):
            reward[j] = 0.6 * np.tanh(ic[j] / 0.08) + 0.4 * np.tanh(spread / 0.03)
    return ic, reward


def _mean(matrix, weights=None, shrink=0.0):
    wt = np.ones(len(matrix)) if weights is None else weights
    denominator = np.isfinite(matrix).T @ wt + shrink
    return np.divide(
        np.nan_to_num(matrix).T @ wt, denominator, out=np.full(matrix.shape[1], np.nan), where=denominator > 0
    )


def _report(values):
    return {name: round(float(v), 7) if np.isfinite(v) else None for name, v in zip(NAMES, values)}


def _feedback(i, arrivals, market, ic, rewards):
    """Use both completed horizons, shrink rare soft regimes toward the recent pool."""
    overall, matching, latest_ic, details = [], [], [], {}
    for h, horizon in enumerate(HORIZONS):
        known = np.flatnonzero(arrivals[:, h] <= i)[-max(WINDOWS) :]
        history = rewards[known, h]
        estimates = [_mean(history[-w:], shrink=SHRINK) for w in WINDOWS]
        pooled = np.mean(estimates, axis=0)
        similarity = np.minimum(market[known, :-1], market[i, :-1]).sum(axis=1)
        similarity *= 1 - np.abs(market[known, -1] - market[i, -1])
        same = _mean(history - pooled, similarity**2, SHRINK)
        overall.append(pooled)
        matching.append(same)
        latest_ic.append(_mean(ic[known[-60:], h]))
        details[str(horizon)] = {
            "days": len(known),
            "ic": {str(w): _report(_mean(ic[known[-w:], h])) for w in WINDOWS},
        }
    skill = np.mean(overall, axis=0)
    state = np.mean(matching, axis=0)
    return skill, state, _mean(np.asarray(latest_ic)), details


def _smooth(previous, raw):
    """Limit daily reallocation of the common prior. Individual evidence masks override smoothing."""
    target = raw / raw.sum()
    if previous is None:
        return target
    distance = np.abs(target - previous).sum() / 2
    return previous + min(1.0, MAX_SHIFT / max(distance, 1e-12)) * (target - previous)


def _normalize(raw):
    denom = raw.sum(axis=1, keepdims=True)
    return np.divide(raw, denom, out=np.zeros_like(raw, dtype=float), where=denom > 0)


def _combine(scores, weights, fallback):
    return np.where(weights.any(axis=1), (scores * weights).sum(axis=1), fallback)


def _blend(scores, q, base, market, model, skill, state, prior):
    x, f = scores[:, :3], scores[:, 3:]
    expert, factors = q[:, :3], q[:, 3:]
    available = expert > 0
    fixed = np.asarray(model.get("fixed", [1 / 3] * 3))
    a9 = fixed * np.exp(2 * state[:3])
    signal = np.tanh(2 * (skill + state))
    prior["expert"] = _smooth(prior.get("expert"), fixed * np.exp(2 * signal[:3]))
    prior["factor"] = _smooth(prior.get("factor"), np.exp(2 * signal[3:]))
    active = _normalize(expert * prior["expert"])
    has = active.any(axis=1)
    a10 = _combine(x, active, base)
    result = {
        "A4": _combine(x, _normalize(available), base),
        "A5": _combine(x, _normalize(available * fixed), base),
        "A8": _combine(x, _normalize(expert * fixed), base),
        "A9": _combine(x, _normalize(expert * a9), base),
        "A10": a10,
        "A11": a10,
        "A12": _combine(f, _normalize(factors > 0), base),
        "Ridge": a10,
    }
    if model.get("moe", {}).get("status") == "ready":
        result["A11"] = _combine(x, _normalize(expert * moe_gate.predict(model, market)), base)
    if "ridge" in model:
        raw = (np.where(available, x - 0.5, 0) * model["ridge"]).sum(axis=1)
        result["Ridge"] = np.where(has, expit(4 * raw), base)
    for k, names in enumerate((*GROUPS, FACTORS), start=13):
        cols = [FACTORS.index(name) for name in names]
        portion = _normalize(factors[:, cols] > 0)
        piece = _combine(f[:, cols], portion, a10)
        result[f"A{k}"] = np.where(has, a10 + FIXED_BUDGET * (piece - a10), base)
    dynamic = _normalize(factors * prior["factor"])
    edge = signal[3:] @ prior["factor"] - signal[:3] @ prior["expert"]
    wanted = np.clip(FIXED_BUDGET + 0.20 * edge, 0.0, MAX_BUDGET)
    previous = prior.get("budget", FIXED_BUDGET)
    prior["budget"] = previous + np.clip(wanted - previous, -MAX_SHIFT, MAX_SHIFT)
    budget = (has & dynamic.any(axis=1))[:, None] * prior["budget"]
    weights = np.column_stack((active * (1 - budget), dynamic * budget, ~has))
    result["A18"] = (scores * weights[:, :-1]).sum(axis=1) + base * weights[:, -1]
    return result, weights


def run(frame: pd.DataFrame, *, model_dir: Path, seed: int = 42) -> tuple[pd.DataFrame, list[dict]]:
    """Return close-time candidate scores and daily diagnostics for a caller-owned RunContext.

    Dates must be sorted and stock-day keys unique. Invalid labels, inputs or folds raise
    ValueError. Only the first development fold can fit the neural and fixed models.
    Feedback, including on live dates, requires an explicitly supplied earlier exit.
    """
    dates, folds, market, slices, arrivals = _validate(frame)
    raw = frame[list(SOURCES)].to_numpy(dtype=float, copy=True)
    q = _quality(frame, raw)
    scores = np.nan_to_num(raw, copy=False)
    base = frame.base.to_numpy(dtype=float)
    outcomes = frame[["y5", "y14"]].to_numpy(dtype=float)
    labels = np.full(len(frame), np.nan)
    ic, rewards = np.full((2, len(dates), len(HORIZONS), len(NAMES)), np.nan)
    bad, good = np.zeros((2, len(NAMES)), dtype=int)
    blocked = np.zeros(len(NAMES), dtype=bool)
    columns = [*CANDIDATES, *("w_" + k for k in NAMES), "w_base"]
    out = np.empty((len(frame), len(columns)))
    trace, models, prior = [], [], {}
    model = {"status": "warmup"}
    for i, (date, block) in enumerate(zip(dates, slices, strict=True)):
        stamp = date.date().isoformat()
        health, ties, coverage = _health(scores[block], q[block], bad, good, blocked)
        # Release evidence only once the exit is strictly earlier than this signal close.
        for day, h in zip(*np.where(arrivals == i)):
            rows = slices[day]
            aligned = np.where(q[rows] > 0, scores[rows], np.nan)
            y = outcomes[rows, h]
            ic[day, h], rewards[day, h] = _evidence(aligned, y)
            if h == 0 and folds[day] == "oos_1":
                labels[rows] = rankdata(y, nan_policy="omit") / np.isfinite(y).sum()
        fit_now = (
            folds[i] == "oos_1"
            and i % moe_gate.STEP == 0
            or folds[i] != "oos_1"
            and (i == 0 or folds[i - 1] == "oos_1")
        )
        if fit_now:
            known = np.flatnonzero((arrivals[:, 0] <= i) & (folds == "oos_1"))
            fit = moe_gate.fit(
                market[known], scores[:, :3], q[:, :3], labels, [slices[j] for j in known], seed=seed
            )
            last = frame.end5.iloc[[slices[j].start for j in known]].max() if len(known) else pd.NaT
            model = fit | {
                "start": stamp,
                "train_end": dates[known[-1]].date().isoformat() if len(known) else None,
                "last_label": pd.Timestamp(last).date().isoformat() if pd.notna(last) else None,
            }
            models.append(model)
        skill, state, recent_ic, diagnostics = _feedback(i, arrivals, market, ic, rewards)
        result, weights = _blend(scores[block], q[block], base[block], market[i], model, skill, state, prior)
        out[block, : len(CANDIDATES)] = np.column_stack([result[k] for k in CANDIDATES])
        out[block, len(CANDIDATES) :] = weights
        trace.append(
            {
                "date": stamp,
                "health": health,
                "skill": _report(50 + 50 * np.tanh(2 * (skill + state))),
                "ic": _report(recent_ic),
                "coverage": _report(coverage),
                "ties": _report(ties),
                "feedback": diagnostics,
                "weights": _report(weights[:, :-1].mean(axis=0)),
                "base_weight": float(weights[:, -1].mean()),
                "factor_budget": float(prior["budget"]),
                "model_start": model["start"],
                "moe": model.get("moe", model)["status"],
            }
        )
    if (
        not np.isfinite(out).all()
        or out.min() < -1e-10
        or out.max() > 1 + 1e-10
        or not np.allclose(out[:, len(CANDIDATES) :].sum(axis=1), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("自适应融合产生非有限分数、越界分数或权重和错误。")
    spec = {
        "research_only": True,
        "models": models,
        "experts": list(EXPERTS),
        "factors": list(FACTORS),
        "sources": list(SOURCES),
        "market": list(moe_gate.FEATURES),
        "candidates": list(CANDIDATES),
        "seed": seed,
        "train": "oos_1",
        "fit_horizon": 5,
        "step": moe_gate.STEP,
        "min_days": moe_gate.MIN_DAYS,
        "sample_per_day": moe_gate.SAMPLE,
        "alpha": moe_gate.ALPHA,
        "prior": moe_gate.PRIOR,
        "neural": {
            "network": "Linear(7,12)-Tanh-Linear(12,3)-Softmax",
            "optimizer": "AdamW",
            "lr": moe_gate.LR,
            "epochs": moe_gate.EPOCHS,
            "regularization": moe_gate.REGULARIZATION,
        },
        "horizons": list(HORIZONS),
        "windows": list(WINDOWS),
        "top": TOP,
        "shrink": SHRINK,
        "tie_limit": TIE_LIMIT,
        "tie_sessions": TIE_SESSIONS,
        "max_prior_shift": MAX_SHIFT,
        "fixed_factor": FIXED_BUDGET,
        "max_factor": MAX_BUDGET,
        "groups": GROUPS,
        "versions": {p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn")},
        "code": {p.name: sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), Path(moe_gate.__file__))},
    }
    write_json(model_dir / "adaptive_fusion.json", spec)
    return pd.DataFrame(out, columns=columns, index=frame.index), trace
