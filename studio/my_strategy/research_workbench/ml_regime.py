"""Development-only regime filtering and expert input diagnostics. No trading side effects."""
from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from my_strategy.validation.leakage import validate_feature_columns_no_lookahead
from . import expert_replay
from .expert_full_rag_study import DEVELOPMENT
from .runner import _write_table, write_json

STATES = ("up", "sideways", "down")
EXPERTS = ("knn", "multi", "rag")
HMM = ["trend", "breadth"]
QUALITY = [f"{name}_{key}" for name in EXPERTS for key in ("missing", "tie")]
FEATURES = [*HMM, "dispersion", *QUALITY]
WINDOW = 5


def _daily(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute breadth, trailing returns and concentration from the close-known universe."""
    keys = ["date", "stock", "fold"]
    inputs = ["close", "breadth", *EXPERTS]
    if not validate_feature_columns_no_lookahead(inputs + FEATURES)["ok"]:
        raise ValueError("市场状态输入含未来字段。")
    if (frame.empty or frame[keys].isna().any(axis=None) or frame.duplicated(keys[:2]).any()
            or tuple(frame.fold.unique()) != DEVELOPMENT or not frame.date.is_monotonic_increasing
            or not pd.api.types.is_datetime64_any_dtype(frame.date)):
        raise ValueError("市场状态只接受有序的两个开发折和唯一股票日。")
    if (not np.isfinite(frame[["close", "breadth"]]).all(axis=None) or not frame.close.gt(0).all()
            or not frame.breadth.between(0, 1).all()
            or not all((frame[k].isna() | frame[k].between(0, 1)).all() for k in EXPERTS)):
        raise ValueError("市场状态价格、宽度或专家分数无效。")
    groups = frame.groupby("date", sort=False)
    if not groups.fold.nunique().eq(1).all():
        raise ValueError("同一交易日跨越开发折。")
    daily = groups.agg(fold=("fold", "first"), breadth=("breadth", "median"))
    price = frame.pivot(index="date", columns="stock", values="close")
    # A suspension or gap must not create a multi-session price jump in a one-day observation.
    changes = price.pct_change(fill_method=None)
    daily["trend"] = changes.median(axis=1).rolling(WINDOW).mean()
    daily["dispersion"] = changes.std(axis=1)
    for expert in EXPERTS:
        count = groups[expert].count()
        daily[f"{expert}_missing"] = 1 - count / groups.size()
        repeated = frame.groupby(["date", expert], sort=False).size().groupby(level=0).max()
        daily[f"{expert}_tie"] = (repeated / count).fillna(0.)
    if (daily.fold.eq(DEVELOPMENT[0]).sum() < WINDOW + 45
            or not daily.fold.iloc[:daily.fold.eq(DEVELOPMENT[0]).sum()].eq(DEVELOPMENT[0]).all()
            or not np.isfinite(daily.iloc[WINDOW:][FEATURES]).all(axis=None)):
        raise ValueError("开发训练至少需 45 个有效观察日，且价格覆盖连续、折间不能重叠。")
    return daily.iloc[WINDOW:].copy()


def _forward(x, start, transition, means, variance):
    """Scaled forward filter. Each output row conditions only on observations through that row."""
    density = -.5 * (np.log(2 * np.pi * variance) + (x[:, None, :] - means) ** 2 / variance).sum(axis=2)
    peak = density.max(axis=1)
    emissions = np.exp(density - peak[:, None])
    alpha = np.empty_like(emissions)
    norm = np.empty(len(x))
    prior = start
    for t, likelihood in enumerate(emissions):
        joint = prior * likelihood
        norm[t] = joint.sum()
        alpha[t] = joint / norm[t]
        prior = alpha[t] @ transition
    return alpha, emissions / norm[:, None], float((peak + np.log(norm)).sum())


def _fit(x, center, scale):
    """Baum-Welch on training dates only, with a diagonal variance floor and smoothed transitions."""
    if np.any(scale < 1e-9):
        raise ValueError("市场训练特征无波动，状态不可识别。")
    labels = np.array_split(np.argsort(x[:, 0], kind="stable"), 3)
    means = np.array([x[g].mean(axis=0) for g in labels])
    variance = np.ones_like(means)
    start = np.full(3, 1 / 3)
    transition = .85 * np.eye(3) + .05
    previous = -np.inf
    for step in range(100):
        alpha, scaled, likelihood = _forward(x, start, transition, means, variance)
        beta = np.ones_like(alpha)
        for t in range(len(x) - 2, -1, -1):
            beta[t] = transition @ (beta[t + 1] * scaled[t + 1])
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        mass = gamma.sum(axis=0)
        if not np.isfinite(likelihood) or mass.min() < 1e-6:
            raise ValueError("市场状态训练退化。")
        if abs(likelihood - previous) < 1e-5 or step == 99:
            break
        previous = likelihood
        counts = transition * (alpha[:-1].T @ (scaled[1:] * beta[1:])) + .05
        transition = counts / counts.sum(axis=1, keepdims=True)
        start = (gamma[0] + .05) / 1.15
        means = (gamma.T @ x) / mass[:, None]
        variance = np.maximum((gamma.T @ (x * x)) / mass[:, None] - means ** 2, .05)
    order = np.argsort(-means[:, 0])
    trend = means[order, 0] * scale[0] + center[0]
    if (mass.min() < max(3, len(x) * .03) or not trend[0] > 0 > trend[-1]
            or np.any(-np.diff(trend) < .1 * scale[0])):
        raise ValueError("市场训练期缺乏可区分的上涨、震荡与下跌状态。")
    return dict(start=start[order], transition=transition[np.ix_(order, order)], means=means[order],
                variance=variance[order], last=alpha[-1, order], mass=mass[order], iterations=step + 1,
                trend=trend, likelihood=likelihood)


def run(frame: pd.DataFrame, root: Path, seed: int = 42) -> dict:
    """Fit on development 1. Save development 2 live-style filters and isolation scores."""
    daily = _daily(frame)
    train = daily[daily.fold.eq(DEVELOPMENT[0])]
    valid = daily[daily.fold.eq(DEVELOPMENT[1])].copy()
    center = train[FEATURES].mean().to_numpy(dtype=float)
    scale = train[FEATURES].std(ddof=0).to_numpy(dtype=float)
    z = (daily[FEATURES].to_numpy(dtype=float) - center) / np.where(scale > 1e-9, scale, 1.)
    x, test = z[:len(train)], z[len(train):]
    fit = _fit(x[:, :2], center[:2], scale[:2])
    transition = fit["transition"]
    filtered, _, _ = _forward(test[:, :2], fit["last"] @ transition, transition, fit["means"], fit["variance"])
    valid[list(STATES)] = filtered
    valid[["next_" + state for state in STATES]] = filtered @ transition
    valid["transition_probability"] = filtered @ (1. - np.diag(transition))

    params = dict(n_estimators=100, contamination=.05, random_state=seed, n_jobs=1)
    forest = IsolationForest(**params).fit(x)
    valid["isolation_margin"] = forest.decision_function(test)
    valid["anomaly"] = valid.isolation_margin < 0
    # Explicit checks also catch changes in dimensions that were constant during training.
    median = train[QUALITY].median()
    limits = np.maximum(train[QUALITY].quantile(.95), median + .05)
    drift = {}
    for name in QUALITY:
        valid[name + "_delta"] = valid[name] - median[name]
        valid[name + "_alert"] = valid[name] > limits[name]
        drift[name] = dict(reference=float(median[name]), limit=float(limits[name]),
                           current=float(valid[name].iloc[-1]), delta=float(valid[name + "_delta"].iloc[-1]),
                           days=int(valid[name + "_alert"].sum()))
    model = root / "models" / "ml_regime.json"
    trace = root / "signals" / "ml_regime.parquet"
    # Deterministic forest replay from the exact daily training matrix, without pickled objects.
    write_json(model, dict(run_id=root.name, seed=seed, development_only=True, features=FEATURES,
                           horizon=WINDOW, center=center.tolist(), scale=scale.tolist(), drift_limits=limits.to_dict(),
                           train_dates=train.index.strftime("%Y-%m-%d").tolist(), states=list(STATES),
                           hmm={k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in fit.items()},
                           forest=dict(params=params, offset=float(forest.offset_), train_matrix=x.tolist()),
                           versions={p: version(p) for p in ("numpy", "scikit-learn", "pandas")},
                           code=expert_replay._sha(Path(__file__))))
    trace.parent.mkdir(parents=True, exist_ok=True)
    _write_table(trace, valid.reset_index())
    final = valid.iloc[-1]
    return dict(date=valid.index[-1].date().isoformat(), days=len(valid), train_days=len(train),
                probabilities={s: float(final[s]) for s in STATES},
                next_probabilities={s: float(final["next_" + s]) for s in STATES},
                transition_probability=float(final.transition_probability), anomaly=bool(final.anomaly),
                anomaly_days=int(valid.anomaly.sum()), expert_drift=drift,
                files={p.relative_to(root).as_posix(): expert_replay._sha(p) for p in (model, trace)})
