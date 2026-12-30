"""Point-in-time policies for the development simulator. Never write production settings."""
from __future__ import annotations

from collections import defaultdict
from types import FunctionType

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from my_strategy.latent_quant import execution
from my_strategy.validation.leakage import validate_feature_label_timing

EXPERTS = ("knn", "multi", "rag")


def hedge(frame: pd.DataFrame, top_n: int) -> tuple[pd.Series, pd.DataFrame]:
    """Update once per matured signal date. Zero feedback for an unavailable expert."""
    if (frame.empty or frame[["date", "stock"]].isna().any(axis=None)
            or np.isinf(frame.y5.to_numpy(dtype=float, na_value=np.nan)).any()
            or not frame.index.is_unique or frame.duplicated(["date", "stock"]).any() or top_n < 1):
        raise ValueError("专家输入日期、股票或排名数量无效。")
    mature = frame.loc[frame.y5.notna(), ["date", "end5"]].drop_duplicates()
    if (mature.date.duplicated().any() or not validate_feature_label_timing(
            mature, label_end_col="end5")["ok"] or (mature.end5 <= mature.date).any()):
        raise ValueError("在线学习标签到期日无效。")
    values = frame[list(EXPERTS)].to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any() or ((values < 0) | (values > 1)).any():
        raise ValueError("专家分位数越界。")
    dates = frame.groupby("date", sort=True).indices
    result = np.empty(len(frame))
    log_skill = np.zeros(len(EXPERTS))
    pending = defaultdict(list)
    trace = []
    updates = 0
    for date, rows in dates.items():
        for end in sorted(d for d in pending if d < date):
            for reward in pending.pop(end):
                # Shrink past evidence, clip outlying returns and limit the largest possible weight.
                log_skill = np.clip(.98 * log_skill + .12 * reward, -.75, .75)
                updates += 1
        weights = np.exp(log_skill)
        weights /= weights.sum()
        trace.append(dict(date=date, updates=updates, **dict(zip(EXPERTS, weights))))
        experts = values[rows]
        denom = np.isfinite(experts) @ weights
        if (denom == 0).any():
            raise ValueError("可交易样本缺少全部专家评分。")
        result[rows] = (np.nan_to_num(experts) @ weights) / denom
        targets = frame.y5.iloc[rows].to_numpy(dtype=float, na_value=np.nan)
        if np.isfinite(targets).any():
            end = frame.end5.iloc[rows][np.isfinite(targets)].iloc[0]
            # Select the top names before examining label availability.
            reward = np.zeros(len(EXPERTS))
            for j in range(len(EXPERTS)):
                eligible = np.flatnonzero(np.isfinite(experts[:, j]))
                if len(eligible) < top_n:
                    continue
                selected = eligible[np.argsort(-experts[eligible, j], kind="stable")[:top_n]]
                if np.isfinite(targets[selected]).all():
                    reward[j] = np.clip((targets[selected].mean() - np.nanmean(targets)) / .05, -1, 1)
            pending[end].append(reward)
    return pd.Series(result, index=frame.index, name="hedge"), pd.DataFrame(trace)


def resize(weights, returns, marks, strategy, held):
    """Minimum shrinkage variance with equal-weight tracking and an entry turnover penalty."""
    symbols = list(weights)
    base = np.array(list(weights.values()), dtype=float)
    if len(base) < 2 or len(returns) < 20:
        return weights, "short_history"
    cov = LedoitWolf().fit(returns[symbols].to_numpy()).covariance_
    scale = np.trace(cov) / len(symbols)
    if scale <= 1e-14:
        return weights, "flat"
    cov = cov / scale
    entries = np.array([float(s not in held) for s in symbols])
    masks, caps = [], []
    for attr, limit in (("industry", strategy.max_industry_weight), ("board", strategy.max_board_weight)):
        groups = [getattr(marks[s], attr) for s in symbols]
        for group in sorted(g for g in set(groups) if g is not None):
            masks.append([float(g == group) for g in groups])
            caps.append(limit)
    constraints = [{"type": "eq", "fun": lambda x: x.sum() - base.sum()}]
    if masks:
        constraints.append({"type": "ineq", "fun": lambda x: np.array(caps) - np.array(masks) @ x})
    def objective(x):
        return x @ cov @ x + .5 * np.sum((x - base) ** 2) + .02 * (x @ entries)
    outcome = minimize(objective, base, jac=lambda x: 2 * cov @ x + x - base + .02 * entries,
                       bounds=[(0., strategy.max_weight)] * len(base), constraints=constraints,
                       method="SLSQP", options={"maxiter": 60, "ftol": 1e-10})
    x = outcome.x
    if (not outcome.success or not np.isfinite(x).all() or abs(x.sum() - base.sum()) > 1e-8
            or np.any(x < 0) or np.any(x > strategy.max_weight + 1e-10)
            or (masks and (np.array(masks) @ x > np.array(caps) + 1e-10).any())):
        return weights, "solver_fallback"
    return {s: float(v) for s, v in zip(symbols, x) if v > 1e-12}, "resized"


def risk_simulator(returns: pd.DataFrame, counts: dict):
    """Isolate a sizing callback so the hash-pinned production engine is never patched."""
    def targets(known, marks, day, strategy, audit=None, **kwargs):
        base = execution._targets(known, marks, day, strategy, audit, **kwargs)
        history = returns.loc[:day].tail(60).reindex(columns=list(base)).dropna()
        final, action = resize(base, history, marks, strategy, kwargs.get("held") or set())
        counts[action] = counts.get(action, 0) + 1
        for row in audit or ():
            if row["stock"] in base:
                row["target_weight"] = final.get(row["stock"], 0.)
        return final

    original = execution.simulate
    simulator = FunctionType(original.__code__, {**original.__globals__, "_targets": targets},
                             original.__name__, original.__defaults__, original.__closure__)
    simulator.__kwdefaults__ = original.__kwdefaults__
    return simulator
