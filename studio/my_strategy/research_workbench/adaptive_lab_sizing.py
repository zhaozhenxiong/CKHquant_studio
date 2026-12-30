"""Sizing functions for isolated V3 research. Reuse the production broker unchanged."""

from __future__ import annotations

from types import FunctionType

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from my_strategy.latent_quant import allocation_policy, execution

METHODS = ("equal", "score", "rank", "confidence", "inverse_vol", "risk_parity", "min_variance")
WINDOW, MIN_OBSERVATIONS = 60, 20


def _optimize(method, returns, initial, groups, cap):
    """Estimate covariance on trailing complete dates only. Return None for an unstable solution."""
    covariance = LedoitWolf().fit(returns).covariance_
    scale = np.diag(covariance).mean()
    if not np.isfinite(scale) or scale <= 1e-14:
        return None
    cov = covariance / scale
    if method == "risk_parity":
        # The unconstrained optimum x_i (C x)_i = 1 has equal risk contributions.
        # Actual portfolio limits are applied to these preferences afterwards.
        fit = minimize(
            lambda x: 0.5 * x @ cov @ x - np.log(x).sum(),
            np.ones(len(initial)),
            method="L-BFGS-B",
            jac=lambda x: cov @ x - 1 / x,
            bounds=[(1e-7, None)] * len(initial),
        )
        if fit.success and np.isfinite(fit.x).all() and np.allclose(fit.x * (cov @ fit.x), 1, atol=1e-3):
            return fit.x
        return None
    constraints = [{"type": "eq", "fun": lambda x: x.sum() - initial.sum(), "jac": lambda x: np.ones_like(x)}]
    if groups:
        masks, limits = map(np.asarray, zip(*groups))
        constraints.append({"type": "ineq", "fun": lambda x: limits - masks @ x, "jac": lambda x: -masks})
    fit = minimize(
        lambda x: 0.5 * x @ cov @ x,
        initial,
        jac=lambda x: cov @ x,
        method="SLSQP",
        constraints=constraints,
        bounds=[(0.0, cap)] * len(initial),
        options={"ftol": 1e-10, "maxiter": 100},
    )
    x = fit.x
    if (
        not fit.success
        or not np.isfinite(x).all()
        or abs(x.sum() - initial.sum()) > 1e-9
        or (x < 0).any()
        or (x > cap + 1e-12).any()
        or any(mask @ x > limit + 1e-12 for mask, limit in groups)
    ):
        return None
    return x


def _groups(symbols, marks, strategy):
    groups = []
    for field, limit in (("board", strategy.max_board_weight), ("industry", strategy.max_industry_weight)):
        keys = [getattr(marks[s], field) for s in symbols]
        for name in dict.fromkeys(keys):
            if name is not None:
                groups.append((np.array([float(k == name) for k in keys]), limit))
    return groups


def resize(base, marks, day, strategy, candidates, method, confidence, returns):
    """Resize selected symbols without increasing the broker's original batch or concentration budget."""
    if method not in METHODS:
        raise ValueError("未知的仓位算法。")
    if method == "equal" or len(base) < 2:
        return base, "unchanged"
    symbols = list(base)
    weights = np.array(list(base.values()), dtype=float)
    if method == "score":
        preference = np.array([max(candidates[s]["score"], 1e-6) for s in symbols])
    elif method == "rank":
        preference = 1 / np.sqrt([candidates[s]["score_rank"] for s in symbols])
    elif method == "confidence":
        values = confidence.loc[day].reindex(symbols).to_numpy(dtype=float)
        if not np.isfinite(values).any():
            return base, "missing_confidence"
        preference = np.maximum(np.nan_to_num(values, nan=0.0), 0.001)
    else:
        history = returns.loc[:day].tail(WINDOW).reindex(columns=symbols).dropna()
        if len(history) < MIN_OBSERVATIONS:
            return base, "short_history"
        if method == "inverse_vol":
            vol = history.std().to_numpy()
            if (vol <= 1e-8).any():
                return base, "flat_returns"
            preference = 1 / vol
        else:
            preference = _optimize(
                method, history.to_numpy(), weights, _groups(symbols, marks, strategy), strategy.max_weight
            )
            if preference is None:
                return base, "solver_fallback"
            if method == "min_variance":
                return {s: float(w) for s, w in zip(symbols, preference) if w > 1e-12}, method
    if not np.isfinite(preference).all() or (preference <= 0).any():
        raise ValueError("仓位偏好须为有限正数。")
    sized = allocation_policy._spread(
        dict.fromkeys(symbols, 0.0), dict(zip(symbols, preference)), marks, strategy, weights.sum()
    )
    return {s: float(w) for s, w in sized.items() if w > 1e-12}, method


def simulator(method: str, confidence: pd.DataFrame, returns: pd.DataFrame, counts: dict):
    """Inject the close-only sizing rule into a private function, never into shared module globals."""
    if method == "equal":
        return execution.simulate

    def targets(known, marks, day, strategy, audit=None, **kwargs):
        selected = []
        base = execution._targets(known, marks, day, strategy, audit=selected, **kwargs)
        candidates = {row["stock"]: row for row in selected if row["stock"] in base}
        final, reason = resize(base, marks, day, strategy, candidates, method, confidence, returns)
        counts[reason] = counts.get(reason, 0) + 1
        for symbol, row in candidates.items():
            row["target_weight"] = final.get(symbol, 0.0)
            if symbol not in final:
                row["exclusion_reason"] = "sizing_zero_weight"
        if audit is not None:
            audit.extend(selected)
        return final

    fn = execution.simulate
    private = FunctionType(
        fn.__code__, {**fn.__globals__, "_targets": targets}, fn.__name__, fn.__defaults__, fn.__closure__
    )
    private.__kwdefaults__ = fn.__kwdefaults__
    return private
