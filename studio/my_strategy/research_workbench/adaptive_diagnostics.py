"""Ex-post development diagnostics, isolated from adaptive fits and portfolio selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from my_strategy.validation.leakage import (
    validate_feature_columns_no_lookahead,
    validate_feature_label_timing,
)

from .factor_library import FACTORS, KEYS, known_industry

FOLDS = ("oos_1", "oos_2")
SOURCES = ("knn_v2", "multi_v2", "rag_rank", *FACTORS)
CANDIDATES = {*(f"A{k}" for k in range(20)), "KnnState", "Ridge", "LightGBM", "MultiSwap", "KnnAdd"}
HORIZONS = (5, 14)
MIN_CROSS_SECTION = 20
TOP = 20


def _check(panel, scores):
    if (
        panel.empty
        or not scores.index.equals(panel.index)
        or not panel.index.is_unique
        or not panel.columns.is_unique
        or not scores.columns.is_unique
        or panel[[*KEYS, "fold", "state"]].isna().any(axis=None)
        or panel.duplicated(KEYS).any()
        or not pd.api.types.is_datetime64_any_dtype(panel.date)
        or not panel.date.is_monotonic_increasing
    ):
        raise ValueError("诊断需要逐行一致、有序且唯一的股票日。")
    if (
        scores.empty
        or not set(scores).issubset(CANDIDATES)
        or not validate_feature_columns_no_lookahead([*SOURCES, *scores])["ok"]
    ):
        raise ValueError("诊断只接受已登记的候选分数。")
    daily = panel[["date", "fold", "state"]].drop_duplicates()
    if (
        daily.date.duplicated().any()
        or tuple(daily.fold.drop_duplicates()) != FOLDS
        or not (daily.fold.map(FOLDS.index).is_monotonic_increasing)
    ):
        raise ValueError("只接受两个有序开发折，同日市场状态必须一致。")
    for horizon in HORIZONS:
        y, end = f"y{horizon}", f"end{horizon}"
        matured = panel.loc[panel[y].notna(), ["date", end]].drop_duplicates()
        if matured.empty:
            continue
        expected = daily.groupby("fold", sort=False).date.shift(-horizon - 1).set_axis(daily.date)
        if (
            np.isinf(panel[y].to_numpy(dtype=float, na_value=np.nan)).any()
            or not validate_feature_label_timing(matured, label_end_col=end)["ok"]
            or not matured.date.map(expected).eq(matured[end]).all()
        ):
            raise ValueError(f"诊断的 {horizon} 日标签跨折、非有限或未对齐下一开盘起算的交易日历。")


def _group(x, sorted_x, n, size, *, top):
    """Allocate equal fractions at exact group-boundary ties, before seeing outcomes."""
    column = np.arange(x.shape[1])
    boundary = sorted_x[np.clip(n - size if top else size - 1, 0, len(x) - 1), column]
    selected = x > boundary if top else x < boundary
    tie = x == boundary
    fraction = (size - selected.sum(axis=0)) / np.maximum(1, tie.sum(axis=0))
    return (selected + tie * fraction) / np.maximum(size, 1)


def _divide(value, denominator):
    return np.divide(value, denominator, out=np.full_like(value, np.nan, dtype=float), where=denominator > 0)


def _correlation(ranks):
    """Pairwise Pearson correlation of same-day percentile ranks on their overlap."""
    mask = np.isfinite(ranks).astype(float)
    x = np.nan_to_num(ranks)
    n = mask.T @ mask
    total = x.T @ mask
    cov = x.T @ x - total * total.T / np.maximum(n, 1)
    var = np.maximum((x * x).T @ mask - total**2 / np.maximum(n, 1), 0)
    result = _divide(cov, np.sqrt(var * var.T))
    result[n < MIN_CROSS_SECTION] = np.nan
    return result


def _quality(x, target, high, low):
    """Daily Spearman over paired rows and realized gross quintile spread."""
    known = np.isfinite(target)
    paired = np.isfinite(x) & known[:, None]
    labeled = paired.sum(axis=0)
    if not known.any():
        return labeled, *np.full((3, x.shape[1]), np.nan)
    a = rankdata(np.where(paired, x, np.nan), axis=0, nan_policy="omit")
    b = rankdata(np.where(paired, target[:, None], np.nan), axis=0, nan_policy="omit")
    a, b = (np.nan_to_num(r - (labeled + 1) / 2) for r in (a, b))
    ic = _divide((a * b).sum(axis=0), np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0)))
    ic[labeled < MIN_CROSS_SECTION] = np.nan
    # Neither refill missing exits nor present incomplete quintiles as fully observed.
    complete = ((high + low)[~known].sum(axis=0) == 0) & (high != low).any(axis=0)
    y = np.nan_to_num(target)
    spread = np.where(complete, y @ (high - low), np.nan)
    # Report the less restrictive, potentially biased estimate separately.
    # Keep the original membership, with at least 95% observed weight on both sides.
    hi, lo = high[known].sum(axis=0), low[known].sum(axis=0)
    covered = (np.minimum(hi, lo) >= 0.95 - 1e-10) & (high != low).any(axis=0)
    observed = np.where(covered, _divide(y @ high, hi) - _divide(y @ low, lo), np.nan)
    return labeled, ic, spread, observed


def _mean(data):
    valid = data[np.isfinite(data)]
    return float(valid.mean()) if len(valid) else None


def _fold(panel, scores):
    names = [*SOURCES, *scores, "all_factors", *("without_" + f for f in FACTORS)]
    sectors, levels = pd.factorize(known_industry(panel.industry))
    weights = np.zeros((len(levels) + 1, len(names)))
    records = []
    for rows in panel.groupby("date", sort=False).indices.values():
        sample = panel.iloc[rows]
        raw = sample[list(SOURCES)].to_numpy(dtype=float, na_value=np.nan)
        factors = raw[:, -len(FACTORS) :]
        total = factors.sum(axis=1, keepdims=True)
        # Full and leave-one-out scores share exactly the same complete-case pool.
        x = np.column_stack(
            [
                raw,
                scores.iloc[rows].to_numpy(dtype=float, na_value=np.nan),
                total / len(FACTORS),
                (total - factors) / (len(FACTORS) - 1),
            ]
        )
        if np.isinf(x).any() or (x < -1e-10).any() or (x > 1 + 1e-10).any():
            raise ValueError("诊断输入含非有限或越界的分数。")
        n = np.isfinite(x).sum(axis=0)
        sorted_x = np.sort(x, axis=0)
        ranks = rankdata(x, axis=0, nan_policy="omit")
        distinct = sorted_x[0] < sorted_x[np.maximum(n - 1, 0), np.arange(len(names))]
        active = (n >= MIN_CROSS_SECTION) & distinct
        high = _group(x, sorted_x, n, n // 5, top=True) * active
        low = _group(x, sorted_x, n, n // 5, top=False) * active
        top = _group(x, sorted_x, n, np.minimum(TOP, n), top=True) * active
        exposure = np.zeros_like(weights)
        np.add.at(exposure, sectors[rows], top)
        weights += exposure
        maximum = np.max(exposure[:-1], axis=0, initial=0.0)
        day = {
            "n": n,
            "active": active,
            "max_share": np.where(active, maximum, np.nan),
            "correlation": _correlation(ranks),
        }
        for h in HORIZONS:
            target = sample[f"y{h}"].to_numpy(dtype=float, na_value=np.nan)
            labeled, ic, spread, observed = _quality(x, target, high, low)
            day.update({f"ic{h}": ic, f"labeled{h}": labeled, f"spread{h}": spread, f"observed{h}": observed})
        records.append(day)
    history = {key: np.stack([day[key] for day in records]) for key in records[0]}
    signals = {}
    for i, name in enumerate(names):
        n = int(history["n"][:, i].sum())
        days = int(history["active"][:, i].sum())
        exposure = {
            str(levels[k]): float(weights[k, i] / days)
            for k in np.argsort(-weights[:-1, i])[:5]
            if weights[k, i] > 0
        }
        industry = {
            "top": exposure,
            "unknown": float(weights[-1, i] / days) if days else None,
            "mean_max_share": _mean(history["max_share"][:, i]),
        }
        horizons = {}
        for h in HORIZONS:
            ic = history[f"ic{h}"][:, i]
            ic = ic[np.isfinite(ic)]
            spread = history[f"spread{h}"][:, i]
            observed = history[f"observed{h}"][:, i]
            labeled = int(history[f"labeled{h}"][:, i].sum())
            std = ic.std(ddof=1) if len(ic) >= 2 else 0.0
            horizons[str(h)] = {
                "rank_ic": _mean(ic),
                "ic_days": len(ic),
                "icir": float(ic.mean() / std) if std > 1e-12 else None,
                "spread": _mean(spread),
                "spread_days": int(np.isfinite(spread).sum()),
                "observed_spread": _mean(observed),
                "observed_days": int(np.isfinite(observed).sum()),
                "labeled": labeled,
                "label_coverage": labeled / n if n else None,
            }
        signals[name] = {
            "coverage": n / len(panel),
            "count": n,
            "active_days": days,
            "industry": industry,
            "horizons": horizons,
            "correlation": {key: _mean(history["correlation"][:, i, j]) for j, key in enumerate(names) if j != i},
        }
    paired = {}
    base = names.index("all_factors")
    for j, factor in enumerate(FACTORS, start=base + 1):
        paired[factor] = {}
        for h in HORIZONS:
            ic = history[f"ic{h}"][:, base] - history[f"ic{h}"][:, j]
            spread = history[f"spread{h}"][:, base] - history[f"spread{h}"][:, j]
            paired[factor][str(h)] = {
                "rank_ic_delta": _mean(ic),
                "spread_delta": _mean(spread),
                "ic_days": int(np.isfinite(ic).sum()),
                "spread_days": int(np.isfinite(spread).sum()),
            }
    return {"rows": len(panel), "days": len(records), "signals": signals, "ablation": paired}


def analyze(panel: pd.DataFrame, scores: pd.DataFrame) -> dict:
    """Compare already-issued development scores, without training or choosing any model.

    Requires ordered fold-local sessions and a matching score index. Raises
    ValueError on unexpected source columns, scores, keys or label clocks.
    Spread is equal-weight, top minus bottom quintile, before trading costs.
    """
    _check(panel, scores)
    folds = {}
    for fold in FOLDS:
        mask = panel.fold.eq(fold)
        folds[fold] = _fold(panel.loc[mask], scores.loc[mask])
    return {
        "diagnostics_only": True,
        "horizons": list(HORIZONS),
        "min_names": MIN_CROSS_SECTION,
        "industry_top_n": TOP,
        "spread": "gross_complete_quintiles",
        "observed_spread_min_weight": 0.95,
        "icir": "daily_unannualized",
        "correlation": "daily_rank_overlap",
        "ablation": "equal_weight_full_minus_without_on_common_pool",
        "folds": folds,
    }
