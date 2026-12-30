"""Continuous trend-state neighbors for the up-state subpool, independent of crossover events."""

from __future__ import annotations

import numpy as np
import pandas as pd

from my_strategy.latent_quant.knn_backend import KNNBackend
from my_strategy.validation import trend_continuous as checks

VERSION = "trend_continuous_v1"
KEYS = ["date", "stock"]
FEATURES = ("st_distance", "atr_pct", "return_1d", "return_5d", "volatility_20d", "intraday_return",
            "range_pct", "volume_change_5d", "breadth")


def _eligible(frame: pd.DataFrame) -> pd.Series:
    mask = frame["supertrend_eligible"] if "supertrend_eligible" in frame else frame.st_direction.eq(1)
    if "signal_eligible" in frame:
        mask = mask & frame.signal_eligible.eq(True)
    return mask.eq(True).fillna(False)


def _features(frame: pd.DataFrame) -> np.ndarray:
    # Distances and thrust expressed in units of each security's own risk. No
    # query-window rolling operation: a single tail session sees the same inputs.
    band, atr, r1, r5, vol, intraday, span, volume, breadth = (
        frame[name].to_numpy(dtype=float, na_value=np.nan) for name in FEATURES)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        x = np.column_stack((band / atr, r5 / (vol * np.sqrt(5)), (r1 - r5 / 5) / vol,
                             intraday / atr, span / atr, np.log1p(volume), vol, breadth))
    x[(atr <= 0) | (vol <= 0) | (span < 0)] = np.nan
    return x


def _neighbors(x, query, k, device):
    # The GPU path reuses the V2 bounded-memory exact distance search. Check
    # one extra neighbor to resolve boundary ties deterministically on both paths.
    if device == "cpu" or len(x) < 96:
        from scipy.spatial import cKDTree

        _, indices = cKDTree(x, leafsize=32).query(query, k=list(range(1, min(k + 1, len(x)) + 1)), workers=3)
    else:
        from .v2_experts import neighbors

        _, _, indices = next(neighbors(x, query, [len(x)], device))
        indices = indices[:, :k+1]
    distance = np.linalg.norm(x[indices] - query[:, None, :], axis=2)
    if indices.shape[1] > k:
        for i in np.flatnonzero(distance[:, k-1] == distance[:, k]):
            all_d = np.linalg.norm(x - query[i], axis=1)
            indices[i] = np.argsort(all_d, kind="stable")[:k+1]
            distance[i] = all_d[indices[i]]
    return distance[:, :k], indices[:, :k]


def _median(values, distance, weighting):
    if weighting == "uniform":
        return np.median(values, axis=1)
    # Interpolate at the midpoint of the weighted empirical CDF. Equal target
    # values stay equal, including when every historical neighbor is identical.
    order = np.argsort(values, axis=1, kind="stable")
    y = np.take_along_axis(values, order, axis=1)
    w = 1 / (.1 + np.take_along_axis(distance, order, axis=1))
    cdf = (np.cumsum(w, axis=1) - .5 * w) / w.sum(axis=1, keepdims=True)
    i = np.arange(len(y))
    hi = np.minimum((cdf < .5).sum(axis=1), y.shape[1]-1)
    lo = np.maximum(0, hi - 1)
    ratio = (.5 - cdf[i, lo]) / np.maximum(1e-15, cdf[i, hi] - cdf[i, lo])
    return y[i, lo] + np.clip(ratio, 0, 1) * (y[i, hi] - y[i, lo])


def predict(panel: pd.DataFrame, queries: pd.DataFrame, *, device: str = "cpu", window: int | None = 250,
            k: int = 24, weighting: str = "distance", fit_before=None) -> pd.DataFrame:
    """Return daily eligible-pool percentiles and evidence, sorted by date and stock.

    Supply all eligible queries for each requested date. Both frames use V2 LOCAL
    inputs and the default 14/3 SMA gate, or an explicit supertrend_eligible mask
    in both frames. The last window training sessions must have labels ending
    strictly before min(query day, fit_before). Supply the same fit_before date
    in frozen replay and tail extension. Invalid keys and clocks raise ValueError.
    """
    if (type(k) is not int or not 1 <= k <= 95 or weighting not in ("distance", "uniform")
            or (window is not None and (type(window) is not int or window <= 0))):
        raise ValueError("趋势 KNN 近邻数、权重或历史窗口无效。")
    checks.check_inputs(panel, queries, FEATURES)
    device = KNNBackend(device).device
    queries = queries.sort_values(KEYS, ignore_index=True)
    result = queries[KEYS].copy()
    result["knn_method"] = "unavailable"
    result["knn_reason"] = "supertrend_excluded"
    result["knn_neighbor_count"] = result["knn_sample_count"] = 0
    result["max_label_end"] = pd.NaT
    for name in ("knn_nearest_distance", "knn_mean_distance", "knn_raw_q50", "knn_q50", "knn_confidence"):
        result[name] = np.nan
    eligible = _eligible(queries)
    query_x = _features(queries)
    valid = eligible & np.isfinite(query_x).all(axis=1)
    result.loc[eligible, "knn_reason"] = "missing_features"
    result.loc[valid, "knn_reason"] = "insufficient_history"
    cutoff = queries.date.copy()
    if fit_before is not None:
        limit = pd.Timestamp(fit_before)
        if pd.isna(limit):
            raise ValueError("冻结训练截止日无效。")
        cutoff = cutoff.clip(upper=limit)
    mask = _eligible(panel) & panel.label_end.lt(cutoff.max()) & np.isfinite(panel.target)
    train = panel.loc[mask, [*KEYS, "label_end", "target", *FEATURES]].sort_values(KEYS, ignore_index=True)
    x = _features(train)
    finite = np.isfinite(x).all(axis=1)
    x, train = np.ascontiguousarray(x[finite]), train.loc[finite]
    if not train.label_end.is_monotonic_increasing:
        raise ValueError("趋势 KNN 训练标签未按固定预测周期排列。")
    dates = train.date.to_numpy()
    starts = np.flatnonzero(np.r_[True, dates[1:] != dates[:-1]])
    target = train.target.to_numpy(dtype=float)
    for first, rows in cutoff[valid].groupby(cutoff[valid]).groups.items():
        stop = int(train.label_end.searchsorted(first, side="left"))
        if not stop:
            continue
        start = 0 if window is None else starts[max(0, starts.searchsorted(stop) - window)]
        last = train.label_end.iat[stop - 1]
        checks.check_training(first, train.date.iat[stop - 1], last)
        result.loc[rows, "knn_sample_count"] = stop - start
        result.loc[rows, "max_label_end"] = last
        if stop - start < k:
            continue
        history, y = x[start:stop], target[start:stop]
        center, scale = history.mean(axis=0), history.std(axis=0)
        scale[scale < 1e-12] = 1.
        sample, requested = [np.clip((values - center) / scale, -8, 8) for values in (history, query_x[rows])]
        distance, ix = _neighbors(sample, requested, k, device)
        values = y[ix]
        low, high = np.quantile(values, [.10, .90], axis=1)
        med = _median(values, distance, weighting)
        result.loc[rows, "knn_method"] = "neighbor"
        result.loc[rows, "knn_reason"] = ""
        result.loc[rows, "knn_neighbor_count"] = k
        result.loc[rows, "knn_nearest_distance"] = distance[:, 0]
        result.loc[rows, "knn_mean_distance"] = distance.mean(axis=1)
        result.loc[rows, "knn_raw_q50"] = med
        result.loc[rows, "knn_q50"] = med
        result.loc[rows, "knn_confidence"] = 1 / (1 + distance.mean(axis=1) + (high - low) / max(y.std(), 1e-8))
    result["knn_rank"] = result.groupby("date").knn_q50.rank(pct=True, method="average")
    return result
