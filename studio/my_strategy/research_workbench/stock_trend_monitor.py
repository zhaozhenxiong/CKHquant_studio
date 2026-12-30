"""Same-stock historical neighbors for chart diagnostics, independent of frozen model signals."""
from __future__ import annotations

import numpy as np
import pandas as pd

from my_strategy.validation.trend_continuous import check_training


WINDOW = 250
HORIZON = 5
NEIGHBORS = 24


def missing(reason: str) -> dict:
    return dict(daily_trend_state="unavailable", daily_trend_reason=reason,
                trend_knn_monitor=None, trend_knn_monitor_reason=reason)


def _neighbors(features, close, valid, dates, i, *, focus):
    """Use only earlier states with a verified five-session outcome ending before this close."""
    stop = i - HORIZON
    start = max(0, i - WINDOW)
    candidates = np.flatnonzero(valid[start:stop]) + start
    # Every label spans fewer sessions than the 20-day complete feature window.
    train = candidates[valid[candidates + HORIZON]]
    if len(train) < NEIGHBORS:
        return None, f"仅有 {len(train)} 个已成熟的同股历史样本，至少需要 {NEIGHBORS} 个。", None
    end = train[-1] + HORIZON
    check_training(dates[i], dates[train[-1]], dates[end])
    sample = features[train]
    scale = sample.std(axis=0)
    varying = scale > 1e-12
    if not varying.any():
        return None, "历史趋势特征没有可辨别的差异。", None
    distance = np.linalg.norm((sample[:, varying] - features[i, varying]) / scale[varying], axis=1)
    if not np.isfinite(distance).all():
        return None, "历史近邻距离无效。", None
    order = np.argsort(distance, kind="stable")
    if len(train) > NEIGHBORS and distance[order[NEIGHBORS - 1]] == distance[order[NEIGHBORS]]:
        return None, f"第 {NEIGHBORS} 名近邻存在同距并列，无法唯一确定样本。", None
    ids = train[order[:NEIGHBORS]]
    distances = distance[order[:NEIGHBORS]]
    returns = close[ids + HORIZON] / close[ids] - 1.
    if not np.isfinite(returns).all() or np.ptp(returns) < 1e-12:
        return None, "近邻涨跌幅无效或全部相同。", None
    # A historical fraction, not a cross-sectional rank, a trading return or a calibrated probability.
    rate = float(np.average(returns > 0, weights=1 / (.1 + distances)))
    detail = None
    if focus:
        detail = dict(method="same_stock_5d_v1", price_basis="hfq", window=WINDOW, horizon=HORIZON,
                      sample_count=len(train), neighbor_count=NEIGHBORS, max_label_end=str(dates[end].date()),
                      nearest_distance=float(distances[0]), mean_distance=float(distances.mean()),
                      median_return=float(np.median(returns)), positive_count=int((returns > 0).sum()),
                      neighbors=[dict(date=str(dates[j].date()), label_end=str(dates[j + HORIZON].date()),
                                      distance=float(d), return_5d=float(r))
                                 for j, d, r in zip(ids, distances, returns, strict=True)])
    return rate, None, detail


def attach(prices: pd.DataFrame, atr: pd.Series, policy: dict, readings: dict, focus: str,
           *, all_neighbors: bool = False) -> None:
    """Attach mature outcomes to the focus day, or to every displayed day on interactive charts."""
    if not readings:
        return
    dates = prices.index
    if dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("同股近邻行情日期缺失、重复或乱序。")
    close, high, low, factor = (prices[k].to_numpy(dtype=float, na_value=np.nan)
                                for k in ("close", "high", "low", "factor"))
    risk = atr.to_numpy(dtype=float, na_value=np.nan)
    observed = (np.isfinite([close, high, low, factor]).all(axis=0) & (factor > 0)
                & (low > 0) & (high >= close) & (low <= close))
    # Reindexed exchange sessions preserve suspensions. Never bridge a gap with an older price.
    valid = np.zeros(len(dates), dtype=bool)
    if len(dates) >= 21:
        valid[20:] = np.lib.stride_tricks.sliding_window_view(observed, 21).all(axis=1)
    valid &= np.isfinite(risk) & (risk > 0)
    features = np.full((len(dates), 5), np.nan)
    at = np.flatnonzero(valid)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for column, lag in enumerate((1, 5, 20)):
            features[at, column] = (close[at] - close[at - lag]) / (risk[at] * np.sqrt(lag))
        features[at, 3] = (high[at] - low[at]) / risk[at]
        features[at, 4] = risk[at] / close[at]
    valid &= np.isfinite(features).all(axis=1)
    for day, i in zip(readings, dates.get_indexer(pd.to_datetime(list(readings))), strict=True):
        row = readings[day]
        if row["trend_strength"] is None or i < 0 or not valid[i]:
            row.update(missing(row["trend_strength_reason"] or "近邻状态需要连续 21 个交易日的有效后复权行情。"))
            continue
        short, long = features[i, 1:3]
        state = "up" if min(short, long) > 0 else "down" if max(short, long) < 0 else "sideways"
        rate, reason, detail = _neighbors(features, close, valid, dates, i, focus=all_neighbors or day == focus)
        row.update(daily_trend_state=state, daily_trend_reason=None, trend_knn_monitor=rate,
                   trend_knn_monitor_reason=reason)
        if day == focus:
            row["daily_trend_detail"] = dict(
                method="atr_momentum_v1", price_basis="hfq", atr_period=policy["atr_period"],
                atr_method=policy["atr_method"], atr_pct=float(features[i, 4]),
                return_5d=float(close[i] / close[i - 5] - 1), return_20d=float(close[i] / close[i - 20] - 1),
                impulse_5d=float(short), impulse_20d=float(long))
        if all_neighbors or day == focus:
            row["trend_knn_monitor_detail"] = detail
