"""Market-state and industry conditioned neighbors for research-only ranking."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from my_strategy.validation.leakage import (
    validate_feature_columns_no_lookahead,
    validate_feature_label_timing,
)

from .factor_library import FACTORS, KEYS, known_industry

K = 24
STEP = 10
HISTORY = 120
MIN_DAYS = 4
FOLDS = ("oos_1", "oos_2", "live")


def _validate(frame: pd.DataFrame) -> None:
    if (
        frame.empty
        or not frame.index.is_unique
        or frame[[*KEYS, "fold", "state"]].isna().any(axis=None)
        or not pd.api.types.is_datetime64_any_dtype(frame.date)
        or not frame.date.is_monotonic_increasing
        or frame.duplicated(KEYS).any()
    ):
        raise ValueError("条件近邻要求按日有序、唯一的股票日及明确市场状态。")
    sessions = frame.groupby("date", sort=False)
    if (
        not frame.fold.isin(FOLDS).all()
        or not sessions.fold.nunique().eq(1).all()
        or not sessions.state.nunique().eq(1).all()
        or not sessions.fold.first().map(FOLDS.index).is_monotonic_increasing
    ):
        raise ValueError("条件近邻只接受时间有序的开发折和前向观察，同日状态必须唯一。")
    observed = frame.loc[frame.y5.notna(), ["date", "end5"]].drop_duplicates()
    if (
        np.isinf(frame.y5.to_numpy(dtype=float, na_value=np.nan)).any()
        or observed.date.duplicated().any()
        or (not observed.empty and not validate_feature_label_timing(observed, label_end_col="end5")["ok"])
    ):
        raise ValueError("条件近邻的五日收益或标签截止日无效。")
    fields = [*FACTORS, "industry", "state", "knn_v2"]
    if not validate_feature_columns_no_lookahead(fields, label_columns=["y5", "end5"])["ok"]:
        raise ValueError("条件近邻输入含未来字段。")
    for name in [*FACTORS, "knn_v2"]:
        if not (frame[name].isna() | frame[name].between(0, 1)).all():
            raise ValueError(f"条件近邻分位数越界 {name}。")


def conditional_knn(frame: pd.DataFrame) -> pd.Series:
    """Rank a five-session forecast among stocks with a supported peer group.

    Each ten-session block within a fold uses only labels ending strictly
    before the first signal. Same-state, same-industry peers come from the
    preceding 120 signal sessions. Sparse groups, missing features and unknown
    industries keep the supplied continuous KNN percentile, including NaN.
    Returns aligned scores and a block audit in Series.attrs. Invalid clocks,
    ambiguous stock days, sealed folds and out-of-range percentiles raise.
    """
    _validate(frame)
    dates = frame.date.to_numpy(dtype="datetime64[ns]")
    ends = pd.to_datetime(frame.end5).to_numpy(dtype="datetime64[ns]")
    target = frame.y5.to_numpy(dtype=float, na_value=np.nan)
    features = frame[list(FACTORS)].to_numpy(dtype=float, na_value=np.nan)
    prediction = np.full(len(frame), np.nan)
    industry = known_industry(frame.industry)
    valid = np.isfinite(features).all(axis=1) & industry.notna().to_numpy()
    # Sort training peers by date then symbol for deterministic handling of
    # boundary ties, even when the upstream cross-section order changes.
    groups = frame.loc[valid].groupby(["state", "industry"], sort=False, observed=True).indices
    locations = np.flatnonzero(valid)
    stocks = frame.stock.to_numpy()
    calendar = np.unique(dates)
    starts = frame.drop_duplicates("date").groupby("fold", sort=False, observed=True).indices
    blocks = []
    for fold, days in starts.items():
        for offset in range(0, len(days), STEP):
            block = days[offset : offset + STEP]
            start, stop = calendar[block[0]], calendar[block[-1]]
            earliest = calendar[max(0, block[0] - HISTORY)]
            record = {
                "fold": fold,
                "start": str(start)[:10],
                "end": str(stop)[:10],
                "trained_through": None,
                "predicted": 0,
            }
            blocks.append((earliest, start, stop, record))
    for rows in groups.values():
        positions = locations[rows]
        positions = positions[np.lexsort((stocks[positions], dates[positions]))]
        clock = dates[positions]
        for earliest, start, stop, record in blocks:
            split = clock.searchsorted(start)
            query = positions[split : clock.searchsorted(stop, side="right")]
            if not len(query):
                continue
            earlier = positions[clock.searchsorted(earliest) : split]
            train = earlier[(ends[earlier] < start) & np.isfinite(target[earlier])]
            if len(train) < K or len(np.unique(dates[train])) < MIN_DAYS:
                continue
            distances, neighbors = cKDTree(features[train], leafsize=32).query(features[query], k=K)
            weights = 1 / (0.1 + distances)
            prediction[query] = np.average(target[train[neighbors]], weights=weights, axis=1)
            record["predicted"] += len(query)
            last = str(ends[train].max())[:10]
            record["trained_through"] = max(last, record["trained_through"] or "")
    scores = pd.Series(prediction, index=frame.index).groupby(frame.date, sort=False).rank(pct=True)
    result = scores.fillna(frame.knn_v2).rename("knn_conditional")
    result.attrs["audit"] = {
        "k": K,
        "history": HISTORY,
        "step": STEP,
        "min_days": MIN_DAYS,
        "blocks": [block[-1] for block in blocks],
        "predicted": int(scores.count()),
        "fallback": int((scores.isna() & result.notna()).sum()),
        "unavailable": int(result.isna().sum()),
    }
    return result
