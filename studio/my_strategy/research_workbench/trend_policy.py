"""Time-causal quality checks for the trend component of an immutable V2 research release."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pyarrow.parquet import read_schema

from . import expert_promotion_policy as promotion, expert_replay

KEYS = ["date", "stock"]
RANKS = ["knn_rank", "multimodal_rank"]
SHARES = ["trend_knn_tie_share", "trend_multimodal_tie_share"]
PROOF = ["knn_method", "knn_reason", "knn_neighbor_count", "knn_mean_distance", "knn_nearest_distance",
         "knn_raw_q50", "knn_q50", "knn_confidence", "knn_sample_count", "max_label_end"]
MODES = ("legacy", "multi", "guarded", "continuous", "off")


def archived(replay, period: str) -> pd.DataFrame:
    """Read only verified rank inputs and contemporaneous evidence, never evaluation returns."""
    window = replay.identity["windows"][period]
    path = expert_replay._file(replay.root, window["path"])
    if expert_replay._sha(path) != window["sha256"]:
        raise ValueError("趋势专家评分文件已变化。")
    return inputs(path)


def inputs(path) -> pd.DataFrame:
    available = read_schema(path).names
    columns = [*KEYS, "supertrend_eligible", *RANKS, *(c for c in PROOF if c in available)]
    return pd.read_parquet(path, columns=columns)


def continuous_inputs(rows, panel, queries, device, *, fit_before=None) -> pd.DataFrame:
    """Keep the original eligible stock-days and multimodal ranks. Replace only the KNN evidence."""
    from . import trend_continuous
    keep = [*KEYS, "multimodal_rank"]
    if "supertrend_eligible" in rows:
        keep.append("supertrend_eligible")
    features = queries.drop(columns=["supertrend_eligible"], errors="ignore")
    future = rows[keep].merge(features, on=KEYS, how="left", validate="one_to_one")
    if "supertrend_eligible" in future and "supertrend_eligible" not in panel:
        if not future.pop("supertrend_eligible").eq(future.st_direction.eq(1)).all():
            raise ValueError("趋势查询与训练样本采用不同的上行条件。")
    pred = trend_continuous.predict(panel, future, device=device, fit_before=fit_before)
    if len(pred) != len(rows):
        raise ValueError("趋势连续推理未覆盖全部查询行。")
    result = rows[keep].merge(pred[[*KEYS, "knn_rank", *PROOF]], on=KEYS, validate="one_to_one")
    if len(result) != len(rows):
        raise ValueError("趋势连续预测与查询股票日不匹配。")
    return result


def _disabled(shares: pd.Series) -> pd.Series:
    """Latch on five consecutive bad dates and re-open only after five healthy dates."""
    n = promotion.TIE_SESSIONS
    bad = shares.ge(promotion.TIE_LIMIT)
    good = shares.lt(promotion.TIE_LIMIT)
    blocked = pd.Series(np.nan, index=shares.index)
    blocked.loc[bad.rolling(n).sum().eq(n)] = 1.
    blocked.loc[good.rolling(n).sum().eq(n)] = 0.
    return blocked.ffill().eq(1)


def combine(rows: pd.DataFrame, mode: str = "guarded", history: pd.DataFrame | None = None,
            *, knn_weight: float = .68) -> pd.DataFrame:
    """Fuse one batch of complete cross-sections. History contains only earlier daily tie statistics."""
    if (mode not in MODES or not 0 <= knn_weight <= 1 or rows.empty or rows[KEYS].isna().any(axis=None)
            or rows.duplicated(KEYS).any() or not pd.api.types.is_datetime64_any_dtype(rows.date)):
        raise ValueError("趋势策略、权重或股票日无效。")
    if mode == "continuous" and not {"knn_method", "knn_confidence"}.issubset(rows):
        raise ValueError("连续趋势模型缺少近邻证据。")
    prior = None
    if history is not None and not history.empty:
        prior = history[["date", *SHARES]].drop_duplicates().sort_values("date").set_index("date")
        if (not prior.index.is_unique or prior.index.hasnans or prior.index.max() >= rows.date.min()
                or any(not prior[c].dropna().between(0, 1).all() for c in SHARES)):
            raise ValueError("趋势质量历史含未来、重复或无效记录。")
    out = rows.copy()
    eligible = (rows.supertrend_eligible.eq(True).fillna(False) if "supertrend_eligible" in rows
                else rows[RANKS].notna().any(axis=1))
    out["trend_pool_size"] = eligible.groupby(rows.date).transform("sum")
    active, disabled = [], []
    for col, share in zip(RANKS, SHARES, strict=True):
        rank = rows[col].where(eligible)
        if not rank.dropna().between(0, 1).all():
            raise ValueError("趋势排名分超出有效区间。")
        out["trend_" + col] = rank
        ties = rank.groupby([rows.date, rank]).transform("size")
        if col == "knn_rank":
            out["trend_knn_tie_count"] = ties
        count = rank.groupby(rows.date).count()
        daily = ties.groupby(rows.date).max() / count.where(count.gt(0))
        out[share] = rows.date.map(daily)
        all_days = pd.concat([prior[share], daily]) if prior is not None else daily
        blocked = rows.date.map(_disabled(all_days))
        disabled.append(blocked)
        active.append(rank.notna() & ~blocked & rows.date.map(count).ge(2))
    for col in PROOF:
        if col in rows:
            out["trend_" + col] = rows[col].where(eligible)
    method = rows.get("knn_method", pd.Series("unknown", index=rows.index)).fillna("unknown")
    out["trend_knn_method"] = method.where(eligible, "excluded")
    out["trend_knn_reason"] = rows.get("knn_reason", method).where(eligible, "excluded")
    k, m = out.trend_knn_rank, out.trend_multimodal_rank
    if mode == "legacy":
        # Reproduce the signed release, including missing values and exact floating-point constants.
        out["trend"] = .68 * k + .32 * m
        out["trend_knn_weight"] = np.where(out.trend.notna(), .68, 0.)
        out["trend_multimodal_weight"] = np.where(out.trend.notna(), .32, 0.)
    else:
        ok, valid = active
        if mode == "continuous" or "knn_method" in rows:
            ok &= method.eq("neighbor")
        if mode in ("off", "multi"):
            ok = ok & False
        if mode == "off":
            valid = valid & False
        confidence = rows.get("knn_confidence", pd.Series(1., index=rows.index)).fillna(0).clip(0, 1)
        knn = knn_weight * ok * confidence * (1 - out.trend_knn_tie_share.fillna(1))
        multi = (1 - knn_weight) * valid * (1 - out.trend_multimodal_tie_share.fillna(1))
        total = knn + multi
        out["trend_knn_weight"] = knn.div(total.where(total.gt(0))).fillna(0)
        out["trend_multimodal_weight"] = multi.div(total.where(total.gt(0))).fillna(0)
        out["trend"] = (k.fillna(0) * out.trend_knn_weight +
                        m.fillna(0) * out.trend_multimodal_weight).where(total.gt(0))
    out["trend_mode"] = mode
    out["trend_reason"] = np.select(
        [~eligible, np.full(len(rows), mode == "off"), out.trend.isna(),
         disabled[0] & out.trend_knn_weight.eq(0), disabled[1] & out.trend_multimodal_weight.eq(0),
         out.trend_knn_weight.eq(0), out.trend_multimodal_weight.eq(0)],
        ["excluded", "off", "both_unavailable", "knn_degraded", "multi_degraded", "multi_only", "knn_only"],
        default="assisted")
    return out
