"""Causal KNN distance evidence and optional research-only rank weighting."""

from __future__ import annotations

from math import isfinite

import numpy as np
import pandas as pd


PROOF_SCHEMA = "khquant_knn_neighbor_provenance_v1"
PROOF_COLUMNS = ("knn_method", "knn_neighbor_count", "knn_nearest_distance", "knn_mean_distance")


def confidence_score(knn_rank: pd.Series, multimodal_rank: pd.Series, proof: pd.DataFrame, *,
                     knn_weight_pct: int, distance_scale: float = 1.0,
                     fallback_strength: float = 0.0) -> tuple[pd.Series, pd.Series]:
    """Return decision scores and effective KNN weights from signal-day evidence.

    The base KNN share is scaled by inverse mean neighbor distance or a fixed
    strength for conditional-quantile fallback. The residual share goes to
    multimodal when both experts have a rank. A single-expert endpoint uses
    only that expert. This operation accepts neither labels nor returns.
    """
    if type(knn_weight_pct) is not int or not 0 <= knn_weight_pct <= 100:
        raise ValueError("KNN 权重须为 0 至 100 的整数百分比。")
    if (type(distance_scale) not in (int, float) or not isfinite(distance_scale) or distance_scale <= 0
            or type(fallback_strength) not in (int, float) or not 0 <= fallback_strength <= 1):
        raise ValueError("KNN 距离尺度须为有限正数，条件分位数强度须在 0 至 1。")
    index = knn_rank.index
    if not index.is_unique or not index.equals(multimodal_rank.index) or not index.equals(proof.index):
        raise ValueError("KNN 置信度需要唯一且对齐的股票日证据。")
    if not set(PROOF_COLUMNS).issubset(proof.columns):
        raise ValueError("缺少封存的 KNN 邻居距离或得分来源，无法使用距离加权。")

    knn = knn_rank.to_numpy(dtype=float, na_value=np.nan)
    multi = multimodal_rank.to_numpy(dtype=float, na_value=np.nan)
    knn_valid = np.isfinite(knn) & (knn > 0) & (knn <= 1)
    multi_valid = np.isfinite(multi) & (multi > 0) & (multi <= 1)
    methods = proof["knn_method"]
    neighbor = methods.eq("neighbor").fillna(False).to_numpy(dtype=bool)
    fallback = methods.eq("conditional_fallback").fillna(False).to_numpy(dtype=bool)
    excluded = methods.eq("supertrend_excluded").fillna(False).to_numpy(dtype=bool)
    eligible = neighbor | fallback
    known = eligible | excluded
    counts, nearest, mean = (proof[name].to_numpy(dtype=float, na_value=np.nan) for name in PROOF_COLUMNS[1:])
    valid_neighbor = np.isfinite(counts) & (counts >= 1) & (np.floor(counts) == counts)
    valid_neighbor &= (np.isfinite(nearest) & np.isfinite(mean) & (nearest >= 0) & (mean >= 0)
                       & ((mean >= nearest) | np.isclose(mean, nearest, rtol=1e-12, atol=1e-12)))
    valid_no_neighbor = (counts == 0) & np.isnan(nearest) & np.isnan(mean)
    if ((neighbor & ~valid_neighbor).any() or ((fallback | excluded) & ~valid_no_neighbor).any()
            or (methods.notna().to_numpy() & ~known).any() or ((knn_valid | multi_valid) & ~eligible).any()):
        raise ValueError("KNN 邻居距离、得分来源和趋势排除证据不一致。")

    score = np.full(len(index), np.nan)
    effective = np.zeros(len(index), dtype=float)
    if knn_weight_pct == 0:
        score[multi_valid] = multi[multi_valid]
    elif knn_weight_pct == 100:
        score[knn_valid], effective[knn_valid] = knn[knn_valid], 1.0
    else:
        both = knn_valid & multi_valid
        knn_only = knn_valid & ~multi_valid
        strength = np.full(len(index), fallback_strength, dtype=float)
        strength[neighbor] = distance_scale / (distance_scale + mean[neighbor])
        effective[both] = knn_weight_pct / 100 * strength[both]
        effective[knn_only] = 1.0
        score[both] = effective[both] * knn[both] + (1 - effective[both]) * multi[both]
        score[knn_only] = knn[knn_only]
    return pd.Series(score, index=index, name="score"), pd.Series(effective, index=index, name="effective_knn_weight")
