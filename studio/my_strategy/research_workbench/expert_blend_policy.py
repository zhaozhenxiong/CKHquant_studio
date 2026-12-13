"""Versioned decision-rank policy for hybrid weight research."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


BLEND_WEIGHT = "blend_weight"
BASELINE_KNN_WEIGHT_PCT = 60
BLEND_WEIGHT_RANGE = tuple(range(40, 86))
BLEND_WEIGHT_DEFAULT_TRIALS = 24


@dataclass(frozen=True)
class BlendPolicy:
    """Apply fixed weights to two same-day percentile ranks with KNN eligibility."""

    knn_weight_pct: int = BASELINE_KNN_WEIGHT_PCT

    def __post_init__(self) -> None:
        if type(self.knn_weight_pct) is not int or not 1 <= self.knn_weight_pct <= 100:
            raise ValueError("KNN 权重应为 1 至 100 的整数百分比。")

    @property
    def weights(self) -> dict[str, int]:
        return {"knn_weight_pct": self.knn_weight_pct, "multimodal_weight_pct": 100 - self.knn_weight_pct}

    def identity(self) -> dict:
        return {"schema": "khquant_hybrid_weight_policy_v1", **self.weights,
                "rank": "same_date_finite_scores_method_average_pct_true",
                "eligibility": "requires_valid_knn_rank",
                "fallback": "knn_only_if_multimodal_rank_invalid",
                "score_basis": "decision_rank"}

    def score(self, knn_rank: pd.Series, multimodal_rank: pd.Series) -> pd.Series:
        if not knn_rank.index.equals(multimodal_rank.index) or not knn_rank.index.is_unique:
            raise ValueError("混合排名需要唯一且完全对齐的股票日索引。")
        knn = knn_rank.to_numpy(dtype=float, na_value=np.nan)
        multi = multimodal_rank.to_numpy(dtype=float, na_value=np.nan)
        knn_valid = np.isfinite(knn) & (knn > 0) & (knn <= 1)
        both = knn_valid & np.isfinite(multi) & (multi > 0) & (multi <= 1)
        values = np.where(knn_valid, knn, np.nan)
        values[both] = (self.knn_weight_pct / 100 * knn[both]
                        + (100 - self.knn_weight_pct) / 100 * multi[both])
        return pd.Series(values, index=knn_rank.index, name=knn_rank.name)


def score_ranks(knn_rank: pd.Series, multimodal_rank: pd.Series, *,
                knn_weight_pct: int = BASELINE_KNN_WEIGHT_PCT) -> pd.Series:
    return BlendPolicy(knn_weight_pct).score(knn_rank, multimodal_rank)
