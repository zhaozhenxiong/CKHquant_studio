import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench.expert_trend_knn_confidence import PROOF_COLUMNS, confidence_score


def scoring_rows():
    knn = pd.Series([0.8, 0.8, 0.8, 0.8, np.nan])
    multi = pd.Series([0.3, 0.3, 0.3, np.nan, np.nan])
    proof = pd.DataFrame([
        ("neighbor", 12, 0.1, 0.25), ("neighbor", 12, 0.2, 1.0),
        ("conditional_fallback", 0, np.nan, np.nan), ("conditional_fallback", 0, np.nan, np.nan),
        ("supertrend_excluded", 0, np.nan, np.nan),
    ], columns=PROOF_COLUMNS)
    return knn, multi, proof


def test_confidence_weights_decay_on_distance_and_explicitly_handle_fallback():
    knn, multi, proof = scoring_rows()
    score, weights = confidence_score(knn, multi, proof, knn_weight_pct=68, distance_scale=1., fallback_strength=.25)
    np.testing.assert_allclose(weights, [0.544, 0.34, 0.17, 1., 0.])
    np.testing.assert_allclose(score, [0.572, 0.47, 0.385, 0.8, np.nan], equal_nan=True)
    for endpoint, expected in ((0, multi), (100, knn)):
        result, _ = confidence_score(knn, multi, proof, knn_weight_pct=endpoint)
        np.testing.assert_allclose(result, expected, equal_nan=True)


def test_confidence_rejects_absent_or_inconsistent_archived_proof():
    knn, multi, proof = scoring_rows()
    with pytest.raises(ValueError, match="缺少封存"):
        confidence_score(knn, multi, proof.drop(columns="knn_mean_distance"), knn_weight_pct=68)
    with pytest.raises(ValueError, match="证据不一致"):
        confidence_score(knn, multi, proof.assign(knn_neighbor_count=12), knn_weight_pct=68)
