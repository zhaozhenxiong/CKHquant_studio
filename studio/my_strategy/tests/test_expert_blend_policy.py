import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench.expert_blend_policy import BlendPolicy, score_ranks
from my_strategy.research_workbench.expert_hybrid_study import _blend_predictions


def test_blend_policy_reproduces_baseline_and_preserves_eligibility():
    knn = pd.DataFrame({"date": ["2026-11-20"] * 4, "q10": [0.0, 0.0, 0.0, 0.0],
                        "q50": [1.0, 2.0, 1.0, np.nan], "q90": [3.0, 3.0, 3.0, 3.0]})
    multi = pd.DataFrame({"date": ["2026-11-20"] * 4, "q10": [0.0, 0.0, 0.0, 0.0],
                          "q50": [0.5, 2.0, 1.5, 3.0], "q90": [3.0, 1.0, 3.0, 4.0]})
    baseline = _blend_predictions(knn, multi)
    left, right = baseline["knn_rank"], baseline["multimodal_rank"]

    pd.testing.assert_series_equal(score_ranks(left, right), baseline["hybrid_score"],
                                   check_exact=True, check_names=False)

    policy = BlendPolicy(75)
    actual = policy.score(left, right)
    assert actual.iloc[0] == 0.75 * left.iloc[0] + 0.25 * right.iloc[0]
    assert actual.iloc[1] == left.iloc[1]
    assert np.isnan(actual.iloc[3])
    assert policy.identity()["score_basis"] == "decision_rank"
    assert policy.weights == {"knn_weight_pct": 75, "multimodal_weight_pct": 25}


def test_blend_policy_requires_unique_aligned_ranks():
    values = pd.Series([0.5, 1.0], index=["a", "b"])
    with pytest.raises(ValueError, match="完全对齐"):
        score_ranks(values, values.iloc[::-1])
    duplicate = pd.Series([0.5, 1.0], index=["a", "a"])
    with pytest.raises(ValueError, match="唯一"):
        score_ranks(duplicate, duplicate)
    with pytest.raises(ValueError, match="整数百分比"):
        BlendPolicy(True)
