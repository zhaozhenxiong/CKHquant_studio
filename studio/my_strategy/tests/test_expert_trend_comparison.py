from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import expert_trend_comparison as comparison


def test_same_pool_recalculates_ranks_from_sealed_component_quantiles():
    scores = pd.DataFrame({"date": ["2025-03-03"] * 4 + ["2025-03-04"] * 2,
                           "knn_q50": [1.0, 3.0, 2.0, 4.0, 8.0, 7.0],
                           "multimodal_q50": [3.0, 1.0, 2.0, np.nan, 6.0, 5.0],
                           "knn_rank": [0.25, 0.75, 0.5, 1.0, 1.0, np.nan],
                           "multimodal_rank": [1.0, 1 / 3, 2 / 3, np.nan, 1.0, 0.5]})
    eligible = pd.Series([True, False, True, True, True, True])
    actual = comparison._rerank(scores, eligible, 68)
    assert actual.tolist() == pytest.approx([0.68 / 3 + 0.32, np.nan, 0.68 * 2 / 3 + 0.16, 1.0, 1.0, np.nan], nan_ok=True)


def test_training_gate_requires_complete_matched_folds_held_back_repeat_and_drawdown():
    def outcomes(delta, drawdown_delta=0):
        return {"same_pool": {"metrics": {"total_return": 0.03, "excess_return": 0.02, "max_drawdown": -0.10}},
                "conditioned": {"metrics": {"total_return": 0.03 + delta, "excess_return": 0.02 + delta,
                                            "max_drawdown": -0.10 + drawdown_delta}}}

    development = {f"oos_{fold}": {"strategies": outcomes(diff)} for fold, diff in enumerate((0.02, -0.01, 0.01), 1)}
    double = {"combined": outcomes(0.02), "folds": development, "paired": comparison._paired(development, outcomes(0.02))}
    assert comparison._gate(double, complete_development=True)["development_passed"]
    assert not comparison._gate(double, complete_development=True)["advance_to_joint_tuning"]
    development["historical_replay"] = {"strategies": outcomes(0.015)}
    assert comparison._gate(double, complete_development=True)["advance_to_joint_tuning"]
    assert not comparison._gate(double, complete_development=False)["advance_to_joint_tuning"]
    development["historical_replay"] = {"strategies": outcomes(0.015, -0.03)}
    assert not comparison._gate(double, complete_development=True)["advance_to_joint_tuning"]


def test_matching_requires_same_trade_evidence_and_upward_score_eligibility(monkeypatch):
    sessions = pd.bdate_range("2025-03-03", periods=2)
    base = pd.DataFrame({"date": sessions, "stock": ["600000.SH"] * 2, "trade_open": [11.0, 12.0]})
    old_scores = base[comparison.KEYS].assign(score=[0.7, 0.5])
    trained_scores = old_scores.assign(score=[0.6, np.nan])
    benchmark = pd.Series([0.0, 0.01], index=sessions)
    market = base[comparison.KEYS].assign(market_status="tradable", source="test")
    roster = pd.DataFrame({"delist_date": [pd.NaT]}, index=["600000.SH"])
    timeline = SimpleNamespace(requested=sessions)
    incumbent = SimpleNamespace(timeline=timeline, roster=roster)
    candidate = SimpleNamespace(timeline=timeline, roster=roster)
    trained_frame = base.assign(conditioned_st_direction=[1, -1])
    monkeypatch.setattr(comparison.personal, "_common_tape", lambda item: (
        (base, market, sessions, benchmark, old_scores) if item is incumbent else
        (trained_frame, market, sessions, benchmark, trained_scores)))
    assert comparison._matched_tapes(incumbent, candidate)[-1].tolist() == [True, False]
    trained_frame.loc[1, "trade_open"] = 13.0
    with pytest.raises(ValueError, match="共同价格"):
        comparison._matched_tapes(incumbent, candidate)
    trained_frame.loc[1, "trade_open"] = 12.0
    trained_scores.loc[1, "score"] = 0.6
    with pytest.raises(ValueError, match="候选池之外"):
        comparison._matched_tapes(incumbent, candidate)
