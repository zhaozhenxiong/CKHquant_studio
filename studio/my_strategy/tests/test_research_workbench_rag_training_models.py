"""Regression tests for causal windows and matched RAG model comparisons."""

import numpy as np
import pandas as pd

from my_strategy.research_workbench import rag_training_models as training
from my_strategy.research_workbench.runner import Window


def test_fold_purges_labels_crossing_stage_boundaries_and_keeps_pending_evaluation() -> None:
    sessions = pd.bdate_range("2024-01-01", periods=60)
    frame = pd.DataFrame({"date": sessions, "signal_eligible": True, "target": 0.01})
    frame["label_end"] = frame["date"].shift(-6)
    frame.loc[frame["label_end"].isna(), "target"] = np.nan
    window = Window("fixture", sessions[0], sessions[15], sessions[27], sessions[39:])
    train, valid, calibration, evaluation = training._fold_rows(frame, window)
    assert train["label_end"].max() < valid["date"].min()
    assert valid["label_end"].max() < calibration["date"].min()
    assert calibration["label_end"].max() < evaluation["date"].min()
    assert evaluation["target"].isna().sum() == 6
    assert list(evaluation["date"]) == list(window.evaluate)


def test_missing_retrieval_rows_reuse_exact_structure_quantiles() -> None:
    values = np.array([
        [0.0, 0.1, 0.2], [0.0, 1.0, 2.0], [0.2, 0.3, 0.4], [2.0, 3.0, 4.0],
    ])
    fallback = np.array([[-0.3, 0.13, 0.5], [-0.2, 0.52, 0.7]])
    target = np.array([0.1, 9.0])
    calibrated, info, used = training._calibrate_rag(values, target, np.array([True, False, True, False]), fallback)
    np.testing.assert_allclose(calibrated[0], [0.3, 0.3, 0.3])
    np.testing.assert_array_equal(calibrated[1], fallback[1])
    np.testing.assert_array_equal(used, [True, False])
    assert info["rows"] == 1
    no_cal, metadata, no_cal_used = training._calibrate_rag(values, target, np.array([False, False, True, False]), fallback)
    np.testing.assert_array_equal(no_cal, fallback)
    assert not no_cal_used.any()
    assert metadata["method"] == "structure_only"


def test_rank_ic_is_trading_day_weighted() -> None:
    data = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-05"] * 3 + ["2026-01-06"] * 3 + ["2026-01-07"]),
        "target": [1, 2, 3, 1, 2, 3, np.nan], "q50": [1, 2, 3, 3, 2, 1, 1],
    })
    data["q10"] = data["q50"] - 1
    data["q90"] = data["q50"] + 1
    scored = training._score(data)
    assert scored["rank_ic_days"] == 2
    assert scored["mean_daily_spearman_rank_ic"] == 0.0
    assert scored["rows"] == 6
    assert scored["all_signal_rows"] == 7
