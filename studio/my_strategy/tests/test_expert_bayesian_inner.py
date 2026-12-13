from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import expert_bayesian_inner as inner


def _scores(dates, labels):
    values = pd.DataFrame({"date": pd.to_datetime(dates), "label_end": pd.to_datetime(labels),
                           "stock": ["600001.SH", "600002.SH", "600003.SH"], "target": [0.03, 0.03, 9.0]})
    for name, adjustment in zip(inner.QUANTILES, (-0.01, 0, 0.01), strict=True):
        values[name] = [0.02, 0.06, 0.10] + np.array(adjustment)
        values[f"domestic_gpu_{name}"] = 0.03 + adjustment
        values[f"overseas_gpu_{name}"] = [1.0, 1.0, 9.0] + np.array(adjustment)
    return values


def test_selects_weights_without_immature_first_block_or_second_block_targets():
    first = _scores(["2025-01-02"] * 3, ["2025-01-06", "2025-01-07", "2025-01-09"])
    second = _scores(["2025-01-08", "2025-01-10", "2025-01-10"], ["2025-01-09", "2025-01-13", "2025-01-13"])
    train = pd.DataFrame({"label_end": pd.to_datetime(["2025-01-07"])})
    candidates = [{"domestic_gpu": 1.0}, {"overseas_gpu": 1.0}]
    second_start, outer_start = pd.Timestamp("2025-01-08"), pd.Timestamp("2025-01-17")
    result, fit = inner._fit_and_score(first, second, candidates, train, second_start, outer_start, "2025-01-07")
    assert fit["weights"] == {"domestic_gpu": 1.0}
    assert fit["selection_rows"] == 2 and fit["immature_label_rows"] == 1
    assert fit["selection_last_label"] == "2025-01-07"
    assert "input_available_at" not in result.columns
    assert result["training_max_label_date_upper_bound"].dt.strftime("%Y-%m-%d").tolist() == [
        "2025-01-07", "2025-01-09", "2025-01-09",
    ]
    assert result["training_max_label_date_upper_bound"].lt(result["date"]).all()
    changed = first.assign(target=[0.03, 0.03, -9.0])
    repeated, repeated_fit = inner._fit_and_score(changed, second.assign(target=1000), candidates, train,
                                                  second_start, outer_start, "2025-01-07")
    pd.testing.assert_frame_equal(result, repeated)
    assert fit == repeated_fit
    with pytest.raises(ValueError, match="时点相交"):
        inner._fit_and_score(first, second, candidates, train, second_start, pd.Timestamp("2025-01-13"), "2025-01-07")


def test_reconstruct_block_pins_original_cohort_targets_and_strict_training_cutoff(monkeypatch):
    frame = pd.DataFrame({"stock": ["600001.SH"] * 3,
                          "date": pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-08"]),
                          "label_end": pd.to_datetime(["2025-01-07", "2025-01-08", "2025-01-09"]),
                          "target": [0.04, 0.03, 0.08]})
    native = frame.iloc[[2]].copy().reset_index(drop=True)
    boundary = {"trained": inner.models._sample_evidence(frame.iloc[[0]]),
                "out_of_fold": inner.models._sample_evidence(native)}

    def model(train, rows, **settings):
        assert train.index.tolist() == [0] and rows.index.tolist() == [2]
        assert settings == {"names": (inner.hybrid.KNN_ARM,), "knn_device": "cpu", "knn_query_chunk": 256}
        return {inner.hybrid.KNN_ARM: SimpleNamespace(quantiles=np.array([[0.02, 0.04, 0.10]]), evidence={"verified": True})}

    monkeypatch.setattr(inner.signal_experts, "forecast_experts", model)
    scores, fitted, evidence = inner._reconstruct_block(frame, native, boundary, 256)
    assert scores["q50"].tolist() == [0.04] and evidence["verified"] is True
    assert fitted["label_end"].max() < native["date"].min()
    with pytest.raises(ValueError, match="target"):
        inner._reconstruct_block(frame, native.assign(target=-0.08), boundary, 256)
