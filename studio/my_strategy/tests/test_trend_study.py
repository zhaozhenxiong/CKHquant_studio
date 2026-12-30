import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import trend_disclosed as disclosed, trend_study as study


def trials():
    result = {}
    for i, mode in enumerate(study.MODES):
        metrics = {k: float(i + 1) for k in study.promotion.WEIGHTS}
        metrics.update(drawdown=-.1, turnover=.2, net_return=.1 + i / 100)
        result[mode] = {"folds": list(study.DEV),
                        "quality": {"knn_rank": {"passed": True}, "multimodal_rank": {"passed": True}},
                        "fused": {"rank_ic": .01 * (i + 1), "ic_days": 25, "label_count": 500},
                        "real_neighbors": 1., "median_tie": .01, "double": {"metrics": metrics}}
    return result


def test_no_old_or_degraded_model_can_win_and_no_peeking_at_third_fold():
    rows = trials()
    rows["continuous"]["fused"]["rank_ic"] = .2
    rows["legacy"]["double"]["metrics"]["net_return"] = 100.
    rows["guarded"]["quality"]["knn_rank"]["passed"] = False
    rows["continuous"]["real_neighbors"] = .89
    result = study.select(rows)
    assert result["mode"] in {"multi", "off"}
    assert set(result["blocked"]) == {"legacy", "guarded", "continuous"}
    rows["multi"]["quality"]["multimodal_rank"]["passed"] = False
    assert study.select(rows)["mode"] == "off"
    rows["off"]["folds"].append("oos_3")
    with pytest.raises(ValueError):
        study.select(rows)


def test_incremental_value_and_common_sample_required():
    rows = trials()
    rows["continuous"]["fused"]["rank_ic"] = rows["off"]["fused"]["rank_ic"]
    assert "continuous" in study.select(rows)["blocked"]
    rows["continuous"]["fused"]["rank_ic"] += .001
    assert "continuous" not in study.select(rows)["blocked"]
    rows["continuous"]["fused"]["label_count"] -= 1
    with pytest.raises(ValueError):
        study.select(rows)


def test_tie_and_neighbor_evidence_are_distinct():
    dates = pd.bdate_range("2025-02-03", periods=5)
    inputs = pd.DataFrame({"date": dates.repeat(20), "stock": np.tile(np.arange(20), 5)})
    inputs["knn_rank"] = .5
    inputs["multimodal_rank"] = (inputs.stock + 1) / 20
    inputs["knn_method"] = "neighbor"
    result = study.quality(inputs, dates)
    assert result["real_neighbors"] == 1.
    assert result["median_tie"] == 1.
    assert not result["quality"]["knn_rank"]["passed"]
    unknown = study.quality(inputs.drop(columns="knn_method"), dates)
    assert unknown["real_neighbors"] is None
    partial = study.quality(inputs.iloc[20:], dates)
    assert not partial["quality"]["knn_rank"]["passed"]


def test_disclosed_training_is_frozen_before_first_day_even_as_labels_mature():
    dates = pd.bdate_range("2025-03-03", periods=6)
    stocks = pd.DataFrame({"date": dates[2:], "stock": "x", "fold": "oos_3"})
    panel = pd.DataFrame({"date": dates, "stock": "x", "target": np.arange(6),
                          "label_end": dates + pd.offsets.BDay(1)})
    for name in study.v2_experts.LOCAL:
        panel[name] = 1.
    window = {"sessions": 4, "start": dates[2], "end": dates[-1]}
    frame, train, queries = disclosed._queries(stocks, panel, window)
    assert train.target.notna().sum() == 1
    assert train.loc[train.target.notna(), "label_end"].max() < dates[2]
    assert not {"target", "label_end"}.intersection(queries.columns)
    assert len(frame) == 4 and frame.target.notna().sum() == 2
    with pytest.raises(ValueError):
        disclosed._queries(stocks.iloc[1:], panel, window)
    with pytest.raises(ValueError):
        disclosed._queries(stocks, panel.drop(3), window)


def test_code_hashes_include_both_state_features_and_validation():
    hashes = study.implementation()
    assert "research_workbench/trend_continuous.py" in hashes
    assert "validation/trend_continuous.py" in hashes


def test_missing_real_neighbor_evidence_cannot_pass_guard_by_low_tie_alone():
    rows = trials()
    rows["guarded"]["real_neighbors"] = 0.
    rows["continuous"]["real_neighbors"] = None
    assert set(study.select(rows)["blocked"]) == {"guarded", "continuous", "legacy"}
