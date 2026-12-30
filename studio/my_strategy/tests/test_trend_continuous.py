"""Continuous trend distances must not depend on a crossing, future label or replay chunk."""

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench.trend_continuous import predict


def _data():
    days = pd.bdate_range("2025-01-02", periods=16)
    rng = np.random.default_rng(19)
    frame = pd.DataFrame({"date": np.repeat(days[:-6], 64), "label_end": np.repeat(days[6:], 64),
                          "stock": np.tile(np.arange(64), 10), "st_direction": 1})
    for field in ("st_distance", "atr_pct", "volatility_20d", "volume_change_5d", "return_1d",
                  "return_5d", "range_pct", "intraday_return", "breadth", "open_gap", "target"):
        frame[field] = rng.uniform(.01, .05, len(frame))
    return frame, frame[frame.date >= days[7]].copy()


def test_continuous_knn_is_not_crossing_gated_and_never_reads_an_unmatured_label():
    panel, query = _data()
    before = predict(panel, query)
    assert before.knn_method.eq("neighbor").all()
    assert before.knn_neighbor_count.eq(24).all()
    assert before.knn_confidence.between(0, 1).all()
    assert before.knn_rank.nunique() >= 58
    assert before.max_label_end.lt(before.date).all()
    assert before.groupby("date").knn_sample_count.first().tolist() == [64, 128, 192]
    panel.loc[panel.label_end.ge(query.date.min()), "target"] *= -200
    query.loc[query.date.gt(query.date.min()), "st_distance"] *= -20
    pd.testing.assert_frame_equal(before.head(64), predict(panel, query).head(64))


def test_frozen_and_daily_incremental_predictions_are_identical():
    panel, query = _data()
    first = query.date.min()
    frozen = predict(panel.sample(frac=1, random_state=12), query, fit_before=first)
    daily = pd.concat([predict(panel[panel.label_end < first], day)
                       for _, day in query.groupby("date")], ignore_index=True)
    assert frozen.knn_sample_count.eq(64).all()
    pd.testing.assert_frame_equal(frozen, daily)


def test_excluded_rows_missing_inputs_and_insufficient_neighbors():
    panel, query = _data()
    query.iloc[0, query.columns.get_loc("st_direction")] = -1
    query.iloc[1, query.columns.get_loc("return_5d")] = np.nan
    out = predict(panel, query, k=65)
    assert out.knn_reason.iloc[:3].tolist() == ["supertrend_excluded", "missing_features", "insufficient_history"]
    assert out.iloc[:64].knn_rank.isna().all()
    assert out.iloc[64:].knn_rank.notna().all()
    assert predict(panel.assign(st_direction=-1), query).knn_rank.isna().all()


def test_weighted_neighbors_respect_equal_labels_and_optional_trend_mask():
    panel, query = _data()
    panel["supertrend_eligible"] = panel.stock % 2 == 0
    query["supertrend_eligible"] = query.stock % 2 == 0
    panel["target"] = .1
    out = predict(panel, query, window=1, k=12, weighting="uniform")
    assert out.loc[out.stock % 2 == 0, "knn_sample_count"].eq(32).all()
    assert out.knn_rank.nunique() == 1
    assert out.loc[out.stock % 2 == 1, "knn_rank"].isna().all()


def test_ambiguous_training_contract_is_rejected():
    panel, query = _data()
    with pytest.raises(ValueError, match="股票日"):
        predict(pd.concat([panel, panel.head(1)]), query)
    with pytest.raises(ValueError, match="标签"):
        predict(panel.assign(label_end=panel.date), query)
    with pytest.raises(ValueError, match="规则"):
        predict(panel, query.assign(supertrend_eligible=True))
    for options in ({"window": 0}, {"k": True}, {"weighting": "random"}):
        with pytest.raises(ValueError):
            predict(panel, query, **options)
