"""The fixed trend sensitivity experiment is diagnostics-only and excludes the sealed period."""

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import trend_sensitivity as study


def _development():
    dates = pd.bdate_range("2025-03-03", periods=6)
    scores = np.tile(np.arange(1, 21) / 20, len(dates))
    frame = pd.DataFrame({"date": np.repeat(dates, 20), "stock": np.tile(np.arange(20), len(dates)),
                          "fold": np.repeat(study.DEV, 60), "knn_rank": scores, "knn_v2": 1 - scores,
                          "knn_method": "neighbor", "target": scores, "label_end": np.repeat(dates, 20)})
    windows = {fold: {"start": str(day[0].date()), "end": str(day[-1].date()), "sessions": 3}
               for fold, day in zip(study.DEV, (dates[:3], dates[3:]), strict=True)}
    return frame, windows


def test_grid_changes_one_parameter_at_a_time():
    assert study.VARIANTS["reference"] == {"window": 250, "k": 24, "weighting": "distance"}
    assert {x["window"] for x in study.VARIANTS.values()} == {None, 120, 250}
    assert {x["k"] for x in study.VARIANTS.values()} == {12, 24, 48}
    assert {x["weighting"] for x in study.VARIANTS.values()} == {"uniform", "distance"}
    for name, candidate in study.VARIANTS.items():
        assert sum(candidate[k] != v for k, v in study.BASE.items()) == int(name != "reference")


def test_detector_rejects_holdout_overlap_late_labels_and_duplicate_keys():
    frame, windows = _development()
    study._check_scope(frame, windows)
    with pytest.raises(ValueError, match="开发折"):
        study._check_scope(frame.assign(label_end=frame.date.max()), windows)
    with pytest.raises(ValueError, match="开发折"):
        study._check_scope(frame.assign(fold="oos_3"), windows)
    with pytest.raises(ValueError, match="股票日"):
        study._check_scope(pd.concat([frame, frame.head(1)]), windows)


def test_top_group_does_not_promote_past_a_missing_label_or_break_a_cutoff_tie():
    frame, _ = _development()
    data = study._metrics(frame)
    assert data["rank_ic"] == pytest.approx(1)
    assert data["rank_corr"] == pytest.approx(-1)
    assert data["top10"] == pytest.approx(.775)
    assert data["top10_minus_pool"] == pytest.approx(.25)
    assert data["median_tie"] == pytest.approx(.05)
    assert data["quintiles"] == pytest.approx([.125, .325, .525, .725, .925])
    frame.loc[frame.stock.eq(19), "target"] = np.nan
    frame.loc[frame.stock.eq(9), "knn_rank"] = .55
    partial = study._metrics(frame)
    assert partial["top10_missing"] == 6
    assert partial["top10"] == pytest.approx(.725)
    assert partial["label_count"] == 114
