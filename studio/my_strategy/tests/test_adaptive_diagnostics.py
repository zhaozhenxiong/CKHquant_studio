import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import adaptive_diagnostics as diag


def _inputs(n=100):
    dates = pd.bdate_range("2024-01-02", periods=38)
    ids = np.tile(np.arange(n), len(dates))
    panel = pd.DataFrame(
        {
            "date": dates.repeat(n),
            "stock": ids.astype(str),
            "state": "震荡",
            "industry": np.where(ids >= n - 20, "B", "A"),
        }
    )
    panel["fold"] = np.where(panel.date < dates[19], "oos_1", "oos_2")
    x = ids / n
    for name in diag.SOURCES:
        panel[name] = x
    for h in diag.HORIZONS:
        end = panel.groupby("fold", sort=False).date.shift(-n * (h + 1))
        panel[f"end{h}"] = end
        panel[f"y{h}"] = np.where(end.isna(), np.nan, x if h == 5 else -x)
    scores = pd.DataFrame({"A0": x, "A1": 1 - x, "A3": np.where(ids % 2, x, np.nan), "Ridge": 0.5})
    return panel, scores


def test_two_fold_rank_quality_coverage_and_paired_ablation_are_json_safe():
    panel, scores = _inputs()
    saved = panel.copy()
    report = diag.analyze(panel, scores)
    json.dumps(report, allow_nan=False)
    pd.testing.assert_frame_equal(panel, saved)
    assert report["diagnostics_only"]
    for fold in report["folds"].values():
        signals = fold["signals"]
        s = signals["A0"]
        assert s["coverage"] == 1 and s["active_days"] == 19
        assert s["correlation"]["A1"] == pytest.approx(-1.0)
        assert s["industry"]["top"]["B"] == pytest.approx(1.0)
        assert signals["A3"]["coverage"] == 0.5
        assert signals["Ridge"]["horizons"]["5"]["rank_ic"] is None
        for key, k, days in (("5", 1, 13), ("14", -1, 4)):
            stats = s["horizons"][key]
            assert stats["rank_ic"] == pytest.approx(k)
            assert stats["icir"] is None
            assert stats["spread"] == pytest.approx(k * 0.8)
            assert stats["label_coverage"] == pytest.approx(days / 19)
            assert stats["spread_days"] == days
            assert fold["ablation"]["f_volume"][key]["rank_ic_delta"] == pytest.approx(0.0)


def test_missing_exit_is_not_refilled_and_partial_estimate_is_separate():
    panel, scores = _inputs()
    panel.loc[99, "y5"] = np.nan
    panel.loc[panel.stock.eq("99"), "industry"] = None
    signal = diag.analyze(panel, scores)["folds"]["oos_1"]["signals"]["A0"]
    stats = signal["horizons"]["5"]
    assert stats["spread_days"] == 12 and stats["observed_days"] == 13
    assert stats["observed_spread"] == pytest.approx((12 * 0.8 + 0.795) / 13)
    assert signal["industry"]["unknown"] == pytest.approx(0.05)


def test_equal_ties_at_boundary_and_tiny_or_missing_sections_abstain():
    x = np.array([[0.1], [0.3], [0.3], [0.8]])
    group = diag._group(x, np.sort(x, axis=0), np.array([4]), np.array([2]), top=True)
    np.testing.assert_allclose(group[:, 0], [0.0, 0.25, 0.25, 0.5])
    panel, scores = _inputs(4)
    result = diag.analyze(panel, scores.assign(A3=np.nan))["folds"]["oos_2"]["signals"]
    assert result["A3"]["coverage"] == 0.0
    assert result["A3"]["horizons"]["5"]["label_coverage"] is None
    assert result["A0"]["active_days"] == 0 and result["A0"]["horizons"]["5"]["spread"] is None


def test_unsynchronized_or_forbidden_data_is_rejected():
    panel, scores = _inputs()
    with pytest.raises(ValueError, match="股票日"):
        diag.analyze(panel, scores.iloc[::-1])
    with pytest.raises(ValueError, match="候选"):
        diag.analyze(panel, scores.assign(future_return=1.0))
    with pytest.raises(ValueError, match="开发折"):
        diag.analyze(panel.assign(fold="oos_3"), scores)
    with pytest.raises(ValueError, match="标签"):
        diag.analyze(panel.assign(end5=panel.date), scores)
    with pytest.raises(ValueError, match="分数"):
        diag.analyze(panel, scores.assign(A0=1.5))
