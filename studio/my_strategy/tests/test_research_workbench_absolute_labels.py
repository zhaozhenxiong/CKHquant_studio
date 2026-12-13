"""Absolute price research labels are independent from excess-return targets."""

import numpy as np
import pandas as pd

from my_strategy.research_workbench.data import _attach_labels
from my_strategy.research_workbench import expert_seq_lstm


def _labels(benchmark_open):
    dates = pd.bdate_range("2025-01-06", periods=12)
    close = np.arange(10.0, 22.0)
    frame = pd.DataFrame({
        "date": dates, "stock": "600001.SH", "open": close - 0.2, "close": close,
        "high": close + 0.3, "low": close - 0.4, "trade_open": close - 0.1,
        "trade_close": close + 0.1, "trade_high": close + 0.4, "trade_low": close - 0.5,
        "has_trade_price": True, "volume": 1_000_000,
    })
    benchmark = pd.DataFrame({"open": benchmark_open}, index=dates)
    _attach_labels(frame, dates, None, benchmark, 5)
    return frame


def test_close_to_close_target_uses_known_close_and_same_fifth_day_endpoint():
    frame = _labels(np.full(12, 4000.0))
    expected_end = pd.Series(frame["date"]).shift(-6)
    pd.testing.assert_series_equal(frame["absolute_label_end"], expected_end, check_names=False)
    pd.testing.assert_series_equal(frame["absolute_label_end"], frame["label_end"], check_names=False)
    pd.testing.assert_series_equal(frame["absolute_base_price"], frame["close"], check_names=False)
    expected = frame["close"].shift(-6) / frame["close"] - 1
    pd.testing.assert_series_equal(frame["absolute_target"], expected, check_names=False)
    assert frame["absolute_target"].tail(6).isna().all()


def test_absolute_target_does_not_use_future_benchmark_or_excess_return():
    first = _labels(np.full(12, 4000.0))
    second = _labels(np.linspace(1000.0, 9000.0, 12))
    pd.testing.assert_series_equal(first["absolute_target"], second["absolute_target"], check_names=False)
    assert not np.allclose(
        first["absolute_target"].dropna(), first["target"].dropna(), rtol=0, atol=0,
    )


def test_price_quantiles_use_adjusted_close_and_never_become_execution_scores():
    dates = pd.bdate_range("2025-01-06", periods=3)
    calibration = pd.DataFrame({"absolute_target": [-0.02, 0.01, 0.03]})
    evaluation = pd.DataFrame({
        "date": dates, "stock": "600001.SH", "absolute_base_price": [10.0, 20.0, 30.0],
        "absolute_label_end": [dates[1], dates[-1] + pd.Timedelta(days=7), dates[-1] + pd.Timedelta(days=7)],
        "absolute_target": [0.01, np.nan, np.nan],
    })
    raw = np.array([
        [-0.03, 0.0, 0.03], [-0.02, 0.01, 0.04], [-0.01, 0.02, 0.05],
        [-0.02, 0.01, 0.04], [-0.01, 0.02, 0.05], [0.0, 0.03, 0.06],
    ])
    table, evidence = expert_seq_lstm.calibrate_absolute_prices(raw, calibration, evaluation)
    for quantile in ("q10", "q50", "q90"):
        np.testing.assert_allclose(table[f"price_{quantile}"], table["absolute_base_price"] * (1 + table[quantile]))
    assert "score" not in table and evidence["execution_input"] is False
    assert evidence["path_interpolation"] is False and evidence["price_basis"] == "adjusted_close"
    assert table["scored"].sum() == 1 and table["target"].tail(2).isna().all()
