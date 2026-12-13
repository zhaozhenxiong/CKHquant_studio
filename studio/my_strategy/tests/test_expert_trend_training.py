import numpy as np
import pandas as pd
import pytest

from my_strategy.latent_quant.data import stock_supertrend
from my_strategy.research_workbench import expert_trend_search
from my_strategy.research_workbench import expert_trend_training as trend


def test_alternate_trend_uses_causal_calendar_and_restarts_after_missing_session():
    sessions = pd.bdate_range("2025-01-02", periods=14)
    frame = pd.DataFrame({"date": sessions, "stock": "600000.SH", "close": np.arange(10, 24, dtype=float)})
    frame["high"], frame["low"] = frame["close"] + 1, frame["close"] - 1
    frame = frame.drop(7)
    full = trend.direction(frame, sessions, atr_period=3, multiplier=2.5)
    assert full.loc[0:2].isna().all()
    assert full.loc[3:6].eq(1).all()
    assert full.loc[8:10].isna().all()
    assert full.loc[11:].eq(1).all()

    prefix = trend.direction(frame.loc[0:6], sessions[:7], atr_period=3, multiplier=2.5)
    pd.testing.assert_series_equal(full.loc[0:6], prefix)


def test_wilder_atr_uses_a_mean_seed_and_restarts_after_missing_bars():
    close = [10.0] * 5 + [np.nan] + [10.0] * 4
    prices = pd.DataFrame({"close": close, "low": np.array(close) - 1,
                           "high": [11, 11, 12, 13, 15, np.nan, 11, 13, 15, 17]})
    _, _, wilder = stock_supertrend(prices, atr_period=3, atr_method="wilder")
    _, _, simple = stock_supertrend(prices, atr_period=3)
    np.testing.assert_allclose(wilder, [np.nan, np.nan, np.nan, 3, 4, np.nan, np.nan, np.nan, np.nan, 6])
    assert simple.iloc[4] == pytest.approx(13 / 3)


def test_ema_blocks_unwarmed_or_weak_up_states_and_keeps_true_down_states():
    sessions = pd.bdate_range("2025-01-02", periods=10)
    frame = pd.DataFrame({"date": sessions, "stock": "600000.SH", "st_direction": [1, 1, 1, 1, -1, 1, 1, 1, 1, 1],
                          "close": [10, 11, 12, 8, 10, np.nan, 20, 21, 22, 18]}).drop(5)
    settings = {"atr_period": 14, "multiplier": 3, "ema_period": 3}
    states = trend.direction(frame, sessions, **settings)
    assert states.tolist() == [0, 0, 1, 0, -1, 0, 0, 1, 0]
    pd.testing.assert_series_equal(states.iloc[:5], trend.direction(frame.iloc[:5], sessions[:5], **settings))


@pytest.mark.parametrize("invalid", [{"trend_atr_method": "mixed"}, {"trend_ema_period": 1}, {"trend_ema_period": True}])
def test_new_indicator_policy_rejects_invalid_settings(invalid):
    with pytest.raises(ValueError, match="ATR|EMA"):
        trend.policy({"trend_training": True, **invalid})


def test_optimizer_only_reuses_archives_with_matching_indicator_settings(monkeypatch):
    selected = expert_trend_search.options({"mode": "conditioned", "atr_method": "wilder", "ema_period": 50}, "joint")
    legacy = trend.policy({"trend_training": True})
    configured = trend.policy({"trend_training": True, **trend.study_parameters(selected)})
    monkeypatch.setattr(expert_trend_search, "_archive", lambda run, *_: run)

    assert expert_trend_search._find(selected, [("legacy", {"trend_training": legacy})], None, False) is None
    assert expert_trend_search._find(selected, [("matching", {"trend_training": configured})], None, False) == "matching"
