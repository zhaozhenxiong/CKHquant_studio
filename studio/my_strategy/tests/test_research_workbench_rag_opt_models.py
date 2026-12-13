"""Opening-label and fold safeguards for the RAG optimization forecasts."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from my_strategy.core.run_context import RunContext
from my_strategy.research_workbench import rag_opt_models as optimization
from my_strategy.research_workbench.runner import Window


def _panel(sessions: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({
        "stock": "000001.SZ",
        "date": sessions,
        "trade_date": pd.Series(sessions).shift(-1),
        "label_end": pd.Series(sessions).shift(-6),
        "signal_eligible": True,
        "target": 0.01,
        "open": 100 + np.arange(len(sessions)),
        "trade_open": 10 + np.arange(len(sessions)),
        "has_trade_price": True,
        "volume": 1,
    }, index=pd.RangeIndex(len(sessions)))


def test_absolute_return_uses_the_certified_opens_and_never_consumes_the_unsettled_endpoint():
    sessions = pd.bdate_range("2026-01-05", periods=16)
    frame = _panel(sessions)
    frame.loc[7, "trade_open"] = 0
    frame.loc[0, "close"] = 10000
    labels = optimization.absolute_open_targets(frame, sessions, through=sessions[8])
    assert labels.loc[0] == pytest.approx(106 / 101 - 1)
    assert labels.loc[2] == pytest.approx(108 / 103 - 1)
    assert labels.loc[1:1].isna().all()
    assert labels.loc[3:].isna().all()

    changed = frame.copy()
    changed.loc[9:, "open"] = 10000
    unchanged = optimization.absolute_open_targets(changed, sessions, through=sessions[8])
    pd.testing.assert_series_equal(labels, unchanged)

    frame.loc[0, "label_end"] = sessions[5]
    with pytest.raises(ValueError, match=r"T\+1/T\+6"):
        optimization.absolute_open_targets(frame, sessions, through=sessions[8])


def test_conditional_variant_keeps_the_frozen_numeric_score_on_unready_rows(monkeypatch):
    sessions = pd.bdate_range("2026-01-05", periods=60)
    frame = _panel(sessions).assign(feature=1.0, available=True)
    window = Window("development", sessions[0], sessions[15], sessions[30], sessions[45:52])
    frame.loc[47, "available"] = False
    baseline = pd.DataFrame({
        "q10": -0.2, "q50": 0.0, "q90": 0.2, "score": 0.0,
    }, index=frame.loc[frame["date"].isin(window.evaluate)].index)

    def native_fit(train, rows, features, **options):
        assert train["label_end"].lt(window.valid_start).all()
        assert rows["date"].max() == window.evaluate[-1]
        assert features == ("feature",)
        return np.tile([-0.1, 0.0, 0.1], (len(rows), 1)), {}

    monkeypatch.setattr(optimization, "_native_fit", native_fit)
    context = RunContext(
        run_id="unit-test", as_of_date=date(2026, 3, 1).isoformat(), git_commit="test",
        config_hash="config", data_version="data", task="test",
    )
    forecast, info = optimization.fit_variant(
        frame, window, context, arm="variant", features=("feature",), available="available", fallback=baseline,
    )
    pd.testing.assert_series_equal(forecast.loc[47], baseline.loc[47])
    assert forecast.loc[48, "score"] == pytest.approx(0.01)
    assert forecast.index.equals(baseline.index)
    assert info["retrieval_coverage"]["evaluation_used"] == 6
    assert info["training_stages"]["calibration"]["last_label_end"] < window.evaluate[0].date().isoformat()
