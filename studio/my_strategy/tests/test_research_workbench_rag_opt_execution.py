from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.latent_quant.execution import Strategy, simulate
from my_strategy.research_workbench.rag_opt_execution import (
    DOUBLE_COST_FLOOR, Policy, _policy_inputs, _weak_exposure,
)


def test_retention_uses_filled_holdings_and_preserves_global_rank():
    dates = pd.bdate_range("2026-03-02", periods=4)
    stocks = ["600001.SH", "600002.SH", "600003.SH"]
    frame = pd.DataFrame([
        {"date": date, "stock": stock, "trade_open": 10.0, "trade_close": 10.0,
         "has_trade_price": True, "signal_eligible": True, "amount": 100_000_000.0,
         "board": "sh_main", "industry": "C1", "prev_trade_close": 10.0}
        for date in dates for stock in stocks
    ])
    scores = pd.Series([3., 2., 1., 2., 3., 1., 1., 2., 3., 1., 2., 3.])
    strategy = Strategy(top_n=1, rebalance_days=1, max_board_weight=1, max_industry_weight=1,
                        selection_mode="cross_sectional_rank", min_score=None)
    benchmark = pd.Series(0.0, index=dates)
    baseline = simulate(frame, scores, dates, benchmark, run_id="base", strategy=strategy)
    buffered = simulate(frame, scores, dates, benchmark, run_id="retained", strategy=strategy, retain_rank=2)
    candidates = buffered["decision_candidates"]
    kept = candidates.loc[candidates["signal_date"].eq("2026-03-03") & candidates["target_weight"].gt(0)]
    assert kept[["stock", "score_rank"]].to_dict("records") == [{"stock": "600001.SH", "score_rank": 2}]
    assert set(baseline["positions"].loc[lambda rows: rows["date"].eq("2026-03-04"), "stock"]) == {"600002.SH"}
    assert set(buffered["positions"].loc[lambda rows: rows["date"].eq("2026-03-04"), "stock"]) == {"600001.SH"}
    assert set(buffered["positions"].loc[lambda rows: rows["date"].eq("2026-03-05"), "stock"]) == {"600003.SH"}
    orders = buffered["orders"]
    assert (orders["date"] > orders["signal_date"]).all()
    with pytest.raises(ValueError, match="Retention rank"):
        simulate(frame, scores, dates, benchmark, run_id="invalid", strategy=strategy, retain_rank=0)


def test_cost_admission_keeps_original_relative_scores_and_excludes_missing_q50():
    dates = pd.DatetimeIndex(["2026-03-02"])
    frame = pd.DataFrame({"date": dates.repeat(4), "signal_eligible": True}, index=[4, 8, 12, 16])
    forecasts = {
        "numeric": pd.Series([0.03, 0.02, -0.01, 0.01], index=frame.index),
        "absolute": pd.DataFrame({"q50": [0.001, DOUBLE_COST_FLOOR, 0.04, np.nan]}, index=frame.index),
    }
    admitted, strategy, exposure, evidence = _policy_inputs(
        SimpleNamespace(frame=frame), forecasts, dates, Policy("cost_gate", min_absolute_return=DOUBLE_COST_FLOOR),
    )
    assert admitted.dropna().to_dict() == {8: 0.02, 12: -0.01}
    assert strategy.selection_mode == "cross_sectional_rank"
    assert exposure is None
    assert evidence["score_rows_excluded_by_gate"] == 2


def test_weak_exposure_uses_only_signal_close_top_ten():
    dates = pd.bdate_range("2026-03-02", periods=3)
    frame = pd.DataFrame({"date": dates.repeat(12), "signal_eligible": True})
    frame.loc[11, "signal_eligible"] = False
    gross = pd.Series([-0.02] * 11 + [100.] + [0.01] * 10 + [-10.] * 2 + [np.nan] * 12)
    exposure = _weak_exposure(frame, gross, dates)
    assert exposure.to_list() == [0.5, 1.0, 0.5]
    pd.testing.assert_series_equal(exposure.iloc[:1], _weak_exposure(frame.iloc[:12], gross.iloc[:12], dates[:1]))


def test_cash_gate_exits_previous_holdings_when_no_name_covers_cost():
    dates = pd.bdate_range("2026-03-02", periods=4)
    frame = pd.DataFrame({
        "date": dates, "stock": "600001.SH", "trade_open": 10.0, "trade_close": 10.0,
        "has_trade_price": True, "signal_eligible": True, "amount": 500_000_000.0,
        "board": "sh_main", "industry": "C1", "prev_trade_close": 10.0,
    })
    forecasts = {
        "numeric": pd.Series(0.02, index=frame.index),
        "absolute": pd.DataFrame({"q50": [0.04, -0.02, 0.04, 0.04]}),
    }
    scores, strategy, exposure, details = _policy_inputs(
        SimpleNamespace(frame=frame), forecasts, dates,
        Policy("cost_gate", rebalance_days=1, min_absolute_return=DOUBLE_COST_FLOOR),
    )
    assert exposure.loc[dates[1]] == 0.0
    assert details["cash_target_signal_days"] == 1
    replay = simulate(frame, scores, dates, pd.Series(0.0, index=dates), run_id="cash-fixture",
                      strategy=strategy, target_exposure=exposure)
    trades = replay["trades"]
    assert trades.loc[trades["date"].eq("2026-03-04"), "action"].to_list() == ["SELL"]
    assert not replay["positions"]["date"].eq("2026-03-04").any()
