from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from my_strategy.latent_quant.domestic_runner import FrozenInputs
from my_strategy.latent_quant.market_evidence import MarketEvidence
from my_strategy.research_workbench.rag_shadow_paper import plan_paper, replay_paper


EVIDENCE = MarketEvidence({}, {})


def _inputs(*stocks, count=7):
    days = pd.bdate_range("2026-04-01", periods=count)
    panel = pd.MultiIndex.from_product([days, stocks], names=["date", "stock"]).to_frame(index=False)
    panel = panel.assign(
        trade_open=10., trade_close=10., has_trade_price=True, amount=20_000_000., volume=2_000_000.,
        board="sh_main", industry="test-industry", signal_eligible=True, suspended=False,
        prev_trade_close=10.,
    )
    statuses = pd.DataFrame(columns=["stock", "date", "market_status", "source"])
    roster = pd.DataFrame({"delist_date": pd.NaT}, index=pd.Index(stocks, name="stock"))
    return FrozenInputs(panel, days, pd.Series(0., index=days), statuses, roster, {})


def _scores(data):
    return data.frame.loc[data.frame["signal_eligible"], ["stock", "date"]].assign(
        q10=-0.02, q50=0.01, q90=0.05, absolute_q50=0.03,
    )


def _plan(data, scores, offset=0):
    return plan_paper(
        data, scores, start=data.sessions[0], signal_date=data.sessions[offset], calendar=data.sessions,
        run_id="shadow-test", market_evidence=EVIDENCE,
    )


def _replay(data, scores, action_coverage=None):
    return replay_paper(
        data, scores, start=data.sessions[0], through=data.sessions[-1], calendar=data.sessions,
        run_id="shadow-test", market_evidence=EVIDENCE, action_coverage=action_coverage,
    )


def test_plan_uses_close_prices_and_hides_placeholder_open():
    data = _inputs("600001.SH", count=2)
    today, tomorrow = data.sessions
    scores = _scores(data)
    signal = scores.loc[scores["date"].eq(today)]
    plan = _plan(data, signal)
    mutated = data.frame.copy()
    mutated.loc[mutated["date"].eq(tomorrow), ["trade_open", "trade_close"]] = 10.5
    assert plan == _plan(replace(data, frame=mutated), signal)
    assert plan["observed_through"] == str(today.date())
    assert plan["execute_date"] == str(tomorrow.date())
    assert plan["market_evidence"]["source"] == "injected"
    intent, = plan["scenarios"]["normal"]["intents"]
    assert intent["requested_shares"] == 9500
    assert intent["reference_date"] == str(today.date())
    assert "order_status" not in intent and "execution_price" not in intent

    replay = _replay(replace(data, frame=mutated), signal)
    normal = replay["scenarios"]["normal"]["trades"].iloc[0]
    double = replay["scenarios"]["double"]["trades"].iloc[0]
    assert normal["date"] == str(tomorrow.date())
    assert normal["open"] == 10.5 and double["open"] == 10.5
    assert normal["price"] == pytest.approx(10.5 * 1.0005)
    assert double["price"] == pytest.approx(10.5 * 1.001)
    assert normal["fee"] < double["fee"]
    assert replay["verification"]["normal"]["equity_verified"]
    assert pd.isna(replay["scenarios"]["normal"]["selection_daily"].iloc[-1]["sealed_score_rows"])
    assert replay["accounting"]["status"] == "blocked"


def test_cash_gate_preserves_open_held_shares_then_sells_on_next_session():
    data = _inputs("600001.SH")
    sixth, seventh = data.sessions[-2:]
    scores = _scores(data)
    scores.loc[scores["date"].eq(sixth), "absolute_q50"] = -0.001
    plan = _plan(data, scores.loc[scores["date"].le(sixth)], offset=5)
    selection = plan["scenarios"]["double"]["selection"]
    assert selection["selection_reason"] == "DEFENSIVE_CASH"
    assert selection["cost_gate_passed_rows"] == 0 and selection["cost_gate_rejected_rows"] == 1
    assert plan["scenarios"]["double"]["targets"] == []
    sale, = plan["scenarios"]["double"]["intents"]
    assert sale["side"] == "SELL" and sale["requested_shares"] == 9500

    replay = _replay(data, scores)
    native = replay["scenarios"]["double"]
    assert native["trades"]["action"].tolist() == ["BUY", "SELL"]
    assert native["trades"]["date"].iloc[-1] == str(seventh.date())
    assert native["positions"]["date"].max() == str(sixth.date())
    assert native["orders"]["risk_warning_status"].notna().all()


def test_suspend_limit_and_lots_are_enforced_by_next_open_broker():
    stocks = ("600001.SH", "600002.SH", "600003.SH")
    data = _inputs(*stocks, count=2)
    today, tomorrow = data.sessions
    data.frame.loc[data.frame["stock"].eq(stocks[2]) & data.frame["date"].eq(today), "amount"] = 62_345.
    data.frame.loc[data.frame["stock"].eq(stocks[1]) & data.frame["date"].eq(tomorrow), "trade_open"] = 11.
    data.frame.loc[data.frame["stock"].eq(stocks[0]) & data.frame["date"].eq(tomorrow), "suspended"] = True
    scores = _scores(data)
    replay = _replay(data, scores)
    orders = replay["scenarios"]["double"]["orders"].set_index("stock")
    assert orders.loc[stocks[0], "reason"] == "suspended"
    assert orders.loc[stocks[1], "reason"] == "approximate_price_limit"
    assert orders.loc[stocks[2], "requested_shares"] == 100
    trade, = replay["scenarios"]["double"]["trades"].to_dict(orient="records")
    assert trade["commission_paid"] == 10.0


def test_dividend_and_split_require_reconciliation_and_delist_provides_zero_recovery():
    stocks = ("600001.SH", "600002.SH", "600003.SH")
    data = _inputs(*stocks, count=3)
    first, record_date, effective = (str(day.date()) for day in data.sessions)
    data.roster.loc[stocks[2], "delist_date"] = data.sessions[-1]
    events = [
        {"event_id": "cash", "stock": stocks[0], "kind": "cash_dividend",
         "effective_date": effective, "record_date": record_date, "cash_per_share": 0.20},
        {"event_id": "split", "stock": stocks[1], "kind": "share_split",
         "effective_date": effective, "record_date": record_date, "share_ratio": 2.0},
    ]
    coverage = {"complete": True, "from_date": first, "through": effective, "sha256": "a"*64, "events": events}
    replay = _replay(data, _scores(data), coverage)
    assert replay["status"] == "accounting_blocked"
    unresolved = {row["kind"]: row for row in replay["accounting"]["unresolved"] if row["cost"] == "double"}
    assert unresolved["cash_dividend"]["cash_entitlement"] == 1900
    assert unresolved["share_split"]["post_split_share_equivalent"] == 19000
    double = replay["scenarios"]["double"]
    assert double["daily"]["delist_transitions"].iloc[-1] == 1
    assert double["daily"]["stranded_delisted_value"].iloc[-1] == 95000
    assert double["daily"]["equity"].iloc[-1] - double["daily"]["zero_recovery_equity"].iloc[-1] == 95000
    assert double["trades"]["action"].tolist() == ["BUY"] * 3
    assert _replay(data, _scores(data), {**coverage, "events": []})["status"] == "reconciled"


def test_missing_same_day_forecast_and_future_scores_fail_closed():
    data = _inputs("600001.SH", "600002.SH", count=2)
    signal = _scores(data).iloc[:2]
    with pytest.raises(ValueError, match="must match the eligible securities"):
        _plan(data, signal.iloc[:1])
    with pytest.raises(ValueError, match="out-of-scope"):
        _plan(data, _scores(data))
    with pytest.raises(ValueError, match="finite and ordered"):
        _plan(data, signal.assign(absolute_q50=np.nan))
