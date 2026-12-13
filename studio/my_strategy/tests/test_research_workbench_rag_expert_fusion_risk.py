import numpy as np
import pandas as pd
import pytest

from my_strategy.latent_quant.domestic_runner import FrozenInputs
from my_strategy.latent_quant.market_evidence import MarketEvidence
from my_strategy.research_workbench import rag_expert_fusion as fusion
from my_strategy.research_workbench import rag_expert_fusion_risk as risk


def _synthetic_outcome(dates, change, index_change=.001):
    # The simulator starts its market benchmark at capital on the first fold date.
    changes = np.array([0., *([change] * (len(dates) - 1))])
    benchmark = np.array([0., *([index_change] * (len(dates) - 1))])
    return {"daily": pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"), "net_return": changes,
        "equity": 1_000_000. * np.cumprod(1. + changes), "benchmark": 1_000_000. * np.cumprod(1. + benchmark),
        "fees": 4., "modeled_slippage_paid": 2., "turnover": .03, "market_value": 500_000.,
    })}


def _fold(name, dates, changes):
    return {"fold": name, "scenarios": {cost: {arm: _synthetic_outcome(dates, rate) for arm, rate in changes.items()}
                                        for cost in ("normal", "double")}}


def test_compare_rejects_single_fold_windfall_and_reports_costs_and_regime():
    calendar = pd.bdate_range("2025-01-02", periods=110)
    outcomes = []
    for offset in range(3):
        fold = _fold(f"oos_{offset+1}", calendar[20 + offset * 30:50 + offset * 30],
                     {"A": .001, "B": .002, "C10": .01 if offset == 0 else .0008})
        outcomes.append(fold)
    report = risk.compare(outcomes, benchmark_history=pd.Series(.001, index=calendar))
    assert report["decision"]["winner"] == "B"
    rejected = report["development"]["C10"]
    assert rejected["costs"]["double"]["net_difference"] > report["development"]["B"]["costs"]["double"]["net_difference"]
    assert not rejected["gates"]["double_cost_at_least_two_fold_wins"]
    assert report["regimes"]["normal"]["A"]["up"]["sessions"] == 90
    attribution = report["regimes"]["normal"]["B"]["up"]
    assert attribution["fees"] == 360.
    assert (attribution["arithmetic_market_exposure_effect"] + attribution["arithmetic_selection_and_execution_residual"]
            - attribution["arithmetic_explicit_cost"]) == pytest.approx(attribution["arithmetic_excess"])


def test_compare_cannot_pass_partial_folds_and_rejects_benchmark_or_calendar_mismatch():
    dates = pd.bdate_range("2025-01-02", periods=24)
    candidate = _fold("oos_1", dates, {"A": .002, "B": .004})
    result = risk.compare([candidate])
    assert result["decision"]["state"] == "research_only"
    assert result["regimes"]["double"]["A"]["unknown"]["sessions"] == 20
    mismatch = _synthetic_outcome(dates, .004, index_change=.002)
    candidate["scenarios"]["double"]["B"] = mismatch
    with pytest.raises(ValueError, match="共享交易日与沪深300"):
        risk.compare([candidate])


def test_regime_classification_never_consumes_current_day_return():
    days = pd.bdate_range("2025-01-02", periods=22)
    history = pd.Series(.0015, index=days)
    altered = history.copy()
    altered.iloc[-2] = -.35
    original, changed = risk._regime_labels(history), risk._regime_labels(altered)
    assert original.loc[days[-2]] == changed.loc[days[-2]] == "up"
    assert original.loc[days[-1]] == "up" and changed.loc[days[-1]] == "down"


@pytest.fixture(scope="module")
def forward():
    calendar = pd.bdate_range("2026-12-09", periods=61)
    dates = calendar[:60]
    stocks = [f"60000{number}.SH" for number in range(1, 7)]
    frame = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock"]).to_frame(index=False)
    stagger = np.repeat(np.arange(len(dates)), len(stocks))
    prices = np.where(frame["stock"].eq(stocks[-1]), 10. * 1.015 ** stagger, 10.)
    preclose = np.where(frame["stock"].eq(stocks[-1]), prices / 1.015, 10.)
    frame = frame.assign(trade_open=prices, trade_close=prices, prev_trade_close=preclose, signal_eligible=True,
                         has_trade_price=True, board="sh_main", industry=frame["stock"], amount=20_000_000., volume=2_000_000.)
    keys = frame[["stock", "date"]]
    expert = keys.assign(knn_score=np.tile([6, 5, 4, 3, 2, 1], len(dates)), multimodal_score=np.nan)
    rag = keys.assign(rag_score=expert["knn_score"], absolute_q50=np.where(frame["stock"].eq(stocks[-1]), .05, -.01),
                      rag_available=True)
    status = keys.assign(market_status="tradable", source="fixture")
    roster = pd.DataFrame({"delist_date": pd.NaT}, index=pd.Index(stocks, name="stock"))
    data = FrozenInputs(frame, dates, pd.Series(0., index=dates), status, roster, {})
    values = fusion.build_scores(data, expert, rag)
    fold = {"fold": "forward", "scenarios": {cost: {arm: fusion.run_policy(
        data, values, dates, arm, run_id="fusion-risk-test", cost=cost, market_evidence=MarketEvidence({}, {}),
    ) for arm in ("A", "B")} for cost in ("normal", "double")}}
    return fold, calendar, stocks[-1]


def _coverage(sessions, events=None):
    return {"complete": True, "from_date": str(sessions[0].date()), "through": str(sessions[-1].date()),
            "sha256": "d" * 64, "events": events or []}


def test_sixty_session_forward_reconciles_and_requires_accounting_and_exact_calendar(forward):
    fold, calendar, _ = forward
    dates = calendar[:60]
    required = {"candidate_name": "B", "first_session": calendar[0], "expected_sessions": calendar}
    verified = risk.accounting_status(fold, sessions=dates, action_coverage=_coverage(dates))
    assert verified["status"] == "verified"
    accepted = risk.forward_gate(fold, **required, accounting=verified)
    assert accepted["state"] == "forward_gate_passed"
    assert accepted["paired_double"]["ci95_low"] > 0
    assert accepted["candidate_double"]["net_return"] > accepted["baseline_double"]["net_return"]
    missing = risk.accounting_status(fold, sessions=dates)
    blocked = risk.forward_gate(fold, **required, accounting=missing)
    assert blocked["state"] == "forward_gate_blocked"
    assert not blocked["checks"]["corporate_action_and_recovery_reconciled"]
    shifted = risk.forward_gate(fold, **{**required, "expected_sessions": calendar.delete(20)}, accounting=verified)
    assert shifted["state"] == "forward_gate_blocked"
    assert not shifted["checks"]["exact_sixty_new_sessions"]


def test_cash_dividend_during_real_holdings_blocks_ledger(forward):
    fold, calendar, stock = forward
    dates = calendar[:60]
    event = {"stock": stock, "event_id": "verified-cash-fixture", "kind": "cash_dividend", "cash_per_share": .5,
             "record_date": str(dates[10].date()), "effective_date": str(dates[11].date())}
    result = risk.accounting_status(fold, sessions=dates, action_coverage=_coverage(dates, [event]))
    assert result["status"] == "blocked"
    assert {(item["cost"], item["arm"]) for item in result["unresolved"]} == {("normal", "B"), ("double", "B")}
    assert all(item["cash_entitlement"] > 0 for item in result["unresolved"])
