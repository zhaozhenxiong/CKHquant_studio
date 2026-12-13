"""Decision evidence must reconcile to the actual next-open execution ledger."""

import numpy as np
import pandas as pd
import pytest

from my_strategy.latent_quant.execution import Strategy, simulate
from my_strategy.research_workbench import expert_decision_evidence


def _run(scores=(0.02, -0.01), *, reject_second=False):
    dates = pd.bdate_range("2025-01-06", periods=6)
    symbols = ("600001.SH", "600002.SH")
    frame = pd.DataFrame({
        "date": dates.repeat(2), "stock": list(symbols) * len(dates),
        "trade_open": 10.0, "trade_close": 10.0, "has_trade_price": True,
        "volume": 1_000_000, "amount": 10_000_000, "board": "sh_main",
        "industry": ["bank", "software"] * len(dates), "signal_eligible": True,
    })
    if reject_second:
        frame.loc[frame["stock"].eq("600002.SH"), "trade_open"] = 20.0
    score = pd.Series(np.tile(scores, len(dates)), index=frame.index)
    return simulate(
        frame, score, dates, pd.Series(0.0, index=dates), run_id="decision-evidence",
        initial_cash=100_000, strategy=Strategy(top_n=2, max_weight=0.4, cash_buffer=0.1),
    )


def test_positive_candidate_reconciles_target_order_and_fill():
    result = _run()
    sessions = result["decision_sessions"]
    candidates = result["decision_candidates"]
    operations = result["decision_operations"]
    assert len(sessions) == 1
    assert sessions.iloc[0]["qualified_candidates"] == 1
    assert sessions.iloc[0]["max_score"] == pytest.approx(0.02)
    selected = candidates.loc[candidates["stock"].eq("600001.SH")].iloc[0]
    assert selected["score_rank"] == 1 and selected["target_weight"] == pytest.approx(0.35)
    assert selected["exclusion_reason"] == ""
    operation = operations.iloc[0]
    assert operation["side"] == "BUY" and operation["target_weight"] == pytest.approx(0.35)
    assert operation["order_status"] == "filled" and operation["filled_shares"] > 0
    assert operation["fill_count"] == 1 and operation["fill_shares"] == operation["filled_shares"]
    expert_decision_evidence.reconcile(result)


def test_mixed_filled_and_unfilled_operations_reconcile_only_actual_fill_differences():
    result = _run((0.02, 0.03), reject_second=True)
    assert len(result["decision_operations"]) == len(result["orders"]) == 2
    assert len(result["trades"]) == 1
    assert result["orders"]["filled_shares"].gt(0).sum() == 1
    assert result["orders"]["filled_shares"].eq(0).sum() == 1
    verified = expert_decision_evidence.reconcile(result)
    assert verified["operations"] == 2 and verified["fills"] == 1


def test_zero_candidate_sessions_remain_explicit_and_empty_operations_are_valid():
    result = _run((-0.02, -0.01))
    session = result["decision_sessions"].iloc[0]
    assert session["finite_score_rows"] == 2
    assert session["qualified_candidates"] == session["selected_targets"] == 0
    assert session["max_score"] == pytest.approx(-0.01)
    assert result["decision_candidates"].empty and result["decision_operations"].empty
    expert_decision_evidence.reconcile(result)


def test_tampered_order_or_fill_breaks_reconciliation():
    result = _run()
    result["orders"].loc[0, "target_weight"] = 0.01
    with pytest.raises(ValueError, match="目标权重"):
        expert_decision_evidence.reconcile(result)
    result = _run()
    result["trades"] = result["trades"].iloc[0:0]
    with pytest.raises(ValueError, match="成交"):
        expert_decision_evidence.reconcile(result)
