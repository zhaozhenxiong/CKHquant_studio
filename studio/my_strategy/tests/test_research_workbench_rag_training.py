import pandas as pd
import pytest

from my_strategy.research_workbench.rag_training import research_gate, verify_links


def _evidence():
    panel = pd.DataFrame({
        "stock": ["000001.SZ", "000002.SZ"],
        "date": pd.to_datetime(["2025-01-09", "2025-01-20"]),
        "label_end": pd.to_datetime(["2025-01-17", "2025-02-05"]),
        "target": [0.021, -0.02], "signal_eligible": [True, True],
    })
    links = pd.DataFrame({
        "stock": ["000002.SZ"], "date": pd.to_datetime(["2025-01-20"]), "mode": ["mixed"], "rank": [1],
        "neighbor_stock": ["000001.SZ"], "neighbor_date": pd.to_datetime(["2025-01-09"]),
        "neighbor_label_end": pd.to_datetime(["2025-01-17"]), "neighbor_target": [0.021],
    })
    return panel, links


def test_audit_matches_actual_trading_label_and_checks_maturity():
    panel, links = _evidence()
    assert verify_links(panel, links)["links_verified"] == 1
    changed = links.assign(neighbor_target=0.3)
    with pytest.raises(ValueError, match="开盘超额收益不一致"):
        verify_links(panel, changed)
    late = links.assign(neighbor_label_end=links["date"])
    with pytest.raises(ValueError, match="越过信号日"):
        verify_links(panel, late)


def _arm(loss: float, drawdown: float) -> dict:
    return {"prediction": {"pinball": loss}, "execution": {
        cost: {"max_drawdown": drawdown} for cost in ("normal", "double")
    }}


def test_research_gate_retains_research_stage_when_double_cost_interval_crosses_zero():
    arms = {"mixed": _arm(0.021, -0.02), "structure": _arm(0.024, -0.03)}
    contrasts = {
        "mixed_vs_structure": {"double": {"ci95_low": -0.006, "net_return_difference": 0.004}},
        "mixed_vs_online_knn": {"double": {"ci95_low": 0.001, "net_return_difference": 0.004}},
    }
    study = {"folds": [{"arms": arms} for _ in range(3)], "pooled": {"arms": arms, "contrasts": contrasts}}
    assert research_gate(study, {"passed": True})["state"] == "research_only"
    contrasts["mixed_vs_structure"]["double"]["ci95_low"] = 0.001
    decision = research_gate(study, {"passed": True})
    assert decision["state"] == "needs_forward_validation"
    assert decision["forward_completed_sessions"] == 0
    assert decision["forward_required_sessions"] == 60
