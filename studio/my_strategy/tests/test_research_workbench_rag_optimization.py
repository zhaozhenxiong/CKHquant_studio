import numpy as np
import pandas as pd

from my_strategy.research_workbench.rag_optimization import (
    DEVELOPMENT_PERIODS, EXECUTION_ABLATIONS, NEIGHBOR_ABLATIONS,
    choose_for_locked_history, evaluate_locked_history,
)


def test_development_gate_picks_one_arm_by_fixed_gate():
    arms = ("baseline", *EXECUTION_ABLATIONS, *NEIGHBOR_ABLATIONS)
    folds, arrays = [], []
    for number, period in enumerate(DEVELOPMENT_PERIODS):
        days = pd.bdate_range(pd.Timestamp(2024 + number, 1, 1), periods=24)
        group = {arm: {"execution": {"double": {"max_drawdown": -0.2}}} for arm in arms}
        group["rebalance10"]["execution"]["double"]["max_drawdown"] = -0.24
        folds.append({"period": period, "arms": group})
        arrays.append({cost: {
            name: pd.Series(np.full(len(days), 0.001 if name == "retain15" else 0.003 if name == "rebalance10" else 0), index=days)
            for name in arms
        } for cost in ("normal", "double")})
    choice = choose_for_locked_history({"folds": folds}, arrays)
    assert choice["winner"] == "retain15"
    assert choice["arms"]["rebalance10"]["checks"]["worst_fold_drawdown_no_worse"] is False


def test_historical_gate_requires_positive_excess_and_drawdown():
    dates = pd.bdate_range("2026-08-01", periods=30)
    values = {name: pd.Series(0.0 if name != "choice" else 0.001, index=dates)
              for name in ("baseline", "structure", "online_knn", "choice")}
    candidate = {"total_return": 0.03, "excess_return": -0.01, "max_drawdown": -0.04}
    report = {"folds": [{"arms": {"choice": {"execution": {"double": candidate}},
                                "baseline": {"execution": {"double": {"max_drawdown": -0.08}}}}}]}
    recorded = evaluate_locked_history(report, [{"double": values}], "choice")
    assert recorded["state"] == "research_only"
    assert recorded["checks"]["positive_csi300_excess"] is False
    candidate["excess_return"] = 0.01
    recorded = evaluate_locked_history(report, [{"double": values}], "choice")
    assert recorded["state"] == "needs_new_forward_study"
    assert recorded["paper_sessions"] == 0
