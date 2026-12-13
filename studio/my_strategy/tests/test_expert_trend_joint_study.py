import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

from my_strategy.latent_quant import execution

from my_strategy.research_workbench import expert_trend_comparison as comparison, expert_trend_joint_study as joint
from my_strategy.research_workbench.runner import write_json


def test_sealed_trend_development_keeps_reconcilable_decision_tables(tmp_path):
    days = pd.bdate_range("2026-06-01", periods=4)
    frame = pd.DataFrame({"date": days, "stock": "600101.SH", "trade_open": 10., "trade_close": 10.1,
                          "has_trade_price": True, "amount": 20_000_000., "volume": 2_000_000.,
                          "signal_eligible": True, "industry": "bank", "board": "sh_main"})
    market = frame[["stock", "date"]].assign(market_status="active", source="fixture")
    roster = pd.DataFrame({"delist_date": [pd.NaT]}, index=pd.Index(["600101.SH"], name="stock"))
    strategy = execution.Strategy(top_n=1, rebalance_days=1, min_score=None, selection_mode="cross_sectional_rank")
    incumbent = SimpleNamespace(strategy=strategy, signature={"initial_cash": 100_000.},
                                config={"cost_multipliers": {"double": 2.}}, cost=execution.StudyCostModel(), roster=roster)

    def subdir(*parts):
        path = tmp_path.joinpath(*parts)
        path.mkdir(parents=True, exist_ok=True)
        return path

    context = SimpleNamespace(run_id="trend-evidence", subdir=subdir, run_dir=lambda: tmp_path)
    tape = joint.Tape(frame, market, pd.Series(0., index=days), {"oos_1": days})
    params = {"knn_weight_pct": 68, "rebalance_days": 1, "top_n": 1, "max_weight_pct": 15, "max_industry_weight_pct": 15}
    ranks = pd.DataFrame({"knn_rank": 1., "multimodal_rank": 1.}, index=frame.index)
    sealed = joint._evaluate(context, tape, incumbent, ranks, params, "double", "selected",
                             execution.MarketEvidence({}, {}), persist_ledgers=True)["folds"]["oos_1"]
    assert set(sealed["ledgers"]) == {*comparison.LEDGERS, *joint.expert_decision_evidence.TABLES}
    tables = {name: pd.read_parquet(tmp_path / item["file"]) for name, item in sealed["ledgers"].items()}
    assert joint.expert_decision_evidence.reconcile(tables) == sealed["decision_verification"]
    assert pd.to_datetime(tables["daily"]["date"]).min() == days[0]
    assert all(joint.expert_replay._sha(tmp_path / item["file"]) == item["sha256"] for item in sealed["ledgers"].values())


def test_search_is_unique_reproducible_and_keeps_fixed_anchors():
    base = {"top_n": 5, "rebalance_days": 10, "knn_weight_pct": 68,
            "max_industry_weight_pct": 15, "max_weight_pct": 15, "variant": "first"}
    proposals = joint._proposals(["first", "second"], base, 24, 42)
    assert proposals == joint._proposals(["first", "second"], base, 24, 42)
    assert len({tuple(sorted(item.items())) for item in proposals}) == 24
    assert proposals[:4] == [base, base | {"knn_weight_pct": 0}, base | {"knn_weight_pct": 100},
                             base | {"variant": "second"}]
    assert all(value in joint.SEARCH_SPACE[key] for item in proposals for key, value in item.items() if key != "variant")
    with pytest.raises(ValueError, match="起始配置"):
        joint._proposals(["first", "second"], base, 3, 42)


def test_pure_multimodal_does_not_require_a_knn_rank():
    ranks = pd.DataFrame({"knn_rank": [np.nan, 0.8, 1.0, 0.3], "multimodal_rank": [0.7, 0.1, np.nan, 0.0]})
    assert joint._score(ranks, 0).tolist() == pytest.approx([0.7, 0.1, np.nan, np.nan], nan_ok=True)
    assert joint._score(ranks, 100).tolist() == pytest.approx([np.nan, 0.8, 1.0, 0.3], nan_ok=True)
    assert joint._score(ranks, 68).tolist() == pytest.approx([np.nan, 0.576, 1.0, 0.3], nan_ok=True)


def test_joint_winner_must_satisfy_two_point_worst_development_drawdown_limit():
    def row(number, objective, drawdown):
        return {"number": number, "objective": objective, "double": {"worst_max_drawdown": drawdown},
                "drawdown_eligible": joint._eligible_drawdown(drawdown, -0.07)}

    rows = [row(1, 0.01, -0.07), row(2, 0.08, -0.091), row(3, 0.02, -0.09)]
    assert [entry["drawdown_eligible"] for entry in rows] == [True, False, True]
    assert joint._winner(rows)["number"] == 3


def test_joint_search_requires_completed_three_way_report_and_recomputes_gate(tmp_path, monkeypatch):
    def arms(delta):
        return {"same_pool": {"metrics": {"total_return": 0.02, "excess_return": 0.01, "max_drawdown": -0.03}},
                "conditioned": {"metrics": {"total_return": 0.02 + delta, "excess_return": 0.01 + delta,
                                            "max_drawdown": -0.03}}}

    key = "completed-comparison"
    root = tmp_path / key
    status = {"run_id": key, "status": "completed"}
    monkeypatch.setattr(joint.latent_api, "_run_folder", lambda _: root)
    monkeypatch.setattr(joint.latent_api, "_worker_status", lambda _: status)
    folds = {name: {"strategies": arms(delta)} for name, delta in zip(
        (*joint.DEVELOPMENT, comparison.CONFIRMATION), (0.01, 0.02, -0.01, 0.01), strict=True)}
    double = {"folds": folds, "combined": arms(0.02), "paired": comparison._paired(folds, arms(0.02))}
    report = {"run": {"run_id": key, "task": comparison.TASK}, "cutoff_policy": "historical_research",
              "costs": {"double": double}, "research_gate": comparison._gate(double, complete_development=True)}
    write_json(root / comparison.REPORT, report)
    loaded, digest = joint._read_gate(key)
    assert loaded["research_gate"]["advance_to_joint_tuning"] and len(digest) == 64

    double["paired"]["development_same_pool_delta_median"] = 0.99
    write_json(root / comparison.REPORT, report)
    with pytest.raises(ValueError, match="无法从已封存指标复算"):
        joint._read_gate(key)
    status["status"] = "running"
    with pytest.raises(ValueError, match="尚未完成"):
        joint._read_gate(key)
