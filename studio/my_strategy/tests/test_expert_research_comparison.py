"""Research defaults require a real same-window comparison, including legacy imports."""

from copy import deepcopy
from dataclasses import asdict, replace
import json
from math import prod
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.core import paths
from my_strategy.core.run_context import stable_hash
from my_strategy.latent_quant import execution
from my_strategy.latent_quant.runner import COSTS
from my_strategy.model_registry import strategy_lifecycle as lifecycle
from my_strategy.model_registry.registry import ModelRegistry
from my_strategy.research_workbench import expert_lifecycle as bridge
from my_strategy.research_workbench import expert_research_comparison as comparison
from my_strategy.research_workbench.runner import _write_table, write_json


@pytest.fixture
def paired(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ARTIFACT_RUNS_ROOT", tmp_path / "runs")
    days = pd.bdate_range("2025-03-03", periods=9)
    symbols = ["600000.SH", "600001.SH"]
    market = pd.DataFrame([{"date": day, "stock": stock, "trade_open": 10.,
                            "trade_close": 10. * (1 + .01 * n * (1 if i == 0 else -1)),
                            "has_trade_price": True, "signal_eligible": True, "provider_preclose": 10.,
                            "volume": 5e6, "amount": 5e7, "board": "sh_main", "industry": f"sector{i}",
                            "suspended": False, "delist_date": pd.NaT}
                           for n, day in enumerate(days) for i, stock in enumerate(symbols)])
    scores = market[["date", "stock"]].assign(knn_rank=np.tile([.1, .9], len(days)), multimodal_rank=.5)
    table = {"market": market, "status": market[["date", "stock"]].assign(market_status="tradable", source="fixture"),
             "roster": pd.DataFrame({"stock": symbols, "board": "sh_main", "delist_date": pd.NaT}),
             "benchmark": pd.DataFrame({"date": days, "daily_return": .001}),
             "selected": scores, "baseline": scores,
             "rag": market[["date", "stock"]].assign(rag_q50=0., rag_latest_label_end=lambda row: row["date"] - pd.offsets.BDay())}
    old = deepcopy(table)
    old["selected"]["knn_rank"] = np.tile([.9, .1], len(days))
    strategy = replace(comparison.study.BASE_PORTFOLIO, top_n=1, rebalance_days=2, max_weight=.3,
                       max_industry_weight=.5, max_board_weight=1.)
    params = {key: getattr(strategy, key) for key in comparison.study.PARAMS} | {"knn_weight_pct": 68, "rag_weight_pct": 5}
    cost = asdict(execution.StudyCostModel())
    windows = {"oos_1": {"start": str(days[0].date()), "end": str(days[3].date()), "sessions": 4},
               "oos_2": {"start": str(days[4].date()), "end": str(days[7].date()), "sessions": 4}}
    candidate = {"entrypoint": "joint", "mode": "standard", "source_run_id": "new-source", "params": params,
                 "portfolio": asdict(strategy), "development_artifacts": [], "development_folds": {}}
    root = tmp_path / "round"
    root.mkdir()
    record = {"run_id": "round", "selected": candidate, "standard": {"market_sources": {"panel.parquet": "new-market"}},
              "initial_cash": 1e6, "expense_model": cost, "comparison_cost": "double",
              "execution_evidence": execution.execution_evidence_identity(), "development": {"windows": windows}}
    monkeypatch.setattr(bridge.latent_api, "_run_folder", lambda run: root if run == "round" else tmp_path / run)
    for name, window in windows.items():
        tape, sessions = comparison._window(table, window)
        score = comparison.panel.blend(tape["selected"], tape["rag"], knn_weight_pct=68, rag_weight_pct=5, fixed_expert_mix=True)
        output = execution.simulate(tape["market"], score, sessions, tape["benchmark"].set_index("date")["daily_return"],
            run_id="round", strategy=strategy, initial_cash=1e6, cost_multiplier=COSTS["double"],
            base_cost_model=execution.StudyCostModel(**cost), market_status=tape["status"], roster=tape["roster"].set_index("stock"))
        candidate["development_folds"][name] = comparison._ledger(output, sessions, 1e6, strategy)
        for name_table in comparison.TABLES:
            path = root / f"backtests/{name}/candidate-joint/double/{name_table}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            _write_table(path, output[name_table])
            candidate["development_artifacts"].append({"path": path.relative_to(root).as_posix(), "sha256": comparison._receipt(path)["sha256"]})
    candidate["development_net_return"] = prod(1 + row["total_return"] for row in candidate["development_folds"].values()) - 1

    def archive(key, tables, selection, source):
        folder = tmp_path / key
        report = {"candidate": selection, "initial_cash": 1e6, "expense_model": cost, "observations": [{
            "forecast_history": {"expert_datasets": {"selected": {"panel.parquet": source}},
                "experts": {"selected": [{"start": str(days[0].date()), "end": str(days[-1].date()), "fit_label_end": "2025-02-28"}]}}}]}
        write_json(folder / "reports/expert_full_rag_confirmation.json", report)
        return SimpleNamespace(folder=folder, report=report, metadata={"replay_basis": "historical_training_replay"}, tables=tables)

    older = candidate | {"source_run_id": "old-source"}
    new_archive, old_archive = archive("new", table, candidate, "new-market"), archive("old", old, older, "old-market")
    archives = {"a" * 16: new_archive, "b" * 16: old_archive}
    monkeypatch.setattr(comparison.production_backtest, "_pinned", lambda model, _: archives[model])
    monkeypatch.setattr(comparison.full_rag_replay_tail, "base_tape", lambda item: item.tables)
    registry = ModelRegistry(tmp_path / "registry.sqlite", snapshot_path=None)
    receipt = comparison._receipt(new_archive.folder / "reports/expert_full_rag_confirmation.json")
    old_manifest = {"schema": lifecycle.SCHEMA, "run_id": "old-round", "kind": "expert_full_rag", "label": "Old best",
                    "model_ref": "b" * 16, "evidence_level": "legacy_research", "policy_version": lifecycle.POLICY,
                    "source_expert": {"source_run_id": "old-source", "model_version": "old"}, "artifacts": [receipt]}
    native = old_manifest | {"kind": "expert", "evidence_level": "legacy_operational", "label": "Native"}
    lifecycle.migrate(native, research_best=old_manifest, registry=registry, backup_dir=tmp_path / "backups", apply=True)
    manifest = old_manifest | {"run_id": "round", "label": "New candidate", "evidence_level": "development", "model_ref": "a" * 16,
        "candidate_receipt": candidate, "source_expert": {"source_run_id": "new-source", "model_version": "new", "artifacts": [receipt]},
        "data_revision": "new", "universe": {"count": 2, "fingerprint": "pool"},
        "features": {"version": "v1", "columns": ["knn_rank", "multimodal_rank"]},
        "rag": {"weight_pct": 5, "index_revision": "rag"}, "blend": {"knn_weight_pct": 68, "multimodal_weight_pct": 32},
        "portfolio": asdict(strategy), "execution": {"fill_timing": "next_open"},
        "coverage": {"start": str(days[0].date()), "end": str(days[7].date())}}
    package_id = lifecycle.register_package(manifest, registry)["package_id"]
    incumbent = lifecycle.resolve("research_best", registry)
    monkeypatch.setattr(bridge, "resolve_package_backtest", lambda package, _: {"model_id": "a" * 16 if package == package_id else "b" * 16})
    return SimpleNamespace(record=record, registry=registry, package_id=package_id, incumbent=incumbent,
                           new=new_archive, old=old_archive, days=days)


def run(pair):
    return comparison.compare(pair.record, pair.package_id, pair.incumbent, {"model_id": "a" * 16}, pair.registry)


def test_legacy_best_is_replayed_on_two_development_accounts_and_not_reset(paired, monkeypatch):
    called = []
    simulate = comparison.execution.simulate

    def observed(*args, **kwargs):
        called.append(list(args[2]))
        return simulate(*args, **kwargs)

    monkeypatch.setattr(comparison.execution, "simulate", observed)
    result = run(paired)
    assert len(called) == 4 and max(max(dates) for dates in called) < paired.days[-1]
    assert result["candidate_net_return"] < result["incumbent_net_return"]
    decision = lifecycle.consider_research(paired.package_id, result["evaluation_id"], paired.registry, expected_revision=1, new_cohort=True)
    assert decision["state"] == "not_replaced" and "保留原默认" in decision["reason"]
    assert lifecycle.resolve("research_best", paired.registry)["package_id"] == paired.incumbent["package_id"]
    report = json.loads(open(result["report"]["path"], encoding="utf-8").read())
    assert report["independent_oos"] is False and len(report["artifacts"]) == 28
    assert run(paired)["evaluation_id"] == result["evaluation_id"]


def test_market_differences_inside_dev_reject_but_holdout_values_never_select(paired):
    paired.old.tables["market"].loc[paired.old.tables["market"]["date"].eq(paired.days[-1]), "trade_open"] = 999.
    run(paired)
    paired.old.tables["market"].loc[0, "trade_open"] += .01
    with pytest.raises(ValueError, match="开发窗口存在"):
        run(paired)


def test_missing_scores_and_immature_rag_cannot_be_deleted(paired):
    original = paired.old.tables["selected"]
    paired.old.tables["selected"] = original.iloc[1:]
    with pytest.raises(ValueError, match="不能删除"):
        run(paired)
    paired.old.tables["selected"] = original
    paired.old.tables["rag"].loc[0, "rag_latest_label_end"] = paired.days[0]
    with pytest.raises(ValueError, match="尚未成熟"):
        run(paired)


def test_candidate_ledger_and_cached_report_tampering_rejected(paired):
    result = run(paired)
    report = json.loads(open(result["report"]["path"], encoding="utf-8").read())
    report["incumbent_net_return"] = -1.
    write_json(comparison.Path(result["report"]["path"]), report)
    with pytest.raises(ValueError, match="复利收益"):
        run(paired)


@pytest.mark.parametrize("change", ["empty", "missing", "duplicate", "extra", "candidate_sha"])
def test_cached_report_requires_exact_frozen_and_incumbent_artifact_receipts(paired, change):
    result = run(paired)
    path = comparison.Path(result["report"]["path"])
    report = json.loads(path.read_text(encoding="utf-8"))
    if change == "empty":
        report["artifacts"] = []
    elif change == "missing":
        report["artifacts"].pop()
    elif change == "duplicate":
        report["artifacts"][-1] = report["artifacts"][0]
    elif change == "extra":
        report["artifacts"].append({"path": str(path), "sha256": result["report"]["sha256"]})
    else:
        report["artifacts"][0]["sha256"] = "0" * 64
    write_json(path, report)
    with pytest.raises(ValueError, match="账本清单|账本摘要"):
        run(paired)


@pytest.mark.parametrize("change", ["return", "verification", "extra_fold"])
def test_cached_incumbent_metrics_must_match_actual_development_ledgers(paired, change):
    result = run(paired)
    path = comparison.Path(result["report"]["path"])
    report = json.loads(path.read_text(encoding="utf-8"))
    if change == "return":
        report["incumbent"]["oos_1"]["total_return"] += .01
    elif change == "verification":
        report["incumbent"]["oos_1"]["verification"]["cash_verified"] = False
    else:
        report["incumbent"]["holdout"] = deepcopy(report["incumbent"]["oos_1"])
    write_json(path, report)
    with pytest.raises(ValueError, match="收益与真实账本|配置已变化"):
        run(paired)


def test_already_registered_cache_cannot_be_rehashed_as_new_evaluation(paired):
    result = run(paired)
    path = comparison.Path(result["report"]["path"])
    report = json.loads(path.read_text(encoding="utf-8"))
    report["added_note"] = "same metrics and artifacts, edited after registration"
    with paired.registry._connect() as conn:
        before = conn.execute("select count(*) from strategy_evaluations").fetchone()[0]
    write_json(path, report)
    with pytest.raises(ValueError, match="SQLite 封存记录"):
        run(paired)
    with paired.registry._connect() as conn:
        assert conn.execute("select count(*) from strategy_evaluations").fetchone()[0] == before
    assert lifecycle.resolve("research_best", paired.registry)["package_id"] == paired.incumbent["package_id"]


def test_candidate_archive_scores_must_reproduce_original_seven_tables(paired):
    paired.new.tables["selected"]["knn_rank"] = 1 - paired.new.tables["selected"]["knn_rank"]
    with pytest.raises(ValueError, match="当前执行器逐数重现"):
        run(paired)


def test_legacy_policy_requires_two_frozen_receipts_and_never_runtime_defaults(paired, monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_round as rounds

    portfolio = paired.old.report["candidate"].pop("portfolio")
    monkeypatch.setattr(rounds, "load", lambda _: {"run_id": "old-round", "incumbent": {"portfolio": portfolio}})
    monkeypatch.setattr(comparison.panel, "source_scope", lambda _: (None, None, {"portfolio": portfolio}, None))
    monkeypatch.setattr(comparison.study, "BASE_PORTFOLIO", replace(comparison.study.BASE_PORTFOLIO, participation=.5))
    policy, _, receipt = comparison._policy(paired.old, paired.incumbent["manifest"])
    assert policy.participation == .02 and receipt["basis"].startswith("legacy_policy_recovered")
    monkeypatch.setattr(comparison.panel, "source_scope", lambda _: (None, None, {"portfolio": portfolio | {"participation": .01}}, None))
    with pytest.raises(ValueError, match="交叉核验"):
        comparison._policy(paired.old, paired.incumbent["manifest"])
