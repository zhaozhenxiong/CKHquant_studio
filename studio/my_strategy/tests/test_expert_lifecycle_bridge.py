"""Workbench integration must preserve identities and never invent publication checks."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from my_strategy.model_registry.registry import ModelRegistry
from my_strategy.model_registry import strategy_lifecycle as core
from my_strategy.research_workbench import expert_lifecycle as bridge


@pytest.fixture
def round_fixture(tmp_path, monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_round, expert_lifecycle_checks

    registry = ModelRegistry(tmp_path / "models.sqlite", snapshot_path=None)
    root = tmp_path / "round"
    (root / "reports").mkdir(parents=True)
    (root / "config").mkdir()
    for path in (root / expert_full_rag_round.REPORT, root / expert_full_rag_round.SELECTION):
        path.write_text("{}", encoding="utf-8")
    source = {"source_run_id": "source", "max_fit_end": "2025-01-01", "market_sources": {"panel": "x"},
              "rag_index_revision": "index", "rag_panel_run_id": "panel", "scores_sha256": "scores"}
    fold = {"verification": {"cash_verified": True, "equity_verified": True, "next_session_verified": True},
            "decision_verification": {"verified": True}}
    candidates = [{"entrypoint": name, "mode": "standard", "development_net_return": .10 - number / 100,
                   "params": {"knn_weight_pct": 68, "rag_weight_pct": 5, "top_n": 5, "rebalance_days": 10,
                              "max_weight": .15, "max_industry_weight": .15},
                   "development_folds": {"oos_1": deepcopy(fold)}}
                  for number, name in enumerate(("single", "trend", "blend_weight", "portfolio", "joint"))]
    record = {"run_id": "round", "standard": source, "trend": source,
              "frozen_at": "2026-12-12T15:00:00+08:00", "universe_sha256": "pool", "scope_count": 3902,
              "comparison_cost": "double", "initial_cash": 1e6, "expense_model": {"commission": .0003},
              "execution_evidence": {"execution": "v1"},
              "development": {"windows": {"oos_1": {"start": "2025-03-03", "end": "2025-06-30"}},
                              "candidates": candidates, "baseline": {"development_net_return": .05}}}
    monkeypatch.setattr(expert_full_rag_round, "load", lambda _: record)
    monkeypatch.setattr(bridge.latent_api, "_run_folder", lambda _: root)
    monkeypatch.setattr(bridge, "_source_bundle", lambda _: ([bridge._artifact(root / expert_full_rag_round.REPORT)], True, "expert-version"))
    monkeypatch.setattr(bridge, "resolve_package_backtest", lambda *args: {"model_id": "f" * 16})
    monkeypatch.setattr(expert_lifecycle_checks, "development_checks", lambda *args: {"risk_constraints": True, "decision_reconciled": True})
    return registry, record


def test_all_five_candidates_register_without_publishing(round_fixture):
    registry, _ = round_fixture
    result = bridge.register_round("round", registry)
    assert len(result["candidates"]) == 5
    assert core.resolve("research_best", registry)["package_id"] == result["candidates"][0]["package_id"]
    assert core.resolve("production", registry) is None
    with registry._connect() as conn:
        rows = conn.execute("select evidence_json from strategy_evaluations").fetchall()
    assert len(rows) == 5 and all(json.loads(row[0])["checks"]["independent_oos"] is False for row in rows)


def test_confirmation_registration_cannot_reselect_research(round_fixture):
    registry, _ = round_fixture
    bridge.register_round("round", registry)
    before = core.resolve("research_best", registry)
    bridge.register_round("round", registry, select_research=False)
    assert core.resolve("research_best", registry) == before


def test_round_uses_submission_revision_for_research_cas(round_fixture):
    registry, record = round_fixture
    bridge.register_round("round", registry)
    before = core.resolve("research_best", registry)
    record["research_base_revision"] = 0
    record["frozen_at"] = "2026-12-12T16:00:00+08:00"
    record["development"]["candidates"][0]["params"]["rag_weight_pct"] = 10
    result = bridge.register_round("round", registry)
    assert result["decision"]["state"] == "research_changed"
    assert core.resolve("research_best", registry) == before


def test_missing_risk_evidence_cannot_choose_research(round_fixture, monkeypatch):
    from my_strategy.research_workbench import expert_lifecycle_checks

    registry, _ = round_fixture
    monkeypatch.setattr(expert_lifecycle_checks, "development_checks", lambda *args: {"risk_constraints": False, "decision_reconciled": True})
    result = bridge.register_round("round", registry)
    assert result["decision"]["state"] == "invalid_evidence"
    assert core.resolve("research_best", registry) is None


def test_frozen_portfolio_survives_changed_runtime_defaults(round_fixture, monkeypatch):
    from dataclasses import asdict, replace
    from my_strategy.research_workbench import expert_full_rag_study as study

    registry, record = round_fixture
    for candidate in record["development"]["candidates"]:
        candidate["portfolio"] = asdict(study.BASE_PORTFOLIO)
    first = bridge.register_round("round", registry, select_research=False)
    monkeypatch.setattr(study, "BASE_PORTFOLIO", replace(study.BASE_PORTFOLIO, cash_buffer=.12, participation=.01))
    second = bridge.register_round("round", registry, select_research=False)
    assert first["candidates"] == second["candidates"]


def test_rewritten_model_manifest_cannot_escape_sealed_report(tmp_path, monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_panel, expert_research

    report_path, config_path = tmp_path / "report.json", tmp_path / "config/study.json"
    config_path.parent.mkdir()
    report = {"prediction_key": "original", "prediction_evidence_sha256": "original-hash"}
    config = {"prediction_key": "original"}
    report_path.write_text(json.dumps(report), encoding="utf-8")
    config_path.write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / expert_research.PREDICTION_EVIDENCE).write_text(json.dumps({"prediction_key": "original", "files": {"models/a": {"sha256": "rewritten"}}}), encoding="utf-8")
    monkeypatch.setattr(expert_full_rag_panel, "source_scope", lambda _: (tmp_path, report, config, {}))
    monkeypatch.setattr(bridge.expert_replay, "_report_path", lambda _: report_path)
    with pytest.raises(ValueError, match="闭合"):
        bridge._source_bundle({"source_run_id": "source", "source_sha256": bridge._artifact(report_path)["sha256"],
                               "source_config_sha256": bridge._artifact(config_path)["sha256"]})


def test_research_stays_readable_until_new_replay_is_ready(round_fixture, monkeypatch):
    registry, _ = round_fixture
    bridge.register_round("round", registry)
    previous = core.resolve("research_best", registry)

    def pending(*args):
        raise bridge.latent_api.RouteError(409, "lifecycle_replay_pending", "pending")

    monkeypatch.setattr(bridge, "resolve_package_backtest", pending)
    result = bridge.register_round("round", registry)
    assert result["decision"]["state"] == "replay_pending"
    assert core.resolve("research_best", registry) == previous


def test_new_round_cannot_replace_legacy_best_without_paired_comparison(round_fixture, monkeypatch):
    from my_strategy.research_workbench import expert_research_comparison

    registry, record = round_fixture
    first = bridge.register_round("round", registry)
    previous = core.resolve("research_best", registry)
    record["frozen_at"] = "2026-12-12T18:00:00+08:00"

    def unavailable(*args):
        raise ValueError("旧评分无法核验")

    monkeypatch.setattr(expert_research_comparison, "compare", unavailable)
    result = bridge.register_round("round", registry)
    assert result["candidates"][0]["package_id"] != first["candidates"][0]["package_id"]
    assert result["backtest_model_id"] == "f" * 16
    assert result["decision"] == {"state": "comparison_pending", "reason": "旧评分无法核验"}
    assert core.resolve("research_best", registry) == previous


def test_paired_lower_return_preserves_old_best_and_candidate_link(round_fixture, monkeypatch):
    from my_strategy.research_workbench import expert_research_comparison

    registry, record = round_fixture
    bridge.register_round("round", registry)
    previous = core.resolve("research_best", registry)
    record["frozen_at"] = "2026-12-12T18:00:00+08:00"

    def paired(sealed, package_id, incumbent, metadata, registry):
        evaluation = core.record_evaluation(package_id, {
            "schema": core.EVALUATION_SCHEMA, "policy_version": core.POLICY,
            "package_id": package_id, "compared_incumbent_id": incumbent["package_id"], "comparison_id": "paired",
            "candidate_net_return": .10, "incumbent_net_return": .20,
            "checks": dict.fromkeys(core.CHECKS, True) | {"independent_oos": False},
            "report": bridge._artifact(bridge.latent_api._run_folder("round") / "reports/expert_full_rag_round.json"),
        }, registry)
        return {"evaluation_id": evaluation["evaluation_id"], "candidate_net_return": .10, "incumbent_net_return": .20}

    monkeypatch.setattr(expert_research_comparison, "compare", paired)
    result = bridge.register_round("round", registry)
    assert result["decision"]["state"] == "not_replaced" and "保留原默认" in result["decision"]["reason"]
    assert result["backtest_model_id"] == "f" * 16 and len(result["candidates"]) == 5
    assert core.resolve("research_best", registry) == previous


def test_changed_ledger_is_not_rehashed_as_new_evidence(tmp_path):
    path = tmp_path / "daily.parquet"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="账本"):
        bridge._bound_artifact(tmp_path, {"path": path.name, "sha256": "0" * 64})


def test_manual_request_survives_disabled_automatic_training(monkeypatch):
    from my_strategy.research_workbench import expert_training_scheduler as scheduler

    calls = []
    monkeypatch.setattr(scheduler.expert_joint_evolution, "_state", lambda: {"training_enabled": False})
    monkeypatch.setattr(scheduler.expert_joint_evolution, "_latest_update", lambda: {})
    monkeypatch.setattr(scheduler.expert_retraining, "_read", lambda: {"manual_requested": True, "target_day": "2026-12-11"})
    monkeypatch.setattr(scheduler.expert_retraining, "recover", lambda day, **opts: calls.append((day, opts)) or {"state": "training"})
    assert scheduler.recover()["training_state"] == "training"
    assert calls == [("2026-12-11", {"enabled": False})]


def test_training_recovers_empty_database_left_during_bootstrap(tmp_path, monkeypatch):
    import sqlite3
    from my_strategy.research_workbench import expert_retraining as training

    path = tmp_path / "state.json"
    with sqlite3.connect(path.with_suffix(".sqlite")):
        pass
    monkeypatch.setattr(training, "STATE", path)
    assert training._read() == {}
    training._save({"state": "queued", "jobs": {}})
    assert training._read()["state"] == "queued"


def test_training_json_failure_does_not_undo_committed_state(tmp_path, monkeypatch):
    from my_strategy.research_workbench import expert_retraining as training

    monkeypatch.setattr(training, "STATE", tmp_path / "state.json")

    def full(*args):
        raise OSError("disk full")

    monkeypatch.setattr(training, "write_json", full)
    result = training._save({"state": "training", "jobs": {"standard": "job"}})
    assert result["compatibility_snapshot"]["status"] == "failed"
    assert training._read()["jobs"] == {"standard": "job"}


def test_training_state_releases_database_handle_after_read_and_write(tmp_path, monkeypatch):
    from my_strategy.research_workbench import expert_retraining as training

    monkeypatch.setattr(training, "STATE", tmp_path / "state.json")
    training._save({"state": "completed", "jobs": {}})
    assert training._read()["state"] == "completed"
    archived = training.STATE.with_suffix(".sqlite").rename(tmp_path / "backup.sqlite")
    assert archived.is_file()


def test_worker_exit_between_report_and_package_is_not_complete(tmp_path, monkeypatch):
    from my_strategy.research_workbench import expert_api

    monkeypatch.setattr(expert_api, "RUNS", tmp_path)
    run = "source"
    root = tmp_path / run
    (root / "reports").mkdir(parents=True)
    (root / expert_api.RESEARCH_REPORT).write_text("{}", encoding="utf-8")
    (root / "status.json").write_text('{"status":"completed"}', encoding="utf-8")
    job = {"job_id": run, "run_id": run, "kind": "research", "status": "completed", "message": "done",
           "created_at": "2026-12-12T15:00:00+08:00", "spec": {"lifecycle_required": True}}
    assert expert_api._status(job)["status"] == "failed"
    (root / "reports/report.package.json").write_text(json.dumps({"run_id": run, "status": "registered"}), encoding="utf-8")
    assert expert_api._status(job)["status"] == "completed"


def test_pending_replay_recovers_without_reselecting_parameters(monkeypatch):
    from contextlib import nullcontext
    from my_strategy.research_workbench import expert_joint_evolution as evolution, expert_full_rag_auto as auto, expert_full_rag_round

    clock = [100]
    calls = []
    record = {"run_id": "round", "selected": {"params": {"rag_weight_pct": 5}}}
    state = {"rag_round": {"round_id": "round"}, "candidate_replay": {
        "round_id": "round", "target": "2026-12-11", "fingerprint": "index", "status": "pending", "attempts": 1, "last_attempt": 0}}
    monkeypatch.setattr(evolution.time, "time", lambda: clock[0])
    monkeypatch.setattr(evolution, "_state", lambda: deepcopy(state))
    monkeypatch.setattr(evolution, "_save", lambda value: state.update(value))
    monkeypatch.setattr(evolution.latent_api, "_submission", nullcontext)
    monkeypatch.setattr(expert_full_rag_round, "load", lambda _: record)

    def prepare(sealed, day):
        calls.append((deepcopy(sealed), day))
        if len(calls) == 1:
            raise OSError("temporary source busy")

    monkeypatch.setattr(auto, "_prepare_rehearsal", prepare)
    monkeypatch.setattr(bridge, "register_round", lambda _: {"decision": {"state": "selected"}})
    assert evolution._retry_candidate_replay(state, "2026-12-11", "index")["status"] == "pending"
    clock[0] = 130
    evolution._retry_candidate_replay(state, "2026-12-11", "index")
    assert len(calls) == 1
    clock[0] = 161
    assert evolution._retry_candidate_replay(state, "2026-12-11", "index")["status"] == "completed"
    assert len(calls) == 2 and calls[0] == calls[1]
    assert record["selected"]["params"] == {"rag_weight_pct": 5}


def test_sqlite_lock_does_not_kill_background_recovery(monkeypatch):
    import sqlite3
    from my_strategy.research_workbench import expert_training_scheduler as scheduler

    calls, optimization = [], []

    class Stop:
        count = 0

        def is_set(self):
            return self.count >= 2

        def wait(self, seconds):
            self.count += 1

    def recover():
        calls.append(True)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(scheduler, "recover", recover)
    monkeypatch.setattr(scheduler.expert_joint_evolution, "recover", lambda: optimization.append(True))
    scheduler._loop(Stop())
    assert len(calls) == 2 and len(optimization) == 2


def test_new_production_keeps_full_oof_replay_before_forward_archive(monkeypatch):
    from types import SimpleNamespace
    from my_strategy.research_workbench import production_backtest as backtest

    params = {"top_n": 5, "rebalance_days": 10, "max_weight": .15, "max_industry_weight": .15,
              "knn_weight_pct": 68, "rag_weight_pct": 5}
    chosen = {"package_id": "package", "revision": 2, "channel": "production", "manifest": {
        "run_id": "round", "model_ref": "round:joint", "kind": "expert_full_rag", "label": "RAG",
        "source_expert": {"source_run_id": "source"}, "blend": {"knn_weight_pct": 68},
        "rag": {"weight_pct": 5}, "portfolio": {key: params[key] for key in ("top_n", "rebalance_days", "max_weight", "max_industry_weight")}}}

    class Registry:
        def find_by_name(self, *args):
            pytest.fail("The short forward archive must not precede complete OOF replay")

    def missing(*args):
        raise bridge.latent_api.RouteError(404, "missing", "not a legacy model reference")

    monkeypatch.setattr(backtest, "_pinned", missing)
    monkeypatch.setattr(backtest, "_rehearsals", lambda: [{"round_id": "round", "start": "2025-03-03", "sessions": 435,
        "candidate": {"source_run_id": "source", "params": params}}])
    monkeypatch.setattr(backtest, "_rehearsal_archive", lambda *args: SimpleNamespace(metadata={"model_id": "archive", "start": "2025-03-03", "sessions": 435}))
    monkeypatch.setattr(core, "resolve", lambda *args: chosen | {"label": "RAG", "evidence_level": "independent_oos"})
    result = bridge._backtest(chosen, Registry())
    assert result["model_id"] == "archive" and result["sessions"] == 435 and result["status"] == "approved"
    assert result["publication_evidence_level"] == "independent_oos"
    assert result["evidence_level"] != "independent_oos"


def test_damaged_legacy_replay_returns_explicit_unavailable(monkeypatch):
    from my_strategy.research_workbench import production_backtest as backtest

    def corrupt(*args):
        raise ValueError("changed ledger")

    monkeypatch.setattr(backtest, "_pinned", corrupt)
    chosen = {"package_id": "legacy", "manifest": {"model_ref": "archive", "kind": "archived_rag",
               "evidence_level": "legacy_research"}}
    with pytest.raises(bridge.latent_api.RouteError) as error:
        bridge._backtest(chosen, object())
    assert error.value.status == 503 and error.value.code == "lifecycle_archive_unverified"


def test_context_isolates_alias_clocks_training_and_effective_promotion(monkeypatch):
    from my_strategy.research_workbench import (cli, expert_joint_evolution, expert_retraining, training_snapshot,
                                                production_backtest_run, expert_full_rag_confirmation)

    def version(name, fit):
        return {"package_id": name, "run_id": name, "kind": "expert_full_rag",
                "manifest": {"run_id": name, "kind": "expert_full_rag", "source_expert": {"fit_end": fit}}}

    monkeypatch.setattr(core, "context", lambda: {"production": version("live", "2026-07-28"),
                        "research_best": version("dev", "2026-05-13"), "events": [],
                        "policy": {"required_checks": ["cash"]}})
    monkeypatch.setattr(expert_joint_evolution, "_state", lambda: {"state": "waiting_confirmation",
                        "enabled": False, "rag_round_enabled": True, "promotion_enabled": True,
                        "rag_round": {"status": "waiting", "confirmation_sessions": 20, "first_session": "2026-12-14"}})
    monkeypatch.setattr(expert_retraining, "status", lambda: {"state": "completed", "snapshot_id": "selected"})
    monkeypatch.setattr(training_snapshot, "latest", lambda: {"identity": {"end": "2026-12-12"}})
    monkeypatch.setattr(training_snapshot, "load", lambda snapshot_id, *, verify:
                        {"identity": {"end": "2026-12-10" if snapshot_id == "selected" else "2026-12-11"}})
    monkeypatch.setattr(cli, "_market", lambda: {"latest_date": "2026-12-11"})
    monkeypatch.setattr(bridge, "_verified_archive", lambda manifest: SimpleNamespace(metadata={
        "model_id": manifest["run_id"], "round_id": manifest["run_id"],
        "label": manifest["run_id"], "end": "2026-12-07"}))
    monkeypatch.setattr(production_backtest_run, "archive_configuration", lambda archive:
                        {"end": "2026-12-11" if archive.metadata["model_id"] == "dev" else "2026-12-09"})
    monkeypatch.setattr(expert_full_rag_confirmation, "calendar_warning", lambda _: "日历不足", raising=False)
    result = bridge.context()
    assert result["training"]["snapshot_date"] == "2026-12-10"
    assert "model_fit_end" not in result["training"] and "score_end" not in result["training"]
    assert (result["production"]["model_fit_end"], result["production"]["score_end"]) == ("2026-07-28", "2026-12-09")
    assert (result["research_best"]["model_fit_end"], result["research_best"]["score_end"]) == ("2026-05-13", "2026-12-11")
    assert result["policy"]["configured"] and not result["policy"]["enabled"]
    assert result["automation"] == dict(enabled=False, training_enabled=False, rag_round_enabled=True,
                                        promotion_enabled=True)
    assert result["policy"]["required_checks"] == ["cash"] and result["policy"]["calendar_warning"] == "日历不足"


def test_pending_training_cannot_replace_frozen_experts_in_confirmation(monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_round

    monkeypatch.setattr(expert_full_rag_round, "load", lambda _: {
        "incumbent": {"strategy_package_id": "incumbent", "strategy_revision": 2},
        "standard": {"source_run_id": "old"}, "trend": {"source_run_id": "old-trend"}})
    status = {"round_id": "locked", "status": "collecting", "observed_sessions": 2}
    pair = {"standard_run_id": "new", "trend_run_id": "new-trend"}
    result = bridge._confirmation(status, {"state": "completed", "source_pair": pair})
    assert result["incumbent_id"] == "incumbent" and result["incumbent_revision"] == 2
    assert result["source_pair"]["trend_run_id"] == "old-trend"
    assert result["queued_source_pair"] == pair and result["observed_sessions"] == 2
    assert "queued_source_pair" not in bridge._confirmation(status, {"state": "training", "source_pair": pair})
    # An A→B→A rollback changes the revision even when the package ID matches again.
    live = {"package_id": "incumbent", "revision": 4}
    assert bridge._confirmation(status, {}, live)["incumbent_changed"]
    assert not bridge._confirmation(status, {}, {**live, "revision": 2})["incumbent_changed"]


def test_manual_inventory_matches_locked_trials_without_exposing_returns(monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_round

    standard = {"params": {"rag_weight_pct": 5}, "development_net_return": 1.0}
    trials = [standard, standard | {"manual_package_id": "same"},
              standard | {"manual_package_id": "different", "mode": "supertrend"}]
    monkeypatch.setattr(expert_full_rag_round, "load", lambda _: {
        "incumbent": {"model_id": "live"}, "standard": {"source_run_id": "old"}, "trend": {"source_run_id": "t"},
        "development": {"candidates": [{"mode": "standard", "trials": trials}], "manual_candidates": [
            {"package_id": "same"}, {"package_id": "different"}, {"package_id": "bad", "reason": "不同股票池"}]}})
    result = bridge._confirmation({"round_id": "locked"}, {}, manual_ids=["same", "different", "bad", "new"])
    assert result["search_summary"] == {"total_trials": 3, "unique_trials": 2}
    assert {row["package_id"]: row["state"] for row in result["manual_queue"]} == {
        "same": "duplicate", "different": "replayed", "bad": "rejected", "new": "pending"}
    assert "development_net_return" not in str(result["manual_queue"])


def test_missing_search_metadata_does_not_hide_locked_incumbent(monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_round

    monkeypatch.setattr(expert_full_rag_round, "load", lambda _: {
        "incumbent": {"model_id": "live"}, "standard": {"source_run_id": "a"}, "trend": {"source_run_id": "b"},
        "development": {"candidates": [{"mode": "standard", "trials": [{}]}]}})
    result = bridge._confirmation({"round_id": "locked"}, {})
    assert result["incumbent_id"] == "live" and "待核验" in result["source_warning"]
    assert not result["search_summary"]


def test_archive_coverage_preserves_gap_and_native_replay_is_not_marked_as_new_fit(monkeypatch):
    from my_strategy.research_workbench import expert_joint_evolution, production_backtest_run

    monkeypatch.setattr(expert_joint_evolution, "latest_evidence_day", lambda _: "2026-12-11")
    native = bridge._version_clocks("native", {"legacy_release": {"status": "production_fallback", "as_of": "2026-11-20",
        "model_versions": [{"training_max_label_date": "2026-07-28"}]}})
    assert (native["model_fit_end"], native["score_end"], native["replay_end"]) == ("2026-07-28", "2026-11-20", "2026-12-11")
    monkeypatch.setattr(bridge, "_verified_archive", lambda _: SimpleNamespace(metadata={
        "model_id": "archive", "round_id": "round", "end": "2026-12-08", "label": "RAG"}))
    monkeypatch.setattr(production_backtest_run, "archive_configuration", lambda _: {
        "end": "2026-12-09", "coverage": {"reason": "缺少行情", "next_session": "2026-12-10"}})
    clocks = bridge._version_clocks("rag", {"kind": "expert_full_rag", "run_id": "round"})
    assert clocks["score_end"] == "2026-12-09" and "2026-12-10" in clocks["coverage_reason"]


def test_clocks_share_one_verified_archive_per_request_and_reject_changed_evidence(monkeypatch):
    from my_strategy.research_workbench import production_backtest, production_backtest_run

    calls = []
    archive = SimpleNamespace(metadata={"model_id": "saved", "round_id": "run", "label": "full",
                                        "end": "2026-12-11"}, full=True)

    def lookup(model, registry):
        calls.append(model)
        return archive

    monkeypatch.setattr(production_backtest, "_pinned", lookup)
    monkeypatch.setattr(production_backtest_run, "_historical", lambda _: False)
    monkeypatch.setattr(production_backtest_run, "_recent_results", lambda _: pytest.fail("unnecessary job scan"))
    manifest = {"kind": "expert_full_rag", "model_ref": "saved", "run_id": "run"}
    assert bridge._version_clocks("full", manifest)["replay_end"] == "2026-12-11"
    assert calls == ["saved"]
    archive.metadata["round_id"] = "other"
    result = bridge._version_clocks("full", manifest)
    assert calls == ["saved", "saved"] and "replay_end" not in result
    assert "轮次" in result["coverage_reason"]


def test_completed_training_does_not_hide_running_candidate_optimization(tmp_path, monkeypatch):
    from my_strategy.research_workbench import cli, expert_joint_evolution, expert_retraining, training_snapshot

    root = tmp_path / "round"
    root.mkdir()
    (root / "status.json").write_text(json.dumps({"message": "正在评估开发参数", "progress": {"completed": 7, "total": 17}}), encoding="utf-8")
    monkeypatch.setattr(bridge.latent_api, "_run_folder", lambda _: root)
    monkeypatch.setattr(core, "context", lambda: {"production": None, "research_best": None, "events": []})
    monkeypatch.setattr(expert_joint_evolution, "_state", lambda: {
        "state": "preparing", "rag_build": {"round_id": "round"}, "promotion_enabled": True,
        "candidate_replay": {"round_id": "round", "package_id": "package", "model_id": "f" * 16}})
    monkeypatch.setattr(core, "package", lambda _: {"package_id": "package", "manifest": {"run_id": "round", "label": "RAG"}})
    monkeypatch.setattr(expert_retraining, "status", lambda: {"state": "completed"})
    monkeypatch.setattr(training_snapshot, "latest", lambda: None)
    monkeypatch.setattr(cli, "_market", lambda: {"latest_date": "2026-12-11"})
    result = bridge.context()
    assert result["training"]["state"] == "completed"
    assert result["optimization"] == {"state": "preparing", "round_id": "round",
        "message": "正在评估开发参数", "progress": {"completed": 7, "total": 17}}
    assert result["research_best"] is None and result["latest_candidate"]["model_id"] == "f" * 16
    assert result["latest_candidate"]["status"] == "candidate"


@pytest.mark.parametrize("active", [False, True])
def test_explicit_replay_recovery_preserves_sealed_selection(tmp_path, monkeypatch, active):
    from contextlib import nullcontext
    from my_strategy.research_workbench import expert_joint_evolution as evolution

    monkeypatch.setattr(evolution, "_STATE", tmp_path / "state.json")
    monkeypatch.setattr(evolution.latent_api, "_submission", nullcontext)
    monkeypatch.setattr(evolution, "_alive", lambda _: active)
    calls = []
    monkeypatch.setattr(evolution, "recover", lambda: calls.append(True))
    frozen = {"round_id": "round", "selected": {"params": {"rag_weight_pct": 5}}}
    original = {"enabled": True, "rag_round_enabled": True, "rag_round": frozen,
                "candidate_replay": {"round_id": "round", "status": "blocked", "attempts": 3, "reason": "bad inputs"}}
    evolution._save(original)
    result = evolution.request_replay_recovery("round")
    state = evolution._state()
    assert state["rag_round"] == frozen
    assert result["status"] == ("already_running" if active else "queued")
    assert state["candidate_replay"]["attempts"] == (3 if active else 0)
    assert calls == ([] if active else [True])
    before = evolution._STATE.read_bytes()
    with pytest.raises(bridge.latent_api.RouteError) as error:
        evolution.request_replay_recovery("stale-round")
    assert error.value.code == "replay_round_changed" and evolution._STATE.read_bytes() == before


def test_replay_recovery_endpoint_only_accepts_a_pinned_round(monkeypatch):
    from my_strategy.research_workbench import expert_api, expert_joint_evolution as evolution

    class Handler:
        def _json(self, status, data):
            self.response = (status, data)

    calls = []
    monkeypatch.setattr(evolution, "request_replay_recovery", lambda value: calls.append(value) or {"status": "queued"})
    handler = Handler()
    for body in ({}, {"expected_round_id": "../other"}, {"expected_round_id": "round", "force": True}):
        monkeypatch.setattr(expert_api, "_json_body", lambda *_, value=body, **__: value)
        assert expert_api.handle_post(handler, "/api/expert/replay-recovery")
        assert handler.response[0] == 400 and not calls
    monkeypatch.setattr(expert_api, "_json_body", lambda *_, **__: {"expected_round_id": "round"})
    assert expert_api.handle_post(handler, "/api/expert/replay-recovery")
    assert handler.response == (202, {"status": "queued"}) and calls == ["round"]


def test_lifecycle_database_failure_is_a_structured_response(monkeypatch):
    import sqlite3
    from my_strategy.research_workbench import expert_api, expert_joint_evolution as evolution

    class Handler:
        def _json(self, status, data):
            self.response = (status, data)

    def locked(*args):
        raise sqlite3.OperationalError("database is locked")

    handler = Handler()
    monkeypatch.setattr(bridge, "context", locked)
    assert expert_api.handle_get(handler, "/api/expert/lifecycle", "")
    assert handler.response[0] == 503 and handler.response[1]["code"] == "expert_registry_unavailable"
    monkeypatch.setattr(expert_api, "_json_body", lambda *_, **__: {"expected_round_id": "round"})
    monkeypatch.setattr(evolution, "request_replay_recovery", locked)
    assert expert_api.handle_post(handler, "/api/expert/replay-recovery")
    assert handler.response[0] == 503 and handler.response[1]["code"] == "expert_registry_unavailable"
