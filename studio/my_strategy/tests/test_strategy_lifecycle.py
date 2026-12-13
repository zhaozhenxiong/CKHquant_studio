"""The complete strategy is published once, independently of expert pointers."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import sqlite3

import pytest

from my_strategy.model_registry import expert_release, strategy_lifecycle as lifecycle
from my_strategy.model_registry.registry import ModelRegistry
from my_strategy.tests.test_expert_result_package import workspace


@pytest.fixture
def store(tmp_path):
    registry = ModelRegistry(tmp_path / "models.sqlite", snapshot_path=tmp_path / "models.json")
    artifact = tmp_path / "sealed.json"
    artifact.write_text('{"sealed":true}', encoding="utf-8")
    receipt = {"path": str(artifact), "sha256": sha256(artifact.read_bytes()).hexdigest()}
    manifest = {
        "schema": lifecycle.SCHEMA, "run_id": "test-round", "kind": "expert_full_rag", "label": "Full RAG",
        "model_ref": "frozen-variant", "policy_version": lifecycle.POLICY,
        "source_expert": {"source_run_id": "expert", "model_version": "v1", "artifacts": [receipt]},
        "data_revision": "data1", "universe": {"fingerprint": "pool1", "count": 3902},
        "features": {"version": "v1", "columns": ["knn_rank"]},
        "rag": {"weight_pct": 5, "index_revision": "index1"},
        "blend": {"knn_weight_pct": 68, "multimodal_weight_pct": 32},
        "portfolio": {"top_n": 5}, "execution": {"fill_timing": "next_open"},
        "coverage": {"start": "2025-03-03", "end": "2026-12-11"},
        "artifacts": [receipt], "evidence_level": "development",
    }
    native = deepcopy(manifest) | {"run_id": "native", "label": "Legacy native", "evidence_level": "legacy_operational"}
    return registry, manifest, native, receipt


def imported(store):
    registry, _, native, _ = store
    result = lifecycle.migrate(native, backup_dir=registry.path.parent / "backup", apply=True, registry=registry)
    return result["aliases"]["production"]


def evaluated(store, *, name="candidate", candidate=.2, incumbent=.1, independent=True, comparison="same", package_id=None, compared=None):
    registry, manifest, _, receipt = store
    if package_id is None:
        package_id = lifecycle.register_package(manifest | {"run_id": name, "model_ref": name}, registry)["package_id"]
    if compared is None:
        current = lifecycle.resolve(registry=registry)
        compared = current["package_id"] if current else None
    evidence = {
        "schema": lifecycle.EVALUATION_SCHEMA, "policy_version": lifecycle.POLICY,
        "package_id": package_id, "compared_incumbent_id": compared, "comparison_id": comparison,
        "candidate_net_return": candidate, "incumbent_net_return": incumbent,
        "checks": dict.fromkeys(lifecycle.CHECKS, True) | {"independent_oos": independent}, "report": receipt,
    }
    result = lifecycle.record_evaluation(package_id, evidence, registry)
    return package_id, result["evaluation_id"]


def test_migration_preview_backup_and_idempotence(store):
    registry, _, native, _ = store
    before = registry.path.read_bytes()
    preview = lifecycle.migrate(native, backup_dir=registry.path.parent / "backup", registry=registry)
    assert preview["state"] == "preview"
    assert lifecycle.resolve(registry=registry) is None
    assert registry.path.read_bytes() == before
    native_id = imported(store)
    assert lifecycle.resolve(registry=registry)["package_id"] == native_id
    with sqlite3.connect(next((registry.path.parent / "backup").glob("*.sqlite"))) as conn:
        assert conn.execute("select count(*) from strategy_aliases").fetchone()[0] == 0
    assert lifecycle.migrate(native, backup_dir=registry.path.parent / "backup", apply=True, registry=registry)["state"] == "already_migrated"
    with pytest.raises(ValueError, match="不能覆盖"):
        lifecycle.migrate(native | {"run_id": "other"}, backup_dir=registry.path.parent / "backup", apply=True, registry=registry)


def test_initial_import_correction_is_backed_up_cas_and_forbidden_after_activation(store):
    native_id = imported(store)
    registry, _, native, _ = store
    corrected = native | {"label": "Actual operational 68/32", "run_id": "actual-native"}
    preview = lifecycle.correct_import(corrected, expected_package_id=native_id, expected_revision=1,
                                      backup_dir=registry.path.parent / "backup", registry=registry)
    assert preview["state"] == "preview"
    assert lifecycle.resolve(registry=registry)["package_id"] == native_id
    with pytest.raises(ValueError, match="已变化"):
        lifecycle.correct_import(corrected, expected_package_id=native_id, expected_revision=0,
                                 backup_dir=registry.path.parent / "backup", apply=True, registry=registry)
    result = lifecycle.correct_import(corrected, expected_package_id=native_id, expected_revision=1,
                                      backup_dir=registry.path.parent / "backup", apply=True, registry=registry)
    assert result["state"] == "import_corrected" and result["revision"] == 2
    assert lifecycle.events(registry)[0]["previous_package_id"] == native_id
    assert lifecycle.rollback(expected_package_id=result["package_id"], expected_revision=2,
                              expected_target_package_id=native_id, registry=registry)["state"] == "no_predecessor"
    candidate, evaluation = evaluated(store)
    lifecycle.activate(candidate, expected_package_id=result["package_id"], expected_revision=2,
                       evaluation_id=evaluation, registry=registry)
    with pytest.raises(ValueError, match="实际发布或回滚"):
        lifecycle.correct_import(corrected, expected_package_id=candidate, expected_revision=3,
                                 backup_dir=registry.path.parent / "backup", apply=True, registry=registry)


def test_research_requires_paired_incumbent_even_when_explicitly_starting_new_cohort(store):
    native_id = imported(store)
    registry = store[0]
    first, first_eval = evaluated(store, independent=False)
    assert lifecycle.consider_research(first, first_eval, registry)["state"] == "selected"
    assert lifecycle.resolve(registry=registry)["package_id"] == native_id
    second, second_eval = evaluated(store, name="lower", candidate=.19, incumbent=.2, compared=first, independent=False)
    assert lifecycle.consider_research(second, second_eval, registry, expected_revision=1)["state"] == "not_replaced"
    next_id, next_eval = evaluated(store, name="next", candidate=.1, independent=False, comparison="new-data")
    assert lifecycle.consider_research(next_id, next_eval, registry)["state"] == "comparison_pending"
    assert lifecycle.consider_research(next_id, next_eval, registry, new_cohort=True, expected_revision=0)["state"] == "research_changed"
    assert lifecycle.consider_research(next_id, next_eval, registry, new_cohort=True, expected_revision=1)["state"] == "comparison_pending"
    _, paired = evaluated(store, package_id=next_id, candidate=.200000001, incumbent=.2, compared=first,
                           independent=False, comparison="new-data")
    selected = lifecycle.consider_research(next_id, paired, registry, expected_revision=1)
    assert selected["state"] == "selected" and selected["revision"] == 2


def test_legacy_research_import_without_evaluation_still_requires_paired_gain(store):
    registry, manifest, native, _ = store
    legacy = manifest | {"evidence_level": "legacy_research", "run_id": "legacy-best"}
    lifecycle.migrate(native, research_best=legacy, backup_dir=registry.path.parent / "backup", apply=True, registry=registry)
    current = lifecycle.resolve("research_best", registry)
    candidate, evaluation = evaluated(store, independent=False)
    assert lifecycle.consider_research(candidate, evaluation, registry, expected_revision=1, new_cohort=True)["state"] == "comparison_pending"
    for gain in (0., -.01):
        _, paired = evaluated(store, package_id=candidate, candidate=.8 + gain, incumbent=.8,
                              compared=current["package_id"], independent=False)
        assert lifecycle.consider_research(candidate, paired, registry, expected_revision=1)["state"] == "not_replaced"
    assert lifecycle.resolve("research_best", registry)["package_id"] == current["package_id"]


def test_promotion_requires_independent_evidence_and_accepts_any_gain(store):
    native_id = imported(store)
    registry = store[0]
    first, first_eval = evaluated(store, candidate=.100000001, independent=False)
    blocked = lifecycle.activate(first, expected_package_id=native_id, expected_revision=1, evaluation_id=first_eval, registry=registry)
    assert blocked["state"] == "evidence_incomplete" and blocked["blockers"] == ["independent_oos"]
    _, accepted_eval = evaluated(store, package_id=first, candidate=.100000001)
    result = lifecycle.activate(first, expected_package_id=native_id, expected_revision=1, evaluation_id=accepted_eval, registry=registry)
    assert result["state"] == "activated" and result["revision"] == 2
    assert lifecycle.resolve(registry=registry)["package_id"] == first
    snapshot = json.loads(registry.snapshot_path.read_text(encoding="utf-8"))
    assert snapshot["strategy_lifecycle"]["aliases"][0]["package_id"] == first


@pytest.mark.parametrize("gain", [0.0, -.001])
def test_tie_and_loss_cannot_publish(store, gain):
    native_id = imported(store)
    registry = store[0]
    candidate, evaluation = evaluated(store, candidate=.1 + gain)
    assert lifecycle.activate(candidate, expected_package_id=native_id, expected_revision=1, evaluation_id=evaluation, registry=registry)["state"] == "not_replaced"


def test_concurrent_candidates_have_one_cas_winner_and_rollback_prevents_resurrection(store):
    native_id = imported(store)
    registry = store[0]
    candidates = [evaluated(store, name=f"model-{i}") for i in range(2)]

    def activate(item):
        return lifecycle.activate(item[0], expected_package_id=native_id, expected_revision=1, evaluation_id=item[1], registry=registry)

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(activate, candidates))
    assert sorted(result["state"] for result in outcomes) == ["activated", "incumbent_changed"]
    winner = next(result for result in outcomes if result["state"] == "activated")
    restore = {"expected_package_id": winner["package_id"], "expected_target_package_id": native_id, "registry": registry}
    assert lifecycle.rollback(expected_revision=1, **restore)["state"] == "incumbent_changed"
    result = lifecycle.rollback(expected_revision=2, **restore)
    assert result["state"] == "rolled_back" and result["package_id"] == native_id and result["revision"] == 3
    winner_eval = next(evaluation for candidate, evaluation in candidates if candidate == winner["package_id"])
    assert lifecycle.activate(winner["package_id"], expected_package_id=native_id, expected_revision=3, evaluation_id=winner_eval, registry=registry)["state"] == "rolled_back"
    assert lifecycle.rollback(expected_package_id=native_id, expected_revision=3,
                              expected_target_package_id=winner["package_id"], registry=registry)["state"] == "no_predecessor"


def test_rollback_plan_follows_activation_ancestry_and_checks_target_inside_cas(store, monkeypatch):
    registry = store[0]
    monkeypatch.setattr(expert_release, "source_strategy", lambda *_args, **_kwargs: {})
    native = imported(store)
    second, evaluation = evaluated(store, name="second")
    lifecycle.activate(second, expected_package_id=native, expected_revision=1, evaluation_id=evaluation, registry=registry)
    third, evaluation = evaluated(store, name="third")
    lifecycle.activate(third, expected_package_id=second, expected_revision=2, evaluation_id=evaluation, registry=registry)

    def restore(current, revision, target):
        return lifecycle.rollback(expected_package_id=current, expected_revision=revision,
                                  expected_target_package_id=target, registry=registry)["state"]

    assert lifecycle.context(registry)["rollback"]["target_package_id"] == second
    assert restore(third, 3, native) == "rollback_target_changed"
    assert len(lifecycle.events(registry)) == 3
    assert restore(third, 3, second) == "rolled_back"
    assert restore(third, 3, second) == "incumbent_changed"
    # The last event points at the rejected third package, even if hidden by research history.
    assert lifecycle.context(registry)["rollback"]["target_package_id"] == native
    monkeypatch.setattr(lifecycle, "_events", lambda *_args: [])
    assert lifecycle.context(registry)["rollback"]["target_package_id"] == native
    assert restore(second, 4, native) == "rolled_back"
    plan = lifecycle.context(registry)["rollback"]
    assert plan["allowed"] is False and plan["state"] == "no_predecessor" and plan["reason"]
    assert lifecycle.resolve(registry=registry)["package_id"] == native


def test_context_lists_registered_manual_ids_without_reading_performance(store, monkeypatch):
    registry, manifest, _, _ = store
    monkeypatch.setattr(expert_release, "source_strategy", lambda *_args, **_kwargs: {})
    manual = manifest | {"kind": "expert_result", "variant": "joint",
                         "rag": manifest["rag"] | {"panel_run_id": "panel"}}
    candidate = lifecycle.register_package(manual, registry)["package_id"]
    lifecycle.register_package(manual | {"variant": "single"}, registry)
    lifecycle.register_package(manifest, registry)
    monkeypatch.setattr(lifecycle, "_evaluation", lambda *_: pytest.fail("inventory must not read performance"))
    assert lifecycle.context(registry)["manual_package_ids"] == [candidate]


def test_damaged_predecessor_disables_rollback_without_hiding_the_live_version(store, monkeypatch):
    registry, _, native, _ = store
    monkeypatch.setattr(expert_release, "source_strategy", lambda *_args, **_kwargs: {})
    original = registry.path.parent / "original.json"
    original.write_bytes(b"original")
    native["artifacts"] = [{"path": str(original), "sha256": sha256(original.read_bytes()).hexdigest()}]
    native_id = imported(store)
    candidate, evaluation = evaluated(store)
    lifecycle.activate(candidate, expected_package_id=native_id, expected_revision=1,
                       evaluation_id=evaluation, registry=registry)
    original.write_bytes(b"changed")
    context = lifecycle.context(registry)
    assert context["production"]["package_id"] == candidate
    assert not context["rollback"]["allowed"] and context["rollback"]["state"] == "restore_unavailable"
    assert lifecycle.rollback(expected_package_id=candidate, expected_revision=2,
                              expected_target_package_id=native_id, registry=registry)["state"] == "restore_unavailable"
    assert len(lifecycle.events(registry)) == 2


def test_missing_predecessor_evaluation_cannot_turn_a_promoted_package_into_an_import(store, monkeypatch):
    registry = store[0]
    monkeypatch.setattr(expert_release, "source_strategy", lambda *_args, **_kwargs: {})
    native = imported(store)
    first, evaluation = evaluated(store, name="first")
    lifecycle.activate(first, expected_package_id=native, expected_revision=1, evaluation_id=evaluation, registry=registry)
    last, evaluation = evaluated(store, name="last")
    lifecycle.activate(last, expected_package_id=first, expected_revision=2, evaluation_id=evaluation, registry=registry)
    with registry._connect() as conn:
        conn.execute("update strategy_events set evaluation_id=null where channel='production' and revision=2")
    assert lifecycle.context(registry)["rollback"]["state"] == "restore_unavailable"
    assert lifecycle.rollback(expected_package_id=last, expected_revision=3,
                              expected_target_package_id=first, registry=registry)["state"] == "restore_unavailable"
    assert lifecycle.resolve(registry=registry)["package_id"] == last


def test_tampered_artifact_or_evaluation_never_changes_alias(store):
    native_id = imported(store)
    registry, _, _, receipt = store
    candidate, evaluation = evaluated(store)
    from pathlib import Path

    Path(receipt["path"]).write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="摘要不符"):
        lifecycle.activate(candidate, expected_package_id=native_id, expected_revision=1, evaluation_id=evaluation, registry=registry)
    assert lifecycle.resolve(registry=registry)["package_id"] == native_id


def test_snapshot_export_failure_reports_the_actual_committed_alias(store, monkeypatch):
    native_id = imported(store)
    registry = store[0]
    candidate, evaluation = evaluated(store)

    def failed():
        raise OSError("read-only compatibility folder")

    monkeypatch.setattr(registry, "export_snapshot", failed)
    result = lifecycle.activate(candidate, expected_package_id=native_id, expected_revision=1, evaluation_id=evaluation, registry=registry)
    assert result["state"] == "activated"
    assert result["compatibility_snapshot"]["status"] == "failed"
    assert lifecycle.resolve(registry=registry)["package_id"] == candidate


def test_backup_releases_windows_handles_before_temporary_directory_cleanup():
    from pathlib import Path
    import shutil
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as folder:
        root = Path(folder)
        registry = ModelRegistry(root / "models.sqlite", snapshot_path=None)
        path = lifecycle._backup(registry, root / "backup")
        assert path.is_file()
        shutil.rmtree(path.parent)
        assert not path.parent.exists()


def test_production_get_rejects_changed_independent_evidence_but_can_rollback(store):
    native_id = imported(store)
    registry, _, _, _ = store
    candidate, _ = evaluated(store)
    report = registry.path.parent / "independent.json"
    report.write_text('{"independent":true}', encoding="utf-8")
    evidence = {"schema": lifecycle.EVALUATION_SCHEMA, "policy_version": lifecycle.POLICY,
                "package_id": candidate, "compared_incumbent_id": native_id, "comparison_id": "independent",
                "candidate_net_return": .2, "incumbent_net_return": .1,
                "checks": dict.fromkeys(lifecycle.CHECKS, True),
                "report": {"path": str(report), "sha256": sha256(report.read_bytes()).hexdigest()}}
    evaluation = lifecycle.record_evaluation(candidate, evidence, registry)["evaluation_id"]
    lifecycle.activate(candidate, expected_package_id=native_id, expected_revision=1,
                       evaluation_id=evaluation, registry=registry)
    report.write_bytes(b"changed independent report")
    with pytest.raises(ValueError, match="摘要不符"):
        lifecycle.resolve(registry=registry)
    result = lifecycle.rollback(expected_package_id=candidate, expected_revision=2,
                                expected_target_package_id=native_id, registry=registry)
    assert result["state"] == "rolled_back" and result["package_id"] == native_id


def test_published_prospective_candidate_is_readable_only_after_real_activation(store):
    from dataclasses import replace
    from my_strategy.model_registry.expert_full_rag_release import CONFIRMATION_SCHEMA

    native_id = imported(store)
    registry, manifest, _, receipt = store
    candidate = {"source_run_id": "expert", "params": {"knn_weight_pct": 68, "rag_weight_pct": 5}}
    package_id = lifecycle.register_package(manifest | {"candidate_receipt": candidate | {"trials": [{"params": "search trace"}]}}, registry)["package_id"]
    entry = registry.register(name="prospective", kind="expert_full_rag", run_id=manifest["run_id"], report_path=receipt["path"],
                              params={"confirmation_schema": CONFIRMATION_SCHEMA, "candidate": candidate,
                                      "comparison_sha256": receipt["sha256"]})
    _, evaluation = evaluated(store, package_id=package_id)
    assert not lifecycle.published_archive(entry, registry)
    lifecycle.activate(package_id, expected_package_id=native_id, expected_revision=1,
                       evaluation_id=evaluation, registry=registry)
    assert entry.stage == "candidate" and lifecycle.published_archive(entry, registry)
    registry.upsert(entry)
    with pytest.raises(ValueError, match="不可改写"):
        registry.upsert(replace(entry, params=entry.params | {"candidate": {"wrong": True}}))
    assert not lifecycle.published_archive(replace(entry, params=entry.params | {"candidate": {"wrong": True}}), registry)
    assert not lifecycle.published_archive(replace(entry, params=entry.params | {"comparison_sha256": "0" * 64}), registry)
    lifecycle.rollback(expected_package_id=package_id, expected_revision=2, expected_target_package_id=native_id, registry=registry)
    assert lifecycle.published_archive(entry, registry)


def test_source_dependency_tracks_published_full_package_and_captured_context(store, workspace, monkeypatch):
    from my_strategy.research_workbench import expert_historical_manifest as historical
    from my_strategy.research_workbench import production_backtest
    from my_strategy.model_registry import expert_full_rag_release as full_release

    registry, manifest, _, _ = store
    _, build_source, _ = workspace
    root = build_source("freshly-trained-source", trend=True)
    monkeypatch.setattr(expert_release, "ARTIFACT_RUNS_ROOT", root.parent)
    report = json.loads((root / "reports/expert_research.json").read_text(encoding="utf-8"))
    canonical = historical.read_manifest(root, report)
    native_id = imported(store)
    report_sha = sha256((root / "reports/expert_research.json").read_bytes()).hexdigest()
    config_sha = sha256((root / "config/study.json").read_bytes()).hexdigest()
    receipt = {"source_run_id": root.name, "source_sha256": report_sha, "source_config_sha256": config_sha,
               "scores_sha256": "s" * 64, "max_fit_end": "2025-02-28"}
    selected = {"source_run_id": root.name, "mode": "supertrend", "rag_panel_run_id": "panel",
                "params": {"knn_weight_pct": 68, "rag_weight_pct": 5}}
    manifest = manifest | {"candidate_receipt": selected | {"trials": [{"params": "search trace"}]},
                           "source_receipt": receipt,
                           "source_expert": {"source_run_id": root.name, "model_version": canonical["model_version"],
                                             "artifacts": [{"path": str(root / "reports/expert_research.json"), "sha256": report_sha}]}}
    package_id = lifecycle.register_package(manifest, registry)["package_id"]
    evidence_receipt = store[3]
    entry = registry.register(name="future-full-production", kind=full_release.KIND, run_id=manifest["run_id"],
                              report_path=evidence_receipt["path"], params={"confirmation_schema": full_release.CONFIRMATION_SCHEMA,
                                  "candidate": selected, "comparison_sha256": evidence_receipt["sha256"]})
    _, evaluation = evaluated(store, package_id=package_id)
    lifecycle.activate(package_id, expected_package_id=native_id, expected_revision=1,
                       evaluation_id=evaluation, registry=registry)
    assert lifecycle.published_archive(entry, registry)
    # The archive's own ledger verifier has separate end-to-end tests. Exercise
    # the real published-candidate filter without creating fake forward dates.
    monkeypatch.setattr(production_backtest, "_archive", lambda actual: actual)
    assert production_backtest._pinned(entry.model_id, registry).model_id == entry.model_id
    incumbent = full_release.current_incumbent(registry)
    assert incumbent["model_id"] == package_id and incumbent["source_run_id"] == root.name
    monkeypatch.setattr(expert_release, "chart_release", lambda *_: pytest.fail("published dependency must not resolve the old expert pointer"))
    source = expert_release.source_strategy(registry)
    assert source["source_run_id"] == root.name and source["run_id"] == root.name
    assert source["model_version"] == canonical["model_version"] != package_id
    assert source["model_versions"] == canonical["model_versions"]
    assert source["analysis_start"] == canonical["historical_sessions"][0]
    assert source["as_of"] == canonical["historical_sessions"][-1]
    assert source["arm"] == historical.ARM and source["trend_training"]["knn_weight_pct"] == 68
    resolver = expert_release.source_strategy

    def move_alias_after_snapshot(reg, *, production_context):
        lifecycle.rollback(expected_package_id=package_id, expected_revision=2, expected_target_package_id=native_id, registry=reg)
        return resolver(reg, production_context=production_context)

    monkeypatch.setattr(expert_release, "source_strategy", move_alias_after_snapshot)
    context = lifecycle.context(registry)
    assert context["production"]["package_id"] == package_id
    assert context["source_expert"]["source_run_id"] == root.name
    assert context["events"][0]["action"] == "activated"
    assert lifecycle.resolve(registry=registry)["package_id"] == native_id


def test_read_only_old_registry_can_be_inspected_without_schema_mutations(tmp_path):
    from contextlib import contextmanager

    path = tmp_path / "old.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("create table old_records (id integer)")

    class OldReadOnly:
        @contextmanager
        def _connect(self):
            with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as conn:
                conn.row_factory = sqlite3.Row
                yield conn

    assert lifecycle.resolve(registry=OldReadOnly()) is None
    assert lifecycle.events(OldReadOnly()) == []
    with sqlite3.connect(path) as conn:
        assert conn.execute("select name from sqlite_master where type='table'").fetchall() == [("old_records",)]


def test_strategy_context_is_unambiguous_and_source_keeps_inference_shape(store, monkeypatch):
    native_id = imported(store)
    registry = store[0]
    monkeypatch.setattr(expert_release, "source_strategy", lambda _, **_kwargs: {"model_id": "source-expert", "arm": "fusion"})
    context = lifecycle.context(registry)
    assert context["production"]["package_id"] == native_id
    assert context["research_best"] is None
    assert context["source_expert"]["arm"] == "fusion"
    assert context["policy"]["min_gain"] == 0
    assert expert_release.current_strategy(registry)["model_id"] == native_id


def test_published_legacy_models_are_immutable_and_snapshot_save_is_atomic(store):
    registry = store[0]
    first = registry.register(name="first", kind="ml", run_id="first")
    champion = registry.promote(first.model_id)
    modified = deepcopy(champion)
    modified.params["rewritten"] = True
    with pytest.raises(ValueError, match="不可改写"):
        registry.upsert(modified)
    modified = deepcopy(champion)
    modified.stage = "retired"
    with pytest.raises(ValueError, match="生命周期切换"):
        registry.upsert(modified)
    before = registry.load()["models"]
    with pytest.raises(ValueError, match="不能删除"):
        registry.save({"models": []})
    assert registry.load()["models"] == before
    data = registry.load()
    duplicate = deepcopy(data["models"][0]) | {"model_id": "another", "name": "another"}
    data["models"].append(duplicate)
    with pytest.raises(sqlite3.IntegrityError):
        registry.save(data)
    assert registry.load()["models"] == before


def test_new_strategy_package_cannot_reference_mutable_missing_versions(store):
    registry, manifest, _, _ = store
    with pytest.raises(ValueError, match="专家版本|source_expert"):
        lifecycle.register_package(manifest | {"source_expert": {}}, registry)
    with pytest.raises(ValueError, match="融合"):
        lifecycle.register_package(manifest | {"blend": {"knn_weight_pct": 68, "multimodal_weight_pct": 40}}, registry)
    with pytest.raises(ValueError, match="无效|allow_nan|compliant"):
        lifecycle.register_package(manifest | {"portfolio": {"top_n": float("nan")}}, registry)


def test_legacy_hybrid_does_not_hide_selected_new_training(store, monkeypatch):
    from my_strategy.model_registry import expert_auto_fallback, expert_fallback

    registry = store[0]
    monkeypatch.setattr(expert_release, "chart_release", lambda _: {"status": "unavailable"})
    selected = {"model_id": "new-trained", "status": "production_fallback",
                "selection_evidence": {"selected_at": "2026-12-12T18:00:00+08:00"}}
    monkeypatch.setattr(expert_auto_fallback, "current", lambda _: selected)
    monkeypatch.setattr(expert_fallback, "active_hybrid_fallback", lambda: {"model_id": "old-hybrid"})
    monkeypatch.setattr(expert_fallback, "explicit_choice_after", lambda _: None)
    assert expert_release.source_strategy(registry)["model_id"] == "new-trained"


def test_later_operational_hybrid_is_not_undone_by_an_old_candidate_or_pure_pointer(store, monkeypatch):
    from my_strategy.model_registry import expert_auto_fallback, expert_fallback, expert_tuned_fallback

    registry = store[0]
    monkeypatch.setattr(expert_release, "chart_release", lambda _: {"status": "unavailable"})
    monkeypatch.setattr(expert_auto_fallback, "current", lambda _: {"model_id": "stale-candidate", "selection_evidence": {"selected_at": "2026-11-25"}})
    monkeypatch.setattr(expert_fallback, "active_hybrid_fallback", lambda: {"model_id": "actual-hybrid", "activated_at": "2026-11-27"})
    monkeypatch.setattr(expert_tuned_fallback, "current", lambda *_: None)
    monkeypatch.setattr(expert_fallback, "explicit_choice_after", lambda _: pytest.fail("old pure pointer must not override an operating hybrid"))
    assert expert_release.source_strategy(registry)["model_id"] == "actual-hybrid"


def test_old_strategy_writers_cannot_change_unified_production(store):
    native_id = imported(store)
    registry = store[0]
    candidate = registry.register(name="legacy-expert", kind="multimodal_expert", run_id="old")
    with pytest.raises(ValueError, match="统一策略通道"):
        registry.promote(candidate.model_id)
    assert lifecycle.resolve(registry=registry)["package_id"] == native_id


def test_new_incumbent_is_bound_to_package_not_current_legacy_pointer(store):
    from my_strategy.model_registry import expert_full_rag_release as full

    registry, _, native, _ = store
    portfolio = dict.fromkeys(("top_n", "rebalance_days", "max_weight", "max_industry_weight"), 5)
    active = {"status": "production_fallback", "production_source": "tuned_hybrid", "portfolio": portfolio,
              "model_id": "native-model", "model_version": "native-v1", "release_id": "native-release",
              "source_run_id": "native-expert", "blend_policy": {"knn_weight_pct": 68}, "label": "68/32"}
    native = native | {"legacy_release": active}
    result = lifecycle.migrate(native, backup_dir=registry.path.parent / "backup", apply=True, registry=registry)
    incumbent = full.current_incumbent(registry)
    assert incumbent["model_id"] == "native-model" and incumbent["params"]["knn_weight_pct"] == 68
    assert incumbent["strategy_package_id"] == result["aliases"]["production"]
    assert incumbent["strategy_revision"] == 1
