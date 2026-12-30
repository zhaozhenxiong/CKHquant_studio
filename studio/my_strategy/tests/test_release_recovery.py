"""Production handover, publication recovery and same-session retry invariants."""

from contextlib import nullcontext
from types import SimpleNamespace
import sqlite3

import pytest

from my_strategy.model_registry import strategy_lifecycle as lifecycle
from my_strategy.research_workbench import expert_full_rag_auto as auto
from my_strategy.research_workbench import expert_joint_evolution as evo
from my_strategy.research_workbench import expert_lifecycle as bridge, latent_api
from my_strategy.tests.test_strategy_lifecycle import evaluated, imported, store


def test_committed_event_survives_worker_crash_and_later_rollback(store):
    registry = store[0]
    previous = imported(store)
    package, evaluation = evaluated(store, name="winner")
    options = dict(expected_package_id=previous, expected_revision=1, evaluation_id=evaluation, registry=registry)
    result = lifecycle.activate(package, **options)
    recovered = lifecycle.committed_publication("winner", registry)
    assert recovered["publication_id"] == result["publication_id"]
    assert recovered["comparison"]["compared_incumbent_id"] == previous
    assert recovered["comparison"]["candidate_net_return"] > recovered["comparison"]["incumbent_net_return"]
    assert recovered["state"] == "activated" and recovered["revision"] == 2
    assert recovered["evaluation_id"] == evaluation and recovered["package_id"] == package
    assert lifecycle.committed_publication("different", registry) is None
    lifecycle.rollback(expected_package_id=package, expected_revision=2,
                       expected_target_package_id=previous, registry=registry)
    assert lifecycle.committed_publication("winner", registry)["superseded"]
    assert lifecycle.resolve(registry=registry)["package_id"] == previous
    assert len([r for r in lifecycle.events(registry) if r["action"] == "activated"]) == 1


def test_rollback_target_stays_visible_with_damaged_current_receipt(store):
    registry = store[0]
    previous = imported(store)
    package, evaluation = evaluated(store)
    lifecycle.activate(package, expected_package_id=previous, expected_revision=1,
                       evaluation_id=evaluation, registry=registry)
    with registry._connect() as db:
        db.execute("UPDATE strategy_evaluations SET evidence_json='{}' WHERE evaluation_id=?", (evaluation,))
    with pytest.raises(ValueError):
        lifecycle.resolve(registry=registry)
    rescue = lifecycle.recovery_context(registry)
    assert rescue["production"]["revision"] == 2 and rescue["warning"]
    assert rescue["rollback"]["target_package_id"] == previous
    def unavailable(_):
        raise ValueError("缺少评分")
    result = lifecycle.rollback(expected_package_id=package, expected_revision=2, expected_target_package_id=previous,
                                registry=registry, preflight=unavailable)
    assert result["state"] == "preflight_pending"
    assert lifecycle.recovery_context(registry)["production"]["revision"] == 2


def test_quality_policy_fails_closed_on_missing_gate(store):
    reg, raw, _, _ = store
    old = imported(store)
    package = lifecycle.register_package(raw | {"selection_policy": {"version": "quality_rank_v2"}}, reg)
    key, evaluation = evaluated(store, package_id=package["package_id"])
    result = lifecycle.activate(key, expected_package_id=old, expected_revision=1, evaluation_id=evaluation, registry=reg)
    assert result["state"] == "evidence_incomplete"
    assert lifecycle.resolve(registry=reg)["package_id"] == old


@pytest.fixture
def active(tmp_path, monkeypatch):
    from my_strategy.research_workbench import direct_release

    monkeypatch.setattr(direct_release, "enabled", lambda: False)
    day = "2026-12-21"
    raw = tmp_path / "market.db"
    monkeypatch.setattr(evo, "_STATE", tmp_path / "state.json")
    monkeypatch.setattr(evo, "raw_db_path", lambda: raw)
    monkeypatch.setattr(latent_api, "_submission", nullcontext)
    monkeypatch.setattr(evo, "artifact_run_dir", lambda name, create=False: tmp_path / name)
    monkeypatch.setattr(auto, "evidence_key", lambda _: "immutable-index")
    monkeypatch.setattr(evo, "_prepare", lambda _: None)
    monkeypatch.setattr(evo, "refresh_replay", lambda *_, **__: {"status": "completed"})
    monkeypatch.setattr(evo.expert_tail_replay, "input_revision", lambda: {"day": day})
    receipt = {"status": "completed", "target_date": day, "raw_db_path": str(raw), "coverage": {"passed": True}}
    monkeypatch.setattr(evo, "_latest_update", lambda: receipt)
    evo._save({"enabled": True, "promotion_enabled": False, "rag_round_enabled": True, "pending_date": day,
               "rag_round": {"status": "collecting", "round_id": "round", "observed_sessions": 19}})
    return receipt


def test_pause_and_resume_never_reselects_candidate(active, monkeypatch):
    monkeypatch.setattr(auto, "advance", lambda *args: {"status": "completed", "observed_sessions": 20})
    monkeypatch.setattr(auto, "consider", lambda *args, enabled: {"state": "activated" if enabled() else "promotion_disabled"})
    evo._run()
    value = evo._state()
    assert not evo._new_round(value, "2026-12-22", "new")
    launched = []
    monkeypatch.setattr(evo, "_launch", lambda data: launched.append(data["pending_date"]))
    evo.recover()
    assert not launched
    monkeypatch.setattr(auto, "advance", lambda *args: pytest.fail("封存结果不得重采"))
    evo.configure(promotion_enabled=True)
    assert launched == [active["target_date"]]
    evo._run()
    assert evo._state()["rag_round"]["release"]["state"] == "activated"


def test_transient_capture_failure_retries_same_input_with_finite_backoff(active, monkeypatch):
    def busy(*args):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(auto, "advance", busy)
    launched = []
    monkeypatch.setattr(evo, "_launch", lambda data: launched.append(data["pending_date"]))
    now = [1000]
    monkeypatch.setattr(evo.time, "time", lambda: now[0])
    for i in range(3):
        evo._run()
        evo.recover()
        assert len(launched) == i
        now[0] += 600
        evo.recover()
        assert len(launched) == min(i+1, 2)
    assert evo._state()["rag_round"]["observed_sessions"] == 19


def test_invalid_incumbent_ends_existing_confirmation_before_next_capture(active, monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_round as rounds
    monkeypatch.setattr(lifecycle, "resolve", lambda role: {"package_id": "a", "revision": 3})
    monkeypatch.setattr(lifecycle, "committed_publication", lambda *args: None)
    monkeypatch.setattr(rounds, "load", lambda _: {"incumbent": {"strategy_package_id": "a", "strategy_revision": 1}})
    monkeypatch.setattr(auto, "advance", lambda *args: pytest.fail("现任代次变化后不得继续观察"))
    evo._run()
    assert evo._state()["rag_round"]["status"] == "invalidated"
    assert evo._new_round(evo._state(), active["target_date"], "immutable-index")


def test_sealed_policy_change_does_not_mix_observations(active, monkeypatch):
    monkeypatch.setattr(auto, "advance", lambda *args: {"status": "blocked", "policy_changed": True, "reason": "实现变更"})
    evo._run()
    state = evo._state()
    assert state["rag_round"]["status"] == "invalidated"
    assert state["queue"][0]["reason"] == "实现变更" and state["queue"][0]["observed_sessions"] == 19


def test_publication_retry_waits_for_report_or_backoff_without_resampling(active, monkeypatch):
    from my_strategy.research_workbench import daily_report

    catalog = []
    monkeypatch.setattr(daily_report, "_catalog", lambda: catalog)
    monkeypatch.setattr(auto, "advance", lambda *a: {"status": "completed", "observed_sessions": 20})
    monkeypatch.setattr(auto, "consider", lambda *a, **k: {"state": "preflight_pending", "reason": "等待账本"})
    evo._save(evo._state() | {"promotion_enabled": True})
    evo._run()
    assert evo._state()["state"] == "waiting_publication"
    launched = []
    monkeypatch.setattr(evo, "_launch", lambda data: launched.append(data["pending_date"]))
    evo.recover()
    assert not launched
    catalog.append({"date": active["target_date"], "run_id": "new-close-report"})
    evo.recover()
    assert launched == [active["target_date"]]
    monkeypatch.setattr(auto, "advance", lambda *args: pytest.fail("不重复生成已完成的确认"))
    monkeypatch.setattr(auto, "consider", lambda *a, **k: {"state": "activated"})
    evo._run()
    assert evo._state()["queue"][0]["status"] == "activated"
    assert evo._state()["attempts"] == 0


def test_switch_cost_preflight_and_recovery_on_real_registry(store, monkeypatch, tmp_path):
    from my_strategy.model_registry import expert_full_rag_release as release
    from my_strategy.research_workbench import (expert_full_rag_confirmation as confirmation, expert_lifecycle_checks,
                                                 expert_full_rag_round as rounds, production_preflight as preflight)
    from my_strategy.tests.test_quality_promotion_policy import example_report

    reg, raw, _, _ = store
    previous = imported(store)
    report = example_report()
    policy = report["selection_policy"]
    report.update(run_id="upgrade", mode="prospective", dates=[f"2026-10-{i:02d}" for i in range(1, 21)],
                  locked_at="2026-09-30T17:00:00+08:00", roster_sha256="pool", schema=release.CONFIRMATION_SCHEMA,
                  frozen_selection_sha256="selection", scope="main_star")
    report["candidate"]["weight_policy"] = policy["version"]
    report["candidate"]["params"].update(knn_weight_pct=68, rag_weight_pct=5)
    # A highly overlapping portfolio clears the true switch cost but not an assumed full rotation.
    report["selected"]["double"]["total_return"] = .104
    report["incumbent"].update(strategy_package_id=previous, strategy_revision=1)
    for arm in ("baseline", "selected"):
        for v in report[arm].values():
            v.update(verification=dict.fromkeys(("equity_verified", "cash_verified", "next_session_verified"), True),
                     sessions=20)
    key = lifecycle.register_package(raw | {"selection_policy": policy, "run_id": "upgrade"}, reg)["package_id"]
    path = tmp_path / release.CONFIRMATION_REPORT
    path.parent.mkdir()
    path.write_text("testing only", encoding="utf-8")
    monkeypatch.setattr(bridge, "register_round", lambda *a, **k: {"candidates": [{"package_id": key}]})
    monkeypatch.setattr(confirmation, "verified_report", lambda *a: report)
    monkeypatch.setattr(rounds, "load", lambda *a: report)
    monkeypatch.setattr(release, "current_incumbent", lambda *_: report["incumbent"])
    monkeypatch.setattr(latent_api, "_run_folder", lambda _: tmp_path)
    monkeypatch.setattr(latent_api, "_submission", nullcontext)
    monkeypatch.setattr(expert_lifecycle_checks, "prospective_checks", lambda *a: dict.fromkeys(lifecycle.CHECKS, True))
    preview = {"package_id": key, "model_id": "ready", "switch_cost": .03, "ledger_run_id": "live",
               "previous_run_id": "daily", "previous_package_id": previous, "previous_revision": 1, "day": "2026-10-20"}
    monkeypatch.setattr(preflight, "prepare", lambda *_a, **_k: dict(preview))
    assert not release._prospective_returns(report)["promotion_gate"]["passed"]
    def stale(_):
        raise ValueError("输入已变更")
    monkeypatch.setattr(preflight, "validate", stale)
    assert bridge.publish_confirmation("upgrade", registry=reg)["state"] == "preflight_pending"
    monkeypatch.setattr(preflight, "validate", lambda *_: None)
    blocked = bridge.publish_confirmation("upgrade", registry=reg)
    assert blocked["state"] == "evidence_incomplete" and blocked["blockers"]
    assert lifecycle.resolve(registry=reg)["package_id"] == previous
    preview.update(switch_cost=.002)
    result = bridge.publish_confirmation("upgrade", registry=reg)
    assert result["state"] == "activated"
    assert result["comparison"]["promotion_gate"]["switch_cost"] == .002
    monkeypatch.setattr(confirmation, "verified_report", lambda *_: pytest.fail("不得再跑已发布的确认"))
    retry = bridge.publish_confirmation("upgrade", registry=reg)
    assert retry["publication_id"] == result["publication_id"] and retry["recovered"]
    assert lifecycle.resolve(registry=reg)["revision"] == 2


def test_legacy_observations_continue_on_unchanged_incumbent(active, monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_round as rounds

    legacy = {"incumbent": {"strategy_package_id": "native", "strategy_revision": 1}}
    current = {"package_id": "native", "revision": 1}
    monkeypatch.setattr(rounds, "load", lambda _: legacy)
    monkeypatch.setattr(lifecycle, "resolve", lambda *_: current)
    previous = evo._state()["rag_round"]
    assert evo._duplicate_of(legacy, current, previous) is None
    assert not evo._check_incumbent(previous, active["target_date"])
    assert previous["observed_sessions"] == 19 and previous["incumbent_revision"] == 1


def test_rollback_before_new_report_uses_only_same_day_bound_predecessor(store, monkeypatch):
    from my_strategy.research_workbench import production_preflight as pre

    reg = store[0]
    old = imported(store)
    new, eid = evaluated(store)
    with reg._connect() as db:
        evidence = lifecycle._evaluation(db, new, eid)
    day = "2026-12-21"
    frozen = dict(package_id=new, previous_package_id=old, previous_revision=1,
                  previous_run_id="last-daily", day=day, switch_cost=.001, ledger_run_id="handover")
    receipt = lifecycle.record_evaluation(new, evidence | {"preflight": frozen, "incumbent_revision": 1}, reg)
    current = lifecycle.activate(new, expected_package_id=old, expected_revision=1,
                                 evaluation_id=receipt["evaluation_id"], registry=reg)
    with reg._connect() as db:
        db.execute("UPDATE strategy_evaluations SET evidence_json='{}' WHERE evaluation_id=?",
                   (receipt["evaluation_id"],))
    assert lifecycle.recovery_context(reg)["warning"]
    monkeypatch.setattr(lifecycle, "default_registry", lambda: reg)
    prior = dict(status="ready", as_of=day, package_id=old, lifecycle_revision=1)
    entry = dict(date=day, run_id="last-daily")
    monkeypatch.setattr(pre.data_update, "latest_complete_session", lambda: entry["date"])
    monkeypatch.setattr(pre.daily_report, "_catalog", lambda: [entry])
    monkeypatch.setattr(pre.market_update, "input_revision", lambda: {"file": 1})
    monkeypatch.setattr(pre.daily_report, "_load_core", lambda e: dict(run_id=e["run_id"], accounts={"production": prior},
                       source={"inputs": pre.stable_hash({"file": 1})}))
    monkeypatch.setattr(bridge, "resolve_package_backtest", lambda key: dict(package_id=key, model_id="ok", kind="expert"))
    archive = SimpleNamespace(metadata=dict(model_id="carrier", start=day, default_cost="double"))
    monkeypatch.setattr(pre, "native_archive", lambda a: archive)
    monkeypatch.setattr(pre, "ensure_coverage", lambda *_: None)
    monkeypatch.setattr(pre.market_update, "_model_ledger", lambda d, m: dict(status="completed", run_id=m["default_cost"]))
    monkeypatch.setattr(pre, "_preview", lambda *_: dict(equity=1e6, plan={"items": []}))
    args = dict(expected_package_id=new, expected_revision=2, expected_target_package_id=old,
                registry=reg, preflight=lambda k: bridge.rollback_preflight(k, current))
    with pytest.raises(ValueError):
        bridge._preflight(old, current)  # promotion never accepts an older account
    for record, field, invalid in [(entry, "run_id", "wrong"), (prior, "package_id", "wrong"),
                                   (prior, "lifecycle_revision", 4)]:
        original = record[field]
        record[field] = invalid
        assert lifecycle.rollback(**args)["state"] == "preflight_pending"
        record[field] = original
    prior["as_of"] = entry["date"] = "2026-12-22"
    assert lifecycle.rollback(**args)["state"] == "preflight_pending"
    prior["as_of"] = entry["date"] = day
    assert lifecycle.rollback(**(args | {"expected_revision": 3}))["state"] == "incumbent_changed"
    with reg._connect() as db:
        original = db.execute("SELECT details_json FROM strategy_events WHERE revision=2").fetchone()[0]

    def altered_proof(k):
        prepared = bridge.rollback_preflight(k, current)
        with reg._connect() as db:
            db.execute("UPDATE strategy_events SET details_json=replace(details_json,'last-daily','other-daily') WHERE revision=2")
        return prepared

    assert lifecycle.rollback(**(args | {"preflight": altered_proof}))["state"] == "preflight_pending"
    entry["run_id"] = "other-daily"
    assert lifecycle.rollback(**args)["state"] == "preflight_pending"
    entry["run_id"] = "last-daily"
    with reg._connect() as db:
        db.execute("UPDATE strategy_events SET details_json=? WHERE revision=2", (original,))
    result = lifecycle.rollback(**args)
    assert result["state"] == "rolled_back" and result["revision"] == 3 and result["package_id"] == old
    assert lifecycle.events(reg)[0]["details"]["preflight"]["previous_run_id"] == "last-daily"


def test_legacy_priority_round_can_continue_but_cannot_reenter_queue(monkeypatch):
    from my_strategy.research_workbench import direct_release, expert_full_rag_round as rounds

    monkeypatch.setattr(direct_release, "enabled", lambda: False)

    old = {"priority_rotation": {"parent": "base", "parent_sha256": "ok"}}
    monkeypatch.setattr(rounds, "load", lambda rid: {"selection_sha256": "ok"} if rid == "base" else old)
    state = {"rag_round": {"round_id": "priority", "observed_sessions": 1}}
    monkeypatch.setattr(evo, "_state", lambda: state)
    assert evo.prioritize_rotation("priority") == state["rag_round"]
    state.clear()
    with pytest.raises(ValueError, match="晋升规则"):
        evo.prioritize_rotation("priority")


def test_duplicate_requires_verified_same_scores_and_execution(monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_round as rounds, evolution_review, evolution_guard

    active = {"package_id": "live", "revision": 2, "manifest": {"candidate_receipt": {"id": 1}, "run_id": "original"}}
    sealed = {"selection_policy": {"version": "new"}, "selected": {"source_run_id": "source", "scores_sha256": "scores",
              "params": {"top_n": 10}}, "run_id": "current", "incumbent": {"strategy_package_id": "live", "strategy_revision": 2}}
    monkeypatch.setattr(rounds, "load", lambda key: sealed | {"run_id": key})
    monkeypatch.setattr(bridge, "development_basis", lambda _: "same")
    monkeypatch.setattr(evolution_review, "_ledger", lambda *_: None)
    for status, expected in (("equivalent", "original"), ("distinct", None)):
        monkeypatch.setattr(evolution_guard, "compare", lambda *_: {"status": status})
        assert evo._duplicate_of(sealed, active, {}) == expected
    assert evo._duplicate_of(sealed, active | {"revision": 3}, {}) is None


def test_native_score_end_requires_exact_version_and_verified_review(monkeypatch):
    from my_strategy.research_workbench import daily_report

    day = "2026-12-21"
    model = {"package_id": "p", "backtest_model_id": "v1", "revision": 3, "score_end": "2026-11-20",
             "replay_end": day, "manifest": {"legacy_release": {"as_of": "2026-11-20"}}}
    account = {"package_id": "p", "model_id": "v1", "lifecycle_revision": 3, "status": "ready", "as_of": day,
               "ledger_run_id": "ledger"}
    proof = {"date": day, "sha256": "verified", "ledger_run_id": "ledger"}
    monkeypatch.setattr(daily_report, "_catalog", lambda: [{"date": day}])
    monkeypatch.setattr(daily_report, "_load", lambda _: {"date": day, "accounts": {"production": account},
                        "review": {"production": {"evidence": proof}}})
    assert bridge._account_clocks(model) == {"account_end": day, "score_end": day}
    assert bridge._account_clocks(model | {"revision": 4}) == {"account_end": None}
    proof.update(ledger_run_id="other")
    assert bridge._account_clocks(model) == {"account_end": day}


def test_recovery_route_is_read_only_and_separate(monkeypatch):
    from my_strategy.research_workbench import expert_api
    result = []
    monkeypatch.setattr(lifecycle, "recovery_context", lambda: {"warning": "当前凭证损坏"})
    handler = SimpleNamespace(_json=lambda code, data: result.append((code, data)))
    assert expert_api.handle_get(handler, "/api/expert/lifecycle/recovery")
    assert result == [(200, {"warning": "当前凭证损坏"})]
