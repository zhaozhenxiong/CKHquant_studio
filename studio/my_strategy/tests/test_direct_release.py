"""The signed round winner and the actual handover must agree."""
import json
from hashlib import sha256
from pathlib import Path

import pytest

from my_strategy.model_registry import direct_policy as policy, strategy_lifecycle as sl
from my_strategy.tests.test_strategy_lifecycle import store, imported


def winner(store, name="a", valid=True):
    registry, manifest, _, _ = store
    current = sl.resolve(registry=registry)
    research = sl.resolve("research_best", registry) or {}
    candidate = {"entrypoint": name, "development_net_return": -.01}
    sealed = {"run_id": name, "selected": candidate, "ranking_policy": "development_winner_v1",
              "incumbent": {"strategy_package_id": current["package_id"], "strategy_revision": current["revision"]},
              "research_base_revision": research.get("revision", 0),
              "development": {"candidates": [candidate]}, "frozen_at": "2026-12-21T12:00:00+08:00"}
    path = registry.path.parent / f"{name}.json"
    path.write_text(json.dumps(sealed), encoding="utf8")
    file = {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}
    pkg = sl.register_package(manifest | {"run_id": name, "candidate_receipt": candidate,
                             "frozen_at": sealed["frozen_at"], "artifacts": [file],
                             "portfolio": {"top_n": ord(name)}}, registry)["package_id"]
    eid = sl.record_evaluation(pkg, dict(schema=sl.EVALUATION_SCHEMA, policy_version=sl.POLICY,
        package_id=pkg, comparison_id="dev", compared_incumbent_id=None,
        candidate_net_return=-.01, incumbent_net_return=.1,
        checks=dict.fromkeys(sl.CHECKS, True) | {"independent_oos": False, "risk_constraints": valid},
        report=file, basis="frozen_development_selection"), registry)["evaluation_id"]
    return pkg, eid


def boot(store):
    registry = store[0]
    previous = imported(store)
    pkg, eid = winner(store)
    assert sl.consider_research(pkg, eid, registry)["state"] == "selected"
    return policy.enable(registry, previous, pkg, registry.path.parent / "backups")


def prepared(row):
    return dict(day="2026-12-22", ledger_run_id="ledger", previous_run_id="report", model_id="model",
                package_id=row["package_id"], previous_package_id=row["expected_package_id"],
                previous_revision=row["expected_revision"], switch_cost=.001, inputs="sha",
                costs={"normal": "other", "double": "ledger"})


def test_direct_switch_recovery_and_old_writers(store):
    registry = store[0]
    row = boot(store)
    previous = row["expected_package_id"]
    assert Path(row["backup"]).is_file()
    assert sl.resolve(registry=registry)["package_id"] == previous
    with pytest.raises(ValueError):
        policy.publish(registry, row, prepared(row) | {"previous_revision": 99})
    result = policy.publish(registry, row, prepared(row))
    state = policy.status(registry, history=False)
    assert state["close_day"] == "2026-12-22" and state["activated_at"] and state["attempt_day"] is None
    assert result["state"] == "activated"
    recovered = sl.committed_publication("a", registry)
    assert recovered["previous_package_id"] == previous and recovered["comparison"] is None
    assert sl.resolve(registry=registry)["evidence_level"] == "development"
    assert sl.resolve("research_best", registry)["package_id"] == result["package_id"]
    assert policy.publish(registry, row, prepared(row))["state"] == "unchanged"
    pkg, eid = winner(store, "b")
    assert sl.consider_research(pkg, eid, registry)["state"] == "direct_only"
    assert sl.activate(pkg, expected_package_id=result["package_id"], expected_revision=result["revision"],
                       evaluation_id=eid, registry=registry)["state"] == "direct_only"
    assert policy.queue(registry, pkg, eid)["state"] == "queued"
    assert policy.queue(registry, pkg, eid)["state"] == "already_queued"
    stale = winner(store, "d")
    row2 = policy.latest(registry)
    second = policy.publish(registry, row2, prepared(row2))
    assert sl.resolve("research_best", registry)["package_id"] == pkg
    assert sl.rollback(expected_package_id=pkg, expected_revision=second["revision"],
                       expected_target_package_id=result["package_id"], registry=registry)["state"] == "rolled_back"
    assert sl.resolve("research_best", registry)["package_id"] == sl.resolve(registry=registry)["package_id"] == result["package_id"]
    assert policy.queue(registry, pkg, eid)["state"] == "unchanged"
    assert sl.committed_publication("b", registry)["superseded"]
    with pytest.raises(ValueError, match="回滚"):
        policy.queue(registry, *stale)


def test_reject_failed_safety_check_and_damaged_evidence(store):
    registry = store[0]
    row = boot(store)
    with pytest.raises(ValueError):
        policy.queue(registry, *winner(store, "c", False))
    policy.publish(registry, row, prepared(row))
    with registry._connect() as conn:
        conn.execute("update strategy_events set details_json='{}' where action='activated'")
    with pytest.raises(ValueError):
        sl.resolve(registry=registry)


def test_before_next_open_and_calendar_boundary(monkeypatch):
    from datetime import datetime
    import pandas as pd
    from my_strategy.research_workbench import data_update, direct_release

    monkeypatch.setattr(data_update, "trading_sessions", lambda: pd.to_datetime(["2026-12-18", "2026-12-21"]))
    assert direct_release._before_open("2026-12-18", datetime.fromisoformat("2026-12-20T10:00:00+08:00"))
    assert not direct_release._before_open("2026-12-18", datetime.fromisoformat("2026-12-21T09:30:00+08:00"))
    assert not direct_release._before_open("2026-12-21")


def test_queue_requires_distinct_verified_costs_and_retries(store):
    registry = store[0]
    row = boot(store)
    with pytest.raises(ValueError):
        policy.publish(registry, row, prepared(row) | {"costs": {"normal": "ledger", "double": "ledger"}})
    policy.block(registry, row, "2026-12-22", "缺少成交参考")
    retry = policy.latest(registry)
    assert not policy.due(retry, "2026-12-22")
    assert policy.due(retry, "2026-12-23")
    assert policy.status(registry, history=True)["state"] == "blocked"
    assert policy.publish(registry, retry, prepared(retry))["state"] == "activated"


def test_evidence_wait_and_retry_budget_persist_across_polls(store):
    registry, day = store[0], "2026-12-25"
    row = boot(store)
    policy.block(registry, row, day, "缺少同日证据", "a", transient=False)
    failed = policy.latest(registry)
    assert not policy.due(failed, day, "a")
    assert policy.due(failed, day, "b")
    status = policy.status(registry, history=False)
    assert status["blocked_type"] == "evidence" and status["retry_at"] is None
    assert status["attempt_day"] == day and status["max_attempts"] == 6
    for attempt in range(1, 7):
        policy.block(registry, failed, day, "暂时忙", "b", transient=True)
        policy.block(registry, failed, day, "迟到的同一请求", "b", transient=True)
        failed = policy.latest(registry)
        assert failed["attempts"] == attempt and failed["reason"] == "暂时忙"
        assert not policy.due(failed, day, "b")
        assert bool(failed["retry_at"]) == (attempt < 6)
    assert policy.status(registry, history=False)["blocked_type"] == "exhausted"
    assert policy.due(failed, day, "c") and policy.due(failed, "2026-12-28", "b")
    with registry._connect() as conn:
        assert conn.execute("select count(*) from strategy_direct_failures").fetchone()[0] == 7


def test_legacy_exhaustion_rechecked_once_on_verified_upgrade(store):
    registry, day = store[0], "2026-12-25"
    boot(store)
    with registry._connect() as conn:
        conn.execute("update strategy_direct_rounds set status='blocked', attempts=6, attempt_day=?", (day,))
    failed = policy.latest(registry)
    assert not policy.due(failed, day)
    assert policy.due(failed, day, "new")
    policy.block(registry, failed, day, "仍缺证据", "new", transient=False)
    assert not policy.due(policy.latest(registry), day, "new")


def test_retry_key_uses_verified_day_and_matching_candidate(monkeypatch, tmp_path):
    from my_strategy.research_workbench import daily_report, direct_release as release, expert_joint_evolution
    from my_strategy.research_workbench import full_rag_replay_tail as tail, production_backtest as backtest

    day = "2026-12-25"
    row = dict(package_id="first", round_id="r")
    candidate = dict(**row, model_id="model")
    entry = dict(date=day, run_id="v1")
    monkeypatch.setattr(daily_report, "_catalog", lambda: [entry])
    monkeypatch.setattr(daily_report, "_load_core", lambda _: dict(source=dict(inputs="i", evidence="e", ledger_run_id="l")))
    monkeypatch.setattr(expert_joint_evolution, "_state", lambda: dict(candidate_replay=candidate))
    monkeypatch.setattr(backtest, "_rehearsals", lambda: [dict(run_id="a", round_id="r")])
    monkeypatch.setattr(backtest, "_rehearsal_id", lambda _: "model")
    monkeypatch.setattr(backtest.latent_api, "_run_folder", lambda _: tmp_path)
    before = release._retry_key(row, day, "v1")
    entry["run_id"] = "v2"
    assert release._retry_key(row, day, "v1") is None
    assert release._retry_key(row, day, "v2") == before
    (tmp_path / tail.HEAD).write_text(json.dumps({"items": [{"dates": [day], "sha256": "new"}]}))
    assert release._retry_key(row, day, "v2") != before
    candidate["package_id"] = "unrelated"
    assert release._retry_key(row, day, "v2") == before


def test_equal_executable_skips_new_panel_paths_for_zero_rag(store):
    manifest = store[1] | {"rag": {"weight_pct": 0}}
    copy = manifest | {"source_expert": manifest["source_expert"] | {"artifacts": []},
                       "rag": {"weight_pct": 0, "scores_sha256": "different"}}
    assert policy._model_identity(manifest) == policy._model_identity(copy)
    assert policy._model_identity(manifest) != policy._model_identity(store[1])


def test_active_winner_does_not_show_a_legacy_confirmation_queue(monkeypatch):
    from my_strategy.research_workbench import (
        cli, daily_report, direct_release, expert_joint_evolution, expert_lifecycle, expert_retraining,
    )

    monkeypatch.setattr(sl, "context", lambda: {"production": None, "research_best": None})
    monkeypatch.setattr(cli, "_market", lambda: {"latest_date": "2026-12-22"})
    monkeypatch.setattr(expert_retraining, "status", lambda: {"state": "completed"})
    monkeypatch.setattr(expert_joint_evolution, "_state", lambda: {"state": "confirming", "rag_round": {"round_id": "old"}})
    monkeypatch.setattr(expert_lifecycle, "_confirmation", lambda *a, **kw: {
        "queued_source_pair": {"standard_run_id": "archived"}})
    monkeypatch.setattr(daily_report, "_catalog", lambda: [])
    monkeypatch.setattr(direct_release, "enabled", lambda: True)
    monkeypatch.setattr(direct_release, "context", lambda **kw: dict(
        enabled=True, state="active", policy=policy.POLICY, round_id="winner", reason="已接管"))
    result = expert_lifecycle.context()
    assert result["optimization"]["round_id"] == "winner"
    assert result["optimization"]["state"] == "decided"
    assert not result["optimization"].get("queue")
    assert result["confirmation"] == {"observation_only": True}
