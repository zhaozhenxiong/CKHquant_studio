"""Direct winners use development data only. Confirmation is observational."""

from __future__ import annotations

import pytest

from my_strategy.research_workbench import expert_full_rag_round as rounds


@pytest.mark.parametrize("change", [
    {"selection_score": 69, "development_net_return": 1.0},
    {"development_net_return": .10},
    {"selection_metrics": {"drawdown": -.15, "turnover": .01}},
    {"selection_metrics": {"drawdown": -.1, "turnover": .10}},
    {},
])
def test_direct_order_does_not_demote_an_incumbent(change):
    old = {"matches_incumbent": True, "selection_score": 70, "development_net_return": .15,
           "selection_metrics": {"drawdown": -.1, "turnover": .03}}
    new = old | {"matches_incumbent": False} | change
    assert min([new, old], key=rounds._selection_order) == old
    assert min([new, old], key=rounds._legacy_selection_order) == new
    new["selection_score"] = 71
    assert min([new, old], key=rounds._selection_order) == new


def test_observations_use_only_carried_balances_after_release_until_next_switch():
    from my_strategy.research_workbench import direct_observation

    history = [{"date": f"2026-01-{n + 1:02}", "equity": value, "benchmark": 100 + n}
               for n, value in enumerate([100, 120, 90, 100, 105, 110, 121, 132])]
    settlements = [{"date": row["date"], "signal_package_id": "old" if i <= 5 else "next"}
                   for i, row in enumerate(history) if i]
    account = {"status": "ready", "history": history, "model_history": [{"equity": 9999}],
               "continuation": {"settlements": settlements}}
    report = {"date": "2026-01-07", "accounts": {"production": account}}
    events = [{"day": "2026-01-06", "package_id": "next"}, {"day": "2026-01-01", "package_id": "old"}]
    observed = direct_observation.summary(report, events)
    assert observed["state"] == "observing" and observed["sessions"] == 1
    assert observed["windows"][0]["net_return"] == pytest.approx(.1)
    old, = observed["history"]
    assert old["state"] == "superseded" and old["sessions"] == 5
    assert [item["state"] for item in old["windows"]] == ["completed", "superseded", "superseded"]
    assert old["windows"][0]["excess_return"] == pytest.approx(.05)
    assert old["windows"][0]["drawdown"] == pytest.approx(-.25)

    settlements[-2]["signal_package_id"] = "old"
    missing = direct_observation.summary(report, events)
    assert missing["state"] == "unavailable" and missing["windows"][0]["net_return"] is None
    report["date"] = "2026-01-06"
    assert direct_observation.summary(report, events)["state"] == "waiting"
    assert direct_observation.summary({}, [])["history"] == []


@pytest.fixture
def direct_worker(monkeypatch, tmp_path):
    from contextlib import nullcontext
    from my_strategy.research_workbench import direct_release, expert_full_rag_auto as auto
    from my_strategy.research_workbench import expert_joint_evolution as worker, expert_lifecycle

    day = "2026-12-22"
    monkeypatch.setattr(worker, "_STATE", tmp_path / "state.json")
    monkeypatch.setattr(worker.latent_api, "_submission", nullcontext)
    monkeypatch.setattr(worker, "make_run_id", lambda _, date: "round-" + date)
    monkeypatch.setattr(direct_release, "enabled", lambda: True)
    monkeypatch.setattr(direct_release, "_latest", lambda: {"bootstrap": False})
    calls = []

    def prepare(run_id, target, *, direct):
        assert direct and run_id == "round-" + target
        calls.append(("prepare", run_id))
        return {"run_id": run_id, "ranking_policy": rounds.DIRECT_RANKING}

    def register(run_id, *, select_research):
        assert select_research is False
        calls.append(("register", run_id))
        return {"candidates": [{"package_id": "winner-" + run_id}, {"package_id": "other"}]}

    def enqueue(run_id):
        calls.append(("enqueue", run_id))
        return {"state": "queued", "reason": "待日结核验。"}

    monkeypatch.setattr(auto, "training_wait", lambda *_: None)
    monkeypatch.setattr(auto, "prepare", prepare)
    monkeypatch.setattr(auto, "selection_summary", lambda record: {"round_id": record["run_id"]})
    monkeypatch.setattr(auto, "evidence_key", lambda date: "evidence-" + date)
    monkeypatch.setattr(auto, "advance", lambda *_: pytest.fail("independent confirmation cannot hold up a new round"))
    monkeypatch.setattr(expert_lifecycle, "register_round", register)
    monkeypatch.setattr(expert_lifecycle, "resolve_package_backtest", lambda key: {"model_id": key})
    monkeypatch.setattr(direct_release, "enqueue", enqueue)
    worker._save({"enabled": True, "rag_round_enabled": True, "pending_date": day,
                  "rag_round": {"round_id": "old", "status": "collecting", "observed_sessions": 6},
                  "rag_day": "2026-12-21", "rag_fingerprint": "evidence-2026-12-21",
                  "rag_build": {"round_id": "old-build", "day": day, "fingerprint": "evidence-" + day}})
    return worker, day, calls


def test_direct_worker_bypasses_legacy_confirmation_and_restarts_once_per_evidence(direct_worker):
    from my_strategy.research_workbench import expert_full_rag_auto as auto

    worker, day, calls = direct_worker
    assert worker._direct_due(worker._state(), day, auto.evidence_key(day), False)
    assert worker._run_rag_step(worker._state(), day)
    state = worker._state()
    assert state["candidate_replay"]["model_id"] == "winner-round-" + day
    assert state["queue"][1]["round_id"] == "old" and state["queue"][1]["observed_sessions"] == 6
    assert not worker._direct_due(state, day, auto.evidence_key(day), False)
    assert worker._run_rag_step(state, day)
    assert calls == [(action, "round-" + day) for action in ("prepare", "register", "enqueue")]
    assert auto.consider("old", enabled=True)["state"] == "observation_only"
    tomorrow = "2026-12-23"
    assert worker._direct_due(state, tomorrow, auto.evidence_key(tomorrow), False)
    worker._save(state | {"pending_date": tomorrow})
    assert worker._run_rag_step(worker._state(), tomorrow)
    assert calls[-1] == ("enqueue", "round-" + tomorrow)


def test_replay_recovery_reuses_sealed_winner_and_does_not_enqueue_a_bad_archive(direct_worker, monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_auto as auto, expert_lifecycle

    worker, day, calls = direct_worker
    with monkeypatch.context() as context:
        def missing(_):
            raise worker.latent_api.RouteError(409, "lifecycle_replay_pending", "missing")

        context.setattr(expert_lifecycle, "resolve_package_backtest", missing)
        assert worker._run_rag_step(worker._state(), day)
    state = worker._state()
    assert state["candidate_replay"]["status"] == "pending"
    assert not worker._direct_due(state, day, auto.evidence_key(day), False)
    assert all(action != "enqueue" for action, _ in calls)
    state["candidate_replay"]["last_attempt"] = 0
    worker._save(state)
    monkeypatch.setattr(rounds, "load", lambda key: {"run_id": key, "ranking_policy": rounds.DIRECT_RANKING})
    monkeypatch.setattr(auto, "_prepare_rehearsal", lambda record, date: calls.append(("retry", record["run_id"])))
    assert worker._direct_due(state, day, auto.evidence_key(day), False)
    assert worker._run_rag_step(state, day)
    assert [action for action, _ in calls] == ["prepare", "register", "register", "retry", "enqueue"]


def test_direct_worker_rejects_legacy_seal(direct_worker, monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_auto as auto

    worker, day, calls = direct_worker
    monkeypatch.setattr(auto, "prepare", lambda *args, **kwargs: {"run_id": "legacy"})
    with pytest.raises(ValueError, match="新自动轮"):
        worker._run_rag_step(worker._state(), day)
    assert not calls


def test_same_training_pair_is_consumed_once_until_a_new_snapshot_is_ready(direct_worker, monkeypatch):
    from my_strategy.research_workbench import direct_release, expert_retraining

    worker, day, calls = direct_worker
    trained = {"state": "completed", "snapshot_id": "first", "source_pair": {"standard_run_id": "s", "trend_run_id": "t"}}
    monkeypatch.setattr(expert_retraining, "_read", lambda: trained)
    worker._save(worker._state() | {"training_enabled": True})
    with monkeypatch.context() as context:
        context.setattr(direct_release, "_latest", lambda: {"bootstrap": True, "status": "pending"})
        assert not worker._direct_due(worker._state(), day, "proof", False)
        original = worker._training_batch(worker._state())
        context.setattr(direct_release, "_latest", lambda: {"bootstrap": True, "status": "active",
                                                            "bootstrap_batch": original})
        assert not worker._direct_due(worker._state(), day, "fresh-market", False)
        assert worker._run_rag_step(worker._state(), day)
        assert not calls
        trained["snapshot_id"] = "new"
        assert worker._direct_due(worker._state(), day, "fresh-market", False)
    assert worker._run_rag_step(worker._state(), day)
    state = worker._state()
    assert not worker._direct_due(state, "2026-12-23", "new-market-day", False)
    assert worker._run_rag_step(state, "2026-12-23")
    assert len(calls) == 3
    trained.update(snapshot_id="second")
    assert worker._direct_due(state, "2026-12-23", "new-market-day", False)
    assert worker._direct_due(state, day, state["rag_fingerprint"], False)


def test_workflow_uses_committed_state_and_does_not_report_legacy_confirmation(direct_worker, monkeypatch):
    from my_strategy.research_workbench import data_api, direct_release, expert_retraining, market_quotes

    worker, day, _ = direct_worker
    monkeypatch.setattr(market_quotes, "snapshot", lambda: {"status": "available", "date": day})
    monkeypatch.setattr(expert_retraining, "_read", lambda: {"state": "idle"})
    monkeypatch.setattr(direct_release, "context", lambda: {"state": "active", "reason": "研究最优已接管。"})
    worker._save(worker._state() | {"state": "waiting_confirmation"})
    result = data_api._automation_readiness(day)
    assert result["confirmation"]["observation_only"]
    assert result["evolution"]["message"] == "研究最优已接管。"
    assert result["evolution"]["status"] == "completed"
    assert worker._state()["state"] == "waiting_confirmation"
