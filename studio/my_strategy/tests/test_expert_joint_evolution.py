from contextlib import nullcontext

import pandas as pd
import pytest

from my_strategy.research_workbench import direct_release, expert_api, expert_joint_evolution as evolution, latent_api, market_update


@pytest.fixture(autouse=True)
def legacy_scheduler(monkeypatch):
    monkeypatch.setattr(direct_release, "enabled", lambda: False)


def test_production_promotion_switch_is_independent_of_scheduling(tmp_path, monkeypatch):
    monkeypatch.setattr(evolution, "_STATE", tmp_path / "evolution.json")
    monkeypatch.setattr(latent_api, "_submission", nullcontext)
    monkeypatch.setattr(evolution, "active_hybrid_fallback", lambda: None)
    recovered = []
    monkeypatch.setattr(evolution, "recover", lambda: recovered.append(True))

    assert evolution.promotion_enabled()
    evolution.configure(True)
    disabled = evolution.configure(promotion_enabled=False)
    assert disabled["enabled"] and disabled["promotion_enabled"] is False
    assert not evolution.promotion_enabled()
    assert recovered == [True]
    disabled = evolution.configure(False)
    assert disabled["enabled"] is False and disabled["promotion_enabled"] is False
    assert recovered == [True]


def test_verified_market_updates_queue_only_new_evidence(tmp_path, monkeypatch):
    raw = tmp_path / "stocks.db"
    monkeypatch.setattr(evolution, "raw_db_path", lambda: raw)
    monkeypatch.setattr(evolution, "_STATE", tmp_path / "evolution.json")
    monkeypatch.setattr(latent_api, "_submission", nullcontext)
    monkeypatch.setattr(latent_api, "_process_token", lambda pid: "live" if pid == 53 else None)
    monkeypatch.setattr(evolution, "_fingerprint", lambda day: day)
    launched = []

    def launch(value):
        launched.append(value["pending_date"])
        evolution._save(value | {"worker": {"pid": 53, "token": "live"}})

    monkeypatch.setattr(evolution, "_launch", launch)

    def receipt(day):
        return {"status": "completed", "target_date": day, "raw_db_path": str(raw),
                "coverage": {"target_date": day, "passed": True}}

    first = receipt("2026-12-03")
    second = receipt("2026-12-04")
    evolution.notify_update(first)
    assert not launched
    evolution._save({"enabled": True})
    evolution.notify_update(first | {"coverage": {"passed": False}})
    evolution.notify_update(first | {"raw_db_path": str(tmp_path / "other.db")})
    evolution.notify_update(receipt("2026-99-99"))
    assert not launched
    evolution.notify_update(first)
    evolution.notify_update(second)
    evolution.notify_update(first)
    assert launched == ["2026-12-03"]
    assert evolution._state()["pending_date"] == "2026-12-04"
    evolution._save(evolution._state() | {"worker": None, "submitted_date": "2026-12-04",
                                       "fingerprint": "2026-12-04"})
    evolution.notify_update(second)
    assert launched == ["2026-12-03"]
    monkeypatch.setattr(evolution, "_fingerprint", lambda day: day + "-repaired")
    evolution.notify_update(second)
    assert launched == ["2026-12-03", "2026-12-04"]


def test_worker_retries_occupied_optimizer_and_persists_submission(tmp_path, monkeypatch):
    monkeypatch.setattr(evolution, "_STATE", tmp_path / "evolution.json")
    monkeypatch.setattr(latent_api, "_submission", nullcontext)
    monkeypatch.setattr(evolution.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(evolution, "_prepare", lambda target: {"source_run_id": "native"})
    monkeypatch.setattr(evolution, "_fingerprint", lambda day: "proof")
    attempts = []

    def submit(spec):
        attempts.append(spec)
        if len(attempts) == 1:
            raise latent_api.RouteError(409, "job_in_progress", "已有任务")
        return {"job_id": "joint-study"}

    monkeypatch.setattr(expert_api, "_submit_bayesian", submit)
    evolution._save({"enabled": True, "pending_date": "2026-12-04"})
    evolution._run()
    assert attempts == [{"search_kind": "joint", "source_run_id": "native", "end": "2026-12-04", "seed": 42}] * 2
    state = evolution._state()
    assert (state["state"], state["job_id"], state["submitted_date"], state["worker"]) == (
        "submitted", "joint-study", "2026-12-04", None,
    )
    evolution._save(state | {"pending_date": "2026-12-07"})
    monkeypatch.setattr(evolution, "_fingerprint", lambda day: "8c7252af")
    evolution._run()
    assert attempts[-1]["end"] == "2026-12-07"
    assert attempts[-1]["seed"] == 208818863


def test_latest_evidence_stops_before_first_missing_session(tmp_path, monkeypatch):
    import sqlite3

    raw = tmp_path / "stocks.db"
    with sqlite3.connect(raw) as connection:
        connection.execute("CREATE TABLE stock_daily_normalized (date TEXT, has_trade_price INTEGER)")
        connection.execute("INSERT INTO stock_daily_normalized VALUES ('2026-12-04', 1)")
    monkeypatch.setattr(evolution, "raw_db_path", lambda: raw)
    dates = pd.date_range("2026-12-01", "2026-12-04")
    monkeypatch.setattr(evolution.data_update, "trading_sessions", lambda: dates)
    hfq, reference, benchmark = (tmp_path / name for name in ("hfq.parquet", "reference.parquet", "csi.parquet"))
    monkeypatch.setattr(evolution.expert_tail_replay, "_tail_evidence_paths", lambda: (hfq, reference, None))
    monkeypatch.setattr(evolution.expert_tail_replay, "BENCHMARK", benchmark)
    for path, coverage in ((hfq, dates), (reference, dates.delete(2)), (benchmark, dates)):
        pd.DataFrame({"date": coverage}).to_parquet(path)
    assert evolution.latest_evidence_day({"as_of": "2026-12-01"}) == "2026-12-02"


def test_market_update_notifies_after_leaving_update_lock(monkeypatch):
    from contextlib import contextmanager

    observations = []
    receipt = {"status": "completed", "coverage": {"passed": True}}

    @contextmanager
    def lock():
        observations.append("acquire")
        yield
        observations.append("release")

    monkeypatch.setattr(market_update, "pipeline_lock", nullcontext)
    monkeypatch.setattr(market_update, "update_lock", lock)
    monkeypatch.setattr(market_update, "_run_locked", lambda *args, **kwargs: receipt)
    monkeypatch.setattr(market_update, "_downstream",
                        lambda result, *args, **kwargs: observations.append(result) or result)
    assert market_update.run_market_update("market-update", "2026-12-04") == receipt
    assert observations == ["acquire", "release", receipt]



def test_full_rag_waits_for_current_index_and_deduplicates_verified_day(tmp_path, monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_auto as full

    raw = tmp_path / "stocks.db"
    monkeypatch.setattr(evolution, "raw_db_path", lambda: raw)
    monkeypatch.setattr(evolution, "_STATE", tmp_path / "evolution.json")
    monkeypatch.setattr(latent_api, "_submission", nullcontext)
    calendar = {"ready": False}
    monkeypatch.setattr(full, "evidence_key", lambda day: f"index-{day}" if calendar["ready"] else None)
    launched = []
    monkeypatch.setattr(evolution, "_launch", lambda state: launched.append(state["pending_date"]))
    date = "2026-12-10"
    proof = {"status": "completed", "target_date": date, "raw_db_path": str(raw),
             "coverage": {"target_date": date, "passed": True}}
    evolution._save({"enabled": True, "rag_round_enabled": True})
    evolution.notify_update(proof)
    assert launched == []
    calendar["ready"] = True
    evolution.notify_update(proof)
    evolution._save(evolution._state() | {"rag_day": date, "rag_fingerprint": f"index-{date}"})
    evolution.notify_update(proof)
    assert launched == [date]


def test_new_round_waits_for_due_pair_across_restart_and_worker_race(tmp_path, monkeypatch):
    from my_strategy.research_workbench import data_update, expert_full_rag_auto as auto, expert_retraining as training

    day = "2026-12-18"
    receipt = {"status": "completed", "target_date": day, "raw_db_path": str(tmp_path / "raw.db"),
               "coverage": {"target_date": day, "passed": True}}
    monkeypatch.setattr(evolution, "raw_db_path", lambda: tmp_path / "raw.db")
    monkeypatch.setattr(evolution, "_STATE", tmp_path / "state.json")
    monkeypatch.setattr(evolution, "_latest_update", lambda: receipt)
    monkeypatch.setattr(latent_api, "_submission", nullcontext)
    monkeypatch.setattr(auto, "evidence_key", lambda _: "index")
    monkeypatch.setattr(data_update, "trading_sessions", lambda: pd.bdate_range("2026-12-11", day))
    trained = {"state": "completed", "completed_through": "2026-12-11", "interval_sessions": 5,
               "jobs": {"standard": "s", "trend": "t"}, "snapshot_id": "abc",
               "panels": {"standard": "ps", "trend": "pt"}, "source_pair": {"standard_run_id": "s", "trend_run_id": "t"}}
    monkeypatch.setattr(training, "_read", lambda: trained)
    launched = []
    monkeypatch.setattr(evolution, "_launch", lambda value: launched.append(value["pending_date"]))
    evolution._save({"enabled": True, "training_enabled": True, "rag_round_enabled": True})
    evolution.notify_update(receipt)
    assert not launched and evolution._state()["state"] == "waiting_training"
    for state in ("queued", "training", "scoring", "failed", "blocked"):
        trained["state"] = state
        evolution.recover()
        assert not launched
    trained.update(state="completed", completed_through=day)
    evolution.recover()
    assert launched == [day]
    trained.update(state="training")
    assert evolution._run_rag_step(evolution._state(), day)
    assert evolution._state()["state"] == "waiting_training"
    evolution._save(evolution._state() | {"rag_round": {"status": "collecting", "round_id": "locked"}})
    evolution.recover()
    assert launched == [day, day]
    evolution._save(evolution._state() | {"rag_round": {"status": "completed", "round_id": "locked"}})
    evolution.recover()
    assert launched == [day, day]


def test_pending_pair_never_falls_back_to_an_older_catalog(monkeypatch):
    import pytest
    from my_strategy.research_workbench import expert_full_rag_auto as auto, expert_retraining as training

    monkeypatch.setattr(training, "_read", lambda: {"state": "scoring"})
    monkeypatch.setattr(expert_api, "_rag_panel_overview", lambda: pytest.fail("must not use the catalog"))
    with pytest.raises(ValueError, match="重训"):
        auto.sources()


def test_finishing_confirmation_releases_a_new_pair_for_same_day_recovery(tmp_path, monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_auto as auto, expert_full_rag_round as rounds
    from my_strategy.research_workbench import expert_retraining as training

    day = "2026-12-18"
    monkeypatch.setattr(evolution, "_STATE", tmp_path / "evolution.json")
    monkeypatch.setattr(latent_api, "_submission", nullcontext)
    monkeypatch.setattr(evolution, "_prepare", lambda _: {})
    monkeypatch.setattr(evolution, "refresh_replay", lambda *a, **k: {"status": "completed"})
    monkeypatch.setattr(auto, "evidence_key", lambda _: "fresh")
    monkeypatch.setattr(auto, "advance", lambda *a: {"status": "completed", "observed_sessions": 20})
    monkeypatch.setattr(auto, "consider", lambda *a, **k: {"state": "not_replaced"})
    monkeypatch.setattr(rounds, "load", lambda _: {"request": {"standard_run_id": "old"}})
    monkeypatch.setattr(training, "_read", lambda: {"state": "completed", "source_pair": {"standard_run_id": "new"}})
    evolution._save({"enabled": True, "training_enabled": True, "rag_round_enabled": True, "pending_date": day,
                     "rag_round": {"round_id": "locked", "status": "collecting"}})
    assert evolution._run_rag_step(evolution._state(), day)
    current = evolution._state()
    assert current["rag_round"]["release"]["state"] == "not_replaced"
    assert evolution._new_round(current, day, "fresh")


def test_full_rag_freezes_once_and_promotes_only_after_confirmation(tmp_path, monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_auto as full

    monkeypatch.setattr(evolution, "_STATE", tmp_path / "evolution.json")
    monkeypatch.setattr(latent_api, "_submission", nullcontext)
    monkeypatch.setattr(evolution, "_prepare", lambda dates: {"source_run_id": "native"})
    monkeypatch.setattr(evolution, "make_run_id", lambda *args: "test-round")
    monkeypatch.setattr(full, "evidence_key", lambda day: day)
    sealed = {"run_id": "test-round", "first_session": "2026-12-11", "confirmation_sessions": 20,
              "selected": {"entrypoint": "joint", "mode": "standard", "params": {"rag_weight_pct": 10},
                           "development_net_return": .01}}
    builds = []
    monkeypatch.setattr(full, "prepare", lambda run, day: builds.append((run, day)) or sealed)
    day = "2026-12-10"
    decisions = []
    monkeypatch.setattr(full, "advance", lambda identity, target:
                        {"status": "waiting"} if target == day else {"status": "completed", "observed_sessions": 20})

    def consider(identity, *, enabled):
        assert enabled()
        decisions.append(identity)
        return {"decision": "activated"}

    monkeypatch.setattr(full, "consider", consider)
    evolution._save({"enabled": True, "rag_round_enabled": True, "pending_date": day})
    evolution._run()
    assert evolution._state()["rag_round"]["round_id"] == "test-round"
    assert evolution._state()["state"] == "waiting_confirmation"
    assert (len(builds), decisions) == (1, [])
    evolution._save(evolution._state() | {"pending_date": "2027-01-12"})
    evolution._run()
    assert len(builds) == 1
    assert decisions == ["test-round"]
    assert evolution._state()["rag_round"]["release"]["decision"] == "activated"


def test_market_notifies_full_rag_after_index_refresh(monkeypatch, tmp_path):
    from my_strategy.research_workbench import evidence_store, rag_shadow, rag_expert_fusion_live

    events = []
    receipt = {"job_id": "market-update", "status": "completed", "target_date": "2026-12-08",
               "coverage": {"passed": True}}
    index = tmp_path / "index"
    index.touch()
    monkeypatch.setattr(market_update, "pipeline_lock", nullcontext)
    monkeypatch.setattr(market_update, "update_lock", nullcontext)
    monkeypatch.setattr(market_update, "_run_locked", lambda *args, **kwargs: receipt)
    monkeypatch.setattr(market_update, "_publish_pipeline", lambda *args, **kwargs: None)
    monkeypatch.setattr(market_update, "input_revision", lambda: {})
    monkeypatch.setattr(market_update, "_refresh_market", lambda day: {"status": "completed", "date": day})
    monkeypatch.setattr(evidence_store, "index_path", lambda: index)
    monkeypatch.setattr(evidence_store, "refresh", lambda day:
                        events.append(("index", day)) or {"status": "ready", "latest_date": day})
    monkeypatch.setattr(evolution, "refresh_replay",
                        lambda day: events.append(("replay", day)) or {"status": "completed"})
    monkeypatch.setattr(evolution, "_state", lambda: {"enabled": True})
    monkeypatch.setattr(evolution, "notify_update", lambda result: events.append(("evolution", result["target_date"])))
    monkeypatch.setattr(rag_shadow, "root_path", lambda: tmp_path)
    monkeypatch.setattr(rag_expert_fusion_live, "notify_update", lambda result: None)
    assert market_update.run_market_update("market-update", "2026-12-08") == receipt
    assert events == [("index", "2026-12-08"), ("replay", "2026-12-08"), ("evolution", "2026-12-08")]
    assert receipt["pipeline_status"] == "completed"



def test_missed_confirmation_is_retained_before_a_new_round(tmp_path, monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_auto as full

    monkeypatch.setattr(evolution, "_STATE", tmp_path / "evolution.json")
    monkeypatch.setattr(evolution, "artifact_run_dir", lambda run_id, create=False: tmp_path / run_id)
    monkeypatch.setattr(latent_api, "_submission", nullcontext)
    monkeypatch.setattr(evolution, "_prepare", lambda day: {"source_run_id": "native"})
    monkeypatch.setattr(evolution, "make_run_id", lambda *args: "new-round")
    monkeypatch.setattr(full, "evidence_key", lambda day: day)
    monkeypatch.setattr(full, "prepare", lambda run, day: {"run_id": run, "first_session": "2026-12-15",
                        "confirmation_sessions": 20, "selected": {"entrypoint": "joint", "mode": "standard",
                        "params": {"rag_weight_pct": 10}, "development_net_return": .01}})
    monkeypatch.setattr(full, "advance", lambda run, day: (
        {"status": "blocked", "missed_session": "2026-12-10", "reason": "错过同日快照"}
        if run == "old-round" else {"status": "waiting"}))
    evolution._save({"enabled": True, "rag_round_enabled": True, "pending_date": "2026-12-11",
                     "rag_round": {"round_id": "old-round", "status": "waiting"}})
    evolution._run()
    interrupted = tmp_path / "old-round" / "reports" / "expert_full_rag_interrupted.json"
    assert latent_api._read(interrupted)["missed_session"] == "2026-12-10"
    assert evolution._state()["rag_round"]["round_id"] == "old-round"
    assert evolution.promotion_enabled() is False
    evolution._save(evolution._state() | {"pending_date": "2026-12-14"})
    evolution._run()
    assert evolution._state()["rag_round"]["round_id"] == "new-round"
    assert interrupted.is_file()

def test_completed_confirmation_is_not_republished_when_only_replay_retries(monkeypatch, tmp_path):
    from my_strategy.research_workbench import expert_full_rag_auto as auto

    target = "2026-12-11"
    outcome = {"round_id": "locked", "status": "completed", "release": {"state": "activated"}}
    value = {"enabled": True, "rag_round_enabled": True, "rag_round": outcome, "rag_day": target,
             "rag_fingerprint": "fp", "pending_date": target, "rag_replay_pending": target}
    monkeypatch.setattr(evolution, "_STATE", tmp_path / "state.json")
    monkeypatch.setattr(latent_api, "_submission", nullcontext)
    monkeypatch.setattr(evolution, "_prepare", lambda _: None)
    monkeypatch.setattr(evolution, "refresh_replay", lambda *_, **__: {"status": "completed"})
    monkeypatch.setattr(auto, "evidence_key", lambda _: "fp")
    monkeypatch.setattr(auto, "advance", lambda *args: (_ for _ in ()).throw(AssertionError("already decided")))
    evolution._save(value)
    assert evolution._run_rag_step(value, target)
    assert evolution._state()["rag_round"] == outcome
    assert evolution._state()["rag_replay_pending"] is None


def test_migrated_status_uses_effective_switches_and_no_legacy_restore(monkeypatch):
    from my_strategy.model_registry import strategy_lifecycle

    value = {"enabled": False, "promotion_enabled": True, "rag_round_enabled": False, "state": "idle"}
    monkeypatch.setattr(strategy_lifecycle, "resolve", lambda _: {"package_id": "production"})
    monkeypatch.setattr(evolution, "_state", lambda: value)
    monkeypatch.setattr(evolution, "active_hybrid_fallback", lambda: (_ for _ in ()).throw(AssertionError("legacy path")))
    status = evolution.status()
    assert status["promotion_enabled"] and not status["promotion_effective"]
    assert status["promotion_disabled_reasons"] and not evolution._rag_promotion_enabled()
    value.update(enabled=True, rag_round_enabled=True)
    assert evolution.status()["promotion_effective"] and evolution._rag_promotion_enabled()
    value.update(promotion_enabled=False)
    assert not evolution.status()["promotion_effective"]


def test_replay_advances_both_channels_and_does_not_hide_partial_failure(monkeypatch):
    from my_strategy.research_workbench import full_rag_replay_tail, production_backtest

    ids = {"research_best": "one", "production": "two"}
    monkeypatch.setattr(production_backtest, "current_model", lambda *, selection:
                        {"model_id": ids[selection], "replay_basis": "prospective_frozen_ledgers"})
    monkeypatch.setattr(production_backtest, "_pinned", lambda identity, _: identity)
    monkeypatch.setattr(full_rag_replay_tail, "coverage", lambda _: {"end": "2026-12-10"})
    calls = []
    monkeypatch.setattr(evolution, "_prepare", lambda _: calls.append("prepare"))

    def extend(archive, day):
        calls.append(archive)
        if archive == "one":
            raise ValueError("缺账本")
        return {"end": day, "added": 1}

    monkeypatch.setattr(full_rag_replay_tail, "extend", extend)
    result = evolution.refresh_replay("2026-12-11")
    assert result["status"] == "partial" and "缺账本" in result["message"]
    assert result["channels"]["production"]["end"] == "2026-12-11"
    assert result["channels"]["research_best"]["status"] == "failed"
    assert sorted(calls) == ["one", "prepare", "two"]
    calls.clear()
    ids["research_best"] = "two"
    assert evolution.refresh_replay("2026-12-11")["status"] == "completed"
    assert calls == ["prepare", "two"]


def test_full_replay_can_advance_while_optimization_is_disabled(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from my_strategy.research_workbench import full_rag_replay_tail, production_backtest

    monkeypatch.setattr(evolution, "_STATE", tmp_path / "disabled.json")
    evolution._save({"enabled": False, "rag_round_enabled": False})
    model = {"model_id": "0123456789abcdef", "replay_basis": "historical_training_replay"}
    archive = SimpleNamespace(metadata=model)
    monkeypatch.setattr(production_backtest, "current_model", lambda *, selection: model)
    monkeypatch.setattr(production_backtest, "_pinned", lambda *args: archive)
    monkeypatch.setattr(full_rag_replay_tail, "coverage", lambda item: {"end": "2026-12-08"})
    calls = []
    monkeypatch.setattr(evolution, "_prepare", lambda day: calls.append(("prepare", day)))
    monkeypatch.setattr(full_rag_replay_tail, "extend", lambda item, day: calls.append(("extend", day)) or {
        "end": day, "added": 3,
    })
    result = evolution.refresh_replay("2026-12-11")
    assert result.pop("channels").keys() == {"research_best", "production"}
    assert result == {
        "status": "completed", "model_id": model["model_id"], "end": "2026-12-11", "added": 3,
    }
    assert calls == [("prepare", "2026-12-11"), ("extend", "2026-12-11")]
    assert evolution._state()["enabled"] is False
