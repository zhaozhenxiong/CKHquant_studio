"""Market-stage recovery tests use isolated receipts and a tiny temporary warehouse."""

from pathlib import Path
from types import SimpleNamespace
import json
import os
import sqlite3

import pandas as pd
import pytest

from my_strategy.data_manager.external_market import ExternalMarketCache
from my_strategy.research_workbench import data_update, expert_joint_evolution, market_update


DAY = "2026-12-11"
REAL_NOTIFY_EVOLUTION = market_update._notify_evolution


def test_staged_check_is_separate_from_published_readiness(pipeline, monkeypatch):
    from my_strategy.research_workbench import close_tail, data_api, daily_report, market_delivery, score_health, training_snapshot

    checked = close_tail.describe([dict(date=DAY, traded=2, reference=2, hfq=1, missing_reference=[],
                                        missing_hfq=["a"], missing_status=["b"])])

    def pending(_):
        raise close_tail.PendingCoverage("检查未通过", "tail-run", checked)

    monkeypatch.setattr(market_update, "_prepare_tail", pending)
    receipt = pipeline.run("stage")
    assert receipt["pipeline"]["tail"]["staged"]["days"] == checked["days"]
    monkeypatch.setattr(data_api, "_jobs", lambda: [dict(job_id="stage", target_date=DAY, status="partial",
                                                         result=receipt, updated_at=receipt["finished_at"])])
    monkeypatch.setattr(data_api, "_public", lambda row: row)
    monkeypatch.setattr(data_api, "_target", lambda: DAY)
    monkeypatch.setattr(data_api, "current_readiness", lambda _: {
        "tail": dict(status="blocked", date=DAY, days=[dict(date=DAY, reference=0)], message="已发布 0/2"),
        "market": dict(status="stale"), "evidence": dict(status="pending")})
    monkeypatch.setattr(market_update, "benchmark_quality", lambda: {})
    monkeypatch.setattr(training_snapshot, "latest", lambda: None)
    monkeypatch.setattr(daily_report, "stage", lambda _: {})
    monkeypatch.setattr(market_delivery, "stage", lambda _: None)
    monkeypatch.setattr(score_health, "portfolio_stage", lambda *_: None)
    current = data_api._status()["current_readiness"]
    assert current["tail"]["message"] == "已发布 0/2" and current["tail"]["days"][0]["reference"] == 0
    assert current["tail"]["staged"]["days"][0]["reference"] == 2
    assert current["tail"]["staged"]["message"] == checked["message"]
    assert current["tail"]["last_error"] == "检查未通过"
    assert current["market"]["waiting_for"] == current["evidence"]["waiting_for"] == "tail"
    assert current["ledger"]["waiting_for"] == "tail"
    pipeline.revision["source"] = "corrected"
    assert "staged" not in data_api._status()["current_readiness"]["tail"]


def test_partial_raw_unverified_after_tail_cannot_trigger_downstream(pipeline, monkeypatch):
    original = market_update._run_locked
    monkeypatch.setattr(market_update, "_run_locked", lambda *a, **kw: {**original(*a, **kw), "status": "partial"})
    monkeypatch.setattr(market_update, "_prepare_tail", lambda _: {"status": "completed"})
    monkeypatch.setattr(market_update, "_recheck_partial", lambda _: {"passed": False, "missing": ["a"]})
    monkeypatch.setattr(expert_joint_evolution, "raw_db_path", lambda: pipeline.raw)
    receipt = pipeline.run("partial")
    assert receipt["status"] == receipt["pipeline_status"] == "partial"
    assert receipt["pipeline"]["tail"]["status"] == "completed"
    assert receipt["pipeline"]["raw"]["status"] == "partial"
    assert receipt["pipeline"]["replay"]["waiting_for"] == "raw"
    assert pipeline.calls == ["raw"]
    assert expert_joint_evolution._ready_target(receipt) is None


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    raw = tmp_path / "raw.db"
    with sqlite3.connect(raw) as connection:
        connection.execute("CREATE TABLE stock_daily_normalized (date TEXT)")
        connection.execute("INSERT INTO stock_daily_normalized VALUES (?)", (DAY,))
    config = {"data_root": str(tmp_path / "data")}
    cache = ExternalMarketCache(config)
    receipts = cache.metadata_dir / "market_updates"
    monkeypatch.setattr(market_update, "raw_db_path", lambda: raw)
    monkeypatch.setattr(data_update, "trading_sessions", lambda: pd.DatetimeIndex([DAY]))
    monkeypatch.setattr(data_update, "latest_complete_session", lambda **kwargs: DAY)
    revision = {"source": "v1"}
    monkeypatch.setattr(market_update, "input_revision", lambda: dict(revision))
    monkeypatch.setattr(market_update, "_coverage", lambda *args: {"passed": True})
    calls = []
    failed = set()

    def run_raw(job_id, target, *args, **kwargs):
        calls.append("raw")
        return {
            "schema": market_update.SCHEMA, "job_id": job_id, "status": "completed",
            "raw_db_path": str(raw), "target_date": target, "coverage": {"passed": True},
            "started_at": target + "T15:00:00+08:00", "finished_at": target + "T15:10:00+08:00",
            "stock_update": {"status": "completed", "message": "原始行情已核验。"},
            "benchmark_update": {"status": "success"}, "local_tail_inputs": dict(revision),
        }

    def stage(name):
        calls.append(name)
        if name in failed:
            raise OSError(name + " temporarily unavailable")
        # Replay publishes tail evidence with the ordinary raw writer lock.
        if name == "replay":
            with market_update.update_lock():
                pass
        return {"status": "completed"}

    monkeypatch.setattr(market_update, "_run_locked", run_raw)
    monkeypatch.setattr(market_update, "_refresh_evidence", lambda day: stage("evidence"))
    monkeypatch.setattr(market_update, "_refresh_market", lambda day: stage("market"))
    monkeypatch.setattr(expert_joint_evolution, "refresh_replay", lambda day: stage("replay"))
    monkeypatch.setattr(market_update, "_notify_evolution", lambda result: stage("evolution"))
    monkeypatch.setattr(market_update, "_refresh_shadow", lambda result: stage("shadow"))
    monkeypatch.setattr(market_update, "_notify_fusion", lambda result: stage("fusion"))

    def run(job, source=None, **kwargs):
        return market_update.run_market_update(job, DAY, cache=cache, config=config, resume_job_id=source, **kwargs)

    return SimpleNamespace(run=run, calls=calls, failed=failed, receipts=receipts, raw=raw, revision=revision)


def test_index_failure_is_durable_and_resume_reuses_stock_and_benchmark(pipeline):
    pipeline.failed.add("evidence")
    first = pipeline.run("first")
    assert first["status"] == first["pipeline_status"] == "partial"
    assert first["raw_status"] == "completed"
    assert first["pipeline"]["evidence"]["status"] == "failed"
    assert first["pipeline"]["replay"]["status"] == "pending"
    assert pipeline.calls == ["raw", "evidence", "market"]
    before = (pipeline.receipts / "first.json").read_bytes()

    pipeline.failed.clear()
    restored = pipeline.run("resumed", "first")
    assert restored["status"] == restored["pipeline_status"] == "completed"
    assert restored["resumed_from"] == "first"
    assert pipeline.calls == ["raw", "evidence", "market", "evidence", "replay", "market", "evolution", "shadow", "fusion"]
    assert (pipeline.receipts / "first.json").read_bytes() == before
    assert json.loads((pipeline.receipts / "resumed.json").read_text(encoding="utf-8")) == restored


def test_alias_change_invalidates_completed_scores_ledger_and_market_only(pipeline, monkeypatch):
    from my_strategy.research_workbench import data_api
    from datetime import datetime
    versions = {"production": ["same", 1], "research_best": ["prior", 1]}
    monkeypatch.setattr(market_update, "_strategy_versions", lambda: dict(versions), raising=False)
    first = pipeline.run("first")
    versions["research_best"] = ["new", 2]
    job = dict(target_date=DAY, status="completed", result=first)
    assert data_api._scheduled_due([job], DAY, datetime.fromisoformat(DAY+"T17:50:00+08:00"))
    pipeline.calls.clear()
    second = pipeline.run("second", "first")
    assert second["status"] == "completed"
    assert pipeline.calls == ["replay", "market"]
    assert second["strategy_versions"] == versions
    assert first["strategy_versions"]["research_best"][0] == "prior"


def test_replay_failure_does_not_stop_training_notification_and_only_failed_stage_is_retried(pipeline):
    pipeline.failed.add("replay")
    first = pipeline.run("first")
    assert first["status"] == "partial" and first["pipeline"]["replay"]["status"] == "failed"
    assert first["pipeline"]["evolution"]["status"] == "completed"
    pipeline.failed.clear()
    pipeline.calls.clear()
    restored = pipeline.run("resumed", "first")
    assert restored["status"] == "completed"
    assert pipeline.calls == ["replay", "market"]


def test_deferred_failure_is_not_counted_twice_and_manual_resume_can_clear_it(pipeline):
    pipeline.failed.update({"evidence", "market"})
    pipeline.run("first")
    pipeline.failed.clear()
    pipeline.calls.clear()
    result = pipeline.run("deferred", "first", defer=("evidence",))
    assert pipeline.calls == ["market"] and result["status"] == "partial"
    assert result["pipeline"]["evidence"]["deferred"] and result["pipeline"]["evidence"]["job_id"] == "first"
    assert pipeline.run("last", "deferred")["status"] == "completed"


def test_process_loss_after_replay_does_not_reuse_the_older_market(pipeline, monkeypatch):
    pipeline.failed.add("replay")
    pipeline.run("first")
    pipeline.failed.clear()

    def interrupt(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(market_update, "_daily_ledger", interrupt)
        with pytest.raises(KeyboardInterrupt):
            pipeline.run("lost", "first")
    pipeline.calls.clear()
    assert pipeline.run("last", "lost")["status"] == "completed"
    assert pipeline.calls == ["market"]


def test_resume_rechecks_all_derived_stages_when_market_inputs_changed(pipeline):
    pipeline.failed.add("fusion")
    pipeline.run("first")
    pipeline.failed.clear()
    pipeline.revision["source"] = "repaired"
    pipeline.calls.clear()
    restored = pipeline.run("resumed", "first")
    assert restored["status"] == "completed"
    assert pipeline.calls == ["evidence", "replay", "market", "evolution", "shadow", "fusion"]


def test_observation_failure_retries_only_that_task_after_close(pipeline, monkeypatch):
    from datetime import datetime
    from my_strategy.research_workbench import data_api

    pipeline.failed.add("fusion")
    first = pipeline.run("optional")
    assert first["core_status"] == first["status"] == "completed"
    assert first["auxiliary_status"] == "partial" and "fusion" in first["error"]
    job = dict(job_id="optional", status=first["status"], target_date=DAY, result=first,
               origin="scheduled", updated_at=DAY+"T16:30:00+08:00")
    assert data_api._scheduled_due([job], DAY, datetime.fromisoformat(DAY+"T16:36:00+08:00"))
    pipeline.failed.clear()
    pipeline.calls.clear()
    assert pipeline.run("recovered", "optional")["auxiliary_status"] == "completed"
    assert pipeline.calls == ["fusion"]


def test_resume_rejects_changed_latest_session_before_derived_work(pipeline):
    pipeline.run("first")
    with sqlite3.connect(pipeline.raw) as connection:
        connection.execute("INSERT INTO stock_daily_normalized VALUES ('2026-12-14')")
    pipeline.calls.clear()
    with pytest.raises(ValueError, match="行情日期已变化"):
        pipeline.run("resumed", "first")
    assert not pipeline.calls and not (pipeline.receipts / "resumed.json").exists()


def test_second_resume_keeps_reconciled_raw_status(pipeline, monkeypatch):
    pipeline.failed.add("fusion")
    pipeline.run("initial")
    path = pipeline.receipts / "initial.json"
    receipt = json.loads(path.read_text(encoding="utf-8"))
    receipt["raw_status"] = "partial"
    receipt["stock_update"]["message"] = "缺少日线"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    monkeypatch.setattr(market_update, "_recheck_partial", lambda day: {"passed": True, "missing": []})
    pipeline.failed.clear()
    pipeline.run("fixed", "initial")
    pipeline.calls.clear()
    final = pipeline.run("rerun", "fixed")
    assert "已复核" in final["pipeline"]["raw"]["message"]
    assert not pipeline.calls


def test_pipeline_lock_blocks_parallel_cli_and_manual_workers(pipeline):
    with market_update.pipeline_lock(), pytest.raises(market_update.UpdateInProgress):
        pipeline.run("blocked")
    assert not pipeline.calls


def test_tail_failure_blocks_evidence_until_verified_and_recovery_indexes_once(pipeline, monkeypatch):
    def acquire(day):
        pipeline.calls.append("tail")
        if "tail" in pipeline.failed:
            raise ValueError("成交参考仍缺 2 条")
        return {"status": "completed"}

    monkeypatch.setattr(market_update, "_prepare_tail", acquire)
    monkeypatch.setattr(expert_joint_evolution, "refresh_replay",
                        lambda day, prepared: pipeline.calls.append("prepared" if prepared else "unexpected") or {})
    pipeline.failed.add("tail")
    first = pipeline.run("incomplete")
    assert first["status"] == "partial"
    assert first["pipeline"]["evidence"]["status"] == "blocked"
    assert first["pipeline"]["market"]["status"] == "blocked"
    assert expert_joint_evolution._ready_target(first) is None
    assert pipeline.calls == ["raw", "tail"]
    pipeline.failed.clear()
    pipeline.calls.clear()
    last = pipeline.run("recovered", "incomplete")
    assert last["status"] == "completed"
    assert pipeline.calls == ["tail", "evidence", "prepared", "market", "evolution", "shadow", "fusion"]
    pipeline.calls.clear()
    assert pipeline.run("again", "recovered")["status"] == "completed"
    assert pipeline.calls == []


def test_disabled_training_still_has_an_independent_replay_stage(pipeline, monkeypatch):
    monkeypatch.setattr(expert_joint_evolution, "_state", lambda: {"enabled": False})
    monkeypatch.setattr(market_update, "_notify_evolution", REAL_NOTIFY_EVOLUTION)
    result = pipeline.run("training-off")
    assert result["status"] == "completed"
    assert result["pipeline"]["evolution"]["status"] == "skipped"
    assert pipeline.calls == ["raw", "evidence", "replay", "market", "shadow", "fusion"]
