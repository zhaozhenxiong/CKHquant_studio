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

    def run(job, source=None):
        return market_update.run_market_update(job, DAY, cache=cache, config=config, resume_job_id=source)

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


def test_resume_rechecks_all_derived_stages_when_market_inputs_changed(pipeline):
    pipeline.failed.add("fusion")
    pipeline.run("first")
    pipeline.failed.clear()
    pipeline.revision["source"] = "repaired"
    pipeline.calls.clear()
    restored = pipeline.run("resumed", "first")
    assert restored["status"] == "completed"
    assert pipeline.calls == ["evidence", "replay", "market", "evolution", "shadow", "fusion"]


def test_resume_rejects_changed_latest_session_before_derived_work(pipeline):
    pipeline.run("first")
    with sqlite3.connect(pipeline.raw) as connection:
        connection.execute("INSERT INTO stock_daily_normalized VALUES ('2026-12-14')")
    pipeline.calls.clear()
    with pytest.raises(ValueError, match="行情日期已变化"):
        pipeline.run("resumed", "first")
    assert not pipeline.calls and not (pipeline.receipts / "resumed.json").exists()


def test_pipeline_lock_blocks_parallel_cli_and_manual_workers(pipeline):
    with market_update.pipeline_lock(), pytest.raises(market_update.UpdateInProgress):
        pipeline.run("blocked")
    assert not pipeline.calls


def test_disabled_training_still_has_an_independent_replay_stage(pipeline, monkeypatch):
    monkeypatch.setattr(expert_joint_evolution, "_state", lambda: {"enabled": False})
    monkeypatch.setattr(market_update, "_notify_evolution", REAL_NOTIFY_EVOLUTION)
    result = pipeline.run("training-off")
    assert result["status"] == "completed"
    assert result["pipeline"]["evolution"]["status"] == "skipped"
    assert pipeline.calls == ["raw", "evidence", "replay", "market", "shadow", "fusion"]
