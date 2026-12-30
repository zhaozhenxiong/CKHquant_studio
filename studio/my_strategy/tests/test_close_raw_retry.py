"""A delayed close tail may retry against pinned input, without republishing raw data."""
from contextlib import nullcontext
from datetime import datetime
import json
import os
import sqlite3
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.research_workbench import data_api, data_update, market_update


DAY = "2026-12-24"
NOW = datetime.fromisoformat(DAY + "T19:00:00+08:00")
PIN = {"raw_db": "db", "benchmark": "index"}


def _job(i):
    result = {
        "schema": market_update.SCHEMA, "job_id": f"close-{i}", "target_date": DAY,
        "status": "partial", "raw_status": "partial", "local_tail_inputs": dict(PIN),
        "coverage": {"passed": True, "target_date": DAY},
        "stock_update": {"validation": {"passed": True}, "target_date": DAY},
        "pipeline": {"tail": {"status": "failed", "message": "交易状态待核验"}},
    }
    return dict(job_id=result["job_id"], status="partial", target_date=DAY, result=result,
                origin="scheduled", created_at=f"{DAY}T15:{i:02}:00+08:00")


@pytest.fixture
def queue(tmp_path, monkeypatch):
    jobs = [_job(i) for i in (3, 2, 1)]
    revision = dict(PIN)
    recheck = {"passed": False, "validation": {"passed": True}, "missing": ["000001.SZ"]}
    commands = []
    monkeypatch.setattr(data_api, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(data_api, "_jobs", lambda: jobs)
    monkeypatch.setattr(data_api, "_target", lambda: DAY)
    monkeypatch.setattr(data_api.latent_api, "_submission", nullcontext)
    monkeypatch.setattr(market_update, "pipeline_lock", nullcontext)
    monkeypatch.setattr(market_update, "update_lock", nullcontext)
    monkeypatch.setattr(market_update, "input_revision", lambda: dict(revision))
    monkeypatch.setattr(market_update, "_recheck_partial", lambda target: recheck)
    monkeypatch.setattr(data_api, "make_run_id", lambda *args: "retry")
    monkeypatch.setattr(data_api.subprocess, "Popen",
                        lambda cmd, **kwargs: commands.append(cmd) or SimpleNamespace(pid=os.getpid()))
    monkeypatch.setattr(data_api, "Thread", lambda **kwargs: SimpleNamespace(start=lambda: None))
    return SimpleNamespace(jobs=jobs, commands=commands, revision=revision, recheck=recheck)


def test_scheduled_fourth_raw_scan_is_replaced_by_tail_retry(queue):
    data_api._submit(scheduled_at=NOW)
    assert queue.commands[0][-2:] == ["--resume-job-id", "close-3"]
    resumed = _job(4)
    resumed["result"]["resumed_from"] = "close-3"
    plan = data_api._retry_plan([resumed, *queue.jobs], DAY)
    assert plan["tail"]["attempts"] == 4
    assert plan["raw"].get("executions", plan["raw"]["attempts"]) == 3
    resumed["result"]["pipeline"]["tail"]["status"] = "completed"
    plan = data_api._retry_plan([resumed, *queue.jobs], DAY)
    assert "executions" not in plan["raw"] and plan["raw"]["next_retry_at"] is None


def test_pending_status_suppresses_downloads_only_until_publication(queue, monkeypatch):
    queue.jobs[:] = [_job(1)]
    source = queue.jobs[0]["result"]
    source["pipeline"]["tail"]["staged"] = {"date": DAY, "run_id": "checkpoint"}
    monkeypatch.setattr(market_update, "staged_skips", lambda *args: {"000001.SZ": "pending"})
    data_api._submit(scheduled_at=NOW)
    assert queue.commands[0][-2:] == ["--resume-job-id", "close-1"]
    assert source["raw_status"] == "partial"


@pytest.mark.parametrize("manual", [True, False])
def test_real_gaps_only_are_retried_and_have_independent_diagnostics(queue, monkeypatch, manual):
    queue.jobs[:] = [_job(1)]
    source = queue.jobs[0]["result"]
    queue.recheck["missing"].append("000002.SZ")
    source["stock_update"]["download_errors"] = {"000002.SZ": "主源请求超时"}
    source["pipeline"]["tail"]["staged"] = {
        "date": DAY, "run_id": "checkpoint", "days": [dict(date=DAY, missing_status=["000002.SZ"])],
        "sources": dict(reference="waiting", status="waiting")}
    monkeypatch.setattr(market_update, "staged_skips", lambda *args: {"000001.SZ": "pending"})
    plan = data_api._retry_plan(queue.jobs, DAY)
    assert "000002.SZ" in plan["raw"]["last_error"]
    assert plan["raw"]["next_retry_at"] == plan["tail"]["next_retry_at"]
    data_api._submit(scheduled_at=None if manual else NOW, resume_only=manual)
    command = queue.commands[0]
    assert "--resume-job-id" not in command
    assert command[command.index("--retry-raw-job-id")+1] == "close-1"


def test_tail_deadline_survives_raw_exhaustion_and_does_not_label_local_only(queue):
    from my_strategy.research_workbench import close_recovery
    source = queue.jobs[0]["result"]
    source["stock_update"]["download_errors"] = {"000002.SZ": "腾讯请求超时"}
    source["pipeline"]["tail"]["staged"] = {
        "date": DAY, "run_id": "checkpoint", "days": [dict(date=DAY, missing_status=["000002.SZ"])],
        "sources": dict(reference="waiting", status="waiting")}
    plan = data_api._retry_plan(queue.jobs, DAY, NOW)
    assert not plan["raw"]["next_retry_at"] and plan["raw"]["last_error"]
    assert plan["tail"]["next_retry_at"]
    assert not close_recovery.supervision(DAY, None, queue.jobs[0], plan, NOW, True)["local_watch"]
    late = datetime.fromisoformat(DAY + "T21:20:00+08:00")
    assert not data_api._scheduled_due(queue.jobs[:1], DAY, late)


def test_partial_rescan_rechecks_identity_before_using_skip_hint(queue, tmp_path, monkeypatch):
    root = tmp_path / "market_updates"
    root.mkdir()
    source = queue.jobs[0]["result"] | {"raw_db_path": str((tmp_path / "warehouse.db").resolve())}
    (root / "close-3.json").write_text(json.dumps(source), encoding="utf8")
    monkeypatch.setattr(market_update, "raw_db_path", lambda: tmp_path / "warehouse.db")
    from my_strategy.research_workbench import close_tail
    monkeypatch.setattr(close_tail, "pending_nontrading", lambda *_: {"000001.SZ": "suspended"})
    monkeypatch.setattr(market_update, "_run_locked", lambda *a, **kw: {"used": kw.get("staged_skips")})
    cache = SimpleNamespace(metadata_dir=tmp_path)
    args = dict(cache=cache, retry_raw_job_id="close-3")
    assert market_update.run_market_update("next", DAY, **args)["used"] == {"000001.SZ": "suspended"}
    queue.revision["raw_db"] = "new"
    assert not market_update.run_market_update("another", DAY, **args)["used"]


def test_tail_budget_survives_new_strategy_and_still_allows_manual_recovery(queue, monkeypatch):
    for index in (4, 5, 6):
        job = _job(index)
        job["result"]["resumed_from"] = queue.jobs[0]["job_id"]
        queue.jobs.insert(0, job)
    monkeypatch.setattr(market_update, "strategy_changed", lambda _: True)
    queue.revision["calendar"] = "new"
    assert not data_api._scheduled_due(queue.jobs, DAY, NOW)
    assert data_api._submit(scheduled_at=NOW) is None
    data_api._submit(resume_only=True)
    assert queue.commands[0][-2:] == ["--resume-job-id", "close-6"]


def test_new_strategy_cannot_bypass_failed_evidence_budget(queue, monkeypatch):
    for job in queue.jobs:
        job["result"].update(raw_status="completed", strategy_versions={"production": ["old", 1]},
                             pipeline={"tail": {"status": "completed"}, "evidence": {"status": "failed"}})
    monkeypatch.setattr(market_update, "strategy_changed", lambda _: True)
    assert not data_api._scheduled_due(queue.jobs, DAY, NOW)
    assert data_api._submit(scheduled_at=NOW) is None and not queue.commands


def test_blank_legacy_revision_does_not_reopen_completed_day():
    job = _job(1)
    job.update(status="completed", result={"coverage": {"passed": True}, "local_tail_inputs": {}})
    assert not data_api._scheduled_due([job], DAY, NOW)


@pytest.mark.parametrize("mode", ["early", "manual", "resume"])
def test_partial_raw_retry_is_explicit_before_budget_exhaustion(queue, mode):
    queue.jobs.pop()
    data_api._submit(scheduled_at=NOW if mode == "early" else None, resume_only=mode == "resume")
    assert ("--resume-job-id" in queue.commands[0]) == (mode == "resume")


@pytest.mark.parametrize("problem", ["raw_db", "benchmark", "missing_pin", "bad_rows", "coverage"])
def test_untrusted_tail_recovery_cannot_bypass_raw_limit(queue, problem):
    result = queue.jobs[0]["result"]
    if problem in PIN:
        queue.revision[problem] = "changed"
    elif problem == "missing_pin":
        result["local_tail_inputs"].pop("benchmark")
    elif problem == "bad_rows":
        queue.recheck["validation"]["passed"] = False
    else:
        result["coverage"]["passed"] = False
    assert data_api._submit(scheduled_at=NOW) is None
    assert not queue.commands
    data_api._submit()
    assert "--resume-job-id" not in queue.commands[0]


def test_worker_rechecks_partial_under_lock_and_never_claims_success(queue, tmp_path, monkeypatch):
    raw = tmp_path / "raw.db"
    with sqlite3.connect(raw) as db:
        db.execute("CREATE TABLE stock_daily_normalized (date TEXT)")
        db.execute("INSERT INTO stock_daily_normalized VALUES (?)", (DAY,))
    monkeypatch.setattr(market_update, "raw_db_path", lambda: raw)
    monkeypatch.setattr(data_update, "trading_sessions", lambda: pd.DatetimeIndex([DAY]))
    monkeypatch.setattr(data_update, "latest_complete_session", lambda **kwargs: DAY)
    monkeypatch.setattr(market_update, "_coverage", lambda *args: {"passed": True})
    cache = SimpleNamespace(metadata_dir=tmp_path)
    root = tmp_path / "market_updates"
    root.mkdir()
    source = queue.jobs[0]["result"] | {"raw_db_path": str(raw)}
    (root / "close-3.json").write_text(json.dumps(source), encoding="utf-8")
    args = dict(destination=None, cache=cache, config=None, origin="scheduled")
    restored = market_update._resume_raw("retry", DAY, "close-3", **args)
    assert restored["raw_status"] == restored["status"] == "partial"
    assert not restored["raw_recheck"]["passed"] and restored["resumed_from"] == "close-3"
    # Simulate loss of the worker between its first durable checkpoint and _downstream.
    interrupted = data_api._derive(dict(job_id="retry", origin="scheduled", result=restored, target_date=DAY,
                                        status="partial", created_at=DAY + "T15:40:00+08:00"))
    assert interrupted["result"]["interrupted"]
    assert data_api._retry_plan([interrupted, *queue.jobs], DAY)["tail"]["attempts"] == 4
    assert market_update._can_retry_tail(restored, queue.revision, queue.recheck)
    again = market_update._resume_raw("recovered", DAY, "retry", **args)
    assert again["raw_status"] == "partial" and again["resumed_from"] == "retry"
    queue.revision["raw_db"] = "changed"
    with pytest.raises(ValueError):
        market_update._resume_raw("race", DAY, "close-3", **args)
    assert not (root / "race.json").exists()
