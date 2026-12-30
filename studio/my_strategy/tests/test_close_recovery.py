"""Reproduce a late close, a lost worker and missed sessions without touching a warehouse."""
from contextlib import nullcontext
from datetime import datetime, timedelta
import os
import sqlite3
from types import SimpleNamespace

import pytest

from my_strategy.research_workbench import close_recovery, close_tail, data_api as api, market_update as update


DAY = "2026-12-24"
PIN = dict(raw_db="stock", benchmark="csi300", versioned_status={"sha256": "prior"})


def at(clock):
    return datetime.fromisoformat(f"{DAY}T{clock}:00+08:00")


def test_observation_keeps_missing_sessions_and_does_not_guess_old_durations():
    days = [f"2026-12-{day}" for day in (17, 18, 21, 22, 23, 24)]
    current = dict(date=DAY, run_id="release", published_at=at("19:29").isoformat(),
                   tail_verified_at=at("19:19").isoformat())
    jobs = [dict(target_date=DAY, origin=origin) for origin in ["workbench", "scheduled"]]
    window = close_recovery.observation(days, jobs, [current, {"date": days[-2], "run_id": "legacy"}])
    assert len(window) == 5 and window[0]["within_15_minutes"] is True
    assert window[0]["manual"] == window[0]["scheduled"] == 1
    assert window[1]["seconds_to_publication"] is None and window[2]["report_run"] is None


def partial(i, stamp="15:30", **staged):
    receipt = dict(job_id=f"receipt-{i}", target_date=DAY, coverage={"passed": True},
                   local_tail_inputs=dict(PIN), raw_status="partial", pipeline_status="partial",
                   stock_update={"validation": {"passed": True}, "target_date": DAY},
                   pipeline={"tail": {"status": "failed", "message": "待核验", "staged": staged}})
    if i > 3:
        receipt["resumed_from"] = f"receipt-{i-1}"
    return dict(job_id=receipt["job_id"], target_date=DAY, status="partial", result=receipt,
                created_at=at(stamp).isoformat(), origin="scheduled")


@pytest.fixture
def queue(tmp_path, monkeypatch):
    jobs = [partial(i, f"15:{i:02}") for i in range(6, 0, -1)]
    revision = dict(PIN)
    check = {"passed": False, "validation": {"passed": True}, "missing": ["000656.SZ"]}
    commands = []
    monkeypatch.setattr(api, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(api, "_jobs", lambda: jobs)
    monkeypatch.setattr(api, "_latest_raw_date", lambda: DAY)
    monkeypatch.setattr(api, "_timestamp", lambda: at("19:19").isoformat())
    monkeypatch.setattr(api.latent_api, "_submission", nullcontext)
    monkeypatch.setattr(update, "pipeline_lock", nullcontext)
    monkeypatch.setattr(update, "update_lock", nullcontext)
    monkeypatch.setattr(update, "input_revision", lambda: dict(revision))
    monkeypatch.setattr(update, "_recheck_partial", lambda target: check)
    monkeypatch.setattr(api, "make_run_id", lambda *a: "test-retry")
    monkeypatch.setattr(api.subprocess, "Popen",
                        lambda cmd, **kw: commands.append(cmd) or SimpleNamespace(pid=os.getpid()))
    monkeypatch.setattr(api, "Thread", lambda **kw: SimpleNamespace(start=lambda: None))
    return SimpleNamespace(jobs=jobs, commands=commands, revision=revision, check=check)


def test_late_verified_evidence_unblocks_only_local_check(queue):
    now = at("19:19")
    assert not api._scheduled_due(queue.jobs, DAY, now)
    queue.revision["calendar"] = "renewed"
    assert not api._scheduled_due(queue.jobs, DAY, now)
    queue.revision["versioned_status"] = {"sha256": "two-new-statuses"}
    queue.check.update(passed=True, missing=[])
    assert api._scheduled_due(queue.jobs, DAY, now)
    api._submit(scheduled_at=now)
    cmd = queue.commands[0]
    assert "--local-only" in cmd and "--resume-job-id" in cmd and "--defer" not in cmd
    latest = partial(7, "19:20")
    latest["result"].update(local_tail_inputs=dict(queue.revision), local_only=True)
    queue.jobs.insert(0, latest)
    assert not api._scheduled_due(queue.jobs, DAY, at("20:30"))


def test_outside_roster_status_requires_complete_raw_recheck_before_local_retry(queue):
    for job in queue.jobs:
        job["result"]["pipeline"]["tail"] = {"status": "completed"}
    queue.revision["status_updates"] = {"sha256": "new"}
    assert not api._scheduled_due(queue.jobs, DAY, at("20:00"))
    queue.check.update(passed=True, missing=[])
    api._submit(scheduled_at=at("20:10"))
    assert "--local-only" in queue.commands[0] and "--resume-job-id" in queue.commands[0]


@pytest.mark.parametrize("state", ["failed", "running"])
def test_auxiliary_launch_cannot_hide_ready_close(queue, monkeypatch, state):
    from my_strategy.research_workbench import expert_joint_evolution as evolution
    parent = queue.jobs[0]
    parent["result"].update(core_status="completed", status="completed", raw_status="completed",
                            pipeline_status="completed", pipeline={"tail": {"status": "completed"}})
    monkeypatch.setattr(evolution, "_ready_target", lambda receipt: receipt.get("target_date"))
    queue.jobs.insert(0, dict(job_id="child", target_date=DAY, status=state, origin="scheduled",
                              resumed_from=parent["job_id"], created_at=at("18:55").isoformat()))
    assert evolution._latest_update() == parent["result"]


def test_orphaned_worker_copy_requires_a_new_warehouse_check(queue):
    queue.jobs[0]["missing_receipt"] = True
    api._submit(scheduled_at=at("20:00"))
    command = queue.commands[0]
    assert "--verify-existing" in command and "--resume-job-id" not in command
    assert "--local-only" in command


def test_child_launch_failure_does_not_lose_parent_or_spend_tail_budget(queue):
    del queue.jobs[:2]
    queue.jobs.insert(0, dict(job_id="child", target_date=DAY, result=None, status="failed",
                              origin="scheduled", resumed_from="receipt-4", created_at=at("19:15").isoformat()))
    plan = api._retry_plan(queue.jobs, DAY)
    assert plan["tail"]["attempts"] == 4 and plan["tail"]["last_error"]
    assert not api._scheduled_due(queue.jobs, DAY, at("19:16"))
    api._submit(scheduled_at=at("19:21"))
    assert queue.commands[0][-2:] == ["--resume-job-id", "receipt-4"]


def test_missing_receipt_after_restart_checks_existing_bars(queue, monkeypatch):
    queue.jobs.clear()
    monkeypatch.setattr(api, "latest_complete_session", lambda *a, **kw: DAY)
    api._automatic_update(at("19:19") + timedelta(days=2), 15, catch_up=True)
    assert "--verify-existing" in queue.commands[0]


def test_waiting_provider_does_not_spend_network_error_budget(queue):
    for job in queue.jobs:
        job["result"]["pipeline"]["tail"]["staged"] = dict(
            retry_kind="waiting_source", sources=dict(reference="waiting", status="completed", hfq="completed"))
    plan = api._retry_plan(queue.jobs, DAY)["tail"]
    assert plan["next_retry_at"] == at("15:16").isoformat()
    assert plan["sources"]["reference"]["errors"] == 0
    assert not api._scheduled_due(queue.jobs, DAY, at("15:15"))
    assert api._scheduled_due(queue.jobs, DAY, at("15:16"))
    assert not api._scheduled_due(queue.jobs, DAY, at("22:16"))


def test_mixed_failures_do_not_spend_another_source_budget(queue):
    for job in queue.jobs:
        job["result"]["pipeline"]["tail"]["staged"] = dict(
            retry_kind="network_error", sources=dict(reference="waiting", status="error", hfq="completed"))
    plan = api._retry_plan(queue.jobs, DAY)
    sources = plan["tail"]["sources"]
    assert sources["status"]["errors"] == 6 and sources["status"]["next_retry_at"] is None
    assert sources["reference"]["waits"] == 6 and sources["reference"]["next_retry_at"]
    api._submit(scheduled_at=at("18:30"))
    command = queue.commands[0]
    assert command[command.index("--defer-source") + 1] == "status" and "--probe" in command
    assert "--resume-job-id" in command


def test_probes_have_full_sweep_and_deadline_and_expiry_is_visible(queue):
    for job in queue.jobs:
        job["result"]["pipeline"]["tail"]["staged"] = dict(
            retry_kind="waiting_source", sources=dict(reference="waiting", status="completed"))
    tail = api._retry_plan(queue.jobs[:3], DAY)["tail"]
    assert not close_recovery.tail_options(tail, at("17:00"))[0]
    queue.jobs[0]["updated_at"] = at("20:54").isoformat()
    plan = api._retry_plan(queue.jobs, DAY, at("20:54"))
    assert plan["tail"]["next_retry_at"] == at("21:00").isoformat()
    assert not close_recovery.tail_options(plan["tail"], at("21:00"))[0]
    assert api._scheduled_due(queue.jobs, DAY, at("21:00"))
    late = at("21:10")
    plan = api._retry_plan(queue.jobs, DAY, late)
    supervision = close_recovery.supervision(DAY, None, queue.jobs[0], plan, late, True)
    assert supervision["alert"] and supervision["local_watch"] and not supervision["next_retry_at"]
    assert not plan["tail"]["sources"]["reference"]["next_retry_at"]
    assert not api._scheduled_due(queue.jobs, DAY, late)


def test_new_pending_evidence_can_wake_once_after_deadline(queue, monkeypatch):
    staged = {"evidence_key": "prior", "date": DAY}
    queue.jobs[0]["result"]["pipeline"]["tail"]["staged"] = staged
    monkeypatch.setattr(close_tail, "evidence_key", lambda day: "new")
    api._submit(scheduled_at=at("22:15"))
    assert "--local-only" in queue.commands[0] and "--probe" not in queue.commands[0]
    staged["evidence_key"] = "new"
    assert not api._scheduled_due(queue.jobs, DAY, at("22:16"))


@pytest.mark.parametrize("status", ["running", "failed"])
def test_worker_crash_after_typed_wait_cannot_spin_or_clear_source_history(queue, status):
    queue.jobs[0]["result"]["pipeline"]["tail"]["staged"] = dict(
        retry_kind="waiting_source", sources={"reference": "waiting"})
    for i in range(3):
        lost = partial(7+i, f"18:{i}0")
        lost["result"].update(interrupted=status == "running", pipeline={"tail": {"status": status}})
        queue.jobs.insert(0, lost)
        assert not api._scheduled_due(queue.jobs, DAY, at(f"18:{i}1"))
        tail = api._retry_plan(queue.jobs, DAY)["tail"]
        assert tail["sources"]["reference"]["waits"] == 1
        assert bool(tail["next_retry_at"]) == (i < 2)
    assert not api._scheduled_due(queue.jobs, DAY, at("19:00"))


def test_startup_retries_are_bounded_and_distinct_from_worker_attempts(queue):
    del queue.jobs[:2]
    for i in range(3):
        queue.jobs.insert(0, dict(job_id=f"start-{i}", target_date=DAY, status="failed", result=None,
                                  resumed_from="receipt-4", origin="scheduled",
                                  created_at=at(f"19:{i}0").isoformat()))
    queue.revision["versioned_status"] = {"sha256": "new"}
    now = at("20:00")
    plan = api._retry_plan(queue.jobs, DAY)
    info = close_recovery.supervision(DAY, None, queue.jobs[0], plan, now, True)
    assert plan["tail"]["attempts"] == 4 and "启动失败" in info["alert"] and not info["local_watch"]
    assert api._submit(scheduled_at=now) is None and not queue.commands


def test_live_but_stalled_worker_keeps_its_lease(queue, monkeypatch):
    job = dict(queue.jobs[0], status="running", phase="tail", result=None)
    queue.jobs.insert(0, job)
    monkeypatch.setattr(api, "_worker_alive", lambda candidate: candidate is job)
    info = close_recovery.supervision(DAY, job, {}, {}, at("16:30"), True)
    assert info["stalled"] and info["alert"] and info["next_retry_at"] is None
    assert api._submit(scheduled_at=at("16:30")) is None
    assert not queue.commands


@pytest.mark.parametrize("invalid", [False, True])
def test_receipt_rebuilt_under_lock_without_fetching_raw_or_benchmark(queue, tmp_path, monkeypatch, invalid):
    import pandas as pd
    raw = tmp_path / "raw.db"
    with sqlite3.connect(raw) as db:
        db.execute("CREATE TABLE stock_daily_normalized (date TEXT)")
        db.execute("INSERT INTO stock_daily_normalized VALUES (?)", (DAY,))
    monkeypatch.setattr(update, "raw_db_path", lambda: raw)
    monkeypatch.setattr(update.data_update, "trading_sessions", lambda: pd.DatetimeIndex([DAY]))
    monkeypatch.setattr(update.data_update, "latest_complete_session", lambda **kw: DAY)
    monkeypatch.setattr(update.data_update, "run_update", lambda *a, **kw: pytest.fail("raw download"))
    monkeypatch.setattr(update, "_coverage", lambda *a: {"passed": True, "target_date": DAY})
    monkeypatch.setattr(update, "_downstream", lambda receipt, *a, **kw: receipt)
    queue.check.update(passed=not invalid, missing=[], validation={"passed": not invalid})
    cache = SimpleNamespace(metadata_dir=tmp_path)
    if invalid:
        with pytest.raises(ValueError, match="无效或重复"):
            update.run_market_update("test-verify", DAY, cache=cache, verify_existing=True)
    else:
        restored = update.run_market_update("test-verify", DAY, cache=cache, verify_existing=True)
        assert restored["verified_existing"] and restored["raw_status"] == "completed"
        assert restored["raw_recheck"]["passed"] and restored["local_tail_inputs"] == PIN
