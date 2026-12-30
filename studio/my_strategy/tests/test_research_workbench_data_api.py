from contextlib import nullcontext
from datetime import datetime
from email.message import Message
from io import BytesIO
import json
import os
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.research_workbench import data_api
from my_strategy.research_workbench import data_update


class Request:
    def __init__(self, data=None):
        payload = json.dumps({} if data is None else data).encode()
        self.headers = Message()
        self.headers["Content-Type"] = "application/json"
        self.headers["Content-Length"] = str(len(payload))
        self.rfile = BytesIO(payload)

    def _json(self, status, payload):
        self.status = status
        self.payload = json.loads(json.dumps(payload))


def _get(path):
    request = Request()
    assert data_api.handle_get(request, path)
    return request


def _post(path, data=None):
    request = Request(data)
    assert data_api.handle_post(request, path)
    return request


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    root = tmp_path / "jobs"
    monkeypatch.setattr(data_api, "JOBS", root)
    monkeypatch.setattr(data_api, "latest_complete_session", lambda: "2026-11-23")
    monkeypatch.setattr(data_api.latent_api, "_submission", nullcontext)
    monkeypatch.setattr(data_api.latent_api, "_process_token", lambda pid: "live-token" if pid == os.getpid() else None)
    raw = tmp_path / "raw" / "warehouse.db"
    monkeypatch.setattr(data_api, "raw_db_path", lambda: raw)
    monkeypatch.setattr(data_api.market_update, "raw_db_path", lambda: raw)
    monkeypatch.setattr(data_api.market_update, "result_directory", lambda: tmp_path / "data" / "metadata" / "market_updates")
    return root


def _result(job_id, status="completed"):
    return {
        "schema": "khquant_data_update_v1", "job_id": job_id, "target_date": "2026-11-23",
        "status": status, "message": "更新结果", "finished_at": "2026-11-24T10:00:00+08:00",
        "summary": {"total": 2, "success": 1, "failed": 1, "skipped": 0, "target_success": 1},
        "before": {"latest_date": "2026-11-20"}, "after": {"latest_date": "2026-11-23"},
        "validation": {"passed": True}, "failure_examples": [],
    }


def test_get_status_is_read_only_and_returns_target_without_job(jobs, monkeypatch):
    monkeypatch.setattr(data_api, "configured_update_after_hour", lambda: 17)
    response = _get("/api/data/status")
    assert response.status == 200
    assert response.payload["target_date"] == "2026-11-23"
    assert response.payload["update_after_hour"] == 17
    assert response.payload["job"] is None
    assert {"flexible", "allocation"} <= response.payload["research_jobs"].keys()
    assert response.payload["research_snapshot_date"] == "2026-11-20"
    assert response.payload["benchmark_quality"]["status"] == "unavailable"
    assert not jobs.exists()


def test_post_has_fixed_command_active_dedupe_and_post_terminal_retry(jobs, monkeypatch):
    commands = []
    names = iter(("update-one", "update-two"))

    class Process:
        pid = os.getpid()

        def wait(self):
            return 0

    def popen(command, **kwargs):
        commands.append(command)
        kwargs["stdout"].write((data_api.PROGRESS_PREFIX + json.dumps({
            "processed": 10, "total": 100, "last_code": "000001.SZ", "last_status": "success",
        }) + "\n").encode())
        return Process()

    monkeypatch.setattr(data_api, "make_run_id", lambda *args: next(names))
    monkeypatch.setattr(data_api.subprocess, "Popen", popen)
    monkeypatch.setattr(data_api, "Thread", lambda **kwargs: SimpleNamespace(start=lambda: None))
    assert _post("/api/data/updates", {"end_date": "2026-11-24"}).status == 400
    response = _post("/api/data/updates")
    assert response.status == 202
    assert response.payload["status"] == "running"
    assert response.payload["progress"]["processed"] == 10
    assert commands[0][1:4] == ["-B", "-m", "my_strategy.research_workbench.market_update"]
    assert commands[0][commands[0].index("--end-date") + 1] == "2026-11-23"
    assert commands[0][commands[0].index("--origin") + 1] == "workbench"
    assert "--today-realtime" not in commands[0]
    assert _post("/api/data/updates").status == 409
    assert _get("/api/data/status").payload["job"]["status"] == "running"

    job = data_api._jobs()[0]
    data_api._result_file(job["job_id"]).write_text(json.dumps(_result(job["job_id"], "partial")), encoding="utf-8")
    data_api._finish(Process(), job)
    loaded = _get(response.payload["status_url"])
    assert loaded.status == 200
    assert loaded.payload["status"] == "partial"
    assert loaded.payload["result"]["summary"]["failed"] == 1
    assert _post("/api/data/updates").status == 202
    assert len(commands) == 2


def test_crashed_process_recovers_result_without_get_writing_job(jobs, monkeypatch):
    jobs.mkdir()
    job = {
        "job_id": "crashed-update", "kind": "data_update", "mode": "custom", "target_date": "2026-11-23",
        "status": "running", "phase": "updating", "message": "running", "created_at": "old", "updated_at": "old",
        "pid": 999999, "process_token": "old-token",
    }
    path = data_api._job_file(job["job_id"])
    data_api._save(job)
    data_api._result_file(job["job_id"]).write_text(json.dumps(_result(job["job_id"], "partial")), encoding="utf-8")
    before = path.read_bytes()
    response = _get("/api/data/jobs/crashed-update")
    assert response.status == 200
    assert response.payload["status"] == "partial"
    assert response.payload["result"]["after"]["latest_date"] == "2026-11-23"
    assert path.read_bytes() == before


def test_missing_or_failed_process_is_explicit(jobs):
    jobs.mkdir()
    job = {
        "job_id": "lost-update", "kind": "data_update", "mode": "custom", "target_date": "2026-11-23",
        "status": "running", "phase": "updating", "message": "running", "created_at": "old", "updated_at": "old",
        "pid": 999999, "process_token": "old-token",
    }
    data_api._save(job)
    response = _get("/api/data/jobs/lost-update")
    assert response.payload["status"] == "failed"
    assert "未生成可用结果" in response.payload["message"]
    assert _get("/api/data/jobs/not-found").status == 404
    assert _get("/api/data/jobs/../invalid").status == 400


def test_market_cli_history_and_active_job_use_one_status_contract(jobs):
    market = data_api.market_update.result_directory()
    market.mkdir(parents=True)
    good = {
        "schema": data_api.market_update.SCHEMA, "job_id": "cli-finished", "status": "partial",
        "target_date": "2026-11-23", "started_at": "2026-11-24T10:00:00+08:00",
        "finished_at": "2026-11-24T10:01:00+08:00", "stock_update": _result("cli-finished-stocks", "partial"),
        "benchmark_update": {"status": "success"}, "coverage": {"passed": True},
    }
    live = {**good, "job_id": "cli-current", "status": "running", "started_at": "2026-11-24T10:02:00+08:00",
            "pid": os.getpid(), "process_token": "live-token", "phase": "benchmark"}
    other_db = {**good, "job_id": "other-db", "started_at": "2026-11-24T10:03:00+08:00",
                "raw_db_path": str(market / "other.db")}
    for report in (good, live, other_db):
        (market / f"{report['job_id']}.json").write_text(json.dumps(report), encoding="utf-8")
    data_api._save({
        "job_id": "old-page-job", "kind": "data_update", "mode": "db", "status": "completed",
        "created_at": "2026-11-20T10:00:00+08:00", "result": _result("old-page-job"),
    })
    status = _get("/api/data/status").payload
    assert status["job"] == status["active_job"]
    assert (status["active_job"]["job_id"], status["active_job"]["phase"]) == ("cli-current", "benchmark")
    assert status["latest_job"]["job_id"] == "cli-finished"
    assert status["latest_job"]["origin"] == "cli"
    assert status["latest_job"]["result"]["stock_update"]["summary"]["failed"] == 1
    assert status["latest_job"]["result"]["benchmark_update"]["status"] == "success"
    assert _get(status["latest_job"]["status_url"]).payload == status["latest_job"]
    assert _get("/api/data/jobs/old-page-job").payload["result"]["schema"] == "khquant_data_update_v1"
    assert _post("/api/data/updates").status == 409


def test_workbench_submission_is_blocked_by_cli_writer_lock(jobs):
    with data_api.market_update.update_lock():
        response = _post("/api/data/updates")
    assert response.status == 409
    assert response.payload["code"] == "job_in_progress"
    assert not jobs.exists()


def test_benchmark_quality_reads_recent_cache_without_modifying_it(jobs):
    root = data_api.market_update.result_directory().parent.parent
    path = root / "raw" / "external_market" / "csi300.parquet"
    path.parent.mkdir(parents=True)
    dates = pd.bdate_range("2026-11-02", periods=12)
    pd.DataFrame({
        "date": dates,
        "updated_at": [day.strftime("%Y-%m-%d") + ("T14:00:00+08:00" if index in (0, 11) else "T16:00:00+08:00")
                       for index, day in enumerate(dates)],
    }).to_parquet(path, index=False)
    before = path.read_bytes()
    quality = _get("/api/data/status").payload["benchmark_quality"]
    assert quality == {"status": "warning", "preclose_sessions": [str(dates[-1].date())], "error": ""}
    assert path.read_bytes() == before and not jobs.exists()


def test_scheduler_uses_shanghai_close_and_skips_weekend_and_holiday(monkeypatch):
    monkeypatch.setattr(data_update, "trading_sessions", lambda _: pd.DatetimeIndex(["2026-12-11", "2026-12-15"]))
    calls = []
    monkeypatch.setattr(data_api, "_submit", lambda **kwargs: calls.append(kwargs["scheduled_at"]))
    for moment in ("2026-12-11T06:59:59Z", "2026-12-11T07:00:00Z", "2026-12-12T07:05:00Z", "2026-12-14T07:05:00Z"):
        data_api._automatic_update(datetime.fromisoformat(moment), 15)
    assert [moment.isoformat() for moment in calls] == ["2026-12-11T15:00:00+08:00"]


def test_scheduler_shares_update_queue_and_retries_after_partial_receipts(jobs, monkeypatch):
    commands = []
    names = iter(("scheduled-one", "scheduled-two", "scheduled-three"))
    monkeypatch.setattr(data_api, "make_run_id", lambda *args: next(names))
    monkeypatch.setattr(data_api.subprocess, "Popen",
                        lambda command, **kwargs: commands.append(command) or SimpleNamespace(pid=os.getpid()))
    monkeypatch.setattr(data_api, "Thread", lambda **kwargs: SimpleNamespace(start=lambda: None))

    def submit(clock):
        moment = datetime.fromisoformat(f"2026-11-23T{clock}+08:00")
        monkeypatch.setattr(data_api, "_timestamp", lambda: moment.isoformat())
        return data_api._submit(scheduled_at=moment)

    def finish(job, clock, status, *, covered=False):
        data_api._save(job | {"status": status, "updated_at": f"2026-11-23T{clock}+08:00",
                              "result": {"coverage": {"passed": covered}}})

    first = submit("15:00:00")
    assert first["origin"] == "scheduled"
    assert commands[0][commands[0].index("--origin") + 1] == "scheduled"
    assert _post("/api/data/updates").status == 409
    assert submit("15:05:00") is None
    finish(first, "15:20:00", "failed")  # target daily bar or benchmark unavailable
    assert submit("15:24:59") is None
    second = submit("15:25:00")
    finish(second, "15:28:00", "partial", covered=True)
    third = submit("15:33:00")
    finish(third, "15:36:00", "failed")
    assert submit("15:50:00") is None
    assert len(commands) == 3


def test_scheduler_uses_verified_manual_receipt(jobs):
    data_api._save({"job_id": "manual-completed", "kind": "data_update", "target_date": "2026-11-23",
                    "status": "completed", "origin": "workbench", "created_at": "2026-11-23T15:00:00+08:00",
                    "result": {"coverage": {"passed": True}}})
    assert data_api._submit(scheduled_at=datetime.fromisoformat("2026-11-23T15:30:00+08:00")) is None


def test_resume_requires_a_boolean_and_uses_reconciled_partial_receipt(jobs, monkeypatch):
    assert _post("/api/data/updates", {"resume": 1}).status == 400
    assert _post("/api/data/updates", {"resume": True, "job_id": "foreign"}).status == 400
    data_api._save({"job_id": "partial-bars", "kind": "data_update", "status": "partial",
                    "target_date": "2026-11-23", "created_at": "2026-11-23T15:00:00+08:00",
                    "result": {"raw_status": "partial", "pipeline_status": "completed",
                               "coverage": {"passed": True}}})
    commands = []
    monkeypatch.setattr(data_api.market_update, "_recheck_partial", lambda _: {"passed": True})
    monkeypatch.setattr(data_api, "make_run_id", lambda *args: "reconciled")
    monkeypatch.setattr(data_api.subprocess, "Popen",
                        lambda command, **kw: commands.append(command) or SimpleNamespace(pid=os.getpid()))
    monkeypatch.setattr(data_api, "Thread", lambda **kw: SimpleNamespace(start=lambda: None))
    assert _post("/api/data/updates", {"resume": True}).status == 202
    assert commands[0][-2:] == ["--resume-job-id", "partial-bars"]


def test_scheduler_waits_for_market_worker_after_terminal_partial_receipt(jobs, monkeypatch):
    root = data_api.market_update.result_directory()
    root.mkdir(parents=True)
    partial = {"schema": data_api.market_update.SCHEMA, "job_id": "pending-evidence", "origin": "scheduled",
               "target_date": "2026-11-23", "status": "partial", "coverage": {"passed": True},
               "started_at": "2026-11-23T15:00:00+08:00", "finished_at": "2026-11-23T15:20:00+08:00",
               "pid": os.getpid(), "process_token": "live-token"}
    (root / "pending-evidence.json").write_text(json.dumps(partial), encoding="utf-8")
    monkeypatch.setattr(data_api.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("overlapping update"))
    assert data_api._submit(scheduled_at=datetime.fromisoformat("2026-11-23T15:30:00+08:00")) is None


def test_manual_and_scheduled_submissions_wait_for_the_same_live_pipeline_worker(jobs, monkeypatch):
    root = data_api.market_update.result_directory()
    root.mkdir(parents=True)
    receipt = {"schema": data_api.market_update.SCHEMA, "job_id": "pipeline-live", "origin": "scheduled",
               "target_date": "2026-11-23", "status": "completed", "coverage": {"passed": True},
               "raw_status": "completed", "pipeline_status": "running", "phase": "evidence",
               "started_at": "2026-11-23T15:00:00+08:00", "finished_at": "2026-11-23T15:20:00+08:00",
               "pid": os.getpid(), "process_token": "live-token"}
    path = root / "pipeline-live.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    before = path.read_bytes()
    monkeypatch.setattr(data_api.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("overlapping worker"))
    assert _post("/api/data/updates").status == 409
    assert data_api._submit(scheduled_at=datetime.fromisoformat("2026-11-23T15:30:00+08:00")) is None
    current = _get("/api/data/status").payload
    assert current["active_job"]["phase"] == "evidence"
    assert current["active_job"]["status"] == "running"
    assert path.read_bytes() == before


def test_interrupted_pipeline_is_read_only_partial_and_retry_uses_resume_command(jobs, monkeypatch):
    root = data_api.market_update.result_directory()
    root.mkdir(parents=True)
    receipt = {"schema": data_api.market_update.SCHEMA, "job_id": "pipeline-lost", "origin": "workbench",
               "target_date": "2026-11-23", "status": "completed", "coverage": {"passed": True},
               "raw_status": "completed", "pipeline_status": "running", "phase": "evidence",
               "pipeline": {"evidence": {"status": "running", "date": "2026-11-23"}},
               "started_at": "2026-11-23T15:00:00+08:00", "finished_at": "2026-11-23T15:20:00+08:00",
               "pid": 999999, "process_token": "lost"}
    path = root / "pipeline-lost.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    before = path.read_bytes()
    status = _get("/api/data/status").payload
    assert status["active_job"] is None and status["latest_job"]["status"] == "partial"
    assert "中断" in status["latest_job"]["message"]
    assert path.read_bytes() == before

    commands = []
    monkeypatch.setattr(data_api, "make_run_id", lambda *args: "pipeline-resume")
    monkeypatch.setattr(data_api.subprocess, "Popen",
                        lambda command, **kwargs: commands.append(command) or SimpleNamespace(pid=os.getpid()))
    monkeypatch.setattr(data_api, "Thread", lambda **kwargs: SimpleNamespace(start=lambda: None))
    assert _post("/api/data/updates").status == 202
    assert commands[0][-2:] == ["--resume-job-id", "pipeline-lost"]
    assert path.read_bytes() == before


def test_browser_and_scheduler_probe_the_same_pipeline_lock(jobs, monkeypatch):
    monkeypatch.setattr(data_api.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("locked worker started"))
    with data_api.market_update.pipeline_lock():
        assert _post("/api/data/updates").status == 409
        with pytest.raises(data_api.RouteError) as failure:
            data_api._submit(scheduled_at=datetime.fromisoformat("2026-11-23T15:30:00+08:00"))
        assert failure.value.status == 409


@pytest.mark.parametrize("new_status,expected", [("partial", True), ("completed", False)])
def test_scheduler_uses_latest_same_day_outcome_instead_of_any_old_success(jobs, new_status, expected):
    now = datetime.fromisoformat("2026-11-23T16:00:00+08:00")
    statuses = ["completed", "partial"] if new_status == "partial" else ["partial", "completed"]
    receipts = [
        {"job_id": f"job-{index}", "target_date": "2026-11-23", "status": state,
         "origin": "workbench", "created_at": f"2026-11-23T15:{index}0:00+08:00",
         "updated_at": f"2026-11-23T15:{index}5:00+08:00", "result": {"coverage": {"passed": True}}}
        for index, state in enumerate(statuses)
    ]
    assert data_api._scheduled_due(list(reversed(receipts)), "2026-11-23", now) is expected


def test_scheduler_rechecks_derived_data_when_completed_receipt_input_revision_changed(jobs, monkeypatch):
    receipt = {"target_date": "2026-11-23", "status": "completed", "origin": "workbench",
               "created_at": "2026-11-23T15:10:00+08:00",
               "result": {"coverage": {"passed": True}, "local_tail_inputs": {"raw": "original"}}}
    moment = datetime.fromisoformat("2026-11-23T16:00:00+08:00")
    monkeypatch.setattr(data_api.market_update, "input_revision", lambda: {"raw": "original"})
    assert not data_api._scheduled_due([receipt], "2026-11-23", moment)
    monkeypatch.setattr(data_api.market_update, "input_revision", lambda: {"raw": "repaired"})
    assert data_api._scheduled_due([receipt], "2026-11-23", moment)


@pytest.mark.parametrize("change", [None, "calendar", "raw_db", "benchmark"])
def test_manual_repeat_reuses_only_trusted_market_receipts(jobs, monkeypatch, change):
    revision = {"raw_db": 1, "benchmark": 1, "calendar": 1}
    data_api._save({"job_id": "verified", "kind": "data_update", "status": "completed",
                    "target_date": "2026-11-23", "created_at": "2026-11-23T15:00:00+08:00",
                    "result": {"raw_status": "completed", "pipeline_status": "completed",
                               "coverage": {"passed": True}, "local_tail_inputs": revision}})
    if change:
        revision[change] = 2
    commands = []
    monkeypatch.setattr(data_api.market_update, "input_revision", lambda: revision)
    monkeypatch.setattr(data_api, "make_run_id", lambda *a: "manual")
    monkeypatch.setattr(data_api.subprocess, "Popen",
                        lambda cmd, **kw: commands.append(cmd) or SimpleNamespace(pid=os.getpid()))
    monkeypatch.setattr(data_api, "Thread", lambda **kw: SimpleNamespace(start=lambda: None))
    assert _post("/api/data/updates").status == 202
    assert (commands[0][-2:] == ["--resume-job-id", "verified"]) == (change in {None, "calendar"})


def test_manual_recovery_queues_daily_without_a_market_worker(jobs, monkeypatch):
    from my_strategy.research_workbench import daily_report
    data_api._save({"job_id": "verified", "kind": "data_update", "status": "completed",
                    "target_date": "2026-11-23", "created_at": "2026-11-23T15:00:00+08:00",
                    "result": {"raw_status": "completed", "pipeline_status": "completed",
                               "coverage": {"passed": True}}})
    monkeypatch.setattr(daily_report, "request_retry", lambda target: target == "2026-11-23")
    monkeypatch.setattr(data_api.subprocess, "Popen", lambda *a, **kw: pytest.fail("market worker launched"))
    response = _post("/api/data/updates", {"resume": True})
    assert response.status == 202 and response.payload["daily_retry_requested"]


def test_scheduler_recovers_legacy_deferred_index_after_late_tail(jobs, monkeypatch):
    day = "2026-11-23"
    for i, stamp in enumerate(("15:00", "15:10", "15:20", "17:31")):
        ready = i == 3
        stages = {"tail": {"status": "completed" if ready else "failed"},
                  "evidence": {"status": "failed", "deferred": ready,
                               "message": "暂不自动重试" if ready else "复权未覆盖目标日"}}
        data_api._save(dict(job_id=f"legacy-{i}", target_date=day, kind="data_update", status="partial",
                            origin="scheduled", created_at=f"{day}T{stamp}:00+08:00",
                            result=dict(raw_status="completed", pipeline_status="partial",
                                        coverage={"passed": True}, pipeline=stages)))
    receipts = data_api._jobs()
    early = data_api._retry_plan(receipts[1:], day)
    assert early["evidence"]["attempts"] == 0 and early["evidence"]["next_retry_at"] is None
    assert early["tail"]["next_retry_at"] == day + "T15:50:00+08:00"
    plan = data_api._retry_plan(receipts, day)
    assert plan["evidence"]["attempts"] == 0
    assert plan["evidence"]["next_retry_at"] == day + "T17:31:00+08:00"
    assert "已核验" in plan["evidence"]["last_error"]
    commands = []
    monkeypatch.setattr(data_api, "make_run_id", lambda *a: "recover-index")
    monkeypatch.setattr(data_api.subprocess, "Popen",
                        lambda cmd, **kw: commands.append(cmd) or SimpleNamespace(pid=os.getpid()))
    monkeypatch.setattr(data_api, "Thread", lambda **kw: SimpleNamespace(start=lambda: None))
    monkeypatch.setattr(data_api, "latest_complete_session", lambda *a, **kw: day)
    now = datetime.fromisoformat(day + "T17:32:00+08:00")
    data_api._automatic_update(now, 15, catch_up=True)
    assert commands[0][-2:] == ["--resume-job-id", "legacy-3"] and "--defer" not in commands[0]
    assert data_api._automatic_update(now, 15, catch_up=True) is None and len(commands) == 1


def test_scheduled_recovery_does_not_spend_an_exhausted_sibling_budget(jobs, monkeypatch):
    day = "2026-11-23"
    for i in range(3):
        stages = {"tail": {"status": "completed"},
                  "evidence": {"status": "failed", "message": "证据不可用"}}
        if i == 2:
            stages["market"] = {"status": "failed", "message": "市场视图待补"}
        data_api._save(dict(job_id=f"failed-{i}", target_date=day, kind="data_update", status="partial",
                            origin="scheduled", created_at=day + f"T15:{i}0:00+08:00",
                            result=dict(raw_status="completed", pipeline_status="partial",
                                        coverage={"passed": True}, pipeline=stages)))
    commands = []
    monkeypatch.setattr(data_api, "make_run_id", lambda *a: "retry")
    monkeypatch.setattr(data_api.subprocess, "Popen",
                        lambda cmd, **kw: commands.append(cmd) or SimpleNamespace(pid=os.getpid()))
    monkeypatch.setattr(data_api, "Thread", lambda **kw: SimpleNamespace(start=lambda: None))
    monkeypatch.setattr(data_api, "load_data_config", lambda: {"update": {"auto_update_after_close": True}})
    status = _get("/api/data/status").payload["current_readiness"]
    assert status["market"]["status"] == "retrying"
    assert status["evidence"]["status"] == "blocked" and status["evidence"]["attempts"] == 3
    data_api._submit(scheduled_at=datetime.fromisoformat(day + "T16:30:00+08:00"))
    assert commands[0][-4:] == ["--defer", "evidence", "--resume-job-id", "failed-2"]


def test_current_readiness_uses_actual_inputs_and_keeps_old_receipts_as_history(jobs, monkeypatch):
    import sqlite3

    from my_strategy.model_registry.registry import ModelRegistry
    from my_strategy.research_workbench import evidence_store, expert_joint_evolution
    from my_strategy.research_workbench import full_rag_replay_tail, production_backtest

    target = "2026-11-23"
    raw = data_api.raw_db_path()
    raw.parent.mkdir()
    with sqlite3.connect(raw) as connection:
        connection.execute("CREATE TABLE securities (stock TEXT, raw_rows INTEGER)")
        connection.executemany("INSERT INTO securities VALUES (?,1)", [("000001.SZ",), ("000002.SZ",), ("000003.SZ",)])
        connection.execute("""CREATE TABLE stock_daily_normalized (
            stock TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, has_trade_price INTEGER)""")
        connection.executemany("INSERT INTO stock_daily_normalized VALUES (?,?,10,11,9,10.5,1000,1)",
                               [("000001.SZ", target), ("000002.SZ", target)])
    monkeypatch.setattr(data_update, "_confirmed_nontrading", lambda day: {"000003.SZ": "dated exchange evidence"})
    monkeypatch.setattr(evidence_store, "status", lambda: {"status": "ready", "latest_date": target, "revision": "index"})
    registry = raw.parent / "registry.sqlite"
    ModelRegistry(registry, snapshot_path=None)
    registry_before = registry.read_bytes()
    monkeypatch.setattr(data_api, "DEFAULT_REGISTRY_PATH", registry)
    monkeypatch.setattr(ModelRegistry, "_ensure_schema", lambda self: pytest.fail("GET attempted to initialize registry"))
    monkeypatch.setattr(ModelRegistry, "_migrate_legacy_json", lambda self: pytest.fail("GET attempted to migrate registry"))

    def current_model(reader, *, selection):
        assert selection == "production"
        assert reader.entries() == []
        return {"kind": "archived_rag", "model_id": "test"}
    monkeypatch.setattr(production_backtest, "current_model", current_model)
    monkeypatch.setattr(production_backtest, "_pinned", lambda model_id, reader: SimpleNamespace())
    monkeypatch.setattr(full_rag_replay_tail, "supported", lambda archive: True)
    monkeypatch.setattr(full_rag_replay_tail, "coverage", lambda archive: {"end": target})
    monkeypatch.setattr(expert_joint_evolution, "_state", lambda: {
        "enabled": True, "state": "rag_blocked", "rag_day": target, "message": "错过真实同日快照。"})
    data_api._save({"job_id": "old", "kind": "data_update", "status": "partial", "created_at": "2026-11-23T15:00:00+08:00",
                    "result": {"message": "旧任务仍有21只缺失。"}})
    old_before = data_api._job_file("old").read_bytes()
    status = data_api._status()
    current = status["current_readiness"]
    assert current["raw"]["status"] == "completed"
    assert current["raw"]["traded"] == 2 and current["raw"]["verified_no_trade"] == 1
    assert current["raw"]["missing_count"] == 0
    assert current["evidence"]["status"] == current["replay"]["status"] == "completed"
    assert current["evolution"]["status"] == "failed"
    assert status["latest_job"]["result"]["message"] == "旧任务仍有21只缺失。"
    assert data_api._job_file("old").read_bytes() == old_before
    assert registry.read_bytes() == registry_before


def test_status_distinguishes_selected_winner_from_handover_and_dispatch(jobs, monkeypatch):
    from my_strategy.research_workbench import (
        daily_report, direct_release, expert_joint_evolution, expert_retraining, market_quotes,
        score_health, training_snapshot,
    )

    day = "2026-11-23"
    saved = dict(enabled=True, training_enabled=True, state="waiting_publication", rag_day=day,
                 rag_round=dict(round_id="round", status="completed"),
                 candidate_replay=dict(round_id="round", package_id="winner", target=day,
                                       direct=True, status="completed", model_id="new-model"))
    release = dict(enabled=True, state="blocked", reason="需核验回放输入", round_id="round",
                   package_id="winner", active_package_id="active", attempt_day=day, attempts=6,
                   max_attempts=6, blocked_type="exhausted", retry_at=None)
    monkeypatch.setattr(expert_joint_evolution, "_state", lambda: saved)
    monkeypatch.setattr(direct_release, "enabled", lambda: True)
    monkeypatch.setattr(direct_release, "context", lambda: release)
    monkeypatch.setattr(expert_retraining, "_read", lambda: {
        "state": "completed", "completed_through": day, "interval_sessions": 5})
    monkeypatch.setattr(data_update, "trading_sessions", lambda: pd.bdate_range(day, periods=6))
    monkeypatch.setattr(market_quotes, "snapshot", lambda: {})
    monkeypatch.setattr(data_api, "current_readiness", data_api._automation_readiness)
    monkeypatch.setattr(data_api, "_stock_score_readiness", lambda *_: {"status": "waiting"})
    monkeypatch.setattr(training_snapshot, "latest", lambda: None)
    monkeypatch.setattr(daily_report, "stage", lambda *_: {})
    monkeypatch.setattr(score_health, "portfolio_stage", lambda *_: None)
    monkeypatch.setattr(data_api.market_update, "benchmark_quality", lambda: {})
    monkeypatch.setattr(data_api, "_retry_plan", lambda *_: {
        "evolution": dict(attempts=1, max_attempts=3, next_retry_at=None, last_error=None)})
    monkeypatch.setattr(data_api.close_recovery, "supervision", lambda *_: {})

    current = data_api._status()["current_readiness"]
    assert current["retraining"]["status"] == "completed" and current["retraining"]["next_run"] == "2026-11-30"
    assert data_api._automation_readiness("2026-11-24")["retraining"]["status"] == "scheduled"
    assert current["evolution"]["status"] == "completed"
    assert current["evolution"]["model_id"] == "new-model"
    assert "attempts" not in current["evolution"]
    stage = current["publication"]
    assert stage["status"] == "blocked" and stage["message"] == release["reason"]
    assert stage["date"] == day and stage["attempts"] == stage["max_attempts"] == 6
    assert stage["active_package_id"] == "active" and stage["package_id"] == "winner"
    assert saved["state"] == "waiting_publication"

    release.update(attempts=2, blocked_type="transient", retry_at="2026-11-23T10:15:00+00:00")
    stage = data_api._automation_readiness(day)["publication"]
    assert stage["status"] == "retrying" and stage["next_retry_at"] == "2026-11-23T18:15:00+08:00"
    release.update(retry_at="not-a-date")
    stage = data_api._automation_readiness(day)["publication"]
    assert stage["status"] == "blocked" and stage["next_retry_at"] is None
    release.update(state="paused", reason="已暂停")
    stage = data_api._automation_readiness(day)["publication"]
    assert stage["status"] == "skipped" and stage["next_retry_at"] is None
    release.update(state="active", active_package_id="winner", reason="已接管", retry_at=None,
                   attempt_day=None, close_day=day, activated_at="2026-12-26T11:17:43+08:00")
    active = data_api._automation_readiness(day)["publication"]
    assert active["status"] == "completed" and active["date"] == day and active["activated_at"] == release["activated_at"]
    saved.update(state="failed", message="新一轮优化失败")
    current = data_api._automation_readiness(day)
    assert current["evolution"]["status"] == "failed"
    saved.update(state="rag_blocked", rag_round=dict(round_id="other", status="blocked"))
    release.update(state="blocked")
    current = data_api._automation_readiness(day)
    assert current["evolution"]["status"] == "failed" and "model_id" not in current["publication"]
