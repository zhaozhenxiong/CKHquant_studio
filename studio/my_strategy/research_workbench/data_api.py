"""Share one update queue between the Workbench and its post-close scheduler."""

from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timedelta
import json
import logging
import os
import sqlite3
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
from typing import Any

from my_strategy.core.paths import ARTIFACT_RUNS_ROOT, PROJECT_ROOT
from my_strategy.core.run_context import make_run_id
from my_strategy.data_manager.config import load_data_config
from my_strategy.research_workbench import data_update, latent_api, market_update
from my_strategy.research_workbench.data_update import (
    PROGRESS_PREFIX, SHANGHAI, configured_update_after_hour, latest_complete_session,
)
from my_strategy.storage.db_paths import raw_db_path
from my_strategy.model_registry.registry import DEFAULT_REGISTRY_PATH, ModelRegistry, read_only_registry
from .runner import write_json

JOBS = ARTIFACT_RUNS_ROOT.parent / "data_workbench_jobs"
ACTIVE = {"queued", "running"}
TERMINAL = {"completed", "partial", "failed"}
RouteError = latent_api.RouteError
LOG = logging.getLogger(__name__)
SCHEDULED_ORIGIN = "scheduled"
SCHEDULED_MAX_ATTEMPTS = 3
SCHEDULED_RETRY_DELAY = timedelta(minutes=5)


def _timestamp() -> str:
    return latent_api._timestamp()


def _job_file(job_id: str) -> Path:
    if not latent_api.ID.fullmatch(job_id):
        raise RouteError(400, "invalid_id", "更新任务编号无效。")
    return latent_api._safe(JOBS, JOBS / f"{job_id}.json")


def _result_file(job_id: str) -> Path:
    return latent_api._safe(JOBS, _job_file(job_id).with_suffix(".result.json"))


def _save(job: dict) -> None:
    write_json(_job_file(job["job_id"]), job)


def _market_job(root: Path, path: Path, current_raw: Path) -> dict | None:
    try:
        result = latent_api._read(latent_api._safe(root, path))
    except (OSError, ValueError, RouteError):
        return None
    job_id = path.stem
    status = result.get("status")
    if (result.get("schema") != market_update.SCHEMA or result.get("job_id") != job_id
            or not isinstance(status, str) or status not in ACTIVE | TERMINAL or not latent_api.ID.fullmatch(job_id)
            or not isinstance(result.get("started_at"), str)):
        return None
    stock = result.get("stock_update") or {}
    if not isinstance(stock, dict) or (stock.get("summary") is not None and not isinstance(stock["summary"], dict)):
        return None
    raw = result.get("raw_db_path") or (stock.get("summary") or {}).get("raw_db_path")
    if raw and (not isinstance(raw, str) or Path(raw).resolve() != current_raw):
        return None
    return {
        "job_id": job_id, "kind": "data_update", "mode": "db", "origin": result.get("origin", "cli"),
        "status": status, "phase": result.get("phase", status),
        "message": result.get("message") or result.get("error") or stock.get("message", ""),
        "created_at": result["started_at"],
        "updated_at": result.get("updated_at") or result.get("finished_at") or result["started_at"],
        "target_date": result.get("target_date"), "pid": result.get("pid"),
        "process_token": result.get("process_token"), "progress": result.get("progress"), "result": result,
    }


def _jobs() -> list[dict]:
    jobs = {}
    for path in JOBS.glob("*.json"):
        if path.name.endswith(".result.json") or not latent_api.ID.fullmatch(path.stem):
            continue
        try:
            job = latent_api._read(_job_file(path.stem))
        except (OSError, ValueError, RouteError):
            continue
        if job.get("job_id") == path.stem and job.get("kind") == "data_update" and isinstance(job.get("created_at"), str):
            jobs[path.stem] = job
    root = market_update.result_directory()
    current_raw = raw_db_path().resolve()
    for path in root.glob("*.json"):
        if path.name.endswith(".stocks.json"):
            continue
        if (job := _market_job(root, path, current_raw)) is not None:
            jobs[path.stem] = job
    return sorted(jobs.values(), key=lambda item: item["created_at"], reverse=True)


def _result(job: dict) -> dict | None:
    try:
        result = latent_api._read(_result_file(job["job_id"]))
    except (OSError, ValueError):
        return None
    if (result.get("schema") != "khquant_data_update_v1"
            or result.get("job_id") != job["job_id"]
            or result.get("target_date") != job.get("target_date")
            or result.get("status") not in TERMINAL):
        return None
    return result


def _log_tail(job_id: str, limit: int = 65536) -> list[str]:
    path = _job_file(job_id).with_suffix(".log")
    if not path.is_file():
        return []
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - limit))
        return handle.read().decode("utf-8", errors="replace").strip().splitlines()


def _progress(job: dict) -> dict | None:
    for line in reversed(_log_tail(job["job_id"])):
        if not line.startswith(PROGRESS_PREFIX):
            continue
        try:
            value = json.loads(line[len(PROGRESS_PREFIX):])
        except ValueError:
            return None
        if isinstance(value.get("processed"), int) and isinstance(value.get("total"), int):
            return {key: value.get(key) for key in ("processed", "total", "last_code", "last_status")}
    return None


def _worker_alive(job: dict) -> bool:
    token = job.get("process_token")
    pid = job.get("pid")
    return bool(token and isinstance(pid, int) and pid > 0 and latent_api._process_token(pid) == token)


def _derive(job: dict) -> dict:
    result = job.get("result") or {}
    if result.get("pipeline_status") in {"pending", "running"}:
        if _worker_alive(job):
            return {**job, "status": "running", "phase": result.get("phase", "downstream")}
        message = "行情已入库，下游更新进程已中断，可恢复未完成阶段。"
        return {**job, "status": "partial", "phase": "partial", "message": message,
                "result": {**result, "status": "partial", "pipeline_status": "partial", "message": message}}
    if job.get("status") in TERMINAL:
        return job
    if _worker_alive(job):
        return {**job, "status": "running", "phase": job.get("phase", "updating")}
    result = _result(job)
    if result is not None:
        return {**job, "status": result["status"], "phase": result["status"],
                "message": result["message"], "updated_at": result["finished_at"], "result": result}
    message = "更新进程已退出，未生成可用结果。"
    prior = job.get("result")
    result = {**prior, "status": "failed", "phase": "failed", "error": message, "message": message} if prior else None
    return {**job, "status": "failed", "phase": "failed", "message": message, "result": result}


def _public(job: dict) -> dict:
    current = _derive(job)
    result = current.get("result")
    return {key: current.get(key) for key in (
        "job_id", "kind", "status", "phase", "message", "created_at", "updated_at", "target_date", "mode",
    )} | {
        "scope_label": "配置股票池" if job.get("mode") == "custom" else "原始仓全部股票",
        "status_url": f"/api/data/jobs/{job['job_id']}",
        "origin": current.get("origin", "workbench"),
        "progress": ((current.get("progress") or _progress(job)) if current.get("status") in ACTIVE
                     and (result or {}).get("pipeline_status") not in {"pending", "running"} else None),
        "result": result,
    }


def _finish(process: subprocess.Popen, job: dict) -> None:
    code = process.wait()
    root = market_update.result_directory()
    outcome = _market_job(root, root / f"{job['job_id']}.json", raw_db_path().resolve())
    if outcome is not None:
        outcome = _derive(outcome)
    result = (outcome["result"] if outcome is not None and outcome["status"] in TERMINAL
              else _result(job) if code == 0 else None)
    if result is not None:
        status, message = result["status"], result.get("message") or result.get("error", "")
    else:
        status = "failed"
        tail = [line for line in _log_tail(job["job_id"]) if not line.startswith(PROGRESS_PREFIX)]
        message = f"更新子进程退出码 {code}，未生成有效结果。"
        if tail:
            message += f" {tail[-1][:400]}"
    _save({**job, "status": status, "phase": status, "message": message,
           "updated_at": _timestamp(), "result": result, "pid": None, "process_token": None})


def _target() -> str:
    try:
        return latest_complete_session()
    except (OSError, ValueError) as error:
        raise RouteError(503, "update_unavailable", str(error)) from error


def _scheduled_due(jobs: list[dict], target: str, now: datetime) -> bool:
    today = [job for job in jobs if job.get("target_date") == target]
    latest_job = max(today, key=lambda job: job.get("updated_at") or job.get("created_at") or "", default=None)
    if latest_job is not None:
        result = latest_job.get("result") or {}
        if latest_job["status"] == "completed" and (result.get("coverage") or {}).get("passed"):
            source = result.get("local_tail_inputs")
            if not source or source == market_update.input_revision():
                return False
    attempts = [job for job in today if job.get("origin") == SCHEDULED_ORIGIN]
    if not attempts:
        return True
    if len(attempts) >= SCHEDULED_MAX_ATTEMPTS:
        return False
    latest = max(datetime.fromisoformat(job["updated_at"]) for job in attempts)
    return now - latest >= SCHEDULED_RETRY_DELAY


def _submit(*, scheduled_at: datetime | None = None, target_date: str | None = None) -> dict | None:
    target = (target_date or scheduled_at.date().isoformat()) if scheduled_at else _target()
    origin = SCHEDULED_ORIGIN if scheduled_at else "workbench"
    with latent_api._submission():
        jobs = [_derive(job) for job in _jobs()]
        # A completed market receipt can be visible while its worker is still publishing downstream evidence.
        if any(job["status"] in ACTIVE or _worker_alive(job) for job in jobs):
            if scheduled_at:
                return None
            raise RouteError(409, "job_in_progress", "已有数据更新任务正在运行，请等待其结束。")
        if scheduled_at and not _scheduled_due(jobs, target, scheduled_at):
            return None
        # The child also holds this lock during updates, including races after this probe.
        try:
            with market_update.pipeline_lock(), market_update.update_lock():
                pass
        except market_update.UpdateInProgress as error:
            raise RouteError(409, "job_in_progress", str(error)) from error
        except OSError as error:
            raise RouteError(503, "worker_unavailable", "无法获取数据更新写入锁。") from error
        job_id = make_run_id("data-update", target)
        JOBS.mkdir(parents=True, exist_ok=True)
        job = {
            "job_id": job_id, "kind": "data_update", "mode": "db", "origin": origin, "target_date": target,
            "status": "queued", "phase": "starting", "message": "正在启动数据更新。",
            "created_at": _timestamp(), "updated_at": _timestamp(),
        }
        command = [
            sys.executable, "-B", "-m", "my_strategy.research_workbench.market_update",
            "--job-id", job_id, "--end-date", target, "--origin", origin,
        ]
        resume = next((previous for previous in jobs if previous.get("target_date") == target
                       and (previous.get("result") or {}).get("raw_status") == "completed"
                       and (previous.get("result") or {}).get("pipeline_status") in {"partial", "pending", "running"}
                       and (previous.get("result") or {}).get("coverage", {}).get("passed")), None)
        if resume is not None:
            command.extend(["--resume-job-id", resume["job_id"]])
            job.update(resumed_from=resume["job_id"], phase="downstream",
                       message="正在恢复下游核验，复用已完成行情。")
        try:
            with _job_file(job_id).with_suffix(".log").open("xb") as log:
                child = subprocess.Popen(
                    command, cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                )
        except OSError as error:
            _save({**job, "status": "failed", "phase": "failed", "message": str(error)})
            raise RouteError(503, "worker_unavailable", "数据更新子进程未能启动。") from error
        job.update(status="running", phase="updating", pid=child.pid,
                   process_token=latent_api._process_token(child.pid), updated_at=_timestamp())
        _save(job)
        Thread(target=_finish, args=(child, job), daemon=True).start()
        return _public(job)


def _latest_raw_date() -> str | None:
    uri = raw_db_path().resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        return connection.execute("SELECT MAX(date) FROM stock_daily_normalized").fetchone()[0]


def _automatic_update(now: datetime, hour: int, *, catch_up: bool = False) -> dict | None:
    """Use real elapsed time for retry limits, including missed closes across weekends."""
    now = now.astimezone(SHANGHAI)
    if now.hour < hour and not catch_up:
        return None
    target = latest_complete_session(now, update_after_hour=hour)
    try:
        if target == now.date().isoformat():
            return _submit(scheduled_at=now)
        if not catch_up:
            return None
        latest = _latest_raw_date() or ""
        if latest >= target:
            previous = next((job for job in _jobs() if job.get("target_date") == target), None)
            if latest > target or not previous or _derive(previous)["status"] not in {"partial", "failed"}:
                return None
        return _submit(scheduled_at=now, target_date=target)
    except RouteError as error:
        if error.status != 409:
            raise
        return None


def _schedule(stop: Event, hour: int, heartbeat: dict) -> None:
    from .calendar_renewal import refresh_if_due

    checked = None
    while not stop.is_set():
        now = datetime.now(SHANGHAI)
        until_close = (now.replace(hour=hour, minute=0, second=0, microsecond=0) - now).total_seconds()
        heartbeat.update(status="running", heartbeat_at=now.isoformat(timespec="seconds"))
        try:
            _automatic_update(now, hour, catch_up=True)
            heartbeat.update(status="idle")
        except (OSError, ValueError, RuntimeError, RouteError, sqlite3.Error) as error:
            heartbeat.update(status="error")
            LOG.error("自动收盘更新启动失败。%s", error)
        if checked != now.date() and abs(until_close) > 900:
            checked = now.date()
            try:
                heartbeat["calendar"] = refresh_if_due(checked)
            except (OSError, ValueError, RuntimeError) as error:
                heartbeat["calendar"] = f"交易日历续期失败，保留已核验日期。{error}"
                LOG.warning("%s", heartbeat["calendar"])
        stop.wait(min(30, until_close) if until_close > 0 else 30)


@contextmanager
def market_update_scheduler(heartbeat: dict | None = None):
    """Run the configured scheduler for the life of the Workbench listener."""
    settings = load_data_config()
    heartbeat = heartbeat if heartbeat is not None else {}
    if not settings.get("update", {}).get("auto_update_after_close", False):
        heartbeat.update(status="disabled")
        yield
        return
    hour = configured_update_after_hour(settings)
    if not 15 <= hour <= 23:
        raise ValueError("自动更新时刻必须为北京时间 15:00 至 23:00。")
    stop = Event()
    heartbeat.update(update_after_hour=hour)
    worker = Thread(target=_schedule, args=(stop, hour, heartbeat), name="market-update-scheduler", daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()


def runtime_readiness() -> dict:
    """Read receipt and calendar coverage separately from the cheap liveness probe."""
    from . import expert_retraining

    target = _target()
    sessions = data_update.trading_sessions()
    raw = _latest_raw_date()
    jobs = [_derive(job) for job in _jobs()]
    successful = max((job.get("target_date") or "" for job in jobs if job["status"] == "completed"
                      and ((job.get("result") or {}).get("coverage") or {}).get("passed")), default=None)
    latest = next((job for job in jobs if job.get("target_date") == target), {})
    pending = (raw or "") < target or (successful or "") < target or latest.get("status") != "completed"
    training = expert_retraining._read()
    return {
        "target_date": target, "raw_latest_date": raw, "last_successful_date": successful,
        "pending_target": target if pending else None, "latest_status": latest.get("status"),
        "scheduled_attempts": sum(job.get("target_date") == target and job.get("origin") == SCHEDULED_ORIGIN
                                  for job in jobs),
        "max_attempts": SCHEDULED_MAX_ATTEMPTS, "update_after_hour": configured_update_after_hour(),
        "calendar_end": sessions[-1].date().isoformat(), "calendar_remaining_sessions": int((sessions > target).sum()),
        "training_state": training.get("state", "idle"), "training_target": training.get("target_day"),
        "last_training_date": training.get("completed_through"),
    }


@read_only_registry()
def current_readiness(target: str) -> dict:
    """Inspect current inputs without changing historical receipts or scheduling work."""
    from . import evidence_store, full_rag_replay_tail, production_backtest

    result = {"target_date": target, "checked_at": _timestamp()}
    try:
        with closing(sqlite3.connect(raw_db_path().resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as connection:
            latest = connection.execute("SELECT MAX(date) FROM stock_daily_normalized").fetchone()[0]
            stocks = {row[0] for row in connection.execute("SELECT stock FROM securities WHERE raw_rows>0")}
            traded = {row[0] for row in connection.execute(
                "SELECT stock FROM stock_daily_normalized WHERE date=? AND has_trade_price=1", (target,))}
            validation = data_update._validate_target(connection, target)
        nontrading = (stocks - traded).intersection(data_update._confirmed_nontrading(target))
        missing = sorted(stocks - traded - nontrading)
        complete = latest == target and validation["passed"] and not missing
        result["raw"] = {
            "status": "completed" if complete else "pending", "date": target, "latest_date": latest,
            "traded": len(traded), "verified_no_trade": len(nontrading), "missing_count": len(missing),
            "missing_examples": missing[:8], "validation": validation,
            "message": f"{len(traded):,} 只有效日线，{len(nontrading):,} 只已核验无交易，{len(missing)} 只待核验。",
        }
    except (OSError, ValueError, sqlite3.Error) as error:
        result["raw"] = {"status": "unavailable", "date": target, "message": f"当前行情无法核验（{type(error).__name__}）。"}
    evidence = evidence_store.status()
    ready = evidence.get("status") == "ready" and (evidence.get("latest_date") or "") >= target
    result["evidence"] = {
        "status": "completed" if ready else "pending", "date": evidence.get("latest_date"),
        "latest_date": evidence.get("latest_date"), "revision": evidence.get("revision"),
        "message": f"结构证据已覆盖 {evidence['latest_date']}。" if ready else "结构证据尚未覆盖目标日。",
    }
    try:
        if result["raw"]["status"] == "unavailable" or not DEFAULT_REGISTRY_PATH.is_file():
            raise FileNotFoundError("No local market or registry")
        registry = ModelRegistry(DEFAULT_REGISTRY_PATH, snapshot_path=None)
        model = production_backtest.current_model(registry)
        if model.get("kind") != "archived_rag":
            result["replay"] = {"status": "skipped", "date": None, "message": "当前使用专家回测。"}
        else:
            archive = production_backtest._pinned(model["model_id"], registry)
            coverage = (full_rag_replay_tail.coverage(archive) if full_rag_replay_tail.supported(archive)
                        else {"end": model["end"]})
            end = coverage["end"]
            result["replay"] = {
                "status": "completed" if end >= target else "pending", "date": end, "end": end,
                "model_id": model["model_id"], "label": model.get("label"),
                "message": coverage.get("reason") or f"策略评分与回测覆盖至 {end}。",
            }
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error, RouteError) as error:
        result["replay"] = {"status": "unavailable", "date": None,
                            "message": f"回测来源暂无法核验（{type(error).__name__}）。"}
    return result | _automation_readiness(target)


def _automation_readiness(target: str) -> dict:
    """Separate actual market publication, jobs, optimization and independent observations."""
    from . import expert_joint_evolution, expert_retraining, market_quotes

    result = {}
    try:
        market = market_quotes.snapshot()
        day = market.get("date")
        ready = market.get("status") == "available" and (day or "") >= target
        missing = (market.get("coverage", {}).get("adjusted") or {}).get("missing_count")
        message = market.get("reason") or ("市场视图已发布。" if ready else "市场视图待同步。")
        if missing:
            message += f" 另有 {missing:,} 只股票的复权价格待核验。"
        result["market"] = {"status": "completed" if ready else "pending", "date": day, "message": message,
                            "revision": market.get("revision"), "adjusted_missing_count": missing}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error) as error:
        result["market"] = {"status": "unavailable", "message": f"市场视图无法核验（{type(error).__name__}）。"}
    try:
        saved = expert_joint_evolution._state()
    except (OSError, ValueError, TypeError) as error:
        for key in ("retraining", "evolution", "confirmation"):
            result[key] = {"status": "unavailable", "message": f"自动化配置无法读取（{type(error).__name__}）。"}
        return result
    try:
        training = expert_retraining._read()
        state = training.get("state", "idle")
        enabled = saved.get("training_enabled", False)
        if not enabled and not training.get("manual_requested"):
            status, message = "skipped", "自动完整重训已关闭。"
        else:
            status = {"completed": "completed", "blocked": "failed", "failed": "failed",
                      "idle": "pending", "queued": "queued"}.get(state, "running")
            message = training.get("error") or training.get("message") or "等待完整重训调度。"
        result["retraining"] = {"status": status, "state": state, "enabled": enabled, "message": message,
                                "date": training.get("target_day") or training.get("completed_through"),
                                "completed_through": training.get("completed_through")}
    except (OSError, ValueError, TypeError, sqlite3.Error) as error:
        result["retraining"] = {"status": "unavailable", "message": f"完整重训状态无法读取（{type(error).__name__}）。"}
    observation = saved.get("rag_round") or {}
    missed = observation.get("missed_session")
    if missed:
        status, message = "interrupted", f"错过 {missed} 同日快照，保留原记录，等待新一轮确认。"
    elif not saved.get("enabled") or not saved.get("rag_round_enabled"):
        status, message = "skipped", "独立确认未启用。"
    else:
        status = {"collecting": "running", "completed": "completed",
                  "blocked": "failed"}.get(observation.get("status"), "pending")
        message = observation.get("reason") or "等待独立确认。"
    result["confirmation"] = {"status": status, "date": observation.get("through"), "message": message,
                              "missed_session": missed, "observed_sessions": observation.get("observed_sessions"),
                              "confirmation_sessions": observation.get("confirmation_sessions")}
    phase = saved.get("state", "idle")
    status = "pending"
    if not saved.get("enabled"):
        status, message = "skipped", "自动联合优化已关闭。"
    elif phase in {"rag_blocked", "failed", "interrupted"}:
        status, message = "failed", saved.get("message") or "联合优化需要恢复。"
    elif phase in {"preparing", "waiting"} and not expert_joint_evolution._alive(saved):
        status, message = "failed", "联合优化进程已中断。"
    elif phase == "decided":
        status, message = "completed", saved.get("message") or "本轮比较已完成。"
    else:
        message = saved.get("message") or "等待联合优化调度。"
    result["evolution"] = {"status": status, "date": saved.get("rag_day"), "state": phase, "message": message}
    return result



def _status() -> dict:
    from . import training_snapshot

    jobs = [_public(job) for job in _jobs()]
    active = next((job for job in jobs if job["status"] in ACTIVE), None)
    latest = next((job for job in jobs if job["status"] in TERMINAL), None)
    target = _target()
    snapshot = training_snapshot.latest()
    return {
        "scope": "db",
        "scope_label": "原始仓全部股票",
        "target_date": target,
        "current_readiness": current_readiness(target),
        "update_after_hour": configured_update_after_hour(),
        "auto_update_after_close": bool(load_data_config().get("update", {}).get("auto_update_after_close", False)),
        "research_snapshot_date": snapshot["identity"]["end"] if snapshot else latent_api.HISTORICAL_END,
        "research_snapshot_source": "training" if snapshot else "legacy",
        "research_notice": "全量 RAG 回测区间在评分与成交数据通过核验后更新。",
        "benchmark_quality": market_update.benchmark_quality(),
        "job": active or latest,
        "active_job": active,
        "latest_job": latest,
        "pipeline": ((active or latest or {}).get("result") or {}).get("pipeline", {}),
    }


def _empty_body(handler: Any) -> None:
    try:
        size = int(handler.headers.get("Content-Length", "0"))
        if not 0 < size <= 1024 or handler.headers.get_content_type() != "application/json":
            raise ValueError("Invalid request body")
        body = json.loads(handler.rfile.read(size))
        if not isinstance(body, dict) or body:
            raise ValueError("Expected an empty object")
    except (ValueError, TypeError) as error:
        raise RouteError(400, "invalid_request", "数据更新仅接受空 JSON 对象。") from error


def _error(handler: Any, error: RouteError) -> None:
    handler._json(error.status, {"code": error.code, "message": str(error)})


def handle_get(handler: Any, path: str) -> bool:
    if not path.startswith("/api/data/"):
        return False
    try:
        if path == "/api/data/status":
            handler._json(200, _status())
        elif path.startswith("/api/data/jobs/"):
            job_id = path.removeprefix("/api/data/jobs/")
            if not latent_api.ID.fullmatch(job_id):
                raise RouteError(400, "invalid_id", "更新任务编号无效。")
            job = next((item for item in _jobs() if item["job_id"] == job_id), None)
            if job is None:
                raise RouteError(404, "unknown_job", "没有找到该数据更新任务。")
            handler._json(200, _public(job))
        else:
            handler._json(404, {"message": "页面不存在。"})
    except RouteError as error:
        _error(handler, error)
    return True


def handle_post(handler: Any, path: str) -> bool:
    if not path.startswith("/api/data/"):
        return False
    try:
        if path != "/api/data/updates":
            raise RouteError(404, "unknown_route", "页面不存在。")
        _empty_body(handler)
        handler._json(202, _submit())
    except RouteError as error:
        _error(handler, error)
    return True
