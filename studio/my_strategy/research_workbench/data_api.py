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
from my_strategy.research_workbench import close_recovery, data_update, latent_api, market_update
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
TAIL_RETRY_MINUTES = close_recovery.ERROR_DELAYS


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
        "resumed_from": result.get("resumed_from"),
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
    for job in jobs.values():
        # Only the warehouse receipt can be used by _resume_raw. A Workbench
        # copy alone is evidence of a missing checkpoint, not a resume source.
        result = job.get("result") or {}
        if result.get("schema") == market_update.SCHEMA and job["status"] in TERMINAL:
            job["missing_receipt"] = True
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
                "result": {**result, "status": "partial", "pipeline_status": "partial", "message": message,
                           "interrupted": True}}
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
    result = {**prior, "status": "failed", "phase": "failed", "error": message, "message": message,
              "interrupted": True} if prior else None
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
        **({"resumed_from": current["resumed_from"]} if current.get("resumed_from") else {}),
        **({"previous_job": current["previous_job"]} if current.get("previous_job") else {}),
        **({"missing_receipt": True} if current.get("missing_receipt") else {}),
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


def _retry_plan(jobs: list[dict], target: str, now: datetime | None = None) -> dict[str, dict]:
    """Reconstruct per-stage automatic attempts from immutable receipts, including v1 receipts."""
    if now is not None and now.tzinfo is None:
        now = now.replace(tzinfo=SHANGHAI)
    stages = ("raw", *market_update.DOWNSTREAM)
    counts = dict.fromkeys(stages, 0)
    stamps = {}
    failed = {}
    today = sorted((job for job in jobs if job.get("target_date") == target),
                   key=lambda job: job.get("updated_at") or job.get("created_at") or "")
    version = None
    for job in today:
        if close_recovery.launch_failure(job):
            continue
        result = job.get("result") or {}
        if result.get("strategy_versions"):
            identity = (result["strategy_versions"], result.get("local_tail_inputs"))
            if version and version != identity:
                for name in ("replay", "ledger", "market", "evolution"):
                    counts[name] = 0
                    stamps.pop(name, None)
            version = identity
        pipeline = result.get("pipeline") or {}
        interrupted = result.get("interrupted")
        stamp = job.get("updated_at") or job.get("created_at")
        prior = failed
        failed = {}
        attempted = set()
        if not (result.get("resumed_from") or job.get("resumed_from") or result.get("verified_existing")):
            attempted.add("raw")
        for name in market_update.DOWNSTREAM:
            # Older workers tried indexing against yesterday's factors while the
            # tail was still missing. Only charge attempts with usable inputs.
            if name == "evidence" and pipeline.get("tail", {}).get("status") == "failed":
                continue
            item = pipeline.get(name, {})
            status = item.get("status")
            if status not in {"failed", "running", "completed", "skipped"}:
                continue
            # Older receipts copied stages with their original start times.
            copied = (item.get("job_id") and item["job_id"] != job.get("job_id")) or (
                item.get("started_at") and job.get("created_at") and item["started_at"] < job["created_at"])
            if not copied and not item.get("deferred") and not (name == "tail" and result.get("local_only")):
                attempted.add(name)
            repair = (item.get("result") or {}).get("repair")
            if repair:
                failed[name] = "；".join(f"{k}：{v}" for k, v in repair.items())
            elif name == "evidence" and status == "failed" and item.get("deferred") and not counts[name]:
                failed[name] = "等待使用已核验的复权数据恢复结构证据索引。"
            elif status == "failed" or (status == "running" and interrupted):
                failed[name] = ("阶段执行中断，等待恢复。" if status == "running"
                                else item.get("message") or "阶段未完成。")
        if interrupted and "tail" in prior and "tail" not in attempted and "tail" not in failed:
            # Old workers could die during raw validation before a new tail verdict.
            failed["tail"] = prior["tail"]
            attempted.add("tail")
        if interrupted and failed and not failed.keys() & attempted:
            # A resume can stop after copying a failed receipt, before a new verdict.
            attempted.add(next(iter(failed)))
        if not failed and interrupted and result.get("raw_status") == "completed":
            # Process loss just before the first stage or between durable checkpoints.
            name = next((key for key in market_update.DOWNSTREAM if key not in pipeline), "fusion")
            attempted.add(name)
            failed[name] = "下游进程已中断，等待继续核验。"
        if result.get("raw_status") == "partial" and job.get("status") in {"partial", "failed"}:
            # A delayed reference file must not conceal actual raw download
            # failures. Only name affected stocks still unresolved by the tail.
            staged = (pipeline.get("tail") or {}).get("staged") or {}
            day = next((d for d in staged.get("days", []) if d.get("date") == target), {})
            errors = (result.get("stock_update") or {}).get("download_errors") or {}
            missing = [code for code in day.get("missing_status", []) if code in errors]
            if missing:
                examples = "、".join(f"{code} {errors[code]}" for code in missing[:5])
                failed["raw"] = f"原仓 {len(missing)} 只补采未完成，{examples}。"
        if not failed and job.get("status") in {"partial", "failed"}:
            failed["raw"] = result.get("error") or job.get("message") or "行情与基准仍需核验。"
        if job.get("origin") == SCHEDULED_ORIGIN:
            for name in attempted:
                counts[name] += 1
                stamps[name] = stamp

    plan = {}
    for name, count in counts.items():
        limit = len(TAIL_RETRY_MINUTES) + 1 if name == "tail" else SCHEDULED_MAX_ATTEMPTS
        due = None
        if name in failed and count < limit:
            if count and stamps.get(name):
                delay = timedelta(minutes=TAIL_RETRY_MINUTES[count - 1]) if name == "tail" else SCHEDULED_RETRY_DELAY
                due = (datetime.fromisoformat(stamps[name]) + delay).isoformat()
            elif today:
                due = today[-1].get("updated_at") or today[-1].get("created_at")
        plan[name] = dict(attempts=min(count, limit), max_attempts=limit,
                          **({"executions": count} if count > limit else {}),
                          next_retry_at=due, last_error=failed.get(name))
    close_recovery.source_plan(today, target, plan["tail"], now)
    if plan["raw"]["next_retry_at"] and plan["tail"]["next_retry_at"]:
        # Retry both in the same pass. A raw-only pass would discard the
        # pending tail verdict and spend another download attempt too soon.
        plan["raw"]["next_retry_at"] = plan["tail"]["next_retry_at"]
    elif now and now > close_recovery.cutoff(target) + timedelta(minutes=5) and plan["tail"].get("sources"):
        plan["raw"]["next_retry_at"] = None
    close_recovery.launch_backoff(today, plan)
    return plan


def _tail_retry(jobs: list[dict], target: str) -> dict:
    return _retry_plan(jobs, target)["tail"]


def _local_tail_changed(receipt: dict, current: dict, target: str) -> bool:
    """Only changed evidence can wake an exhausted download. Aliases and clocks never do."""
    source = receipt.get("local_tail_inputs") or {}
    if not all(source.get(k) and source[k] == current.get(k) for k in ("raw_db", "benchmark")):
        return False
    for name in ("hfq", "execution_reference", "versioned_status", "status_roster", "status_updates", "status_star"):
        old, new = source.get(name), current.get(name)
        if (isinstance(new, dict) and new.get("sha256")
                and new["sha256"] != (old.get("sha256") if isinstance(old, dict) else old)):
            return True
    staged = ((receipt.get("pipeline") or {}).get("tail") or {}).get("staged") or {}
    if "evidence_key" in staged and staged.get("date") == target:
        from . import close_tail
        key = close_tail.evidence_key(target)
        return bool(key and key != staged["evidence_key"])
    return False


def _scheduled_due(jobs: list[dict], target: str, now: datetime) -> bool:
    if now.tzinfo is None:
        now = now.replace(tzinfo=SHANGHAI)
    today = [job for job in jobs if job.get("target_date") == target]
    if not today:
        return True
    latest = close_recovery.parent(today, target)
    result = latest.get("result") or {}
    plan = _retry_plan(today, target, now)
    last = max(today, key=close_recovery.stamp)
    if close_recovery.launch_failure(last):
        if (any(row.get("launch_failures", 0) >= close_recovery.MAX_LAUNCH_ERRORS for row in plan.values())
                or now < close_recovery._clock(close_recovery.stamp(last)) + SCHEDULED_RETRY_DELAY):
            return False
    if latest.get("missing_receipt"):
        return True
    if latest["status"] in {"completed","partial"} and (result.get("coverage") or {}).get("passed"):
        source = result.get("local_tail_inputs") or {}
        current = market_update.input_revision() if source else {}
        if (source and plan["raw"]["attempts"] >= plan["raw"]["max_attempts"]
                and any(source.get(k) and source[k] != current.get(k) for k in ("raw_db", "benchmark"))):
            return False
        if plan["tail"]["last_error"]:
            tail = plan["tail"]
            if tail.get("worker_errors", 0) >= close_recovery.MAX_LAUNCH_ERRORS:
                return False
            if tail.get("worker_errors") and tail["next_retry_at"] and now < datetime.fromisoformat(tail["next_retry_at"]):
                return False
            if _local_tail_changed(result, current, target):
                return True
        elif (result.get("raw_status") == "partial" and _local_tail_changed(result, current, target)
              and market_update._recheck_partial(target)["passed"]):
            return True
        # Changing the selected model cannot repair an upstream data failure.
        if (not plan["tail"]["last_error"] and not plan["evidence"]["last_error"]
                and result.get("raw_status") != "partial"
                and (market_update.strategy_changed(result) or source != current)):
            return True
        if latest["status"] == "completed" and not any(plan[k]["last_error"] for k in close_recovery.AUXILIARY):
            return False
    return any(stage["next_retry_at"] and now >= close_recovery._clock(stage["next_retry_at"])
               for stage in plan.values())


def _native_job(job):
    return "-v3-market-" in job["job_id"] or (job.get("result") or {}).get("v3_only") is True


def _v3_status():
    """Project stored V3 receipts only, without running any data-quality jobs."""
    from . import v3_runtime as rt

    enabled = rt.settings()["market"]
    target = rt.read_report()["next_day"]
    jobs = [_derive(row) for row in _jobs() if _native_job(row)]
    active = next((row for row in jobs if row["status"] in ACTIVE), None)
    latest = next((row for row in jobs if row["target_date"] == target), None)
    proof = rt._verified(target)
    status = ("paused" if not enabled else "verified" if proof else
              "running" if active else latest["status"] if latest else "waiting")
    message = ("V3 行情更新已暂停。" if not enabled else "已核验，等待日结。" if proof else
               (active or latest or {}).get("message", "等待目标交易日收盘。"))
    return {"status": status, "market_enabled": enabled, "target_date": target, "message": message,
            "latest_job": _public(latest) if latest else None, "active_job": _public(active) if active else None,
            "verified": bool(proof), "v3_only": True}


def _v3_submit(scheduled_at, *, local_only):
    """Bound retries per target without consulting any legacy model or close jobs."""
    from . import v3_runtime as rt

    if not rt.settings()["market"]:
        if scheduled_at:
            return None
        raise RouteError(409, "market_paused", "V3 行情更新已暂停，禁止补采和核验。")
    target = rt.read_report()["next_day"]
    if target > _target() or rt._verified(target):
        if scheduled_at:
            return None
        raise RouteError(409, "market_not_due", "该交易日未收盘或已核验。")
    with latent_api._submission():
        jobs = [_derive(row) for row in _jobs()]
        if any(job["status"] in ACTIVE or _worker_alive(job) for job in jobs):
            if scheduled_at:
                return None
            raise RouteError(409, "job_in_progress", "已有行情任务正在运行。")
        if scheduled_at:
            recent = [j for j in jobs if _native_job(j) and j["target_date"] == target]
            automatic = [j for j in recent if j["origin"] == SCHEDULED_ORIGIN]
            if len(automatic) >= SCHEDULED_MAX_ATTEMPTS:
                return None
            if recent and scheduled_at < close_recovery._clock(close_recovery.stamp(recent[0])) + SCHEDULED_RETRY_DELAY:
                return None
        try:
            with market_update.pipeline_lock(), market_update.update_lock():
                pass
        except market_update.UpdateInProgress as error:
            if scheduled_at:
                return None
            raise RouteError(409, "job_in_progress", str(error)) from error
        except OSError as error:
            raise RouteError(503, "worker_unavailable", "无法获取行情更新写入锁。") from error
        if (not rt.enabled() or not rt.settings()["market"] or rt._verified(target)
                or rt.read_report()["next_day"] != target):
            raise RouteError(409, "market_changed", "行情开关或日结发生变化。")
        job_id = make_run_id("v3-market", target)
        origin = SCHEDULED_ORIGIN if scheduled_at else "workbench"
        job = {"job_id": job_id, "kind": "data_update", "mode": "db", "origin": origin,
               "target_date": target, "status": "queued", "phase": "starting",
               "message": "正在启动 V3 行情核验。", "created_at": _timestamp(), "updated_at": _timestamp()}
        command = [sys.executable, "-B", "-m", "my_strategy.research_workbench.market_update",
                   "--job-id", job_id, "--end-date", target, "--origin", origin]
        if local_only:
            command.extend(["--verify-existing", "--local-only"])
        JOBS.mkdir(parents=True, exist_ok=True)
        return _spawn(job, command)


def _submit(*, scheduled_at: datetime | None = None, target_date: str | None = None,
            resume_only: bool = False, verify_existing: bool = False) -> dict | None:
    from . import v3_runtime as rt
    if rt.enabled():
        return _v3_submit(scheduled_at, local_only=resume_only or verify_existing)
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
        previous = close_recovery.parent(jobs, target)
        receipt = (previous or {}).get("result") or {}
        revision = receipt.get("local_tail_inputs") or {}
        plan = _retry_plan(jobs, target, scheduled_at) if scheduled_at else {}
        raw_exhausted = bool(plan and plan["raw"]["attempts"] >= plan["raw"]["max_attempts"])
        reuse = ((receipt.get("coverage") or {}).get("passed") and receipt.get("raw_status") in {"completed", "partial"}
                 and (revision or resume_only or receipt.get("pipeline_status") in {"partial", "pending", "running"}))
        current = market_update.input_revision() if reuse and revision else {}
        rebuild = bool(previous.get("missing_receipt"))
        late_evidence = bool(plan and (plan["tail"]["last_error"] or receipt.get("raw_status") == "partial")
                             and _local_tail_changed(receipt, current, target))
        local_only = bool(late_evidence and plan["tail"]["last_error"])
        if reuse and revision:
            reuse = all(not revision.get(key) or revision[key] == current.get(key) for key in ("raw_db", "benchmark"))
        skips = {}
        if reuse and receipt["raw_status"] == "partial":
            check = market_update._recheck_partial(target)
            local_only = local_only or (late_evidence and check["passed"])
            skips = market_update.staged_skips(receipt, current, check)
            staged = ((receipt.get("pipeline") or {}).get("tail") or {}).get("staged")
            # Historical receipts without a staged breakdown keep their old
            # explicit "resume downstream" semantics.
            all_staged = bool(skips) and not set(check["missing"]).difference(skips)
            reuse = check["passed"] or ((all_staged or (resume_only and not staged) or raw_exhausted or local_only)
                                        and market_update._can_retry_tail(receipt, current, check))
        if rebuild:
            reuse = False
            local_only = bool(scheduled_at)
        if (raw_exhausted or local_only) and not (reuse or rebuild):
            # A downstream deadline never grants another automatic download.
            return None
        if resume_only and reuse and previous["status"] == "completed" and not market_update.strategy_changed(receipt):
            from . import daily_report
            try:
                if daily_report.request_retry(target):
                    return {**_public(previous), "daily_retry_requested": True, "message": "已排队恢复日报未完成阶段。"}
            except RuntimeError as error:
                raise RouteError(409, "job_in_progress", "日报任务正在运行，请等待其结束。") from error
            except (ValueError, OSError, sqlite3.Error) as error:
                raise RouteError(503, "daily_unavailable", "暂时无法确认日报恢复请求。") from error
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
        if rebuild or (verify_existing and not previous and _latest_raw_date() == target):
            command.append("--verify-existing")
        if scheduled_at:
            if local_only:
                command.append("--local-only")
            else:
                probe, defer_sources = close_recovery.tail_options(plan["tail"], scheduled_at)
                if probe and (not previous or plan["tail"].get("sources")):
                    command.append("--probe")
                for key in defer_sources:
                    command.extend(["--defer-source", key])
            changed = bool(receipt.get("strategy_versions") and market_update.strategy_changed(receipt))
            for name, stage in plan.items():
                if local_only and name == "tail":
                    continue
                if changed and name in ("replay","ledger","market","evolution"):
                    continue
                due = stage["next_retry_at"]
                if (name != "raw" and stage["last_error"]
                        and (not due or scheduled_at < datetime.fromisoformat(due))):
                    command.extend(["--defer", name])
        if reuse:
            command.extend(["--resume-job-id", previous["job_id"]])
            job.update(resumed_from=previous["job_id"], phase="downstream",
                       message="正在恢复下游核验，复用已入库行情。")
        elif previous:
            job["previous_job"] = previous["job_id"]
            if skips:
                command.extend(["--retry-raw-job-id", previous["job_id"]])
        return _spawn(job, command)


def _spawn(job, command):
    job_id = job["job_id"]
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
    from . import v3_runtime as rt
    now = now.astimezone(SHANGHAI)
    if now.hour < hour and not catch_up:
        return None
    if rt.enabled():
        if not rt.settings()["market"]:
            return None
        if rt.read_report()["next_day"] > latest_complete_session(now, update_after_hour=hour):
            return None
        return _v3_submit(now, local_only=False)
    target = latest_complete_session(now, update_after_hour=hour)
    try:
        if target == now.date().isoformat():
            return _submit(scheduled_at=now, verify_existing=catch_up)
        if not catch_up:
            return None
        latest = _latest_raw_date() or ""
        if latest >= target:
            previous = next((job for job in _jobs() if job.get("target_date") == target), None)
            if latest > target or (previous and _derive(previous)["status"] in ACTIVE):
                return None
            if not previous:
                return _submit(scheduled_at=now, target_date=target, verify_existing=True)
        return _submit(scheduled_at=now, target_date=target)
    except RouteError as error:
        if error.status != 409:
            raise
        return None


def _schedule(stop: Event, hour: int, heartbeat: dict) -> None:
    from . import v3_runtime as rt
    from .calendar_renewal import refresh_if_due

    checked = last_alert = None
    while not stop.is_set():
        now = datetime.now(SHANGHAI)
        until_close = (now.replace(hour=hour, minute=0, second=0, microsecond=0) - now).total_seconds()
        heartbeat.update(status="running", heartbeat_at=now.isoformat(timespec="seconds"))
        if rt.enabled():
            try:
                if rt.settings()["market"]:
                    if checked != now.date() and abs(until_close)>900 and not rt._verified(rt.read_report()["next_day"]):
                        checked = now.date()
                        try:
                            heartbeat["calendar"] = refresh_if_due(checked)
                        except (OSError, ValueError, RuntimeError) as error:
                            heartbeat["calendar"] = f"交易日历续期失败，保留已核验日期。{error}"
                            LOG.warning("%s", heartbeat["calendar"])
                    _automatic_update(now, hour, catch_up=True)
                    heartbeat.update(status="idle", version="v3")
                else:
                    heartbeat.update(status="paused", version="v3")
            except (OSError, ValueError, KeyError, RuntimeError, RouteError, sqlite3.Error) as error:
                heartbeat.update(status="error", message=str(error))
                LOG.error("V3 行情调度受阻。%s", error)
            stop.wait(30)
            continue
        try:
            _automatic_update(now, hour, catch_up=True)
            heartbeat.update(status="idle")
            target = latest_complete_session(now, update_after_hour=hour)
            jobs = [_derive(job) for job in _jobs() if job.get("target_date") == target]
            active = next((job for job in jobs if job["status"] in ACTIVE), None)
            health = close_recovery.supervision(target, active, jobs[0] if jobs else {},
                                                _retry_plan(jobs, target, now), now, True)
            heartbeat["supervision"] = health
            if health["alert"] and last_alert != (target, health["alert"]):
                LOG.warning("%s %s", target, health["alert"])
            last_alert = (target, health["alert"])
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
    from . import v3_runtime as rt

    settings = load_data_config()
    heartbeat = heartbeat if heartbeat is not None else {}
    if not rt.enabled() and not settings.get("update", {}).get("auto_update_after_close", False):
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
    from . import v3_runtime as rt
    if rt.enabled():
        return _v3_status()
    from . import daily_report, expert_retraining

    target = _target()
    sessions = data_update.trading_sessions()
    raw = _latest_raw_date()
    jobs = [_derive(job) for job in _jobs()]
    successful = max((job.get("target_date") or "" for job in jobs if job["status"] == "completed"
                      and ((job.get("result") or {}).get("coverage") or {}).get("passed")), default=None)
    latest = next((job for job in jobs if job.get("target_date") == target), {})
    pending = (raw or "") < target or (successful or "") < target or latest.get("status") != "completed"
    training = expert_retraining._read()
    retries = _retry_plan(jobs, target, datetime.now(SHANGHAI))
    active = next((job for job in jobs if job["status"] in ACTIVE), None)
    remaining = int((sessions > target).sum())
    return {
        "target_date": target, "raw_latest_date": raw, "last_successful_date": successful,
        "close_window": close_recovery.observation(sessions[sessions <= target][-5:].strftime("%Y-%m-%d").tolist(),
                                                   jobs, daily_report._catalog()),
        "pending_target": target if pending else None, "latest_status": latest.get("status"),
        "scheduled_attempts": sum(job.get("target_date") == target and job.get("origin") == SCHEDULED_ORIGIN
                                  for job in jobs),
        "max_attempts": retries["tail"]["max_attempts"], "stage_retries": retries,
        "supervision": close_recovery.supervision(target, active, latest, retries, datetime.now(SHANGHAI),
                                                   bool(load_data_config().get("update", {}).get("auto_update_after_close"))),
        "update_after_hour": configured_update_after_hour(),
        "calendar_end": sessions[-1].date().isoformat(), "calendar_remaining_sessions": remaining,
        "calendar_warning": "日历未覆盖下一交易日，已暂停生成调仓预案。" if not remaining else "",
        "training_state": training.get("state", "idle"), "training_target": training.get("target_day"),
        "last_training_date": training.get("completed_through"),
    }


@read_only_registry()
def current_readiness(target: str) -> dict:
    """Inspect current inputs without changing historical receipts or scheduling work."""
    from . import v3_runtime as rt
    if rt.enabled():
        return _v3_status()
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
        model = production_backtest.current_model(registry, selection="production")
        if model.get("kind") == "expert" and model.get("package_id"):
            from . import production_preflight, stock_score_sources
            try:
                carrier = production_backtest.current_model(registry, selection="research_best")
                archive = production_backtest._pinned(carrier["model_id"], registry)
                stock_score_sources._incumbent(model, archive.report["incumbent"])
            except market_update._STAGE_ERRORS:
                archive = production_preflight.native_archive(model)
            model = {**archive.metadata, "label":model["label"], "native_model_id":model["model_id"]}
        if model.get("kind") != "archived_rag":
            result["replay"] = {"status": "skipped", "date": None, "message": "当前使用专家回测。"}
        else:
            archive = production_backtest._pinned(model["model_id"], registry)
            coverage = (full_rag_replay_tail.coverage(archive) if full_rag_replay_tail.supported(archive)
                        else {"end": model["end"]})
            end = coverage["end"]
            result["replay"] = {
                "status": "completed" if end >= target else "pending", "date": end, "end": end,
                "model_id": model.get("native_model_id",model["model_id"]), "label": model.get("label"),
                "message": coverage.get("reason") or f"生产评分与回测覆盖至 {end}。",
            }
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error, RouteError) as error:
        result["replay"] = {"status": "unavailable", "date": None,
                            "message": f"回测来源暂无法核验（{type(error).__name__}）。"}
    result.update(_automation_readiness(target))
    from . import close_tail

    try:
        first = close_tail.window(target, result["replay"].get("end"))
        result["tail"] = close_tail.describe(close_tail.coverage(first, target))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error) as error:
        result["tail"] = {"status": "unavailable", "date": target,
                          "message": f"复权和成交参考暂无法核验（{type(error).__name__}）。"}
    return result


def _stock_score_readiness(target: str, saved: dict) -> dict:
    """Report verified V2 coverage separately from the strategy replay and worker receipts."""
    from . import stock_score_refresh as refresh, stock_score_v2 as frozen, stock_score_v2_tail as daily

    enabled = all(saved.get(key) for key in ("enabled", "training_enabled", "rag_round_enabled"))
    if not refresh.v2_center.CURRENT.is_file():
        return {"status": "waiting" if enabled else "skipped", "message": "尚无已发布的 V2 研究版本。"}
    data, receipt = frozen._published()
    base, model = data["run_id"], data["model_id"]
    boundary = frozen._frozen_end(data)
    if latent_api._read(frozen.CURRENT).get("base_run_id") == base:
        manifest = frozen.load(data)[2]
        suffix = daily.load(data, manifest)
        end = suffix[2]["end"] if suffix else manifest["end"]
    else:
        frozen._check_sources(data, receipt)
        end = data["end"]
    dates = daily.tape._sessions(boundary, target)
    phase = {"date": end, "model_id": model, "base_run_id": base, "frozen_end": boundary,
             "pending_dates": [day for day in dates if day > end], "total_days": len(dates)}
    source = refresh.replay_source(saved, data, target)
    independent = source in {"candidate", "published"}
    if end >= target:
        label = "V2 独立回放及个股评分" if independent else "个股评分"
        return {**phase, "status": "completed", "message": f"{label}已覆盖至 {end}。"}

    job = latent_api._read(refresh.QUEUE)
    if job.get("request") == {"base": base, "target": target}:
        phase.update(attempts=job.get("attempt"), max_attempts=refresh.MAX_ATTEMPTS)
        if job.get("state") == "running":
            if not refresh.evolution._alive(job):
                return {**phase, "status": "interrupted", "message": "评分进程已中断，等待恢复检查。"}
            message = "正在生成冻结历史评分。" if end < boundary else (
                "正在续接 V2 独立回放并计算增量评分。" if independent else "正在计算盘后增量评分。")
            return {**phase, "status": "running", "message": message}
        if job.get("state") == "failed":
            retry = enabled and job.get("retry_at")
            if retry:
                phase["next_retry_at"] = datetime.fromtimestamp(retry, SHANGHAI).isoformat(timespec="seconds")
            return {**phase, "status": "retrying" if retry else "failed", "message": job.get("message") or "评分失败。"}
        if job.get("state") == "completed":
            return {**phase, "status": "blocked", "message": "任务已结束，但当前版本的评分未覆盖目标日。"}
    if not enabled:
        return {**phase, "status": "skipped", "message": "个股评分自动更新已暂停。"}
    if independent:
        return {**phase, "status": "waiting", "message": "等待按当前 V2 轮次自动续接独立回放并补算评分。"}
    channel = ((saved.get("rag_replay") or {}).get("channels") or {}).get("research_best") or {}
    if channel.get("status") == "completed" and channel.get("end") == target and channel.get("model_id") != model:
        return {**phase, "status": "blocked", "message": "回放模型与当前 V2 研究版本不一致。"}
    return {**phase, "status": "waiting", "message": "等待同版本回放核验和盘后评分调度。"}


def _publication_readiness(saved: dict, result: dict) -> None:
    """Keep the SQLite handover separate from both optimization and dispatch retries."""
    release = saved.get("direct_release")
    if not release or not release.get("round_id"):
        return
    state = release.get("state")
    retry = None
    if state == "blocked" and release.get("retry_at"):
        try:
            retry = datetime.fromisoformat(release["retry_at"]).astimezone(SHANGHAI).isoformat()
        except (TypeError, ValueError, OverflowError):
            LOG.warning("接管重试时间无效，轮次 %s", release["round_id"], exc_info=True)
    status = {"active": "completed", "blocked": "retrying" if retry else "blocked",
              "pending": "waiting", "paused": "skipped"}.get(state, "unavailable")
    row = {key: release.get(key) for key in (
        "state", "round_id", "package_id", "active_package_id", "attempts", "max_attempts", "blocked_type")}
    row.update(status=status, date=release.get("close_day" if state == "active" else "attempt_day"),
               message=release.get("reason"), next_retry_at=retry, activated_at=release.get("activated_at"))
    result["publication"] = row
    candidate = saved.get("candidate_replay") or {}
    selection = saved.get("rag_round") or {}
    if (not release.get("package_id") or selection.get("round_id") != release["round_id"]
            or candidate.get("round_id") != release["round_id"]
            or selection.get("status") != "completed" or not candidate.get("direct")
            or candidate.get("status") != "completed" or not candidate.get("model_id")
            or (candidate.get("package_id") != release["package_id"]
                and not (state == "active" and (selection.get("release") or {}).get("state") == "unchanged"))):
        return
    row["model_id"] = candidate["model_id"]
    if saved.get("enabled") and saved.get("state") in {"waiting_publication", "rag_blocked", "decided"}:
        result["evolution"] = dict(status="completed", state="selected", date=candidate.get("target"),
                                   round_id=release["round_id"], model_id=candidate["model_id"],
                                   message="已选出本轮研究第一名，执行版本以接管结果为准。")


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
        if market.get("status") == "stale":
            missing = None
        if missing:
            message += f" 原始仓有 {missing:,} 只缺复权价格，未计入价格统计（含策略池外股票）。"
        result["market"] = {"status": "completed" if ready else "stale" if market.get("status") == "stale" else "pending",
                            "date": day, "message": message,
                            "revision": market.get("revision"), "adjusted_missing_count": missing}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error) as error:
        result["market"] = {"status": "unavailable", "message": f"市场视图无法核验（{type(error).__name__}）。"}
    try:
        saved = expert_joint_evolution.publication_progress(expert_joint_evolution._state())
    except (OSError, ValueError, TypeError, sqlite3.Error) as error:
        for key in ("retraining", "evolution", "confirmation", "stock_score"):
            result[key] = {"status": "unavailable", "message": f"自动化配置无法读取（{type(error).__name__}）。"}
        return result
    try:
        result["stock_score"] = _stock_score_readiness(target, saved)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RuntimeError, RouteError) as error:
        result["stock_score"] = {"status": "unavailable", "message": f"V2 个股评分暂无法核验（{type(error).__name__}）。"}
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
        next_run = None
        if enabled and training.get("completed_through"):
            sessions = data_update.trading_sessions()
            future = sessions[sessions > training["completed_through"]]
            interval = training.get("interval_sessions", expert_retraining.DEFAULT_INTERVAL_SESSIONS)
            if len(future) >= interval:
                next_run = str(future[interval - 1].date())
                if state == "completed" and training["completed_through"] < target < next_run:
                    status, message = "scheduled", f"每 {interval} 个交易日重训，当前沿用已核验模型。"
        result["retraining"] = {"status": status, "state": state, "enabled": enabled, "message": message,
                                "next_run": next_run,
                                "date": training.get("target_day") or training.get("completed_through"),
                                "completed_through": training.get("completed_through")}
    except (OSError, ValueError, TypeError, sqlite3.Error) as error:
        result["retraining"] = {"status": "unavailable", "message": f"完整重训状态无法读取（{type(error).__name__}）。"}
    observation = saved.get("rag_round") or {}
    missed = observation.get("missed_session")
    release = (observation.get("release") or {}).get("state")
    if release == "duplicate":
        status, message = "skipped", "候选与已评估方案等价，未重复采样。"
    elif observation.get("status") == "invalidated":
        status, message = "interrupted", "生产对照已改变，本轮失效，等待新一轮确认。"
    elif release in {"preflight_pending", "promotion_disabled"}:
        status = "completed"
        message = "独立确认结束，" + ("等待交接核验。" if release == "preflight_pending" else "自动晋升已暂停。")
    elif missed:
        status, message = "interrupted", f"错过 {missed} 同日快照，保留原记录，等待新一轮确认。"
    elif not saved.get("enabled") or not saved.get("rag_round_enabled"):
        status, message = "skipped", "独立确认未启用。"
    else:
        status = {"collecting": "running", "completed": "completed", "waiting": "waiting",
                  "blocked": "failed"}.get(observation.get("status"), "pending")
        message = observation.get("reason") or "等待独立确认。"
    result["confirmation"] = {"status": status, "date": observation.get("through"), "message": message,
                              "missed_session": missed, "observed_sessions": observation.get("observed_sessions"),
                              "confirmation_sessions": observation.get("confirmation_sessions"),
                              "calendar_warning": observation.get("calendar_warning")}
    if saved.get("direct_release"):
        result["confirmation"] = {"status": "scheduled", "observation_only": True,
                                  "message": "按连续模拟账户跟踪上线后 5、10、20 个交易日的表现，不影响下一轮接管。"}
    phase = saved.get("state", "idle")
    status = "pending"
    if not saved.get("enabled"):
        status, message = "skipped", "自动联合优化已关闭。"
    elif phase == "waiting_training":
        status, message = "waiting", saved.get("message") or "等待同批次专家与 RAG 就绪。"
    elif phase in {"waiting_publication","invalidated","retrying"}:
        status = {"waiting_publication":"waiting","invalidated":"interrupted","retrying":"retrying"}[phase]
        message = saved.get("message") or "等待生产交接或重新封存。"
    elif phase in {"rag_blocked", "failed", "interrupted"}:
        status, message = "failed", saved.get("message") or "联合优化需要恢复。"
    elif phase in {"preparing", "waiting"} and not expert_joint_evolution._alive(saved):
        status, message = "failed", "联合优化进程已中断。"
    elif phase in {"preparing", "waiting"}:
        status, message = "running", saved.get("message") or "联合优化正在运行。"
    elif saved.get("rag_replay_pending") == target:
        status, message = "blocked", (saved.get("rag_replay") or {}).get("message") or "等待回测输入核验。"
    elif phase in {"confirming", "waiting_confirmation"}:
        status, message = "completed", "候选已封存，独立确认按交易日推进。"
    elif phase == "decided":
        status, message = "completed", saved.get("message") or "本轮比较已完成。"
    else:
        message = saved.get("message") or "等待联合优化调度。"
    result["evolution"] = {"status": status, "date": saved.get("rag_day"), "state": phase, "message": message}
    _publication_readiness(saved, result)
    return result



def _interruption(key: str, day: str, message: str, observation: dict | None = None) -> str:
    """Keep the independent study's recovery separate from main account readiness."""
    from . import rag_shadow
    prefix = f"{day} 尝试中断。{message}"
    recovery = ""
    if observation:
        if observation["status"] == "blocked":
            return prefix + " 独立观察暂停，请核对冻结证据。"
        if observation["first_session"] <= day:
            return prefix + " 不补记缺口，不计未核验交易日。"
        recovery = f" 原证据已保留。独立观察自 {observation['first_session']} 收盘开始，不补记缺口。"
        if key == "fusion":
            recovery += observation.get("calendar_warning") or ""
    if key == "fusion":
        return prefix + (recovery or " 原前瞻锁保留，重新预登记、验证并锁定新版本后独立观察，不跨版本续算。")
    if "交易日缺口" in message:
        try:
            evidence = rag_shadow.gap_evidence(day)
        except (OSError, ValueError, KeyError, RuntimeError):
            return prefix + " 原账本或交易日历无法核验，先检查封存证据，不补记。"
        if evidence.get("first_missing"):
            return (prefix + f" 最后核验 {evidence['last_verified']}，首个缺口 {evidence['first_missing']}。"
                    + (recovery or evidence["recovery"]))
        if evidence.get("recovery"):
            return prefix + evidence["recovery"]
    return prefix + (recovery or " 保留旧证据，先核对当日数据与封存版本，不补记。")


def _close_dependencies(current: dict, stages: dict) -> None:
    """Group unstarted stages under their actual blocker, including legacy receipts."""
    for key, stage in stages.items():
        row = current.get(key)
        if not row or row.get("status") not in {"stale", "blocked", "pending", "waiting"} or row.get("last_error"):
            continue
        parent = stage.get("waiting_for")
        if stage.get("status") == "blocked" and not parent:
            if stages.get("tail", {}).get("status") == "failed":
                parent = "tail"
            elif key == "ledger":
                parent = "replay"
        if parent and current.get(parent, {}).get("status") in {"blocked", "retrying", "pending", "running", "partial"}:
            row["waiting_for"] = parent


def _status() -> dict:
    from . import v3_runtime as rt
    if rt.enabled():
        return _v3_status()
    from . import close_health, daily_report, market_delivery, research_queue, score_health, training_snapshot

    jobs = [_public(job) for job in _jobs()]
    active = next((job for job in jobs if job["status"] in ACTIVE), None)
    latest = next((job for job in jobs if job["status"] in TERMINAL), None)
    target = _target()
    snapshot = training_snapshot.latest()
    current = current_readiness(target)
    current["daily"] = daily_report.stage(target)
    personal = score_health.portfolio_stage(target, current["daily"].get("run_id"))
    if personal:
        current["personal"] = personal
    else:
        current.pop("personal", None)
    delivery = market_delivery.stage(current["daily"])
    if delivery:
        current["delivery"] = delivery
    else:
        current.pop("delivery", None)
    automatic = bool(load_data_config().get("update", {}).get("auto_update_after_close", False))
    target_job = close_recovery.parent(jobs, target)
    stages = (target_job.get("result") or {}).get("pipeline") or {}
    interrupted = {k for k in ("shadow", "fusion") if (stages.get(k) or {}).get("status") == "skipped"
                   and "弃权" in stages[k].get("message", "")}
    if interrupted:
        from . import rag_observation
        observation = rag_observation.status()
    outdated = bool(not active and stages and market_update.strategy_changed(target_job.get("result") or {}))
    plan = _retry_plan(jobs, target, datetime.now(SHANGHAI))
    supervision = close_recovery.supervision(target, active, target_job, plan, datetime.now(SHANGHAI), automatic)
    for key, retry in plan.items():
        stage = stages.get(key) or {}
        if not automatic or active:
            retry["next_retry_at"] = None
        row = current.setdefault(key, dict(stage) if stage else dict(status="pending", date=target))
        if key == "evolution" and row.get("state") == "selected" and row.get("date") == target:
            # This receipt only says that the data job notified the optimizer.
            continue
        row.update(retry)
        if outdated and key in ("replay","ledger","market"):
            row.update(status="pending", message="生产或研究版本已变化，等待复核本日来源。",next_retry_at=None)
        elif key in interrupted:
            row.update(status="interrupted", message=_interruption(key, target, stage["message"], observation))
        elif active and target_job == active and (stage.get("status") == "running" or (key == "raw" and not stages)):
            row.update(status="running", message=stage.get("message") or active.get("message"))
        elif (stage.get("result") or {}).get("repair"):
            row.update(status="partial",message="生产通道已核验，其他通道待恢复。"+(retry["last_error"] or ""))
        elif retry["last_error"] and not active:
            row["status"] = "retrying" if retry["next_retry_at"] else "blocked"
            if key == "tail":
                # The public counts describe published evidence. Never splice a
                # different attempt's text into those counts, even for v1 jobs.
                staged = stage.get("staged")
                revision = (target_job.get("result") or {}).get("local_tail_inputs")
                if (isinstance(staged, dict) and staged.get("date") == target
                        and stage.get("status") == "failed" and revision):
                    try:
                        if revision == market_update.input_revision():
                            row["staged"] = staged
                            raw = current.get("raw", {})
                            if raw.get("missing_count") and raw.get("latest_date") == target:
                                check = market_update._recheck_partial(target)
                                skips = market_update.staged_skips(target_job["result"], revision, check)
                                missing = sorted(set(check["missing"]).difference(skips))
                                raw.update(staged_no_trade=len(skips), download_pending=len(missing),
                                           missing_examples=missing[:8])
                    except market_update._STAGE_ERRORS:
                        LOG.warning("无法核对 %s 暂存版本，仅显示已发布数据", target, exc_info=True)
            else:
                row["message"] = retry["last_error"]
        elif stage.get("status") == "blocked" and row.get("status") == "pending":
            row.update(status="blocked", message=stage.get("message"))
    _close_dependencies(current, stages)
    try:
        sessions = data_update.trading_sessions()
        days = sessions[sessions <= target][-20:].strftime("%Y-%m-%d").tolist()
        health = close_health.summary(days, jobs, daily_report._catalog(), current) if days and days[-1] == target else {}
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, RouteError):
        LOG.warning("收盘观察窗口暂不可核验", exc_info=True)
        health = {}
    return {
        "close_health": health,
        "supervision": supervision,
        "research_jobs": research_queue.overview(),
        "scope": "db",
        "scope_label": "原始仓全部股票",
        "target_date": target,
        "current_readiness": current,
        "history": [{key: item.get(key) for key in ("job_id", "target_date", "origin", "status", "message", "updated_at")}
                    for item in jobs if item["status"] in TERMINAL][:10],
        "update_after_hour": configured_update_after_hour(),
        "auto_update_after_close": automatic,
        "research_snapshot_date": snapshot["identity"]["end"] if snapshot else latent_api.HISTORICAL_END,
        "research_snapshot_source": "training" if snapshot else "legacy",
        "research_notice": "全量 RAG 回测区间在评分与成交数据通过核验后更新。",
        "benchmark_quality": market_update.benchmark_quality(),
        "job": active or latest,
        "active_job": active,
        "latest_job": latest,
        "pipeline": ((active or latest or {}).get("result") or {}).get("pipeline", {}),
    }


def _update_request(handler: Any) -> tuple[bool, str | None]:
    try:
        size = int(handler.headers.get("Content-Length", "0"))
        if not 0 < size <= 1024 or handler.headers.get_content_type() != "application/json":
            raise ValueError("Invalid request body")
        body = json.loads(handler.rfile.read(size))
        if (not isinstance(body, dict) or body.keys() - {"resume", "delivery"}
                or type(body.get("resume", False)) is not bool):
            raise ValueError("Invalid recovery flag")
        if "delivery" in body and (not body.get("resume") or not isinstance(body["delivery"], str)
                                   or not latent_api.ID.fullmatch(body["delivery"])):
            raise ValueError("Invalid daily edition")
        return body.get("resume", False), body.get("delivery")
    except (ValueError, TypeError) as error:
        raise RouteError(400, "invalid_request", "请检查恢复标记或日报运行编号。") from error


def _retry_delivery(run: str) -> dict:
    from . import market_delivery

    try:
        queued = market_delivery.request_retry(_target(), run)
    except RuntimeError as error:
        raise RouteError(409, "job_in_progress", "日报任务正在运行，请等待其结束。") from error
    except (ValueError, OSError, sqlite3.Error) as error:
        raise RouteError(503, "daily_unavailable", "暂时无法登记市场核对请求。") from error
    if not queued:
        raise RouteError(409, "edition_changed", "日报版本已变化或暂无可重试项，请刷新。")
    return dict(delivery_retry_requested=True, run_id=run, message="已排队重新核对市场与日报。")


def _error(handler: Any, error: RouteError) -> None:
    handler._json(error.status, {"code": error.code, "message": str(error)})


def handle_get(handler: Any, path: str) -> bool:
    if not path.startswith("/api/data/"):
        return False
    from . import v3_runtime as rt
    try:
        if path == "/api/data/status":
            handler._json(200, _status())
        elif rt.enabled() and not path.startswith("/api/data/jobs/"):
            raise RouteError(404, "unknown_route", "V3 不提供旧版诊断。")
        elif path == "/api/data/diagnostics":
            from . import close_health
            try:
                view = close_health.diagnostics()
            except (KeyError, OSError, TypeError, ValueError, RuntimeError, RouteError):
                LOG.warning("收盘研究摘要未通过核验", exc_info=True)
                view = {"status": "unverified"}
            handler._json(200, view)
        elif path.startswith("/api/data/jobs/"):
            job_id = path.removeprefix("/api/data/jobs/")
            if not latent_api.ID.fullmatch(job_id):
                raise RouteError(400, "invalid_id", "更新任务编号无效。")
            job = next((item for item in _jobs() if item["job_id"] == job_id), None)
            if job is None or (rt.enabled() and not _native_job(job)):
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
    from . import v3_runtime as rt
    try:
        if path != "/api/data/updates":
            raise RouteError(404, "unknown_route", "页面不存在。")
        if rt.enabled():
            release = handler.server.release
            if release.get("read_only"):
                raise RouteError(403, "preview_read_only", "预览模式不能补采或核验。")
            if handler.headers.get("X-KHQuant-Release") != release["release_id"]:
                raise RouteError(409, "release_changed", "工作台已换版，请刷新。")
        resume, delivery = _update_request(handler)
        if delivery and rt.enabled():
            raise RouteError(409, "legacy_disabled", "V3 不允许恢复旧日报。")
        handler._json(202, _retry_delivery(delivery) if delivery else _submit(resume_only=resume))
    except RouteError as error:
        _error(handler, error)
    return True
