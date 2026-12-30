"""Bounded close recovery derived from the append-only, per-session worker receipts."""
from __future__ import annotations

from datetime import datetime, timedelta

from .data_update import SHANGHAI

SOURCES = ("reference", "status", "hfq")
ERROR_DELAYS = (5, 15, 30, 60, 90)
FINAL_HOUR = 21
ALERT_HOUR = 20
MAX_WAITS = 24
MAX_LAUNCH_ERRORS = 3
CORE = ("raw", "tail", "evidence", "replay", "ledger", "market")
AUXILIARY = ("retraining", "evolution", "shadow", "fusion")


def stamp(job: dict) -> str:
    return job.get("updated_at") or job.get("created_at") or ""


def _clock(value: str) -> datetime:
    time = datetime.fromisoformat(value)
    return time.astimezone(SHANGHAI) if time.tzinfo else time.replace(tzinfo=SHANGHAI)


def launch_failure(job: dict) -> bool:
    """No market worker checkpoint exists. Do not replace its durable parent with this stub."""
    return bool(job.get("status") == "failed" and not job.get("result")
                and (job.get("resumed_from") or job.get("previous_job")))


def parent(jobs: list[dict], target: str) -> dict:
    today = [j for j in jobs if j.get("target_date") == target]
    latest = max(today, key=stamp, default={})
    if launch_failure(latest):
        source = latest.get("resumed_from") or latest.get("previous_job")
        return next((j for j in today if j.get("job_id") == source), latest)
    return latest


def launch_backoff(today: list[dict], plan: dict) -> None:
    """A failed spawn has its own cooldown, even when the parent is already due."""
    errors = 0
    for job in reversed(today):
        if not launch_failure(job):
            break
        if job.get("origin") == "scheduled":
            errors += 1
    if not errors:
        return
    delay = _clock(stamp(today[-1])) + timedelta(minutes=5)
    for name, stage in plan.items():
        if stage["last_error"] or name == "raw":
            stage["launch_failures"] = errors
            for row in [stage, *stage.get("sources", {}).values()]:
                if row["next_retry_at"]:
                    row["next_retry_at"] = (max(delay, _clock(row["next_retry_at"])).isoformat()
                                            if errors < MAX_LAUNCH_ERRORS else None)


def cutoff(target: str) -> datetime:
    return _clock(target).replace(hour=FINAL_HOUR)


def _next_check(target: str, time: datetime, row: dict) -> str | None:
    if row["errors"] > len(ERROR_DELAYS) or row["waits"] >= MAX_WAITS or time >= cutoff(target):
        return None
    if row["state"] == "waiting":
        minutes = 10 if time.hour < 16 else 15 if time.hour < 18 else 20
    else:
        minutes = ERROR_DELAYS[max(0, row["errors"] - 1)]
    return min(time + timedelta(minutes=minutes), cutoff(target)).isoformat()


def source_plan(today: list[dict], target: str, tail: dict, now: datetime | None = None) -> None:
    """Split a failed tail into three independent budgets. Untyped legacy errors keep v1 limits."""
    if not tail.get("last_error"):
        return
    rows = {}
    kind = None
    worker_errors = 0
    last_error = None
    for job in today:
        result = job.get("result") or {}
        item = (result.get("pipeline") or {}).get("tail") or {}
        if item.get("deferred") or (item.get("job_id") and item["job_id"] != job.get("job_id")):
            continue
        staged = item.get("staged") or {}
        states = staged.get("sources") or {}
        if item.get("status") == "completed":
            rows.clear()
        if not states:
            # A crashed worker never returned a new source verdict. Preserve
            # the last durable counters but do not reuse its expired deadline.
            if (rows and job.get("origin") == "scheduled"
                    and (item.get("status") == "failed" or result.get("interrupted"))):
                worker_errors += 1
                last_error = _clock(stamp(job))
            continue
        worker_errors = 0
        kind = staged.get("retry_kind")
        for name in SOURCES:
            state = states.get(name)
            if not state or state == "deferred":
                continue
            row = rows.setdefault(name, dict(errors=0, waits=0, next_retry_at=None))
            row["state"] = state
            if state == "completed":
                row["next_retry_at"] = None
                continue
            if result.get("local_only"):
                continue
            if job.get("origin") == "scheduled":
                row["waits" if state == "waiting" else "errors"] += 1
            row["next_retry_at"] = _next_check(target, _clock(stamp(job)), row)
    if not rows:
        return
    if worker_errors:
        tail["worker_errors"] = worker_errors
        for row in rows.values():
            if row["next_retry_at"]:
                if worker_errors >= MAX_LAUNCH_ERRORS:
                    row["next_retry_at"] = None
                else:
                    delay = last_error + timedelta(minutes=ERROR_DELAYS[worker_errors-1])
                    row["next_retry_at"] = max(delay, _clock(row["next_retry_at"])).isoformat()
    if now and now > cutoff(target) + timedelta(minutes=5):
        for row in rows.values():
            row["next_retry_at"] = None
    due = min((row["next_retry_at"] for row in rows.values() if row["next_retry_at"]), default=None)
    tail.update(sources=rows, next_retry_at=due, retry_kind=kind if due else "local_only")


def tail_options(tail: dict, now: datetime) -> tuple[bool, tuple[str, ...]]:
    rows = tail.get("sources", {})
    defer = tuple(k for k, row in rows.items() if row["state"] != "completed" and
                  (not row["next_retry_at"] or _clock(row["next_retry_at"]) > now))
    ref = rows.get("reference", {})
    # Detect delayed publication cheaply. Always do a full gap check every fourth
    # interval and on the last scheduled attempt, even if the sample never changed.
    probe = (ref.get("state") in {None, "waiting"} and ref.get("waits", 0) % 4 != 3
             and now.hour < FINAL_HOUR)
    return probe, defer


def observation(days: list[str], jobs: list[dict], catalog: list[dict]) -> list[dict]:
    """Report the last five trading sessions, including missed days. Never infer an old publication time."""
    window = []
    for day in reversed(days[-5:]):
        history = [job for job in jobs if job.get("target_date") == day]
        reports = [entry for entry in catalog if entry.get("date") == day]
        latest = reports[0] if reports else {}
        published = latest.get("published_at")
        ready_at = latest.get("tail_verified_at")
        seconds = None
        if published and ready_at:
            delta = (_clock(published) - _clock(ready_at)).total_seconds()
            if delta >= 0:
                seconds = int(delta)
        window.append(dict(date=day, scheduled=sum(j.get("origin") == "scheduled" for j in history),
                           manual=sum(j.get("origin") == "workbench" for j in history),
                           local_checks=sum(bool((j.get("result") or {}).get("local_only")) for j in history),
                           report_run=latest.get("run_id"), editions=len(reports), published_at=published,
                           tail_verified_at=ready_at, seconds_to_publication=seconds,
                           within_15_minutes=seconds <= 900 if seconds is not None else None))
    return window


def supervision(target: str, active: dict | None, previous: dict, plan: dict, now: datetime,
                automatic: bool) -> dict:
    """Report inactivity without terminating or displacing any live writer."""
    current = active or previous
    progress = stamp(current) or None
    threshold = 45 if current.get("phase") in ("replay", "ledger", "evidence", "tail") else 20
    stalled = bool(active and progress and now - _clock(progress) >= timedelta(minutes=threshold))
    tail = plan.get("tail", {})
    raw = plan.get("raw", {})
    launch_blocked = raw.get("launch_failures", 0) >= MAX_LAUNCH_ERRORS
    tail_blocked = tail.get("worker_errors", 0) >= MAX_LAUNCH_ERRORS
    wait_raw = (raw.get("last_error") and not raw.get("next_retry_at")
                and (previous.get("result") or {}).get("raw_status") == "partial")
    due = min((row["next_retry_at"] for name, row in plan.items()
               if name in CORE and row.get("next_retry_at")), default=None)
    watching = bool(automatic and not active and not launch_blocked and not due
                    and not tail_blocked and (wait_raw or tail.get("last_error")))
    alert = ""
    if stalled:
        alert = f"更新进程已超过 {threshold} 分钟没有进度。保留任务锁，等待进程恢复或退出。"
    elif launch_blocked:
        alert = "更新进程连续启动失败，已保留原任务进度，请检查运行环境。"
    elif tail_blocked:
        alert = "核验进程连续异常退出，已保留各来源进度，请检查运行日志。"
    elif (not active and automatic and any(plan.get(k, {}).get("last_error") for k in CORE)
          and now >= cutoff(target).replace(hour=ALERT_HOUR)):
        alert = "收盘核验尚未通过，保留上次已发布结果。" + ("已停止自动下载，等待新的本地证据。" if watching else "")
    return dict(day_id=target, stalled=stalled, last_progress_at=progress, alert=alert, local_watch=watching,
                next_retry_at=due if automatic and not active else None)
