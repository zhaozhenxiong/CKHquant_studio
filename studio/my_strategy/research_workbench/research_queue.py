"""Single-owner research jobs. The venv launcher PID need not be the Python worker PID."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import logging
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Lock, Thread
import time
from uuid import uuid4

from my_strategy.core.paths import PROJECT_ROOT
from my_strategy.core.run_context import stable_hash
from . import expert_joint_evolution as evolution, latent_api
from .evidence_build import _lock
from .runner import write_json

MAX_ATTEMPTS = 3
START_TIMEOUT = 120
HEARTBEAT = 30
LOG = logging.getLogger(__name__)


def _progress(job: dict) -> dict:
    if "request" in job:
        if job.get("state") == "completed" and stable_hash(job["request"]) not in job["attempts"]:
            return job
        return job["attempts"][stable_hash(job["request"])]
    return job


def status(path: Path, job: dict | None = None) -> dict:
    """Read-only projection. All times are Unix seconds. No task is launched here."""
    job = latent_api._read(path) if job is None else job
    entry = _progress(job)
    state = job.get("state", "idle")
    attempt = entry.get("attempt", 0)
    retry = entry.get("retry_at") or None
    beat = job.get("heartbeat_at")
    now = time.time()
    message = job.get("message", "")
    if state == "starting" and now - job["started_at"] > START_TIMEOUT:
        state, message = "interrupted", "研究进程未在限时内认领任务。"
    elif state == "running":
        if not evolution._alive(job):
            state, message = "interrupted", "研究进程已退出，未交回结果。"
        elif beat and now - beat > HEARTBEAT * 4:
            state, message = "stalled", "研究进程仍在运行，心跳已超时，不重复启动。"
    if state == "failed" and retry and attempt < MAX_ATTEMPTS:
        state = "retrying"
    request = job.get("request", {})
    exhausted = [dict(**item["request"], attempt=item["attempt"], message=item["message"])
                 for item in job.get("attempts", {}).values()
                 if item.get("request") and item.get("message") and item.get("attempt", 0) >= MAX_ATTEMPTS]
    if exhausted and state in {"completed", "idle", "pending", "failed"}:
        request = exhausted[0]
        state, attempt = "failed", request["attempt"]
        message = f"{len(exhausted)} 项重试耗尽。{request['message']}"
    return dict(state=state, attempt=attempt, max_attempts=MAX_ATTEMPTS, message=message, exhausted=exhausted,
                action=request.get("action", "flexible"), target=request.get("target"),
                retry_at=retry if state == "retrying" else None, heartbeat_at=beat)


def overview() -> dict:
    """Expose queue health independently of close readiness and research eligibility."""
    from . import (
        adaptive_evolution,
        allocation_evolution,
        flexible_evolution,
        ml_evolution,
    )

    rows = {}
    for name, path in (("flexible", flexible_evolution.QUEUE), ("allocation", allocation_evolution.QUEUE),
                       ("ml", ml_evolution.QUEUE), ("adaptive", adaptive_evolution.QUEUE)):
        try:
            job = latent_api._read(path)
            row = status(path, job)
            if name in {"adaptive", "ml"}:
                request = job.get("request", {})
                source = request.get("source", request)
                row.update(action=name, target=source.get("as_of"), model_id=source.get("model_id"),
                           stage=_progress(job).get("stage"), run_id=(job.get("result") or {}).get("run_id"))
            rows[name] = row
        except (OSError, KeyError, ValueError, TypeError):
            LOG.exception("Cannot inspect %s research queue", name)
            rows[name] = dict(state="failed", message="研究回执读取失败。")
    return rows


@contextmanager
def _exclusive(path: Path, *, wait: bool):
    # Hold this OS lock for the whole worker lifetime. A missed heartbeat must
    # never let a second process publish a result over a still-running one.
    deadline = time.monotonic() + 10
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(_lock(path.with_name("worker.lock")))
                break
            except RuntimeError:
                if not wait:
                    yield False
                    return
                if time.monotonic() >= deadline:
                    raise RuntimeError("研究队列尚有其他任务占用。")
                time.sleep(.05)
        yield True


def _failed(path: Path, job: dict, message: str) -> None:
    entry = _progress(job)
    if "request" in job:
        entry.update(request=job["request"], message=message[:400])
    if entry["attempt"] >= MAX_ATTEMPTS:
        entry.pop("retry_at", None)
    else:
        entry["retry_at"] = time.time() + 300 * entry["attempt"]
    job.update(state="failed", message=message[:400], finished_at=time.time())
    job.pop("worker", None)
    write_json(path, job)


@contextmanager
def dispatch(path: Path):
    """Serialize recovery and submission. Preserve finished steps of interrupted studies."""
    with _exclusive(path, wait=False) as owned:
        if not owned:
            yield None
            return
        old = latent_api._read(path)
        row = status(path, old)
        if row["state"] in {"starting", "running", "stalled"}:
            yield None
            return
        if row["state"] == "interrupted":
            if old.get("ticket"):
                _failed(path, old, row["message"])
            else:
                # Previous Windows dispatches could exhaust all attempts before
                # the worker even entered its try block. Retry that protocol once.
                for entry in old.get("attempts", {}).values() if "request" in old else [old]:
                    if "request" not in old or "retry_at" not in entry:
                        entry["legacy_attempts"] = entry.pop("attempt", 0)
                        entry.pop("retry_at", None)
                old.pop("worker", None)
                old.update(state="pending", message="旧任务认领中断，等待核验后恢复。")
                write_json(path, old)
        yield old


def launch(path: Path, job: dict, module: str, option: str) -> None:
    """Issue a single-use ticket under dispatch() before starting the launcher."""
    entry = _progress(job)
    entry.pop("retry_at", None)
    entry.pop("message", None)
    entry["attempt"] = entry.get("attempt", 0) + 1
    job.update(ticket=uuid4().hex, state="starting", started_at=time.time())
    write_json(path, job)
    try:
        with path.with_name("worker.log").open("ab") as log:
            subprocess.Popen([sys.executable, "-B", "-m", module, option, job["ticket"]],
                             cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                             env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
    except OSError as exc:
        _failed(path, job, f"研究进程启动失败：{exc}")
        raise


@contextmanager
def claim(path: Path, ticket: str):
    """Accept the ticket once. A stale worker must not overwrite the next dispatch."""
    with _exclusive(path, wait=True):
        job = latent_api._read(path)
        if not ticket or job.get("ticket") != ticket or status(path, job)["state"] != "starting":
            raise RuntimeError("研究调度票据已过期或已被认领。")
        stop = Event()

        lock = Lock()

        def save(*, heartbeat=False) -> None:
            with lock:
                # Only refresh persisted stages. Do not save in-progress results.
                data = latent_api._read(path) if heartbeat else job
                data["heartbeat_at"] = time.time()
                write_json(path, data)

        def pulse() -> None:
            while not stop.wait(HEARTBEAT):
                try:
                    save(heartbeat=True)
                except (OSError, ValueError):
                    LOG.exception("研究任务心跳写入失败")

        try:
            pid = os.getpid()
            token = latent_api._process_token(pid)
            if not token:
                raise RuntimeError("研究进程身份无法核验。")
            job.update(state="running", worker={"pid": pid, "token": token})
            save()
            thread = Thread(target=pulse, daemon=True, name="research-heartbeat")
            thread.start()
            try:
                yield job, save
            finally:
                stop.set()
                thread.join()
        except BaseException as exc:
            _failed(path, job, str(exc) or type(exc).__name__)
            raise
        job.pop("worker", None)
        job.update(state="completed", finished_at=time.time())
        save()
