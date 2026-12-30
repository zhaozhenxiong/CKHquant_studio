"""Advance durable paired training independently of automatic promotion."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import logging
import sqlite3
from threading import Event, Thread

from . import expert_joint_evolution, expert_retraining
from .data_update import SHANGHAI
from .latent_api import RouteError


LOG = logging.getLogger(__name__)


def recover() -> dict:
    """Consume verified update receipts; a read endpoint never invokes this."""
    settings = expert_joint_evolution._state()
    automatic = settings.get("training_enabled", False)
    pending = expert_retraining._read()
    if not automatic and not pending.get("manual_requested"):
        return {"status": "skipped", "message": "完整专家自动重训已关闭。"}
    result = expert_joint_evolution._latest_update()
    target = expert_joint_evolution._ready_target(result)
    target = pending.get("target_day") if pending.get("manual_requested") else target
    if target is None:
        return {"status": "skipped", "message": "等待核验完成的收盘数据。"}
    state = expert_retraining.recover(target, enabled=automatic)
    if state.get("state") == "completed":
        expert_joint_evolution.notify_update(result)
    return {"status": "completed", "training_state": state.get("state"), "target_date": target,
            "message": state.get("message", "已推进完整重训队列。")}


def _loop(stop: Event, heartbeat: dict | None = None) -> None:
    from . import (adaptive_evolution, allocation_scheduler, flexible_evolution, ml_evolution,
                   rotation_observation, stock_score_refresh, v2_pipeline)

    heartbeat = heartbeat if heartbeat is not None else {}
    while not stop.is_set():
        heartbeat.update(status="running", heartbeat_at=datetime.now(SHANGHAI).isoformat(timespec="seconds"))
        failed = False
        for action in (recover, expert_joint_evolution.recover, v2_pipeline.recover, stock_score_refresh.recover,
                       allocation_scheduler.recover, flexible_evolution.recover, rotation_observation.recover,
                       ml_evolution.recover, adaptive_evolution.recover):
            try:
                action()
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error, RouteError) as error:
                failed = True
                LOG.exception("后台流程恢复失败 %s：%s", action.__name__, error)
        heartbeat.update(status="error" if failed else "idle",
                         heartbeat_at=datetime.now(SHANGHAI).isoformat(timespec="seconds"))
        stop.wait(30)


@contextmanager
def scheduler(heartbeat: dict | None = None):
    stop = Event()
    thread = Thread(target=_loop, args=(stop, heartbeat),
                    name="expert-retraining-scheduler", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
