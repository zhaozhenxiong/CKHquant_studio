"""Resume a paired full-universe retraining through existing research workers."""

from __future__ import annotations

from contextlib import closing
from datetime import date
import json
import logging
import sqlite3

from my_strategy.core.paths import ARTIFACT_ROOT
from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.model_registry.registry import DEFAULT_REGISTRY_PATH

from . import latent_api, training_snapshot
from .evidence_build import _lock
from .runner import write_json


STATE = ARTIFACT_ROOT / "expert_retraining" / stable_hash(str(DEFAULT_REGISTRY_PATH.resolve()))[:16] / "state.json"
DEFAULT_INTERVAL_SESSIONS = 5
LOG = logging.getLogger(__name__)
MAX_ATTEMPTS = 3


def _read() -> dict:
    path = STATE.with_suffix(".sqlite")
    if not path.exists():
        return latent_api._read(STATE)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='training_state'").fetchone():
            return latent_api._read(STATE)
        row = connection.execute("SELECT payload FROM training_state WHERE singleton = 1").fetchone()
    return json.loads(row[0]) if row else {}


def status() -> dict:
    """Read durable training progress without starting work or changing production."""
    value = {"state": "idle", "interval_sessions": DEFAULT_INTERVAL_SESSIONS,
             "jobs": {}, **_read()}
    from . import expert_api

    value["job_status"] = {mode: expert_api._status(job) for mode, run_id in value["jobs"].items()
                           if (job := latent_api._read(expert_api._job_file(run_id)))}
    from .data_update import trading_sessions

    future = trading_sessions()
    future = future[future > value["completed_through"]] if value.get("completed_through") else future[:0]
    value.update(status=value["state"], last_run=value.get("completed_through"),
                 next_run=(future[value["interval_sessions"] - 1].date().isoformat()
                           if len(future) >= value["interval_sessions"] else None),
                 reason=value.get("error") or value.get("message") or "等待满足完整重训周期。")
    return value


def _save(value: dict) -> dict:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(STATE.with_suffix(".sqlite"))) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("CREATE TABLE IF NOT EXISTS training_state (singleton INTEGER PRIMARY KEY CHECK(singleton=1), payload TEXT NOT NULL)")
        connection.execute("CREATE TABLE IF NOT EXISTS training_events (id INTEGER PRIMARY KEY, recorded_at TEXT NOT NULL, state TEXT NOT NULL, payload TEXT NOT NULL)")
        payload = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)
        row = connection.execute("SELECT payload FROM training_state WHERE singleton=1").fetchone()
        if row is None or row[0] != payload:
            connection.execute("INSERT INTO training_state VALUES(1,?) ON CONFLICT(singleton) DO UPDATE SET payload=excluded.payload", (payload,))
            connection.execute("INSERT INTO training_events(recorded_at,state,payload) VALUES(?,?,?)",
                               (latent_api._timestamp(), value["state"], payload))
    # Existing operational tooling can still inspect this compatibility receipt.
    try:
        write_json(STATE, value)
    except OSError as error:
        LOG.error("完整重训状态已提交 SQLite，JSON 兼容快照写入失败：%s", error)
        return value | {"compatibility_snapshot": {"status": "failed", "error": str(error)}}
    return value


def configure(*, interval_sessions: int) -> dict:
    if type(interval_sessions) is not int or not 1 <= interval_sessions <= 252:
        raise ValueError("完整重训周期须为 1 至 252 个交易日。")
    STATE.parent.mkdir(parents=True, exist_ok=True)
    with _lock(STATE.with_suffix(".lock")):
        _save({"state": "idle", "jobs": {}, **_read(), "interval_sessions": interval_sessions})
    return status()


def request(target_day: str, *, force: bool = True) -> dict:
    """Persist a manual request immediately; existing paired fits stay pinned."""
    if date.fromisoformat(target_day).isoformat() != target_day or type(force) is not bool:
        raise ValueError("重训日期或强制重训开关无效。")
    STATE.parent.mkdir(parents=True, exist_ok=True)
    with _lock(STATE.with_suffix(".lock")):
        value = {"state": "idle", "jobs": {}, "interval_sessions": DEFAULT_INTERVAL_SESSIONS, **_read()}
        if value["state"] in {"blocked", "failed"} and force and not value["jobs"]:
            _save({"state": "queued", "jobs": {}, "target_day": target_day, "manual_requested": True,
                   "interval_sessions": value["interval_sessions"],
                   **({"completed_through": value["completed_through"]} if value.get("completed_through") else {})})
            return status() | {"retry_requested": True}
        if value["state"] == "blocked" and force:
            _save(value | {"state": "training", "attempts": {}, "manual_requested": True, "error": ""})
            return status() | {"retry_requested": True}
        if value["state"] in {"queued", "snapshot", "freezing", "training", "scoring", "waiting", "failed"}:
            _save(value | {"manual_requested": True})
            return status() | {"already_running": True}
        if not _due(target_day, value, force):
            return status() | {"due": False}
        _save({"state": "queued", "jobs": {}, "target_day": target_day, "manual_requested": True,
               "interval_sessions": value["interval_sessions"],
               **({"completed_through": value["completed_through"]} if value.get("completed_through") else {})})
    return status()


def _due(day: str, value: dict, force: bool) -> bool:
    from .data_update import trading_sessions

    if force or not value.get("completed_through"):
        return True
    sessions = trading_sessions()
    interval = value.get("interval_sessions", DEFAULT_INTERVAL_SESSIONS)
    return len(sessions[(sessions > value["completed_through"]) & (sessions <= day)]) >= interval


def _submit(mode: str, value: dict) -> dict:
    from . import expert_api
    from .expert_hybrid_study import prediction_identity

    spec = expert_api._study_spec({
        "pool": "full", "start": "2025-03-03", "end": value["target_day"],
        "snapshot_id": value["snapshot_id"], "knn_device": "auto",
        **({"trend_training": True} if mode == "trend" else {}),
    })
    inputs = prediction_identity(spec)
    prepared = {"engine": "hybrid", "research": spec, "prediction_identity": inputs,
                "retraining_snapshot_id": value["snapshot_id"]}
    identity = {"schema": expert_api.EXPERIMENT_SCHEMA, "engine": "hybrid", "predictions": inputs, "research": spec}
    return expert_api._submit("research", prepared, identity, value["target_day"])


def _panels(value: dict) -> dict:
    from . import expert_full_rag_panel as panel

    revision = panel.index_revision()
    if not revision:
        raise ValueError("训练已完成，等待可核验的 RAG 索引。")
    panels = dict(value.get("panels") or {})
    # Panels are derived after BOTH source fits finish.  A changing daily index
    # never invalidates a long-running source fit or mixes two panel generations.
    for mode in ("standard", "trend"):
        cached = panels.get(mode)
        try:
            report = panel.metadata(cached) if cached else {}
        except (OSError, ValueError, latent_api.RouteError):
            LOG.warning("训练评分缓存 %s 不可核验，将按原训练来源重建。", cached, exc_info=True)
            report = {}
        if report.get("index_revision") != revision or report.get("source_run_id") != value["jobs"][mode]:
            built = panel.build(source_run_id=value["jobs"][mode], expected_revision=revision)
            panels[mode] = built["run_id"]
            _save(value | {"panels": panels, "state": "scoring"})
    if panel.index_revision() != revision:
        raise ValueError("生成评分时索引发生变化，等待使用同一版索引重新核验。")
    return panels


def step(target_day: str, *, force: bool = False, enabled: bool = True) -> dict:
    """Build a snapshot and advance one paired retraining; safe after a restart.

    Invoke outside a request handler or global submission lock: snapshot/feature
    builds are CPU and IO work.  Fits run in the existing isolated workers.
    The caller should invoke again when a research worker finishes or on recovery.
    """
    from . import expert_api
    from .expert_full_data import freeze_expert_full_inputs
    from .market_update import UpdateInProgress

    if date.fromisoformat(target_day).isoformat() != target_day or type(force) is not bool or type(enabled) is not bool:
        raise ValueError("自动重训日期或开关无效。")
    STATE.parent.mkdir(parents=True, exist_ok=True)
    with _lock(STATE.with_suffix(".lock")):
        value = {"state": "idle", "interval_sessions": DEFAULT_INTERVAL_SESSIONS, "jobs": {}, **_read()}
        active = value["state"] in {"queued", "snapshot", "freezing", "training", "scoring", "waiting", "failed", "blocked"}
        if not enabled and not value.get("manual_requested"):
            return value | {"scheduling_enabled": False}
        if value["state"] == "blocked" and not force:
            return value
        if not active:
            if not _due(target_day, value, force):
                return value | {"scheduling_enabled": True, "due": False}
            value = {"state": "snapshot", "target_day": target_day, "jobs": {},
                     "interval_sessions": value["interval_sessions"],
                     **({"completed_through": value["completed_through"]} if value.get("completed_through") else {})}
            _save(value)
        try:
            if not value.get("snapshot_id"):
                snapshot = training_snapshot.build(value["target_day"])
                value = _save(value | {"snapshot_id": snapshot["snapshot_id"], "state": "freezing"})
            snapshot = training_snapshot.load(value["snapshot_id"])
            if not value.get("run"):
                context = create_run_context(task="expert-paired-retraining", as_of_date=value["target_day"],
                                             config={"snapshot_id": value["snapshot_id"], "modes": ["standard", "trend"]},
                                             data_version=value["snapshot_id"])
                value = _save(value | {"run": context.to_dict()})
            scope = {"pool": "full", "start": "2025-03-03", "end": value["target_day"],
                     "snapshot_id": value["snapshot_id"]}
            if value["state"] in {"snapshot", "freezing", "failed"} and not value["jobs"]:
                freeze_expert_full_inputs(scope)
            for mode in ("standard", "trend"):
                if run_id := value["jobs"].get(mode):
                    job = latent_api._read(expert_api._job_file(run_id))
                    current = expert_api._status(job) if job else {"status": "failed", "message": "训练任务记录缺失。"}
                    if current["status"] == "failed":
                        # The submitter can reuse completed predictions; the old
                        # failed run remains an immutable diagnostic artifact.
                        value["jobs"].pop(mode)
                        value = _save(value | {"state": "training", "last_failure": current})
                    elif current["status"] != "completed":
                        return _save(value | {"state": "training", "phase": mode, "message": current.get("message", "")})
                if mode not in value["jobs"]:
                    attempts = dict(value.get("attempts") or {})
                    if attempts.get(mode, 0) >= MAX_ATTEMPTS:
                        return _save(value | {"state": "blocked", "manual_requested": False,
                                              "error": f"{mode} 连续训练失败已达 {MAX_ATTEMPTS} 次，请查看失败运行并显式重试。"})
                    job = _submit(mode, value)
                    value["jobs"][mode] = job["run_id"]
                    attempts[mode] = attempts.get(mode, 0) + 1
                    return _save(value | {"state": "training", "phase": mode, "attempts": attempts,
                                          "message": "已提交同快照全量专家训练。"})
            value = _save(value | {"state": "scoring", "message": "正在生成匹配的全量 RAG 评分。"})
            panels = _panels(value)
            return _save(value | {"state": "completed", "panels": panels,
                                   "completed_through": value["target_day"],
                                   "mature_label_signal_end": snapshot["identity"]["mature_label_signal_end"],
                                   "source_pair": {"standard_run_id": value["jobs"]["standard"],
                                                   "trend_run_id": value["jobs"]["trend"]},
                                   "message": "普通和趋势专家及 RAG 评分已完成，可构建新融合候选。", "error": "",
                                   "manual_requested": False})
        except UpdateInProgress:
            return _save(value | {"state": "waiting", "message": "等待行情写入完成后读取一致的训练快照。"})
        except expert_api.RouteError as error:
            if error.code != "job_in_progress":
                _save(value | {"state": "failed", "error": str(error)})
                raise
            return _save(value | {"state": "waiting", "message": "等待现有训练任务释放资源。"})
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            failures = value.get("failure_attempts", 0) + 1
            _save(value | {"state": "blocked" if failures >= MAX_ATTEMPTS else "failed",
                           "failure_attempts": failures, "error": str(error),
                           **({"manual_requested": False} if failures >= MAX_ATTEMPTS else {})})
            raise


def recover(target_day: str | None = None, *, enabled: bool = True) -> dict:
    """Continue a pending pinned pair after listener/worker restart."""
    value = _read()
    day = target_day or value.get("target_day")
    return step(day, enabled=enabled) if day else status()
