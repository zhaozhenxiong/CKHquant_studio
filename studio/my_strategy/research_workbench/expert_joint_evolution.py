"""Queue expert evolution after post-close market evidence is ready."""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import date
import logging
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

import pandas as pd

from my_strategy.core.paths import ARTIFACT_ROOT, PROJECT_ROOT, artifact_run_dir
from my_strategy.core.run_context import make_run_id, stable_hash
from my_strategy.model_registry.expert_fallback import active_hybrid_fallback
from my_strategy.model_registry.registry import DEFAULT_REGISTRY_PATH
from my_strategy.storage.db_paths import raw_db_path
from . import data_update, expert_tail_replay, latent_api
from .runner import write_json


LOG = logging.getLogger(__name__)
JOINT = "joint"
MAX_ATTEMPTS = 3
WAITING_RELEASE = {"promotion_disabled", "preflight_pending"}
_STATE = ARTIFACT_ROOT / "expert_evolution" / stable_hash(str(DEFAULT_REGISTRY_PATH.resolve()))[:16] / "state.json"


def _state() -> dict:
    return {"enabled": False, "promotion_enabled": True, "rag_round_enabled": False, "training_enabled": False,
            "state": "idle", **latent_api._read(_STATE)}


def _save(value: dict) -> None:
    write_json(_STATE, value)


def _alive(state: dict) -> bool:
    worker = state.get("worker") or {}
    pid, token = worker.get("pid"), worker.get("token")
    return bool(isinstance(pid, int) and pid > 0 and token and latent_api._process_token(pid) == token)


def promotion_policy(value: dict) -> dict:
    """Use the same switches for the displayed setting and the publication transaction."""
    disabled = [reason for key, reason in (
        ("enabled", "自动优化已暂停"), ("rag_round_enabled", "全量 RAG 轮已关闭"),
        ("promotion_enabled", "自动晋升开关已关闭"),
    ) if value.get(key) is not True]
    return {"configured": value.get("promotion_enabled") is True, "enabled": not disabled,
            "disabled_reasons": disabled}


def publication_progress(saved: dict) -> dict:
    """Overlay committed release status without rewriting worker checkpoints on a read."""
    from . import direct_release

    if not direct_release.enabled():
        return saved
    direct = direct_release.context()
    progress = saved | {"direct_release": direct}
    if (saved.get("state") not in {"confirming", "waiting_confirmation", "waiting_publication", "decided", "invalidated", "idle"}
            and not ((saved.get("rag_round") or {}).get("missed_session") and saved.get("state") == "rag_blocked")):
        return progress
    phase = {"active": "decided", "pending": "waiting_publication", "blocked": "rag_blocked",
             "paused": "waiting_publication"}[direct["state"]]
    return progress | {"state": phase, "message": direct["reason"]}


def status() -> dict:
    saved = publication_progress(_state())
    output = {key: value for key, value in saved.items()
              if key not in {"worker", "fingerprint", "rag_fingerprint", "rag_build", "failed_inputs", "failed_key"}}
    if saved.get("job_id"):
        from . import expert_api

        job = latent_api._read(expert_api._job_file(saved["job_id"]))
        if job:
            output["job"] = expert_api._status(job)
    if not saved["enabled"]:
        output["state"] = "disabled"
    elif saved["state"] in {"preparing", "waiting"} and not _alive(saved):
        output.update(state="interrupted", message="自动进化准备进程已退出，可重新启用或等待下一次收盘更新。")
    from my_strategy.model_registry import expert_full_rag_release, expert_release, expert_tuned_fallback, strategy_lifecycle

    policy = promotion_policy(saved)
    output.update(promotion_effective=policy["enabled"], promotion_disabled_reasons=policy["disabled_reasons"])
    if strategy_lifecycle.resolve("production") is not None:
        # The lifecycle card owns the only rollback target after migration.
        output.pop("restorable_rag_model_id", None)
        output.pop("restorable_release_id", None)
        return output
    if saved["rag_round_enabled"]:
        if (released := expert_full_rag_release.status())["status"] == "approved":
            output["restorable_rag_model_id"] = released["model_id"]

    base = active_hybrid_fallback()
    if base and expert_release.chart_release()["status"] != "approved":
        active = expert_tuned_fallback.current(base)
        if active:
            output["restorable_release_id"] = active["release_id"]
    return output


def _ready_target(result: dict) -> str | None:
    if result.get("raw_status") not in {None, "completed"}:
        return None
    tail = (result.get("pipeline") or {}).get("tail")
    if tail and tail.get("status") not in {"completed", "skipped"}:
        return None
    if (result.get("pipeline") or {}).get("evidence", {}).get("status") == "failed":
        return None
    if (result.get("status") not in {"completed", "partial"}
            or (result.get("coverage") or {}).get("passed") is not True):
        return None
    target = result.get("target_date")
    raw = result.get("raw_db_path")
    if (not isinstance(target, str) or not isinstance(raw, str)
            or (result["coverage"].get("target_date") not in {None, target})
            or Path(raw).resolve() != raw_db_path().resolve()):
        return None
    try:
        return target if date.fromisoformat(target).isoformat() == target else None
    except ValueError:
        return None


def _latest_update() -> dict:
    from . import close_recovery
    from .data_api import _jobs

    jobs = _jobs()
    if not jobs:
        return {}
    day = max(job.get("target_date") or "" for job in jobs)
    latest = close_recovery.parent(jobs, day)
    result = latest.get("result") or {}
    if not result and latest.get("resumed_from") and latest.get("status") in {"queued", "running"}:
        # In the gap before the new worker checkpoint, keep the verified
        # parent available. The consumer still checks the revision and aliases.
        source = next((job for job in jobs if job.get("job_id") == latest["resumed_from"]
                       and job.get("target_date") == day), {})
        previous = source.get("result") or {}
        if previous.get("core_status") == "completed":
            result = previous
    if result.get("pipeline_status") in {"pending", "running"} and result.get("core_status") != "completed":
        return {}
    return result if _ready_target(result) else {}


def promotion_enabled() -> bool:
    """Use the shared promotion switch once the production channel is migrated."""
    value = _state()
    from my_strategy.model_registry.strategy_lifecycle import resolve

    if resolve("production") is not None:
        return promotion_policy(value)["enabled"]
    return value["promotion_enabled"] is True and not (value["enabled"] and value["rag_round_enabled"])


def configure(enabled: bool | None = None, *, promotion_enabled: bool | None = None,
              rag_round_enabled: bool | None = None, training_enabled: bool | None = None,
              training_interval_sessions: int | None = None) -> dict:
    """Update supplied switches. Enabling scheduling also consumes the latest verified update."""
    changes = {name: value for name, value in (("enabled", enabled), ("promotion_enabled", promotion_enabled),
                                               ("rag_round_enabled", rag_round_enabled), ("training_enabled", training_enabled))
               if value is not None}
    if (not changes and training_interval_sessions is None) or any(type(value) is not bool for value in changes.values()):
        raise ValueError("至少提供一个布尔型自动进化设置。")
    if training_interval_sessions is not None:
        from .expert_retraining import configure as configure_training

        configure_training(interval_sessions=training_interval_sessions)
    with latent_api._submission():
        _save(_state() | changes)
    if enabled or rag_round_enabled or promotion_enabled:
        recover()
    return status()


def _launch(value: dict) -> None:
    _STATE.parent.mkdir(parents=True, exist_ok=True)
    logfile = _STATE.parent / f"{make_run_id('evolution', value['pending_date'])}.log"
    with logfile.open("xb") as log:
        child = subprocess.Popen(
            [sys.executable, "-B", "-m", "my_strategy.research_workbench.expert_joint_evolution", "--worker"],
            cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    _save(value | {"worker": {"pid": child.pid, "token": latent_api._process_token(child.pid)},
                   "state": "preparing", "message": "正在核对尾段复权和成交参考证据。"})


def _new_round(value: dict, day: str, fingerprint: str) -> bool:
    previous = value.get("rag_round") or {}
    if previous.get("status") == "invalidated":
        return True
    if (previous.get("release") or {}).get("state") in WAITING_RELEASE:
        return False
    if (previous.get("release") or {}).get("state") == "duplicate" and value.get("training_enabled"):
        from . import expert_retraining

        if previous.get("source_pair") == expert_retraining._read().get("source_pair") and not _incumbent_changed(value):
            return False
    terminal = previous.get("status") == "completed" or previous.get("missed_session")
    return not previous or bool(terminal and (day > value.get("rag_day", "")
                                              or fingerprint != value.get("rag_fingerprint")))


def _retry_key(value: dict, day: str, fingerprint: str | None, *, publication: bool) -> str:
    """Resume only the same frozen work. A new report unlocks a waiting handover."""
    key = {"day": day, "round": (value.get("rag_round") or {}).get("round_id"), "evidence": fingerprint,
           "inputs": expert_tail_replay.input_revision()}
    if publication:
        from . import daily_report

        latest = next((row for row in daily_report._catalog() if row["date"] == day), {})
        key.update(report=latest.get("run_id"), version=latest.get("files", {}).get("daily_report.json"))
    return stable_hash(key)


def _retry_state(value: dict, day: str, fingerprint: str | None, *, publication=False) -> dict:
    key = _retry_key(value, day, fingerprint, publication=publication)
    attempts = (value.get("attempts", 0) if key == value.get("retry_key") else 0) + 1
    return {"attempts": attempts, "retry_key": key, "retry_at": (
        time.time() + 60 * attempts if attempts < MAX_ATTEMPTS else None)}


def _incumbent_changed(value: dict) -> bool:
    """An active round may have an old identity after import, handover or rollback."""
    previous = value.get("rag_round") or {}
    if (previous.get("status") not in {"waiting", "collecting", "blocked"}
            and (previous.get("release") or {}).get("state") not in WAITING_RELEASE | {"duplicate"}):
        return False
    from my_strategy.model_registry import strategy_lifecycle

    if not previous.get("incumbent_id"):
        return False
    current = strategy_lifecycle.resolve("production")
    return not current or (current["package_id"], current["revision"]) != (
        previous["incumbent_id"], previous.get("incumbent_revision"))


def _wait_for_training(value: dict, message: str) -> None:
    # Called under the submission lock. Keep the pending day durable on listener restart.
    waiting = value | {"state": "waiting_training", "message": message,
                       "failed_day": None, "failed_key": None}
    if waiting != _state():
        _save(waiting)


def notify_update(result: dict) -> None:
    """Accept only a combined raw and benchmark coverage receipt."""
    if not _state()["enabled"] or not (target := _ready_target(result)):
        return
    with latent_api._submission():
        value = _state()
        if not value["enabled"]:
            return
        pending = max(target, value.get("pending_date", ""))
        value["pending_date"] = pending
        if _alive(value):
            _save(value)
            return
        same_failure = (pending in {value.get("failed_day"), value.get("rag_replay_pending")}
                        and value.get("failed_inputs") == stable_hash(expert_tail_replay.input_revision()))
        if same_failure and value.get("failed_day") == pending and not value["rag_round_enabled"]:
            return
        if value["rag_round_enabled"]:
            from . import direct_release
            from .expert_full_rag_auto import evidence_key, training_wait

            fingerprint = evidence_key(pending)
            if direct_release.enabled():
                if fingerprint and _direct_due(value, pending, fingerprint, same_failure):
                    _launch(value)
                return
            round_state = value.get("rag_round") or {}
            release_state = (round_state.get("release") or {}).get("state")
            publication = release_state == "preflight_pending"
            changed = _incumbent_changed(value)
            if release_state == "promotion_disabled" and not promotion_policy(value)["enabled"] and not changed:
                return
            retry = value.get("retry_key")
            if (retry and not changed and retry == _retry_key(value, pending, fingerprint, publication=publication)
                    and (not value.get("retry_at") or time.time() < value["retry_at"])):
                return
            if fingerprint and _new_round(value, pending, fingerprint):
                if reason := training_wait(pending, value["training_enabled"]):
                    _wait_for_training(value, reason)
                    return
            elif release_state == "duplicate":
                return
            if (not retry and not changed and same_failure and value.get("failed_day") == pending
                    and value.get("failed_key") == fingerprint):
                return
            if (not retry and not changed and value.get("rag_replay_pending") == pending and value.get("rag_fingerprint") == fingerprint
                    and same_failure
                    and not _candidate_replay_due(value, pending, fingerprint)):
                return
            if not fingerprint or (not retry and not changed and release_state not in WAITING_RELEASE
                                   and round_state.get("status") != "invalidated" and value.get("rag_day") == pending
                                   and value.get("rag_fingerprint") == fingerprint
                                   and value.get("rag_replay_pending") != pending
                                   and not _candidate_replay_due(value, pending, fingerprint)):
                return
        elif (value.get("submitted_date") == pending
              and value.get("fingerprint") == _fingerprint(pending)):
            return
        _launch(value)


def recover() -> None:
    """Recover a pending date after listener restart, without mutating on GET."""
    if _state()["enabled"]:
        notify_update(_latest_update())


def request_replay_recovery(expected_round_id: str) -> dict:
    """Queue the same sealed candidate again; never retrain or reselect it."""
    with latent_api._submission():
        value = _state()
        pending = value.get("candidate_replay") or {}
        if (pending.get("round_id") != expected_round_id
                or (value.get("rag_round") or {}).get("round_id") != expected_round_id
                or pending.get("status") not in {"pending", "blocked"}):
            raise latent_api.RouteError(409, "replay_round_changed", "候选回放版本已变化，请刷新后重试。")
        if not value["enabled"] or not value["rag_round_enabled"]:
            raise latent_api.RouteError(409, "replay_recovery_disabled", "请先开启自动候选优化，再恢复该版本的回放。")
        if _alive(value):
            return {"status": "already_running", "round_id": expected_round_id, "message": "已有候选任务正在处理。"}
        pending = {**pending, "status": "pending", "attempts": 0, "last_attempt": 0,
                   "last_failure": pending.get("reason"), "retry_requested_at": latent_api._timestamp(),
                   "reason": "已请求恢复封存候选回放。"}
        _save(value | {"candidate_replay": pending})
    recover()
    return {"status": "queued", "round_id": expected_round_id, "message": "已排队恢复同一封存候选的回放。"}


def _dates(path: Path) -> pd.DatetimeIndex:
    if not path.is_file():
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(path, columns=["date"])["date"])).unique()


def _required(first: str, last: str) -> pd.DatetimeIndex:
    dates = data_update.trading_sessions()
    return dates[(dates > pd.Timestamp(first)) & (dates <= pd.Timestamp(last))]


def latest_evidence_day(base: dict | None = None) -> str | None:
    """Find the contiguous priced and adjusted suffix available to the native source."""
    base = base or active_hybrid_fallback()
    if base is None:
        return None
    start = base["as_of"]
    with closing(sqlite3.connect(raw_db_path().resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        last = conn.execute("SELECT MAX(date) FROM stock_daily_normalized WHERE has_trade_price = 1").fetchone()[0]
    if not last or last <= start:
        return start
    hfq, reference, _ = expert_tail_replay._tail_evidence_paths()
    dates = _required(start, last)
    available = _dates(hfq).intersection(_dates(reference)).intersection(_dates(expert_tail_replay.BENCHMARK))
    missing = dates.difference(available)
    usable = dates[dates < missing[0]] if len(missing) else dates
    if len(usable) and expert_tail_replay._ARCHIVE["roster"].is_file():
        from .close_tail import coverage

        for row in coverage(str(usable[0].date()), str(usable[-1].date())):
            if row["missing_reference"] or not row["hfq"]:
                usable = usable[usable < row["date"]]
                break
    return usable[-1].date().isoformat() if len(usable) else start


def _fingerprint(day: str) -> str | None:
    base = active_hybrid_fallback()
    if base is None:
        return None
    from my_strategy.model_registry.expert_fallback import _sha

    hfq, reference, _ = expert_tail_replay._tail_evidence_paths()
    files = (hfq, reference, expert_tail_replay.BENCHMARK)
    return stable_hash({"date": day, "source": base["fallback_manifest_sha256"],
                        "evidence": {path.name: _sha(path) for path in files if path.is_file()}})


def prepare_tail(target: str, base: dict, **options) -> dict:
    from . import close_tail, full_rag_replay_tail, production_backtest

    after = base["as_of"]
    if target <= after:
        return {"status": "skipped", "message": "目标日已在冻结数据范围内。"}
    model = production_backtest.current_model()
    if model.get("kind") == "archived_rag":
        archive = production_backtest._pinned(model["model_id"], None)
        if full_rag_replay_tail.supported(archive):
            after = max(after, full_rag_replay_tail.coverage(archive)["end"])
            if after >= target:
                verified = close_tail.describe(close_tail.coverage(target, target))
                if verified["status"] == "completed":
                    return verified
    return close_tail.ensure(target, close_tail.window(target, after), **options)


def _prepare(target: str) -> dict:
    base = active_hybrid_fallback()
    if base is None:
        raise ValueError("缺少可复用的线上 KNN 与多模态评分来源。")
    prepare_tail(target, base)
    if latest_evidence_day(base) < target:
        raise ValueError(f"已核验的行情与复权成交证据尚未连续覆盖到 {target}。")
    return base


def _check_rotation_policy(record: dict) -> None:
    from .expert_promotion_policy import freeze

    if record.get("priority_rotation") and record.get("selection_policy") != freeze():
        raise ValueError("重点候选未按当前晋升规则封存，须重新生成后入队。")


def initialize_rag_round(run_id: str) -> dict:
    """Start the first automatic confirmation with an already sealed development round."""
    from my_strategy.model_registry.expert_full_rag_release import current_incumbent

    from . import direct_release
    from .expert_full_rag_auto import selection_summary
    from .expert_full_rag_round import load
    from .rag_shadow import _now

    if direct_release.enabled():
        raise ValueError("研究第一名接管期间不可指定独立确认轮。")
    sealed = load(run_id)
    summary = selection_summary(sealed)
    with latent_api._submission():
        value = _state()
        previous = value.get("rag_round")
        if previous and previous["round_id"] == run_id and value["rag_round_enabled"]:
            return previous
        _check_rotation_policy(sealed)
        if (previous or _alive(value) or not value["enabled"]
                or summary["first_session"] <= _now().date().isoformat()
                or sealed["incumbent"] != current_incumbent()):
            raise ValueError("此轮已进入确认、现任已变更，或自动进化已有任务。")
        round_state = summary | {"status": "waiting"}
        _save(value | {"rag_round_enabled": True, "rag_round": round_state, "state": "waiting_confirmation",
                       "message": "全量 RAG 候选已封存，等待独立确认首日。"})
    recover()
    return round_state


def _replaceable(value: dict, record: dict, today: str) -> None:
    """Only an unobserved nomination from the exact previous round may enter this queue."""
    old = value.get("rag_round") or {}
    parent = record["priority_rotation"]["parent"]
    if (not promotion_policy(value)["enabled"] or value.get("state") != "waiting_confirmation"
            or _alive(value) or value.get("rag_build") or old.get("round_id") != parent
            or old.get("status") != "waiting" or old.get("observed_sessions") != 0 or old.get("through")
            or today >= old["first_session"] or today >= record["first_session"]
            or value.get("pending_date") != record["request"]["as_of_date"]):
        raise ValueError("自动升级开关、行情或待确认轮次已变化，不能替换进行中的确认。")
    for run_id in (parent, record["run_id"]):
        folder = latent_api._run_folder(run_id)
        if ((folder / "reports/expert_full_rag_confirmation.json").exists()
                or any((folder / "confirmation-observations").glob("????-??-??"))):
            raise ValueError("已存在独立观察或确认报告，不能替换。")


def prioritize_rotation(run_id: str) -> dict:
    """Register a nominated rotation package and atomically queue it for real close observations."""
    from my_strategy.model_registry.expert_full_rag_release import current_incumbent
    from . import direct_release, expert_full_rag_auto as auto, expert_full_rag_round as rounds, expert_lifecycle
    from .rag_shadow import _now

    if direct_release.enabled():
        raise ValueError("研究第一名接管期间不可指定重点候选替代自动排名。")
    record = rounds.load(run_id)
    origin = record.get("priority_rotation")
    if not origin or rounds.load(origin["parent"])["selection_sha256"] != origin["parent_sha256"]:
        raise ValueError("缺少可核验的重点候选父轮次。")
    state = _state()
    if (state.get("rag_round") or {}).get("round_id") == run_id:
        return state["rag_round"]
    _check_rotation_policy(record)
    _replaceable(state, record, _now().date().isoformat())
    registered = expert_lifecycle.register_round(run_id, select_research=False)
    package_id = registered["candidates"][0]["package_id"]
    archive = expert_lifecycle.resolve_package_backtest(package_id)
    if (archive["round_id"] != run_id or archive["end"] != record["request"]["as_of_date"]
            or archive.get("rotation") != rounds.ROTATION):
        raise ValueError("重点候选缺少同版本四批轮动历史回放。")
    summary = auto.selection_summary(record)
    first = summary["first_session"]
    summary.update(status="waiting", observed_sessions=0, through=None, next_session=first,
                   reason=f"重点候选等待 {first} 收盘，独立确认完成后与现任比较。")
    with latent_api._submission():
        live = _state()
        _replaceable(live, record, _now().date().isoformat())
        if (current_incumbent() != record["incumbent"]
                or rounds.load(run_id)["selection_sha256"] != record["selection_sha256"]):
            raise ValueError("现任版本、修订号或冻结候选已变化。")
        replay = {"round_id": run_id, "priority_rotation": True, "status": "completed",
                  "package_id": package_id, "model_id": archive["model_id"], "target": archive["end"],
                  "reason": "指定四批轮动候选已封存，等待独立确认。"}
        prior = {k: live.get(k) for k in ("rag_round", "candidate_replay", "replay_round_id")}
        _save(live | {"rag_round": summary, "candidate_replay": replay, "worker": None,
                      "replay_round_id": origin["parent"], "superseded_unobserved": prior,
                      "message": summary["reason"]})
    return summary


def _rag_promotion_enabled() -> bool:
    return promotion_policy(_state())["enabled"]


def refresh_replay(target: str, *, prepared: bool = False) -> dict:
    """Advance active full-pool archives once per immutable replay ID."""
    from . import full_rag_replay_tail, production_backtest

    channels, archives = {}, {}
    state = _state()
    pending = state.get("candidate_replay") or {}
    selections = ["research_best", "production"]
    if pending.get("priority_rotation") and pending.get("round_id") == (state.get("rag_round") or {}).get("round_id"):
        selections.append("priority_rotation")
    for selection in selections:
        model_id = None
        try:
            if selection == "priority_rotation":
                from .expert_lifecycle import resolve_package_backtest
                model = resolve_package_backtest(pending["package_id"])
                if model["model_id"] != pending["model_id"] or model["round_id"] != pending["round_id"]:
                    raise ValueError("重点候选回放身份不符。")
            else:
                model = production_backtest.current_model(selection=selection)
            if model.get("replay_basis") not in {"historical_training_replay", "prospective_frozen_ledgers"}:
                channels[selection] = {"status": "skipped", "reason": "此版本不使用全量 RAG 续接。"}
                continue
            model_id = model["model_id"]
            if model_id not in archives:
                archive = production_backtest._pinned(model_id, None)
                end = full_rag_replay_tail.coverage(archive)["end"]
                result = {"end": end, "added": 0}
                if end < target:
                    if not prepared:
                        _prepare(target)
                        prepared = True
                    result = full_rag_replay_tail.extend(archive, target)
                archives[model_id] = {"status": "completed", "model_id": model_id, **result}
            channels[selection] = archives[model_id]
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, AssertionError, sqlite3.Error, latent_api.RouteError) as error:
            LOG.exception("Full RAG %s replay extension failed for %s", selection, target)
            channels[selection] = {"status": "failed", "model_id": model_id, "reason": str(error)}
            if model_id:
                archives[model_id] = channels[selection]
    failures = [f"{key}：{row['reason']}" for key, row in channels.items() if row["status"] == "failed"]
    completed = [row for row in archives.values() if row["status"] == "completed"]
    if failures:
        return {"status": "partial" if completed else "failed", "channels": channels, "message": "；".join(failures)}
    if not completed:
        return {"status": "skipped", "channels": channels, "reason": "没有已核验的全量 RAG 回测版本。"}
    return {"status": "completed", "channels": channels, "end": min(row["end"] for row in completed),
            "added": sum(row["added"] for row in completed),
            **({"model_id": completed[0]["model_id"]} if len(completed) == 1 else {})}


def _candidate_replay_due(value: dict, target: str, fingerprint: str) -> bool:
    pending = value.get("candidate_replay") or {}
    if pending.get("round_id") != (value.get("rag_round") or {}).get("round_id"):
        return False
    if pending.get("status") not in {"pending", "blocked"}:
        return False
    if pending.get("fingerprint") != fingerprint or pending.get("target") != target:
        return True
    return (pending.get("status") == "pending" and pending.get("attempts", 0) < 3
            and time.time() - pending.get("last_attempt", 0) >= 60)


def _retry_candidate_replay(value: dict, target: str, fingerprint: str) -> dict | None:
    """Retry a sealed candidate's replay without changing its selected parameters."""
    if not _candidate_replay_due(value, target, fingerprint):
        return value.get("candidate_replay")
    from . import expert_full_rag_auto as auto, expert_full_rag_round
    from .expert_lifecycle import register_round

    pending = value["candidate_replay"]
    attempts = (pending.get("attempts", 0) if pending.get("fingerprint") == fingerprint
                and pending.get("target") == target else 0) + 1
    result = {"round_id": pending["round_id"], "target": target, "fingerprint": fingerprint,
              "attempts": attempts, "last_attempt": time.time()}
    try:
        record = expert_full_rag_round.load(pending["round_id"])
        auto._prepare_rehearsal(record, target)
        registered = register_round(record["run_id"])
        decision = registered["decision"]
        if registered.get("candidates"):
            result["package_id"] = registered["candidates"][0]["package_id"]
        result["model_id"] = registered.get("backtest_model_id")
        if decision["state"] in {"replay_pending", "comparison_pending"}:
            result.update(status="blocked" if attempts >= 3 else "pending", reason=decision.get("reason", "回放尚未就绪。"))
        else:
            result.update(status="completed", decision=decision, reason="候选回放与研究选版已核验。")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, AssertionError, sqlite3.Error, latent_api.RouteError) as error:
        LOG.exception("Sealed candidate replay recovery failed for %s", pending["round_id"])
        result.update(status="blocked" if attempts >= 3 else "pending", reason=str(error))
    with latent_api._submission():
        _save(_state() | {"candidate_replay": result})
    return result


def _queue(value: dict, entry: dict) -> list[dict]:
    """Keep a bounded summary for the UI. The underlying archived rounds are immutable."""
    key = entry["round_id"]
    record = {k: entry.get(k) for k in ("round_id", "status", "through", "reason", "observed_sessions")}
    release = entry.get("release") or {}
    if release:
        record.update(status=release["state"], reason=release.get("reason") or record["reason"],
                      publication_id=release.get("publication_id"))
    return [record, *[r for r in value.get("queue", []) if r["round_id"] != key]][:20]


def _duplicate_of(sealed: dict, active: dict, previous: dict) -> str | None:
    """Compare verified development scores and fills. Never use prospective performance."""
    from . import evolution_guard, evolution_review, expert_full_rag_round, expert_lifecycle

    if not sealed.get("selection_policy"):
        return None
    selected = sealed["selected"]
    incumbent = sealed["incumbent"]
    if (active["package_id"], active["revision"]) != (
            incumbent.get("strategy_package_id"), incumbent.get("strategy_revision")):
        return None
    lookback = []
    if active["manifest"].get("candidate_receipt"):
        lookback.append(active["manifest"]["run_id"])
    if (previous.get("release") or {}).get("state") in {"not_replaced", "duplicate", "evidence_incomplete"}:
        lookback.append(previous["round_id"])
    for key in dict.fromkeys(lookback):
        if key == sealed["run_id"]:
            continue
        old = expert_full_rag_round.load(key)
        if key != active["manifest"]["run_id"] and (old["incumbent"] != incumbent
                or old.get("selection_policy") != sealed.get("selection_policy")):
            continue
        prior = old["selected"]
        if (any(selected.get(k) != prior.get(k) for k in ("params", "source_run_id", "scores_sha256", "rotation"))
                or expert_lifecycle.development_basis(sealed) != expert_lifecycle.development_basis(old)):
            continue
        comparison = evolution_guard.compare(sealed, old, prior, evolution_review._ledger(sealed, selected),
                                              evolution_review._ledger(old, prior))
        if comparison["status"] == "equivalent":
            return key
    return None


def _checkpoint_terminal(current: dict, target: str) -> None:
    """Persist an obsolete pair before starting a new independent window."""
    from .expert_lifecycle import _refresh_market_views

    invalidated = current["status"] == "invalidated"
    if invalidated:
        folder = artifact_run_dir(current["round_id"], create=False)
        write_json(folder / "reports" / "expert_full_rag_interrupted.json", current)
    elif not current["release"].get("superseded"):
        _refresh_market_views("production")
    with latent_api._submission():
        live = _state()
        _save(live | {"rag_round": current, "state": "invalidated" if invalidated else "decided",
                      "queue": _queue(live, current), "rag_day": target, "rag_fingerprint": None,
                      "failed_day": None, "failed_key": None, "retry_key": None, "attempts": 0,
                      "retry_at": None, "message": current["reason"]})


def _check_incumbent(previous: dict, target: str) -> bool:
    """Check the exact frozen revision before any new observation, even on A→B→A."""
    from my_strategy.model_registry import strategy_lifecycle
    from . import expert_full_rag_round

    active = strategy_lifecycle.resolve("production")
    if not active and not previous.get("incumbent_id"):
        return False  # legacy installation, no strategy aliases
    incumbent = expert_full_rag_round.load(previous["round_id"])["incumbent"]
    previous.update(incumbent_id=incumbent.get("strategy_package_id"),
                    incumbent_revision=incumbent.get("strategy_revision"))
    if active and (active["package_id"], active["revision"]) == (
            previous["incumbent_id"], previous["incumbent_revision"]):
        return False
    if committed := strategy_lifecycle.committed_publication(previous["round_id"]):
        prior = previous | {"status": "completed", "release": committed,
                            "through": (committed.get("comparison") or {}).get("end", previous.get("through")),
                            "observed_sessions": previous.get("confirmation_sessions"),
                            "next_session": None, "reason": "已从生产发布事件恢复本轮结果。"}
    else:
        prior = previous | {"status": "invalidated", "next_session": None, "release": None,
                            "reason": "生产策略包或修订号已变化，本轮已归档，等待重新封存。"}
    _checkpoint_terminal(prior, target)
    return True


def _training_batch(value: dict) -> str | None:
    """A new close changes the live index, not the training pair's frozen development data."""
    if value.get("training_enabled"):
        from . import expert_retraining

        training = expert_retraining._read()
        if training.get("state") == "completed" and training.get("snapshot_id") and training.get("source_pair"):
            return stable_hash({"snapshot": training["snapshot_id"], "pair": training["source_pair"]})
    return None


def _same_direct_round(value: dict, target: str, fingerprint: str, batch: str | None) -> bool:
    if batch and value.get("rag_batch"):
        return value["rag_batch"] == batch
    return value.get("rag_day") == target and value.get("rag_fingerprint") == fingerprint


def _bootstrap_consumed(batch: str | None) -> bool:
    """The explicit first takeover owns the training batch available at enable time."""
    from . import direct_release

    latest = direct_release._latest() or {}
    return bool(latest.get("bootstrap") and (latest["status"] in {"pending", "blocked"}
                                             or batch and batch == latest.get("bootstrap_batch")))


def _direct_due(value: dict, target: str, fingerprint: str, same_failure: bool) -> bool:
    """Consume each eligible close once, independently of earlier observations."""
    from .expert_full_rag_auto import training_wait

    batch = _training_batch(value)
    if _bootstrap_consumed(batch):
        return False
    retry = value.get("retry_key")
    if retry and retry == _retry_key(value, target, fingerprint, publication=False):
        if not value.get("retry_at") or time.time() < value["retry_at"]:
            return False
    elif same_failure and value.get("failed_day") == target and value.get("failed_key") == fingerprint:
        return False
    if _same_direct_round(value, target, fingerprint, batch):
        pending = value.get("candidate_replay") or {}
        return bool(pending.get("direct") and _candidate_replay_due(value, target, fingerprint))
    if reason := training_wait(target, value["training_enabled"]):
        _wait_for_training(value, reason)
        return False
    return True


def _direct_round(value: dict, target: str, fingerprint: str) -> bool:
    """Register the sealed winner without moving either alias. Only enqueue a verified replay."""
    from . import direct_release, expert_full_rag_auto as auto, expert_full_rag_round as rounds, expert_lifecycle

    pending = value.get("candidate_replay") or {}
    batch = _training_batch(value)
    if _bootstrap_consumed(batch):
        return True
    retry = _same_direct_round(value, target, fingerprint, batch)
    if retry:
        if not pending.get("direct") or not _candidate_replay_due(value, target, fingerprint):
            return True
        sealed = rounds.load(pending["round_id"])
    else:
        build = value.get("rag_build") or {}
        if not build.get("direct") or build.get("day") != target or build.get("fingerprint") != fingerprint:
            build = {"round_id": make_run_id("expert-full-rag-round", target), "day": target,
                     "fingerprint": fingerprint, "direct": True}
        with latent_api._submission():
            if reason := auto.training_wait(target, value["training_enabled"]):
                _wait_for_training(_state(), reason)
                return True
            _save(_state() | {"rag_build": build, "state": "preparing", "message": "正在按七项开发指标评选研究最优。"})
        try:
            sealed = auto.prepare(build["round_id"], target, direct=True)
        except auto.TrainingPending as error:
            with latent_api._submission():
                _wait_for_training(_state(), str(error))
            return True
    if sealed.get("ranking_policy") != rounds.DIRECT_RANKING:
        raise ValueError("仅允许新自动轮次的封存开发第一名进入交接。")
    run_id = sealed["run_id"]
    current = auto.selection_summary(sealed) | {"status": "completed", "ranking_policy": rounds.DIRECT_RANKING}
    registered = expert_lifecycle.register_round(run_id, select_research=False)
    attempts = pending["attempts"] + 1 if retry and pending["target"] == target else 1
    candidate = {"round_id": run_id, "target": target, "fingerprint": fingerprint, "direct": True,
                 "package_id": registered["candidates"][0]["package_id"], "attempts": attempts}
    try:
        if retry:
            auto._prepare_rehearsal(sealed, target)
        model = expert_lifecycle.resolve_package_backtest(candidate["package_id"])
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, AssertionError, sqlite3.Error, latent_api.RouteError) as error:
        LOG.exception("Direct winner replay verification failed for %s", run_id)
        blocked = attempts >= MAX_ATTEMPTS
        candidate.update(status="blocked" if blocked else "pending", reason=str(error), last_attempt=time.time())
        release = {"state": "replay_blocked" if blocked else "replay_pending", "reason": str(error)}
        phase = "rag_blocked" if blocked else "retrying"
    else:
        # An interrupted worker reopens the same build. The queue is idempotent by round.
        candidate.update(status="completed", last_attempt=time.time(), model_id=model["model_id"])
        if batch != _training_batch(_state()):
            with latent_api._submission():
                _wait_for_training(_state() | {"rag_build": None}, "重训批次已更新，等待新批次重新评选。")
            return True
        release = direct_release.enqueue(run_id)
        phase = "decided" if release["state"] == "unchanged" else "waiting_publication"
    current.update(release=release, reason=release.get("reason") or "本轮研究最优已核验。")
    with latent_api._submission():
        live = _state()
        previous = live.get("rag_round") or {}
        if previous.get("round_id") and previous["round_id"] != run_id:
            live["queue"] = _queue(live, previous)
        _save(live | {"rag_round": current, "candidate_replay": candidate, "rag_build": None,
                      "rag_day": target, "rag_fingerprint": fingerprint, "rag_batch": batch, "queue": _queue(live, current),
                      "state": phase, "message": current["reason"], "rag_replay_pending": None,
                      "retry_key": None, "attempts": 0, "retry_at": None, "failed_day": None,
                      "failed_key": None, "failed_inputs": None})
        return live["pending_date"] == target


def _run_rag_step(value: dict, target: str) -> bool:
    """Route automated rounds through the configured publication policy."""
    from . import direct_release, expert_full_rag_auto as auto

    fingerprint = auto.evidence_key(target)
    if not fingerprint:
        return True
    if direct_release.enabled():
        return _direct_round(value, target, fingerprint)
    previous = dict(value.get("rag_round") or {})
    if _new_round(value, target, fingerprint):
        build = value.get("rag_build") or {}
        if build.get("day") != target or build.get("fingerprint") != fingerprint:
            build = {"round_id": make_run_id("expert-full-rag-round", target), "day": target,
                     "fingerprint": fingerprint}
        with latent_api._submission():
            if reason := auto.training_wait(target, value["training_enabled"]):
                _wait_for_training(_state(), reason)
                return True
            _save(_state() | {"rag_build": build, "state": "preparing", "message": "正在使用冻结专家优化全量 RAG 候选。"})
        from . import production_backtest

        replay_round = value.get("replay_round_id") or previous.get("round_id")
        if previous:
            replay_round = production_backtest.current_model().get("round_id", replay_round)
        try:
            sealed = auto.prepare(build["round_id"], build["day"])
        except auto.TrainingPending as error:
            with latent_api._submission():
                _wait_for_training(_state(), str(error))
            return True
        from my_strategy.model_registry import strategy_lifecycle

        if direct_release.enabled():
            return True
        active = strategy_lifecycle.resolve("production")
        duplicate = None
        if active:
            from .expert_lifecycle import register_round

            duplicate = _duplicate_of(sealed, active, previous)
            registered = register_round(sealed["run_id"])
            decision = registered["decision"]
            candidate_replay = {"round_id": sealed["run_id"], "target": target, "fingerprint": fingerprint,
                                "attempts": 1, "last_attempt": time.time(),
                                "status": "pending" if decision["state"] in {"replay_pending", "comparison_pending"} else "completed",
                                "reason": decision.get("reason", ""), "decision": decision,
                                "package_id": registered["candidates"][0]["package_id"],
                                "model_id": registered.get("backtest_model_id")}
        else:
            candidate_replay = None
        previous = auto.selection_summary(sealed) | {"status": "waiting"}
        if duplicate:
            reason = "已核验评分、参数和开发执行记录等价，不重复进入独立确认。"
            previous.update(status="completed", reason=reason, observed_sessions=0,
                            incumbent_id=active["package_id"], incumbent_revision=active["revision"],
                            source_pair={f"{name}_run_id": sealed[name]["source_run_id"] for name in ("standard", "trend")},
                            release={"state": "duplicate", "reason": reason, "duplicate_of": duplicate})
        with latent_api._submission():
            saved = _state() | {"rag_round": previous, "rag_build": None, "replay_round_id": replay_round,
                                "candidate_replay": candidate_replay}
            if duplicate:
                saved.update(state="decided", message=reason, queue=_queue(saved, previous),
                             rag_day=target, rag_fingerprint=fingerprint, retry_key=None, retry_at=None, attempts=0,
                             failed_day=None, failed_key=None)
            _save(saved)
        if duplicate:
            return True

    prior_release = previous.get("release") or {}
    awaiting_release = prior_release.get("state") in WAITING_RELEASE
    if ((not prior_release or awaiting_release) and _check_incumbent(previous, target)):
        return True
    _prepare(target)
    _retry_candidate_replay(_state(), target, fingerprint)
    replay_pending = None
    try:
        # A tail-only retry must not reconsider a completed publication against its own new alias.
        result = previous if previous.get("status") == "completed" else auto.advance(previous["round_id"], target)
    finally:
        refresh = refresh_replay(target, prepared=True)
        if refresh["status"] in {"failed", "partial"}:
            replay_pending = target
    if result.get("policy_changed"):
        _checkpoint_terminal(previous | {"status": "invalidated", "reason": result["reason"],
                                      "policy_changed": True, "next_session": None}, target)
        return True
    allowed = {"status", "first_session", "through", "confirmation_sessions", "observed_sessions",
               "sessions", "next_session", "reason", "report_url", "missed_session", "calendar_warning"}
    observed = {key: val for key, val in result.items() if key in allowed}
    current = previous | observed
    if result.get("missed_session"):
        folder = artifact_run_dir(previous["round_id"], create=False)
        write_json(folder / "reports" / "expert_full_rag_interrupted.json", current)
    if result["status"] == "completed" and (not prior_release or awaiting_release):
        # Completion consumes the old confirmation, not a newly trained pair that
        # arrived while it was locked. The next scheduler tick can start its search.
        if value.get("training_enabled"):
            from . import expert_full_rag_round, expert_retraining

            training = expert_retraining._read()
            if training.get("state") == "completed" and training.get("source_pair"):
                request = expert_full_rag_round.load(previous["round_id"])["request"]
                if any(request.get(key) != source for key, source in training["source_pair"].items()):
                    fingerprint = None
        release = auto.consider(previous["round_id"], enabled=_rag_promotion_enabled)
        current["release"] = {**release, "state": release.get("state") or release.get("decision")}
        current["reason"] = release.get("reason") or ""
        if current["release"]["state"] == "incumbent_changed":
            _checkpoint_terminal(current | {"status": "invalidated", "release": None,
                                 "reason": "生产交接前现任版本已变化，需重新封存。"}, target)
            return True
    with latent_api._submission():
        live = _state()
        phase = {"waiting": "waiting_confirmation", "collecting": "confirming",
                 "completed": "decided", "blocked": "rag_blocked"}[result["status"]]
        progress = {"rag_round": current, "state": phase, "rag_replay_pending": replay_pending, "rag_replay": refresh,
                    "retry_key": None, "attempts": 0, "retry_at": None,
                    "failed_day": None, "failed_key": None,
                    "failed_inputs": stable_hash(expert_tail_replay.input_revision()) if replay_pending else None,
                    "message": current.get("reason") or "已更新全量 RAG 确认状态。"}
        outcome = (current.get("release") or {}).get("state")
        if outcome in WAITING_RELEASE:
            progress["state"] = "waiting_publication"
            if outcome == "preflight_pending":
                progress.update(_retry_state(live, target, auto.evidence_key(target), publication=True))
        elif outcome or current.get("missed_session"):
            progress["queue"] = _queue(live, current)
        if result["status"] != "blocked" or result.get("missed_session"):
            progress.update(rag_day=target, rag_fingerprint=fingerprint)
        _save(live | progress)
        return live["pending_date"] == target


def _run() -> None:
    from . import expert_api

    try:
        while (value := _state())["enabled"]:
            target = value["pending_date"]
            if value["rag_round_enabled"]:
                if _run_rag_step(value, target):
                    return
                continue
            base = _prepare(target)
            fingerprint = _fingerprint(target)
            if fingerprint is None:
                raise ValueError("联合优化提交前冻结评分来源已失效。")
            if fingerprint == value.get("fingerprint") and value.get("job_id"):
                with latent_api._submission():
                    latest = _state()
                    if latest["pending_date"] == target:
                        _save(latest | {"worker": None, "state": "submitted"})
                        return
                continue
            if not _state()["enabled"]:
                return
            # New evidence opens a reproducible new set of suggestions.
            seed = 42 if not value.get("fingerprint") else int(fingerprint[:8], 16) & (2**31 - 1)
            try:
                job = expert_api._submit_bayesian({"search_kind": JOINT, "source_run_id": base["source_run_id"],
                                                  "end": target, "seed": seed})
            except latent_api.RouteError as error:
                if error.code != "job_in_progress":
                    raise
                with latent_api._submission():
                    _save(_state() | {"state": "waiting", "message": "现有优化任务完成后将自动提交本轮进化。"})
                time.sleep(15)
                continue
            with latent_api._submission():
                updated = _state() | {"job_id": job["job_id"], "submitted_date": target, "fingerprint": fingerprint,
                                      "failed_day": None, "failed_inputs": None, "failed_key": None,
                                      "state": "submitted", "message": "联合进化已提交。"}
                if updated["pending_date"] == target:
                    _save(updated | {"worker": None})
                    return
                _save(updated)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, AssertionError, sqlite3.Error, latent_api.RouteError) as error:
        LOG.exception("Automatic expert evolution did not submit")
        with latent_api._submission():
            failed = _state() | {"state": "failed", "message": str(error), "failed_day": target,
                                 "retry_key": None, "retry_at": None, "attempts": 0,
                                 "failed_inputs": stable_hash(expert_tail_replay.input_revision())}
            if failed.get("rag_round_enabled"):
                from .expert_full_rag_auto import evidence_key

                failed["failed_key"] = evidence_key(target)
                if (isinstance(error, (OSError, sqlite3.OperationalError, TimeoutError))
                        or isinstance(error, latent_api.RouteError) and error.status >= 500):
                    live = _state()
                    publication = ((live.get("rag_round") or {}).get("release") or {}).get("state") == "preflight_pending"
                    failed.update(_retry_state(live, target, failed["failed_key"], publication=publication))
                    if failed["retry_at"]:
                        failed["state"] = "retrying"
            _save(failed)
    finally:
        with latent_api._submission():
            current = _state()
            if (current.get("worker") or {}).get("pid") == os.getpid():
                _save(current | {"worker": None})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--worker", action="store_true")
    action.add_argument("--initialize-rag-round")
    action.add_argument("--prepare-rotation", metavar="RESEARCH_VIEW_ID")
    action.add_argument("--prioritize-rotation", metavar="ROUND_ID")
    args = parser.parse_args()
    from my_strategy.cli import require_legacy_command

    require_legacy_command()
    if args.worker:
        _run()
    elif args.prepare_rotation:
        from .v2_rotation_candidate import prepare
        prepare(args.prepare_rotation)
    elif args.prioritize_rotation:
        import json
        print(json.dumps(prioritize_rotation(args.prioritize_rotation), ensure_ascii=False))
    else:
        import json

        print(json.dumps(initialize_rag_round(args.initialize_rag_round), ensure_ascii=False))
