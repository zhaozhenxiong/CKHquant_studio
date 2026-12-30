"""Opt in to the round winner for the local simulated close account."""
from __future__ import annotations

import argparse
from datetime import datetime, time
from hashlib import sha256
import json
import logging
from pathlib import Path
import sqlite3

from my_strategy.model_registry.registry import default_registry, read_only_registry
from my_strategy.model_registry import strategy_lifecycle as lifecycle

LOG = logging.getLogger(__name__)


def _latest() -> dict | None:
    with read_only_registry():
        registry = default_registry()
        if not registry.path.is_file():
            return None
        from my_strategy.model_registry import direct_policy
        return direct_policy.latest(registry)


def enabled() -> bool:
    return _latest() is not None


def _switches() -> dict:
    from . import expert_joint_evolution as evolution

    return evolution.promotion_policy(evolution._state())


def enqueue(round_id: str) -> dict:
    """Accept only a validated, sealed automatic round. No account writes here."""
    from . import expert_full_rag_round as rounds
    from my_strategy.model_registry import direct_policy

    record = rounds.load(round_id)
    if record.get("ranking_policy") != rounds.DIRECT_RANKING or "priority_rotation" in record:
        raise ValueError("只接收按本轮统一规则评选的自动研究第一名。")
    registry = default_registry()
    with registry._connect() as conn:
        rows = conn.execute("""select package_id from strategy_packages
            where json_extract(manifest_json,'$.run_id')=?""", (round_id,)).fetchall()
        matches = []
        for row in rows:
            manifest = lifecycle._package(conn, row[0])
            if manifest.get("candidate_receipt") == record["development"]["candidates"][0]:
                matches.append(row[0])
        if len(matches) != 1:
            raise ValueError("登记的第一名策略包缺失或不唯一。")
        eid = direct_policy.development_id(conn, matches[0])
    return direct_policy.queue(registry, matches[0], eid)


def context(*, report: dict | None = None, history: bool = False) -> dict:
    """Read the queue separately from the currently effective package."""
    from my_strategy.model_registry import direct_policy
    from . import direct_observation

    with read_only_registry():
        registry = default_registry()
        if not registry.path.is_file():
            return {"enabled": False}
        result = direct_policy.status(registry, history=history)
        if not result["enabled"]:
            return result
        switches = _switches()
        if not switches["enabled"]:
            result.update(state="paused", reason="，".join(switches["disabled_reasons"]))
        if history:
            result["observation"] = direct_observation.summary(report or {}, result["events"])
        return result


def _before_open(day: str, now: datetime | None = None) -> bool:
    """Never change the prior close's instructions once the next opening has arrived."""
    from . import data_update

    sessions = data_update.trading_sessions()
    future = sessions[sessions > day]
    if future.empty:
        return False
    opening = datetime.combine(future[0].date(), time(9, 30), tzinfo=data_update.SHANGHAI)
    return (now or datetime.now(data_update.SHANGHAI)) < opening


def _verified_close(day: str) -> str | None:
    """Require the current edition's production check, independent of challenger results."""
    from . import daily_report, market_delivery

    report = daily_report.stage(day)
    delivery = market_delivery.stage(report)
    if (report.get("date") == day and delivery.get("production_ready") is True
            and delivery.get("run_id") == report.get("run_id")):
        return report["run_id"]
    return None


def _candidate_evidence(row: dict, day: str) -> dict | None:
    """Track a repaired replay independently of a reissued production close."""
    from . import expert_joint_evolution as evolution, full_rag_replay_tail as tail, production_backtest

    item = evolution._state().get("candidate_replay") or {}
    if (item.get("package_id"), item.get("round_id")) != (row["package_id"], row["round_id"]):
        return None
    for report in production_backtest._rehearsals():
        if report["round_id"] != row["round_id"] or production_backtest._rehearsal_id(report) != item.get("model_id"):
            continue
        head = production_backtest.latent_api._run_folder(report["run_id"]) / tail.HEAD
        if not head.is_file():
            return None
        # This is a wake-up signal only. The preflight still checks every file and calendar date.
        return next((part for part in production_backtest.latent_api._read(head).get("items", [])
                     if day in part.get("dates", [])), None)
    return None


def _retry_key(row: dict, day: str, verified: str) -> str | None:
    """Only a relevant change can wake a stopped handover, never a report rewrite or restart."""
    from my_strategy.core.run_context import stable_hash
    from . import daily_report, full_rag_replay_tail, production_preflight

    entry = next((e for e in daily_report._catalog() if e["date"] == day), None)
    if not entry or entry["run_id"] != verified:
        return None
    report = daily_report._load_core(entry)
    source = report["source"]
    return stable_hash(dict(day=day, inputs=source["inputs"], evidence=source["evidence"],
                            ledger=source["ledger_run_id"], replay=_candidate_evidence(row, day),
                            checks=[sha256(Path(m.__file__).read_bytes()).hexdigest()
                                    for m in (full_rag_replay_tail, production_preflight)]))


def process() -> dict:
    """Resume after the verified close. Never publish on an outstanding data gap."""
    from my_strategy.model_registry import direct_policy
    from . import (daily_report, expert_lifecycle, latent_api, market_update, production_preflight,
                   data_update)

    row = _latest()
    if not row or row["status"] not in ("pending", "blocked"):
        return {"state": "idle"}
    if not _switches()["enabled"]:
        return {"state": "paused"}
    day = data_update.latest_complete_session()
    verified = _verified_close(day)
    if not _before_open(day) or not verified:
        return {"state": "pending", "reason": f"等待 {day} 正式账户与市场评分核验。"}
    key = _retry_key(row, day, verified) if row["status"] == "blocked" else None
    if not direct_policy.due(row, day, key):
        return {"state": "blocked", "reason": row["reason"]}
    registry = default_registry()
    try:
        current = lifecycle.resolve(registry=registry)
        if (current["package_id"], current["revision"]) != (row["expected_package_id"], row["expected_revision"]):
            raise ValueError("交接起点已变化，停止发布该轮。")
        prepared = expert_lifecycle._preflight(row["package_id"], current, minimum_day=day)
        with market_update.pipeline_lock(), daily_report._lock(daily_report.ROOT / "publish.lock"), latent_api._submission():
            if not _switches()["enabled"]:
                return {"state": "paused"}
            if prepared["previous_run_id"] != verified or _verified_close(day) != verified:
                return {"state": "pending", "reason": "交接期间收盘报告已变化，等待新版本完成核验。"}
            production_preflight.validate(prepared)
            if not _before_open(prepared["day"]):
                return {"state": "pending", "reason": "开盘已到，等待下次日结交接。"}
            result = direct_policy.publish(registry, row, prepared)
    except market_update.UpdateInProgress:
        return {"state": "pending", "reason": "等待收盘任务释放写入锁。"}
    except expert_lifecycle._PREFLIGHT_ERRORS as error:
        LOG.warning("Winner handover %s: %s", row["round_id"], error)
        key = _retry_key(row, day, verified)
        if key is None:
            return {"state": "pending", "reason": "交接期间收盘报告已变化，等待新版本完成核验。"}
        transient = isinstance(error, (OSError, sqlite3.OperationalError, RuntimeError))
        return direct_policy.block(registry, row, day, str(error), key, transient=transient)
    if result["state"] == "activated":
        expert_lifecycle._refresh_market_views("production")
    return result


def main() -> None:
    from my_strategy.model_registry import direct_policy
    from . import expert_full_rag_round, expert_lifecycle, expert_joint_evolution as evolution

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enable", action="store_true")
    parser.add_argument("--expected-production")
    parser.add_argument("--expected-research")
    args = parser.parse_args()
    if args.enable:
        if not args.expected_production or not args.expected_research:
            parser.error("须同时指定两个待核验版本。")
        registry = default_registry()
        target = lifecycle.resolve("research_best", registry)
        if not target or target["package_id"] != args.expected_research:
            parser.error("研究最优已变化。")
        expert_full_rag_round.load(target["run_id"])
        expert_lifecycle.resolve_package_backtest(target["package_id"], registry)
        result = direct_policy.enable(registry, args.expected_production, args.expected_research,
                                      registry.path.parent / "direct_backups",
                                      bootstrap_batch=evolution._training_batch(evolution._state()))
    else:
        result = context(history=True)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
