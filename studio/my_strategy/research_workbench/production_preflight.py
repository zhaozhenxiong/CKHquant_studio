"""Stage an immutable replay and simulate the handover before changing a live alias."""
from __future__ import annotations

import logging
from math import isfinite
from my_strategy.core.run_context import stable_hash

from . import daily_report, data_update, full_rag_replay_tail, market_update, production_backtest
from . import stock_score_sources

LOG = logging.getLogger(__name__)


def native_archive(active: dict):
    """Recover a native incumbent from its own sealed baseline even after research moved."""
    seen = set()
    for entry in daily_report._catalog():
        try:
            report = daily_report._load_core(entry)
            account = report["accounts"]["production"]
            if (account.get("status") != "ready" or account.get("arm") != "baseline"
                    or account.get("package_id") != active["package_id"]):
                continue
            key = report["source"].get("native_model_id") or report["source"]["model_id"]
            if key in seen:
                continue
            seen.add(key)
            archive = production_backtest._pinned(key, None)
            stock_score_sources._incumbent(active, archive.report["incumbent"])
            return archive
        except market_update._STAGE_ERRORS as exc:
            LOG.warning("Cannot recover baseline from %s: %s", entry.get("run_id"), exc)
    raise ValueError("未找到与该生产包、专家版本和来源一致的已核验基线。")


def ensure_coverage(archive, day: str) -> None:
    if not full_rag_replay_tail.supported(archive):
        raise ValueError("目标策略不具备可持续更新的评分账本。")
    if full_rag_replay_tail.coverage(archive)["end"] < day:
        full_rag_replay_tail.extend(archive, day)
    if full_rag_replay_tail.coverage(archive)["end"] < day:
        raise ValueError("候选回放未覆盖交接日。")


def _preview(model: dict, ledger: str, day: str, previous: dict) -> dict:
    from . import close_portfolio as close, stock_chart_api

    calendar = data_update.trading_sessions().strftime("%Y-%m-%d").tolist()
    idx = calendar.index(day)
    if idx + 1 == len(calendar):
        raise ValueError("等待下一已核验交易日，暂不交接。")
    source, archive = close._open_ledger(ledger, day, None)
    account = close._account(source, archive, "production", day, calendar[idx+1], previous, calendar,
                             stock_chart_api._roster_names(), active=model)
    if (account.get("package_id") != model["package_id"] or account.get("status") != "ready"
            or account["plan"].get("status") not in {"ready", "hold"}
            or account["plan"].get("execution_date") != calendar[idx+1]):
        raise ValueError("目标策略未通过生产账户及下一交易日预案核验。")
    def positions(a):
        return {p["stock"]:p["shares"] for p in a["positions"]}
    if (positions(previous) != positions(account) or any(
            not isfinite(account[k]) or abs(account[k] - previous[k]) > .01 for k in ("cash", "equity"))):
        raise ValueError("交接改变了当日已结算持仓、现金或权益。")
    return account


def prepare(package_id: str, day: str | None = None, *, expected_package_id: str | None = None,
            expected_revision: int | None = None, rollback_origin: dict | None = None) -> dict:
    """Verify both cost ledgers, market view and prior balances. Never publish an alias here."""
    from . import expert_lifecycle

    target = data_update.latest_complete_session()
    if day and day > target:
        raise ValueError("确认日期晚于最新完整交易日。")
    entry = next((item for item in daily_report._catalog() if item["date"] == target), None)
    if not entry:
        raise ValueError("等待当日生产报告发布后交接。")
    report = daily_report._load_core(entry)
    previous = report["accounts"]["production"]
    if previous.get("status") != "ready" or previous.get("as_of") != target:
        raise ValueError("交接日缺少可继承的生产账户。")
    if (expected_package_id is not None and
            (previous["package_id"], previous["lifecycle_revision"]) != (expected_package_id, expected_revision)):
        # A committed activation can fail before its own first report. Restore only
        # the exact outgoing account on the same close, never a stale snapshot.
        if (not rollback_origin or rollback_origin != {
                "day": target, "previous_run_id": report["run_id"], "previous_package_id": package_id,
                "previous_revision": expected_revision - 1}
                or entry["run_id"] != report["run_id"] or previous["package_id"] != package_id
                or previous["lifecycle_revision"] != expected_revision - 1):
            raise ValueError("已发布生产账户与当前策略或修订号不符。")
    active = expert_lifecycle.resolve_package_backtest(package_id)
    if active.get("package_id") != package_id:
        raise ValueError("交接策略包与目标版本不符。")
    native = active.get("kind") == "expert"
    archive = native_archive(active) if native else production_backtest._pinned(active["model_id"], None)
    ensure_coverage(archive, target)
    pinned = {key: archive.metadata[key] for key in ("model_id", "start", "default_cost")}
    if not native:
        pinned.update(package_id=package_id)
    receipts = {cost:market_update._model_ledger(target, {**pinned, "default_cost":cost})
                for cost in ("normal","double")}
    if (any(receipt.get("status") != "completed" or not receipt.get("run_id") for receipt in receipts.values())
            or receipts["normal"]["run_id"] == receipts["double"]["run_id"]):
        raise ValueError("交接需要两份独立核验的常规、双倍成本账本。")
    ledger = receipts[pinned["default_cost"]]["run_id"]
    preview = _preview(active, ledger, target, previous)
    charges = sum((row.get("estimated_fee") or 0.) + (row.get("estimated_slippage") or 0.)
                  for row in preview["plan"]["items"])
    if not isfinite(charges) or charges < 0 or preview["equity"] <= 0:
        raise ValueError("交接费用或权益无效。")
    if (entry != next((item for item in daily_report._catalog() if item["date"] == target), None)
            or data_update.latest_complete_session() != target):
        raise ValueError("交接期间收盘报告已变化，需再次核验。")
    if report["source"].get("inputs") != stable_hash(market_update.input_revision()):
        raise ValueError("生产日报输入已变化，等待收盘重新核验。")
    return dict(day=target, ledger_run_id=ledger, package_id=package_id, model_id=active["model_id"],
                previous_package_id=previous["package_id"], previous_revision=previous["lifecycle_revision"],
                inputs=report["source"]["inputs"],
                previous_run_id=report["run_id"], switch_cost=charges / preview["equity"],
                costs={k:v["run_id"] for k,v in receipts.items()})


def validate(prepared: dict) -> None:
    """Recheck the signed handover source immediately before the registry transaction."""
    target = data_update.latest_complete_session()
    entry = next((e for e in daily_report._catalog() if e["date"] == target), None)
    if (prepared["day"] != target or prepared["inputs"] != stable_hash(market_update.input_revision())
            or not entry or entry["run_id"] != prepared["previous_run_id"]):
        raise ValueError("交接来源已更新，请重新预检。")
    previous = daily_report._load_core(entry)["accounts"]["production"]
    if (previous.get("status") != "ready" or previous["package_id"] != prepared["previous_package_id"]
            or previous["lifecycle_revision"] != prepared["previous_revision"]):
        raise ValueError("交接起点与生产账户不一致。")
