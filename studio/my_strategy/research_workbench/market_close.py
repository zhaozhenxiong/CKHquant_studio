"""Resolve published close accounts separately from their underlying replay packages."""

from __future__ import annotations

import logging
import sqlite3

import pandas as pd

from my_strategy.model_registry import strategy_lifecycle
from my_strategy.model_registry.registry import read_only_registry
from . import daily_report, latent_api, production_backtest_visuals as visuals

LOG = logging.getLogger(__name__)


def _check_source(report: dict, role: str, account: dict, source) -> None:
    """Bind a role to its actual arm. A native incumbent can live in a research replay."""
    inputs = report["source"]
    versions = inputs["versions"]
    version = versions[role]
    arm = account["arm"]
    settings = source.report["settings"]
    if (report["date"] != account["as_of"] or report["date"] != settings["end"]
            or inputs["date"] != report["date"] or inputs.get("only_role", role) != role
            or account["ledger_run_id"] != source.run_id or source.cost != account["cost"]
            or settings["model_id"] != source.model_id or settings["cost"] != source.cost
            or settings["symbols"] or arm not in source.accounts or not account["model_id"]
            or not version["package_id"] or not version["revision"]
            or (account["package_id"], account["lifecycle_revision"]) != (version["package_id"], version["revision"])):
        raise ValueError("日结账本、账户日期或策略修订不一致。")
    owner = settings.get("selection")
    if owner and (owner not in versions or settings.get("package_id") != versions[owner]["package_id"]
                  or settings.get("lifecycle_revision") != versions[owner]["revision"]):
        raise ValueError("承载账本与日报登记版本不一致。")
    if arm == "baseline":
        if (role != "production" or owner not in (None, "research_best")
                or (inputs.get("native_model_id") or inputs["model_id"]) != source.model_id
                or ("ledger_run_ids" in inputs and not inputs.get("native_baseline"))):
            raise ValueError("生产基线与日结来源不一致。")
    elif (arm != "candidate" or account["model_id"] != source.model_id
          or account["package_id"] != settings.get("package_id")):
        raise ValueError("日结策略包与回放版本不一致。")


def resolve(options: dict):
    """Return a verified close, or no match for installations predating daily reporting.

    Explicit close identities never follow a moved alias. The latest view requires
    a live package/revision match. Historical dates prefer their own published edition.
    """
    role, pin, selected = options["selection"], options.get("close_run"), options.get("date")
    try:
        catalog = daily_report._catalog()
        if pin:
            entry = next((item for item in catalog if item["run_id"] == pin), None)
            if not entry:
                raise latent_api.RouteError(404, "unknown_market_close", "未找到指定的日结报告。")
        elif not catalog:
            return None
        else:
            entry = next((item for item in catalog if item["date"] == selected), catalog[0])
        report = daily_report._load_core(entry)
        historical = bool((selected and selected < catalog[0]["date"]) or entry["run_id"] != catalog[0]["run_id"])
        account = report["accounts"][role]
        if account["status"] != "ready":
            raise ValueError(account.get("message") or "该账户尚未完成日结。")
        if not pin and not historical:
            with read_only_registry():
                active = strategy_lifecycle.resolve(role)
            if not active or (active["package_id"], active["revision"]) != (
                    account["package_id"], account["lifecycle_revision"]):
                raise ValueError("策略包或修订已变化，等待新版本日结。")
        for key, expected in (("run", account["ledger_run_id"]), ("account", account["arm"]),
                              ("package_id", account["package_id"]), ("cost", account["cost"]),
                              ("model_id", account["model_id"])):
            if options.get(key) and options[key] != expected:
                msg = ("所选成本与日报不一致，请在回测中比较不同费用。" if key == "cost"
                       else "请求的账户或策略与日结不一致，请重新选择来源。")
                if pin:
                    raise latent_api.RouteError(409, "market_close_mismatch", msg)
                raise ValueError(msg)
        ledger = daily_report.role_ledger(report["source"], role)
        if ledger != account["ledger_run_id"]:
            raise ValueError("日报与账户账本编号不一致。")
        source = visuals.open_run(ledger)
        _check_source(report, role, account, source)
        return source, dict(close=account, close_run=report["run_id"], selection=role,
                            lifecycle_revision=account["lifecycle_revision"], historical=historical,
                            next_day=report.get("next_day"), quote_revision=report["source"].get("revision"))
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, latent_api.RouteError) as exc:
        if pin:
            if isinstance(exc, latent_api.RouteError):
                raise
            raise latent_api.RouteError(409, "market_close_unverified", "所选日结账本未通过核验。") from exc
        LOG.warning("Market close unavailable for %s: %s", role, exc)
        return None, {"reason": str(exc) if isinstance(exc, ValueError) and not isinstance(exc, KeyError)
                      else "日结账本暂不可核验，保留独立行情。"}


def decorate(meta: dict, current: dict, requested: str, source) -> None:
    """Keep the account valuation, signal clock and the replay range distinct."""
    account = current["close"]
    day = meta["date"]
    settled = day == account["as_of"]
    continuity = account.get("continuation") or {}
    carried = bool(continuity)
    plan = account.get("plan") if settled and day == (requested or day) else None
    if plan and plan["status"] in {"ready", "hold"} and (
            plan.get("signal_date") != day or not plan.get("execution_date")
            or plan["execution_date"] <= day or plan["execution_date"] != current["next_day"]):
        plan = dict(status="blocked", message="预案日期与日结不一致。")
    meta.update(close_run=current["close_run"], label=account["label"], model_id=account["model_id"],
                package_id=account["package_id"], lifecycle_revision=account["lifecycle_revision"],
                ledger_model_id=source.model_id, ledger_package_id=source.report.get("package_id"),
                accounts=[dict(id=account["arm"], label="生产账户" if current["selection"] == "production" else "研究账户")],
                historical=not settled, archived_close=current["historical"] and settled, continuous=carried,
                valuation_date=day if settled or not carried else None,
                synced=bool(day and day == (requested or day) == meta["signal_date"] and meta["candidate_status"] == "available"),
                plan={key: value for key, value in plan.items() if key != "items"} if plan else None)
    if carried:
        # A simulation for the incoming model cannot identify the previous rebalance of the live portfolio.
        meta.update(last_rebalance=None, handover=continuity["anchor"] == day,
                    execution_package_id=continuity.get("execution_package_id") if settled else None)
    if settled:
        summary = meta["summary"]
        for key in ("cash", "equity", "market_value", "net_return", "fees"):
            summary[key] = account[key]
        summary["positions"] = len(account["positions"])
        summary["stranded_positions"] = sum(bool(p["stranded_delisted"]) for p in account["positions"])
        summary["stranded_value"] = account["stranded_value"]
        summary["active_positions"] = summary["positions"] - summary["stranded_positions"]
        if carried:
            trades = account.get("ledger_entries", account.get("trades"))
            summary.update(orders=len(account["order_records"]) if "order_records" in account
                           else account.get("execution", {}).get("orders"),
                           trades=len(trades) if trades is not None else None)
    elif carried:
        # An ad-hoc replay cannot supply balances for a previously carried portfolio.
        meta.update(summary={}, synced=False, reason="此日没有独立日结，只展示原模型历史评分。")
    elif not meta["reason"] and day:
        meta["reason"] = "所选日期使用历史回放，未引用后来生成的操作预案。"


def _handover_detail(account: dict, table: str, day: str) -> pd.DataFrame:
    """Recover a sealed anchor close only when it reproduces the published holdings and fills."""
    from . import close_portfolio, daily_recap

    carry = account["continuation"]
    base = carry["base"]
    if (carry["settlements"] or carry["anchor"] != day or base["through"] != day
            or base["ledger"] != carry["source_ledger"]):
        raise ValueError("交接日与原始账本不一致。")
    source, reference, _ = daily_recap.verified_anchor(account)
    daily = reference.reset_index()
    if len(daily) < 2:
        raise ValueError("交接前缺少信号交易日。")
    positions = source.read(base["arm"], "positions")
    prior = positions.loc[positions.date.eq(daily.date.iloc[-2])]
    orders = source.read(base["arm"], "orders").loc[lambda r: r.date.eq(day)]
    trades = source.read(base["arm"], "trades").loc[lambda r: r.date.eq(day)]
    names = {t["stock"]: t["name"] for t in account["trades"]}
    fills, _ = close_portfolio._activity(daily, prior, account["positions"], trades, orders, names)
    if len(orders) != account["execution"]["orders"] or fills != account["trades"]:
        raise ValueError("交接日订单或成交与连续账户不一致。")
    return orders if table == "orders" else trades


def detail(meta: dict, account: dict, table: str, day: str):
    """Use sealed instructions and real carried fills only on the date that owned them."""
    if table == "plan":
        plan = meta.get("plan") or {}
        if day != account["as_of"] or plan.get("status") not in {"ready", "hold"}:
            return pd.DataFrame(), "unavailable", plan.get("message") or "所选日期没有可核验的次日预案。"
        rows = [dict(item, shares=item.get("requested_shares"), signal_date=day,
                     execution_date=plan["execution_date"]) for item in account["plan"]["items"]]
        return pd.DataFrame(rows), "available", plan.get("message")
    if table == "positions" and day == account["as_of"]:
        rows = [dict(row, date=day, position_state="stranded_delisted" if row["stranded_delisted"] else "active")
                for row in account["positions"]]
        return pd.DataFrame(rows), "available", None
    if not account.get("continuation"):
        return None
    if table in {"positions", "orders", "trades", "targets"}:
        if day != account["as_of"] or table == "targets":
            return pd.DataFrame(), "unavailable", "连续账户请在对应日结中查看预案和实际模拟成交。"
        if "order_records" not in account and "ledger_entries" not in account:
            try:
                return _handover_detail(account, table, day), "available", "交接日明细已按原账户封存账本核验。"
            except (OSError, ValueError, KeyError, TypeError, latent_api.RouteError) as exc:
                LOG.warning("Cannot verify original settlement on %s: %s", day, exc)
                return pd.DataFrame(), "unavailable", "交接日未能核验原账户账本，未使用接管模型的回测明细。"
        rows = account.get("order_records" if table == "orders" else "ledger_entries")
        if rows is None or any(r.get("date") != day for r in rows):
            return pd.DataFrame(), "unavailable", "当日未保存可核验的连续账户明细。"
        return pd.DataFrame(rows), "available", None
    return None
