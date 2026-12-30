"""Read-only, development-only bridge for the portfolio research page."""

from __future__ import annotations

import json
import logging
from math import isclose, isfinite
import re

import pandas as pd

from . import allocation_inputs, latent_api, v2_center

_LOG = logging.getLogger(__name__)
_INVALID = (OSError, KeyError, TypeError, ValueError, RuntimeError, latent_api.RouteError)


def _attribution(evolution: dict) -> dict:
    """Use matching development evidence only. An invalid latest receipt cannot masquerade as current."""
    for folder in sorted(latent_api.RUNS.glob("*-allocation-attribution-*"), reverse=True):
        if not (folder / "status.json").exists():
            continue
        _, row, _ = allocation_inputs.completed(folder.name, "allocation-attribution")
        if evolution and row["development_id"] != evolution["development_id"]:
            continue
        _, source, digest = allocation_inputs.completed(row["development_id"], "trend-development")
        if (digest != row["development_sha256"] or row["round_id"] != source["round_id"]
                or evolution.get("development_sha256", digest) != digest):
            raise ValueError("开发来源或研究轮次不匹配。")
        if evolution and (row["start"], row["end"]) != (evolution["start"], evolution["end"]):
            raise ValueError("研究区间不一致。")
        if not all(isinstance(row[key], dict) for key in ("arms", "decay")) or not isinstance(row["periods"], list):
            raise ValueError("归因记录不完整。")
        result = {key: row[key] for key in (
            "run_id", "development_id", "start", "end", "sessions", "rebalance_count",
            "changed_count", "replaced_slots", "total_slots", "arms", "decay", "periods", "risks",
        )}
        json.dumps(result, allow_nan=False)
        return result
    return {}


def _settlements(daily: pd.DataFrame, positions: pd.DataFrame, trades: pd.DataFrame) -> dict:
    """Reconcile each close including positions liquidated at the open and all fees already in cash flow."""
    days = daily.date.tolist()
    if not days or days != sorted(set(days)) or not set(positions.date).union(trades.date).issubset(days):
        raise ValueError("持仓日期与开发日历不一致。")
    marks = {}
    for row in positions.itertuples(index=False):
        stocks = marks.setdefault(row.date, {})
        if row.stock in stocks or not isfinite(row.market_value):
            raise ValueError("持仓缺少估值或重复。")
        stocks[row.stock] = row
    fills = {}
    for row in trades.itertuples(index=False):
        stocks = fills.setdefault(row.date, {})
        if row.symbol in stocks or row.signal_date >= row.date:
            raise ValueError("重复成交或成交时点无效。")
        stocks[row.symbol] = row

    result, previous = {}, {}
    equity = daily.equity.iloc[0]
    for day in daily.itertuples(index=False):
        current, executed = marks.get(day.date, {}), fills.get(day.date, {})
        entries = []
        for stock in sorted(previous.keys() | current.keys() | executed.keys()):
            before, after, trade = previous.get(stock), current.get(stock), executed.get(stock)
            pnl = (after.market_value if after else 0) - (before.market_value if before else 0)
            entry = {"stock": stock, "shares": after.shares if after else 0,
                     "mark_date": after.mark_date if after else None}
            if trade:
                pnl += trade.cash_flow
                entry.update(signal_date=trade.signal_date, price=trade.price, fee=trade.fee,
                             quantity=trade.position_after - trade.position_before)
            entries.append(dict(entry, pnl=pnl))
        if not isclose(sum(r["pnl"] for r in entries), day.equity - equity, rel_tol=0, abs_tol=1e-6):
            raise ValueError("逐股收盘损益与组合权益变化不符。")
        result[day.date] = entries
        previous, equity = current, day.equity
    return {d: result[d] for d in days[-30:]}


def _ledger(evolution: dict) -> dict:
    """Use only the selected, default-start, double-cost development ledger."""
    run_id, ref = evolution["run_id"], evolution["proof"]
    root, study, _ = allocation_inputs.completed(run_id, "allocation-study")
    key = evolution["selected"]["id"]
    if (study["development_id"] != evolution["development_id"] or study["selected"]["id"] != key
            or not re.fullmatch(r"[A-Za-z0-9]+", key) or ref["name"] != f"{key}_00_double_events"
            or study["proof"]["sha256"] != ref["sha256"]):
        raise ValueError("持仓账本与选优版本不符。")
    name = ref["name"]
    record = latent_api._read(v2_center._verified(root, f"reports/{name}.json", ref["sha256"]))
    if record["id"] != key or record["offset"] != 0 or record["cost"] != "double":
        raise ValueError("持仓账本口径不符。")
    frames = []
    for table in ("daily", "positions", "trades"):
        filename = f"backtests/{allocation_inputs.DEV[-1]}/{name}/{table}.parquet"
        frame = pd.read_parquet(v2_center._verified(root, filename, record["files"][filename]))
        if not frame.run_id.eq(run_id).all():
            raise ValueError("持仓记录跨运行版本。")
        frames.append(frame)
    if frames[0].empty or frames[0].date.iloc[-1] != evolution["end"]:
        raise ValueError("持仓日期与开发区间不符。")
    return _settlements(*frames)


def overview() -> dict:
    """Read completed artifacts only. Either section can remain available during a refresh."""
    from . import allocation_evolution

    warnings = []
    try:
        evolution = allocation_evolution.dashboard()
        if not isinstance(evolution, dict):
            raise ValueError("选优摘要无效。")
        if evolution:
            if evolution.get("development_only") is not True or not evolution.get("development_id"):
                raise ValueError("选优结果未标记开发轮次。")
            if evolution.get("proof"):
                evolution = dict(evolution, settlements=_ledger(evolution))
            json.dumps(evolution, allow_nan=False)
    except _INVALID:
        _LOG.warning("组合选优记录核验失败", exc_info=True)
        evolution = {}
        warnings.append("选优记录未通过校验，已隐藏模拟持仓和进化记录。")
    try:
        attribution = _attribution(evolution)
    except _INVALID:
        _LOG.warning("组合归因记录核验失败", exc_info=True)
        attribution = {}
        warnings.append("归因报告尚未完成或来源未通过校验，已隐藏未核验的数据。")
    return {"evolution": evolution, "attribution": attribution, "warnings": warnings}
