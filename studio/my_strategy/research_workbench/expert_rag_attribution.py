"""Compare actual filled orders and account costs in a frozen RAG rehearsal."""

from collections import Counter
from math import isclose
import re
from urllib.parse import parse_qs

import numpy as np
import pandas as pd

from . import expert_full_rag_confirmation as confirmation, expert_replay, latent_api
from .production_backtest import _rehearsal_id
from .production_backtest_visuals import LedgerSource


_ARMS = ("candidate", "baseline")
_PAGE_SIZE = 50
_SEGMENT = "reconstructed_history"
_ORDER_KEY = ("date", "signal_date", "stock", "side")
_SIDES = {"BUY": "BUY", "ADD": "BUY", "SELL": "SELL", "REDUCE": "SELL"}
_DAILY_FIELDS = ("net_return", "fees", "slippage", "turnover", "orders", "fills")


def _filters(query: str) -> tuple[str, str, int]:
    try:
        values = parse_qs(query, keep_blank_values=True, strict_parsing=True, max_num_fields=3)
        if set(values) - {"date", "symbol", "page"} or any(len(items) != 1 for items in values.values()):
            raise ValueError("Duplicate or unknown comparison filter")
        date = values.get("date", [""])[0]
        symbol = values.get("symbol", [""])[0].upper()
        page = values.get("page", ["1"])[0]
        if date:
            expert_replay._day(date)
        if ((symbol and not re.fullmatch(r"[0-9]{6}(?:\.(?:SH|SZ|BJ))?", symbol))
                or not re.fullmatch(r"[1-9][0-9]{0,5}", page)):
            raise ValueError("Invalid symbol or page")
        return date, symbol, int(page)
    except ValueError as error:
        raise latent_api.RouteError(400, "invalid_rag_attribution_filter", "日期、股票代码或页码无效。") from error


def _number(value) -> float | None:
    return float(value) if pd.notna(value) and np.isfinite(float(value)) else None


def _position_effect(before: int, after: int) -> str:
    if before == 0:
        return "opened"
    if after == 0:
        return "closed"
    return "increased" if after > before else "reduced"


def _arm(daily: pd.DataFrame, orders: pd.DataFrame, trades: pd.DataFrame) -> tuple[dict, dict, dict]:
    """Validate source orders/fills against the day ledger, then expose the saved records."""
    fills = {}
    for trade in trades.itertuples(index=False):
        key = (trade.date, trade.signal_date, trade.symbol, _SIDES.get(trade.action))
        if key in fills or key[-1] is None or pd.isna(trade.signal_date) or trade.signal_date >= trade.date:
            raise ValueError("成交账本的订单键、方向或时点不能对账。")
        fills[key] = trade

    entries = {}
    for order in orders.itertuples(index=False):
        key = tuple(getattr(order, name) for name in _ORDER_KEY)
        filled = int(order.filled_shares)
        trade = fills.pop(key, None)
        if (key in entries or pd.isna(order.signal_date) or order.signal_date >= order.date
                or filled != (int(trade.shares) if trade else 0)
                or (trade and not isclose(order.execution_price, trade.price, abs_tol=1e-9, rel_tol=0))):
            raise ValueError("委托与成交账本的股数、价格或时点不能对账。")
        entries[key] = {
            "status": order.status, "reason": order.reason if pd.notna(order.reason) else None,
            "requested_shares": int(order.requested_shares), "filled_shares": filled,
            "target_weight": _number(order.target_weight), "price": float(trade.price) if trade else None,
            "fees": float(trade.fee) if trade else 0.0,
            "slippage": float(trade.modeled_slippage_paid) if trade else 0.0,
            "position_before": int(trade.position_before) if trade else None,
            "position_after": int(trade.position_after) if trade else None,
            "position_effect": _position_effect(trade.position_before, trade.position_after) if trade else None,
        }
    if fills:
        raise ValueError("成交账本缺少对应的委托记录。")

    by_day = daily.set_index("date")
    if not pd.Index(orders["date"]).isin(by_day.index).all() or not pd.Index(trades["date"]).isin(by_day.index).all():
        raise ValueError("委托或成交日期超出对照区间。")
    traded = trades.groupby("date").agg(
        fees=("fee", "sum"), slippage=("modeled_slippage_paid", "sum"), fills=("shares", "size"),
        commission=("commission_paid", "sum"), stamp_tax=("stamp_tax_paid", "sum"),
        transfer_fee=("transfer_fee_paid", "sum"),
    ).reindex(by_day.index, fill_value=0)
    ordered = orders.groupby("date").size().reindex(by_day.index, fill_value=0)
    checks = ((by_day["fees"], traded["fees"]), (by_day["modeled_slippage_paid"], traded["slippage"]),
              (by_day["order_records"], ordered), (by_day["fill_count"], traded["fills"]),
              (traded["fees"], traded["commission"] + traded["stamp_tax"] + traded["transfer_fee"]))
    if not all(np.allclose(left, right, rtol=0, atol=1e-8) for left, right in checks):
        raise ValueError("对照区间的日账本费用、滑点或订单数量与逐笔账本不一致。")

    fields = by_day[["net_return", "fees", "turnover", "equity"]].copy()
    fields["slippage"] = by_day["modeled_slippage_paid"]
    fields["orders"] = ordered
    fields[["fills", "commission", "stamp_tax", "transfer_fee"]] = traded[["fills", "commission", "stamp_tax", "transfer_fee"]]
    beginning_equity = fields["equity"].iloc[0] / (1. + fields["net_return"].iloc[0])
    if not np.isfinite(beginning_equity) or beginning_equity <= 0:
        raise ValueError("对照区间的期初权益无效。")
    summary = {field: float(fields[field].sum()) for field in fields if field not in {"net_return", "equity"}}
    summary["orders"], summary["fills"] = int(summary["orders"]), int(summary["fills"])
    net_return = float((1. + fields["net_return"]).prod() - 1.)
    if not isclose(fields["equity"].iloc[-1] / beginning_equity - 1., net_return, abs_tol=1e-10, rel_tol=0):
        raise ValueError("对照区间的净收益无法与期初和期末账本权益核对。")
    cost_return = (summary["fees"] + summary["slippage"]) / beginning_equity
    summary.update(
        net_return=net_return, explicit_cost_return=cost_return, return_before_explicit_cost=net_return + cost_return,
        start_equity=float(beginning_equity), end_equity=float(fields["equity"].iloc[-1]),
    )
    return entries, fields.to_dict("index"), summary


def _comparison_rows(candidate: dict, baseline: dict) -> list[dict]:
    rows = []
    for key in sorted(candidate.keys() | baseline.keys()):
        left, right = candidate.get(key), baseline.get(key)
        if left == right:
            continue
        date, signal, symbol, side = key
        common = ("requested_shares", "filled_shares", "fees", "slippage")
        rows.append({
            "date": date, "signal_date": signal, "symbol": symbol, "side": side,
            "candidate": left, "baseline": right,
            "difference": {field: (left or {}).get(field, 0) - (right or {}).get(field, 0) for field in common},
            "change": "candidate_only" if right is None else "baseline_only" if left is None else "different",
        })
    return rows


def _market(source: LedgerSource, symbols: list[str], first: str, last: str) -> pd.DataFrame:
    path = expert_replay._file(source.folder, confirmation.REPORT)
    report = latent_api._read(path)
    observations = report["observations"]
    if (report["run_id"] != source.run_id or report["mode"] != "historical_rehearsal"
            or _rehearsal_id(report) != source.model_id or len(observations) != 1):
        raise ValueError("差异订单的行情来源与固定回测版本不一致。")
    market_path = expert_replay._file(source.folder, "data_snapshots/market.parquet")
    if expert_replay._sha(market_path) != observations[0]["historical_tape_sha256"]["market"]:
        raise ValueError("差异订单的行情文件摘要与封存记录不一致。")
    return pd.read_parquet(
        market_path, columns=["date", "stock", "trade_open", "trade_close", "has_trade_price"],
        filters=[("date", ">=", pd.Timestamp(first)), ("date", "<=", pd.Timestamp(last)), ("stock", "in", symbols)],
    )


def _price_windows(source: LedgerSource, page: list[dict], dates: list[str], rebalance_days: list[str]) -> None:
    if not page:
        return
    sessions = {date: index for index, date in enumerate(dates)}
    next_dates = dict(zip(rebalance_days, [*rebalance_days[1:], None], strict=True))
    end_dates = {date: dates[sessions[end] - 1] if end else dates[-1] for date, end in next_dates.items()}
    market = _market(source, sorted({row["symbol"] for row in page}), dates[0], dates[-1])
    market = market.loc[market["has_trade_price"].eq(True)].copy()
    market["date"] = pd.to_datetime(market["date"]).dt.strftime("%Y-%m-%d")
    prices = market.set_index(["date", "stock"])
    if not prices.index.is_unique:
        raise ValueError("封存行情存在重复的股票和交易日。")
    for row in page:
        date, symbol = row["date"], row["symbol"]
        end = end_dates[date]
        open_price = _number(prices["trade_open"].get((date, symbol)))
        close_price = _number(prices["trade_close"].get((end, symbol)))
        row["subsequent_return"] = (
            {"start_date": date, "end_date": end, "price_return": close_price / open_price - 1.}
            if open_price and open_price > 0 and close_price and close_price > 0 else None
        )


def attribution(source: LedgerSource, query: str = "") -> dict:
    """Return drilldown data for the reconstruction segment of an exact pinned archive."""
    date_filter, symbol_filter, page_number = _filters(query)
    segments = [segment for segment in source.report.get("segments", []) if segment["kind"] == _SEGMENT]
    if source.source_type != "archive" or len(segments) != 1:
        raise latent_api.RouteError(
            404, "unknown_rag_attribution_segment", "此归档没有可核验的历史补算分段。",
        )
    period = segments[0]
    start, end = period["start"], period["end"]
    results, session_dates = {}, {}
    for arm in _ARMS:
        ledgers = [source.read(arm, name) for name in ("daily", "orders", "trades")]
        window = [table.loc[table["date"].between(start, end)] for table in ledgers]
        session_dates[arm] = window[0]["date"].tolist()
        results[arm] = _arm(*window) if len(window[0]) == period["sessions"] else None
    dates = session_dates["candidate"]
    if (any(result is None for result in results.values()) or session_dates["baseline"] != dates
            or not dates or dates[0] != start or dates[-1] != end):
        raise ValueError("RAG 与同池基线的补算区间或交易日不一致。")

    cand_orders, cand_days, cand_summary = results["candidate"]
    base_orders, base_days, base_summary = results["baseline"]
    rebalance_days = sorted({key[0] for key in cand_orders.keys() | base_orders.keys()})
    rows = _comparison_rows(cand_orders, base_orders)
    changes = Counter(row["change"] for row in rows)
    selected = [row for row in rows if (not date_filter or row["date"] == date_filter)
                and (not symbol_filter or row["symbol"] == symbol_filter
                     or row["symbol"].split(".")[0] == symbol_filter)]
    pages = max(1, (len(selected) + _PAGE_SIZE - 1) // _PAGE_SIZE)
    page = min(page_number, pages)
    displayed = selected[(page - 1) * _PAGE_SIZE:page * _PAGE_SIZE]
    _price_windows(source, displayed, dates, rebalance_days)
    sessions = [{
        "date": date, "candidate": cand_days[date], "baseline": base_days[date],
        "difference": {field: cand_days[date][field] - base_days[date][field] for field in _DAILY_FIELDS},
    } for date in dates]
    return {
        "context": {"model_id": source.model_id, "run_id": source.run_id, "cost": source.cost,
                    "scope_count": source.report["scope_count"], "basis": "verified_same_pool_ledger"},
        "period": period,
        "accounts": {"candidate": source.report["label"], "baseline": source.report["baseline_label"]},
        "summary": {"candidate": cand_summary, "baseline": base_summary,
                    "difference": {field: cand_summary[field] - base_summary[field] for field in cand_summary},
                    "changed_orders": len(rows), "changes": dict(changes),
                    "rebalance_sessions": len(rebalance_days)},
        "sessions": sessions, "rebalance_dates": rebalance_days,
        "rows": displayed, "filtered": {"page": page, "pages": pages, "total": len(selected), "page_size": _PAGE_SIZE},
        "price_basis": "归档未复权开盘至下个有委托的调仓日前一交易日收盘，末次截至分段末日。此数据用于观察个股表现。",
        "downloads": {arm: source.downloads(arm) for arm in _ARMS},
    }
