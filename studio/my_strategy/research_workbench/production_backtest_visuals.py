"""Read visual report data from a validated RAG replay or pinned archive."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, urlencode

import pandas as pd

from . import expert_backtest_activity as legacy_activity
from . import expert_replay, latent_api, production_backtest, production_backtest_run


_ACCOUNTS = ("candidate", "baseline", "watchlist")
_STATES = ("filled", "partial", "rejected", "pretrade_rejected")
_SYMBOL = re.compile(r"[0-9]{6}(?:\.(?:SH|SZ|BJ))?")
_FOLD_ID = re.compile(r"[a-z][a-z0-9_]*")
_SHA = re.compile(r"[0-9a-f]{64}")
_PAGE_SIZE = legacy_activity.PAGE_SIZE
_TIME = ("date", "交易日", "date")
_SIGNAL = ("signal_date", "信号日", "date")
_STOCK = ("stock", "股票", "text")
_COLUMNS = {
    "daily": (_TIME, ("equity", "账户权益", "money"), ("cash", "现金", "money"),
              ("market_value", "持仓市值", "money"), ("net_return", "当日净收益", "percent"),
              ("fees", "费用", "money"), ("turnover", "换手率", "percent"),
              ("traded_notional", "成交额", "money")),
    "orders": (_TIME, _SIGNAL, _STOCK, ("side", "方向", "text"),
               ("requested_shares", "委托股数", "integer"), ("filled_shares", "成交股数", "integer"),
               ("execution_price", "成交价", "number"), ("status", "状态", "text"),
               ("reason", "原因", "text"), ("market_status", "行情状态", "text")),
    "trades": (_TIME, _SIGNAL, ("symbol", "股票", "text"), ("action", "动作", "text"),
               ("shares", "成交股数", "integer"), ("price", "成交价", "number"), ("fee", "费用", "money"),
               ("cash_flow", "现金变动", "money"), ("cash_after", "成交后现金", "money")),
    "positions": (_TIME, _STOCK, ("shares", "持仓股数", "integer"), ("mark_price", "估值价格", "number"),
                  ("mark_date", "估值日", "date"), ("market_value", "持仓市值", "money"),
                  ("position_state", "持仓状态", "text")),
}
RouteError = latent_api.RouteError


@dataclass(frozen=True)
class LedgerSource:
    run_id: str
    model_id: str
    cost: str
    report: dict
    accounts: tuple[str, ...]
    folds: tuple[dict, ...]
    folder: Path
    proofs: dict[tuple[str, str, str], tuple[str, str]]
    source_type: str

    def verify_account(self, account: str) -> None:
        if account not in self.accounts:
            raise RouteError(404, "unknown_rag_backtest_account", "该回测没有此账户。")

    def read(self, account: str, table: str, *, final_fold: bool = False) -> pd.DataFrame:
        """Read only hash-bound rows inside each selected fold's verified window."""
        self.verify_account(account)
        if table not in _COLUMNS:
            raise RouteError(400, "invalid_rag_backtest_ledger", "账本类型无效。")
        frames = []
        for fold in self.folds[-1:] if final_fold else self.folds:
            key = fold["id"], account, table
            if key not in self.proofs:
                raise RouteError(409, "rag_backtest_ledger_unavailable", "回测缺少可核验的账本。")
            relative, digest = self.proofs[key]
            path = expert_replay._file(self.folder, relative)
            if expert_replay._sha(path) != digest:
                raise ValueError("回测账本摘要与封存记录不一致。")
            frame = pd.read_parquet(path)
            days = frame["date"]
            if (not frame["run_id"].eq(self.run_id).fillna(False).all()
                    or not days.between(fold["start"], fold["end"]).fillna(False).all()):
                raise ValueError("账本记录与回测编号或区间不一致。")
            if table == "daily" and (len(days) != fold["sessions"] or days.duplicated().any()
                                      or days.min() != fold["start"] or days.max() != fold["end"]):
                raise ValueError("逐日账本的交易日与封存区间不一致。")
            frames.append(frame.assign(fold=fold["id"]))
        # Empty folds can have a different inferred pandas dtype for nullable columns.
        nonempty = [frame for frame in frames if not frame.empty]
        joined = pd.concat(nonempty, ignore_index=True) if len(nonempty) > 1 else (nonempty or frames)[0]
        return joined.sort_values("date", kind="stable").reset_index(drop=True)

    def url(self, fold: str, account: str, table: str) -> str:
        params = {"fold": fold, "arm": account, "table": table}
        if self.source_type == "run":
            return f"{production_backtest_run.URL}/{self.run_id}/download?{urlencode(params)}"
        params.update(model_id=self.model_id, cost=self.cost)
        return f"{production_backtest._ARCHIVE_URL}/download?{urlencode(params)}"

    def downloads(self, account: str, *, final_fold: bool = False) -> dict[str, str]:
        """Build legacy per-table links if they identify a single actual fold."""
        self.verify_account(account)
        if len(self.folds) > 1 and not final_fold:
            return {}
        fold = self.folds[-1]["id"]
        return {table: self.url(fold, account, table) for table in _COLUMNS if (fold, account, table) in self.proofs}


def _folds(report: dict) -> tuple[dict, ...]:
    folds = tuple(report["folds"])
    last_end = ""
    identifiers = set()
    for fold in folds:
        identifier, start, end, sessions = (fold[key] for key in ("id", "start", "end", "sessions"))
        if (not _FOLD_ID.fullmatch(identifier) or identifier in identifiers
                or expert_replay._day(start) <= last_end or expert_replay._day(end) < start
                or type(sessions) is not int or sessions < 1):
            raise ValueError("回测归档的分段区间无效。")
        identifiers.add(identifier)
        last_end = end
    if not folds:
        raise ValueError("回测归档没有已验证的分段。")
    return folds


def open_run(run_id: str) -> LedgerSource:
    """Open the exact configured run selected by the strategy backtest page."""
    report_path, report = production_backtest_run.result(run_id)
    folds = _folds(report)
    accounts = tuple(account for account in _ACCOUNTS if account in report["metrics"])
    if accounts[:2] != _ACCOUNTS[:2]:
        raise ValueError("回测报告缺少全池账户或基线账户。")
    valid_ids = {fold["id"] for fold in folds}
    proofs = {}
    for record in report["downloads"]:
        fold, account, table, digest = (record[key] for key in ("fold", "arm", "table", "sha256"))
        key = fold, account, table
        if (fold not in valid_ids or account not in accounts or table not in _COLUMNS
                or key in proofs or not _SHA.fullmatch(digest)):
            raise ValueError("回测报告的账本索引无效。")
        proofs[key] = f"backtests/{fold}/{account}/{table}.parquet", digest
    return LedgerSource(run_id, report["model_id"], report["cost"], report, accounts, folds,
                        report_path.parent.parent, proofs, "run")


def open_archive(model_id: str, cost: str) -> LedgerSource:
    """Open the frozen account ledgers for the requested model and cost tier."""
    if cost not in production_backtest._COSTS:
        raise RouteError(400, "invalid_backtest_cost", "请选择常规或双倍成本。")
    archive = production_backtest._pinned(model_id, None)
    report = archive.metadata
    folds = _folds(report)
    accounts = _ACCOUNTS[:2]
    hashes = {item["path"]: item["sha256"] for item in archive.report["artifacts"]}
    proofs = {}
    for fold in folds:
        for account in accounts:
            for table in _COLUMNS:
                relative = archive.ledger_path(cost, fold["id"], account, table)
                if relative in hashes:
                    proofs[fold["id"], account, table] = relative, hashes[relative]
    return LedgerSource(report["run_id"], model_id, cost, report, accounts, folds, archive.folder, proofs, "archive")


def _filters(source: LedgerSource, query: str, defaults: dict[str, str]) -> dict:
    keys = {"account": "candidate", "month": "", "symbol": "", "page": "1"} | defaults
    try:
        values = parse_qs(query, keep_blank_values=True, max_num_fields=len(keys))
        if set(values) - keys.keys() or any(len(items) != 1 for items in values.values()):
            raise ValueError("Unexpected ledger filters")
        filters = keys | {key: items[0].strip() for key, items in values.items()}
        month, symbol, page = filters["month"], filters["symbol"].upper(), filters["page"]
        if (filters["account"] not in _ACCOUNTS or not re.fullmatch(r"[1-9][0-9]{0,5}", page)
                or (month and expert_replay._day(f"{month}-01")[:7] != month)
                or (symbol and not _SYMBOL.fullmatch(symbol))):
            raise ValueError("Invalid ledger filter values")
        if filters.get("date"):
            expert_replay._day(filters["date"])
    except ValueError as error:
        raise RouteError(400, "invalid_rag_backtest_filter", "账户、日期、月份、股票代码或页码不合法。") from error
    source.verify_account(filters["account"])
    return {**filters, "symbol": symbol, "page": int(page)}


def _select(frame: pd.DataFrame, filters: dict, stock_column: str) -> pd.DataFrame:
    if filters["month"]:
        frame = frame.loc[frame["date"].astype(str).str.startswith(filters["month"])]
    if filters.get("date"):
        frame = frame.loc[frame["date"].eq(filters["date"])]
    if filters["symbol"] and stock_column in frame:
        stocks = frame[stock_column].astype(str)
        prefix = filters["symbol"]
        matched = stocks.eq(prefix) if len(prefix) > 6 else stocks.str.startswith(f"{prefix}.")
        frame = frame.loc[matched]
    return frame


def _page(frame: pd.DataFrame, number: int) -> tuple[pd.DataFrame, dict]:
    pages = max(1, (len(frame) + _PAGE_SIZE - 1) // _PAGE_SIZE)
    page = min(number, pages)
    start = (page - 1) * _PAGE_SIZE
    return frame.iloc[start:start + _PAGE_SIZE], {"page": page, "pages": pages, "total": len(frame), "page_size": _PAGE_SIZE}


def ledger(source: LedgerSource, query: str = "") -> dict:
    """Return a bounded view of one original ledger with its original download links."""
    filters = _filters(source, query, {"table": "daily", "date": ""})
    account, table = filters["account"], filters["table"]
    if table not in _COLUMNS or (table == "daily" and filters["symbol"]):
        raise RouteError(400, "invalid_rag_backtest_ledger", "账本类型与股票筛选不匹配。")
    frame = source.read(account, table)
    fields = _COLUMNS[table]
    if len(source.folds) > 1:
        fields = (*fields, ("fold", "回测段", "text"))
    columns = [{"key": key, "label": label, "format": display} for key, label, display in fields if key in frame]
    frame = _select(frame, filters, "symbol" if table == "trades" else "stock").sort_values("date", ascending=False, kind="stable")
    page, pagination = _page(frame, filters["page"])
    labels = {"candidate": source.report.get("label", "策略全池"),
              "baseline": source.report.get("baseline_label", "同池基线"), "watchlist": "关注股"}
    return {
        "context": {key: getattr(source, key) for key in ("run_id", "model_id", "cost", "source_type")},
        "account": account, "table": table, "columns": columns,
        "accounts": [{"id": name, "label": labels[name]} for name in source.accounts],
        "months": legacy_activity._months(source.folds[0]["start"], source.folds[-1]["end"]),
        "rows": json.loads(page[[column["key"] for column in columns]].to_json(
            orient="records", date_format="iso", double_precision=12)),
        "filtered": pagination,
        "downloads": {fold["id"]: source.url(fold["id"], account, table) for fold in source.folds},
    }


def _month_stats(month: str, daily: pd.DataFrame, orders: pd.DataFrame, trades: pd.DataFrame) -> dict:
    days, entries, fills = (frame.loc[frame["date"].astype(str).str.startswith(month)]
                            for frame in (daily, orders, trades))
    row = days.iloc[-1] if not days.empty else {}
    statuses = entries["status"].value_counts()
    return {"month": month, "sessions": len(days), "trades": len(fills), "orders": len(entries),
            **{state: int(statuses.get(state, 0)) for state in _STATES},
            "fees": legacy_activity._number(fills["fee"].sum()) if len(days) else None,
            "cash_at_end": legacy_activity._number(row.get("cash")),
            "stale_positions_at_end": legacy_activity._number(row.get("stale_positions")),
            "delisted_positions_at_end": legacy_activity._number(row.get("delisted_positions")),
            "first_date": days["date"].iloc[0] if len(days) else None, "last_date": row.get("date")}


def _order_entries(orders: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    sides = {"BUY": "BUY", "ADD": "BUY", "SELL": "SELL", "REDUCE": "SELL"}
    keys = ["fold", "date", "signal_date", "stock", "side", "filled_shares"]
    matched = trades.assign(stock=trades["symbol"], side=trades["action"].map(sides),
                            filled_shares=trades["shares"], trade_action=trades["action"])
    fills = orders.loc[orders["filled_shares"].gt(0) & ~orders.duplicated(keys, keep=False)]
    matched = matched.dropna(subset=keys).drop_duplicates(keys, keep=False)
    linked = fills[["source_row", *keys]].merge(matched[[*keys, "fee", "trade_action"]], on=keys,
                                                 how="inner", validate="one_to_one")
    entries = orders.merge(linked[["source_row", "fee", "trade_action"]], on="source_row", how="left", validate="one_to_one")
    entries["trade_action"] = entries["trade_action"].astype(object).where(entries["trade_action"].notna(), None)
    return entries


def activity(source: LedgerSource, query: str = "") -> dict:
    """Return monthly session counts and recorded simulated orders and fills."""
    filters = _filters(source, query, {"side": "all", "status": "all", "after_last": ""})
    side, status, after_last = (filters[key] for key in ("side", "status", "after_last"))
    if side not in ("all", "BUY", "SELL") or status not in ("all", *_STATES) or after_last not in ("", "1"):
        raise RouteError(400, "invalid_rag_backtest_filter", "交易方向、委托状态或末次成交筛选不合法。")
    account = filters["account"]
    daily, orders, trades = (source.read(account, table) for table in ("daily", "orders", "trades"))
    orders = orders.assign(source_row=range(1, len(orders) + 1))
    unfilled = orders.loc[orders["filled_shares"].eq(0)]
    last_trade = trades["date"].iloc[-1] if len(trades) else None
    late = unfilled.loc[unfilled["date"].gt(last_trade)] if last_trade else unfilled
    frame = _order_entries(orders, trades)
    if after_last:
        frame = frame.loc[frame["source_row"].isin(late["source_row"])]
    if side != "all":
        frame = frame.loc[frame["side"].eq(side)]
    if status != "all":
        frame = frame.loc[frame["status"].eq(status)]
    frame = _select(frame, filters, "stock").sort_values("date", ascending=False, kind="stable")
    page, pagination = _page(frame, filters["page"])
    months = legacy_activity._months(source.folds[0]["start"], source.folds[-1]["end"])
    summary = {"sessions": len(daily), "trades": len(trades), "orders": len(orders), "last_trade_date": last_trade,
               "last_order_date": orders["date"].iloc[-1] if len(orders) else None,
               "unfilled_after_last": len(late),
               "unfilled_on_last_trade_date": int(unfilled["date"].eq(last_trade).sum()) if last_trade else None}
    return {"account": account, "summary": summary,
            "months": [_month_stats(month, daily, orders, trades) for month in months],
            "entries": [legacy_activity._entry(row) for _, row in page.iterrows()],
            "filtered": pagination, "downloads": source.downloads(account),
            "evidence": {"basis": "saved_ledger"}}
