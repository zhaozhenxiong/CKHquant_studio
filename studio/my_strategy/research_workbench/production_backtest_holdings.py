"""Reconcile the terminal RAG portfolio to a verified simulation ledger."""

from __future__ import annotations

from math import fsum, isclose
from typing import TYPE_CHECKING
from urllib.parse import parse_qs

import pandas as pd

from . import latent_api
from .expert_backtest_holdings import _difference, _holding, _number, _summary

if TYPE_CHECKING:
    from .production_backtest_visuals import LedgerSource


def _account(source: LedgerSource, query: str) -> str:
    try:
        values = parse_qs(query, keep_blank_values=True, strict_parsing=True, max_num_fields=1)
        account = values.get("account", ["candidate"])[0]
        if set(values) - {"account"} or account not in source.accounts:
            raise ValueError("Invalid RAG holdings account")
        return account
    except ValueError as error:
        raise latent_api.RouteError(400, "invalid_holdings_filter", "账户或查询参数不合法。") from error


def _account_pnl(initial_cash: float | None, daily: pd.Series, trades: pd.DataFrame,
                 summary: dict, reconciliation: dict) -> dict:
    flows = [_number(value) for value in trades["cash_flow"]]
    cash_change = fsum(flows) if all(value is not None for value in flows) else None
    cash = initial_cash + cash_change if initial_cash is not None and cash_change is not None else None
    market_value = summary["market_value"]
    equity = cash + market_value if cash is not None and market_value is not None else None
    differences = {
        "cash": _difference(cash, _number(daily.get("cash"))),
        "equity": _difference(equity, _number(daily.get("equity"))),
    }
    reconciliation["differences"].update(differences)
    if not all(value is not None and isclose(value, 0.0, rel_tol=0.0, abs_tol=0.01)
               for value in differences.values()):
        summary["status"] = "unavailable"
        reconciliation["passed"] = False
        reconciliation["reason"] += "期末现金或净资产与成交账本未完全对账。"
    verified = summary["status"] == "verified"
    realized = cash_change + summary["cost_basis"] if verified else None
    unrealized = summary["unrealized_pnl"] if verified else None
    return {
        "realized_pnl": realized,
        "unrealized_pnl": unrealized,
        "total_pnl": realized + unrealized if verified else None,
    }


def holdings(source: LedgerSource, query: str = "") -> dict:
    """Summarize the selected account at the last date of its final replay fold."""
    account = _account(source, query)
    daily = source.read(account, "daily", final_fold=True)
    positions = source.read(account, "positions", final_fold=True)
    trades = source.read(account, "trades", final_fold=True)
    sessions = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")
    if sessions.empty or sessions.isna().any() or sessions.duplicated().any():
        raise latent_api.RouteError(409, "rag_holdings_unavailable", "此账本没有可核验的期末持仓日期。")
    start, end = sessions.min(), sessions.max()
    terminal = positions.loc[pd.to_datetime(positions["date"]).dt.strftime("%Y-%m-%d").eq(end)]
    if terminal["stock"].duplicated().any():
        raise latent_api.RouteError(409, "rag_holdings_unavailable", "同一股票存在多条期末持仓。")
    trades = trades.assign(date=pd.to_datetime(trades["date"]).dt.strftime("%Y-%m-%d"))
    if not trades["date"].isin(sessions).all():
        raise latent_api.RouteError(409, "rag_holdings_unavailable", "成交日期超出此账户的账本区间。")
    rows = [_holding(position, trades.loc[trades["symbol"].eq(position["stock"])])
            for _, position in terminal.iterrows()]
    for row in rows:
        row.pop("research_advice", None)
    rows.sort(key=lambda row: (-float(row["market_value"] or 0), row["stock"]))

    final_daily = daily.loc[sessions.eq(end)].iloc[0]
    summary, reconciliation = _summary(rows, final_daily)
    initial_cash = _number(source.report.get("settings", {}).get("initial_cash", source.report.get("initial_cash")))
    if initial_cash is None:
        first = daily.loc[sessions.eq(start)].iloc[0]
        if _number(first.get("market_value")) == 0 and not trades["date"].eq(start).any():
            initial_cash = _number(first.get("cash"))
    account_pnl = _account_pnl(initial_cash, final_daily, trades, summary, reconciliation)

    return {
        "account": account, "as_of": end,
        "context": {
            "run_id": source.run_id, "model_id": source.model_id, "cost": source.cost,
            "model_version": source.report.get("model_version"), "replay_basis": source.report.get("replay_basis"),
            "fold": source.folds[-1]["id"], "fold_count": len(source.folds), "fold_start": start, "fold_end": end,
        },
        "summary": summary, "reconciliation": reconciliation, "holdings": rows, "account_pnl": account_pnl,
        "downloads": source.downloads(account, final_fold=True),
        "research_notice": f"截至 {end} 的历史模拟持仓与收益。"
                         + (f"持仓与账户盈亏按最后一个独立回测折（{start} 至 {end}）计算。" if len(source.folds) > 1 else ""),
    }
