"""As-of, time-weighted review of completed simulation sessions and calendar period-to-date figures."""
from __future__ import annotations

from collections import Counter
from math import isclose
import re

import numpy as np
import pandas as pd

from . import daily_insights, production_backtest_visuals as visuals
from .runner import write_json


def _attribution(positions, trades, days, equity):
    """Value change plus signed trade cash flows. Exits retain the prior day's sector classification."""
    mv = positions.pivot(index="date", columns="stock", values="market_value").reindex(days).fillna(0.)
    cf = trades.groupby(["date", "symbol"]).cash_flow.sum().unstack() if len(trades) else pd.DataFrame()
    if not cf.index.isin(days).all():
        raise ValueError("存在账本区间外的模拟成交。")
    stocks = mv.columns.union(cf.columns)
    mv = mv.reindex(columns=stocks, fill_value=0.)
    pnl = mv.diff().fillna(mv) + cf.reindex(index=days, columns=stocks).fillna(0.)
    if not np.allclose(pnl.sum(axis=1), equity.diff().fillna(0.), atol=.01, rtol=0):
        raise ValueError("逐日贡献与权益变化不一致。")
    sector = positions.pivot(index="date", columns="stock", values="industry").reindex(index=days, columns=stocks)
    sector = sector.where(mv.gt(0), sector.shift()).fillna("未分类")
    return pnl, sector


def _summary(ledger, first, end):
    part = ledger.iloc[first:end+1]
    prior = ledger.iloc[max(0, first-1)]
    last = part.iloc[-1]
    base = prior.equity
    change = last.equity/base - 1
    bench = last.benchmark/prior.benchmark - 1
    return dict(start=part.index[0], end=part.index[-1], sessions=len(part), net_return=float(change),
                benchmark=float(bench), excess_return=float(change-bench), pnl=float(last.equity-base),
                turnover=float(part.turnover.sum()), fees=float(part.fees.sum()),
                slippage=float(part.modeled_slippage_paid.sum()), fills=int(part.fill_count.sum()),
                orders=int(part.order_records.sum()), win_rate=float(part.net_return.gt(0).mean()),
                max_drawdown=float((part.equity/part.equity.cummax().clip(lower=base)-1).min()))


def _periods(ledger, pnl, sector, trades, names, *, limit=24):
    dates = pd.DatetimeIndex(ledger.index)
    groups = {"day": dates.strftime("%Y-%m-%d"), "week": dates.to_period("W-FRI").astype(str),
              "month": dates.strftime("%Y-%m"), "quarter": dates.to_period("Q").astype(str)}
    periods = {}
    for key, labels in groups.items():
        rows = []
        for label in labels.unique()[::-1][:limit]:
            idx = np.flatnonzero(labels == label)
            row = _summary(ledger, idx[0], idx[-1])
            row["label"] = label
            row["current"] = bool(idx[-1] == len(ledger)-1)
            part = pnl.iloc[idx]
            by_sector = Counter()
            for d, stock in zip(*np.nonzero(part.to_numpy())):
                by_sector[sector.at[part.index[d], part.columns[stock]]] += float(part.iat[d, stock])
            if not isclose(sum(by_sector.values()), row["pnl"], abs_tol=.01):
                raise ValueError("行业贡献无法复原区间损益。")
            row["sectors"] = [dict(code=k, name=names.get(k) or k, pnl=v) for k, v in by_sector.most_common()]
            stocks = part.sum().loc[lambda s: s.abs() > .005].sort_values()
            row["leaders"] = [dict(stock=k, pnl=float(v)) for k, v in stocks.tail(3).iloc[::-1].items() if v > 0]
            row["laggards"] = [dict(stock=k, pnl=float(v)) for k, v in stocks.head(3).items() if v < 0]
            fills = trades.loc[trades.date.isin(part.index)]
            row["buys"] = int(fills.action.eq("BUY").sum())
            row["sells"] = int(fills.action.isin(["REDUCE", "SELL"]).sum())
            rows.append(row)
        periods[key] = rows
    return periods


def verified_anchor(a: dict):
    """Verify the original ledger and the complete ordered timeline through this account's close."""
    carry = a["continuation"]
    base = carry["base"]
    anchor = visuals.open_run(base["ledger"])
    reference = anchor.read(base["arm"], "daily").set_index("date")
    history = pd.DataFrame(a["history"]).set_index("date")
    tail = carry["settlements"]
    if (anchor.run_id != base["ledger"] or anchor.cost != a["cost"] or reference.empty
            or base["arm"] not in ("baseline", "candidate")
            or any(anchor.report["settings"][k] != a[k] for k in ("initial_cash", "commission_bps", "slippage_bps"))
            or not history.index.is_monotonic_increasing or not history.index.is_unique
            or history.empty or history.index[-1] != a["as_of"]
            or reference.index[-1] != base["through"]
            or history.index.tolist() != [*reference.index, *(s["date"] for s in tail)]
            or not np.allclose(reference[["equity", "benchmark"]],
                               history.iloc[:len(reference)][["equity", "benchmark"]], atol=.01, rtol=0)):
        raise ValueError("生产交接前的净值或后续日结日期不一致。")
    return anchor, reference, history


def _frames(run, a: dict):
    """Rebuild production attribution from the sealed base plus the actual one-day settlements."""
    carry = a.get("continuation")
    if not carry:
        return (run.read(a["arm"], "daily").set_index("date"), run.read(a["arm"], "trades"),
                run.read(a["arm"], "positions"))
    base, tail = carry["base"], carry["settlements"]
    anchor, reference, history = verified_anchor(a)
    for key in ("modeled_slippage_paid", "order_records", "fill_count"):
        history[key] = [*reference[key], *(len(s["trades"]) if key == "fill_count" else s[key] for s in tail)]

    def combine(table, cols):
        initial = anchor.read(base["arm"], table).loc[:, ["date", *cols]]
        rows = [{**row, "date": s["date"]} for s in tail for row in s[table]]
        return pd.concat([initial, pd.DataFrame(rows, columns=initial.columns)], ignore_index=True) if rows else initial

    return (history, combine("trades", ["symbol", "cash_flow", "action"]),
            combine("positions", ["stock", "industry", "market_value"]))


def _source(ledger_id, account, day, source, role):
    native = role == "production" and source.get("native_baseline")
    split = "ledger_run_ids" in source and not native
    run = daily_insights._account_ledger(ledger_id, account, day, split=split)
    if native and account.get("arm") != "baseline":
        raise ValueError("原生生产复盘未绑定封存基线。")
    return run


def older(args: dict[str, str]) -> dict:
    """Recompute all periods from one verified account without altering the published snapshot."""
    from . import daily_report

    if (set(args) != {"run", "account"} or args["account"] not in daily_report.ACCOUNTS
            or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", args["run"])):
        raise ValueError("历史复盘需要报告编号及模拟账户。")
    role = args["account"]
    report = daily_report.payload(args["run"])["report"]
    if not report or report.get("run_id") != args["run"]:
        raise ValueError("未找到所选报告，不切换到最新报告。")
    a = report["accounts"].get(role) or {}
    recap = (report.get("recap") or {}).get(role) or {}
    day, ledger_id = report["date"], daily_report.role_ledger(report["source"], role)
    if (not ledger_id or report["source"]["date"] != day
            or a.get("status") != "ready" or a.get("as_of") != day
            or a.get("ledger_run_id") != ledger_id or a.get("arm") not in {"baseline", "candidate"}
            or not a.get("model_id") or not a.get("history")
            or recap.get("status") != "ready" or recap.get("date") != day or not recap.get("periods")
            or recap.get("ledger_run_id") != ledger_id or recap.get("model_id") != a["model_id"]):
        raise ValueError("该报告缺少对应日期、账本或模型的已核验复盘。")
    try:
        run = _source(ledger_id, a, day, report["source"], role)
        ledger, trades, positions = _frames(run, a)
        history = pd.DataFrame(a["history"]).set_index("date")
        if (ledger.empty or not ledger.index.is_unique or not ledger.index.is_monotonic_increasing
                or not ledger.index.equals(history.index) or ledger.index[-1] != day
                or not isclose(ledger.equity.iloc[0], a["initial_cash"], abs_tol=.01, rel_tol=0)
                or not isclose(ledger.equity.iloc[-1], a["equity"], abs_tol=.01, rel_tol=0)
                or not np.allclose(ledger[["equity","benchmark"]], history[["equity","benchmark"]],
                                   atol=.01, rtol=0)):
            raise ValueError("逐日账本与报告中的日期、权益或基准不一致。")
    except visuals.RouteError as exc:
        raise ValueError("所选模拟账户的归档账本暂时不可核验。") from exc
    if not positions.date.isin(ledger.index).all():
        raise ValueError("账本包含区间外持仓。")
    names = {s["industry"]: s.get("label") for s in report["market"]["industries"]}
    pnl, sector = _attribution(positions, trades, ledger.index, ledger.equity)
    periods = _periods(ledger, pnl, sector, trades, names, limit=None)
    if any(rows[:24] != recap["periods"].get(key) for key, rows in periods.items()):
        raise ValueError("重算结果未能复原已发布区间，已保留原报告。")
    return dict(status="ready", run_id=args["run"], account=role, date=day, ledger_run_id=ledger_id,
                model_id=a["model_id"], start=ledger.index[0], sessions=len(ledger), periods=periods)


def _underwater(equity):
    """Include the still-open drawdown without fabricating a recovery date."""
    max_value, peak, trough, low, start = equity.iloc[0], equity.index[0], None, 0., 0
    episodes = []
    for i, (day, value) in enumerate(equity.items()):
        if value >= max_value:
            if trough is not None:
                episodes.append(dict(peak=peak, trough=trough, recovery=day, depth=low, sessions=i-start-1))
            max_value, peak, trough, low, start = value, day, None, 0., i
        elif value/max_value-1 < low:
            low, trough = float(value/max_value-1), day
    if trough is not None:
        episodes.append(dict(peak=peak, trough=trough, recovery=None, depth=low, sessions=len(equity)-start-1))
    return episodes


def _regimes(ledger, market):
    # T-close regime explains T+1 returns. The first unclassified window stays outside the groups.
    labels = pd.Series({x["date"]: x.get("regime") for x in market["history"]}).reindex(ledger.index).shift()
    benchmark = ledger.benchmark.pct_change(fill_method=None)
    result = []
    for state, sub in ledger.groupby(labels):
        relative = sub.net_return - benchmark.loc[sub.index]
        result.append(dict(regime=state, count=len(sub), mean=float(sub.net_return.mean()),
                           excess=float(relative.mean()), win_rate=float(relative.gt(0).mean()),
                           turnover=float(sub.turnover.mean())))
    return result


def build(context, source: dict, accounts: dict, market: dict, extras: dict) -> dict:
    """Publish period snapshots with account identity, start/end dates and observed sessions."""
    from . import daily_report

    result = {}
    labels = {s["industry"]: s.get("label") for s in market["industries"]}
    for role, a in accounts.items():
        if a["status"] != "ready":
            continue
        ledger_id = daily_report.role_ledger(source, role)
        run = _source(ledger_id, a, source["date"], source, role)
        ledger, trades, positions = _frames(run, a)
        if (ledger.empty or not ledger.index.is_unique or not ledger.index.is_monotonic_increasing
                or ledger.index[-1] != source["date"]
                or not isclose(ledger.equity.iloc[0], a["initial_cash"], abs_tol=.01)
                or not isclose(ledger.equity.iloc[-1], a["equity"], abs_tol=.01)):
            raise ValueError("复盘窗口与模拟账户不一致。")
        pnl, sector = _attribution(positions, trades, ledger.index, ledger.equity)
        periods = _periods(ledger, pnl, sector, trades, labels)
        episodes = _underwater(ledger.equity)
        result[role] = dict(status="ready", ledger_run_id=run.run_id, date=source["date"], model_id=a["model_id"],
                            periods=periods, drawdowns=episodes, regimes=_regimes(ledger, market),
                            versions=(extras.get("evolution") or {}).get("history", []),
                            notes="按模拟账本逐日归因，费用计入净值。首段和末段可能只包含部分交易日。")
        write_json(context.subdir("reports", "recaps") / f"{role}.json", result[role])
    return result
