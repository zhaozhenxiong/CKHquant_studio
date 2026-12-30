"""Read-only, version-bound projections of the independent V3 strategy replay."""

import json
from datetime import date

import pandas as pd

from . import v3_engine as engine
from . import v3_recap as recap
from . import v3_runtime as rt


def _rows(frame, fields=None):
    part = frame[fields.split()] if fields else frame.drop(columns=["run_id"], errors="ignore")
    return json.loads(part.to_json(orient="records", date_format="iso", double_precision=12))


def _ledger(folder, files, brief):
    daily = pd.read_parquet(folder / "daily.parquet")
    trading = pd.read_parquet(folder / "selection_daily.parquet").set_index("date")
    states = pd.read_parquet(files["states"], columns=["date", "origin", "risk", "state"])
    states["date"] = states.date.dt.strftime("%Y-%m-%d")
    daily = daily.join(states.set_index("date"), on="date", validate="1:1")
    if daily.origin.isna().any() or not daily.date.is_monotonic_increasing:
        raise ValueError("市场状态与账本不一致。")
    trades = pd.read_parquet(folder / "trades.parquet")
    for col, actions in (("buys", ["BUY"]), ("sells", ["SELL", "REDUCE"])):
        counts = trades.loc[trades.action.isin(actions), "date"].value_counts()
        daily[col] = daily.date.map(counts).fillna(0).astype(int)
    if int((daily.buys + daily.sells).sum()) != len(trades):
        raise ValueError("逐日成交与回放账本不一致。")
    daily["rebalance"] = daily.date.map(trading.planned_rebalance) & daily.finite_scores.gt(0)
    daily["scored"] = daily.finite_scores
    daily["drawdown"] = daily.equity / daily.equity.cummax() - 1
    daily["exposure"] = daily.market_value / daily.equity
    daily["slippage"] = daily.modeled_slippage_paid
    fields = "date equity benchmark cash drawdown fees turnover net_return exposure slippage state risk scored origin rebalance buys sells"
    result = {"daily": _rows(daily, fields)}
    if not brief:
        orders = pd.read_parquet(folder / "orders.parquet")
        result.update(
            trades=_rows(trades),
            orders=_rows(
                orders,
                "date signal_date stock side target_weight requested_shares filled_shares open execution_price status reason limit_basis warning_open warning_close modeled_slippage_paid preclose_source",
            ),
            positions=_rows(
                pd.read_parquet(folder / "positions.parquet"), "date stock market_value shares mark_price"
            ),
        )
    return result


def _picks(folder, files, account, arm, cost, book, day):
    from . import v3_recap_picks as picks

    if book == "account":
        if day != account["as_of"] or arm != account["arm"] or account["protected"]:
            raise ValueError("当前持仓只支持最新已日结的在用策略。")
        positions = pd.DataFrame(account["positions"])
        equity, cash = account["equity"], account["cash"]
    elif book == "replay":
        mark = pd.read_parquet(folder / "daily.parquet", filters=[("date", "=", day)])
        if len(mark) != 1:
            raise ValueError("请选择有效的交易日。")
        equity, cash = mark.equity.item(), mark.cash.item()
        positions = pd.read_parquet(folder / "positions.parquet", filters=[("date", "=", day)])
    else:
        raise ValueError("未知持仓口径。")
    result = picks.day(files, arm, day, positions, equity, cash, cost)
    picks.enrich(result, folder, day, account if book == "account" else None)
    return dict(result, day=day, book=book, cash=cash, equity=equity)


def read(route, params):
    """Bind all panels to a single settlement and a sealed model snapshot."""
    base = {"run", "arm"}
    keys = {
        "recap": (base | {"cost"}, {"brief"}),
        "recap-day": (base | {"recap", "day", "cost"}, {"book"}),
        "recap-outcomes": (base | {"recap", "day"}, set()),
    }
    if route not in keys:
        raise ValueError("无效复盘入口。")
    required, optional = keys[route]
    if (
        not required.issubset(params)
        or params.keys() - required - optional
        or params.get("brief", "1") != "1"
    ):
        raise ValueError("复盘参数错误。")
    report = rt.read_report()
    arm, cost = params["arm"], params.get("cost", "double")
    if report["run_id"] != params["run"] or arm not in engine.ARMS or cost not in engine.COSTS:
        raise ValueError("日结版本、策略或成本不匹配，请刷新。")
    pointer = recap.current(report)
    if not pointer:
        if route == "recap":
            return recap.progress(report)
        raise ValueError("独立回放尚未完成。")
    if params.get("recap", pointer["run_id"]) != pointer["run_id"]:
        raise ValueError("复盘版本已更新，请刷新。")
    root, info, files, paths = recap.check(pointer, report)
    common = {
        "status": "completed",
        "run_id": report["run_id"],
        "recap": pointer["run_id"],
        "arm": arm,
        "model_id": info["model_id"],
        "warning_through": info["warning_through"],
        "research_only": True,
    }
    if route != "recap":
        day = params["day"]
        if date.fromisoformat(day).isoformat() != day or not info["start"] <= day <= info["as_of"]:
            raise ValueError("日期不在复盘范围内。")
        if route == "recap-outcomes":
            from . import v3_recap_outcomes

            if pd.Timestamp(day) not in pd.DatetimeIndex(
                pd.read_parquet(files["states"], columns=["date"]).date
            ):
                raise ValueError("请选择有效的交易日。")
            return {**v3_recap_outcomes.read(root / "outcomes", arm, day), **common}
    folder, metrics = recap.scenario(root, paths, arm, cost)
    if route == "recap-day":
        return {
            **_picks(folder, files, report["production"], arm, cost, params.get("book", "replay"), day),
            **common,
            "cost": cost,
        }
    brief = "brief" in params
    result = _ledger(folder, files, brief)
    if brief:
        result["compare"] = [recap.scenario(root, paths, other, cost)[1] for other in engine.ARMS]
        from . import v3_recap_picks as picks

        stamp = pd.Timestamp(info["as_of"])
        top = picks._rankings(files, arm, stamp).nsmallest(5, "rank")
        scores = pd.read_parquet(files["scores"], columns=["stock", arm], filters=[("date", "=", stamp)])
        names = picks.names._roster_names()
        top["score"] = scores.set_index("stock")[arm]
        top["name"] = top.index.map(lambda stock: names.get(stock, stock))
        result["leaders"] = _rows(top.reset_index(), "stock name rank score rank_change")
    return dict(result, **common, cost=cost, initial_cash=engine.CASH, period=engine.PERIOD, metrics=metrics)
