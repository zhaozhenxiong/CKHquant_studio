"""Settle one persistent production account, independent of the active model's backtest."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
from math import isclose, isfinite

import pandas as pd

from my_strategy.latent_quant import execution as ex
from my_strategy.latent_quant import flexible_replay
from . import close_portfolio_plan as projection


_BALANCES = ("cash", "market_value", "stranded_value", "equity", "zero_recovery_equity", "turnover",
             "fees", "slippage", "net_return", "total_return", "daily_excess_return", "excess_return",
             "drawdown", "max_drawdown", "positions", "history", "trades", "attribution", "execution",
             "reconciliation")
_VERSION = ("package_id", "lifecycle_revision", "model_id")


def _validate(account: dict, identity: dict, today: str, yesterday: str) -> None:
    if account.get("status") != "ready" or account["as_of"] not in (today, yesterday):
        raise ValueError("生产账户交接缺少最近一期已核验账本，暂停接续。")
    if any(account.get(k) != identity.get(k) for k in ("initial_cash", "cost", "commission_bps", "slippage_bps")):
        raise ValueError("初始资金或费率口径不一致，不能直接接续生产账户。")
    history = account["history"]
    held = account["positions"]
    if (not history or history[-1]["date"] != account["as_of"]
            or not isclose(history[-1]["equity"], account["equity"], rel_tol=0, abs_tol=.01)
            or len({x["stock"] for x in held}) != len(held)
            or any(x["shares"] <= 0 or not isfinite(x["cost_price"]) or x["cost_price"] <= 0
                   or x["mark_date"] > account["as_of"]
                   or not isclose(x["shares"] * x["mark_price"], x["market_value"], rel_tol=0, abs_tol=.01)
                   for x in held)):
        raise ValueError("生产账户持仓、成本或历史版本不完整，暂停交接。")
    market = sum(x["market_value"] for x in held)
    stranded = sum(x["market_value"] for x in held if x["stranded_delisted"])
    if not all(isclose(account[k], expected, rel_tol=0, abs_tol=.01) for k, expected in (
            ("market_value", market), ("stranded_value", stranded), ("equity", market + account["cash"]),
            ("zero_recovery_equity", account["equity"] - stranded))):
        raise ValueError("原生产账户现金、持仓与权益不平，暂停交接。")


def _instructions(previous: dict, day: str) -> dict:
    plan = previous["plan"]
    if plan["status"] != "ready":
        return {}
    if plan.get("execution_date") != day or plan.get("signal_date") != previous["as_of"]:
        raise ValueError("待执行委托的信号或成交日期不匹配。")
    locked = plan.get("instructions")
    if not locked:
        # Pre-upgrade reports only contain a budget. Never infer quantities from that budget.
        raise ValueError("原预案缺少封存的模拟委托，请先核验原版本当日账本。")
    requests = {x["stock"]: x["requested_shares"] for x in plan["items"] if "requested_shares" in x}
    if (not requests or len(requests) != len(locked["orders"])
            or requests != {x["stock"]: x["requested_shares"] for x in locked["orders"]}):
        raise ValueError("已封存的模拟委托与持仓预案不一致。")
    pairs = locked.get("requires_exit", {})
    sides = {o["stock"]: o["side"] for o in locked["orders"]}
    if (len(set(pairs.values())) != len(pairs)
            or any(sides.get(b) != "BUY" or sides.get(s) != "SELL" for b, s in pairs.items())):
        raise ValueError("换仓委托与卖出前置条件不符。")
    return locked


def _opening(previous: dict, source, archive, day: str):
    date = pd.Timestamp(day)
    current, closing, states, delisted, evidence = projection._market(archive, source, date, include_status=True)
    pending = _instructions(previous, day)
    policy = ex.Strategy(**pending.get("strategy", {}))
    cost = ex.StudyCostModel(**pending.get("cost", {}))
    broker = ex.BrokerSimulator(initial_cash=previous["initial_cash"], cost_model=cost, run_id=source.run_id)
    broker.cash = previous["cash"]
    marks, stranded, statuses = {}, set(), {}

    def state(stock):
        return ex._market_status(stock, date, current.get(stock), states, delisted, evidence)

    for p in previous["positions"]:
        s = p["stock"]
        marks[s] = ex.Mark(p["mark_price"], pd.Timestamp(p["mark_date"]), p["board"], ex._name(p["industry"]))
        if p["stranded_delisted"] or state(s)[0] == "delisted":
            stranded.add(s)
            continue
        broker.positions[s], broker.avg_cost[s] = p["shares"], p["cost_price"]
    orders = []
    for raw in pending.get("orders", []):
        mark = ex.Mark(**{**raw["mark"], "date": pd.Timestamp(raw["mark"]["date"])})
        intent = ex.Intent(**{**raw, "mark": mark, "signal_date": pd.Timestamp(raw["signal_date"])})
        if (intent.signal_date != pd.Timestamp(previous["as_of"]) or mark.date != intent.signal_date
                or not isclose(intent.signal_equity, previous["zero_recovery_equity"], abs_tol=.01)
                or intent.side not in ("BUY", "SELL")
                or not 0 <= intent.requested_shares <= intent.desired_shares
                or (intent.side == "SELL" and intent.stock not in marks)):
            raise ValueError("次日委托与原信号不符，停止模拟撮合。")
        marks.setdefault(intent.stock, mark)
        orders.append(flexible_replay.fill(intent, current.get(intent.stock), state(intent.stock), marks, broker,
                                           cost, date, policy, evidence, pending.get("requires_exit", {}),
                                           strict=pending.get("flexible", False)))
    # Opening checks must use yesterday's marks. Apply closing marks only after all fills.
    for s, qty in broker.positions.items():
        if qty:
            statuses[s] = state(s)[0]
            if s in closing:
                marks[s] = closing[s]
            elif s not in marks or statuses[s] != "suspended":
                raise ValueError(f"生产持仓 {s} 缺少当日估值或停牌证明。")
    trades = broker.ledger.to_frame().reindex(columns=[f.name for f in fields(ex.LedgerEntry)])
    trades["signal_date"] = trades.reason.astype("string").str.removeprefix("signal_date=")
    return broker, marks, statuses, stranded, trades, pd.DataFrame(orders, columns=ex._ORDER_COLUMNS)


def _marked(broker, marks, statuses, stranded, previous, day, names) -> list[dict]:
    held = {p["stock"]: p for p in previous["positions"]}
    rows = []
    for s in sorted(set(statuses) | stranded):
        old = held.get(s, {})
        stuck = s in stranded
        mark = marks[s]
        qty = old["shares"] if stuck else broker.shares(s)
        cost = old["cost_price"] if stuck else broker.avg_cost[s]
        status = ("退市受限" if stuck else "停牌" if statuses[s] == "suspended" else
                  "正常" if statuses[s] == "tradable" else "交易状态待核实")
        rows.append({**old, "stock": s, "name": names.get(s, old.get("name", s)), "industry": mark.industry,
                     "board": mark.board, "shares": qty, "cost_price": cost, "status": status,
                     "mark_price": mark.price, "mark_date": mark.date.date().isoformat(),
                     "market_value": qty * mark.price, "restricted": status != "正常", "stranded_delisted": stuck,
                     "pnl": qty * (mark.price - cost), "return_pct": mark.price / cost - 1,
                     "holding_days": old.get("holding_days", 0) + 1, "entry_date": old.get("entry_date", day),
                     "entry_signal_date": old.get("entry_signal_date", previous["as_of"])})
    return sorted(rows, key=lambda row: (-row["market_value"], row["stock"]))


def _advance(source, archive, daily, previous, names) -> dict:
    from .close_portfolio import _activity, _reconcile, _REASONS
    day = daily.date.iloc[-1]
    broker, marks, statuses, stranded, trades, orders = _opening(previous, source, archive, day)
    positions = _marked(broker, marks, statuses, stranded, previous, day, names)
    market = sum(p["market_value"] for p in positions)
    stranded_value = sum(p["market_value"] for p in positions if p["stranded_delisted"])
    equity = broker.cash + market
    if not isfinite(equity) or equity <= 0 or broker.cash < -.01:
        raise ValueError("模拟交接后资金或权益无效。")
    before = dict(date=previous["as_of"], cash=previous["cash"], equity=previous["equity"])
    last = dict(date=day, cash=broker.cash, equity=equity, fees=trades.fee.sum(), fill_count=len(trades),
                order_records=len(orders))
    balance = pd.DataFrame([before, last])
    prior = pd.DataFrame(previous["positions"], columns=["stock", "shares", "market_value"])
    fills, attribution = _activity(balance, prior, positions, trades, orders, names)
    reconciliation = _reconcile(previous, {}, balance.iloc[0], day, prior, orders)
    if reconciliation["status"] == "blocked":
        raise ValueError(reconciliation["message"])
    contributions = {a["stock"]: a["contribution"] for a in attribution}
    bought = set(trades.loc[trades.action.eq("BUY"), "symbol"])
    for p in positions:
        p.update(weight=p["market_value"] / equity, contribution=contributions[p["stock"]],
                 added_today=p["stock"] in bought)
    history = list(previous["history"])
    index = daily.benchmark.iloc[-1] / daily.benchmark.iloc[-2]
    benchmark = history[-1]["benchmark"] * index
    net = equity / previous["equity"] - 1
    drawdown = equity / max(equity, max(row["equity"] for row in history)) - 1
    turnover = sum(t["price"] * t["shares"] for t in fills) / previous["equity"]
    history.append(dict(date=day, equity=equity, benchmark=benchmark, drawdown=drawdown,
                        net_return=net, exposure=(market-stranded_value) / equity, turnover=turnover, fees=last["fees"]))
    failed = orders.loc[orders.filled_shares.lt(orders.requested_shares)]
    return dict(cash=broker.cash, market_value=market, stranded_value=stranded_value, equity=equity,
                zero_recovery_equity=equity-stranded_value, turnover=turnover, fees=last["fees"],
                slippage=orders.modeled_slippage_paid.sum(), net_return=net, total_return=equity / previous["initial_cash"] - 1,
                daily_excess_return=net - (index - 1), excess_return=(equity - benchmark) / previous["initial_cash"],
                drawdown=drawdown, max_drawdown=min(previous["max_drawdown"], drawdown),
                positions=positions, history=history, trades=fills, attribution=attribution,
                execution={"orders": len(orders), "shortfalls": len(failed), "reasons": [
                    f"{r.stock} · {_REASONS.get(r.reason, r.reason) or '未完全成交'}" for r in failed.itertuples()]},
                reconciliation=reconciliation,
                ledger_entries=trades.to_dict("records"),
                order_records=orders.astype(object).where(orders.notna(), None).to_dict("records"))


def _day_details(account: dict, day: str) -> dict:
    """Keep the fields needed for both attribution and the stock overlay, without duplicating full orders."""
    entries = account["ledger_entries"]
    if (len(entries) != len(account["trades"])
            or any(t["date"] != day or t["signal_date"] >= day for t in entries)):
        raise ValueError("连续账户成交日期或信号日不一致。")
    if any(p["mark_date"] > day for p in account["positions"]):
        raise ValueError("连续账户估值日超出日结日期。")
    trades = [{k: t[k] for k in ("symbol", "cash_flow", "action", "signal_date", "shares", "price",
                                 "fee", "position_after", "holding_cost_after")} for t in entries]
    positions = [dict(stock=p["stock"], industry=p["industry"], market_value=p["market_value"],
                      mark_price=p["mark_price"], mark_is_stale=p["mark_date"] != day,
                      position_state="stranded_delisted" if p["stranded_delisted"] else "listed")
                 for p in account["positions"]]
    return dict(trades=trades, positions=positions)


def settlements(account: dict) -> list[dict]:
    """Expand a legacy final attribution row only from its own sealed same-day account, never a later report."""
    tail = list(account.get("continuation", {}).get("settlements", []))
    if tail:
        last = tail[-1]
        if last["date"] != account["as_of"]:
            raise ValueError("连续账户末次日结与账户日期不一致。")
        details = _day_details(account, last["date"])
        for table, rows in details.items():
            if len(rows) != len(last[table]) or any(
                    any(row[k] != v for k, v in old.items()) for row, old in zip(rows, last[table])):
                raise ValueError("连续账户日结明细与归因记录不符。")
        tail[-1] = {**last, **details}
    return tail


def settle(source, archive, daily, previous: dict, identity: dict, names: dict) -> dict:
    """Preserve a settled close or execute T-1's frozen instructions once at T open."""
    day = daily.date.iloc[-1]
    _validate(previous, identity, day, daily.date.iloc[-2])
    new_version = any(previous.get(k) != identity[k] for k in _VERSION)
    same_day = previous["as_of"] == day
    if same_day:
        result = {k: deepcopy(previous[k]) for k in _BALANCES}
        for k in ("ledger_entries", "order_records"):
            if k in previous:
                result[k] = previous[k]
    else:
        result = _advance(source, archive, daily, previous, names)
    # Only project() can attach a score from the new model at this close.
    for position in result["positions"]:
        position.update(score=None, rank=None)
    prior = previous.get("continuation", {})
    if new_version:
        transition = {"anchor": day, "prior_package_id": previous["package_id"],
                      "prior_revision": previous.get("lifecycle_revision"), "slots": {}}
    else:
        transition = dict(prior)
        if not same_day:
            transition["slots"] = previous["plan"].get("rotation_slots", {})
    # Store the opening order's actual owner separately from the new signal owner.
    if not same_day or not prior:
        transition.update(execution_package_id=previous["package_id"],
                          execution_revision=previous.get("lifecycle_revision"),
                          source_ledger=previous["ledger_run_id"])
    else:
        for k in ("execution_package_id", "execution_revision", "source_ledger"):
            transition[k] = prior[k]
    # Period attribution starts with the original sealed ledger. Only the
    # per-day observations after that anchor belong to the carried account.
    transition["base"] = prior.get("base", {"ledger": previous["ledger_run_id"],
                                           "arm": previous["arm"], "through": previous["as_of"]})
    transition["settlements"] = settlements(previous)
    if not same_day:
        transition["settlements"].append({
            "date": day, "signal_package_id": previous["package_id"],
            "modeled_slippage_paid": result["slippage"], "order_records": result["execution"]["orders"],
            **_day_details(result, day),
        })
    result.update(continuation=transition, start=previous["start"], message=f"生产账户连续核验至 {day}。")
    return result


def link_signals(result: dict, previous: dict, plan: dict) -> None:
    """Keep entry evidence tied to the actual signal and suppress cross-model score changes."""
    day = result["history"][-1]["date"]
    changed = result["continuation"]["anchor"] == day
    old = {p["stock"]: p for p in previous["plan"]["items"]}
    for p in [*result["positions"], *plan["items"]]:
        match = old.get(p["stock"], {})
        if "entry_date" in p:
            p["risk_reason"] = p["status"] if p["restricted"] else ""
            if p["entry_date"] == day and day != previous["as_of"]:
                rank, score = match.get("rank"), match.get("score")
                p.update(entry_rank=rank, entry_score=score, entry_package_id=previous["package_id"],
                         entry_reason=f"建仓信号日合格池排名第 {rank}，评分 {score:.4f}"
                         if rank and score is not None else "未找到可比的建仓日排名")
            p.setdefault("entry_package_id", previous["package_id"])
        if previous["as_of"] == day and not changed and "entry_date" in p:
            continue
        rank = None if changed or day == previous["as_of"] else match.get("rank")
        score = None if changed or day == previous["as_of"] else match.get("score")
        p.update(previous_rank=rank, previous_score=score,
                 rank_change=rank-p["rank"] if rank and p.get("rank") else None,
                 score_change=p["score"]-score if score is not None and p.get("score") is not None else None)
