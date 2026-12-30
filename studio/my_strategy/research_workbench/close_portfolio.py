"""Read-only close accounts from the verified BrokerSimulator / Ledger replay."""

from __future__ import annotations

from collections import Counter
import json
from math import isclose

import pandas as pd

from my_strategy.core.run_context import stable_hash
from my_strategy.latent_quant.execution import Strategy
from my_strategy.validation.signal_timing import validate_signal_execution_timing
from . import close_portfolio_plan, data_update, latent_api, production_backtest as models
from . import production_backtest_run as replay, production_backtest_visuals as visuals
from . import stock_chart_api, stock_score_sources
from .expert_full_rag_round import rotation_options
from .production_backtest_holdings import holdings

_ROLES = ("production", "research_best")
_ERRORS = (latent_api.RouteError, ValueError, KeyError, OSError, TypeError, IndexError, ArithmeticError)
_REASONS = {
    "replacement_not_sold": "原持仓未全部卖出，暂缓买入",
    "unverified_market_status": "未核实开盘交易状态，暂缓执行",
    "suspended": "停牌", "delisted": "已退市", "no_open": "无有效开盘价", "zero_volume_bar": "成交量为零",
    "price_limit": "开盘触及涨跌停", "approximate_price_limit": "开盘触及估算涨跌停",
    "no_limit_reference": "缺少涨跌停参考价", "open_outside_price_band": "开盘价超出价格区间",
    "invalid_limit_ratio": "价格限制比例异常", "cash_buffer": "保留现金缓冲", "concentration": "集中度限制",
    "position_limit": "持仓数量限制", "broker_rejected": "模拟撮合拒绝", "liquidity_below_lot": "流动性不足一手",
    "no_previous_session_liquidity": "无上日流动性证据",
}


def _blocked(run_id: str, day: str, message: str) -> dict:
    return {"status": "blocked", "message": message, "as_of": day, "ledger_run_id": run_id,
            "positions": [], "history": [], "watchlist": [], "trades": [], "attribution": [],
            "risks": [{"level": "error", "title": "账户未核验", "message": message}],
            "plan": {"status": "blocked", "message": message, "items": []},
            "reconciliation": {"status": "unavailable", "message": message, "items": []}}


def _arm(active: dict, role: str, settings: dict, archive) -> str:
    if (active.get("package_id") and active["package_id"] == settings.get("package_id")
            and active["model_id"] == settings["model_id"]):
        if role == settings.get("selection") and active["lifecycle_revision"] != settings["lifecycle_revision"]:
            raise ValueError("策略版本修订号已变化，请重新生成账本。")
        return "candidate"
    if (role == "production" and settings.get("selection") in (None, "research_best")
            and active.get("kind", "expert") == "expert" and not active.get("replay_basis")):
        stock_score_sources._incumbent(active, archive.report["incumbent"])
        return "baseline"
    raise ValueError("账本与当前策略包不一致。")


def _history(daily: pd.DataFrame) -> list[dict]:
    history = daily[["date", "equity", "benchmark", "net_return", "turnover", "fees"]].copy()
    history["drawdown"] = daily.equity / daily.equity.cummax() - 1
    history["exposure"] = daily.listed_market_value / daily.equity
    return history.to_dict("records")


def _activity(daily: pd.DataFrame, prior: pd.DataFrame, positions: list[dict], trades: pd.DataFrame,
              orders: pd.DataFrame, names: dict) -> tuple[list, list]:
    """Reconcile the change in marked value plus cash flows, including full exits."""
    before, last = daily.iloc[-2], daily.iloc[-1]
    if (prior.stock.duplicated().any() or len(trades) != last.fill_count or len(orders) != last.order_records
            or not orders.signal_date.eq(before.date).all() or not trades.signal_date.eq(before.date).all()
            or not isclose(float(trades.fee.sum()), last.fees, abs_tol=.01)
            or not isclose(float(trades.cash_flow.sum()), last.cash - before.cash, abs_tol=.01)):
        raise ValueError("前一交易日信号、当日模拟成交或资金流水无法核对。")
    carried = Counter(prior.set_index("stock").shares.to_dict())
    quantities = Counter()
    pnl = Counter({r.stock: -r.market_value for r in prior.itertuples()})
    for row in positions:
        pnl[row["stock"]] += row["market_value"]
    fills = []
    for t in trades.itertuples():
        pnl[t.symbol] += t.cash_flow
        quantities[t.symbol] += t.shares if t.action == "BUY" else -t.shares
        action = {"BUY": "加仓" if t.position_before else "买入", "REDUCE": "减仓", "SELL": "卖出"}[t.action]
        fills.append({"stock": t.symbol, "name": names.get(t.symbol, t.symbol), "action": action,
                      "price": t.price, "shares": t.shares, "fee": t.fee, "signal_date": t.signal_date, "date": t.date})
    carried.update(quantities)
    if carried != Counter({r["stock"]: r["shares"] for r in positions}):
        raise ValueError("前日持仓与当日模拟成交不能还原期末持仓。")
    if orders.stock.duplicated().any():
        raise ValueError("同日模拟委托重复。")
    for order in orders.itertuples():
        quantities[order.stock] -= order.filled_shares if order.side == "BUY" else -order.filled_shares
    if any(quantities.values()) or not isclose(sum(pnl.values()), last.equity - before.equity, abs_tol=.01):
        raise ValueError("模拟委托、成交与当日损益归因无法核对。")
    attribution = [{"stock": s, "name": names.get(s, s), "pnl": v, "contribution": v / before.equity}
                   for s, v in pnl.most_common()]
    return fills, attribution


def _positions(rows: list[dict], daily, trades, attribution, names) -> list[dict]:
    days = daily.date.tolist()
    entries = trades.loc[trades.position_before.eq(0) & trades.action.eq("BUY")].groupby("symbol").date.max().to_dict()
    contributions = {r["stock"]: r["contribution"] for r in attribution}
    output = []
    for r in rows:
        stock = r["stock"]
        status = "正常"
        if r["stranded_delisted"]:
            status = "退市受限"
        elif r["market_status"] == "suspended":
            status = "停牌"
        elif r["mark_is_stale"] or r["mark_date"] != days[-1]:
            status = "沿用前值"
        elif r["market_status"] != "tradable":
            status = "交易状态待核实"
        output.append({"stock": stock, "name": names.get(stock, stock), "industry": r["industry"],
                       "board": r["board"], "shares": r["shares"], "cost_price": r["cost_per_share"],
                       "mark_price": r["mark_price"], "mark_date": r["mark_date"], "market_value": r["market_value"],
                       "weight": r["market_value"] / daily.equity.iloc[-1], "pnl": r["unrealized_pnl"],
                       "return_pct": r["unrealized_return"], "contribution": contributions[stock],
                       "holding_days": len(days) - days.index(entries[stock]), "entry_date": entries[stock],
                       "entry_signal_date": days[days.index(entries[stock]) - 1] if days.index(entries[stock]) else None,
                       "score": None, "status": status,
                       "restricted": status != "正常", "stranded_delisted": r["stranded_delisted"]})
    return output


def _reconcile(previous: dict | None, identity: dict, before, day: str, prior, orders) -> dict:
    missing = {"status": "unavailable", "items": []}
    if not previous or previous.get("as_of") != before.date or previous.get("status") != "ready":
        return dict(missing, message="无上一交易日已核验日报，展示当日账本成交。")
    if any(previous.get(k) != v for k, v in identity.items()):
        return dict(missing, message="策略版本或模拟账户配置已切换，不跨版本对账。")
    if (not isclose(previous["cash"], before.cash, abs_tol=.01)
            or not isclose(previous["equity"], before.equity, abs_tol=.01)
            or {r["stock"]: r["shares"] for r in previous["positions"]} != prior.set_index("stock").shares.to_dict()):
        return {"status": "blocked", "items": [], "message": "前日现金、权益或持仓与本次账本起点不符，暂停计划。"}
    plan = previous.get("plan") or {}
    if (plan.get("signal_date") != before.date or plan.get("execution_date") != day
            or plan.get("status") not in {"ready", "hold"}):
        return dict(missing, message="无对应本交易日的有效预案。")
    planned = {r["stock"]: r["delta_shares"] for r in plan["items"] if r["delta_shares"]}
    actual = {r.stock: r for r in orders.itertuples()}
    items = []
    for stock in sorted(planned.keys() | actual.keys()):
        order = actual.get(stock)
        filled = (order.filled_shares if order.side == "BUY" else -order.filled_shares) if order else 0
        difference = filled - planned.get(stock, 0)
        reason = _REASONS.get(order.reason, order.reason) if order else "未产生委托"
        items.append({"stock": stock, "planned_shares": planned.get(stock, 0), "filled_shares": filled,
                      "difference": difference, "order_status": order.status if order else None,
                      "reason_code": order.reason if order else None,
                      "reason": reason or ("股数差异" if difference else "一致")})
    count = sum(bool(r["difference"]) for r in items)
    return {"status": "difference" if count else "matched", "items": items,
            "message": f"与前一交易日预案相比，{count} 只证券成交股数有差异。" if count else
                       ("预案与模拟成交股数一致。" if items else "前日无调整计划，当日无成交。")}


def _risks(positions, strategy: Strategy, last, plan, reconciliation) -> list[dict]:
    risks = []
    if plan["status"] == "blocked":
        risks.append({"level": "error", "title": "暂停执行", "message": plan["message"]})
    if reconciliation["status"] == "difference":
        risks.append({"level": "warning", "title": "成交差异", "message": reconciliation["message"]})
    if last.stranded_delisted_value:
        risks.append({"level": "warning", "title": "退市受限资产",
                      "message": f"按末次估值保留 {last.stranded_delisted_value:,.2f} 元，已排除在可调仓资金之外。"
                                 f"按零回收计权益 {last.zero_recovery_equity:,.2f} 元。"})
    restricted = [r["stock"] for r in positions if r["restricted"] and not r["stranded_delisted"]]
    if restricted:
        risks.append({"level": "warning", "title": "持仓交易受限", "message": "、".join(restricted) + " 暂缓调整。"})
    for key, title, limit in (("stock", "个股", strategy.max_weight), ("industry", "行业", strategy.max_industry_weight),
                              ("board", "板块", strategy.max_board_weight)):
        weights = Counter()
        for row in positions:
            if not row["stranded_delisted"] and row[key]:
                weights[row[key]] += row["market_value"] / last.zero_recovery_equity
        high = []
        for symbol, weight in weights.items():
            if weight <= limit + 1e-9:
                continue
            members = [r for r in positions if r[key] == symbol and not r["stranded_delisted"]]
            note = ("调仓成交后超限，核对成交与价格变化" if any(r.get("added_today") for r in members)
                    else "无新增买入，复核市值漂移与受限仓位")
            high.append(f"{symbol} {weight:.2%}（{note}）")
            for row in members:
                row["risk_reason"] = "；".join(filter(None, [row.get("risk_reason"), f"{title}权重超限，{note}"]))
        if high:
            risks.append({"level": "warning", "code": key, "title": f"{title}权重偏高",
                          "message": f"{'、'.join(high)}，超过调仓上限 {limit:.2%}。"})
    return risks


def _position_evidence(source, arm: str, positions: list[dict], plan: dict, before: str, trades, strategy) -> None:
    """Attach archived ranks for the original entry decision and preceding close, never the entry fill bar."""
    dates = {before, *(p["entry_signal_date"] for p in positions if p["entry_signal_date"])}
    snapshots = {}
    for date in dates:
        frame = close_portfolio_plan.market_decisions.read(source, arm, day=date)
        if frame is None or frame.empty:
            continue
        if frame.stock.duplicated().any() or not frame.date.eq(date).all():
            raise ValueError("持仓来源评分重复或日期错位。")
        # Non-rebalance rows have no persisted global_rank. Use the same frozen cross-section as T.
        ranks = close_portfolio_plan.ex._candidate_ranks(frame.loc[frame.score.notna()], strategy)
        snapshots[date] = {r.stock: (float(r.score) if pd.notna(r.score) else None, ranks.get(r.stock))
                           for r in frame.itertuples()}
    bought = set(trades.loc[trades.action.eq("BUY"), "symbol"])
    for row in [*positions, *plan["items"]]:
        stock = row["stock"]
        old, rank = snapshots.get(before, {}).get(stock, (None, None))
        row.update(previous_rank=rank, previous_score=old,
                   rank_change=rank - row["rank"] if rank and row.get("rank") else None,
                   score_change=row["score"] - old if old is not None and row.get("score") is not None else None)
        if "entry_date" in row:
            score, order = snapshots.get(row["entry_signal_date"], {}).get(stock, (None, None))
            row.update(entry_rank=order, entry_score=score, added_today=stock in bought,
                       entry_reason=f"建仓信号日合格池排名第 {order}，评分 {score:.4f}"
                       if order and score is not None else "未找到可比的建仓日排名",
                       risk_reason=row["status"] if row["restricted"] else "")


def _account(source, archive, role, day, next_day, previous, calendar, names, *, active=None, frozen=False) -> dict:
    active = active or models.current_model(selection=role)
    settings = source.report["settings"]
    arm = _arm(active, role, settings, archive)
    model = replay._historical_model(archive, arm)
    strategy = Strategy(**replay._historical_portfolio(model))
    rotation = rotation_options(model)
    daily = source.read(arm, "daily")
    if (len(daily) < 2 or daily.date.tolist() != [d for d in calendar if settings["start"] <= d <= day]
            or daily.date.iloc[-1] != day or (daily.equity <= 0).any() or (daily.benchmark <= 0).any()):
        raise ValueError("账本交易日不连续或净值无效。")
    snapshot = holdings(source, f"account={arm}")
    if (snapshot["as_of"] != day or snapshot["summary"]["status"] != "verified"
            or not snapshot["reconciliation"]["passed"]):
        raise ValueError("持仓成本、资金或期末市值未通过账本核验。")
    before, last = daily.iloc[-2], daily.iloc[-1]
    prior = source.read(arm, "positions").loc[lambda d: d.date.eq(before.date)]
    orders = source.read(arm, "orders").loc[lambda d: d.date.eq(day)]
    trades = source.read(arm, "trades")
    if not trades.empty and not validate_signal_execution_timing(
            trades, signal_time_col="signal_date", execution_time_col="date")["ok"]:
        raise ValueError("模拟成交时间未晚于信号日。")
    fills, attribution = _activity(daily, prior, snapshot["holdings"], trades.loc[trades.date.eq(day)], orders, names)
    positions = _positions(snapshot["holdings"], daily, trades, attribution, names)
    history = _history(daily)
    identity = {"model_id": active["model_id"], "package_id": active["package_id"], "cost": source.cost,
                "lifecycle_revision": active.get("lifecycle_revision"),
                "start": settings["start"], "initial_cash": settings["initial_cash"],
                "commission_bps": settings["commission_bps"], "slippage_bps": settings["slippage_bps"]}
    carry = {}
    model_shares = {p["stock"]: p["shares"] for p in positions if not p["stranded_delisted"]}
    if role == "production" and previous and (previous.get("continuation") or any(
            previous.get(k) != identity[k] for k in ("model_id", "package_id", "lifecycle_revision"))):
        from . import close_portfolio_carry
        carry = close_portfolio_carry.settle(source, archive, daily, previous, identity, names)
        carry["model_history"] = history
        positions = carry["positions"]
        # Keep the verified model's score count, fee schedule and exposure policy.
        daily = daily.copy()
        for key in ("cash", "equity", "zero_recovery_equity"):
            daily.loc[daily.index[-1], key] = carry[key]
        last = daily.iloc[-1].copy()
        last["stranded_delisted_value"] = carry["stranded_value"]
        reconciliation = carry["reconciliation"]
    else:
        reconciliation = _reconcile(previous, identity, before, day, prior, orders)
    try:
        plan, watch = close_portfolio_plan.project(source, archive, arm, daily, calendar, next_day,
                                                  positions, names, strategy, rotation,
                                                  continuation=carry.get("continuation"), model_shares=model_shares)
    except _ERRORS as exc:
        plan = {"status": "blocked", "message": f"预案未通过核验。{_reason(exc)}", "items": [], "recoverable": True}
        watch = []
    if reconciliation["status"] == "blocked":
        plan = {"status": "blocked", "message": reconciliation["message"], "items": []}
    if carry:
        close_portfolio_carry.link_signals(carry, previous, plan)
    else:
        _position_evidence(source, arm, positions, plan, before.date, trades.loc[trades.date.eq(day)], strategy)
    failed = orders.loc[orders.filled_shares.lt(orders.requested_shares)]
    if plan["status"] == "ready" and any(
            r.get("delta_shares", 0) > 0 and (r.get("target_weight") or 0) > strategy.max_weight + 1e-9
            for r in plan["items"]):
        plan = {"status": "blocked", "message": "新增买入目标超过单股上限，暂停调仓。", "items": []}
    initial = settings["initial_cash"]
    result = {**identity, "status": "ready", "message": f"已核验 {len(history)} 个交易日的模拟账本。",
              "execution": {"orders": len(orders), "shortfalls": len(failed), "reasons": [
                  f"{r.stock} · {_REASONS.get(r.reason, r.reason) or '未完全成交'}" for r in failed.itertuples()]},
              "limits": {"stock": strategy.max_weight, "industry": strategy.max_industry_weight,
                         "board": strategy.max_board_weight, "cash_buffer": strategy.cash_buffer},
              "as_of": day, "label": active["label"], "ledger_run_id": source.run_id, "arm": arm,
              "equity": last.equity, "cash": last.cash, "market_value": last.market_value,
              "stranded_value": last.stranded_delisted_value, "zero_recovery_equity": last.zero_recovery_equity,
              "net_return": last.net_return, "total_return": last.equity / initial - 1,
              "daily_excess_return": last.net_return - (last.benchmark / before.benchmark - 1),
              "excess_return": (last.equity - last.benchmark) / initial,
              "drawdown": history[-1]["drawdown"], "max_drawdown": min(r["drawdown"] for r in history),
              "turnover": last.turnover,
              "fees": last.fees, "slippage": last.modeled_slippage_paid, "positions": positions, "plan": plan,
              "history": history, "trades": fills, "attribution": attribution,
              "reconciliation": reconciliation, "watchlist": watch, **carry}
    if role == "production":
        from . import close_flexible
        close_flexible.attach(source, archive, daily, calendar, result, previous, names, strategy, rotation, model_shares,
                              frozen=frozen)
    result["risks"] = _risks(positions, strategy, last, result["plan"], reconciliation)
    json.dumps(result, allow_nan=False)
    return result


def _reason(exc: Exception) -> str:
    if isinstance(exc, latent_api.RouteError):
        return str(exc)
    if isinstance(exc, ValueError) and "\u4e00" <= str(exc)[:1] <= "\u9fff":
        return str(exc)
    return f"账本或证据无法核验（{type(exc).__name__}）。"


def _open_ledger(run_id: str, day: str, selection: str | None):
    source = visuals.open_run(run_id)
    archive = models._pinned(source.model_id, None)
    settings, proof = source.report["settings"], source.report["source"]
    if (source.run_id != run_id or settings["end"] != day or settings["start"] != archive.metadata["start"]
            or len(source.folds) != 1 or source.folds[0]["id"] != "confirmation" or settings["symbols"]
            or "rebalance" in settings or settings.get("selection") != selection or settings["model_id"] != source.model_id
            or settings["cost"] != archive.metadata["default_cost"] or source.cost != settings["cost"]
            or proof["study_report"] != stable_hash(archive.report)
            or proof["study_run_id"] != archive.metadata["run_id"]):
        raise ValueError("收盘日期、起始锚点、策略来源或账本范围不符。")
    return source, archive


def build_accounts(run_id: str | dict[str, str], day: str, next_day: str | None, previous: dict | None, *,
                   native_baseline: bool = False) -> dict:
    """Read continuous close-ledger accounts through day and compare prior report plans.

    No writes. A failed identity or ledger check blocks that lane. A missing calendar
    successor or signal blocks only the next-session plan, retaining verified balances.
    """
    separate = isinstance(run_id, dict)
    ids = run_id if separate else dict.fromkeys(_ROLES, run_id)
    try:
        if separate and (set(ids) != set(_ROLES) or any(not isinstance(k, str) or not k for k in ids.values())
                         or ids["production"] == ids["research_best"]):
            raise ValueError("生产与研究账本编号缺失或重复。")
        shared = None if separate else _open_ledger(run_id, day, "research_best")
        calendar = data_update.trading_sessions().strftime("%Y-%m-%d").tolist()
        names = stock_chart_api._roster_names()
    except _ERRORS as exc:
        return {role: _blocked(ids.get(role, ""), day, _reason(exc)) for role in _ROLES}
    output = {}
    for role in _ROLES:
        try:
            selection = None if native_baseline and role == "production" else role
            source, archive = shared or _open_ledger(ids[role], day, selection)
            prior = (previous or {}).get("accounts", {}).get(role)
            output[role] = _account(source, archive, role, day, next_day, prior, calendar, names)
            if native_baseline and role == "production" and output[role].get("arm") != "baseline":
                raise ValueError("独立原生生产账本缺少对应基线。")
        except _ERRORS as exc:
            output[role] = _blocked(ids[role], day, _reason(exc))
    return output
