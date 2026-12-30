"""Decision-only T-close projection. Never submit an order or access a T+1 bar."""

from __future__ import annotations

from dataclasses import asdict
from math import isfinite

import pandas as pd

from my_strategy.latent_quant import execution as ex
from my_strategy.latent_quant import flexible_replay
from . import full_rag_replay_tail as tape, market_decisions


def _market(archive, source, day: pd.Timestamp, *, include_status: bool = False) -> tuple:
    """Read marks and prior turnover from the exact tape used by the close ledger."""
    identity = source.report["source"]
    if identity["execution_evidence"] != ex.execution_evidence_identity():
        raise ValueError("成交制度证据与账本不一致。")
    for chunk in identity.get("full_tail", []):
        if day.date().isoformat() in chunk["dates"]:
            root, _ = tape._manifest(archive, chunk)
            tables = {name: pd.read_parquet(root / f"data_snapshots/{name}.parquet")
                      for name in ("market", "roster", "status")}
            break
    else:
        tables = tape.base_tape(archive)
    frame = tables["market"].loc[lambda d: d.date.eq(day)]
    if frame.empty or frame.stock.duplicated().any():
        raise ValueError("收盘行情缺失或同日证券重复。")
    status = tables["status"].loc[lambda d: d.date.eq(day)]
    states = {(r.stock, day): (r.market_status, r.source) for r in status.itertuples()}
    delisted = pd.to_datetime(tables["roster"].set_index("stock").delist_date).dropna().to_dict()
    evidence = ex.load_market_evidence()
    current, marks = {}, {}
    for row in frame.itertuples(index=False):
        current[row.stock] = row
        state, _ = ex._market_status(row.stock, day, row, states, delisted, evidence)
        if (state not in {"suspended", "delisted"} and pd.notna(row.has_trade_price) and row.has_trade_price
                and (pd.isna(row.volume) or row.volume > 0) and ex._positive(row.trade_close)):
            marks[row.stock] = ex.Mark(float(row.trade_close), day, ex._name(row.board) or "unknown",
                                       ex._name(row.industry))
    if include_status:
        return current, marks, states, delisted, evidence
    return current, marks


def _locked(source, arm: str, dates: list[str], stride: int, batches: int) -> set[str]:
    """Recover rotation slots from earlier target lists, including unfilled selections."""
    candidates = market_decisions.read(source, arm, "decision_candidates")
    if candidates is None:
        raise ValueError("缺少历史轮动批次。")
    selected = candidates.loc[candidates.target_weight.gt(0)].groupby("date").stock.agg(set).to_dict()
    positions = source.read(arm, "positions")
    held = positions.loc[positions.position_state.eq("listed")].groupby("date").stock.agg(set).to_dict()
    assigned = {}
    for index in range(0, len(dates), stride):
        date = dates[index]
        batch = (index // stride) % batches
        locked = {s for s, slot in assigned.items() if slot != batch and s in held.get(date, ())}
        if index == len(dates) - 1:
            return locked
        assigned = {s: assigned[s] if s in locked else batch for s in selected.get(date, ())}
    raise ValueError("轮动日期与调仓锚点不符。")


def _budget(intent: ex.Intent, broker: ex.BrokerSimulator, marks: dict, strategy: ex.Strategy) -> dict:
    """Project sells before buys at T marks. No fill, no broker ledger mutation."""
    stock, side = intent.stock, intent.side
    held = broker.shares(stock)
    cost = broker.cost_model
    price = cost.execution_price(side, intent.mark.price)
    shares = intent.requested_shares
    reason = "根据目标权重调整" if intent.target_weight else "退出目标组合"
    if not shares:
        reason = "缺少当日成交额" if intent.prior_amount is None else "流动性上限不足一手"
    elif shares < intent.desired_shares:
        reason = "按成交额参与率限量"
    if side == "BUY" and shares:
        cash = broker.cash - intent.signal_equity * strategy.cash_buffer
        budget = cost.affordable_buy_shares(cash, price)
        room = ex._risk_room(intent, broker, marks, strategy)
        if not held and sum(q > 0 for q in broker.positions.values()) >= strategy.top_n:
            shares, reason = 0, "持仓数量已达上限"
        elif min(budget, room) < shares:
            shares = ex._lot_quantity(min(budget, room), intent.mark.board, side, held)
            reason = "需保留现金缓冲" if budget <= room else "板块或行业集中度受限"
    fee = cost.fees(side, price * shares) if shares else 0.
    delta = shares if side == "BUY" else -shares
    broker.cash -= price * delta + fee
    broker.positions[stock] = held + delta
    action = ("加仓" if held else "买入") if side == "BUY" else ("减仓" if shares < held else "卖出")
    return {"action": action if shares else "暂缓执行", "status": "ready" if shares else "blocked",
            "delta_shares": delta, "amount": intent.mark.price * shares, "requested_shares": intent.requested_shares,
            "estimated_fee": fee, "estimated_slippage": abs(price - intent.mark.price) * shares, "reason": reason}


def _rebalance(source, archive, arm: str, daily: pd.DataFrame, positions: list[dict], known: pd.DataFrame,
               strategy: ex.Strategy, rotation: dict, stride: int, *, plan: dict,
               slots: dict | None, elapsed: int, flexible: dict | None = None) -> tuple[dict, dict]:
    last = daily.iloc[-1]
    day = pd.Timestamp(last.date)
    current, marks = _market(archive, source, day)
    if not set(known.stock).issubset(current):
        raise ValueError("评分与当日行情证券不一致。")
    cost = ex.StudyCostModel(commission=float(last.commission_rate), stamp_tax=float(last.sell_stamp_tax_rate),
                             slippage=float(last.slippage_rate), min_commission=float(last.minimum_commission),
                             transfer_fee=float(last.transfer_fee_rate))
    broker = ex.BrokerSimulator(initial_cash=source.report["settings"]["initial_cash"], cost_model=cost,
                                run_id=source.run_id)
    broker.cash = float(last.cash)
    for row in positions:
        stock = row["stock"]
        if row["stranded_delisted"]:
            marks.pop(stock, None)
            continue
        mark = ex.Mark(row["mark_price"], pd.Timestamp(row["mark_date"]), row["board"], ex._name(row["industry"]))
        if mark.date == day and marks.get(stock) != mark:
            raise ValueError("持仓收盘估值与行情不一致。")
        marks[stock] = mark
        broker.positions[stock] = row["shares"]
    batches = rotation.get("rotation_batches", 1)
    locked = set()
    if batches > 1:
        batch = elapsed // stride % batches
        locked = (_locked(source, arm, daily.date.tolist(), stride, batches) if slots is None else
                  {s for s, slot in slots.items() if slot != batch and broker.shares(s)})
    exposure = float(last.target_exposure)
    if not 0 <= exposure <= 1:
        raise ValueError("目标仓位超出可用范围。")
    restricted = {row["stock"] for row in positions if row["restricted"]}
    pairs = {}
    if flexible is not None:
        if batches != 1:
            raise ValueError("分批轮动策略暂不参与灵活换仓。")
        ranked = ex._qualified(known, strategy).sort_values(["score", "stock"], ascending=[False, True])
        state, targets, intents = flexible_replay.decide(
            flexible["policy"], day, ranked, current, marks, broker, strategy, exposure,
            plan["rebalance_due"], flexible["previous"], flexible["sold"], restricted)
        flexible["state"] = state
        flexible["current"] = current
        pairs = flexible_replay.dependencies(state)
    else:
        targets = ex._targets(known, marks, day, strategy, locked=locked,
                              free_slots=strategy.top_n // batches if batches > 1 else None)
        if locked and rotation.get("locked_band") is not None and exposure == 1:
            targets = ex._rotation_targets(targets, locked, marks, broker, strategy, rotation["locked_band"])
        targets = {s: w * exposure for s, w in targets.items() if w * exposure > 1e-12}
        intents = ex._plan(known, current, marks, broker, day, strategy, targets=targets)
        intents = [i for i in intents if i.stock not in restricted]
    # The budget is indicative. Keep the actual close-known requests separately
    # so tomorrow can enforce opening prices and limits with today's strategy.
    plan["instructions"] = {
        "strategy": asdict(strategy), "cost": asdict(cost),
        "orders": [{**asdict(i), "signal_date": last.date,
                    "mark": {**asdict(i.mark), "date": i.mark.date.date().isoformat()}} for i in intents],
    }
    if slots is not None and batches > 1:
        plan["rotation_slots"] = {s: slots[s] if s in locked else batch for s in targets}
    if pairs:
        plan["instructions"]["requires_exit"] = pairs
    if flexible is not None:
        plan["instructions"]["flexible"] = True
    orders = {}
    for intent in intents:
        if intent.stock in pairs and broker.shares(pairs[intent.stock]):
            orders[intent.stock] = dict(action="暂缓执行", status="blocked", delta_shares=0, amount=0.,
                                        estimated_fee=0., estimated_slippage=0., reason="等待原持仓全部卖出",
                                        requested_shares=intent.requested_shares)
        else:
            orders[intent.stock] = _budget(intent, broker, marks, strategy)
    # The simulator sizes on listed capital only. Express display weights on the
    # same total-equity denominator as the current holdings, including stranded assets.
    return {s: w * last.zero_recovery_equity / last.equity for s, w in targets.items()}, orders


def project(source, archive, arm: str, daily: pd.DataFrame, calendar: list[str], next_day: str | None,
            positions: list[dict], names: dict, strategy: ex.Strategy, rotation: dict, *,
            continuation: dict | None = None, model_shares: dict | None = None,
            flexible: dict | None = None) -> tuple[dict, list]:
    """Generate an indicative plan and a separate watchlist using only released T data."""
    last = daily.iloc[-1]
    day = last.date
    stride = strategy.rebalance_days // rotation.get("rotation_batches", 1)
    # The terminal selection row is always END_OF_EVALUATION, even on a signal date.
    elapsed = (calendar.index(day) - calendar.index(continuation["anchor"]) if continuation else len(daily) - 1)
    offset = -elapsed % stride
    following = offset or stride  # A signal due today is distinct from the next scheduled signal.
    future = calendar[calendar.index(day):]
    execution = future[1] if len(future) > 1 and future[1] == next_day else None
    plan = {"status": "blocked", "signal_date": day, "execution_date": execution,
            "rebalance_due": offset == 0, "target_exposure": None, "items": [],
            "next_rebalance_date": future[following] if execution and len(future) > following else None,
            "next_execution_date": future[following + 1] if execution and len(future) > following + 1 else None}
    slots = continuation["slots"] if continuation else None
    if slots is not None:
        plan["rotation_slots"] = slots
    rows = market_decisions.read(source, arm, day=day)
    if rows is None or rows.empty:
        return dict(plan, message="当日评分证据缺失，暂停计划。"), []
    listed = {r["stock"]: r["shares"] for r in positions if not r["stranded_delisted"]}
    expected = listed if continuation is None else model_shares
    if rows.loc[rows.current_shares.gt(0)].set_index("stock").current_shares.to_dict() != expected:
        return dict(plan, message="决策记录的持股数量与收盘账本不一致，暂停计划。"), []
    known = rows.loc[rows.score.map(lambda s: pd.notna(s) and isfinite(s))]
    if known.empty or len(known) != last.finite_scores or not known.date.eq(day).all():
        return dict(plan, message="当日有效评分不足或日期不符，暂停计划。"), []
    scores = known.set_index("stock").score.to_dict()
    industries = known.set_index("stock").industry.to_dict()
    ranks = ex._candidate_ranks(known, strategy)
    watch = [{"stock": s, "name": names.get(s, s), "industry": industries[s], "rank": ranks[s], "score": scores[s]}
             for s in list(ranks)[:strategy.top_n]]
    held = {r["stock"]: r for r in positions}
    for stock, row in held.items():
        row.update(score=scores.get(stock), rank=ranks.get(stock))
    if not execution:
        return dict(plan, message="日历无法核实下一交易日，暂停计划。"), watch
    if not offset or flexible is not None:
        targets, orders = _rebalance(source, archive, arm, daily, positions, known, strategy, rotation, stride,
                                     plan=plan, slots=slots, elapsed=elapsed, flexible=flexible)
    else:
        targets = {s: r["weight"] for s, r in held.items() if not r["stranded_delisted"]}
        orders = {}
    items = []
    for stock in dict.fromkeys([*orders, *held, *targets]):
        row = held.get(stock, {})
        item = {"stock": stock, "name": names.get(stock, stock), "industry": row.get("industry", industries.get(stock)),
                "weight": row.get("weight", 0.), "target_weight": targets.get(stock, 0.),
                "rank": ranks.get(stock), "score": scores.get(stock), "status": "hold", "action": "持有",
                "amount": 0., "estimated_fee": 0., "delta_shares": 0, "estimated_slippage": 0.,
                "reason": "未到调仓日" if offset else "无需调整或变动不足一手"}
        if row.get("restricted"):
            item.update(status="blocked", action="暂缓执行", target_weight=None, reason=row["status"])
        elif stock in orders:
            item.update(orders[stock])
        elif not row:
            item.update(status="blocked", action="暂缓执行", reason="目标金额不足最小交易单位")
        items.append(item)
    ready = any(r["delta_shares"] for r in items)
    status = "ready" if ready else "hold"
    message = "以收盘价估算，次日开盘复核停牌、涨跌停、资金与集中度。" if ready else "保持现有仓位。"
    if flexible is not None and orders and not ready:
        status, message = "ready", "收盘预算暂缓，按封存请求在次日开盘复核交易限制。"
    elif offset and flexible is not None and orders:
        message = "灵活换仓，次日开盘先卖后买，未完成退出则暂停对应买入。" if ready else "灵活换仓受限，下一交易日重新核验。"
    elif offset:
        message = "未到调仓日，保持现有仓位。"
    elif not ready and any(r["status"] == "blocked" for r in items):
        status, message = "blocked", "受交易限制，暂无可执行调整。"
    return dict(plan, status=status, message=message, items=items, target_exposure=sum(targets.values())), watch
