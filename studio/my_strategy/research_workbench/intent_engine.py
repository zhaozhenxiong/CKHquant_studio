"""Close-to-next-open, long-only personal simulations. No real order gateway."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from datetime import date
from math import floor, isfinite
import json
import re

import pandas as pd

from my_strategy.core.run_context import RunContext
from my_strategy.execution import BrokerSimulator, Order
from my_strategy.latent_quant import execution as ex
from . import intent_prices


def _number(value, name, low=0, high=float("inf")):
    if type(value) not in (float, int) or not isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name}超出有效范围。")
    return float(value)


def _events(config, end):
    mode, policy = config["mode"], config["policy"]
    if (mode not in {"track", "manual", "backtest"} or policy not in {"equal", "weight", "model"}
            or config["model"] not in {"production", "research_best"}):
        raise ValueError("不支持的个人组合模式、权重或模型。")
    _number(config["initial_cash"], "初始现金", 0 if mode == "manual" else .01)
    for field in ["max_weight", "industry_limit", "cash_buffer"]:
        _number(config[field], field, 0, 1)
    if type(config["rebalance"]) is not int or config["rebalance"] < 0:
        raise ValueError("调仓周期须为非负整数。")
    for field in ["fee_bps", "slippage_bps"]:
        _number(config[field], field, 0, 9999)
    allocations, flows, codes = {}, defaultdict(float), set()
    for event in config["events"]:
        day = event["date"]
        if date.fromisoformat(day).isoformat() != day:
            raise ValueError("事件日期无效。")
        if day > end:
            continue
        if event["type"] == "flow":
            flows[day] += _number(event["amount"], "资金流", -float("inf"))
            continue
        if event["type"] != "allocation" or not isinstance(event["items"], list) or day in allocations:
            raise ValueError("每个交易日只接受一份完整持仓或目标快照。")
        items = {}
        for row in event["items"]:
            stock = row["stock"]
            if not re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", stock) or stock in items:
                raise ValueError("股票代码无效或同日重复。")
            if mode == "manual":
                if type(row["shares"]) is not int or row["shares"] <= 0:
                    raise ValueError("手工持仓股数须为正整数。")
                _number(row["cost"], "持仓成本", 0)
            elif policy == "weight":
                _number(row["weight"], "目标权重", 0, 1)
            items[stock] = row
        if mode != "manual" and policy == "weight" and sum(r["weight"] for r in items.values()) > 1 + 1e-9:
            raise ValueError("目标权重合计不能超过 100%。")
        allocations[day] = items
        codes.update(items)
    if not allocations or any(d < min(allocations) for d in flows):
        raise ValueError("缺少起始快照，或资金变动早于起始快照。")
    return allocations, flows, sorted(codes)


def _targets(config, tape, day, items, marks, policy):
    if not items:
        return {}
    if policy == "weight":
        weights = {s: row["weight"] for s, row in items.items()}
    elif policy == "equal":
        weights = dict.fromkeys(items, 1 / len(items))
    else:
        if tape.model_error and day == tape.days[-1]:
            raise ValueError(tape.model_error)
        ranks = []
        for stock in items:
            if tape.state(day, stock) in {"suspended", "delisted"}:
                continue
            score = tape.scores.get((day, stock))
            if score is None:
                raise ValueError(f"{day} {stock} 缺少同日冻结评分，不使用其他日期补齐。")
            if score[1] is not None:
                ranks.append((score[1], stock))
        n = len(ranks)
        # The archive orders equal scores by code. Do not turn that order into a weight preference.
        groups_by_score = defaultdict(list)
        for i, (_, stock) in enumerate(sorted(ranks)):
            groups_by_score[tape.scores[day, stock][0]].append((stock, (n-i)*2/(n*(n+1))))
        weights = {}
        for tied in groups_by_score.values():
            mean = sum(weight for _, weight in tied) / len(tied)
            weights.update({s: mean for s, _ in tied})
    scale = min(1., (1 - config["cash_buffer"]) / (sum(weights.values()) or 1.))
    groups = defaultdict(list)
    for s in weights:
        weights[s] = min(config["max_weight"], weights[s] * scale)
        groups[marks[s].industry if s in marks else "unknown"].append(s)
    for members in groups.values():
        total = sum(weights[s] for s in members)
        if total > config["industry_limit"]:
            for s in members:
                weights[s] *= config["industry_limit"] / total
    return weights


def _project(config, tape, day, broker, marks, items, equity, policy, due, overrides=None):
    """Fix target quantities using close prices only. Blocked capital is not sold in advance."""
    targets = _targets(config, tape, day, items, marks, policy) if due else {}
    rows, pending = [], []
    funds = broker.cash
    overrides = overrides or {}
    for stock in sorted(set(items) | set(overrides) | {s for s, q in broker.positions.items() if q}):
        held = broker.shares(stock)
        bar = marks.get(stock)
        price = bar.trade_close if bar else None
        state = tape.state(day, stock)
        if state == "missing":
            raise ValueError(f"{day} {stock} 缺少核验价格或非交易证据。")
        weight = held * (price or 0.) / equity
        target = overrides.get(stock, targets.get(stock, 0.) if due else weight)
        wanted = floor(target * equity / price) if (due or stock in overrides) and price else held
        side = "SELL" if wanted < held else "BUY"
        size = ex._lot_quantity(abs(wanted-held), bar.board, side, held) if bar else 0
        blocked = state != "tradable"
        change = 0 if blocked else size if side == "BUY" else -size
        reason = {"suspended":"停牌", "delisted":"退市受限"}.get(state)
        if not reason:
            reason = ("按目标权重调整" if size else "无需调整或不足最小交易单位") if due else "持有至下一次变更或调仓"
            if stock in overrides:
                reason = "灵活调仓 · " + ("连续走弱" if held else "筛选替代股" if target else "冷却中")
        score, rank = tape.scores.get((day, stock), (None, None))
        row = dict(stock=stock, name=tape.names.get(stock) or stock, weight=weight, target_weight=target,
                   score=score, rank=rank,
                   status="blocked" if blocked else "hold", action="暂缓" if blocked else "持有",
                   delta_shares=change, reason=reason, amount=0., estimated_fee=0., estimated_slippage=0.)
        rows.append(row)
    rows.sort(key=lambda r: (r["delta_shares"] >= 0, -r["target_weight"], r["stock"]))
    for row in rows:
        change, stock = row["delta_shares"], row["stock"]
        if not change:
            continue
        bar, cost = marks[stock], broker.cost_model
        side = "BUY" if change > 0 else "SELL"
        price = cost.execution_price(side, bar.trade_close)
        if change > 0:
            room = max(0., funds - equity * config["cash_buffer"])
            size = min(change, cost.affordable_buy_shares(room, price))
            change = ex._lot_quantity(size, bar.board, side, broker.shares(stock))
            if not change:
                row.update(delta_shares=0, status="blocked", action="暂缓", reason="可用现金不足最小交易单位")
                continue
        fee = cost.fees(side, abs(change) * price)
        funds -= change * price + fee
        row.update(action="买入" if change > 0 else "卖出", status="ready", delta_shares=change,
                   amount=abs(change)*bar.trade_close, estimated_fee=fee,
                   estimated_slippage=abs(change)*abs(price-bar.trade_close))
        liquidity = (bar.volume or 0.) * bar.trade_close if stock in overrides else None
        pending.append(ex.Intent(stock, side, pd.Timestamp(day), ex.Mark(bar.trade_close, pd.Timestamp(day),
            bar.board, bar.industry), equity, row["target_weight"], broker.shares(stock)+change, abs(change),
            liquidity, reason=row["reason"]))
    status = "ready" if pending else "blocked" if any(r["status"] == "blocked" for r in rows) else "hold"
    message = {"ready":"按收盘价预估，下个交易日开盘复核。", "blocked":"存在受限项目，未生成可执行委托。",
               "hold":"维持持仓。"}[status]
    return pending, dict(status=status, signal_date=day, execution_date=tape.next_day if pending else None,
                         estimated_cash=funds, message=message, items=rows)


def _open(tape, day, broker, marks, pending, config, pairs=None):
    """Settle effective factor steps on prior holdings, then fill close-sized orders."""
    ratios, adjustments, orders, changes = {}, [], [], defaultdict(float)
    open_marks = {}
    for stock in sorted({i.stock for i in pending} | {s for s,q in broker.positions.items() if q}):
        open_marks[stock] = marks[stock].trade_close
        if tape.state(day, stock) != "tradable":
            continue
        bar = tape.bars[day, stock]
        open_marks[stock] = bar.trade_open
        ratio = bar.factor / marks[stock].factor
        if abs(ratio - 1) < 1e-9:
            continue
        ratios[stock] = ratio
        held = broker.shares(stock)
        if held:
            equivalent = held * ratio
            shares = floor(equivalent + 1e-8)
            cash = max(0., equivalent-shares) * bar.trade_open
            broker.positions[stock] = shares
            broker.avg_cost[stock] /= ratio
            broker.cash += cash
            changes[stock] += cash
            adjustments.append(dict(stock=stock, date=day, ratio=ratio, before=held, after=shares, cash=cash))
    for intent in pending:
        stock, side, cost = intent.stock, intent.side, broker.cost_model
        bar = tape.bars.get((day, stock))
        state = tape.state(day, stock)
        if state == "missing":
            raise ValueError(f"{day} {stock} 无开盘或停牌证据。")
        ratio = ratios.get(stock, 1.)
        held = broker.shares(stock)
        requested = abs(floor(intent.desired_shares * ratio + 1e-8) - held)
        # Supply only the opening quote and effective pre-close reference to the exchange check.
        if ratio != 1 and not bar.provider_preclose:
            bar = replace(bar, provider_preclose=intent.mark.price / ratio)
        check = ex._opening_check(bar, intent, pd.Timestamp(day), state, tape.evidence)
        reason, filled, slippage, price = check.reason, 0, 0., None
        if side == "BUY" and pairs and stock in pairs and broker.shares(pairs[stock]):
            reason = "配对卖出未完成，取消替代买入"
        if not reason:
            price = cost.execution_price(side, bar.trade_open)
            if check.upper and check.lower:
                price = min(check.upper, max(check.lower, price))
            quantity = requested
            limited = False
            if intent.prior_amount is not None:
                cap = floor(.02 * intent.prior_amount * ratio / intent.mark.price)
                limited = cap < quantity
                quantity = min(quantity, cap)
            if side == "BUY":
                # A blocked sale still consumes industry and cash headroom. Use only known
                # opening marks, never today's closing valuation, when reducing a buy.
                equity = broker.equity(open_marks)
                industry_value = sum(broker.market_value(s, p) for s,p in open_marks.items()
                                     if marks[s].industry == intent.mark.industry)
                room = min(equity*config["max_weight"] - held*bar.trade_open,
                           equity*config["industry_limit"] - industry_value)
                budget = max(0., broker.cash - config["cash_buffer"] * equity)
                quantity = min(quantity, cost.affordable_buy_shares(budget, price),
                               max(0, floor(room / bar.trade_open + 1e-8)))
            else:
                quantity = min(quantity, held)
            quantity = ex._lot_quantity(quantity, bar.board, side, held)
            entry = broker.submit(Order(day, stock, side, quantity, price, intent.reason, intent.target_weight),
                                  mark_price=bar.trade_open, equity_before=intent.signal_equity) if quantity else None
            if entry:
                # BrokerSimulator's per-order equity marks just the traded instrument.
                entry.equity_after = broker.equity(open_marks)
                filled = entry.shares
                changes[stock] += entry.cash_flow
                slippage = abs(entry.price - bar.trade_open) * filled
            if filled < requested:
                reason = "前日成交量限制" if limited else "现金、集中度上限或最小交易单位限制"
        reason = {"suspended":"停牌", "delisted":"退市", "price_limit":"开盘触及涨跌停",
                  "approximate_price_limit":"开盘触及估算涨跌停", "no_open":"缺开盘价"}.get(reason, reason)
        orders.append(dict(date=day, signal_date=intent.signal_date.date().isoformat(), stock=stock, action=side,
                           shares=requested, filled_shares=filled, reason=reason or "按计划模拟成交",
                           status="filled" if filled and filled == requested else "partial" if filled else "blocked",
                           slippage=slippage, price=price, limit_basis=check.basis))
    return orders, changes, adjustments


def _simulate(config, tape, allocations, flows, policy, *, snapshots=None, rotation=None):
    manual = policy == "manual"
    cost = ex.StudyCostModel(commission=config["fee_bps"]/10000, slippage=config["slippage_bps"]/10000)
    cash = config["initial_cash"]
    broker = BrokerSimulator(initial_cash=cash or 1, cost_model=cost, run_id=config["run_id"])
    broker.cash = cash
    history, orders, pending, adjustments = [], [], [], []
    missed = []
    marks, items, previous, totals = {}, {}, {}, defaultdict(float)
    base, nav, peak, frequency = cash, 1., 1., config["rebalance"]
    for index, day in enumerate(tape.days):
        opened, changes, corporate = _open(tape, day, broker, marks, pending, config,
                                            rotation.pairs if rotation else None)
        orders.extend(opened)
        adjustments.extend(corporate)
        if day in allocations:
            items, anchor = allocations[day], index
        scope = set(items) | {s for s,q in broker.positions.items() if q}
        for stock in sorted(scope):
            state = tape.state(day, stock)
            if state == "tradable":
                marks[stock] = tape.bars[day, stock]
            elif state == "missing" or (stock not in marks and (manual or broker.shares(stock))):
                raise ValueError(f"{day} {stock} 缺少可核验估值，已停止发布。")
        incoming = flows.get(day, 0.)
        broker.cash += incoming
        if broker.cash < 0:
            raise ValueError(f"{day} 现金不足，无法完成转出。")
        flow = incoming
        if manual and day in allocations:
            for s in sorted(scope):
                record = items.get(s, {})
                quantity = record.get("shares", 0)
                delta = quantity - broker.shares(s)
                value = delta * marks[s].trade_close
                changes[s] -= value
                flow += value
                broker.positions[s] = quantity
                broker.avg_cost[s] = record.get("cost", 0.)
        values = {s: q*marks[s].trade_close for s,q in broker.positions.items() if q}
        equity = broker.cash + sum(values.values())
        if equity <= 0 or not isfinite(equity):
            raise ValueError(f"{day} 组合净资产必须为正。")
        pnls = {s: values.get(s,0.) - previous.get(s,0.) + changes.get(s,0.)
                for s in sorted(set(values) | set(previous) | set(changes))}
        pnl = equity - base - flow
        if abs(sum(pnls.values()) - pnl) > .01:
            raise ValueError("持仓损益与现金账本无法核对。")
        for s, value in pnls.items():
            totals[s] += value
        daily = pnl / base if index else 0.
        nav *= 1 + daily
        peak = max(peak, nav)
        benchmark = tape.benchmark[day] / tape.benchmark[tape.days[0]] - 1
        fees = sum(e.fee for e in broker.ledger.entries[-len(opened):] if e.date == day) if opened else 0.
        history.append(dict(date=day, equity=equity, cash=broker.cash, market_value=sum(values.values()), flow=flow,
                            pnl=pnl, net_return=daily, total_return=nav-1, drawdown=nav/peak-1,
                            benchmark_return=benchmark, excess_return=nav-1-benchmark,
                            exposure=sum(values.values())/equity, fees=fees, slippage=sum(o["slippage"] for o in opened)))
        due = not manual and (day in allocations or bool(frequency and (index-anchor) % frequency == 0))
        if snapshots is not None:
            snapshots.append((day, values, equity, items, day in allocations, due))
        tracked = config["mode"] == "track" and policy == config["policy"] == "model" and due
        pin = tape.source.get("signals", {}).get(day, {})
        awaiting = tracked and day == tape.days[-1] and bool(tape.model_error)
        late = policy == "model" and due and pin.get("missed_open")
        excluded = pin.get("blocked_scores") if tracked else None
        if tracked and day == tape.days[-1] and not awaiting and not late:
            excluded = [s for s in items if tape.state(day,s) == "tradable" and (day,s) not in tape.scores]
            if excluded:
                # Keep an explicit no-order decision for subsequent sessions.
                tape.source["signals"][day] = dict(pin, blocked_scores=excluded)
        if late:
            missed.append(day)
        overrides = None
        if rotation:
            overrides = rotation.step(day, values, equity, items, day in allocations, due)
            if awaiting or late or excluded:
                overrides.clear()
                rotation.pairs.clear()
                rotation.state["actions"].clear()
            for s in overrides:
                if tape.state(day, s) == "tradable":
                    marks[s] = tape.bars[day, s]
        pending, plan = _project(config, tape, day, broker, marks, items, equity, policy,
                                 due and not (awaiting or late or excluded), overrides)
        if late:
            plan.update(status="blocked", message="开盘前未取得可执行评分，不补发历史委托。")
        elif awaiting:
            plan.update(status="pending", message="已完成收盘估值，等待正式评分后生成调仓预案。")
        elif excluded:
            plan.update(status="blocked", message=f"{'、'.join(excluded)} 未进入合格评分池，本次不生成模型调仓委托。")
        prior = config.get("_previous") or {}
        if (not rotation and policy == "model" and config["policy"] == "model" and day == prior.get("date")
                and day < tape.days[-1] and day < config.get("_change_day", "9999-12-31")
                and prior["plan"].get("status") != "pending"):
            def order_key(value):
                return sorted((r["stock"], r["delta_shares"]) for r in value["items"] if r["delta_shares"])
            if order_key(plan) != order_key(prior["plan"]):
                raise ValueError("已封存的个人组合待执行指令发生变化，暂停续算。")
        if index == 0:
            base = equity
        if day != tape.days[-1]:
            previous, base = values, equity
    trades = broker.ledger.to_frame().to_dict("records")
    by_order = {(o["date"],o["stock"]):o for o in orders}
    for t in trades:
        order = by_order[t["date"],t["symbol"]]
        t.update(stock=t["symbol"], signal_date=order["signal_date"], slippage=order["slippage"])
    positions, risks = [], []
    if missed:
        risks.append(dict(level="warning", title="调仓缺少及时评分",
                          message=f"{'、'.join(missed)} 未执行模型调仓，未补发历史委托。"))
    industries = defaultdict(float)
    for stock, value in sorted(values.items(), key=lambda item: -item[1]):
        bar, basis = marks[stock], broker.avg_cost[stock]
        status = {"suspended":"停牌，沿用前次估值", "delisted":"退市受限，沿用末次估值"}.get(tape.state(day,stock), "正常")
        qty = broker.shares(stock)
        weight = value/equity
        industries[bar.industry] += weight
        score, rank = tape.scores.get((day,stock), (None,None))
        positions.append(dict(stock=stock, name=tape.names.get(stock) or stock, industry=bar.industry,
                              shares=qty, cost_price=basis, mark_price=bar.trade_close, market_value=value,
                              weight=weight, pnl=value-qty*basis, return_pct=bar.trade_close/basis-1 if basis else None,
                              contribution=pnls[stock]/base, daily_pnl=pnls[stock], status=status, score=score, rank=rank))
        if status != "正常" or weight > config["max_weight"] + 1e-8:
            risks.append(dict(level="warning", title=stock, message=status if status != "正常" else "单股权重超限。"))
    for industry, weight in industries.items():
        if weight > config["industry_limit"] + 1e-8:
            risks.append(dict(level="warning",title="行业权重超限",message=f"{industry} · {weight:.2%}"))
    if broker.cash/equity < config["cash_buffer"] - 1e-8:
        risks.append(dict(level="warning", title="现金缓冲不足", message=f"当前现金占比 {broker.cash/equity:.2%}。"))
    failures = sum(o["status"] != "filled" for o in orders)
    if failures:
        risks.append(dict(level="attention",title="未完全成交",message=f"累计 {failures} 笔委托未完全成交，请查看委托原因。"))
    attribution = [dict(stock=s,name=tape.names.get(s) or s,pnl=pnls.get(s,0.),contribution=pnls.get(s,0.)/base,
                        total_pnl=value) for s,value in totals.items()]
    if manual:
        plan["message"] = "按手工快照估值，不自动生成买卖。"
    last = history[-1]
    return {**last, "total_pnl":sum(r["pnl"] for r in history), "fees":sum(t["fee"] for t in trades),
            "slippage":sum(t["slippage"] for t in trades), "max_drawdown":min(r["drawdown"] for r in history),
            "history":history, "trades":trades, "orders":orders, "positions":positions, "risks":risks,
            "attribution":attribution, "plan":plan, "adjustments":adjustments}


def _periods(rows):
    for period in ("week", "month", "quarter"):
        buckets = defaultdict(list)
        for i,r in enumerate(rows):
            day = date.fromisoformat(r["date"])
            key = {"week":day.isocalendar()[:2], "month":(day.year, day.month), "quarter":(day.year,(day.month-1)//3)}[period]
            buckets[key].append(i)
        for ids in buckets.values():
            prev = rows[max(ids[0]-1,0)]
            end = rows[ids[-1]]
            net = (1+end["total_return"])/(1+prev["total_return"])-1
            benchmark = (1+end["benchmark_return"])/(1+prev["benchmark_return"])-1
            yield dict(period=period,start=rows[ids[0]]["date"],end=end["date"],net_return=net,
                       benchmark_return=benchmark,excess_return=net-benchmark,pnl=sum(rows[i]["pnl"] for i in ids))


def _comparison(key, label, history):
    peak, dd, series = 1., 0., []
    for day, nav in history:
        peak = max(peak, nav)
        dd = min(dd, nav/peak-1)
        series.append(dict(date=day,total_return=nav-1))
    return dict(key=key, label=label, status="ready", message="", total_return=series[-1]["total_return"],
                max_drawdown=dd, history=series)


def _close_scores(result: dict, tape: intent_prices.Tape) -> None:
    """Attach the displayed close separately from historical next-open instructions."""
    day = result["date"]
    symbols = sorted({p["stock"] for p in result["plan"]["items"] + result["positions"]})
    result.update(score_state="ready", score_message="", score_snapshot={})
    if not symbols:
        return
    if tape.model_error:
        result.update(score_state="pending", score_message="估值已结算，等待评分补齐。" + tape.model_error)
        return
    if not tape.account:
        return
    try:
        snapshot = intent_prices._snapshot(tape.account, day, symbols)
    except (intent_prices.ScoreUnavailable, OSError):
        result.update(score_state="pending", score_message="估值已结算，收盘评分明细暂不可用，等待重新核验。")
        return
    snapshot.update(report_run=tape.source["report_run"], report_date=tape.source["report_date"],
                    account=tape.source["account"])
    result["score_snapshot"] = snapshot
    details = snapshot["rows"]
    pin = tape.source.get("signals", {}).get(day)
    if pin:
        result["plan"]["report_run"] = pin["report_run"]
        result["plan"]["model_id"] = pin["model_id"]
    if not pin or pin["report_run"] == snapshot["report_run"]:
        for stock in symbols:
            expected = tape.scores.get((day, stock))
            actual = details[stock]
            if ((expected is None) != (actual["rank"] is None) or expected is not None and
                    (expected[1] != actual["rank"] or abs(expected[0] - actual["score"]) > 1e-10)):
                raise ValueError(f"{stock} 收盘评分与组合账本不一致。")
    for row in result["positions"]:
        detail = details[row["stock"]]
        row.update({k:detail.get(k) for k in ("score", "rank", "rank_from", "rank_to")})
    missing = sum(details[s]["rank"] is None for s in symbols)
    gaps = sum(not pin.get("report_run") for pin in tape.source.get("signals", {}).values())
    if missing or gaps:
        result.update(score_state="partial" if missing < len(symbols) else "unavailable",
                      score_message=(f"{missing} 只股票当日未进入合格评分池。" if missing else "")
                      + (f"{gaps} 个交易日尚无对应收盘报告。" if gaps else ""))


def _build(config, end, context):
    allocations, flows, symbols = _events(config, end)
    start = min(allocations)
    options = dict(live_report=config["_live_report"]) if "_live_report" in config else {}
    tape = intent_prices.load(symbols, start, end, config["model"], **options)
    if not set(allocations).union(flows).issubset(tape.days):
        raise ValueError("组合事件须落在已核验交易日。")
    config = dict(config, run_id=context.run_id)
    policy = "manual" if config["mode"] == "manual" else config["policy"]
    if config["mode"] == "track":
        intent_prices.freeze_signals(tape, symbols, config["model"], config.get("_previous", {}),
                                     config.get("_change_day", "9999-12-31"),
                                     evaluated_at=config.get("_evaluated_at"))
    snapshots = []
    result = _simulate(config,tape,allocations,flows,policy,snapshots=snapshots)
    _close_scores(result, tape)
    if config["mode"] == "backtest" and result["score_state"] == "pending":
        if policy == "model":
            raise ValueError("历史试算缺少可核验的完整模型评分。")
        result.update(score_state="unavailable", score_message="历史试算封存时没有可核验的完整评分。")
    rows = result["history"]
    comparisons = []
    for key, label in [("personal","个人组合"), ("equal","名单等权"), ("model","模型名单内配置"),
                       ("full_pool","模型全池"), ("benchmark","沪深300")]:
        try:
            if key in ("benchmark", "full_pool"):
                levels = tape.full if key == "full_pool" else tape.benchmark
                if any(d not in levels or not isfinite(levels[d]) or levels[d]<=0 for d in tape.days):
                    raise ValueError("该对照未覆盖完整组合区间。")
                path = [(d, levels[d]/levels[start]) for d in tape.days]
            else:
                data = rows
                if key not in ("personal", policy):
                    options = dict(config, initial_cash=rows[0]["equity"]-flows.get(start,0.))
                    data = _simulate(options,tape,allocations,flows,key)["history"]
                path = [(r["date"],1 + r["total_return"]) for r in data]
            comparisons.append(_comparison(key,label,path))
        except ValueError as exc:
            comparisons.append(dict(key=key,label=label,status="unavailable",message=str(exc),
                                    total_return=None,max_drawdown=None,history=[]))
    from . import intent_rotation
    result["rotation"] = intent_rotation.evaluate(config, tape, snapshots, allocations, flows, policy, comparisons)
    source = dict(tape.source, git_commit=context.git_commit, config_hash=context.config_hash,
                  data_version=context.data_version, run_id=context.run_id)
    result.update(status="ready", id=config["id"], name=config["name"], run_id=context.run_id,
                  mode=config["mode"], start=start, model=config["model"], policy=policy,
                  comparisons=comparisons, periods=list(_periods(rows)), source=source, notes=[
                      "收盘后更新目标，下一交易日开盘以真实参考价模拟。受限或未成交部分不自动顺延。",
                      "当日现金及证券转入转出按收盘后处理，不计入绩效。手工成本仅用于浮动盈亏，现金为持仓外余额。",
                      "后复权因子变化按生效日折算等价份额，碎股按开盘价折现，不代表实际分红或配股凭证。",
                      "缺少明确涨跌停规则时按板块估算。佣金每笔最低 5 元，另计卖出印花税、双边过户费与滑点。",
                      "名单模型按合格证券当日冻结排名线性递减配置，同分平分组内权重。全池采用原模型账本同期净值，可能含期初持仓。"])
    json.dumps(result, allow_nan=False)
    return result


def build(config: dict, end: str, context: RunContext) -> dict:
    """Return an in-memory snapshot through the specified close. Invalid or missing evidence raises ValueError."""
    try:
        return _build(config,end,context)
    except (KeyError, TypeError, OSError, OverflowError, IndexError) as exc:
        raise ValueError(f"组合参数或行情证据无效（{type(exc).__name__}）。") from exc
