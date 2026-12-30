"""Settle only previously sealed intents. Prepare new intents from the native V3 close."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
from types import FunctionType, SimpleNamespace

import numpy as np
import pandas as pd

from my_strategy.core.run_context import stable_hash
from my_strategy.latent_quant import execution as ex
from . import close_portfolio, close_portfolio_carry as carry, close_portfolio_plan as planning
from . import v3_engine as engine

MIN_SESSIONS = 60
MIN_CYCLES = 5


def _close(native_run, day, *, latest, covariance=False):
    paths, labels = engine._source(native_run)
    last = pd.read_parquet(paths["scores"], columns=["date"]).date.max()
    date = last if day is None else pd.Timestamp(day)
    if pd.isna(date) or latest and date != last:
        raise ValueError("当日账户只能采用本版最后一个收盘日的证据。")
    filters = [("date", "==", date)]
    scores = pd.read_parquet(paths["scores"], filters=filters, columns=engine.KEYS + ["fold", *engine.ARMS])
    frame = pd.read_parquet(paths["market"], filters=filters)
    status = pd.read_parquet(paths["status"], filters=filters)
    roster = pd.read_parquet(paths["roster"]).set_index("stock")
    benchmark = pd.read_parquet(paths["benchmark"], columns=["date", "benchmark"],
                                filters=[("date", "<=", date)]).set_index("date").sort_index()
    if (scores.empty or scores.stock.duplicated().any() or frame.empty or frame.stock.duplicated().any()
            or status.stock.duplicated().any() or not scores.stock.isin(frame.stock).all()
            or not roster.index.is_unique or not benchmark.index.is_unique
            or date not in benchmark.index or not np.isfinite(benchmark.at[date, "benchmark"])
            or benchmark.at[date, "benchmark"] <= -1 or latest and not scores.fold.eq("live").all()):
        raise ValueError("收盘评分或行情存在缺失、重复、跨日或非实时记录。")
    evidence, states, delisted, _ = ex._market_cache(None, frame, status, roster, None)
    current, marks = ex._market_day(frame, date, states, delisted, evidence)
    panel = frame[["stock", "signal_eligible"]].merge(scores, on="stock", validate="one_to_one")
    names = roster["name"].dropna().to_dict() if "name" in roster else {}
    return SimpleNamespace(date=date, day=str(date.date()), native_run=native_run, labels=labels, names=names,
                           panel=panel, market=(current, marks, states, delisted, evidence),
                           benchmark=benchmark.at[date, "benchmark"], dates=benchmark.index,
                           returns=engine._returns(paths, date) if covariance else None)


def _rank(tape, arm, strategy):
    if arm not in engine.ARMS:
        raise ValueError("只支持已登记的 V3 信号。")
    values = tape.panel[arm].dropna()
    if not values.between(0., 1.).all():
        raise ValueError("收盘评分超出范围。")
    known = tape.panel.loc[tape.panel.signal_eligible.eq(True) & tape.panel[arm].notna(), ["stock", arm]]
    known = known.rename(columns={arm: "score"}).sort_values(["score", "stock"], ascending=[False, True])
    if known.empty:
        raise ValueError("收盘无有效候选，禁止按空组合清仓。")
    audit = []
    weights = ex._targets(known, tape.market[1], tape.date, strategy, audit)
    method = engine.METHODS.get(arm, "equal")
    weights, reason = engine.sizing.resize(weights, tape.market[1], tape.date, strategy,
        {r["stock"]: r for r in audit if r["stock"] in weights}, method, None, tape.returns)
    if not weights:
        raise ValueError("收盘无有效估值，不能生成目标。")
    return dict(date=tape.day, arm=arm, native_run=tape.native_run, weights=weights,
                scores=dict(zip(known.stock, known.score)), ranks=ex._candidate_ranks(known, strategy),
                sizing=method, sizing_status=reason)


def targets(native_run, arm, day=None):
    """Compute ideal close targets with the exact same rank, constraints and covariance as the replay."""
    tape = _close(native_run, day, latest=False, covariance=arm in engine.METHODS)
    return _rank(tape, arm, engine.STRATEGY)


def _private(fn, **overrides):
    """Supply a verified native tape without mutating the published account's module or globals."""
    return FunctionType(fn.__code__, {**fn.__globals__, **overrides}, fn.__name__, fn.__defaults__, fn.__closure__)


def _settle(tape, previous, run_id):
    day = tape.day
    if len(tape.dates) < 2 or str(tape.dates[-2].date()) != previous["as_of"]:
        raise ValueError("没有相邻的上一交易日，禁止补记、跳日或重复结算。")
    plan = previous["plan"]
    if (plan.get("signal_date") != previous["as_of"] or plan.get("execution_date") != day
            or plan.get("status") not in ("ready", "hold", "blocked")):
        raise ValueError("待结算预案与交易日期不匹配。")
    if plan["status"] == "ready" and plan.get("instruction_hash") is not None:
        if stable_hash(plan["instructions"]) != plan["instruction_hash"]:
            raise ValueError("封存委托发生变化。")
    # Reuse the broker, mandatory sell-before-buy, lot/cost/limit handling,
    # Ledger.to_frame and cash, quantity, attribution and reconciliation checks.
    # Only the old replay-based market reader is replaced by today's native tape.
    def market(_archive, _source, date, *, include_status):
        if date != tape.date or not include_status:
            raise ValueError("撮合只能读取已绑定日期的行情。")
        return tape.market

    opening = _private(carry._opening, projection=SimpleNamespace(_market=market))
    settle = _private(carry._advance, _opening=opening)
    daily = pd.DataFrame(dict(date=[previous["as_of"], day], benchmark=[1., 1. + tape.benchmark]))
    return settle(SimpleNamespace(run_id=run_id), None, daily, previous, tape.names)


def _plan(tape, account, arm, due, next_day, strategy):
    current, marks = tape.market[:2]
    held = {p["stock"]: p for p in account["positions"]}
    ranked = _rank(tape, arm, strategy) if arm is not None else {}
    ranks, scores = ranked.get("ranks", {}), ranked.get("scores", {})
    for s, p in held.items():
        p.update(rank=ranks.get(s), score=scores.get(s))
    watch = [dict(stock=s, name=tape.names.get(s, s), rank=ranks[s], score=scores[s],
                  industry=marks[s].industry if s in marks else None) for s in list(ranks)[:strategy.top_n]]
    plan = dict(signal_date=tape.day, execution_date=next_day, owner_package_id=account["package_id"],
                rebalance_due=due, next_rebalance_date=None, next_execution_date=None, items=[],
                sizing_status=ranked.get("sizing_status"))
    weights = {s: p["weight"] for s, p in held.items()}
    orders = {}
    if due:
        active = {s: p for s, p in held.items() if not p["stranded_delisted"]}
        marks = dict(marks)
        cost = ex.scaled_study_cost(engine.COSTS[account["cost"]])
        broker = ex.BrokerSimulator(initial_cash=account["initial_cash"], cost_model=cost,
                                    run_id=account["ledger_run_id"])
        broker.cash = account["cash"]
        for s, p in active.items():
            broker.positions[s], broker.avg_cost[s] = p["shares"], p["cost_price"]
            marks[s] = ex.Mark(p["mark_price"], pd.Timestamp(p["mark_date"]), p["board"], ex._name(p["industry"]))
        targets = ranked["weights"]
        intents = ex._plan(pd.DataFrame(), current, marks, broker, tape.date, strategy, targets=targets)
        intents = [x for x in intents if not held.get(x.stock, {}).get("restricted")]
        if intents:
            instructions = dict(strategy=asdict(strategy), cost=asdict(cost), orders=[
                asdict(i) | {"signal_date": tape.day, "mark": asdict(i.mark) | {"date": str(i.mark.date.date())}}
                for i in intents])
            plan.update(instructions=instructions, instruction_hash=stable_hash(instructions))
            orders = {i.stock: planning._budget(i, broker, marks, strategy) for i in intents}
        factor = account["zero_recovery_equity"] / account["equity"]
        weights = {s: w * factor for s, w in targets.items()}
    reason = "保护模式，仅持有" if arm is None else "未到调仓日" if not due else "无需调整或不足一手"
    for s in dict.fromkeys([*orders, *held, *weights]):
        p = held.get(s, {})
        item = dict(stock=s, name=tape.names.get(s, p.get("name", s)), industry=p.get("industry",
                    marks[s].industry if s in marks else None), weight=p.get("weight", 0.),
                    target_weight=weights.get(s, 0.), score=scores.get(s), rank=ranks.get(s),
                    status="hold", action="持有", delta_shares=0, amount=0., estimated_fee=0.,
                    estimated_slippage=0., reason=reason)
        if p.get("restricted"):
            item.update(status="blocked", action="暂缓执行", reason=p["status"], target_weight=None)
        elif s in orders:
            item.update(orders[s])
        plan["items"].append(item)
    plan.update(status="ready" if orders else "hold", target_exposure=sum(weights.values()),
                message="次日开盘按封存请求核验交易限制。" if orders else reason)
    return plan, watch


def _account(tape, previous, arm, next_day, *, settle, package_id=None, run_id=None, rebalance_days=14):
    day, prior_day = tape.day, previous["as_of"]
    if (prior_day > day or (prior_day == day) == settle or not next_day or next_day <= day
            or str(pd.Timestamp(next_day).date()) != next_day or type(rebalance_days) is not int
            or rebalance_days != engine.PERIOD or previous["cost"] not in engine.COSTS
            or previous["commission_bps"] != 3. or previous["slippage_bps"] != 5.):
        raise ValueError("V3 账户日期、周期或费用口径不一致。")
    carry._validate(previous, previous, day, prior_day)
    run_id = run_id or tape.native_run
    package_id = package_id or previous["package_id"]
    same = previous["package_id"] == package_id and previous.get("arm") == arm
    anchor = previous.get("anchor") or (previous.get("continuation") or {}).get("anchor") or day
    strategy = replace(engine.STRATEGY, rebalance_days=rebalance_days)
    preserved = ("initial_cash", "commission_bps", "slippage_bps", "cost", "start", "model_id", "lifecycle_revision")
    result = {key: previous.get(key) for key in preserved}
    if settle:
        result.update(_settle(tape, previous, run_id))
    else:
        for key in (*carry._BALANCES, "ledger_entries", "order_records"):
            if key in previous:
                result[key] = deepcopy(previous[key])
    dates = [h["date"] for h in result["history"]]
    if anchor not in dates or dates != sorted(set(dates)):
        raise ValueError("组合锚点或持仓时间序列不连续。")
    elapsed = len(dates) - 1 - dates.index(anchor)
    owner = previous["plan"].get("owner_package_id", previous["package_id"])
    result.update(as_of=day, native_run=tape.native_run, ledger_run_id=run_id, arm=arm, package_id=package_id,
                  status="ready", message="V3 保护持有" if arm is None else "V3 当日已核验", anchor=anchor,
                  execution_package_id=owner, label=tape.labels[arm] if arm else "保护持有",
                  limits=dict(stock=strategy.max_weight, industry=strategy.max_industry_weight,
                              board=strategy.max_board_weight, cash_buffer=strategy.cash_buffer),
                  continuation=dict(anchor=anchor, prior_package_id=previous["package_id"],
                                    execution_package_id=owner, source_ledger=previous.get("ledger_run_id")))
    due = arm is not None and elapsed % rebalance_days == 0
    plan, watch = _plan(tape, result, arm, due, next_day, strategy)
    planned = previous["plan"].get("next_rebalance_date")
    if planned and planned > day:
        plan.update(next_rebalance_date=planned, next_execution_date=previous["plan"].get("next_execution_date"))
    if not settle and previous["plan"].get("status") == "ready":
        carry._instructions(previous, next_day)
        plan = deepcopy(previous["plan"])
        plan["owner_package_id"] = owner
    result.update(plan=plan, watchlist=watch)
    carry.link_signals(result, previous, plan)
    for p in result["positions"]:
        if settle and p["entry_date"] == day:
            p["entry_package_id"] = owner
        p["score_package_id"] = package_id if arm is not None else None
        if not same or arm is None:
            p.update(previous_rank=None, previous_score=None, rank_change=None, score_change=None)
    for item in plan["items"]:
        item["score_package_id"] = plan["owner_package_id"] if item.get("score") is not None else None
        if plan["owner_package_id"] == package_id and (not same or arm is None):
            item.update(previous_rank=None, previous_score=None, rank_change=None, score_change=None)
    last = SimpleNamespace(zero_recovery_equity=result["zero_recovery_equity"],
                           stranded_delisted_value=result["stranded_value"])
    result["risks"] = close_portfolio._risks(result["positions"], strategy, last, plan, result["reconciliation"])
    return result


def prepare(native_run, previous, arm, day, next_day, **options):
    """Prepare a same-close transition. Previously locked next-open instructions retain their owner."""
    tape = _close(native_run, day, latest=True, covariance=arm in engine.METHODS)
    return _account(tape, previous, arm, next_day, settle=False, **options)


def advance(native_run, previous, arm, day, next_day, **options):
    """Settle only the previous close, and never infer trades from an indicative budget."""
    tape = _close(native_run, day, latest=True, covariance=arm in engine.METHODS)
    return _account(tape, previous, arm, next_day, settle=True, **options)


def _empty(day, package_id, cost):
    initial = engine.CASH
    return dict(as_of=day, status="ready", package_id=package_id, initial_cash=initial,
                commission_bps=3., slippage_bps=5., cost=cost, start=day,
                equity=initial, zero_recovery_equity=initial, cash=initial, positions=[],
                market_value=0., stranded_value=0., net_return=0., total_return=0., drawdown=0., max_drawdown=0.,
                turnover=0., fees=0., slippage=0., order_records=[], ledger_entries=[], trades=[], attribution=[],
                plan=dict(items=[], status="hold"), reconciliation=dict(status="matched", items=[]),
                history=[dict(date=day, equity=initial, benchmark=initial, net_return=0., turnover=0., fees=0.,
                              drawdown=0., exposure=0.)])


def _track(account, before):
    trades = [{k: v for k, v in t.items() if k != "run_id"} for t in account["ledger_entries"]]
    account["path_hash"] = stable_hash([before.get("path_hash"), account["as_of"], trades])
    issues = any(o["filled_shares"] and (o["market_status"] != "tradable" or o["possible_risk_warning_boundary"])
                 for o in account["order_records"])
    account["evidence_ok"] = before.get("evidence_ok", True) and not issues
    account["fills"] = before.get("fills", 0) + len(trades)


def observe(native_run, previous, arm, day, next_day, *, package_id, run_id, incumbent_arm=None):
    """Return a serializable signed-input comparison. The caller freezes each day's result once, before open."""
    control = engine.CONTROL if incumbent_arm is None else incumbent_arm
    if not package_id or not run_id or arm not in engine.ARMS or control not in engine.ARMS or arm == control:
        raise ValueError("独立观察需要冻结的候选、策略包与运行身份。")
    if previous is not None:
        if (previous["package_id"] != package_id or previous["arm"] != arm or previous["control"] != control
                or previous["run_id"] == run_id or previous["next_day"] != day
                or previous["seal"] != stable_hash({k: v for k, v in previous.items() if k != "seal"})):
            raise ValueError("独立观察策略包、日期或回执发生变化。")
    tape = _close(native_run, day, latest=True,
                  covariance=arm in engine.METHODS or control in engine.METHODS)
    sessions = previous["sessions"] + 1 if previous else 0
    cycles = sessions // engine.PERIOD
    accounts, metrics = {}, {}
    for cost in engine.COSTS:
        pair = {}
        for role, signal in (("candidate", arm), ("control", control)):
            before = previous["accounts"][cost][role] if previous else _empty(day, package_id, cost)
            account = _account(tape, before, signal, next_day, settle=bool(previous), package_id=package_id,
                               run_id=run_id)
            if len(account["history"]) != sessions + 1:
                raise ValueError("观察账户天数不一致。")
            _track(account, before)
            pair[role] = account
        accounts[cost] = pair
        a, b = pair["candidate"], pair["control"]
        valid = all(p["fills"] > 0 and p["evidence_ok"] and not any(x["restricted"] for x in p["positions"])
                    for p in pair.values())
        metrics[cost] = dict(delta=a["total_return"] - b["total_return"], drawdown=a["max_drawdown"],
                             control_drawdown=b["max_drawdown"], different_path=a["path_hash"] != b["path_hash"],
                             valid=valid, net_return=a["total_return"], control_return=b["total_return"])
    interval = None
    if sessions >= engine.PERIOD:
        def curve(role):
            return pd.DataFrame(accounts["double"][role]["history"][1:]).set_index("date").net_return
        interval = engine.paired_block_interval([(curve("candidate"), curve("control"))],
                                                seed=42, block_size=engine.PERIOD)
    reasons = [reason for issue, reason in (
        (sessions < MIN_SESSIONS, "独立观察未满六十个交易日"),
        (cycles < MIN_CYCLES, "独立观察未满五个完整调仓周期"),
        (not all(x["valid"] and x["different_path"] for x in metrics.values()), "成交不足、执行风险或路径重复"),
        (metrics["double"]["delta"] <= 0 or any(x["delta"] < 0 for x in metrics.values()), "成本检验未通过"),
        (any(x["drawdown"] < x["control_drawdown"] for x in metrics.values()), "观察回撤扩大"),
        (interval is None or interval["ci95_low"] <= 0, "配对区间下限未高于零"),
    ) if issue]
    result = dict(arm=arm, control=control, incumbent_arm=incumbent_arm, package_id=package_id, run_id=run_id,
                  native_run=native_run,
                  as_of=day, next_day=next_day, min_sessions=MIN_SESSIONS, min_cycles=MIN_CYCLES, sessions=sessions,
                  cycles=cycles, accounts=accounts, metrics=metrics, passed=not reasons, reasons=reasons,
                  interval=interval, previous_seal=previous["seal"] if previous else None)
    return result | {"seal": stable_hash(result)}
