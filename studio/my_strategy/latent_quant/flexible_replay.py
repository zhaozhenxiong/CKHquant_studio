"""Point-in-time replay and reusable next-open decisions for the flexible policy.

Keep the signed historical execution module intact. Use its exact pricing, liquidity,
cash, cost, sector and order routines. No score is available to opening fills.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import fields, replace
from math import isfinite

import numpy as np
import pandas as pd

from . import execution as ex
from .flexible import Flexible, local_targets, observe


def dependencies(state: dict) -> dict:
    return {a["replacement"]: a["stock"] for a in state.get("actions", [])
            if not a["refill"] and a["replacement"]}


def fill(intent, row, status, marks, broker, cost, day, strategy, evidence, pairs: dict, *, strict=False) -> dict:
    """Reject an associated buy if the prior sale failed or only partly filled."""
    reason = "unverified_market_status" if strict and status[0] not in {"tradable", "delisted", "suspended"} else ""
    if intent.side == "BUY" and intent.stock in pairs and not any(
            t.symbol == pairs[intent.stock] and t.action == "SELL" and t.position_after == 0
            and t.date == day.date().isoformat() and t.reason == f"signal_date={intent.signal_date.date().isoformat()}"
            for t in reversed(broker.ledger.entries)):
        reason = "replacement_not_sold"
    if reason:
        blocked = replace(intent, requested_shares=0, reason=reason)
        result = ex._fill(blocked, row, status, marks, broker, cost, day, strategy, evidence)
        return dict(result, requested_shares=intent.requested_shares, reason=blocked.reason)
    return ex._fill(intent, row, status, marks, broker, cost, day, strategy, evidence)


def _basket(ranked, marks, day, strategy, excluded=None):
    shortlist = ranked.iloc[:strategy.top_n * 3]
    basket = ex._targets(shortlist, marks, day, strategy, close_out=excluded, candidates=shortlist)
    if len(basket) < strategy.top_n and len(shortlist) < len(ranked):
        return ex._targets(ranked, marks, day, strategy, close_out=excluded, candidates=ranked)
    return basket


def decide(policy: Flexible, day, ranked, current, marks, broker, strategy, exposure, regular: bool,
           previous: dict | None, sold: set, restricted: set, cache=None, *,
           universe=None) -> tuple[dict, dict, list]:
    """Project one session from the same close-known inputs in study and daily jobs."""
    held = {s for s, n in broker.positions.items() if n}
    value = {s: broker.shares(s) * marks[s].price for s in held}
    equity = broker.cash + sum(value.values())
    if not isfinite(equity) or equity <= 0 or not 0 <= exposure <= 1:
        raise ValueError("Invalid flexible exposure or equity")
    # The allowed buy list may be much smaller than the model's qualified universe.
    state = observe(policy, day, ranked if universe is None else universe, held, restricted,
                    marks, current, previous, sold, cache=cache)
    state["regular"] = regular
    weights = {s: v / equity for s, v in value.items()}
    if ranked.empty:
        state["vacancies"] = [dict(v, refill=True) for v in (previous or {}).get("vacancies", [])
                              if (v["refill"] or v["stock"] in sold) and v.get("replacement") not in held]
        return state, weights, []
    if regular:
        # One regular basket takes precedence; do not create a second set of sell/buy orders.
        excluded = set(state["cooldown"]) | set(state["exits"])
        targets = _basket(ranked, marks, day, strategy, excluded)
        targets = {s: w * exposure for s, w in targets.items() if w * exposure > 1e-12}
    else:
        targets = local_targets(policy, state, previous, ranked, day, current, marks, weights, strategy,
                                exposure, equity, sold)
    pending = ex._plan(ranked, current, marks, broker, day, strategy, targets=targets)
    pending = [i for i in pending if i.stock not in restricted]
    return state, targets, pending


def _rankings(frame, scores, strategy, cache):
    # Immutable per-tape cache. Never cache portfolio state or observations between trials.
    key = ("flexible", strategy.selection_mode, strategy.min_score)
    if cache is not None and key in cache and cache[key][0] is scores:
        return cache[key][1:]
    if not scores.index.is_unique or not frame.index.is_unique:
        raise ValueError("Duplicated score or market index")
    aligned = scores.reindex(frame.index)
    use = np.isfinite(aligned.to_numpy(dtype=float, na_value=np.nan))
    if "signal_eligible" in frame:
        use &= frame.signal_eligible.eq(True).fillna(False).to_numpy(dtype=bool)
    rows = frame.loc[use, ["date", "stock"]].copy()
    rows["score"] = aligned.loc[use]
    ranked = {day: ex._qualified(chunk, strategy).sort_values(["score", "stock"], ascending=[False, True])
              for day, chunk in rows.groupby("date", sort=False)}
    snapshots = {}
    if cache is not None:
        cache[key] = scores, ranked, snapshots
    return ranked, snapshots


def simulate(frame: pd.DataFrame, scores: pd.Series, sessions: pd.DatetimeIndex, benchmark_returns: pd.Series, *,
             run_id: str, flexible: Flexible | None = None, strategy=ex.Strategy(), cost_multiplier=1.,
             initial_cash=1_000_000., market_status=None, roster=None, market_cache=None, market_evidence=None,
             target_exposure=None, base_cost_model=None, capture_selection=False, rotation_batches=1,
             locked_band=None, periodic=True, allowed: frozenset[str] | None = None) -> dict:
    """Replay close decisions through next open. Use the full score tape even for a limited buy list.

    Without periodic resets the first basket is opened once, then only local exits and refills
    are allowed. Optional compact plans contain actual close-time targets before any fills.
    """
    if (len(sessions) < 2 or not sessions.is_monotonic_increasing or not sessions.is_unique
            or strategy.rebalance_days < 1 or strategy.top_n < 1
            or not ex._positive(cost_multiplier) or not ex._positive(initial_cash)
            or rotation_batches != 1 or locked_band is not None or type(periodic) is not bool
            or not periodic and flexible is None):
        raise ValueError("Flexible replay requires ordered sessions, positive cash/cost and single-batch strategy")
    evidence, statuses, delisted, market = ex._market_cache(market_cache, frame, market_status, roster, market_evidence)
    if target_exposure is not None:
        levels = target_exposure.reindex(sessions)
        if levels.isna().any() or not levels.between(0., 1.).all():
            raise ValueError("Invalid flexible exposure")
    ranks, snapshots = _rankings(frame, scores, strategy, market_cache)
    empty = pd.DataFrame(columns=["stock", "score"])
    missing = sessions.difference(list(market))
    fresh = {}
    if len(missing):
        active = frame.loc[frame.date.isin(missing), [k for k in ex._EXECUTION_COLUMNS if k in frame]]
        if active.duplicated(["date", "stock"]).any():
            raise ValueError("Duplicate market stock/day")
        fresh = dict(tuple(active.groupby("date", sort=False)))
    cost = ex.scaled_study_cost(cost_multiplier, base_cost_model)
    broker = ex.BrokerSimulator(initial_cash=initial_cash, cost_model=cost, run_id=run_id)
    equity = benchmark = initial_cash
    history, orders, positions, events, pending = [], [], [], [], []
    plans = []
    marks, stranded, state = {}, {}, {}
    for index, day in enumerate(sessions):
        date = day.date().isoformat()
        if day in market:
            current, updates = market[day]
        else:
            if day not in fresh:
                raise ValueError(f"Missing market session {date}")
            current, updates = ex._market_day(fresh.pop(day), day, statuses, delisted, evidence)
            if market_cache is not None:
                market[day] = current, updates
        for s, qty in list(broker.positions.items()):
            if qty and ex._market_status(s, day, current.get(s), statuses, delisted, evidence)[0] == "delisted":
                stranded[s] = broker.positions.pop(s)
                broker.avg_cost.pop(s, None)
        start = len(broker.ledger.entries)
        paired = dependencies(state)
        today = []
        for intent in pending:
            s = intent.stock
            status = ex._market_status(s, day, current.get(s), statuses, delisted, evidence)
            today.append(fill(intent, current.get(s), status, marks, broker, cost, day, strategy, evidence, paired,
                              strict=flexible is not None))
        orders.extend(today)
        pending = []
        marks.update(updates)
        prior = equity
        listed, detached = 0., 0.
        restricted = set()
        for s, n in sorted({**broker.positions, **stranded}.items()):
            if not n:
                continue
            mark = marks[s]
            if mark.date != day or ex._market_status(s, day, current.get(s), statuses, delisted, evidence)[0] != "tradable":
                restricted.add(s)
            if s in stranded:
                detached += n * mark.price
            else:
                listed += n * mark.price
            positions.append(dict(run_id=run_id, date=date, stock=s, shares=n, mark_price=mark.price,
                                  mark_date=mark.date.date().isoformat(), market_value=n * mark.price,
                                  industry=mark.industry, board=mark.board,
                                  position_state="stranded_delisted" if s in stranded else "listed"))
        equity = broker.cash + (listed + detached)
        fills = broker.ledger.entries[start:]
        if index:
            benchmark *= 1 + float(benchmark_returns.loc[day])
        if not isfinite(benchmark) or not isfinite(equity) or equity <= 0 or broker.cash < -.01:
            raise ValueError(f"Invalid ledger or benchmark at {date}")
        exposure = 1. if target_exposure is None else float(target_exposure.loc[day])
        notional = sum(f.shares * f.price for f in fills)
        universe = ranks.get(day, empty)
        ranked = universe if allowed is None else universe.loc[universe.stock.isin(allowed)]
        history.append(dict(run_id=run_id, date=date, equity=equity, benchmark=benchmark, net_return=equity/prior-1,
                            cash=broker.cash, market_value=listed+detached, turnover=notional/prior,
                            zero_recovery_equity=broker.cash+listed, listed_market_value=listed,
                            stranded_delisted_value=detached, cash_flow=sum(f.cash_flow for f in fills),
                            traded_notional=notional, fees=sum(f.fee for f in fills), target_exposure=exposure,
                            modeled_slippage_paid=sum(o["modeled_slippage_paid"] for o in today),
                            order_records=len(today), fill_count=len(fills), finite_scores=len(ranked)))
        if index == len(sessions) - 1:
            continue
        regular = index == 0 or (periodic and index % strategy.rebalance_days == 0)
        if flexible is None:
            targets = {}
            if regular and not ranked.empty:
                targets = _basket(ranked, marks, day, strategy)
                targets = {s: w * exposure for s, w in targets.items() if w * exposure > 1e-12}
                pending = ex._plan(ranked, current, marks, broker, day, strategy, targets=targets)
            if capture_selection and regular:
                plans.append(dict(date=date, regular=True, targets=targets, actions=[]))
            continue
        sold = {f.symbol for f in fills if f.action == "SELL" and not f.position_after}
        state, targets, pending = decide(flexible, day, ranked, current, marks, broker, strategy, exposure,
                                         regular, state, sold, restricted, snapshots.setdefault(day, {}),
                                         universe=universe)
        if capture_selection and (regular or pending or state["actions"]):
            plans.append(dict(date=date, regular=regular, targets=targets, actions=state["actions"]))
        actions = {a["stock"]: a for a in state["actions"] if not a["refill"]}
        for h in state["health"]:
            events.append({k: h[k] for k in ("stock", "score", "rank", "weak_days", "severe_days", "status", "reason")}
                          | dict(date=date, exit=h["stock"] in actions, regular=regular,
                                 replacement=actions.get(h["stock"], {}).get("replacement")))
    daily = pd.DataFrame(history)
    trades = broker.ledger.to_frame().reindex(columns=[f.name for f in fields(ex.LedgerEntry)])
    trades["signal_date"] = trades.reason.astype("string").str.removeprefix("signal_date=")
    counts = Counter(o["status"] for o in orders)
    metrics = dict(total_return=equity/initial_cash-1, benchmark_return=benchmark/initial_cash-1,
                   max_drawdown=float((daily.equity / daily.equity.cummax()-1).min()),
                   turnover=float(daily.turnover.sum()), fees=float(daily.fees.sum()), trade_count=len(trades),
                   modeled_slippage_paid=float(daily.modeled_slippage_paid.sum()), order_count=len(orders),
                   rejected_order_count=counts["rejected"], partial_order_count=counts["partial"],
                   pretrade_rejected_count=counts["pretrade_rejected"],
                   fills_with_unknown_market_status=sum(o["market_status"] == "unknown" and o["filled_shares"] > 0
                                                        for o in orders))
    return dict(daily=daily, trades=trades, metrics=metrics, plans=plans, positions=pd.DataFrame(positions, columns=[
                    "run_id", "date", "stock", "shares", "mark_price", "mark_date", "market_value", "industry",
                    "board", "position_state"]),
                orders=pd.DataFrame(orders, columns=ex._ORDER_COLUMNS),
                flexible_events=pd.DataFrame(events, columns=["date", "stock", "score", "rank", "weak_days",
                    "severe_days", "status", "reason", "replacement", "exit", "regular"]))
