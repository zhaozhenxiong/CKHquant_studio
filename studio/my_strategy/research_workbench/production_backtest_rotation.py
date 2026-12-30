"""Freeze a replay policy and derive post-trade evidence without consulting later folds."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from my_strategy.core.run_context import stable_hash
from my_strategy.latent_quant import execution, flexible, flexible_replay
from . import expert_replay, latent_api, production_backtest
from .rag_expert_fusion_risk import _summary
from .runner import _write_table


LABELS = {"fixed": "固定调仓", "flexible": "灵活调仓", "hybrid": "混合调仓"}
HORIZONS = (1, 3, 5, 10, 20)


def implementation() -> str:
    return stable_hash([expert_replay._sha(Path(p)) for p in
                        (__file__, execution.__file__, flexible.__file__, flexible_replay.__file__)])


def configuration(model_id: str, portfolio: dict, rotating: bool, package_id: str | None = None) -> dict:
    """Expose only an active verified policy for automatic replay."""
    if rotating or portfolio.get("selection_mode") != "cross_sectional_rank":
        return dict(available=False, reason="多批轮动或非全池序位策略仅按原调仓机制回放。")
    from .rotation_control import effective_policy

    live = effective_policy(model_id, package_id)
    return dict(available=True, applied="hybrid" if live else "fixed",
                period=live.get("period", portfolio["rebalance_days"]),
                policy=live.get("policy", asdict(flexible.Flexible())),
                version=live.get("version", "fixed"))


def parse(value, model_id: str, portfolio: dict, rotating: bool, *, pinned: bool, package_id: str | None = None) -> dict:
    """Resolve follow once at submission. A worker must use the pinned values and digest."""
    bad = latent_api.RouteError(400, "invalid_rebalance", "请核对调仓模式、周期、分数、排名比例和确认天数。")
    if (not isinstance(value, dict) or set(value) - {"mode", "applied", "period", "policy", "compare", "stress", "version"}
            or value.get("mode") not in ("follow", *LABELS)):
        raise bad
    if rotating or portfolio.get("selection_mode") != "cross_sectional_rank":
        raise latent_api.RouteError(422, "unsupported_rebalance", "该模型仅支持原有调仓方式。")
    mode = value["mode"]
    if mode == "follow" and not pinned:
        live = configuration(model_id, portfolio, rotating, package_id)
        if any(k in value and value[k] != live[k] for k in ("version", "policy", "period", "applied")):
            raise latent_api.RouteError(409, "rebalance_changed", "生效调仓方案已变化，请刷新后重新核对。")
        value = value | live
    period = value.get("period", portfolio["rebalance_days"])
    compare, stress = value.get("compare", False), value.get("stress", False)
    raw = value.get("policy", {})
    if (type(period) is not int or not 1 <= period <= 252 or not isinstance(raw, dict)
            or type(compare) is not bool or type(stress) is not bool):
        raise bad
    try:
        policy = flexible.Flexible(**raw)
    except (TypeError, ValueError) as exc:
        raise bad from exc
    if policy.limit > 20 or policy.min_hold > 252 or policy.cooldown > 252:
        raise bad
    applied = value.get("applied") if mode == "follow" else mode
    if not isinstance(applied, str) or applied not in LABELS:
        raise bad
    binding = dict(applied=applied, period=period, policy=asdict(policy))
    version = value.get("version") if mode == "follow" else stable_hash(binding)
    return dict(mode=mode, version=version, compare=compare, stress=stress, **binding)


def variants(config: dict, cost: str) -> dict[str, tuple[str, str]]:
    """Same signals, fee inputs and starting dates, each with independent cash and fills."""
    primary = config["applied"]
    modes = list(LABELS) if config["compare"] else [primary]
    costs = [cost, "normal" if cost == "double" else "double"] if config["stress"] else [cost]
    return {("candidate" if mode == primary and tier == cost else f"{mode}_{tier}"): (mode, tier)
            for tier in costs for mode in modes}


def project(result: dict, market_cache: dict, days, symbols, strategy) -> None:
    """Export actual targets, orders and full-universe rank for market drill-down."""
    plans = {p["date"]: p for p in result["plans"]}
    key = ("flexible", strategy.selection_mode, strategy.min_score)
    rankings = market_cache[key][1]
    decisions, targets, daily, candidates = [], [], [], []
    orders = {(o.signal_date, o.stock): o for o in result["orders"].itertuples()}
    shares = {(p.date, p.stock): p.shares for p in result["positions"].itertuples() if p.position_state == "listed"}
    allowed = frozenset(symbols)
    for day, entry in zip(days, result["daily"].itertuples(), strict=True):
        plan = plans.get(entry.date)
        stocks = rankings.get(day)
        universe = {} if stocks is None else dict(zip(stocks.stock, stocks.score))
        rank = {s: i for i, s in enumerate(universe, 1)}
        scores = {s: v for s, v in universe.items() if s in allowed} if allowed else universe
        n = len(scores)
        weights = plan["targets"] if plan else {}
        daily.append(dict(date=entry.date, planned_rebalance=bool(plan), finite_scores=n,
                          qualified_scores=n, target_count=len(weights), target_exposure=entry.target_exposure,
                          order_records=entry.order_records, fill_count=entry.fill_count,
                          selection_reason="END_OF_EVALUATION" if day == days[-1] else
                          "NOT_REBALANCE_DAY" if not plan else "PERIODIC" if plan["regular"] else "FLEXIBLE"))
        current, marks = market_cache["inputs"][3][day]
        eligible = [s for s, row in current.items()
                    if (not allowed or s in allowed)
                    and pd.notna(getattr(row, "signal_eligible", True)) and getattr(row, "signal_eligible", True)]
        qualified = set(scores)
        purchases = set()
        if plan:
            if plan["regular"]:
                purchases.update([s for s in scores if s in marks][:strategy.top_n])
            else:
                purchases.update(a["replacement"] for a in plan["actions"] if a["replacement"])
        keys = [(entry.date, s) for s in eligible]
        entries = [orders.get(k) for k in keys]
        candidates.append(pd.DataFrame(dict(
            date=entry.date, stock=eligible, industry=[getattr(current[s], "industry", None) for s in eligible],
            score=[scores.get(s) for s in eligible], global_rank=pd.array([rank.get(s) for s in eligible], dtype="Int64"),
            qualified=[s in qualified for s in eligible], planned_rebalance=bool(plan),
            purchase_candidate=[s in purchases for s in eligible], current_shares=[shares.get(k, 0) for k in keys],
            target_weight=[weights.get(s, 0.) for s in eligible], intent_side=[getattr(o, "side", "") for o in entries],
            selection_reason=daily[-1]["selection_reason"],
            order_count=[int(o is not None and o.status != "pretrade_rejected") for o in entries],
            fill_count=[int(o is not None and o.filled_shares > 0) for o in entries],
        )))
        if plan is None:
            continue
        decisions.append(dict(signal_date=entry.date, finite_score_rows=n, qualified_candidates=n,
                              selected_targets=len(weights), max_score=max(scores.values(), default=None)))
        for s, weight in weights.items():
            mark = market_cache["inputs"][3][day][1].get(s)
            targets.append(dict(signal_date=entry.date, stock=s, score=scores.get(s), score_rank=rank.get(s),
                                board=getattr(mark, "board", None), industry=getattr(mark, "industry", None),
                                target_weight=weight, exclusion_reason=""))
    result["decision_sessions"] = pd.DataFrame(decisions, columns=execution._DECISION_SESSION_COLUMNS)
    result["decision_candidates"] = pd.DataFrame(targets, columns=execution._DECISION_CANDIDATE_COLUMNS)
    result["selection_daily"] = pd.DataFrame(daily)
    result["selection_candidates"] = pd.concat(candidates, ignore_index=True)
    positions = result["positions"]
    for column, mask in (("delisted_positions", positions.position_state.eq("stranded_delisted")),
                         ("stale_positions", positions.mark_date.ne(positions.date))):
        counts = positions.loc[mask].groupby("date").size()
        result["daily"][column] = result["daily"].date.map(counts).fillna(0).astype(int)
    result["decision_operations"] = result["orders"].rename(
        columns={"date": "order_date", "status": "order_status", "reason": "order_reason"})


def analyze(result: dict, days, market_cache: dict, fold: str) -> dict:
    """Attribution is computed after the last fill. Missing prices never carry forward."""
    market = market_cache["inputs"][3]
    locations = {d.date().isoformat(): i for i, d in enumerate(days)}
    trades = {(t.signal_date, t.symbol): t for t in result["trades"].itertuples()}
    orders = {(o.signal_date, o.stock): o for o in result["orders"].itertuples()}
    held_since, ages = {}, []
    for t in result["trades"].itertuples():
        if t.position_after > 0:
            held_since.setdefault(t.symbol, locations[t.date])
        elif t.symbol in held_since:
            ages.append(locations[t.date] - held_since.pop(t.symbol))
    events = []
    for plan in result["plans"]:
        date = plan["date"]
        for action in plan["actions"]:
            if action["refill"]:
                continue
            stock, replacement = action["stock"], action["replacement"]
            sale = trades.get((date, stock))
            buy = trades.get((date, replacement))
            sell_order, buy_order = orders.get((date, stock)), orders.get((date, replacement))
            sold = bool(sale and sale.action == "SELL" and sale.position_after == 0)
            event = {**action, "fold": fold, "date": date, "sold": sold,
                     "execution_date": getattr(sell_order, "date", None),
                     "sale": getattr(sell_order, "status", None), "buy": getattr(buy_order, "status", None),
                     "sale_reason": getattr(sell_order, "reason", None), "buy_reason": getattr(buy_order, "reason", None),
                     "fees": sum(t.fee for t in (sale, buy) if t),
                     "slippage": sum(o.modeled_slippage_paid for o in (sell_order, buy_order) if o),
                     "outcomes": {}}
            events.append(event)
            if not sold:
                continue
            for horizon in HORIZONS:
                index = locations[sale.date] + horizon - 1
                if index >= len(days):
                    break
                marks = market[days[index]][1]
                if stock not in marks or buy and buy.symbol not in marks:
                    event["outcomes"][str(horizon)] = None
                    continue
                original = marks[stock].price / sale.price - 1.
                alternative = marks[buy.symbol].price / buy.price - 1. if buy else 0.
                event["outcomes"][str(horizon)] = dict(original=original, alternative=alternative,
                                                       excess=alternative-original)
    return dict(events=events, closed_ages=ages)


def summary(parts: list[dict], ledgers: list[pd.DataFrame]) -> dict:
    """Count all attempted exits, including failed sales, and separate unobserved from immature."""
    ages = [n for part in parts for n in part["closed_ages"]]
    events = [event for part in parts for event in part["events"]]
    sold = [e for e in events if e["sold"]]
    horizons = {}
    for days in map(str, HORIZONS):
        matured = [e["outcomes"][days] for e in sold if days in e["outcomes"]]
        known = [r for r in matured if r]
        horizons[days] = dict(count=len(known), missing=len(matured)-len(known), immature=len(sold)-len(matured),
                              positive=sum(r["excess"] > 0 for r in known),
                              rebound=sum(r["original"] > 0 for r in known),
                              mean=float(np.mean([r["excess"] for r in known])) if known else None)
    series = pd.concat(ledgers, verify_integrity=True).net_return
    vol = series.std()
    return dict(**_summary(ledgers), attempts=len(events), exits=len(sold), horizons=horizons,
                mean_holding=float(np.mean(ages)) if ages else None,
                sharpe=float(series.mean()/vol*np.sqrt(252)) if vol > 0 else None, events=events)


def save_tables(context, base_url: str, fold: str, arm: str, label: str, result: dict, primary: bool) -> list:
    """Persist comparison evidence separately from the pre-existing account index."""
    files = []
    tables = {"flexible_events": "持仓健康"}
    if not primary:
        tables.update(production_backtest._TABLES)
    for table, title in tables.items():
        path = context.subdir("backtests", fold, arm) / f"{table}.parquet"
        _write_table(path, result[table])
        params = urlencode(dict(fold=fold, arm=arm, table=table))
        files.append(dict(fold=fold, arm=arm, table=table, label=f"{label} {fold} {title}",
                          url=f"{base_url}/{context.run_id}/download?{params}", sha256=expert_replay._sha(path)))
    return files
