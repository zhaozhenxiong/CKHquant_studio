"""Forward-only attribution of independently settled flexible sales and portfolio returns."""
from __future__ import annotations

from copy import deepcopy
from math import isfinite


HORIZONS = (1, 3, 5, 10, 20)
REQUIRED_DAYS, REQUIRED_EVENTS = 20, 10


def _price(row) -> float | None:
    value = getattr(row, "trade_close", None)
    if value is not None and isfinite(value) and value > 0 and getattr(row, "has_trade_price", False):
        return float(value)
    return None


def advance(previous: dict | None, actions: list, candidate: dict, baseline: dict, current: dict) -> dict:
    """Use the actual opening fills for T, then the T close. Never substitute a future bar.

    Matched exit diagnostics compare gross price moves from the respective fill prices.
    The account spread separately includes all modeled costs, cash and rejected orders.
    """
    if not previous:
        return dict(start=candidate["equity"], date=candidate["as_of"], days=0, exits=0, unfilled=0,
                    peak=candidate["equity"], control_peak=baseline["equity"], drawdown=0., control_drawdown=0.,
                    fees=0., slippage=0., turnover=0., control_fees=0., control_slippage=0.,
                    requests=0, pending=[], recent=[], samples={str(n): [] for n in HORIZONS})
    stats = deepcopy(previous)
    if candidate["as_of"] <= stats["date"] or candidate["as_of"] != baseline["as_of"]:
        raise ValueError("并行调仓日期错位或重复。")
    stats["days"] += 1
    stats["date"] = candidate["as_of"]
    for key in ("fees", "slippage", "turnover"):
        stats[key] += candidate[key]
    for key in ("fees", "slippage"):
        stats["control_" + key] = stats.get("control_" + key, 0.) + baseline[key]
    for n in HORIZONS:
        stats["samples"].setdefault(str(n), [])
    for prefix, account in (("", candidate), ("control_", baseline)):
        peak = stats[prefix+"peak"] = max(stats[prefix+"peak"], account["equity"])
        stats[prefix+"drawdown"] = min(stats[prefix+"drawdown"], account["equity"] / peak - 1)
    orders = {r["stock"]: r for r in candidate.get("order_records", [])}
    for action in actions:
        stock, nxt = action["stock"], action["replacement"]
        buy = orders.get(nxt) or {}
        if nxt and (not buy.get("filled_shares") or buy["filled_shares"] < buy["desired_shares"]):
            stats["unfilled"] += 1
        if action["refill"]:
            continue
        stats["requests"] = stats.get("requests", stats["exits"]) + 1
        sale = orders.get(stock) or {}
        event = dict(signal_date=previous["date"], date=stats["date"], stock=stock,
                     replacement=nxt, reason=action.get("reason"), bought=bool(buy.get("filled_shares")),
                     filled=int(sale.get("filled_shares", 0)), completed=False, outcomes={})
        stats["recent"] = [*stats.get("recent", [])[-99:], event]
        if not sale.get("filled_shares") or any(r["stock"] == stock for r in candidate["positions"]):
            stats["unfilled"] += 1
            continue
        stats["exits"] += 1
        event["completed"] = True
        stats["pending"].append(dict(stock=stock, price=sale["execution_price"], age=0, date=stats["date"],
                                     buy=nxt if buy.get("filled_shares") else None, cost=buy.get("execution_price")))
    for row in stats["pending"]:
        row["age"] += 1
        if row["age"] not in HORIZONS:
            continue
        exit_price = _price(current.get(row["stock"]))
        entry_price = _price(current.get(row["buy"])) if row["buy"] else None
        event = next((e for e in stats.get("recent", []) if e["stock"] == row["stock"]
                      and e["date"] == row.get("date")), None)
        if not exit_price or (row["buy"] and not entry_price):
            stats["samples"][str(row["age"])].append(None)
            if event:
                event["outcomes"][str(row["age"])] = None
            continue
        old_return = exit_price / row["price"] - 1
        new_return = entry_price / row["cost"] - 1 if entry_price else 0.
        delta = new_return - old_return
        stats["samples"][str(row["age"])].append([delta, bool(old_return > 0)])
        if event:
            event["outcomes"][str(row["age"])] = delta
    stats["pending"] = [r for r in stats["pending"] if r["age"] < max(HORIZONS)]
    return stats


def summarize(stats: dict, candidate: dict, baseline: dict, verified: bool) -> tuple[dict, dict]:
    """Gate only on completed independent observations with a valid development comparison."""
    net, control = (a["equity"] / stats["start"] - 1 for a in (candidate, baseline))
    performance = {k: stats[k] for k in ("exits", "fees", "slippage", "turnover", "unfilled", "drawdown",
                                         "control_drawdown")}
    performance.update(net_return=net, baseline_return=control, excess_return=net-control, horizons=[],
                       requests=stats.get("requests"), recent=stats.get("recent", []),
                       cost_delta=(stats["fees"] + stats["slippage"] - stats["control_fees"]
                                   - stats["control_slippage"]) if "control_fees" in stats else None)
    for n in HORIZONS:
        values = stats["samples"].get(str(n), [])
        samples = [r for r in values if r is not None]
        count = len(samples)
        better = [x for x, _ in samples if x > 0]
        worse = [x for x, _ in samples if x < 0]
        performance["horizons"].append(dict(days=n, count=count, missing=len(values)-count,
            immature=stats["exits"]-len(values), improved=len(better), worse=len(worse),
            mean_gain=sum(better)/len(better) if better else None,
            mean_loss=sum(worse)/len(worse) if worse else None,
            mean_excess=sum(x for x, _ in samples)/count if count else None,
            rebound_rate=sum(x for _, x in samples)/count if count else None))
    eligible = (verified and stats["days"] >= REQUIRED_DAYS and stats["exits"] >= REQUIRED_EVENTS
                and net > control and stats["drawdown"] >= stats["control_drawdown"])
    return performance, dict(days=stats["days"], events=stats["exits"], required_days=REQUIRED_DAYS,
                             required_events=REQUIRED_EVENTS, eligible=bool(eligible))
