"""Read-only post-release monitoring of the carried simulation account."""

from __future__ import annotations

import math


def _window(rows: list[dict], days: int, *, stopped: bool, unavailable: bool) -> dict:
    # The release close is the starting balance. The first attributable
    # settlement executes that close's plan on the following trading day.
    rows = rows[:days + 1]
    sessions = max(0, len(rows) - 1)
    state = ("unavailable" if unavailable else "completed" if sessions == days
             else "superseded" if stopped else "observing" if sessions else "waiting")
    result = dict(days=days, sessions=sessions, state=state, net_return=None, benchmark_return=None,
                  excess_return=None, drawdown=None)
    if sessions and not unavailable:
        net = rows[-1]["equity"] / rows[0]["equity"] - 1
        benchmark = rows[-1]["benchmark"] / rows[0]["benchmark"] - 1
        peak = rows[0]["equity"]
        drawdown = 0.
        for row in rows[1:]:
            peak = max(peak, row["equity"])
            drawdown = min(drawdown, row["equity"] / peak - 1)
        result.update(net_return=net, benchmark_return=benchmark, excess_return=net - benchmark, drawdown=drawdown)
    return result


def summary(report: dict, events: list[dict]) -> dict:
    """Measure release cohorts through the next handover using verified close history.

    Events are newest first. No historical model replay, future settlements or
    return from a different package may fill an unavailable observation.
    """
    account = (report.get("accounts") or {}).get("production") or {}
    as_of = report.get("date") or ""
    history = account.get("history") or []
    settlements = (account.get("continuation") or {}).get("settlements") or []
    owners = {row["date"]: row.get("signal_package_id") for row in settlements}
    results = []
    stop = None
    for event in events:
        start = event["day"]
        end = min(stop or as_of, as_of)
        rows = [row for row in history if start <= row["date"] <= end][:21]
        unavailable = bool(end > start and (
            account.get("status") != "ready" or not rows or rows[0]["date"] != start
            or len(rows) < 21 and rows[-1]["date"] != end
            or any(before["date"] >= after["date"] for before, after in zip(rows, rows[1:]))
            or any(owners.get(row["date"]) != event["package_id"] for row in rows[1:])
            or any(not isinstance(row.get(key), (int, float)) or not math.isfinite(row[key]) or row[key] <= 0
                   for row in rows for key in ("equity", "benchmark"))))
        windows = [_window(rows, n, stopped=bool(stop and stop <= as_of), unavailable=unavailable)
                   for n in (5, 10, 20)]
        result = {key: event.get(key) for key in ("day", "label", "package_id", "round_id", "revision")}
        result.update(state=windows[-1]["state"], sessions=windows[-1]["sessions"],
                      through=rows[-1]["date"] if rows and not unavailable else None, windows=windows)
        results.append(result)
        stop = start
    if not results:
        return {"state": "waiting", "sessions": 0, "windows": [], "history": []}
    return results[0] | {"history": results[1:]}
