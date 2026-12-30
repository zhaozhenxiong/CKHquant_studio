"""Close reliability from immutable warehouse and publication receipts. All times are Shanghai local."""
from __future__ import annotations

from statistics import mean

from .close_recovery import _clock


def _seconds(start: str | None, end: str | None) -> int | None:
    if not isinstance(start, str) or not isinstance(end, str):
        return None
    try:
        elapsed = (_clock(end) - _clock(start)).total_seconds()
    except (ValueError, TypeError, OverflowError):
        return None
    return int(elapsed) if elapsed >= 0 else None


def _day(day: str, jobs: list, catalog: list, today: bool) -> dict:
    attempts = [j for j in jobs if j.get("target_date") == day]
    reports = [r for r in catalog if r.get("date") == day and not r.get("preview")]
    current = reports[0] if reports else {}
    first = next((r for r in reversed(reports) if r.get("status") == "ready"), {})
    published = first.get("published_at")
    latency = _seconds(first.get("tail_verified_at"), published)
    state = current.get("status") or ("pending" if today else "missing")
    scheduled = sum(j.get("origin") == "scheduled" for j in attempts)
    manual = sum(j.get("origin") == "workbench" for j in attempts)
    # A later reissue cannot change how the first complete report was produced.
    before = [j for j in attempts if (_seconds(published, j.get("created_at")) or 0) == 0]
    manual_after = manual - sum(j.get("origin") == "workbench" for j in before)
    receipts = [j for j in before if not j.get("missing_receipt")]
    monitored = bool(receipts) and all((j.get("result") or {}).get("monitor_version") == 1 for j in receipts)
    success = any(j.get("status") == "completed" and _seconds(j.get("created_at"), published) is not None
                  and (not first.get("market_job_id") or first["market_job_id"] == j.get("job_id"))
                  for j in receipts)
    automatic = state == "ready" and success and all(j.get("origin") == "scheduled" for j in before)
    durations = {}
    for j in receipts:
        for key, stage in ((j.get("result") or {}).get("pipeline") or {}).items():
            if not isinstance(stage, dict) or stage.get("status") != "completed" or key in durations:
                continue
            seconds = _seconds(stage.get("started_at"), stage.get("finished_at"))
            if seconds is not None:
                durations[key] = seconds
    failures = [j for j in attempts if j.get("status") == "failed"]
    resumed = sum(bool(j.get("resumed_from") or (j.get("result") or {}).get("resumed_from")) for j in attempts)
    # A re-publication or a manual run isn't evidence of an automatic retry.
    retries = sum(j.get("origin") == "scheduled" for j in attempts) - int(scheduled > 0)
    return dict(date=day, state=state, scheduled=scheduled, manual=manual, automatic=automatic,
                monitored=monitored, manual_after=manual_after, retries=retries, resumed=resumed, editions=len(reports),
                failures=len(failures), error=(failures[0].get("message") or "")[:180] if failures else "",
                latency=latency, published_at=published, durations=durations, run=current.get("run_id"))


def _window(rows: list[dict], size: int) -> dict:
    rows = rows[:size]
    timed = [r["latency"] for r in rows if r["latency"] is not None]
    auto = sum(r["automatic"] for r in rows)
    observed = sum(r["monitored"] and r["state"] != "pending" for r in rows)
    timings = {k: round(mean(r["durations"][k] for r in rows if k in r["durations"]))
               for k in sorted({key for row in rows for key in row["durations"]})}
    return dict(size=size, observed=observed, ready=sum(r["state"] == "ready" for r in rows),
                automatic=auto, manual=sum(r["manual"] > 0 for r in rows), timed=len(timed),
                timely=sum(t <= 900 for t in timed), retries=sum(r["retries"] for r in rows),
                failures=sum(r["failures"] for r in rows), durations=timings,
                mean_seconds=round(mean(timed)) if timed else None,
                passed=auto >= (5 if size == 5 else 19) if observed == size else None)


def summary(sessions: list[str], jobs: list, catalog: list, current: dict) -> dict:
    """Keep missing sessions visible. A partial window never receives a passing grade."""
    if not sessions:
        return {}
    target = sessions[-1]
    rows = [_day(d, jobs, catalog, d == target) for d in reversed(sessions[-20:])]
    # A missing day after monitoring began is an observed failure. Preserve
    # earlier days as historical context without grading an unobserved release.
    first = min((job["target_date"] for job in jobs if job.get("target_date") and not job.get("missing_receipt")
                 and (job.get("result") or {}).get("monitor_version") == 1), default=None)
    recorded = {job.get("target_date") for job in jobs if not job.get("missing_receipt")}
    for row in rows:
        if first and row["date"] > first and row["date"] not in recorded:
            row["monitored"] = True
    checks = ["ledger", "market", "stock_score", "daily", "delivery"]
    if "personal" in current:
        checks.append("personal")
    unaligned = []
    for key in checks:
        stage = current.get(key) or {}
        if (stage.get("status") != "completed" or stage.get("date") != target
                or key in ("daily", "delivery") and (not rows[0]["run"] or stage.get("run_id") != rows[0]["run"])):
            unaligned.append(key)
    channels = (current.get("delivery") or {}).get("channels")
    if channels is not None and "delivery" not in unaligned:
        production = channels.get("production") or {}
        ledger = (current.get("ledger") or {}).get("result") or {}
        expected = ((ledger.get("ledger_run_ids") or {}).get("production")
                    or ledger.get("native_ledger") or ledger.get("run_id"))
        package = (current.get("publication") or {}).get("active_package_id")
        if (production.get("status") != "completed" or production.get("signal_date") != target
                or not expected or expected != production.get("ledger_run_id")
                or package and production.get("package_id") != package):
            unaligned.append("delivery")
    return dict(days=rows, windows=[_window(rows, size) for size in (5, 20)],
                synchronized=not unaligned and rows[0]["state"] == "ready", unaligned=unaligned)


def diagnostics() -> dict:
    """Read only validated same-account diagnostic summaries; no launches or strategy writes."""
    from . import risk_warning_pair, rotation_control, rotation_lab

    account = rotation_control._latest()
    model, package = account.get("model_id"), account.get("package_id")
    if not model or not package:
        return {"status": "pending"}
    return dict(status="ready", date=account["as_of"], model_id=model, package_id=package,
                lab=rotation_lab.overview(model, package), risk=risk_warning_pair.overview(model, package))
