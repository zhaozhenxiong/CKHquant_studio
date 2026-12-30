"""Independent daily continuity checks. Never submit jobs or change the current account."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from threading import Event, Thread

import pandas as pd

from . import v3_history as history
from . import v3_history_data as data
from . import v3_runtime as rt
from . import v3_stock as stock
from . import v3_stock_structure as chart
from .runner import write_json

LOG = logging.getLogger(__name__)
LATEST = history.HOME / "monitor" / "latest.json"


def _day(n, paths):
    stamp = pd.Timestamp(n["as_of"])
    filters = [("date", "=", stamp)]
    tape = pd.read_parquet(
        paths["market"],
        filters=filters,
        columns=[*data.KEYS, "has_trade_price", "adjusted_verified", "signal_eligible", "industry"],
    )
    halted = pd.read_parquet(paths["status"], filters=filters, columns=[*data.KEYS, "market_status"])
    roster = pd.read_parquet(paths["roster"], columns=["stock", "list_date", "delist_date"]).set_index(
        "stock"
    )
    totals, _ = data._coverage(tape.assign(history_repaired=False), halted, roster, pd.DatetimeIndex([stamp]))
    scores = pd.read_parquet(
        paths["scores"],
        filters=filters,
        columns=["stock", "train_end", "rag_latest_label_end", *stock.scores.fusion.LABELS],
    )
    state = pd.read_parquet(paths["states"], filters=filters, columns=["feedback_through"])
    if (
        len(state) != 1
        or not state.feedback_through.lt(stamp).all()
        or scores.stock.duplicated().any()
        or len(scores) != n["coverage"]["live"]
        or not scores.train_end.lt(stamp).all()
        or scores.rag_latest_label_end.ge(stamp).any()
        or not scores["V3-14"].between(0, 1).all()
        or set(tape.loc[tape.signal_eligible, "stock"]) != set(scores.stock)
    ):
        raise ValueError("日结评分、可评分证券或标签时点不一致。")
    return {**totals.drop(columns="date").iloc[0].to_dict(), "scored": len(scores), "on_time": n["on_time"]}


def check(report):
    """Verify the signed chain and all dates from validation end through the latest close."""
    current, paths = stock._load(report)
    overlay = history.active(current)
    if not overlay:
        raise ValueError("缺少与当前策略及交易日历匹配的历史版本。")
    doc, files = overlay
    calendar = chart._calendar(doc["calendar"])
    dates = calendar[(calendar > history.native.data.DEV_END) & (calendar <= report["date"])]
    past = pd.read_parquet(files["states"], columns=["date", "feedback_through"])
    if not past.feedback_through.lt(past.date).all():
        raise ValueError("历史反馈截止时间异常。")
    actual = [report["date"]]
    for previous in stock._previous_reports(report, doc["as_of"]):
        if previous["native_policy"] != current["policy"]:
            raise ValueError("日结历史策略包发生变化。")
        actual.append(previous["date"])
    joined = pd.DatetimeIndex([*past.date, *pd.to_datetime(actual[::-1])])
    if actual[-1] != doc["as_of"] or not joined.equals(dates) or joined.has_duplicates:
        raise ValueError("验证后历史评分和正式收盘日期有缺失或重叠。")
    live = _day(current, paths)
    from . import v3_evidence_view

    evidence = v3_evidence_view.load(doc)
    return {
        "evidence_through": evidence["through"] if evidence else None,
        "status": "warning" if live["missing"] or doc["data"]["after_validation"]["missing"] else "verified",
        "history": doc["run_id"],
        "sessions": len(joined),
        "historical": len(past),
        "sealed": len(actual),
        "recent20": min(20, len(joined)),
        "recent250": min(250, len(joined)),
        "live": live,
        "historical_missing": doc["data"]["after_validation"]["missing"],
    }


def status(report):
    try:
        if not history.INDEX.is_file():
            return {"status": "unavailable"}
        if LATEST.is_file():
            row = history._json(LATEST)
            if row["run_id"] == report["run_id"] and row["index"] == rt.checksum(history.INDEX):
                return row
    except rt.ERRORS:
        LOG.exception("Cannot read the independent history health receipt")
        return {"status": "failed"}
    return {"status": "pending"}


def _collect_closed_days(through, today, previous=None):
    """Include weekend publications. Never seal a partial natural day as complete."""
    from . import v3_warning_daily

    start = pd.Timestamp(through)
    end = pd.Timestamp(today) - pd.Timedelta(days=1)
    if previous and previous.get("status") == "completed" and previous.get("as_of"):
        start = max(start, min(pd.Timestamp(previous["as_of"]), end))
    days = pd.date_range(start, end)
    if days.empty:
        return {"status": "pending"}
    results = []
    for day in days:
        latest = v3_warning_daily.collect(str(day.date()))
        results.append((latest["as_of"], latest["status"], latest["event_count"]))
    failed = [date for date, status, _ in results if status != "completed"]
    return {
        "as_of": results[-1][0],
        "status": "partial" if failed else "completed",
        "event_count": results[-1][2],
        "failed_days": failed,
        "research_only": True,
    }


def record(report):
    digest = rt.checksum(history.INDEX)
    try:
        row = check(report)
        if digest != rt.checksum(history.INDEX):
            raise ValueError("巡检期间历史版本变化。")
    except rt.ERRORS as exc:
        LOG.exception("V3 research history verification failed")
        row = {"status": "failed", "error": str(exc)}
    if row.get("evidence_through") and row["status"] != "failed":
        try:
            previous = history._json(LATEST) if LATEST.is_file() else {}
            row["warning_daily"] = _collect_closed_days(
                row["evidence_through"],
                datetime.now(rt.CLOCK).date(),
                previous.get("warning_daily") if previous.get("index") == digest else None,
            )
        except rt.ERRORS as exc:
            LOG.exception("Independent risk disclosure collection failed")
            row["warning_daily"] = {"status": "failed", "error": str(exc)}
    now = datetime.now(timezone.utc)
    row.update(run_id=report["run_id"], date=report["date"], index=digest, checked_at=now.isoformat())
    write_json(LATEST.parent / report["run_id"] / (now.strftime("%Y%m%dT%H%M%S%f") + ".json"), row)
    write_json(LATEST, row)
    return row


@contextmanager
def scheduler():
    """Run on startup, after each day or index change, and once daily even if trading is paused."""
    stop = Event()

    def run():
        last = None
        while not stop.is_set():
            try:
                if history.INDEX.is_file():
                    report = rt.read_report()
                    key = report["run_id"], rt.checksum(history.INDEX), datetime.now(rt.CLOCK).date()
                    if key != last and record(report)["status"] != "failed":
                        last = key
            except rt.ERRORS:
                LOG.exception("Independent history monitor unavailable")
            stop.wait(60 if last else 180)

    thread = Thread(target=run, name="v3-history-check", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)
