"""Run one bounded, post-close update of every stock in the raw warehouse."""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, time
import json
import logging
from pathlib import Path
import sqlite3
import time as clock
from typing import Callable
from zoneinfo import ZoneInfo

import pandas as pd

from my_strategy.data_manager.config import load_data_config
from my_strategy.data_manager.updater import DailyUpdater
from my_strategy.research_workbench import latent_api
from my_strategy.research_workbench.runner import write_json as _write_result
from my_strategy.storage.access_layer import get_data_access
from my_strategy.storage.db_paths import raw_db_path

PROGRESS_PREFIX = "KHQUANT_DATA_UPDATE_PROGRESS="
SHANGHAI = ZoneInfo("Asia/Shanghai")
COMPLETENESS_WINDOW = 10
COMPLETENESS_RATIO = 0.9


def configured_update_after_hour(config: dict | None = None) -> int:
    """Return the Shanghai-clock hour from which today's session is eligible."""
    settings = load_data_config() if config is None else config
    return int(settings.get("update", {}).get("update_after_hour", 15))


def trading_sessions(calendar_path: Path | None = None) -> pd.DatetimeIndex:
    path = calendar_path or latent_api._calendar_path()
    frame = pd.read_csv(path)
    if not {"date", "is_trading_day"}.issubset(frame.columns):
        raise ValueError("已验证交易日历缺少 date 或 is_trading_day。")
    days = pd.to_datetime(frame["date"], errors="coerce")
    if days.isna().any() or days.duplicated().any():
        raise ValueError("已验证交易日历包含无效或重复日期。")
    return pd.DatetimeIndex(days.loc[frame["is_trading_day"].eq(1)]).sort_values()


def latest_complete_session(
    now: datetime | None = None,
    *,
    calendar_path: Path | None = None,
    update_after_hour: int | None = None,
) -> str:
    """Return the latest verified session whose regular close has passed."""
    current = now or datetime.now(SHANGHAI)
    if current.tzinfo is None:
        current = current.replace(tzinfo=SHANGHAI)
    else:
        current = current.astimezone(SHANGHAI)
    if update_after_hour is None:
        update_after_hour = configured_update_after_hour()
    if not 0 <= update_after_hour <= 23:
        raise ValueError("数据更新收盘时刻必须为 0 至 23。")
    sessions = trading_sessions(calendar_path)
    today = pd.Timestamp(current.date())
    close_passed = current.time() >= time(update_after_hour, 0)
    eligible = sessions[sessions <= today] if close_passed else sessions[sessions < today]
    if eligible.empty:
        raise ValueError("已验证交易日历中没有最近完整交易日。")
    return eligible[-1].date().isoformat()


def _connection() -> sqlite3.Connection:
    path = raw_db_path().resolve(strict=True)
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)


def _market(connection: sqlite3.Connection) -> dict:
    first, last, total = connection.execute(
        """SELECT MIN(first_date), (SELECT MAX(date) FROM stock_daily_normalized),
                  COUNT(*) FROM securities WHERE raw_rows > 0"""
    ).fetchone()
    latest_stocks = connection.execute(
        "SELECT COUNT(*) FROM stock_daily_normalized WHERE date=? AND has_trade_price=1", (last,),
    ).fetchone()[0] if last else 0
    return {
        "data_start": first,
        "latest_date": last,
        "total_stocks": int(total),
        "latest_stocks": int(latest_stocks),
    }


def _validate_target(connection: sqlite3.Connection, target: str) -> dict:
    rows, traded = connection.execute(
        "SELECT COUNT(*), COALESCE(SUM(has_trade_price=1), 0) FROM stock_daily_normalized WHERE date=?",
        (target,),
    ).fetchone()
    invalid = connection.execute(
        """SELECT COUNT(*) FROM stock_daily_normalized
           WHERE date=? AND has_trade_price=1 AND (
               open IS NULL OR high IS NULL OR low IS NULL OR close IS NULL OR volume IS NULL
               OR open<=0 OR high<=0 OR low<=0 OR close<=0 OR volume<=0
               OR high<low OR high<open OR high<close OR low>open OR low>close
           )""",
        (target,),
    ).fetchone()[0]
    duplicates = connection.execute(
        """SELECT COUNT(*) FROM (
               SELECT stock, date FROM stock_daily_normalized WHERE date=? GROUP BY stock, date HAVING COUNT(*)>1
           )""",
        (target,),
    ).fetchone()[0]
    return {
        "target_rows": int(rows),
        "target_trade_rows": int(traded),
        "invalid_trade_rows": int(invalid),
        "duplicate_stock_dates": int(duplicates),
        "passed": bool(traded and not invalid and not duplicates),
    }


def _session_counts(connection: sqlite3.Connection, end: str,
                    limit: int = COMPLETENESS_WINDOW) -> list[tuple[str, int]]:
    rows = connection.execute(
        """SELECT date, COUNT(DISTINCT stock) FROM stock_daily_normalized
           WHERE date <= ? GROUP BY date ORDER BY date DESC LIMIT ?""",
        (end, int(limit)),
    ).fetchall()
    return [(str(day), int(count)) for day, count in reversed(rows)]


def incomplete_sessions_from_counts(counts: list[tuple[str, int]], *,
                                    ratio: float = COMPLETENESS_RATIO) -> list[dict]:
    """Return sessions whose stock count is far below the recent median."""
    if len(counts) < 3:
        return []
    expected = int(round(pd.Series([count for _, count in counts]).median()))
    floor = expected * ratio
    return [
        {"date": day, "stocks": count, "expected": expected}
        for day, count in counts if count < floor
    ]


def _incomplete_sessions(connection: sqlite3.Connection, end: str,
                         *, limit: int = COMPLETENESS_WINDOW) -> list[dict]:
    return incomplete_sessions_from_counts(_session_counts(connection, end, limit))


def _missing_stocks(connection: sqlite3.Connection, day: str) -> list[str]:
    return [str(row[0]) for row in connection.execute(
        """SELECT stock FROM securities WHERE COALESCE(raw_rows, 0) > 0
           AND stock NOT IN (SELECT stock FROM stock_daily_normalized WHERE date = ?)
           ORDER BY stock""",
        (day,),
    )]


def _confirmed_nontrading(target: str) -> dict[str, str]:
    from my_strategy.latent_quant.data import _status_evidence
    from .expert_config import _ARCHIVE
    from .tail_adjustment import STATUS_FILE, active_tail_evidence
    from .universe import load_universe

    if not _ARCHIVE["roster"].is_file():
        return {}
    log = logging.getLogger(__name__)
    try:
        roster = load_universe(_ARCHIVE["roster"], "shsz")
    except (OSError, ValueError, KeyError) as error:
        log.warning("忽略未通过校验的可选证券名录：%s", error)
        return {}
    day = pd.Timestamp(target)
    reasons = {code: f"delisted: {row.source_url}"
               for code, row in roster.loc[roster["delist_date"].le(day)].iterrows()}
    paths = [_ARCHIVE[key] for key in ("status_roster", "status_updates", "status_star")]
    try:
        active = active_tail_evidence(_ARCHIVE["status_updates"].parent / "hfq-tail")
    except (OSError, ValueError, KeyError, TypeError) as error:
        log.warning("忽略未通过校验的可选停牌证据版本：%s", error)
        active = None
    if active is not None:
        paths.insert(0, active / STATUS_FILE)
    for path in (path for path in paths if path.is_file()):
        try:
            statuses = _status_evidence([path], roster.index.tolist(), pd.DatetimeIndex([day]))
        except (OSError, ValueError, KeyError) as error:
            log.warning("忽略未通过校验的可选停牌记录 %s：%s", path.name, error)
            continue
        for row in statuses.itertuples(index=False):
            if isinstance(row.source_url, str) and row.source_url.strip():
                reasons.setdefault(row.stock, f"{row.market_status}: {row.source_url}")
    return reasons


def _repair_incomplete(connection: sqlite3.Connection, updater: DailyUpdater, end: str, *,
                       limit: int = COMPLETENESS_WINDOW, ratio: float = COMPLETENESS_RATIO,
                       sleep_seconds: float = 0.0, skip: set[str] | frozenset[str] = frozenset(),
                       target_nontrading: frozenset[str] = frozenset()) -> list[dict]:
    """Refetch only the stocks missing from a session that is short of its peers."""
    repairs = []
    for gap in incomplete_sessions_from_counts(_session_counts(connection, end, limit), ratio=ratio):
        excluded = (skip | target_nontrading if gap["date"] == end
                    else skip | set(_confirmed_nontrading(gap["date"])))
        missing = [code for code in _missing_stocks(connection, gap["date"]) if code not in excluded]
        filled = failed = 0
        for code in missing:
            row = updater.update_one(code, start_date=gap["date"], end_date=gap["date"], refresh=True)
            if str(row.get("status", "")) == "success":
                filled += 1
            else:
                failed += 1
            if sleep_seconds > 0:
                clock.sleep(sleep_seconds)
        stocks = int(connection.execute(
            "SELECT COUNT(DISTINCT stock) FROM stock_daily_normalized WHERE date = ?", (gap["date"],),
        ).fetchone()[0])
        repairs.append({
            "date": gap["date"], "before": gap["stocks"], "missing": len(missing),
            "filled": filled, "failed": failed, "stocks": stocks,
            "expected": gap["expected"], "complete": stocks >= gap["expected"] * ratio,
        })
    return repairs


def _failure_reason(message: str) -> str:
    """Keep source diagnostics bounded and omit provider URLs and credentials."""
    first = message.lower().split("|", 1)[0]
    source = "腾讯" if first.startswith("tencent:") else "主源"
    if any(reason in first for reason in ("timeout", "timed out", "超时", "秒内未返回")):
        return source + "请求超时"
    if "empty" in first or "无数据" in first:
        return source + "无当日数据"
    return source + "请求或核验失败"


def run_update(job_id: str, end_date: str, result_path: Path, *, config: dict | None = None,
               on_progress: Callable[[dict], None] | None = None, verbose: bool = True,
               staged_skips: dict[str, str] | None = None) -> dict:
    if not latent_api.ID.fullmatch(job_id):
        raise ValueError("更新任务编号无效。")
    target = datetime.strptime(end_date, "%Y-%m-%d").date().isoformat()
    started_at = latent_api._timestamp()
    with closing(_connection()) as connection:
        before = _market(connection)
    if before["latest_date"] and before["latest_date"] > target:
        raise ValueError(f"原始仓已包含晚于目标日 {target} 的行情 {before['latest_date']}，拒绝回写。")

    config = config if config is not None else load_data_config()
    updater = DailyUpdater(config)
    updater.confirmed_nontrading = _confirmed_nontrading(target)
    pending = {s: reason for s, reason in (staged_skips or {}).items() if s not in updater.confirmed_nontrading}
    updater.confirmed_nontrading.update(pending)
    updater.incremental_history_repairs = True

    def progress(processed: int, total: int, row: dict) -> None:
        if processed == total or processed % 25 == 0 or processed == 1:
            snapshot = {
                "processed": processed,
                "total": total,
                "last_code": row.get("code", ""),
                "last_status": row.get("status", ""),
            }
            if on_progress is not None:
                on_progress(snapshot)
            if verbose:
                print(PROGRESS_PREFIX + json.dumps(snapshot, ensure_ascii=False), flush=True)

    report = updater.update_pool(mode="db", end_date=target, progress=progress)
    if report.empty:
        raise ValueError("原始仓股票池为空，没有执行行情更新。")
    # Reuse the downloader's skip mechanism but explicitly undo the published
    # evidence label before recording anything or deciding whether raw is ready.
    if pending:
        report.loc[report["code"].isin(pending) & report["status"].eq("skipped"), "source"] = "staged_nontrading"
    summary = get_data_access().record_data_update(
        update_id=job_id,
        started_at=started_at,
        finished_at=latent_api._timestamp(),
        mode="db",
        stocks_requested="",
        end_date=target,
        report=report,
    )
    statuses = report.get("status", pd.Series(dtype=str)).astype(str)
    last_dates = report.get("last_date", pd.Series(dtype=str)).astype(str)
    cache_hits = report.get("cache_hit", pd.Series(False, index=report.index)).eq(True)
    verified_no_trade = statuses.eq("skipped") & report.get("source", pd.Series("", index=report.index)).eq("verified_nontrading")
    staged_no_trade = statuses.eq("skipped") & report["code"].isin(pending)
    target_unverified = report.get("target_trade_valid", pd.Series(True, index=report.index)).eq(False)
    repairs: list[dict] = []
    if bool(config.get("update", {}).get("repair_incomplete", True)):
        repair_sleep = float(config.get("update", {}).get("sleep_seconds", 0.8))
        failed_codes = frozenset(report.loc[statuses == "failed", "code"].astype(str))
        with closing(_connection()) as connection:
            repairs = _repair_incomplete(
                connection, updater, target, sleep_seconds=repair_sleep, skip=failed_codes,
                target_nontrading=frozenset(report.loc[verified_no_trade | staged_no_trade, "code"].astype(str)),
            )
        if repairs and verbose:
            print(PROGRESS_PREFIX + json.dumps({"repair": repairs}, ensure_ascii=False), flush=True)
    target_covered = statuses.eq("success") & last_dates.eq(target) & ~target_unverified
    target_success = int(target_covered.sum())
    all_reached = bool(len(report)) and (target_covered | verified_no_trade).all()
    with closing(_connection()) as connection:
        after = _market(connection)
        validation = _validate_target(connection, target)
        remaining = _incomplete_sessions(connection, target)
    if after["latest_date"] and after["latest_date"] > target:
        raise ValueError(f"更新后出现晚于目标日的行情 {after['latest_date']}。")
    reached = after["latest_date"] == target and validation["passed"]
    complete = not remaining
    if reached and all_reached and not summary["failed"] and complete:
        status = "completed"
        message = f"原始仓日线已更新至 {target}。" if verified_no_trade.any() else f"原始仓全部股票的日线已更新至 {target}。"
    elif reached and target_success:
        status = "partial"
        missing = len(report) - target_success - int(verified_no_trade.sum())
        message = f"原始行情已部分更新至 {target}，{missing - int(staged_no_trade.sum())} 只股票仍待补采。"
        if staged_no_trade.any():
            message += f" {int(staged_no_trade.sum())} 只暂存无交易，待发布后复核。"
        if remaining:
            days = "、".join(f"{item['date']}（{item['stocks']} 只）" for item in remaining)
            message += f"交易日 {days} 低于近期水平，未能补齐。"
    else:
        status = "failed"
        message = f"更新未形成通过验证的 {target} 原始日线覆盖。"
    failures = report.loc[statuses == "failed"].head(5)
    failure_examples = [
        f"{row.get('code', '')}: {str(row.get('error_msg', ''))[:180]}"
        for _, row in failures.iterrows()
    ]
    result = {
        "schema": "khquant_data_update_v1",
        "job_id": job_id,
        "status": status,
        "message": message,
        "mode": "db",
        "scope_label": "原始仓全部股票",
        "target_date": target,
        "started_at": started_at,
        "finished_at": latent_api._timestamp(),
        "summary": {**summary, "target_success": target_success, "cache_hits": int(cache_hits.sum()),
                    "verified_no_trade": int(verified_no_trade.sum()), "staged_no_trade": int(staged_no_trade.sum())},
        "download_errors": {str(row["code"]): _failure_reason(str(row.get("error_msg", "")))
                            for row in report.loc[statuses.eq("failed")].to_dict("records")},
        "before": before,
        "after": after,
        "validation": validation,
        "repair": repairs,
        "download_profile": report.attrs.get("download_profile", {}),
        "incomplete_sessions": remaining,
        "failure_examples": failure_examples,
    }
    _write_result(result_path, result)
    if verbose:
        print(json.dumps({key: result[key] for key in ("job_id", "status", "message", "summary")}, ensure_ascii=False), flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Update all KHQuant raw-warehouse stocks after market close.")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args()
    from my_strategy.cli import require_legacy_command

    require_legacy_command()
    from my_strategy.research_workbench.market_update import update_lock

    with update_lock():
        run_update(args.job_id, args.end_date, args.result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
