#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Daily incremental update entrypoint."""

from __future__ import annotations

import argparse
from contextlib import closing, nullcontext
import json
import shutil
import sqlite3
import subprocess
import time
from datetime import datetime
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.data_manager.config import load_data_config
from my_strategy.data_manager.local_cache import LocalCache
from my_strategy.data_manager.stock_pool import StockPoolManager
from my_strategy.data_manager.updater import DailyUpdater
from my_strategy.storage.access_layer import get_data_access

POOL_STOCK_TOKENS = {"all", "db", "local", "local_db", "*"}


def _quote_symbol(code: str) -> str:
    raw = str(code).split(".")[0]
    return ("sh" if str(code).upper().endswith(".SH") else "sz") + raw


def _curl_executable() -> str:
    """Return the available curl executable for Windows hosts and Linux containers."""
    for candidate in ("curl.exe", "curl"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    raise FileNotFoundError("curl executable not found")


def _default_for_column(df: pd.DataFrame, column: str):
    dtype = df[column].dtype
    if pd.api.types.is_integer_dtype(dtype):
        return 0
    if pd.api.types.is_float_dtype(dtype):
        return 0.0
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return pd.NaT
    return ""


def _cast_like(df: pd.DataFrame, column: str, value):
    dtype = df[column].dtype
    if pd.api.types.is_integer_dtype(dtype):
        return int(float(value)) if value not in ("", None) else 0
    if pd.api.types.is_float_dtype(dtype):
        return float(value) if value not in ("", None) else 0.0
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return pd.to_datetime(value)
    return "" if value is None else str(value)


def _write_realtime_row(cache: LocalCache, code: str, values: dict) -> bool:
    old = cache.read_stock_daily(code)
    if old.empty or "date" not in old.columns:
        return False
    old["date"] = pd.to_datetime(old["date"])
    row = {col: _default_for_column(old, col) for col in old.columns}
    for column, value in values.items():
        if column in row:
            row[column] = _cast_like(old, column, value)
    new_row = pd.DataFrame([row], columns=old.columns)
    out = pd.concat([old, new_row], ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    out = out.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    cache.save_stock_daily(code, out, source="tencent_realtime")
    return True


def update_today_realtime(config: dict, stocks: list[str] | None, end_date: str | None, batch_size: int = 30) -> pd.DataFrame:
    """Append today's valid realtime OHLC row to the DB-first local cache.

    The updater refuses quotes with zero OHLC or volume, so suspended/no-trade
    stocks keep their previous cache unchanged.
    """
    target_date = end_date or datetime.now().strftime("%Y-%m-%d")
    target_stamp = target_date.replace("-", "")
    cache = LocalCache(config)
    if stocks:
        pool = StockPoolManager(config).build_pool(stocks=stocks)
    else:
        db_stocks = get_data_access().list_stocks()
        if db_stocks:
            pool = pd.DataFrame({"stock": db_stocks})
        elif get_data_access().settings.write_files:
            paths = sorted(cache.stock_daily_dir.glob("*.parquet"))
            pool = pd.DataFrame({"stock": [path.stem for path in paths]})
        else:
            pool = pd.DataFrame({"stock": []})

    rows = []
    codes = pool["stock"].astype(str).drop_duplicates().tolist()
    now_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for start in range(0, len(codes), batch_size):
        batch = codes[start : start + batch_size]
        url = "https://qt.gtimg.cn/q=" + ",".join(_quote_symbol(code) for code in batch)
        try:
            result = subprocess.run(
                [_curl_executable(), "-s", "--noproxy", "*", "--max-time", "20", url],
                capture_output=True,
                timeout=25,
            )
            text = result.stdout.decode("gbk", errors="replace")
        except Exception as exc:
            for code in batch:
                rows.append({"code": code, "last_date": "", "status": "failed", "error_msg": str(exc)})
            continue

        seen: set[str] = set()
        for line in text.splitlines():
            if "=" not in line or "~" not in line:
                continue
            parts = line.split("~")
            if len(parts) < 35:
                continue
            raw = parts[2].strip()
            if not raw.isdigit():
                continue
            code = raw + (".SH" if raw.startswith("6") else ".SZ")
            if code not in batch:
                continue
            seen.add(code)
            stamp = parts[30].strip() if len(parts) > 30 else ""
            if not stamp.startswith(target_stamp):
                rows.append({"code": code, "last_date": "", "status": "skipped", "error_msg": f"quote date {stamp[:8]} != {target_stamp}"})
                continue
            try:
                close = float(parts[3]) if parts[3] else 0.0
                open_price = float(parts[5]) if parts[5] else 0.0
                high = float(parts[33]) if parts[33] else 0.0
                low = float(parts[34]) if parts[34] else 0.0
                volume = float(parts[6].replace(",", "")) if parts[6] else 0.0
                pct_chg = float(parts[32]) if len(parts) > 32 and parts[32] else 0.0
            except Exception as exc:
                rows.append({"code": code, "last_date": "", "status": "failed", "error_msg": f"bad quote: {exc}"})
                continue
            if min(open_price, high, low, close) <= 0 or high < low or volume <= 0:
                rows.append({"code": code, "last_date": "", "status": "skipped", "error_msg": "zero OHLC or volume"})
                continue

            values = {
                "date": pd.to_datetime(target_date),
                "code": code,
                "open": open_price,
                "high": high,
                "low": low,
                "close": close,
                "trade_open": open_price,
                "trade_high": high,
                "trade_low": low,
                "trade_close": close,
                "volume": volume * 100,
                "amount": 0.0,
                "pct_chg": pct_chg,
                "turnover": 0.0,
                "source": "tencent_realtime",
                "updated_at": now_text,
            }
            try:
                ok = _write_realtime_row(cache, code, values)
            except Exception as exc:
                rows.append({"code": code, "last_date": "", "status": "failed", "error_msg": str(exc)})
                continue
            rows.append({"code": code, "last_date": target_date if ok else "", "status": "success" if ok else "failed", "error_msg": "" if ok else "cache missing/invalid"})

        for code in batch:
            if code not in seen:
                rows.append({"code": code, "last_date": "", "status": "failed", "error_msg": "quote missing"})
        if start + batch_size < len(codes):
            time.sleep(0.2)

    return pd.DataFrame(rows)


def summarize_update(
    *,
    report: pd.DataFrame,
    update_id: str,
    started_at: str,
    mode: str,
    stocks_arg: str,
    end_date: str,
) -> dict:
    storage = get_data_access()
    finished_at = datetime.now().astimezone().isoformat(timespec="seconds")
    status = report.get("status", pd.Series(dtype=str)).astype(str).str.lower() if not report.empty else pd.Series(dtype=str)
    summary = {
        "update_id": update_id,
        "started_at": started_at,
        "finished_at": finished_at,
        "mode": mode,
        "stocks": stocks_arg,
        "end_date": end_date,
        "storage": storage.settings.__dict__,
        "total": int(len(report)),
        "success": int((status == "success").sum()),
        "failed": int((status == "failed").sum()),
        "skipped": int((status == "skipped").sum()),
    }
    if storage.settings.write_db:
        summary["db_update_run"] = storage.record_data_update(
            update_id=update_id,
            started_at=started_at,
            finished_at=finished_at,
            mode=mode,
            stocks_requested=stocks_arg,
            end_date=end_date,
            report=report,
        )
        summary["integrity"] = storage.integrity_report()["raw_db"]
    return summary


def _update_whole_warehouse(args, config: dict, *, mode: str, update_id: str) -> int:
    from my_strategy.research_workbench.data_update import configured_update_after_hour, latest_complete_session
    from my_strategy.research_workbench.market_update import UpdateInProgress, run_market_update

    target = args.end_date or latest_complete_session(update_after_hour=configured_update_after_hour(config))
    try:
        result = run_market_update(update_id, target, config=config, stock_update_id=update_id, verbose=not args.json)
    except (UpdateInProgress, OSError, ValueError, sqlite3.DatabaseError) as error:
        message = {"status": "failed", "job_id": update_id, "target_date": target, "error": str(error)}
        print(json.dumps(message, ensure_ascii=False) if args.json else str(error), file=sys.stdout if args.json else sys.stderr)
        return 1
    if args.json:
        stock = result["stock_update"]
        payload = stock["summary"]
        storage = get_data_access()
        raw = Path(result["raw_db_path"])
        with closing(sqlite3.connect(raw.as_uri() + "?mode=ro", uri=True)) as connection:
            row = connection.execute("SELECT report_json FROM data_update_runs WHERE update_id=?", (update_id,)).fetchone()
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        summary = {
            **{key: payload[key] for key in ("total", "success", "failed", "skipped")},
            "update_id": update_id, "started_at": stock["started_at"], "finished_at": stock["finished_at"],
            "mode": mode, "stocks": args.stocks, "end_date": target, "storage": storage.settings.__dict__,
            "db_update_run": payload, "integrity": {"path": str(raw), "exists": True, "integrity_check": integrity},
        }
        print(json.dumps({"summary": summary, "rows": json.loads(row[0]), "market_update": result},
                         ensure_ascii=False, indent=2, default=str))
    return 2 if result["status"] == "partial" else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Update KHQuant DB-first local daily data cache.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "my_strategy" / "configs" / "data_config.yaml"))
    parser.add_argument("--mode", default=None, choices=["custom", "all_a", "db", "local", "local_db"], nargs="?")
    parser.add_argument("--stocks", default="", help="Comma-separated stock codes.")
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--today-realtime", action="store_true", help="Append valid realtime OHLC for --end-date/today into the DB-first local cache.")
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument("--max-stocks", type=int, default=0, help="Optional cap for pool-based updates; 0 means no cap.")
    parser.add_argument("--update-id", default="", help="Optional stable update id recorded in raw SQLite.")
    parser.add_argument("--json", action="store_true", help="Print a JSON payload with rows and DB summary.")
    args = parser.parse_args()

    from my_strategy.research_workbench import v3_runtime

    if v3_runtime.enabled():
        if not v3_runtime.settings()["market"]:
            parser.error("V3 行情更新已暂停，禁止补采和核验。")
        parser.error("V3 已接管，请使用 python -m my_strategy.cli update-data 进行完整行情更新。")

    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    update_id = args.update_id or f"data_update_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    config = load_data_config(args.config)
    stocks_arg = args.stocks.strip()
    effective_mode = args.mode or config.get("stock_pool", {}).get("default_mode", "custom")
    if stocks_arg.lower() in POOL_STOCK_TOKENS:
        stocks = None
        if not args.mode:
            effective_mode = "db" if stocks_arg.lower() in {"all", "*"} else stocks_arg.lower()
    else:
        stocks = [item.strip() for item in args.stocks.split(",") if item.strip()] or None
    storage = get_data_access()
    if (storage.settings.write_db and effective_mode in {"db", "local", "local_db"}
            and stocks is None and not args.today_realtime and args.max_stocks == 0):
        sys.exit(_update_whole_warehouse(args, config, mode=effective_mode, update_id=update_id))

    from my_strategy.research_workbench.market_update import UpdateInProgress, update_lock

    try:
        with update_lock() if storage.settings.write_db else nullcontext():
            if args.today_realtime:
                if stocks is None and args.max_stocks > 0:
                    pool = StockPoolManager(config).build_pool(mode=effective_mode).head(args.max_stocks)
                    stocks = pool["stock"].astype(str).tolist()
                report = update_today_realtime(config, stocks=stocks, end_date=args.end_date, batch_size=args.batch_size)
            else:
                updater = DailyUpdater(config)
                report = updater.update_pool(mode=effective_mode, stocks=stocks, end_date=args.end_date, max_stocks=args.max_stocks or None)
            summary = summarize_update(
                report=report, update_id=update_id, started_at=started_at, mode=effective_mode,
                stocks_arg=args.stocks, end_date=args.end_date or datetime.now().strftime("%Y-%m-%d"),
            )
    except UpdateInProgress as error:
        sys.exit(str(error))
    if args.json:
        print(json.dumps({"summary": summary, "rows": report.to_dict("records")}, ensure_ascii=False, indent=2, default=str))
        sys.exit(2 if summary["failed"] else 0)
    if report.empty:
        print("No stocks to update.")
    else:
        print(report.to_string(index=False))
    sys.exit(2 if summary["failed"] else 0)
    print("\nUpdate summary:")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
