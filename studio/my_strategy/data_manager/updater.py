"""Daily incremental update workflow."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import time

import numpy as np
import pandas as pd

from .config import load_data_config
from .downloader import DataDownloader, DownloadResult
from .local_cache import LocalCache
from .stock_pool import StockPoolManager, normalize_stock_code
from .validator import DataValidator
from my_strategy.storage.db_paths import storage_mode


class DailyUpdater:
    def __init__(self, config: dict | None = None):
        self.config = config or load_data_config()
        self.cache = LocalCache(self.config)
        self.downloader = DataDownloader(self.config)
        self.confirmed_nontrading: dict[str, str] = {}
        self.incremental_history_repairs = False

    def update_one(self, code: str, start_date: str | None = None, end_date: str | None = None,
                   *, refresh: bool = False) -> dict:
        code = normalize_stock_code(code)
        update_cfg = self.config.get("update", {})
        if refresh and start_date is None:
            raise ValueError("刷新指定交易日必须提供 start_date。")
        start_date = start_date or update_cfg.get("start_date", "2015-01-01")
        end_date = end_date or datetime.now().strftime("%Y-%m-%d")
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        old_df = self.cache.read_stock_daily(code)
        old_last_date = None if old_df.empty else pd.to_datetime(old_df["date"]).max()
        old_has_trade_prices = False
        if "trade_close" in old_df.columns:
            old_has_trade_prices = pd.to_numeric(old_df["trade_close"], errors="coerce").notna().any()

        download_start = pd.to_datetime(start_date)
        if not refresh and update_cfg.get("auto_incremental", True) and old_last_date is not None and old_has_trade_prices:
            download_start = old_last_date + pd.Timedelta(days=1)

        if not refresh and old_last_date is not None and old_last_date >= pd.to_datetime(end_date) and old_has_trade_prices:
            row = self._status_row(code, old_last_date, len(old_df), "local_cache", "success", "")
            self.cache.update_status(row)
            self.cache.append_log({**row, "time": now, "action": "skip", "start_date": "", "end_date": end_date})
            return row

        if not refresh and download_start > pd.to_datetime(end_date):
            row = self._status_row(code, old_last_date, len(old_df), "local_cache", "success", "")
            self.cache.update_status(row)
            self.cache.append_log({**row, "time": now, "action": "skip", "start_date": "", "end_date": end_date})
            return row

        action = "refresh" if refresh else "update"
        result = self.downloader.download_stock_daily(code, download_start.strftime("%Y-%m-%d"), end_date)
        if not result.ok or result.data is None or result.data.empty:
            row = self._status_row(code, old_last_date, len(old_df), "local_cache", "failed", result.error)
            self.cache.update_status(row)
            self.cache.append_log({**row, "time": now, "action": action, "start_date": download_start.strftime("%Y-%m-%d"), "end_date": end_date})
            return row

        new_df = DataValidator.clean_stock_daily(result.data, code)
        new_valid = DataValidator.validate_stock_daily(new_df, min_rows=1, require_min_rows=False)
        if not new_valid.ok:
            row = self._status_row(code, old_last_date, len(old_df), result.source, "failed", new_valid.error)
            self.cache.update_status(row)
            self.cache.append_log({**row, "time": now, "action": action, "start_date": download_start.strftime("%Y-%m-%d"), "end_date": end_date})
            return row

        merged = pd.concat([old_df, new_df], ignore_index=True) if not old_df.empty else new_df
        merged = DataValidator.clean_stock_daily(merged, code)
        merged_valid = DataValidator.validate_stock_daily(
            merged,
            min_rows=int(self.config.get("cache", {}).get("min_rows_for_valid_stock", 100)),
            require_min_rows=True,
        )
        if not merged_valid.ok:
            row = self._status_row(code, old_last_date, len(old_df), result.source, "failed", merged_valid.error)
            self.cache.update_status(row)
            self.cache.append_log({**row, "time": now, "action": action, "start_date": download_start.strftime("%Y-%m-%d"), "end_date": end_date})
            return row

        if refresh and self.incremental_history_repairs and storage_mode() == "db":
            checked = self._verified_increment(result, code, start_date, end_date)
            if not checked.ok:
                row = self._status_row(code, old_last_date, len(old_df), result.source, "failed", checked.error)
                return self._record(row, action, start_date, end_date)
            repair = checked.data
            self.cache.storage.merge_stock_daily(code, repair, source=result.source,
                                                 replace_dates=repair["date"].dt.strftime("%Y-%m-%d").tolist())
            merged = pd.concat([old_df, repair]).drop_duplicates("date", keep="last")
        else:
            self.cache.save_stock_daily(code, merged, source=result.source)
        last_date = pd.to_datetime(merged["date"]).max()
        row = self._status_row(code, last_date, len(merged), result.source, "success", "")
        self.cache.update_status(row)
        self.cache.append_log({**row, "time": now, "action": action, "start_date": download_start.strftime("%Y-%m-%d"), "end_date": end_date})
        return row

    def update_pool(
        self,
        mode: str | None = None,
        stocks: list[str] | None = None,
        end_date: str | None = None,
        max_stocks: int | None = None,
        progress=None,
    ) -> pd.DataFrame:
        pool = StockPoolManager(self.config).build_pool(mode=mode, stocks=stocks)
        if max_stocks and max_stocks > 0:
            pool = pool.head(max_stocks).copy()
        update = self.config.get("update", {})
        if (not pool.empty and mode in {"db", "local", "local_db"} and storage_mode() == "db"
                and update.get("auto_incremental", True)):
            target = end_date or datetime.now().date().isoformat()
            return self._update_db_pool(pool["stock"].tolist(), target, progress)
        rows = []
        total = len(pool)
        sleep_seconds = float(self.config.get("update", {}).get("sleep_seconds", 0.8))
        for index, (_, item) in enumerate(pool.iterrows(), 1):
            row = self.update_one(item["stock"], end_date=end_date)
            rows.append(row)
            if progress is not None:
                progress(index, total, row)
            if sleep_seconds > 0 and (row.get("source"), row["status"]) != ("local_cache", "success"):
                time.sleep(sleep_seconds)
        return pd.DataFrame(rows)

    def _update_db_pool(self, codes: list[str], target: str, progress) -> pd.DataFrame:
        started = time.perf_counter()
        states = self.cache.storage.stock_update_states(target)
        classified_at = time.perf_counter()
        source_config = self.config.get("data_sources", {})
        primary = source_config.get("primary", "akshare").lower()
        fallback = [source for source in source_config.get("fallback", ["baostock"])
                    if source.lower() != primary]
        settings = self.config.get("update", {})
        workers = int(settings.get("primary_workers", 4)) if primary == "tencent" else 1
        if not 1 <= workers <= 8:
            raise ValueError("日线主源并发数必须在 1 至 8 之间。")
        interval = float(settings.get("sleep_seconds", 0.8))
        processed = 0
        rows: dict[str, dict] = {}

        def complete(code: str, row: dict) -> None:
            nonlocal processed
            rows[code] = row
            processed += 1
            if progress is not None:
                progress(processed, len(codes), row)

        downloads, legacy = [], []
        for code in codes:
            state = states.get(code, {})
            last = state.get("last_date")
            size = state.get("rows", 0)
            if state.get("target_trade_valid"):
                row = self._status_row(code, target, size, "local_cache", "success", "")
                complete(code, {**row, "cache_hit": True})
            elif (reason := self.confirmed_nontrading.get(code)) is not None:
                row = self._status_row(code, last, size, "verified_nontrading", "skipped", "")
                complete(code, {**row, "skip_reason": reason})
            elif last and last <= target and state.get("has_trade_price") and primary == "tencent":
                start = target if last == target else (pd.Timestamp(last) + pd.Timedelta(days=1)).date().isoformat()
                downloads.append((code, start))
            else:
                legacy.append(code)

        primary_started = time.perf_counter()
        retry = []
        if downloads:
            batch_size = min(8, workers * 2)
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="daily-tencent") as pool:
                for offset in range(0, len(downloads), batch_size):
                    window = downloads[offset:offset + batch_size]
                    futures = [pool.submit(self.downloader.download_tencent_primary, code, start, target)
                               for code, start in window]
                    ready = []
                    for (code, start), future in zip(window, futures, strict=True):
                        result = self._verified_increment(future.result(), code, start, target)
                        if not result.ok and fallback:
                            retry.append((code, start, result.error))
                        else:
                            ready.append((code, start, result))
                    if ready:
                        with self.cache.storage.daily_update_batch():
                            committed = [(code, self._store_increment(code, start, target, states[code], result))
                                         for code, start, result in ready]
                        for code, row in committed:
                            complete(code, row)

        fallback_started = time.perf_counter()
        for code, start, primary_error in retry:
            result = self._verified_increment(
                self.downloader.download_stock_daily(code, start, target, sources=fallback), code, start, target,
            )
            if not result.ok:
                result.error = " | ".join(part for part in (primary_error, result.error) if part)
            complete(code, self._store_increment(code, start, target, states[code], result))
            if interval > 0:
                time.sleep(interval)
        legacy_started = time.perf_counter()
        for code in legacy:
            complete(code, self.update_one(code, end_date=target))
            if interval > 0:
                time.sleep(interval)
        report = pd.DataFrame([rows[code] for code in codes])
        report.attrs["download_profile"] = {
            "cache_query_seconds": round(classified_at - started, 3),
            "primary_stocks": len(downloads), "workers": workers,
            "primary_wall_seconds": round(fallback_started - primary_started, 3),
            "fallback_stocks": len(retry), "fallback_wall_seconds": round(legacy_started - fallback_started, 3),
            "legacy_stocks": len(legacy), "legacy_wall_seconds": round(time.perf_counter() - legacy_started, 3),
        }
        return report

    @staticmethod
    def _verified_increment(result: DownloadResult, code: str, start: str, end: str) -> DownloadResult:
        if not result.ok:
            return result
        frame = DataValidator.clean_stock_daily(result.data, code)
        fields = ["trade_open", "trade_high", "trade_low", "trade_close", "volume"]
        if not frame.empty and {"date", *fields}.issubset(frame.columns):
            raw = frame[fields]
            valid = (np.isfinite(raw).all(axis=1) & raw.gt(0).all(axis=1)
                     & raw["trade_low"].le(raw[["trade_open", "trade_close"]].min(axis=1))
                     & raw["trade_high"].ge(raw[["trade_open", "trade_close"]].max(axis=1)))
            frame = frame.loc[valid & frame["date"].between(start, end)]
            if not frame.empty:
                return DownloadResult(True, frame, result.source)
        return DownloadResult(False, error=f"{result.source}: 指定区间没有通过原价量校验的日线。")

    def _store_increment(self, code: str, start: str, target: str, state: dict, result: DownloadResult) -> dict:
        last, size = state["last_date"], state["rows"]
        source, error = result.source or "local_cache", result.error
        if result.ok and result.data is not None:
            fresh = result.data
            target_valid = fresh["date"].eq(target).any()
            target_replacement = state.get("target_present") or state.get("target_raw_present")
            replace_dates = (target,) if target_replacement and target_valid else ()
            replacing_row = int(bool(replace_dates) and bool(state.get("target_present")))
            # The warehouse already has raw history for this stock. Persist
            # verified bars even when a recent listing has few prior sessions.
            valid = DataValidator.validate_stock_daily(fresh, require_min_rows=False)
            if valid.ok:
                written = self.cache.storage.merge_stock_daily(code, fresh, source=source, replace_dates=replace_dates)
                if written:
                    new_last = max(last, fresh["date"].max().date().isoformat())
                    row = self._status_row(code, new_last, size + written - replacing_row, source, "success", "")
                    return {**self._record(row, "update", start, target), "target_trade_valid": target_valid}
                current = self.cache.storage.stock_update_states(target).get(code, {})
                if current.get("target_trade_valid"):
                    return {**self._status_row(code, target, current["rows"], "local_cache", "success", ""),
                            "cache_hit": True}
                error = "提交时目标日仍缺少可验证的行情。"
            else:
                error = valid.error
        row = self._status_row(code, last, size, source, "failed", error)
        return self._record(row, "update", start, target)

    def _record(self, row: dict, action: str, start: str, end: str) -> dict:
        self.cache.update_status(row)
        self.cache.append_log({**row, "time": row["last_update_time"], "action": action,
                               "start_date": start, "end_date": end})
        return row

    @staticmethod
    def _status_row(code: str, last_date, rows: int, source: str, status: str, error_msg: str) -> dict:
        if pd.isna(last_date):
            last_date_text = ""
        elif last_date is None:
            last_date_text = ""
        else:
            last_date_text = pd.to_datetime(last_date).strftime("%Y-%m-%d")
        return {
            "code": code,
            "last_date": last_date_text,
            "last_update_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "rows": rows,
            "source": source,
            "status": status,
            "error_msg": error_msg,
        }
