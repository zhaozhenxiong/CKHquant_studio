#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DB-first repository for raw daily market data."""

from __future__ import annotations

from collections.abc import Collection, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import sqlite3
from threading import local
from typing import Any

import pandas as pd

from my_strategy.storage.db_paths import raw_db_path
from my_strategy.storage.warehouse_schema import create_views, init_warehouse


@dataclass
class _DailyUpdateBatch:
    connection: sqlite3.Connection | None = None
    initial_changes: int = 0
    failed: bool = False


class RawMarketRepository:
    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path else raw_db_path()
        if not self.db_path.is_absolute():
            self.db_path = Path.cwd() / self.db_path
        self._daily_batch = local()

    def exists(self) -> bool:
        return self.db_path.exists()

    def connect(self) -> sqlite3.Connection:
        if getattr(self._daily_batch, "current", None) is not None:
            raise RuntimeError("请在日线写入批次之外执行常规仓库操作。")
        return self._connect()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            init_warehouse(conn)
        except BaseException:
            conn.close()
            raise
        return conn

    @contextmanager
    def daily_update_batch(self) -> Iterator[None]:
        """Share one short writer transaction for prepared daily rows and their audit records."""
        if getattr(self._daily_batch, "current", None) is not None:
            raise RuntimeError("日线写入批次不允许嵌套。")
        batch = _DailyUpdateBatch()
        self._daily_batch.current = batch
        try:
            yield
            if batch.failed:
                raise RuntimeError("日线写入批次已失败，整组操作回滚。")
            conn = batch.connection
            if conn is not None and conn.total_changes != batch.initial_changes:
                conn.commit()
        finally:
            del self._daily_batch.current
            if batch.connection is not None:
                # sqlite3 closes by rolling back any transaction that has not committed.
                batch.connection.close()

    @contextmanager
    def _daily_writer(self) -> Iterator[sqlite3.Connection]:
        batch = getattr(self._daily_batch, "current", None)
        if batch is None:
            with closing(self.connect()) as conn, conn:
                initial_changes = conn.total_changes
                yield conn
                if conn.total_changes == initial_changes:
                    conn.rollback()
            return
        if batch.failed:
            raise RuntimeError("日线写入批次已失败。")
        try:
            if batch.connection is None:
                batch.connection = self._connect()
                batch.initial_changes = batch.connection.total_changes
            yield batch.connection
        except BaseException:
            batch.failed = True
            raise

    def list_stocks(self) -> list[str]:
        if not self.db_path.exists():
            return []
        with self.connect() as conn:
            rows = conn.execute("SELECT stock FROM securities ORDER BY stock").fetchall()
        return [str(row["stock"]) for row in rows]

    def has_stock(self, code: str) -> bool:
        if not self.db_path.exists():
            return False
        with self.connect() as conn:
            row = conn.execute("SELECT 1 FROM stock_daily_normalized WHERE stock = ? LIMIT 1", (code,)).fetchone()
        return row is not None

    def read_stock_daily(self, code: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        if not self.db_path.exists():
            return pd.DataFrame()
        clauses = ["stock = ?"]
        params: list[Any] = [code]
        if start_date:
            clauses.append("date >= ?")
            params.append(str(start_date))
        if end_date:
            clauses.append("date <= ?")
            params.append(str(end_date))
        sql = f"""
            SELECT stock AS code, date, open, high, low, close,
                   factor_open, factor_high, factor_low, factor_close,
                   volume, amount, turnover, pct_chg,
                   open AS trade_open, high AS trade_high, low AS trade_low, close AS trade_close,
                   source, source_file, imported_at AS updated_at
            FROM stock_daily_normalized
            WHERE {' AND '.join(clauses)}
            ORDER BY date
        """
        with self.connect() as conn:
            df = pd.read_sql_query(sql, conn, params=params)
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"])
        return df

    def read_stock_daily_batch(
        self,
        stocks: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
        *,
        chunk_size: int = 500,
    ) -> pd.DataFrame:
        """Read daily bars for many stocks with chunked SQL IN queries."""
        if not self.db_path.exists() or not stocks:
            return pd.DataFrame()
        frames: list[pd.DataFrame] = []
        ordered_stocks = [str(stock) for stock in stocks if str(stock).strip()]
        with self.connect() as conn:
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("PRAGMA cache_size=-200000")
            conn.execute("PRAGMA mmap_size=268435456")
            for start in range(0, len(ordered_stocks), chunk_size):
                chunk = ordered_stocks[start : start + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                clauses = [f"stock IN ({placeholders})"]
                params: list[Any] = list(chunk)
                if start_date:
                    clauses.append("date >= ?")
                    params.append(str(start_date))
                if end_date:
                    clauses.append("date <= ?")
                    params.append(str(end_date))
                sql = f"""
                    SELECT stock, stock AS code, date, open, high, low, close,
                           factor_open, factor_high, factor_low, factor_close,
                           volume, amount, turnover, pct_chg,
                           open AS trade_open, high AS trade_high, low AS trade_low, close AS trade_close,
                           source, source_file, imported_at AS updated_at
                    FROM stock_daily_normalized
                    WHERE {' AND '.join(clauses)}
                    ORDER BY stock, date
                """
                frame = pd.read_sql_query(sql, conn, params=params)
                if not frame.empty:
                    frames.append(frame)
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True)
        df["date"] = pd.to_datetime(df["date"])
        return df.sort_values(["stock", "date"]).reset_index(drop=True)

    def stock_daily_coverage(
        self,
        stocks: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        if not self.db_path.exists() or not stocks:
            return {}
        out: dict[str, dict[str, Any]] = {}
        ordered_stocks = [str(stock) for stock in stocks if str(stock).strip()]
        with self.connect() as conn:
            for start in range(0, len(ordered_stocks), 500):
                chunk = ordered_stocks[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                clauses = [f"stock IN ({placeholders})"]
                params: list[Any] = list(chunk)
                if start_date:
                    clauses.append("date >= ?")
                    params.append(str(start_date))
                if end_date:
                    clauses.append("date <= ?")
                    params.append(str(end_date))
                rows = conn.execute(
                    f"""
                    SELECT stock, MIN(date) AS first_date, MAX(date) AS last_date, COUNT(*) AS rows
                    FROM stock_daily_normalized
                    WHERE {' AND '.join(clauses)}
                    GROUP BY stock
                    """,
                    params,
                ).fetchall()
                for row in rows:
                    out[str(row["stock"])] = {
                        "first_date": row["first_date"],
                        "last_date": row["last_date"],
                        "rows": int(row["rows"] or 0),
                    }
        return out

    def upsert_stock_daily(self, code: str, df: pd.DataFrame, *, source: str = "unknown") -> int:
        if df is None or df.empty:
            return 0
        imported_at = datetime.now().astimezone().isoformat(timespec="seconds")
        raw, normalized = _daily_tables(df, code=code, source=source, imported_at=imported_at)
        first_date = normalized["date"].min() if not normalized.empty else None
        last_date = normalized["date"].max() if not normalized.empty else None
        with closing(self.connect()) as conn, conn:
            conn.execute("DELETE FROM stock_daily_raw WHERE stock = ?", (code,))
            conn.execute("DELETE FROM stock_daily_normalized WHERE stock = ?", (code,))
            _append_dataframe(conn, "stock_daily_raw", raw)
            _append_dataframe(conn, "stock_daily_normalized", normalized)
            conn.execute(
                """
                INSERT INTO securities (stock, exchange, name, first_date, last_date, raw_rows, source_file, updated_at, imported_at)
                VALUES (?, ?, '', ?, ?, ?, ?, ?, ?)
                ON CONFLICT(stock) DO UPDATE SET
                    first_date=excluded.first_date,
                    last_date=excluded.last_date,
                    raw_rows=excluded.raw_rows,
                    source_file=excluded.source_file,
                    updated_at=excluded.updated_at,
                    imported_at=excluded.imported_at
                """,
                (
                    code,
                    code.split(".")[-1] if "." in code else "",
                    first_date,
                    last_date,
                    int(len(raw)),
                    f"db://stock_daily/{code}",
                    imported_at,
                    imported_at,
                ),
            )
            create_views(conn)
        return int(len(normalized))

    def merge_stock_daily(
        self,
        code: str,
        df: pd.DataFrame,
        *,
        source: str = "unknown",
        replace_dates: Collection[str] = (),
    ) -> int:
        """Write validated missing dates, or replace only the explicitly approved dates."""
        if df is None or df.empty:
            return 0
        imported_at = datetime.now().astimezone().isoformat(timespec="seconds")
        raw, normalized = _daily_tables(df.reset_index(drop=True), code=code, source=source, imported_at=imported_at)
        if len(normalized) != len(df):
            raise ValueError("增量日线包含无效或重复交易日。")
        dates = set(normalized["date"])
        bounds = (code, min(dates), max(dates))
        with self._daily_writer() as conn:
            # Schema initialization has already taken the write lock through its metadata upsert.
            existing = {row["date"] for row in conn.execute(
                """
                SELECT date FROM stock_daily_normalized WHERE stock = ? AND date BETWEEN ? AND ?
                UNION
                SELECT date FROM stock_daily_raw WHERE stock = ? AND date BETWEEN ? AND ?
                """,
                (*bounds, *bounds),
            )}
            approved = dates.intersection(replace_dates)
            writable = dates.difference(existing).union(approved)
            if not writable:
                return 0
            corrections = [(code, day) for day in sorted(approved.intersection(existing))]
            if corrections:
                conn.executemany("DELETE FROM stock_daily_raw WHERE stock = ? AND date = ?", corrections)
                conn.executemany("DELETE FROM stock_daily_normalized WHERE stock = ? AND date = ?", corrections)
            _append_dataframe(conn, "stock_daily_raw", raw.loc[raw["date"].isin(writable)])
            _append_dataframe(conn, "stock_daily_normalized", normalized.loc[normalized["date"].isin(writable)])
            conn.execute(
                """
                INSERT INTO securities (stock, exchange, name, first_date, last_date,
                                        raw_rows, source_file, updated_at, imported_at)
                SELECT :stock, :exchange, '', MIN(date), MAX(date),
                       (SELECT COUNT(*) FROM stock_daily_raw WHERE stock = :stock),
                       :source_file, :stamp, :stamp
                FROM stock_daily_normalized
                WHERE stock = :stock
                ON CONFLICT(stock) DO UPDATE SET
                    first_date=excluded.first_date,
                    last_date=excluded.last_date,
                    raw_rows=excluded.raw_rows,
                    updated_at=excluded.updated_at
                """,
                {
                    "stock": code, "exchange": code.partition(".")[2],
                    "source_file": f"db://stock_daily/{code}", "stamp": imported_at,
                },
            )
        return len(writable)

    def stock_update_states(self, end_date: str) -> dict[str, dict[str, str | int | bool]]:
        """Read the current pool and distinguish a valid raw target bar from a cached placeholder."""
        if not self.db_path.is_file():
            return {}
        with closing(sqlite3.connect(self.db_path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                WITH history AS (
                    SELECT stock, COUNT(*) AS rows, MAX(date) AS last_date,
                           MAX(has_trade_price = 1 AND MIN(open, high, low, close, volume) > 0
                               AND MAX(open, high, low, close, volume) < 1e999
                               AND low <= MIN(open, close) AND MAX(open, close) <= high) AS has_trade
                    FROM stock_daily_normalized
                    GROUP BY stock
                )
                SELECT s.stock, h.rows, h.last_date, h.has_trade,
                       b.date IS NOT NULL AS target_present,
                       EXISTS (SELECT 1 FROM stock_daily_raw
                               WHERE stock = s.stock AND date = :day) AS target_raw_present,
                       (b.has_trade_price = 1 AND MIN(b.open, b.high, b.low, b.close, b.volume) > 0
                        AND MAX(b.open, b.high, b.low, b.close, b.volume) < 1e999
                        AND b.low <= MIN(b.open, b.close) AND MAX(b.open, b.close) <= b.high
                        AND MIN(r.trade_open, r.trade_high, r.trade_low, r.trade_close) > 0
                        AND MAX(r.trade_open, r.trade_high, r.trade_low, r.trade_close) < 1e999
                        AND r.trade_low <= MIN(r.trade_open, r.trade_close)
                        AND MAX(r.trade_open, r.trade_close) <= r.trade_high) AS target_trade_valid
                FROM securities AS s
                LEFT JOIN history AS h ON h.stock = s.stock
                LEFT JOIN stock_daily_normalized AS b ON b.stock = s.stock AND b.date = :day
                LEFT JOIN stock_daily_raw AS r ON r.rowid = (
                    SELECT rowid FROM stock_daily_raw
                    WHERE stock = b.stock AND date = b.date AND source_file = b.source_file AND trade_close = b.close
                    ORDER BY row_number DESC LIMIT 1
                )
                ORDER BY s.stock
                """,
                {"day": end_date},
            ).fetchall()
        return {
            row["stock"]: {
                "rows": int(row["rows"] or 0),
                "last_date": row["last_date"] or "",
                "has_trade_price": bool(row["has_trade"]),
                "target_present": bool(row["target_present"]),
                "target_raw_present": bool(row["target_raw_present"]),
                "target_trade_valid": bool(row["target_trade_valid"]),
            }
            for row in rows
        }

    def update_status(self, row: dict[str, Any]) -> None:
        payload = {
            "code": row.get("code", ""),
            "last_date": row.get("last_date", ""),
            "last_update_time": row.get("last_update_time", ""),
            "rows": int(row.get("rows") or 0),
            "source": row.get("source", ""),
            "status": row.get("status", ""),
            "error_msg": row.get("error_msg", ""),
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        with self._daily_writer() as conn:
            conn.execute(
                """
                INSERT INTO data_source_status (code, last_date, last_update_time, rows, source, status, error_msg, updated_at)
                VALUES (:code, :last_date, :last_update_time, :rows, :source, :status, :error_msg, :updated_at)
                ON CONFLICT(code) DO UPDATE SET
                    last_date=excluded.last_date,
                    last_update_time=excluded.last_update_time,
                    rows=excluded.rows,
                    source=excluded.source,
                    status=excluded.status,
                    error_msg=excluded.error_msg,
                    updated_at=excluded.updated_at
                """,
                payload,
            )

    def append_log(self, row: dict[str, Any]) -> None:
        payload = {key: row.get(key, "") for key in ["time", "code", "action", "start_date", "end_date", "rows", "source", "status", "error_msg"]}
        with self._daily_writer() as conn:
            conn.execute(
                """
                INSERT INTO update_log (time, code, action, start_date, end_date, rows, source, status, error_msg)
                VALUES (:time, :code, :action, :start_date, :end_date, :rows, :source, :status, :error_msg)
                """,
                payload,
            )

    def read_stock_basic(self) -> pd.DataFrame:
        if not self.db_path.exists():
            return pd.DataFrame()
        with self.connect() as conn:
            df = pd.read_sql_query("SELECT * FROM stock_basic ORDER BY code", conn)
        if df.empty:
            return df
        payloads = []
        for _, row in df.iterrows():
            payload = json.loads(row.get("payload_json") or "{}")
            payload.update({col: row[col] for col in df.columns if col not in {"payload_json", "updated_at"} and pd.notna(row[col])})
            payloads.append(payload)
        return pd.DataFrame(payloads)

    def save_stock_basic(self, df: pd.DataFrame) -> int:
        if df is None or df.empty:
            return 0
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        rows = []
        for _, item in df.iterrows():
            payload = item.to_dict()
            code = str(payload.get("code") or payload.get("stock") or "")
            if not code:
                continue
            rows.append(
                {
                    "code": code,
                    "name": payload.get("name"),
                    "stock_name": payload.get("stock_name"),
                    "market": payload.get("market"),
                    "latest_price": payload.get("latest_price"),
                    "total_market_cap": payload.get("total_market_cap"),
                    "turnover": payload.get("turnover"),
                    "payload_json": json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str),
                    "updated_at": now,
                }
            )
        with self.connect() as conn:
            conn.execute("DELETE FROM stock_basic")
            if rows:
                pd.DataFrame(rows).to_sql("stock_basic", conn, if_exists="append", index=False)
        return len(rows)


def _daily_tables(df: pd.DataFrame, *, code: str, source: str, imported_at: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out = out.dropna(subset=["date"])
    out["stock"] = code
    out["source"] = source
    out["updated_at"] = imported_at
    out["source_file"] = f"db://stock_daily/{code}"
    out["imported_at"] = imported_at
    out["row_number"] = range(len(out))
    raw = _select_columns(out, [
        "stock", "date", "row_number", "code", "open", "high", "low", "close", "volume",
        "amount", "turnover", "pct_chg", "trade_open", "trade_high", "trade_low", "trade_close",
        "source", "updated_at", "source_file", "imported_at",
    ])
    return raw, _normalize_daily(out, code=code, imported_at=imported_at)


def _select_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = pd.DataFrame()
    for col in columns:
        out[col] = df[col] if col in df.columns else None
    return out


def _normalize_daily(df: pd.DataFrame, *, code: str, imported_at: str) -> pd.DataFrame:
    out = df.copy()
    for col in ["open", "high", "low", "close", "trade_open", "trade_high", "trade_low", "trade_close", "volume", "amount", "turnover", "pct_chg"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    for price_col, trade_col in [("open", "trade_open"), ("high", "trade_high"), ("low", "trade_low"), ("close", "trade_close")]:
        if trade_col in out.columns:
            trade = pd.to_numeric(out[trade_col], errors="coerce")
            base = pd.to_numeric(out.get(price_col), errors="coerce")
            out[price_col] = trade.where(trade > 0, base)
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out = out.dropna(subset=["date"])
    out["_has_trade_price"] = (pd.to_numeric(out.get("trade_close"), errors="coerce") > 0).fillna(False).astype(int) if "trade_close" in out.columns else 0
    out["_order"] = range(len(out))
    out = out.sort_values(["date", "_has_trade_price", "_order"], ascending=[True, False, True])
    duplicate_counts = out.groupby("date")["date"].transform("size")
    out = out.drop_duplicates(subset=["date"], keep="first")
    normalized = pd.DataFrame(
        {
            "stock": code,
            "date": out["date"],
            "open": out.get("open"),
            "high": out.get("high"),
            "low": out.get("low"),
            "close": out.get("close"),
            "factor_open": out.get("open"),
            "factor_high": out.get("high"),
            "factor_low": out.get("low"),
            "factor_close": out.get("close"),
            "volume": out.get("volume"),
            "amount": out.get("amount"),
            "turnover": out.get("turnover"),
            "pct_chg": out.get("pct_chg"),
            "source": out.get("source"),
            "source_file": out.get("source_file"),
            "duplicate_source_rows": duplicate_counts.loc[out.index].astype(int).values,
            "has_trade_price": out["_has_trade_price"].astype(int).values,
            "imported_at": imported_at,
        }
    )
    return normalized


def _append_dataframe(conn: sqlite3.Connection, table: str, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    # pandas.to_sql commits SQLite inserts before the caller can finish its transaction.
    columns = ", ".join(f'"{column}"' for column in df.columns)
    placeholders = ", ".join("?" for _ in df.columns)
    values = df.astype(object).where(df.notna(), None)
    conn.executemany(
        f'INSERT INTO "{table}" ({columns}) VALUES ({placeholders})',
        values.itertuples(index=False, name=None),
    )
    return len(values)
