#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Validate a KHQuant raw recovery database without changing either source DB.

The recovery database is considered an in-place cold backup only when full
SQLite integrity checks, full-file SHA-256 hashes, and ordered primary-key
comparisons prove it is a value-identical subset of the canonical raw DB.
The command writes only a manifest; it never moves, compresses, or deletes a
database file.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Iterable
from urllib.parse import quote

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CURRENT = PROJECT_ROOT / "my_strategy" / "data" / "raw" / "khquant_raw.db"
DEFAULT_RECOVERY = PROJECT_ROOT / "my_strategy" / "data" / "raw" / "khquant_raw.corrupt_20260715_205300.db"
DEFAULT_MANIFEST_ROOT = PROJECT_ROOT / "my_strategy" / "data" / "raw" / "recovery_manifests"
TABLES = ("stock_daily_normalized", "stock_daily_raw", "securities")
VOLATILE_COLUMNS = frozenset({"updated_at", "imported_at"})


def sqlite_uri(path: Path) -> str:
    return f"file:{quote(path.resolve().as_posix(), safe='/:')}?mode=ro"


def connect_read_only(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(sqlite_uri(path), uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    connection.execute("PRAGMA busy_timeout=5000")
    return connection


def sha256_file(path: Path, *, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def table_columns(connection: sqlite3.Connection, table: str) -> tuple[list[str], list[str]]:
    rows = list(connection.execute(f'PRAGMA table_info("{table}")'))
    columns = [str(row[1]) for row in rows]
    key_columns = [str(row[1]) for row in sorted(rows, key=lambda row: int(row[5])) if int(row[5]) > 0]
    if not key_columns:
        raise ValueError(f"Table has no primary key: {table}")
    return columns, key_columns


def row_key(row: sqlite3.Row, columns: Iterable[str]) -> tuple[Any, ...]:
    return tuple(row[column] for column in columns)


def content_signature(row: sqlite3.Row, columns: Iterable[str]) -> str:
    payload = {column: row[column] for column in columns if column not in VOLATILE_COLUMNS}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")).hexdigest()


def compare_table(current: sqlite3.Connection, recovery: sqlite3.Connection, table: str, sample_limit: int = 20) -> dict[str, Any]:
    current_columns, key_columns = table_columns(current, table)
    recovery_columns, recovery_keys = table_columns(recovery, table)
    if current_columns != recovery_columns or key_columns != recovery_keys:
        return {
            "table": table,
            "schema_match": False,
            "current_columns": current_columns,
            "recovery_columns": recovery_columns,
            "key_columns": key_columns,
        }
    fields = ", ".join(f'"{column}"' for column in current_columns)
    order = ", ".join(f'"{column}"' for column in key_columns)
    current_cursor = current.execute(f'SELECT {fields} FROM "{table}" ORDER BY {order}')
    recovery_cursor = recovery.execute(f'SELECT {fields} FROM "{table}" ORDER BY {order}')
    left = current_cursor.fetchone()
    right = recovery_cursor.fetchone()
    current_rows = recovery_rows = shared = mismatch = current_only = recovery_only = 0
    current_only_samples: list[list[Any]] = []
    recovery_only_samples: list[list[Any]] = []
    mismatch_samples: list[dict[str, Any]] = []
    while left is not None or right is not None:
        if left is None:
            recovery_rows += 1
            recovery_only += 1
            if len(recovery_only_samples) < sample_limit:
                recovery_only_samples.append(list(row_key(right, key_columns)))
            right = recovery_cursor.fetchone()
            continue
        if right is None:
            current_rows += 1
            current_only += 1
            if len(current_only_samples) < sample_limit:
                current_only_samples.append(list(row_key(left, key_columns)))
            left = current_cursor.fetchone()
            continue
        left_key = row_key(left, key_columns)
        right_key = row_key(right, key_columns)
        if left_key < right_key:
            current_rows += 1
            current_only += 1
            if len(current_only_samples) < sample_limit:
                current_only_samples.append(list(left_key))
            left = current_cursor.fetchone()
        elif left_key > right_key:
            recovery_rows += 1
            recovery_only += 1
            if len(recovery_only_samples) < sample_limit:
                recovery_only_samples.append(list(right_key))
            right = recovery_cursor.fetchone()
        else:
            current_rows += 1
            recovery_rows += 1
            shared += 1
            if content_signature(left, current_columns) != content_signature(right, current_columns):
                mismatch += 1
                if len(mismatch_samples) < sample_limit:
                    mismatch_samples.append({"key": list(left_key)})
            left = current_cursor.fetchone()
            right = recovery_cursor.fetchone()
    date_range: dict[str, Any] = {}
    if "date" in current_columns:
        date_range = {
            "current": list(current.execute(f'SELECT MIN(date), MAX(date) FROM "{table}"').fetchone()),
            "recovery": list(recovery.execute(f'SELECT MIN(date), MAX(date) FROM "{table}"').fetchone()),
        }
    return {
        "table": table,
        "schema_match": True,
        "key_columns": key_columns,
        "current_rows": current_rows,
        "recovery_rows": recovery_rows,
        "shared_keys": shared,
        "current_only_keys": current_only,
        "recovery_only_keys": recovery_only,
        "content_mismatches": mismatch,
        "current_only_samples": current_only_samples,
        "recovery_only_samples": recovery_only_samples,
        "mismatch_samples": mismatch_samples,
        "date_ranges": date_range,
        "recovery_is_value_identical_subset": recovery_only == 0 and mismatch == 0,
    }


def recovery_readiness(connection: sqlite3.Connection) -> dict[str, Any]:
    probes: dict[str, Any] = {}
    for table in TABLES:
        columns, _ = table_columns(connection, table)
        count = int(connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
        probe: dict[str, Any] = {"rows": count}
        if "date" in columns and "stock" in columns:
            probe["first"] = dict(connection.execute(f'SELECT stock, date FROM "{table}" ORDER BY date, stock LIMIT 1').fetchone() or {})
            probe["last"] = dict(connection.execute(f'SELECT stock, date FROM "{table}" ORDER BY date DESC, stock DESC LIMIT 1').fetchone() or {})
        probes[table] = probe
    return probes


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def validate(current_path: Path, recovery_path: Path) -> dict[str, Any]:
    current = connect_read_only(current_path)
    recovery = connect_read_only(recovery_path)
    try:
        current_integrity = current.execute("PRAGMA integrity_check").fetchone()[0]
        recovery_integrity = recovery.execute("PRAGMA integrity_check").fetchone()[0]
        tables = {table: compare_table(current, recovery, table) for table in TABLES}
        readiness = recovery_readiness(recovery)
    finally:
        current.close()
        recovery.close()
    subset_ok = all(item.get("recovery_is_value_identical_subset", False) for item in tables.values())
    valid = current_integrity == "ok" and recovery_integrity == "ok" and subset_ok
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "validation_mode": "read_only_full_integrity_full_primary_key_comparison",
        "current": {"path": str(current_path), "size_bytes": current_path.stat().st_size, "sha256": sha256_file(current_path), "integrity_check": current_integrity},
        "recovery": {"path": str(recovery_path), "size_bytes": recovery_path.stat().st_size, "sha256": sha256_file(recovery_path), "integrity_check": recovery_integrity, "readiness_probes": readiness},
        "tables": tables,
        "valid_cold_backup_in_place": valid,
        "daily_read_source": str(current_path),
        "recovery_daily_read_allowed": False,
        "deletion_or_compression_allowed": False,
        "next_action": "retain_in_place_with_manifest" if valid else "manual_review_required",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only validation for KHQuant raw recovery database.")
    parser.add_argument("--current", type=Path, default=DEFAULT_CURRENT)
    parser.add_argument("--recovery", type=Path, default=DEFAULT_RECOVERY)
    parser.add_argument("--manifest-root", type=Path, default=DEFAULT_MANIFEST_ROOT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = validate(args.current, args.recovery)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    manifest = args.manifest_root / f"{args.recovery.stem}_{stamp}_cold_backup_manifest.json"
    atomic_json(manifest, payload)
    print(json.dumps({"valid": payload["valid_cold_backup_in_place"], "manifest": str(manifest), "next_action": payload["next_action"]}, ensure_ascii=False))
    return 0 if payload["valid_cold_backup_in_place"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
