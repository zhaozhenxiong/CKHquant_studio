"""Safely prune and compact the AI-Agent screen database on an external disk."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.storage.cleanup_sqlite import (
    DETAIL_TABLES,
    SUMMARY_TABLES,
    _count_where,
    _not_in_where,
    _ordered_screen_runs,
    _protected_rl_source_runs,
    _recent_rl_source_runs,
    _table_columns,
    _table_exists,
)


def _delete_in_batches(
    conn: sqlite3.Connection,
    table: str,
    column: str,
    keep_values: set[str],
    batch_size: int,
) -> dict[str, Any]:
    if not _table_exists(conn, table) or column not in _table_columns(conn, table):
        return {"table": table, "status": "missing", "rows": 0}
    where, params = _not_in_where(column, keep_values)
    planned = _count_where(conn, table, where, params)
    deleted = 0
    while True:
        conn.execute(
            f'''DELETE FROM "{table}"
                WHERE rowid IN (
                    SELECT rowid FROM "{table}" WHERE {where} LIMIT ?
                )''',
            (*params, batch_size),
        )
        batch_deleted = int(conn.execute("SELECT changes()").fetchone()[0])
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        deleted += batch_deleted
        if batch_deleted == 0:
            break
    return {
        "table": table,
        "column": column,
        "rows_planned": planned,
        "rows_deleted": deleted,
        "keep_values": sorted(keep_values),
    }


def _table_counts(conn: sqlite3.Connection, tables: list[str]) -> dict[str, int]:
    return {
        table: int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
        for table in tables
        if _table_exists(conn, table)
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, help="Source ai_agent_screen.db to prune.")
    parser.add_argument("--compact-db", required=True, help="New external-disk database produced by VACUUM INTO.")
    parser.add_argument("--report", required=True, help="JSON report path, written only after verification.")
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--keep-detail-runs", type=int, default=1)
    parser.add_argument("--keep-summary-runs", type=int, default=10)
    parser.add_argument("--keep-rl-experience-runs", type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    db = Path(args.db).resolve()
    compact_db = Path(args.compact_db).resolve()
    report_path = Path(args.report).resolve()
    if not db.is_file():
        parser.error(f"source database does not exist: {db}")
    if compact_db.exists() or report_path.exists():
        parser.error("refusing to overwrite compact database or report")
    compact_db.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    actions: list[dict[str, Any]] = []
    all_tables = DETAIL_TABLES + SUMMARY_TABLES + ["rl_experiences"]
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=10000")
        run_ids = _ordered_screen_runs(conn)
        detail_keep = set(run_ids[: args.keep_detail_runs])
        summary_keep = set(run_ids[: args.keep_summary_runs])
        for table in DETAIL_TABLES:
            actions.append(_delete_in_batches(conn, table, "run_id", detail_keep, args.batch_size))
        for table in SUMMARY_TABLES:
            actions.append(_delete_in_batches(conn, table, "run_id", summary_keep, args.batch_size))
        rl_keep = set(_recent_rl_source_runs(conn, args.keep_rl_experience_runs)) | _protected_rl_source_runs(
            Path(__file__).resolve().parents[1] / "data" / "processed" / "rl" / "best_rl_model.json"
        )
        actions.append(_delete_in_batches(conn, "rl_experiences", "source_run_id", rl_keep, args.batch_size))
        conn.execute("ANALYZE")
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        source_counts = _table_counts(conn, all_tables)
        conn.execute("VACUUM INTO ?", (str(compact_db),))

    with sqlite3.connect(f"{compact_db.as_uri()}?mode=ro", uri=True) as compact_conn:
        quick_check = compact_conn.execute("PRAGMA quick_check").fetchone()[0]
        compact_counts = _table_counts(compact_conn, all_tables)
    if quick_check != "ok" or compact_counts != source_counts:
        raise RuntimeError(
            f"compact database validation failed: quick_check={quick_check!r}, "
            f"counts_match={compact_counts == source_counts}"
        )

    report = {
        "created_at": datetime.now().astimezone().isoformat(),
        "source_db": str(db),
        "source_size_bytes": db.stat().st_size,
        "compact_db": str(compact_db),
        "compact_size_bytes": compact_db.stat().st_size,
        "batch_size": args.batch_size,
        "actions": actions,
        "source_counts": source_counts,
        "compact_counts": compact_counts,
        "quick_check": quick_check,
        "replacement_performed": False,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
