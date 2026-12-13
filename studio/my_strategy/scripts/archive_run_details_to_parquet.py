"""Copy historical run details to Parquet partitions; source rows are retained.

The command is dry-run by default.  Partitions are deterministic by table,
run_id and year, and each copy is registered with its SHA-256 and row count.
Deletion from SQLite is intentionally out of scope for this command.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.storage.storage_contract import load_storage_contract
from my_strategy.storage.warehouse_integrity import ensure_integrity_schema


TABLES = ("backtest_daily_ledger", "agent_signal_records", "backtest_trades")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_runs(conn: sqlite3.Connection, explicit: list[str], keep_recent: int) -> list[str]:
    if explicit:
        return sorted(set(explicit))
    rows = conn.execute("SELECT run_id FROM runs ORDER BY imported_at DESC, run_id DESC").fetchall()
    return [str(row[0]) for row in rows[keep_recent:]]


def archive_run(conn: sqlite3.Connection, root: Path, run_id: str, *, execute: bool) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for table in TABLES:
        frame = pd.read_sql_query(f'SELECT * FROM "{table}" WHERE run_id=?', conn, params=[run_id])
        if frame.empty:
            continue
        years = pd.to_datetime(frame.get("date"), errors="coerce").dt.strftime("%Y").fillna("undated")
        for year, partition in frame.groupby(years, dropna=False):
            destination = root / "run_detail" / f"table={table}" / f"run_id={run_id}" / f"year={year}" / "part-00000.parquet"
            item: dict[str, object] = {
                "table": table, "run_id": run_id, "year": str(year), "file_path": str(destination), "rows": int(len(partition)),
                "min_date": str(partition["date"].min()) if "date" in partition else None,
                "max_date": str(partition["date"].max()) if "date" in partition else None,
            }
            if execute:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".parquet", delete=False) as handle:
                    temporary = Path(handle.name)
                try:
                    partition.to_parquet(temporary, index=False)
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)
                item["sha256"] = sha256_file(destination)
            results.append(item)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", action="append", default=[])
    parser.add_argument("--keep-recent", type=int, default=5)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.keep_recent < 0:
        raise SystemExit("--keep-recent must be non-negative")
    contract = load_storage_contract()
    archive_id = f"run-detail-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    with sqlite3.connect(contract.processed_db) as conn:
        runs = select_runs(conn, args.run_id, args.keep_recent)
        partitions = [item for run_id in runs for item in archive_run(conn, contract.location("cold_archive").path, run_id, execute=args.execute)]
        if args.execute:
            ensure_integrity_schema(conn)
            now = datetime.now().astimezone().isoformat(timespec="seconds")
            for item in partitions:
                conn.execute(
                    "INSERT OR REPLACE INTO run_detail_archives "
                    "(archive_id, table_name, run_id, date_partition, file_path, sha256, row_count, min_date, max_date, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (archive_id, item["table"], item["run_id"], item["year"], item["file_path"], item["sha256"], item["rows"], item["min_date"], item["max_date"], now),
                )
    print(json.dumps({"mode": "execute" if args.execute else "dry_run", "archive_id": archive_id, "runs": runs, "partitions": partitions, "source_rows_deleted": False}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
