#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Read-only daily storage health check for KHQuant SQLite databases.

It writes snapshots and alert reports under ``data/processed/storage_monitor``.
It never runs DELETE, VACUUM, compression, archival, or backup operations.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any
from urllib.parse import quote

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY = PROJECT_ROOT / "my_strategy" / "configs" / "storage_monitor_policy.yaml"


def resolve(value: str | Path) -> Path:
    value_path = Path(value)
    return value_path if value_path.is_absolute() else PROJECT_ROOT / value_path


def read_policy(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        policy = yaml.safe_load(handle) or {}
    if not isinstance(policy, dict) or policy.get("auto_delete") is not False:
        raise ValueError("storage monitor policy must set auto_delete: false")
    return policy


def connect_read_only(path: Path) -> sqlite3.Connection:
    uri = f"file:{quote(path.resolve().as_posix(), safe='/:')}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in conn.execute(f'PRAGMA table_info("{table}")')}


def key_is_enforced_unique(conn: sqlite3.Connection, table: str, keys: list[str]) -> bool:
    """Return true when SQLite already guarantees the full logical key."""
    primary = [str(row[1]) for row in sorted(conn.execute(f'PRAGMA table_info("{table}")'), key=lambda row: int(row[5])) if int(row[5]) > 0]
    candidates: list[list[str]] = [primary] if primary else []
    for index in conn.execute(f'PRAGMA index_list("{table}")'):
        if int(index[2]) == 1:
            candidates.append([str(row[2]) for row in conn.execute(f'PRAGMA index_info("{index[1]}")')])
    return any(set(keys).issubset(candidate) for candidate in candidates)


def logical_key_checks(name: str, table: str, columns: set[str]) -> list[tuple[str, list[str]]]:
    if name == "warehouse":
        mapping = {
            "backtest_reports": ["run_id", "stock"],
            "backtest_daily_ledger": ["run_id", "stock", "date"],
            "agent_signal_records": ["run_id", "stock", "date"],
            "backtest_trades": ["run_id", "stock", "date", "row_number"],
            "run_output_references": ["run_id", "scope_key", "output_type"],
        }
    elif name == "screen_cache":
        mapping = {
            "screen_runs": ["run_id"],
            "backtest_reports": ["run_id", "stock"],
            "stock_daily_results": ["run_id", "stock", "date"],
            "agent_signal_records": ["run_id", "stock", "date"],
            "stock_trade_records": ["run_id", "stock", "date", "row_number"],
        }
    else:
        mapping = {
            "stock_daily_normalized": ["stock", "date"],
            "stock_daily_raw": ["stock", "date", "source_file", "row_number"],
        }
    return [(candidate, keys) for candidate, keys in mapping.items() if candidate == table and all(key in columns for key in keys)]


def table_bytes(conn: sqlite3.Connection, tables: list[str], enabled: bool) -> dict[str, int | None]:
    values: dict[str, int | None] = {table: None for table in tables}
    if not enabled:
        return values
    try:
        for row in conn.execute("SELECT name, SUM(pgsize) AS bytes FROM dbstat GROUP BY name"):
            if str(row["name"]) in values:
                values[str(row["name"])] = int(row["bytes"] or 0)
    except sqlite3.DatabaseError:
        # dbstat may be unavailable in a stripped SQLite build; the file-level
        # measurement remains valid and this is reported in the snapshot.
        pass
    return values


def recent_run_ids(conn: sqlite3.Connection, name: str, limit: int) -> list[str]:
    """Use the compact run catalog so daily checks never scan all detail rows."""
    catalog = "runs" if name == "warehouse" else "screen_runs" if name == "screen_cache" else None
    if catalog is None or catalog not in {str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}:
        return []
    columns = table_columns(conn, catalog)
    ordering = "imported_at DESC" if "imported_at" in columns else "run_id DESC"
    return [str(row[0]) for row in conn.execute(f'SELECT run_id FROM "{catalog}" WHERE run_id IS NOT NULL AND run_id != "" ORDER BY {ordering} LIMIT ?', (limit,))]


def inspect_database(name: str, path: Path, *, collect_dbstat: bool, retained_runs: int, include_row_counts: bool = True) -> dict[str, Any]:
    record: dict[str, Any] = {"name": name, "path": str(path), "exists": path.exists(), "tables": [], "duplicate_keys": [], "retention": {}}
    if not path.exists():
        return record
    record["file_bytes"] = path.stat().st_size
    conn = connect_read_only(path)
    try:
        page_size = int(conn.execute("PRAGMA page_size").fetchone()[0])
        page_count = int(conn.execute("PRAGMA page_count").fetchone()[0])
        freelist = int(conn.execute("PRAGMA freelist_count").fetchone()[0])
        record.update(page_size=page_size, page_count=page_count, freelist_pages=freelist, allocated_bytes=page_size * page_count)
        tables = [str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        bytes_by_table = table_bytes(conn, tables, collect_dbstat)
        active_run_ids = recent_run_ids(conn, name, retained_runs)
        for table in tables:
            columns = table_columns(conn, table)
            row_count = int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]) if include_row_counts else None
            record["tables"].append({"table": table, "rows": row_count, "allocated_bytes": bytes_by_table[table]})
            for _, keys in logical_key_checks(name, table, columns):
                if key_is_enforced_unique(conn, table, keys):
                    record["duplicate_keys"].append({"table": table, "keys": keys, "duplicate_rows": 0, "scope": "unique_constraint"})
                    continue
                quoted = ", ".join(f'"{key}"' for key in keys)
                clauses: list[str] = []
                params: list[str] = []
                if "run_id" in keys and active_run_ids:
                    clauses.append("run_id IN (" + ",".join("?" for _ in active_run_ids) + ")")
                    params.extend(active_run_ids)
                where = " WHERE " + " AND ".join(clauses) if clauses else ""
                duplicate_rows = int(conn.execute(
                    f'SELECT COALESCE(SUM(n - 1), 0) FROM (SELECT COUNT(*) AS n FROM "{table}"{where} GROUP BY {quoted} HAVING COUNT(*) > 1)', params
                ).fetchone()[0])
                record["duplicate_keys"].append({"table": table, "keys": keys, "duplicate_rows": duplicate_rows, "scope": "recent_runs" if clauses else "all_rows"})
        record["retention"] = {
            "distinct_run_ids": len(active_run_ids),
            "retained_detail_runs": retained_runs,
            "older_run_candidates": [],
            "older_run_candidate_count": 0,
            "note": "Historical retention is reported from the run catalog below.",
        }
        catalog = "runs" if name == "warehouse" else "screen_runs" if name == "screen_cache" else None
        if catalog and catalog in tables:
            catalog_count = int(conn.execute(f'SELECT COUNT(*) FROM "{catalog}"').fetchone()[0])
            record["retention"].update({
                "distinct_run_ids": catalog_count,
                "older_run_candidate_count": max(0, catalog_count - retained_runs),
                "older_run_candidates": [],
                "note": "Candidates are counted from the compact run catalog; no detail rows are deleted.",
            })
    finally:
        conn.close()
    return record


def previous_snapshot(snapshot_root: Path) -> dict[str, Any] | None:
    files = sorted(snapshot_root.glob("*.json"))
    if not files:
        return None
    try:
        return json.loads(files[-1].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def create_alerts(current: dict[str, Any], previous: dict[str, Any] | None, policy: dict[str, Any]) -> list[dict[str, Any]]:
    if previous is None:
        return []
    thresholds = policy.get("thresholds", {})
    db_growth_limit = int(thresholds.get("database_growth_bytes_per_day", 0))
    table_growth_limit = int(thresholds.get("table_growth_bytes_per_day", 0))
    duplicate_limit = int(thresholds.get("duplicate_key_rows", 0))
    older_runs_limit = int(thresholds.get("retained_detail_runs", 0))
    previous_dbs = {item["name"]: item for item in previous.get("databases", [])}
    alerts: list[dict[str, Any]] = []
    for database in current["databases"]:
        prior = previous_dbs.get(database["name"], {})
        growth = int(database.get("file_bytes", 0)) - int(prior.get("file_bytes", 0))
        if db_growth_limit and growth > db_growth_limit:
            alerts.append({"type": "database_growth", "database": database["name"], "growth_bytes": growth, "limit": db_growth_limit})
        prior_tables = {item["table"]: item for item in prior.get("tables", [])}
        for table in database.get("tables", []):
            before, after = prior_tables.get(table["table"], {}).get("allocated_bytes"), table.get("allocated_bytes")
            if table_growth_limit and isinstance(before, int) and isinstance(after, int) and after - before > table_growth_limit:
                alerts.append({"type": "table_growth", "database": database["name"], "table": table["table"], "growth_bytes": after - before, "limit": table_growth_limit})
        for duplicate in database.get("duplicate_keys", []):
            if duplicate["duplicate_rows"] > duplicate_limit:
                alerts.append({"type": "duplicate_keys", "database": database["name"], **duplicate, "limit": duplicate_limit})
        older = int(database.get("retention", {}).get("older_run_candidate_count", 0))
        if older_runs_limit and older > 0:
            alerts.append({"type": "retention_review", "database": database["name"], "older_run_candidate_count": older, "retained_detail_runs": older_runs_limit, "action": "alert_only_no_delete"})
    return alerts


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--quick", action="store_true", help="Skip dbstat per-table byte measurement")
    args = parser.parse_args(argv)
    policy_path = resolve(args.policy)
    policy = read_policy(policy_path)
    output_root = resolve(str(policy["output_root"]))
    snapshot_root = output_root / "snapshots"
    previous = previous_snapshot(snapshot_root)
    thresholds = policy.get("thresholds", {})
    now = datetime.now().astimezone()
    snapshot = {
        "created_at": now.isoformat(timespec="seconds"),
        "policy": str(policy_path),
        "auto_delete": False,
        "mode": "quick" if args.quick else "full",
        "databases": [
            inspect_database(name, resolve(str(spec["path"])), collect_dbstat=bool(policy.get("collect_dbstat", True)) and not args.quick, retained_runs=int(thresholds.get("retained_detail_runs", 5),), include_row_counts=not args.quick)
            for name, spec in policy.get("databases", {}).items()
        ],
    }
    snapshot["alerts"] = create_alerts(snapshot, previous, policy)
    stamp = now.strftime("%Y%m%d-%H%M%S")
    snapshot_path = snapshot_root / f"{stamp}_storage_snapshot.json"
    alert_path = output_root / "alerts" / f"{stamp}_storage_alerts.json"
    atomic_json(snapshot_path, snapshot)
    atomic_json(alert_path, {"created_at": snapshot["created_at"], "snapshot": str(snapshot_path), "alerts": snapshot["alerts"], "auto_delete": False})
    print(json.dumps({"status": "alert" if snapshot["alerts"] else "ok", "snapshot": str(snapshot_path), "alerts": str(alert_path), "alert_count": len(snapshot["alerts"]), "auto_delete": False}, ensure_ascii=False, indent=2))
    return 2 if snapshot["alerts"] else 0


if __name__ == "__main__":
    sys.exit(main())
