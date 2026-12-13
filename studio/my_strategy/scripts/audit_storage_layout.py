#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Read-only storage audit for KHQuant SQLite databases.

The command intentionally opens every source database with ``mode=ro`` and
``PRAGMA query_only=ON``.  It never executes DDL/DML, VACUUM, or checkpoint
commands.  The only files it writes are timestamped audit artefacts under the
requested output directory.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any, Iterable
from urllib.parse import quote


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "my_strategy" / "data" / "processed" / "storage_audits"
DATABASES = {
    "warehouse": PROJECT_ROOT / "my_strategy" / "data" / "processed" / "warehouse" / "khquant.db",
    "ai_agent_screen": PROJECT_ROOT / "my_strategy" / "data" / "processed" / "ai_agent_screen" / "ai_agent_screen.db",
    "raw_current": PROJECT_ROOT / "my_strategy" / "data" / "raw" / "khquant_raw.db",
    "raw_recovery_20260715": PROJECT_ROOT
    / "my_strategy"
    / "data"
    / "raw"
    / "khquant_raw.corrupt_20260715_205300.db",
}

ARCHIVE_TABLES = {
    "agent_signal_records",
    "backtest_daily_ledger",
    "factor_snapshots",
    "model_feature_snapshots",
    "rl_experiences",
    "stock_daily_results",
    "stock_trade_records",
}


def quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def sqlite_uri(path: Path) -> str:
    """Return a SQLite read-only URI without relying on the process cwd."""
    normalized = path.resolve().as_posix()
    return f"file:{quote(normalized, safe='/:')}?mode=ro"


def connect_read_only(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(sqlite_uri(path), uri=True)
    connection.execute("PRAGMA query_only = ON")
    connection.execute("PRAGMA busy_timeout = 5000")
    return connection


def scalar(connection: sqlite3.Connection, sql: str, params: tuple[Any, ...] = ()) -> Any:
    row = connection.execute(sql, params).fetchone()
    return row[0] if row else None


def compact_sql(sql: str | None) -> str:
    return re.sub(r"\s+", " ", sql or "").strip()


def file_signature(path: Path) -> dict[str, Any]:
    """Create a cheap fingerprint; it is explicitly not a full-file checksum."""
    size = path.stat().st_size
    digest = hashlib.sha256()
    chunk_size = 1024 * 1024
    with path.open("rb") as handle:
        digest.update(handle.read(chunk_size))
        if size > chunk_size:
            handle.seek(max(0, size - chunk_size))
            digest.update(handle.read(chunk_size))
    return {
        "size_bytes": size,
        "modified_at": datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec="seconds"),
        "sample_sha256_first_last_1mib": digest.hexdigest(),
        "full_file_hash": False,
    }


def table_columns(connection: sqlite3.Connection, table: str) -> list[dict[str, Any]]:
    return [
        {"cid": row[0], "name": row[1], "type": row[2], "not_null": bool(row[3]), "default": row[4], "pk_order": row[5]}
        for row in connection.execute(f"PRAGMA table_info({quote_identifier(table)})")
    ]


def table_indexes(connection: sqlite3.Connection, table: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for row in connection.execute(f"PRAGMA index_list({quote_identifier(table)})"):
        index_name = str(row[1])
        columns = [part[2] for part in connection.execute(f"PRAGMA index_info({quote_identifier(index_name)})")]
        items.append({"name": index_name, "unique": bool(row[2]), "origin": row[3], "columns": columns})
    return items


def dbstat_sizes(connection: sqlite3.Connection) -> dict[str, int]:
    """Return byte allocation by table/index via SQLite's dbstat virtual table."""
    try:
        rows = connection.execute(
            "SELECT name, SUM(pgsize) FROM dbstat GROUP BY name ORDER BY SUM(pgsize) DESC"
        ).fetchall()
    except sqlite3.DatabaseError as error:
        return {"__dbstat_error__": str(error)}
    return {str(name): int(size) for name, size in rows}


def audit_database(label: str, path: Path, *, include_dbstat: bool) -> dict[str, Any]:
    if not path.exists():
        return {"label": label, "path": str(path), "status": "missing"}

    result: dict[str, Any] = {"label": label, "path": str(path), "status": "ok", "file": file_signature(path)}
    connection = connect_read_only(path)
    try:
        page_size = int(scalar(connection, "PRAGMA page_size") or 0)
        page_count = int(scalar(connection, "PRAGMA page_count") or 0)
        free_pages = int(scalar(connection, "PRAGMA freelist_count") or 0)
        tables = connection.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        sizes = dbstat_sizes(connection) if include_dbstat else {}
        result["sqlite"] = {
            "page_size": page_size,
            "page_count": page_count,
            "allocated_bytes": page_size * page_count,
            "freelist_pages": free_pages,
            "reclaimable_bytes_estimate": page_size * free_pages,
            "journal_mode": scalar(connection, "PRAGMA journal_mode"),
            "dbstat_enabled": include_dbstat,
        }
        table_rows: list[dict[str, Any]] = []
        for table, create_sql in tables:
            table_name = str(table)
            columns = table_columns(connection, table_name)
            indexes = table_indexes(connection, table_name)
            row_count = int(scalar(connection, f"SELECT COUNT(*) FROM {quote_identifier(table_name)}") or 0)
            schema_hash = hashlib.sha256(compact_sql(create_sql).encode("utf-8")).hexdigest()
            table_rows.append(
                {
                    "name": table_name,
                    "row_count": row_count,
                    "allocated_bytes": int(sizes.get(table_name, 0)),
                    "index_allocated_bytes": sum(int(sizes.get(str(item["name"]), 0)) for item in indexes),
                    "columns": columns,
                    "indexes": indexes,
                    "schema_sha256": schema_hash,
                    "create_sql": compact_sql(create_sql),
                }
            )
        result["tables"] = table_rows
        if "__dbstat_error__" in sizes:
            result["sqlite"]["dbstat_error"] = sizes["__dbstat_error__"]
    finally:
        connection.close()
    return result


def index_tables(audit: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["name"]): item for item in audit.get("tables", [])}


def best_key(columns: Iterable[dict[str, Any]]) -> list[str]:
    names = {str(column["name"]) for column in columns}
    for candidate in [("run_id", "stock", "date"), ("run_id", "stock"), ("stock", "date"), ("stock",)]:
        if all(column in names for column in candidate):
            return list(candidate)
    return []


def sample_keys(path: Path, table: str, key_columns: list[str], limit: int = 4000) -> set[tuple[Any, ...]]:
    if not key_columns:
        return set()
    fields = ", ".join(quote_identifier(column) for column in key_columns)
    connection = connect_read_only(path)
    try:
        rows = connection.execute(f"SELECT {fields} FROM {quote_identifier(table)} LIMIT ?", (limit,)).fetchall()
    finally:
        connection.close()
    return {tuple(row) for row in rows if all(value is not None for value in row)}


def cross_database_relationships(audits: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    relationships: list[dict[str, Any]] = []
    labels = sorted(label for label, audit in audits.items() if audit.get("status") == "ok")
    for offset, left_label in enumerate(labels):
        left_audit = audits[left_label]
        left_tables = index_tables(left_audit)
        for right_label in labels[offset + 1 :]:
            right_audit = audits[right_label]
            right_tables = index_tables(right_audit)
            for table_name in sorted(set(left_tables) & set(right_tables)):
                left = left_tables[table_name]
                right = right_tables[table_name]
                if not left["row_count"] or not right["row_count"]:
                    continue
                key = best_key(left["columns"])
                compatible_key = key and all(column in {item["name"] for item in right["columns"]} for column in key)
                sample_overlap: dict[str, Any] = {"checked": False}
                if compatible_key:
                    left_keys = sample_keys(Path(left_audit["path"]), table_name, key)
                    right_keys = sample_keys(Path(right_audit["path"]), table_name, key)
                    sample_overlap = {
                        "checked": True,
                        "key_columns": key,
                        "sample_limit_per_database": 4000,
                        "left_sample_key_count": len(left_keys),
                        "right_sample_key_count": len(right_keys),
                        "shared_sample_key_count": len(left_keys & right_keys),
                    }
                same_schema = left["schema_sha256"] == right["schema_sha256"]
                near_row_count = abs(int(left["row_count"]) - int(right["row_count"])) <= max(10, int(max(left["row_count"], right["row_count"]) * 0.01))
                relationships.append(
                    {
                        "left_database": left_label,
                        "right_database": right_label,
                        "table": table_name,
                        "left_rows": left["row_count"],
                        "right_rows": right["row_count"],
                        "same_schema": same_schema,
                        "near_row_count": near_row_count,
                        "sample_overlap": sample_overlap,
                        "assessment": (
                            "likely_recovery_copy_or_shared_output" if same_schema and near_row_count else "same_logical_domain_requires_retention_decision"
                        ),
                    }
                )
    return relationships


def migration_action(database: str, table: dict[str, Any]) -> tuple[str, str]:
    name = str(table["name"])
    if database == "raw_recovery_20260715":
        return "preserve_then_cold_archive", "Recovery copy: validate full keys and restore procedure before any retention action."
    if database == "raw_current":
        if name in {"stock_daily_raw", "stock_daily_normalized", "securities", "stock_basic"}:
            return "retain_online_canonical", "Canonical raw-data lineage; do not deduplicate raw and normalized layers."
        return "remove_empty_legacy_schema_after_cutover", "Table is outside raw-data responsibility and currently carries no active output rows."
    if database == "ai_agent_screen":
        if name == "rl_experiences":
            return "archive_by_source_run", "Move completed training experiences to partitioned cold storage; retain current source run only."
        if name in ARCHIVE_TABLES:
            return "cache_recent_and_archive_history", "Keep current/retention-window serving records only; warehouse holds authoritative run index."
        return "retain_serving_metadata", "Keep as compact screen-cache metadata or replace with warehouse-backed view."
    if name == "artifact_blobs":
        return "externalize_large_blobs", "Move payloads to content-addressed files; retain immutable metadata and SHA-256 in warehouse."
    if name in ARCHIVE_TABLES:
        return "archive_by_run_and_date", "Keep recent/referenceable detail online; export immutable historical partitions."
    return "retain_warehouse_metadata", "Keep authoritative run, model, data-lineage, and compact reporting metadata online."


def migration_manifest(audits: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for database, audit in audits.items():
        if audit.get("status") != "ok":
            continue
        for table in audit.get("tables", []):
            action, rationale = migration_action(database, table)
            items.append(
                {
                    "database": database,
                    "source_path": audit["path"],
                    "table": table["name"],
                    "row_count": table["row_count"],
                    "allocated_bytes": table["allocated_bytes"] + table["index_allocated_bytes"],
                    "proposed_action": action,
                    "rationale": rationale,
                    "validation_before_change": ["row_count", "logical-key-count", "partition-hash", "run-lineage", "restore-test"],
                }
            )
    return sorted(items, key=lambda item: (item["database"], -int(item["allocated_bytes"]), str(item["table"])))


def write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def write_table_csv(path: Path, audits: dict[str, dict[str, Any]]) -> None:
    rows = []
    for database, audit in audits.items():
        for table in audit.get("tables", []):
            rows.append(
                {
                    "database": database,
                    "table": table["name"],
                    "row_count": table["row_count"],
                    "table_allocated_bytes": table["allocated_bytes"],
                    "index_allocated_bytes": table["index_allocated_bytes"],
                    "total_allocated_bytes": table["allocated_bytes"] + table["index_allocated_bytes"],
                    "schema_sha256": table["schema_sha256"],
                }
            )
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["database", "table"])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda item: -int(item["total_allocated_bytes"])))
    temporary.replace(path)


def format_bytes(value: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    number = float(value)
    for unit in units:
        if number < 1024 or unit == units[-1]:
            return f"{number:.2f} {unit}"
        number /= 1024
    return f"{number:.2f} TiB"


def write_summary(path: Path, audits: dict[str, dict[str, Any]], relationships: list[dict[str, Any]], manifest: list[dict[str, Any]]) -> None:
    lines = ["# KHQuant 数据库存储审计（只读）", "", "## 执行保证", "", "- 源库以 SQLite `mode=ro` 和 `PRAGMA query_only=ON` 打开。", "- 未执行 DDL、DML、VACUUM、checkpoint、移动或删除操作。", "- 文件哈希为首尾各 1 MiB 采样指纹，不是全文件校验和。", "", "## 数据库概览", ""]
    for label, audit in audits.items():
        if audit.get("status") != "ok":
            lines.append(f"- `{label}`：缺失，路径 `{audit.get('path')}`")
            continue
        sqlite = audit["sqlite"]
        lines.append(
            f"- `{label}`：{format_bytes(int(audit['file']['size_bytes']))}；{len(audit['tables'])} 表；"
            f"空闲页可回收估计 {format_bytes(int(sqlite['reclaimable_bytes_estimate']))}。"
        )
    lines.extend(["", "## 最大表（含索引）", ""])
    ranked = sorted(
        ((label, table) for label, audit in audits.items() for table in audit.get("tables", [])),
        key=lambda item: item[1]["allocated_bytes"] + item[1]["index_allocated_bytes"],
        reverse=True,
    )[:20]
    for label, table in ranked:
        lines.append(
            f"- `{label}.{table['name']}`：{table['row_count']:,} 行，"
            f"{format_bytes(int(table['allocated_bytes']) + int(table['index_allocated_bytes']))}。"
        )
    lines.extend(["", "## 跨库关系", ""])
    for relation in relationships:
        overlap = relation["sample_overlap"]
        sample_text = "未执行样本键检查"
        if overlap.get("checked"):
            sample_text = f"样本共享键 {overlap['shared_sample_key_count']}/{overlap['left_sample_key_count']}"
        lines.append(
            f"- `{relation['left_database']}.{relation['table']}` ↔ `{relation['right_database']}.{relation['table']}`："
            f"{relation['left_rows']:,}/{relation['right_rows']:,} 行；"
            f"同 schema={relation['same_schema']}；{sample_text}；{relation['assessment']}。"
        )
    actions: dict[str, int] = {}
    for item in manifest:
        actions[item["proposed_action"]] = actions.get(item["proposed_action"], 0) + 1
    lines.extend(["", "## 迁移清单摘要", ""])
    lines.extend(f"- `{action}`：{count} 表" for action, count in sorted(actions.items()))
    lines.extend(["", "详细字段、表空间、跨库样本和迁移动作见同目录 JSON/CSV 文件。", ""])
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a read-only KHQuant SQLite storage audit.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--skip-dbstat", action="store_true", help="Skip exact SQLite page attribution by table/index.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    run_dir = output_root / datetime.now().astimezone().strftime("%Y%m%d-%H%M%S_storage_audit")
    run_dir.mkdir(parents=True, exist_ok=False)
    audits = {label: audit_database(label, path, include_dbstat=not args.skip_dbstat) for label, path in DATABASES.items()}
    relationships = cross_database_relationships(audits)
    manifest = migration_manifest(audits)
    report = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "read_only": True,
        "source_databases_modified": False,
        "dbstat_included": not args.skip_dbstat,
        "databases": audits,
        "cross_database_relationships": relationships,
        "migration_manifest": manifest,
    }
    write_json(run_dir / "storage_audit.json", report)
    write_json(run_dir / "duplicate_relationships.json", relationships)
    write_json(run_dir / "migration_manifest.json", manifest)
    write_table_csv(run_dir / "table_space.csv", audits)
    write_summary(run_dir / "README.md", audits, relationships, manifest)
    print(json.dumps({"status": "ok", "read_only": True, "output_dir": str(run_dir)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
