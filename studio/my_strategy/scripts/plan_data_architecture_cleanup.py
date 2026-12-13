#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Dry-run planner for KHQuant data architecture cleanup.

This script never deletes, moves, archives, vacuums, or writes project data. It
only inspects the current warehouse, cache, artifact runs, and placeholder
directories, then prints cleanup candidates for operator review.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MY_STRATEGY_ROOT = PROJECT_ROOT / "my_strategy"
DEFAULT_WAREHOUSE_DB = MY_STRATEGY_ROOT / "data" / "processed" / "warehouse" / "khquant.db"
DEFAULT_SCREEN_ROOT = MY_STRATEGY_ROOT / "data" / "processed" / "ai_agent_screen"
DEFAULT_ARTIFACT_RUNS_ROOT = MY_STRATEGY_ROOT / "artifacts" / "runs"

WAREHOUSE_DETAIL_TABLES = [
    "agent_signal_records",
    "backtest_daily_ledger",
]

WAREHOUSE_REVIEW_TABLES = [
    "backtest_trades",
    "backtest_reports",
    "backtest_stock_results",
    "run_artifacts",
]

PROTECTED_ROOTS = [
    MY_STRATEGY_ROOT / "data" / "raw",
    MY_STRATEGY_ROOT / "data" / "metadata",
    MY_STRATEGY_ROOT / "data" / "processed" / "model_registry",
    MY_STRATEGY_ROOT / "data" / "processed" / "ml",
    MY_STRATEGY_ROOT / "data" / "processed" / "deep_learning",
    MY_STRATEGY_ROOT / "data" / "processed" / "rl",
    PROJECT_ROOT / "Qbot-main",
    PROJECT_ROOT / "qlib-main",
]


@dataclass
class FileSurface:
    path: str
    exists: bool
    size_bytes: int
    file_count: int
    recommendation: str


@dataclass
class EmptyDirectory:
    path: str
    recommendation: str


def resolve_project_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else PROJECT_ROOT / value


def path_stats(path: Path) -> tuple[int, int]:
    if not path.exists():
        return 0, 0
    if path.is_file():
        return path.stat().st_size, 1
    total = 0
    count = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
                count += 1
            except OSError:
                continue
    return total, count


def format_bytes(value: int) -> str:
    amount = float(value)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if amount < 1024 or unit == "TB":
            return f"{amount:.2f} {unit}" if unit != "B" else f"{int(amount)} B"
        amount /= 1024
    return f"{amount:.2f} TB"


def table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
    return row is not None


def table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
    return {str(row[1]) for row in rows}


def count_table(conn: sqlite3.Connection, table: str) -> int:
    row = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()
    return int(row[0] if row else 0)


def ordered_warehouse_runs(conn: sqlite3.Connection) -> list[str]:
    if not table_exists(conn, "runs"):
        return []
    columns = table_columns(conn, "runs")
    order = "run_id DESC"
    if "imported_at" in columns:
        order = 'COALESCE(imported_at, "") DESC, run_id DESC'
    rows = conn.execute(f'SELECT run_id FROM "runs" ORDER BY {order}').fetchall()
    return [str(row[0]) for row in rows if row[0]]


def count_rows_outside_runs(conn: sqlite3.Connection, table: str, keep_run_ids: list[str]) -> int:
    if not table_exists(conn, table):
        return 0
    if "run_id" not in table_columns(conn, table):
        return 0
    if not keep_run_ids:
        return count_table(conn, table)
    placeholders = ", ".join("?" for _ in keep_run_ids)
    row = conn.execute(
        f'SELECT COUNT(*) FROM "{table}" WHERE run_id IS NULL OR run_id NOT IN ({placeholders})',
        tuple(keep_run_ids),
    ).fetchone()
    return int(row[0] if row else 0)


def inspect_warehouse(db_path: Path, keep_detail_runs: int, full_integrity_check: bool) -> dict[str, Any]:
    if not db_path.exists():
        return {"path": str(db_path), "exists": False, "recommendation": "warehouse db missing; skip SQL retention"}

    result: dict[str, Any] = {
        "path": str(db_path),
        "exists": True,
        "size_bytes": db_path.stat().st_size,
        "size_human": format_bytes(db_path.stat().st_size),
        "integrity_check": "not_run",
        "integrity_mode": "integrity_check" if full_integrity_check else "quick_check",
        "runs_total": 0,
        "keep_detail_runs": [],
        "detail_retention_candidates": [],
        "review_tables": [],
        "recommendation": "snapshot db before any execute-mode SQL retention; VACUUM only after deletion is confirmed",
    }
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        pragma = "integrity_check" if full_integrity_check else "quick_check"
        result["integrity_check"] = conn.execute(f"PRAGMA {pragma}").fetchone()[0]
        run_ids = ordered_warehouse_runs(conn)
        keep_run_ids = run_ids[: max(0, keep_detail_runs)]
        result["runs_total"] = len(run_ids)
        result["keep_detail_runs"] = keep_run_ids

        for table in WAREHOUSE_DETAIL_TABLES:
            exists = table_exists(conn, table)
            rows_total = count_table(conn, table) if exists else 0
            candidate_rows = count_rows_outside_runs(conn, table, keep_run_ids) if exists else 0
            result["detail_retention_candidates"].append(
                {
                    "table": table,
                    "exists": exists,
                    "rows_total": rows_total,
                    "candidate_rows": candidate_rows,
                    "candidate_rule": f"delete rows outside latest {len(keep_run_ids)} detail run(s)",
                }
            )

        for table in WAREHOUSE_REVIEW_TABLES:
            exists = table_exists(conn, table)
            result["review_tables"].append(
                {
                    "table": table,
                    "exists": exists,
                    "rows_total": count_table(conn, table) if exists else 0,
                    "recommendation": "review before retention; trades and summaries may be durable audit records",
                }
            )
    return result


def inspect_file_surfaces(screen_root: Path, artifact_runs_root: Path, keep_artifact_runs: int) -> dict[str, Any]:
    screen_surfaces = []
    for name, recommendation in [
        ("signals", "treat as latest cache; archive or clear before the next large full-universe run"),
        ("daily", "treat as latest cache; do not keep multiple full-universe daily ledgers here"),
        ("trades", "keep only latest cache copy if warehouse/artifacts already hold durable records"),
        ("top_charts", "keep top/focus figures only; generate on demand for older runs"),
        ("model_compare", "archive comparison snapshots unless an active audit needs them"),
    ]:
        path = screen_root / name
        size, count = path_stats(path)
        screen_surfaces.append(
            FileSurface(
                path=str(path),
                exists=path.exists(),
                size_bytes=size,
                file_count=count,
                recommendation=recommendation,
            )
        )

    artifact_runs = []
    if artifact_runs_root.exists():
        run_dirs = sorted(
            [path for path in artifact_runs_root.iterdir() if path.is_dir()],
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for index, run_dir in enumerate(run_dirs):
            size, count = path_stats(run_dir)
            heavy_children = {}
            for child_name in ["signals", "backtests", "daily", "trades"]:
                child = run_dir / child_name
                child_size, child_count = path_stats(child)
                if child.exists():
                    heavy_children[child_name] = {"size_bytes": child_size, "file_count": child_count}
            recommendation = "keep live"
            if index >= max(0, keep_artifact_runs):
                recommendation = "archive run directory; delete source only after archive integrity verification"
            elif heavy_children:
                recommendation = "keep summary live; consider pruning full-market detail children after warehouse summary import"
            artifact_runs.append(
                {
                    "run_id": run_dir.name,
                    "path": str(run_dir),
                    "size_bytes": size,
                    "file_count": count,
                    "heavy_children": heavy_children,
                    "recommendation": recommendation,
                }
            )

    return {
        "screen_root": str(screen_root),
        "screen_surfaces": [asdict(item) for item in screen_surfaces],
        "artifact_runs_root": str(artifact_runs_root),
        "keep_artifact_runs": keep_artifact_runs,
        "artifact_runs": artifact_runs,
    }


def is_protected(path: Path) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    for root in PROTECTED_ROOTS:
        try:
            if resolved == root.resolve() or resolved.is_relative_to(root.resolve()):
                return True
        except OSError:
            continue
    return False


def find_empty_directories(root: Path, limit: int) -> list[EmptyDirectory]:
    if not root.exists():
        return []
    empty: list[EmptyDirectory] = []
    for path in sorted([p for p in root.rglob("*") if p.is_dir()], key=lambda p: str(p)):
        if len(empty) >= limit:
            break
        if is_protected(path):
            continue
        try:
            has_content = any(path.iterdir())
        except OSError:
            continue
        if not has_content:
            empty.append(
                EmptyDirectory(
                    path=str(path),
                    recommendation="keep only if code references this placeholder; otherwise create lazily when writing output",
                )
            )
    return empty


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    warehouse_db = resolve_project_path(args.warehouse_db)
    screen_root = resolve_project_path(args.screen_root)
    artifact_runs_root = resolve_project_path(args.artifact_runs_root)
    plan = {
        "mode": "dry_run",
        "writes_data": False,
        "project_root": str(PROJECT_ROOT),
        "warehouse": inspect_warehouse(warehouse_db, args.keep_warehouse_detail_runs, args.full_integrity_check),
        "file_surfaces": inspect_file_surfaces(screen_root, artifact_runs_root, args.keep_artifact_runs),
        "empty_directories": [asdict(item) for item in find_empty_directories(MY_STRATEGY_ROOT, args.empty_dir_limit)],
        "next_commands": [
            "python .\\my_strategy\\scripts\\archive_data_retention.py --snapshot-dbs",
            "python .\\my_strategy\\scripts\\archive_data_retention.py --execute --snapshot-dbs",
            "python .\\my_strategy\\maintenance.py --delete-files --delete-models --vacuum",
        ],
    }
    return plan


def print_summary(plan: dict[str, Any], top: int) -> None:
    warehouse = plan["warehouse"]
    print("KHQuant data architecture cleanup dry-run plan")
    print(f"Project: {plan['project_root']}")
    if warehouse.get("exists"):
        print(
            f"Warehouse: {warehouse['size_human']} | "
            f"{warehouse['integrity_mode']}={warehouse['integrity_check']}"
        )
        print(f"Warehouse runs: {warehouse['runs_total']} | keep detail runs: {', '.join(warehouse['keep_detail_runs']) or '-'}")
        for item in warehouse["detail_retention_candidates"]:
            print(
                f"- {item['table']}: total={item['rows_total']:,}, "
                f"candidate={item['candidate_rows']:,}"
            )
    else:
        print(f"Warehouse: missing at {warehouse['path']}")

    surfaces = plan["file_surfaces"]["screen_surfaces"]
    print("AI-Agent cache surfaces:")
    for item in surfaces:
        print(f"- {item['path']}: {format_bytes(item['size_bytes'])}, files={item['file_count']}")

    runs = plan["file_surfaces"]["artifact_runs"][:top]
    print(f"Artifact runs (top {len(runs)} by recency):")
    for item in runs:
        print(f"- {item['run_id']}: {format_bytes(item['size_bytes'])}, files={item['file_count']} | {item['recommendation']}")

    empties = plan["empty_directories"]
    print(f"Empty directory candidates listed: {len(empties)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a dry-run cleanup plan for KHQuant data architecture.")
    parser.add_argument("--warehouse-db", default=str(DEFAULT_WAREHOUSE_DB))
    parser.add_argument("--screen-root", default=str(DEFAULT_SCREEN_ROOT))
    parser.add_argument("--artifact-runs-root", default=str(DEFAULT_ARTIFACT_RUNS_ROOT))
    parser.add_argument("--keep-warehouse-detail-runs", type=int, default=2)
    parser.add_argument("--keep-artifact-runs", type=int, default=3)
    parser.add_argument("--empty-dir-limit", type=int, default=80)
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--full-integrity-check", action="store_true", help="Use slower PRAGMA integrity_check instead of quick_check.")
    parser.add_argument("--json", action="store_true", help="Print the full JSON plan after the summary.")
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    plan = build_plan(args)
    print_summary(plan, args.top)
    if args.json:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
