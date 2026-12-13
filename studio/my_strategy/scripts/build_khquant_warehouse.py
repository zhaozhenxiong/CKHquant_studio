#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build or refresh the KHQuant unified SQLite warehouse."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.storage.warehouse_importer import (  # noqa: E402
    DEFAULT_PROCESSED_WAREHOUSE_DB,
    DEFAULT_RAW_WAREHOUSE_DB,
    DEFAULT_WAREHOUSE_DB,
    import_warehouse,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the KHQuant unified SQLite warehouse.")
    parser.add_argument(
        "--target",
        choices=["all", "raw", "processed"],
        default="all",
        help="Import raw files, processed outputs, or both. Defaults to the legacy unified warehouse.",
    )
    parser.add_argument("--db", default="", help="Warehouse SQLite path. Defaults depend on --target.")
    parser.add_argument("--dry-run", action="store_true", help="Scan and report planned imports without writing SQLite.")
    parser.add_argument("--force-rebuild", action="store_true", help="Delete the target SQLite database before importing.")
    parser.add_argument("--raw", action="store_true", help="Import raw stock_daily parquet files.")
    parser.add_argument("--screen-runs", action="store_true", help="Import AI-Agent screen/backtest outputs.")
    parser.add_argument("--models", action="store_true", help="Import ML/DL/RL model reports.")
    parser.add_argument("--artifacts", action="store_true", help="Import artifact file catalog.")
    parser.add_argument(
        "--screen-root",
        action="append",
        default=[],
        help="Specific AI-Agent screen root to import. Can be provided multiple times.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.target == "raw":
        default_db = DEFAULT_RAW_WAREHOUSE_DB
    elif args.target == "processed":
        default_db = DEFAULT_PROCESSED_WAREHOUSE_DB
    else:
        default_db = DEFAULT_WAREHOUSE_DB

    selected = any([args.raw, args.screen_runs, args.models, args.artifacts])
    if selected:
        import_raw = args.raw
        import_screen_runs = args.screen_runs
        import_models = args.models
        import_artifacts = args.artifacts
    elif args.target == "raw":
        import_raw = True
        import_screen_runs = False
        import_models = False
        import_artifacts = False
    elif args.target == "processed":
        import_raw = False
        import_screen_runs = True
        import_models = True
        import_artifacts = True
    else:
        import_raw = True
        import_screen_runs = True
        import_models = True
        import_artifacts = True

    db = Path(args.db or default_db)
    if not db.is_absolute():
        db = PROJECT_ROOT / db
    if args.force_rebuild and not args.dry_run:
        for path in [db, db.with_name(db.name + "-wal"), db.with_name(db.name + "-shm")]:
            if path.exists():
                path.unlink()

    stats = import_warehouse(
        db_path=db,
        import_raw=import_raw,
        import_screen_runs=import_screen_runs,
        import_models=import_models,
        import_artifacts=import_artifacts,
        dry_run=args.dry_run,
        screen_roots=args.screen_root or None,
    )
    print(json.dumps(stats.to_dict(), ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
