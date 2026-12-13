#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Copy and verify one run into isolated storage_v2 without reader cutover."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.scripts.prepare_parallel_storage_migration import atomic_json, verify_workspace, workspace_paths  # noqa: E402
from my_strategy.storage.storage_contract import load_storage_contract  # noqa: E402
from my_strategy.storage.storage_v2 import DEFAULT_RUN_TABLES, StorageV2Migrator  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Copy one verified run to isolated storage_v2.")
    parser.add_argument("--migration-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--table", action="append", default=[])
    parser.add_argument("--execute", action="store_true", help="Write storage_v2 only after a dry-run report has been reviewed.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    contract = load_storage_contract()
    workspace = verify_workspace(contract, args.migration_id)
    if not workspace.get("valid"):
        print(json.dumps({"status": "blocked", "workspace": workspace}, ensure_ascii=False, indent=2))
        return 1
    tables = tuple(args.table or DEFAULT_RUN_TABLES)
    migrator = StorageV2Migrator(contract)
    result = migrator.copy_run(args.migration_id, args.run_id, tables) if args.execute else migrator.dry_run(args.run_id, tables)
    result["generated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    result["workspace_verification"] = workspace
    path = workspace_paths(contract, args.migration_id)["validation"] / f"storage_v2_{args.run_id}_{'execute' if args.execute else 'dry_run'}.json"
    atomic_json(path, result)
    result["report_path"] = str(path)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if result.get("verification", {}).get("valid", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
