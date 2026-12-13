#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Prepare or verify an empty, isolated KHQuant parallel-migration workspace.

No source database is opened for writing.  Without ``--execute`` the command
only prints a plan.  With it, only the new migration workspace, empty stage
directories, and JSON/Markdown manifests are created; no data or SQLite file
is copied, moved, vacuumed, or altered.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.storage.storage_contract import StorageContract, load_storage_contract, validate_storage_contract  # noqa: E402


def file_signature(path: Path) -> dict[str, Any]:
    """Cheap read-only signature used to prove that a source was not changed."""
    if not path.exists():
        return {"path": str(path), "exists": False}
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        digest.update(handle.read(1024 * 1024))
        if size > 1024 * 1024:
            handle.seek(max(0, size - 1024 * 1024))
            digest.update(handle.read(1024 * 1024))
    return {
        "path": str(path),
        "exists": True,
        "size_bytes": size,
        "modified_at": datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec="seconds"),
        "sample_sha256_first_last_1mib": digest.hexdigest(),
    }


def workspace_paths(contract: StorageContract, run_id: str) -> dict[str, Path]:
    if not run_id or any(part in run_id for part in ("/", "\\", "..")):
        raise ValueError("run_id must be a simple non-empty identifier")
    workspace = (contract.workspace_root / run_id / "storage_migration").resolve()
    root = contract.project_root.resolve()
    if root not in workspace.parents:
        raise ValueError(f"workspace escapes project root: {workspace}")
    return {
        "workspace": workspace,
        "manifests": workspace / "manifests",
        "validation": workspace / "validation",
        "logs": workspace / "logs",
        "manifest": workspace / "manifests" / "parallel_migration_manifest.json",
        "readme": workspace / "MIGRATION_README.md",
    }


def build_plan(contract: StorageContract, run_id: str) -> dict[str, Any]:
    paths = workspace_paths(contract, run_id)
    source_names = ("raw_market", "processed_warehouse", "screen_cache")
    return {
        "schema_version": 1,
        "migration_id": run_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": "parallel_prepare_only",
        "source_databases_modified": False,
        "data_copied": False,
        "data_deleted": False,
        "storage_contract": str(contract.config_path),
        "contract_validation": validate_storage_contract(contract, require_existing_sources=True),
        "source_signatures": {name: file_signature(contract.location(name).path) for name in source_names},
        "workspace": {name: str(path) for name, path in paths.items()},
        "stage_root": str(contract.stage_root),
        "stage_targets": {name: str(path) for name, path in contract.stage_targets.items()},
        "table_contracts": contract.table_contracts,
        "required_before_cutover": list(contract.cutover_guards),
        "next_step": "Select a table/run partition and run the future copy-only migration command; do not change runtime mode yet.",
    }


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def stage_directory(path: Path) -> Path:
    """Return the directory that may be created for an empty stage target."""
    return path.parent if path.suffix else path


def initialize_workspace(contract: StorageContract, plan: dict[str, Any]) -> dict[str, Any]:
    paths = workspace_paths(contract, str(plan["migration_id"]))
    directories = [
        paths["manifests"],
        paths["validation"],
        paths["logs"],
        contract.stage_root,
        *(stage_directory(path) for path in contract.stage_targets.values()),
    ]
    for path in directories:
        path.mkdir(parents=True, exist_ok=True)
    atomic_json(paths["manifest"], plan)
    readme = "\n".join(
        [
            "# KHQuant 并行存储迁移工作区",
            "",
            "此工作区仅建立迁移结构，不包含数据复制、删除、SQLite schema 变更或运行模式切换。",
            "",
            f"- migration_id: `{plan['migration_id']}`",
            f"- storage contract: `{plan['storage_contract']}`",
            f"- stage root: `{plan['stage_root']}`",
            "- 下一步必须先完成分区校验、lineage 校验和恢复演练。",
            "",
        ]
    )
    temporary = paths["readme"].with_suffix(".md.tmp")
    temporary.write_text(readme, encoding="utf-8")
    temporary.replace(paths["readme"])
    return {"workspace": str(paths["workspace"]), "manifest": str(paths["manifest"]), "stage_targets": plan["stage_targets"]}


def verify_workspace(contract: StorageContract, run_id: str) -> dict[str, Any]:
    paths = workspace_paths(contract, run_id)
    manifest_path = paths["manifest"]
    if not manifest_path.exists():
        return {"valid": False, "error": f"manifest_missing:{manifest_path}"}
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    current = {
        name: file_signature(contract.location(name).path)
        for name in ("raw_market", "processed_warehouse", "screen_cache")
    }
    unchanged = {name: current[name] == payload.get("source_signatures", {}).get(name) for name in current}
    required_paths = [
        paths["workspace"],
        paths["manifests"],
        paths["validation"],
        paths["logs"],
        contract.stage_root,
        *(stage_directory(path) for path in contract.stage_targets.values()),
    ]
    return {
        "valid": all(unchanged.values()) and all(path.exists() for path in required_paths),
        "migration_id": run_id,
        "source_signatures_unchanged": unchanged,
        "workspace_paths_exist": {str(path): path.exists() for path in required_paths},
        "data_copied": bool(payload.get("data_copied")),
        "data_deleted": bool(payload.get("data_deleted")),
        "source_databases_modified": bool(payload.get("source_databases_modified")),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare an empty KHQuant parallel storage migration workspace.")
    parser.add_argument("--contract", default="", help="Optional storage contract YAML path.")
    parser.add_argument("--run-id", default="storage_contract_v2")
    parser.add_argument("--execute", action="store_true", help="Create only empty stage directories and manifests.")
    parser.add_argument("--verify", action="store_true", help="Verify an already prepared workspace and source signatures.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    contract = load_storage_contract(args.contract or None)
    if args.verify:
        result = verify_workspace(contract, args.run_id)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["valid"] else 1
    plan = build_plan(contract, args.run_id)
    result: dict[str, Any] = {"plan": plan, "executed": False}
    if args.execute:
        result["workspace"] = initialize_workspace(contract, plan)
        result["executed"] = True
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if plan["contract_validation"]["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
