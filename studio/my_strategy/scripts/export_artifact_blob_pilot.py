#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Copy a bounded artifact_blobs partition into a content-addressed stage.

The source warehouse is opened with SQLite ``mode=ro`` and ``query_only``.
This command never updates ``artifact_blobs``, never changes readers, and never
deletes a BLOB.  It is intentionally a copy-only pilot for later cutover.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from typing import Any
from urllib.parse import quote

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.scripts.prepare_parallel_storage_migration import (  # noqa: E402
    file_signature,
    verify_workspace,
    workspace_paths,
)
from my_strategy.storage.storage_contract import StorageContract, load_storage_contract  # noqa: E402


EXTENSIONS = {
    "csv": ".csv",
    "json": ".json",
    "png": ".png",
    "joblib": ".joblib",
}


def sqlite_uri(path: Path) -> str:
    return f"file:{quote(path.resolve().as_posix(), safe='/:')}?mode=ro"


def connect_source(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(sqlite_uri(path), uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    connection.execute("PRAGMA busy_timeout=5000")
    return connection


def safe_slug(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value)


def stage_file_path(stage_root: Path, sha256: str, kind: str) -> Path:
    if len(sha256) != 64 or any(char not in "0123456789abcdef" for char in sha256.lower()):
        raise ValueError(f"Invalid artifact SHA-256: {sha256}")
    suffix = EXTENSIONS.get(kind, ".bin")
    return stage_root / "sha256" / sha256[:2] / f"{sha256}{suffix}"


def list_candidates(
    source_db: Path,
    *,
    namespace: str,
    kind: str,
    max_records: int | None,
    max_bytes: int | None,
) -> list[dict[str, Any]]:
    """Read metadata only and choose a deterministic bounded partition."""
    selected: list[dict[str, Any]] = []
    used = 0
    connection = connect_source(source_db)
    try:
        rows = connection.execute(
            """
            SELECT artifact_id, namespace, kind, name, size_bytes, sha256, metadata_json, created_at, updated_at
            FROM artifact_blobs
            WHERE namespace = ? AND kind = ?
            ORDER BY name, artifact_id
            """,
            (namespace, kind),
        )
        for row in rows:
            size = int(row["size_bytes"])
            if max_records is not None and len(selected) >= max_records:
                break
            if max_bytes is not None and selected and used + size > max_bytes:
                break
            selected.append({key: row[key] for key in row.keys()})
            used += size
    finally:
        connection.close()
    return selected


def atomic_write_verified(path: Path, payload: bytes, expected_sha256: str) -> str:
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"Source payload checksum mismatch for {expected_sha256}: got {actual}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = hashlib.sha256(path.read_bytes()).hexdigest()
        if existing != expected_sha256:
            raise ValueError(f"Target checksum collision: {path}")
        return "already_present"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    copied = hashlib.sha256(temporary.read_bytes()).hexdigest()
    if copied != expected_sha256:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"Target checksum mismatch for {path}")
    temporary.replace(path)
    return "copied"


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def check_capacity(target_root: Path, bytes_required: int, reserve_bytes: int) -> dict[str, int | bool]:
    usage = shutil.disk_usage(target_root)
    return {
        "free_bytes": int(usage.free),
        "required_bytes": int(bytes_required),
        "reserve_bytes": int(reserve_bytes),
        "sufficient": usage.free >= bytes_required + reserve_bytes,
    }


def export_partition(
    contract: StorageContract,
    *,
    migration_id: str,
    namespace: str,
    kind: str,
    max_records: int | None,
    max_bytes: int | None,
    reserve_bytes: int,
    execute: bool,
) -> dict[str, Any]:
    verification = verify_workspace(contract, migration_id)
    if not verification.get("valid"):
        raise RuntimeError(f"Parallel workspace verification failed: {verification}")
    source_db = contract.processed_db
    target_root = contract.stage_path("artifact_stage")
    candidates = list_candidates(
        source_db,
        namespace=namespace,
        kind=kind,
        max_records=max_records,
        max_bytes=max_bytes,
    )
    total_bytes = sum(int(item["size_bytes"]) for item in candidates)
    capacity = check_capacity(target_root, total_bytes, reserve_bytes)
    paths = workspace_paths(contract, migration_id)
    manifest_path = paths["manifests"] / f"artifact_blob_export_{safe_slug(namespace)}_{safe_slug(kind)}.json"
    result: dict[str, Any] = {
        "schema_version": 1,
        "migration_id": migration_id,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": "copy_only_execute" if execute else "dry_run",
        "source_database": file_signature(source_db),
        "source_databases_modified": False,
        "runtime_mode_changed": False,
        "source_partition": {"namespace": namespace, "kind": kind},
        "candidate_count": len(candidates),
        "candidate_bytes": total_bytes,
        "capacity": capacity,
        "target_root": str(target_root),
        "manifest_path": str(manifest_path),
        "records": [],
    }
    if not capacity["sufficient"]:
        result["status"] = "insufficient_capacity"
        return result
    payload_connection = connect_source(source_db) if execute else None
    try:
        for item in candidates:
            target = stage_file_path(target_root, str(item["sha256"]), str(item["kind"]))
            record = {
                "artifact_id": str(item["artifact_id"]),
                "namespace": str(item["namespace"]),
                "kind": str(item["kind"]),
                "name": str(item["name"]),
                "size_bytes": int(item["size_bytes"]),
                "sha256": str(item["sha256"]),
                "metadata_json": str(item["metadata_json"]),
                "created_at": str(item["created_at"]),
                "updated_at": str(item["updated_at"]),
                "target_path": str(target),
                "status": "planned",
            }
            if payload_connection is not None:
                row = payload_connection.execute(
                    "SELECT payload FROM artifact_blobs WHERE artifact_id = ?", (str(item["artifact_id"]),)
                ).fetchone()
                if row is None:
                    raise KeyError(f"Source artifact disappeared: {item['artifact_id']}")
                record["status"] = atomic_write_verified(target, bytes(row["payload"]), str(item["sha256"]))
            result["records"].append(record)
    finally:
        if payload_connection is not None:
            payload_connection.close()
    result["status"] = "success"
    if execute:
        result["source_database_after"] = file_signature(source_db)
        result["source_signature_unchanged"] = result["source_database_after"] == result["source_database"]
        if not result["source_signature_unchanged"]:
            raise RuntimeError("Source warehouse signature changed during copy-only migration")
        atomic_json(manifest_path, result)
    return result


def verify_export(manifest_path: Path) -> dict[str, Any]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = payload.get("records") or []
    failures: list[str] = []
    for item in records:
        path = Path(str(item["target_path"]))
        if not path.exists():
            failures.append(f"missing:{path}")
            continue
        if path.stat().st_size != int(item["size_bytes"]):
            failures.append(f"size:{path}")
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != str(item["sha256"]):
            failures.append(f"sha256:{path}")
    return {
        "valid": not failures,
        "manifest_path": str(manifest_path),
        "record_count": len(records),
        "verified_bytes": sum(int(item["size_bytes"]) for item in records),
        "failures": failures[:20],
        "source_databases_modified": False,
        "runtime_mode_changed": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Copy an artifact_blobs partition to the isolated content-addressed stage.")
    parser.add_argument("--migration-id", default="")
    parser.add_argument("--namespace", default="")
    parser.add_argument("--kind", default="")
    parser.add_argument("--max-records", type=int, default=0, help="0 means no record limit.")
    parser.add_argument("--max-bytes", type=int, default=0, help="0 means no byte limit.")
    parser.add_argument("--reserve-gib", type=float, default=2.0)
    parser.add_argument("--execute", action="store_true", help="Copy files only; source DB remains read-only.")
    parser.add_argument("--verify-manifest", default="", help="Verify an existing export manifest instead of planning/copying.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.verify_manifest:
        result = verify_export(Path(args.verify_manifest))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["valid"] else 1
    if not args.migration_id or not args.namespace or not args.kind:
        raise SystemExit("--migration-id, --namespace and --kind are required unless --verify-manifest is used")
    if args.max_records < 0 or args.max_bytes < 0 or args.reserve_gib < 0:
        raise SystemExit("limits and reserve must be non-negative")
    contract = load_storage_contract()
    result = export_partition(
        contract,
        migration_id=args.migration_id,
        namespace=args.namespace,
        kind=args.kind,
        max_records=args.max_records or None,
        max_bytes=args.max_bytes or None,
        reserve_bytes=int(args.reserve_gib * 1024**3),
        execute=args.execute,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status") == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
