"""Create consistent, portable SQLite snapshots for a KHQuant workspace."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path


SQLITE_SUFFIXES = {".db", ".sqlite", ".sqlite3"}


def sha256(path: Path) -> str:
    """Return a SHA-256 hash without loading the complete file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot_database(source: Path, target: Path) -> dict[str, object]:
    """Back up one read-only SQLite database and atomically publish the copy."""
    partial = target.with_suffix(f"{target.suffix}.partial")
    target.parent.mkdir(parents=True, exist_ok=True)
    if partial.exists() or target.exists():
        raise FileExistsError(f"Refusing to overwrite snapshot target: {target}")

    source_uri = f"{source.resolve().as_uri()}?mode=ro"
    source_connection = sqlite3.connect(source_uri, uri=True)
    target_connection = sqlite3.connect(partial)
    try:
            source_connection.backup(target_connection, pages=8192, sleep=0.05)
            quick_check = target_connection.execute("PRAGMA quick_check").fetchone()[0]
            if quick_check != "ok":
                raise RuntimeError(f"quick_check failed for {source}: {quick_check}")
            page_count = target_connection.execute("PRAGMA page_count").fetchone()[0]
            page_size = target_connection.execute("PRAGMA page_size").fetchone()[0]
    finally:
        target_connection.close()
        source_connection.close()

    os.replace(partial, target)
    return {
        "source_size_bytes": source.stat().st_size,
        "snapshot_size_bytes": target.stat().st_size,
        "snapshot_sha256": sha256(target),
        "page_count": page_count,
        "page_size": page_size,
        "quick_check": quick_check,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".", help="KHQuant repository root.")
    parser.add_argument("--destination", required=True, help="New snapshot directory; it must not exist.")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    source_root = project_root / "my_strategy"
    destination = Path(args.destination).resolve()
    if destination.exists():
        parser.error(f"destination already exists: {destination}")

    databases = sorted(
        path for path in source_root.rglob("*") if path.is_file() and path.suffix.lower() in SQLITE_SUFFIXES
    )
    if not databases:
        parser.error(f"no SQLite databases found below {source_root}")

    destination.mkdir(parents=True)
    records: list[dict[str, object]] = []
    for index, source in enumerate(databases, start=1):
        relative = source.relative_to(project_root)
        print(f"[{index}/{len(databases)}] snapshot {relative}", flush=True)
        record = snapshot_database(source, destination / relative)
        record["relative_path"] = relative.as_posix()
        records.append(record)
        print(f"[{index}/{len(databases)}] verified {relative}", flush=True)

    manifest = {
        "schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(),
        "source_project": str(project_root),
        "method": "sqlite3.Connection.backup with read-only source connections",
        "files": records,
    }
    (destination / "sqlite-snapshot-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"complete: {destination}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
