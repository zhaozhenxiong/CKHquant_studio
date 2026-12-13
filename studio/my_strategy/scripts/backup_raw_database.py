#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Create an explicit SQLite backup of the canonical raw database.

The default policy is disabled.  A backup needs both ``raw_backup_enabled:
true`` in the policy file and the explicit ``--execute`` command flag.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY = PROJECT_ROOT / "my_strategy" / "configs" / "backup_policy.yaml"
DEFAULT_RAW = PROJECT_ROOT / "my_strategy" / "data" / "raw" / "khquant_raw.db"


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_policy(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError("backup policy must be a mapping")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--source", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--execute", action="store_true", help="Perform the backup after policy approval")
    args = parser.parse_args(argv)
    policy = load_policy(_resolve(args.policy))
    source = _resolve(args.source)
    result: dict[str, Any] = {
        "source": str(source),
        "policy": str(_resolve(args.policy)),
        "enabled": bool(policy.get("raw_backup_enabled", False)),
        "execute": bool(args.execute),
    }
    if not result["enabled"]:
        result.update(status="disabled", message="Backup policy is disabled; no copy was created.")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if not args.execute:
        result.update(status="dry_run", message="Policy permits backup but --execute was not supplied.")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if not source.exists():
        raise FileNotFoundError(source)
    backup_root = _resolve(str(policy.get("backup_root", "my_strategy/data/raw/backups")))
    backup_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    destination = backup_root / f"{source.stem}_{stamp}.db"
    with sqlite3.connect(f"file:{source.as_posix()}?mode=ro", uri=True) as source_conn, sqlite3.connect(destination) as destination_conn:
        source_conn.backup(destination_conn)
    manifest = destination.with_suffix(".manifest.json")
    manifest.write_text(json.dumps({
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": str(source), "backup": str(destination),
        "bytes": destination.stat().st_size, "sha256": _sha256(destination),
        "policy": str(_resolve(args.policy)),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    result.update(status="success", backup=str(destination), manifest=str(manifest))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
