"""Externalize legacy warehouse BLOBs into the content-addressed artifact store.

Dry-run is the default.  ``--execute`` verifies every payload before replacing
it with an empty compatibility BLOB; metadata, size, hash and content path stay
in SQLite.  Run SQLite VACUUM only in a separately approved maintenance window.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.storage.artifact_store import ArtifactStore


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--content-root", type=Path, default=None)
    parser.add_argument("--max-records", type=int, default=0, help="0 means all eligible records")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.max_records < 0:
        raise SystemExit("--max-records must be non-negative")
    store = ArtifactStore(args.db, content_root=args.content_root)
    records = store.list_records()
    legacy = [row for row in records if row["storage_backend"] != "content_addressed_file"]
    planned = legacy[: args.max_records or None]
    result: dict[str, object] = {
        "mode": "execute" if args.execute else "dry_run",
        "database": str(store.db_path),
        "content_root": str(store.content_root),
        "legacy_records": len(legacy),
        "planned_records": len(planned),
        "planned_bytes": sum(int(row["size_bytes"]) for row in planned),
        "source_payloads_deleted": False,
    }
    if args.execute:
        result.update(store.externalize_legacy_records(limit=args.max_records or None))
        result["source_payloads_deleted"] = True
        result["vacuum_required_to_reclaim_sqlite_pages"] = True
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
