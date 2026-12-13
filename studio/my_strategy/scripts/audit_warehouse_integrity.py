"""Read-only logical FK and idempotency audit for a KHQuant warehouse."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.storage.db_paths import processed_db_path
from my_strategy.storage.warehouse_integrity import audit_warehouse_integrity, ensure_run_detail_unique_indexes, record_integrity_audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=processed_db_path())
    parser.add_argument("--create-safe-indexes", action="store_true", help="Create only indexes proven safe by the audit")
    parser.add_argument("--record", action="store_true", help="Persist the report in storage_integrity_audits")
    args = parser.parse_args()
    with sqlite3.connect(args.db) as conn:
        report = audit_warehouse_integrity(conn)
        if args.create_safe_indexes:
            report["unique_indexes"] = ensure_run_detail_unique_indexes(conn)
        if args.record:
            audit_id = f"warehouse-integrity-{__import__('datetime').datetime.now().strftime('%Y%m%d-%H%M%S')}"
            record_integrity_audit(conn, report, audit_id=audit_id)
            report["audit_id"] = audit_id
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
