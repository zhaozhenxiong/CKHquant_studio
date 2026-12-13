#!/usr/bin/env python
"""Compare immutable signal publications without rerunning a model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.core.run_context import create_run_context
from my_strategy.storage.signal_snapshot_store import SignalSnapshotStore
from my_strategy.validation.signal_stability import COMPARISON_TYPES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare two immutable point-in-time signal snapshots.")
    parser.add_argument("--baseline", required=True, help="Baseline snapshot_id.")
    parser.add_argument("--candidate", required=True, help="Candidate snapshot_id.")
    parser.add_argument("--comparison-type", choices=sorted(COMPARISON_TYPES), default="exact_replay")
    parser.add_argument("--processed-db", default="", help="Optional unified processed SQLite path.")
    parser.add_argument("--report", default="", help="Optional JSON report path.")
    parser.add_argument("--run-id", default="", help="Optional RunContext id for this audit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    context = create_run_context(
        task="compare-signal-snapshots",
        config={
            "baseline": args.baseline,
            "candidate": args.candidate,
            "comparison_type": args.comparison_type,
            "processed_db": args.processed_db,
        },
        run_id=args.run_id or None,
    )
    report = SignalSnapshotStore(args.processed_db or None).compare(
        args.baseline, args.candidate, comparison_type=args.comparison_type
    )
    report["run_context"] = context.to_dict()
    path = Path(args.report) if args.report else context.subdir("reports") / "signal_snapshot_comparison.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
    context.write_metadata({"report_path": str(path), "comparison_status": report["status"]})
    print(json.dumps({"status": report["status"], "report": str(path), "comparison_id": report["comparison_id"]}, ensure_ascii=False))
    return 2 if args.comparison_type == "exact_replay" and report["status"] != "pass" else 0


if __name__ == "__main__":
    raise SystemExit(main())
