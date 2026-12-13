#!/usr/bin/env python
"""Gate a trained candidate model before it can replace a champion."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.core.run_context import create_run_context
from my_strategy.model_registry import ModelRegistry
from my_strategy.storage.signal_snapshot_store import SignalSnapshotStore
from my_strategy.validation.model_promotion import assess_model_promotion


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate and optionally promote a candidate ML/DL model.")
    parser.add_argument("--kind", choices=["ml", "deep_learning"], required=True)
    parser.add_argument("--candidate-name", required=True)
    parser.add_argument("--as-of-date", required=True, help="Date with official and candidate signal snapshots.")
    parser.add_argument("--baseline-channel", default="official")
    parser.add_argument("--candidate-channel", default="candidate")
    parser.add_argument("--registry-db", default="")
    parser.add_argument("--processed-db", default="")
    parser.add_argument("--min-test-stocks", type=int, default=500)
    parser.add_argument("--min-test-days", type=int, default=60)
    parser.add_argument("--min-quality-delta", type=float, default=0.0)
    parser.add_argument("--min-ic-delta", type=float, default=0.0)
    parser.add_argument("--min-matched-signals", type=int, default=20)
    parser.add_argument("--max-action-flip-rate", type=float, default=0.35)
    parser.add_argument("--walk-forward-report", default="", help="JSON report with rolling OOS folds and a final holdout delta.")
    parser.add_argument("--min-walk-forward-folds", type=int, default=2)
    parser.add_argument("--min-walk-forward-positive-fold-rate", type=float, default=0.55)
    parser.add_argument("--min-walk-forward-mean-delta", type=float, default=0.0)
    parser.add_argument("--min-walk-forward-holdout-delta", type=float, default=0.0)
    parser.add_argument("--promote", action="store_true", help="Promote only when every gate passes.")
    parser.add_argument("--run-id", default="")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    context = create_run_context(task="evaluate-model-promotion", as_of_date=args.as_of_date, config=vars(args), run_id=args.run_id or None)
    registry = ModelRegistry(args.registry_db) if args.registry_db else ModelRegistry()
    candidate = registry.find_by_name(args.kind, args.candidate_name, stage="candidate")
    if candidate is None:
        raise SystemExit(f"candidate not found: kind={args.kind} name={args.candidate_name}")
    champion = registry.champion(args.kind)
    walk_forward = None
    if args.walk_forward_report:
        report_path = Path(args.walk_forward_report)
        walk_forward = json.loads(report_path.read_text(encoding="utf-8"))
        report_candidate = str(walk_forward.get("candidate_name") or "")
        report_kind = str(walk_forward.get("kind") or "")
        if report_candidate and report_candidate != candidate.name:
            raise ValueError(f"walk-forward report candidate mismatch: {report_candidate} != {candidate.name}")
        if report_kind and report_kind != candidate.kind:
            raise ValueError(f"walk-forward report kind mismatch: {report_kind} != {candidate.kind}")
    stability = SignalSnapshotStore(args.processed_db or None).summarize_channels(
        baseline_channel=args.baseline_channel,
        candidate_channel=args.candidate_channel,
        as_of_date=args.as_of_date,
    )
    gate = assess_model_promotion(
        candidate=candidate,
        champion=champion,
        signal_stability=stability,
        min_test_stocks=args.min_test_stocks,
        min_test_days=args.min_test_days,
        min_quality_delta=args.min_quality_delta,
        min_ic_delta=args.min_ic_delta,
        min_matched_signals=args.min_matched_signals,
        max_action_flip_rate=args.max_action_flip_rate,
        min_walk_forward_folds=args.min_walk_forward_folds,
        min_walk_forward_positive_fold_rate=args.min_walk_forward_positive_fold_rate,
        min_walk_forward_mean_delta=args.min_walk_forward_mean_delta,
        min_walk_forward_holdout_delta=args.min_walk_forward_holdout_delta,
        walk_forward=walk_forward,
    )
    promotion_status = "candidate_only"
    if args.promote and gate["eligible"]:
        promoted = registry.promote(candidate.model_id, "champion")
        promotion_status = "promoted"
        gate["promoted_model"] = promoted.to_dict()
        # Refresh only from the new champion pointer; this cannot promote any
        # other candidate discovered by report scanning.
        if args.registry_db:
            gate["best_models"] = {"status": "not_refreshed", "reason": "custom registry database"}
        else:
            from my_strategy.model_selector import refresh_best_models

            gate["best_models"] = refresh_best_models(bootstrap_if_missing=False)
    elif args.promote:
        promotion_status = "rejected_by_gate"
    payload = {"run_context": context.to_dict(), "promotion_status": promotion_status, **gate}
    report_path = context.subdir("reports") / "model_promotion_report.json"
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    context.write_metadata({"report_path": str(report_path), "promotion_status": promotion_status})
    print(json.dumps({"promotion_status": promotion_status, "eligible": gate["eligible"], "report": str(report_path)}, ensure_ascii=False))
    return 0 if not args.promote or gate["eligible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
