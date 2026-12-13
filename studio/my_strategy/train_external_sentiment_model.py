#!/usr/bin/env python
"""Train and register the external-market sentiment classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import joblib
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.core.run_context import create_run_context
from my_strategy.data_manager.external_market import ExternalMarketCache
from my_strategy.ml.external_sentiment import MODEL_KIND, build_training_frame, feature_columns, train_classifier
from my_strategy.model_registry import default_registry, register_candidate
from my_strategy.storage.access_layer import get_data_access


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a point-in-time external sentiment model.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "my_strategy" / "configs" / "multi_agent_config.yaml"))
    parser.add_argument("--model-name", default="external_sentiment_logistic_v1")
    parser.add_argument("--train-start", default="2018-01-01")
    parser.add_argument("--train-end", default="2023-12-31")
    parser.add_argument("--valid-end", default="2025-12-31")
    parser.add_argument("--test-end", default="2026-07-16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--promote-if-passes", action="store_true")
    parser.add_argument("--allow-local-benchmark-fallback", action="store_true", help="Train a provisional candidate from local equal-weight A-share labels when CSI 300 cache is unavailable.")
    parser.add_argument("--local-benchmark-max-stocks", type=int, default=400)
    parser.add_argument("--min-test-auc", type=float, default=0.51)
    parser.add_argument("--min-test-spread", type=float, default=0.0)
    parser.add_argument("--run-id", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    run_context = create_run_context(
        task="train-external-sentiment",
        as_of_date=args.test_end,
        config={"args": vars(args), "external_sentiment": config.get("external_sentiment", {})},
        data_version="external_market_local_cache",
        seed=args.seed,
        run_id=args.run_id or None,
    )
    cache = ExternalMarketCache()
    frame = build_training_frame(
        config,
        cache,
        allow_local_benchmark_fallback=args.allow_local_benchmark_fallback,
        local_benchmark_max_stocks=args.local_benchmark_max_stocks,
    )
    columns = feature_columns(config)
    payload, metrics = train_classifier(
        frame,
        columns,
        train_start=args.train_start,
        train_end=args.train_end,
        valid_end=args.valid_end,
        test_end=args.test_end,
        seed=args.seed,
    )
    model_path = run_context.subdir("models") / f"{args.model_name}.joblib"
    report_path = run_context.subdir("reports") / f"{args.model_name}_report.json"
    joblib.dump(payload, model_path)
    report = {
        "model_name": args.model_name,
        "model_kind": MODEL_KIND,
        "run_context": run_context.to_dict(),
        "feature_columns": columns,
        "metrics": metrics,
        "model_path": str(model_path),
        "benchmark_source": frame.attrs.get("benchmark_source", "csi300"),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    entry = register_candidate(
        name=args.model_name,
        kind=MODEL_KIND,
        run_id=run_context.run_id,
        model_path=model_path,
        report_path=report_path,
        metrics=metrics["test"],
        feature_columns=columns,
        data_range=metrics["ranges"],
        params={"algorithm": "standard_scaler_logistic_regression", "seed": args.seed},
    )
    test = metrics["test"]
    eligible = test["auc"] >= args.min_test_auc and test["top_bottom_spread"] > args.min_test_spread
    if args.promote_if_passes and eligible and report["benchmark_source"] == "csi300":
        entry = default_registry().promote(entry.model_id, "champion")
    report["registry_entry"] = entry.to_dict()
    report["promotion_eligible"] = bool(eligible)
    report["promoted"] = entry.stage == "champion"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    storage = get_data_access()
    storage.put_file_artifact("external_sentiment_model", "joblib", args.model_name, model_path, metadata={"run_id": run_context.run_id, "metrics": test})
    report_artifact_id = storage.put_json_artifact("external_sentiment_model", f"{args.model_name}:report", report, metadata={"run_id": run_context.run_id})
    storage.register_authoritative_artifact(
        run_id=run_context.run_id, scope_key=args.model_name, output_type="model_report",
        artifact_id=report_artifact_id, metadata={"kind": "external_sentiment", "model_name": args.model_name},
    )
    run_context.write_metadata({"report_path": str(report_path), "registry_entry": entry.to_dict()})
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
