#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Benchmark KHQuant ML training dataset construction without saving models."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.core.paths import PROCESSED_DATA_ROOT  # noqa: E402
from my_strategy.ml.feature_builder import DEFAULT_FEATURE_COLUMNS, clean_feature_matrix  # noqa: E402
from my_strategy.train_ml_model import build_dataset, resolve_stocks  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark ML dataset build and feature matrix cleaning.")
    parser.add_argument("--stocks", default="local")
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2026-07-07")
    parser.add_argument("--max-stocks", type=int, default=100)
    parser.add_argument("--label", default="future_return_5d")
    parser.add_argument("--label-mode", default="return", choices=["return", "cross_sectional_rank"])
    parser.add_argument("--base-label", default="")
    parser.add_argument("--neutral-group", default="auto")
    parser.add_argument("--min-neutral-group-size", type=int, default=5)
    parser.add_argument("--min-rows", type=int, default=240)
    parser.add_argument("--no-factor-cache", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--output", default=str(PROCESSED_DATA_ROOT / "maintenance_logs" / "training_dataset_benchmark.json"))
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "mean": round(statistics.mean(values), 4),
        "median": round(statistics.median(values), 4),
        "p90": round(ordered[min(len(ordered) - 1, math.ceil(0.9 * (len(ordered) - 1)))], 4),
    }


def run_once(args: argparse.Namespace, *, warmup: bool = False) -> dict[str, Any]:
    stocks, stock_source = resolve_stocks(args.stocks, max_stocks=args.max_stocks or None)
    label_column = args.label
    base_label = args.base_label or ""
    if args.label_mode == "cross_sectional_rank":
        if not base_label:
            base_label = label_column if label_column.startswith("future_return_") else label_column.replace("cs_rank_", "")
        if not label_column.startswith("cs_rank_"):
            label_column = f"cs_rank_{base_label}"

    dataset_started = time.perf_counter()
    dataset, summary = build_dataset(
        stocks,
        args.start,
        args.end,
        auto_update=False,
        label_column=label_column,
        min_rows=args.min_rows,
        base_label_column=base_label or None,
        label_mode=args.label_mode,
        neutral_group=args.neutral_group,
        min_neutral_group_size=args.min_neutral_group_size,
        use_factor_cache=not args.no_factor_cache,
    )
    dataset_seconds = time.perf_counter() - dataset_started

    matrix_started = time.perf_counter()
    matrix = clean_feature_matrix(dataset, DEFAULT_FEATURE_COLUMNS) if not dataset.empty else None
    matrix_seconds = time.perf_counter() - matrix_started

    return {
        "warmup": warmup,
        "stock_source": stock_source,
        "requested_stocks": len(stocks),
        "dataset_rows": int(len(dataset)),
        "used_stocks": int(summary.get("used_stocks", 0)),
        "skipped_count": int(summary.get("skipped_count", 0)),
        "feature_columns": len(DEFAULT_FEATURE_COLUMNS),
        "matrix_shape": list(matrix.shape) if matrix is not None else [0, 0],
        "dataset_seconds": round(dataset_seconds, 4),
        "matrix_seconds": round(matrix_seconds, 4),
        "elapsed_seconds": round(dataset_seconds + matrix_seconds, 4),
        "feature_cache": summary.get("feature_cache", {}),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

    args = parse_args()
    runs: list[dict[str, Any]] = []
    for _ in range(max(args.warmup, 0)):
        runs.append(run_once(args, warmup=True))
    for _ in range(max(args.repeat, 1)):
        runs.append(run_once(args, warmup=False))

    measured = [run for run in runs if not run["warmup"]]
    payload = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": "training-dataset",
        "args": vars(args),
        "runs": runs,
        "summary": {
            "repeat": len(measured),
            "dataset_seconds": summarize([float(run["dataset_seconds"]) for run in measured]),
            "matrix_seconds": summarize([float(run["matrix_seconds"]) for run in measured]),
            "elapsed_seconds": summarize([float(run["elapsed_seconds"]) for run in measured]),
            "dataset_rows": int(measured[-1]["dataset_rows"]) if measured else 0,
            "used_stocks": int(measured[-1]["used_stocks"]) if measured else 0,
        },
    }

    output = Path(args.output)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Training dataset benchmark saved: {output}")
        print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
