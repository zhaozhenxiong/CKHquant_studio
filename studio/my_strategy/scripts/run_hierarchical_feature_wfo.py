#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run layered X selection with nested walk-forward evaluation on local A-share data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.core.run_context import create_run_context  # noqa: E402
from my_strategy.data_manager.factor_snapshot import read_or_build_model_feature_snapshots  # noqa: E402
from my_strategy.ml.hierarchical_feature_selection import (  # noqa: E402
    available_feature_layers,
    build_nested_folds,
    candidate_layer_combinations,
    candidate_score,
    evaluate_candidate,
    feature_columns_for_combo,
    select_layer_features,
)
from my_strategy.train_ml_model import resolve_stocks  # noqa: E402
from my_strategy.validation.strategy_acceptance import run_leakage_acceptance, write_acceptance_report  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nested walk-forward layered X selection using local feature snapshots.")
    parser.add_argument("--stocks", default="local")
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2026-07-22")
    parser.add_argument("--max-stocks", type=int, default=0)
    parser.add_argument("--label-column", default="future_return_5d")
    parser.add_argument("--train-days", type=int, default=378)
    parser.add_argument("--valid-days", type=int, default=63)
    parser.add_argument("--test-days", type=int, default=63)
    parser.add_argument("--step-days", type=int, default=63)
    parser.add_argument("--holdout-days", type=int, default=126)
    parser.add_argument("--top-k-per-layer", type=int, default=3)
    parser.add_argument("--correlation-threshold", type=float, default=0.90)
    parser.add_argument("--max-train-rows", type=int, default=100000)
    parser.add_argument("--turnover-cost", type=float, default=0.0015)
    parser.add_argument("--min-stock-rows", type=int, default=252)
    parser.add_argument("--force-feature-build", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--seed", type=int, default=20260723)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    context = create_run_context(
        task="hierarchical-feature-wfo",
        as_of_date=args.end,
        config=vars(args),
        data_version=f"local_raw_sqlite:{args.start}:{args.end}:{args.stocks}",
        seed=args.seed,
        run_id=args.run_id or None,
    )
    stocks, stock_source = resolve_stocks(args.stocks, max_stocks=args.max_stocks or None)
    if not stocks:
        raise RuntimeError("no local stocks resolved")
    frame, snapshot_summary = read_or_build_model_feature_snapshots(
        stocks, args.start, args.end, force=bool(args.force_feature_build), include_labels=True
    )
    if frame.empty or args.label_column not in frame.columns:
        raise RuntimeError(f"feature snapshot or label unavailable: {args.label_column}")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame[args.label_column] = pd.to_numeric(frame[args.label_column], errors="coerce")
    frame = frame.dropna(subset=["stock", "date"]).sort_values(["date", "stock"]).reset_index(drop=True)
    counts = frame.groupby("stock").size()
    eligible_stocks = sorted(counts[counts >= args.min_stock_rows].index.astype(str))
    frame = frame[frame["stock"].astype(str).isin(eligible_stocks)].copy()
    sessions = sorted(frame.loc[frame[args.label_column].notna(), "date"].drop_duplicates())
    folds, holdout = build_nested_folds(
        sessions,
        train_days=args.train_days,
        valid_days=args.valid_days,
        test_days=args.test_days,
        step_days=args.step_days,
        holdout_days=args.holdout_days,
    )
    layers = available_feature_layers(frame)
    coverage = {name: len(columns) for name, columns in layers.items()}
    base = {
        "run_context": context.to_dict(),
        "data": {
            "stock_source": stock_source,
            "requested_stocks": len(stocks),
            "eligible_stocks": len(eligible_stocks),
            "rows": len(frame),
            "start": str(frame["date"].min().date()),
            "end": str(frame["date"].max().date()),
            "snapshot_summary": snapshot_summary,
            "layer_feature_counts": coverage,
        },
        "method": {
            "name": "nested_walk_forward_hierarchical_x_selection",
            "selection": "train IC -> validation layer-combination choice -> outer test",
            "holdout": "untouched until final candidate",
            "selection_proxy_notice": "top-decile proxy uses overlapping five-day labels; it is not a broker backtest or promotion evidence",
        },
        "folds": folds,
        "holdout": holdout,
    }
    if args.dry_run:
        _write_json(context.subdir("reports") / "hierarchical_feature_wfo.json", {**base, "status": "dry_run"})
        print(json.dumps({"status": "dry_run", "run_id": context.run_id, "folds": len(folds)}, ensure_ascii=False))
        return 0

    fold_rows: list[dict[str, Any]] = []
    for fold_index, window in enumerate(folds, start=1):
        train = _period(frame, window["train_start"], window["train_end"], args.label_column)
        valid = _period(frame, window["valid_start"], window["valid_end"], args.label_column)
        test = _period(frame, window["test_start"], window["test_end"], args.label_column)
        selected, ranking = select_layer_features(
            train, layers, label_column=args.label_column, top_k=args.top_k_per_layer,
            correlation_threshold=args.correlation_threshold,
        )
        validation_rows = []
        for combo in candidate_layer_combinations(selected):
            columns = feature_columns_for_combo(selected, combo)
            metrics = evaluate_candidate(
                train, valid, columns, label_column=args.label_column, max_train_rows=args.max_train_rows,
                seed=args.seed + fold_index, turnover_cost=args.turnover_cost,
            )
            validation_rows.append({"layers": list(combo), "features": columns, "selection_score": candidate_score(metrics), "metrics": metrics})
        if not validation_rows:
            raise RuntimeError(f"no candidate feature combination in fold {fold_index}")
        chosen = max(validation_rows, key=lambda item: item["selection_score"])
        development = pd.concat([train, valid], ignore_index=True)
        test_metrics = evaluate_candidate(
            development, test, chosen["features"], label_column=args.label_column,
            max_train_rows=args.max_train_rows, seed=args.seed + fold_index, turnover_cost=args.turnover_cost,
        )
        fold_rows.append(
            {
                "fold": fold_index,
                "window": window,
                "stocks": {"train": train["stock"].nunique(), "valid": valid["stock"].nunique(), "test": test["stock"].nunique()},
                "selected_by_layer": selected,
                "feature_ranking": ranking.to_dict("records"),
                "validation_candidates": validation_rows,
                "chosen": chosen,
                "outer_test_metrics": test_metrics,
                "outer_test_score": candidate_score(test_metrics),
            }
        )
        print(json.dumps({"fold": fold_index, "chosen_layers": chosen["layers"], "outer_test_score": fold_rows[-1]["outer_test_score"]}, ensure_ascii=False))

    chosen_layers = _choose_stable_layers(fold_rows)
    development = _period(frame, args.start, holdout["development_end"], args.label_column)
    final_selected, final_ranking = select_layer_features(
        development, layers, label_column=args.label_column, top_k=args.top_k_per_layer,
        correlation_threshold=args.correlation_threshold,
    )
    final_features = feature_columns_for_combo(final_selected, chosen_layers)
    final_holdout = _period(frame, holdout["start"], holdout["end"], args.label_column)
    holdout_metrics = evaluate_candidate(
        development, final_holdout, final_features, label_column=args.label_column,
        max_train_rows=args.max_train_rows, seed=args.seed, turnover_cost=args.turnover_cost,
    )
    validation = run_leakage_acceptance(
        run_id=context.run_id,
        feature_columns=final_features,
        train_end=holdout["development_end"],
        valid_end=holdout["end"],
        data_end=str(frame["date"].max().date()),
        label_horizon_days=5,
    )
    validation_path = write_acceptance_report(validation, context.subdir("validation") / "leakage_acceptance.json")
    result = {
        **base,
        "status": "completed",
        "outer_fold_results": fold_rows,
        "robust_selection": {
            "chosen_layers": list(chosen_layers),
            "final_selected_by_layer": final_selected,
            "final_feature_columns": final_features,
            "final_feature_ranking": final_ranking.to_dict("records"),
        },
        "final_holdout": {"metrics": holdout_metrics, "score": candidate_score(holdout_metrics)},
        "promotion": {"eligible": False, "reason": "feature-selection proxy only; run BrokerSimulator cost-sensitive strategy backtest before any model or fusion promotion"},
        "validation": {"status": validation.status, "path": str(validation_path)},
    }
    report_path = context.subdir("reports") / "hierarchical_feature_wfo.json"
    _write_json(report_path, result)
    context.write_metadata({"report_path": str(report_path), "final_feature_columns": final_features, "fold_count": len(folds)})
    print(json.dumps({"status": "completed", "run_id": context.run_id, "report": str(report_path), "holdout_score": result["final_holdout"]["score"]}, ensure_ascii=False))
    return 0


def _period(frame: pd.DataFrame, start: str, end: str, label_column: str) -> pd.DataFrame:
    return frame[(frame["date"] >= pd.Timestamp(start)) & (frame["date"] <= pd.Timestamp(end)) & frame[label_column].notna()].copy()


def _choose_stable_layers(folds: list[dict[str, Any]]) -> tuple[str, ...]:
    summary: dict[tuple[str, ...], list[float]] = {}
    for fold in folds:
        key = tuple(fold["chosen"]["layers"])
        summary.setdefault(key, []).append(float(fold["outer_test_score"]))
    return max(summary, key=lambda key: (len(summary[key]), float(pd.Series(summary[key]).median()), min(summary[key])))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
