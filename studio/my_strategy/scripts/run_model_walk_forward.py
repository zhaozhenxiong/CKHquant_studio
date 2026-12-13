#!/usr/bin/env python
"""Train rolling ML/DL folds and emit promotion-ready WFO evidence.

Fold models are intentionally unregistered.  Only the final model, evaluated
on the untouched holdout, is registered as a candidate and may later be sent
to ``evaluate_model_promotion.py`` with this report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.core.run_context import RunContext, create_run_context
from my_strategy.model_selector import model_score
from my_strategy.storage.access_layer import get_data_access
from my_strategy.train_ml_model import resolve_stocks


def build_walk_forward_folds(
    sessions: Sequence[pd.Timestamp],
    *,
    train_days: int,
    valid_days: int,
    test_days: int,
    step_days: int,
    holdout_days: int,
) -> tuple[list[dict[str, str]], dict[str, str]]:
    """Create leakage-safe train/valid/test folds before one untouched holdout."""

    dates = sorted({pd.Timestamp(day).normalize() for day in sessions})
    if min(train_days, valid_days, test_days, step_days, holdout_days) <= 0:
        raise ValueError("train/valid/test/step/holdout days must be positive")
    required = train_days + valid_days + test_days + holdout_days
    if len(dates) < required:
        raise ValueError(f"insufficient sessions: need at least {required}, got {len(dates)}")

    holdout_start = len(dates) - holdout_days
    folds: list[dict[str, str]] = []
    for valid_start in range(train_days, holdout_start - valid_days - test_days + 1, step_days):
        train_start = valid_start - train_days
        valid_end = valid_start + valid_days - 1
        test_start = valid_end + 1
        test_end = test_start + test_days - 1
        folds.append(
            {
                "train_start": _date(dates[train_start]),
                "train_end": _date(dates[valid_start - 1]),
                "valid_start": _date(dates[valid_start]),
                "valid_end": _date(dates[valid_end]),
                "test_start": _date(dates[test_start]),
                "test_end": _date(dates[test_end]),
            }
        )
    holdout = {
        "start": _date(dates[holdout_start]),
        "end": _date(dates[-1]),
        "calibration_end": _date(dates[holdout_start - 1]),
    }
    return folds, holdout


def build_training_command(
    *,
    args: argparse.Namespace,
    kind: str,
    model_name: str,
    run_id: str,
    window: dict[str, str],
    skip_registry: bool,
) -> list[str]:
    """Build one deterministic child training invocation without running it."""

    script = "train_ml_model.py" if kind == "ml" else "train_deep_model.py"
    command = [
        sys.executable,
        str(PROJECT_ROOT / "my_strategy" / script),
        "--stocks",
        args.stocks,
        "--start",
        window["train_start"],
        "--end",
        window["test_end"],
        "--train-end",
        window["train_end"],
        "--valid-end",
        window["valid_end"],
        "--model-name",
        model_name,
        "--run-id",
        run_id,
        "--seed",
        str(args.seed),
        "--min-rows",
        str(args.min_rows),
    ]
    if args.max_stocks:
        command.extend(["--max-stocks", str(args.max_stocks)])
    if not args.allow_update:
        command.append("--no-update")
    if args.no_factor_cache:
        command.append("--no-factor-cache")
    if skip_registry:
        command.append("--skip-registry")
    if kind == "ml":
        command.extend(
            [
                "--model-type",
                args.model_type,
                "--label-mode",
                "cross_sectional_rank",
                "--base-label",
                args.base_label,
                "--neutral-group",
                args.neutral_group,
            ]
        )
    else:
        command.extend(
            [
                "--model-type",
                args.model_type,
                "--base-label",
                args.base_label,
                "--lookback",
                str(args.lookback),
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--hidden-size",
                str(args.hidden_size),
                "--max-samples",
                str(args.max_samples),
            ]
        )
    return command


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run rolling model WFO and register only the final holdout candidate.")
    parser.add_argument("--kind", choices=["ml", "deep_learning"], default="ml")
    parser.add_argument("--stocks", default="local")
    parser.add_argument("--calendar-stock", default="", help="Local stock whose trading sessions define fold dates; defaults to first resolved stock.")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", required=True)
    parser.add_argument("--candidate-name", required=True)
    parser.add_argument("--train-days", type=int, default=504)
    parser.add_argument("--valid-days", type=int, default=63)
    # The default five-day forward label removes the final five sessions from
    # each test window.  Seventy sessions retain at least the 60 evaluable
    # dates required by the promotion gate.
    parser.add_argument("--test-days", type=int, default=70)
    parser.add_argument("--step-days", type=int, default=63)
    parser.add_argument("--holdout-days", type=int, default=63)
    parser.add_argument("--max-folds", type=int, default=0, help="Keep only the latest N folds; 0 keeps all valid folds.")
    parser.add_argument("--model-type", default="lightgbm")
    parser.add_argument("--base-label", default="future_return_5d")
    parser.add_argument("--neutral-group", default="auto")
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--max-samples", type=int, default=200000)
    parser.add_argument("--max-stocks", type=int, default=0)
    parser.add_argument("--min-rows", type=int, default=240)
    parser.add_argument("--allow-update", action="store_true", help="Allow child training to refresh explicit stocks; local data is the default.")
    parser.add_argument("--no-factor-cache", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-resume", action="store_true", help="Run folds even if their report artifact already exists.")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.kind == "deep_learning" and args.model_type == "lightgbm":
        args.model_type = "lstm"
    context = create_run_context(
        task="model-walk-forward",
        as_of_date=args.end,
        config=vars(args),
        data_version=f"{args.start}:{args.end}:{args.stocks}",
        seed=args.seed,
        run_id=args.run_id or None,
    )
    stocks: list[str] = []
    if args.calendar_stock:
        calendar_stock = args.calendar_stock
    else:
        stocks, _ = resolve_stocks(args.stocks, max_stocks=args.max_stocks or None)
        calendar_stock = stocks[0] if stocks else ""
    if not calendar_stock:
        raise RuntimeError("no local stocks available for the WFO calendar")
    daily = get_data_access().read_stock_daily(calendar_stock, args.start, args.end)
    if daily.empty or "date" not in daily.columns:
        raise RuntimeError(f"calendar stock has no local daily dates: {calendar_stock}")
    folds, holdout = build_walk_forward_folds(
        pd.to_datetime(daily["date"]),
        train_days=args.train_days,
        valid_days=args.valid_days,
        test_days=args.test_days,
        step_days=args.step_days,
        holdout_days=args.holdout_days,
    )
    if args.max_folds:
        folds = folds[-args.max_folds :]
    if not folds:
        raise RuntimeError("no walk-forward folds generated")

    fold_rows: list[dict[str, Any]] = []
    for index, window in enumerate(folds, start=1):
        model_name = f"{args.candidate_name}_wfo_{index:02d}"
        child_run_id = f"{context.run_id}-wfo-{index:02d}"
        row = _run_window(
            args=args,
            context=context,
            kind=args.kind,
            model_name=model_name,
            child_run_id=child_run_id,
            window=window,
            skip_registry=True,
        )
        row.update({"fold": index, **window, "oos_score_delta": row["score"]})
        fold_rows.append(row)

    final_window = _final_window(folds[-1], holdout)
    final_row = _run_window(
        args=args,
        context=context,
        kind=args.kind,
        model_name=args.candidate_name,
        child_run_id=f"{context.run_id}-candidate",
        window=final_window,
        skip_registry=False,
    )
    fold_scores = [float(row["oos_score_delta"]) for row in fold_rows]
    payload = {
        "run_context": context.to_dict(),
        "method": {
            "name": "rolling_train_valid_test_with_final_holdout",
            "score_baseline": "zero_quality",
            "calendar_stock": calendar_stock,
            "train_days": args.train_days,
            "valid_days": args.valid_days,
            "test_days": args.test_days,
            "step_days": args.step_days,
            "holdout_days": args.holdout_days,
        },
        "candidate_name": args.candidate_name,
        "kind": args.kind,
        "rolling_folds": fold_rows,
        "fold_count": len(fold_rows),
        "mean_oos_score_delta": sum(fold_scores) / len(fold_scores),
        "positive_fold_rate": sum(score > 0.0 for score in fold_scores) / len(fold_scores),
        "holdout": {"window": holdout, "candidate": final_row, "score_delta": final_row["score"]},
        "candidate_run_id": f"{context.run_id}-candidate",
        "status": "dry_run" if args.dry_run else "completed",
    }
    report_path = context.subdir("reports") / "model_walk_forward.json"
    _write_json(report_path, payload)
    context.write_metadata({"report_path": str(report_path), "candidate_name": args.candidate_name, "fold_count": len(fold_rows)})
    print(json.dumps({"status": payload["status"], "fold_count": len(fold_rows), "report": str(report_path)}, ensure_ascii=False))
    return 0


def _run_window(
    *,
    args: argparse.Namespace,
    context: RunContext,
    kind: str,
    model_name: str,
    child_run_id: str,
    window: dict[str, str],
    skip_registry: bool,
) -> dict[str, Any]:
    report_path = context.run_dir().parent / child_run_id / "reports" / f"{model_name}_report.json"
    command = build_training_command(
        args=args,
        kind=kind,
        model_name=model_name,
        run_id=child_run_id,
        window=window,
        skip_registry=skip_registry,
    )
    if args.dry_run:
        return {"model_name": model_name, "run_id": child_run_id, "report_path": str(report_path), "score": 0.0, "command": command}
    if args.no_resume or not report_path.exists():
        result = subprocess.run(command, cwd=PROJECT_ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
        log_path = context.subdir("logs") / f"{model_name}.log"
        _write_text(log_path, result.stdout)
        if result.returncode != 0:
            raise RuntimeError(f"WFO child training failed for {model_name}; see {log_path}")
    if not report_path.exists():
        raise FileNotFoundError(f"WFO child report missing: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return {
        "model_name": model_name,
        "run_id": child_run_id,
        "report_path": str(report_path),
        "score": model_score(report),
        "test_metrics": report.get("test_metrics", {}),
        "test_stocks": (report.get("stocks") or {}).get("test", 0),
    }


def _final_window(last_fold: dict[str, str], holdout: dict[str, str]) -> dict[str, str]:
    return {
        "train_start": last_fold["train_start"],
        "train_end": last_fold["train_end"],
        "valid_start": last_fold["valid_start"],
        "valid_end": last_fold["valid_end"],
        "test_start": holdout["start"],
        "test_end": holdout["end"],
    }


def _date(value: pd.Timestamp) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    _write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
