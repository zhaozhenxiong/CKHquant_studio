#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate ML feature profiles through actual Multi-Agent trade ledgers.

Feature profiles are fixed before execution.  Each fold retrains models using
only data available before its validation/test window, then delegates trading
simulation to ``batch_multi_agent_backtest.py``.  No registry pointer is
updated by this runner.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.core.run_context import create_run_context  # noqa: E402
from my_strategy.ml.hierarchical_feature_selection import build_nested_folds  # noqa: E402
from my_strategy.storage.access_layer import get_data_access  # noqa: E402
from my_strategy.train_ml_model import resolve_stocks  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real Multi-Agent feature-profile walk-forward evaluation.")
    parser.add_argument("--stocks", default="local")
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2026-07-22")
    parser.add_argument("--profiles", default="legacy,extended", help="Comma-separated fixed ML feature profiles.")
    parser.add_argument("--train-days", type=int, default=378)
    parser.add_argument("--valid-days", type=int, default=63)
    parser.add_argument("--test-days", type=int, default=63)
    parser.add_argument("--step-days", type=int, default=63)
    parser.add_argument("--holdout-days", type=int, default=126)
    parser.add_argument("--max-folds", type=int, default=0, help="0 keeps every eligible fold; otherwise uses the latest N.")
    parser.add_argument("--max-stocks", type=int, default=0)
    parser.add_argument("--workers", default="2")
    parser.add_argument("--executor", choices=["auto", "serial", "thread", "process"], default="process")
    parser.add_argument("--dl-model-type", default="lstm")
    parser.add_argument("--dl-epochs", type=int, default=12)
    parser.add_argument("--dl-max-samples", type=int, default=160000)
    parser.add_argument("--dl-lookback", type=int, default=20)
    parser.add_argument("--min-rows", type=int, default=240, help="Minimum per-stock rows required by each fold trainer.")
    parser.add_argument("--neutral-group", default="board", help="Cross-sectional label group; board keeps small smoke universes valid.")
    parser.add_argument("--fusion-policy", default="", help="Optional immutable candidate policy JSON; active policy remains untouched.")
    parser.add_argument("--disable-external-sentiment", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--seed", type=int, default=20260723)
    return parser.parse_args()


def build_training_command(
    *,
    kind: str,
    profile: str,
    model_name: str,
    args: argparse.Namespace,
    train_start: str,
    train_end: str,
    validation_end: str,
    data_end: str,
    child_run_id: str,
) -> list[str]:
    script = "train_ml_model.py" if kind == "ml" else "train_deep_model.py"
    command = [
        sys.executable,
        str(PROJECT_ROOT / "my_strategy" / script),
        "--stocks", args.stocks,
        "--start", train_start,
        "--end", data_end,
        "--train-end", train_end,
        "--valid-end", validation_end,
        "--model-name", model_name,
        "--max-stocks", str(args.max_stocks),
        "--min-rows", str(args.min_rows),
        "--neutral-group", args.neutral_group,
        "--no-update",
        "--skip-registry",
        "--run-id", child_run_id,
        "--seed", str(args.seed),
    ]
    if kind == "ml":
        command.extend(["--model-type", "lightgbm", "--label-mode", "cross_sectional_rank", "--feature-profile", profile])
    else:
        command.extend(
            [
                "--model-type", args.dl_model_type,
                "--lookback", str(args.dl_lookback),
                "--epochs", str(args.dl_epochs),
                "--max-samples", str(args.dl_max_samples),
            ]
        )
    return command


def build_backtest_command(
    *,
    args: argparse.Namespace,
    window: dict[str, str],
    ml_model: str,
    dl_model: str,
    output_root: Path,
    child_run_id: str,
) -> list[str]:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "my_strategy" / "scripts" / "batch_multi_agent_backtest.py"),
        "--stocks", args.stocks,
        "--start", window["start"],
        "--end", window["end"],
        "--ml-model", ml_model,
        "--dl-model", dl_model,
        "--no-rl",
        "--fast",
        "--save-daily",
        "--workers", str(args.workers),
        "--executor", args.executor,
        "--factor-cache",
        "--output-root", str(output_root),
        "--run-id", child_run_id,
        "--seed", str(args.seed),
    ]
    if args.max_stocks:
        command.extend(["--max-stocks", str(args.max_stocks)])
    if args.fusion_policy:
        command.extend(["--fusion-policy", args.fusion_policy])
    if args.disable_external_sentiment:
        command.append("--disable-external-sentiment")
    return command


def coverage_eligible_stocks(
    coverage: dict[str, dict[str, Any]],
    *,
    required_start: str,
    required_end: str,
) -> tuple[list[str], dict[str, str]]:
    """Exclude names without the complete required date envelope before any batch run."""
    start = pd.Timestamp(required_start).normalize()
    end = pd.Timestamp(required_end).normalize()
    eligible: list[str] = []
    excluded: dict[str, str] = {}
    for stock, item in coverage.items():
        first = pd.to_datetime(item.get("first_date"), errors="coerce")
        last = pd.to_datetime(item.get("last_date"), errors="coerce")
        if pd.isna(first) or pd.isna(last):
            excluded[str(stock)] = "missing coverage dates"
        elif first.normalize() > start:
            excluded[str(stock)] = f"first_date={first.date()} after required_start={start.date()}"
        elif last.normalize() < end:
            excluded[str(stock)] = f"last_date={last.date()} before required_end={end.date()}"
        else:
            eligible.append(str(stock))
    return sorted(eligible), excluded


def aggregate_trade_ledger(output_root: Path) -> dict[str, Any]:
    """Build an equal-weight portfolio from actual per-stock simulated equity paths."""
    daily_paths = sorted((output_root / "daily").glob("*_daily.csv"))
    trade_paths = sorted((output_root / "trades").glob("*_trades.csv"))
    parts: list[pd.DataFrame] = []
    duplicate_dates = 0
    for path in daily_paths:
        frame = pd.read_csv(path, usecols=lambda name: name in {"date", "equity", "position_weight"})
        required = {"date", "equity", "position_weight"}
        if not required.issubset(frame.columns):
            continue
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame = frame.dropna(subset=["date"]).sort_values("date")
        duplicate_dates += int(frame["date"].duplicated().sum())
        frame = frame.drop_duplicates("date", keep="last")
        frame["equity"] = pd.to_numeric(frame["equity"], errors="coerce")
        frame["position_weight"] = pd.to_numeric(frame["position_weight"], errors="coerce").fillna(0.0)
        frame["return"] = frame["equity"].pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        frame["turnover"] = frame["position_weight"].diff().abs().fillna(0.0) / 2.0
        parts.append(frame[["date", "return", "turnover"]])
    if not parts:
        raise RuntimeError(f"no valid detailed daily ledgers under {output_root}")
    all_daily = pd.concat(parts, ignore_index=True)
    portfolio = all_daily.groupby("date", as_index=True).agg(return_1d=("return", "mean"), turnover=("turnover", "mean"), stocks=("return", "size"))
    equity = (1.0 + portfolio["return_1d"]).cumprod()
    sessions = len(portfolio)
    annual_return = float(equity.iloc[-1] ** (252.0 / sessions) - 1.0) if sessions else 0.0
    volatility = float(portfolio["return_1d"].std(ddof=1)) if sessions > 1 else 0.0
    sharpe = float(portfolio["return_1d"].mean() / volatility * np.sqrt(252.0)) if volatility > 1e-12 else 0.0
    drawdown = equity / equity.cummax() - 1.0
    return {
        "daily_files": len(daily_paths),
        "trade_files": len(trade_paths),
        "duplicate_daily_dates": duplicate_dates,
        "start": str(portfolio.index.min().date()),
        "end": str(portfolio.index.max().date()),
        "sessions": sessions,
        "total_return": float(equity.iloc[-1] - 1.0),
        "annual_return": annual_return,
        "sharpe_ratio": sharpe,
        "max_drawdown": float(drawdown.min()),
        "mean_daily_turnover": float(portfolio["turnover"].mean()),
        "trade_count": _trade_count(trade_paths),
    }


def main() -> int:
    args = parse_args()
    profiles = [item.strip() for item in args.profiles.split(",") if item.strip()]
    if not profiles:
        raise ValueError("at least one feature profile is required")
    context = create_run_context(
        task="real-multi-agent-feature-wfo",
        as_of_date=args.end,
        config=vars(args),
        data_version=f"local_raw_sqlite:{args.start}:{args.end}:{args.stocks}",
        seed=args.seed,
        run_id=args.run_id or None,
    )
    stocks, stock_source = resolve_stocks(args.stocks, max_stocks=args.max_stocks or None)
    if not stocks:
        raise RuntimeError("no stocks resolved")
    calendar = get_data_access().read_stock_daily(stocks[0], args.start, args.end)
    folds, holdout = build_nested_folds(
        calendar["date"], train_days=args.train_days, valid_days=args.valid_days, test_days=args.test_days,
        step_days=args.step_days, holdout_days=args.holdout_days,
    )
    if args.max_folds:
        folds = folds[-args.max_folds :]
    warmup_days = 180
    required_start = (pd.Timestamp(min(fold["valid_start"] for fold in folds)) - pd.Timedelta(days=warmup_days)).strftime("%Y-%m-%d")
    # Query without a lower bound so ``first_date`` represents the stock's
    # actual local-history start, rather than the first session *inside* the
    # evaluation envelope.
    coverage = get_data_access().raw_daily_coverage(stocks, None, args.end)
    eligible_stocks, excluded_stocks = coverage_eligible_stocks(coverage, required_start=required_start, required_end=args.end)
    if not eligible_stocks:
        raise RuntimeError("no stocks have complete date coverage for the requested WFO windows")
    # Child trainers/backtests receive an explicit invariant universe, not the
    # broader local universe that may include later listings or stale histories.
    args.stocks = ",".join(eligible_stocks)
    args.max_stocks = 0
    base = {
        "run_context": context.to_dict(),
        "method": {
            "name": "actual_multi_agent_walk_forward",
            "engine": "batch_multi_agent_backtest.py -> MultiAgentEngine -> BrokerSimulator/Ledger",
            "selection": "fixed predeclared profiles; full trade ledgers decide comparisons",
            "rl": "disabled symmetrically because no fold-safe historical RL experience source is supplied",
        },
        "data": {
            "stock_source": stock_source,
            "requested_stocks": len(stocks),
            "eligible_stocks": len(eligible_stocks),
            "coverage_required_start": required_start,
            "coverage_required_end": args.end,
            "coverage_excluded": excluded_stocks,
            "profiles": profiles,
        },
        "folds": folds,
        "holdout": holdout,
    }
    if args.dry_run:
        commands = []
        for index, fold in enumerate(folds, start=1):
            for profile in profiles:
                commands.append(_commands_for_stage(args, context.run_id, index, profile, fold, "validation"))
        _write_json(context.subdir("reports") / "real_multi_agent_feature_wfo.json", {**base, "status": "dry_run", "commands": commands})
        print(json.dumps({"status": "dry_run", "run_id": context.run_id, "folds": len(folds), "profiles": profiles}, ensure_ascii=False))
        return 0

    results: list[dict[str, Any]] = []
    for index, fold in enumerate(folds, start=1):
        validation_window = {"start": fold["valid_start"], "end": fold["valid_end"]}
        for profile in profiles:
            result = _run_stage(args, context, index, profile, fold, validation_window, "validation")
            results.append(result)
            print(json.dumps({"fold": index, "profile": profile, "stage": "validation", "metrics": result["metrics"]}, ensure_ascii=False))
        chosen = max((item for item in results if item["fold"] == index and item["stage"] == "validation"), key=lambda item: _quality_score(item["metrics"]))
        test_window = {"start": fold["test_start"], "end": fold["test_end"]}
        results.append(_run_stage(args, context, index, chosen["profile"], fold, test_window, "test", retrain_through=fold["valid_end"]))
        print(json.dumps({"fold": index, "profile": chosen["profile"], "stage": "test", "metrics": results[-1]["metrics"]}, ensure_ascii=False))

    test_results = [item for item in results if item["stage"] == "test"]
    selected_profile = max(
        profiles,
        key=lambda profile: float(pd.Series([_quality_score(item["metrics"]) for item in test_results if item["profile"] == profile]).median())
        if any(item["profile"] == profile for item in test_results)
        else float("-inf"),
    )
    final_fold = {
        "train_start": folds[0]["train_start"],
        "train_end": holdout["development_end"],
        "valid_start": holdout["start"],
        "valid_end": holdout["start"],
        "test_start": holdout["start"],
        "test_end": holdout["end"],
    }
    holdout_window = {"start": holdout["start"], "end": holdout["end"]}
    final_result = _run_stage(args, context, 0, selected_profile, final_fold, holdout_window, "holdout", retrain_through=holdout["development_end"])
    results.append(final_result)
    report = {
        **base,
        "status": "completed",
        "results": results,
        "final_selection": {"profile": selected_profile, "basis": "median actual outer-test ledger quality score"},
        "final_holdout": final_result,
        "promotion": {"eligible": False, "reason": "explicit return, drawdown, Sharpe, turnover and cost-stress gates remain required"},
    }
    report_path = context.subdir("reports") / "real_multi_agent_feature_wfo.json"
    _write_json(report_path, report)
    context.write_metadata({"report_path": str(report_path), "fold_count": len(folds)})
    print(json.dumps({"status": "completed", "report": str(report_path)}, ensure_ascii=False))
    return 0


def _commands_for_stage(args: argparse.Namespace, run_id: str, fold: int, profile: str, window: dict[str, str], stage: str) -> dict[str, list[str]]:
    prefix = f"{run_id}-f{fold:02d}-{stage}-{profile}"
    train_end = window["train_end"] if stage == "validation" else window["valid_end"]
    validation_end = window["valid_end"] if stage == "validation" else window["test_start"]
    data_end = window["valid_end"] if stage == "validation" else window["test_end"]
    return {
        "ml": build_training_command(kind="ml", profile=profile, model_name=f"{prefix}-ml", args=args, train_start=window["train_start"], train_end=train_end, validation_end=validation_end, data_end=data_end, child_run_id=f"{prefix}-train-ml"),
        "dl": build_training_command(kind="dl", profile=profile, model_name=f"{prefix}-dl", args=args, train_start=window["train_start"], train_end=train_end, validation_end=validation_end, data_end=data_end, child_run_id=f"{prefix}-train-dl"),
    }


def _run_stage(args: argparse.Namespace, context: Any, fold: int, profile: str, fold_window: dict[str, str], trade_window: dict[str, str], stage: str, retrain_through: str = "") -> dict[str, Any]:
    prefix = f"{context.run_id}-f{fold:02d}-{stage}-{profile}"
    train_end = retrain_through or fold_window["train_end"]
    validation_end = fold_window["test_start"] if retrain_through else fold_window["valid_end"]
    data_end = trade_window["end"]
    ml_model = f"{prefix}-ml"
    dl_model = f"{prefix}-dl"
    commands = {
        "ml": build_training_command(kind="ml", profile=profile, model_name=ml_model, args=args, train_start=fold_window["train_start"], train_end=train_end, validation_end=validation_end, data_end=data_end, child_run_id=f"{prefix}-train-ml"),
        "dl": build_training_command(kind="dl", profile=profile, model_name=dl_model, args=args, train_start=fold_window["train_start"], train_end=train_end, validation_end=validation_end, data_end=data_end, child_run_id=f"{prefix}-train-dl"),
    }
    output_root = PROJECT_ROOT / "my_strategy" / "data" / "processed" / "ai_agent_screen" / "fusion_candidates" / "real_feature_wfo" / prefix
    commands["backtest"] = build_backtest_command(args=args, window=trade_window, ml_model=ml_model, dl_model=dl_model, output_root=output_root, child_run_id=f"{prefix}-backtest")
    for name, command in commands.items():
        _run_command(command, context.subdir("logs") / f"{prefix}-{name}.log")
    summary_path = output_root / "reports" / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Multi-Agent summary missing: {summary_path}")
    metrics = aggregate_trade_ledger(output_root)
    metrics["batch_summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
    return {"fold": fold, "profile": profile, "stage": stage, "trade_window": trade_window, "commands": commands, "output_root": str(output_root), "metrics": metrics}


def _run_command(command: list[str], log_path: Path) -> None:
    result = subprocess.run(command, cwd=PROJECT_ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(result.stdout, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"child command failed ({result.returncode}); see {log_path}")


def _quality_score(metrics: dict[str, Any]) -> float:
    return float(metrics["annual_return"] + 0.05 * metrics["sharpe_ratio"] + 0.50 * metrics["max_drawdown"] - 0.05 * metrics["mean_daily_turnover"])


def _trade_count(paths: list[Path]) -> int:
    total = 0
    for path in paths:
        try:
            total += max(0, len(pd.read_csv(path)))
        except pd.errors.EmptyDataError:
            continue
    return total


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
