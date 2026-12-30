#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run model training followed by fast batch backtesting under one RunContext."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.core.paths import PROCESSED_DATA_ROOT  # noqa: E402
from my_strategy.core.run_context import create_run_context  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train models, then run fast multi-stock batch backtests.")
    parser.add_argument("--stocks", default="local")
    parser.add_argument("--max-stocks", type=int, default=0)
    parser.add_argument("--start", default="2021-01-01", help="Training dataset start date.")
    parser.add_argument("--end", default="2026-07-07", help="Training dataset end date and default backtest end date.")
    parser.add_argument("--train-end", default="2024-12-31")
    parser.add_argument("--valid-end", default="2025-12-31")
    parser.add_argument("--backtest-start", default="2026-01-01")
    parser.add_argument("--backtest-end", default="", help="Defaults to --end.")
    parser.add_argument("--model-prefix", default="")
    parser.add_argument("--skip-ml", action="store_true")
    parser.add_argument("--skip-dl", action="store_true")
    parser.add_argument("--dl-lookback", type=int, default=20)
    parser.add_argument("--dl-epochs", type=int, default=12)
    parser.add_argument("--dl-batch-size", type=int, default=4096)
    parser.add_argument("--dl-hidden-size", type=int, default=64)
    parser.add_argument("--dl-max-samples", type=int, default=160000)
    parser.add_argument("--no-update", action="store_true")
    parser.add_argument("--factor-cache", action="store_true", help="Opt into factor snapshots for fast backtest.")
    parser.add_argument("--no-factor-cache", action="store_true")
    parser.add_argument("--force-factor-cache", action="store_true")
    parser.add_argument("--workers", default="auto")
    parser.add_argument("--executor", choices=["auto", "serial", "thread", "process"], default="auto")
    parser.add_argument("--top-chart-count", type=int, default=0)
    parser.add_argument("--output-root", default=str(PROCESSED_DATA_ROOT / "ai_agent_screen"))
    parser.add_argument("--save-daily", action="store_true", help="Persist per-stock signals/daily/trade CSV files.")
    parser.add_argument("--no-sql", action="store_true", help="Skip SQLite imports after the fast batch run.")
    parser.add_argument("--no-rl-experience", action="store_true", help="Skip rl_experiences refresh after SQLite import.")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--summary-output",
        default=str(PROCESSED_DATA_ROOT / "maintenance_logs" / "train_backtest_fast_summary.json"),
    )
    return parser.parse_args()


def command_text(cmd: list[str]) -> str:
    return " ".join(str(part) for part in cmd)


def run_step(name: str, cmd: list[str], *, cwd: Path) -> dict[str, Any]:
    print(f"\n[{name}] {command_text(cmd)}", flush=True)
    started = time.perf_counter()
    completed = subprocess.run(cmd, cwd=cwd)
    elapsed = time.perf_counter() - started
    result = {
        "name": name,
        "command": cmd,
        "exit_code": int(completed.returncode),
        "elapsed_seconds": round(elapsed, 3),
    }
    if completed.returncode != 0:
        raise subprocess.CalledProcessError(completed.returncode, cmd)
    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

    args = parse_args()
    from my_strategy.cli import require_legacy_command

    require_legacy_command()
    backtest_end = args.backtest_end or args.end
    run_context = create_run_context(
        task="train-models-backtest-fast",
        as_of_date=backtest_end,
        config=vars(args),
        data_version=f"{args.start}:{args.end}:{args.stocks}",
        seed=args.seed,
        run_id=args.run_id or None,
    )
    args.run_id = run_context.run_id

    train_cmd = [
        sys.executable,
        "-m",
        "my_strategy.cli",
        "train-models",
        "--stocks",
        args.stocks,
        "--start",
        args.start,
        "--end",
        args.end,
        "--train-end",
        args.train_end,
        "--valid-end",
        args.valid_end,
        "--run-id",
        args.run_id,
        "--seed",
        str(args.seed),
    ]
    if args.max_stocks:
        train_cmd += ["--max-stocks", str(args.max_stocks)]
    if args.model_prefix:
        train_cmd += ["--model-prefix", args.model_prefix]
    if args.skip_ml:
        train_cmd += ["--skip-ml"]
    if args.skip_dl:
        train_cmd += ["--skip-dl"]
    if args.no_update:
        train_cmd += ["--no-update"]
    if args.no_factor_cache:
        train_cmd += ["--no-factor-cache"]
    train_cmd += [
        "--dl-lookback",
        str(args.dl_lookback),
        "--dl-epochs",
        str(args.dl_epochs),
        "--dl-batch-size",
        str(args.dl_batch_size),
        "--dl-hidden-size",
        str(args.dl_hidden_size),
        "--dl-max-samples",
        str(args.dl_max_samples),
    ]

    backtest_cmd = [
        sys.executable,
        "-m",
        "my_strategy.cli",
        "backtest-batch",
        "--fast",
        "--workers",
        args.workers,
        "--executor",
        args.executor,
        "--stocks",
        args.stocks,
        "--start",
        args.backtest_start,
        "--end",
        backtest_end,
        "--output-root",
        args.output_root,
        "--top-chart-count",
        str(args.top_chart_count),
        "--run-id",
        args.run_id,
        "--seed",
        str(args.seed),
    ]
    if args.max_stocks:
        backtest_cmd += ["--max-stocks", str(args.max_stocks)]
    if args.no_factor_cache:
        backtest_cmd += ["--no-factor-cache"]
    if args.factor_cache:
        backtest_cmd += ["--factor-cache"]
    if args.force_factor_cache:
        backtest_cmd += ["--force-factor-cache"]
    if not args.save_daily:
        backtest_cmd += ["--no-save-daily"]
    if args.no_sql:
        backtest_cmd += ["--no-sql"]
    if args.no_rl_experience:
        backtest_cmd += ["--no-rl-experience"]

    started = time.perf_counter()
    steps: list[dict[str, Any]] = []
    status = "success"
    error = ""
    try:
        steps.append(run_step("train-models", train_cmd, cwd=PROJECT_ROOT))
        steps.append(run_step("backtest-batch-fast", backtest_cmd, cwd=PROJECT_ROOT))
    except subprocess.CalledProcessError as exc:
        status = "failed"
        error = f"{exc.cmd} exited with {exc.returncode}"
        raise
    finally:
        summary = {
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "status": status,
            "error": error,
            "run_context": run_context.to_dict(),
            "stocks": args.stocks,
            "max_stocks": args.max_stocks,
            "workers": args.workers,
            "executor": args.executor,
            "save_daily": bool(args.save_daily),
            "steps": steps,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
        report_path = run_context.subdir("reports") / "train_backtest_fast_summary.json"
        report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        output = Path(args.summary_output)
        if not output.is_absolute():
            output = PROJECT_ROOT / output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        run_context.write_metadata({"report_path": str(report_path), "summary_output": str(output), "status": status})
        print(f"\nSummary saved: {output}")


if __name__ == "__main__":
    main()
