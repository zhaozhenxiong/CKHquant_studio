#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run a safe KHQuant implementation preflight and optional rollout."""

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
    parser = argparse.ArgumentParser(description="Run KHQuant implementation preflight/rollout steps.")
    parser.add_argument("--stocks", default="000001.SZ,000002.SZ")
    parser.add_argument("--max-stocks", type=int, default=10)
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-07-07")
    parser.add_argument("--train-start", default="2021-01-01")
    parser.add_argument("--train-end", default="2024-12-31")
    parser.add_argument("--valid-end", default="2025-12-31")
    parser.add_argument("--workers", default="auto")
    parser.add_argument("--executor", choices=["auto", "serial", "thread", "process"], default="auto")
    parser.add_argument("--benchmark-repeat", type=int, default=1)
    parser.add_argument("--top-chart-count", type=int, default=0)
    parser.add_argument("--output-root", default=str(PROCESSED_DATA_ROOT / "ai_agent_screen"))
    parser.add_argument("--summary-output", default=str(PROCESSED_DATA_ROOT / "maintenance_logs" / "implementation_run_summary.json"))
    parser.add_argument("--run-id", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", action="store_true", help="run train-backtest-fast; default preflight avoids replacing final models")
    parser.add_argument("--skip-backtest", action="store_true")
    parser.add_argument("--skip-acceptance", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--skip-verify-db", action="store_true")
    parser.add_argument("--include-docker", action="store_true", help="also run docker compose doctor when daemon is available")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def command_text(cmd: list[str]) -> str:
    return " ".join(str(part) for part in cmd)


def run_step(name: str, cmd: list[str], *, required: bool, timeout: int | None = None) -> dict[str, Any]:
    print(f"\n[{name}] {command_text(cmd)}", flush=True)
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            timeout=timeout,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        exit_code = int(proc.returncode)
        stdout_tail = proc.stdout[-3000:]
        stderr_tail = proc.stderr[-3000:]
        error = ""
    except subprocess.TimeoutExpired as exc:
        exit_code = 124
        stdout_tail = (exc.stdout or "")[-3000:] if isinstance(exc.stdout, str) else ""
        stderr_tail = (exc.stderr or "")[-3000:] if isinstance(exc.stderr, str) else ""
        error = f"timeout after {timeout}s"
    elapsed = time.perf_counter() - started
    result = {
        "name": name,
        "command": cmd,
        "required": required,
        "exit_code": exit_code,
        "elapsed_seconds": round(elapsed, 3),
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
        "error": error,
    }
    print(f"[{name}] exit={exit_code} elapsed={elapsed:.2f}s", flush=True)
    return result


def build_steps(args: argparse.Namespace) -> list[tuple[str, list[str], bool, int | None]]:
    py = sys.executable
    steps: list[tuple[str, list[str], bool, int | None]] = [
        (
            "runtime-doctor",
            [py, "-m", "my_strategy.cli", "doctor", "--expect-native", "--check-write", "--strict"],
            True,
            120,
        )
    ]
    if args.include_docker:
        steps.append(
            (
                "docker-doctor",
                ["docker", "compose", "--profile", "test", "run", "--rm", "khquant-doctor"],
                False,
                240,
            )
        )
    if not args.skip_verify_db:
        steps.append(("verify-db", [py, "-m", "my_strategy.cli", "verify-db"], True, 300))
    if not args.skip_benchmark:
        steps.append(
            (
                "benchmark-train-data",
                [
                    py,
                    "-m",
                    "my_strategy.cli",
                    "benchmark-train-data",
                    "--stocks",
                    args.stocks,
                    "--max-stocks",
                    str(args.max_stocks),
                    "--start",
                    args.train_start,
                    "--end",
                    args.end,
                    "--repeat",
                    str(args.benchmark_repeat),
                ],
                True,
                600,
            )
        )
    if not args.skip_acceptance:
        steps.append(
            (
                "leakage-acceptance",
                [
                    py,
                    "my_strategy/scripts/strategy_acceptance.py",
                    "--mode",
                    "leakage-only",
                    "--stocks",
                    args.stocks,
                    "--start",
                    args.start,
                    "--end",
                    args.end,
                    "--no-update",
                    "--no-sql",
                ],
                True,
                600,
            )
        )
    if args.train:
        steps.append(
            (
                "train-backtest-fast",
                [
                    py,
                    "-m",
                    "my_strategy.cli",
                    "train-backtest-fast",
                    "--stocks",
                    args.stocks,
                    "--max-stocks",
                    str(args.max_stocks),
                    "--start",
                    args.train_start,
                    "--end",
                    args.end,
                    "--train-end",
                    args.train_end,
                    "--valid-end",
                    args.valid_end,
                    "--backtest-start",
                    args.start,
                    "--backtest-end",
                    args.end,
                    "--workers",
                    args.workers,
                    "--executor",
                    args.executor,
                    "--top-chart-count",
                    str(args.top_chart_count),
                    "--output-root",
                    args.output_root,
                    "--no-update",
                    "--no-sql",
                    "--run-id",
                    args.run_id,
                    "--seed",
                    str(args.seed),
                ],
                True,
                None,
            )
        )
    elif not args.skip_backtest:
        steps.append(
            (
                "backtest-fast",
                [
                    py,
                    "-m",
                    "my_strategy.cli",
                    "backtest-fast",
                    "--stocks",
                    args.stocks,
                    "--max-stocks",
                    str(args.max_stocks),
                    "--start",
                    args.start,
                    "--end",
                    args.end,
                    "--workers",
                    args.workers,
                    "--executor",
                    args.executor,
                    "--top-chart-count",
                    str(args.top_chart_count),
                    "--output-root",
                    args.output_root,
                    "--no-save-daily",
                    "--no-sql",
                    "--run-id",
                    args.run_id,
                    "--seed",
                    str(args.seed),
                ],
                True,
                1200,
            )
        )
    return steps


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

    args = parse_args()
    run_context = create_run_context(
        task="implementation-run",
        as_of_date=args.end,
        config=vars(args),
        data_version=f"{args.train_start}:{args.end}:{args.stocks}",
        seed=args.seed,
        run_id=args.run_id or None,
    )
    args.run_id = run_context.run_id

    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    status = "success"
    for name, cmd, required, timeout in build_steps(args):
        result = run_step(name, cmd, required=required, timeout=timeout)
        results.append(result)
        if result["exit_code"] != 0 and required:
            status = "failed"
            if not args.continue_on_error:
                break
        elif result["exit_code"] != 0 and status == "success":
            status = "partial"

    summary = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": status,
        "mode": "train-rollout" if args.train else "preflight",
        "run_context": run_context.to_dict(),
        "stocks": args.stocks,
        "max_stocks": args.max_stocks,
        "start": args.start,
        "end": args.end,
        "train_enabled": bool(args.train),
        "steps": results,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    report_path = run_context.subdir("reports") / "implementation_run_summary.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    output = Path(args.summary_output)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    run_context.write_metadata({"report_path": str(report_path), "summary_output": str(output), "status": status})

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"\nImplementation summary saved: {output}")
        print(json.dumps({"status": status, "mode": summary["mode"], "elapsed_seconds": summary["elapsed_seconds"]}, ensure_ascii=False, indent=2))
    return 1 if status == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
