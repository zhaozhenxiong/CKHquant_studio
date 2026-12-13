#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Benchmark local Python and Docker KHQuant workflows."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark KHQuant local and Docker runtimes.")
    parser.add_argument(
        "--mode",
        choices=["fast-screen", "batch", "batch-fast", "train-backtest-fast", "train-dataset"],
        default="fast-screen",
    )
    parser.add_argument("--end", default="", help="End date; empty means command default/latest.")
    parser.add_argument("--stocks", default="local")
    parser.add_argument("--max-stocks", type=int, default=100)
    parser.add_argument("--workers", default="auto")
    parser.add_argument("--executor", choices=["auto", "serial", "thread", "process"], default="auto")
    parser.add_argument("--no-factor-cache", action="store_true", help="disable training factor/model feature cache where supported")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--include-docker", action="store_true")
    parser.add_argument("--docker-compose", default="docker-compose.yml")
    parser.add_argument("--docker-compose-extra", default="docker-compose.fast.yml")
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--output", default="my_strategy/data/processed/maintenance_logs/runtime_benchmark.json")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def local_command(args: argparse.Namespace) -> list[str]:
    if args.mode == "train-dataset":
        cmd = [
            sys.executable,
            "-m",
            "my_strategy.cli",
            "benchmark-train-data",
            "--stocks",
            args.stocks,
            "--max-stocks",
            str(args.max_stocks),
            "--repeat",
            "1",
        ]
        if args.end:
            cmd += ["--end", args.end]
        if args.no_factor_cache:
            cmd += ["--no-factor-cache"]
        return cmd
    if args.mode == "fast-screen":
        cmd = [sys.executable, "-m", "my_strategy.cli", "screen-fast", "--stocks", args.stocks, "--top", "50"]
        if args.end:
            cmd += ["--end", args.end]
        return cmd
    if args.mode == "train-backtest-fast":
        cmd = [
            sys.executable,
            "-m",
            "my_strategy.cli",
            "train-backtest-fast",
            "--stocks",
            args.stocks,
            "--max-stocks",
            str(args.max_stocks),
            "--workers",
            args.workers,
            "--executor",
            args.executor,
            "--top-chart-count",
            "0",
            "--no-update",
        ]
        if args.end:
            cmd += ["--end", args.end, "--backtest-end", args.end]
        if args.no_factor_cache:
            cmd += ["--no-factor-cache"]
        return cmd
    command_name = "backtest-fast" if args.mode == "batch-fast" else "backtest-batch"
    cmd = [
        sys.executable,
        "-m",
        "my_strategy.cli",
        command_name,
        "--stocks",
        args.stocks,
        "--max-stocks",
        str(args.max_stocks),
        "--top-chart-count",
        "0",
    ]
    if args.mode == "batch-fast":
        cmd += ["--workers", args.workers, "--executor", args.executor, "--no-save-daily", "--no-sql"]
    else:
        cmd += ["--no-save-daily", "--no-sql"]
    if args.end:
        cmd += ["--end", args.end]
    return cmd


def docker_command(args: argparse.Namespace) -> list[str]:
    compose = ["docker", "compose", "-f", args.docker_compose]
    if args.docker_compose_extra:
        compose += ["-f", args.docker_compose_extra]
    if args.mode == "train-dataset":
        cmd = compose + [
            "run",
            "--rm",
            "khquant-runtime",
            "benchmark-train-data",
            "--stocks",
            args.stocks,
            "--max-stocks",
            str(args.max_stocks),
            "--repeat",
            "1",
        ]
        if args.end:
            cmd += ["--end", args.end]
        if args.no_factor_cache:
            cmd += ["--no-factor-cache"]
        return cmd
    if args.mode == "fast-screen":
        cmd = compose + ["run", "--rm", "khquant-runtime", "screen-fast", "--stocks", args.stocks, "--top", "50"]
        if args.end:
            cmd += ["--end", args.end]
        return cmd
    if args.mode == "train-backtest-fast":
        cmd = compose + [
            "run",
            "--rm",
            "khquant-runtime",
            "train-backtest-fast",
            "--stocks",
            args.stocks,
            "--max-stocks",
            str(args.max_stocks),
            "--workers",
            args.workers,
            "--executor",
            args.executor,
            "--top-chart-count",
            "0",
            "--no-update",
        ]
        if args.end:
            cmd += ["--end", args.end, "--backtest-end", args.end]
        if args.no_factor_cache:
            cmd += ["--no-factor-cache"]
        return cmd
    command_name = "backtest-fast" if args.mode == "batch-fast" else "backtest-batch"
    cmd = compose + [
        "run",
        "--rm",
        "khquant-runtime",
        command_name,
        "--stocks",
        args.stocks,
        "--max-stocks",
        str(args.max_stocks),
        "--top-chart-count",
        "0",
    ]
    if args.mode == "batch-fast":
        cmd += ["--workers", args.workers, "--executor", args.executor, "--no-save-daily", "--no-sql"]
    else:
        cmd += ["--no-save-daily", "--no-sql"]
    if args.end:
        cmd += ["--end", args.end]
    return cmd


def run_case(name: str, cmd: list[str], timeout: int) -> dict[str, object]:
    started = time.perf_counter()
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, timeout=timeout, capture_output=True, text=True, encoding="utf-8", errors="replace")
    elapsed = time.perf_counter() - started
    return {
        "name": name,
        "command": cmd,
        "exit_code": int(proc.returncode),
        "elapsed_seconds": round(elapsed, 3),
        "stdout_tail": proc.stdout[-4000:],
        "stderr_tail": proc.stderr[-4000:],
    }


def summarize_runs(runs: list[dict[str, object]]) -> dict[str, object]:
    measured = [run for run in runs if not run.get("warmup")]
    elapsed = [float(run["elapsed_seconds"]) for run in measured]
    if not elapsed:
        return {"runs": 0, "success": 0}
    return {
        "runs": len(measured),
        "success": sum(1 for run in measured if int(run.get("exit_code", 1)) == 0),
        "min_seconds": round(min(elapsed), 3),
        "max_seconds": round(max(elapsed), 3),
        "mean_seconds": round(statistics.mean(elapsed), 3),
        "median_seconds": round(statistics.median(elapsed), 3),
    }


def main() -> None:
    args = parse_args()
    cases = [("local-python", local_command(args))]
    if args.include_docker:
        cases.append(("docker", docker_command(args)))

    results = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": args.mode,
        "stocks": args.stocks,
        "max_stocks": args.max_stocks,
        "repeat": max(args.repeat, 1),
        "warmup": max(args.warmup, 0),
        "cases": [],
    }
    for name, cmd in cases:
        runs: list[dict[str, object]] = []
        for idx in range(max(args.warmup, 0)):
            run = run_case(name, cmd, args.timeout)
            run["iteration"] = idx + 1
            run["warmup"] = True
            runs.append(run)
        for idx in range(max(args.repeat, 1)):
            run = run_case(name, cmd, args.timeout)
            run["iteration"] = idx + 1
            run["warmup"] = False
            runs.append(run)
        results["cases"].append({"name": name, "command": cmd, "runs": runs, "summary": summarize_runs(runs)})  # type: ignore[index]

    out = Path(args.output)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        print(f"Benchmark saved: {out}")
        for item in results["cases"]:  # type: ignore[index]
            summary = item["summary"]
            print(
                f"{item['name']}: success={summary['success']}/{summary['runs']} "
                f"median={summary.get('median_seconds', 0)}s mean={summary.get('mean_seconds', 0)}s"
            )


if __name__ == "__main__":
    main()
