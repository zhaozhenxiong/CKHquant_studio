#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run native DB-first and Docker-control validation tracks.

This script is intentionally host-side: the Docker track validates Compose,
governance, and optionally container execution from the same workstation that
owns the mounted data directories.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "my_strategy" / "artifacts" / "runs"


@dataclass
class StepResult:
    track: str
    name: str
    command: list[str]
    returncode: int
    status: str
    stdout_tail: str
    stderr_tail: str
    parsed_json: Any | None = None


def _tail(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[-limit:]


def run_step(
    *,
    track: str,
    name: str,
    command: list[str],
    env: dict[str, str] | None = None,
    output_limit: int = 6000,
    parse_json: bool = False,
) -> StepResult:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=merged_env,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    parsed: Any | None = None
    if parse_json and completed.stdout.strip():
        try:
            parsed = json.loads(completed.stdout)
        except Exception:
            parsed = None
    return StepResult(
        track=track,
        name=name,
        command=command,
        returncode=int(completed.returncode),
        status="success" if completed.returncode == 0 else "failed",
        stdout_tail=_tail(completed.stdout or "", output_limit),
        stderr_tail=_tail(completed.stderr or "", output_limit),
        parsed_json=parsed,
    )


def native_steps(args: argparse.Namespace, run_id: str) -> list[StepResult]:
    env = {"KHQUANT_STORAGE_MODE": "db"}
    results = [
        run_step(
            track="native-db",
            name="compileall",
            command=[sys.executable, "-m", "compileall", "-q", "my_strategy"],
            output_limit=args.output_limit,
        ),
        run_step(
            track="native-db",
            name="db-first-verify",
            command=[
                sys.executable,
                "my_strategy/scripts/migrate_db_first_storage.py",
                "--verify-db-first",
                "--cleanup-dry-run",
                "--sample-stock",
                args.stock,
            ],
            env=env,
            output_limit=args.output_limit,
            parse_json=True,
        ),
        run_step(
            track="native-db",
            name="leakage-acceptance",
            command=[
                sys.executable,
                "my_strategy/scripts/strategy_acceptance.py",
                "--mode",
                "leakage-only",
                "--stocks",
                args.stock,
                "--end",
                args.end,
                "--run-id",
                f"{run_id}-leakage",
                "--no-update",
                "--no-sql",
            ],
            env=env,
            output_limit=args.output_limit,
        ),
    ]
    if not args.skip_backtest:
        results.append(
            run_step(
                track="native-db",
                name="single-stock-backtest",
                command=[
                    sys.executable,
                    "my_strategy/run_multi_agent_backtest.py",
                    "--stocks",
                    args.stock,
                    "--start",
                    args.start,
                    "--end",
                    args.end,
                    "--run-id",
                    f"{run_id}-native-db",
                    "--no-update",
                    "--no-auto-maintenance",
                    "--top-chart-count",
                    "0",
                ],
                env=env,
                output_limit=args.output_limit,
            )
        )
    return results


def docker_steps(args: argparse.Namespace) -> list[StepResult]:
    registry_env = {"KHQUANT_IMAGE": args.registry_image}
    steps = [
        ("docker-control", "governance", [sys.executable, "docker/governance-check.py"], None),
        ("docker-control", "acceptance", [sys.executable, "docker/acceptance-check.py"], None),
        ("docker-control", "compose-warehouse-test", ["docker", "compose", "--profile", "warehouse", "--profile", "test", "config", "--quiet"], None),
        (
            "docker-control",
            "compose-registry",
            [
                "docker",
                "compose",
                "-f",
                "docker-compose.yml",
                "-f",
                "docker-compose.registry.yml",
                "--profile",
                "warehouse",
                "--profile",
                "test",
                "config",
                "--quiet",
            ],
            registry_env,
        ),
        (
            "docker-control",
            "compose-gpu",
            [
                "docker",
                "compose",
                "-f",
                "docker-compose.yml",
                "-f",
                "docker-compose.gpu.yml",
                "--profile",
                "warehouse",
                "--profile",
                "test",
                "config",
                "--quiet",
            ],
            None,
        ),
        ("docker-control", "compose-services", ["docker", "compose", "--profile", "warehouse", "--profile", "test", "config", "--services"], None),
    ]
    results = [
        run_step(track=track, name=name, command=command, env=env, output_limit=args.output_limit)
        for track, name, command, env in steps
    ]
    if args.docker_run:
        results.append(
            run_step(
                track="docker-runtime",
                name="container-db-first-verify",
                command=["docker", "compose", "--profile", "warehouse", "run", "--rm", "khquant-db-first-verify"],
                output_limit=args.output_limit,
                parse_json=True,
            )
        )
        if not args.skip_backtest:
            results.append(
                run_step(
                    track="docker-runtime",
                    name="container-single-stock-backtest",
                    command=[
                        "docker",
                        "compose",
                        "run",
                        "--rm",
                        "khquant-cli",
                        "backtest",
                        "--stocks",
                        args.stock,
                        "--start",
                        args.start,
                        "--end",
                        args.end,
                        "--no-update",
                        "--no-auto-maintenance",
                        "--top-chart-count",
                        "0",
                    ],
                    output_limit=args.output_limit,
                )
            )
    if args.docker_smoke:
        results.append(
            run_step(
                track="docker-runtime",
                name="docker-smoke",
                command=[sys.executable, "docker/acceptance-check.py", "--docker-smoke"],
                output_limit=args.output_limit,
            )
        )
    return results


def summarize(results: list[StepResult], run_id: str, args: argparse.Namespace) -> dict[str, Any]:
    native = [item for item in results if item.track == "native-db"]
    docker = [item for item in results if item.track.startswith("docker")]
    db_payload = next((item.parsed_json for item in native if item.name == "db-first-verify" and item.parsed_json), {})
    verify = db_payload.get("verify_db_first", {}) if isinstance(db_payload, dict) else {}
    cleanup = db_payload.get("cleanup_dry_run", {}) if isinstance(db_payload, dict) else {}
    services = next((item.stdout_tail for item in docker if item.name == "compose-services"), "")
    return {
        "run_id": run_id,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": "success" if all(item.returncode == 0 for item in results) else "failed",
        "stock": args.stock,
        "start": args.start,
        "end": args.end,
        "tracks": {
            "native_db": {
                "status": "success" if all(item.returncode == 0 for item in native) else "failed",
                "steps": [item.name for item in native],
                "sample_stock_rows": verify.get("sample_stock_rows"),
                "sample_stock_last_date": verify.get("sample_stock_last_date"),
                "ml_model_name": verify.get("ml_model_name"),
                "dl_model_name": verify.get("dl_model_name"),
                "rl_model_name": verify.get("rl_model_name"),
                "model_file_candidate_count": cleanup.get("model_file_candidate_count"),
                "raw_parquet_candidate_count": cleanup.get("raw_parquet_candidate_count"),
            },
            "docker": {
                "status": "success" if all(item.returncode == 0 for item in docker) else "failed",
                "steps": [item.name for item in docker],
                "services": [line.strip() for line in services.splitlines() if line.strip()],
                "docker_run": bool(args.docker_run),
                "docker_smoke": bool(args.docker_smoke),
            },
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run KHQuant native DB-first and Docker dual-track validation.")
    parser.add_argument("--stock", default="002436.SZ")
    parser.add_argument("--start", default="2026-06-01")
    parser.add_argument("--end", default="2026-07-14")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--output-limit", type=int, default=6000)
    parser.add_argument("--skip-backtest", action="store_true")
    parser.add_argument("--docker-run", action="store_true", help="also run container DB-first verification/backtest")
    parser.add_argument("--docker-smoke", action="store_true", help="also build and run full Docker smoke acceptance")
    parser.add_argument("--registry-image", default="ghcr.io/example/khquant:test")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_id = args.run_id or f"dual_track_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = Path(args.output_root) / run_id / "validation"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = native_steps(args, run_id)
    results.extend(docker_steps(args))
    summary = summarize(results, run_id, args)
    report = {
        **summary,
        "results": [asdict(item) for item in results],
    }
    report_path = output_dir / "dual_track_validation_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(f"Dual-track validation report: {report_path}")
    return 0 if summary["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
