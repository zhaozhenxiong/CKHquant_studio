#!/usr/bin/env python
"""Run KHQuant strategy-level leakage and backtest acceptance checks."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.core.paths import AI_AGENT_SCREEN_ROOT, ARTIFACT_RUNS_ROOT  # noqa: E402
from my_strategy.ml.feature_builder import DEFAULT_FEATURE_COLUMNS  # noqa: E402
from my_strategy.validation.strategy_acceptance import (  # noqa: E402
    AcceptanceReport,
    audit_backtest_report,
    run_leakage_acceptance,
    write_acceptance_report,
)


DEFAULT_OUTPUT_ROOT = ARTIFACT_RUNS_ROOT


def _default_run_id(mode: str) -> str:
    return f"acceptance_{mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def _acceptance_output_path(run_id: str) -> Path:
    return DEFAULT_OUTPUT_ROOT / run_id / "validation" / "acceptance_report.json"


def _find_report_for_run(output_root: Path, run_id: str) -> Path:
    """Resolve the single-stock report by its embedded lineage, never by filename."""
    candidates = []
    for path in sorted(output_root.glob("reports/*_multi_agent_report.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            # An unreadable stale report cannot prove a matching run.
            continue
        if not isinstance(payload, dict):
            continue
        context = payload.get("run_context", {})
        if not isinstance(context, dict):
            continue
        ids = [item["run_id"] for item in (context, payload) if "run_id" in item]
        if run_id and ids and all(value == run_id for value in ids):
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError(f"No backtest report found for run {run_id} under {output_root / 'reports'}")
    if len(candidates) != 1:
        raise ValueError(f"Multiple reports match run {run_id}, specify --report-path: {candidates}")
    return candidates[0]


def _run_backtest(args: argparse.Namespace, run_id: str, output_root: Path) -> Path:
    cmd = [
        sys.executable,
        "my_strategy/run_multi_agent_backtest.py",
        "--stocks",
        args.stocks,
        "--start",
        args.start,
        "--end",
        args.end,
        "--run-id",
        run_id,
        "--output-root",
        str(output_root),
        "--no-auto-maintenance",
    ]
    if args.no_update:
        cmd.append("--no-update")
    if args.no_sql:
        cmd.append("--no-sql")
    if args.max_stocks:
        cmd += ["--max-stocks", str(args.max_stocks)]
    if args.no_train_if_many:
        cmd.append("--no-train-if-many")
    completed = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if completed.returncode != 0:
        raise RuntimeError(f"backtest command failed with exit code {completed.returncode}")
    return _find_report_for_run(output_root, run_id)


def _feature_columns(args: argparse.Namespace) -> list[str]:
    if args.feature_columns:
        return [item.strip() for item in args.feature_columns.split(",") if item.strip()]
    return list(DEFAULT_FEATURE_COLUMNS)


def _write_and_print(report: AcceptanceReport, output_path: Path) -> int:
    write_acceptance_report(report, output_path)
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    print(f"Acceptance report: {output_path}")
    return 0 if report.status == "success" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run KHQuant strategy acceptance checks.")
    parser.add_argument("--mode", choices=["leakage-only", "full-backtest"], default="leakage-only")
    parser.add_argument("--stocks", default="002436.SZ")
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-07-07")
    parser.add_argument("--train-end", default="2025-12-31")
    parser.add_argument("--valid-end", default="2026-06-30")
    parser.add_argument("--data-end", default="")
    parser.add_argument("--label-horizon-days", type=int, default=5)
    parser.add_argument("--feature-columns", default="")
    parser.add_argument("--feature-timing", type=Path, help="Actual run CSV with date, feature_available_at and label_end_at.")
    parser.add_argument("--execution-timing", type=Path, help="Actual ledger CSV with signal_time and execution_time.")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--output-root", default="")
    parser.add_argument("--report-path", default="")
    parser.add_argument("--max-stocks", type=int, default=0)
    parser.add_argument("--no-update", action="store_true")
    parser.add_argument("--no-sql", action="store_true")
    parser.add_argument("--no-train-if-many", action="store_true")
    parser.add_argument("--require-figures", action="store_true")
    parser.add_argument("--require-ledger", action="store_true")
    parser.add_argument("--fail-on-warning", action="store_true")
    parser.add_argument("--acceptance-report", default="")
    args = parser.parse_args()

    run_id = args.run_id or _default_run_id(args.mode.replace("-", "_"))
    data_end = args.data_end or args.end
    acceptance_path = Path(args.acceptance_report) if args.acceptance_report else _acceptance_output_path(run_id)

    if args.mode == "leakage-only":
        report = run_leakage_acceptance(
            run_id=run_id,
            feature_columns=_feature_columns(args),
            train_end=args.train_end,
            valid_end=args.valid_end,
            data_end=data_end,
            label_horizon_days=args.label_horizon_days,
            fail_on_warning=args.fail_on_warning,
            feature_timing_frame=pd.read_csv(args.feature_timing) if args.feature_timing else None,
            execution_timing_frame=pd.read_csv(args.execution_timing) if args.execution_timing else None,
        )
        report.artifacts.update({name: str(path.resolve()) for name, path in
                                 (("feature_timing", args.feature_timing), ("execution_timing", args.execution_timing))
                                 if path is not None})
        return _write_and_print(report, acceptance_path)

    output_root = Path(args.output_root).resolve() if args.output_root else AI_AGENT_SCREEN_ROOT
    report_path = Path(args.report_path) if args.report_path else _run_backtest(args, run_id, output_root)
    report = audit_backtest_report(
        report_path,
        run_id=run_id,
        require_figures=args.require_figures,
        require_ledger=args.require_ledger,
        fail_on_warning=args.fail_on_warning,
    )
    return _write_and_print(report, acceptance_path)


if __name__ == "__main__":
    raise SystemExit(main())
