#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Plan a dry-run migration from legacy ai_agent_screen CSV files to datasets.

This planner is read-only. It does not write Parquet, mutate SQLite, archive,
move, delete, or vacuum any data.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.storage.screen_dataset import (  # noqa: E402
    DEFAULT_SCREEN_ROOT,
    infer_as_of_date,
    infer_run_id,
    safe_part,
    symbol_bucket,
)


@dataclass
class SourceGroup:
    dataset_type: str
    source_pattern: str
    file_count: int
    size_bytes: int
    estimated_rows: int
    sample_columns: list[str]
    output_hint: str
    recommendation: str


def format_bytes(value: int) -> str:
    amount = float(value)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if amount < 1024 or unit == "TB":
            return f"{amount:.2f} {unit}" if unit != "B" else f"{int(amount)} B"
        amount /= 1024
    return f"{amount:.2f} TB"


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def csv_info(paths: list[Path], max_sample_files: int = 8) -> tuple[int, list[str]]:
    """Estimate rows without reading whole large CSV files."""
    if not paths:
        return 0, []
    columns: list[str] = []
    row_density_samples: list[float] = []
    for path in paths[:max_sample_files]:
        try:
            preview = pd.read_csv(path, nrows=0)
            if not columns:
                columns = [str(col) for col in preview.columns]
        except Exception:
            continue
        size = path.stat().st_size
        if size <= 0:
            continue
        sample_size = min(size, 1024 * 1024)
        try:
            with path.open("rb") as handle:
                sample = handle.read(sample_size)
        except OSError:
            continue
        line_count = max(sample.count(b"\n") - 1, 0)
        if line_count > 0 and sample_size > 0:
            row_density_samples.append(line_count / sample_size)
    if not row_density_samples:
        return 0, columns
    avg_rows_per_byte = sum(row_density_samples) / len(row_density_samples)
    estimated_rows = int(sum(path.stat().st_size for path in paths if path.exists()) * avg_rows_per_byte)
    return max(estimated_rows, 0), columns


def path_size(paths: list[Path]) -> int:
    total = 0
    for path in paths:
        try:
            total += path.stat().st_size
        except OSError:
            continue
    return total


def source_group(
    *,
    root: Path,
    dataset_type: str,
    pattern_label: str,
    paths: list[Path],
    run_id: str,
    as_of_date: str,
    recommendation: str,
) -> SourceGroup:
    rows, columns = csv_info(paths)
    if dataset_type in {"signals", "daily_ledger", "trades"}:
        buckets = sorted({symbol_bucket(stock_from_path(path)) for path in paths})
        output_hint = (
            f"datasets/partitions/{dataset_type}/run_id={safe_part(run_id)}/"
            f"symbol_bucket=<{len(buckets) or 1} buckets>/part-*.parquet"
        )
    else:
        output_hint = (
            f"datasets/partitions/{dataset_type}/as_of_date={safe_part(as_of_date)}/"
            f"run_id={safe_part(run_id)}/data.parquet"
        )
    return SourceGroup(
        dataset_type=dataset_type,
        source_pattern=pattern_label,
        file_count=len(paths),
        size_bytes=path_size(paths),
        estimated_rows=rows,
        sample_columns=columns[:80],
        output_hint=output_hint,
        recommendation=recommendation,
    )


def stock_from_path(path: Path) -> str:
    name = path.name
    match = re.search(r"(\d{6})_(SZ|SH|BJ)", name, flags=re.IGNORECASE)
    if not match:
        return path.stem
    return f"{match.group(1)}.{match.group(2).upper()}"


def parquet_engine_status() -> dict[str, Any]:
    engines = {
        "pyarrow": importlib.util.find_spec("pyarrow") is not None,
        "fastparquet": importlib.util.find_spec("fastparquet") is not None,
    }
    return {
        "available": any(engines.values()),
        "engines": engines,
        "recommendation": "ok" if any(engines.values()) else "install pyarrow or fastparquet before execute-mode dataset materialization",
    }


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.screen_root)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    summary = read_json(root / "reports" / "summary.json")
    run_id = args.run_id or infer_run_id(root, summary)
    as_of_date = args.as_of_date or infer_as_of_date(summary)

    specs = [
        (
            "ranking",
            "reports/ranking.csv",
            [root / "reports" / "ranking.csv"],
            "summary dataset; write one compact Parquet file and keep CSV only as legacy export",
        ),
        (
            "buy_candidates",
            "reports/buy_candidates.csv",
            [root / "reports" / "buy_candidates.csv"],
            "summary dataset; keep hot/current copy for daily recommendation workflow",
        ),
        (
            "failures",
            "reports/failures.csv",
            [root / "reports" / "failures.csv"],
            "summary dataset; retain for audit while avoiding repeated CSV copies",
        ),
        (
            "signals",
            "signals/*_signals.csv + signals/*_multi_agent_signals.csv",
            sorted((root / "signals").glob("*_signals.csv")) + sorted((root / "signals").glob("*_multi_agent_signals.csv")),
            "detail dataset; keep only latest 1-3 full detail runs online",
        ),
        (
            "daily_ledger",
            "daily/*_daily.csv + signals/*_multi_agent_daily.csv",
            sorted((root / "daily").glob("*_daily.csv")) + sorted((root / "signals").glob("*_multi_agent_daily.csv")),
            "detail dataset; use partitioned Parquet instead of thousands of small CSV files",
        ),
        (
            "trades",
            "trades/*_trades.csv + signals/*_multi_agent_trades.csv",
            sorted((root / "trades").glob("*_trades.csv")) + sorted((root / "signals").glob("*_multi_agent_trades.csv")),
            "detail dataset; durable enough for audit but can stay smaller than daily/signals",
        ),
    ]

    groups = [
        source_group(
            root=root,
            dataset_type=dataset_type,
            pattern_label=pattern,
            paths=[path for path in paths if path.exists()],
            run_id=run_id,
            as_of_date=as_of_date,
            recommendation=recommendation,
        )
        for dataset_type, pattern, paths, recommendation in specs
    ]

    return {
        "mode": "dry_run",
        "writes_data": False,
        "screen_root": str(root),
        "run_id": run_id,
        "as_of_date": as_of_date,
        "parquet_engine": parquet_engine_status(),
        "groups": [asdict(group) for group in groups],
        "target_catalog": str(root / "ai_agent_screen.db"),
        "target_dataset_root": str(root / "datasets"),
        "next_steps": [
            "review row/file counts and schema samples",
            "create SQLite snapshot before any execute-mode catalog updates",
            "materialize summary datasets first: ranking, buy_candidates, failures",
            "materialize detail datasets only for selected run_id after row-count validation",
            "switch readers to ScreenDatasetLibrary before removing legacy CSV copies",
        ],
    }


def print_summary(plan: dict[str, Any]) -> None:
    print("AI-Agent screen dataset migration dry-run")
    print(f"root={plan['screen_root']}")
    print(f"run_id={plan['run_id']} as_of_date={plan['as_of_date']}")
    engine = plan["parquet_engine"]
    print(f"parquet_engine_available={engine['available']} {engine['engines']}")
    for group in plan["groups"]:
        print(
            f"- {group['dataset_type']}: files={group['file_count']}, "
            f"size={format_bytes(group['size_bytes'])}, est_rows={group['estimated_rows']:,}"
        )
        print(f"  -> {group['output_hint']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plan legacy ai_agent_screen CSV to dataset-library migration.")
    parser.add_argument("--screen-root", default=str(DEFAULT_SCREEN_ROOT))
    parser.add_argument("--run-id", default="")
    parser.add_argument("--as-of-date", default="")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    plan = build_plan(args)
    print_summary(plan)
    if args.json:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
