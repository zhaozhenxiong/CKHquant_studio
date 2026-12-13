#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build or refresh processed factor snapshots for high-throughput workloads."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.data_manager.factor_snapshot import (  # noqa: E402
    read_or_build_factor_snapshots,
    read_or_build_model_feature_snapshots,
)
from my_strategy.train_ml_model import resolve_stocks  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build KHQuant factor snapshots in processed SQLite.")
    parser.add_argument("--stocks", default="local")
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2026-07-07")
    parser.add_argument("--max-stocks", type=int, default=0)
    parser.add_argument("--volume-window", type=int, default=20)
    parser.add_argument("--no-features", action="store_true", help="Only build factor snapshots; skip model feature snapshots.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stocks, stock_source = resolve_stocks(args.stocks, max_stocks=args.max_stocks or None)
    if not stocks:
        raise RuntimeError("No stocks found for factor snapshot build")
    frame, summary = read_or_build_factor_snapshots(
        stocks,
        args.start,
        args.end,
        volume_window=args.volume_window,
        force=bool(args.force),
    )
    payload = {
        **summary,
        "stock_source": stock_source,
        "rows": int(len(frame)),
        "stocks": int(frame["stock"].nunique()) if not frame.empty else 0,
    }
    if not args.no_features:
        features, feature_summary = read_or_build_model_feature_snapshots(
            stocks,
            args.start,
            args.end,
            volume_window=args.volume_window,
            force=bool(args.force),
        )
        payload["feature_cache"] = {
            **feature_summary,
            "rows": int(len(features)),
            "stocks": int(features["stock"].nunique()) if not features.empty else 0,
        }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        feature_text = ""
        if "feature_cache" in payload:
            feature = payload["feature_cache"]
            feature_text = f" features={feature.get('stocks', 0)}/{feature.get('rows', 0)}"
        print(
            "Factor snapshots ready: "
            f"stocks={payload['stocks']} rows={payload['rows']} "
            f"version={payload['factor_version']} built={payload.get('built_stocks', 0)}"
            f"{feature_text}"
        )


if __name__ == "__main__":
    main()
