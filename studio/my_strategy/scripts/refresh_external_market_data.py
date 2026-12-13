#!/usr/bin/env python
"""Refresh local global-index history used by MarketSentimentAgent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.data_manager.config import load_data_config
from my_strategy.data_manager.external_market import ExternalMarketCache, ExternalRefreshResult, configured_instruments
from my_strategy.research_workbench.market_update import UpdateInProgress, update_lock


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh external market history for the sentiment agent.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "my_strategy" / "configs" / "multi_agent_config.yaml"))
    parser.add_argument("--instrument", action="append", default=[], help="Optional configured instrument id; repeatable.")
    parser.add_argument("--include-benchmark", action="store_true", help="Also refresh the CSI 300 training label cache.")
    parser.add_argument("--benchmark-only", action="store_true", help="Refresh only the CSI 300 training label cache.")
    args = parser.parse_args()

    if args.benchmark_only:
        args.include_benchmark = True

    import yaml

    strategy_config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    instruments = [] if args.benchmark_only else configured_instruments(strategy_config)
    if args.instrument:
        selected = set(args.instrument)
        instruments = [item for item in instruments if str(item["id"]) in selected]
        if not instruments:
            raise SystemExit("no configured instruments selected")
    try:
        with update_lock():
            cache = ExternalMarketCache(load_data_config())
            results = cache.refresh(instruments)
            if args.include_benchmark:
                results.append(cache.refresh_training_benchmark(strategy_config.get("external_sentiment", {}).get("training_benchmark")))
    except UpdateInProgress as error:
        results = [ExternalRefreshResult("external_market", "", "failed", error=str(error))]
    payload = {"success": sum(item.status == "success" for item in results), "failed": sum(item.status != "success" for item in results), "results": [item.__dict__ for item in results]}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    raise SystemExit(2 if payload["failed"] else 0)


if __name__ == "__main__":
    main()
