#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Emit native/Docker parity diagnostics for the fast batch path."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.core.paths import DATA_ROOT, PROCESSED_DATA_ROOT, AI_AGENT_SCREEN_ROOT  # noqa: E402
from my_strategy.model_selector import best_model_name, refresh_best_models  # noqa: E402
from my_strategy.rl.registry import best_rl_model_name  # noqa: E402
from my_strategy.scripts.batch_multi_agent_backtest import (  # noqa: E402
    add_screen_scores,
    ensure_dirs,
    load_stock_name_map,
    prefetch_daily_by_stock,
    prepare_config,
    run_one,
)
from my_strategy.storage.access_layer import get_data_access  # noqa: E402
from my_strategy.storage.db_paths import processed_db_path, raw_db_path, storage_mode  # noqa: E402
from my_strategy.train_ml_model import resolve_stocks  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose native/Docker parity for KHQuant.")
    parser.add_argument("--stocks", default="000001.SZ,000002.SZ")
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-07-07")
    parser.add_argument("--max-stocks", type=int, default=2)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "my_strategy" / "configs" / "multi_agent_config.yaml"))
    parser.add_argument("--output", default="")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def build_batch_args(args: argparse.Namespace) -> SimpleNamespace:
    refresh_best_models()
    return SimpleNamespace(
        config=args.config,
        stocks=args.stocks,
        start=args.start,
        end=args.end,
        ml_model=best_model_name("ml"),
        dl_model=best_model_name("deep_learning"),
        rl_model=best_rl_model_name(),
        output_root=str(AI_AGENT_SCREEN_ROOT),
        run_id="parity-diagnostics",
        seed=42,
    )


def frame_digest(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return ""
    available = [col for col in columns if col in df.columns]
    payload = df[available].tail(32).copy()
    for col in payload.columns:
        if pd.api.types.is_datetime64_any_dtype(payload[col]):
            payload[col] = payload[col].dt.strftime("%Y-%m-%d")
    text = payload.to_json(orient="records", date_format="iso", force_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def env_report() -> dict[str, Any]:
    try:
        import sklearn  # type: ignore

        sklearn_version = sklearn.__version__
    except Exception:
        sklearn_version = ""
    try:
        import lightgbm  # type: ignore

        lightgbm_version = lightgbm.__version__
    except Exception:
        lightgbm_version = ""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "executable": sys.executable,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "sklearn": sklearn_version,
        "lightgbm": lightgbm_version,
        "project_root": str(PROJECT_ROOT),
        "data_root": str(DATA_ROOT),
        "processed_data_root": str(PROCESSED_DATA_ROOT),
        "storage_mode": storage_mode(),
        "raw_db": str(raw_db_path()),
        "processed_db": str(processed_db_path()),
    }


def row_diagnostics(row: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "fallback_score",
        "fallback_action",
        "agent_weighted_score",
        "agent_confidence_score",
        "fusion_score",
        "fusion_action",
        "fusion_target_weight",
        "entry_probability",
        "exit_probability",
        "risk_action",
        "ml_score",
        "ml_score_signal",
        "dl_score",
        "dl_score_signal",
        "prob_score",
        "prob_score_signal",
        "prob_confidence",
        "prob_action",
        "bayes_prob_up",
        "markov_state",
        "markov_next_state",
        "markov_state_prob",
        "rl_target_weight",
        "rl_confidence",
        "rl_action",
        "rl_model_name",
        "agent_score_breakdown",
        "rl_q_values",
    ]
    return {key: row.get(key, "") for key in keys if key in row}


def main() -> None:
    args = parse_args()
    stocks, stock_source = resolve_stocks(args.stocks, max_stocks=args.max_stocks or None)
    batch_args = build_batch_args(args)
    config = prepare_config(batch_args)  # type: ignore[arg-type]
    dirs = ensure_dirs(PROJECT_ROOT / batch_args.output_root)
    prefetched = prefetch_daily_by_stock(stocks, config)
    stock_names = load_stock_name_map()
    rows: list[dict[str, Any]] = []
    data: dict[str, Any] = {}
    failures: list[dict[str, str]] = []

    for stock in stocks:
        raw = prefetched.get(stock, pd.DataFrame())
        data[stock] = {
            "rows": int(len(raw)),
            "first_date": str(raw["date"].min().date()) if not raw.empty else "",
            "last_date": str(raw["date"].max().date()) if not raw.empty else "",
            "digest": frame_digest(raw, ["stock", "date", "open", "high", "low", "close", "volume", "amount"]),
        }
        try:
            row = run_one(
                stock,
                config,
                dirs,
                save_daily=False,
                raw_data=raw,
                stock_name=stock_names.get(stock, ""),
                persist_details=False,
            )
            rows.append(row)
        except Exception as exc:
            failures.append({"stock": stock, "error": str(exc)})

    ranking = add_screen_scores(pd.DataFrame(rows))
    diagnostics_by_stock = {str(row.get("stock", "")): row_diagnostics(row) for row in rows}
    result_rows = []
    for _, row in ranking.iterrows():
        result_rows.append(
            {
                "stock": row.get("stock", ""),
                "latest_action": row.get("latest_action", ""),
                "latest_score": round(float(row.get("latest_score", 0.0) or 0.0), 6),
                "screen_score": round(float(row.get("screen_score", 0.0) or 0.0), 6),
                "total_return": round(float(row.get("total_return", 0.0) or 0.0), 6),
                "annual_return": round(float(row.get("annual_return", 0.0) or 0.0), 6),
                "max_drawdown": round(float(row.get("max_drawdown", 0.0) or 0.0), 6),
                "sharpe_ratio": round(float(row.get("sharpe_ratio", 0.0) or 0.0), 6),
                "ml_score_signal": round(float(row.get("ml_score_signal", 0.0) or 0.0), 6),
                "dl_score_signal": round(float(row.get("dl_score_signal", 0.0) or 0.0), 6),
                "prob_score_signal": round(float(row.get("prob_score_signal", 0.0) or 0.0), 6),
                "diagnostics": diagnostics_by_stock.get(str(row.get("stock", "")), {}),
            }
        )

    payload = {
        "env": env_report(),
        "stocks": stocks,
        "stock_source": stock_source,
        "models": {
            "ml": batch_args.ml_model,
            "deep_learning": batch_args.dl_model,
            "rl": batch_args.rl_model,
        },
        "data": data,
        "results": result_rows,
        "failures": failures,
    }
    output = Path(args.output) if args.output else PROCESSED_DATA_ROOT / "maintenance_logs" / "parity_diagnostics.json"
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Parity diagnostics saved: {output}")
        print(json.dumps({"results": result_rows, "failures": failures}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
