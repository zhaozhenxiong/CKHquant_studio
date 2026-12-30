#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fast DB-first market screen for daily candidate discovery.

This is a vectorized market snapshot. It is intentionally lighter than the
full multi-agent backtest and is meant for daily broad-market scanning.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
import sqlite3
import sys
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.storage.access_layer import get_data_access  # noqa: E402
from my_strategy.storage.db_paths import raw_db_path  # noqa: E402
from my_strategy.core.paths import AI_AGENT_SCREEN_ROOT  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a fast DB-first market screen.")
    parser.add_argument("--end", default="", help="Screen date; defaults to latest date in raw SQLite.")
    parser.add_argument("--stocks", default="local", help="local/all or comma-separated stock codes.")
    parser.add_argument("--top", type=int, default=50)
    parser.add_argument("--min-vol-ratio", type=float, default=1.2)
    parser.add_argument("--min-ret1", type=float, default=0.0)
    parser.add_argument("--min-ret5", type=float, default=0.0)
    parser.add_argument("--max-ret1", type=float, default=0.095, help="Avoid limit-up chase by default.")
    parser.add_argument("--output-root", default=str(AI_AGENT_SCREEN_ROOT))
    parser.add_argument("--run-id", default="", help="Optional run id for artifact records.")
    parser.add_argument("--no-artifact-db", action="store_true")
    parser.add_argument("--json", action="store_true", help="Print JSON summary.")
    return parser.parse_args()


def _stock_filter_sql(stocks_arg: str) -> tuple[str, list[str]]:
    token = stocks_arg.strip().lower()
    if token in {"", "local", "all", "local_all", "db", "*"}:
        return "", []
    stocks = [item.strip() for item in stocks_arg.split(",") if item.strip()]
    if not stocks:
        return "", []
    placeholders = ",".join("?" for _ in stocks)
    return f" AND stock IN ({placeholders})", stocks


def latest_date(conn: sqlite3.Connection) -> str:
    row = conn.execute("SELECT MAX(date) FROM stock_daily_normalized").fetchone()
    value = row[0] if row else None
    if not value:
        raise RuntimeError("raw SQLite has no stock_daily_normalized rows")
    return str(value)


def load_snapshot(conn: sqlite3.Connection, *, end_date: str, stocks_arg: str) -> pd.DataFrame:
    stock_clause, params = _stock_filter_sql(stocks_arg)
    sql = f"""
    WITH ranked AS (
      SELECT
        stock,
        date,
        open,
        high,
        low,
        close,
        volume,
        amount,
        turnover,
        pct_chg,
        LAG(close, 1) OVER(PARTITION BY stock ORDER BY date) AS prev_close,
        LAG(volume, 1) OVER(PARTITION BY stock ORDER BY date) AS prev_volume,
        AVG(volume) OVER(PARTITION BY stock ORDER BY date ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS avg20_volume,
        LAG(close, 5) OVER(PARTITION BY stock ORDER BY date) AS close_5,
        LAG(close, 20) OVER(PARTITION BY stock ORDER BY date) AS close_20
      FROM stock_daily_normalized
      WHERE date <= ? {stock_clause}
    )
    SELECT
      stock,
      date,
      open,
      high,
      low,
      close,
      volume,
      amount,
      turnover,
      pct_chg,
      prev_close,
      prev_volume,
      avg20_volume,
      close_5,
      close_20,
      CASE WHEN prev_close > 0 THEN close / prev_close - 1 END AS ret1,
      CASE WHEN close_5 > 0 THEN close / close_5 - 1 END AS ret5,
      CASE WHEN close_20 > 0 THEN close / close_20 - 1 END AS ret20,
      CASE WHEN avg20_volume > 0 THEN volume / avg20_volume END AS vol_ratio20,
      CASE WHEN high > low THEN (close - low) / (high - low) END AS close_pos
    FROM ranked
    WHERE date = ?
    ORDER BY stock
    """
    query_params = [end_date, *params, end_date]
    df = pd.read_sql_query(sql, conn, params=query_params)
    for col in ["ret1", "ret5", "ret20", "vol_ratio20", "close_pos", "turnover", "amount", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def score_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    for col in ["ret1", "ret5", "ret20", "vol_ratio20", "close_pos"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    out["momentum_score"] = (
        2.0 * out["ret1"].clip(-0.1, 0.1)
        + 0.7 * out["ret5"].clip(-0.2, 0.3)
        + 0.35 * out["ret20"].clip(-0.3, 0.5)
    )
    out["volume_score"] = (out["vol_ratio20"].clip(0, 12) / 12.0) * 0.55
    out["close_strength_score"] = out["close_pos"].clip(0, 1) * 0.20
    out["reversal_penalty"] = (out["close_pos"] < 0.25).astype(float) * 0.20
    out["fast_screen_score"] = (
        out["momentum_score"] + out["volume_score"] + out["close_strength_score"] - out["reversal_penalty"]
    )
    out["signal"] = "watch"
    out.loc[
        (out["ret1"] > 0)
        & (out["ret5"] > 0)
        & (out["vol_ratio20"] >= 1.2)
        & (out["close_pos"] >= 0.5),
        "signal",
    ] = "strong_watch"
    out.loc[
        (out["ret1"] > 0.03)
        & (out["ret5"] > 0)
        & (out["vol_ratio20"] >= 2.0)
        & (out["close_pos"] >= 0.65),
        "signal",
    ] = "candidate"
    out.sort_values(["fast_screen_score", "ret1", "vol_ratio20"], ascending=False, inplace=True)
    out["rank"] = range(1, len(out) + 1)
    out["reason"] = out.apply(_reason, axis=1)
    return out


def _reason(row: pd.Series) -> str:
    parts = []
    if float(row.get("ret1", 0.0)) > 0:
        parts.append("up_today")
    if float(row.get("ret5", 0.0)) > 0:
        parts.append("five_day_momentum")
    if float(row.get("vol_ratio20", 0.0)) >= 2:
        parts.append("high_volume")
    if float(row.get("close_pos", 0.0)) >= 0.7:
        parts.append("strong_close")
    if float(row.get("ret1", 0.0)) >= 0.09:
        parts.append("limit_like_risk")
    return ",".join(parts) or "neutral"


def summarize(df: pd.DataFrame, *, end_date: str, candidates: pd.DataFrame) -> dict[str, Any]:
    ret1 = pd.to_numeric(df.get("ret1", pd.Series(dtype=float)), errors="coerce")
    vol = pd.to_numeric(df.get("vol_ratio20", pd.Series(dtype=float)), errors="coerce")
    return {
        "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "end_date": end_date,
        "rows": int(len(df)),
        "up": int((ret1 > 0).sum()),
        "down": int((ret1 < 0).sum()),
        "flat": int((ret1 == 0).sum()),
        "median_ret1": float(ret1.median()) if len(ret1) else 0.0,
        "mean_ret1": float(ret1.mean()) if len(ret1) else 0.0,
        "ret1_gt_3pct": int((ret1 >= 0.03).sum()),
        "ret1_lt_minus3pct": int((ret1 <= -0.03).sum()),
        "limit_like_up_9pct": int((ret1 >= 0.09).sum()),
        "limit_like_down_9pct": int((ret1 <= -0.09).sum()),
        "median_vol_ratio20": float(vol.median()) if len(vol) else 0.0,
        "high_volume_gt2x": int((vol >= 2).sum()),
        "candidate_count": int(len(candidates)),
    }


def main() -> None:
    args = parse_args()
    from my_strategy.cli import require_legacy_command

    require_legacy_command()
    db_path = raw_db_path()
    if not db_path.exists():
        raise FileNotFoundError(f"raw SQLite not found: {db_path}")

    with sqlite3.connect(db_path) as conn:
        end_date = args.end or latest_date(conn)
        snapshot = load_snapshot(conn, end_date=end_date, stocks_arg=args.stocks)

    ranking = score_snapshot(snapshot)
    candidates = ranking[
        (ranking["signal"].isin(["candidate", "strong_watch"]))
        & (ranking["ret1"] >= args.min_ret1)
        & (ranking["ret5"] >= args.min_ret5)
        & (ranking["ret1"] <= args.max_ret1)
        & (ranking["vol_ratio20"] >= args.min_vol_ratio)
    ].copy()
    candidates["candidate_rank"] = range(1, len(candidates) + 1)
    top_candidates = candidates.head(args.top).copy()
    summary = summarize(ranking, end_date=end_date, candidates=top_candidates)
    summary.update(
        {
            "raw_db": str(db_path),
            "stocks": args.stocks,
            "top": args.top,
        }
    )

    root = Path(args.output_root)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    ranking_path = reports / "fast_market_ranking.csv"
    candidates_path = reports / "fast_market_candidates.csv"
    summary_path = reports / "fast_market_summary.json"
    ranking.to_csv(ranking_path, index=False, encoding="utf-8-sig")
    top_candidates.to_csv(candidates_path, index=False, encoding="utf-8-sig")
    summary["ranking_file"] = str(ranking_path)
    summary["candidates_file"] = str(candidates_path)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.no_artifact_db:
        storage = get_data_access()
        artifact_key = args.run_id or f"fast_market_screen_{end_date.replace('-', '')}"
        metadata = {"run_id": args.run_id, "end_date": end_date, "output_root": str(root)}
        storage.put_dataframe_csv_artifact("screen_summary", f"{artifact_key}:fast_ranking", ranking, metadata=metadata)
        storage.put_dataframe_csv_artifact("screen_summary", f"{artifact_key}:fast_candidates", top_candidates, metadata=metadata)
        storage.put_json_artifact("screen_summary", f"{artifact_key}:fast_summary", summary, metadata=metadata)

    if args.json:
        payload = {
            "summary": summary,
            "top_candidates": top_candidates.head(args.top).to_dict("records"),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    else:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if not top_candidates.empty:
            cols = [
                "candidate_rank",
                "stock",
                "signal",
                "fast_screen_score",
                "ret1",
                "ret5",
                "ret20",
                "vol_ratio20",
                "close_pos",
                "reason",
            ]
            print(top_candidates[cols].head(args.top).to_string(index=False))


if __name__ == "__main__":
    main()
