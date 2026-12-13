#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Optimize fusion policy from existing AI-Agent daily result CSVs only."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.fusion_registry import load_best_fusion_policy, save_best_fusion_policy  # noqa: E402
from my_strategy.core.run_context import create_run_context  # noqa: E402

DEFAULT_ROOT = PROJECT_ROOT / "my_strategy" / "data" / "processed" / "ai_agent_screen"


AGENT_COLUMNS = {
    "rule": "rule_score",
    "trend": "trend_score",
    "reversal": "reversal_score",
    "volume": "volume_score",
    "ml": "ml_score_signal",
    "dl": "dl_score_signal",
    "prob": "prob_score_signal",
    "sentiment": "sentiment_score_signal",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize fusion policy from existing daily CSV outputs.")
    parser.add_argument("--output-root", default=str(DEFAULT_ROOT))
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-stocks", type=int, default=0)
    parser.add_argument("--sample-stratify", choices=["none", "industry"], default="none", help="Sampling strata used when --max-stocks limits tuning data.")
    parser.add_argument("--metadata-path", default=str(PROJECT_ROOT / "my_strategy" / "data" / "metadata" / "stock_metadata.csv"), help="Stock metadata CSV containing stock and industry columns.")
    parser.add_argument("--valid-end", default="2026-05-31")
    parser.add_argument("--test-start", default="2026-06-01")
    parser.add_argument("--initial-cash", type=float, default=500000)
    parser.add_argument("--rebalance-days", type=int, default=5)
    parser.add_argument("--min-weight-change", type=float, default=0.08)
    parser.add_argument("--commission", type=float, default=0.0003)
    parser.add_argument("--slippage", type=float, default=0.0005)
    parser.add_argument("--parse-agent-json", action="store_true", help="Parse reason_json into Trend/Reversal/Volume scores; slower.")
    parser.add_argument("--walk-forward", action="store_true", help="Use rolling train/test folds and a final untouched holdout period.")
    parser.add_argument("--train-days", type=int, default=45, help="Trading sessions in each rolling training window.")
    parser.add_argument("--test-days", type=int, default=15, help="Trading sessions in each out-of-sample fold.")
    parser.add_argument("--step-days", type=int, default=15, help="Trading sessions to advance between folds.")
    parser.add_argument("--holdout-days", type=int, default=15, help="Final untouched trading sessions used for promotion only.")
    parser.add_argument("--min-folds", type=int, default=2, help="Minimum valid rolling folds required for a promotion decision.")
    parser.add_argument("--promotion-min-oos-delta", type=float, default=0.02, help="Minimum mean rolling OOS score delta over the active policy.")
    parser.add_argument("--promotion-min-holdout-delta", type=float, default=0.02, help="Minimum final holdout score delta over the active policy.")
    parser.add_argument("--promotion-min-positive-fold-rate", type=float, default=0.55, help="Minimum share of rolling OOS folds with a positive score delta.")
    parser.add_argument("--promotion-min-return-delta", type=float, default=0.0, help="Minimum holdout mean total-return delta over the active policy.")
    parser.add_argument("--promotion-min-drawdown-delta", type=float, default=0.0, help="Minimum holdout mean max-drawdown delta; positive means a shallower drawdown.")
    parser.add_argument("--promotion-min-sharpe-delta", type=float, default=0.0, help="Minimum holdout mean Sharpe delta over the active policy.")
    parser.add_argument("--promotion-max-trade-count-delta", type=float, default=0.0, help="Maximum increase in mean trade count, used as a turnover proxy.")
    parser.add_argument("--cost-stress-multiplier", type=float, default=2.0, help="Multiplier for commission and slippage in the promotion cost-stress gate.")
    parser.add_argument("--promotion-min-cost-stress-return-delta", type=float, default=0.0, help="Minimum stressed-cost holdout mean total-return delta over the active policy.")
    parser.add_argument("--full-market-holdout", action="store_true", help="When tuning uses --max-stocks, evaluate the final holdout on all available daily files.")
    parser.add_argument("--promote", action="store_true", help="Replace the active fusion policy only when all walk-forward gates pass.")
    parser.add_argument("--run-id", default="", help="Optional shared run_id for optimization artifacts.")
    return parser.parse_args()


def _industry_map(metadata_path: str | Path) -> dict[str, str]:
    path = Path(metadata_path)
    if not path.exists():
        raise FileNotFoundError(f"industry metadata not found: {path}")
    metadata = pd.read_csv(path)
    if not {"stock", "industry"}.issubset(metadata.columns):
        raise ValueError("industry metadata must contain stock and industry columns")
    metadata = metadata[["stock", "industry"]].copy()
    metadata["stock"] = metadata["stock"].astype(str).str.strip().str.upper()
    metadata["industry"] = metadata["industry"].fillna("").astype(str).str.strip()
    return {
        stock: industry
        for stock, industry in metadata.itertuples(index=False)
        if stock and industry
    }


def select_daily_paths(
    root: Path,
    max_stocks: int,
    seed: int,
    stratify: str = "none",
    metadata_path: str | Path | None = None,
) -> tuple[list[Path], dict[str, Any]]:
    paths = sorted((root / "daily").glob("*_daily.csv"))
    base_summary: dict[str, Any] = {"method": stratify, "available_files": len(paths), "selected_files": len(paths)}
    if max_stocks <= 0 or len(paths) <= max_stocks:
        return paths, base_summary
    if stratify == "none":
        selected = sorted(random.Random(seed).sample(paths, max_stocks))
        return selected, {**base_summary, "selected_files": len(selected)}
    if stratify != "industry":
        raise ValueError(f"unsupported sample stratification: {stratify}")

    groups: dict[str, list[Path]] = {}
    industry_by_stock = _industry_map(metadata_path or "")
    for path in paths:
        industry = industry_by_stock.get(_stock_from_daily_name(path.name), "unclassified")
        groups.setdefault(industry, []).append(path)
    if len(groups) <= 1:
        raise ValueError("industry stratification requires at least two populated industry groups")

    target = min(max_stocks, len(paths))
    total = len(paths)
    quotas = {group: min(len(items), int(target * len(items) / total)) for group, items in groups.items()}
    remaining = target - sum(quotas.values())
    order = sorted(groups, key=lambda group: (-(target * len(groups[group]) / total - quotas[group]), group))
    for group in order:
        if remaining <= 0:
            break
        if quotas[group] < len(groups[group]):
            quotas[group] += 1
            remaining -= 1

    rng = random.Random(seed)
    selected: list[Path] = []
    for group in sorted(groups):
        selected.extend(rng.sample(groups[group], quotas[group]))
    selected = sorted(selected)
    group_counts = {
        group: {"available": len(groups[group]), "selected": quotas[group]}
        for group in sorted(groups)
    }
    return selected, {
        **base_summary,
        "selected_files": len(selected),
        "metadata_path": str(metadata_path),
        "group_counts": group_counts,
        "unclassified_available": len(groups.get("unclassified", [])),
    }


def load_existing_daily(
    root: Path,
    max_stocks: int,
    seed: int,
    parse_agent_json: bool = False,
    paths: list[Path] | None = None,
) -> dict[str, pd.DataFrame]:
    daily_dir = root / "daily"
    paths = paths or sorted(daily_dir.glob("*_daily.csv"))
    if max_stocks > 0 and len(paths) > max_stocks:
        rng = random.Random(seed)
        paths = sorted(rng.sample(paths, max_stocks))
    out: dict[str, pd.DataFrame] = {}
    usecols = [
        "date",
        "close",
        "final_score",
        "ml_score_signal",
        "dl_score_signal",
        "prob_score_signal",
        "prob_score",
        "sentiment_score_signal",
    ]
    if parse_agent_json:
        usecols.append("reason_json")
    for path in paths:
        try:
            df = pd.read_csv(path, usecols=lambda col: col in usecols)
        except Exception:
            continue
        if df.empty or "date" not in df.columns or "close" not in df.columns:
            continue
        stock = _stock_from_daily_name(path.name)
        df = _prepare_daily(df, parse_agent_json=parse_agent_json)
        if len(df) >= 30:
            out[stock] = df
    return out


def _stock_from_daily_name(name: str) -> str:
    stem = name.replace("_daily.csv", "")
    parts = stem.split("_")
    return f"{parts[0]}.{parts[1]}" if len(parts) >= 2 else stem


def _prepare_daily(df: pd.DataFrame, parse_agent_json: bool = False) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"]).sort_values("date").drop_duplicates("date").reset_index(drop=True)
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out = out.dropna(subset=["close"])
    out["return_1d"] = out["close"].pct_change().fillna(0.0)
    for col in ["ml_score_signal", "dl_score_signal", "prob_score_signal", "prob_score", "sentiment_score_signal"]:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    if "prob_score_signal" not in out.columns or out["prob_score_signal"].abs().sum() == 0:
        out["prob_score_signal"] = pd.to_numeric(out.get("prob_score", 0.0), errors="coerce").fillna(0.0)
    out["rule_score"] = pd.to_numeric(out.get("final_score", 0.0), errors="coerce").fillna(0.0).clip(-1, 1)
    if parse_agent_json and "reason_json" in out.columns:
        parsed = out["reason_json"].apply(_parse_reason_scores)
        for key in ["trend", "reversal", "volume"]:
            out[f"{key}_score"] = parsed.apply(lambda item, k=key: float(item.get(k, 0.0)))
            out[f"{key}_confidence"] = parsed.apply(lambda item, k=key: float(item.get(f"{k}_confidence", abs(item.get(k, 0.0)))))
    else:
        out["trend_score"] = out["rule_score"]
        out["reversal_score"] = 0.0
        out["volume_score"] = 0.0
    return out


def _parse_reason_scores(text: Any) -> dict[str, float]:
    try:
        data = json.loads(text) if isinstance(text, str) and text.strip() else {}
    except Exception:
        return {}
    mapping = {
        "TrendAgent": "trend",
        "ReversalAgent": "reversal",
        "VolumeAgent": "volume",
    }
    out: dict[str, float] = {}
    for agent, key in mapping.items():
        item = data.get(agent) or {}
        try:
            out[key] = float(item.get("score", 0.0))
            out[f"{key}_confidence"] = float(item.get("confidence", abs(out[key])))
        except Exception:
            out[key] = 0.0
            out[f"{key}_confidence"] = 0.0
    return out


def generate_policies(trials: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    policies = [
        {
            "enabled": True,
            "activation": "sigmoid",
            "temperature": 2.2,
            "buy_probability": 0.62,
            "hold_probability": 0.54,
            "sell_probability": 0.65,
            "high_probability": 0.72,
            "max_probability": 0.86,
            "min_ml_score": -0.25,
            "min_prob_score": -0.15,
            "blocked_markov_states": ["bear", "bear_high_vol"],
            "use_confidence": True,
            "weights": {"rule": 0.60, "ml": 0.16, "dl": 0.10, "prob": 0.09, "sentiment": 0.05},
        }
    ]
    keys = ["rule", "ml", "dl", "prob", "sentiment"]
    prior = np.array([5.0, 1.8, 1.2, 0.8, 0.7], dtype=float)
    for _ in range(max(0, trials - 1)):
        weights = np_rng.dirichlet(prior)
        buy = rng.uniform(0.54, 0.66)
        policy = {
            "enabled": True,
            "activation": rng.choice(["sigmoid", "tanh", "softsign"]),
            "temperature": round(rng.uniform(1.2, 3.4), 3),
            "buy_probability": round(buy, 3),
            "hold_probability": round(max(0.50, buy - rng.uniform(0.04, 0.10)), 3),
            "sell_probability": round(rng.uniform(0.57, 0.72), 3),
            "high_probability": round(rng.uniform(0.68, 0.78), 3),
            "max_probability": round(rng.uniform(0.82, 0.92), 3),
            "min_ml_score": round(rng.uniform(-0.38, -0.05), 3),
            "min_prob_score": round(rng.uniform(-0.30, 0.02), 3),
            "blocked_markov_states": ["bear", "bear_high_vol"],
            "use_confidence": rng.choice([True, True, False]),
            "weights": {key: round(float(value), 4) for key, value in zip(keys, weights)},
        }
        policies.append(policy)
    return policies


DIRECT_WEIGHT_KEYS = ("trend", "reversal", "volume", "ml", "dl", "prob", "sentiment")


def _normalise_direct_policy(policy: dict[str, Any]) -> dict[str, Any]:
    """Return a fully specified engine policy with normalized direct agent weights."""
    out = dict(policy)
    weights = {key: max(0.0, float((out.get("weights") or {}).get(key, 0.0))) for key in DIRECT_WEIGHT_KEYS}
    if sum(weights.values()) <= 0:
        weights = {"trend": 0.32, "reversal": 0.18, "volume": 0.15, "ml": 0.16, "dl": 0.10, "prob": 0.09, "sentiment": 0.10}
    total = sum(weights.values())
    out["weights"] = {key: round(value / total, 6) for key, value in weights.items()}
    out.setdefault("enabled", True)
    out.setdefault("activation", "sigmoid")
    out.setdefault("temperature", 2.2)
    out.setdefault("buy_probability", 0.62)
    out.setdefault("hold_probability", 0.54)
    out.setdefault("sell_probability", 0.65)
    out.setdefault("high_probability", 0.72)
    out.setdefault("max_probability", 0.86)
    out.setdefault("min_ml_score", -0.25)
    out.setdefault("min_prob_score", -0.15)
    out.setdefault("use_confidence", True)
    out.setdefault("blocked_markov_states", ["bear", "bear_high_vol"])
    return out


def generate_walk_forward_policies(base_policy: dict[str, Any], trials: int, seed: int) -> list[dict[str, Any]]:
    """Generate direct seven-agent weights, keeping the deployed policy as baseline."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    policies = [_normalise_direct_policy(base_policy)]
    prior = np.array([3.2, 1.5, 1.4, 1.8, 1.2, 1.2, 0.9], dtype=float)
    for _ in range(max(0, trials - 1)):
        weights = np_rng.dirichlet(prior)
        policy = {
            "enabled": True,
            "activation": rng.choice(["sigmoid", "tanh", "softsign"]),
            "temperature": round(rng.uniform(1.4, 3.2), 3),
            "buy_probability": round(rng.uniform(0.58, 0.68), 3),
            "hold_probability": round(rng.uniform(0.52, 0.57), 3),
            "sell_probability": round(rng.uniform(0.60, 0.72), 3),
            "high_probability": round(rng.uniform(0.70, 0.78), 3),
            "max_probability": round(rng.uniform(0.84, 0.92), 3),
            "min_ml_score": round(rng.uniform(-0.35, -0.10), 3),
            "min_prob_score": round(rng.uniform(-0.25, -0.05), 3),
            "use_confidence": rng.choice([True, True, False]),
            "blocked_markov_states": ["bear", "bear_high_vol"],
            "weights": {key: round(float(value), 6) for key, value in zip(DIRECT_WEIGHT_KEYS, weights)},
        }
        policies.append(_normalise_direct_policy(policy))
    return policies


def walk_forward_folds(
    dates: list[pd.Timestamp], train_days: int, test_days: int, step_days: int, holdout_days: int
) -> tuple[list[dict[str, str]], dict[str, str]]:
    """Create rolling folds strictly before a final untouched holdout period."""
    sessions = sorted(pd.Timestamp(day).normalize() for day in dates)
    if min(train_days, test_days, step_days, holdout_days) <= 0:
        raise ValueError("train/test/step/holdout days must be positive")
    if len(sessions) < train_days + test_days + holdout_days:
        raise ValueError("insufficient trading sessions for one rolling fold and holdout")

    holdout_start_idx = len(sessions) - holdout_days
    folds: list[dict[str, str]] = []
    for test_start_idx in range(train_days, holdout_start_idx - test_days + 1, step_days):
        test_end_idx = test_start_idx + test_days - 1
        folds.append(
            {
                "train_start": sessions[test_start_idx - train_days].strftime("%Y-%m-%d"),
                "train_end": sessions[test_start_idx - 1].strftime("%Y-%m-%d"),
                "test_start": sessions[test_start_idx].strftime("%Y-%m-%d"),
                "test_end": sessions[test_end_idx].strftime("%Y-%m-%d"),
            }
        )
    holdout = {
        "start": sessions[holdout_start_idx].strftime("%Y-%m-%d"),
        "end": sessions[-1].strftime("%Y-%m-%d"),
        "calibration_end": sessions[holdout_start_idx - 1].strftime("%Y-%m-%d"),
    }
    return folds, holdout


def _score_delta(candidate: dict[str, Any], baseline: dict[str, Any]) -> float:
    return float(candidate.get("score", -999.0)) - float(baseline.get("score", -999.0))


def promotion_eligible(
    *,
    fold_count: int,
    min_folds: int,
    mean_oos_delta: float,
    holdout_delta: float,
    positive_fold_rate: float,
    min_oos_delta: float,
    min_holdout_delta: float,
    min_positive_fold_rate: float,
    quality_checks: dict[str, bool] | None = None,
) -> bool:
    return bool(
        fold_count >= min_folds
        and mean_oos_delta >= min_oos_delta
        and holdout_delta >= min_holdout_delta
        and positive_fold_rate >= min_positive_fold_rate
        and all((quality_checks or {}).values())
    )


def promotion_quality_checks(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    stressed_candidate: dict[str, Any],
    stressed_baseline: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, bool]:
    """Require a candidate to meet every live-trading quality gate on the untouched holdout."""
    return {
        "return": float(candidate.get("avg_total_return", 0.0)) - float(baseline.get("avg_total_return", 0.0)) >= args.promotion_min_return_delta,
        "max_drawdown": float(candidate.get("avg_drawdown", 0.0)) - float(baseline.get("avg_drawdown", 0.0)) >= args.promotion_min_drawdown_delta,
        "sharpe": float(candidate.get("avg_sharpe", 0.0)) - float(baseline.get("avg_sharpe", 0.0)) >= args.promotion_min_sharpe_delta,
        "turnover_proxy": float(candidate.get("avg_trade_count", 0.0)) - float(baseline.get("avg_trade_count", 0.0)) <= args.promotion_max_trade_count_delta,
        "cost_stress_return": float(stressed_candidate.get("avg_total_return", 0.0)) - float(stressed_baseline.get("avg_total_return", 0.0)) >= args.promotion_min_cost_stress_return_delta,
    }


def slice_period_data(data: dict[str, pd.DataFrame], start: str, end: str) -> dict[str, pd.DataFrame]:
    """Slice each stock once per period so policy trials reuse identical inputs."""
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    return {
        stock: frame.loc[(frame["date"] >= start_ts) & (frame["date"] <= end_ts)].reset_index(drop=True)
        for stock, frame in data.items()
        if int(((frame["date"] >= start_ts) & (frame["date"] <= end_ts)).sum()) >= 5
    }


def evaluate_policy(
    data: dict[str, pd.DataFrame],
    policy: dict[str, Any],
    start: str | None,
    end: str | None,
    args: argparse.Namespace,
    *,
    prefiltered: bool = False,
) -> dict[str, Any]:
    rows = []
    for stock, df in data.items():
        part = df if prefiltered else df
        if not prefiltered and start:
            part = part[part["date"] >= pd.to_datetime(start)]
        if not prefiltered and end:
            part = part[part["date"] <= pd.to_datetime(end)]
        if len(part) < 5:
            continue
        daily = simulate_policy(part.reset_index(drop=True), policy, args)
        metrics = calc_metrics(daily["equity"], args.initial_cash, int(daily["trade_flag"].sum()))
        latest = daily.iloc[-1]
        rows.append(
            {
                "stock": stock,
                **metrics,
                "latest_action": latest.get("fusion_action", ""),
                "entry_probability": latest.get("entry_probability", 0.0),
                "target_weight": latest.get("target_weight", 0.0),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return {"stocks": 0, "score": -999.0}
    for col in ["total_return", "annual_return", "max_drawdown", "sharpe_ratio", "trade_count"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0.0)
    score = (
        0.30 * frame["annual_return"].mean()
        + 0.22 * frame["sharpe_ratio"].replace([np.inf, -np.inf], 0).mean()
        + 0.18 * frame["max_drawdown"].mean()
        + 0.12 * (frame["total_return"] > 0).mean()
        + 0.08 * frame["total_return"].median()
        - 0.06 * (frame["trade_count"].mean() / 30.0)
        + 0.10 * frame["max_drawdown"].min()
    )
    avg_trade_count = float(frame["trade_count"].mean())
    active_rate = float((frame["trade_count"] > 0).mean())
    if active_rate < 0.10:
        score -= 0.08
    if avg_trade_count < 0.25:
        score -= 0.04
    return {
        "stocks": int(len(frame)),
        "score": float(score),
        "avg_total_return": float(frame["total_return"].mean()),
        "median_total_return": float(frame["total_return"].median()),
        "avg_annual_return": float(frame["annual_return"].mean()),
        "avg_sharpe": float(frame["sharpe_ratio"].replace([np.inf, -np.inf], 0).mean()),
        "avg_drawdown": float(frame["max_drawdown"].mean()),
        "worst_drawdown": float(frame["max_drawdown"].min()),
        "positive_rate": float((frame["total_return"] > 0).mean()),
        "avg_trade_count": avg_trade_count,
        "active_rate": active_rate,
        "buy_or_hold_rate": float(frame["latest_action"].isin(["buy", "hold"]).mean()),
    }


def simulate_policy(df: pd.DataFrame, policy: dict[str, Any], args: argparse.Namespace) -> pd.DataFrame:
    out = df[["date", "close", "return_1d"]].copy()
    weights = policy.get("weights") or {}
    row_count = len(df)
    raw = np.zeros(row_count, dtype=float)
    total_weight = 0.0
    for key, col in AGENT_COLUMNS.items():
        weight = float(weights.get(key, 0.0))
        if weight <= 0:
            continue
        values = pd.to_numeric(df.get(col, 0.0), errors="coerce")
        if not isinstance(values, pd.Series):
            values = pd.Series(values, index=df.index)
        raw += values.fillna(0.0).clip(-1, 1).to_numpy(dtype=float) * weight
        total_weight += weight
    raw = raw / total_weight if total_weight else raw
    confidence = np.clip(np.abs(raw), 0.0, 1.0)
    adjusted = raw * confidence if policy.get("use_confidence", True) else raw
    temp = float(policy.get("temperature", 2.2))
    entry = 1.0 / (1.0 + np.exp(-np.clip(temp * adjusted, -60.0, 60.0)))
    exitp = 1.0 / (1.0 + np.exp(np.clip(temp * adjusted, -60.0, 60.0)))
    activation = str(policy.get("activation", "sigmoid"))
    if activation == "tanh":
        score = np.tanh(temp * adjusted)
    elif activation == "softsign":
        score = adjusted / (1.0 + np.abs(adjusted))
    elif activation == "linear":
        score = np.clip(adjusted, -1.0, 1.0)
    else:
        score = entry * 2.0 - 1.0

    buy_prob = float(policy.get("buy_probability", 0.62))
    hold_prob = float(policy.get("hold_probability", 0.54))
    sell_prob = float(policy.get("sell_probability", 0.65))
    min_ml = float(policy.get("min_ml_score", -0.25))
    min_prob = float(policy.get("min_prob_score", -0.15))

    position = 0.0
    cash = args.initial_cash
    shares_value = 0.0
    equity = args.initial_cash
    last_trade_idx = -10_000
    equities = []
    positions = []
    actions = []
    trade_flags = []
    target_weights = []

    returns = pd.to_numeric(df.get("return_1d", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    ml_signals = pd.to_numeric(df.get("ml_score_signal", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    prob_signals = pd.to_numeric(df.get("prob_score_signal", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    for idx in range(row_count):
        if idx > 0:
            shares_value *= 1.0 + returns[idx]
        equity = cash + shares_value
        can_trade = idx - last_trade_idx >= args.rebalance_days
        allow_entry = bool(ml_signals[idx] >= min_ml and prob_signals[idx] >= min_prob)
        action = "watch"
        target = position
        if exitp[idx] >= sell_prob:
            action = "sell"
            target = 0.0
        elif entry[idx] >= buy_prob and allow_entry:
            action = "buy"
            target = _target_weight(entry[idx], policy)
        elif entry[idx] >= hold_prob and allow_entry and position > 0:
            action = "hold"
            target = max(position, min(_target_weight(entry[idx], policy), position + 0.15))
        elif position > 0:
            action = "hold"
            target = position

        trade_flag = 0
        if can_trade and abs(target - position) >= args.min_weight_change:
            trade_value = equity * (target - position)
            cost = abs(trade_value) * (args.commission + args.slippage)
            if target > position:
                cash -= trade_value + cost
                shares_value += trade_value
            else:
                cash += -trade_value - cost
                shares_value += trade_value
            position = max(0.0, min(0.95, target))
            last_trade_idx = idx
            trade_flag = 1
            equity = cash + shares_value
        equities.append(equity)
        positions.append(position)
        actions.append(action)
        trade_flags.append(trade_flag)
        target_weights.append(target)

    out["agent_weighted_score"] = raw
    out["fusion_score"] = score
    out["entry_probability"] = entry
    out["exit_probability"] = exitp
    out["fusion_action"] = actions
    out["target_weight"] = target_weights
    out["position_weight"] = positions
    out["trade_flag"] = trade_flags
    out["equity"] = equities
    return out


def _activate(series: pd.Series, activation: str, temp: float) -> pd.Series:
    if activation == "tanh":
        return np.tanh(temp * series)
    if activation == "softsign":
        return series / (1.0 + series.abs())
    if activation == "linear":
        return series.clip(-1, 1)
    return series.apply(lambda x: _sigmoid(temp * x) * 2.0 - 1.0)


def _target_weight(entry_probability: float, policy: dict[str, Any]) -> float:
    buy = float(policy.get("buy_probability", 0.62))
    high = float(policy.get("high_probability", 0.72))
    maxp = float(policy.get("max_probability", 0.86))
    if entry_probability >= maxp:
        return 0.90
    if entry_probability >= high:
        return 0.70 + min(1.0, (entry_probability - high) / max(maxp - high, 1e-9)) * 0.20
    return 0.30 + min(1.0, max(0.0, (entry_probability - buy) / max(high - buy, 1e-9))) * 0.20


def _sigmoid(value: float) -> float:
    value = max(min(float(value), 60), -60)
    return 1.0 / (1.0 + math.exp(-value))


def calc_metrics(equity: pd.Series, initial_cash: float, trade_count: int) -> dict[str, float]:
    eq = pd.to_numeric(equity, errors="coerce").dropna()
    if eq.empty:
        return {"total_return": 0.0, "annual_return": 0.0, "max_drawdown": 0.0, "sharpe_ratio": 0.0, "trade_count": 0}
    total_return = float(eq.iloc[-1] / initial_cash - 1.0)
    days = max(len(eq), 1)
    annual_return = float((1 + total_return) ** (252 / days) - 1) if total_return > -0.99 else -1.0
    returns = eq.pct_change().dropna()
    sharpe = float(returns.mean() / returns.std() * np.sqrt(252)) if len(returns) > 2 and returns.std() > 1e-12 else 0.0
    drawdown = eq / eq.cummax() - 1.0
    return {
        "total_return": total_return,
        "annual_return": annual_return,
        "max_drawdown": float(drawdown.min()),
        "sharpe_ratio": sharpe,
        "trade_count": int(trade_count),
    }


def to_engine_policy(policy: dict[str, Any]) -> dict[str, Any]:
    out = dict(policy)
    weights = dict(out.get("weights") or {})
    if "rule" in weights:
        rule_weight = float(weights.pop("rule") or 0.0)
        weights["trend"] = weights.get("trend", 0.0) + rule_weight * 0.45
        weights["reversal"] = weights.get("reversal", 0.0) + rule_weight * 0.30
        weights["volume"] = weights.get("volume", 0.0) + rule_weight * 0.25
    total = sum(float(v) for v in weights.values() if float(v) > 0)
    if total > 0:
        weights = {key: round(float(value) / total, 6) for key, value in weights.items() if float(value) > 0}
    out["weights"] = weights
    return out


def run_walk_forward_validation(
    data: dict[str, pd.DataFrame],
    args: argparse.Namespace,
    run_context: Any,
    root: Path,
    holdout_source: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Calibrate on rolling windows and reserve the final sessions for promotion only."""
    all_dates = sorted(
        {
            pd.Timestamp(day).normalize()
            for frame in data.values()
            for day in pd.to_datetime(frame["date"], errors="coerce").dropna()
        }
    )
    folds, holdout = walk_forward_folds(
        all_dates,
        train_days=args.train_days,
        test_days=args.test_days,
        step_days=args.step_days,
        holdout_days=args.holdout_days,
    )
    active_policy = _normalise_direct_policy(load_best_fusion_policy())
    candidates = generate_walk_forward_policies(active_policy, args.trials, args.seed)
    fold_rows: list[dict[str, Any]] = []
    for fold_index, fold in enumerate(folds, start=1):
        train_data = slice_period_data(data, fold["train_start"], fold["train_end"])
        test_data = slice_period_data(data, fold["test_start"], fold["test_end"])
        train_results = [evaluate_policy(train_data, policy, None, None, args, prefiltered=True) for policy in candidates]
        selected_index = max(range(len(train_results)), key=lambda index: float(train_results[index].get("score", -999.0)))
        selected_train = train_results[selected_index]
        selected_oos = evaluate_policy(test_data, candidates[selected_index], None, None, args, prefiltered=True)
        baseline_oos = evaluate_policy(test_data, active_policy, None, None, args, prefiltered=True)
        delta = _score_delta(selected_oos, baseline_oos)
        fold_rows.append(
            {
                "fold": fold_index,
                **fold,
                "selected_trial": selected_index + 1,
                "selected_policy": candidates[selected_index],
                "selected_train": selected_train,
                "selected_oos": selected_oos,
                "baseline_oos": baseline_oos,
                "oos_score_delta": delta,
            }
        )
        print(
            f"fold {fold_index}/{len(folds)} train={fold['train_start']}~{fold['train_end']} "
            f"test={fold['test_start']}~{fold['test_end']} trial={selected_index + 1} "
            f"oos={selected_oos.get('score', -999.0):+.4f} base={baseline_oos.get('score', -999.0):+.4f} "
            f"delta={delta:+.4f}",
            flush=True,
        )

    calibration_start = all_dates[0].strftime("%Y-%m-%d")
    calibration_data = slice_period_data(data, calibration_start, holdout["calibration_end"])
    holdout_data = slice_period_data(holdout_source or data, holdout["start"], holdout["end"])
    calibration_results = [evaluate_policy(calibration_data, policy, None, None, args, prefiltered=True) for policy in candidates]
    calibration_index = max(range(len(calibration_results)), key=lambda index: float(calibration_results[index].get("score", -999.0)))
    calibrated_policy = candidates[calibration_index]
    calibration_metrics = calibration_results[calibration_index]
    holdout_metrics = evaluate_policy(holdout_data, calibrated_policy, None, None, args, prefiltered=True)
    holdout_baseline = evaluate_policy(holdout_data, active_policy, None, None, args, prefiltered=True)
    stressed_args = copy.copy(args)
    stressed_args.commission = args.commission * args.cost_stress_multiplier
    stressed_args.slippage = args.slippage * args.cost_stress_multiplier
    stressed_holdout_metrics = evaluate_policy(holdout_data, calibrated_policy, None, None, stressed_args, prefiltered=True)
    stressed_holdout_baseline = evaluate_policy(holdout_data, active_policy, None, None, stressed_args, prefiltered=True)
    quality_checks = promotion_quality_checks(
        holdout_metrics,
        holdout_baseline,
        stressed_holdout_metrics,
        stressed_holdout_baseline,
        args,
    )
    holdout_delta = _score_delta(holdout_metrics, holdout_baseline)
    mean_oos_delta = float(np.mean([row["oos_score_delta"] for row in fold_rows])) if fold_rows else -999.0
    positive_fold_rate = float(np.mean([row["oos_score_delta"] > 0.0 for row in fold_rows])) if fold_rows else 0.0
    eligible = promotion_eligible(
        fold_count=len(fold_rows),
        min_folds=args.min_folds,
        mean_oos_delta=mean_oos_delta,
        holdout_delta=holdout_delta,
        positive_fold_rate=positive_fold_rate,
        min_oos_delta=args.promotion_min_oos_delta,
        min_holdout_delta=args.promotion_min_holdout_delta,
        min_positive_fold_rate=args.promotion_min_positive_fold_rate,
        quality_checks=quality_checks,
    )
    engine_policy = to_engine_policy(calibrated_policy)
    best_path = ""
    promotion_status = "candidate_only"
    if args.promote and eligible:
        metrics = {
            "method": "walk_forward_existing_daily",
            "rolling_folds": fold_rows,
            "calibration": calibration_metrics,
            "holdout": holdout_metrics,
            "holdout_baseline": holdout_baseline,
            "stressed_holdout": stressed_holdout_metrics,
            "stressed_holdout_baseline": stressed_holdout_baseline,
            "quality_checks": quality_checks,
            "mean_oos_score_delta": mean_oos_delta,
            "positive_fold_rate": positive_fold_rate,
            "holdout_score_delta": holdout_delta,
        }
        best_path = str(save_best_fusion_policy(engine_policy, metrics))
        promotion_status = "promoted"
    elif args.promote:
        promotion_status = "rejected_by_promotion_gate"

    report_root = root / "reports"
    report_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folds_path = report_root / f"fusion_walk_forward_folds_{stamp}.json"
    report_path = report_root / f"fusion_walk_forward_report_{stamp}.json"
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "run_context": run_context.to_dict(),
        "source": "existing_daily_results",
        "stocks": len(data),
        "holdout_stocks": len(holdout_data),
        "sampling": getattr(args, "sample_summary", {}),
        "sessions": {"start": calibration_start, "end": all_dates[-1].strftime("%Y-%m-%d"), "count": len(all_dates)},
        "method": {
            "name": "rolling_train_then_oos_with_final_holdout",
            "train_days": args.train_days,
            "test_days": args.test_days,
            "step_days": args.step_days,
            "holdout_days": args.holdout_days,
            "min_folds": args.min_folds,
            "promotion_min_positive_fold_rate": args.promotion_min_positive_fold_rate,
            "cost_stress_multiplier": args.cost_stress_multiplier,
        },
        "active_policy": to_engine_policy(active_policy),
        "calibrated_policy": engine_policy,
        "calibration_trial": calibration_index + 1,
        "calibration_metrics": calibration_metrics,
        "rolling_folds": fold_rows,
        "mean_oos_score_delta": mean_oos_delta,
        "positive_fold_rate": positive_fold_rate,
        "holdout": {
            "window": holdout,
            "candidate": holdout_metrics,
            "baseline": holdout_baseline,
            "cost_stress_candidate": stressed_holdout_metrics,
            "cost_stress_baseline": stressed_holdout_baseline,
            "score_delta": holdout_delta,
        },
        "promotion": {
            "requested": bool(args.promote),
            "status": promotion_status,
            "eligible": eligible,
            "minimum_oos_delta": args.promotion_min_oos_delta,
            "minimum_holdout_delta": args.promotion_min_holdout_delta,
            "minimum_positive_fold_rate": args.promotion_min_positive_fold_rate,
            "quality_checks": quality_checks,
            "quality_thresholds": {
                "minimum_return_delta": args.promotion_min_return_delta,
                "minimum_drawdown_delta": args.promotion_min_drawdown_delta,
                "minimum_sharpe_delta": args.promotion_min_sharpe_delta,
                "maximum_trade_count_delta": args.promotion_max_trade_count_delta,
                "cost_stress_multiplier": args.cost_stress_multiplier,
                "minimum_cost_stress_return_delta": args.promotion_min_cost_stress_return_delta,
            },
            "best_policy_path": best_path,
        },
    }
    folds_path.write_text(json.dumps(fold_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    artifact_reports = run_context.subdir("reports")
    (artifact_reports / "fusion_walk_forward_report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (artifact_reports / "fusion_walk_forward_folds.json").write_text(json.dumps(fold_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    run_context.write_metadata({"report_path": str(report_path), "folds_path": str(folds_path), "promotion_status": promotion_status})
    print(json.dumps({"report": str(report_path), "promotion": payload["promotion"], "mean_oos_score_delta": mean_oos_delta, "positive_fold_rate": positive_fold_rate, "holdout_score_delta": holdout_delta}, ensure_ascii=False, indent=2))
    return payload


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    args = parse_args()
    root = Path(args.output_root)
    run_context = create_run_context(
        task="optimize-fusion-existing-results",
        as_of_date=args.test_start,
        config=vars(args),
        data_version=str(root),
        seed=args.seed,
        run_id=args.run_id or None,
    )
    args.run_id = run_context.run_id
    parse_agent_json = args.parse_agent_json or args.walk_forward
    selected_paths, sample_summary = select_daily_paths(
        root,
        args.max_stocks,
        args.seed,
        stratify=args.sample_stratify,
        metadata_path=args.metadata_path,
    )
    args.sample_summary = sample_summary
    data = load_existing_daily(root, 0, args.seed, parse_agent_json=parse_agent_json, paths=selected_paths)
    print(f"Loaded existing daily results: {len(data)} stocks")
    if args.walk_forward:
        holdout_source = None
        if args.full_market_holdout and args.max_stocks > 0:
            holdout_source = load_existing_daily(root, 0, args.seed, parse_agent_json=parse_agent_json)
            print(f"Loaded full-market holdout results: {len(holdout_source)} stocks")
        run_walk_forward_validation(data, args, run_context, root, holdout_source=holdout_source)
        return
    policies = generate_policies(args.trials, args.seed)
    rows = []
    for idx, policy in enumerate(policies, start=1):
        metrics = evaluate_policy(data, policy, None, args.valid_end, args)
        rows.append({"trial": idx, **metrics, "policy": json.dumps(policy, ensure_ascii=False)})
        print(
            f"trial {idx}/{len(policies)} score={metrics['score']:.4f} "
            f"stocks={metrics['stocks']} annual={metrics.get('avg_annual_return', 0):+.2%} "
            f"dd={metrics.get('worst_drawdown', 0):+.2%}",
            flush=True,
        )
    ranking = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    test_rows = []
    for _, row in ranking.iterrows():
        policy = json.loads(row["policy"])
        test_metrics = evaluate_policy(data, policy, args.test_start, None, args)
        combined = 0.60 * float(row["score"]) + 0.40 * float(test_metrics.get("score", -999.0))
        test_rows.append({"trial": int(row["trial"]), "test_score": test_metrics.get("score", -999.0), "combined_score": combined, "test_metrics": test_metrics})
    test_frame = pd.DataFrame(test_rows)
    ranking = ranking.merge(test_frame[["trial", "test_score", "combined_score"]], on="trial", how="left")
    ranking = ranking.sort_values("combined_score", ascending=False).reset_index(drop=True)
    best_policy = json.loads(ranking.iloc[0]["policy"])
    test_metrics = next(item["test_metrics"] for item in test_rows if item["trial"] == int(ranking.iloc[0]["trial"]))
    best_metrics = {"valid": ranking.iloc[0].drop(labels=["policy"]).to_dict(), "test": test_metrics}
    engine_policy = to_engine_policy(best_policy)
    best_path = save_best_fusion_policy(engine_policy, best_metrics)

    report_root = root / "reports"
    report_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ranking_path = report_root / f"fusion_existing_optimization_{stamp}.csv"
    report_path = report_root / f"fusion_existing_optimization_{stamp}.json"
    ranking.to_csv(ranking_path, index=False, encoding="utf-8-sig")
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "run_context": run_context.to_dict(),
        "source": "existing_daily_results",
        "stocks": len(data),
        "valid_end": args.valid_end,
        "test_start": args.test_start,
        "best_policy_path": str(best_path),
        "ranking_path": str(ranking_path),
        "best_policy": engine_policy,
        "offline_policy": best_policy,
        "best_metrics": best_metrics,
    }
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    artifact_reports = run_context.subdir("reports")
    ranking.to_csv(artifact_reports / "fusion_existing_optimization_ranking.csv", index=False, encoding="utf-8-sig")
    (artifact_reports / "fusion_existing_optimization_report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    run_context.write_metadata({"report_path": str(report_path), "ranking_path": str(ranking_path), "best_policy_path": str(best_path)})
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
