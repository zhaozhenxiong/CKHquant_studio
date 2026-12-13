"""Train and apply point-in-time external-market sentiment models."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from my_strategy.data_manager.external_market import (
    DEFAULT_TRAINING_BENCHMARK,
    ExternalMarketCache,
    configured_instruments,
    enrich_with_external_sentiment,
)
from my_strategy.model_registry import default_registry


MODEL_KIND = "external_sentiment"


def feature_columns(config: dict[str, Any]) -> list[str]:
    columns = [
        "external_sentiment_score",
        "external_sentiment_index_score",
        "external_sentiment_sector_score",
        "external_sentiment_coverage",
    ]
    columns.extend(f"external_sentiment_{item['id']}_score" for item in configured_instruments(config))
    return columns


def build_training_frame(
    config: dict[str, Any],
    cache: ExternalMarketCache | None = None,
    *,
    allow_local_benchmark_fallback: bool = False,
    local_benchmark_max_stocks: int = 400,
) -> pd.DataFrame:
    """Create point-in-time features and same-session CSI 300 outcome labels."""
    cache = cache or ExternalMarketCache()
    benchmark_cfg = {**DEFAULT_TRAINING_BENCHMARK, **config.get("external_sentiment", {}).get("training_benchmark", {})}
    benchmark = cache.read(str(benchmark_cfg["id"]))
    benchmark_source = "csi300"
    if benchmark.empty:
        if not allow_local_benchmark_fallback:
            raise RuntimeError("CSI 300 benchmark cache is missing; refresh with --include-benchmark")
        benchmark = _local_equal_weight_benchmark(local_benchmark_max_stocks)
        benchmark_source = "local_equal_weight_sample"
    benchmark = benchmark.copy()
    benchmark["date"] = pd.to_datetime(benchmark["date"])
    benchmark["open"] = pd.to_numeric(benchmark["open"], errors="coerce")
    benchmark["close"] = pd.to_numeric(benchmark["close"], errors="coerce")
    benchmark = benchmark.dropna(subset=["date", "open", "close"])
    benchmark = benchmark[(benchmark["open"] > 0) & (benchmark["close"] > 0)].sort_values("date").drop_duplicates("date")
    features = enrich_with_external_sentiment(benchmark[["date", "close"]], config, cache)
    frame = benchmark[["date", "open", "close"]].merge(features, on=["date", "close"], how="inner")
    frame["target_return"] = frame["close"] / frame["open"] - 1.0
    frame["target_up"] = (frame["target_return"] > 0).astype(int)
    columns = feature_columns(config)
    for column in columns:
        frame[column] = pd.to_numeric(frame.get(column, 0.0), errors="coerce").fillna(0.0)
    frame = frame[frame["external_sentiment_confidence"] > 0].sort_values("date").reset_index(drop=True)
    frame.attrs["benchmark_source"] = benchmark_source
    return frame


def train_classifier(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    train_start: str,
    train_end: str,
    valid_end: str,
    test_end: str,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"])
    train = _slice(data, train_start, train_end)
    valid = _slice(data, _next_day(train_end), valid_end)
    test = _slice(data, _next_day(valid_end), test_end)
    if len(train) < 200 or train["target_up"].nunique() < 2:
        raise RuntimeError(f"insufficient train sample: rows={len(train)}, classes={train['target_up'].nunique()}")
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            ("logistic", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=seed)),
        ]
    )
    model.fit(train[columns], train["target_up"])
    metrics = {
        "train": _evaluate(model, train, columns),
        "valid": _evaluate(model, valid, columns),
        "test": _evaluate(model, test, columns),
        "samples": {"train": len(train), "valid": len(valid), "test": len(test)},
        "ranges": {
            "train": _date_range(train),
            "valid": _date_range(valid),
            "test": _date_range(test),
        },
    }
    return {"model": model, "feature_columns": columns, "model_kind": MODEL_KIND, "version": 1}, metrics


def apply_trained_external_sentiment(out: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Blend the promoted model score with the transparent rule score."""
    cfg = config.get("external_sentiment", {})
    if not bool(cfg.get("use_trained_model", False)) or out.empty:
        return out
    entry = default_registry().champion(MODEL_KIND)
    if entry is None or not entry.model_path or not Path(entry.model_path).exists():
        return out
    payload = _load_payload(entry.model_path)
    columns = list(payload.get("feature_columns") or [])
    model = payload.get("model")
    if not columns or model is None:
        return out
    features = pd.DataFrame(index=out.index)
    for column in columns:
        features[column] = pd.to_numeric(out.get(column, 0.0), errors="coerce").fillna(0.0)
    probability = model.predict_proba(features)[:, 1]
    model_score = np.clip(2.0 * probability - 1.0, -1.0, 1.0)
    blend = float(np.clip(float(cfg.get("trained_model_weight", 0.60)), 0.0, 1.0))
    rule_score = pd.to_numeric(out["external_sentiment_score"], errors="coerce").fillna(0.0).to_numpy()
    coverage = pd.to_numeric(out["external_sentiment_confidence"], errors="coerce").fillna(0.0).to_numpy()
    out = out.copy()
    out["external_sentiment_rule_score"] = rule_score
    out["external_sentiment_model_probability"] = probability
    out["external_sentiment_model_score"] = model_score
    out["external_sentiment_model_name"] = entry.name
    out["external_sentiment_score"] = np.clip((1.0 - blend) * rule_score + blend * model_score, -1.0, 1.0)
    out["external_sentiment_confidence"] = np.clip(coverage * (0.60 + 0.40 * np.abs(model_score)), 0.0, 1.0)
    out["external_sentiment_reason"] = out["external_sentiment_reason"].astype(str) + f"; model={entry.name}"
    return out


@lru_cache(maxsize=4)
def _load_payload(path: str) -> dict[str, Any]:
    return joblib.load(path)


def _slice(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return frame[(frame["date"] >= pd.Timestamp(start)) & (frame["date"] <= pd.Timestamp(end))].copy()


def _next_day(value: str) -> str:
    return str((pd.Timestamp(value) + pd.Timedelta(days=1)).date())


def _date_range(frame: pd.DataFrame) -> dict[str, str]:
    if frame.empty:
        return {"start": "", "end": ""}
    return {"start": str(frame["date"].min().date()), "end": str(frame["date"].max().date())}


def _evaluate(model: Any, frame: pd.DataFrame, columns: list[str]) -> dict[str, float]:
    if frame.empty:
        return {"rows": 0, "accuracy": 0.0, "auc": 0.0, "brier": 0.0, "top_bottom_spread": 0.0}
    probability = model.predict_proba(frame[columns])[:, 1]
    target = frame["target_up"].to_numpy()
    predicted = (probability >= 0.5).astype(int)
    auc = roc_auc_score(target, probability) if len(np.unique(target)) > 1 else 0.0
    q_low, q_high = np.quantile(probability, [0.25, 0.75])
    top = frame.loc[probability >= q_high, "target_return"].mean()
    bottom = frame.loc[probability <= q_low, "target_return"].mean()
    return {
        "rows": int(len(frame)),
        "accuracy": float(accuracy_score(target, predicted)),
        "auc": float(auc),
        "brier": float(brier_score_loss(target, probability)),
        "top_bottom_spread": float(top - bottom),
        "mean_return": float(frame["target_return"].mean()),
    }


def _local_equal_weight_benchmark(max_stocks: int) -> pd.DataFrame:
    """Build a provisional daily label from local A-share open-to-close returns."""
    from my_strategy.storage.access_layer import get_data_access

    access = get_data_access()
    stocks = access.list_stocks()
    if not stocks:
        raise RuntimeError("local stock universe is empty")
    count = min(max(int(max_stocks), 1), len(stocks))
    positions = np.linspace(0, len(stocks) - 1, count, dtype=int)
    selected = [stocks[index] for index in positions]
    bars = access.read_factor_source_batch(selected)
    if bars.empty:
        raise RuntimeError("local benchmark bars are empty")
    bars["open"] = pd.to_numeric(bars["trade_open"], errors="coerce").fillna(pd.to_numeric(bars["open"], errors="coerce"))
    bars["close"] = pd.to_numeric(bars["trade_close"], errors="coerce").fillna(pd.to_numeric(bars["close"], errors="coerce"))
    bars = bars[(bars["open"] > 0) & (bars["close"] > 0)].copy()
    bars["session_return"] = bars["close"] / bars["open"] - 1.0
    grouped = bars.groupby("date", as_index=False).agg(session_return=("session_return", "median"), constituents=("stock", "nunique"))
    grouped = grouped[grouped["constituents"] >= max(20, count // 3)].copy()
    grouped["open"] = 1.0
    grouped["close"] = 1.0 + grouped["session_return"]
    grouped["high"] = grouped[["open", "close"]].max(axis=1)
    grouped["low"] = grouped[["open", "close"]].min(axis=1)
    return grouped[["date", "open", "high", "low", "close"]]
