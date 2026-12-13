"""Leakage-safe layered feature selection for cross-sectional return models."""

from __future__ import annotations

from itertools import combinations
from typing import Any, Iterable

import numpy as np
import pandas as pd

from my_strategy.ml.feature_builder import DEFAULT_FEATURE_COLUMNS
from my_strategy.ml.trainers import evaluate_predictions, make_model


FEATURE_LAYERS: dict[str, list[str]] = {
    "return_volume": [
        "return_1d", "return_3d", "return_5d", "return_10d", "return_20d",
        "volume_ratio", "amount_change_5d", "volatility_20d", "high_low_range",
    ],
    "trend_momentum": [
        "ma5_ratio", "ma10_ratio", "ma20_ratio", "ma60_ratio", "ma20_ma60_ratio",
        "rsi14", "macd", "macd_signal", "macd_hist", "close_to_20d_high", "close_to_20d_low",
    ],
    "extended_technical": [
        "boll_pct_b", "boll_bandwidth", "macd_5_10_6", "macd_5_10_6_signal",
        "macd_5_10_6_hist", "kdj_k", "kdj_d", "kdj_j", "macd_kdj_resonance",
        "ar_26", "br_26", "cci_14", "obv_change_20d", "sar_gap", "expma_5_10_ratio",
    ],
}


def available_feature_layers(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Return known local/PIT feature layers that exist in the supplied frame."""
    return {name: [column for column in columns if column in frame.columns] for name, columns in FEATURE_LAYERS.items()}


def build_nested_folds(
    sessions: Iterable[object],
    *,
    train_days: int,
    valid_days: int,
    test_days: int,
    step_days: int,
    holdout_days: int,
) -> tuple[list[dict[str, str]], dict[str, str]]:
    """Build expanding-date outer folds and an untouched final holdout."""
    dates = sorted({pd.Timestamp(day).normalize() for day in sessions if pd.notna(day)})
    if min(train_days, valid_days, test_days, step_days, holdout_days) <= 0:
        raise ValueError("all fold lengths must be positive")
    if len(dates) < train_days + valid_days + test_days + holdout_days:
        raise ValueError(f"insufficient sessions: {len(dates)}")
    holdout_start = len(dates) - holdout_days
    folds: list[dict[str, str]] = []
    for valid_start in range(train_days, holdout_start - valid_days - test_days + 1, step_days):
        valid_end = valid_start + valid_days - 1
        test_start = valid_end + 1
        test_end = test_start + test_days - 1
        folds.append(
            {
                "train_start": _date(dates[0]),
                "train_end": _date(dates[valid_start - 1]),
                "valid_start": _date(dates[valid_start]),
                "valid_end": _date(dates[valid_end]),
                "test_start": _date(dates[test_start]),
                "test_end": _date(dates[test_end]),
            }
        )
    return folds, {
        "start": _date(dates[holdout_start]),
        "end": _date(dates[-1]),
        "development_end": _date(dates[holdout_start - 1]),
    }


def rank_features_by_daily_ic(
    frame: pd.DataFrame,
    feature_columns: list[str],
    *,
    label_column: str,
    date_column: str = "date",
    min_cross_section: int = 20,
) -> pd.DataFrame:
    """Rank X using only the training window's mean cross-sectional Spearman IC."""
    rows: list[dict[str, Any]] = []
    base = frame[[date_column, label_column, *feature_columns]].copy()
    base[date_column] = pd.to_datetime(base[date_column], errors="coerce")
    base[label_column] = pd.to_numeric(base[label_column], errors="coerce")
    for feature in feature_columns:
        pair = base[[date_column, label_column, feature]].copy()
        pair[feature] = pd.to_numeric(pair[feature], errors="coerce")
        pair = pair.dropna()
        if pair.empty:
            rows.append({"feature": feature, "mean_daily_rank_ic": 0.0, "ic_ir": 0.0, "days": 0, "coverage": 0.0})
            continue
        daily: list[float] = []
        for _, part in pair.groupby(date_column, sort=False):
            if len(part) < min_cross_section or part[feature].nunique() < 2 or part[label_column].nunique() < 2:
                continue
            value = part[feature].corr(part[label_column], method="spearman")
            if pd.notna(value):
                daily.append(float(value))
        mean_ic = float(np.mean(daily)) if daily else 0.0
        std = float(np.std(daily, ddof=1)) if len(daily) > 1 else 0.0
        rows.append(
            {
                "feature": feature,
                "mean_daily_rank_ic": mean_ic,
                "ic_ir": mean_ic / std if std > 1e-12 else 0.0,
                "days": len(daily),
                "coverage": float(len(pair) / len(base)) if len(base) else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values(["mean_daily_rank_ic", "coverage"], ascending=False).reset_index(drop=True)


def select_layer_features(
    frame: pd.DataFrame,
    layers: dict[str, list[str]],
    *,
    label_column: str,
    top_k: int,
    correlation_threshold: float,
) -> tuple[dict[str, list[str]], pd.DataFrame]:
    """Select non-redundant top X within each layer using only a train frame."""
    all_features = [column for columns in layers.values() for column in columns if column in frame.columns]
    ranking = rank_features_by_daily_ic(frame, all_features, label_column=label_column)
    selected: dict[str, list[str]] = {}
    for layer, columns in layers.items():
        candidates = ranking[ranking["feature"].isin(columns)].sort_values("mean_daily_rank_ic", ascending=False)
        kept: list[str] = []
        for feature in candidates["feature"]:
            if len(kept) >= top_k:
                break
            if _is_redundant(frame, feature, kept, correlation_threshold):
                continue
            kept.append(str(feature))
        selected[layer] = kept
    return selected, ranking


def candidate_layer_combinations(selected: dict[str, list[str]]) -> list[tuple[str, ...]]:
    """Generate layer combinations, excluding unavailable/empty layers."""
    names = [name for name, columns in selected.items() if columns]
    return [combo for size in range(1, len(names) + 1) for combo in combinations(names, size)]


def feature_columns_for_combo(selected: dict[str, list[str]], combo: Iterable[str]) -> list[str]:
    return [column for layer in combo for column in selected.get(layer, [])]


def evaluate_candidate(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    feature_columns: list[str],
    *,
    label_column: str,
    max_train_rows: int,
    seed: int,
    turnover_cost: float,
) -> dict[str, float]:
    """Fit on one past period and score an unseen period using ranking proxies only."""
    if not feature_columns or train.empty or evaluation.empty:
        return _empty_metrics()
    train = train.dropna(subset=[label_column]).copy()
    evaluation = evaluation.dropna(subset=[label_column]).copy()
    if max_train_rows and len(train) > max_train_rows:
        train = train.sample(max_train_rows, random_state=seed).sort_values(["date", "stock"])
    x_train = _clean_matrix(train, feature_columns)
    x_eval = _clean_matrix(evaluation, feature_columns)
    y_train = pd.to_numeric(train[label_column], errors="coerce").fillna(0.0)
    model = make_model("ridge", task="regression", random_state=seed)
    # Scale in-place with train-only moments; never fit transformation on evaluation data.
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0).replace(0.0, 1.0)
    model.fit((x_train - mean) / std, y_train)
    prediction = np.asarray(model.predict((x_eval - mean) / std), dtype=float)
    metrics = evaluate_predictions(
        pd.to_numeric(evaluation[label_column], errors="coerce").fillna(0.0),
        prediction,
        task="regression",
        dates=pd.to_datetime(evaluation["date"]),
        stocks=evaluation["stock"],
    )
    proxy = _selection_proxy(evaluation, prediction, label_column=label_column, turnover_cost=turnover_cost)
    return {**metrics, **proxy}


def candidate_score(metrics: dict[str, float]) -> float:
    """Conservative score: ranking quality, top-bucket excess, turnover and instability."""
    return float(
        100.0 * metrics.get("daily_rank_ic_mean", 0.0)
        + 25.0 * metrics.get("top_decile_excess_return", 0.0)
        - metrics.get("turnover", 0.0) * 0.10
        - max(0.0, -metrics.get("proxy_sharpe", 0.0)) * 0.01
    )


def _selection_proxy(frame: pd.DataFrame, prediction: np.ndarray, *, label_column: str, turnover_cost: float) -> dict[str, float]:
    scored = frame[["date", "stock", label_column]].copy()
    scored["prediction"] = prediction
    scored["date"] = pd.to_datetime(scored["date"])
    daily_rows: list[dict[str, float]] = []
    previous: set[str] | None = None
    for _, part in scored.groupby("date", sort=True):
        if len(part) < 20:
            continue
        count = max(1, int(np.ceil(len(part) * 0.10)))
        picked = part.nlargest(count, "prediction")
        chosen = set(picked["stock"].astype(str))
        turnover = 1.0 if previous is None else 1.0 - len(chosen & previous) / max(1, len(chosen | previous))
        daily_rows.append(
            {
                "top_return": float(pd.to_numeric(picked[label_column], errors="coerce").mean()),
                "universe_return": float(pd.to_numeric(part[label_column], errors="coerce").mean()),
                "turnover": turnover,
            }
        )
        previous = chosen
    if not daily_rows:
        return _empty_metrics()
    daily = pd.DataFrame(daily_rows)
    # Labels overlap at five sessions: this is a selection proxy, explicitly not a broker backtest.
    net_daily_proxy = (daily["top_return"] - turnover_cost * daily["turnover"]) / 5.0
    volatility = float(net_daily_proxy.std(ddof=1)) if len(net_daily_proxy) > 1 else 0.0
    equity = (1.0 + net_daily_proxy).cumprod()
    drawdown = equity / equity.cummax() - 1.0
    return {
        "top_decile_return": float(daily["top_return"].mean()),
        "top_decile_excess_return": float((daily["top_return"] - daily["universe_return"]).mean()),
        "turnover": float(daily["turnover"].mean()),
        "proxy_sharpe": float(net_daily_proxy.mean() / volatility * np.sqrt(252.0)) if volatility > 1e-12 else 0.0,
        "proxy_max_drawdown": float(drawdown.min()) if len(drawdown) else 0.0,
        "proxy_days": float(len(daily)),
    }


def _is_redundant(frame: pd.DataFrame, feature: str, kept: list[str], threshold: float) -> bool:
    if not kept:
        return False
    candidate = pd.to_numeric(frame[feature], errors="coerce")
    for other in kept:
        value = candidate.corr(pd.to_numeric(frame[other], errors="coerce"), method="spearman")
        if pd.notna(value) and abs(float(value)) >= threshold:
            return True
    return False


def _clean_matrix(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = frame[columns].copy().apply(pd.to_numeric, errors="coerce")
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _empty_metrics() -> dict[str, float]:
    return {
        "daily_rank_ic_mean": 0.0,
        "top_decile_return": 0.0,
        "top_decile_excess_return": 0.0,
        "turnover": 0.0,
        "proxy_sharpe": 0.0,
        "proxy_max_drawdown": 0.0,
        "proxy_days": 0.0,
    }


def _date(value: pd.Timestamp) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d")


assert set(column for values in FEATURE_LAYERS.values() for column in values) == set(DEFAULT_FEATURE_COLUMNS)
