#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Rolling Bayesian and Markov-state features for the AI Agent stack."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .feature_builder import build_ml_features


DEFAULT_PROB_MODEL_NAME = "rolling_bayes_markov_v1"


def enrich_with_probabilistic_predictions(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Append no-lookahead Bayesian and Markov scores to a daily factor frame.

    The model is intentionally local and rolling:
    - Naive Bayes is fitted from rows whose future label would already be known.
    - Markov transition probabilities are fitted from historical regime states.
    """
    cfg = config or {}
    horizon = int(cfg.get("horizon", 5))
    min_history = int(cfg.get("min_history", 80))
    bayes_weight = float(cfg.get("bayes_weight", 0.60))
    markov_weight = float(cfg.get("markov_weight", 0.40))
    alpha = float(cfg.get("laplace_alpha", 1.0))
    model_name = str(cfg.get("model_name") or DEFAULT_PROB_MODEL_NAME)

    out = build_ml_features(df)
    out = out.sort_values("date").reset_index(drop=True)
    close = pd.to_numeric(out["close"], errors="coerce")
    future_return = close.shift(-horizon) / close - 1.0
    labels = (future_return > 0).astype(float)

    feature_frame = _categorical_features(out)
    states = _market_states(out)

    rows = _rolling_probabilistic_rows(
        feature_frame=feature_frame,
        labels=labels,
        states=states,
        horizon=horizon,
        min_history=min_history,
        bayes_weight=bayes_weight,
        markov_weight=markov_weight,
        alpha=alpha,
        model_name=model_name,
    )

    prob = pd.DataFrame(rows)
    for col in prob.columns:
        out[col] = prob[col].values
    out.attrs["probabilistic_metadata"] = {
        "model_name": model_name,
        "model_type": "rolling_naive_bayes_markov",
        "horizon": horizon,
        "min_history": min_history,
        "score_column": "prob_score",
        "confidence_column": "prob_confidence",
        "prediction_column": "bayes_prob_up",
    }
    return out


def _neutral_row(model_name: str, state: str) -> dict[str, Any]:
    return {
        "prob_model_name": model_name,
        "bayes_prob_up": 0.5,
        "bayes_score": 0.0,
        "markov_state": str(state),
        "markov_next_state": str(state),
        "markov_state_prob": 0.0,
        "markov_bull_prob": 0.0,
        "markov_bear_prob": 0.0,
        "markov_score": 0.0,
        "prob_score": 0.0,
        "prob_confidence": 0.0,
    }


def _rolling_probabilistic_rows(
    feature_frame: pd.DataFrame,
    labels: pd.Series,
    states: pd.Series,
    horizon: int,
    min_history: int,
    bayes_weight: float,
    markov_weight: float,
    alpha: float,
    model_name: str,
) -> list[dict[str, Any]]:
    feature_cols = list(feature_frame.columns)
    feature_records = feature_frame.astype(str).to_dict("records")
    label_values = labels.to_numpy()
    state_values = states.astype(str).to_numpy()

    class_counts = {0: 0, 1: 0}
    feature_counts = {
        cls: {col: {} for col in feature_cols}
        for cls in class_counts
    }
    unique_values = {col: {} for col in feature_cols}
    rows: list[dict[str, Any]] = []

    state_names = sorted({"bull", "bear", "sideways", "volatile", "bull_high_vol", "bear_high_vol"})
    state_index = {state: idx for idx, state in enumerate(state_names)}
    transition_counts = np.zeros((len(state_names), len(state_names)), dtype=float)
    added_train_until = 0

    for idx in range(len(feature_records)):
        train_end = idx - horizon
        while added_train_until < max(train_end, 0):
            label = label_values[added_train_until]
            if pd.notna(label):
                cls = int(label)
                if cls in class_counts:
                    class_counts[cls] += 1
                    record = feature_records[added_train_until]
                    for col in feature_cols:
                        value = str(record[col])
                        feature_counts[cls][col][value] = feature_counts[cls][col].get(value, 0) + 1
                        unique_values[col][value] = unique_values[col].get(value, 0) + 1
            added_train_until += 1

        if idx >= 2:
            left = state_values[idx - 2]
            right = state_values[idx - 1]
            left_idx = state_index.get(left)
            right_idx = state_index.get(right)
            if left_idx is not None and right_idx is not None:
                transition_counts[left_idx, right_idx] += 1.0

        current_state = str(state_values[idx])
        n_train = class_counts[0] + class_counts[1]
        if train_end < min_history or n_train < min_history or not (class_counts[0] and class_counts[1]):
            rows.append(_neutral_row(model_name, current_state))
            continue

        prob_up = _incremental_naive_bayes_prob_up(
            feature_counts=feature_counts,
            unique_values=unique_values,
            class_counts=class_counts,
            current=feature_records[idx],
            feature_cols=feature_cols,
            alpha=alpha,
        )
        bayes_score = float(np.clip((prob_up - 0.5) * 2.0, -1.0, 1.0))

        transition_state, state_prob, bull_prob, bear_prob = _incremental_markov_next_state(
            transition_counts=transition_counts,
            state_names=state_names,
            state_index=state_index,
            current_state=current_state,
            history_len=idx,
            alpha=alpha,
        )
        markov_score = float(np.clip(bull_prob - bear_prob, -1.0, 1.0))
        combined = float(np.clip(bayes_weight * bayes_score + markov_weight * markov_score, -1.0, 1.0))
        confidence = float(np.clip(max(abs(bayes_score), abs(markov_score), abs(combined)), 0.0, 1.0))

        rows.append(
            {
                "prob_model_name": model_name,
                "bayes_prob_up": round(float(prob_up), 8),
                "bayes_score": round(bayes_score, 8),
                "markov_state": current_state,
                "markov_next_state": str(transition_state),
                "markov_state_prob": round(float(state_prob), 8),
                "markov_bull_prob": round(float(bull_prob), 8),
                "markov_bear_prob": round(float(bear_prob), 8),
                "markov_score": round(markov_score, 8),
                "prob_score": round(combined, 8),
                "prob_confidence": round(confidence, 8),
            }
        )
    return rows


def _incremental_naive_bayes_prob_up(
    feature_counts: dict[int, dict[str, dict[str, int]]],
    unique_values: dict[str, dict[str, int]],
    class_counts: dict[int, int],
    current: dict[str, Any],
    feature_cols: list[str],
    alpha: float = 1.0,
) -> float:
    log_probs: dict[int, float] = {}
    n = class_counts[0] + class_counts[1]
    for cls in [0, 1]:
        cls_count = class_counts[cls]
        prior = (cls_count + alpha) / (n + alpha * 2)
        log_prob = math.log(max(prior, 1e-12))
        for col in feature_cols:
            value = str(current[col])
            unique_count = max(len(unique_values[col]), 1)
            hit_count = feature_counts[cls][col].get(value, 0)
            likelihood = (hit_count + alpha) / (cls_count + alpha * unique_count)
            log_prob += math.log(max(likelihood, 1e-12))
        log_probs[cls] = log_prob

    max_log = max(log_probs.values())
    down = math.exp(log_probs[0] - max_log)
    up = math.exp(log_probs[1] - max_log)
    return up / (up + down) if (up + down) else 0.5


def _incremental_markov_next_state(
    transition_counts: np.ndarray,
    state_names: list[str],
    state_index: dict[str, int],
    current_state: str,
    history_len: int,
    alpha: float = 1.0,
) -> tuple[str, float, float, float]:
    if history_len < 3:
        return current_state, 0.0, 0.0, 0.0

    current_idx = state_index.get(current_state)
    row = transition_counts[current_idx] if current_idx is not None else transition_counts.mean(axis=0)
    probs = (row + alpha) / float(row.sum() + alpha * len(state_names))
    next_idx = int(np.argmax(probs))
    next_state = state_names[next_idx]
    state_prob = float(probs[next_idx])
    bull_prob = float(probs[state_index["bull"]] + probs[state_index["bull_high_vol"]])
    bear_prob = float(probs[state_index["bear"]] + probs[state_index["bear_high_vol"]] + 0.5 * probs[state_index["volatile"]])
    return next_state, state_prob, bull_prob, bear_prob


def _categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["ret_5d"] = _bucket(pd.to_numeric(df.get("return_5d", 0), errors="coerce"), [-0.05, -0.02, 0.0, 0.02, 0.05])
    out["ret_20d"] = _bucket(pd.to_numeric(df.get("return_20d", 0), errors="coerce"), [-0.10, -0.04, 0.0, 0.04, 0.10])
    out["ma20"] = _bucket(pd.to_numeric(df.get("ma20_ratio", 0), errors="coerce"), [-0.08, -0.03, 0.0, 0.03, 0.08])
    out["ma60"] = _bucket(pd.to_numeric(df.get("ma60_ratio", 0), errors="coerce"), [-0.12, -0.05, 0.0, 0.05, 0.12])
    out["rsi"] = _bucket(pd.to_numeric(df.get("rsi14", 50), errors="coerce"), [30, 40, 50, 60, 70])
    out["vol"] = _bucket(pd.to_numeric(df.get("volatility_20d", 0), errors="coerce"), [0.015, 0.025, 0.04, 0.06])
    out["volume"] = _bucket(pd.to_numeric(df.get("volume_ratio", 1), errors="coerce"), [0.6, 0.9, 1.2, 1.8])
    return out.fillna("missing").astype(str)


def _bucket(series: pd.Series, bins: list[float]) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    bucketed = pd.cut(values, bins=[-math.inf, *bins, math.inf], labels=False)
    return bucketed.astype("Int64").astype(str).where(values.notna(), "missing")


def _market_states(df: pd.DataFrame) -> pd.Series:
    ret_20d = pd.to_numeric(df.get("return_20d", 0), errors="coerce").fillna(0)
    ma20_ratio = pd.to_numeric(df.get("ma20_ratio", 0), errors="coerce").fillna(0)
    ma60_ratio = pd.to_numeric(df.get("ma60_ratio", 0), errors="coerce").fillna(0)
    volatility = pd.to_numeric(df.get("volatility_20d", 0), errors="coerce").fillna(0)
    high_vol = volatility > max(float(volatility.quantile(0.75)), 0.04)
    bull = (ret_20d > 0.04) & (ma20_ratio > 0) & (ma60_ratio > -0.02)
    bear = (ret_20d < -0.04) & (ma20_ratio < 0) & (ma60_ratio < 0.02)
    states = pd.Series("sideways", index=df.index, dtype=object)
    states.loc[bull] = "bull"
    states.loc[bear] = "bear"
    states.loc[high_vol & bull] = "bull_high_vol"
    states.loc[high_vol & bear] = "bear_high_vol"
    states.loc[high_vol & ~(bull | bear)] = "volatile"
    return states


def _naive_bayes_prob_up(features: pd.DataFrame, labels: pd.Series, current: pd.Series, alpha: float = 1.0) -> float:
    classes = [0, 1]
    log_probs: dict[int, float] = {}
    n = len(labels)
    for cls in classes:
        cls_mask = labels.eq(cls)
        cls_count = int(cls_mask.sum())
        prior = (cls_count + alpha) / (n + alpha * len(classes))
        log_prob = math.log(max(prior, 1e-12))
        cls_features = features.loc[cls_mask]
        for col in features.columns:
            values = features[col].astype(str)
            unique_count = max(int(values.nunique()), 1)
            hit_count = int((cls_features[col].astype(str) == str(current[col])).sum())
            likelihood = (hit_count + alpha) / (cls_count + alpha * unique_count)
            log_prob += math.log(max(likelihood, 1e-12))
        log_probs[cls] = log_prob

    max_log = max(log_probs.values())
    down = math.exp(log_probs[0] - max_log)
    up = math.exp(log_probs[1] - max_log)
    return up / (up + down) if (up + down) else 0.5


def _markov_next_state(history: pd.Series, current_state: str, alpha: float = 1.0) -> tuple[str, float, float, float]:
    clean = history.dropna().astype(str).reset_index(drop=True)
    states = sorted(set(clean.tolist()) | {"bull", "bear", "sideways", "volatile", "bull_high_vol", "bear_high_vol"})
    if len(clean) < 3:
        return current_state, 0.0, 0.0, 0.0

    transitions = pd.DataFrame(alpha, index=states, columns=states, dtype=float)
    for left, right in zip(clean.iloc[:-1], clean.iloc[1:]):
        transitions.loc[left, right] += 1.0
    row = transitions.loc[current_state] if current_state in transitions.index else transitions.mean(axis=0)
    probs = row / row.sum()
    next_state = str(probs.idxmax())
    state_prob = float(probs.max())
    bull_prob = float(probs.get("bull", 0.0) + probs.get("bull_high_vol", 0.0))
    bear_prob = float(probs.get("bear", 0.0) + probs.get("bear_high_vol", 0.0) + 0.5 * probs.get("volatile", 0.0))
    return next_state, state_prob, bull_prob, bear_prob
