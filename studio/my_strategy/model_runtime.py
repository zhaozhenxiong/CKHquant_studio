"""Load optional ML/DL models and expose auditable runtime state."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from my_strategy.deep_learning.predictor import enrich_with_deep_predictions
from my_strategy.ml.predictor import enrich_with_ml_predictions


LOGGER = logging.getLogger(__name__)


def enrich_configured_model_predictions(
    factors: pd.DataFrame,
    agents: dict[str, Any],
    runtime_context: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, str]]]:
    """Append configured ML/DL predictions and per-row availability states."""
    out = factors.copy()
    context = runtime_context or {}
    out, ml_runtime = _apply_ml(out, agents, context.get("ml_disabled_reason", "disabled by configuration"))
    out, dl_runtime = _apply_dl(out, agents, context.get("dl_disabled_reason", "disabled by configuration"))
    runtime = {"ml": ml_runtime, "deep_learning": dl_runtime}
    out.attrs["model_runtime"] = runtime
    return out, runtime


def _apply_ml(factors: pd.DataFrame, agents: dict[str, Any], disabled_reason: str) -> tuple[pd.DataFrame, dict[str, str]]:
    ml_cfg = agents.setdefault("ml", {})
    score_cfg = agents.setdefault("ml_score", {})
    model_name = str(ml_cfg.get("model_name", "") or "")
    if not bool(ml_cfg.get("enabled", False)):
        score_cfg["enabled"] = False
        return _set_state(factors, "ml", "disabled", disabled_reason, model_name)
    if not model_name:
        ml_cfg["enabled"] = False
        score_cfg["enabled"] = False
        return _set_state(factors, "ml", "misconfigured", "enabled but model_name is empty", "")
    try:
        out = enrich_with_ml_predictions(factors, model_name, ml_cfg.get("model_root"))
        metadata = out.attrs.get("ml_metadata", {})
        prediction_column = str(metadata.get("prediction_column") or ml_cfg.get("prediction_column", ""))
        if prediction_column:
            ml_cfg["prediction_column"] = prediction_column
            score_cfg["prediction_column"] = prediction_column
        if metadata.get("prediction_kind") == "cross_sectional_rank_score":
            ml_cfg["score_column"] = "ml_score"
            ml_cfg["confidence_column"] = "ml_confidence"
            score_cfg["score_column"] = "ml_score"
            score_cfg["confidence_column"] = "ml_confidence"
        score_cfg["enabled"] = True
    except Exception as exc:
        LOGGER.warning("ML model load failed model=%s error=%s", model_name, exc)
        ml_cfg["enabled"] = False
        score_cfg["enabled"] = False
        return _set_state(factors, "ml", "load_failed", str(exc), model_name)

    available = pd.to_numeric(out.get("ml_score", pd.Series(np.nan, index=out.index)), errors="coerce").notna()
    return _set_ready_or_missing(out, "ml", available, model_name)


def _apply_dl(factors: pd.DataFrame, agents: dict[str, Any], disabled_reason: str) -> tuple[pd.DataFrame, dict[str, str]]:
    dl_cfg = agents.setdefault("deep_learning", {})
    model_name = str(dl_cfg.get("model_name", "") or "")
    if not bool(dl_cfg.get("enabled", False)):
        return _set_state(factors, "dl", "disabled", disabled_reason, model_name)
    if not model_name:
        dl_cfg["enabled"] = False
        return _set_state(factors, "dl", "misconfigured", "enabled but model_name is empty", "")
    try:
        out = enrich_with_deep_predictions(factors, model_name, dl_cfg.get("model_root"))
        metadata = out.attrs.get("dl_metadata", {})
        dl_cfg["prediction_column"] = metadata.get("prediction_column", "dl_prediction")
        dl_cfg["score_column"] = metadata.get("score_column", "dl_score")
        dl_cfg["confidence_column"] = metadata.get("confidence_column", "dl_confidence")
        dl_cfg["model_type"] = metadata.get("model_type", "")
        lookback = max(int(metadata.get("lookback", 1)), 1)
    except Exception as exc:
        LOGGER.warning("DL model load failed model=%s error=%s", model_name, exc)
        dl_cfg["enabled"] = False
        return _set_state(factors, "dl", "load_failed", str(exc), model_name)

    available = pd.to_numeric(out.get("dl_score", pd.Series(np.nan, index=out.index)), errors="coerce").notna()
    warmup = pd.Series(np.arange(len(out)) < lookback - 1, index=out.index)
    state = pd.Series("prediction_missing", index=out.index, dtype="object")
    reason = pd.Series("model returned no finite score", index=out.index, dtype="object")
    state.loc[warmup] = "warmup"
    reason.loc[warmup] = f"requires {lookback} observations"
    state.loc[available] = "ready"
    reason.loc[available] = "prediction available"
    out["dl_status"] = state
    out["dl_reason"] = reason
    out["dl_model_name"] = model_name
    return out, {"status": _latest(state), "reason": str(reason.iloc[-1]), "model_name": model_name}


def _set_ready_or_missing(
    factors: pd.DataFrame,
    prefix: str,
    available: pd.Series,
    model_name: str,
) -> tuple[pd.DataFrame, dict[str, str]]:
    out = factors.copy()
    state = pd.Series("prediction_missing", index=out.index, dtype="object")
    reason = pd.Series("model returned no finite score", index=out.index, dtype="object")
    state.loc[available] = "ready"
    reason.loc[available] = "prediction available"
    out[f"{prefix}_status"] = state
    out[f"{prefix}_reason"] = reason
    out[f"{prefix}_model_name"] = model_name
    return out, {"status": _latest(state), "reason": str(reason.iloc[-1]), "model_name": model_name}


def _set_state(
    factors: pd.DataFrame,
    prefix: str,
    status: str,
    reason: str,
    model_name: str,
) -> tuple[pd.DataFrame, dict[str, str]]:
    out = factors.copy()
    out[f"{prefix}_status"] = status
    out[f"{prefix}_reason"] = reason
    out[f"{prefix}_model_name"] = model_name
    return out, {"status": status, "reason": reason, "model_name": model_name}


def _latest(state: pd.Series) -> str:
    return str(state.iloc[-1]) if not state.empty else "prediction_missing"
