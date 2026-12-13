"""Develop absolute open-to-open forecasts and matched RAG model ablations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.run_context import RunContext
from my_strategy.latent_quant import models
from my_strategy.latent_quant.domestic_runner import FrozenInputs, _sha
from my_strategy.validation.leakage import validate_feature_columns_no_lookahead

from .rag_training_models import _calibrate_rag, _fold_rows, _native_fit, _reference, _score
from .rag_training_panel import BASE_FEATURES, LABEL_HORIZON, STRUCTURE_FEATURES
from .rag_training_retrieval import NUMERIC_FEATURES
from .runner import Window, _write_table, write_json


LOG = logging.getLogger(__name__)
SCHEMA = "khquant_rag_optimization_models_v1"
ABSOLUTE_TARGET_KIND = "gross_stock_return_t1_open_to_t6_open"
ABSOLUTE_ARM = "absolute"
REFERENCE_ARMS = ("numeric", "structure", "online_knn")
PREDICTION_FIELDS = (*models.QUANTILE_COLUMNS, "score")
_STRUCTURED = (*BASE_FEATURES, *STRUCTURE_FEATURES)
_NUMERIC = (*_STRUCTURED, *NUMERIC_FEATURES)
_RESERVED = {"stock", "date", "target", "absolute_target", "trade_date", "label_end", "signal_eligible"}


def absolute_open_targets(frame: pd.DataFrame, calendar: pd.DatetimeIndex, *, through: pd.Timestamp) -> pd.Series:
    """Rebuild executable gross labels from certified adjusted entry and exit opens.

    The valid source rows and the endpoint prices both stop at `through`.
    A relative label is required because that frozen label also certifies benchmark
    availability and the opening-price dates for the shared research population.
    """
    cutoff = pd.Timestamp(through)
    sessions = calendar[calendar <= cutoff]
    if sessions.empty or not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("Absolute-return labels need an ordered and unique trading calendar")
    history = frame.loc[frame["date"].le(cutoff)]
    if history.duplicated(["stock", "date"]).any() or not history.index.is_unique:
        raise ValueError("Absolute-return labels need unique stock/date rows")
    eligible = history["signal_eligible"].eq(True) & np.isfinite(history["target"]) & history["label_end"].le(cutoff)
    signals = history.loc[eligible]
    trading_days = pd.Series(sessions, index=sessions)
    entry = signals["date"].map(trading_days.shift(-1))
    exit_ = signals["date"].map(trading_days.shift(-(LABEL_HORIZON + 1)))
    if not signals["trade_date"].eq(entry).all() or not signals["label_end"].eq(exit_).all():
        raise ValueError("Absolute-return labels require the certified T+1/T+6 opening dates")

    tradable = history["has_trade_price"].eq(True) & history["trade_open"].gt(0) & history["volume"].gt(0)
    verified = np.isfinite(history["trade_open"]) & np.isfinite(history["open"]) & history["open"].gt(0)
    prices = history.assign(_executable_open=history["open"].where(tradable & verified)).set_index(["stock", "date"])
    entry_keys = pd.MultiIndex.from_arrays([signals["stock"], entry])
    exit_keys = pd.MultiIndex.from_arrays([signals["stock"], exit_])
    opening = prices["_executable_open"]
    returns = opening.reindex(exit_keys).to_numpy() / opening.reindex(entry_keys).to_numpy() - 1
    result = pd.Series(np.nan, index=frame.index, name="absolute_target", dtype=float)
    result.loc[signals.index] = returns
    return result


def _checked_forecast(forecast: pd.DataFrame, evaluation: pd.DataFrame) -> pd.DataFrame:
    if not forecast.index.is_unique or not forecast.index.sort_values().equals(evaluation.index.sort_values()):
        raise ValueError("Forecasts must match the frozen eligible stock/date index")
    aligned = forecast.loc[evaluation.index, list(PREDICTION_FIELDS)].copy()
    if not np.isfinite(aligned.to_numpy(dtype=float)).all() or not aligned["score"].eq(aligned["q50"]).all():
        raise ValueError("Forecasts must have finite calibrated quantiles and Q50 scores")
    if not aligned["q10"].le(aligned["q50"]).all() or not aligned["q50"].le(aligned["q90"]).all():
        raise ValueError("Forecast quantiles must be ordered")
    return aligned


def _cutoff_panel(data: FrozenInputs, panel: pd.DataFrame, window: Window) -> pd.DataFrame:
    dates = window.evaluate
    if (dates.empty or not dates.is_monotonic_increasing or not dates.is_unique
            or not dates.isin(data.sessions).all()
            or not window.train_start < window.valid_start < window.calibration_start < dates[0]):
        raise ValueError("Forecasts require a chronological window on the frozen trading calendar")
    sealed = data.frame.loc[data.frame["date"].le(dates[-1])]
    if not panel.index.is_unique or not sealed.index.isin(panel.index).all():
        raise ValueError("Feature panel does not cover the entire authorized frozen window")
    frame = panel.loc[sealed.index].copy()
    if not frame[["stock", "date"]].equals(sealed[["stock", "date"]]):
        raise ValueError("Feature panel does not preserve frozen stock/date keys")
    for key in ("target", "trade_date", "label_end", "signal_eligible"):
        frame[key] = sealed[key]
    frame["target"] = frame["target"].where(frame["label_end"].le(dates[-1]))
    return frame


def fit_variant(
    frame: pd.DataFrame, window: Window, context: RunContext, *, arm: str, features: Sequence[str],
    available: str | None = None, fallback: pd.DataFrame | None = None, fallback_name: str | None = None,
    target_kind: str = "excess_return_5d_vs_csi300_next_open", device: str = "CPU", iterations: int = 120,
    threads: int = 6,
) -> tuple[pd.DataFrame, dict]:
    """Fit one matched-budget model using only the fold's purged training labels."""
    device = device.upper()
    if device not in {"CPU", "GPU"} or min(iterations, threads) < 1:
        raise ValueError("Forecasts need CPU or GPU and a positive tree/thread budget")
    if (not features or len(set(features)) != len(features) or _RESERVED.intersection(features)
            or not validate_feature_columns_no_lookahead(list(features))["ok"]):
        raise ValueError("Model features must be distinct and exclude identity, labels and future-named values")
    if (available is None) != (fallback is None):
        raise ValueError("A conditional RAG model needs both readiness and a calibrated fallback")
    missing = set(features).difference(frame.columns)
    if available is not None and available not in frame:
        missing.add(available)
    if missing:
        raise ValueError(f"Optimization feature panel missing columns: {sorted(missing)}")

    train, valid, cal, evaluation = _fold_rows(frame.loc[frame["date"].le(window.evaluate[-1])], window)
    live = pd.concat([cal, evaluation])
    rows = pd.concat([valid, live])
    LOG.info("%s | optimization fit %s | eval rows=%d", window.period, arm, len(evaluation))
    values, details = _native_fit(train, rows, features, context=context, window=window.period,
                                  arm=arm, device=device, iterations=iterations, threads=threads)
    labels = cal["target"].to_numpy(dtype=float)
    if available is None:
        prediction, calibration = models._calibrate(values[len(valid):], labels)
        coverage = None
    else:
        baseline = _checked_forecast(fallback, evaluation)
        prediction, calibration, used = _calibrate_rag(
            values[len(valid):], labels, live[available].eq(1).to_numpy(dtype=bool),
            baseline[list(models.QUANTILE_COLUMNS)].to_numpy(),
        )
        calibration["fallback"] = fallback_name or "frozen_numeric"
        if calibration["method"] == "structure_only":
            calibration["method"] = "fallback_only"
        coverage = {
            "train_available": int(train[available].eq(1).sum()),
            "evaluation_available": int(evaluation[available].eq(1).sum()),
            "evaluation_used": int(used.sum()), "evaluation_rows": len(evaluation),
        }
    validation = models._prediction_table(np.sort(values[:len(valid)], axis=1), valid.index)
    prediction = models._prediction_table(prediction, evaluation.index)
    return prediction, {
        **details, "optimization_schema": SCHEMA, "target_kind": target_kind,
        "training_stages": {
            name: models._sample_evidence(rows)
            for name, rows in (("train", train), ("validation", valid), ("calibration", cal))
        },
        "raw_validation": _score(valid[["date", "target"]].join(validation)),
        "calibration": calibration, "retrieval_coverage": coverage,
    }


def forecasts_for_windows(
    data: FrozenInputs, panel: pd.DataFrame, windows: Sequence[Window], context: RunContext, *,
    frozen_forecasts: Mapping[str, Mapping[str, pd.DataFrame]] | None = None,
    variants: Mapping[str, tuple[Sequence[str], str]] | None = None,
    device: str = "CPU", iterations: int = 120, threads: int = 6,
) -> tuple[dict[str, dict[str, pd.DataFrame]], dict]:
    """Return score tables only for the explicitly supplied evaluation windows.

    In development keep the original relative scores unchanged. A newly supplied
    locked window can use the same model settings and causal online reference.
    """
    frozen_forecasts = frozen_forecasts or {}
    variants = variants or {}
    if not windows or len({window.period for window in windows}) != len(windows):
        raise ValueError("Pass explicitly authorized windows with unique period names")
    if set(variants).intersection((*REFERENCE_ARMS, ABSOLUTE_ARM)):
        raise ValueError("Variant names must differ from the frozen reference and absolute arms")
    if any(len(columns) != len(NUMERIC_FEATURES) for columns, _ in variants.values()):
        raise ValueError("RAG arms must have the same input width as the numeric reference")
    scores, lineage = {}, {}
    fit_options = {"device": device, "iterations": iterations, "threads": threads}
    for window in windows:
        frame = _cutoff_panel(data, panel, window)
        train, _, cal, evaluation = _fold_rows(frame, window)
        archived = frozen_forecasts.get(window.period)
        if archived is not None:
            if not set(REFERENCE_ARMS).issubset(archived):
                raise ValueError(f"{window.period} requires all three archived reference scores")
            output = {name: _checked_forecast(archived[name], evaluation) for name in REFERENCE_ARMS}
            details = {name: {"origin": "frozen_study", "evaluation_rows": len(evaluation)} for name in REFERENCE_ARMS}
        else:
            structure, structure_info = fit_variant(
                frame, window, context, arm="structure", features=_STRUCTURED, **fit_options,
            )
            numeric, numeric_info = fit_variant(
                frame, window, context, arm="numeric", features=_NUMERIC, available=NUMERIC_FEATURES[-1],
                fallback=structure, fallback_name="calibrated_structure", **fit_options,
            )
            knn, knn_info = _reference(train, cal, evaluation, frame)
            output = {"structure": structure, "numeric": numeric, "online_knn": knn}
            details = {"structure": structure_info, "numeric": numeric_info, "online_knn": knn_info}
        for arm, (columns, ready) in variants.items():
            output[arm], details[arm] = fit_variant(
                frame, window, context, arm=arm, features=(*_STRUCTURED, *columns), available=ready,
                fallback=output["numeric"], **fit_options,
            )
        absolute = absolute_open_targets(data.frame, data.sessions, through=window.evaluate[-1])
        absolute_frame = frame.assign(target=absolute.reindex(frame.index))
        output[ABSOLUTE_ARM], details[ABSOLUTE_ARM] = fit_variant(
            absolute_frame, window, context, arm=ABSOLUTE_ARM, features=_NUMERIC,
            target_kind=ABSOLUTE_TARGET_KIND, **fit_options,
        )
        for name, values in output.items():
            output[name] = _checked_forecast(values, evaluation)
            folder = context.subdir("models", window.period, name)
            _write_table(folder / "optimization_forecasts.parquet", evaluation[["stock", "date"]].join(output[name]))
            write_json(folder / "optimization_model.json", details[name])
        scores[window.period] = output
        lineage[window.period] = {
            "first_session": window.evaluate[0].date().isoformat(),
            "last_session": window.evaluate[-1].date().isoformat(),
            "models": details,
        }
    return scores, {
        "schema": SCHEMA, "source_code_sha256": _sha(Path(__file__)), "windows": lineage,
        "supplied_frozen_windows": [window.period for window in windows if window.period in frozen_forecasts],
    }
