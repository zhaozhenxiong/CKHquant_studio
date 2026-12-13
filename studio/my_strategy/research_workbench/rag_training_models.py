"""Matched, purged quantile training and execution study for daily-bar RAG features."""

from __future__ import annotations

from dataclasses import asdict, replace
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from my_strategy.core.run_context import RunContext, stable_hash
from my_strategy.latent_quant import models
from my_strategy.latent_quant.domestic_runner import FrozenInputs, _sha
from my_strategy.latent_quant.evaluation import paired_block_interval, score_quantiles
from my_strategy.latent_quant.execution import StudyCostModel
from my_strategy.latent_quant.runner import COSTS, PORTFOLIO, _summary_table
from my_strategy.latent_quant.signal_experts import forecast_experts
from my_strategy.validation.leakage import validate_feature_columns_no_lookahead

from . import expert_research
from .runner import Window, _write_table, write_json


LOG = logging.getLogger(__name__)
SCHEMA = "khquant_rag_training_models_v1"
ARMS = ("kline", "structure", "numeric", "mixed")
KNN_ARM = "online_knn"
KNN_ENGINE = "online_knn_volume_trend"
CONTRASTS = {
    "structure_vs_kline": ("structure", "kline"),
    "numeric_vs_structure": ("numeric", "structure"),
    "mixed_vs_structure": ("mixed", "structure"),
    "mixed_vs_numeric": ("mixed", "numeric"),
    "mixed_vs_online_knn": ("mixed", KNN_ARM),
}


def _fold_rows(frame: pd.DataFrame, window: Window) -> tuple[pd.DataFrame, ...]:
    eligible = frame["signal_eligible"].eq(True)
    settled = eligible & np.isfinite(frame["target"]) & frame["label_end"].gt(frame["date"])
    fit, valid, cal = (frame.loc[mask & settled] for mask in window.masks(frame))
    evaluation = frame.loc[eligible & frame["date"].isin(window.evaluate)]
    if any(rows.empty for rows in (fit, valid, cal, evaluation)):
        raise ValueError(f"{window.period} lacks eligible fit, validation, calibration or evaluation rows")
    sessions = pd.DatetimeIndex(evaluation["date"].unique()).sort_values()
    if not sessions.equals(window.evaluate):
        raise ValueError(f"{window.period} does not cover the entire evaluation calendar")
    return fit, valid, cal, evaluation


def _score(joined: pd.DataFrame) -> dict:
    score = score_quantiles(joined)
    scored = joined.dropna(subset=["target", "q50"])
    if len(scored):
        ranked = scored[["date", "target", "q50"]].copy()
        ranks = ranked.groupby("date")[["target", "q50"]].rank()
        correlations = ranks.assign(date=ranked["date"]).groupby("date").corr()
        daily_ic = correlations.loc[(slice(None), "q50"), "target"].dropna()
    else:
        daily_ic = pd.Series(dtype=float)
    return {
        **score, "all_signal_rows": len(joined),
        "mean_daily_spearman_rank_ic": float(daily_ic.mean()) if len(daily_ic) else None,
        "rank_ic_days": len(daily_ic),
    }


def _native_fit(
    train: pd.DataFrame, rows: pd.DataFrame, features: Sequence[str], *, context: RunContext,
    window: str, arm: str, device: str, iterations: int, threads: int,
) -> tuple[np.ndarray, dict]:
    import catboost

    training_matrix = models._matrix(train, features)
    prediction_matrix = models._matrix(rows, features)
    common = {
        "task_type": device, "iterations": iterations, "depth": 5, "learning_rate": 0.05,
        "random_seed": context.seed, "thread_count": threads, "allow_writing_files": False,
        "verbose": False,
    }
    if device == "GPU":
        common["devices"] = "0"
    folder = context.subdir("models", window, arm)
    files, predictions, trees = {}, [], {}
    for name, level in zip(models.QUANTILE_COLUMNS, models.QUANTILE_LEVELS, strict=True):
        model = catboost.CatBoostRegressor(loss_function=f"Quantile:alpha={level}", **common)
        model.fit(training_matrix, train["target"])
        predictions.append(model.predict(prediction_matrix, thread_count=threads))
        trees[name] = int(model.tree_count_)
        destination = folder / f"{name}.cbm"
        temporary = destination.with_suffix(".cbm.tmp")
        model.save_model(str(temporary), format="cbm")
        temporary.replace(destination)
        files[name] = {"path": destination.relative_to(context.run_dir()).as_posix(), "sha256": _sha(destination)}
    all_predictions = np.column_stack(predictions)
    if not np.isfinite(all_predictions).all():
        raise RuntimeError(f"{window}/{arm} produced non-finite CatBoost predictions")
    identity = {"schema": SCHEMA, "run_id": context.run_id, "data_version": context.data_version,
                "fold": window, "arm": arm, "features": list(features), "files": files}
    return all_predictions, {
        **identity, "model_version": stable_hash(identity), "catboost_version": catboost.__version__,
        "params": common, "tree_counts": trees, "quantile_levels": list(models.QUANTILE_LEVELS),
    }


def _calibrate_rag(
    values: np.ndarray, labels: np.ndarray, ready: np.ndarray, fallback: np.ndarray,
) -> tuple[np.ndarray, dict, np.ndarray]:
    count = len(labels)
    cal_ready, evaluation_ready = ready[:count], ready[count:]
    result = fallback.copy()
    if cal_ready.any() and evaluation_ready.any():
        selected = np.concatenate((values[:count][cal_ready], values[count:][evaluation_ready]))
        result[evaluation_ready], info = models._calibrate(selected, labels[cal_ready])
        return result, {**info, "fallback": "calibrated_structure"}, evaluation_ready
    return result, {"method": "structure_only", "rows": int(cal_ready.sum()),
                    "reason": "no_enabled_calibration_or_evaluation_rows", "fallback": "calibrated_structure"}, (
        np.zeros(len(result), dtype=bool)
    )


def _reference(
    train: pd.DataFrame, calibration: pd.DataFrame, evaluation: pd.DataFrame, signal_history: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    # Evaluation observations can enter this causal online baseline once their labels mature.
    live_rows = evaluation.copy()
    live_rows.loc[live_rows["label_end"].gt(evaluation["date"].max()), "target"] = np.nan
    queries = pd.concat([calibration, live_rows])
    forecast = forecast_experts(train, queries, names=(KNN_ENGINE,), signal_history=signal_history,
                                knn_provenance=True)[KNN_ENGINE]
    values, calibration_evidence = models._calibrate(forecast.quantiles, calibration["target"].to_numpy(dtype=float))
    has_neighbors = forecast.provenance.loc[evaluation.index, "knn_method"].eq("neighbor")
    details = {
        "status": "ready" if has_neighbors.any() else "conditional_only",
        "evaluation_rows": len(evaluation), "neighbor_rows": int(has_neighbors.sum()),
        "neighbor_fraction": float(has_neighbors.mean()), "signal": forecast.evidence,
        "calibration": calibration_evidence, "schema": SCHEMA, "engine": KNN_ENGINE,
    }
    return models._prediction_table(values, evaluation.index).assign(knn_neighbor_used=has_neighbors), details


def _available(rows: pd.DataFrame, arm: str) -> np.ndarray:
    return rows[f"rag_{arm}_available"].eq(1).to_numpy(dtype=bool)


def _run_fold(
    data: FrozenInputs, frame: pd.DataFrame, window: Window, context: RunContext, features: dict,
    *, device: str, iterations: int, threads: int, include_knn: bool,
) -> tuple[dict, dict, dict]:
    train, valid, cal, evaluation = _fold_rows(frame, window)
    rows = pd.concat([valid, cal, evaluation])
    labels = cal["target"].to_numpy(dtype=float)
    common = evaluation[["date", "stock", "trade_date", "label_end", "target"]].copy()
    common["scored"] = common["target"].notna() & common["label_end"].le(window.evaluate[-1])
    common["target"] = common["target"].where(common["scored"])
    if not common["scored"].any():
        raise ValueError(f"{window.period} has no strictly comparable evaluation outcomes")

    folder = context.subdir("backtests", window.period)
    raw_structure, calibrated_structure = None, None
    arms, predictions = {}, {}
    returns = {cost: {} for cost in COSTS}
    policy = replace(PORTFOLIO, selection_mode="cross_sectional_rank", min_score=None)
    cost_model = StudyCostModel()
    reference = {"status": "disabled"}

    def persist(arm: str, prediction: pd.DataFrame, details: dict) -> None:
        joined = common.join(prediction, validate="one_to_one")
        realized, net = expert_research._execution(data, prediction["score"], window.evaluate, context,
                                                  folder, arm, policy, cost_model)
        _write_table(folder / f"{arm}_predictions.parquet", joined)
        write_json(context.subdir("models", window.period, arm) / "model.json", details)
        arms[arm] = {"prediction": _score(joined), "execution": realized, "model": details}
        for cost, curve in net.items():
            returns[cost][arm] = curve
        predictions[arm] = joined

    for arm in ARMS:
        LOG.info("%s | fitting %s | eval rows=%d", window.period, arm, len(evaluation))
        values, details = _native_fit(train, rows, features[arm], context=context, window=window.period,
                                      arm=arm, device=device, iterations=iterations, threads=threads)
        raw_validation, raw_live = values[:len(valid)], values[len(valid):]
        if arm == "structure":
            raw_structure = raw_validation
        if arm in {"numeric", "mixed"}:
            valid_ready = _available(valid, arm)
            validation_values = np.where(valid_ready[:, None], raw_validation, raw_structure)
            calibrated, calibration, used = _calibrate_rag(raw_live, labels, _available(rows.iloc[len(valid):], arm),
                                                          calibrated_structure)
            details["rag_coverage"] = {
                "train_available": int(_available(train, arm).sum()), "train_rows": len(train),
                "evaluation_available": int(_available(evaluation, arm).sum()), "evaluation_rows": len(evaluation),
                "evaluation_used": int(used.sum()), "evaluation_used_fraction": float(used.mean()),
            }
        else:
            validation_values = raw_validation
            calibrated, calibration = models._calibrate(raw_live, labels)
            used = np.ones(len(evaluation), dtype=bool)
        if arm == "structure":
            calibrated_structure = calibrated
        validation_predictions = models._prediction_table(np.sort(validation_values, axis=1), valid.index)
        details["validation"] = _score(valid[["date", "target"]].join(validation_predictions))
        details["calibration"] = calibration
        prediction = models._prediction_table(calibrated, evaluation.index)
        if arm in {"numeric", "mixed"}:
            prediction["rag_used"] = used
        persist(arm, prediction, details)

    if include_knn:
        LOG.info("%s | existing causal online KNN reference", window.period)
        try:
            prediction, reference = _reference(train, cal, evaluation, frame)
        except (RuntimeError, ValueError) as error:
            LOG.warning("%s KNN reference unavailable: %s", window.period, error)
            reference = {"status": "unavailable", "reason": str(error)}
        else:
            persist(KNN_ARM, prediction, reference)

    fold = {
        "period": window.period, "evaluation_start": window.evaluate[0].date().isoformat(),
        "evaluation_end": window.evaluate[-1].date().isoformat(), "evaluation_sessions": len(window.evaluate),
        "stages": {name: models._sample_evidence(part) for name, part in
                   (("train", train), ("validation", valid), ("calibration", cal))},
        "shared_rows": {"evaluation": len(evaluation), "scored": int(common["scored"].sum())}, "arms": arms,
        "online_knn": reference,
        "contrasts": _contrasts([returns], context.seed),
    }
    write_json(context.subdir("reports") / f"{window.period}_training.json", fold)
    return fold, returns, predictions


def _contrasts(returns: list[dict], seed: int) -> dict:
    result = {}
    for name, (candidate, reference) in CONTRASTS.items():
        if not all(candidate in fold["double"] and reference in fold["double"] for fold in returns):
            continue
        result[name] = {
            cost: paired_block_interval([(fold[cost][candidate], fold[cost][reference]) for fold in returns],
                                        seed=seed, block_size=20)
            for cost in COSTS
        }
    return result


def _pooled(folds: list[dict], returns: list[dict], predictions: list[dict], seed: int) -> dict:
    names = sorted(set.intersection(*(set(part) for part in predictions)))
    arms = {}
    for arm in names:
        score = _score(pd.concat([part[arm] for part in predictions]))
        execution = {}
        for cost in COSTS:
            series = pd.concat([part[cost][arm] for part in returns])
            if not series.index.is_unique:
                raise ValueError("Pooled evaluation sessions must not overlap")
            equity = np.r_[1.0, (1 + series.to_numpy()).cumprod()]
            execution[cost] = {
                "total_return": float(equity[-1] - 1),
                "max_drawdown": float((equity / np.maximum.accumulate(equity) - 1).min()),
                "worst_fold_max_drawdown": min(fold["arms"][arm]["execution"][cost]["max_drawdown"] for fold in folds),
                "days": len(series),
                "trade_count": sum(fold["arms"][arm]["execution"][cost]["trade_count"] for fold in folds),
            }
        arms[arm] = {"prediction": score, "execution": execution}
    return {"arms": arms, "contrasts": _contrasts(returns, seed), "nav_basis": "chain_returns_from_independently_reset_folds"}


def run_training(
    data: FrozenInputs, frame: pd.DataFrame, context: RunContext, *, device: str = "CPU", iterations: int = 120,
    threads: int = 4, start: str | None = None, end: str | None = None, include_knn: bool = True,
    base_features: Sequence[str] | None = None, structure_features: Sequence[str] | None = None,
    numeric_features: Sequence[str] | None = None, mixed_features: Sequence[str] | None = None,
) -> dict:
    """Train four matched arms and persist models, execution ledgers and matched metrics."""
    from . import rag_training_panel, rag_training_retrieval

    device = device.upper()
    if device not in {"CPU", "GPU"} or min(iterations, threads) < 1:
        raise ValueError("Study needs CPU or GPU and a positive fixed tree/thread budget")
    if not data.frame.index.equals(frame.index) or not data.frame[["date", "stock"]].equals(frame[["date", "stock"]]):
        raise ValueError("Training must preserve the frozen execution panel's stock/date row keys")
    if not frame.index.is_unique or frame[["date", "stock"]].duplicated().any():
        raise ValueError("Frozen training requires unique stock/date keys")
    if (start is None) != (end is None):
        raise ValueError("To override evaluation dates supply both start and end")
    spec = {"start": start, "end": end} if start is not None else None
    if end is not None and pd.Timestamp(end) > data.sessions[-1]:
        raise ValueError("Evaluation ends after the last sealed calendar session")
    windows = expert_research.plan_expert_calendar(data.sessions, spec)
    if len(windows) != 3 or any(len(window.evaluate) < 20 for window in windows):
        raise ValueError("The study requires three nontrivial, disjoint evaluation folds")
    base = tuple(base_features or rag_training_panel.BASE_FEATURES)
    structure = base + tuple(structure_features or rag_training_panel.STRUCTURE_FEATURES)
    numeric = tuple(numeric_features or rag_training_retrieval.NUMERIC_FEATURES)
    mixed = tuple(mixed_features or rag_training_retrieval.MIXED_FEATURES)
    if len(numeric) != len(mixed):
        raise ValueError("Numeric and mixed arms must have the same number of retrieval features")
    features = {"kline": base, "structure": structure, "numeric": structure + numeric, "mixed": structure + mixed}
    all_features = set().union(*features.values())
    missing = all_features.union({"rag_numeric_available", "rag_mixed_available"}) - set(frame.columns)
    if missing:
        raise ValueError(f"Training features missing from the panel: {sorted(missing)}")
    suspicious = all_features.intersection({"date", "stock", "target", "trade_date", "label_end", "absolute_target"})
    if suspicious or any(len(set(columns)) != len(columns) for columns in features.values()):
        raise ValueError("Model features cannot include target, identity, timing keys or duplicate columns")
    feature_check = validate_feature_columns_no_lookahead(sorted(all_features))
    if not feature_check["ok"]:
        raise ValueError(f"Training feature names failed the future-function check: {feature_check}")

    outcomes = [_run_fold(data, frame, window, context, features, device=device, iterations=iterations, threads=threads,
                          include_knn=include_knn) for window in windows]
    folds, returns, predictions = map(list, zip(*outcomes, strict=True))
    report = {
        "schema": SCHEMA, "source_code_sha256": _sha(Path(__file__)), "run": context.to_dict(),
        "target_kind": "excess_return_5d_vs_csi300_next_open", "features": features, "feature_check": feature_check,
        "training": {"device": device, "iterations_per_quantile": iterations, "threads": threads,
                     "seed": context.seed, "fixed_hyperparameters": True},
        "execution": {"policy": asdict(replace(PORTFOLIO, selection_mode="cross_sectional_rank", min_score=None)),
                      "cost_model": asdict(StudyCostModel()), "cost_multipliers": COSTS},
        "folds": folds, "pooled": _pooled(folds, returns, predictions, context.seed),
    }
    write_json(context.subdir("reports") / "rag_training_models.json", report)
    _write_table(context.subdir("reports") / "rag_training_metrics.parquet", _summary_table(folds))
    return report
