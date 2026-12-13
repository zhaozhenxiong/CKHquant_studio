"""Research adapter for native quantile SeqLSTM bundles.

The adapter owns hyperparameter selection and exact native replay. Callers must
supply prior same-stock rows in ``history``; evaluation-only frames are not a
valid substitute for sequence warm-up.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from my_strategy.latent_quant import models as quantile_models
from my_strategy.latent_quant.evaluation import score_quantiles

from . import expert_score_health
from . import models as sequence_models


SEQ_GRID = (
    {"lookback": 20, "hidden_size": 32, "num_layers": 1, "dropout": 0.1, "learning_rate": 0.001, "weight_decay": 0.0001},
    {"lookback": 32, "hidden_size": 32, "num_layers": 1, "dropout": 0.1, "learning_rate": 0.001, "weight_decay": 0.0001},
    {"lookback": 20, "hidden_size": 48, "num_layers": 1, "dropout": 0.2, "learning_rate": 0.0005, "weight_decay": 0.0001},
    {"lookback": 20, "hidden_size": 32, "num_layers": 2, "dropout": 0.1, "learning_rate": 0.001, "weight_decay": 0.001},
)
STATIC_COLUMNS = ("board", "industry")
TARGET_KIND = "excess_return_5d_vs_csi300"
ABSOLUTE_TARGET_KIND = "absolute_return_5d_close_to_close"


@dataclass(frozen=True)
class SeqFit:
    bundle_path: Path | None
    params: dict
    device: str


def _pinball(rows: pd.DataFrame, predicted: np.ndarray, target_column: str = "target") -> float:
    table = pd.DataFrame(predicted, index=rows.index, columns=sequence_models.QUANTILE_COLUMNS)
    value = score_quantiles(rows[["date", target_column]].rename(columns={target_column: "target"}).join(table))["pinball"]
    if value is None or not np.isfinite(value):
        raise ValueError("SeqLSTM 验证段没有有限且完整的分位数。")
    return float(value)


def _health(predicted: np.ndarray) -> dict:
    distribution = expert_score_health._distribution(predicted[:, 1])
    collapsed = 0 < distribution["unique"] <= 16
    return {"collapsed": collapsed, "validation_q50": distribution,
            "rule": "validation_q50_with_at_most_16_unique_scores"}


def median_health(evidence: dict) -> dict:
    winner = evidence["winner"]
    return {"collapsed": winner["collapsed"], "q50_tree_count": None, "early_stopped_median": False,
            "evaluation_q50": winner["validation_q50"],
            "reason": "SeqLSTM 验证中位分数不超过 16 个不同取值。" if winner["collapsed"] else ""}


def _history(
    train: pd.DataFrame, valid: pd.DataFrame, predict: pd.DataFrame, target_column: str,
    warmup: pd.DataFrame | None,
) -> tuple[pd.DataFrame, dict]:
    requested = pd.concat([train, valid, predict])
    if requested.index.has_duplicates or requested[["stock", "date"]].duplicated().any():
        raise ValueError("SeqLSTM 训练、验证和预测股票日必须唯一。")
    source = requested if warmup is None else warmup
    if source.index.has_duplicates or source[["stock", "date"]].duplicated().any():
        raise ValueError("SeqLSTM 预热历史必须包含唯一股票日。")
    missing = requested.index.difference(source.index)
    if len(missing):
        raise ValueError(f"SeqLSTM 预热历史缺少 {len(missing)} 个训练、验证或预测行。")
    through = predict["date"].max()
    history = source.loc[source["date"].le(through)].copy().sort_index()
    missing = requested.index.difference(history.index)
    if len(missing):
        raise ValueError("SeqLSTM 预测截止之前缺少请求行。")
    history[target_column] = np.nan
    history.loc[train.index, target_column] = train[target_column]
    history.loc[valid.index, target_column] = valid[target_column]
    evidence = {
        "rows": len(history), "requested_rows": len(requested),
        "warmup_only_rows": len(history.index.difference(requested.index)),
        "through": through.isoformat(), "causal_prefix_only": True,
        "non_train_validation_labels_masked": True, "prediction_labels_masked": True,
    }
    return history, evidence


def _fit_one(history: pd.DataFrame, train: pd.DataFrame, valid: pd.DataFrame, predict: pd.DataFrame,
             features: tuple[str, ...], params: dict, seed: int, bundle: Path, *,
             target_column: str, target_kind: str, base_price_column: str | None) -> tuple[pd.DataFrame, dict]:
    result = sequence_models.fit_predict_quantiles(
        history, feature_columns=features,
        train_mask=history.index.isin(train.index), valid_mask=history.index.isin(valid.index),
        predict_mask=history.index.isin(valid.index) | history.index.isin(predict.index),
        params=params, static_columns=STATIC_COLUMNS, seed=seed, device="auto", bundle_path=bundle,
        target_column=target_column, label_end_column="absolute_label_end" if target_column == "absolute_target" else "label_end",
        target_kind=target_kind, base_price_column=base_price_column, on_missing_history="error",
    )
    return result.predictions, result.metadata


def tune_seq(train: pd.DataFrame, valid: pd.DataFrame, predict: pd.DataFrame, features: tuple[str, ...],
             seed: int, audit: dict, destination: Path | None = None, *, target_column: str = "target",
             target_kind: str = TARGET_KIND, base_price_column: str | None = None,
             warmup: pd.DataFrame | None = None) -> tuple[SeqFit, dict, np.ndarray]:
    """Select at most the four predeclared trials using train/validation only."""
    history, history_evidence = _history(train, valid, predict, target_column, warmup)
    trials = []
    with TemporaryDirectory(prefix="khquant-seq-tune-") as temporary:
        root = Path(temporary)
        candidates = []
        for number, params in enumerate(SEQ_GRID):
            bundle = root / f"candidate_{number}"
            predictions, metadata = _fit_one(
                history, train, valid, predict, features, params, seed, bundle,
                target_column=target_column, target_kind=target_kind, base_price_column=base_price_column,
            )
            validation = predictions.loc[valid.index]
            forecast = predictions.loc[predict.index].to_numpy(dtype=float)
            metrics = {
                "trial": number, "params": params, "validation_pinball": _pinball(valid, validation.to_numpy(), target_column),
                **_health(validation.to_numpy()), "device": metadata["device"],
                "train_rows": metadata["train_rows"], "validation_rows": metadata["validation_rows"],
                "train_sequences": metadata["train_sequences"], "validation_sequences": metadata["validation_sequences"],
                "train_label_end": metadata["train_label_end"], "validation_label_end": metadata["validation_label_end"],
                "validation_start": metadata["validation_start"], "validation_end": metadata["validation_end"],
            }
            trials.append(metrics)
            candidates.append((metrics, bundle, forecast, metadata))
            audit.setdefault("training_calls", {})[metadata["device"]] = audit.setdefault("training_calls", {}).get(metadata["device"], 0) + 1
        eligible = [entry for entry in candidates if not entry[0]["collapsed"]]
        selected = min(eligible or candidates, key=lambda entry: (entry[0]["validation_pinball"], entry[0]["trial"]))
        winner, bundle, forecast, metadata = selected
        if destination is None:
            fitted = SeqFit(None, winner["params"], winner["device"])
        else:
            destination = Path(destination)
            if destination.exists():
                raise FileExistsError(destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(bundle, destination)
            fitted = SeqFit(destination, winner["params"], winner["device"])
            replayed = predict_seq(fitted, history, predict, audit)
            np.testing.assert_array_equal(predict_seq(fitted, history, predict, {}), replayed)
            # Sealed inference is CPU-native; do not mix it with the training-device trial output.
            forecast = replayed
    evidence = {
        "features": list(features), "model": "seqlstm", "format_version": 2,
        "target_kind": target_kind, "target_column": target_column, "base_price_column": base_price_column,
        "grid": SEQ_GRID, "candidate_budget": len(SEQ_GRID),
        "selection_scope": "train_validation_only", "selection_metric": "date_balanced_validation_pinball",
        "health_eligibility": "validation_q50_more_than_16_unique_values_preferred_then_pinball",
        "candidates": trials, "winner": winner, "training_device": winner["device"],
        "native_files": ["model.pt", "metadata.json"], "exact_native_replay": destination is not None,
        "history": history_evidence,
    }
    return fitted, evidence, forecast


def predict_seq(fitted: SeqFit, history: pd.DataFrame, rows: pd.DataFrame, audit: dict, *, device: str = "cpu") -> np.ndarray:
    """Load the sealed network with all prior rows needed by its lookback."""
    if fitted.bundle_path is None:
        raise ValueError("折内 SeqLSTM 试训模型不能用于封存后推理。")
    if history.index.has_duplicates or history[["stock", "date"]].duplicated().any():
        raise ValueError("SeqLSTM 推理历史必须包含唯一股票日。")
    missing = rows.index.difference(history.index)
    if len(missing):
        raise ValueError("SeqLSTM 推理历史缺少请求行。")
    if not history.index.is_monotonic_increasing:
        history = history.sort_index()
    result = sequence_models.load_predict_quantiles(
        history, bundle_path=fitted.bundle_path, predict_mask=history.index.isin(rows.index),
        device=device, on_missing_history="error",
    ).predictions.loc[rows.index]
    values = result.to_numpy(dtype=float)
    audit.setdefault("inference_calls", {})[device] = audit.setdefault("inference_calls", {}).get(device, 0) + 1
    audit["prediction_history_policy"] = "error"
    return values


def calibrate_absolute_prices(raw: np.ndarray, calibration: pd.DataFrame, evaluation: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Calibrate absolute returns independently, then derive adjusted-close endpoints."""
    quantiles, calibration_evidence = quantile_models._calibrate(raw, calibration["absolute_target"].to_numpy())
    values = quantiles
    lower_bound_clips = int(np.sum(values < -1))
    values = np.maximum(values, -1.0)
    base = pd.to_numeric(evaluation["absolute_base_price"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(base).all() or (base <= 0).any() or not np.isfinite(values).all():
        raise ValueError("绝对收益价位研究需要有限分位数和正的信号日复权收盘价。")
    table = evaluation[["date", "stock", "absolute_base_price", "absolute_label_end", "absolute_target"]].copy()
    table["scored"] = table["absolute_target"].notna() & table["absolute_label_end"].le(evaluation["date"].max())
    table["target"] = table["absolute_target"].where(table["scored"])
    for index, name in enumerate(sequence_models.QUANTILE_COLUMNS):
        table[name] = values[:, index]
        table[f"price_{name}"] = base * (1 + values[:, index])
    measures = score_quantiles(table)
    evidence = {
        "target_kind": ABSOLUTE_TARGET_KIND, "price_basis": "adjusted_close",
        "base_price_column": "absolute_base_price", "label_end_column": "absolute_label_end",
        "endpoint": "fifth_trading_day_close_after_next_session_entry",
        "path_interpolation": False, "execution_input": False, "return_lower_bound": -1,
        "lower_bound_clips": lower_bound_clips, "calibration": calibration_evidence,
        "raw_calibration_q50": expert_score_health._distribution(raw[:len(calibration), 1]),
        "raw_evaluation_q50": expert_score_health._distribution(raw[len(calibration):, 1]),
        "calibrated_evaluation_q50": expert_score_health._distribution(values[:, 1]),
        "mature_evaluation_rows": int(table["scored"].sum()), "metrics": measures,
    }
    return table, evidence


def model_files(folder: Path) -> dict[str, str]:
    """Return the two native files relative to a Seq arm directory."""
    return {name: f"{name}" for name in ("model.pt", "metadata.json")}
