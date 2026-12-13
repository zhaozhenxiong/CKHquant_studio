#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Persist and load offline RL policy models."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import pickle
from typing import Any

from my_strategy.core.paths import PROCESSED_DATA_ROOT
from my_strategy.model_registry import default_registry
from my_strategy.storage.access_layer import get_data_access
from my_strategy.storage.db_paths import read_db_first, write_db, write_files

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_ROOT = PROCESSED_DATA_ROOT / "rl" / "models"
DEFAULT_REPORT_ROOT = PROCESSED_DATA_ROOT / "rl" / "reports"
DEFAULT_BEST_PATH = PROCESSED_DATA_ROOT / "rl" / "best_rl_model.json"


@dataclass
class RLModelBundle:
    model: Any
    metadata: dict[str, Any]


def model_dir(model_name: str, root: str | Path | None = None) -> Path:
    base = Path(root) if root else DEFAULT_MODEL_ROOT
    if not base.is_absolute():
        base = PROJECT_ROOT / base
    return base / model_name


def save_rl_model(model_name: str, model: Any, metadata: dict[str, Any], root: str | Path | None = None) -> Path:
    path = model_dir(model_name, root)
    if write_db():
        storage = get_data_access()
        storage.put_artifact_pickle("rl", "model", model_name, model, metadata=metadata)
        storage.put_artifact_bytes(
            "rl",
            "metadata",
            model_name,
            json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8"),
            metadata={"model_name": model_name},
        )
    if write_files():
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "model.pkl", "wb") as fh:
            pickle.dump(model, fh)
        (path / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_rl_model(model_name: str, root: str | Path | None = None) -> RLModelBundle:
    if read_db_first():
        storage = get_data_access()
        model_item = storage.get_artifact_pickle("rl", "model", model_name)
        metadata_item = storage.get_artifact_bytes("rl", "metadata", model_name)
        if model_item is not None:
            model, artifact_metadata = model_item
            if metadata_item is not None:
                metadata = json.loads(metadata_item[0].decode("utf-8"))
            else:
                metadata = artifact_metadata
            return RLModelBundle(model=model, metadata=metadata)
    path = model_dir(model_name, root)
    with open(path / "model.pkl", "rb") as fh:
        model = pickle.load(fh)
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    return RLModelBundle(model=model, metadata=metadata)


def save_report(model_name: str, report: dict[str, Any], root: str | Path | None = None) -> Path:
    base = Path(root) if root else DEFAULT_REPORT_ROOT
    if not base.is_absolute():
        base = PROJECT_ROOT / base
    path = base / f"{model_name}_report.json"
    if write_db():
        get_data_access().put_json_artifact(
            "model_report",
            f"rl:{model_name}:report",
            report,
            metadata={"kind": "rl", "model_name": model_name, "run_id": _report_run_id(report)},
        )
    if write_files():
        base.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def best_rl_model_name(best_path: str | Path | None = None) -> str:
    if read_db_first():
        best = get_data_access().get_json_artifact("model_registry", "best_rl_model")
        if best is not None:
            payload, _ = best
            name = str(payload.get("model_name", "") or "")
            if name:
                return name
        champion = default_registry().champion("rl")
        if champion is not None:
            return champion.name
    path = Path(best_path) if best_path else DEFAULT_BEST_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        return ""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return str(data.get("model_name", "") or "")
    except Exception:
        return ""


def update_best_rl_model(report: dict[str, Any], best_path: str | Path | None = None) -> bool:
    if read_db_first():
        current = get_data_access().get_json_artifact("model_registry", "best_rl_model")
        old_score = -1e18
        if current is not None:
            try:
                old_score = float(current[0].get("score", -1e18))
            except Exception:
                old_score = -1e18
        else:
            champion = default_registry().champion("rl")
            if champion is not None:
                old_score = _safe_float(champion.metrics.get("score"), -1e18)
        new_score = _safe_float(report.get("score"), -1e18)
        if new_score >= old_score:
            get_data_access().put_json_artifact(
                "model_registry",
                "best_rl_model",
                report,
                metadata={"kind": "rl", "model_name": report.get("model_name", ""), "run_id": _report_run_id(report)},
            )
            if not write_files():
                return True

    path = Path(best_path) if best_path else DEFAULT_BEST_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not write_files() and best_path is None:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    old_score = -1e18
    if path.exists():
        try:
            old_score = float(json.loads(path.read_text(encoding="utf-8")).get("score", -1e18))
        except Exception:
            old_score = -1e18
    new_score = float(report.get("score", -1e18))
    if new_score >= old_score:
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return True
    return False


def _report_run_id(report: dict[str, Any]) -> str:
    run_context = report.get("run_context") or {}
    return str(run_context.get("run_id") or report.get("run_id") or "")


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default
