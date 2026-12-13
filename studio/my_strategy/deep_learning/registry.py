#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Persist and load deep learning model bundles."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import pickle
from typing import Any

from my_strategy.core.paths import PROCESSED_DATA_ROOT
from my_strategy.storage.access_layer import get_data_access
from my_strategy.storage.db_paths import read_db_first, write_db, write_files

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_ROOT = PROCESSED_DATA_ROOT / "deep_learning" / "models"


@dataclass
class DeepModelBundle:
    model: Any
    scaler: Any
    metadata: dict[str, Any]


def model_dir(model_name: str, root: str | Path | None = None) -> Path:
    base = Path(root) if root else DEFAULT_MODEL_ROOT
    if not base.is_absolute():
        base = PROJECT_ROOT / base
    return base / model_name


def save_deep_model(model_name: str, model: Any, scaler: Any, metadata: dict[str, Any], root: str | Path | None = None) -> Path:
    path = model_dir(model_name, root)
    if write_db():
        storage = get_data_access()
        storage.put_artifact_pickle("deep_learning", "model", model_name, model, metadata=metadata)
        storage.put_artifact_pickle("deep_learning", "scaler", model_name, scaler, metadata={"model_name": model_name})
        storage.put_artifact_bytes(
            "deep_learning",
            "metadata",
            model_name,
            json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8"),
            metadata={"model_name": model_name},
        )
    if write_files():
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "model.pkl", "wb") as fh:
            pickle.dump(model, fh)
        with open(path / "scaler.pkl", "wb") as fh:
            pickle.dump(scaler, fh)
        (path / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_deep_model(model_name: str, root: str | Path | None = None) -> DeepModelBundle:
    if read_db_first():
        storage = get_data_access()
        model_item = storage.get_artifact_pickle("deep_learning", "model", model_name)
        scaler_item = storage.get_artifact_pickle("deep_learning", "scaler", model_name)
        metadata_item = storage.get_artifact_bytes("deep_learning", "metadata", model_name)
        if model_item is not None and scaler_item is not None:
            model, artifact_metadata = model_item
            scaler, _ = scaler_item
            if metadata_item is not None:
                metadata = json.loads(metadata_item[0].decode("utf-8"))
            else:
                metadata = artifact_metadata
            return DeepModelBundle(model=model, scaler=scaler, metadata=metadata)
    path = model_dir(model_name, root)
    with open(path / "model.pkl", "rb") as fh:
        model = pickle.load(fh)
    with open(path / "scaler.pkl", "rb") as fh:
        scaler = pickle.load(fh)
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    return DeepModelBundle(model=model, scaler=scaler, metadata=metadata)
