#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Persist and load ML models with metadata."""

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
DEFAULT_MODEL_ROOT = PROCESSED_DATA_ROOT / "ml" / "models"


@dataclass
class ModelBundle:
    model: Any
    metadata: dict[str, Any]


def model_dir(model_name: str, root: str | Path | None = None) -> Path:
    base = Path(root) if root else DEFAULT_MODEL_ROOT
    if not base.is_absolute():
        base = PROJECT_ROOT / base
    return base / model_name


def save_model(model_name: str, model: Any, metadata: dict[str, Any], root: str | Path | None = None) -> Path:
    path = model_dir(model_name, root)
    if write_db():
        storage = get_data_access()
        storage.put_artifact_pickle("ml", "model", model_name, model, metadata=metadata)
        storage.put_artifact_bytes(
            "ml",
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


def load_model(model_name: str, root: str | Path | None = None) -> ModelBundle:
    if read_db_first():
        storage = get_data_access()
        model_item = storage.get_artifact_pickle("ml", "model", model_name)
        metadata_item = storage.get_artifact_bytes("ml", "metadata", model_name)
        if model_item is not None:
            model, artifact_metadata = model_item
            if metadata_item is not None:
                metadata = json.loads(metadata_item[0].decode("utf-8"))
            else:
                metadata = artifact_metadata
            return ModelBundle(model=model, metadata=metadata)
    path = model_dir(model_name, root)
    with open(path / "model.pkl", "rb") as fh:
        model = pickle.load(fh)
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    return ModelBundle(model=model, metadata=metadata)
