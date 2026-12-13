#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Migrate and verify KHQuant DB-first storage readiness."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.deep_learning.registry import load_deep_model, save_deep_model  # noqa: E402
from my_strategy.data_manager.local_cache import LocalCache  # noqa: E402
from my_strategy.ml.model_registry import load_model, save_model  # noqa: E402
from my_strategy.rl.registry import best_rl_model_name, load_rl_model, save_rl_model, update_best_rl_model  # noqa: E402
from my_strategy.storage.access_layer import get_data_access  # noqa: E402

RAW_STOCK_DAILY = PROJECT_ROOT / "my_strategy" / "data" / "raw" / "stock_daily"
ML_FINAL = PROJECT_ROOT / "my_strategy" / "data" / "processed" / "ml" / "models" / "final"
DL_FINAL = PROJECT_ROOT / "my_strategy" / "data" / "processed" / "deep_learning" / "models" / "final"
RL_MODELS = PROJECT_ROOT / "my_strategy" / "data" / "processed" / "rl" / "models"
RL_BEST = PROJECT_ROOT / "my_strategy" / "data" / "processed" / "rl" / "best_rl_model.json"


def migrate_model_artifacts() -> dict[str, Any]:
    previous_mode = os.environ.get("KHQUANT_STORAGE_MODE")
    os.environ["KHQUANT_STORAGE_MODE"] = "dual"
    results: dict[str, Any] = {}
    try:
        storage = get_data_access()
        ml = load_model("final")
        save_model("final", ml.model, ml.metadata)
        storage.put_json_artifact(
            "model_report",
            "ml:final:final_report",
            ml.metadata,
            metadata={"kind": "ml", "model_name": "final", "run_id": _metadata_run_id(ml.metadata)},
        )
        results["ml"] = {"model_name": ml.metadata.get("model_name", "final"), "status": "stored"}
        dl = load_deep_model("final")
        save_deep_model("final", dl.model, dl.scaler, dl.metadata)
        storage.put_json_artifact(
            "model_report",
            "deep_learning:final:final_report",
            dl.metadata,
            metadata={"kind": "deep_learning", "model_name": "final", "run_id": _metadata_run_id(dl.metadata)},
        )
        results["deep_learning"] = {"model_name": dl.metadata.get("model_name", "final"), "status": "stored"}
        rl_name = best_rl_model_name()
        if rl_name:
            rl = load_rl_model(rl_name)
            save_rl_model(rl_name, rl.model, rl.metadata)
            rl_report = dict(rl.metadata)
            if RL_BEST.exists():
                try:
                    rl_report = json.loads(RL_BEST.read_text(encoding="utf-8"))
                    update_best_rl_model(rl_report)
                except Exception:
                    pass
            storage.put_json_artifact(
                "model_report",
                f"rl:{rl_name}:report",
                rl_report,
                metadata={"kind": "rl", "model_name": rl_name, "run_id": _metadata_run_id(rl_report)},
            )
            results["rl"] = {"model_name": rl.metadata.get("model_name", rl_name), "status": "stored"}
        else:
            results["rl"] = {"model_name": "", "status": "skipped_no_best_model"}
    finally:
        if previous_mode is None:
            os.environ.pop("KHQUANT_STORAGE_MODE", None)
        else:
            os.environ["KHQUANT_STORAGE_MODE"] = previous_mode
    return results


def _metadata_run_id(metadata: dict[str, Any]) -> str:
    run_context = metadata.get("run_context") or {}
    return str(run_context.get("run_id") or metadata.get("run_id") or metadata.get("source_run_id") or "")


def migrate_raw_auxiliary() -> dict[str, Any]:
    previous_mode = os.environ.get("KHQUANT_STORAGE_MODE")
    os.environ["KHQUANT_STORAGE_MODE"] = "dual"
    try:
        cache = LocalCache()
        basic = cache.read_stock_basic()
        rows = get_data_access().save_stock_basic(basic) if not basic.empty else 0
        return {"stock_basic_rows": int(rows)}
    finally:
        if previous_mode is None:
            os.environ.pop("KHQUANT_STORAGE_MODE", None)
        else:
            os.environ["KHQUANT_STORAGE_MODE"] = previous_mode


def verify_db_first(sample_stock: str = "002436.SZ") -> dict[str, Any]:
    previous_mode = os.environ.get("KHQUANT_STORAGE_MODE")
    os.environ["KHQUANT_STORAGE_MODE"] = "db"
    try:
        storage = get_data_access()
        sample = storage.read_stock_daily(sample_stock)
        ml = load_model("final")
        dl = load_deep_model("final")
        rl_name = best_rl_model_name()
        rl_metadata: dict[str, Any] = {}
        if rl_name:
            rl_metadata = load_rl_model(rl_name).metadata
        return {
            **storage.integrity_report(),
            "sample_stock": sample_stock,
            "sample_stock_rows": int(len(sample)),
            "sample_stock_last_date": str(sample["date"].max().date()) if not sample.empty else "",
            "ml_model_name": ml.metadata.get("model_name"),
            "dl_model_name": dl.metadata.get("model_name"),
            "rl_model_name": rl_metadata.get("model_name", rl_name),
            "artifact_counts": storage.artifact_counts(),
        }
    finally:
        if previous_mode is None:
            os.environ.pop("KHQUANT_STORAGE_MODE", None)
        else:
            os.environ["KHQUANT_STORAGE_MODE"] = previous_mode


def cleanup_dry_run() -> dict[str, Any]:
    storage = get_data_access()
    raw_stocks = set(storage.list_stocks())
    parquet_files = sorted(RAW_STOCK_DAILY.glob("*.parquet")) if RAW_STOCK_DAILY.exists() else []
    raw_parquet_candidates = [str(path) for path in parquet_files if path.stem in raw_stocks]
    artifacts = storage.artifact_counts()
    model_file_candidates: list[str] = []
    if artifacts.get("ml:model", 0) and artifacts.get("ml:metadata", 0):
        model_file_candidates.extend(str(path) for path in ML_FINAL.rglob("*") if path.is_file())
    if artifacts.get("deep_learning:model", 0) and artifacts.get("deep_learning:scaler", 0) and artifacts.get("deep_learning:metadata", 0):
        model_file_candidates.extend(str(path) for path in DL_FINAL.rglob("*") if path.is_file())
    if artifacts.get("rl:model", 0) and artifacts.get("rl:metadata", 0):
        model_file_candidates.extend(str(path) for path in RL_MODELS.rglob("*") if path.is_file())
        if RL_BEST.exists():
            model_file_candidates.append(str(RL_BEST))
    return {
        "raw_parquet_candidate_count": len(raw_parquet_candidates),
        "raw_parquet_sample": raw_parquet_candidates[:20],
        "model_file_candidate_count": len(model_file_candidates),
        "model_file_sample": model_file_candidates[:20],
        "processed_file_cleanup_status": "partial",
        "processed_file_note": "Backtest CSV/JSON rows are DB-first now, but chart PNGs and several optimizer/report workflows still need artifact BLOB migration before broad deletion.",
    }


def cleanup_execute() -> dict[str, Any]:
    plan = cleanup_dry_run()
    deleted: list[str] = []
    raw_stocks = set(get_data_access().list_stocks())
    parquet_files = sorted(RAW_STOCK_DAILY.glob("*.parquet")) if RAW_STOCK_DAILY.exists() else []
    for path in parquet_files:
        if path.stem not in raw_stocks:
            continue
        _remove_file(path, RAW_STOCK_DAILY)
        deleted.append(str(path))
    for root in [ML_FINAL, DL_FINAL, RL_MODELS]:
        for path in sorted(root.rglob("*"), reverse=True) if root.exists() else []:
            if path.is_file():
                _remove_file(path, root)
                deleted.append(str(path))
        for path in sorted(root.rglob("*"), reverse=True) if root.exists() else []:
            if path.is_dir() and not any(path.iterdir()):
                path.rmdir()
    if RL_BEST.exists() and get_data_access().artifact_counts().get("rl:model", 0) and get_data_access().artifact_counts().get("rl:metadata", 0):
        _remove_file(RL_BEST, RL_BEST.parent)
        deleted.append(str(RL_BEST))
    return {"deleted_count": len(deleted), "deleted_sample": deleted[:50], "plan": plan}


def _remove_file(path: Path, allowed_root: Path) -> None:
    resolved = path.resolve()
    root = allowed_root.resolve()
    if root not in resolved.parents:
        raise RuntimeError(f"refuse to delete outside {root}: {resolved}")
    if path.is_file():
        path.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Migrate and verify DB-first storage readiness.")
    parser.add_argument("--migrate-model-artifacts", action="store_true")
    parser.add_argument("--migrate-raw-auxiliary", action="store_true")
    parser.add_argument("--verify-db-first", action="store_true")
    parser.add_argument("--cleanup-dry-run", action="store_true")
    parser.add_argument("--cleanup-execute", action="store_true")
    parser.add_argument("--sample-stock", default="002436.SZ")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_all = not any([args.migrate_model_artifacts, args.migrate_raw_auxiliary, args.verify_db_first, args.cleanup_dry_run, args.cleanup_execute])
    result: dict[str, Any] = {}
    if args.migrate_raw_auxiliary or run_all:
        result["migrate_raw_auxiliary"] = migrate_raw_auxiliary()
    if args.migrate_model_artifacts or run_all:
        result["migrate_model_artifacts"] = migrate_model_artifacts()
    if args.verify_db_first or run_all:
        result["verify_db_first"] = verify_db_first(args.sample_stock)
    if args.cleanup_dry_run or run_all:
        result["cleanup_dry_run"] = cleanup_dry_run()
    if args.cleanup_execute:
        result["cleanup_execute"] = cleanup_execute()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
