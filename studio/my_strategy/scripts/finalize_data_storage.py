#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Finalize KHQuant local data storage without creating backups."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.model_registry import default_registry  # noqa: E402

MY_STRATEGY_ROOT = PROJECT_ROOT / "my_strategy"
DATA_ROOT = MY_STRATEGY_ROOT / "data"
ARCHIVE_ROOT = DATA_ROOT / "archive"
PROCESSED_ROOT = DATA_ROOT / "processed"
MODEL_REGISTRY_ROOT = PROCESSED_ROOT / "model_registry"
BEST_MODELS_PATH = MODEL_REGISTRY_ROOT / "best_models.json"
MAINTENANCE_LOG_ROOT = PROCESSED_ROOT / "maintenance_logs"
MODEL_KINDS = {
    "ml": (PROCESSED_ROOT / "ml" / "models", PROCESSED_ROOT / "ml" / "reports"),
    "deep_learning": (PROCESSED_ROOT / "deep_learning" / "models", PROCESSED_ROOT / "deep_learning" / "reports"),
}


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def path_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def remove_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def ensure_child_root(path: Path, root: Path) -> None:
    resolved = path.resolve()
    root_resolved = root.resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise RuntimeError(f"refusing to operate outside {root_resolved}: {resolved}")


def clear_archive(*, execute: bool) -> dict[str, Any]:
    ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
    ensure_child_root(ARCHIVE_ROOT, DATA_ROOT)
    actions = []
    for child in sorted(ARCHIVE_ROOT.iterdir()):
        actions.append(
            {
                "path": str(child),
                "artifact_type": "directory" if child.is_dir() else "file",
                "size_bytes": path_size(child),
                "status": "deleted" if execute else "dry_run",
            }
        )
        if execute:
            remove_path(child)
    return {
        "archive_root": str(ARCHIVE_ROOT),
        "execute": execute,
        "candidate_count": len(actions),
        "candidate_size_bytes": sum(int(item["size_bytes"]) for item in actions),
        "actions": actions,
    }


def best_entry(kind: str) -> dict[str, Any]:
    registry = read_json(BEST_MODELS_PATH)
    entry = registry.get(kind) or {}
    if isinstance(entry, dict) and entry.get("model_name"):
        return entry
    model_root, report_root = MODEL_KINDS[kind]
    rows = []
    for model_path in sorted(model_root.iterdir()) if model_root.exists() else []:
        if not model_path.is_dir():
            continue
        report_path = report_root / f"{model_path.name}_report.json"
        rows.append(
            {
                "kind": kind,
                "model_name": model_path.name,
                "model_path": str(model_path),
                "report_path": str(report_path),
                "modified_at": datetime.fromtimestamp(model_path.stat().st_mtime).isoformat(timespec="seconds"),
            }
        )
    return sorted(rows, key=lambda item: str(item.get("modified_at", "")), reverse=True)[0] if rows else {}


def move_model_to_final(source: Path, target: Path, *, execute: bool) -> None:
    if not execute or source.resolve() == target.resolve():
        return
    if target.exists():
        remove_path(target)
    shutil.move(str(source), str(target))


def canonicalize_payload(payload: dict[str, Any], *, kind: str, original_name: str) -> dict[str, Any]:
    if not payload:
        return {}
    payload = dict(payload)
    payload["kind"] = kind
    payload["model_name"] = "final"
    payload["original_model_name"] = original_name
    return payload


def write_final_report(source: Path, target: Path, *, execute: bool, kind: str, original_name: str) -> dict[str, Any]:
    report = read_json(source)
    report = canonicalize_payload(report, kind=kind, original_name=original_name)
    if execute:
        if report:
            write_json(target, report)
            if source.exists() and source.resolve() != target.resolve():
                source.unlink()
        elif source.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(target))
    return report


def write_final_metadata(model_dir: Path, *, execute: bool, kind: str, original_name: str) -> None:
    metadata_path = model_dir / "metadata.json"
    metadata = canonicalize_payload(read_json(metadata_path), kind=kind, original_name=original_name)
    if execute and metadata:
        write_json(metadata_path, metadata)


def metrics_from(report: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
    metrics = dict(report.get("test_metrics") or {})
    for key in ["score", "valid_daily_rank_ic", "test_daily_rank_ic", "test_top_bottom_spread", "test_stock_rank_ic_ir"]:
        if key in entry:
            metrics[key] = entry.get(key)
    return metrics


def finalize_models(*, execute: bool) -> dict[str, Any]:
    payload = read_json(BEST_MODELS_PATH)
    updated_entries: dict[str, Any] = {}
    actions: list[dict[str, Any]] = []

    for kind, (model_root, report_root) in MODEL_KINDS.items():
        model_root.mkdir(parents=True, exist_ok=True)
        report_root.mkdir(parents=True, exist_ok=True)
        entry = best_entry(kind)
        if not entry:
            updated_entries[kind] = None
            continue
        canonical_name = str(entry.get("model_name"))
        original_name = str(entry.get("original_model_name") or canonical_name)
        source_model = Path(str(entry.get("model_path") or model_root / canonical_name))
        source_report = Path(str(entry.get("report_path") or report_root / f"{canonical_name}_report.json"))
        if not source_model.is_absolute():
            source_model = PROJECT_ROOT / source_model
        if not source_report.is_absolute():
            source_report = PROJECT_ROOT / source_report
        if not source_model.exists() and canonical_name != "final":
            source_model = model_root / original_name
        if not source_report.exists() and canonical_name != "final":
            source_report = report_root / f"{original_name}_report.json"

        final_model = model_root / "final"
        final_report = report_root / "final_report.json"
        actions.append(
            {
                "kind": kind,
                "action": "promote_to_final",
                "source_model": str(source_model),
                "target_model": str(final_model),
                "source_report": str(source_report),
                "target_report": str(final_report),
                "status": "done" if execute else "dry_run",
            }
        )
        move_model_to_final(source_model, final_model, execute=execute)
        final_report_payload = write_final_report(source_report, final_report, execute=execute, kind=kind, original_name=original_name)
        write_final_metadata(final_model, execute=execute, kind=kind, original_name=original_name)

        for path in sorted(model_root.iterdir()):
            if path.name == "final":
                continue
            actions.append({"kind": kind, "action": "delete_model", "path": str(path), "size_bytes": path_size(path), "status": "deleted" if execute else "dry_run"})
            if execute:
                remove_path(path)
        for path in sorted(report_root.glob("*_report.json")):
            if path.name == "final_report.json":
                continue
            actions.append({"kind": kind, "action": "delete_report", "path": str(path), "size_bytes": path_size(path), "status": "deleted" if execute else "dry_run"})
            if execute:
                remove_path(path)

        updated_entries[kind] = {
            **entry,
            "kind": kind,
            "model_name": "final",
            "model_path": str(final_model),
            "report_path": str(final_report),
            "original_model_name": original_name,
            "modified_at": datetime.now().isoformat(timespec="seconds"),
        }
        if execute:
            service = default_registry()
            registry_entry = service.register(
                name="final",
                kind=kind,
                run_id=str((final_report_payload.get("run_context") or {}).get("run_id") or entry.get("run_id") or "finalized-storage"),
                model_path=final_model,
                report_path=final_report,
                metrics=metrics_from(final_report_payload, entry),
                feature_columns=list(final_report_payload.get("feature_columns", [])),
                data_range=final_report_payload.get("data_range") or {},
                params={"finalized_from": original_name, "model_type": entry.get("model_type", "")},
            )
            service.promote(registry_entry.model_id, "champion")

    if execute:
        payload["updated_at"] = datetime.now().isoformat(timespec="seconds")
        payload["selection_rule"] = "final-only canonical artifact retention"
        for kind, entry in updated_entries.items():
            payload[kind] = entry
        write_json(BEST_MODELS_PATH, payload)

    return {
        "execute": execute,
        "best_models_path": str(BEST_MODELS_PATH),
        "updated_entries": updated_entries,
        "actions": actions,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clear archive and keep only final ML/DL artifacts.")
    parser.add_argument("--execute", action="store_true", help="Actually delete and move files. Without this, only preview.")
    parser.add_argument("--skip-archive", action="store_true")
    parser.add_argument("--skip-models", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "execute": bool(args.execute),
        "backup_created": False,
    }
    if not args.skip_archive:
        report["archive"] = clear_archive(execute=args.execute)
    if not args.skip_models:
        report["models"] = finalize_models(execute=args.execute)

    MAINTENANCE_LOG_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = MAINTENANCE_LOG_ROOT / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_finalize_data_storage.json"
    write_json(log_path, report)
    report["log_path"] = str(log_path)
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
