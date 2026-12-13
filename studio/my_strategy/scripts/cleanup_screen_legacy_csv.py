#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Archive and remove legacy ai_agent_screen CSV shards after dataset materialization.

Default mode is dry-run. Execute mode can archive first and delete only after
zip integrity verification. This script refuses to touch dataset manifests,
Parquet partitions, current pointers, or SQLite databases.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.storage.screen_dataset import DEFAULT_SCREEN_ROOT, ScreenDatasetLibrary  # noqa: E402


DEFAULT_ARCHIVE_ROOT = PROJECT_ROOT / "my_strategy" / "data" / "archive" / "ai_agent_screen_legacy_csv"
REQUIRED_DATASETS = ["ranking", "buy_candidates", "failures", "signals", "daily_ledger", "trades"]


@dataclass
class CleanupCandidate:
    path: str
    relative_path: str
    size_bytes: int
    reason: str


@dataclass
class DatasetCheck:
    dataset_type: str
    status: str
    dataset_id: str = ""
    row_count: int = 0
    file_count: int = 0
    message: str = ""


def resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else PROJECT_ROOT / value


def format_bytes(value: int) -> str:
    amount = float(value)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if amount < 1024 or unit == "TB":
            return f"{amount:.2f} {unit}" if unit != "B" else f"{int(amount)} B"
        amount /= 1024
    return f"{amount:.2f} TB"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def verify_dataset_library(root: Path) -> list[DatasetCheck]:
    library = ScreenDatasetLibrary(root=root)
    checks: list[DatasetCheck] = []
    for dataset_type in REQUIRED_DATASETS:
        rows = library.list_datasets(dataset_type=dataset_type, limit=1)
        if not rows:
            checks.append(DatasetCheck(dataset_type=dataset_type, status="missing", message="dataset not registered"))
            continue
        row = rows[0]
        try:
            manifest = library.load_manifest(str(row["dataset_id"]))
            missing_files = [item.path for item in manifest.files if not Path(item.path).exists()]
            if missing_files:
                checks.append(
                    DatasetCheck(
                        dataset_type=dataset_type,
                        status="missing_files",
                        dataset_id=manifest.dataset_id,
                        row_count=manifest.row_count,
                        file_count=manifest.file_count,
                        message=f"{len(missing_files)} parquet file(s) missing",
                    )
                )
                continue
            if int(manifest.row_count) <= 0:
                checks.append(
                    DatasetCheck(
                        dataset_type=dataset_type,
                        status="empty",
                        dataset_id=manifest.dataset_id,
                        row_count=manifest.row_count,
                        file_count=manifest.file_count,
                        message="manifest row_count is zero",
                    )
                )
                continue
            checks.append(
                DatasetCheck(
                    dataset_type=dataset_type,
                    status="ok",
                    dataset_id=manifest.dataset_id,
                    row_count=manifest.row_count,
                    file_count=manifest.file_count,
                )
            )
        except Exception as exc:
            checks.append(DatasetCheck(dataset_type=dataset_type, status="error", dataset_id=str(row.get("dataset_id", "")), message=str(exc)))
    return checks


def collect_candidates(root: Path, include_report_json: bool = False) -> list[CleanupCandidate]:
    specs: list[tuple[Path, str, str]] = [
        (root / "signals", "*.csv", "legacy signal/detail CSV shard materialized into dataset library"),
        (root / "daily", "*.csv", "legacy daily ledger CSV shard materialized into dataset library"),
        (root / "trades", "*.csv", "legacy trade CSV shard materialized into dataset library"),
        (root / "reports", "*_partial.csv", "partial report superseded by final ranking dataset"),
        (root / "reports", "*_partial.json", "partial report superseded by final ranking dataset"),
        (root / "reports", "*.tmp", "temporary report file"),
    ]
    if include_report_json:
        specs.append((root / "reports", "*_report.json", "per-stock JSON report; archive only after downstream readers use dataset/warehouse"))

    candidates: list[CleanupCandidate] = []
    for directory, pattern, reason in specs:
        if not directory.exists():
            continue
        for path in sorted(directory.glob(pattern)):
            if not path.is_file():
                continue
            assert_safe_candidate(path, root)
            candidates.append(
                CleanupCandidate(
                    path=str(path),
                    relative_path=str(path.relative_to(root)),
                    size_bytes=path.stat().st_size,
                    reason=reason,
                )
            )
    return candidates


def assert_safe_candidate(path: Path, root: Path) -> None:
    resolved = path.resolve()
    if not is_within(resolved, root):
        raise ValueError(f"refuse outside ai_agent_screen root: {path}")
    protected = [
        root / "datasets",
        root / "current",
        root / "ai_agent_screen.db",
        root / "reports" / "summary.json",
        root / "reports" / "ranking.csv",
        root / "reports" / "buy_candidates.csv",
    ]
    for item in protected:
        if resolved == item.resolve() or (item.is_dir() and is_within(resolved, item)):
            raise ValueError(f"refuse protected path: {path}")
    if path.suffix.lower() not in {".csv", ".json", ".tmp"}:
        raise ValueError(f"refuse non-legacy shard extension: {path}")


def archive_candidates(
    *,
    root: Path,
    candidates: list[CleanupCandidate],
    archive_root: Path,
    stamp: str,
    compression: int,
) -> dict[str, Any]:
    archive_root.mkdir(parents=True, exist_ok=True)
    archive_path = archive_root / f"{stamp}_ai_agent_screen_legacy_csv.zip"
    manifest_path = archive_root / f"{stamp}_ai_agent_screen_legacy_csv_manifest.json"
    compression_type = zipfile.ZIP_STORED if compression <= 0 else zipfile.ZIP_DEFLATED
    kwargs = {} if compression <= 0 else {"compresslevel": compression}
    with zipfile.ZipFile(archive_path, "w", compression=compression_type, **kwargs) as zf:
        for item in candidates:
            path = Path(item.path)
            zf.write(path, arcname=item.relative_path)
    with zipfile.ZipFile(archive_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"zip integrity check failed: {bad}")
    payload = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_root": str(root),
        "archive_path": str(archive_path),
        "archive_sha256": sha256_file(archive_path),
        "candidate_count": len(candidates),
        "candidate_size_bytes": sum(item.size_bytes for item in candidates),
        "candidates": [asdict(item) for item in candidates],
    }
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    payload["manifest_path"] = str(manifest_path)
    return payload


def delete_candidates(candidates: list[CleanupCandidate], root: Path) -> dict[str, Any]:
    deleted = []
    for item in candidates:
        path = Path(item.path)
        assert_safe_candidate(path, root)
        size = path.stat().st_size if path.exists() else 0
        path.unlink()
        deleted.append({**asdict(item), "deleted_size_bytes": size})
    return {
        "deleted_count": len(deleted),
        "deleted_size_bytes": sum(int(item["deleted_size_bytes"]) for item in deleted),
        "deleted": deleted,
    }


def cleanup(args: argparse.Namespace) -> dict[str, Any]:
    root = resolve(args.screen_root)
    archive_root = resolve(args.archive_root)
    checks = verify_dataset_library(root)
    failed_checks = [item for item in checks if item.status != "ok"]
    candidates = collect_candidates(root, include_report_json=args.include_report_json)
    if failed_checks and not args.allow_failed_dataset_checks:
        mode = "execute" if args.execute else "dry_run"
        return {
            "mode": mode,
            "status": "blocked",
            "screen_root": str(root),
            "dataset_checks": [asdict(item) for item in checks],
            "candidate_count": len(candidates),
            "candidate_size_bytes": sum(item.size_bytes for item in candidates),
            "candidates": [asdict(item) for item in candidates[: args.preview_limit]],
            "message": "dataset checks failed; refusing cleanup without --allow-failed-dataset-checks",
        }

    archive_result: dict[str, Any] = {}
    delete_result: dict[str, Any] = {}
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.execute:
        if args.archive_first:
            archive_result = archive_candidates(
                root=root,
                candidates=candidates,
                archive_root=archive_root,
                stamp=stamp,
                compression=args.archive_compression,
            )
        if args.delete_after_archive:
            if args.archive_first and not archive_result:
                raise RuntimeError("delete_after_archive requested but archive was not created")
            if not args.archive_first and not args.no_archive_required:
                raise RuntimeError("refusing delete without archive; pass --archive-first or --no-archive-required")
            delete_result = delete_candidates(candidates, root)

    return {
        "mode": "execute" if args.execute else "dry_run",
        "status": "ok",
        "screen_root": str(root),
        "dataset_checks": [asdict(item) for item in checks],
        "candidate_count": len(candidates),
        "candidate_size_bytes": sum(item.size_bytes for item in candidates),
        "candidates": [asdict(item) for item in candidates[: args.preview_limit]],
        "archive": archive_result,
        "delete": delete_result,
    }


def print_summary(payload: dict[str, Any]) -> None:
    print(f"AI-Agent screen legacy CSV cleanup ({payload['mode']}) status={payload['status']}")
    print(f"root={payload['screen_root']}")
    print("dataset checks:")
    for item in payload["dataset_checks"]:
        print(f"- {item['dataset_type']}: {item['status']} rows={item['row_count']} files={item['file_count']}")
    print(f"candidates={payload['candidate_count']} size={format_bytes(int(payload['candidate_size_bytes']))}")
    archive = payload.get("archive") or {}
    if archive:
        print(f"archive={archive.get('archive_path')} sha256={archive.get('archive_sha256')}")
    delete = payload.get("delete") or {}
    if delete:
        print(f"deleted={delete.get('deleted_count')} size={format_bytes(int(delete.get('deleted_size_bytes', 0)))}")
    if payload.get("message"):
        print(payload["message"])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dry-run, archive, and delete legacy ai_agent_screen CSV shards.")
    parser.add_argument("--screen-root", default=str(DEFAULT_SCREEN_ROOT))
    parser.add_argument("--archive-root", default=str(DEFAULT_ARCHIVE_ROOT))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--archive-first", action="store_true")
    parser.add_argument("--delete-after-archive", action="store_true")
    parser.add_argument("--no-archive-required", action="store_true")
    parser.add_argument("--archive-compression", type=int, default=3, help="0=store only, 1-9=zip deflate compression")
    parser.add_argument("--include-report-json", action="store_true", help="Also archive/delete per-stock report JSON files.")
    parser.add_argument("--allow-failed-dataset-checks", action="store_true")
    parser.add_argument("--preview-limit", type=int, default=30)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    payload = cleanup(args)
    print_summary(payload)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
