#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Plan and execute KHQuant local data archiving.

The script is dry-run by default. Use --execute to create zip archives, and add
--delete-after-archive only when the source should be removed after zip
integrity verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
import tempfile
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE_ROOT = PROJECT_ROOT / "my_strategy" / "data" / "archive"

PROTECTED_PATHS = [
    PROJECT_ROOT / "my_strategy" / "data" / "raw",
    PROJECT_ROOT / "my_strategy" / "data" / "metadata",
    PROJECT_ROOT / "my_strategy" / "data" / "processed" / "warehouse" / "khquant.db",
    PROJECT_ROOT / "my_strategy" / "data" / "processed" / "model_registry",
]


@dataclass
class ArchiveCandidate:
    category: str
    source_path: str
    archive_path: str
    reason: str
    size_bytes: int
    file_count: int
    action: str = "dry_run"
    archive_sha256: str = ""
    deleted_source: bool = False


def resolve_project_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else PROJECT_ROOT / value


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def assert_safe_source(path: Path) -> None:
    resolved = path.resolve()
    if not is_within(resolved, PROJECT_ROOT):
        raise ValueError(f"Refusing to archive outside project root: {resolved}")
    for protected in PROTECTED_PATHS:
        if resolved == protected.resolve() or is_within(resolved, protected):
            raise ValueError(f"Refusing to archive protected path: {resolved}")


def path_stats(path: Path) -> tuple[int, int]:
    if path.is_file():
        return path.stat().st_size, 1
    total = 0
    count = 0
    for item in path.rglob("*"):
        if item.is_file():
            count += 1
            total += item.stat().st_size
    return total, count


def archive_name(category: str, source: Path, stamp: str) -> str:
    safe_name = source.name.replace(" ", "_")
    return f"{stamp}_{category}_{safe_name}.zip"


def collect_artifact_run_candidates(args: argparse.Namespace, stamp: str, archive_root: Path) -> list[ArchiveCandidate]:
    runs_root = PROJECT_ROOT / "my_strategy" / "artifacts" / "runs"
    if not runs_root.exists():
        return []
    run_dirs = sorted([p for p in runs_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
    forced_run_ids = set(args.include_artifact_run or [])
    forced_dirs = [runs_root / run_id for run_id in forced_run_ids if (runs_root / run_id).is_dir()]
    older_dirs = run_dirs[max(0, args.keep_artifact_runs) :]
    selected: list[Path] = []
    seen: set[Path] = set()
    for source in forced_dirs + older_dirs:
        resolved = source.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        selected.append(source)

    candidates: list[ArchiveCandidate] = []
    for source in selected:
        assert_safe_source(source)
        size, count = path_stats(source)
        archive_path = archive_root / "artifact_runs" / archive_name("artifact_run", source, stamp)
        if source.name in forced_run_ids:
            reason = "explicitly included artifact run"
        else:
            reason = f"older than latest {args.keep_artifact_runs} artifact run directories"
        candidates.append(
            ArchiveCandidate(
                category="artifact_run",
                source_path=str(source),
                archive_path=str(archive_path),
                reason=reason,
                size_bytes=size,
                file_count=count,
            )
        )
    return candidates


def collect_model_compare_candidates(args: argparse.Namespace, stamp: str, archive_root: Path) -> list[ArchiveCandidate]:
    compare_root = PROJECT_ROOT / "my_strategy" / "data" / "processed" / "ai_agent_screen" / "model_compare"
    if not compare_root.exists():
        return []
    compare_dirs = sorted([p for p in compare_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
    candidates: list[ArchiveCandidate] = []
    for source in compare_dirs[max(0, args.keep_model_compare_runs) :]:
        assert_safe_source(source)
        size, count = path_stats(source)
        archive_path = archive_root / "model_compare" / archive_name("model_compare", source, stamp)
        candidates.append(
            ArchiveCandidate(
                category="model_compare",
                source_path=str(source),
                archive_path=str(archive_path),
                reason=f"older than latest {args.keep_model_compare_runs} model comparison directories",
                size_bytes=size,
                file_count=count,
            )
        )
    return candidates


def collect_legacy_candidates(args: argparse.Namespace, stamp: str, archive_root: Path) -> list[ArchiveCandidate]:
    candidates: list[ArchiveCandidate] = []
    if args.include_results:
        results = PROJECT_ROOT / "results"
        if results.exists():
            assert_safe_source(results)
            size, count = path_stats(results)
            candidates.append(
                ArchiveCandidate(
                    category="legacy_results",
                    source_path=str(results),
                    archive_path=str(archive_root / "legacy_results" / archive_name("legacy_results", results, stamp)),
                    reason="legacy root-level output kept only for compatibility",
                    size_bytes=size,
                    file_count=count,
                )
            )
    legacy_roots = [
        PROJECT_ROOT / "my_strategy" / "data" / "processed" / "ai_agent_backtest",
        PROJECT_ROOT / "my_strategy" / "data" / "processed" / "ai_agent_screen_auto",
        PROJECT_ROOT / "my_strategy" / "data" / "processed" / "ai_agent_screen_100b",
        PROJECT_ROOT / "my_strategy" / "data" / "processed" / "strategy_screen",
    ]
    for source in legacy_roots:
        if source.exists():
            assert_safe_source(source)
            size, count = path_stats(source)
            candidates.append(
                ArchiveCandidate(
                    category="legacy_processed",
                    source_path=str(source),
                    archive_path=str(archive_root / "legacy_processed" / archive_name("legacy_processed", source, stamp)),
                    reason="legacy duplicate processed output root",
                    size_bytes=size,
                    file_count=count,
                )
            )
    return candidates


def collect_db_snapshot_candidates(args: argparse.Namespace, stamp: str, archive_root: Path) -> list[ArchiveCandidate]:
    if not args.snapshot_dbs:
        return []
    dbs = [
        PROJECT_ROOT / "my_strategy" / "data" / "processed" / "ai_agent_screen" / "ai_agent_screen.db",
        PROJECT_ROOT / "my_strategy" / "data" / "processed" / "warehouse" / "khquant.db",
    ]
    candidates: list[ArchiveCandidate] = []
    for source in dbs:
        if source.exists():
            size, count = path_stats(source)
            candidates.append(
                ArchiveCandidate(
                    category="sqlite_snapshot",
                    source_path=str(source),
                    archive_path=str(archive_root / "sqlite_snapshots" / archive_name("sqlite_snapshot", source, stamp)),
                    reason="snapshot before destructive SQL retention",
                    size_bytes=size,
                    file_count=count,
                )
            )
    return candidates


def zip_path(source: Path, archive_path: Path) -> str:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        if source.is_file():
            zf.write(source, arcname=source.name)
        else:
            for item in source.rglob("*"):
                if item.is_file():
                    zf.write(item, arcname=item.relative_to(source.parent))
    with zipfile.ZipFile(archive_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Archive integrity check failed for {archive_path}: {bad}")
    return sha256_file(archive_path)


def snapshot_sqlite_to_zip(source: Path, archive_path: Path) -> str:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="khquant_archive_", dir=archive_path.parent) as tmp:
        snapshot = Path(tmp) / source.name
        src = sqlite3.connect(source)
        dst = sqlite3.connect(snapshot)
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        return zip_path(snapshot, archive_path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def execute_candidate(candidate: ArchiveCandidate, delete_after_archive: bool) -> ArchiveCandidate:
    source = Path(candidate.source_path)
    archive_path = Path(candidate.archive_path)
    if candidate.category == "sqlite_snapshot":
        if not is_within(source.resolve(), PROJECT_ROOT):
            raise ValueError(f"Refusing to snapshot outside project root: {source}")
        candidate.archive_sha256 = snapshot_sqlite_to_zip(source, archive_path)
    else:
        assert_safe_source(source)
        candidate.archive_sha256 = zip_path(source, archive_path)
    candidate.action = "archived"
    if delete_after_archive and candidate.category != "sqlite_snapshot":
        if source.is_dir():
            shutil.rmtree(source)
        else:
            source.unlink()
        candidate.deleted_source = True
        candidate.action = "archived_and_deleted"
    return candidate


def database_inventory() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for db in [
        PROJECT_ROOT / "my_strategy" / "data" / "processed" / "warehouse" / "khquant.db",
        PROJECT_ROOT / "my_strategy" / "data" / "processed" / "ai_agent_screen" / "ai_agent_screen.db",
    ]:
        if not db.exists():
            continue
        item: dict[str, Any] = {"path": str(db), "size_bytes": db.stat().st_size, "tables": {}}
        with sqlite3.connect(db) as conn:
            table_names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
            for table in table_names:
                item["tables"][table] = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            item["integrity_check"] = conn.execute("PRAGMA integrity_check").fetchone()[0]
        rows.append(item)
    return rows


def collect_candidates(args: argparse.Namespace, stamp: str, archive_root: Path) -> list[ArchiveCandidate]:
    candidates: list[ArchiveCandidate] = []
    candidates.extend(collect_artifact_run_candidates(args, stamp, archive_root))
    candidates.extend(collect_model_compare_candidates(args, stamp, archive_root))
    candidates.extend(collect_legacy_candidates(args, stamp, archive_root))
    candidates.extend(collect_db_snapshot_candidates(args, stamp, archive_root))
    return candidates


def write_manifest(archive_root: Path, payload: dict[str, Any], stamp: str) -> Path:
    manifest_dir = archive_root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    path = manifest_dir / f"{stamp}_archive_manifest.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def format_bytes(value: int) -> str:
    amount = float(value)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if amount < 1024 or unit == "TB":
            return f"{amount:.2f} {unit}" if unit != "B" else f"{int(amount)} B"
        amount /= 1024
    return f"{amount:.2f} TB"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plan or execute KHQuant local data archiving.")
    parser.add_argument("--execute", action="store_true", help="Create archives and write a manifest.")
    parser.add_argument("--delete-after-archive", action="store_true", help="Delete source paths after archive integrity checks.")
    parser.add_argument("--archive-root", default=str(DEFAULT_ARCHIVE_ROOT))
    parser.add_argument("--keep-artifact-runs", type=int, default=5)
    parser.add_argument("--keep-model-compare-runs", type=int, default=0)
    parser.add_argument(
        "--include-artifact-run",
        action="append",
        default=[],
        help="Force a specific artifacts/runs/<run_id> directory into the archive plan.",
    )
    parser.add_argument("--include-results", action="store_true", help="Include legacy root-level results/ in archive candidates.")
    parser.add_argument("--snapshot-dbs", action="store_true", help="Snapshot SQLite databases into archives.")
    parser.add_argument("--json", action="store_true", help="Print full JSON report.")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    if args.delete_after_archive and not args.execute:
        raise SystemExit("--delete-after-archive requires --execute")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    archive_root = resolve_project_path(args.archive_root)
    candidates = collect_candidates(args, stamp, archive_root)
    executed: list[ArchiveCandidate] = []
    if args.execute:
        for candidate in candidates:
            executed.append(execute_candidate(candidate, delete_after_archive=args.delete_after_archive))
    else:
        executed = candidates

    payload = {
        "mode": "execute" if args.execute else "dry_run",
        "delete_after_archive": bool(args.delete_after_archive),
        "archive_root": str(archive_root),
        "candidate_count": len(executed),
        "candidate_size_bytes": sum(item.size_bytes for item in executed),
        "candidates": [asdict(item) for item in executed],
        "database_inventory": database_inventory(),
    }
    if args.execute:
        payload["manifest_path"] = str(write_manifest(archive_root, payload, stamp))

    print(
        f"Archive {'result' if args.execute else 'preview'}: "
        f"{payload['candidate_count']} candidates, approx {format_bytes(payload['candidate_size_bytes'])}"
    )
    for item in executed[:20]:
        print(f"- {item.category}: {format_bytes(item.size_bytes)} {item.source_path} -> {item.archive_path}")
    if len(executed) > 20:
        print(f"- ... {len(executed) - 20} more candidates")
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
