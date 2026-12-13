#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Materialize legacy ai_agent_screen CSV files into the dataset library.

Default mode is dry-run. Pass --execute to write Parquet partitions, manifests,
and dataset catalog rows. This script never deletes or moves legacy CSV files.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import re
import sqlite3
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_strategy.storage.screen_dataset import (  # noqa: E402
    DEFAULT_SCREEN_ROOT,
    DETAIL_DATASETS,
    DatasetFile,
    DatasetManifest,
    SUMMARY_DATASETS,
    ScreenDatasetLibrary,
    default_partition_keys,
    hash_file_digests,
    infer_as_of_date,
    infer_run_id,
    now_iso,
    safe_part,
    sha256_file,
    symbol_bucket,
    write_json_atomic,
)


DEFAULT_DATASET_TYPES = ["ranking", "buy_candidates", "failures"]


@dataclass
class MaterializeResult:
    dataset_type: str
    status: str
    source_files: list[str] = field(default_factory=list)
    source_rows: int = 0
    manifest_rows: int = 0
    file_count: int = 0
    source_file_count: int = 0
    dataset_id: str = ""
    manifest_path: str = ""
    db_rows_upserted: int = 0
    message: str = ""


def resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else PROJECT_ROOT / value


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path)


def source_paths(root: Path, dataset_type: str) -> list[Path]:
    if dataset_type == "ranking":
        return existing([root / "reports" / "ranking.csv"])
    if dataset_type == "buy_candidates":
        return existing([root / "reports" / "buy_candidates.csv"])
    if dataset_type == "failures":
        return existing([root / "reports" / "failures.csv"])
    if dataset_type == "reports":
        return existing(sorted((root / "reports").glob("*_report.json")))
    if dataset_type == "signals":
        return dedupe_existing(sorted((root / "signals").glob("*_signals.csv")) + sorted((root / "signals").glob("*_multi_agent_signals.csv")))
    if dataset_type == "daily_ledger":
        return existing(sorted((root / "daily").glob("*_daily.csv")) + sorted((root / "signals").glob("*_multi_agent_daily.csv")))
    if dataset_type == "trades":
        return existing(sorted((root / "trades").glob("*_trades.csv")) + sorted((root / "signals").glob("*_multi_agent_trades.csv")))
    raise ValueError(f"unsupported dataset_type: {dataset_type}")


def existing(paths: list[Path]) -> list[Path]:
    return [path for path in paths if path.exists() and path.is_file()]


def dedupe_existing(paths: list[Path]) -> list[Path]:
    result: list[Path] = []
    seen: set[Path] = set()
    for path in existing(paths):
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        result.append(path)
    return result


def load_dataset_frame(
    *,
    root: Path,
    dataset_type: str,
    run_id: str,
    as_of_date: str,
    max_detail_files: int,
    force_full_detail: bool,
) -> tuple[pd.DataFrame, list[Path]]:
    paths = source_paths(root, dataset_type)
    if dataset_type in DETAIL_DATASETS:
        if not force_full_detail and max_detail_files <= 0:
            raise ValueError(
                f"{dataset_type} is a detail dataset; pass --max-detail-files N for a pilot "
                "or --force-full-detail to materialize every matching CSV"
            )
        if max_detail_files > 0:
            paths = paths[:max_detail_files]
    if not paths:
        return pd.DataFrame(), []

    frames = []
    for path in paths:
        frame = read_csv(path)
        if frame.empty and len(frame.columns) == 0:
            continue
        frame = frame.copy()
        if "run_id" not in frame.columns:
            frame.insert(0, "run_id", run_id)
        else:
            frame["run_id"] = run_id
        if "as_of_date" not in frame.columns:
            frame.insert(1, "as_of_date", as_of_date)
        if "source_file" not in frame.columns:
            frame["source_file"] = str(path)
        if dataset_type in DETAIL_DATASETS and "stock" not in frame.columns:
            stock = stock_from_filename(path.name)
            if stock:
                frame.insert(0, "stock", stock)
        frames.append(frame)
    if not frames:
        return pd.DataFrame(), paths
    return pd.concat(frames, ignore_index=True, sort=False), paths


def flatten_report(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    row: dict[str, Any] = {}
    for key, value in data.items():
        name = f"{prefix}_{key}" if prefix else str(key)
        if isinstance(value, dict):
            row.update(flatten_report(value, name))
        elif isinstance(value, (list, tuple)):
            row[name] = json.dumps(value, ensure_ascii=False, default=str)
        else:
            row[name] = value
    return row


def report_type_for(path: Path, data: dict[str, Any]) -> str:
    name = path.name.lower()
    if name == "chart_refresh_report.json":
        return "chart_refresh"
    if "_multi_agent_report" in name or "latest_decision" in data or "metrics" in data:
        return "multi_agent"
    return "batch_stock"


def load_report_frame(
    *,
    root: Path,
    run_id: str,
    as_of_date: str,
) -> tuple[pd.DataFrame, list[Path]]:
    paths = source_paths(root, "reports")
    rows: list[dict[str, Any]] = []
    imported_at = now_iso()
    for path in paths:
        data = read_json(path)
        if not data:
            continue
        row = flatten_report(data)
        stock = str(row.get("stock") or stock_from_filename(path.name) or "").strip()
        row.update(
            {
                "run_id": run_id,
                "as_of_date": as_of_date,
                "imported_at": imported_at,
                "stock": stock,
                "source_file": str(path),
                "report_type": report_type_for(path, data),
                "report_json": json.dumps(data, ensure_ascii=False, sort_keys=True, default=str),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows), paths


def sqlite_type_for(series: pd.Series) -> str:
    if pd.api.types.is_integer_dtype(series):
        return "INTEGER"
    if pd.api.types.is_float_dtype(series):
        return "REAL"
    return "TEXT"


def quote_identifier(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def sanitize_sqlite_column(name: str) -> str:
    clean = re.sub(r"\W+", "_", str(name).strip())
    clean = clean.strip("_")
    return clean or "field"


def normalize_sqlite_columns(frame: pd.DataFrame) -> pd.DataFrame:
    used: dict[str, int] = {}
    columns: list[str] = []
    for raw in frame.columns:
        base = sanitize_sqlite_column(str(raw))
        count = used.get(base, 0)
        used[base] = count + 1
        columns.append(base if count == 0 else f"{base}_{count + 1}")
    out = frame.copy()
    out.columns = columns
    for col in out.columns:
        if out[col].map(lambda value: isinstance(value, (dict, list, tuple))).any():
            out[col] = out[col].map(
                lambda value: json.dumps(value, ensure_ascii=False, default=str)
                if isinstance(value, (dict, list, tuple))
                else value
            )
    return out.where(pd.notna(out), None)


def ensure_table_columns(conn: sqlite3.Connection, table: str, frame: pd.DataFrame) -> None:
    conn.execute(f"CREATE TABLE IF NOT EXISTS {quote_identifier(table)} (run_id TEXT, imported_at TEXT)")
    existing_cols = {
        str(row[1])
        for row in conn.execute(f"PRAGMA table_info({quote_identifier(table)})").fetchall()
    }
    for col in frame.columns:
        if col in existing_cols:
            continue
        conn.execute(f"ALTER TABLE {quote_identifier(table)} ADD COLUMN {quote_identifier(col)} {sqlite_type_for(frame[col])}")
        existing_cols.add(col)


def chunked(values: list[Any], size: int) -> list[list[Any]]:
    return [values[index : index + size] for index in range(0, len(values), size)]


def upsert_backtest_reports(db_path: Path, reports: pd.DataFrame, *, run_id: str) -> int:
    if reports.empty:
        return 0
    clean = normalize_sqlite_columns(reports)
    required = {"run_id", "source_file", "report_type"}
    missing = sorted(required - set(clean.columns))
    if missing:
        raise ValueError(f"reports dataframe missing required columns for controlled upsert: {missing}")

    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        ensure_table_columns(conn, "backtest_reports", clean)
        source_files = sorted({str(value) for value in clean["source_file"].dropna().tolist()})
        for batch in chunked(source_files, 500):
            placeholders = ",".join("?" for _ in batch)
            conn.execute(
                f"""
                DELETE FROM backtest_reports
                WHERE run_id = ?
                  AND source_file IN ({placeholders})
                """,
                [run_id, *batch],
            )
        clean.to_sql("backtest_reports", conn, if_exists="append", index=False)
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_reports_source_run
            ON backtest_reports (run_id, source_file, report_type)
            """
        )
        conn.commit()
    return int(len(clean))


def csv_header(path: Path) -> list[str]:
    try:
        return [str(col) for col in pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns]
    except UnicodeDecodeError:
        return [str(col) for col in pd.read_csv(path, nrows=0).columns]
    except Exception:
        return []


def detail_columns(paths: list[Path]) -> list[str]:
    columns: list[str] = ["stock", "run_id", "as_of_date"]
    for path in paths:
        for col in csv_header(path):
            if col not in columns:
                columns.append(col)
    for col in ["source_file"]:
        if col not in columns:
            columns.append(col)
    return columns


def normalize_detail_chunk(
    chunk: pd.DataFrame,
    *,
    path: Path,
    dataset_type: str,
    run_id: str,
    as_of_date: str,
    columns: list[str],
) -> pd.DataFrame:
    out = chunk.copy()
    if "stock" not in out.columns:
        stock = stock_from_filename(path.name)
        if stock:
            out.insert(0, "stock", stock)
    if "run_id" not in out.columns:
        out.insert(0, "run_id", run_id)
    else:
        out["run_id"] = run_id
    if "as_of_date" not in out.columns:
        out.insert(1, "as_of_date", as_of_date)
    else:
        out["as_of_date"] = as_of_date
    if "source_file" not in out.columns:
        out["source_file"] = str(path)
    for col in columns:
        if col not in out.columns:
            out[col] = None
    return out[columns]


def read_csv_chunks(path: Path, chunksize: int):
    try:
        yield from pd.read_csv(path, encoding="utf-8-sig", chunksize=chunksize)
    except UnicodeDecodeError:
        yield from pd.read_csv(path, chunksize=chunksize)
    except pd.errors.EmptyDataError:
        return


def write_detail_streaming(
    *,
    library: ScreenDatasetLibrary,
    dataset_type: str,
    paths: list[Path],
    run_id: str,
    as_of_date: str,
    retention_tier: str,
    chunksize: int,
    metadata: dict[str, Any],
) -> DatasetManifest:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except Exception as exc:  # pragma: no cover - depends on runtime packages
        raise RuntimeError("pyarrow is required for streaming detail materialization") from exc

    if dataset_type not in DETAIL_DATASETS:
        raise ValueError(f"streaming writer only supports detail datasets: {dataset_type}")
    if not paths:
        raise ValueError(f"no source files for {dataset_type}")

    library.init()
    dataset_id = library.dataset_id(dataset_type, run_id, as_of_date)
    base_dir = library.partition_root / dataset_type / f"run_id={safe_part(run_id)}"
    columns = detail_columns(paths)
    writers: dict[str, Any] = {}
    schemas: dict[str, Any] = {}
    tmp_paths: dict[str, Path] = {}
    final_paths: dict[str, Path] = {}
    row_counts: dict[str, int] = defaultdict(int)
    total_rows = 0

    def append_bucket(bucket: str, part: pd.DataFrame) -> None:
        nonlocal total_rows
        if part.empty:
            return
        final_path = base_dir / f"symbol_bucket={safe_part(bucket)}" / "part-00000.parquet"
        tmp_path = final_path.with_suffix(final_path.suffix + ".tmp")
        final_path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pandas(part, preserve_index=False)
        if bucket not in writers:
            if tmp_path.exists():
                tmp_path.unlink()
            writers[bucket] = pq.ParquetWriter(tmp_path, table.schema, compression="snappy")
            schemas[bucket] = table.schema
            tmp_paths[bucket] = tmp_path
            final_paths[bucket] = final_path
        else:
            table = table.cast(schemas[bucket], safe=False)
        writers[bucket].write_table(table)
        rows = int(len(part))
        row_counts[bucket] += rows
        total_rows += rows

    try:
        for path in paths:
            for raw_chunk in read_csv_chunks(path, chunksize=chunksize):
                chunk = normalize_detail_chunk(
                    raw_chunk,
                    path=path,
                    dataset_type=dataset_type,
                    run_id=run_id,
                    as_of_date=as_of_date,
                    columns=columns,
                )
                stock_series = chunk["stock"] if "stock" in chunk.columns else pd.Series(["unknown"] * len(chunk))
                buckets = stock_series.map(symbol_bucket)
                for bucket, part in chunk.groupby(buckets, dropna=False, sort=False):
                    append_bucket(str(bucket), part)
    finally:
        close_errors = []
        for writer in writers.values():
            try:
                writer.close()
            except Exception as exc:
                close_errors.append(str(exc))
        if close_errors:
            raise RuntimeError("; ".join(close_errors))

    if total_rows <= 0:
        raise ValueError(f"no rows materialized for {dataset_type}")

    files: list[DatasetFile] = []
    for bucket, tmp_path in sorted(tmp_paths.items()):
        final_path = final_paths[bucket]
        tmp_path.replace(final_path)
        files.append(
            DatasetFile(
                dataset_type=dataset_type,
                path=str(final_path),
                relative_path=str(final_path.relative_to(library.root)),
                row_count=int(row_counts[bucket]),
                size_bytes=final_path.stat().st_size,
                sha256=sha256_file(final_path),
                partition_values={"symbol_bucket": str(bucket)},
            )
        )

    manifest_path = library.manifest_root / f"{safe_part(dataset_id)}.json"
    manifest = DatasetManifest(
        dataset_id=dataset_id,
        dataset_type=dataset_type,
        run_id=run_id,
        as_of_date=as_of_date,
        schema_version=1,
        storage_format="parquet",
        retention_tier=retention_tier,
        partition_keys=default_partition_keys(dataset_type),
        row_count=int(total_rows),
        file_count=len(files),
        content_hash=hash_file_digests(item.sha256 for item in files),
        created_at=now_iso(),
        root_path=str(library.root),
        manifest_path=str(manifest_path),
        source_files=[str(path) for path in paths],
        metadata={**metadata, "streaming_writer": True, "chunksize": int(chunksize)},
        files=files,
    )
    write_json_atomic(manifest_path, manifest.to_dict())
    library.register_manifest(manifest)
    return manifest


def stock_from_filename(name: str) -> str:
    import re

    match = re.search(r"(\d{6})_(SZ|SH|BJ)", name, flags=re.IGNORECASE)
    if not match:
        return ""
    return f"{match.group(1)}.{match.group(2).upper()}"


def validate_dataset_types(values: list[str], include_details: bool) -> list[str]:
    dataset_types: list[str] = []
    valid = SUMMARY_DATASETS | DETAIL_DATASETS
    for value in values:
        for part in str(value).split(","):
            item = part.strip()
            if not item:
                continue
            if item not in valid:
                raise ValueError(f"unsupported dataset type: {item}")
            if item in DETAIL_DATASETS and not include_details:
                raise ValueError(f"{item} requires --include-details")
            if item not in dataset_types:
                dataset_types.append(item)
    return dataset_types or list(DEFAULT_DATASET_TYPES)


def snapshot_catalog_db(db_path: Path, snapshot_root: Path) -> str:
    if not db_path.exists():
        return ""
    snapshot_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    snapshot_path = snapshot_root / f"{stamp}_{db_path.stem}_catalog_snapshot.db"
    src = sqlite3.connect(db_path)
    dst = sqlite3.connect(snapshot_path)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    return str(snapshot_path)


def materialize(args: argparse.Namespace) -> dict[str, Any]:
    root = resolve(args.screen_root)
    summary = read_json(root / "reports" / "summary.json")
    run_id = args.run_id or infer_run_id(root, summary)
    as_of_date = args.as_of_date or infer_as_of_date(summary)
    dataset_types = validate_dataset_types(args.dataset_types, include_details=args.include_details)
    library = ScreenDatasetLibrary(root=root, db_path=args.db_path or None)

    snapshot_path = ""
    if args.execute and not args.no_snapshot:
        snapshot_path = snapshot_catalog_db(library.db_path, library.datasets_root / "catalog_snapshots")

    results: list[MaterializeResult] = []
    for dataset_type in dataset_types:
        try:
            if dataset_type in DETAIL_DATASETS and not args.execute:
                paths = source_paths(root, dataset_type)
                if args.max_detail_files > 0:
                    paths = paths[: args.max_detail_files]
                results.append(
                    MaterializeResult(
                        dataset_type=dataset_type,
                        status="dry_run",
                        source_files=[str(path) for path in paths],
                        source_file_count=len(paths),
                        message=(
                            "streaming detail materialization will read CSV chunks and write one Parquet file per symbol bucket; "
                            "pass --execute to write this dataset"
                        ),
                    )
                )
                continue

            if dataset_type in DETAIL_DATASETS and args.execute:
                paths = source_paths(root, dataset_type)
                if not args.force_full_detail and args.max_detail_files <= 0:
                    raise ValueError(
                        f"{dataset_type} is a detail dataset; pass --max-detail-files N for a pilot "
                        "or --force-full-detail to materialize every matching CSV"
                    )
                if args.max_detail_files > 0:
                    paths = paths[: args.max_detail_files]
                manifest = write_detail_streaming(
                    library=library,
                    dataset_type=dataset_type,
                    paths=paths,
                    run_id=run_id,
                    as_of_date=as_of_date,
                    retention_tier=args.retention_tier,
                    chunksize=args.detail_chunksize,
                    metadata={
                        "materialized_by": "materialize_screen_dataset.py",
                        "legacy_screen_root": str(root),
                        "include_details": bool(args.include_details),
                        "max_detail_files": int(args.max_detail_files),
                        "force_full_detail": bool(args.force_full_detail),
                    },
                )
                results.append(
                    MaterializeResult(
                        dataset_type=dataset_type,
                        status="materialized",
                        source_files=[str(path) for path in paths],
                        source_rows=int(manifest.row_count),
                        manifest_rows=int(manifest.row_count),
                        file_count=int(manifest.file_count),
                        source_file_count=len(paths),
                        dataset_id=manifest.dataset_id,
                        manifest_path=manifest.manifest_path,
                    )
                )
                continue

            if dataset_type == "reports":
                frame, paths = load_report_frame(root=root, run_id=run_id, as_of_date=as_of_date)
            else:
                frame, paths = load_dataset_frame(
                    root=root,
                    dataset_type=dataset_type,
                    run_id=run_id,
                    as_of_date=as_of_date,
                    max_detail_files=args.max_detail_files,
                    force_full_detail=args.force_full_detail,
                )
            if frame.empty:
                results.append(
                    MaterializeResult(
                        dataset_type=dataset_type,
                        status="skipped_empty",
                        source_files=[str(path) for path in paths],
                        source_file_count=len(paths),
                        message="no rows to materialize",
                    )
                )
                continue
            if not args.execute:
                results.append(
                    MaterializeResult(
                        dataset_type=dataset_type,
                        status="dry_run",
                        source_files=[str(path) for path in paths],
                        source_rows=int(len(frame)),
                        source_file_count=len(paths),
                        message="pass --execute to write this dataset",
                    )
                )
                continue
            manifest = library.write_table(
                dataset_type=dataset_type,
                frame=frame,
                run_id=run_id,
                as_of_date=as_of_date,
                retention_tier=args.retention_tier,
                source_files=paths,
                metadata={
                    "materialized_by": "materialize_screen_dataset.py",
                    "legacy_screen_root": str(root),
                    "include_details": bool(args.include_details),
                    "max_detail_files": int(args.max_detail_files),
                    "force_full_detail": bool(args.force_full_detail),
                    "db_upsert": bool(dataset_type == "reports" and not args.no_db_upsert),
                },
            )
            db_rows_upserted = 0
            if dataset_type == "reports" and not args.no_db_upsert:
                db_rows_upserted = upsert_backtest_reports(library.db_path, frame, run_id=run_id)
            loaded_rows = len(library.read_dataset(manifest.dataset_id)) if args.verify else manifest.row_count
            status = "materialized" if loaded_rows == len(frame) else "row_mismatch"
            results.append(
                MaterializeResult(
                    dataset_type=dataset_type,
                    status=status,
                    source_files=[str(path) for path in paths],
                    source_rows=int(len(frame)),
                    manifest_rows=int(loaded_rows),
                    file_count=int(manifest.file_count),
                    source_file_count=len(paths),
                    dataset_id=manifest.dataset_id,
                    manifest_path=manifest.manifest_path,
                    db_rows_upserted=db_rows_upserted,
                    message="" if status == "materialized" else "read-back row count differs from source rows",
                )
            )
        except Exception as exc:
            results.append(MaterializeResult(dataset_type=dataset_type, status="failed", message=str(exc)))
            if args.fail_fast:
                raise

    payload = {
        "mode": "execute" if args.execute else "dry_run",
        "screen_root": str(root),
        "db_path": str(library.db_path),
        "snapshot_path": snapshot_path,
        "run_id": run_id,
        "as_of_date": as_of_date,
        "dataset_types": dataset_types,
        "results": [asdict(item) for item in results],
    }
    return payload


def print_summary(payload: dict[str, Any]) -> None:
    print(f"AI-Agent screen dataset materializer ({payload['mode']})")
    print(f"root={payload['screen_root']}")
    print(f"run_id={payload['run_id']} as_of_date={payload['as_of_date']}")
    if payload.get("snapshot_path"):
        print(f"catalog_snapshot={payload['snapshot_path']}")
    for item in payload["results"]:
        print(
            f"- {item['dataset_type']}: {item['status']} "
            f"source_files={item.get('source_file_count', len(item.get('source_files', [])))} "
            f"source_rows={item['source_rows']} manifest_rows={item['manifest_rows']} files={item['file_count']}"
        )
        if item.get("dataset_id"):
            print(f"  dataset_id={item['dataset_id']}")
        if item.get("db_rows_upserted"):
            print(f"  db_rows_upserted={item['db_rows_upserted']}")
        if item.get("message"):
            print(f"  {item['message']}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Materialize legacy AI-Agent screen CSV files as dataset-library Parquet.")
    parser.add_argument("--screen-root", default=str(DEFAULT_SCREEN_ROOT))
    parser.add_argument("--db-path", default="")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--as-of-date", default="")
    parser.add_argument("--dataset-types", action="append", default=[], help="Comma-separated dataset types.")
    parser.add_argument("--include-details", action="store_true", help="Allow signals/daily_ledger/trades materialization.")
    parser.add_argument("--max-detail-files", type=int, default=0, help="Pilot cap for detail CSV files per detail dataset.")
    parser.add_argument("--force-full-detail", action="store_true", help="Materialize every matching detail CSV file.")
    parser.add_argument("--detail-chunksize", type=int, default=50000, help="Rows per CSV chunk for streaming detail materialization.")
    parser.add_argument("--retention-tier", default="hot", choices=["hot", "warm", "cold"])
    parser.add_argument("--execute", action="store_true", help="Actually write Parquet, manifests, and catalog rows.")
    parser.add_argument("--no-snapshot", action="store_true", help="Skip catalog DB snapshot before execute.")
    parser.add_argument("--no-db-upsert", action="store_true", help="For reports, skip controlled upsert into backtest_reports.")
    parser.add_argument("--no-verify", dest="verify", action="store_false", help="Skip read-back row-count verification.")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    payload = materialize(args)
    print_summary(payload)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    failed = any(item["status"] in {"failed", "row_mismatch"} for item in payload["results"])
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
