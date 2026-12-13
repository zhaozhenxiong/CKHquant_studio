"""Immutable, locally verified inputs for a new full-universe expert training run.

Snapshots contain bounded raw bars and copied price/status evidence.  Old frozen
research inputs remain untouched; a request carries only a content identifier.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from my_strategy.core.paths import ARTIFACT_ROOT
from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant.domestic_runner import _sha
from my_strategy.storage.db_paths import raw_db_path

from .data import _load_benchmark, _read_bars
from .evidence_build import _lock
from .runner import write_json
from .universe import load_universe


ROOT = ARTIFACT_ROOT / "expert_training_snapshots"
SCHEMA = "khquant_expert_training_snapshot_v1"
_ID = re.compile(r"[a-f0-9]{32}")


def load(snapshot_id: str, *, verify: bool = True) -> dict:
    """Read a trusted content identifier, rejecting changed files or a forged manifest."""
    if not isinstance(snapshot_id, str) or not _ID.fullmatch(snapshot_id):
        raise ValueError("训练快照编号无效。")
    folder = ROOT / snapshot_id
    manifest = json.loads((folder / "snapshot.json").read_text(encoding="utf-8"))
    identity = manifest["identity"]
    if (manifest.get("schema") != SCHEMA or manifest.get("snapshot_id") != snapshot_id
            or stable_hash(identity)[:32] != snapshot_id):
        raise ValueError("训练快照身份或清单摘要不一致。")
    for key, item in identity["files"].items():
        name = item["name"]
        if Path(name).name != name or name in {"", ".", ".."}:
            raise ValueError("训练快照包含无效文件路径。")
        path = folder / name
        if not path.is_file() or (verify and _sha(path) != item["sha256"]):
            raise ValueError(f"训练快照文件校验失败：{key}")
    return manifest


def paths(snapshot_id: str) -> dict[str, Path]:
    manifest = load(snapshot_id)
    return {key: ROOT / snapshot_id / item["name"] for key, item in manifest["identity"]["files"].items()}


def latest() -> dict | None:
    """Inspect published snapshot metadata; GETs never build or select a new snapshot."""
    candidates = []
    if ROOT.is_dir():
        for path in ROOT.glob("*/snapshot.json"):
            if not _ID.fullmatch(path.parent.name):
                continue
            try:
                candidates.append(load(path.parent.name, verify=False))
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return max(candidates, key=lambda row: (row["identity"]["end"], row["created_at"]), default=None)


def _joined_prices(base: Path, tail: Path, cutoff: str, end: str) -> pd.DataFrame:
    first = pd.read_parquet(base)
    first["date"] = pd.to_datetime(first["date"], errors="raise").dt.normalize()
    pieces = [first.loc[first["date"].le(min(pd.Timestamp(cutoff), pd.Timestamp(end)))]]
    if end > cutoff:
        second = pd.read_parquet(tail)
        second["date"] = pd.to_datetime(second["date"], errors="raise").dt.normalize()
        pieces.append(second.loc[second["date"].gt(pd.Timestamp(cutoff)) & second["date"].le(pd.Timestamp(end))])
    combined = pd.concat(pieces, ignore_index=True)
    if "factor_effective_date" in combined:
        combined["factor_effective_date"] = pd.to_datetime(combined["factor_effective_date"], errors="raise").dt.normalize()
    for column in (name for name in combined if name.endswith("_at")):
        combined[column] = combined[column].map(
            lambda value: value.isoformat() if hasattr(value, "isoformat") else value,
        ).astype("string")
    if combined.empty or combined[["stock", "date"]].isna().any().any() or combined.duplicated(["stock", "date"]).any():
        raise ValueError("训练快照价格缺少唯一股票交易日。")
    return combined.sort_values(["stock", "date"], kind="stable").reset_index(drop=True)


def _materialize(stage: Path, day: str) -> dict:
    from . import expert_config as config, expert_tail_replay as tail
    from .data_update import trading_sessions
    from .latent_api import _calendar_path
    from .market_update import update_lock

    sources = dict(config._ARCHIVE)
    hfq, reference, status = tail._tail_evidence_paths()
    calendar = _calendar_path()
    sessions = trading_sessions(calendar)
    end = pd.Timestamp(day)
    if end not in sessions:
        raise ValueError("训练快照末日须为已核验交易日。")
    days = sessions[(sessions >= config.START) & (sessions <= end)]
    if days.empty:
        raise ValueError("训练快照缺少历史交易日。")
    dependencies = {**sources, "current_calendar": calendar}
    if day > config.HISTORICAL_END:
        dependencies.update(tail_adjusted=hfq, tail_reference=reference, tail_benchmark=tail.BENCHMARK)
        if status:
            dependencies["tail_status"] = status
    source_hashes = {key: {"path": str(path.resolve()), "sha256": _sha(path)}
                     for key, path in dependencies.items()}
    roster = load_universe(sources["roster"], config.DEFAULT_UNIVERSE_POLICY)
    with update_lock(), closing(sqlite3.connect(raw_db_path().resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("BEGIN")
        raw = _read_bars(connection, roster.index.tolist(), config.WARMUP, day)
    if raw.empty or raw.duplicated(["stock", "date"]).any() or raw["date"].max() != end:
        raise ValueError("训练快照原始行情不完整或包含重复股票交易日。")
    observed = pd.DatetimeIndex(raw.loc[raw["has_trade_price"].eq(1), "date"].unique())
    if len(days.difference(observed)):
        raise ValueError("训练快照存在完全缺失的原始行情交易日。")
    raw.to_parquet(stage / "raw.parquet", index=False, compression="zstd")
    adjusted = _joined_prices(sources["adjusted"], hfq, config.HISTORICAL_END, day)
    execution = _joined_prices(sources["reference"], reference, config.HISTORICAL_END, day)
    for key, frame in (("adjusted", adjusted), ("reference", execution)):
        if len(days.difference(pd.DatetimeIndex(frame["date"].unique()))):
            raise ValueError(f"训练快照存在完全缺失的 {key} 交易日。")
        frame.to_parquet(stage / f"{key}.parquet", index=False, compression="zstd")
    benchmark = _load_benchmark(sources["benchmark"])
    benchmark = benchmark.loc[benchmark.index <= end, ["open", "close"]]
    benchmark = tail.extend_benchmark(None, day, benchmark, source_paths={
        "calendar": calendar, "benchmark": tail.BENCHMARK, "raw_db": raw_db_path(),
    })
    benchmark = benchmark.reindex(sessions[(sessions >= config.WARMUP) & (sessions <= end)])
    if not np.isfinite(benchmark[["open", "close"]]).all().all() or not benchmark.gt(0).all().all():
        raise ValueError("训练快照基准价格存在缺口。")
    benchmark.rename_axis("date").reset_index().to_parquet(stage / "benchmark.parquet", index=False)
    files = {key: f"{key}.parquet" for key in ("raw", "adjusted", "reference", "benchmark")}
    for key in ("roster", "classification", "status_roster", "status_updates", "status_star"):
        name = f"{key}{sources[key].suffix}"
        shutil.copyfile(sources[key], stage / name)
        files[key] = name
    if status:
        rows = pd.concat([pd.read_csv(stage / files["status_updates"]), pd.read_csv(status)], ignore_index=True)
        rows.drop_duplicates().to_csv(stage / files["status_updates"], index=False)
    shutil.copyfile(calendar, stage / "calendar.csv")
    files["calendar"] = "calendar.csv"
    after = {key: {"path": str(path.resolve()), "sha256": _sha(path)} for key, path in dependencies.items()}
    if source_hashes != after:
        raise ValueError("封存期间行情依赖发生变化，请重试新快照。")
    listed = set(roster.index)
    covered = set(adjusted["stock"]) & set(execution["stock"]) & set(raw["stock"])
    return {
        "start": config.START, "end": day, "sessions": len(days),
        "mature_label_signal_end": days[-7].date().isoformat() if len(days) >= 7 else None,
        "universe_policy": config.DEFAULT_UNIVERSE_POLICY, "membership": config.FULL_MEMBERSHIP,
        "roster_count": len(roster), "raw_rows": len(raw),
        "without_joint_price_evidence": sorted(listed - covered),
        "historical_availability": "reconstructed_local_sources; not prospective observations",
        "sources": source_hashes,
        "files": {key: {"name": name, "sha256": _sha(stage / name)} for key, name in files.items()},
    }


def build(day: str) -> dict:
    """Publish a content-addressed snapshot after a consistent read and evidence checks."""
    if datetime.fromisoformat(day).date().isoformat() != day:
        raise ValueError("训练快照日期须为 YYYY-MM-DD。")
    ROOT.mkdir(parents=True, exist_ok=True)
    with _lock(ROOT / ".build.lock"):
        with TemporaryDirectory(prefix=".snapshot-", dir=ROOT) as temporary:
            stage = Path(temporary) / "inputs"
            stage.mkdir()
            identity = _materialize(stage, day)
            snapshot_id = stable_hash(identity)[:32]
            destination = ROOT / snapshot_id
            if destination.exists():
                return load(snapshot_id)
            context = create_run_context(task="expert-training-snapshot", as_of_date=day,
                                         config={"snapshot_id": snapshot_id}, data_version=snapshot_id)
            manifest = {"schema": SCHEMA, "snapshot_id": snapshot_id, "identity": identity,
                        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"), "run": context.to_dict()}
            write_json(stage / "snapshot.json", manifest)
            stage.rename(destination)
            context.write_metadata({"training_snapshot": str(destination), "snapshot_id": snapshot_id})
            return load(snapshot_id)
