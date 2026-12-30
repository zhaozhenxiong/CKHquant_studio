"""Attach verified reasons to daily scores without changing the scoring pipeline."""
from __future__ import annotations

from functools import lru_cache
import json
import logging
import math
from pathlib import Path
import sqlite3
import zlib

import pandas as pd

from . import evidence_store, expert_replay, full_rag_replay_tail as tail, latent_api

LOG = logging.getLogger(__name__)


def _pinned(source, day: str) -> tuple[Path, dict] | None:
    origin = (getattr(source, "report", None) or {}).get("source") or {}
    items = [item for item in origin.get("full_tail", []) if day in item["dates"]]
    if not items:
        return None
    if len(items) != 1:
        raise ValueError("评分日对应多个 RAG 输入批次。")
    item = items[0]
    folder = latent_api._run_folder(item["run_id"])
    manifest = expert_replay._file(folder, tail.REPORT)
    info = latent_api._read(manifest)
    if (expert_replay._sha(manifest) != item["sha256"] or info["schema"] != tail.SCHEMA
            or info["run_id"] != item["run_id"] or info["dates"] != item["dates"]
            or info["model_id"] != source.model_id or info["base"] != origin["study_report"]):
        raise ValueError("RAG 证据与回测账本不一致。")
    path = expert_replay._file(folder, "data_snapshots/rag.parquet")
    if expert_replay._sha(path) != info["files"]["rag"]:
        raise ValueError("归档 RAG 证据摘要不符。")
    return path, info


@lru_cache(maxsize=8)
def _reasons(path: Path, digest: str, day: str) -> tuple[tuple[tuple[str, str], ...], tuple[str, ...]]:
    frame = pd.read_parquet(path, columns=["stock", "date", "rag_q50", "rag_reason"])
    frame = frame.loc[pd.to_datetime(frame.date).eq(day)]
    if frame.stock.duplicated().any() or frame.stock.isna().any() or not frame.rag_reason.eq("ok").equals(
            frame.rag_q50.notna()):
        raise ValueError("归档 RAG 原因与评分不一致。")
    missing = frame.loc[frame.rag_q50.isna()]
    return tuple(zip(missing.stock, missing.rag_reason)), tuple(frame.loc[frame.rag_q50.notna(), "stock"])


def _window(payload: bytes, day: str, required: int) -> dict:
    # Same published bar mask as evidence_build._source_bars. Stop at the last
    # factor change and never let a later session alter an earlier explanation.
    if evidence_store.BAR_COLUMNS != ("date", "open", "high", "low", "close", "volume",
                                      "has_trade_price", "corporate_action"):
        raise ValueError("无法识别 RAG 日线字段。")
    count = 0
    last = None
    for date, op, high, low, close, _, traded, reset in reversed(json.loads(zlib.decompress(payload))):
        if date > day or not traded:
            continue
        if (not all(v is not None and math.isfinite(v) and v > 0 for v in (op, high, low, close))
                or low > min(op, close) or high < max(op, close)):
            continue
        if (last is None and date != day) or (last is not None and date >= last):
            return {}
        last = date
        count += 1
        if count >= required:
            return {}
        if reset:
            return {"window_bars": count, "window_reset_date": date}
    return {"window_bars": count} if count else {}


@lru_cache(maxsize=8)
def _counts(path: Path, revision: str, run: str, symbols: tuple[str, ...], day: str, required: int) -> dict:
    rows = {}
    with evidence_store.open_index(path) as db:
        meta = evidence_store.read_manifest(db)
        if (meta["revision"], meta["run_id"]) != (revision, run):
            return {}
        for offset in range(0, len(symbols), 500):
            batch = symbols[offset:offset+500]
            query = "SELECT symbol, bars FROM symbol_inputs WHERE symbol IN (" + ",".join("?" for _ in batch) + ")"
            for stock, payload in db.execute(query, batch):
                rows[stock] = _window(payload, day, required)
    return rows


_FACTOR_COLUMNS = ["stock", "date", "hfq_factor", "factor_effective_date"]


def _factor_rows(path: Path, day: str) -> pd.DataFrame:
    """Admit verified positive factors effective no later than each quote."""
    rows = pd.read_parquet(path, columns=_FACTOR_COLUMNS)
    rows["date"] = pd.to_datetime(rows.date)
    rows = rows.loc[rows.date.le(day)].copy()
    rows["factor_effective_date"] = pd.to_datetime(rows.factor_effective_date)
    if (rows.empty or rows[_FACTOR_COLUMNS].isna().any().any()
            or rows.duplicated(["stock", "date"]).any()
            or not rows.hfq_factor.between(0, float("inf"), inclusive="neither").all()
            or rows.factor_effective_date.gt(rows.date).any()):
        raise ValueError("复权因子重复、无效或生效日越界。")
    return rows


def _active_factors() -> Path:
    from .expert_tail_replay import TAIL_HFQ
    from .tail_adjustment import active_tail_evidence

    folder = active_tail_evidence(TAIL_HFQ.parent)
    if not folder:
        raise ValueError("尚无已核验的复权尾仓版本。")
    return folder / TAIL_HFQ.name


@lru_cache(maxsize=4)
def _missing_actions(path: Path, digest: str, after: str, day: str) -> tuple[str, int]:
    frame = _factor_rows(path, day)
    return frame.date.max().date().isoformat(), int(frame.loc[frame.factor_effective_date.gt(after), "stock"].nunique())


def coverage(day: str) -> dict:
    """Report the action horizon of the published evidence index, never advance it here."""
    from .evidence_store import status

    day = expert_replay._day(day)
    manifest = status()
    end = manifest.get("latest_date")
    cutoff = manifest.get("coverage", {}).get("corporate_actions", {}).get("last_date")
    result = dict(date=day, index_date=end, actions_date=cutoff, tail_date=None, unindexed_actions=None)
    if not cutoff or not end:
        return dict(result, status="unavailable", message="暂无可核验的 RAG 复权覆盖记录。")
    if min(cutoff, end) >= day:
        return dict(result, status="ready", message=f"RAG 证据与复权因子已覆盖 {day}。", unindexed_actions=0)
    try:
        path = _active_factors()
        latest, count = _missing_actions(path, expert_replay._sha(path), cutoff, day)
        result.update(tail_date=latest, unindexed_actions=count)
        message = f"RAG 复权证据截至 {cutoff}，尾仓截至 {latest}，{count} 只证券的新生效因子尚未纳入索引。"
    except (OSError, ValueError, LookupError, TypeError) as exc:
        LOG.warning("RAG action coverage unavailable on %s: %s", day, exc)
        message = f"RAG 复权证据截至 {cutoff}，尾仓尚未核验。"
    return dict(result, status="partial", message=message)


def _factor_input(base: Path, extra: Path, day: str) -> Path:
    """Materialize a content-bound factor tape for a new close, outside historical ledgers."""
    from my_strategy.core.run_context import create_run_context, stable_hash
    from my_strategy.core.paths import artifact_run_dir
    from .evidence_build import _lock
    from .runner import _write_table

    day = expert_replay._day(day)
    config = dict(day=day, base=expert_replay._sha(base), tail=expert_replay._sha(extra), schema=1)
    digest = stable_hash(config)
    run_id = f"{day.replace('-', '')}-rag-actions-{digest[:24]}"
    folder = artifact_run_dir(run_id)
    path = folder / "data_snapshots" / "factors.parquet"
    with _lock(folder / "build.lock"):
        receipt = latent_api._read(folder / "metadata.json")
        if receipt.get("sha256"):
            if receipt["config"] != config or expert_replay._sha(path) != receipt["sha256"]:
                raise ValueError("已冻结的复权输入摘要不一致。")
            return path
        fixed, recent = _factor_rows(base, day), _factor_rows(extra, day)
        if (fixed.date.max() >= recent.date.min() or recent.date.max() != pd.Timestamp(day)
                or expert_replay._sha(extra) != config["tail"] or expert_replay._sha(base) != config["base"]):
            raise ValueError("索引复权区间重合、未覆盖目标日或来源版本变化。")
        context = create_run_context(task="rag-actions", as_of_date=day, config=config,
                                     data_version=digest, run_id=run_id)
        combined = pd.concat([fixed, recent], ignore_index=True)
        combined["date"] = combined.date.dt.date
        _write_table(path, combined)
        context.write_metadata(dict(config=config, sha256=expert_replay._sha(path),
                                    base_path=str(base), tail_path=str(extra)))
    return path


def refresh(day: str) -> dict:
    """Switch on verified tail actions only for a new trading day on the managed index."""
    from . import evidence_build
    from my_strategy.core.paths import ARTIFACT_RUNS_ROOT

    current = evidence_store.status()
    config = dict(current.get("build_config") or {})
    configured = config.get("corporate_actions_path")
    if not configured or not current.get("latest_date") or day <= current["latest_date"]:
        return evidence_store.refresh(day)
    base = evidence_build.SOURCE_ROOT / "hfq-market" / "verified_market_hfq.parquet"
    previous = Path(configured)
    if previous.resolve() != base.resolve():
        # Respect any custom research input; only advance our own managed tape.
        if (previous.name != "factors.parquet" or previous.parent.name != "data_snapshots"
                or previous.parent.parent.parent.resolve() != ARTIFACT_RUNS_ROOT.resolve()
                or "-rag-actions-" not in previous.parent.parent.name):
            return evidence_store.refresh(day)
    config["corporate_actions_path"] = str(_factor_input(base, _active_factors(), day))
    return evidence_build.build(output=evidence_store.index_path(), end=day, **config)


def _receipt(item: dict) -> tuple[Path, str, int, int]:
    from my_strategy.core.paths import ARTIFACT_RUNS_ROOT, DATA_ROOT

    path = Path(item["path"]).resolve(strict=True)
    if not any(path.is_relative_to(root.resolve()) for root in (DATA_ROOT, ARTIFACT_RUNS_ROOT)):
        raise ValueError("复权输入不在受管目录中。")
    stat = path.stat()
    return path, item["sha256"], stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=8)
def _warnings(base: tuple, extra: tuple, cutoff: str, day: str, first: str, required: int,
              scored: tuple[str, ...]) -> dict[str, str]:
    """Flag only provable issues. Sessions bound the maximum possible post-action window."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    if any(expert_replay._sha(item[0]) != item[1] for item in (base, extra)):
        raise ValueError("复权输入与当日评分证据摘要不符。")
    fixed = pq.read_table(base[0], columns=["stock", "date"])
    # An upper bound suffices to prove that a full window is impossible, even
    # if every factor record coincided with a trade. Never borrow future rows.
    until = pd.Timestamp(min(cutoff, day)).date()
    fixed = fixed.filter(pc.less_equal(fixed["date"].cast(pa.date32()), until))
    counts = fixed.group_by("stock").aggregate([("stock", "count")]).to_pandas().set_index("stock").stock_count
    recent = _factor_rows(extra[0], day)
    recent = recent.loc[recent.date.gt(cutoff)]
    counts = counts.add(recent.groupby("stock").size(), fill_value=0).reindex(scored, fill_value=0)
    warnings = {stock: f"复权窗口待核验 · 仅有 {int(n)}/{required} 条因子记录"
                for stock, n in counts[counts.lt(required)].items()}
    changes = recent.loc[recent.stock.isin(scored) & recent.factor_effective_date.gt(max(first, cutoff))]
    for stock, effective in changes.groupby("stock").factor_effective_date.max().items():
        warnings[stock] = f"复权窗口待核验 · {effective.date()} 新因子未纳入索引"
    return warnings


def details(source, day: str) -> dict[str, dict]:
    """Read sealed RAG reasons and supplemental warnings without changing any score.

    Absent archives have no details. If the live index has rotated, retain only
    what the originally sealed parquet and manifest establish about the reason.
    """
    try:
        pinned = _pinned(source, expert_replay._day(day))
        if pinned is None:
            return {}
        path, info = pinned
        proof = info["sources"]["rag"]
        required = int(proof["window"])
        if required <= 0:
            raise ValueError("RAG 证据窗口无效。")
        missing, scored = _reasons(path, info["files"]["rag"], day)
        rows = {s: {"rag_reason": reason, "window_required": required} for s, reason in missing}
    except (OSError, ValueError, LookupError, TypeError, latent_api.RouteError) as exc:
        LOG.warning("Cannot verify sealed RAG reasons on %s: %s", day, exc)
        return {}
    symbols = tuple(s for s, reason in missing if reason == "evidence_window_unavailable")
    try:
        index = evidence_store.index_path()
        with evidence_store.open_index(index) as db:
            meta = evidence_store.read_manifest(db)
            if (meta["revision"], meta["run_id"]) != (proof["index_revision"], proof["index_run_id"]):
                return rows
            cutoff = meta.get("coverage", {}).get("corporate_actions", {}).get("last_date")
            extra = info["sources"].get("input_revision", {}).get("hfq")
            first = db.execute("SELECT date FROM sessions WHERE date<=? ORDER BY date DESC LIMIT 1 OFFSET ?",
                               (day, required-1)).fetchone() if cutoff and extra and scored else None
        if symbols:
            for stock, counts in _counts(index, meta["revision"], meta["run_id"], symbols, day, required).items():
                rows[stock].update(counts)
        if first:
            base = meta["source"]["files"]["corporate_actions_path"]
            warnings = _warnings(_receipt(base), _receipt(extra), cutoff, day, first[0], required, scored)
            rows.update({stock: {"window_warning": text} for stock, text in warnings.items()})
    except (OSError, ValueError, LookupError, TypeError, sqlite3.Error, zlib.error) as exc:
        LOG.warning("Cannot verify RAG window lengths on %s: %s", day, exc)
    return rows
