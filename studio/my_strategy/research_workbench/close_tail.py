"""Verify executable stock-days before publishing a post-close continuation."""

from __future__ import annotations

from functools import lru_cache
import logging
from pathlib import Path
import shutil

import pandas as pd

from my_strategy.core.paths import ARTIFACT_RUNS_ROOT
from my_strategy.core.run_context import make_run_id, stable_hash
from . import data_update, expert_tail_replay as replay, latent_api, nontrading, tail_adjustment as collector
from .expert_config import _ARCHIVE
from .runner import write_json
from .universe import load_universe


class PendingCoverage(ValueError):
    """Keep a failed attempt's counts together without making it publishable."""

    def __init__(self, message: str, run_id: str, checked: dict) -> None:
        super().__init__(message)
        self.staged = {"run_id": run_id, "date": checked["date"],
                       "days": checked["days"], "message": checked["message"]}
        self.staged.update({key: checked[key] for key in ("retry_kind", "sources", "evidence_key", "requests")
                            if key in checked})


def summarize(rows: pd.DataFrame, days: pd.DatetimeIndex) -> list[dict]:
    """Count verified prices, independently of whether a file contains the date."""
    result = []
    traded = rows.loc[rows["raw_trade_verified"]]
    for day in days:
        frame = traded.loc[traded["date"].eq(day)]
        entry = {"date": str(day.date()), "traded": len(frame)}
        for field in ("reference", "hfq"):
            valid = frame[field + "_verified"]
            entry[field] = int(valid.sum())
            entry["missing_" + field] = sorted(frame.loc[~valid, "stock"])
        result.append(entry)
    return result


def _inspect(raw, roster, days, paths, staged_status=None) -> list[dict]:
    verified = replay._verified_tail_raw(raw, roster, days, source_paths=paths)
    states = replay._tail_status(roster, days, source_paths=paths)
    if staged_status is not None and not staged_status.empty:
        states = pd.concat([states, staged_status.assign(date=pd.to_datetime(staged_status.date))])
    result = summarize(verified, days)
    for day, entry in zip(days, result, strict=True):
        members = roster.index[roster["list_date"].le(day) & (roster["delist_date"].isna() | roster["delist_date"].gt(day))]
        traded = set(verified.loc[verified["date"].eq(day) & verified["raw_trade_verified"], "stock"])
        excused = set(states.loc[states["date"].eq(day), "stock"])
        if traded & excused:
            raise ValueError(f"{day.date()} 无交易证据与成交行情冲突。")
        entry["missing_status"] = sorted(set(members) - traded - excused)
    return result


def _inputs(first: str, target: str):
    sessions = data_update.trading_sessions()
    days = sessions[(sessions >= first) & (sessions <= target)]
    if days.empty or str(days[-1].date()) != target:
        raise ValueError("尾段目标不在已核验交易日历中。")
    roster = load_universe(_ARCHIVE["roster"], "main_star")
    return replay._read_tail_bars(None, roster, days), roster, days


@lru_cache(maxsize=4)
def _coverage(first: str, target: str, revision: str) -> list[dict]:
    # The cache key includes the warehouse/WAL stamp and every evidence hash.
    return _inspect(*_inputs(first, target), None)


def coverage(first: str, target: str) -> list[dict]:
    return _coverage(first, target, stable_hash(replay.input_revision()))


def describe(details: list[dict]) -> dict:
    missing = sum(len(row["missing_reference"]) for row in details)
    statuses = sum(len(row["missing_status"]) for row in details)
    hfq = sum(len(row["missing_hfq"]) for row in details)
    trading = sum(row["traded"] for row in details)
    message = f"成交参考已核验 {trading - missing:,}/{trading:,} 条。"
    if statuses:
        message += f" {statuses:,} 条交易状态待核验。"
    if hfq:
        message += f" 缺少复权价格 {hfq:,} 条，不参与对应日评分。"
    blocked = missing or statuses or any(not row["hfq"] for row in details)
    return {"date": details[-1]["date"], "days": details, "message": message,
            "status": "blocked" if blocked else "completed"}


def window(target: str, after: str | None) -> str:
    """Include a missed close even when the target day already has some prices."""
    dates = data_update.trading_sessions()
    due = dates[(dates > (after or target)) & (dates <= target)]
    return str(due[0].date()) if len(due) else target


def _matches(receipt: dict, names: tuple[str, ...]) -> bool:
    run_id, files = receipt.get("run_id"), receipt.get("files")
    if not isinstance(run_id, str) or not latent_api.ID.fullmatch(run_id) or not isinstance(files, dict):
        return False
    folder = ARTIFACT_RUNS_ROOT / run_id
    return all((folder / name).is_file() and collector._digest(folder / name) == files.get(name)
               for name in names)


def _pending_json(path: Path) -> dict:
    """An unreadable optional checkpoint cannot supersede the active version."""
    try:
        return latent_api._read(path)
    except (OSError, ValueError):
        logging.getLogger(__name__).warning("暂存回执 %s 无效，跳过复用。", path.name, exc_info=True)
        return {}


def _pending(target: str, parent: Path) -> dict:
    """Check both checkpoints independently. A failed KLC download cannot eat the close snapshot."""
    prior = _pending_json(replay.TAIL_HFQ.parent / "pending.json")
    if prior.get("target") != target or prior.get("parent") != str(parent):
        return {}
    result = {}
    warehouse = str(collector.raw_db_path().resolve())
    if prior.get("raw_db_path", warehouse) != warehouse:
        return {}
    if _matches(prior, collector.EVIDENCE_FILES):
        manifest = ARTIFACT_RUNS_ROOT / prior["run_id"] / "manifest.json"
        meta = _pending_json(manifest)
        if (meta.get("raw_db_path") == warehouse and meta.get("end") == target
                and meta.get("parent", str(parent)) == str(parent)
                and meta.get("files") == prior["files"]
                and ("manifest_sha256" not in prior or collector._digest(manifest) == prior["manifest_sha256"])):
            result.update(run_id=prior["run_id"], files=prior["files"])
            if "manifest_sha256" in prior:
                result.update(manifest_sha256=prior["manifest_sha256"], excluded=meta.get("unavailable_hfq", []))
    snapshot = prior.get("snapshot") or {}
    if isinstance(snapshot, dict) and _matches(snapshot, (collector.STATUS_FILE, "status_check.json")):
        result["snapshot"] = snapshot
    if ("run_id" in prior and "run_id" not in result) or (snapshot and "snapshot" not in result):
        logging.getLogger(__name__).warning("%s 跳过不匹配的暂存证据，重新核验缺口。", target)
    return result


def _key(prior: dict) -> str | None:
    if not prior:
        return None
    return stable_hash({"prices": prior.get("files"), "excluded": prior.get("excluded", []),
                        "status": prior.get("snapshot", {}).get("files", {}).get(collector.STATUS_FILE)})


def evidence_key(target: str) -> str | None:
    """Fingerprint verified pending content only. Timestamps and run IDs do not reset retries."""
    return _key(_pending(target, replay._tail_evidence_paths()[0].parent))


def pending_nontrading(target: str, staged: dict) -> dict[str, str]:
    """Read a pinned status snapshot for download deduplication only, never for publication."""
    if staged.get("date") != target or not staged.get("evidence_key"):
        return {}
    prior = _pending(target, replay._tail_evidence_paths()[0].parent)
    snapshot = prior.get("snapshot")
    if (not snapshot or not prior.get("manifest_sha256") or prior["run_id"] != staged.get("run_id")
            or _key(prior) != staged["evidence_key"]):
        return {}
    meta = _pending_json(ARTIFACT_RUNS_ROOT / prior["run_id"] / "manifest.json")
    if meta.get("snapshot") != snapshot or meta.get("status") != "partial":
        return {}
    days = pd.DatetimeIndex([day["date"] for day in staged["days"]])
    if days.empty or days[-1] != pd.Timestamp(target):
        return {}
    roster = load_universe(_ARCHIVE["roster"], "main_star")
    path = ARTIFACT_RUNS_ROOT / snapshot["run_id"] / collector.STATUS_FILE
    states = nontrading.checked_status(path, roster, days)
    if states.empty:
        return {}
    return {row.stock: f"暂存 {snapshot['run_id']} · {row.market_status}"
            for row in states.loc[states.date == target].itertuples(index=False)}


def _stage(folder: Path, parent: Path, candidate: Path | None, raw, roster, days) -> None:
    folder.mkdir(parents=True, exist_ok=False)
    for name in collector.EVIDENCE_FILES:
        shutil.copyfile(parent / name, folder / name)
    if candidate is None:
        return
    # Carry forward only reverified pairs. A corrected quote must not collide
    # with an earlier mismatched stock-day in the pending parquet.
    hfq, klc = collector.EVIDENCE_FILES
    verified = replay._verified_tail_raw(raw, roster, days, source_paths={
        "hfq": candidate / hfq, "execution_reference": candidate / klc})
    for name, flag in ((hfq, "hfq_verified"), (klc, "reference_verified")):
        accepted = verified.loc[verified[flag] & verified["raw_trade_verified"], ["stock", "date"]].copy()
        accepted["date"] = accepted["date"].dt.strftime("%Y-%m-%d")
        saved = pd.read_parquet(candidate / name)
        saved["date"] = pd.to_datetime(saved["date"]).dt.strftime("%Y-%m-%d")
        collector._append(folder / name, saved.merge(accepted, on=["stock", "date"], validate="one_to_one"))


def _gaps(rows: list[dict], field: str) -> set[tuple[str, str]]:
    return {(stock, row["date"]) for row in rows for stock in row["missing_" + field]}


def _classify(checked: dict, excluded: set, deferred: set, errors: dict, key: str | None) -> dict:
    rows = checked["days"]
    sources = {}
    for field in ("hfq", "reference", "status"):
        missing = _gaps(rows, field)
        if field == "hfq":
            missing -= excluded
        if not missing and (field != "hfq" or all(row["hfq"] for row in rows)):
            sources[field] = "completed"
        elif field in deferred:
            sources[field] = "deferred"
        elif "invalid" in errors.get(field, ()):
            sources[field] = "invalid"
        elif "error" in errors.get(field, ()):
            sources[field] = "error"
        else:
            sources[field] = "waiting"
    kind = ("invalid_evidence" if "invalid" in sources.values() else
            "network_error" if "error" in sources.values() else
            "waiting_source" if sources["reference"] != "completed" else
            "waiting_status" if sources["status"] != "completed" else "waiting_hfq")
    return dict(checked, sources=sources, retry_kind=kind, evidence_key=key)


def ensure(target: str, first: str, *, local_only: bool = False, probe: bool = False,
           defer_sources: tuple[str, ...] = ()) -> dict:
    """Stage incomplete downloads. Only verified versions replace the live pointer."""
    from .market_update import _file_lock

    with _file_lock(".close-tail.lock"):
        hfq, reference, statuses = replay._tail_evidence_paths()
        parent = hfq.parent
        root = replay.TAIL_HFQ.parent
        pending = root / "pending.json"
        raw, roster, days = _inputs(first, target)
        before = _inspect(raw, roster, days, None)
        health = describe(before)
        if health["status"] == "completed" and not any(item["missing_hfq"] for item in before):
            return health
        # A factor may be genuinely unavailable. Avoid repeatedly requesting an
        # already checked exclusion during the same close.
        manifest = latent_api._read(parent / "manifest.json")
        if health["status"] == "completed" and manifest.get("checked_through") == target:
            return health
        prior = _pending(target, parent)
        candidate = ARTIFACT_RUNS_ROOT / prior["run_id"] if "run_id" in prior else None
        snapshot = prior.get("snapshot")
        staged = None
        if snapshot:
            staged = nontrading.checked_status(ARTIFACT_RUNS_ROOT / snapshot["run_id"] / collector.STATUS_FILE,
                                               roster, days)
        paths = dict(_ARCHIVE, hfq=(candidate or parent) / hfq.name,
                     execution_reference=(candidate or parent) / reference.name, versioned_status=statuses)
        rows = _inspect(raw, roster, days, paths, staged) if prior else before
        excluded = set(map(tuple, prior.get("excluded", []))) & _gaps(rows, "hfq")
        deferred = {"hfq", "reference", "status"} if local_only else set(defer_sources)
        health = _classify(describe(rows), excluded, deferred, {}, _key(prior))
        if local_only and "deferred" in health["sources"].values():
            raise PendingCoverage(health["message"], prior.get("run_id", ""), health)

        folder = ARTIFACT_RUNS_ROOT / make_run_id("close-tail", target)
        _stage(folder, parent, candidate, raw, roster, days)
        progress = dict(prior, target=target, parent=str(parent), raw_db_path=str(collector.raw_db_path().resolve()))
        status_path = folder / collector.STATUS_FILE
        if snapshot:
            shutil.copyfile(ARTIFACT_RUNS_ROOT / snapshot["run_id"] / collector.STATUS_FILE, status_path)
        errors = {"status": []}
        if _gaps(rows, "status") and "status" not in deferred:
            receipt = nontrading.stage_status(folder, roster, days, raw)
            errors["status"] = receipt.get("errors", [])
            write_json(folder / "status_check.json", dict(receipt, previous=snapshot))
            if status_path.exists():
                progress["snapshot"] = dict(run_id=folder.name, files={
                    name: collector._digest(folder / name) for name in (collector.STATUS_FILE, "status_check.json")})
                # The dated exchange snapshot disappears at the next session.
                # Save it even if the bulk KLC fetch is interrupted.
                write_json(pending, progress)
        paths.update(hfq=folder / hfq.name, execution_reference=folder / reference.name)
        if status_path.exists():
            paths["versioned_status"] = status_path
            if statuses is not None:
                combined = pd.concat([pd.read_csv(statuses), pd.read_csv(status_path)])
                paths["versioned_status"] = folder / "combined.csv"
                combined.drop_duplicates().to_csv(paths["versioned_status"], index=False)

        need = {field: set() if field in deferred else _gaps(rows, field) for field in ("hfq", "reference")}
        need["hfq"] -= excluded
        acquisition = collector.update_tail(first, target, folder, missing=need, probe=probe)
        checked = describe(_inspect(raw, roster, days, paths))
        for error in acquisition["provider_errors"]:
            for field, kind in error["errors"].items():
                errors.setdefault(field, []).append(kind)
        for field in need:
            unresolved = set(map(tuple, acquisition["unresolved"][field]))
            if (_gaps(checked["days"], field) & need[field]) - unresolved:
                errors.setdefault(field, []).append("invalid")
            if field == "hfq" and not acquisition["hfq_postponed"]:
                # Only a successfully decoded document with no applicable
                # factor permits a stock-level exclusion. Never infer 1.0.
                failed = {error["stock"] for error in acquisition["provider_errors"] if "hfq" in error["errors"]}
                covered = {row["date"] for row in checked["days"] if row["hfq"]}
                excluded.update((s, d) for s, d in unresolved if s not in failed and d in covered)
        progress.update(run_id=folder.name, files=acquisition["files"], excluded=sorted(excluded))
        classified = _classify(checked, excluded, deferred, errors, _key(progress))
        classified["requests"] = {
            field: dict(requested=acquisition.get(field+"_requested", 0),
                        postponed=acquisition.get(field+"_postponed", 0),
                        probes=acquisition.get(field+"_probes", 0),
                        failures=sum(field in error["errors"] for error in acquisition["provider_errors"]))
            for field in ("hfq", "reference")
        }
        complete = checked["status"] == "completed" and set(classified["sources"].values()) == {"completed"}
        acquisition.update(unavailable_hfq=sorted(excluded), snapshot=progress.get("snapshot"),
                           parent=str(parent), reused_from=prior.get("run_id"), sources=classified["sources"],
                           status="completed" if complete else "partial", checked_through=target if complete else None)
        write_json(folder / "manifest.json", acquisition)
        progress["manifest_sha256"] = collector._digest(folder / "manifest.json")
        write_json(pending, progress)
        if not complete:
            gaps = len(_gaps(checked["days"], "reference"))
            message = f"成交参考仍缺 {gaps:,} 条。" if gaps else checked["message"]
            raise PendingCoverage(message + f" 已保留进度 {folder.name}。", folder.name, classified)
        replay._preflight_prices(raw, roster, days, source_paths=paths)
        if replay._tail_evidence_paths()[0].parent != parent:
            raise ValueError("采集期间尾段版本变化，等待重新核验。")
        collector.publish_tail_evidence(folder, root, folder.name)
        return {**checked, "run_id": folder.name}
