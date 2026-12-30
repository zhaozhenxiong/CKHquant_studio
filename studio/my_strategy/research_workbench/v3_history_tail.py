"""Resume a staged Sina KLC check. Never activate tail evidence or schedule a close."""

from __future__ import annotations

import argparse
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

from my_strategy.core.paths import ARTIFACT_ROOT, ARTIFACT_RUNS_ROOT, DATA_ROOT
from my_strategy.core.run_context import stable_hash
from my_strategy.latent_quant import data as market

from . import close_tail
from . import tail_adjustment as tail
from .runner import write_json

LOG = logging.getLogger(__name__)
BASE = ARTIFACT_ROOT / "v3_history" / "staging"
PENDING = DATA_ROOT / "raw" / "workbench_updates" / "20261120" / "hfq-tail" / "pending.json"
PRICES = ["open", "high", "low", "close"]
FIELDS = ["stock", "date", *PRICES, "volume", "amount", "preclose", "source", "available_at"]
FLAGS = {"research_only": True, "publication_allowed": False, "stage": "reference"}
URL = "https://finance.sina.com.cn/realstock/company/{symbol}/hisdata_klc2/klc_kl.js"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _folder(session):
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{8}", session):
        raise ValueError("无效的隔离会话编号。")
    folder = BASE / session / "tail"
    if folder.resolve() != BASE.resolve() / session / "tail":
        raise ValueError("禁止重定向暂存输出。")
    return folder


def _inputs(day):
    pending = _read(PENDING)
    run = pending["run_id"]
    if (
        date.fromisoformat(day).isoformat() != day
        or pending["target"] != day
        or not re.fullmatch(r"[a-zA-Z0-9_-]+", run)
    ):
        raise ValueError("待核验来源与日期不一致。")
    src = ARTIFACT_RUNS_ROOT / run
    if tail._digest(src / "manifest.json") != pending["manifest_sha256"]:
        raise ValueError("待核验来源摘要不一致。")
    receipt = _read(src / "manifest.json")
    warehouse = tail.raw_db_path().resolve(strict=True)
    if (
        receipt["end"] != day
        or receipt["start"] != day
        or receipt["files"] != pending["files"]
        or Path(receipt["raw_db_path"]).resolve() != warehouse
        or Path(pending["raw_db_path"]).resolve() != warehouse
        or receipt["status"] != "partial"
    ):
        raise ValueError("目标必须是同一原始仓的单日待核验快照。")
    for name in tail.EVIDENCE_FILES:
        if tail._digest(src / name) != pending["files"][name]:
            raise ValueError("暂存来源档案已变化。")
    raw, roster, days = close_tail._inputs(day, day)
    verified = close_tail.replay._verified_tail_raw(
        raw,
        roster,
        days,
        source_paths={
            "hfq": src / tail.EVIDENCE_FILES[0],
            "execution_reference": src / tail.EVIDENCE_FILES[1],
        },
    )
    needed = verified.loc[verified.raw_trade_verified & ~verified.reference_verified]
    wanted = {(r.stock, day) for r in needed.itertuples()}
    frozen = receipt["unresolved"]["reference"]
    if (
        not wanted
        or len(needed) != len(wanted)
        or len(frozen) != len(wanted)
        or wanted != set(map(tuple, frozen))
    ):
        raise ValueError("待采范围与原始行情复核不一致。")
    raw = raw.loc[raw.stock.isin(needed.stock)].sort_values("stock").reset_index(drop=True)
    raw["has_trade_price"] = raw.has_trade_price.eq(1)
    if (
        len(raw) != len(wanted)
        or raw.stock.duplicated().any()
        or not raw.stock.str.fullmatch(r"\d{6}\.(SH|SZ)", na=False).all()
        or not raw.date.eq(pd.Timestamp(day)).all()
        or not raw.has_trade_price.all()
    ):
        raise ValueError("待核验原始行情存在重复、错日、错股或缺少成交价。")
    identity = {
        "target": day,
        "input_run": run,
        "input_sha256": pending["manifest_sha256"],
        "raw_db": warehouse.name,
        "raw_sha256": stable_hash(raw.to_json(orient="split", double_precision=15)),
        "requested": len(raw),
        "source_url": URL,
    }
    return raw, identity


class _Limit:
    def __init__(self, rate):
        self.rate = rate
        self.lock = threading.Lock()
        self.next = 0.0

    def wait(self):
        with self.lock:
            time.sleep(max(0.0, self.next - time.monotonic()))
            self.next = time.monotonic() + 1 / self.rate


def _fetch(stock, day, limiter):
    limiter.wait()
    _, rows, status = tail._fetch(stock, day, day, hfq=False, reference=True)
    now = tail._timestamp()
    entry = {"stock": stock, "checked_at": now}
    if status["errors"]:
        return entry | {"reason": status["error"] or "provider_error"}
    if status["invalid_dates"]:
        return entry | {"reason": "invalid_klc"}
    if not rows:
        return entry | {"reason": "not_published"}
    if (
        len(rows) != 1
        or rows[0]["date"] != day
        or rows[0]["stock"] != stock
        or rows[0]["source"] != "sina_klc_reported"
    ):
        return entry | {"reason": "identity_mismatch"}
    return entry | {"row": rows[0] | {"available_at": now}}


def _history(folder, identity):
    records = {}
    parts = {}
    for path in sorted(folder.glob("batch-*.json")):
        batch = _read(path)
        if (
            batch["identity"] != identity
            or stable_hash(batch["records"]) != batch["sha256"]
            or path.name != f"batch-{len(parts) + 1:05}.json"
        ):
            raise ValueError("断点与本次目标不一致或已损坏。")
        parts[path.name] = tail._digest(path)
        seen = set()
        for r in batch["records"]:
            if r["stock"] in seen or (
                "row" in r
                and (r["row"]["stock"] != r["stock"] or r["row"]["available_at"] != r["checked_at"])
            ):
                raise ValueError("断点中有重复或错配记录。")
            seen.add(r["stock"])
            records[r["stock"]] = r
    receipt = folder / "manifest.json"
    if receipt.exists():
        pinned = _read(receipt)
        if (
            any(pinned.get(k) != v for k, v in identity.items())
            or not pinned["batches"].items() <= parts.items()
        ):
            raise ValueError("已登记的断点被移除或改变。")
    return records, parts


def _match(folder, raw, identity, records):
    if not set(records) <= set(raw.stock):
        raise ValueError("采集结果超出目标范围。")
    day = identity["target"]
    rows = pd.DataFrame([r["row"] for r in records.values() if r.get("row")], columns=FIELDS).sort_values(
        "stock"
    )
    # Preserve the archive's floating point preclose even if the provider omitted every value.
    rows = rows.astype({name: "float64" for name in [*PRICES, "preclose"]})
    valid = set()
    late = set()
    snapshot = folder / "reported.parquet"
    if len(rows):
        if (
            not rows.date.eq(day).all()
            or not rows.source.eq("sina_klc_reported").all()
            or not rows.stock.isin(raw.stock).all()
            or rows.stock.duplicated().any()
            or not rows.available_at.str.fullmatch(
                r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+08:00", na=False
            ).all()
            or not rows.available_at.str.slice(0, 10).ge(day).all()
        ):
            raise ValueError("采集股票、时点、来源或数量无效。")
        late = set(rows.loc[rows.available_at.str.slice(0, 10).gt(day), "stock"])
    tail._atomic_parquet(snapshot, rows.reset_index(drop=True))
    if len(rows):
        checked = market._match_execution_reference(raw, snapshot, raw.stock.tolist())
        valid = set(checked.loc[checked.reference_verified, "stock"]) - late
    return rows, valid, late


def _finish(folder, raw, identity, records, parts):
    rows, valid, late = _match(folder, raw, identity, records)
    output = folder / "tail_execution_reference.parquet"
    tail._atomic_parquet(output, rows[rows.stock.isin(valid)].reset_index(drop=True))
    failures = {
        s: "received_after_day"
        if s in late
        else records.get(s, {}).get("reason", "ohlcv_mismatch" if s in records else "not_attempted")
        for s in raw.stock
        if s not in valid
    }
    report = {
        **identity,
        **FLAGS,
        "schema": "v3_staged_klc_v1",
        "status": "partial" if failures else "completed",
        "checked_at": tail._timestamp(),
        "reported": len(rows),
        "verified": len(valid),
        "unresolved": failures,
        "files": {name: tail._digest(folder / name) for name in (output.name, "reported.parquet")},
        "implementation_sha256": tail._digest(Path(__file__)),
        "batches": parts,
        "available_at_basis": "actual receipt time in Asia/Shanghai, never backdated",
    }
    receipt = folder / "manifest.json"
    if receipt.exists():
        previous = _read(receipt)
        if (previous | {"checked_at": report["checked_at"]}) == report:
            return previous
    write_json(receipt, report)
    return report


def collect(
    session: str,
    day: str,
    *,
    workers: int = 6,
    rate: int = 10,
    batch_size: int = 50,
    verify_only: bool = False,
) -> dict:
    """Recheck a pending Shanghai trading day into staging. verify_only disables all network access.

    Return the local manifest. Raise ValueError on evidence drift, damaged batches or unsafe paths.
    """
    if not (1 <= workers <= 6 and 1 <= rate <= 10 and 1 <= batch_size <= 100):
        raise ValueError("采集速率超出限制。")
    folder = _folder(session)
    raw, identity = _inputs(day)
    folder.mkdir(parents=True, exist_ok=True)
    records, parts = _history(folder, identity)
    if verify_only:
        return _finish(folder, raw, identity, records, parts)
    valid, late = _match(folder, raw, identity, records)[1:] if records else (set(), set())
    remaining = set(raw.stock) - valid - late
    sample = tail._sample(remaining) if len(remaining) >= 100 else set()
    rest = sorted(remaining - sample)
    batches = ([sorted(sample)] if sample else []) + [
        rest[i : i + batch_size] for i in range(0, len(rest), batch_size)
    ]
    limiter = _Limit(rate)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for codes in batches:
            rows = list(pool.map(lambda code: _fetch(code, day, limiter), codes))
            batch = folder / f"batch-{len(parts) + 1:05}.json"
            if batch.exists():
                raise FileExistsError(batch)
            write_json(batch, {"identity": identity, "sha256": stable_hash(rows), "records": rows})
            parts[batch.name] = tail._digest(batch)
            records.update({r["stock"]: r for r in rows})
            count = sum("row" in r for r in records.values())
            good = sum("row" in r for r in rows)
            LOG.info(
                "KLC sampled=%s received=%s/%s batch=%s/%s", len(records), count, len(raw), good, len(codes)
            )
            if not good and len(codes) >= 8:
                break
    if _inputs(day)[1] != identity:
        raise ValueError("采集期间原始仓或来源发生变化。")
    if _history(folder, identity)[1] != parts:
        raise ValueError("采集期间断点发生变化。")
    return _finish(folder, raw, identity, records, parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--day", required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    target = _folder(args.session)
    target.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(target / "progress.log", encoding="utf-8")],
    )
    result = collect(args.session, args.day, verify_only=args.verify_only)
    LOG.info("KLC verified=%d unresolved=%d", result["verified"], len(result["unresolved"]))
    raise SystemExit(0 if result["status"] == "completed" else 2)
