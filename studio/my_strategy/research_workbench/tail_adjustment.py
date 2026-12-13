"""Fetch and append independent Sina HFQ/KLC evidence for post-archive sessions."""

from __future__ import annotations

import argparse
import bisect
from contextlib import closing
from datetime import date, datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import file_digest, sha256
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from my_strategy.storage.db_paths import raw_db_path

from .data import _read_bars
from .expert_config import _ARCHIVE

_FACTOR_URL = "https://finance.sina.com.cn/realstock/company/{}/hfq.js"
_LOCAL = threading.local()
_DECODER_INIT_LOCK = threading.Lock()
_PRICES = ("open", "high", "low", "close")
EVIDENCE_FILES = ("verified_tail_hfq.parquet", "tail_execution_reference.parquet")
STATUS_FILE = "verified_nontrading.csv"


def _timestamp() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def _channel():
    if not hasattr(_LOCAL, "session"):
        from akshare.stock.cons import hk_js_decode, zh_sina_a_stock_hist_url
        import py_mini_racer as mr

        # MiniRacer initializes a shared V8 memory pool. Creating the first
        # contexts concurrently can abort the process on Windows.
        with _DECODER_INIT_LOCK:
            decoder = mr.MiniRacer()
            decoder.eval(hk_js_decode)
        session = requests.Session()
        session.trust_env = False
        _LOCAL.session = session
        _LOCAL.decoder = decoder
        _LOCAL.klc_url = zh_sina_a_stock_hist_url
    return _LOCAL.session, _LOCAL.decoder, _LOCAL.klc_url


def _vendor(stock: str) -> str:
    code, exchange = stock.split(".")
    return exchange.lower() + code


def _fetch(stock: str, start: str, end: str) -> tuple[list[dict], list[dict], dict]:
    session, decoder, klc_url = _channel()
    vendor = _vendor(stock)
    response = session.get(_FACTOR_URL.format(vendor), timeout=(5, 12))
    response.raise_for_status()
    prefix = re.match(r"\s*var\s+" + re.escape(vendor) + r"hfq\s*=\s*", response.text)
    if not prefix:
        raise ValueError("Sina factor document identity mismatch")
    payload, _ = json.JSONDecoder().raw_decode(response.text[prefix.end():])
    if not isinstance(payload.get("data"), list) or payload.get("total") != len(payload["data"]):
        raise ValueError("Sina factor document count mismatch")
    factors = []
    seen = set()
    for row in payload["data"]:
        day = date.fromisoformat(row["d"]).isoformat()
        factor = float(row["f"])
        if day in seen or not math.isfinite(factor) or factor <= 0:
            raise ValueError("Duplicate or invalid Sina factor")
        seen.add(day)
        if day <= end:
            factors.append({"stock": stock, "effective_date": day, "hfq_factor": factor})
    factors.sort(key=lambda row: row["effective_date"])
    factor_digest = sha256(response.content).hexdigest()

    response = session.get(klc_url.format(vendor), timeout=(5, 12))
    response.raise_for_status()
    if len(response.content) > 1_000_000:
        raise ValueError("Unexpected Sina KLC response size")
    key = re.match(r"\s*var\s+KLC_K[2L]_" + re.escape(vendor) + r'\s*=\s*"([A-Za-z0-9+/=]+)"\s*;', response.text)
    if not key:
        raise ValueError("Sina KLC document identity mismatch")
    decoded = decoder.call("d", key[1])
    if not isinstance(decoded, list):
        raise ValueError("Unexpected decoded Sina KLC payload")
    reference = []
    seen = set()
    for row in decoded:
        day = str(row.get("date", ""))[:10]
        if not start <= day <= end:
            continue
        if day in seen:
            raise ValueError("Duplicate Sina KLC stock/date")
        seen.add(day)
        volume = row.get("volume")
        prices = [row.get(name) for name in _PRICES]
        if not isinstance(volume, (int, float)) or not math.isfinite(volume) or volume <= 0 or int(volume) != volume:
            continue
        if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0 for value in prices):
            continue
        open_, high, low, close = prices
        if not low <= min(open_, close) <= max(open_, close) <= high:
            continue
        amount = row.get("amount")
        if not isinstance(amount, (int, float)) or not math.isfinite(amount) or amount <= 0:
            amount = None
        preclose = row.get("prevclose")
        if not isinstance(preclose, (int, float)) or not math.isfinite(preclose) or preclose <= 0:
            preclose = None
        reference.append({"stock": stock, "date": day, **dict(zip(_PRICES, prices, strict=True)),
                          "volume": int(volume), "amount": amount, "preclose": preclose,
                          "source": "sina_klc_reported"})
    status = {"stock": stock, "factor_rows": len(factors), "reference_rows": len(reference),
              "factor_document_sha256": factor_digest, "status": "ok", "error": ""}
    return factors, reference, status


def _atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def _append(path: Path, new: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    if new.empty:
        return pd.read_parquet(path) if path.exists() else new, 0
    if not path.exists():
        _atomic_parquet(path, new)
        return new, len(new)
    old = pd.read_parquet(path)
    normalized_old = old.copy()
    normalized_old["date"] = pd.to_datetime(normalized_old["date"], errors="raise").dt.strftime("%Y-%m-%d")
    new = new.copy()
    new["date"] = pd.to_datetime(new["date"], errors="raise").dt.strftime("%Y-%m-%d")
    overlap = normalized_old[["stock", "date"]].merge(new[["stock", "date"]], on=["stock", "date"])
    if not overlap.empty:
        common = normalized_old.merge(new, on=["stock", "date"], suffixes=("_old", "_new"))
        for column in normalized_old.columns.intersection(new.columns).difference(["stock", "date"]):
            left, right = common[f"{column}_old"], common[f"{column}_new"]
            if not ((left.eq(right)) | (left.isna() & right.isna())).all():
                raise ValueError(f"尾段证据试图改写已有 {path.name} 的 {column}。")
    additions = new.merge(normalized_old[["stock", "date"]].assign(archived=True),
                          on=["stock", "date"], how="left")
    additions = additions.loc[additions["archived"].isna()].drop(columns="archived")
    if additions.empty:
        return old, 0
    combined = pd.concat([old, additions], ignore_index=True, sort=False)
    combined["_day"] = pd.to_datetime(combined["date"])
    combined = combined.sort_values(["stock", "_day"]).drop(columns="_day").reset_index(drop=True)
    if combined.duplicated(["stock", "date"]).any():
        raise ValueError(f"尾段证据 {path.name} 出现重复股票日。")
    _atomic_parquet(path, combined)
    return combined, len(additions)


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _write_manifest(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def active_tail_evidence(root: Path) -> Path | None:
    """Return the verified active version. An invalid pointer never falls back to older files."""
    pointer = root / "current.json"
    if not pointer.is_file():
        return None
    active = json.loads(pointer.read_text(encoding="utf-8"))
    version = active.get("version", "")
    if not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", version):
        raise ValueError("尾段证据版本指针无效。")
    folder = root / "versions" / version
    manifest = folder / "manifest.json"
    if _digest(manifest) != active.get("manifest_sha256"):
        raise ValueError("尾段证据版本清单哈希不符。")
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    if (set(files).intersection(EVIDENCE_FILES) != set(EVIDENCE_FILES)
            or set(files) - {*EVIDENCE_FILES, STATUS_FILE}
            or any(_digest(folder / name) != digest for name, digest in files.items())):
        raise ValueError("尾段证据文件哈希不符。")
    return folder


def publish_tail_evidence(staging: Path, root: Path, version: str) -> Path:
    """Append a checked acquisition to a new immutable version and activate it."""
    from .market_update import update_lock

    if staging.resolve().is_relative_to(root.resolve()):
        raise ValueError("发布需要独立于尾段缓存的暂存目录。")
    with update_lock():
        return _publish_tail_evidence(staging, root, version)


def _publish_tail_evidence(staging: Path, root: Path, version: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", version):
        raise ValueError("尾段证据版本号无效。")
    source_manifest = staging / "manifest.json"
    acquisition = json.loads(source_manifest.read_text(encoding="utf-8"))
    if (acquisition.get("status") != "completed"
            or Path(acquisition["raw_db_path"]).resolve() != raw_db_path().resolve()
            or any(_digest(staging / name) != acquisition["files"].get(name) for name in EVIDENCE_FILES)):
        raise ValueError("尾段采集证据不完整，或与配置的原始仓不一致。")
    parent = active_tail_evidence(root) or root
    folder = root / "versions" / version
    folder.mkdir(parents=True, exist_ok=False)
    names = [*EVIDENCE_FILES]
    previous = {name: _digest(parent / name) for name in names}
    appended = {}
    for name in EVIDENCE_FILES:
        target = folder / name
        shutil.copyfile(parent / name, target)
        _, appended[name] = _append(target, pd.read_parquet(staging / name))
    status_sources = [directory / STATUS_FILE for directory in (parent, staging)]
    status = [pd.read_csv(path, dtype=str) for path in status_sources if path.is_file()]
    if status:
        combined = pd.concat(status, ignore_index=True).drop_duplicates()
        if combined.duplicated(["stock", "date"]).any():
            raise ValueError("尾段非交易状态证据试图改写已有股票日。")
        combined.to_csv(folder / STATUS_FILE, index=False, encoding="utf-8")
        names.append(STATUS_FILE)
    if any(_digest(parent / name) != digest for name, digest in previous.items()):
        raise ValueError("发布时旧尾段证据已改变。")
    manifest = folder / "manifest.json"
    _write_manifest(manifest, {
        "schema": "khquant_tail_evidence_v1", "version": version, "parent": str(parent.resolve()),
        "parent_sha256": previous, "appended_rows": appended, "created_at": _timestamp(),
        "acquisition": str(source_manifest.resolve()), "acquisition_sha256": _digest(source_manifest),
        "files": {name: _digest(folder / name) for name in names},
    })
    _write_manifest(root / "current.json", {"version": version, "manifest_sha256": _digest(manifest)})
    return folder


def update_tail(start: str, end: str, output_dir: Path, *, threads: int = 6) -> dict:
    roster = pd.read_csv(_ARCHIVE["roster"])
    stocks = sorted(roster.loc[roster["list_date"].le(end) & (
        roster["delist_date"].isna() | roster["delist_date"].gt(start)
    ), "stock"].astype(str))
    raw_warehouse = raw_db_path().resolve(strict=True)
    with closing(sqlite3.connect(raw_warehouse.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("BEGIN")
        bars = _read_bars(connection, stocks, start, end)
    bars["date"] = pd.to_datetime(bars["date"]).dt.strftime("%Y-%m-%d")
    bars = bars.loc[bars["has_trade_price"].eq(1) & bars["volume"].gt(0)].copy()
    factors: list[dict] = []
    reference: list[dict] = []
    statuses = []
    with ThreadPoolExecutor(max_workers=threads) as pool:
        jobs = {pool.submit(_fetch, stock, start, end): stock for stock in stocks}
        for count, future in enumerate(as_completed(jobs), 1):
            stock = jobs[future]
            try:
                stock_factors, stock_reference, status = future.result()
                factors.extend(stock_factors)
                reference.extend(stock_reference)
            except Exception as exc:
                status = {"stock": stock, "factor_rows": 0, "reference_rows": 0,
                          "factor_document_sha256": "", "status": "provider_error", "error": str(exc)[:300]}
            statuses.append(status)
            if count % 100 == 0 or count == len(jobs):
                failures = sum(row["status"] != "ok" for row in statuses)
                print(f"TAIL_HFQ_CHECKPOINT {count}/{len(jobs)} provider_errors={failures}", flush=True)
                if count == 100 and failures == 100:
                    raise RuntimeError("首个百股批次全部失败，停止尾段复权下载。")
    factor_frame = pd.DataFrame(factors)
    adjusted_rows = []
    if not factor_frame.empty:
        grouped = {stock: part.sort_values("effective_date") for stock, part in factor_frame.groupby("stock")}
        for row in bars.itertuples(index=False):
            stock_factors = grouped.get(row.stock)
            if stock_factors is None:
                continue
            days = stock_factors["effective_date"].tolist()
            position = bisect.bisect_right(days, row.date) - 1
            if position < 0:
                continue
            factor = float(stock_factors.iloc[position]["hfq_factor"])
            adjusted_rows.append({"stock": row.stock, "date": row.date,
                                  **{name: getattr(row, f"trade_{name}") * factor for name in _PRICES},
                                  "hfq_factor": factor, "factor_effective_date": days[position],
                                  "raw_price_source": row.source})
    adjusted = pd.DataFrame(adjusted_rows)
    reference_frame = pd.DataFrame(reference)
    hfq_path = output_dir / "verified_tail_hfq.parquet"
    reference_path = output_dir / "tail_execution_reference.parquet"
    hfq, hfq_added = _append(hfq_path, adjusted)
    reference, reference_added = _append(reference_path, reference_frame)
    errors = [row for row in statuses if row["status"] != "ok"]
    result = {
        "schema": "khquant_tail_adjustment_v1", "status": "partial" if errors else "completed",
        "start": start, "end": end, "stocks": len(stocks), "raw_traded_rows": len(bars),
        "raw_db_path": str(raw_warehouse),
        "hfq_rows": len(hfq), "hfq_added": hfq_added, "reference_rows": len(reference), "reference_added": reference_added,
        "provider_errors": errors, "created_at": _timestamp(),
        "adjustment_math": "raw OHLC * latest Sina HFQ factor with effective_date <= bar date",
        "reference_basis": "Sina KLC raw OHLC, whole shares and reported CNY amount",
        "files": {path.name: sha256(path.read_bytes()).hexdigest() for path in (hfq_path, reference_path) if path.exists()},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = output_dir / "manifest.json.tmp"
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, output_dir / "manifest.json")
    print(json.dumps({key: result[key] for key in ("status", "hfq_added", "reference_added", "raw_traded_rows")}, ensure_ascii=False), flush=True)
    return result


def main() -> int:
    root = _ARCHIVE["status_updates"].parent / "hfq-tail"
    parser = argparse.ArgumentParser(description="Collect Sina HFQ/KLC evidence, or publish a verified staging directory.")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--output", type=Path, help="Independent staging directory for collection or publication.")
    parser.add_argument("--publish-version", help="Activate a completed --output directory as a new evidence version.")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.publish_version:
        if args.output is None or args.start is not None or args.end is not None:
            parser.error("--publish-version 只读取已完成的 --output 暂存目录，无需 --start 和 --end。")
        print(publish_tail_evidence(args.output, root, args.publish_version), flush=True)
        return 0
    if args.start is None or args.end is None:
        parser.error("采集需要 --start 和 --end。")
    output = args.output or root
    if (root / "current.json").is_file() and output.resolve().is_relative_to(root.resolve()):
        parser.error("尾段缓存已有已锁定版本。请使用 --output 指定独立暂存目录，再另行使用 --publish-version 发布。")
    result = update_tail(args.start, args.end, output, threads=args.threads)
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
