"""Fetch unadjusted BaoStock bars into an isolated repair-evidence directory."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.paths import ARTIFACT_ROOT, DATA_ROOT

ARCHIVE = DATA_ROOT / "raw/workbench_universe/20261120/execution-liquidity"
STAGING = ARTIFACT_ROOT / "v3_history/staging"
FIELDS = "date,code,open,high,low,close,volume,amount,adjustflag,tradestatus"
KEYS = ["stock", "date"]
VALUES = ["open", "high", "low", "close", "volume", "amount"]
SOURCE = "BaoStock.query_history_k_data_plus.adjustflag-3"
MANIFEST = "baostock-reference-verified-manifest.json"
INTERVAL = 0.5


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write(path: Path, data: pd.DataFrame | dict) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    if path.suffix == ".parquet":
        data.to_parquet(tmp, index=False)
    else:
        raw = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        tmp.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)
    tmp.replace(path)


def _read(path: Path) -> dict:
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def _gaps(stage: Path) -> pd.DataFrame:
    frame = pd.read_parquet(stage / "gaps.parquet", columns=[*KEYS, "reason"])
    frame.date = pd.to_datetime(frame.date)
    if (
        frame.empty
        or frame.isna().any(axis=None)
        or frame.duplicated(KEYS).any()
        or not frame.stock.astype(str).str.fullmatch(r"[0-9]{6}\.(SH|SZ)").all()
        or frame.date.dt.tz is not None
        or not frame.date.eq(frame.date.dt.normalize()).all()
        or not frame.reason.isin(["price", "invalid", "no_raw"]).all()
    ):
        raise ValueError("历史待核对清单含重复、无效日期或未知任务。")
    return frame


def _archived(root: Path) -> pd.DataFrame:
    meta = _read(root / MANIFEST)
    if meta["adjustflag"] != 3 or meta["units"]["volume"] != "shares" or meta["units"]["amount"] != "CNY":
        raise ValueError("BaoStock 本地归档的复权或单位不符。")
    frames = []
    for kind in ("reference", "quarantine"):
        record = meta[kind]
        path = root / record["path"]
        if path.resolve().parent != root.resolve() or _sha(path) != record["sha256"]:
            raise ValueError("BaoStock 历史清单校验失败。")
        frame = pd.read_parquet(path, columns=[*KEYS, *VALUES[:5]])
        frame.date = pd.to_datetime(frame.date)
        frames.append(frame.assign(archived=kind))
    return pd.concat(frames, ignore_index=True)


def _queue(gaps: pd.DataFrame, archive: pd.DataFrame) -> list[tuple[str, str, str]]:
    todo = gaps.merge(archive[KEYS], how="left", indicator=True, validate="one_to_one")
    todo = todo[todo._merge.eq("left_only")]
    todo = todo.assign(recent=todo.date.ge("2026-05-25"), middle=todo.date.ge("2025-10-30"))
    by = todo.groupby("stock").agg(
        start=("date", "min"),
        end=("date", "max"),
        latest=("recent", "sum"),
        prior=("middle", "sum"),
        size=("date", "size"),
    )
    return [
        (s, str(r.start.date()), str(r.end.date()))
        for s, r in by.sort_values(["latest", "prior", "size"], ascending=False, kind="stable").iterrows()
    ]


def _code(stock: str) -> str:
    return stock[7:].lower() + "." + stock[:6]


class _ReceiveError(RuntimeError):
    """The provider SDK reported a transport error, not a rejection."""

    def __init__(self, stock: str, reason: str):
        self.stock = stock
        self.completed = 0
        super().__init__(reason)


def _query(client, stock: str, start: str, end: str) -> dict:
    reply = client.query_history_k_data_plus(
        _code(stock), FIELDS, start_date=start, end_date=end, frequency="d", adjustflag="3"
    )
    rows = []
    while reply.error_code == "0" and reply.next():
        rows.append(reply.get_row_data())
    if reply.error_code in {"10002007", "10002008"}:
        raise _ReceiveError(stock, f"BaoStock {reply.error_code}: {reply.error_msg}")
    if reply.error_code != "0":
        raise RuntimeError(f"BaoStock {reply.error_code}: {reply.error_msg}")
    return {
        "stock": stock,
        "start": start,
        "end": end,
        "source": SOURCE,
        "fields": FIELDS,
        "rows": rows,
        "time": _now(),
    }


def fetch(stage: Path, cache: Path, *, status_only: bool = False) -> None:
    """One connection, one range per ticker. An explicit provider refusal stops the job."""
    if any("10001011" in _read(path)["reason"] for path in (stage / "quotes").glob("stop-*.json")):
        raise RuntimeError("BaoStock 10001011 已拒绝访问，本次采集不得重试。")
    failures = {}
    deferred = set()
    consecutive = 0
    while True:
        try:
            _fetch_pending(stage, cache, deferred, status_only=status_only)
            if deferred:
                raise RuntimeError(f"多次超时，尚未完成的标的 {sorted(deferred)}")
            return
        except _ReceiveError as exc:
            consecutive = 1 if exc.completed else consecutive + 1
            if consecutive >= 4:
                raise
            failures[exc.stock] = failures.get(exc.stock, 0) + 1
            if failures[exc.stock] >= 2:
                deferred.add(exc.stock)
                print(_now(), "deferred", exc.stock, flush=True)
            delay = 10 * 2 ** (consecutive - 1)
            print(_now(), exc.stock, str(exc), "resume after", delay, flush=True)
            time.sleep(delay)


def _fetch_pending(stage: Path, cache: Path, deferred: set[str], *, status_only: bool) -> None:
    import baostock as bs

    dest = stage / "quotes" / "raw"
    gaps = _gaps(stage)
    if status_only:
        gaps = gaps[gaps.reason.ne("price")]
    _, receipts = _online(gaps, dest.parent)
    if receipts:
        # A completed range with no rows is an attempted request only. It never implies a suspension.
        ranges = pd.DataFrame(
            [name.removesuffix(".json.gz").split("_") for name in receipts], columns=["stock", "start", "end"]
        )
        check = gaps[KEYS].merge(ranges, on="stock", how="inner")
        attempted = check.loc[check.date.between(pd.to_datetime(check.start), pd.to_datetime(check.end)), KEYS]
        covered = gaps.merge(attempted.drop_duplicates(), on=KEYS, how="left", indicator=True)
        gaps = covered.loc[covered._merge.eq("left_only"), gaps.columns]
    todo = _queue(gaps, _archived(cache))
    pending = []
    for stock, start, end in todo:
        if stock in deferred:
            continue
        path = dest / f"{stock}_{start}_{end}.json.gz"
        pending.append((path, stock, start, end))
    print(_now(), "requested", len(todo), "remaining", len(pending), flush=True)
    if not pending:
        return
    default_timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(25)
    connected = False
    stock = None
    completed = 0
    start_at = time.monotonic()
    try:
        result = bs.login()
        if result.error_code != "0":
            raise RuntimeError(f"BaoStock login {result.error_code}: {result.error_msg}")
        connected = True
        for i, (path, stock, start, end) in enumerate(pending, 1):
            receipt = _query(bs, stock, start, end)
            _write(path, receipt)
            _write(path.with_suffix(".sha.json"), {"sha256": _sha(path), "rows": len(receipt["rows"])})
            completed = i
            if i == 1 or i % 25 == 0 or i == len(pending):
                print(_now(), i, stock, len(receipt["rows"]), round(time.monotonic() - start_at, 1), flush=True)
            time.sleep(INTERVAL)
    except Exception as error:
        if isinstance(error, _ReceiveError):
            error.completed = completed
        _write(
            dest.parent / f"stop-{time.time_ns()}.json",
            {"time": _now(), "stock": stock, "reason": str(error)},
        )
        raise
    finally:
        socket.setdefaulttimeout(default_timeout)
        if connected:
            bs.logout()


def _local(gaps: pd.DataFrame, cache: Path) -> tuple[pd.DataFrame, dict]:
    """Read amounts only from original CSVs. Old warehouse quarantine is preserved as provenance."""
    evidence = _archived(cache).merge(gaps[KEYS], on=KEYS, validate="one_to_one")
    files = {}
    pieces = []
    for stock in sorted(evidence.stock.unique()):
        path = cache / "stocks" / (stock + ".csv")
        raw = path.read_bytes()
        source = pd.read_csv(io.BytesIO(raw), usecols=[*KEYS, *VALUES, "source"])
        if not source.stock.eq(stock).all() or not source.source.eq(SOURCE).all():
            raise ValueError(f"原始 BaoStock CSV 身份不符 {stock}")
        files[path.name] = hashlib.sha256(raw).hexdigest()
        pieces.append(source)
    if not pieces:
        return evidence.assign(source=SOURCE, amount=np.nan), files
    prices = pd.concat(pieces, ignore_index=True)
    prices.date = pd.to_datetime(prices.date)
    rows = evidence.merge(prices, on=KEYS, how="left", validate="one_to_one", suffixes=("_sealed", ""))
    for field in VALUES[:5]:
        if not np.allclose(rows[field], rows[field + "_sealed"], atol=1e-6, rtol=0):
            raise ValueError(f"原始 BaoStock CSV 与分层归档的 {field} 不符。")
    return rows[[*KEYS, *VALUES, "source", "archived"]], files


def _online(gaps: pd.DataFrame, dest: Path) -> tuple[pd.DataFrame, dict]:
    rows = []
    files = {}
    for path in sorted((dest / "raw").glob("*.json.gz")):
        side = path.with_suffix(".sha.json")
        if not side.is_file():
            continue
        record = _read(side)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError(f"BaoStock 回执校验失败 {path.name}")
        receipt = json.loads(gzip.decompress(raw))
        stock, start, end = (receipt[k] for k in ("stock", "start", "end"))
        if (
            len(receipt["rows"]) != record["rows"]
            or not re.fullmatch(r"[0-9]{6}\.(SH|SZ)", stock)
            or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", start)
            or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", end)
            or start > end
            or receipt["source"] != SOURCE
            or receipt["fields"] != FIELDS
            or path.name != f"{stock}_{start}_{end}.json.gz"
        ):
            raise ValueError(f"BaoStock 日线回执不符 {path.name}")
        code = _code(stock)
        seen = set()
        for row in receipt["rows"]:
            if (
                len(row) != 10
                or row[1] != code
                or not start <= row[0] <= end
                or row[0] in seen
                or row[-2] != "3"
                or row[-1] not in ("0", "1")
            ):
                raise ValueError(f"非原始未复权日线或身份异常 {path.name}")
            seen.add(row[0])
            if row[-1] == "0" and any(value and float(value) != 0 for value in row[6:8]):
                raise ValueError(f"非交易状态与成交量额冲突 {path.name}")
            rows.append((stock, row[0], *row[2:8], row[-1]))
        files[path.name] = record
    data = pd.DataFrame(rows, columns=[*KEYS, *VALUES, "tradestatus"])
    data.date = pd.to_datetime(data.date)
    data = data.merge(gaps[KEYS], on=KEYS, validate="many_to_one")
    for k in VALUES:
        data[k] = pd.to_numeric(data[k], errors="coerce")
    return data.assign(source=SOURCE, archived="network"), files


def _filter(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    statuses = rows[rows.tradestatus.eq("0")][[*KEYS, "source"]].assign(tradestatus=0).drop_duplicates()
    rows = rows[rows.tradestatus.eq("1")].drop(columns="tradestatus").drop_duplicates([*KEYS, *VALUES])
    keys = pd.concat([statuses[KEYS], rows[KEYS]], ignore_index=True)
    conflicts = keys[keys.duplicated(KEYS, keep=False)].drop_duplicates().assign(conflict=True)
    rows = rows.merge(conflicts, on=KEYS, how="left", validate="many_to_one")
    statuses = statuses.merge(conflicts, on=KEYS, how="left", validate="one_to_one")
    statuses = statuses[statuses.conflict.isna()].drop(columns="conflict")
    good = (
        np.isfinite(rows[VALUES].astype(float)).all(axis=1)
        & rows[VALUES].gt(0).all(axis=1)
        & rows.volume.mod(1).eq(0)
        & rows.high.ge(rows[["open", "close", "low"]].max(axis=1))
        & rows.low.le(rows[["open", "close"]].min(axis=1))
        & (rows.amount / rows.volume).between(rows.low - 0.03, rows.high + 0.03)
        & rows.conflict.isna()
    )
    failed = rows[~good].copy()
    prices = rows[good].drop(columns="conflict").copy()
    prices.volume = prices.volume.astype("int64")
    return prices, statuses, failed


def publish(stage: Path, cache: Path) -> dict:
    """Build a checksummed snapshot of evidence only, never a repaired price feed."""
    dest = stage / "quotes"
    gap_hash = _sha(stage / "gaps.parquet")
    gaps = _gaps(stage)
    local, sources = _local(gaps, cache)
    network, downloads = _online(gaps, dest)
    quotes, status, failed = _filter(pd.concat([local.assign(tradestatus="1"), network], ignore_index=True))
    origins = pd.concat(
        [quotes[KEYS + ["archived"]], status[KEYS].assign(archived="not_traded")], ignore_index=True
    )
    coverage = gaps.merge(origins, on=KEYS, how="left", validate="one_to_one").fillna({"archived": "missing"})
    summary = {}
    for since in ("2026-05-25", "2025-10-30", "2024-06-03"):
        part = coverage[coverage.date.ge(since)]
        summary[since] = pd.crosstab(part.reason, part.archived).to_dict("index")
    if gap_hash != _sha(stage / "gaps.parquet"):
        raise ValueError("核对清单已变更，请重新汇总。")
    products = {
        "quotes.parquet": quotes[[*KEYS, *VALUES, "source"]],
        "status.parquet": status,
        "provenance.parquet": coverage,
        "missing.parquet": coverage[coverage.archived.eq("missing")],
        "rejected.parquet": failed,
        "receipts.json": {"archive": sources, "raw": downloads},
    }
    stops = {p.name: _sha(p) for p in sorted(dest.glob("stop-*.json"))}
    products["receipts.json"]["stops"] = stops
    hashes = {}
    for name, data in products.items():
        path = dest / name
        _write(path, data)
        hashes[name] = _sha(path)
    report = {
        "complete": len(products["missing.parquet"]) == 0,
        "time": _now(),
        "source": SOURCE,
        "adjustflag": 3,
        "units": {"volume": "shares", "amount": "CNY"},
        "archive": cache.name,
        "archive_manifest_sha256": _sha(cache / MANIFEST),
        "gaps_sha256": gap_hash,
        "requested": len(gaps),
        "csv": len(sources),
        "downloaded": len(downloads),
        "last_failure": _read(dest / next(reversed(stops))) if stops else None,
        "quotes": len(quotes),
        "status": len(status),
        "missing": len(products["missing.parquet"]),
        "rejected_rows": len(failed),
        "coverage_since": summary,
        "sha256": hashes,
        "scope": "独立比对证据，未与新浪原始报价交叉确认前不得入库。缺行不能推定停牌。",
    }
    _write(dest / "manifest.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("scope", "sha256")}, ensure_ascii=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("action", choices=["fetch", "publish"])
    parser.add_argument("--status-only", action="store_true", help="仅补采 no_raw / invalid 的股票日期区间")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}", args.session):
        parser.error("invalid session")
    stage = STAGING / args.session
    if stage.resolve() != stage or not (stage / "gaps.parquet").is_file():
        raise ValueError("无法核验暂存目录。")
    for folder in (stage / "quotes", stage / "quotes" / "raw"):
        if folder.resolve() != folder:
            raise ValueError("暂存证据不得写入重定向目录。")
    if args.action == "fetch":
        fetch(stage, ARCHIVE, status_only=args.status_only)
    else:
        publish(stage, ARCHIVE)


if __name__ == "__main__":
    main()
