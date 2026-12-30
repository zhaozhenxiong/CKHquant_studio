"""Verify exchange suspension notices and build non-trading evidence for unresolved keys only."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

from .v3_history_collect import KEYS, STAGING, _now, _sha, _write

SSE = "https://query.sse.com.cn/commonSoaQuery.do"
DELIST = "https://query.sse.com.cn/commonQuery.do"
EM = "https://datacenter-web.eastmoney.com/api/data/v1/get"


def _source(folder: Path, name: str, url: str, hashes: dict) -> tuple[dict, str]:
    path = folder / "raw" / f"{name}.json"
    meta = path.with_suffix(".meta.json")
    page = json.loads(meta.read_bytes())
    raw = path.read_bytes()
    if (
        page["url"].split("?")[0] != url
        or page["status"] != 200
        or hashlib.sha256(raw).hexdigest() != page["sha256"]
    ):
        raise ValueError(f"非交易证据来源或原件异常 {name}")
    hashes["raw/" + path.name] = page["sha256"]
    hashes["raw/" + meta.name] = _sha(meta)
    return json.loads(raw), page["url"]


def _events(folder: Path, hashes: dict) -> pd.DataFrame:
    rows = []
    for name, url in [("sse", SSE), ("events", EM), ("sse-delisted", DELIST)]:
        page = total = 1
        seen = 0
        while page <= total:
            raw, source_url = _source(folder, f"{name}-{page}" if url != DELIST else name, url, hashes)
            if url == EM:
                records = raw["result"]["data"]
                total = raw["result"]["pages"]
                count = raw["result"]["count"]
            else:
                records = raw["result"]
                total = raw["pageHelp"]["pageCount"]
                count = raw["pageHelp"]["total"]
                if raw["pageHelp"]["pageNo"] != page:
                    raise ValueError("上交所公告分页不一致。")
            for r in records:
                item = _parse(url, r)
                if item:
                    rows.append((*item, source_url))
            seen += len(records)
            page += 1
        if seen != count:
            raise ValueError(f"公告总数不符 {name}")
    for index in ("reviewed.json", "sz-reviewed.json", "continuing.json"):
        rows.extend(_reviewed(folder, hashes, index))
    return pd.DataFrame(rows, columns=["stock", "start", "end", "market_status", "source", "source_url"])


def _reviewed(folder: Path, hashes: dict, index: str) -> list[tuple]:
    """Bind individually read issuer notices to a specific source document, code and date range."""
    path = folder / "raw" / index
    if not path.is_file():
        return []
    hashes["raw/" + index] = _sha(path)
    rows = []
    hosts = {"disc.static.szse.cn", "epaper.cs.com.cn", "paper.cnstock.com"}
    for review in json.loads(path.read_bytes()):
        stock, start, end = (review[k] for k in ("stock", "start", "end"))
        if not re.fullmatch(r"[0-9]{6}\.SZ", stock) or not re.fullmatch(r"\d{8}", start):
            raise ValueError("公告股票与日期不符。")
        sz = re.fullmatch(r"sz-announcements/(\d{6})_\d{8}_[0-9a-f]{8}\.pdf", review["file"])
        if not sz and review["file"] not in {f"{stock[:6]}_{start}.pdf", f"{stock[:6]}_{start}.htm"}:
            raise ValueError("公告原件标识不符。")
        file = path.parent / review["file"]
        meta = file.with_suffix(".meta.json")
        info = json.loads(meta.read_bytes())
        url = urlsplit(info["url"])
        if sz and (
            sz[1] != stock[:6]
            or info["stock"] != stock
            or url.netloc != "disc.static.szse.cn"
            or not Path(url.path).name.startswith(file.stem.split("_")[-1])
        ):
            raise ValueError("交易所公告股票或原件不符。")
        if (
            url.scheme != "https"
            or url.netloc not in hosts
            or info["status"] != 200
            or info["sha256"] != review["sha256"]
            or _sha(file) != info["sha256"]
        ):
            raise ValueError("公告来源或原件不符。")
        if (
            not re.fullmatch(r"\d{8}", end)
            or end < start
            or (end == start and review["basis"] not in {"full_day_announcement", "stated_opening_session"})
            or (end != start and review["basis"] != "suspension_start_and_confirmed_resumption")
        ):
            raise ValueError("公告停牌日期与核验类型不符。")
        hashes[file.relative_to(folder).as_posix()] = info["sha256"]
        hashes[meta.relative_to(folder).as_posix()] = _sha(meta)
        rows.append(
            (
                stock,
                pd.Timestamp(start),
                pd.Timestamp(end),
                "suspended",
                "issuer_notice." + url.netloc,
                info["url"],
            )
        )
    return rows


def _parse(url: str, r: dict) -> tuple | None:
    if url == SSE:
        if r["controlType"] != "TR" or not re.fullmatch("6[0-9]{5}", r["productCode"]):
            return None
        if not (r["type"] == "LXTP" or (r["type"] == "LSTP" and r["stopTime"] == "WH")):
            return None
        if not r["endStopDate"]:
            return None
        return (
            r["productCode"] + ".SH",
            pd.Timestamp(r["startStopDate"]),
            pd.Timestamp(r["endStopDate"]),
            "suspended",
            "SSE.GW_PL_JYTS_TFPXX",
        )
    if url == DELIST:
        if not re.fullmatch("6[0-9]{5}", r["COMPANY_CODE"]) or not r["DELIST_DATE"]:
            return None
        return (
            r["COMPANY_CODE"] + ".SH",
            pd.Timestamp(r["DELIST_DATE"]),
            pd.NaT,
            "delisted",
            "SSE.COMMON_SSE_CP_GPJCTPZ_GPLB_GP_L",
        )
    if url != EM or not r.get("SUSPEND_START_TIME") or not r.get("SUSPEND_END_TIME"):
        return None
    start, end = pd.Timestamp(r["SUSPEND_START_TIME"]), pd.Timestamp(r["SUSPEND_END_TIME"])
    if start.time() > pd.Timestamp("09:30").time() or end.time() < pd.Timestamp("15:00").time():
        return None
    return (
        r["SECUCODE"],
        start.normalize(),
        end.normalize(),
        "suspended",
        "Eastmoney.RPT_CUSTOM_SUSPEND_DATA_INTERFACE",
    )


def _unresolved(stage: Path) -> pd.DataFrame:
    gaps = pd.read_parquet(stage / "quotes/missing.parquet")
    gaps = gaps[gaps.reason.isin(["invalid", "no_raw"])][KEYS]
    fields = ["trade_open", "trade_high", "trade_low", "volume", "amount"]
    capture = pd.read_parquet(
        stage / "capture/disputes.parquet",
        columns=KEYS + ["ref_close", "has_trade_price", "market_status", *fields],
    )
    # Some Tencent placeholders carry a positive stale close and a trade flag, with zero O/H/L and volume.
    zero_bar = capture[fields[:-1]].eq(0).all(axis=1) & capture.amount.fillna(0).eq(0)
    names = capture[
        capture.market_status.isna()
        & ~capture.ref_close.gt(0)
        & (~capture.has_trade_price.eq(True).fillna(False) | zero_bar)
    ]
    targets = gaps.merge(names[KEYS], on=KEYS, validate="one_to_one")
    prices = pd.read_parquet(stage / "prices/quotes.parquet", columns=KEYS)
    check = targets.merge(prices, on=KEYS, how="left", indicator=True, validate="one_to_one")
    return check.loc[check._merge.eq("left_only"), KEYS]


def resolve(targets: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Only explicit full-day halts and confirmed delisting dates qualify."""
    x = targets.merge(events, on="stock", how="inner")
    ok = x.date.ge(x.start) & (x.date.le(x.end) | x.market_status.eq("delisted"))
    accepted = x[ok]
    if accepted.groupby(KEYS).market_status.nunique().gt(1).any():
        raise ValueError("退市与停牌记录相互冲突。")
    return accepted.drop_duplicates(KEYS).sort_values(KEYS, ignore_index=True)


def publish(stage: Path) -> dict:
    """Publish independent source evidence in the staged nontrading directory."""
    folder = stage / "nontrading"
    inputs = ["quotes/missing.parquet", "prices/quotes.parquet", "capture/disputes.parquet"]
    sources = {s: _sha(stage / s) for s in inputs}
    hashes = {}
    events = _events(folder, hashes)
    targets = _unresolved(stage)
    accepted = resolve(targets, events)
    result = accepted[[*KEYS, "market_status", "source", "source_url"]]
    missing = targets.merge(result[KEYS], on=KEYS, how="left", indicator=True)
    missing = missing.loc[missing._merge.eq("left_only"), KEYS]
    if any(_sha(stage / s) != digest for s, digest in sources.items()):
        raise ValueError("非交易证据核对期间行情输入发生变化。")
    files = {}
    for name, df in [("status", result), ("missing", missing), ("evidence", accepted)]:
        path = folder / f"{name}.parquet"
        _write(path, df)
        files[path.name] = _sha(path)
    receipt = {
        "time": _now(),
        "files": files,
        "inputs": sources,
        "raw": hashes,
        "counts": result.source.value_counts().to_dict(),
        "research_only": True,
        "point_in_time": False,
        "execution_allowed": False,
        "scope": "事后核验历史非交易日。允许用复牌及退市公告确认历史区间，不得在公告日前作为可交易输入，不进入训练、前向验证或生产。",
        "targets": len(targets),
        "confirmed": len(result),
        "missing": len(missing),
    }
    _write(folder / "receipt.json", receipt)
    print({k: v for k, v in receipt.items() if k not in {"files", "inputs", "raw"}})
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}", args.session):
        parser.error("invalid session")
    stage = STAGING / args.session
    if (stage / "nontrading").resolve() != stage / "nontrading":
        raise ValueError("证据暂存目录不符。")
    publish(stage)
