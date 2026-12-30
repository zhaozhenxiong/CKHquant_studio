"""Receipt-bound Tencent unadjusted price checks, restricted to open KLC price disputes."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .v3_history_collect import KEYS, VALUES, _now, _read, _sha, _write

URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
SOURCE = "Tencent.newfqkline.day"
INTERVAL = 0.45


def _queue(rows: pd.DataFrame, received: set[str]) -> pd.DataFrame:
    if (
        rows.duplicated(KEYS).any()
        or rows[KEYS].isna().any(axis=None)
        or not rows.stock.str.fullmatch(r"[0-9]{6}\.(SH|SZ)").all()
        or not rows.date.dt.normalize().eq(rows.date).all()
        or not rows.reason.isin(["price", "invalid", "no_raw"]).all()
    ):
        raise ValueError("价格争议清单无效")
    pure = ~rows.stock.isin(rows.loc[rows.reason.ne("price"), "stock"])
    mask = rows.reason.eq("price") & ~rows.stock.isin(received)
    todo = rows.loc[mask, KEYS].copy()
    todo["pure"] = pure[mask]
    todo["recent"] = todo.date.ge("2026-05-25")
    todo["prior"] = todo.date.ge("2025-10-30")
    order = todo.groupby("stock").agg(
        start=("date", "min"),
        end=("date", "max"),
        pure=("pure", "all"),
        recent=("recent", "sum"),
        prior=("prior", "sum"),
        rows=("date", "size"),
    )
    if order.rows.gt(640).any() or (order.end - order.start).dt.days.gt(890).any():
        raise ValueError("超出腾讯单窗口最大范围，请分段核验")
    return order.sort_values(["pure", "recent", "prior", "rows"], ascending=False, kind="stable")


def _symbol(stock: str) -> str:
    return stock[7:].lower() + stock[:6]


def _params(stock: str, start: str, end: str) -> dict:
    return {"param": f"{_symbol(stock)},day,{start},{end},640,"}


def _bars(doc: dict, stock: str, start: str, end: str) -> list:
    if (
        doc["stock"] != stock
        or doc["url"] != URL
        or doc["params"] != _params(stock, start, end)
        or doc["sha256"] != hashlib.sha256(doc["text"].encode("utf8")).hexdigest()
    ):
        raise ValueError(f"{stock} 腾讯来源摘要、参数或代码不一致")
    if doc["status"] != 200:
        raise RuntimeError(f"{stock} 腾讯行情 HTTP {doc['status']}")
    payload = json.loads(doc["text"])
    if payload.get("code") != 0:
        raise RuntimeError(f"{stock} 腾讯供应商未批准请求")
    data = payload.get("data")
    if data == []:
        return []
    if not isinstance(data, dict) or set(data) != {_symbol(stock)}:
        raise ValueError(f"{stock} 缺少指定股票")
    bars = data[_symbol(stock)].get("day")
    if not isinstance(bars, list):
        raise ValueError(f"{stock} 缺少原价 day 字段")  # noqa: TRY004 - malformed upstream payload
    return bars


def _file(dest: Path, stock: str, start: str, end: str) -> Path:
    return dest / "raw" / f"{stock}_{start}_{end}.json.gz"


def fetch(root: Path, *, invalid: bool = False) -> None:
    """Download unadjusted day bars one ticker at a time. Stop on provider refusal or transport failure."""
    quotes, dest = root / "quotes", root / "prices"
    if (dest / "receipt.json").exists():
        assemble(root)
        return
    prefix = "invalid_" if invalid else ""
    snapshot = dest / (prefix + "requested.parquet")
    ticket = dest / (prefix + "queue.json")
    if not snapshot.exists():
        pending = quotes / "missing.parquet"
        digest = _sha(pending)
        rows = pd.read_parquet(pending)
        if digest != _read(quotes / "manifest.json")["sha256"][pending.name] or digest != _sha(pending):
            raise ValueError("待核对清单摘要变化")
        received = {p.name.split("_")[0] for p in (quotes / "raw").glob("*.json.gz")}
        if invalid:
            ref = root / "capture/disputes.parquet"
            if _sha(ref) != _read(root / "capture/capture.json")["files"][ref.name]:
                raise ValueError("报价参考来源摘要错误")
            bars = pd.read_parquet(ref, columns=[*KEYS, "reason", "ref_close"])
            rows = rows.merge(
                bars.loc[bars.reason.eq("invalid") & bars.ref_close.gt(0)],
                on=[*KEYS, "reason"],
                validate="one_to_one",
            ).assign(reason="price")
        queue = _queue(rows, received)
        eligible = rows[rows.reason.eq("price") & rows.stock.isin(queue.index)][KEYS]
        _write(snapshot, eligible)
        _write(
            ticket,
            {
                "missing_sha256": digest,
                "requested_sha256": _sha(snapshot),
                "order": list(queue.index),
                "time": _now(),
            },
        )
    info = _read(ticket)
    if info["requested_sha256"] != _sha(snapshot):
        raise ValueError("价格请求冻结摘要错误")
    rows = pd.read_parquet(snapshot)
    queue = _queue(rows.assign(reason="price"), set()).loc[info["order"]]
    print(_now(), "queue", len(queue), len(rows), flush=True)
    with requests.Session() as session:
        session.trust_env = False
        for i, (stock, row) in enumerate(queue.iterrows(), 1):
            start, end = str(row.start.date()), str(row.end.date())
            path = _file(dest, stock, start, end)
            if invalid and any((dest / "raw").glob(f"{stock}_*.json.gz")):
                continue
            if path.exists():
                _bars(_read(path), stock, start, end)
                continue
            if any((quotes / "raw").glob(f"{stock}_*.json.gz")):
                continue
            time.sleep(INTERVAL)
            params = _params(stock, start, end)
            r = session.get(URL, params=params, timeout=(5, 15), allow_redirects=False)
            doc = {
                "stock": stock,
                "url": URL,
                "params": params,
                "status": r.status_code,
                "received_utc": _now(),
                "sha256": hashlib.sha256(r.content).hexdigest(),
                "text": r.content.decode("utf8"),
            }
            _write(path, doc)
            _bars(doc, stock, start, end)
            if i % 25 == 0:
                print(_now(), "received", i, len(queue), flush=True)


def _extract(stock: str, bars: list, requested: set[str], source_hash: str) -> list[dict]:
    """Return original observations only for requested dates. Preserve the provider's rounding units."""
    from decimal import Decimal

    # STAR-board shares and CDRs are reported as individual units, including 689009.SH.
    volume_step = 1 if stock.endswith(".SH") and stock.startswith(("688", "689")) else 100
    seen = set()
    found = []
    for bar in bars:
        if not isinstance(bar, list) or not bar or not isinstance(bar[0], str):
            raise ValueError(f"{stock} 腾讯日线格式错误")
        day = bar[0]
        if day not in requested:
            continue
        if day in seen or len(bar) < 6:
            raise ValueError(f"{stock} {day} 日线重复或缺字段")
        seen.add(day)
        op, close, high, low = map(float, bar[1:5])
        volume = Decimal(str(bar[5])) * volume_step
        amount = Decimal(str(bar[8])) * 10000 if len(bar) >= 9 and bar[8] not in (None, "", "-") else None
        if (
            not np.isfinite([op, close, high, low]).all()
            or low <= 0
            or high < max(op, close, low)
            or low > min(op, close)
            or not volume.is_finite()
            or volume < 0
            or volume % volume_step != 0
            or amount is not None
            and (not amount.is_finite() or amount < 0 or amount % 100 != 0)
        ):
            raise ValueError(f"{stock} {day} 腾讯报价或计量精度异常")
        found.append(
            {
                "stock": stock,
                "date": day,
                "open": op,
                "high": high,
                "low": low,
                "close": close,
                "volume": int(volume),
                "amount": int(amount) if amount is not None else np.nan,
                "volume_step": volume_step,
                "amount_step": 100,
                "source": SOURCE,
                "source_sha256": source_hash,
            }
        )
    return found


def _compare(found: list[dict], disputes: pd.DataFrame) -> pd.DataFrame:
    """Compare OHLC exactly and turnover only at its disclosed precision. Never copy reference values."""
    quotes = pd.DataFrame(
        found, columns=[*KEYS, *VALUES, "volume_step", "amount_step", "source", "source_sha256"]
    )
    quotes["date"] = pd.to_datetime(quotes.date, format="%Y-%m-%d").astype("datetime64[us]")
    x = quotes.merge(disputes, on=KEYS, how="left", validate="one_to_one")
    if not (x.reason.eq("price") | (x.reason.eq("invalid") & x.ref_close.gt(0))).all():
        raise ValueError("未通过待核对成交价身份校验")
    quotes["reason"] = x.reason
    quotes["ohlc_match"] = np.logical_and.reduce([x[k].eq(x["ref_" + k]) for k in VALUES[:4]])
    for name in ("volume", "amount"):
        reference = x["ref_" + name]
        ok = x[name].gt(0) & reference.gt(0) & np.isfinite(reference)
        quotes[name + "_exact"] = ok & x[name].eq(reference)
        quotes[name + "_match"] = ok & x[name].sub(reference).abs().le(x[name + "_step"] / 2)
    quotes["precision_match"] = quotes[["ohlc_match", "volume_match", "amount_match"]].all(axis=1)
    return quotes.sort_values(KEYS, ignore_index=True)


def review(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Check frozen source documents and the KLC capture without any network operations."""
    dest = root / "prices"
    snapshot = dest / "requested.parquet"
    info = _read(dest / "queue.json")
    if _sha(snapshot) != info["requested_sha256"]:
        raise ValueError("价格请求冻结摘要错误")
    requested = pd.read_parquet(snapshot).assign(reason="price")
    windows = _queue(requested, set())
    if (dest / "invalid_queue.json").exists():
        extra = _read(dest / "invalid_queue.json")
        subset = dest / "invalid_requested.parquet"
        if extra["requested_sha256"] != _sha(subset):
            raise ValueError("无效原始价格附加请求摘要错误")
        invalid = pd.read_parquet(subset).assign(reason="invalid")
        windows = windows.combine_first(_queue(invalid.assign(reason="price"), set()))
        requested = pd.concat([requested, invalid], ignore_index=True)
    ref = root / "capture/disputes.parquet"
    cap = _read(root / "capture/capture.json")
    if _sha(ref) != cap["files"][ref.name]:
        raise ValueError("行情参考明细摘要错误")
    disputes = pd.read_parquet(ref, columns=[*KEYS, "reason", *["ref_" + k for k in VALUES]])
    raw = {}
    found = []
    for stock, group in requested.groupby("stock"):
        days = set(group.date.dt.strftime("%Y-%m-%d"))
        start, end = [str(windows.at[stock, col].date()) for col in ("start", "end")]
        path = _file(dest, stock, start, end)
        if not path.exists():
            continue
        digest = _sha(path)
        doc = _read(path)
        bars = _bars(doc, stock, start, end)
        selected = _extract(stock, bars, days, doc["sha256"])
        found.extend(selected)
        if _sha(path) != digest:
            raise ValueError("采集中原始文档发生变化")
        raw["raw/" + path.name] = {
            "sha256": digest,
            "content_sha256": doc["sha256"],
            "rows": len(selected),
            "received_utc": doc["received_utc"],
        }
    quotes = _compare(found, disputes)
    left = requested.merge(
        quotes[[*KEYS, "reason"]], how="outer", on=[*KEYS, "reason"], indicator=True, validate="one_to_one"
    )
    if left._merge.eq("right_only").any():
        raise ValueError("腾讯复核任务类型与来源不一致")
    return quotes, left.loc[left._merge.eq("left_only"), [*KEYS, "reason"]], raw


def assemble(root: Path) -> dict:
    """Seal the research receipt once. Missing or rounded values never imply exact confirmation."""
    dest = root / "prices"
    target = dest / "receipt.json"
    if target.exists():
        previous = _read(target)
        if any(_sha(dest / p) != v for p, v in previous["files"].items()) or any(
            _sha(dest / p) != v["sha256"] for p, v in _read(dest / "receipts.json").items()
        ):
            raise ValueError("价格补充回执与文件摘要不符")
        return previous
    quotes, missing, raw = review(root)
    # The other provider can finish a request between the two queues. Check the final key set again.
    pending = root / "quotes/missing.parquet"
    digest = _sha(pending)
    remaining = pd.read_parquet(pending, columns=[*KEYS, "reason"])
    all_keys = pd.concat([quotes[[*KEYS, "reason"]], missing], ignore_index=True)
    if (
        digest != _read(root / "quotes/manifest.json")["sha256"][pending.name]
        or digest != _sha(pending)
        or len(all_keys.merge(remaining, on=[*KEYS, "reason"], validate="one_to_one")) != len(all_keys)
    ):
        raise ValueError("部分原始争议已解决或来源摘要已发生变化")
    _write(dest / "quotes.parquet", quotes)
    _write(dest / "missing.parquet", missing.reset_index(drop=True))
    _write(dest / "receipts.json", raw)
    files = {
        key: _sha(dest / key)
        for key in ("quotes.parquet", "missing.parquet", "requested.parquet", "queue.json", "receipts.json")
    }
    if (dest / "invalid_queue.json").exists():
        files.update({key: _sha(dest / key) for key in ("invalid_queue.json", "invalid_requested.parquet")})
    after = quotes.date.ge("2026-05-25")
    result = {
        "source": SOURCE,
        "url": URL,
        "adjust": "",
        "response_key": "day",
        "time": _now(),
        "units": {"volume": "shares", "amount": "CNY"},
        "research_only": True,
        "precision": "OHLC exact. Volume in 100 shares (688 and 689 in single units), turnover in 100 CNY. "
        "Match allows half a reporting unit. Equal rounded numbers do not prove precise turnover.",
        "disputes_sha256": _sha(root / "capture/disputes.parquet"),
        "missing_sha256": digest,
        "requested_stocks": len(set(quotes.stock) | set(missing.stock)),
        "received_stocks": len(raw),
        "quotes": len(quotes),
        "by_reason": {k: int(v) for k, v in quotes.reason.value_counts().items()},
        "unavailable": len(missing),
        "complete": missing.empty,
        "files": files,
        "counts": {
            k: int(quotes[k].sum())
            for k in (
                "ohlc_match",
                "volume_match",
                "amount_match",
                "volume_exact",
                "amount_exact",
                "precision_match",
            )
        },
        "after_validation": {
            "quotes": int(after.sum()),
            "precision_match": int(quotes.loc[after, "precision_match"].sum()),
            "unavailable": int(missing.date.ge("2026-05-25").sum()),
        },
    }
    _write(target, result)
    return result
