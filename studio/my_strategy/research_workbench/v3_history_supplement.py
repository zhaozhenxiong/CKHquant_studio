"""Audit missing historical HFQ and CAPCO data, without changing any market or score panel."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from time import sleep

import numpy as np
import pandas as pd
import requests

from . import price_repair_inputs as ev
from . import v3_native_data as dd
from .runner import _write_table, write_json

START, END = "2026-05-25", "2026-12-28"
SPLIT = pd.Timestamp("2026-11-20")
RAW = ["trade_" + k for k in ev.OHLC]
FIELDS = [*RAW, "volume", "amount"]
URL = "https://finance.sina.com.cn/realstock/company/{}/hfq.js"


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _symbol(stock: str) -> str:
    if not re.fullmatch(r"[0-9]{6}\.(SZ|SH)", stock):
        raise ValueError("无效证券代码")
    return stock[-2:].lower() + stock[:6]


def _events(stock: str, payload: str) -> dict[pd.Timestamp, float]:
    """Strictly parse the selected company's data without executing vendor JavaScript."""
    prefix = re.match(r"\s*var\s+" + _symbol(stock) + r"hfq\s*=\s*", payload)
    if not prefix:
        raise ValueError(f"{stock} 因子文档标识错误")
    obj, _ = json.JSONDecoder().raw_decode(payload[prefix.end() :])
    if not isinstance(obj["data"], list) or obj["total"] != len(obj["data"]):
        raise ValueError(f"{stock} 因子文档不完整")
    events = {}
    for row in obj["data"]:
        day, value = pd.Timestamp(row["d"]), float(row["f"])
        if str(day.date()) != row["d"] or day in events or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{stock} 因子值或日期错误")
        events[day] = value
    return events


def _source(stock: str, session: requests.Session) -> dict:
    url = URL.format(_symbol(stock))
    response = session.get(url, timeout=(4, 12), allow_redirects=False)
    response.raise_for_status()
    raw = response.content
    text = raw.decode("utf-8")
    return {
        "url": url,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "events": len(_events(stock, text)),
        "text": text,
    }


def collect(root: Path) -> dict:
    """Freeze public vendor documents for missing symbols only, under the independent staging directory."""
    trial = root / "trial"
    unresolved = trial / "unresolved.parquet"
    if ev.digest(unresolved) != _read(trial / "market.json")["files"][unresolved.name]:
        raise ValueError("缺口证据摘要错误")
    rows = pd.read_parquet(unresolved)
    stocks = sorted(rows.loc[rows.date.between(START, END) & rows.no_factor, "stock"].unique())
    target = root / "supplemental/sources.json"
    if target.exists():
        docs = _read(target)
    else:
        docs = {}
        with requests.Session() as session:
            session.trust_env = False
            for stock in stocks:
                docs[stock] = _source(stock, session)
                sleep(0.15)
        write_json(target, docs)
    if sorted(docs) != stocks:
        raise ValueError("复权证据股票集不一致")
    for stock, doc in docs.items():
        if (
            doc["url"] != URL.format(_symbol(stock))
            or doc["sha256"] != hashlib.sha256(doc["text"].encode("utf-8")).hexdigest()
            or doc["events"] != len(_events(stock, doc["text"]))
        ):
            raise ValueError(f"{stock} 因子文档摘要或身份错误")
    return docs


def _decide(day: pd.Timestamp, listed: pd.Timestamp, archive: dict, current: dict, bars: pd.DataFrame):
    """Certify the archive overlap as of T, then check any later changes against ex-date reference prices."""
    boundary = min(day, SPLIT)
    anchor = {k: v for k, v in archive.items() if listed <= k <= boundary}
    overlap = {k: v for k, v in current.items() if listed <= k <= boundary}
    if not anchor:
        return "no_explicit_anchor", None, None
    if anchor.keys() != overlap.keys() or any(
        not np.isclose(anchor[k], overlap[k], rtol=1e-12, atol=0) for k in anchor
    ):
        return "archive_conflict", None, None
    effective = max(anchor)
    factor = anchor[effective]
    changes = sorted(k for k in current if SPLIT < k <= day)
    # A preclose override also needs a dated event. Never infer an event or a factor from quotes.
    segment = bars.loc[(bars.index > SPLIT) & (bars.index <= day)]
    overrides = segment[
        segment.provider_preclose.notna() & segment.provider_preclose.ne(segment.prev_trade_close)
    ]
    if set(overrides.index) != set(changes):
        return "action_mismatch", None, None
    for event in changes:
        row = overrides.loc[event]
        if (
            not row.reference_verified
            or not row.has_trade_price
            or pd.notna(row.market_status)
            or not row.provider_preclose > 0
            or not row.prev_trade_close > 0
            or not np.isclose(
                current[event] / factor, row.prev_trade_close / row.provider_preclose, rtol=1e-10, atol=0
            )
        ):
            return "action_mismatch", None, None
        effective, factor = event, current[event]
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("无效复权因子")
    return ("confirmed_action" if changes else "confirmed_anchor"), effective, factor


def _industry(rows: pd.DataFrame, codes: pd.DataFrame) -> pd.Series:
    """Explain exclusions. Never copy a later CAPCO release's sector into an earlier session."""
    dates = codes[["stock", "published_on", "available_at", "effective_from", "effective_to"]].copy()
    for col in dates.columns[1:]:
        dates[col] = pd.to_datetime(dates[col])
    if dates[["published_on", "available_at", "effective_from"]].isna().any(axis=None):
        raise ValueError("缺失行业生效时间")
    dates["first_allowed"] = dates[["published_on", "available_at", "effective_from"]].max(axis=1)
    missing = rows.loc[rows.no_industry, ev.KEY].merge(dates, on="stock", how="left")
    if (
        missing.date.ge(missing.first_allowed)
        & (missing.effective_to.isna() | missing.date.le(missing.effective_to))
    ).any():
        raise ValueError("未分类的日期已有可用行业记录，需单独核实")
    first = dates.groupby("stock").first_allowed.min()
    reason = pd.Series("", index=rows.index)
    reason.loc[rows.no_industry] = "no_verified_classification"
    if not first.empty:
        reason.loc[rows.no_industry & rows.date.lt(rows.stock.map(first))] = "not_yet_effective"
    return reason


def _audit(rows, bars, archive, status, docs, codes):
    out = rows[[*ev.KEY, "no_factor", "no_industry"]].copy()
    out["industry_status"] = _industry(out, codes)
    out["factor_status"] = ""
    out["dispute"] = out.stock.map(status.independent_vendor_dispute).fillna("")
    evidence = []
    for stock, group in out[out.no_factor].groupby("stock"):
        x = bars[bars.stock.eq(stock)].set_index("date")
        if not x.index.is_unique:
            raise ValueError(f"{stock} 原始价格日期重复")
        if group.dispute.ne("").any():
            out.loc[group.index, "factor_status"] = "vendor_dispute"
            continue
        events = _events(stock, docs[stock]["text"])
        if not events or status.at[stock, "factor_status"] != "ready":
            out.loc[group.index, "factor_status"] = "no_factor_records"
            continue
        past = archive[archive.stock.eq(stock)].set_index("effective_date").hfq_factor.to_dict()
        for idx, day in group.date.items():
            row = x.loc[day]
            prices = row[FIELDS].to_numpy(dtype=float)
            if (
                not row.has_trade_price
                or not row.reference_verified
                or row.adjusted_verified
                or pd.notna(row.market_status)
                or row.suspended
                or pd.isna(row.list_date)
                or not np.isfinite(prices).all()
                or prices.min() <= 0
                or row.trade_high < max(row.trade_open, row.trade_close, row.trade_low)
                or row.trade_low > min(row.trade_open, row.trade_close)
            ):
                out.at[idx, "factor_status"] = "not_verified"
                continue
            reason, effective, factor = _decide(day, row.list_date, past, events, x)
            out.at[idx, "factor_status"] = reason
            if factor is not None:
                evidence.append(
                    {
                        "stock": stock,
                        "date": day,
                        "hfq_factor": factor,
                        "factor_effective_date": effective,
                        "source_sha256": docs[stock]["sha256"],
                        **row[FIELDS].to_dict(),
                        **{p: row["trade_" + p] * factor for p in ev.OHLC},
                    }
                )
    factors = pd.DataFrame(
        evidence, columns=[*ev.KEY, "hfq_factor", "factor_effective_date", "source_sha256", *FIELDS, *ev.OHLC]
    )
    return out, factors


def build(root: Path, archive: Path = dd.ARCHIVE) -> dict:
    """Create a research-only, source-bound supplement from a verified trial and market capture."""
    folder, trial, dest = root / "capture", root / "trial", root / "supplemental"
    cap, audit = _read(folder / "capture.json"), _read(trial / "market.json")
    source, gaps = folder / "market.parquet", trial / "unresolved.parquet"
    original, unresolved = ev.digest(source), ev.digest(gaps)
    if (
        cap != audit["capture"]
        or original != cap["files"][source.name]
        or unresolved != audit["files"][gaps.name]
        or cap["last"] != END
    ):
        raise ValueError("原始快照与缺口回执不一致")
    path = dest / "receipt.json"
    if path.exists():
        previous = _read(path)
        if (
            previous["capture"] != original
            or previous["trial"] != unresolved
            or any(ev.digest(dest / k) != v for k, v in previous["files"].items())
        ):
            raise ValueError("历史补充材料摘要不一致")
        return previous
    h, industries = archive / "hfq-market", archive / "industries"
    past, hashes = ev.factors(h)
    manifest = _read(industries / "manifest.json")
    classification = industries / "capco-industries.csv"
    if (
        hashes != audit["factor_hashes"]
        or ev.digest(classification) != cap["identity"]["files"]["classification"]
        or ev.digest(classification) != manifest["csv"]["sha256"]
    ):
        raise ValueError("原始因子或行业表与快照不一致")
    docs = collect(root)
    files = {"sources.json": ev.digest(dest / "sources.json")}
    latest = manifest["periods"][-1]
    if ev.digest(industries / latest["pdf_path"]) != latest["pdf_sha256"]:
        raise ValueError("行业原文摘要错误")
    if (dest / "capco.json").exists():
        catalog = _read(dest / "capco.json")
        release = max((r for r in catalog["articles"] if r["published"] <= END), key=lambda r: r["published"])
        if release != {"url": latest["source_article"], "published": latest["published"]}:
            raise ValueError("行业公告目录已更新，需重新核对")
        files["capco.json"] = ev.digest(dest / "capco.json")
    status = pd.read_csv(h / "sina_hfq_stock_status.csv").set_index("stock")
    if not status.index.is_unique:
        raise ValueError("复权归档股票重复")
    all_gaps = pd.read_parquet(gaps)
    rows = all_gaps[all_gaps.date.between(START, END) & (all_gaps.no_factor | all_gaps.no_industry)]
    if rows.duplicated(ev.KEY).any() or not rows.verified.all():
        raise ValueError("缺口标识异常或未核实成交")
    bars = pd.read_parquet(source, filters=[("stock", "in", list(docs))])
    details, factors = _audit(rows, bars, past, status, docs, pd.read_csv(classification))
    coverage = details.groupby(["stock", "factor_status", "industry_status", "dispute"], as_index=False).agg(
        first=("date", "min"), last=("date", "max"), sessions=("date", "size")
    )
    if original != ev.digest(source) or unresolved != ev.digest(gaps):
        raise ValueError("核对期间上游文件发生变化")
    for name, frame in (
        ("factors.parquet", factors),
        ("diagnostics.parquet", details),
        ("coverage.csv", coverage),
    ):
        _write_table(dest / name, frame.reset_index(drop=True))
        files[name] = ev.digest(dest / name)
    result = {
        "start": START,
        "end": END,
        "native": cap["identity"]["native"],
        "research_only": True,
        "point_in_time_verified": False,
        "method": "Explicit dated HFQ only through each session. Archive overlap required. "
        "Post-archive changes require matching observed preclose ratios. No sector backfill.",
        "limitation": "Retrospective vendor archive. Original announcement timestamps and historical vintages unavailable.",
        "capture": original,
        "trial": unresolved,
        "files": files,
        "archive": hashes,
        "classification": manifest["csv"]["sha256"],
        "latest_release": latest["published"],
        "official_pdf": latest["official_pdf"],
        "official_pdf_sha256": latest["pdf_sha256"],
        "missing_factor": int(rows.no_factor.sum()),
        "missing_industry": int(rows.no_industry.sum()),
        "factor_rows": len(factors),
        "factor_stocks": factors.stock.nunique(),
        "still_missing_industry": int(
            details.loc[details.factor_status.str.startswith("confirmed"), "no_industry"].sum()
        ),
        "factor_reasons": details.loc[details.no_factor, "factor_status"].value_counts().to_dict(),
        "industry_reasons": details.loc[details.no_industry, "industry_status"].value_counts().to_dict(),
    }
    write_json(path, result)
    return result
