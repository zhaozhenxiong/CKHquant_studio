"""Dated, local risk-warning evidence. No network calls or changes to the trading catalog."""
from __future__ import annotations

import csv
from datetime import date, datetime, time
from hashlib import file_digest, sha256
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from my_strategy.latent_quant.market_evidence import Evidence, MarketEvidence, SHANGHAI

REQUIRED = {"date", "stock", "risk_warning", "available_at", "source_url"}
PROOF = {"source_sha256", "effective_from", "effective_through"}
STATES = {"0": "normal", "normal": "normal", "1": "warning", "ST": "ST", "2": "*ST",
          "*ST": "*ST", "unknown": "unknown"}
OFFICIAL = ("sse.com.cn", "szse.cn", "bse.cn", "cninfo.com.cn")
# Vendors require a separate verifiable publication time for the original source.
VENDORS = ("wind.com.cn", "tushare.pro")


def _url(value: str) -> str:
    url = urlsplit(value)
    if (url.scheme != "https" or not url.hostname or url.netloc.lower() != url.hostname
            or any(c.isspace() for c in value) or not url.path.strip("/") or "\\" in value):
        raise ValueError("风险警示来源网址无效。")
    return url.hostname


def _time(value: str) -> datetime:
    if not re.fullmatch(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|[+-]\d\d:\d\d)", value):
        raise ValueError("风险警示发布时间须带时区。")
    return datetime.fromisoformat(value).astimezone(SHANGHAI)


def _sources(path: Path, raw: bytes) -> dict:
    root = path.resolve().parent
    sources = {}
    for item in json.loads(raw)["sources"]:
        host = _url(item["url"])
        trusted = next((x for x in OFFICIAL + VENDORS if host == x or host.endswith("." + x)), None)
        if not trusted:
            raise ValueError("未核验的警示来源，不能用作历史证明。")
        file = Path(item["file"])
        origin = (root / file).resolve(strict=True)
        if file.is_absolute() or not origin.is_relative_to(root) or not origin.is_file() or not origin.stat().st_size:
            raise ValueError("原件必须位于清单目录内且非空。")
        with origin.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if digest != item["sha256"]:
            raise ValueError("风险警示原件摘要不符。")
        publication = _time(item["published_at"]) if item.get("published_at") else None
        if trusted in VENDORS and publication is None:
            raise ValueError("数据供应商原件缺少可核验的发布时间。")
        key = (item["url"], digest)
        if key in sources:
            raise ValueError("原件清单重复。")
        sources[key] = (trusted, publication)
    return sources


class Book:
    """Resolve daily entries only on their stated date and at the requested point in time."""

    def __init__(self):
        self.rows = {}
        self.digests = {}
        self.hints = 0
        self.manifest_sha256 = None
        self.catalog = MarketEvidence({}, {})

    def _resolve(self, day: date, stock: str, opening: bool):
        entry = self.rows.get((day, stock))
        events = self.catalog.events.get((stock, "risk_warning"), ())
        if not entry and not events:
            return "unknown", None
        cutoff = datetime.combine(day, time(9, 30) if opening else time(15), SHANGHAI)
        local = next((e for e in events
                      if e.first_day <= day and (e.last_day is None or day <= e.last_day)
                      and e.available_at <= cutoff), None)
        if entry and entry[1].available_at <= cutoff:
            if local and entry[0] == "normal":
                raise ValueError(f"{day} {stock} 风险警示证据冲突。")
            return entry
        return ("warning", local) if local else ("unknown", None)

    def status(self, day: str, stock: str, *, opening: bool = False) -> str:
        return self._resolve(date.fromisoformat(day), stock, opening)[0]

    def proof(self, day: str, stock: str, *, opening: bool = False) -> dict:
        """Keep original timestamps/URLs and distinguish catalog evidence from imported proof."""
        stamp = date.fromisoformat(day)
        state, record = self._resolve(stamp, stock, opening)
        return dict(date=day, stock=stock, status=state,
                    source_url=record.source_url if record else None,
                    source_sha256=self.digests.get((stamp, stock)) if record and
                    record.availability_basis == "reviewed_daily_statement" else None,
                    availability_basis=record.availability_basis if record else None,
                    available_at=record.available_at.isoformat() if record else None,
                    effective_from=record.first_day if record else None,
                    effective_through=record.last_day if record else None)

    def event(self, stock: str, kind: str, day: date) -> Evidence | None:
        """Broker adapter. Only positive evidence known at the open can change the price band."""
        if kind != "risk_warning":
            return self.catalog.event(stock, kind, day)
        state, event = self._resolve(day, stock, True)
        return None if state == "normal" else event

    def rule(self, board: str, day: date):
        return self.catalog.rule(board, day)


def lookup(raw: bytes | None, manifest: Path | None = None) -> Book:
    """Load reviewed daily statements. Legacy rows lacking linked original files are hints only."""
    book = Book()
    if raw is None:
        if manifest is not None:
            raise ValueError("提供原件清单时必须一并提供逐日状态。")
        return book
    reader = csv.DictReader(TextIOWrapper(BytesIO(raw), encoding="utf-8-sig", newline=""), strict=True)
    fields = set(reader.fieldnames or ())
    if not REQUIRED <= fields or len(fields) != len(reader.fieldnames):
        raise ValueError("风险警示表缺少必需列或列名重复。")
    sources = {}
    if manifest is not None:
        if not PROOF <= fields:
            raise ValueError("缺少原件摘要或生效区间。")
        index = manifest.read_bytes()
        sources = _sources(manifest, index)
        book.manifest_sha256 = sha256(index).hexdigest()
    seen = set()
    for row in reader:
        if None in row or None in row.values():
            raise ValueError("风险警示表列数不符。")
        day, stock = date.fromisoformat(row["date"]), row["stock"]
        key = (day, stock)
        state = STATES.get(row["risk_warning"])
        if (day.isoformat() != row["date"] or not re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", stock)
                or not state or key in seen):
            raise ValueError("风险警示表含重复、冲突或无效记录。")
        seen.add(key)
        if state == "unknown" and manifest and not row["source_sha256"]:
            continue
        stamp = _time(row["available_at"])
        if stamp > datetime.combine(day, time(15), SHANGHAI):
            raise ValueError("风险警示资料晚于信号日收盘，禁止回填。")
        url = row["source_url"]
        _url(url)
        if manifest is None:
            if state == "unknown" and not PROOF <= fields:
                raise ValueError("旧版风险警示表只接受明确状态。")
            book.hints += 1
            continue
        source = sources.get((url, row["source_sha256"]))
        if source is None:
            raise ValueError("风险警示来源与原件清单不匹配。")
        domain, published = source
        if published and published > stamp:
            raise ValueError("逐日状态的可用时间早于原文发布。")
        if domain in OFFICIAL[:3] and domain != dict(SH="sse.com.cn", SZ="szse.cn", BJ="bse.cn")[stock[-2:]]:
            raise ValueError("风险警示原件与交易所不匹配。")
        first = date.fromisoformat(row["effective_from"])
        last = date.fromisoformat(row["effective_through"]) if row["effective_through"] else None
        if first > day or last is not None and day > last:
            raise ValueError("警示状态超出生效区间。")
        if state != "unknown":
            book.rows[key] = (state, Evidence(first, last, stamp, url, "reviewed_daily_statement"))
            book.digests[key] = row["source_sha256"]
    if not seen:
        raise ValueError("风险警示表不能为空。")
    return book
