"""One calendar day of public exchange warning notices. No trading or automatic approval."""

from __future__ import annotations

import json
import re
import time
from datetime import date, datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile
from zoneinfo import ZoneInfo

import openpyxl
import requests

from my_strategy.core.paths import ARTIFACT_ROOT

from .runner import write_json

HOME = ARTIFACT_ROOT / "v3_evidence" / "daily"
SSE = "https://query.sse.com.cn/security/stock/queryCompanyBulletinNew.do"
SZSE = "https://www.szse.cn/api/report/ShowReport?SHOWTYPE=xlsx&CATALOGID=SSGSGMXX&TABKEY=tab2"
TERMS = {"risk": "风险警示", "end": "退市整理"}
FLAGS = {"research_only": True, "automatic_approval": False, "production_allowed": False}
SHANGHAI = ZoneInfo("Asia/Shanghai")
PAGE_SIZE = 100


def _directory(as_of, root):
    if (
        not isinstance(as_of, str)
        or date.fromisoformat(as_of).isoformat() != as_of
        or date.fromisoformat(as_of) > datetime.now(SHANGHAI).date()
    ):
        raise ValueError("须提供不晚于上海当日的 ISO 日期。")
    parent = (Path(root) if root is not None else HOME).resolve()
    folder = parent / as_of.replace("-", "")
    if folder.resolve() != folder:
        raise ValueError("监测路径越界。")
    return folder


def _url(day, term, page):
    return (
        SSE
        + "?"
        + urlencode(
            {
                "isPagination": "true",
                "pageHelp.pageSize": PAGE_SIZE,
                "pageHelp.cacheSize": 1,
                "pageHelp.pageNo": page,
                "pageHelp.beginPage": page,
                "pageHelp.endPage": page,
                "START_DATE": day,
                "END_DATE": day,
                "SECURITY_CODE": "",
                "TITLE": term,
                "BULLETIN_TYPE": "",
                "stockType": "",
            }
        )
    )


def _sse(content, day, term, page, digest):
    result = json.loads(content)
    meta = result["pageHelp"]
    groups = result["result"]
    total = meta["total"]
    if (
        result["START_DATE"] != day
        or result["END_DATE"] != day
        or result["TITLE"] != term
        or type(total) is not int
        or not 0 <= total <= 10000
        or meta["pageCount"] != (total + PAGE_SIZE - 1) // PAGE_SIZE
        or meta["pageNo"] != page
        or meta["pageSize"] != PAGE_SIZE
        or meta["data"] != groups
        or len(groups) != min(PAGE_SIZE, total - (page - 1) * PAGE_SIZE)
    ):
        raise ValueError("上交所查询范围、页码或条数不符。")
    notices = []
    for group in groups:
        matching = [item for item in group if term in item["TITLE"]]
        if not matching:
            raise ValueError("上交所返回不匹配标题。")
        for item in matching:
            path, code, title = item["URL"], item["SECURITY_CODE"], item["TITLE"]
            if (
                not re.fullmatch(r"/disclosure/[^\\\s]+", path)
                or ".." in path
                or item["SSEDATE"] != day
                or not re.fullmatch(r"[0-9]{6}", code)
            ):
                raise ValueError("上交所公告证券、日期或地址不符。")
            kind = "申请" if "申请" in title else "进展" if "进展" in title else "待核原文"
            notices.append(
                {
                    "stock": code + ".SH",
                    "date": day,
                    "title": title,
                    "category": kind,
                    "url": "https://www.sse.com.cn" + path,
                    "source_sha256": digest,
                }
            )
    return notices, total


def _sz(content, day, digest):
    book = openpyxl.load_workbook(BytesIO(content), read_only=True, data_only=True)
    try:
        sheet = book.active
        # The official workbook's dimension metadata can say A1 even with thousands of rows.
        sheet.reset_dimensions()
        rows = iter(sheet.values)
        if next(rows, None) != ("变更日期", "证券代码", "证券简称", "变更前简称", "变更后简称"):
            raise ValueError("深交所简称变更字段不符。")
        count, notices = 0, []
        for stamp, code, _, before, after in rows:
            stamp = str(stamp)
            if date.fromisoformat(stamp).isoformat() != stamp or not re.fullmatch("[0-9]{6}", code):
                raise ValueError("深交所简称变更日期或代码异常。")
            count += 1
            if stamp != day:
                continue
            if not before or not after:
                raise ValueError("缺少当日新旧证券简称。")
            if any(re.search(r"ST|退", re.sub(r"\s+", "", name).upper()) for name in (before, after)):
                notices.append(
                    {
                        "stock": code + ".SZ",
                        "date": day,
                        "title": f"{before} → {after}",
                        "category": "简称变更",
                        "url": SZSE,
                        "source_sha256": digest,
                    }
                )
        if count == 0:
            raise ValueError("深交所简称变更原表为空。")
        return notices, count
    finally:
        book.close()


def _fetch(url):
    headers = {"Referer": "https://www.szse.cn/" if url == SZSE else "https://www.sse.com.cn/"}
    response = requests.get(url, headers=headers, timeout=(5, 25), allow_redirects=False)
    return response.status_code, response.content


def _collect(folder, day, *, check=None):
    files, sources, events, failures = {}, {}, [], {}
    last_sse = 0.0

    def request(name, url):
        nonlocal last_sse
        path = folder / name
        if check is None:
            if url != SZSE:
                time.sleep(max(0.0, last_sse + 2 - time.monotonic()))
                last_sse = time.monotonic()
            status, body, error = None, b"", ""
            try:
                status, body = _fetch(url)
            except requests.RequestException as exc:
                error = type(exc).__name__
            meta = {
                "url": url,
                "status": status,
                "error": error,
                "at": datetime.now(timezone.utc).isoformat(),
                "sha256": sha256(body).hexdigest(),
            }
            path.write_bytes(body)
        else:
            meta = check["sources"][name]
            body = path.read_bytes()
            if (
                meta["url"] != url
                or sha256(body).hexdigest() != meta["sha256"]
                or datetime.fromisoformat(meta["at"]).tzinfo is None
            ):
                raise RuntimeError("监测原件或来源摘要不匹配。")
        sources[name] = meta
        files[name] = meta["sha256"]
        if meta["status"] != 200 or meta["error"] or not body:
            raise ValueError("公开接口未取得有效回复。")
        return body, meta["sha256"]

    # On any failed page do not use a partial set, or try alternate routes to the same host.
    for key, term in TERMS.items():
        if any(k in failures for k in TERMS):
            failures[key] = "上交所前一查询失败，已停止该站请求。"
            continue
        page, total, group = 1, None, []
        try:
            while True:
                body, digest = request(f"{key}-{page}.json", _url(day, term, page))
                rows, new_total = _sse(body, day, term, page, digest)
                if total is not None and total != new_total:
                    raise ValueError("翻页期间公告总数变化。")
                total = new_total
                group.extend(rows)
                if page * PAGE_SIZE >= total:
                    break
                page += 1
            if len(group) != len({(r["stock"], r["url"]) for r in group}):
                raise ValueError("上交所翻页包含重复公告。")
            events.extend(group)
        except (ValueError, TypeError, KeyError, UnicodeError, AttributeError) as exc:
            failures[key] = type(exc).__name__
    try:
        body, digest = request("szshort.xlsx", SZSE)
        rows, _ = _sz(body, day, digest)
        events.extend(rows)
    except (ValueError, KeyError, TypeError, OSError, AttributeError, BadZipFile, ParseError) as exc:
        failures["szshort"] = type(exc).__name__
    status = "completed" if not failures else "failed" if len(failures) == len(TERMS) + 1 else "partial"
    return dict(
        as_of=day,
        status=status,
        sources=sources,
        files=files,
        failures=failures,
        events=events,
        event_count=len(events),
        review_required=bool(events or failures),
        note="上交所公告标题和深交所风险相关简称变更仅供复核。无命中不能证明正常，申请不代表生效。",
        **FLAGS,
    )


def verify(as_of: str, *, root=None) -> dict:
    """Verify a sealed calendar-day batch and rederive all alerts offline."""
    folder = _directory(as_of, root)
    receipt = json.loads((folder / "receipt.json").read_bytes())
    if receipt != _collect(folder, as_of, check=receipt):
        raise ValueError("监测回执与原始资料不符。")
    return receipt


def collect(as_of: str, *, root=None) -> dict:
    """Seal one Shanghai day. Existing batches are verified without replacing them."""
    folder = _directory(as_of, root)
    if not folder.exists():
        folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=folder.parent) as tmp:
            stage = Path(tmp) / "capture"
            stage.mkdir()
            report = _collect(stage, as_of)
            write_json(stage / "receipt.json", report)
            stage.rename(folder)
    return verify(as_of, root=root)
