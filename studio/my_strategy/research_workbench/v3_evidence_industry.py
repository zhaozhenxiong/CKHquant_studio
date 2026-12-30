"""Build gap-only, point-in-time industry evidence from pre-listing issuer disclosures.

This standalone collector never updates the CAPCO archive, histories or a trading account.
Exchange announcement indices identify the stock and publication day. Uncertain statements
must remain unresolved. A day-only release becomes usable after Shanghai end-of-day.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import unicodedata
from bisect import bisect_right
from datetime import datetime
from itertools import accumulate
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from my_strategy.core.paths import ARTIFACT_ROOT
from my_strategy.core.run_context import stable_hash

from . import v3_history, v3_native
from . import v3_runtime as rt
from .capco_industry_names import CAPCO_INDUSTRY_NAMES
from .runner import write_json

BASE = ARTIFACT_ROOT / "v3_evidence"
SSE = "https://query.sse.com.cn/security/stock/queryCompanyBulletin.do"
SZSE = "https://www.szse.cn/api/disc/announcement/annList"
EM = "https://np-anotice-stock.eastmoney.com/api/security/ann"
MIRROR = "https://pdf.dfcfw.com/pdf/"
SZPDF = "https://disc.static.szse.cn"
HEADERS = {
    SSE: {"Referer": "https://www.sse.com.cn/disclosure/listedinfo/announcement/"},
    SZSE: {"Referer": "https://www.szse.cn/disclosure/listed/notice/index.html"},
}
KINDS = {
    "risk": "投资风险特别公告",
    "issue": "发行公告",
    "listing": "上市公告书",
    "prospectus": "招股说明书",
}
KEYS = ["stock", "date"]


def _now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def _folder(session):
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}", session):
        raise ValueError("无效审计号。")
    folder = BASE / session / "industry"
    if folder.resolve() != BASE.resolve() / session / "industry":
        raise ValueError("行业证据文件夹被重定向。")
    return folder


def _inputs():
    pointer = v3_history._json(v3_history.INDEX)
    doc, paths = v3_history.load(pointer)
    daily = rt.read_report()
    native, latest = v3_native._verify(daily["native_run"])
    if native["market"]["files"]["roster"] != doc["roster"] or native["as_of"] != daily["date"]:
        raise ValueError("历史和新增行情证据不匹配。")
    columns = ["date", "stock", "has_trade_price", "industry", "list_date"]
    old = pd.read_parquet(paths["market"], columns=columns)
    new = pd.read_parquet(latest["market"], columns=columns, filters=[("date", ">", old.date.max())])
    frame = pd.concat([old, new], ignore_index=True)
    gap = frame.loc[
        frame.has_trade_price & (frame.industry.isna() | frame.industry.eq("unknown")),
        ["stock", "date", "list_date"],
    ].sort_values(KEYS, ignore_index=True)
    if (
        frame.date.max() != pd.Timestamp(native["as_of"])
        or gap.duplicated(KEYS).any()
        or gap.isna().any(axis=None)
        or (gap.date < gap.list_date).any()
        or gap.groupby("stock").list_date.nunique().gt(1).any()
        or not gap.stock.str.fullmatch(r"\d{6}\.(SH|SZ)").all()
    ):
        raise ValueError("缺行业股票日或生命周期存在异常。")
    identity = {
        "history": doc["run_id"],
        "history_sha256": pointer["sha256"],
        "native": native["run_id"],
        "market_sha256": rt.checksum(latest["market"]),
        "as_of": native["as_of"],
        "dates_sha256": stable_hash(gap.to_json(orient="split", date_format="iso")),
    }
    return gap, identity


def _save(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_bytes(body)
    tmp.replace(path)


class Capture:
    def __init__(self, root, offline=False):
        self.root = root
        self.offline = offline
        self.client = requests.Session()
        self.client.trust_env = False
        self.next = {}
        self.blocked = set()

    def fetch(self, url, payload=None):
        host = urlsplit(url).hostname
        pdf = payload is None
        if not (url in (SSE, SZSE, EM) or url.startswith((SZPDF + "/disc/", MIRROR))):
            raise ValueError("非白名单来源。")
        method = "POST" if url == SZSE else "GET"
        key = stable_hash([url, payload])
        path = self.root / "raw" / host / (key + (".pdf" if pdf else ".json"))
        meta = path.with_suffix(".receipt.json")
        if meta.exists():
            rec = v3_history._json(meta)
            if (
                rec["url"] != url
                or rec["query"] != payload
                or rec["file"] != path.relative_to(self.root).as_posix()
                or rec["method"] != method
                or rec["status"] != 200
                or rec["sha256"] != rt.checksum(path)
            ):
                raise RuntimeError(f"原件摘要不符 {key}")
        else:
            if self.offline or host in self.blocked:
                raise ValueError("未采集或来源已暂停 " + host)
            time.sleep(max(0, self.next.get(host, 0) - time.monotonic()))
            self.next[host] = time.monotonic() + 1.15
            rec = {"url": url, "query": payload, "method": method, "started": _now(), "host": host}
            try:
                query = {"json": payload} if method == "POST" else {"params": payload}
                with self.client.request(
                    method,
                    url,
                    headers=HEADERS.get(url, {}),
                    timeout=(6, 25),
                    stream=True,
                    allow_redirects=False,
                    **query,
                ) as response:
                    rec.update(status=response.status_code, request_url=response.url)
                    if response.status_code in (401, 403, 429, 555):
                        self.blocked.add(host)
                    elif response.status_code == 503:
                        self.next[host] = time.monotonic() + 5
                    if response.status_code != 200:
                        raise ValueError(f"HTTP {response.status_code} {host}")
                    body = bytearray()
                    for chunk in response.iter_content(65536):
                        body.extend(chunk)
                        if len(body) > 48_000_000:
                            raise ValueError("原件超出大小上限")
                    if not body.startswith(b"%PDF-" if pdf else b"{"):
                        if b"<script" in body[:300].lower():
                            self.blocked.add(host)
                        raise ValueError("未返回预期格式 " + host)
                    if not pdf:
                        json.loads(body)
                rec.update(
                    sha256=hashlib.sha256(body).hexdigest(),
                    bytes=len(body),
                    retrieved_at=_now(),
                    file=path.relative_to(self.root).as_posix(),
                )
                _save(path, body)
                write_json(meta, rec)
            except (requests.RequestException, ValueError) as exc:
                rec.update(error=type(exc).__name__, failed_at=_now())
                write_json(self.root / "failures" / f"{key}_{time.time_ns()}.json", rec)
                raise
        return path, rec


def _index(store, stock, listing):
    code, exchange = stock.split(".")
    start = str((listing - pd.Timedelta(days=35)).date())
    end = str((listing - pd.Timedelta(days=1)).date())
    out = []
    if exchange == "SH":
        query = {
            "isPagination": "true",
            "pageHelp.pageSize": "50",
            "pageHelp.pageNo": "1",
            "pageHelp.beginPage": "1",
            "pageHelp.cacheSize": "1",
            "pageHelp.endPage": "1",
            "productId": code,
            "beginDate": start,
            "endDate": end,
            "reportType2": "",
            "reportType": "",
            "stockType": "",
            "securityType": "0101,120100,020100,020200,120200",
            "title": "",
        }
        path, info = store.fetch(SSE, query)
        for row in v3_history._json(path)["result"] or []:
            if row["SECURITY_CODE"] == code and row["URL"].startswith("/disclosure/"):
                out.append(
                    (
                        row["TITLE"],
                        row["SSEDATE"],
                        row["SECURITY_NAME"],
                        "https://www.sse.com.cn" + row["URL"],
                    )
                )
    else:
        query = {
            "seDate": [start, end],
            "stock": [code],
            "pageSize": 50,
            "pageNum": 1,
            "channelCode": ["listedNotice_disc"],
        }
        path, info = store.fetch(SZSE, query)
        for row in v3_history._json(path)["data"] or []:
            if row["secCode"] == [code] and row["attachPath"].startswith("/disc/"):
                out.append(
                    (row["title"], row["publishTime"][:10], row["secName"][0], SZPDF + row["attachPath"])
                )
    return [
        {"title": t, "published": day, "issuer": name, "official_url": u, "stock": stock, "index": info}
        for t, day, name, u in out
        if start <= day <= end and "首次公开发行" in t and u.lower().endswith(".pdf")
    ]


def _mirror(store, record):
    code = record["stock"][:6]
    day = record["published"]
    query = {
        "sr": -1,
        "page_size": 100,
        "page_index": 1,
        "ann_type": "A",
        "client_source": "web",
        "f_node": 0,
        "s_node": 0,
        "stock_list": code,
        "begin_time": day,
        "end_time": day,
    }
    path, info = store.fetch(EM, query)
    matches = []
    for r in v3_history._json(path)["data"]["list"] or []:
        title = r["title"].replace("：", ":").split(":", 1)[-1]
        if (
            r["notice_date"][:10] == day
            and {v["stock_code"] for v in r["codes"]} == {code}
            and title == record["title"]
            and re.fullmatch(r"AN\d+", r["art_code"])
        ):
            matches.append(r["art_code"])
    if len(matches) != 1:
        raise ValueError("镜像对应公告标题、股票或日期不唯一。")
    return MIRROR + "H2_" + matches[0] + "_1.pdf", info


def _capture_one(store, stock, listing, kind):
    notes = _index(store, stock, listing)
    selected = [r for r in notes if r["title"].endswith(KINDS[kind])]
    if len(selected) != 1:
        raise ValueError(f"缺少唯一{KINDS[kind]} ({len(selected)})")
    record = selected[0]
    url = record["official_url"]
    if stock.endswith(".SH"):
        url, record["mirror_index"] = _mirror(store, record)
    _, doc = store.fetch(url)
    record.update(announcement=doc, kind=kind)
    return record


def collect(session: str, *, kind: str = "risk", market: str = "all", limit: int | None = None) -> dict:
    """Pin one official disclosure per missing issuer, resuming only authenticated local artifacts."""
    folder = _folder(session)
    gap, identity = _inputs()
    config = folder / "input.json"
    if config.exists() and v3_history._json(config) != identity:
        raise ValueError("原始行情范围已改变，请使用新的采集会话。")
    if not config.exists():
        write_json(config, identity)
    queued = gap.groupby("stock").agg(
        end=("date", "max"), listing=("list_date", "first"), count=("date", "size")
    )
    if market != "all":
        queued = queued[queued.index.str.endswith("." + market)]
    queued = queued.sort_values(["end", "count"], ascending=False)
    if kind != "risk" and (folder / "receipt.json").exists():
        left = v3_history._json(folder / "receipt.json")["unresolved_by_stock"]
        queued = queued.loc[queued.index.isin(left)]
    if limit is not None:
        queued = queued.iloc[:limit]
    store = Capture(folder)
    got, errors = 0, {}
    for i, (stock, row) in enumerate(queued.iterrows(), 1):
        try:
            record = _capture_one(store, stock, row.listing, kind)
            index = folder / "documents" / f"{stock}.{kind}.json"
            if index.exists():
                if v3_history._json(index) != record:
                    raise ValueError("已采集文档与断点不一致")
            else:
                write_json(index, record)
            got += 1
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            reason = str(exc)[:160] if isinstance(exc, ValueError) else type(exc).__name__
            errors[stock] = reason
            write_json(
                folder / "failures" / f"{stock}.{kind}.{time.time_ns()}.json",
                {"stock": stock, "kind": kind, "reason": reason, "at": _now()},
            )
        if i % 5 == 0 or i == len(queued):
            print(
                f"{_now()} {kind} {market} {i}/{len(queued)}  captured {got}  failed {len(errors)}",
                flush=True,
            )
    summary = {"kind": kind, "market": market, "got": got, "errors": errors, "at": _now()}
    write_json(folder / "attempts" / f"{time.time_ns()}.json", summary)
    return summary


def _clean(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def _extract(pages, record):
    """Accept issuer-wide major codes, not peer valuations or independent business segments."""
    clean = []
    for index, raw in enumerate(pages, 1):
        # Some exchange PDFs put a standalone page number between halves of a line.
        clean.append(_clean(re.sub(rf"^\s*{index}[ \t]*\r?\n", "", raw)))
    text = "".join(clean)
    front = text[:620]
    label = _clean(record["issuer"])
    title = _clean(record["title"])
    kind = record["kind"]
    if (
        not label
        or label not in text
        or not title.endswith(KINDS[kind])
        or (label not in title and (title not in front or label not in front))
        or "首次公开发行" not in front
        or KINDS[kind] not in front
        or kind == "listing"
        and record["stock"][:6] not in front
    ):
        raise ValueError("文档标题或发行人身份不明确")
    anchor = (
        r"(?:本?公司|发行人|" + re.escape(label) + r")(?:的)?(?:所属|所处|所在)?(?:的)?"
        r"(?:行业|行业类别|行业分类)(?:为|属于|是)|(?:公司|发行人)(?:属于|处于)"
    )
    if kind == "listing":
        anchor += r"|所属行业:?(?=[A-S]\d{2})"
    matches = {}
    for m in re.finditer(anchor, text):
        if re.search(r"(?:可比|其他|同行|同业|上市|控股|参股|子|母)$", text[: m.start()]):
            continue
        phrase = re.split(r"[。;]|截至|截止|中证指数", text[m.end() : m.end() + 68])[0]
        if m.group(0).startswith("所属行业") and kind == "listing":
            phrase = re.split("邮政编码|电话|网站", phrase)[0]
        tokens = re.findall(r"(?<![A-Za-z])([A-S]\d{2,4})(?!\d)", phrase)
        if len({token[:3] for token in tokens}) > 1:
            raise ValueError("多行业声明不可归为单一行业")
        if not tokens:
            continue
        token = tokens[0]
        code = token[:3]
        if code not in CAPCO_INDUSTRY_NAMES:
            continue
        taxonomy = text[max(0, m.start() - 150) : m.start()]
        detailed = len(token) > 3 and "国民经济行业分类" in taxonomy
        if CAPCO_INDUSTRY_NAMES[code] not in phrase and not detailed:
            continue
        page = 1 + bisect_right(list(accumulate(len(t) for t in clean)), m.start())
        matches.setdefault(
            code, {"industry": code, "original_code": token, "page": page, "statement": (m[0] + phrase)[:76]}
        )
    if len(matches) != 1:
        if re.search(r"业务所处行业", text):
            raise ValueError("多业务行业披露未指定发行人唯一行业")
        raise ValueError("发行人所属行业无法唯一识别")
    return next(iter(matches.values()))


def _project_classification(data, record, listing, pages):
    """Cross-check the archived exchange project and the multi-segment issuer's listing notice."""
    if data["totalSize"] != 1 or len(data["data"]) != 1:
        raise ValueError("缺少唯一发行审核项目")
    row = data["data"][0]
    front = _clean(pages[0])[:620]
    name = row["cmpnm"]
    if (
        row["biztype"] != 1
        or row["prjst"] != "注册生效"
        or row["cmpsnm"] != record["issuer"]
        or not name.endswith("股份有限公司")
        or name not in front
        or record["issuer"] not in front
        or record["stock"][:6] not in front
        or "上市公告书" not in front
        or not pd.Timestamp(row["acptdt"]) <= pd.Timestamp(row["updtdt"]) < listing
    ):
        raise ValueError("审核项目与发行人、股票或上市时间不符")
    codes = [code for code, label in CAPCO_INDUSTRY_NAMES.items() if label == row["csrcind"]]
    if len(codes) != 1:
        raise ValueError("证监会行业无法唯一映射")
    code = codes[0]
    for page, body in enumerate(pages, 1):
        text = _clean(body)
        if "所属行业" in text and row["csrcind"] + "(" + code + ")" in text:
            return {
                "industry": code,
                "original_code": code,
                "page": page,
                "project_id": row["prjid"],
                "project_updated": row["updtdt"],
                "company": name,
                "statement": "深交所审核项目证监会行业为"
                + row["csrcind"]
                + "。上市公告书列示多项业务，采用项目所列发行人行业。",
            }
    raise ValueError("上市公告未列出审核项目行业")


def _project(root, record, listing, pages):
    source = "https://www.szse.cn/api/ras/projectrends/query"
    path = root / "supplement" / "project.json"
    if not path.exists():
        raise ValueError("多业务行业缺少审核项目存档")
    doc = v3_history._json(path.with_suffix(".json.receipt.json"))
    query = doc["query"]
    if (
        doc["status"] != 200
        or doc["source"] != source
        or doc["url"] != requests.Request("GET", source, params=query).prepare().url
        or doc["sha256"] != rt.checksum(path)
    ):
        raise RuntimeError("深交所审核项目原件摘要不符")
    statement = _project_classification(v3_history._json(path), record, listing, pages)
    if query["keywords"] != statement["company"] or query["bizType"] != 1:
        raise ValueError("审核项目查询主体不符")
    doc.update(file=path.relative_to(root).as_posix(), retrieved_at=doc["completed_at"])
    return statement, doc


def _verify_one(store, stock, listing, kind):
    import pymupdf

    record = _capture_one(store, stock, listing, kind)
    path = store.root / "documents" / f"{stock}.{kind}.json"
    if v3_history._json(path) != record:
        raise ValueError("公告凭据与原始索引不一致")
    doc = record["announcement"]
    if record["published"] >= str(listing.date()) or not record["official_url"].lower().endswith(".pdf"):
        raise ValueError("股票、发行公告或披露日不符")
    with pymupdf.open(store.root / doc["file"]) as pdf:
        pages = [page.get_text() for page in pdf]
    day = record["published"]
    try:
        statement = _extract(pages, record)
    except ValueError as exc:
        if kind != "listing" or not stock.endswith(".SZ") or "多业务行业" not in str(exc):
            raise
        statement, project = _project(store.root, record, listing, pages)
        statement.update(listing_url=doc["url"], listing_sha256=doc["sha256"], listing_published=day)
        day = max(day, statement["project_updated"])
        kind = "ipo_project"
        doc = project
        record["official_url"] = "https://www.szse.cn/listing/projectdynamic/ipo/detail/index.html?id=" + str(
            statement["project_id"]
        )
    return dict(
        stock=stock,
        kind=kind,
        **statement,
        published_on=day,
        issuer=record["issuer"],
        available_at=day + "T23:59:59.999999",
        title=record["title"],
        source="SZSE_ipo_project_csrcind"
        if kind == "ipo_project"
        else "SSE_issuer_announcement_via_Eastmoney"
        if stock.endswith(".SH")
        else "SZSE_issuer_announcement",
        source_url=doc["url"],
        source_sha256=doc["sha256"],
        source_file=doc["file"],
        official_url=record["official_url"],
        index_sha256=record["index"]["sha256"],
        mirror_index_sha256=record.get("mirror_index", {}).get("sha256"),
        document_receipt=path.relative_to(store.root).as_posix(),
        retrieved_at=doc["retrieved_at"],
    )


def _join(gap, proofs, reasons):
    columns = [
        *KEYS,
        "list_date",
        "industry",
        "available_at",
        "source",
        "source_url",
        "source_sha256",
        "official_url",
        "index_sha256",
        "page",
        "published_on",
        "kind",
        "original_code",
        "document_receipt",
    ]
    if gap.duplicated(KEYS).any() or gap.isna().any(axis=None) or (gap.date < gap.list_date).any():
        raise ValueError("行业缺口日期或证券键异常。")
    if proofs:
        proof = pd.DataFrame(proofs)
        if proof.stock.duplicated().any() or not proof.stock.isin(gap.stock).all():
            raise ValueError("行业凭据超范围或冲突。")
        proof["available_at"] = pd.to_datetime(proof.available_at)
        x = gap.merge(proof, on="stock", how="inner", validate="many_to_one")
        if (
            x[columns].isna().any(axis=None)
            or x.available_at.ge(x.list_date).any()
            or x.available_at.gt(x.date + pd.Timedelta(hours=15)).any()
            or x.available_at.dt.normalize().ne(pd.to_datetime(x.published_on)).any()
            or not x.industry.isin(CAPCO_INDUSTRY_NAMES).all()
            or x.duplicated(KEYS).any()
            or not x.source_sha256.str.fullmatch("[a-f0-9]{64}").all()
        ):
            raise ValueError("存在未来分类、错股或凭据无效。")
        out = x[columns].sort_values(KEYS, ignore_index=True)
    else:
        out = gap.iloc[:0].reindex(columns=columns)
    left = gap.loc[~gap.stock.isin(out.stock)].copy()
    left["reason"] = left.stock.map(lambda symbol: reasons.get(symbol, "未能采到可核对的原件"))
    if len(left) + len(out) != len(gap):
        raise ValueError("行业修复与缺口未平账。")
    return out, left


def _stats(frame):
    day = frame.date
    return {
        "rows": len(frame),
        "stocks": frame.stock.nunique(),
        "history": int(day.between("2026-05-25", "2026-12-25").sum()),
        "recent": int(day.ge("2026-05-25").sum()),
        "prehistory": int(day.lt("2026-05-25").sum()),
        "latest": int(day.eq("2026-12-29").sum()),
    }


def assemble(session: str) -> dict:
    """Rebuild from the archived issuers alone. No external or account writes. All dates Shanghai local."""
    import pymupdf

    root = _folder(session)
    gap, identity = _inputs()
    if identity != v3_history._json(root / "input.json"):
        raise ValueError("原始行业缺口发生变化。")
    store = Capture(root, offline=True)
    proofs, reasons, failures = [], {}, {}
    for stock, listing in gap.groupby("stock").list_date.min().items():
        entries = []
        for kind in KINDS:
            path = root / "documents" / f"{stock}.{kind}.json"
            if not path.is_file():
                continue
            try:
                entries.append(_verify_one(store, stock, listing, kind))
            except (ValueError, pymupdf.FileDataError) as exc:
                failures[path.name] = str(exc)
                reasons[stock] = str(exc)
        if len({r["industry"] for r in entries}) > 1:
            reasons[stock] = "发行前多份有效行业声明冲突"
        elif entries:
            proofs.append(min(entries, key=lambda r: r["available_at"]))
    out, left = _join(gap, proofs, reasons)
    for name, frame in (("industry", out), ("unresolved", left)):
        tmp = root / f"{name}.{os.getpid()}.tmp"
        frame.to_parquet(tmp, index=False)
        tmp.replace(root / (name + ".parquet"))
    write_json(root / "proofs.json", {"issuers": proofs, "unchecked": failures})
    parts = ["input.json", "industry.parquet", "unresolved.parquet", "proofs.json"]
    for key in ("raw", "documents", "attempts", "failures", "supplement", "first_receipt"):
        parts.extend(sorted(p.relative_to(root).as_posix() for p in (root / key).rglob("*") if p.is_file()))
    result = {
        "schema": "v3_issuer_industry_v1",
        "identity": identity,
        "sources": ["SSE", "SZSE", "Eastmoney issuer PDF mirror", "SZSE IPO project disclosure"],
        "as_of": identity["as_of"],
        "status": "partial" if len(left) else "completed",
        "research_only": True,
        "publication_allowed": False,
        "on_time": False,
        "scope": "Pre-listing issuer statements and exchange IPO classifications only for initial industry gaps",
        "time_basis": "Exchange publication date, Asia/Shanghai end of day, retained through initial gap only",
        "raw": _stats(gap),
        "verified": _stats(out),
        "unresolved": _stats(left),
        "unresolved_by_stock": left.groupby("stock").size().to_dict(),
        "reasons": {s: reasons.get(s, "无可核验公告") for s in left.stock.unique()},
        "checks": {"duplicate_rows": 0, "future_rows": 0, "extractor": "PyMuPDF " + pymupdf.__version__},
        "files": {k: rt.checksum(root / k) for k in parts},
        "source_sha256": rt.checksum(Path(__file__)),
        "created_at": _now(),
    }
    write_json(root / "receipt.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["collect", "assemble"])
    cli.add_argument("--session", required=True)
    cli.add_argument("--kind", choices=KINDS, default="risk")
    cli.add_argument("--market", choices=["SH", "SZ", "all"], default="all")
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    if args.mode == "collect":
        result = collect(args.session, kind=args.kind, market=args.market, limit=args.limit)
        raise SystemExit(2 if result["errors"] else 0)
    result = assemble(args.session)
    print({k: result[k] for k in ("status", "raw", "verified", "unresolved", "reasons")})
    raise SystemExit(2 if result["status"] == "partial" else 0)
