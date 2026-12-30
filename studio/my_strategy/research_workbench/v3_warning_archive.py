"""Offline validation of dated exchange indices and issuer notices for historical research."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from urllib.parse import urljoin, urlsplit

import pandas as pd

from . import v3_history as history
from . import v3_runtime as rt

SSE = "https://www.sse.com.cn/"
SZSE = "https://disc.static.szse.cn/"
WARNING = "风险警示"
TERMINAL = "退市整理"
DAYS = r"(20\d\d)[年/.﹣-](\d{1,2})[月/.﹣-](\d{1,2})日?"
CLOSE = pd.Timedelta(days=1) - pd.Timedelta(seconds=1)


def state(name):
    txt = re.sub(r"\s+", "", unicodedata.normalize("NFKC", name or "")).upper()
    if not txt or txt in ("--", "-", "NULL", "NAN"):
        return "unknown"
    if txt.startswith("退市") or txt.endswith("退") or "退市整理" in txt:
        return "delisting"
    if txt.startswith(("S*ST", "*ST")):
        return "*ST"
    if txt.startswith(("SST", "ST")):
        return "ST"
    return "normal"


def checked(path, meta):
    rec = history._json(meta)
    if rec["status"] != 200 or rt.checksum(path) != rec["sha256"]:
        raise ValueError(f"原始文件摘要不符 {path.name}")
    return rec


def archive(root, pool):
    observations = []
    manifest = {}
    groups = defaultdict(dict)
    for market in ("sse", "sz"):
        for path in sorted((root / market).glob("*.json")):
            if "." in path.stem:
                continue
            sh = market == "sse"
            rec = checked(
                path, path.with_name(path.name + ".meta.json") if sh else path.with_suffix(".meta.json")
            )
            expected = "query.sse.com.cn" if sh else "www.szse.cn"
            if urlsplit(rec["url"]).hostname != expected:
                raise ValueError("非交易所索引。")
            doc = history._json(path)
            name, number = path.stem.rsplit("-", 1)
            group = name.split("-")[0]
            if sh:
                info = doc["pageHelp"]
                rows = doc["result"] or []
                page, total = info["pageNo"], info["total"]
                for bundle in rows:
                    for item in bundle:
                        stock = item["SECURITY_CODE"] + ".SH"
                        if stock in pool:
                            observations.append(
                                [
                                    stock,
                                    item["SSEDATE"],
                                    item["SECURITY_NAME"],
                                    item["TITLE"],
                                    urljoin(SSE, item["URL"]),
                                    rec["sha256"],
                                    group,
                                ]
                            )
            else:
                page, total = rec["query"]["pageNum"], doc["announceCount"]
                rows = doc["data"]
                for item in rows:
                    if len(item["secCode"] or []) != 1:
                        continue
                    stock = item["secCode"][0] + ".SZ"
                    if stock in pool:
                        observations.append(
                            [
                                stock,
                                item["publishTime"][:10],
                                item["secName"][0],
                                item["title"],
                                urljoin(SZSE, item["attachPath"]),
                                rec["sha256"],
                                group,
                            ]
                        )
            if int(number) != page:
                raise ValueError("分页错位。")
            groups[(market, name)][page] = (len(rows), int(total))
            manifest[path.relative_to(root).as_posix()] = rec
    for group, pages in groups.items():
        observed = sum(n for n, _ in pages.values())
        if sorted(pages) != list(range(1, len(pages) + 1)) or any(n != observed for _, n in pages.values()):
            raise ValueError(f"查询页不完整 {group} {observed} / {pages[1]}")
    table = pd.DataFrame(observations, columns=["stock", "published", "name", "title", "url", "sha", "group"])
    table.published = pd.to_datetime(table.published)
    table["state"] = table.name.map(state)
    if (
        table.empty
        or not table.url.str.match(r"^https://(?:www\.sse\.com\.cn|disc\.static\.szse\.cn)/").all()
    ):
        raise ValueError("交易所公告来源无效。")
    return table.drop_duplicates(["stock", "url", "published", "group"]), manifest


def register(root, pool, manifest):
    path = root / "szshort.xlsx"
    rec = checked(path, root / "szshort.xlsx.meta.json")
    if not rec["url"].startswith("https://www.szse.cn/api/report/"):
        raise ValueError("深交所简称变更来源无效。")
    manifest[path.name] = rec
    data = pd.read_excel(path, dtype=str)
    data["stock"] = data["证券代码"] + ".SZ"
    rows = data[data.stock.isin(pool)].copy()
    rows["before"] = rows["变更前简称"].map(state)
    rows["after"] = rows["变更后简称"].map(state)
    rows["effective"] = pd.to_datetime(rows["变更日期"])
    rows = rows[rows.before.ne(rows.after) & rows.effective.ge("2024-04-01")].copy()
    if rows.duplicated(["stock", "effective"]).any() or rows.after.eq("unknown").any():
        raise ValueError("简称变更时点有歧义。")
    return rows.sort_values("effective"), rec


def parse_decision(text, published):
    """Require an explicit starting day and changed name. Stop on ambiguous passages."""
    compact = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
    limit = compact[:1350]
    dates = re.findall(
        r"(?:起始日[期]?|开始交易日|起始交易日|复牌日[期]?|进入退市整理期的交易起始日)(?:为|是|:|自|[:为]自)?"
        + DAYS,
        limit,
    )
    fallback = re.findall(
        r"自?"
        + DAYS
        + r"(?:[（(]星期.[）)])?(?:起|开市起|复牌之日起)(?:被|将被|进入|实施|撤销|恢复|复牌|在)",
        limit,
    )

    def possible(vals):
        return sorted(
            {
                ts
                for y, m, d in vals
                if published
                <= (ts := pd.Timestamp(int(y), int(m), int(d)))
                <= published + pd.Timedelta(days=35)
            }
        )

    times = possible(dates) or possible(fallback)
    if len(times) != 1:
        return None
    names = re.findall(
        r"(?:简称(?:由|:由|从|将由)?[^,。:;]{0,20}?(?:更为|改为|变为|变更至)|(?:实施|撤销|整理期|复牌)后(?:公司|股票|的|证券|A股){0,4}简称[为:]|退市整理期(?:期间)?的?(?:证券|股票|A股)简称[为:]):?[“「\"]?([*A-Za-z\u4e00-\u9fff0-9-]{2,10})",
        limit,
    )
    # Exclude explanations of prior years' actions below the present decision.
    current = re.findall(r"(?:撤销|实施)后A股简称为:?[“\"]?([*A-Za-z\u4e00-\u9fff0-9-]{2,10})", limit[:800])
    names = current or names
    types = {state(t) for t in names}
    if len(types) != 1 or "unknown" in types:
        return None
    return times[0], types.pop(), names[0]


REVIEWED = {
    "AN202604281821671766": (
        "600476.SH",
        "2026-04-29",
        "2026-023",
        "d597d73114f12f0a2cbae89971b18dbb5346841702bd0e283d77ab79a03d81aa",
    ),
    "AN202611261832074554": (
        "600381.SH",
        "2026-11-27",
        "2026-076",
        "557730d3f56f70f7365722a8cf2ce045994d14c34bdd0145a250f3f22a705cd4",
    ),
}


def _title(text):
    return unicodedata.normalize("NFKC", text.strip()).split(":", 1)[-1].strip()


def decisions(root, table):
    """Only extract from a document that matches its exchange code, title and date."""
    import pymupdf

    out = []
    for path in sorted((root / "matched").glob("*.json")):
        doc = history._json(path)
        pdf = doc["pdf"]
        mirror = doc["mirror"]
        for obj in (mirror, pdf):
            raw = root / obj["file"]
            if (
                not raw.resolve().is_relative_to(root.resolve())
                or obj["status"] != 200
                or rt.checksum(raw) != obj["sha256"]
            ):
                raise ValueError("公告或镜像索引摘要不符。")
        stock = doc["stock"]
        day = pd.Timestamp(doc["published"])
        url = urljoin(SSE, doc["url"])
        found = table[table.stock.eq(stock) & table.published.eq(day) & table.url.eq(url)]
        if found.empty or not found.title.str.strip().str.endswith(doc["title"].strip()).all():
            raise ValueError(f"交易所来源未核实 {url}")
        matches = [
            r
            for r in history._json(root / mirror["file"])["data"]["list"]
            if r["notice_date"][:10] == doc["published"]
            and {c["stock_code"] for c in r["codes"]} == {stock[:6]}
            and (_title(r["title"]) == _title(doc["title"]) or r["art_code"] in REVIEWED)
        ]
        if (
            len(matches) != 1
            or pdf["url"] != "https://pdf.dfcfw.com/pdf/H2_" + matches[0]["art_code"] + "_1.pdf"
        ):
            raise ValueError("公告镜像与交易所不符。")
        with pymupdf.open(root / pdf["file"]) as file:
            text = "".join(page.get_text() for page in file[:4])
        code = matches[0]["art_code"]
        if code in REVIEWED:
            symbol, published, number, digest = REVIEWED[code]
            if (
                stock != symbol
                or day != pd.Timestamp(published)
                or number not in re.sub(r"\s+", "", text)
                or digest != pdf["sha256"]
            ):
                raise ValueError("人工核实的公告号或正文不符。")
        result = parse_decision(text, day) if stock[:6] in re.sub(r"\s+", "", text) else None
        out.append([stock, day, url, pdf["sha256"], doc["title"], *(result or (pd.NaT, None, None))])
    return pd.DataFrame(
        out, columns=["stock", "published", "url", "sha", "title", "effective", "state", "name"]
    )
