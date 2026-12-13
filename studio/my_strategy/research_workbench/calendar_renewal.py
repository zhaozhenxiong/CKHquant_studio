"""Append a complete, published SSE holiday schedule without changing an observed day."""

from __future__ import annotations

from datetime import date, timedelta
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re

from .runner import write_json

SOURCE = "https://www.sse.com.cn/disclosure/dealinstruc/closed/"
HOLIDAYS = ("元旦", "春节", "清明", "劳动", "端午", "中秋", "国庆")


def _digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def current(base: Path) -> Path:
    """Follow validated, consecutive extensions. A CSV alone is never a publication."""
    while True:
        year = int(base.stem[-8:-4]) + 1
        target = base.with_name(f"calendar_{year}1231.csv")
        manifest = target.with_suffix(".json")
        if not manifest.exists():
            return base
        proof = json.loads(manifest.read_text(encoding="utf8"))
        prior, updated = base.read_bytes(), target.read_bytes()
        if (proof.get("original_sha256") != _digest(prior) or proof.get("calendar_sha256") != _digest(updated)
                or proof.get("sources") != [SOURCE] or not updated.startswith(prior)):
            raise ValueError("交易日历文件或历史前缀与核验记录不符。")
        base = target


def _schedule(html: str, year: int) -> set[date]:
    section = html.split(f"{year}年休市安排", 1)[1].split("</table>", 1)[0]
    holidays, closed = set(), set()
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", section, re.S | re.I):
        text = re.sub(r"\s+|<[^>]*>|（星期[一二三四五六日天]）", "", unescape(row))
        names = {name for name in HOLIDAYS if name in text}
        head = text.split("。")[0]
        dates = [date(year, int(m), int(d)) for m, d in re.findall(r"(\d+)月(\d+)日", head)]
        if (not names or names & holidays or "休市" not in head or "起照常开市" not in head
                or len(dates) not in (2, 3) or len(dates) == 3 and "至" not in head):
            raise ValueError("交易所休市公告格式变化，需复核。")
        first, last, reopen = dates[0], dates[-2], dates[-1]
        if first > last or not 1 <= (reopen - last).days <= 3 or reopen.weekday() >= 5:
            raise ValueError("交易所休市区间或复市日无效。")
        for offset in range((reopen - first).days):
            day = first + timedelta(days=offset)
            if day in closed or (day > last and day.weekday() < 5):
                raise ValueError("交易所公告中的休市区间重叠或复市前存在未说明的日期。")
            closed.add(day)
        holidays.update(names)
    if holidays != set(HOLIDAYS) or date(year, 1, 1) not in closed:
        raise ValueError("年度休市公告尚不完整。")
    return closed


def extend(base: Path, html: str, today: date) -> Path:
    """Publish the next calendar only after verifying the full annual announcement."""
    prior = base.read_bytes()
    end = date.fromisoformat(prior.splitlines()[-1].split(b",")[0].decode("ascii"))
    year = end.year + 1
    if f"{year}年休市安排" not in html:
        return base
    if end != date(year - 1, 12, 31) or base != current(base):
        raise ValueError("交易日历前缀已变化，需复核。")
    closed = _schedule(html, year)
    start, stop = date(year, 1, 1), date(year + 1, 1, 1)
    dates = [start + timedelta(days=i) for i in range((stop - start).days)]
    rows = [f"{day},{int(day.weekday() < 5 and day not in closed)}\n" for day in dates]
    content = prior + (b"" if prior.endswith(b"\n") else b"\n") + "".join(rows).encode("ascii")
    target = base.with_name(f"calendar_{year}1231.csv")
    if target.exists() and target.read_bytes() != content:
        raise ValueError("目标日历已存在且内容不同，禁止覆盖。")
    tmp = target.with_suffix(".csv.tmp")
    tmp.write_bytes(content)
    tmp.replace(target)
    write_json(target.with_suffix(".json"), {
        "created_on": today.isoformat(), "original_sha256": _digest(prior), "calendar_sha256": _digest(content),
        "tail_start": str(start), "tail_end": str(dates[-1]), "sources": [SOURCE],
        "notice_sha256": _digest(html.encode("utf8")), "status": "scheduled_only"})
    return current(base)


def refresh_if_due(today: date) -> str:
    """Called once per day by the sole production scheduler, outside the close window."""
    import requests
    from . import latent_api

    path = latent_api._calendar_path()
    if not re.fullmatch(r"calendar_\d{4}1231", path.stem):
        return "未配置年度交易日历。"
    year = int(path.stem[-8:-4])
    if today < date(year, 11, 1):
        return f"年度交易日历已覆盖至 {year}-12-31。"
    response = requests.get(SOURCE, timeout=(3, 8), allow_redirects=False)
    response.raise_for_status()
    if response.status_code != 200:
        raise ValueError("交易所日历页面发生跳转，请核实来源。")
    updated = extend(path, response.content.decode("utf8"), today)
    if updated == path:
        return f"待交易所公布 {year + 1} 年休市安排。"
    return f"已按交易所公告续至 {year + 1}-12-31。"
