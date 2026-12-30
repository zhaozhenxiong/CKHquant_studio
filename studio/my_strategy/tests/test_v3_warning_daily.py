"""Offline tests for the public, explicitly unapproved daily evidence feed."""

import json
from io import BytesIO
from urllib.parse import parse_qs, urlsplit

import openpyxl
import pytest
import requests

from my_strategy.research_workbench import v3_warning_daily as monitor

DAY = "2025-07-04"


def _xlsx():
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(["变更日期", "证券代码", "证券简称", "变更前简称", "变更后简称"])
    sheet.append([DAY, "000691", "亚太实业", "*ST亚太", "亚太实业"])
    sheet.append(["2025-07-05", "000002", "明日", "明日", "ST明日"])
    sheet.append([DAY, "000003", "普通", "其他股票", "普通"])
    output = BytesIO()
    book.save(output)
    return output.getvalue()


def _page(day, term, page, items):
    data = [
        [
            {
                "SSEDATE": day,
                "SECURITY_CODE": "600002",
                "URL": f"/disclosure/{page}.pdf",
                "TITLE": "申请撤销" + term,
            }
        ]
        for _ in range(bool(items))
    ]
    return json.dumps(
        {
            "START_DATE": day,
            "END_DATE": day,
            "TITLE": term,
            "result": data,
            "pageHelp": {"pageNo": page, "total": items, "pageSize": 1, "pageCount": items, "data": data},
        }
    ).encode()


def test_capture_pagination_and_idempotent_verification(tmp_path, monkeypatch):
    calls = []

    def mock(url):
        calls.append(url)
        if url == monitor.SZSE:
            return 200, _xlsx()
        args = parse_qs(urlsplit(url).query)
        term = args["TITLE"][0]
        return 200, _page(DAY, term, int(args["pageHelp.pageNo"][0]), 2 if term == "风险警示" else 0)

    monkeypatch.setattr(monitor, "_fetch", mock)
    monkeypatch.setattr(monitor.time, "sleep", lambda _: None)
    monkeypatch.setattr(monitor, "PAGE_SIZE", 1)
    result = monitor.collect(DAY, root=tmp_path)
    assert result["status"] == "completed"
    assert [row["category"] for row in result["events"]] == ["申请", "申请", "简称变更"]
    assert result["review_required"] and not result["production_allowed"] and not result["automatic_approval"]
    assert result["events"][-1]["stock"] == "000691.SZ" and result["event_count"] == 3
    assert monitor.collect(DAY, root=tmp_path) == result and len(calls) == 4
    (tmp_path / "20250704" / "risk-1.json").write_bytes(b"corrupt")
    with pytest.raises(RuntimeError):
        monitor.verify(DAY, root=tmp_path)


@pytest.mark.parametrize("bad_sz", [False, True])
def test_no_retry_after_refusal_and_invalid_workbook(tmp_path, monkeypatch, bad_sz):
    calls = []

    def mock(url):
        calls.append(url)
        if url == monitor.SZSE:
            return 200, b"error" if bad_sz else _xlsx()
        return 403, b"rejected"

    monkeypatch.setattr(monitor, "_fetch", mock)
    result = monitor.collect(DAY, root=tmp_path)
    assert result["status"] == ("failed" if bad_sz else "partial")
    assert result["sources"]["risk-1.json"]["status"] == 403 and len(calls) == 2
    assert result["review_required"] and len(result["events"]) == (0 if bad_sz else 1)
    assert monitor.collect(DAY, root=tmp_path) == result and len(calls) == 2


def test_timeout_and_date_guard(tmp_path, monkeypatch):
    def fail(url):
        raise requests.Timeout("private url details")

    monkeypatch.setattr(monitor, "_fetch", fail)
    for day in ("2099-01-01", "2025-02-29", "../unsafe"):
        with pytest.raises(ValueError):
            monitor.collect(day, root=tmp_path)
    result = monitor.collect(DAY, root=tmp_path)
    assert result["status"] == "failed" and result["sources"]["risk-1.json"]["error"] == "Timeout"
    assert "private" not in json.dumps(result)
