from copy import deepcopy
from io import BytesIO
from zipfile import ZipFile

from openpyxl import load_workbook
import pytest

from my_strategy.research_workbench import daily_exports


@pytest.fixture
def report():
    date, next_day = "2026-12-18", "2026-12-21"
    production = {"as_of": date, "status": "ready", "label": "甲", "model_id": "sealed",
                  "equity": 1030000., "net_return": .03, "positions": [
                      {"stock": "000001.SZ", "name": "=2+2", "weight": .12, "shares": 100}],
                  "plan": {"status": "ready", "signal_date": date, "execution_date": next_day,
                           "message": "调仓前复核", "items": [{"stock": "000002.SZ", "name": "<script>bad()</script>",
                                                           "delta_shares": -100, "action": "减仓"}]},
                  "trades": [{"stock": "000001.SZ", "shares": 100}], "attribution": [{"stock": "000001.SZ"}],
                  "reconciliation": {"items": [{"stock": "000001.SZ", "difference": 10}]}}
    research = dict(production, model_id="other", label="独立研究账户",
                    positions=[{"stock": "ONLY RESEARCH"}], plan={"status": "blocked", "items": []})
    return {"date": date, "next_day": next_day, "run_id": "immutable-123",
            "market": {"regime": "横盘", "advice": "测试风险", "signals": []},
            "alerts": [{"account": "research_best", "message": "PRIVATE", "title": "独立提示"},
                       {"title": "通用风险", "message": "待核验"}],
            "accounts": {"production": production, "research_best": research},
            "review": {"production": {"rolling": [{"days": 5, "net_return": .05}], "risk": {"drawdown": -.1},
                                      "experts": [{"rank_ic": .012}], "horizons": [{"days": 5, "missing": 1}]}},
            "shadow": {"status": "ready", "model_id": "other", "fixed": {}, "dynamic": {}}}


def test_html_never_interpolates_active_content_or_cross_account_data(report):
    before = deepcopy(report)
    page = daily_exports.generate(report, "production", "html").decode()
    assert report == before
    assert "<script" not in page and "&lt;script&gt;bad()" in page
    assert "通用风险" in page and "PRIVATE" not in page and "ONLY RESEARCH" not in page
    assert all(text in page for text in ("收盘持仓", "次日调仓", "风险提示", "信号复盘", "immutable-123", "模拟账户"))
    other = daily_exports.generate(report, "research_best", "html").decode()
    assert "ONLY RESEARCH" in other and "PRIVATE" in other and "仓位对照" in other and "000002.SZ" not in other


def test_excel_preserves_numbers_and_treats_labels_as_literal_text(report):
    data = daily_exports.generate(report, "production", "xlsx")
    book = load_workbook(BytesIO(data))
    assert book["收盘概况"]["A5"].value == 1030000.
    assert book["收盘持仓"]["B5"].value == "=2+2" and book["收盘持仓"]["B5"].data_type == "s"
    assert book["收盘持仓"]["G5"].value == .12 and book["收盘持仓"]["G5"].number_format == "0.00%"
    assert book["次日调仓"]["F5"].value == -100
    assert "仓位对照" not in book.sheetnames
    with ZipFile(BytesIO(data)) as archive:
        assert not any(b"PRIVATE" in archive.read(path) or b"ONLY RESEARCH" in archive.read(path)
                       for path in archive.namelist())


def test_pdf_embeds_chinese_font_and_paginates(report):
    report["accounts"]["production"]["positions"] *= 45
    data = daily_exports.generate(report, "production", "pdf")
    assert data.startswith(b"%PDF") and b"/FontFile2" in data and data.count(b"/Type /Page ") >= 2


@pytest.mark.parametrize("role,fmt", [("other", "html"), ("production", "js")])
def test_invalid_selection_is_rejected(report, role, fmt):
    with pytest.raises(ValueError):
        daily_exports.generate(report, role, fmt)


def test_wrong_execution_day_prevents_publication(report):
    report["next_day"] = "2026-12-22"
    with pytest.raises(ValueError, match="执行日"):
        daily_exports.generate(report, "production", "html")
