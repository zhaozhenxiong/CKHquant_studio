"""Retrospective suspension evidence cannot substitute for tradeable prices."""

import json

import pandas as pd
import pytest

from my_strategy.research_workbench import v3_history_status as h

STOCK = "600001.SH"
COLUMNS = ["stock", "start", "end", "market_status", "source", "source_url"]
DATES = pd.date_range("2026-12-01", periods=4)
SSE_ROW = {
    "productCode": "600001",
    "controlType": "TR",
    "type": "LSTP",
    "stopTime": "WH",
    "startStopDate": "20261201",
    "endStopDate": "20261201",
}


@pytest.mark.parametrize(
    "change", [{"stopTime": "PM"}, {"controlType": "GB"}, {"endStopDate": ""}, {"productCode": "110005"}]
)
def test_exchange_excludes_half_days_open_ends_and_bonds(change):
    assert h._parse(h.SSE, SSE_ROW | change) is None


def test_multi_day_notice_excludes_prior_and_later_dates():
    event = h._parse(h.SSE, SSE_ROW | {"type": "LXTP", "startStopDate": "20261202", "endStopDate": "20261203"})
    accepted = h.resolve(
        pd.DataFrame({"date": DATES, "stock": STOCK}), pd.DataFrame([(*event, h.SSE)], columns=COLUMNS)
    )
    assert list(accepted.date) == list(DATES[1:3])
    assert accepted.market_status.eq("suspended").all()


def test_ignore_expected_resumption_and_partial_session():
    event = {"SECUCODE": STOCK, "SUSPEND_START_TIME": "2026-12-01 09:30:00", "PREDICT_RESUME_DATE": "2026-12-03"}
    assert h._parse(h.EM, event) is None
    assert h._parse(h.EM, event | {"SUSPEND_END_TIME": "2026-12-02 11:00:00"}) is None
    assert h._parse(h.EM, event | {"SUSPEND_END_TIME": "2026-12-02 15:00:00"})[2] == DATES[1]


def test_delisting_start_and_contradiction():
    delist = h._parse(h.DELIST, {"COMPANY_CODE": "600001", "DELIST_DATE": "20261204"})
    target = pd.DataFrame({"date": DATES, "stock": STOCK})
    events = pd.DataFrame([(*delist, h.DELIST)], columns=COLUMNS)
    assert h.resolve(target, events).date.tolist() == [DATES[-1]]
    events.loc[1] = [STOCK, DATES[0], DATES[-1], "suspended", "another", h.EM]
    with pytest.raises(ValueError, match="冲突"):
        h.resolve(target, events)


def test_placeholder_with_positive_stale_close_requires_separate_notice(tmp_path):
    rows = pd.DataFrame(
        {
            "stock": STOCK,
            "date": DATES,
            "reason": "invalid",
            "volume": [0, 600, 0, 0],
            "amount": 0,
            "ref_close": [None, None, 12, None],
            "trade_open": 0,
            "trade_high": 0,
            "trade_low": 0,
            "has_trade_price": True,
            "market_status": None,
        }
    )
    for name, df in [("quotes/missing", rows), ("prices/quotes", rows.iloc[-1:]), ("capture/disputes", rows)]:
        h._write(tmp_path / (name + ".parquet"), df)
    possible = h._unresolved(tmp_path)
    assert possible.date.tolist() == [DATES[0]]
    empty = pd.DataFrame(columns=COLUMNS)
    assert h.resolve(possible, empty).empty


def test_receipt_integrity_and_url_identity(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    path = raw / "sse-1.json"
    path.write_text("{}")
    meta = {"url": h.SSE + "?page=1", "sha256": h._sha(path), "status": 200}
    path.with_suffix(".meta.json").write_text(json.dumps(meta))
    hashes = {}
    h._source(tmp_path, "sse-1", h.SSE, hashes)
    assert hashes["raw/sse-1.json"] == meta["sha256"]
    with pytest.raises(ValueError, match="来源"):
        h._source(tmp_path, "sse-1", h.DELIST, {})
    path.write_text("changed")
    with pytest.raises(ValueError, match="原件"):
        h._source(tmp_path, "sse-1", h.SSE, {})


def test_reviewed_opening_does_not_imply_continuation(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    file = raw / "000100_20261201.pdf"
    file.write_bytes(b"test notice")
    info = {"url": "https://disc.static.szse.cn/doc.pdf", "status": 200, "sha256": h._sha(file)}
    file.with_suffix(".meta.json").write_text(json.dumps(info))
    review = {
        "file": file.name,
        "stock": "000100.SZ",
        "start": "20261201",
        "end": "20261201",
        "basis": "stated_opening_session",
        "sha256": info["sha256"],
    }
    index = raw / "reviewed.json"
    index.write_text(json.dumps([review]))
    assert h._reviewed(tmp_path, {}, index.name)[0][:3] == ("000100.SZ", DATES[0], DATES[0])
    index.write_text(json.dumps([review | {"end": "20261204"}]))
    with pytest.raises(ValueError, match="核验类型"):
        h._reviewed(tmp_path, {}, index.name)


def test_release_is_retrospective_only(tmp_path, monkeypatch):
    for name in ["capture/disputes.parquet", "prices/quotes.parquet", "quotes/missing.parquet"]:
        h._write(tmp_path / name, pd.DataFrame({"date": DATES, "stock": STOCK}))
    targets = pd.DataFrame({"date": DATES, "stock": STOCK})
    events = pd.DataFrame([[STOCK, DATES[0], DATES[1], "suspended", "sse", h.SSE]], columns=COLUMNS)
    monkeypatch.setattr(h, "_unresolved", lambda _: targets)
    monkeypatch.setattr(h, "_events", lambda *args: events)
    receipt = h.publish(tmp_path)
    assert receipt["research_only"] and not receipt["point_in_time"] and not receipt["execution_allowed"]
    assert receipt["confirmed"] == receipt["missing"] == 2
    assert receipt["files"]["status.parquet"] == h._sha(tmp_path / "nontrading/status.parquet")
