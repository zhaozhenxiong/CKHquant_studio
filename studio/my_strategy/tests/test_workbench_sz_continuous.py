"""A continuing event needs a full interval or an independent exchange close."""

from hashlib import sha256
import json

import pandas as pd
import pytest
import requests

from my_strategy.research_workbench import nontrading


DAY = "2026-12-24"
EVENT = {"SECUCODE": "000656.SZ", "SUSPEND_START_TIME": "2026-12-23 09:30:00",
         "SUSPEND_END_TIME": None, "SUSPEND_EXPIRE": "连续停牌", "PREDICT_RESUME_DATE": None}
BOUNDED = dict(EVENT, SECUCODE="002382.SZ", SUSPEND_END_TIME=DAY + " 15:00:00",
               PREDICT_RESUME_DATE="2026-12-25 00:00:00")
CLOSE = dict(code="000656", marketTime=DAY + " 15:30:00", open=None, now=None, high=None,
             low=None, volume=None, lastVolume=None, amount=0.0, volumeAhT=0, amountAhT=0.0,
             picupdata=[], picdowndata=[], picavgprice=[])


def test_sz_full_session_needs_valid_bounds():
    assert nontrading._sz_suspended(BOUNDED, DAY)
    assert not nontrading._sz_suspended(EVENT, DAY)
    for changes in (dict(SUSPEND_START_TIME=DAY + " 10:00:00"), dict(SUSPEND_START_TIME="invalid"),
                    dict(SUSPEND_END_TIME=DAY + " 14:59:59"), dict(SUSPEND_END_TIME=""),
                    dict(SUSPEND_END_TIME="2026-12-23 15:00:00"), dict(SUSPEND_EXPIRE="盘中停牌")):
        assert not nontrading._sz_suspended(dict(BOUNDED, **changes), DAY)


def _stage(monkeypatch, tmp_path, *, event=EVENT, close=CLOSE, status="0"):
    monkeypatch.setattr(nontrading, "_tail_status", lambda *_: pd.DataFrame(columns=["date", "stock"]))
    monkeypatch.setattr(nontrading, "_delistings", lambda *_: {})
    roster = pd.DataFrame({"list_date": pd.Timestamp("2010-01-01"), "delist_date": pd.NaT},
                          index=["000656.SZ", "002382.SZ", "002436.SZ"])
    days = pd.DatetimeIndex([DAY])
    raw = pd.DataFrame({"stock": ["002436.SZ"], "date": days, "has_trade_price": 1})

    def get(url, params, **kwargs):
        if "eastmoney" in url:
            assert DAY in params["filter"]
            rows = [event, BOUNDED, dict(EVENT, SECUCODE="002436.SZ")]
            payload = {"result": {"data": rows}}
        else:
            assert url == "https://www.szse.cn/api/market/ssjjhq/getTimeData"
            assert params["code"] == "000656" and str(params["marketId"]) == "1"
            if close is None:
                raise requests.Timeout("no exchange response")
            payload = {"datetime": DAY + " 15:30", "code": status, "data": close}
        response = requests.Response()
        response.status_code = 200
        response.url = requests.Request("GET", url, params=params).prepare().url
        response._content = json.dumps(payload).encode()
        return response

    monkeypatch.setattr(nontrading.requests, "get", get)
    return nontrading.stage_status(tmp_path, roster, days, raw)


def test_sz_unknown_end_has_two_sources_and_no_duplicate_requests(monkeypatch, tmp_path):
    receipt = _stage(monkeypatch, tmp_path)
    assert receipt["added"] == 2 and not receipt["missing"] and not receipt["warnings"]
    vendor, exchange = receipt["sources"]
    assert vendor["sha256"] and exchange["sha256"] == sha256(json.dumps(
        {"datetime": DAY + " 15:30", "code": "0", "data": CLOSE}).encode()).hexdigest()
    confirmation, = receipt["corroborated"]
    assert confirmation["snapshot"] == CLOSE and confirmation["exchange_sha256"] == exchange["sha256"]
    assert "eastmoney.com" in confirmation["source_url"] and "szse.cn" in confirmation["exchange_url"]
    records = pd.read_csv(tmp_path / nontrading.STATUS_FILE).set_index("stock")
    assert "SZSE" in records.at["000656.SZ", "source"]
    assert "SZSE" not in records.at["002382.SZ", "source"]
    assert "002436.SZ" not in records.index
    assert not _stage(monkeypatch, tmp_path)["sources"]


@pytest.mark.parametrize("changes", [
    {"SUSPEND_START_TIME": "2026-12-25 09:30:00"}, {"SUSPEND_EXPIRE": "停牌一天"},
    {"PREDICT_RESUME_DATE": DAY + " 00:00:00"}, {"SUSPEND_START_TIME": "invalid"},
    {"SUSPEND_END_TIME": ""}, {"SUSPEND_END_TIME": DAY + " 10:00:00"},
    {"SUSPEND_END_TIME": "missing"},
])
def test_sz_partial_unrelated_and_malformed_events_are_not_extended(monkeypatch, tmp_path, changes):
    event = dict(EVENT, **changes)
    if event["SUSPEND_END_TIME"] == "missing":
        del event["SUSPEND_END_TIME"]
    receipt = _stage(monkeypatch, tmp_path, event=event)
    assert receipt["missing"] == {DAY: ["000656.SZ"]}
    assert len(receipt["sources"]) == 1


@pytest.mark.parametrize("changes", [
    {"code": "002382"}, {"marketTime": "2026-12-23 15:30:00"}, {"marketTime": DAY + " 14:55:00"},
    {"marketTime": "invalid"}, {"now": "0.41"}, {"open": "0.41"}, {"volume": 1},
    {"amount": 0.01}, {"amount": False}, {"picupdata": [[1]]}, {"volumeAhT": 2}, {"lastVolume": 50},
    {"amount": "missing"}, {"volume": "missing"}, {"now": "missing"},
])
def test_sz_failed_exchange_checks_do_not_discard_bounded_events(monkeypatch, tmp_path, changes):
    close = {k: v for k, v in dict(CLOSE, **changes).items() if v != "missing"}
    receipt = _stage(monkeypatch, tmp_path, close=close)
    assert receipt["missing"] == {DAY: ["000656.SZ"]}
    assert receipt["added"] == 1


def test_sz_exchange_errors_stay_pending(monkeypatch, tmp_path):
    receipt = _stage(monkeypatch, tmp_path, status="1")
    assert receipt["missing"] == {DAY: ["000656.SZ"]}
    receipt = _stage(monkeypatch, tmp_path, close=None)
    assert receipt["missing"] == {DAY: ["000656.SZ"]} and receipt["warnings"]
    assert receipt["sources"][-1]["status"] == "failed"
