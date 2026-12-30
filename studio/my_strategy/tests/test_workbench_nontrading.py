"""A missing quote alone is not evidence of suspension."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO

import pandas as pd
import pytest
import requests

from my_strategy.research_workbench import data_update, nontrading


DAYS = pd.DatetimeIndex(["2026-12-14", "2026-12-15"])


def _inputs():
    roster = pd.DataFrame(
        {"list_date": pd.Timestamp("2014-02-19"), "delist_date": pd.NaT},
        index=["002717.SZ", "002305.SZ", "603213.SH", "688496.SH", "688130.SH", "600180.SH"],
    )
    raw = pd.DataFrame({"stock": ["600180.SH", "002305.SZ", "688130.SH"],
                        "date": DAYS[[0, 1, 1]], "has_trade_price": 1})
    return roster, DAYS, raw


def _no_status(roster, days):
    return pd.DataFrame(columns=["stock", "date", "market_status"])


def test_staging_fetches_dated_status_only_once(monkeypatch, tmp_path):
    monkeypatch.setattr(nontrading, "_tail_status", _no_status)
    calls = []

    def get(url, params, **kwargs):
        calls.append(url)
        data = []
        if "commonSoaQuery" in url:
            assert params["startStopDate"] == params["endStopDate"]
            data = [
                dict(productCode="603213", controlType="TR", type="LXTP", startStopDate="20261204",
                     endStopDate="", stopTime=""),
                dict(productCode="688130", controlType="TR", type="LSTP", startStopDate="20261214",
                     endStopDate="20261214", stopTime="WH"),
                dict(productCode="600180", controlType="TR", type="LXTP", startStopDate="20261215",
                     endStopDate="", stopTime=""),
            ]
        elif "commonQuery" in url:
            data = [dict(A_STOCK_CODE="688496", LIST_DATE="20140219", DELIST_DATE="20261211", STATE_CODE="3")]
        elif "szse.cn" in url:
            stream = BytesIO()
            pd.DataFrame([{"证券代码": "002717", "上市日期": "2014-02-19",
                           "终止上市日期": "2026-12-14"}]).to_excel(stream, index=False)
            return _response(url, content=stream.getvalue())
        elif "eastmoney" in url:
            data = [{"SECUCODE": "002305.SZ", "SUSPEND_START_TIME": "2026-12-14 09:30:00",
                     "SUSPEND_END_TIME": "2026-12-14 15:00:00"}]
            return _response(url, payload={"result": {"data": data}})
        return _response(url, payload={"result": data})

    monkeypatch.setattr(requests, "get", get)
    receipt = nontrading.stage_status(tmp_path, *_inputs())
    assert receipt["added"] == 9 and not receipt["missing"] and not receipt["warnings"]
    path = tmp_path / "verified_nontrading.csv"
    before = sha256(path.read_bytes()).hexdigest()
    statuses = pd.read_csv(path).set_index(["date", "stock"])
    assert not statuses.index.has_duplicates
    assert statuses.loc[("2026-12-14", "002717.SZ"), "market_status"] == "delisted"
    assert statuses.loc[("2026-12-15", "603213.SH"), "market_status"] == "suspended"
    calls.clear()
    assert nontrading.stage_status(tmp_path, *_inputs())["added"] == 0
    assert not calls and sha256(path.read_bytes()).hexdigest() == before


def _response(url, *, payload=None, content=b""):
    from types import SimpleNamespace
    return SimpleNamespace(url=url, content=content, raise_for_status=lambda: None, json=lambda: payload)


def test_provider_failures_are_explicit_and_unknown_rows_never_excused(monkeypatch, tmp_path):
    monkeypatch.setattr(nontrading, "_tail_status", _no_status)

    def fail(*args, **kwargs):
        raise requests.Timeout("timeout")

    monkeypatch.setattr(requests, "get", fail)
    result = nontrading.stage_status(tmp_path, *_inputs())
    assert result["warnings"] and result["added"] == 0
    assert sum(map(len, result["missing"].values())) == 9
    assert not (tmp_path / "verified_nontrading.csv").exists()


def test_exchange_trading_day_excludes_partial_suspension_and_future_records():
    row = dict(productCode="688130", controlType="TR", type="LSTP", startStopDate="20261214",
               endStopDate="20261214", stopTime="WH")
    assert nontrading._sh_suspended(row, "20261214")
    assert not nontrading._sh_suspended(row, "20261215")
    assert not nontrading._sh_suspended(row, "20261211")
    assert not nontrading._sh_suspended(dict(row, stopTime="AM"), "20261214")
    assert not nontrading._sh_suspended(dict(row, controlType="GB"), "20261214")
    start = {"SUSPEND_START_TIME": "2026-12-14 09:30:00", "SUSPEND_END_TIME": None}
    assert nontrading._sz_suspended(start, "2026-12-14")
    assert not nontrading._sz_suspended(start, "2026-12-15")
    assert not nontrading._sz_suspended(dict(start, SUSPEND_END_TIME="2026-12-14 10:30:00"), "2026-12-14")


def test_dated_evidence_never_overrides_traded_rows(monkeypatch, tmp_path):
    monkeypatch.setattr(nontrading, "_tail_status", _no_status)
    path = tmp_path / "verified_nontrading.csv"
    path.write_text("stock,date,market_status,source,source_url,published_date\n"
                    "600180.SH,2026-12-14,suspended,issuer,https://example.org,2026-12-14\n")
    with pytest.raises(ValueError, match="冲突"):
        nontrading.stage_status(tmp_path, *_inputs())
    path.write_text("stock,date,market_status,source,source_url,published_date\n"
                    "002305.SZ,2026-12-14,suspended,issuer,https://example.org,2026-12-15\n")
    with pytest.raises(ValueError, match="无效"):
        nontrading.stage_status(tmp_path, *_inputs())


def test_repair_skips_prior_verified_suspensions_without_carrying_target(monkeypatch):
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    calls = []
    monkeypatch.setattr(data_update, "_confirmed_nontrading", lambda day: {"002305.SZ": "notice"})
    updater = SimpleNamespace(update_one=lambda stock, **kw: calls.append(stock) or {"status": "failed"})
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("create table securities (stock text, raw_rows int)")
        db.executemany("insert into securities values (?,1)", [("002305.SZ",), ("600180.SH",)])
        db.execute("create table stock_daily_normalized (stock text, date text)")
        db.executemany("insert into stock_daily_normalized values (?,?)",
                       [("002305.SZ", "2026-12-15"), ("600180.SH", "2026-12-11"), ("999999.SZ", "2026-12-14")])
        monkeypatch.setattr(data_update, "incomplete_sessions_from_counts",
                            lambda *args, **kw: [{"date": "2026-12-14", "stocks": 1, "expected": 2}])
        data_update._repair_incomplete(db, updater, "2026-12-15", target_nontrading={"600180.SH"})
        assert calls == ["600180.SH"]
