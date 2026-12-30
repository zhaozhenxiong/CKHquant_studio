"""NO network, production or warehouse writes. All receipts are synthetic fixtures."""

import json
import socket
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.research_workbench import v3_history_collect as h

STOCK = "000088.SZ"
DAY = "2026-06-04"
TRADE = [DAY, "sz.000088", "10", "11", "9", "10", "500", "5000", "3", "1"]
STOP = ["2026-06-05", "sz.000088", "10", "10", "10", "10", "", "", "3", "0"]


@pytest.fixture
def pack(tmp_path):
    cache = tmp_path / "cache"
    stage = tmp_path / "stage"
    (cache / "stocks").mkdir(parents=True)
    stage.mkdir()
    rows = pd.DataFrame(
        [[STOCK, day, 10, 11, 9, 10, 500, 5000, h.SOURCE] for day in ["2026-06-02", "2026-06-03"]],
        columns=[*h.KEYS, *h.VALUES, "source"],
    )
    rows.to_csv(cache / "stocks" / f"{STOCK}.csv", index=False)
    info = {"adjustflag": 3, "units": {"volume": "shares", "amount": "CNY"}}
    for index, kind in enumerate(["reference", "quarantine"]):
        path = cache / (kind + ".parquet")
        rows.iloc[[index]].drop(columns=["source", "amount"]).to_parquet(path)
        info[kind] = {"path": path.name, "sha256": h._sha(path)}
    h._write(cache / h.MANIFEST, info)
    gaps = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-06-02", "2026-06-03", DAY, "2026-06-05", "2026-06-08"]),
            "stock": STOCK,
            "reason": ["price", "price", "invalid", "no_raw", "no_raw"],
        }
    )
    h._write(stage / "gaps.parquet", gaps)
    return stage, cache


def receipt(stage, rows, start=DAY):
    end = "2026-06-08"
    path = stage / "quotes" / "raw" / f"{STOCK}_{start}_{end}.json.gz"
    obj = {"stock": STOCK, "start": start, "end": end, "fields": h.FIELDS, "source": h.SOURCE, "rows": rows}
    h._write(path, obj)
    h._write(path.with_suffix(".sha.json"), {"sha256": h._sha(path), "rows": len(rows)})
    return path


def test_archive_network_and_explicit_status(pack):
    stage, cache = pack
    receipt(stage, [TRADE, STOP])
    result = h.publish(stage, cache)
    dest = stage / "quotes"
    assert (result["quotes"], result["status"], result["missing"]) == (3, 1, 1)
    for name, digest in result["sha256"].items():
        assert h._sha(dest / name) == digest
    quotes = pd.read_parquet(dest / "quotes.parquet")
    assert quotes.columns.tolist() == [*h.KEYS, *h.VALUES, "source"]
    assert quotes.source.eq(h.SOURCE).all()
    assert quotes.volume.sum() == 1500 and quotes.amount.sum() == 15000
    status = pd.read_parquet(dest / "status.parquet")
    assert status.date.tolist() == [pd.Timestamp("2026-06-05")]
    assert status.tradestatus.tolist() == [0]
    assert pd.read_parquet(dest / "provenance.parquet").archived.tolist() == [
        "reference",
        "quarantine",
        "network",
        "not_traded",
        "missing",
    ]
    assert pd.read_parquet(dest / "missing.parquet").date.tolist() == [pd.Timestamp("2026-06-08")]


def test_reject_bad_unit_ohlc_and_conflicting_duplicate(pack):
    stage, cache = pack
    bad = [*TRADE]
    bad[7] = "500000"
    invalid = ["2026-06-05", *TRADE[1:]]
    invalid[3] = "7"
    conflict = ["2026-06-03", *TRADE[1:]]
    conflict[2] = "10.1"
    receipt(stage, [bad, invalid, conflict], start="2026-06-03")
    report = h.publish(stage, cache)
    assert report["rejected_rows"] == 4
    assert (report["quotes"], report["status"], report["missing"]) == (1, 0, 4)


def test_incomplete_receipt_missing_and_corrupt_receipt_blocks(pack):
    stage, cache = pack
    path = receipt(stage, [TRADE])
    path.with_suffix(".sha.json").unlink()
    assert h.publish(stage, cache)["quotes"] == 2
    path = receipt(stage, [TRADE])
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="回执校验"):
        h.publish(stage, cache)


@pytest.mark.parametrize("index,value", [(0, "2026-06-03"), (1, "sh.000088"), (8, "2"), (9, "")])
def test_invalid_instrument_window_or_adjustment(pack, index, value):
    stage, cache = pack
    bad = TRADE.copy()
    bad[index] = value
    receipt(stage, [bad])
    with pytest.raises(ValueError, match="未复权"):
        h.publish(stage, cache)


def test_invalid_local_identity_and_cache_digest(pack):
    stage, cache = pack
    path = cache / "stocks" / f"{STOCK}.csv"
    path.write_text(path.read_text().replace(h.SOURCE, "sina"))
    with pytest.raises(ValueError, match="身份"):
        h.publish(stage, cache)
    (cache / "quarantine.parquet").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="清单校验"):
        h.publish(stage, cache)


def test_ambiguous_or_non_session_gap(pack):
    stage, cache = pack
    gaps = h._gaps(stage)
    h._write(stage / "gaps.parquet", pd.concat([gaps, gaps]))
    with pytest.raises(ValueError, match="清单"):
        h.publish(stage, cache)
    gaps.loc[1, "date"] += pd.Timedelta(hours=1)
    h._write(stage / "gaps.parquet", gaps)
    with pytest.raises(ValueError, match="清单"):
        h.publish(stage, cache)


def test_refusal_stops_and_checked_receipt_is_not_requeried(pack, monkeypatch):
    stage, cache = pack
    actions = []

    def query(code, fields, **args):
        assert code == "sz.000088" and fields == h.FIELDS
        assert args == {"start_date": DAY, "end_date": "2026-06-08", "frequency": "d", "adjustflag": "3"}
        actions.append("query")
        return SimpleNamespace(error_code="10001011", error_msg="refused")

    def login():
        actions.append("login")
        return SimpleNamespace(error_code="0")

    mock = SimpleNamespace(login=login, logout=lambda: actions.append("logout"), query_history_k_data_plus=query)
    monkeypatch.setitem(sys.modules, "baostock", mock)
    timeout = socket.getdefaulttimeout()
    with pytest.raises(RuntimeError, match="refused"):
        h.fetch(stage, cache)
    assert socket.getdefaulttimeout() == timeout
    stop = next((stage / "quotes").glob("stop-*.json"))
    assert "refused" in json.loads(stop.read_text())["reason"]
    receipt(stage, [TRADE, STOP])
    with pytest.raises(RuntimeError, match="10001011"):
        h.fetch(stage, cache)
    assert actions == ["login", "query", "logout"]


def test_no_local_or_remote_bar_is_missing_not_a_suspension(pack):
    stage, cache = pack
    gaps = h._gaps(stage)
    h._write(stage / "gaps.parquet", gaps.iloc[-1:])
    result = h.publish(stage, cache)
    assert (result["quotes"], result["status"], result["missing"]) == (0, 0, 1)
    assert result["complete"] is False


def test_reject_contradictory_suspension_or_duplicate_daily_bar(pack):
    stage, cache = pack
    receipt(stage, [[*TRADE[:-1], "0"]])
    with pytest.raises(ValueError, match="非交易状态"):
        h.publish(stage, cache)
    receipt(stage, [TRADE, TRADE])
    with pytest.raises(ValueError, match="身份异常"):
        h.publish(stage, cache)


def test_same_archive_price_and_live_receipt_are_only_one_source(pack):
    stage, cache = pack
    receipt(stage, [["2026-06-02", *TRADE[1:]], TRADE, STOP], start="2026-06-02")
    report = h.publish(stage, cache)
    assert report["rejected_rows"] == 0
    assert report["quotes"] == 3
    assert report["status"] == 1
    assert report["missing"] == 1


def test_stale_previously_accepted_quote_and_conflicting_status_are_both_excluded(pack):
    stage, cache = pack
    receipt(stage, [["2026-06-02", *STOP[1:]]], start="2026-06-02")
    result = h.publish(stage, cache)
    assert (result["quotes"], result["status"], result["missing"]) == (1, 0, 4)


def test_network_timeout_retries_after_logout_with_one_connection(pack, monkeypatch):
    stage, cache = pack
    actions = []

    def query(*args, **kwargs):
        if actions.count("login") == 1:
            return SimpleNamespace(error_code="10002007", error_msg="network")
        return SimpleNamespace(error_code="0", next=lambda: False)

    def login():
        actions.append("login")
        return SimpleNamespace(error_code="0")

    stub = SimpleNamespace(login=login, logout=lambda: actions.append("logout"), query_history_k_data_plus=query)
    monkeypatch.setitem(sys.modules, "baostock", stub)
    monkeypatch.setattr(h.time, "sleep", actions.append)
    h.fetch(stage, cache)
    assert actions == ["login", "logout", 10, "login", h.INTERVAL, "logout"]
    assert len(list((stage / "quotes").glob("stop-*.json"))) == 1
    result = h.publish(stage, cache)
    assert result["downloaded"] == 1
    assert result["status"] == 0 and result["missing"] == 3
    h.fetch(stage, cache)
    assert actions == ["login", "logout", 10, "login", h.INTERVAL, "logout"]


def test_repeated_timeout_is_deferred_without_blocking_other_symbols(pack, monkeypatch):
    stage, cache = pack
    gaps = h._gaps(stage)
    h._write(
        stage / "gaps.parquet",
        pd.concat([gaps, gaps.iloc[[-1]].assign(stock="600888.SH")], ignore_index=True),
    )
    actions = []

    def query(code, *args, **kwargs):
        actions.append(code)
        if code == "sz.000088":
            return SimpleNamespace(error_code="10002008", error_msg="network")
        return SimpleNamespace(error_code="0", next=lambda: False)

    stub = SimpleNamespace(
        login=lambda: SimpleNamespace(error_code="0"), logout=lambda: None, query_history_k_data_plus=query
    )
    monkeypatch.setitem(sys.modules, "baostock", stub)
    monkeypatch.setattr(h.time, "sleep", lambda delay: None)
    with pytest.raises(RuntimeError, match="000088.SZ"):
        h.fetch(stage, cache)
    assert actions == ["sz.000088", "sz.000088", "sh.600888"]
    assert len(list((stage / "quotes").glob("stop-*.json"))) == 2
    assert len(list((stage / "quotes" / "raw").glob("600888.SH*.json.gz"))) == 1
