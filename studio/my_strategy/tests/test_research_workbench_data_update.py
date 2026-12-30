from contextlib import nullcontext
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.data_manager import external_market
from my_strategy.data_manager.downloader import DataDownloader, DownloadResult
from my_strategy.data_manager.external_market import DEFAULT_TRAINING_BENCHMARK, ExternalMarketCache, ExternalRefreshResult
from my_strategy.data_manager.updater import DailyUpdater
from my_strategy.research_workbench import data_update, market_update


@pytest.mark.parametrize("locked_attempts", [1, 6])
def test_market_receipt_survives_windows_reader_lock(tmp_path, monkeypatch, locked_attempts):
    from my_strategy.research_workbench import runner

    path = tmp_path / "market.json"
    data_update._write_result(path, {"phase": "validation"})
    previous = path.read_bytes()
    publish = Path.replace
    attempts = []

    def replace(temp, destination):
        assert path.read_bytes() == previous
        attempts.append(temp)
        if len(attempts) <= locked_attempts:
            error = PermissionError("receipt open for reading")
            error.winerror = 5
            raise error
        return publish(temp, destination)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(runner, "sleep", lambda _: None)
    if locked_attempts == 6:
        with pytest.raises(PermissionError):
            data_update._write_result(path, {"phase": "raw_ready"})
        assert path.read_bytes() == previous and len(attempts) == 6
    else:
        data_update._write_result(path, {"phase": "raw_ready"})
        assert json.loads(path.read_text(encoding="utf-8"))["phase"] == "raw_ready" and len(attempts) == 2
    assert list(tmp_path.iterdir()) == [path]


def _calendar(path: Path):
    path.write_text(
        "date,is_trading_day\n"
        "2026-11-20,1\n2026-11-21,0\n2026-11-22,0\n2026-11-23,1\n2026-11-24,1\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("moment,expected", [
    ("2026-11-24T09:30:00+08:00", "2026-11-23"),
    ("2026-11-24T15:59:59+08:00", "2026-11-23"),
    ("2026-11-24T16:00:00+08:00", "2026-11-24"),
    ("2026-11-22T18:00:00+08:00", "2026-11-20"),
])
def test_latest_complete_session_uses_verified_close(tmp_path, moment, expected):
    calendar = _calendar(tmp_path / "calendar.csv")
    assert data_update.latest_complete_session(
        datetime.fromisoformat(moment), calendar_path=calendar, update_after_hour=16,
    ) == expected


@pytest.mark.parametrize("moment,expected", [
    ("2026-11-24T06:59:59Z", "2026-11-23"),
    ("2026-11-24T07:00:00Z", "2026-11-24"),
    ("2026-11-24T07:05:00Z", "2026-11-24"),
    ("2026-11-22T07:05:00Z", "2026-11-20"),
])
def test_configured_close_uses_fifteen_in_shanghai(tmp_path, moment, expected):
    assert data_update.configured_update_after_hour() == 15
    assert data_update.latest_complete_session(
        datetime.fromisoformat(moment), calendar_path=_calendar(tmp_path / "calendar.csv"),
    ) == expected


@pytest.mark.parametrize("moment,target", [
    ("2026-11-23T14:59:59+08:00", "2026-11-23"),
    ("2026-11-20T15:00:00+08:00", "2026-11-23"),
    ("2026-11-22T15:00:00+08:00", "2026-11-22"),
])
def test_unified_update_rejects_preclose_future_or_closed_target_before_writes(tmp_path, monkeypatch, moment, target):
    original = data_update.latest_complete_session
    original_calendar = data_update.trading_sessions
    path = _calendar(tmp_path / "calendar.csv")
    monkeypatch.setattr(data_update, "trading_sessions", lambda _=None: original_calendar(path))
    monkeypatch.setattr(data_update, "latest_complete_session",
                        lambda **options: original(datetime.fromisoformat(moment), **options))
    monkeypatch.setattr(market_update, "raw_db_path", lambda: pytest.fail("invalid target opened the warehouse"))
    with pytest.raises(ValueError, match="不是已收盘"):
        market_update._run_locked("guard", target, tmp_path / "result.json", cache=None, config=None,
                                  origin="scheduled", verbose=False, stock_update_id=None)
    assert not (tmp_path / "result.json").exists()


def test_latest_complete_session_rejects_bad_calendar(tmp_path):
    calendar = tmp_path / "calendar.csv"
    calendar.write_text("date,is_trading_day\n2026-11-23,1\n2026-11-23,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="重复"):
        data_update.latest_complete_session(
            datetime.fromisoformat("2026-11-24T10:00:00+08:00"),
            calendar_path=calendar,
            update_after_hour=16,
        )


def test_validate_target_checks_ohlc_and_duplicate_keys():
    connection = sqlite3.connect(":memory:")
    connection.execute(
        """CREATE TABLE stock_daily_normalized (
               stock TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL,
               volume REAL, has_trade_price INTEGER
           )"""
    )
    valid = ("000001.SZ", "2026-11-23", 10, 11, 9, 10.5, 1000, 1)
    connection.execute("INSERT INTO stock_daily_normalized VALUES (?,?,?,?,?,?,?,?)", valid)
    assert data_update._validate_target(connection, "2026-11-23") == {
        "target_rows": 1, "target_trade_rows": 1, "invalid_trade_rows": 0,
        "duplicate_stock_dates": 0, "passed": True,
    }
    connection.execute(
        "INSERT INTO stock_daily_normalized VALUES (?,?,?,?,?,?,?,?)",
        ("000002.SZ", "2026-11-23", 12, 11, 9, 10.5, 1000, 1),
    )
    connection.execute("INSERT INTO stock_daily_normalized VALUES (?,?,?,?,?,?,?,?)", valid)
    validation = data_update._validate_target(connection, "2026-11-23")
    assert validation["invalid_trade_rows"] == 1
    assert validation["duplicate_stock_dates"] == 1
    assert validation["passed"] is False
    connection.close()


def _run_worker(tmp_path, monkeypatch, report, after, validation=None, staged_skips=None):
    markets = iter(({"latest_date": "2026-11-20", "data_start": "2020-01-01", "total_stocks": 2, "latest_stocks": 2}, after))
    monkeypatch.setattr(data_update, "_connection", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(data_update, "_market", lambda _connection: next(markets))
    monkeypatch.setattr(data_update, "_validate_target", lambda _connection, _target: validation or {
        "target_rows": 2, "target_trade_rows": 1, "invalid_trade_rows": 0,
        "duplicate_stock_dates": 0, "passed": True,
    })
    calls = []

    class Updater:
        def __init__(self, config):
            calls.append(("config", config))

        def update_pool(self, *, mode, end_date, progress):
            calls.append(("update", mode, end_date))
            if staged_skips:
                assert set(staged_skips) <= self.confirmed_nontrading.keys()
            for index, row in enumerate(report.to_dict("records"), 1):
                progress(index, len(report), row)
            return report

    monkeypatch.setattr(data_update, "DailyUpdater", Updater)
    monkeypatch.setattr(data_update, "load_data_config", lambda: {"update": {}})
    monkeypatch.setattr(data_update, "_incomplete_sessions", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(data_update, "_repair_incomplete", lambda *_args, **_kwargs: [])

    class Access:
        def record_data_update(self, **kwargs):
            calls.append(("record", kwargs["update_id"], kwargs["end_date"]))
            statuses = report["status"]
            return {
                "update_id": kwargs["update_id"], "total": len(report),
                "success": int(statuses.eq("success").sum()),
                "failed": int(statuses.eq("failed").sum()), "skipped": 0,
                "storage_mode": "db", "raw_db_path": "fixture.db",
            }

    monkeypatch.setattr(data_update, "get_data_access", lambda: Access())
    result_path = tmp_path / "update.result.json"
    result = data_update.run_update("update-fixture", "2026-11-23", result_path, staged_skips=staged_skips)
    assert json.loads(result_path.read_text(encoding="utf-8"))["job_id"] == "update-fixture"
    assert ("update", "db", "2026-11-23") in calls
    assert ("record", "update-fixture", "2026-11-23") in calls
    return result


def test_skipped_downloads_remain_unpublished_and_raw_failures_identify_the_source(tmp_path, monkeypatch):
    monkeypatch.setattr(data_update, "_confirmed_nontrading", lambda _: {})
    report = pd.DataFrame([
        {"code": "000001.SZ", "status": "success", "last_date": "2026-11-23", "source": "local_cache"},
        {"code": "000002.SZ", "status": "skipped", "last_date": "2026-11-20", "source": "verified_nontrading"},
    ])
    after = {"latest_date": "2026-11-23", "total_stocks": 2, "latest_stocks": 1}
    result = _run_worker(tmp_path, monkeypatch, report, after, staged_skips={"000002.SZ": "暂存"})
    assert report.loc[1, "source"] == "staged_nontrading"
    assert result["status"] == "partial"
    assert result["summary"]["verified_no_trade"] == 0 and result["summary"]["staged_no_trade"] == 1
    report.loc[1, ["status", "error_msg"]] = ["failed", "tencent: Read timed out | fallback: empty"]
    result = _run_worker(tmp_path, monkeypatch, report, after)
    assert result["download_errors"] == {"000002.SZ": "腾讯请求超时"}
    assert data_update._failure_reason("tencent: 5 秒内未返回 | akshare: empty") == "腾讯请求超时"


def test_worker_distinguishes_complete_partial_and_failed(tmp_path, monkeypatch):
    complete_report = pd.DataFrame([
        {"code": "000001.SZ", "status": "success", "last_date": "2026-11-23", "error_msg": ""},
        {"code": "000002.SZ", "status": "success", "last_date": "2026-11-23", "error_msg": ""},
    ])
    after = {"latest_date": "2026-11-23", "data_start": "2020-01-01", "total_stocks": 2, "latest_stocks": 2}
    complete = _run_worker(tmp_path, monkeypatch, complete_report, after)
    assert complete["status"] == "completed"
    assert complete["summary"]["target_success"] == 2

    partial_report = complete_report.copy()
    partial_report.loc[1, ["status", "last_date", "error_msg"]] = ["failed", "", "provider unavailable"]
    partial = _run_worker(tmp_path, monkeypatch, partial_report, after)
    assert partial["status"] == "partial"
    assert partial["summary"]["target_success"] == 1
    assert "provider unavailable" in partial["failure_examples"][0]

    stale_report = complete_report.copy()
    stale_report.loc[1, "last_date"] = "2026-11-20"
    stale = _run_worker(tmp_path, monkeypatch, stale_report, after)
    assert stale["status"] == "partial"
    assert stale["summary"]["failed"] == 0
    assert stale["summary"]["target_success"] == 1

    failed = _run_worker(tmp_path, monkeypatch, partial_report, {**after, "latest_date": "2026-11-20"})
    assert failed["status"] == "failed"


def test_training_benchmark_is_append_only_and_idempotent(tmp_path):
    cache = ExternalMarketCache({"data_root": str(tmp_path)})
    item = DEFAULT_TRAINING_BENCHMARK
    old = pd.DataFrame({
        "date": [pd.Timestamp("2026-11-20")], "open": [4000.0], "high": [4010.0],
        "low": [3990.0], "close": [4005.0],
    })
    cache.save(item, old, "tencent_cn_index")
    path = cache.path_for("csi300")
    before = pd.read_parquet(path)
    before.loc[0, "available_at"] = "2026-11-20T15:01:02+08:00"
    before.to_parquet(path, index=False)
    before = pd.read_parquet(path)
    downloaded = pd.DataFrame({
        "date": ["2026-11-20", "2026-11-23"], "open": [9999.0, 4010.0],
        "high": [9999.0, 4020.0], "low": [9999.0, 4000.0], "close": [9999.0, 4015.0],
    })
    first = cache.append_training_benchmark(downloaded, "eastmoney_cn_index")
    assert len(first) == 2
    pd.testing.assert_frame_equal(pd.read_parquet(path).iloc[[0]].reset_index(drop=True), before)
    stamp = path.stat().st_mtime_ns
    second = cache.append_training_benchmark(downloaded, "eastmoney_cn_index")
    assert len(second) == 2 and path.stat().st_mtime_ns == stamp
    stored = pd.read_parquet(path)
    assert stored["source"].tolist() == ["tencent_cn_index", "eastmoney_cn_index"]
    assert stored.iloc[0]["close"] == 4005.0


def test_training_benchmark_waits_for_its_close_time(tmp_path, monkeypatch):
    cache = ExternalMarketCache({"data_root": str(tmp_path)})
    frame = pd.DataFrame({
        "date": ["2026-11-27", "2026-11-30", "2026-12-01"],
        "open": [4000.0, 4010.0, 4075.4], "high": [4005.0, 4015.0, 4080.0],
        "low": [3995.0, 4005.0, 4070.0], "close": [4002.0, 4012.0, 4076.95],
    })
    monkeypatch.setattr(external_market, "_now", lambda: pd.Timestamp("2026-12-01T14:40:00+08:00"))
    before_close = cache.append_training_benchmark(frame, "eastmoney_cn_index")
    assert pd.to_datetime(before_close["date"]).dt.strftime("%Y-%m-%d").tolist() == ["2026-11-27", "2026-11-30"]
    monkeypatch.setattr(external_market, "_now", lambda: pd.Timestamp("2026-12-01T15:00:01+08:00"))
    after_close = cache.append_training_benchmark(frame, "eastmoney_cn_index")
    assert pd.to_datetime(after_close["date"]).dt.strftime("%Y-%m-%d").tolist() == ["2026-11-27", "2026-11-30", "2026-12-01"]
    assert after_close["available_at"].tolist()[-1] == "2026-12-01T15:00:00+08:00"


def _market_update_fixture(tmp_path, monkeypatch, *, append_benchmark):
    tmp_path.mkdir(parents=True, exist_ok=True)
    raw = tmp_path / "khquant_raw.db"
    with sqlite3.connect(raw) as connection:
        connection.execute("CREATE TABLE stock_daily_normalized (stock TEXT, date TEXT, has_trade_price INTEGER)")
        connection.execute("INSERT INTO stock_daily_normalized VALUES ('000001.SZ', '2026-11-20', 1)")
    cache = ExternalMarketCache({"data_root": str(tmp_path / "data")})
    cache.save(DEFAULT_TRAINING_BENCHMARK, pd.DataFrame({
        "date": [pd.Timestamp("2026-11-20")], "open": [4000.0], "high": [4010.0],
        "low": [3990.0], "close": [4005.0],
    }), "tencent_cn_index")

    def stocks(job_id, end_date, result_path, *, on_progress, **_kwargs):
        on_progress({"processed": 1, "total": 1, "last_code": "000001.SZ", "last_status": "success"})
        with sqlite3.connect(raw) as connection:
            connection.execute("INSERT INTO stock_daily_normalized VALUES ('000001.SZ', ?, 1)", (end_date,))
        result = {"job_id": job_id, "status": "completed", "target_date": end_date,
                  "message": "fixture completed",
                  "before": {"latest_date": "2026-11-20"}, "after": {"latest_date": end_date}}
        data_update._write_result(result_path, result)
        return result

    def benchmark(benchmark=None):
        if append_benchmark:
            cache.append_training_benchmark(pd.DataFrame({
                "date": ["2026-11-23"], "open": [4010.0], "high": [4020.0],
                "low": [4000.0], "close": [4015.0],
            }), "eastmoney_cn_index")
        return ExternalRefreshResult("csi300", "000300.SH", "success", 2)

    monkeypatch.setattr(data_update, "run_update", stocks)
    monkeypatch.setattr(data_update, "trading_sessions", lambda *_args: pd.to_datetime(["2026-11-20", "2026-11-23"]))
    monkeypatch.setattr(ExternalMarketCache, "refresh_training_benchmark", benchmark)
    monkeypatch.setattr(market_update, "raw_db_path", lambda: raw)
    monkeypatch.setattr(market_update, "input_revision", lambda: {"fixture": len(pd.read_parquet(cache.path_for("csi300")))})
    monkeypatch.setattr(market_update, "_refresh_market", lambda day: {"status": "completed", "date": day})
    return cache


def test_unified_update_validates_every_new_stock_session(tmp_path, monkeypatch):
    cache = _market_update_fixture(tmp_path, monkeypatch, append_benchmark=False)
    result_path = tmp_path / "market.result.json"
    with pytest.raises(ValueError, match="2026-11-23.*沪深300"):
        market_update.run_market_update("market-fixture", "2026-11-23", result_path, cache=cache)
    report = json.loads(result_path.read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["coverage"]["missing_benchmark_sessions"] == ["2026-11-23"]

    monkeypatch.undo()
    cache = _market_update_fixture(tmp_path / "ok", monkeypatch, append_benchmark=True)
    result_path = tmp_path / "ok.result.json"
    result = market_update.run_market_update("market-fixture", "2026-11-23", result_path, cache=cache)
    assert result["status"] == "completed"
    assert result["coverage"] == {
        "target_date": "2026-11-23", "missing_stock_sessions": [], "error": "",
        "stock_sessions": ["2026-11-20", "2026-11-23"],
        "missing_benchmark_sessions": [], "incomplete_sessions": [], "passed": True,
        "invalid_benchmark_update_sessions": [], "unverified_benchmark_update_sessions": [],
    }
    assert result["local_tail_inputs"] == {"fixture": 2}
    shared_path = cache.metadata_dir / "market_updates" / "market-fixture.json"
    assert json.loads(shared_path.read_text(encoding="utf-8")) == result
    with pytest.raises(FileExistsError, match="market-fixture"):
        market_update.run_market_update("market-fixture", "2026-11-23", cache=cache)


def _benchmark_bar(day: str, *, close: float = 4005.0) -> pd.DataFrame:
    return pd.DataFrame({"date": [pd.Timestamp(day)], "open": 4000.0, "high": 4020.0,
                         "low": 3990.0, "close": close})


def test_unified_update_prejournals_and_repairs_only_the_proven_preclose_row(tmp_path, monkeypatch):
    cache = _market_update_fixture(tmp_path, monkeypatch, append_benchmark=True)
    path = cache.path_for("csi300")
    stale = pd.read_parquet(path)
    stale.loc[0, "updated_at"] = "2026-11-20T14:42:00+08:00"
    legacy = stale.assign(date=pd.Timestamp("2026-11-19"), available_at="2026-11-19T15:00:00+08:00", updated_at=None)
    original = pd.concat([legacy, stale], ignore_index=True)
    original.to_parquet(path, index=False)
    original = pd.read_parquet(path)
    archive = tmp_path / "frozen-csi300.parquet"
    archive.write_bytes(path.read_bytes())
    archive_before = archive.read_bytes()
    monkeypatch.setattr(external_market, "_now", lambda: pd.Timestamp("2026-11-24T16:00:00+08:00"))
    fixed = _benchmark_bar("2026-11-20", close=4010.0)
    monkeypatch.setattr(external_market, "download_eastmoney_history", lambda secid: fixed if secid == "1.000300" else None)
    monkeypatch.setattr(external_market, "download_tencent_index_history", lambda symbol, **_bounds: fixed if symbol == "000300.SH" else None)
    manifest = cache.metadata_dir / "market_updates" / "audited-repair.json"
    atomic_write = external_market._atomic_write_parquet

    def verify_evidence(frame, destination):
        row = frame.loc[frame["date"].eq(pd.Timestamp("2026-11-20"))].iloc[0]
        if row["close"] == 4010.0:
            documented = json.loads(manifest.read_text(encoding="utf-8"))["benchmark_repairs"]
            assert documented["status"] == "prepared"
            change, = documented["rows"]
            assert change["old"] == {**stale.iloc[0][external_market.OHLC].to_dict(), "source": "tencent_cn_index",
                                     "available_at": "2026-11-20T15:00:00+08:00", "updated_at": "2026-11-20T14:42:00+08:00"}
            assert change["new"]["close"] == 4010.0
            assert change["verified_by"] == ["eastmoney_cn_index", "tencent_cn_index_ohlc_v2"]
        atomic_write(frame, destination)

    monkeypatch.setattr(external_market, "_atomic_write_parquet", verify_evidence)
    result = market_update.run_market_update("audited-repair", "2026-11-23", cache=cache)
    assert result["status"] == "completed" and result["coverage"]["passed"]
    assert result["benchmark_repairs"]["status"] == "applied"
    repaired = pd.read_parquet(path)
    pd.testing.assert_frame_equal(repaired.iloc[[0]], original.iloc[[0]])
    assert repaired.loc[1, "close"] == 4010.0
    assert archive.read_bytes() == archive_before


@pytest.mark.parametrize("outcome", ["fallback", "disagree", "audit_failure"])
def test_preclose_repair_requires_source_and_durable_evidence(tmp_path, monkeypatch, outcome):
    cache = ExternalMarketCache({"data_root": str(tmp_path)})
    path = cache.path_for("csi300")
    day = "2026-11-20"
    _benchmark_bar(day).assign(instrument="csi300", source="old", available_at=day + "T15:00:00+08:00",
                               updated_at=day + "T14:00:00+08:00").to_parquet(path, index=False)
    original = path.read_bytes()
    monkeypatch.setattr(external_market, "_now", lambda: pd.Timestamp("2026-11-24T16:00:00+08:00"))

    def eastmoney(secid):
        if outcome == "fallback":
            raise OSError("primary unavailable")
        return _benchmark_bar(day, close=4010.0)

    def tencent(symbol, **_bounds):
        return _benchmark_bar(day, close=4015.0 if outcome == "disagree" else 4010.0)

    def audit(plan):
        if outcome == "audit_failure":
            raise OSError("audit unavailable")
        assert outcome == "fallback" and plan["status"] == "prepared"
        assert plan["sources"][0] == {"source": "eastmoney_cn_index", "status": "failed", "accepted_dates": [], "error": "OSError"}

    monkeypatch.setattr(external_market, "download_eastmoney_history", eastmoney)
    monkeypatch.setattr(external_market, "download_tencent_index_history", tencent)
    if outcome == "audit_failure":
        with pytest.raises(OSError, match="audit unavailable"):
            cache.repair_preclose_training_benchmark([day], before_write=audit)
        assert path.read_bytes() == original
    else:
        result = cache.repair_preclose_training_benchmark([day], before_write=audit)
        if outcome == "disagree":
            assert result["status"] == "blocked" and result["blocked"] == [{"date": day, "reason": "source_disagreement"}]
            assert path.read_bytes() == original
        else:
            assert result["status"] == "applied" and result["rows"][0]["new"]["source"] == "tencent_cn_index_ohlc_v2"
            assert pd.read_parquet(path).loc[0, "close"] == 4010.0


def test_unified_update_rejects_a_short_latest_session(tmp_path, monkeypatch):
    raw = tmp_path / "khquant_raw.db"
    with sqlite3.connect(raw) as connection:
        connection.execute("CREATE TABLE stock_daily_normalized (stock TEXT, date TEXT, has_trade_price INTEGER)")
        for day, stocks in (("2026-11-18", 3), ("2026-11-19", 3), ("2026-11-20", 3), ("2026-11-23", 1)):
            connection.executemany(
                "INSERT INTO stock_daily_normalized VALUES (?,?,1)",
                [(f"{index:06d}.SZ", day) for index in range(stocks)],
            )
    cache = ExternalMarketCache({"data_root": str(tmp_path / "data")})
    cache.save(DEFAULT_TRAINING_BENCHMARK, pd.DataFrame({
        "date": pd.to_datetime(["2026-11-18", "2026-11-19", "2026-11-20", "2026-11-23"]),
        "open": 4000.0, "high": 4010.0, "low": 3990.0, "close": 4005.0,
    }), "tencent_cn_index")
    monkeypatch.setattr(market_update, "raw_db_path", lambda: raw)
    with pytest.raises(ValueError, match="2026-11-23.*低于"):
        market_update._coverage(cache, "2026-11-23", pd.to_datetime(["2026-11-18", "2026-11-19", "2026-11-20", "2026-11-23"]))


def test_market_coverage_locks_to_calendar_and_rejects_preclose_benchmark(tmp_path, monkeypatch):
    dates = ["2026-11-19", "2026-11-20", "2026-11-23"]
    monkeypatch.setattr(market_update, "_stock_sessions", lambda _end: [(dates[0], 100), (dates[-1], 0)])
    cache = ExternalMarketCache({"data_root": str(tmp_path / "data")})
    benchmark = pd.DataFrame({
        "date": pd.to_datetime(dates), "open": 4000.0, "high": 4010.0, "low": 3990.0, "close": 4005.0,
        "available_at": ["2026-11-19T15:00:00+08:00", "2026-11-20T15:00:00+08:00", "2026-11-23T14:59:00+08:00"],
    })
    benchmark.to_parquet(cache.path_for("csi300"), index=False)
    with pytest.raises(market_update.CoverageError) as failure:
        market_update._coverage(cache, dates[-1], pd.to_datetime(dates))
    assert failure.value.coverage["missing_stock_sessions"] == dates[1:]
    assert failure.value.coverage["missing_benchmark_sessions"] == [dates[-1]]
    assert failure.value.coverage["unverified_benchmark_update_sessions"] == dates[:2]
    assert not failure.value.coverage["passed"]


@pytest.mark.parametrize("updated_at", ["2026-11-23T14:59:59+08:00", "2026-11-23 14:59:59", "2099-11-23T15:00:00+08:00"])
def test_benchmark_rejects_invalid_ingestion_time(tmp_path, monkeypatch, updated_at):
    target = "2026-11-23"
    monkeypatch.setattr(market_update, "_stock_sessions", lambda _end: [(target, 100)])
    cache = ExternalMarketCache({"data_root": str(tmp_path / "data")})
    pd.DataFrame({
        "date": [pd.Timestamp(target)], "open": 4000.0, "high": 4010.0, "low": 3990.0, "close": 4005.0,
        "available_at": f"{target}T15:00:00+08:00", "updated_at": updated_at,
    }).to_parquet(cache.path_for("csi300"), index=False)
    with pytest.raises(market_update.CoverageError, match="基准更新时间异常") as failure:
        market_update._coverage(cache, target, pd.to_datetime([target]))
    assert failure.value.coverage["invalid_benchmark_update_sessions"] == [target]
    assert failure.value.coverage["missing_benchmark_sessions"] == [target]


def test_market_update_rejects_earlier_target_before_writes(tmp_path, monkeypatch):
    raw = tmp_path / "raw.db"
    with sqlite3.connect(raw) as connection:
        connection.execute("CREATE TABLE stock_daily_normalized (date TEXT)")
        connection.execute("INSERT INTO stock_daily_normalized VALUES ('2026-11-23')")
    monkeypatch.setattr(market_update, "raw_db_path", lambda: raw)
    monkeypatch.setattr(data_update, "trading_sessions", lambda *_args: pd.to_datetime(["2026-11-20", "2026-11-23"]))
    data_root = tmp_path / "not-created"
    result = tmp_path / "not-created.json"
    with pytest.raises(ValueError, match="晚于目标日 2026-11-20 的行情 2026-11-23，拒绝回写"):
        market_update.run_market_update("past-market", "2026-11-20", result, config={"data_root": str(data_root)})
    assert not data_root.exists()
    assert not result.exists()


def test_full_db_cli_uses_market_runner_and_keeps_json_output(tmp_path, monkeypatch, capsys):
    from my_strategy.scripts import update_daily_data

    raw = tmp_path / "raw.db"
    rows = [{"code": "000001.SZ", "status": "success"}]
    with sqlite3.connect(raw) as connection:
        connection.execute("CREATE TABLE data_update_runs (update_id TEXT, report_json TEXT)")
        connection.execute("INSERT INTO data_update_runs VALUES (?, ?)", ("shared-cli", json.dumps(rows)))
    config = {"data_root": str(tmp_path), "stock_pool": {"default_mode": "custom"}}
    monkeypatch.setattr(update_daily_data, "load_data_config", lambda _config: config)
    storage = SimpleNamespace(settings=SimpleNamespace(write_db=True))
    monkeypatch.setattr(update_daily_data, "get_data_access", lambda: storage)

    def run(job_id, target, **settings):
        assert (job_id, target) == ("shared-cli", "2026-11-23")
        assert settings == {"config": config, "stock_update_id": job_id, "verbose": False}
        return {
            "schema": market_update.SCHEMA, "raw_db_path": str(raw), "status": "partial",
            "benchmark_update": {"status": "success"},
            "stock_update": {"started_at": "start", "finished_at": "finish",
                             "summary": {"total": 2, "success": 1, "failed": 1, "skipped": 0}},
        }

    monkeypatch.setattr(market_update, "run_market_update", run)
    monkeypatch.setattr(sys, "argv", ["update_daily_data", "--mode", "db", "--end-date", "2026-11-23",
                                     "--update-id", "shared-cli", "--json"])
    with pytest.raises(SystemExit) as exit_request:
        update_daily_data.main()
    assert exit_request.value.code == 2
    emitted = json.loads(capsys.readouterr().out)
    assert emitted["summary"]["update_id"] == "shared-cli" and emitted["summary"]["failed"] == 1
    assert emitted["rows"] == rows
    assert emitted["market_update"]["benchmark_update"]["status"] == "success"


def test_worker_refuses_preexisting_future_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(data_update, "_connection", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(data_update, "_market", lambda _connection: {"latest_date": "2026-11-24"})
    with pytest.raises(ValueError, match="拒绝回写"):
        data_update.run_update("update-fixture", "2026-11-23", tmp_path / "result.json")


def test_update_pool_reports_progress_without_changing_order(monkeypatch):
    pool = pd.DataFrame({"stock": ["000001.SZ", "000002.SZ", "000003.SZ"]})
    monkeypatch.setattr(
        "my_strategy.data_manager.updater.StockPoolManager",
        lambda _config: type("Pool", (), {"build_pool": lambda _self, mode, stocks: pool})(),
    )
    updater = DailyUpdater({"update": {"sleep_seconds": 0}})
    monkeypatch.setattr(updater, "update_one", lambda stock, end_date: {"code": stock, "status": "success", "last_date": end_date})
    progress = []
    report = updater.update_pool(mode="custom", end_date="2026-11-23", progress=lambda *args: progress.append(args))
    assert report["code"].tolist() == pool["stock"].tolist()
    assert [(item[0], item[1]) for item in progress] == [(1, 3), (2, 3), (3, 3)]


def test_akshare_daily_uses_current_em_interface(monkeypatch):
    calls = []
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:7897")

    def history(**kwargs):
        assert "HTTP_PROXY" not in os.environ
        assert os.environ["NO_PROXY"] == "*"
        calls.append(kwargs)
        if kwargs["adjust"]:
            return pd.DataFrame({
                "日期": ["2026-11-23"], "开盘": [10], "最高": [11], "最低": [9],
                "收盘": [10.5], "成交量": [1000], "成交额": [10500],
            })
        return pd.DataFrame({
            "日期": ["2026-11-23"], "开盘": [20], "最高": [22], "最低": [18], "收盘": [21],
        })

    monkeypatch.setitem(sys.modules, "akshare", SimpleNamespace(
        stock_zh_a_hist_em=history,
        stock_zh_a_hist=lambda **_kwargs: pytest.fail("retired AkShare interface was called"),
    ))
    result = DataDownloader._download_stock_daily_akshare("000001.SZ", "2026-11-21", "2026-11-23")
    assert [call["adjust"] for call in calls] == ["qfq", ""]
    assert result.loc[0, "open"] == 10
    assert result.loc[0, "trade_close"] == 21
    assert os.environ["HTTP_PROXY"] == "http://127.0.0.1:7897"
    assert "NO_PROXY" not in os.environ


@pytest.mark.parametrize("code,source_volume,expected_volume", [
    ("002307.SZ", 604805, 60480500),
    ("300001.SZ", 125765, 12576500),
    ("688001.SH", 10276186, 10276186),
])
@pytest.mark.parametrize("moment,window", [
    ("2026-11-24T15:01:00+08:00", "2026-01-01,2026-12-31,640"),
    ("2026-11-23T14:59:59+08:00", "2026-01-01,2026-12-31,640"),
    ("2026-11-23T15:01:00+08:00", ",,4"),
])
def test_tencent_daily_normalizes_prices_and_market_volume_units(
    monkeypatch, code, source_volume, expected_volume, moment, window,
):
    monkeypatch.setattr(pd.Timestamp, "now", staticmethod(lambda tz=None: pd.Timestamp(moment)))
    sessions = []

    class Session:
        def __init__(self):
            self.trust_env = True
            self.closed = False
            sessions.append(self)

        def get(self, _url, *, params, timeout):
            assert self.trust_env is False
            assert timeout == 20
            symbol = params["param"].split(",")[0]
            adjusted = params["param"].endswith("qfq")
            assert ",".join(params["param"].split(",")[2:5]) == window
            bars = [
                [day, "2.55", "2.62", "2.63", "2.51", str(source_volume), {},
                 "2.82", "11827.35", "0.00", "0.00"]
                for day in ("2026-11-20", "2026-11-23")
            ]
            key = "day" if symbol.startswith("sh688") else "qfqday" if adjusted else "day"
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"code": 0, "data": {symbol: {key: bars}}},
            )

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "requests", SimpleNamespace(Session=Session))
    result = DataDownloader().download_stock_daily(
        code, "2026-11-20", "2026-11-23", sources=["tencent"],
    )
    assert result.ok, result.error
    assert result.source == "tencent"
    assert result.data["date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-11-20", "2026-11-23"]
    assert result.data["volume"].tolist() == [expected_volume, expected_volume]
    assert result.data["amount"].tolist() == [118273500.0, 118273500.0]
    assert result.data["trade_close"].tolist() == [2.62, 2.62]
    assert len(sessions) == 1 and sessions[0].closed


def test_source_without_reply_is_abandoned_after_timeout(monkeypatch):
    downloader = DataDownloader({"data_sources": {"timeout_seconds": 0.2}})

    def hang(_code, _start, _end):
        time.sleep(5)
        return pd.DataFrame()

    monkeypatch.setattr(downloader, "_download_stock_daily_local_csv", hang)
    began = time.monotonic()
    result = downloader.download_stock_daily(
        "000001.SZ", "2026-11-23", "2026-11-23", sources=["local_csv"],
    )
    assert time.monotonic() - began < 3
    assert result.ok is False
    assert result.error.startswith("local_csv: ") and "未返回" in result.error


def test_source_timeout_falls_back_to_the_next_source(monkeypatch):
    downloader = DataDownloader({"data_sources": {"timeout_seconds": 0.2}})
    frame = pd.DataFrame({
        "date": pd.to_datetime(["2026-11-23"]), "open": [10.0], "high": [11.0],
        "low": [9.0], "close": [10.5], "volume": [1000.0],
    })

    def hang(_code, _start, _end):
        time.sleep(5)
        return frame

    monkeypatch.setattr(downloader, "_download_stock_daily_akshare", hang)
    monkeypatch.setattr(downloader, "_download_stock_daily_local_csv", lambda *args: frame.copy())
    result = downloader.download_stock_daily(
        "000001.SZ", "2026-11-23", "2026-11-23", sources=["akshare", "local_csv"],
    )
    assert result.ok and result.source == "local_csv"


def _daily(days):
    return pd.DataFrame({
        "date": pd.to_datetime(days), "open": 10.0, "high": 11.0, "low": 9.0,
        "close": 10.5, "volume": 1000.0,
    })


@pytest.mark.parametrize("stored_rows", [100, 12])
def test_db_pool_reuses_valid_rows_and_defers_invalid_primary_to_fallback(monkeypatch, tmp_path, stored_rows):
    target = "2026-11-23"
    codes = [f"{index:06d}.SZ" for index in range(1, 5)]
    cached, suspended, repaired, invalid = codes
    monkeypatch.setenv("KHQUANT_STORAGE_MODE", "db")
    monkeypatch.setattr("my_strategy.data_manager.updater.StockPoolManager", lambda _config: SimpleNamespace(
        build_pool=lambda **_kwargs: pd.DataFrame({"stock": codes}),
    ))
    updater = DailyUpdater({"data_root": str(tmp_path), "update": {"sleep_seconds": 0},
                            "data_sources": {"primary": "tencent", "fallback": ["baostock"]}})
    state = {"rows": stored_rows, "last_date": "2026-11-20", "has_trade_price": True}
    states = {code: state.copy() for code in codes}
    states[cached].update(last_date=target, target_trade_valid=True)
    states[repaired].update(last_date=target, target_present=True, target_raw_present=True)
    updater.confirmed_nontrading = {cached: "suspended", suspended: "suspended"}
    writes, primaries, fallbacks, progress = [], [], [], []

    def merge(code, frame, *, source, replace_dates):
        writes.append((code, frame["date"].dt.strftime("%Y-%m-%d").tolist(), source, replace_dates))
        return len(frame)

    def quote(raw_high):
        return _daily([target]).assign(trade_open=10.0, trade_high=raw_high, trade_low=9.0, trade_close=10.5)

    def primary(code, start, end):
        primaries.append((code, start, end))
        return DownloadResult(True, quote(9.5), "tencent")

    def fallback(code, start, end, *, sources):
        fallbacks.append((code, start, end, sources))
        return DownloadResult(True, quote(11.0 if code == repaired else 9.5), "baostock")

    updater.cache.storage = SimpleNamespace(stock_update_states=lambda _target: states, merge_stock_daily=merge,
                                            daily_update_batch=nullcontext)
    monkeypatch.setattr(updater.cache, "update_status", lambda _row: None)
    monkeypatch.setattr(updater.cache, "append_log", lambda _row: None)
    monkeypatch.setattr(updater.downloader, "download_tencent_primary", primary)
    monkeypatch.setattr(updater.downloader, "download_stock_daily", fallback)
    report = updater.update_pool(mode="db", end_date=target, progress=lambda n, _, row: progress.append((n, row["code"])))

    assert report["code"].tolist() == codes
    assert report["status"].tolist() == ["success", "skipped", "success", "failed"]
    assert sorted(primaries) == [(repaired, target, target), (invalid, "2026-11-21", target)]
    assert fallbacks == [(repaired, target, target, ["baostock"]), (invalid, "2026-11-21", target, ["baostock"])]
    assert writes == [(repaired, [target], "baostock", (target,))]
    assert report.attrs["download_profile"]["primary_stocks"] == 2
    assert [n for n, _ in progress] == [1, 2, 3, 4]


def test_update_one_refresh_rebuilds_a_day_the_cache_already_skipped(tmp_path, monkeypatch):
    updater = DailyUpdater({
        "data_root": str(tmp_path), "update": {"sleep_seconds": 0},
        "cache": {"min_rows_for_valid_stock": 1},
    })
    old = _daily(["2026-11-20", "2026-11-24"])
    monkeypatch.setattr(updater.cache, "read_stock_daily", lambda _code: old.copy())
    saved, logs = [], []
    monkeypatch.setattr(updater.cache, "save_stock_daily", lambda _code, df, source: saved.append(df))
    monkeypatch.setattr(updater.cache, "update_status", lambda _row: None)
    monkeypatch.setattr(updater.cache, "append_log", lambda row: logs.append(row))
    downloads = []

    class Downloader:
        def download_stock_daily(self, code, start, end):
            downloads.append((code, start, end))
            return DownloadResult(True, _daily(["2026-11-21"]), "local_csv", "")

    monkeypatch.setattr(updater, "downloader", Downloader())
    row = updater.update_one("000001.SZ", start_date="2026-11-21", end_date="2026-11-21", refresh=True)
    assert downloads == [("000001.SZ", "2026-11-21", "2026-11-21")]
    assert saved[0]["date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-11-20", "2026-11-21", "2026-11-24"]
    assert row["status"] == "success" and row["rows"] == 3
    assert logs[0]["action"] == "refresh"


def _seed_counts(connection, counts):
    stocks = tuple(f"{index:06d}.SZ" for index in range(max(counts.values())))
    connection.execute("CREATE TABLE stock_daily_normalized (stock TEXT, date TEXT, has_trade_price INTEGER)")
    connection.execute("CREATE TABLE securities (stock TEXT PRIMARY KEY, raw_rows INTEGER)")
    for day, count in counts.items():
        connection.executemany(
            "INSERT INTO stock_daily_normalized VALUES (?,?,1)",
            [(stock, day) for stock in stocks[:count]],
        )
    connection.executemany("INSERT INTO securities VALUES (?,1)", [(stock,) for stock in stocks])


def test_incomplete_sessions_flag_days_below_the_recent_median():
    connection = sqlite3.connect(":memory:")
    _seed_counts(connection, {
        "2026-11-18": 5, "2026-11-19": 5, "2026-11-20": 5, "2026-11-23": 1, "2026-11-24": 5,
    })
    flagged = data_update._incomplete_sessions(connection, "2026-11-24")
    assert [(item["date"], item["stocks"], item["expected"]) for item in flagged] == [
        ("2026-11-23", 1, 5),
    ]
    assert data_update._incomplete_sessions(connection, "2026-11-20") == []
    connection.close()


def test_repair_incomplete_fills_only_the_missing_stocks():
    connection = sqlite3.connect(":memory:")
    _seed_counts(connection, {
        "2026-11-18": 2, "2026-11-19": 2, "2026-11-20": 2, "2026-11-23": 1, "2026-11-24": 2,
    })
    calls = []

    class Updater:
        def update_one(self, code, start_date=None, end_date=None, *, refresh=False):
            calls.append((code, start_date, end_date, refresh))
            if code == "000001.SZ":
                connection.execute(
                    "INSERT INTO stock_daily_normalized VALUES (?,?,1)", (code, start_date),
                )
                return {"code": code, "status": "success", "last_date": start_date, "error_msg": ""}
            return {"code": code, "status": "failed", "last_date": "", "error_msg": "no data"}

    repairs = data_update._repair_incomplete(connection, Updater(), "2026-11-24")
    assert [call[0] for call in calls] == ["000001.SZ"]
    assert all(call[3] is True and call[1] == "2026-11-23" for call in calls)
    assert repairs == [{
        "date": "2026-11-23", "before": 1, "missing": 1, "filled": 1, "failed": 0,
        "stocks": 2, "expected": 2, "complete": True,
    }]
    connection.close()
