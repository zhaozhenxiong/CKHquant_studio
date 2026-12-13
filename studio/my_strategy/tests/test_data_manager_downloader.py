from types import SimpleNamespace
import threading

import pandas as pd
import pytest
from requests.exceptions import HTTPError

from my_strategy.data_manager import downloader


@pytest.fixture
def tencent_requests(monkeypatch):
    calls = []
    clock = [100.0]

    def wait(seconds):
        clock[0] += seconds

    class Session:
        trust_env = True

        def get(self, _url, *, params, timeout):
            assert self.trust_env is False
            calls.append((clock[0], params["param"], timeout.total))
            fields = params["param"].split(",")
            kind = "qfqday" if fields[-1] else "day"
            bars = [["2026-11-23", "2.55", "2.62", "2.63", "2.51", "1000", {}, "2.82", "11827.35"]]
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"code": 0, "data": {fields[0]: {kind: bars}}},
            )

        def close(self):
            pass

    import requests

    monkeypatch.setattr(requests, "Session", Session)
    monkeypatch.setattr(downloader, "monotonic", lambda: clock[0])
    monkeypatch.setattr(downloader, "sleep", wait)
    return calls


def test_tencent_primary_pairs_quotes_and_paces_requests_across_stock_calls(tencent_requests, monkeypatch):
    fetch = downloader.DataDownloader({"data_sources": {"timeout_seconds": 1, "tencent_request_interval_seconds": 0.25}})
    monkeypatch.setattr(fetch, "_bounded", lambda *args: pytest.fail("primary must not launch a fallback daemon"))
    first = fetch.download_tencent_primary("002307.SZ", "2026-11-23", "2026-11-23")
    second = fetch.download_tencent_primary("688001.SH", "2026-11-23", "2026-11-23")
    assert first.ok and first.source == "tencent" and second.ok and second.source == "tencent"
    assert first.data["volume"].tolist() == [100_000.0]
    assert second.data["volume"].tolist() == [1_000.0]
    assert first.data["trade_close"].tolist() == second.data["trade_close"].tolist() == [2.62]
    assert [time for time, _, _ in tencent_requests] == [100.0, 100.25, 100.5, 100.75]
    assert [param.split(",")[-1] for _, param, _ in tencent_requests] == ["qfq", "", "qfq", ""]
    assert [budget for _, _, budget in tencent_requests] == [1.0, 0.75, 0.75, 0.5]


def test_tencent_primary_does_not_start_a_request_after_its_deadline(tencent_requests):
    fetch = downloader.DataDownloader({"data_sources": {"timeout_seconds": 0.10, "tencent_request_interval_seconds": 0.25}})
    result = fetch.download_tencent_primary("000001.SZ", "2026-11-23", "2026-11-23")
    assert not result.ok and result.data is None
    assert "单股票下载时限" in result.error
    assert len(tencent_requests) == 1


def test_tencent_primary_honors_rate_limit_cooldown(tencent_requests, monkeypatch):
    fetch = downloader.DataDownloader({"data_sources": {"timeout_seconds": 30}})
    provider = fetch._download_stock_daily_tencent
    attempts = []

    def limited_once(*args, request_timeout):
        attempts.append(True)
        if len(attempts) == 1:
            request_timeout()
            raise HTTPError(response=SimpleNamespace(status_code=429, headers={"Retry-After": "8"}))
        return provider(*args, request_timeout=request_timeout)

    monkeypatch.setattr(fetch, "_download_stock_daily_tencent", limited_once)
    result = fetch.download_tencent_primary("002307.SZ", "2026-11-23", "2026-11-23")
    assert result.ok and len(attempts) == 2
    assert tencent_requests[0][0] == 108.0


def test_abandoned_fallback_holds_process_state_gate_until_actual_exit(monkeypatch):
    gate = threading.Lock()
    monkeypatch.setattr(downloader, "_GLOBAL_FALLBACK_LOCK", gate)
    fetch = downloader.DataDownloader({"data_sources": {"timeout_seconds": 0.15}})
    next_fetch = downloader.DataDownloader()
    release = threading.Event()
    started = threading.Event()

    def stalled(*_args):
        started.set()
        release.wait(3)
        return pd.DataFrame()

    def no_overlap(*_args):
        pytest.fail("the second global fallback must not run while AkShare is in progress")

    monkeypatch.setattr(fetch, "_download_stock_daily_akshare", stalled)
    monkeypatch.setattr(next_fetch, "_download_stock_daily_baostock", no_overlap)
    try:
        first = fetch.download_stock_daily("000001.SZ", "2026-11-23", "2026-11-23", sources=["akshare"])
        assert started.wait(1) and not first.ok and "未返回" in first.error
        second = next_fetch.download_stock_daily("000002.SZ", "2026-11-23", "2026-11-23", sources=["baostock"])
        assert not second.ok and "前一回退源尚未退出" in second.error
    finally:
        release.set()
        assert gate.acquire(timeout=2)
        gate.release()
