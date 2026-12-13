from concurrent.futures import ThreadPoolExecutor
import sys
import threading
import time
from types import ModuleType

import pandas as pd
import pytest

from my_strategy.research_workbench import expert_tail_replay, tail_adjustment


def _fake_decoder(monkeypatch, factory):
    module = ModuleType("py_mini_racer")
    module.MiniRacer = factory
    monkeypatch.setitem(sys.modules, "py_mini_racer", module)
    monkeypatch.setattr(tail_adjustment, "_LOCAL", threading.local())


def test_serialized_initialization_keeps_per_thread_decoders(monkeypatch):
    start = threading.Barrier(6)
    initialized = threading.Lock()
    overlap = []

    class Decoder:
        def __init__(self):
            self.locked = initialized.acquire(blocking=False)
            overlap.append(not self.locked)
            time.sleep(0.02)

        def eval(self, script):
            assert script
            if self.locked:
                initialized.release()

    _fake_decoder(monkeypatch, Decoder)

    def worker(_):
        start.wait(timeout=5)
        channel = tail_adjustment._channel()
        assert tail_adjustment._channel() == channel
        return channel

    with ThreadPoolExecutor(max_workers=6) as pool:
        channels = list(pool.map(worker, range(6)))
    assert len({decoder for _, decoder, _ in channels}) == 6
    assert overlap == [False] * 6


def test_decoder_failure_can_be_retried_in_same_thread(monkeypatch):
    calls = []

    class Decoder:
        def eval(self, script):
            calls.append(script)
            if len(calls) == 1:
                raise ValueError("decoding script failed")

    _fake_decoder(monkeypatch, Decoder)
    with pytest.raises(ValueError, match="decoding script failed"):
        tail_adjustment._channel()
    session, decoder, url = tail_adjustment._channel()
    assert not session.trust_env
    assert isinstance(decoder, Decoder)
    assert url


def test_tail_coverage_accounts_for_dated_delisting_evidence():
    day = pd.Timestamp("2026-12-11")
    stocks = ["600000.SH", "688121.SH"]
    roster = pd.DataFrame({"list_date": day, "delist_date": pd.NaT}, index=stocks)
    raw = pd.DataFrame({
        "stock": stocks[:1], "date": day, "raw_trade_verified": True,
        "reference_verified": True, "hfq_verified": True, "provider_preclose": 10.0,
    })
    status = pd.DataFrame({"stock": [stocks[1]], "date": [day], "market_status": ["delisted"]})
    classified = pd.DataFrame({"stock": stocks, "date": day, "industry": "bank"})
    daily = expert_tail_replay._tail_coverage(raw, roster, [day], status, classified)[str(day.date())]
    assert daily["missing_raw_or_status"] == []
    assert daily["delisted"] == stocks[1:]
    with pytest.raises(ValueError, match="交易状态证据与有效成交行情冲突"):
        expert_tail_replay._tail_coverage(raw, roster, [day], status.assign(stock=stocks[0]), classified)
