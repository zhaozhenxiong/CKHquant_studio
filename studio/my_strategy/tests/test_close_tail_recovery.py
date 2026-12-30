"""Offline recovery tests. No production cache, network or warehouse writes."""

from contextlib import nullcontext
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

from my_strategy.research_workbench import close_tail as tail, market_update, nontrading, tail_adjustment as collector

DAY = "2026-12-24"
PRICES = dict(open=10., high=10., low=10., close=10.)


def test_independent_sources_do_not_discard_the_successful_sibling(monkeypatch):
    calls = []

    def get(url, **_):
        calls.append(url)
        if "hfq.js" in url:
            text = 'var sz000001hfq = {"total":1, "data":[{"d":"2026-01-01", "f":"2"}]}'
            return SimpleNamespace(raise_for_status=lambda: None, text=text, content=text.encode())
        raise requests.Timeout("late")

    session = SimpleNamespace(get=get)
    monkeypatch.setattr(collector, "_session", lambda: session)
    monkeypatch.setattr(collector, "_channel", lambda: (session, None, "reference/{}"))
    factors, reference, status = collector._fetch("000001.SZ", DAY, DAY)
    assert factors[0]["hfq_factor"] == 2 and not reference
    assert status["errors"] == {"reference": "error"}
    collector._fetch("000001.SZ", DAY, DAY, hfq=False)
    assert sum("hfq.js" in url for url in calls) == 1


@pytest.fixture
def warehouse(monkeypatch, tmp_path):
    def make(stocks, *, suspended=()):
        days = pd.to_datetime([DAY])
        roster = pd.DataFrame({"stock": [*stocks, *suspended], "list_date": pd.Timestamp("2010-01-01"),
                               "delist_date": pd.NaT, "exchange": "SZ", "board": "sz_main"}).set_index("stock")
        raw = pd.DataFrame({"stock": stocks, "date": days[0], "volume": 100, "amount": 1000,
                            "turnover": 1., "source": "mock", "has_trade_price": 1,
                            **{f"trade_{key}": value for key, value in PRICES.items()}})
        roster.to_csv(tmp_path / "roster.csv")
        db = tmp_path / "warehouse.db"
        db.touch()
        root = tmp_path / "tail"
        root.mkdir()
        hfq, klc = (root / name for name in collector.EVIDENCE_FILES)
        prev = dict(stock=stocks[0], date="2026-12-23", **PRICES)
        pd.DataFrame([dict(prev, hfq_factor=1., factor_effective_date="2010-01-01",
                           raw_price_source="mock")]).to_parquet(hfq)
        pd.DataFrame([dict(prev, volume=100, amount=1000, preclose=10., source="mock")]).to_parquet(klc)
        monkeypatch.setattr(tail.replay, "TAIL_HFQ", hfq)
        monkeypatch.setattr(tail.replay, "TAIL_REFERENCE", klc)
        for name in ("status_roster", "status_updates", "status_star", "classification"):
            monkeypatch.delitem(tail._ARCHIVE, name, raising=False)
        original = tail.replay._tail_status

        def status(*args, source_paths=None):
            if source_paths is None:
                source_paths = dict(versioned_status=tail.replay._tail_evidence_paths()[2])
            return original(*args, source_paths=source_paths)

        monkeypatch.setattr(tail.replay, "_tail_status", status)
        monkeypatch.setattr(nontrading, "_tail_status", status)
        monkeypatch.setattr(tail.replay, "_preflight_prices", lambda *a, **kw: None)
        monkeypatch.setattr(tail, "_inputs", lambda *a: (raw, roster, days))
        monkeypatch.setattr(tail, "ARTIFACT_RUNS_ROOT", tmp_path / "runs")
        monkeypatch.setattr(market_update, "_file_lock", lambda *a: nullcontext())
        monkeypatch.setattr(market_update, "update_lock", nullcontext)
        monkeypatch.setattr(collector, "raw_db_path", lambda: db)
        monkeypatch.setitem(collector._ARCHIVE, "roster", tmp_path / "roster.csv")
        monkeypatch.setattr(collector, "_read_bars", lambda db, codes, *a: raw.loc[raw.stock.isin(codes)].copy())
        monkeypatch.setattr(requests.sessions.Session, "request", lambda *a, **k: pytest.fail("unexpected network"))
        return root

    return make


def _fetched(stock, *, hfq=True, reference=True):
    return ([dict(stock=stock, effective_date="2026-01-01", hfq_factor=2.)] if hfq else [],
            [dict(stock=stock, date=DAY, volume=100, amount=1000, preclose=10., source="mock",
                  **PRICES)] if reference else [], {"status": "ok", "stock": stock})


def test_stage_status_before_reference_and_reuse_without_network(monkeypatch, warehouse):
    stocks = ["000001.SZ", "689009.SH"]
    root = warehouse(stocks, suspended=["000656.SZ"])
    calls = []

    def fetch(stock, *_, hfq=True, reference=True):
        calls.append((stock, hfq, reference))
        return _fetched(stock, hfq=hfq and stock != stocks[1], reference=len(calls) > 2)

    monkeypatch.setattr(collector, "_fetch", fetch)
    monkeypatch.setattr(nontrading, "_delistings", lambda *a: {})
    monkeypatch.setattr(nontrading, "_suspensions", lambda *a: {"000656.SZ": ("https://example.test", False)})
    with pytest.raises(tail.PendingCoverage) as pending:
        tail.ensure(DAY, DAY)
    staged = pending.value.staged
    assert not staged["days"][0]["missing_status"]
    assert staged["retry_kind"] == "waiting_source"
    assert staged["sources"] == {"hfq": "completed", "reference": "waiting", "status": "completed"}
    key = tail.evidence_key(DAY)
    assert key and key == staged["evidence_key"]
    monkeypatch.setattr(market_update, "raw_db_path", collector.raw_db_path)
    monkeypatch.setattr(tail, "load_universe", lambda *_: tail._inputs(DAY, DAY)[1])
    revision = dict(raw_db="db", benchmark="bench")
    source = dict(schema=market_update.SCHEMA, raw_db_path=str(collector.raw_db_path().resolve()),
                  target_date=DAY, local_tail_inputs=revision, raw_status="partial", coverage={"passed": True},
                  stock_update={"target_date": DAY, "validation": {"passed": True}},
                  pipeline={"tail": {"status": "failed", "staged": staged}})
    check = dict(validation={"passed": True}, missing=["000656.SZ", "000002.SZ"])
    assert set(market_update.staged_skips(source, revision, check)) == {"000656.SZ"}
    assert not market_update.staged_skips(source, dict(revision, raw_db="new"), check)
    assert not market_update.staged_skips(source, revision, dict(check, missing=["000002.SZ"]))
    assert not market_update.staged_skips(dict(source, raw_db_path="other"), revision, check)
    assert not tail.pending_nontrading(DAY, dict(staged, date="2026-12-23"))
    assert not tail.pending_nontrading(DAY, dict(staged, evidence_key="old"))
    path = tail.ARTIFACT_RUNS_ROOT / staged["run_id"] / "status_check.json"
    valid = path.read_bytes()
    path.write_bytes(b"{}")
    assert not market_update.staged_skips(source, revision, check)
    path.write_bytes(valid)
    monkeypatch.setattr(nontrading, "stage_status", lambda *a: pytest.fail("verified status was not reused"))
    with pytest.raises(tail.PendingCoverage) as local:
        tail.ensure(DAY, DAY, local_only=True)
    assert local.value.staged["evidence_key"] == key and len(calls) == 2
    assert not (root / "current.json").exists()
    result = tail.ensure(DAY, DAY)
    assert result["status"] == "completed" and result["days"][0]["missing_hfq"] == [stocks[1]]
    assert len(calls) == 4 and all(not hfq and ref for _, hfq, ref in calls[2:])
    assert tail.evidence_key(DAY) is None


def test_probe_limits_early_klc_requests_but_not_hfq(monkeypatch, warehouse):
    stocks = [f"{prefix}{i:03}.{suffix}" for prefix, suffix in (("000", "SZ"), ("600", "SH"), ("688", "SH"))
              for i in range(100)]
    warehouse(stocks)
    calls = []

    def fetch(stock, *_, hfq=True, reference=True):
        calls.append((stock, hfq, reference))
        return _fetched(stock, hfq=hfq, reference=False)

    monkeypatch.setattr(collector, "_fetch", fetch)
    with pytest.raises(tail.PendingCoverage) as pending:
        tail.ensure(DAY, DAY, probe=True)
    assert sum(h for _, h, _ in calls) == 300
    probes = [stock for stock, _, request in calls if request]
    assert pending.value.staged["requests"]["reference"] == dict(
        requested=len(probes), probes=len(probes), postponed=300-len(probes), failures=0)
    assert 0 < len(probes) <= 30 and {s[:3] for s in probes} == {"000", "600", "688"}
    calls.clear()
    with pytest.raises(tail.PendingCoverage):
        tail.ensure(DAY, DAY, probe=False)
    assert sum(r for _, _, r in calls) == 300 and not any(h for _, h, _ in calls)


def test_probe_success_expands_once_and_only_for_missing_pairs(monkeypatch, warehouse):
    stocks = [f"000{i:03}.SZ" for i in range(200)]
    warehouse(stocks)
    calls = []

    def fetch(stock, *_, **kwargs):
        calls.append(stock)
        return _fetched(stock, **kwargs)

    monkeypatch.setattr(collector, "_fetch", fetch)
    assert tail.ensure(DAY, DAY, probe=True)["status"] == "completed"
    assert sorted(calls) == stocks


def test_unreachable_factor_host_does_not_drop_available_klc_or_exclude_unchecked_stocks(monkeypatch, warehouse):
    stocks = [f"000{i:03}.SZ" for i in range(200)]
    warehouse(stocks)
    calls = []

    def offline(stock, *_, hfq, reference):
        calls.append((hfq, reference))
        _, refs, status = _fetched(stock, hfq=False, reference=reference)
        if hfq:
            status.update(status="provider_error", errors={"hfq": "error"})
        return [], refs, status

    monkeypatch.setattr(collector, "_fetch", offline)
    with pytest.raises(tail.PendingCoverage) as pending:
        tail.ensure(DAY, DAY)
    assert pending.value.staged["sources"] == {"reference": "completed", "hfq": "error", "status": "completed"}
    assert sum(h for h, _ in calls) == 8 and sum(r for _, r in calls) == len(stocks)
    calls.clear()

    def recovered(stock, *_, **kwargs):
        calls.append(kwargs)
        return _fetched(stock, **kwargs)

    monkeypatch.setattr(collector, "_fetch", recovered)
    assert tail.ensure(DAY, DAY)["status"] == "completed"
    assert len(calls) == len(stocks) and all(c == {"hfq": True, "reference": False} for c in calls)


@pytest.mark.parametrize("state,kind", [("error", "network_error"), ("invalid", "invalid_evidence")])
def test_failed_factor_cannot_be_treated_as_an_exclusion(monkeypatch, warehouse, state, kind):
    stocks = ["000001.SZ", "000002.SZ"]
    root = warehouse(stocks)

    def fetch(stock, *_, **kwargs):
        factors, refs, status = _fetched(stock, **kwargs)
        if stock == stocks[1]:
            factors = []
            status.update(errors={"hfq": state}, status="provider_error")
        return factors, refs, status

    monkeypatch.setattr(collector, "_fetch", fetch)
    with pytest.raises(tail.PendingCoverage) as pending:
        tail.ensure(DAY, DAY)
    assert pending.value.staged["retry_kind"] == kind
    assert pending.value.staged["sources"]["hfq"] == state
    assert pending.value.staged["sources"]["reference"] == "completed"
    monkeypatch.setattr(collector, "_fetch", lambda *a, **kw: pytest.fail("unexpected retry"))
    with pytest.raises(tail.PendingCoverage) as deferred:
        tail.ensure(DAY, DAY, defer_sources=("hfq",))
    assert deferred.value.staged["sources"]["hfq"] == "deferred"
    assert not (root / "current.json").exists()

    def retry(stock, *_, **kwargs):
        assert stock == stocks[1] and kwargs == {"hfq": True, "reference": False}
        return _fetched(stock, **kwargs)

    monkeypatch.setattr(collector, "_fetch", retry)
    assert tail.ensure(DAY, DAY)["status"] == "completed"


def test_exchange_snapshot_survives_interrupted_price_download(monkeypatch, warehouse):
    root = warehouse(["000001.SZ"], suspended=["000656.SZ"])
    monkeypatch.setattr(nontrading, "_delistings", lambda *a: {})
    monkeypatch.setattr(nontrading, "_suspensions", lambda *a: {"000656.SZ": ("https://example.test", False)})
    with monkeypatch.context() as interrupted:
        interrupted.setattr(collector, "update_tail", lambda *a, **kw: (_ for _ in ()).throw(InterruptedError()))
        with pytest.raises(InterruptedError):
            tail.ensure(DAY, DAY)
    key = tail.evidence_key(DAY)
    assert key and not (root / "current.json").exists()
    monkeypatch.setattr(nontrading, "stage_status", lambda *a: pytest.fail("unexpected suspension retry"))
    with pytest.raises(tail.PendingCoverage) as local:
        tail.ensure(DAY, DAY, local_only=True)
    assert local.value.staged["evidence_key"] == key and local.value.staged["sources"]["status"] == "completed"
    monkeypatch.setattr(collector, "_fetch", lambda stock, *_, **kw: _fetched(stock, **kw))
    assert tail.ensure(DAY, DAY)["status"] == "completed"


@pytest.mark.parametrize("tamper", [None, "manifest.json", collector.EVIDENCE_FILES[0], collector.STATUS_FILE])
def test_offline_recovery_after_publication_interrupted(monkeypatch, warehouse, tamper):
    root = warehouse(["000001.SZ"], suspended=["000656.SZ"])
    monkeypatch.setattr(nontrading, "_delistings", lambda *a: {})
    monkeypatch.setattr(nontrading, "_suspensions", lambda *a: {"000656.SZ": ("https://example.test", False)})
    monkeypatch.setattr(collector, "_fetch", lambda stock, *_, **kw: _fetched(stock, **kw))
    with monkeypatch.context() as interrupted:
        interrupted.setattr(collector, "publish_tail_evidence", lambda *a: (_ for _ in ()).throw(InterruptedError()))
        with pytest.raises(InterruptedError):
            tail.ensure(DAY, DAY)
    key = tail.evidence_key(DAY)
    assert key and not (root / "current.json").exists()
    monkeypatch.setattr(collector, "_fetch", lambda *a, **kw: pytest.fail("unexpected retry"))
    monkeypatch.setattr(nontrading, "stage_status", lambda *a: pytest.fail("unexpected suspension retry"))
    if tamper:
        run_id = tail.latent_api._read(root / "pending.json")["run_id"]
        (tail.ARTIFACT_RUNS_ROOT / run_id / tamper).write_text("corrupt", encoding="utf-8")
        assert tail.evidence_key(DAY) != key
        with pytest.raises(tail.PendingCoverage):
            tail.ensure(DAY, DAY, local_only=True)
        assert not (root / "current.json").exists()
    else:
        assert tail.ensure(DAY, DAY, local_only=True)["status"] == "completed"
        pointer = (root / "current.json").read_bytes()
        assert tail.ensure(DAY, DAY, local_only=True)["status"] == "completed"
        assert (root / "current.json").read_bytes() == pointer
