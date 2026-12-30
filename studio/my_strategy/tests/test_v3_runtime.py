"""Checks for the migration boundary, not coupled to an installed registry."""

from __future__ import annotations

import copy
import io
from datetime import datetime
from email.message import Message
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from my_strategy.research_workbench import v3_http as api
from my_strategy.research_workbench import v3_runtime as rt


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(rt, "HOME", tmp_path)
    monkeypatch.setattr(rt, "ROOT", tmp_path / "runs")
    monkeypatch.setattr(rt.life, "enabled", lambda: False)


def test_guard_and_controls_are_fail_closed():
    assert not rt.enabled()
    rt.write_json(rt.HOME / "cutover.json", {"stage": "starting"})
    assert rt.enabled()
    assert not rt.settings()["market"] and rt.settings()["promotion"]
    assert rt.configure({"research": False}) == dict(rt.DEFAULTS, research=False)
    with pytest.raises(ValueError):
        rt.configure({"market": 1})
    with pytest.raises(ValueError):
        rt.configure({"round_winner": True})
    rt.write_json(rt.HOME / "settings.json", {})
    with pytest.raises(ValueError):
        rt.settings()


def test_carry_checks_history_shares_cost_and_cash():
    a = {
        "positions": [{"stock": "000001.SZ", "shares": 100, "cost_price": 2.0}],
        "cash": 100.0,
        "market_value": 200.0,
        "stranded_value": 0.0,
        "initial_cash": 300.0,
        "equity": 300.0,
        "history": [{}],
        "order_records": [],
    }
    rt.validate_carry(a, copy.deepcopy(a))
    for key, value in (
        ("cash", 99.0),
        ("equity", float("nan")),
        ("history", []),
        ("order_records", [{}]),
        ("positions", []),
        ("positions", a["positions"] * 2),
        ("positions", [{"stock": "000001.SZ", "shares": 100, "cost_price": 1.0}]),
    ):
        with pytest.raises(ValueError):
            rt.validate_carry(a, {**a, key: value})


@pytest.mark.parametrize(
    ("stamp", "valid"),
    [
        ("2026-12-25T14:59", False),
        ("2026-12-25T15:00", True),
        ("2026-12-27T10:00", True),
        ("2026-12-28T09:29", True),
        ("2026-12-28T09:30", False),
    ],
)
def test_no_historical_observations(stamp, valid):
    assert (
        rt.in_window("2026-12-25", "2026-12-28", datetime.fromisoformat(stamp).replace(tzinfo=rt.CLOCK)) == valid
    )


def test_current_and_pinned_reads_validate_content():
    root = rt.ROOT / "abc"
    report = {"run_id": "abc", "date": "2026-12-28", "production": {"ledger_run_id": "abc", "as_of": "2026-12-28"}}
    rt._publish(report, SimpleNamespace(run_id="abc", run_dir=lambda: root))
    assert rt.read_report() == report == api._history("abc")
    for key in ("../abc", "other", "", None):
        with pytest.raises(ValueError):
            api._history(key)
    rt.write_json(root / "reports/v3_account.json", {**report, "date": "2026-12-29"})
    with pytest.raises(ValueError):
        rt.read_report()


def test_pause_and_partial_data_do_not_start_close(monkeypatch):
    rt.write_json(rt.HOME / "cutover.json", {})
    monkeypatch.setattr(
        rt, "read_report", lambda: {"run_id": "previous", "date": "2026-12-28", "next_day": "2026-12-29"}
    )
    monkeypatch.setattr(rt.research_queue, "launch", lambda *a, **k: pytest.fail("unexpected worker"))
    with pytest.raises(ValueError):
        rt.mark_verified("2026-12-29", "job")
    assert rt.submit() is None
    rt.configure({"market": True})
    with pytest.raises(ValueError):
        rt.mark_verified("2026-12-30", "job")
    with pytest.raises(ValueError):
        rt.submit(manual=True)
    assert rt.submit() is None


def test_channels_must_be_bound_to_the_settled_package(monkeypatch):
    row = {"package_id": "current", "revision": 2}
    current = {"production": row, "research_best": row}
    monkeypatch.setattr(rt, "channels", lambda: current)
    monkeypatch.setattr(rt, "read_report", lambda: {"production": {**row, "revision": 1}, "research_best": row})
    with pytest.raises(ValueError, match="不同步"):
        api._current()


def request(path, *, post=True, ro=False, version="v3"):
    out = []
    headers = Message()
    headers["X-KHQuant-Release"] = version
    headers["Content-Type"] = "application/json"
    headers["Content-Length"] = "2"
    handler = SimpleNamespace(
        server=SimpleNamespace(release={"read_only": ro, "release_id": "v3"}),
        headers=headers,
        rfile=io.BytesIO(b"{}"),
        _json=lambda code, d: out.append(code),
        _send=lambda code, *a: out.append(code),
    )
    api.handle(handler, urlsplit(path), post=post)
    return out[0]


def test_reject_legacy_and_stale_requests_before_dispatch():
    assert request("/api/v3/settings", ro=True) == 403
    assert request("/api/v3/train", version="old") == 409
    assert request("/api/expert/promote") == 410
    assert request("/api/ml-evolution") == 410
    assert request("/api/adaptive/run") == 410
    assert request("/api/adaptive/summary?run=old", post=False) == 400
    assert request("/api/v3/state?run=first&run=second", post=False) == 400
    assert request("/api/v3/history?run=bad", post=False) == 400
    assert request("/api/v3/jobs", post=False) == 200


def test_rollback_refuses_already_sealed_orders(monkeypatch):
    monkeypatch.setattr(rt, "channels", lambda: {"production": {}})
    with pytest.raises(ValueError, match="预案"):
        rt._switch({"production": {"plan": {"status": "ready"}}}, rollback=True, target="bad")


@pytest.mark.parametrize(
    ("day", "ontime", "open_window", "expected"),
    [
        ("2026-12-28", False, False, True),
        ("2026-12-29", True, True, True),
        ("2026-12-30", False, True, True),
        ("2026-12-30", True, False, True),
        ("2026-12-30", True, True, False),
    ],
)
def test_manual_simulation_starts_strictly_after_appointment(monkeypatch, day, ontime, open_window, expected):
    manual = {"evidence_level": "manual_simulation", "manifest": {"effective_after": "2026-12-29"}}
    native = {"as_of": day, "on_time": ontime}
    monkeypatch.setattr(rt, "in_window", lambda *args: open_window)
    assert rt._manual_valuation(manual, native, "following") is expected
    assert not rt._manual_valuation({"evidence_level": "independent_observation"}, native, "following")


def test_manual_carry_never_backdates_or_replaces_pending_orders():
    plan = {
        "status": "hold",
        "items": [{"stock": "s", "delta_shares": 0, "status": "hold"}],
        "next_rebalance_date": "2027-01-15",
        "execution_date": "2026-12-29",
    }
    a = {
        "cash": 10.0,
        "equity": 20.0,
        "market_value": 10.0,
        "stranded_value": 0.0,
        "initial_cash": 20.0,
        "positions": [{"stock": "s", "shares": 100, "cost": 0.1}],
        "history": [{}],
        "plan": plan,
        "anchor": "2026-12-25",
        "package_id": "p",
        "ledger_entries": [{"fill": 100}],
    }
    changed = copy.deepcopy(a)
    rt._manual_marks(changed, {"scores": {"s": 0.45}, "ranks": {"s": 5}}, 20)
    rt._manual_carry(a, changed)
    assert changed["positions"][0]["score"] == 0.45 and changed["watchlist"][0]["rank"] == 5
    assert changed["plan"]["items"][0]["delta_shares"] == 0
    for patch in (
        {"status": "ready"},
        {"instructions": {"orders": [1]}},
        {"items": [{"delta_shares": -100}]},
        {"rebalance_due": True},
        {"next_rebalance_date": "2026-12-29"},
    ):
        with pytest.raises(ValueError):
            rt._manual_carry(a, {**changed, "plan": {**plan, **patch}})
    with pytest.raises(ValueError):
        rt._manual_carry(a, {**changed, "ledger_entries": []})
    with pytest.raises(ValueError):
        rt._manual_carry({**a, "plan": {**plan, "status": "ready"}}, changed)


def test_no_web_override_or_repeated_appointment(monkeypatch):
    assert request("/api/v3/manual-simulation") == 410
    assert request("/api/v3/activate") == 410
    monkeypatch.setattr(rt, "read_report", lambda: {"run_id": "old", "production": {"protected": False}})
    with pytest.raises(ValueError, match="保护日结"):
        rt.appoint_simulation("old", "V3-14", "模拟", apply=True)


def test_manual_weights_reconcile_missing_expert_and_refuse_mismatched_scores():
    import pandas as pd

    from my_strategy.research_workbench import v3_native_fusion as fusion

    source = {name: 0.5 for name in fusion.SOURCES + fusion.CONFIDENCE}
    source.update(rag=None, knn=1.0, date=pd.Timestamp("2026-12-28"))
    model = {
        "sources": fusion.SOURCES,
        "date": "2026-01-01",
        "evolution": [{"weights": [1 / len(fusion.SOURCES)] * len(fusion.SOURCES)}],
    }
    scores = pd.DataFrame([{**source, "V3-14": 0.5 + 0.25 / 9}])
    weights = api._evolved_weights(scores, model)
    assert weights.iloc[0].rag == 0
    assert weights.iloc[0].knn == pytest.approx(0.5 / 9)
    assert weights.iloc[0].sum() == pytest.approx(1)
    with pytest.raises(ValueError, match="时点"):
        api._evolved_weights(scores, {**model, "date": "2026-12-29"})
    scores["V3-14"] = 0.7
    with pytest.raises(ValueError, match="分项贡献"):
        api._evolved_weights(scores, model)
