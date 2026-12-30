"""Personal account overlays are append-only. Simulate locally without any production account."""
from contextlib import closing
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.core import run_context
from my_strategy.research_workbench import v3_intent as app

DAYS = ["2026-03-24", "2026-03-25", "2026-03-26", "2026-03-27"]
STOCK = "600000.SH"


@pytest.fixture
def book(monkeypatch, tmp_path):
    legacy = app.legacy
    monkeypatch.setattr(app, "ROOT", tmp_path / "v3")
    monkeypatch.setattr(legacy, "ROOT", tmp_path / "old")
    monkeypatch.setattr(legacy.data_update, "trading_sessions", lambda: pd.DatetimeIndex(DAYS))
    monkeypatch.setattr(legacy.stock_chart_api, "_securities", lambda: [dict(symbol=STOCK, name="Example")])

    def root(key, create=True):
        folder = tmp_path / "runs" / key
        if create:
            folder.mkdir(exist_ok=True, parents=True)
        return folder

    def subdir(key, *parts):
        folder = root(key).joinpath(*parts)
        folder.mkdir(exist_ok=True, parents=True)
        return folder

    monkeypatch.setattr(run_context, "artifact_run_dir", root)
    monkeypatch.setattr(run_context, "artifact_subdir", subdir)
    monkeypatch.setattr(legacy, "artifact_run_dir", root)
    report = dict(production={"arm": None}, native_run="native")
    def switch(i):
        report.update(date=DAYS[i], next_day=DAYS[i+1], run_id=f"report-{i}")
    switch(0)
    monkeypatch.setattr(legacy, "stamp", lambda: report["date"] + "T17:00:00")
    monkeypatch.setattr(app.v3_runtime, "read_report", lambda: report)

    def market(report):
        day = report["date"]
        i = DAYS.index(day)
        prices = [10., 10.2, 10.3, 10.4]
        bars = {(d, STOCK): app.intent_prices.Bar(prices[j], prices[j], 1., "sh_main", "B", volume=1.e7)
                for j, d in enumerate(DAYS)}
        tape = app.intent_prices.Tape(DAYS[max(0, i-1):i+1], report["next_day"], bars, {day: .001}, {},
                                     app.ex.load_market_evidence())
        scores = {(day, STOCK): (.8, 1)}
        if report["production"]["arm"]:
            tape.scores = scores
        return tape, scores

    monkeypatch.setattr(app, "_market", market)
    return SimpleNamespace(report=report, switch=switch, root=root)


def _create(**params):
    return dict(action="create", request_id="create-portfolio-1", name="个人研究", items=[{"stock": STOCK}]) | params


def test_protected_no_model_order_or_unverified_replay(book):
    obj = _create(policy="model")
    result = app.save(obj)
    assert app.save(obj) == result
    with pytest.raises(app.legacy.Conflict):
        app.save(obj | dict(name="修改"))
    assert app.update(book.report)["updated"] == 1
    assert app.update(book.report)["unchanged"] == 1
    state = app.payload()
    assert state["status"] == "ready"
    r = state["report"]
    assert r["protected"] and r["reference_arm"] == "V3-04"
    assert r["plan"]["status"] == "blocked" and r["plan"]["items"][0]["score"] is None
    assert not r["instructions"] and not r["trades"]
    book.switch(1)
    assert app.update(book.report)["updated"] == 1
    report = app.payload()["report"]
    assert not report["positions"] and len(report["history"]) == 2


def test_personal_targets_settle_next_open_and_revisions_are_isolated(book):
    created = app.save(_create())
    assert app.update(book.report)["updated"] == 1
    first = app.payload()["report"]
    assert first["instructions"] and not first["trades"]
    book.switch(1)
    assert app.update(book.report)["updated"] == 1
    report = app.payload()["report"]
    t = report["trades"][0]
    assert t["signal_date"] == DAYS[0] and t["date"] == DAYS[1] and t["fee"] > 0
    assert report["positions"][0]["reference_score"] == .8 and report["positions"][0]["score"] is None
    assert report["cash"] == pytest.approx(first["cash"] + t["cash_flow"])
    change = dict(**created, action="flow", request_id="cash-inflow-001", amount=500.)
    latest = app.save(change)
    with pytest.raises(app.legacy.Conflict):
        app.save(change | dict(request_id="cash-inflow-002"))
    assert app.update(book.report)["updated"] == 1
    amended = app.payload()["report"]
    assert amended["cash"] == pytest.approx(report["cash"] + 500.)
    assert amended["trades"] == report["trades"]
    assert len(amended["history"]) == 2 and amended["pnl"] == pytest.approx(report["pnl"])
    archived = app.save(dict(**latest, action="archive", request_id="archive-00001"))
    assert app.payload()["status"] == "archived"
    restored = app.save(dict(**archived, action="restore", request_id="restore-00001"))
    assert restored["revision"] > archived["revision"] and app.update(book.report)["updated"] == 1
    assert app.payload()["report"]["cash"] == amended["cash"]
    assert app.payload(created["id"], first["run_id"])["report"] == first
    (book.root(first["run_id"]) / "reports/intent.json").write_bytes(b"invalid")
    with pytest.raises(ValueError):
        app.payload(created["id"], first["run_id"])


def test_manual_positions_no_fake_trades_and_no_missing_day_reset(book):
    saved = app.save(_create(mode="manual", initial_cash=200., items=[dict(stock=STOCK, shares=100, cost=9.)]))
    assert app.update(book.report)["updated"] == 1
    first = app.payload()["report"]
    assert first["equity"] == 1200. and not first["trades"]
    app.save(dict(**saved, action="allocate", request_id="allocate-0001", items=[dict(stock=STOCK, shares=200, cost=9.)]))
    app.update(book.report)
    report = app.payload()["report"]
    assert report["equity"] == 2200. and not report["trades"]
    book.switch(2)
    assert app.update(book.report)["blocked"] == 1
    assert app.payload()["report"] == report and app.payload()["status"] == "blocked"


def test_bootstrap_never_writes_legacy_and_active_v3_has_own_scores(book):
    old = dict(app.legacy.DEFAULTS, id="a"*32, name="历史", events=[dict(
        type="allocation", date=DAYS[0], items=[dict(stock=STOCK, name="Example", weight=1.)])])
    with closing(app.legacy._db(True)) as db, db:
        db.execute("INSERT INTO instructions VALUES(?,?,?,?,?,?)",
                   (old["id"], 1, "old", json.dumps(old), "old-request-id", "digest"))
    db_path = app.legacy.ROOT / "accounts.sqlite3"
    prior = db_path.read_bytes()
    assert app.payload()["config"]["name"] == "历史" and not app.ROOT.exists()
    book.report["production"]["arm"] = "V3-10"
    assert app.update(book.report)["updated"] == 1
    app.save(dict(id=old["id"], revision=1, action="rename", name="新名称", request_id="change-name-01"))
    app.update(book.report)
    payload = app.payload()
    assert payload["config"]["name"] == "新名称" and not payload["report"]["protected"]
    assert payload["report"]["plan"]["items"][0]["score"] == .8
    assert prior == db_path.read_bytes()


@pytest.mark.parametrize("fields", [dict(model="research_best"), dict(mode="backtest"), dict(action="delete"),
                                   dict(initial_cash=-1), dict(rotation={"mode": "follow"}), dict(publish=True)])
def test_invalid_edits_never_produce_a_position(book, fields):
    with pytest.raises(ValueError):
        app.save(_create(**fields))
    assert not app.payload()["portfolios"]
