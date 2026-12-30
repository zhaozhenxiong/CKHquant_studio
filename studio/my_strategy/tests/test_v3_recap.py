"""Boundary tests for independent replay evidence and the read-only workbench routes."""

import json

import pandas as pd
import pytest

from my_strategy.research_workbench import v3_http
from my_strategy.research_workbench import v3_recap as recap
from my_strategy.research_workbench import v3_recap_api as api
from my_strategy.research_workbench import v3_recap_data as data
from my_strategy.research_workbench import v3_recap_replay as replay
from my_strategy.research_workbench.runner import write_json


def test_recap_cutoffs_and_missing_session():
    days = pd.date_range("2026-01-05", periods=2)
    prior = days - pd.Timedelta(days=1)
    scores = pd.DataFrame(
        {
            "date": days,
            "stock": "000001.SZ",
            "train_end": prior,
            "state": "稳",
            "rag": [0.1, 0.3],
            "rag_latest_label_end": prior,
            **{k: [None, 0.3] for k in data.engine.ARMS},
        }
    )
    states = pd.DataFrame(
        {
            "date": days,
            "state": "稳",
            "fit_through": [pd.NaT, prior[1]],
            "feedback_days": [0, 1],
            "feedback_through": [pd.NaT, prior[1]],
        }
    )
    data._validate(scores, states, days)
    for bad in (
        scores.assign(train_end=days),
        scores.assign(rag_latest_label_end=days),
        scores.iloc[1:],
        scores.assign(**{"V3-14": [None, 1.2]}),
        pd.concat([scores, scores]),
    ):
        with pytest.raises(ValueError):
            data._validate(bad, states, days)
    for bad in (
        states.assign(fit_through=days),
        states.assign(fit_through=pd.NaT),
        states.assign(feedback_through=pd.NaT),
        states.assign(feedback_through=days),
    ):
        with pytest.raises(ValueError):
            data._validate(scores, bad, days)


def test_cash_and_benchmark_alignment():
    days = pd.date_range("2025-03-03", periods=3)
    benchmark = pd.Series([0.02, 0.10, -0.10], index=days)
    daily = pd.DataFrame(
        {
            "date": days,
            "equity": [1000000.0, 1000000.0, 900000.0],
            "cash": [1e6, 1e6, 100],
            "net_return": [0.0, 0.0, -0.1],
            "benchmark": [1e6, 1.1e6, 990000.0],
        }
    )
    replay._crosscheck(daily, days, benchmark)
    for f in [
        daily.iloc[1:],
        daily.assign(cash=-1),
        daily.assign(equity=1.0),
        daily.assign(benchmark=1.0),
        daily.assign(net_return=0.0),
    ]:
        with pytest.raises(ValueError):
            replay._crosscheck(f, days, benchmark)


def test_version_and_historical_pointer(tmp_path, monkeypatch):
    idx = tmp_path / "history.json"
    monkeypatch.setattr(data.history, "INDEX", idx)
    monkeypatch.setattr(data, "implementation", lambda: "code")
    write_json(idx, {"run_id": "history"})
    report = {"run_id": "account", "native_run": "model", "date": "2026-12-29"}
    info = dict(
        account="account",
        native="model",
        as_of=report["date"],
        history_run="history",
        history_digest=data.rt.checksum(idx),
        data_code="code",
        **data.FLAGS,
    )
    assert data.linked(report, info)
    for field in info:
        assert not data.linked(report, dict(info, **{field: "other"}))
    write_json(idx, {"run_id": "history", "replacement": True})
    assert not data.linked(report, info)


def test_recap_api_rejects_mixed_runs_and_orders(monkeypatch, tmp_path):
    params = {"run": "today", "arm": "V3-14", "cost": "double"}
    monkeypatch.setattr(recap.rt, "read_report", lambda: {"run_id": "today"})
    monkeypatch.setattr(recap, "INDEX", tmp_path / "missing")
    monkeypatch.setattr(recap, "STATUS", tmp_path / "no-progress")
    assert v3_http._get("/api/v3/recap", params)["status"] == "pending"
    for key, value in (
        ("arm", "V2"),
        ("cost", "free"),
        ("run", "yesterday"),
        ("order", "true"),
        ("brief", "0"),
    ):
        with pytest.raises(ValueError):
            api.read("recap", {**params, key: value})
    monkeypatch.setattr(recap, "current", lambda _: {"run_id": "recap"})
    with pytest.raises(ValueError, match="复盘版本"):
        api.read("recap-day", dict(params, day="2026-01-01", recap="other"))
    for arm, day, book in [
        ("V3-01", "2026-12-29", "account"),
        ("V3-14", "2026-12-28", "account"),
        ("V3-14", "2026-12-29", "broker"),
    ]:
        with pytest.raises(ValueError):
            api._picks(
                tmp_path,
                {},
                {"arm": "V3-14", "as_of": "2026-12-29", "protected": False},
                arm,
                "double",
                book,
                day,
            )


def test_research_publication_is_idempotent_and_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(recap.data, "HOME", tmp_path)
    monkeypatch.setattr(recap, "INDEX", tmp_path / "current.json")
    monkeypatch.setattr(recap.rt, "folder", lambda run: tmp_path / run)
    monkeypatch.setattr(recap.rt, "read_report", lambda: {"run_id": "daily"})
    seen = []
    monkeypatch.setattr(recap, "check", lambda p, r, complete: seen.append(complete))
    pointer = {"run_id": "simulation", "account": "daily"}
    recap.activate(pointer)
    recap.activate(pointer)
    assert seen == [True, True]
    assert json.loads(recap.INDEX.read_text()) == pointer
    with pytest.raises(ValueError):
        recap.activate(dict(pointer, account="stale"))
    assert json.loads(recap.INDEX.read_text()) == pointer
    assert (tmp_path / "versions/simulation.json").exists()


def test_replay_ledger_does_not_expose_original_account(tmp_path):
    daily = pd.DataFrame(
        {
            "date": ["2026-10-12", "2026-10-13"],
            "equity": [1e6, 990000.0],
            "benchmark": [1e6, 995000.0],
            "cash": [1e6, 50000.0],
            "fees": [0, 100.0],
            "turnover": [0, 0.9],
            "net_return": [0, -0.01],
            "market_value": [0.0, 940000.0],
            "modeled_slippage_paid": [0.0, 15.0],
            "finite_scores": [0, 1],
        }
    )
    daily.to_parquet(tmp_path / "daily.parquet")
    pd.DataFrame(
        {"date": pd.to_datetime(daily.date), "state": "稳", "risk": 0.2, "origin": ["backfill", "live"]}
    ).to_parquet(tmp_path / "states.parquet")
    pd.DataFrame({"date": daily.date, "planned_rebalance": [True, True]}).to_parquet(
        tmp_path / "selection_daily.parquet"
    )
    pd.DataFrame({"date": ["2026-10-13"] * 3, "action": ["BUY", "SELL", "REDUCE"]}).to_parquet(
        tmp_path / "trades.parquet"
    )
    rows = api._ledger(tmp_path, {"states": tmp_path / "states.parquet"}, True)["daily"]
    assert not rows[0]["rebalance"] and rows[0]["buys"] == 0 and rows[0]["equity"] == 1e6
    assert rows[1]["buys"] == 1 and rows[1]["drawdown"] == pytest.approx(-0.01)
    assert rows[1]["sells"] == 2
    assert rows[1]["origin"] == "live" and rows[1]["rebalance"]


def test_resume_ignores_superseded_code(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "HOME", tmp_path)
    monkeypatch.setattr(recap, "STATUS", tmp_path / "status.json")
    monkeypatch.setattr(recap, "current", lambda report: None)
    monkeypatch.setattr(data, "implementation", lambda: "new")
    index = tmp_path / "history.json"
    monkeypatch.setattr(data.history, "INDEX", index)
    write_json(index, {"run_id": "frozen"})
    write_json(
        recap.STATUS,
        {
            "run_id": "unrelated",
            "account": "day",
            "history": data.rt.checksum(index),
            "implementation": "old",
        },
    )

    def prepare(_report, _record):
        raise ValueError("fresh run")

    monkeypatch.setattr(data, "prepare", prepare)
    with pytest.raises(ValueError, match="fresh run"):
        recap.update({"run_id": "day"})
    assert recap.progress({"run_id": "day"})["status"] == "failed"
    assert recap.progress({"run_id": "next"})["status"] == "pending"
