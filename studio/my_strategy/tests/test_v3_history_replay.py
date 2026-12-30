"""Synthetic-only broker and evidence checks for retrospective history."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.core import paths as core_paths
from my_strategy.research_workbench import v3_history_replay as replay

HISTORY = "20261229-194841-310224-20261228-v3-history-123456789abc"


@pytest.fixture
def tape(tmp_path, monkeypatch):
    monkeypatch.setattr(core_paths, "ARTIFACT_RUNS_ROOT", tmp_path)
    monkeypatch.setattr(replay.history.rt, "ROOT", tmp_path)
    monkeypatch.setattr(replay.engine.latent_api, "RUNS", tmp_path)
    dates = pd.bdate_range(replay.FIRST, periods=32)
    monkeypatch.setattr(replay, "LAST", str(dates[-1].date()))
    monkeypatch.setattr(replay, "_calendar", lambda _: dates)
    monkeypatch.setattr(replay.engine, "ARMS", ("V3-04", "V3-11"))
    rng = np.random.default_rng(25)
    names = [f"6000{i:02d}.SH" for i in range(25)]
    rows = pd.MultiIndex.from_product([dates, names], names=["date", "stock"]).to_frame(index=False)
    prices = rng.normal(10, 0.04, len(rows))
    frame = rows.assign(
        has_trade_price=True,
        trade_open=10.0,
        trade_close=prices,
        volume=2e6,
        amount=20e6,
        close=prices,
        signal_eligible=True,
        fold="live",
        reference_verified=True,
        adjusted_verified=True,
        suspended=False,
        market_status=pd.NA,
        board=np.tile(["sh_main", "sz_main", "star", "sh_main", "sz_main"], len(rows) // 5),
        industry=np.tile(["a", "b", "c", "d", "e"], len(rows) // 5),
    )
    frame.loc[[25, 26], ["has_trade_price", "signal_eligible", "reference_verified", "adjusted_verified"]] = (
        False
    )
    frame.loc[25, "market_status"] = "suspended"
    frame.loc[25, "suspended"] = True
    status = rows.loc[[25]].assign(market_status="suspended", source="BaoStock")
    coverage = pd.DataFrame(
        {"date": dates, "verified": 25, "expected": 25, "eligible": 25, "missing": 0, "explained": 0}
    )
    coverage.loc[1, ["verified", "eligible", "missing", "explained"]] = [23, 23, 1, 1]
    prior = dates[0] - pd.Timedelta(days=3)
    scores = rows[frame.signal_eligible].assign(
        fold="live", state="震荡", train_end=prior, rag=0.6, rag_latest_label_end=prior
    )
    for key in replay.engine.ARMS:
        scores[key] = rng.uniform(0.0, 0.95, len(scores))
        scores.loc[[0, 1], key] = [1.0, 0.99]
    states = pd.DataFrame(
        {
            "date": dates,
            "state": "震荡",
            "warmup": False,
            "fold": "live",
            "fit_through": prior,
            "feedback_through": prior,
        }
    )
    paths = {}
    tables = {
        "scores": scores,
        "states": states,
        "market": frame,
        "status": status,
        "coverage": coverage,
        "benchmark": pd.DataFrame({"date": dates, "benchmark": 0.001}),
        "roster": pd.DataFrame({"stock": names, "delist_date": pd.NaT}),
    }
    for name, table in tables.items():
        paths[name] = tmp_path / (name + ".parquet")
        table.to_parquet(paths[name], index=False)
    doc = {
        "policy": "policy",
        "model": "model",
        "roster": "roster",
        "calendar": "digest",
        "native_run": "native",
        "files": {name: replay.engine._sha(path) for name, path in paths.items()},
        "scoring": {
            "start": replay.FIRST,
            "end": replay.LAST,
            "sessions": len(dates),
            "rows": len(scores),
            "scored": {key: len(scores) for key in replay.engine.ARMS},
        },
    }
    replay.write_json(tmp_path / HISTORY / "reports/history.json", doc)
    monkeypatch.setattr(replay.history, "load", lambda pointer: (doc, paths.copy()))
    n = {
        "policy": "policy",
        "model_id": "model",
        "market": {"files": {"roster": "roster", "calendar": "digest"}},
    }
    monkeypatch.setattr(replay.native, "_verify", lambda _: (n, paths))
    return paths, doc


def test_history_t_plus_one_and_blocked_quotes(tape, tmp_path):
    paths, _ = tape
    result = replay.build(HISTORY, paths)
    run = result["run_id"]
    assert result == replay.summary(run, HISTORY)
    assert not result["coverage_complete"] and result["coverage"]["missing"] == 1
    assert result["cost_multiplier"] == 2 and result["period"] == 14 and result["portfolio"]["top_n"] == 20
    assert result["research_only"] and not result["on_time"] and not result["promotion_allowed"]
    assert result["benchmark_return"] == pytest.approx(1.001**31 - 1)
    data = replay.detail(run, HISTORY, "V3-04")
    json.dumps(data, allow_nan=False)
    assert len(data["decision_sessions"]) == 3
    assert len(data["daily"]) == 32 and data["daily"][0]["cash"] == 1e6
    assert data["trades"] and all(t["date"] > t["signal_date"] and t["fee"] > 0 for t in data["trades"])
    first = {o["stock"]: o for o in data["orders"] if o["signal_date"] == replay.FIRST}
    assert first["600000.SH"]["reason"] == "suspended"
    assert first["600001.SH"]["reason"] == "no_open"
    assert not first["600001.SH"]["filled_shares"] and not first["600000.SH"]["filled_shares"]
    short = replay.detail(run, HISTORY, "V3-04", compact=True)
    assert short["daily"] == data["daily"] and "decision_candidates" not in short
    with pytest.raises(ValueError):
        replay.detail(run, HISTORY, "../other")
    with pytest.raises(ValueError):
        replay.summary(run, HISTORY + "x")
    with pytest.raises(ValueError, match="封存"):
        replay.build(HISTORY, paths, resume=run)
    (tmp_path / run / "backtests/V3-04/trades.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        replay.detail(run, HISTORY, "V3-04")


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("scores", "train_end"),
        ("scores", "rag_latest_label_end"),
        ("states", "fit_through"),
        ("states", "feedback_through"),
    ],
)
def test_first_day_requires_strictly_prior_labels(tape, name, key):
    paths, doc = tape
    table = pd.read_parquet(paths[name])
    table.loc[0, key] = table.date.iloc[0]
    table.to_parquet(paths[name], index=False)
    with pytest.raises(ValueError, match="时点|未成熟"):
        replay._inputs(paths, doc)


def test_source_mismatch_or_lost_session_blocks(tape):
    paths, doc = tape
    with pytest.raises(ValueError, match="同一"):
        replay._source(HISTORY, paths | {"roster": paths["market"]})
    daily = pd.read_parquet(paths["coverage"])
    daily.iloc[1:].to_parquet(paths["coverage"], index=False)
    with pytest.raises(ValueError, match="覆盖"):
        replay._inputs(paths, doc)


def test_resume_reuses_immutable_completed_arms(tape, tmp_path):
    paths, _ = tape

    def stop(message):
        if message.startswith("V3-04"):
            raise RuntimeError("interrupt")

    with pytest.raises(RuntimeError, match="interrupt"):
        replay.build(HISTORY, paths, progress=stop)
    root = next(tmp_path.glob("*-v3-history-replay-*"))
    batch = root / "backtests/V3-04/receipt.json"
    timestamp = batch.stat().st_mtime_ns
    assert replay.history._json(root / "status.json")["status"] == "failed"
    report = replay.build(HISTORY, paths, resume=root.name)
    assert report["status"] == "completed" and report["run_id"] == root.name
    assert timestamp == batch.stat().st_mtime_ns
    assert len(report["arms"]) == 2 and all(a["risk"]["verified"] for a in report["arms"])
