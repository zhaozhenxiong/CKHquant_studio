"""P1 may inspect two verified development folds, never update a signal or fit a model."""

import json
from threading import Event

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import adaptive_extensions as ext


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    days = pd.bdate_range("2025-01-01", periods=120)
    rng = np.random.default_rng(41)
    frame = pd.MultiIndex.from_product([days, np.arange(24)], names=ext.diag.KEYS).to_frame(index=False)
    frame["fold"] = np.where(frame.date < days[60], "oos_1", "oos_2")
    frame["close"] = 100 + rng.normal(size=len(frame))
    frame["log_amount"] = 10 + rng.normal(size=len(frame))
    frame[list(ext.diag.FACTORS)] = rng.random((len(frame), len(ext.diag.FACTORS)))
    clock = frame[["date", "fold"]].drop_duplicates().set_index("date")
    for h in ext.diag.HORIZONS:
        end = clock.index.to_series().groupby(clock.fold).shift(-1 - h)
        frame[f"end{h}"] = frame.date.map(end)
        frame[f"y{h}"] = frame.stock.where(frame[f"end{h}"].notna()) * 0.01
    data = {
        "run_id": "research",
        "as_of": "2026-01-01",
        "score_receipt": "signature",
        "start": str(days[60].date()),
        "end": str(days[-1].date()),
        "request": {"source": {"start": str(days[0].date()), "end": str(days[-1].date())}},
        "coverage": {"development": len(frame)},
        "research_only": True,
        "development_only": True,
    }
    path = tmp_path / "panel.parquet"
    # Poisoning the later live close must never affect the diagnostics.
    live = frame.tail(1).assign(date=pd.Timestamp(data["as_of"]), fold="live", close=-1, y5=np.inf)
    pd.concat([frame, live], ignore_index=True).to_parquet(path, index=False)

    def signal(report, source):
        assert source == ext.PANEL and report["score_receipt"] == "signature"
        return path

    monkeypatch.setattr(ext.portal, "_signal", signal)
    monkeypatch.setattr(ext, "_CACHE", {})
    monkeypatch.setattr(ext, "_INFLIGHT", {})
    monkeypatch.setattr(ext, "WAIT", 10)
    return frame, data


def test_only_matured_samples_with_fold_warmup_and_no_financial_data(snapshot):
    _, data = snapshot
    result = ext.extensions(data)
    assert result["status"] == "ready" and result["start"] < data["start"]
    assert result["development_only"] and result["research_only"] and not result["p2"]["enabled"]
    rows = {row["id"]: row for row in result["rows"]}
    assert set(rows) == set(ext.SPECS) and all(r["available"] for r in rows.values())
    for h in (5, 14):
        days = 60 - 40 - 1 - h
        metrics = rows["momentum_40_10"]["horizons"][str(h)]
        assert metrics["ic_days"] == 2 * days and metrics["labeled"] == 2 * 24 * days
        assert metrics["coverage"] == pytest.approx(days / (60 - h - 1))
        for fold in ext.diag.FOLDS:
            assert rows["momentum_40_10"]["folds"][fold][str(h)]["ic_days"] == days
    for row in rows.values():
        assert row["peer"] in ext.diag.FACTORS and abs(row["correlation"]) <= 1
    json.dumps(result, allow_nan=False)


def test_features_causal_and_sessions_cannot_be_skipped(snapshot):
    frame, _ = snapshot
    part = frame.loc[frame.fold.eq("oos_1"), [*ext.diag.KEYS, *ext.FIELDS]].copy()
    first = ext._features(part)
    part.loc[part.date == part.date.max(), "close"] *= 4
    part.loc[part.date == part.date.max(), "log_amount"] *= 2
    np.testing.assert_equal(first[:-24], ext._features(part)[:-24])
    assert np.isfinite(first[-24:]).all()
    partial = part.drop(index=part.index[-48])
    # Missing penultimate observation resets all five windows for this stock only.
    new = ext._features(partial)
    assert np.isnan(new[-24]).all() and np.isfinite(new[-23:]).all()


def test_ic_pairs_ties_constants_and_minimum_sample_size():
    target = np.repeat(np.arange(12), 2).astype(float)
    x = np.column_stack((target, -target, target, np.ones(24)))
    target[-1] = np.nan
    x[:4, 2] = np.nan
    ic, n, total = ext._ic(x, target)
    np.testing.assert_allclose(ic, [1.0, -1.0, np.nan, np.nan])
    assert n.tolist() == [23, 23, 19, 23] and total == 23


@pytest.mark.parametrize("fault", ["cross_fold", "immature", "infinite", "duplicate", "missing", "live"])
def test_invalid_evidence_is_rejected(snapshot, fault):
    frame, data = snapshot
    if fault == "cross_fold":
        frame.loc[0, "end5"] = pd.Timestamp(data["start"])
    elif fault == "immature":
        frame.loc[frame.index[-1], "y5"] = 0.5
    elif fault == "infinite":
        frame.loc[0, "y14"] = np.inf
    elif fault == "duplicate":
        frame.loc[1, "stock"] = 0
    elif fault == "missing":
        frame = frame.iloc[1:]
    else:
        frame.loc[1, "fold"] = "live"
    with pytest.raises(ValueError):
        ext._analyze(
            frame,
            data["request"]["source"]["start"],
            data["start"],
            data["end"],
            data["coverage"]["development"],
        )


def test_timeout_dedup_cache_and_reverify_before_serving(snapshot, monkeypatch):
    _, data = snapshot
    complete, calls = Event(), []

    def read(*args):
        calls.append(True)
        assert complete.wait(timeout=5)
        return [{"id": "first"}]

    monkeypatch.setattr(ext, "_read", read)
    monkeypatch.setattr(ext, "WAIT", 0.01)
    try:
        assert ext.extensions(data)["status"] == "pending"
        assert ext.extensions(data)["status"] == "pending"
    finally:
        complete.set()
    monkeypatch.setattr(ext, "WAIT", 5)
    result = ext.extensions(data)
    result["rows"].clear()
    assert ext.extensions(data)["rows"] and calls == [True]
    monkeypatch.setattr(ext.portal, "_signal", lambda *_: (_ for _ in ()).throw(ValueError("tampered")))
    assert ext.extensions(data)["status"] == "unavailable"
    assert ext.extensions(dict(data, research_only=False))["status"] == "unavailable"


def test_verification_wait_is_bounded_and_evidence_change_cannot_enter_cache(snapshot, monkeypatch):
    _, data = snapshot
    complete, calls = Event(), []
    signal = ext.portal._signal

    def delayed(*args):
        calls.append(True)
        assert complete.wait(timeout=5)
        if len(calls) == 2:
            raise ValueError("digest changed during calculation")
        return signal(*args)

    monkeypatch.setattr(ext.portal, "_signal", delayed)
    monkeypatch.setattr(ext, "_read", lambda *_: [{"id": "uncertain"}])
    monkeypatch.setattr(ext, "WAIT", 0.01)
    try:
        assert ext.extensions(data)["status"] == "pending"
    finally:
        complete.set()
    (future,) = ext._INFLIGHT.values()
    with pytest.raises(ValueError, match="digest changed"):
        future.result(timeout=3)
    assert not ext._CACHE
