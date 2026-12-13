"""Tests for the offline, optional price forecast attached by single-stock replay."""

import copy
from hashlib import sha256
import json

import pandas as pd
import pytest

from my_strategy.core.run_context import stable_hash
from my_strategy.research_workbench import stock_chart_forecast as forecast


@pytest.fixture
def replay(tmp_path, monkeypatch):
    sessions = pd.bdate_range("2026-05-01", periods=134).strftime("%Y-%m-%d").tolist()
    as_of = sessions[-7]
    symbol = "002436.SZ"
    data = tmp_path / "market"
    data.mkdir()
    reference = data / forecast.KLC_FILE
    pd.DataFrame({"stock": symbol, "date": sessions, "open": 10.0, "high": 11.0, "low": 9.0,
                  "close": [10.0] * 128 + [99.0] * 6, "volume": 10_000, "amount": 100_000.0,
                  "source": "sina_klc_reported"}).to_parquet(reference)
    digest = sha256(reference.read_bytes()).hexdigest()
    (data / forecast.KLC_MANIFEST).write_text(json.dumps({
        "source": forecast.KLC_SOURCE, "time_scope": {"end": sessions[-1]},
        "files": {forecast.KLC_FILE: {"sha256": digest}},
    }), encoding="utf-8")
    calendar = data / "calendar.csv"
    pd.DataFrame({"date": sessions, "is_trading_day": 1}).to_csv(calendar, index=False)
    monkeypatch.setattr(forecast, "DATA_ROOT", data)
    monkeypatch.setattr(forecast, "KLC_ROOT", data)
    monkeypatch.setattr(forecast.latent_api, "_calendar_path", lambda: calendar)
    chart = {"symbol": symbol, "context": {"end": sessions[-1]},
             "bars": [{"time": as_of, "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0}],
             "research": {"status": "available"},
             "strategies": [{"events": [{"time": as_of, "stage": "signal"}]}]}
    return chart, calendar, sessions


def _frozen_options(request, usable=True):
    value = 10.0
    return {
        "schema": "kronos_forecast_v1", "status": "completed", "symbol": request["symbol"],
        "as_of": request["as_of"], "input": {"history_end": request["as_of"], "last_close": value, "horizon": 5},
        "identity": {"future_dates": request["future_dates"], "parameters": {"horizon": 5}},
        "forecast": [{"date": day, "close": value, "close_p10": value, "close_p90": value}
                     for day in request["future_dates"]],
        "samples": [[[value, value, value, value, 1_000, 10_000] for _ in range(5)] for _ in range(8)],
        "quality": {"prediction_usable": usable, "valid_mask": [True] * 8, "requested_samples": 8,
                    "valid_samples": 8, "valid_fraction": 1.0},
    }


def test_frozen_history_ends_at_last_actual_bars_and_uses_scoped_calendar(replay):
    chart, calendar, sessions = replay
    scope, scoped_dates = {"start": sessions[-15], "end": sessions[-1]}, sessions[-15:]
    revision = {"calendar": {"path": str(calendar), "scope": scope, "sha256": stable_hash(scoped_dates)}}
    request, evidence = forecast._input(chart, revision)
    assert len(request["history"]) == 128 and request["as_of"] == chart["bars"][-1]["time"]
    assert all(row["date"] <= request["as_of"] and row["close"] == 10 for row in request["history"])
    assert request["future_dates"] == sessions[-6:-1]
    assert request["calendar"]["replay_scope_sha256"] == stable_hash(scoped_dates)
    assert evidence[0]["source"] == "sina_klc_reported"
    revision["calendar"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="哈希不一致"):
        forecast._input(chart, revision)


@pytest.mark.parametrize(("usable", "state"), [(True, "pass"), (False, "fail")])
def test_freeze_and_restore_keep_ledger_and_detect_artifact_tampering(tmp_path, monkeypatch, replay, usable, state):
    chart, _, _ = replay
    ledger = copy.deepcopy(chart["strategies"])
    monkeypatch.setattr(forecast, "_infer", lambda request: _frozen_options(request, usable))
    root = tmp_path / "test-replay"
    forecast.attach(root, chart)
    result = chart["research"]["prediction"]
    assert result["status"] == state and len(result["forecast"]) == 5
    assert chart["strategies"] == ledger
    monkeypatch.setattr(forecast, "_infer", lambda _: pytest.fail("reload must not run inference"))
    assert forecast.attach(root, chart)["research"]["prediction"] == result
    copy_of_chart = {key: value for key, value in copy.deepcopy(chart).items() if key != "forecast_artifact"}
    assert forecast.attach(root, copy_of_chart)["research"]["prediction"] == result
    path = root / forecast.stock_chart_research.PREDICTION_FILE
    path.write_bytes(path.read_bytes() + b"\n")
    assert forecast.restore(root, chart)["research"]["prediction"]["status"] == "unavailable"
    assert chart["strategies"] == ledger


def test_mismatched_anchor_is_unavailable_without_losing_ledger(tmp_path, monkeypatch, replay):
    chart, _, _ = replay
    chart["bars"][0]["close"] = 10.5
    monkeypatch.setattr(forecast, "_infer", lambda _: pytest.fail("mismatching source must not run inference"))
    result = forecast.attach(tmp_path / "test-replay", chart)
    prediction = result["research"]["prediction"]
    assert prediction["status"] == "unavailable" and "末收盘" in prediction["reason"]
    assert len(result["strategies"][0]["events"]) == 1
