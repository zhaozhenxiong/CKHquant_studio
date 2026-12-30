"""Small native-only chart fixtures with a fixed exchange calendar, no live files or models."""

from __future__ import annotations

import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import v3_stock_structure as structure

SYMBOL = "000001.SZ"


@pytest.fixture
def source(tmp_path, monkeypatch):
    dates = pd.bdate_range("2025-01-02", periods=160)
    calendar = tmp_path / "calendar.csv"
    pd.DataFrame({"date": dates, "is_trading_day": 1}).to_csv(calendar, index=False)
    monkeypatch.setattr(structure.latent_api, "_calendar_path", lambda: calendar)
    monkeypatch.setattr(
        structure.stock_chart_api, "_connection", lambda: pytest.fail("Should never touch the warehouse")
    )

    def reject(*args, **kwargs):
        pytest.fail("No forecasts or other historical market files may be consulted")

    monkeypatch.setattr(structure.latent_api, "_run_folder", reject)
    monkeypatch.setattr(structure.stock_chart_volume, "_check_reference", reject)
    used = dates[:135]
    x = np.arange(len(used))
    close = 11 + 0.06 * x + np.sin(x * 0.6) + 0.07 * np.cos(x * 0.2)
    factor = np.where(x < 100, 2.0, 2.5)
    raw = close / factor
    frame = pd.DataFrame(
        {
            "stock": SYMBOL,
            "date": used,
            "open": close,
            "high": close + 0.1,
            "low": close - 0.1,
            "close": close,
            "trade_open": raw,
            "trade_high": (close + 0.1) / factor,
            "trade_low": (close - 0.1) / factor,
            "trade_close": raw,
            "has_trade_price": True,
            "reference_verified": True,
            "adjusted_verified": True,
            "amount": raw * 20000,
            "volume": 20000,
            "feature_volume": 20000,
            "normalized_volume_units": False,
            "suspended": False,
            "market_status": pd.NA,
        }
    )
    root = tmp_path / "native"
    (root / "reports").mkdir(parents=True)
    paths = {"summary": root / "reports/summary.json"}
    roster = pd.DataFrame({"stock": [SYMBOL], "list_date": [used[0]], "delist_date": [pd.NaT]})
    files = {}
    for name, table in {
        "roster": roster,
        "market": frame,
        "benchmark": frame[["date"]],
        "status": frame[["stock", "date", "market_status"]].iloc[:0].assign(source="test"),
    }.items():
        path = paths[name] = root / (name + ".parquet")
        table.to_parquet(path, index=False)
        files[name] = sha256(path.read_bytes()).hexdigest()
    summary = {
        "run_id": "native",
        "as_of": str(used[-1].date()),
        "status": "completed",
        "market": {"files": {"calendar": sha256(calendar.read_bytes()).hexdigest()}},
    }
    paths["summary"].write_text(json.dumps(summary), encoding="utf-8")
    (root / "status.json").write_text(
        json.dumps({"run_id": "native", "status": "completed", "files": files}), encoding="utf-8"
    )
    return paths, frame, used.strftime("%Y-%m-%d").tolist()


def test_technical_strength_bar_units_and_closed_calendar(source):
    paths, frame, dates = source
    frame.loc[110, ["volume", "normalized_volume_units"]] = [200, True]
    frame.to_parquet(paths["market"], index=False)
    data = structure.build(paths, SYMBOL, dates[80], dates[120])
    assert data["status"] == "available" and data["prediction"]["forecast"] == []
    assert data["meta"]["volume_unit"] == "shares" and data["bars"][30]["volume"] == 20000
    assert data["bars"][30]["volume_normalized"] and data["source"]["volume_normalized"] == 1
    assert data["bars"][-1]["close"] == pytest.approx(frame.loc[120, "trade_close"])
    freq = data["layers"]["frequencies"]
    assert freq["日线"]["bars"] == data["bars"]
    for name in ("周线", "月线"):
        partial = freq[name]["bars"][-1]
        assert not partial["is_closed"] and partial["status"] == "forming"
        assert partial["time"] <= dates[120] < partial["period_end"]
        assert all(r["confirmed_at"] < partial["time"] for r in freq[name]["fractals"])
    row = data["technical"]["latest"]
    direction, band, atr = structure.stock_supertrend(frame.iloc[:121])
    distance = frame.loc[120, "close"] - band[-1]
    assert row["supertrend"] == pytest.approx(band[-1] / 2.5)
    assert row["direction"] == direction[-1]
    assert row["score"] == pytest.approx(50 + 50 * distance / (abs(distance) + atr.iloc[-1]))
    assert row["trend_strength"] == pytest.approx(row["score"] / 100)
    assert data["technical"]["model_input"] is False
    detail = row["trend_knn_monitor_detail"]
    assert len(detail["neighbors"]) == 24 and detail["max_label_end"] < row["time"]
    assert all(n["date"] < n["label_end"] < row["time"] for n in detail["neighbors"])
    assert 0 <= row["trend_knn_monitor"] <= 1
    historic = data["technical"]["rows"][-2]
    earlier = historic["trend_knn_monitor_detail"]["neighbors"]
    assert len(earlier) == 24 and all(n["label_end"] < historic["time"] for n in earlier)
    assert all(
        not e["candidate_eligible"] and e["confirmed_at"] <= dates[120]
        for e in data["layers"]["source_events"]
    )
    json.dumps(data, allow_nan=False)


def test_prefix_has_no_future_bars_forecasts_or_neighbor_labels(source):
    paths, frame, dates = source
    before = structure.build(paths, SYMBOL, dates[50], dates[100])
    frame.loc[101:, ["trade_open", "trade_close", "trade_high"]] = 123456
    frame.to_parquet(paths["market"], index=False)
    after = structure.build(paths, SYMBOL, dates[50], dates[100])
    assert before == after
    assert max(b["time"] for b in before["bars"]) == dates[100]


def test_status_gaps_break_structure_volume_and_atr_warmup(source):
    paths, frame, dates = source
    day = frame.date.iloc[102]
    pd.DataFrame(
        [{"stock": SYMBOL, "date": day, "market_status": "suspended", "source": "exchange"}]
    ).to_parquet(paths["status"], index=False)
    frame.drop([90, 102]).to_parquet(paths["market"], index=False)
    data = structure.build(paths, SYMBOL, dates[60], dates[110])
    assert data["bars"][30]["status"] == "missing" and not data["bars"][30]["is_closed"]
    assert data["bars"][42]["source"] == "exchange" and data["bars"][42]["status"] == "suspended"
    assert data["bars"][42]["volume"] is None and data["bars"][42]["close"] is None
    daily = data["layers"]["frequencies"]["日线"]
    assert not any(p["start_time"] < dates[90] < p["end_time"] for p in daily["pens"])
    first = next(r for r in daily["indicators"]["rows"] if r["time"] == dates[91])
    assert first["ma5"] is None and first["relative_volume20"] is None
    assert data["technical"]["latest"]["score"] is None
    empty = structure.build(paths, SYMBOL, dates[102], dates[102])
    assert empty["status"] == "unavailable" and empty["technical"]["latest"]["score"] is None
    assert empty["bars"][0]["amount"] is None


def test_unverified_adjustment_cannot_create_trend_and_reject_conflicting_status(source):
    paths, frame, dates = source
    frame.loc[100, "adjusted_verified"] = False
    frame.to_parquet(paths["market"], index=False)
    data = structure.build(paths, SYMBOL, dates[90], dates[100])
    assert data["technical"]["latest"]["score"] is None and data["bars"][-1]["is_closed"]
    pd.DataFrame(
        [{"stock": SYMBOL, "date": frame.date[98], "market_status": "delisted", "source": "exchange"}]
    ).to_parquet(paths["status"], index=False)
    with pytest.raises(ValueError, match="冲突"):
        structure.build(paths, SYMBOL, dates[90], dates[100])


def test_duplicate_or_unbound_exchange_calendar_rejected(source):
    paths, frame, dates = source
    pd.concat([frame, frame.iloc[:1]]).to_parquet(paths["market"], index=False)
    with pytest.raises(ValueError, match="重复"):
        structure.build(paths, SYMBOL, dates[0], dates[10])
    structure.latent_api._calendar_path().write_text("tamper", encoding="utf-8")
    with pytest.raises(ValueError, match="日历"):
        structure.build(paths, SYMBOL, dates[0], dates[10])
