"""Continuous stock diagnostics respect the close, every intervening session and frozen scores."""
import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import stock_trend as trend, trend_components


POLICY = dict(atr_period=14, multiplier=3., atr_method="sma", ema_period=0)


def prices(size=360):
    index = pd.bdate_range("2024-05-20", periods=size)
    x = np.arange(size)
    close = 25 + np.sin(x / 8) + np.cos(x / 23) + .1 * np.sin(x / 2)
    return pd.DataFrame(dict(high=close + .3, low=close - .2, close=close, factor=2.), index=index)


def observe(frame, indexes):
    closes = {str(frame.index[i].date()): frame.close.iloc[i] / 2 for i in indexes}
    return trend._observe(frame, POLICY, closes, focus=next(reversed(closes)))[1]


def test_diagnostic_survives_all_states_and_does_not_change_gates():
    frame = prices()
    rows = observe(frame, range(260, len(frame)))
    assert {row["daily_trend_state"] for row in rows.values()} == {"up", "sideways", "down"}
    assert all(0 < row["trend_strength"] < 1 and 0 <= row["trend_knn_monitor"] <= 1 for row in rows.values())
    assert len({row["trend_knn_monitor"] for row in rows.values()}) > 50
    assert all(not row["trend_knn_monitor_reason"] and not row["daily_trend_reason"] for row in rows.values())
    last = rows[next(reversed(rows))]
    info = last["trend_knn_monitor_detail"]
    assert info["neighbor_count"] == 24 and 24 <= info["sample_count"] <= 250
    assert info["max_label_end"] < str(frame.index[-1].date())
    nearest = info["neighbors"]
    assert len(nearest) == 24
    assert max(r["label_end"] for r in nearest) <= info["max_label_end"]
    for r in nearest:
        i = frame.index.get_loc(r["date"])
        assert r["label_end"] == str(frame.index[i + 5].date())
        assert r["return_5d"] == pytest.approx(frame.close.iloc[i + 5] / frame.close.iloc[i] - 1)
    weights = [1 / (.1 + r["distance"]) for r in nearest]
    assert last["trend_knn_monitor"] == pytest.approx(np.average([r["return_5d"] > 0 for r in nearest], weights=weights))
    day = next(reversed(rows))
    assert observe(frame, [-1])[day] == last
    assert trend.states(frame, POLICY) == trend._observe(frame, POLICY, {day: frame.close.iloc[-1]/2}, focus=day)[0]
    json.dumps(rows, allow_nan=False)


def test_same_day_and_future_labels_are_never_used():
    frame = prices()
    before = observe(frame.iloc[:300], [-1])
    frame.iloc[300:] = np.nan
    assert before == observe(frame, [299])
    point = next(iter(before.values()))
    assert point["trend_knn_monitor_detail"]["max_label_end"] == str(frame.index[298].date())
    assert all(r["label_end"] < str(frame.index[299].date())
               for r in point["trend_knn_monitor_detail"]["neighbors"])


def test_split_changes_raw_price_but_not_hfq_momentum_or_neighbor_outcomes():
    frame = prices()
    day = str(frame.index[-1].date())
    original = observe(frame, [-1])[day]
    frame.loc[frame.index[-3]:, "factor"] = 4.
    split = trend._observe(frame, POLICY, {day: frame.close.iloc[-1] / 4}, focus=day)[1][day]
    for key in ("trend_knn_monitor", "trend_knn_monitor_detail", "daily_trend_detail", "trend_strength"):
        assert split[key] == original[key]
    assert split["daily_trend_detail"]["price_basis"] == split["trend_knn_monitor_detail"]["price_basis"] == "hfq"
    assert split["daily_trend_detail"]["return_5d"] == pytest.approx(frame.close.iloc[-1] / frame.close.iloc[-6] - 1)
    assert split["trend_band"] == pytest.approx(original["trend_band"] / 2)


@pytest.mark.parametrize("gap", ["suspended", "bad_factor", "invalid_range"])
def test_no_neighbor_or_label_crosses_incomplete_prices(gap):
    frame = prices()
    last, hole = frame.index[-1], frame.index[-50]
    if gap == "suspended":
        frame.loc[hole] = np.nan
    elif gap == "bad_factor":
        frame.loc[hole, "factor"] = 0.
    else:
        frame.loc[hole, "low"] = frame.loc[hole, "high"] + 1.
    row = observe(frame, [-1])[str(last.date())]
    info = row["trend_knn_monitor_detail"]
    assert info["sample_count"] == 245 - 26
    for record in info["neighbors"]:
        signal = frame.index.get_loc(record["date"])
        assert not frame.index[signal - 20] <= hole <= pd.Timestamp(record["label_end"])
    assert observe(frame.iloc[:-45], [-1])[str(frame.index[-46].date())]["trend_knn_monitor"] is None


def test_daily_momentum_and_fallback_fail_closed():
    flat = prices().assign(high=12., low=8., close=10.)
    day = str(flat.index[-1].date())
    row = observe(flat, [-1])[day]
    assert row["daily_trend_state"] == "sideways"
    assert row["trend_knn_monitor"] is None and row["trend_knn_monitor_reason"]
    bars = prices(35)
    early = next(iter(observe(bars, [-1]).values()))
    assert early["trend_strength"] is not None and early["trend_knn_monitor"] is None
    assert early["trend_knn_monitor_reason"]
    bars.iloc[-19] = np.nan
    interrupted = next(iter(observe(bars, [-1]).values()))
    assert interrupted["daily_trend_state"] == "unavailable" and interrupted["trend_knn_monitor"] is None
    assert interrupted["daily_trend_reason"]
    mismatch = trend._observe(flat, POLICY, {day: 7.}, focus=day)[1][day]
    assert mismatch["trend_strength"] is None and mismatch["trend_knn_monitor"] is None
    assert "不符" in mismatch["daily_trend_reason"]


def test_explain_keeps_frozen_scores_and_separates_missing_from_excluded(monkeypatch):
    frame = prices()
    monkeypatch.setattr(trend.rounds, "load", lambda _: {"trend": dict(
        mode="supertrend", source_run_id="test", source_config_sha256="test")})
    monkeypatch.setattr(trend.latent_api, "_run_folder", lambda _: "test")
    monkeypatch.setattr(trend.v2_center, "_verified", lambda *a: "test")
    monkeypatch.setattr(trend.latent_api, "_read", lambda _: {"trend_training": POLICY})
    monkeypatch.setattr(trend, "_panel_file", lambda *a: "test")
    monkeypatch.setattr(trend, "_panel", lambda *a: frame)
    sessions = [d for d, (gate, _) in trend.states(frame, POLICY).items() if gate == -1][-2:]
    history = [dict(date=d, close=frame.close.loc[d]/2, trend=None, score=.74 if i == 0 else None)
               for i, d in enumerate(sessions)]
    original = [row.copy() for row in history]
    detail, coverage = trend.explain({"round_id":"test"}, {"source_end":sessions[-1]}, "002436.SZ",
                                     history, {sessions[0]: {"trend_weight":0.}}, sessions[-1])
    assert coverage["strength_available"] == coverage["monitor_available"] == 2
    assert coverage["available"] == 0
    assert history[0]["trend_status"] == "excluded" and history[0]["trend_contribution"] == 0
    assert history[1]["trend_status"] == "missing" and history[1]["trend_contribution"] is None
    for row, frozen in zip(history, original, strict=True):
        assert {k: row[k] for k in frozen} == frozen
        assert "trend_knn_monitor_detail" not in row and "daily_trend_detail" not in row
    assert detail["trend_strength"] == history[-1]["trend_strength"]
    assert detail["trend_knn_monitor_detail"]["sample_count"] >= 24
    json.dumps([history, detail, coverage], allow_nan=False)


@pytest.mark.parametrize(("method", "count", "status"), [
    ("neighbor", 24, "neighbor"), ("neighbor", 0, "unavailable"), ("unknown", None, "unavailable"),
    ("conditional_fallback", 0, "fallback"),
])
def test_archived_fallback_remains_auditable_without_claiming_a_prediction(method, count, status):
    archived = dict(trend_mode="multi", trend_knn_method=method, trend_knn_neighbor_count=count,
                    trend_knn_rank=.493, trend_multimodal_rank=.74,
                    trend_knn_weight=0., trend_multimodal_weight=1.)
    result = trend_components.published(archived, .74)
    assert result["knn_status"] == status
    assert bool(result["knn_status_reason"]) == (status != "neighbor")
    assert result["knn_rank"] == .493 and result["knn_weight"] == 0.
