"""A V2 trend account must be explainable independently of the account-wide KNN."""
import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import stock_trend, trend_components, trend_health, trend_policy


def sample():
    days = pd.bdate_range("2026-11-01", periods=7)
    result = pd.DataFrame([dict(date=day, stock=str(stock), knn_rank=.5 if stock else .2,
                                multimodal_rank=stock/5+.1, supertrend_eligible=True,
                                knn_method="conditional_fallback" if stock else "neighbor",
                                knn_neighbor_count=0 if stock else 12, knn_mean_distance=np.nan if stock else .4,
                                target=(stock+1)/20, label_end=day+pd.offsets.BDay(2))
                           for day in days for stock in range(5)])
    return result.assign(regime_trend_weight=.3), days.strftime("%Y-%m-%d").tolist()


def test_monitor_coverage_maturity_and_missing_sessions():
    rows, days = sample()
    rows = rows.assign(mode="legacy", trend=.4, knn_weight=.68)
    rows.loc[rows.date.eq(days[-1]), ["knn_method", "knn_neighbor_count"]] = [None, np.nan]
    result = trend_health.measure(rows, days)
    assert result["high_streak"] == len(days) and result["ic_days"] == len(days)-2
    assert result["distribution"][5] == 4 and result["reasons"] == {"unknown": 5}
    first, *_, latest = result["history"]
    assert first["coverage"] == .2 and first["fallback"] == 4 and first["distance"] == pytest.approx(.4)
    assert first["ic"] is None and result["history"][2]["ic"] > 0
    assert latest["coverage"] is None and latest["fallback"] is None and latest["known"] == 0
    assert latest["tie"] == .8 and latest["largest"] == 4
    for key in ("coverage", "fallback", "distance"):
        assert latest[key] is None
    json.dumps(result, allow_nan=False)
    later = rows[~rows.date.eq(days[2])]
    result = trend_health.measure(later, days)
    assert result["high_streak"] == 4 and result["history"][2]["tie"] is None
    with pytest.raises(ValueError):
        trend_health.measure(pd.concat([rows, rows]), days)


def test_new_projection_pins_components_and_skips_bad_scores():
    rows, days = sample()
    projected = trend_policy.combine(rows)
    stock = projected[projected.stock.eq("0")]
    inputs = {r["date"].date().isoformat(): r for r in stock.to_dict("records")}
    ticks = [dict(date=d, trend=inputs[d]["trend"], score=.6) for d in days]
    for item in inputs.values():
        item["trend_weight"] = .3
    detail, coverage = stock_trend.explain(None, {}, "0", ticks, inputs, days[-1])
    proof = detail["trend_components"]
    assert proof["knn_weight"] == 0 and proof["multimodal_weight"] == 1 and proof["reason"] == "knn_degraded"
    assert proof["knn_method"] == "neighbor" and proof["knn_mean_distance"] == pytest.approx(.4)
    assert all(row["trend_knn_rank"] == .2 and row["trend_multimodal_rank"] == .1 for row in ticks)
    assert coverage["available"] == len(days)
    bad = inputs[days[-1]]
    assert not trend_components.published(bad, .9)
    assert not trend_components.published(dict(bad, trend_knn_weight=1), .1)
    assert not trend_components.published(dict(bad, trend_max_label_end=days[-1]), .1)
    assert trend_components.published(dict(bad, trend_max_label_end=days[-2]), .1)["max_label_end"] == days[-2]
    json.dumps(detail, allow_nan=False)


@pytest.mark.parametrize("mode", ["continuous", "multi", "guarded", "off"])
def test_verified_new_archive_takes_precedence_over_legacy_predictions(tmp_path, monkeypatch, mode):
    rows, days = sample()
    rows["knn_confidence"] = 1.
    projected = trend_policy.combine(rows, mode=mode)
    if mode == "off":
        projected["regime_trend_weight"] = 0.
    path = tmp_path / "scores.parquet"
    projected.to_parquet(path, index=False)
    monkeypatch.setattr(stock_trend.rounds, "load", lambda _: {"trend": {}})
    monkeypatch.setattr(trend_components, "legacy_groups", lambda *a: iter(()))
    scores = trend_health._scores([(path,days[0],days[-1],"frozen")], {}, {"round_id":"test"}, days)
    result = trend_health.measure(scores, days)
    first, last = result["history"][0], result["history"][-1]
    assert first["mode"] == mode and last["weight"] == 0 and first["coverage"] == .2
    assert first["active"] == (0 if mode == "off" else 5)
    assert (first["weight"] > 0) == (mode in {"continuous","guarded"})
    assert result["ic_days"] == 0
    json.dumps(result, allow_nan=False)


def test_disabled_and_excluded_are_distinct():
    row = dict(score=.2, trend=None)
    for reason in ["both_unavailable", "off"]:
        assert stock_trend.participation(row, 0., (1, None), reason)["trend_status"] == "disabled"
        assert stock_trend.participation(row, 0., (-1, None), reason)["trend_status"] == "excluded"
    assert stock_trend.participation(row, 0., (1, None), "unknown")["trend_status"] == "unknown"


def test_verified_excess_labels_require_next_open_and_five_day_holding(tmp_path):
    rows, days = sample()
    signals = rows[["stock", "date"]]
    path = tmp_path / "labels.parquet"
    labels = pd.DataFrame({"case_id": ["0:60:" + days[0]], "excess_5": [.11], "end_5": [pd.Timestamp(days[6])]})
    labels.to_parquet(path, index=False)
    joined = trend_health._outcomes(signals, path, days)
    assert joined.target.count() == 1 and joined.target.iloc[0] == .11
    for damaged in [pd.concat([labels, labels]), labels.assign(case_id="0:60:" + days[1])]:
        damaged.to_parquet(path, index=False)
        with pytest.raises(ValueError):
            trend_health._outcomes(signals, path, days)


@pytest.mark.parametrize("method,n", [("neighbor", 12), ("conditional_fallback", 0), ("unknown", None)])
def test_monitored_knn_does_not_contribute_to_multi(method, n):
    row = dict(trend_mode="multi", trend_knn_reason=method, trend_knn_method=method,
               trend_knn_weight=0, trend_multimodal_weight=1, trend_knn_rank=.5,
               trend_multimodal_rank=.7, trend_knn_neighbor_count=n)
    proof = trend_components.published(row, .7)
    assert proof["knn_method"] == (method if n is not None else None)
    assert proof["knn_reason"] == method and proof["knn_weight"] == 0
    assert trend_components.published(row, .564) == {}
