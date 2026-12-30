"""Technical trend readings must stay independent of the V2 expert gate and score clock."""
from hashlib import sha256
import json
import sqlite3

import pandas as pd
import pytest

from my_strategy.research_workbench import expert_tail_replay as tail, stock_trend as trend

SYMBOL = "002436.SZ"
INDEX = pd.bdate_range("2026-12-01", periods=17)
DAYS = INDEX.strftime("%Y-%m-%d").tolist()
POLICY = dict(atr_period=14, multiplier=3., atr_method="sma", ema_period=0)


def panel():
    return pd.DataFrame(dict(high=11., low=9., close=10., factor=2.), index=INDEX[:15])


def test_strength_is_causal_and_uses_the_unfiltered_direction():
    prices = panel().reindex(INDEX)
    prices.iloc[15] = [3., 1., 2., 2.]
    prices.iloc[16] = [40., 20., 30., 2.]
    closes = dict(zip(DAYS, prices.close / 2))
    gates, readings = trend._observe(prices, dict(POLICY, ema_period=2), closes)
    assert gates[DAYS[14]][0] == 0
    assert readings[DAYS[13]]["trend_strength"] is None
    assert readings[DAYS[14]] == dict(trend_strength=.875, trend_direction=1,
                                      trend_band=2., trend_strength_reason=None)
    assert readings[DAYS[15]]["trend_direction"] == -1
    assert 0 < readings[DAYS[15]]["trend_strength"] < .5
    assert readings[DAYS[15]]["trend_band"] > 1.
    assert trend._observe(prices.iloc[:-1], POLICY, closes)[1] == {d: readings[d] for d in DAYS[:-1]}
    json.dumps(readings, allow_nan=False)


def test_mismatch_missing_prices_and_zero_atr_never_become_a_score():
    day = DAYS[14]
    for prices, raw, reason in [(panel().assign(st_direction=-1.), 5., "归档"),
                                (panel(), 5.5, "不符"), (panel(), None, "原价"),
                                (panel().assign(high=10., low=10.), 5., "ATR")]:
        result = trend._observe(prices, POLICY, {day: raw})[1][day]
        assert result["trend_strength"] is result["trend_band"] is result["trend_direction"] is None
        assert reason in result["trend_strength_reason"]


@pytest.fixture
def published(tmp_path, monkeypatch):
    """Freeze a 15-session panel, a 1-day scored vintage and a 2-day verified HFQ publication."""
    monkeypatch.setattr(trend, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(trend.rounds, "load", lambda _: dict(trend=dict(
        mode="supertrend", source_run_id="test", source_config_sha256="test")))
    monkeypatch.setattr(trend.latent_api, "_run_folder", lambda _: tmp_path)
    monkeypatch.setattr(trend.v2_center, "_verified", lambda *a: tmp_path)
    monkeypatch.setattr(trend.latent_api, "_read", lambda _: {"trend_training": POLICY})
    monkeypatch.setattr(trend, "_panel_file", lambda *a: tmp_path)
    monkeypatch.setattr(trend, "_panel", lambda *a: panel())
    monkeypatch.setattr(trend.chart, "_calendar", lambda: tuple(DAYS))
    monkeypatch.setattr(trend.chart, "_connection", lambda: sqlite3.connect(":memory:"))
    raw = pd.DataFrame(dict(date=INDEX[-2:], trade_open=1., trade_close=1., trade_low=.5, trade_high=1.5,
                            volume=100., has_trade_price=1))
    monkeypatch.setattr(trend.chart, "_read_bars", lambda *a: raw)
    adjusted = pd.DataFrame(dict(stock=SYMBOL, date=DAYS[-2:], open=2., high=3., low=1., close=2.,
                                 hfq_factor=2., factor_effective_date=DAYS[0]))
    archived = tmp_path / "pinned.parquet"
    adjusted.iloc[:1].to_parquet(archived)
    monkeypatch.setattr(trend, "_batches", lambda *a: [([DAYS[15]], INDEX[15:16], {}, archived)])
    monkeypatch.setattr(tail, "TAIL_HFQ", tmp_path / "verified_tail_hfq.parquet")
    folder = tmp_path / "versions" / "next"
    folder.mkdir(parents=True)
    price, reference = folder / tail.TAIL_HFQ.name, folder / tail.TAIL_REFERENCE.name
    adjusted.to_parquet(price)
    reference.write_bytes(b"test")
    manifest = folder / "manifest.json"
    files = {p.name: sha256(p.read_bytes()).hexdigest() for p in (price, reference)}
    manifest.write_text(json.dumps(dict(files=files)))
    (tmp_path / "current.json").write_text(json.dumps(dict(
        version="next", manifest_sha256=sha256(manifest.read_bytes()).hexdigest())))
    return raw, price, archived


def explain(first=14):
    history = [dict(date=d, close=5. if d == DAYS[14] else 1., score=.8 if d != DAYS[16] else None,
                    trend=None) for d in DAYS[first:]]
    detail, coverage = trend.explain(dict(round_id="test"), dict(source_end=DAYS[15]), SYMBOL, history,
                                     {DAYS[15]: {"trend_weight": 0.}}, DAYS[16])
    return history, detail, coverage


def test_unscored_day_uses_full_history_without_changing_expert_participation(published):
    history, detail, coverage = explain()
    assert coverage["available"] == 0 and coverage["excluded"] == 1
    assert coverage["strength_available"] == 3 and coverage["strength_last"] == DAYS[-1]
    assert history[1]["trend_status"] == "excluded" and history[1]["trend_weight"] == 0.
    assert history[-1]["score"] is history[-1]["trend"] is None
    assert detail["trend_status"] == "missing" and detail["trend_weight"] is None
    assert 0 < detail["trend_strength"] < .5
    assert explain(16)[1] == detail
    json.dumps([history, detail, coverage], allow_nan=False)


def test_unverified_current_prices_never_change_frozen_readings(published):
    raw, price, _ = published
    expected = explain()[0][:2]
    raw.loc[0, "trade_high"] = 1.6  # The prior session is needed even for a single-day query.
    assert explain(16)[1]["trend_strength"] is None
    raw.loc[0, "trade_high"] = 1.5
    price.write_bytes(b"changed after publication")
    history, detail, coverage = explain()
    assert history[:2] == expected
    assert detail["trend_strength"] is None and detail["trend_strength_reason"]
    assert coverage["strength_available"] == 2 and coverage["strength_last"] == DAYS[15]


def test_active_hfq_cannot_substitute_for_a_missing_scored_batch(published):
    _, _, archived = published
    archived.unlink()
    history, _, coverage = explain()
    assert history[1]["trend_strength"] is None and history[1]["trend_strength_reason"]
    assert history[2]["trend_strength"] is not None and coverage["strength_available"] == 2
