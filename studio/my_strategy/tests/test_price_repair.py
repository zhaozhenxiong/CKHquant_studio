"""PIT inputs, dual-source checks, matched rankings and immutable report reads."""

import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import price_repair as repair, price_repair_inputs as inputs


def _fixture():
    dates = pd.bdate_range("2025-01-01", periods=35)
    n = len(dates)
    panel = pd.DataFrame({"date": dates, "stock": "003012.SZ", "has_trade_price": True,
                          "volume": 100, "amount": np.nan, "feature_volume": np.nan, "suspended": False,
                          "market_status": None, "provider_preclose": np.nan, "prev_trade_close": 9.,
                          "signal_eligible": False, "reference_verified": False})
    reference = panel[inputs.KEY].assign(volume=10000, amount=100000., source="sina_klc_reported", preclose=10.)
    for col in inputs.OHLC:
        panel["trade_" + col] = 9.
        panel[col] = np.nan
        reference[col] = 10.
    for feature in inputs.FEATURES:
        panel[feature] = np.nan
    independent = reference.drop(columns=["source", "preclose"])
    events = pd.DataFrame({"stock": ["003012.SZ"] * 2, "effective_date": dates[[0, n-1]],
                           "hfq_factor": [1.2, 1.5]})
    return panel, reference, independent, events


def test_uses_dated_factors_and_waits_for_twenty_adjacent_returns():
    data = _fixture()
    original = data[0].copy()
    x = inputs.audit(*data)
    result = inputs.rebuild(x, pd.DatetimeIndex(original.date))
    assert x.repaired.all() and result.close.iloc[-2] == 12.
    assert result.close.iloc[-1] == 15.
    assert result.volatility_20d.iloc[:20].isna().all()
    assert result.volatility_20d.iloc[20] == 0
    pd.testing.assert_frame_equal(data[0], original)
    data[3].loc[1, "hfq_factor"] = 15.
    changed = inputs.rebuild(inputs.audit(*data), pd.DatetimeIndex(original.date))
    pd.testing.assert_frame_equal(changed.iloc[:-1], result.iloc[:-1])


@pytest.mark.parametrize("problem", ["amount", "volume", "close", "future", "suspension", "missing"])
def test_unproven_or_suspended_quotes_are_not_replaced(problem):
    panel, reference, independent, events = _fixture()
    if problem == "future":
        events = events.tail(1)
    elif problem == "suspension":
        panel.loc[0, "suspended"] = True
    elif problem == "missing":
        independent = independent.iloc[1:]
    else:
        independent.loc[0, problem] += 1
    x = inputs.audit(panel, reference, independent, events)
    assert not x.repaired.iloc[0] and x.repair_blocker.iloc[0]
    assert x.repaired.iloc[-1]


def test_rank_is_same_day_full_pool_with_stock_tie_break():
    frame = pd.DataFrame({"date": ["d1", "d1", "d1", "d2"], "stock": ["B", "A", "C", "A"],
                          "signal_eligible": [True, True, False, True],
                          "return_5d": [1., 1., 2., 99.], "volatility_20d": [.1, .1, .1, .2]})
    ranked = repair._rank(frame)
    assert ranked.loc[1, "rank"] == 1 and ranked.loc[0, "rank"] == 2
    assert ranked.loc[0, "pool_size"] == 2 and 2 not in ranked.index
    pd.testing.assert_frame_equal(ranked.iloc[:2], repair._rank(frame.iloc[:3]))


def test_read_only_lookup_verifies_index_report_and_daily_receipt(monkeypatch, tmp_path):
    key = "20261221-110935-692684-20261218-price-repair-study-abc123"
    root = tmp_path / "runs" / key
    monkeypatch.setattr(repair, "INDEX", tmp_path / "latest.json")
    monkeypatch.setattr(repair, "ARTIFACT_ROOT", tmp_path)
    assert repair.summary()["status"] == "unavailable"
    assert not repair.INDEX.exists()
    day = "2026-01-05"
    frame = pd.DataFrame([dict(stock="003012.SZ", date=day, reason="price_mismatch", score=.4, rank=1),
                          dict(stock="003013.SZ", date=day, reason="eligible", score=.4, rank=2)])
    file_sha = repair._save(root, repair.SERIES, frame)
    (root / "reports").mkdir()
    (root / repair.REPORT).write_text(json.dumps(dict(
        run_id=key, status="ready", snapshot_id="test", start=day, end=day, research_only=True,
        files={repair.SERIES: file_sha})))
    repair.INDEX.write_text(json.dumps(dict(run_id=key, sha256=inputs.digest(root / repair.REPORT))))
    row = repair.symbol("003012.SZ", day, day)["rows"][0]
    assert row["reason_label"] == "成交价与参考不一致"
    assert (row["rank_from"], row["rank_to"]) == (1, 2)
    assert repair.symbol("600000.SH", day, day)["rows"] == []
    (root / repair.SERIES).write_bytes(b"changed")
    assert repair.summary()["status"] == "unavailable"
    assert repair.symbol("003012.SZ", day, day)["rows"] == []
    with pytest.raises(ValueError):
        repair.symbol("../", day, day)
