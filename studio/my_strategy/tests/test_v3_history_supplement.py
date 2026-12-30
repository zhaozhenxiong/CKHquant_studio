"""Synthetic HFQ and sector evidence only. No vendor connection or production paths."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import v3_history_supplement as hs

STOCK = "601091.SH"
LISTED = pd.Timestamp("2026-09-17")
ACTION = pd.Timestamp("2026-12-02")


def _source(events):
    data = [{"d": str(k.date()), "f": str(v)} for k, v in events.items()]
    text = "var sh601091hfq=" + json.dumps({"data": data, "total": len(data)}) + "\n/* ignored */"
    return {"text": text, "sha256": hashlib.sha256(text.encode()).hexdigest()}


def _bars():
    days = pd.date_range("2026-12-01", periods=3)
    return pd.DataFrame(
        {
            "stock": STOCK,
            "date": days,
            "has_trade_price": True,
            "reference_verified": True,
            "market_status": None,
            "adjusted_verified": False,
            "suspended": False,
            "list_date": LISTED,
            "prev_trade_close": 11.0,
            "provider_preclose": [np.nan, 10.0, np.nan],
            "trade_open": 10.0,
            "trade_close": 11.0,
            "trade_high": 11.0,
            "trade_low": 10.0,
            "volume": 2000.0,
            "amount": 21000.0,
        }
    )


def test_action_cannot_move_backwards_or_pass_without_same_day_confirmation():
    bars = _bars().set_index("date")
    anchor = {LISTED: 1.0}
    history = {LISTED: 1.0, ACTION: 1.1, pd.Timestamp("2026-12-29"): 2.0}
    check = lambda day: hs._decide(day, LISTED, anchor, history, bars)
    assert check(bars.index[0]) == ("confirmed_anchor", LISTED, 1.0)
    assert check(ACTION) == ("confirmed_action", ACTION, 1.1)
    assert check(bars.index[-1]) == ("confirmed_action", ACTION, 1.1)
    bars.at[ACTION, "provider_preclose"] = 9.0
    assert check(bars.index[-1])[0] == "action_mismatch"
    bars.at[ACTION, "provider_preclose"] = np.nan
    assert check(ACTION)[0] == "action_mismatch"
    history[LISTED] = 1.01
    assert check(ACTION)[0] == "archive_conflict"
    assert hs._decide(ACTION, LISTED, {pd.Timestamp("1900-01-01"): 1.0}, history, bars)[2] is None


def test_invalid_symbol_event_or_duplicate_rejected():
    text = _source({LISTED: 1.0})["text"]
    assert hs._events(STOCK, text) == {LISTED: 1.0}
    assert hs._events(STOCK, _source({})["text"]) == {}
    with pytest.raises(ValueError):
        hs._events("001330.SZ", text)
    with pytest.raises(ValueError):
        hs._events(STOCK, _source({LISTED: np.inf})["text"])
    with pytest.raises(ValueError):
        hs._events(STOCK, text.replace('"total": 1', '"total": 2'))
    with pytest.raises(ValueError):
        hs._events(STOCK, _source({LISTED: 1.0, ACTION: 1.0})["text"].replace("2026-12-02", "2026-09-17"))


def test_no_late_capco_classification_fills_earlier_day():
    codes = pd.DataFrame(
        [
            {
                "stock": STOCK,
                "published_on": "2026-09-30",
                "available_at": "2026-09-30",
                "effective_from": "2026-10-01",
                "effective_to": None,
            }
        ]
    )
    rows = pd.DataFrame(
        {"stock": [STOCK, "001330.SZ"], "date": pd.Timestamp("2026-09-30"), "no_industry": True}
    )
    assert hs._industry(rows, codes).tolist() == ["not_yet_effective", "no_verified_classification"]
    with pytest.raises(ValueError):
        hs._industry(rows.assign(date=pd.Timestamp("2026-10-01")), codes)


def test_audit_rejects_disputes_and_unverified_ohlc_even_with_complete_factor_history():
    bars = _bars()
    rows = bars[hs.ev.KEY].assign(no_factor=True, no_industry=True)
    past = pd.DataFrame([{"stock": STOCK, "hfq_factor": 1.0, "effective_date": LISTED}])
    status = pd.DataFrame(
        {"factor_status": ["ready"], "independent_vendor_dispute": ["conflict"]}, index=[STOCK]
    )
    docs = {STOCK: _source({LISTED: 1.0, ACTION: 1.1})}
    codes = pd.DataFrame(columns=["stock", "effective_from", "effective_to", "published_on", "available_at"])
    result, supplement = hs._audit(rows, bars, past, status, docs, codes)
    assert supplement.empty and result.factor_status.eq("vendor_dispute").all()
    status["independent_vendor_dispute"] = None
    bars.at[0, "reference_verified"] = False
    result, supplement = hs._audit(rows, bars, past, status, docs, codes)
    assert result.factor_status.tolist() == ["not_verified", "confirmed_action", "confirmed_action"]
    assert supplement.open.eq(11.0).all() and supplement.factor_effective_date.eq(ACTION).all()
    result, supplement = hs._audit(rows, bars, past, status, {STOCK: _source({})}, codes)
    assert supplement.empty and result.factor_status.eq("no_factor_records").all()
