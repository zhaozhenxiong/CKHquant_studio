"""Verify the RAG inputs remain causal and forward labels obey the calendar."""

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench.evidence_features import (
    HORIZONS,
    VECTOR_DIMENSION,
    WINDOWS,
    build_symbol_cases,
)


def _bars(size=260):
    days = list(pd.bdate_range("2024-01-01", periods=size).strftime("%Y-%m-%d"))
    close = 20 + np.arange(size) * .035 + np.sin(np.arange(size) * .47)
    bars = pd.DataFrame({
        "stock": "000001.SZ", "date": days, "open": close - .03, "high": close + .04,
        "low": close - .06, "close": close, "volume": 500 + np.arange(size) % 11 * 11,
    })
    return bars, days


def _by_window(cases):
    return {case["window"]: case for case in cases}


def test_deterministic_windows_and_prefix_remain_causal():
    bars, days = _bars()
    cutoff = 215
    from_index = _by_window(case for case in build_symbol_cases(bars, days, {}) if case["end"] == days[cutoff])
    prefix = _by_window(build_symbol_cases(bars.iloc[cutoff - 179:cutoff + 1], days[:cutoff + 1], {}, anchor=days[cutoff]))
    changed = bars.copy()
    changed.loc[cutoff + 1:, ["open", "high", "low", "close", "volume"]] *= 30.
    after = _by_window(build_symbol_cases(changed, days, {}, anchor=days[cutoff]))

    assert tuple(prefix) == WINDOWS == tuple(from_index)
    for window in WINDOWS:
        before_case = prefix[window]
        assert before_case["outcomes"] == {}
        assert before_case["start"] == days[cutoff - window + 1]
        assert before_case["calendar_sessions"] == window
        assert before_case["price_basis"] == "unadjusted"
        assert len(before_case["vector"]) == VECTOR_DIMENSION
        assert np.isfinite(before_case["vector"]).all()
        assert all(
            before_case[key] == from_index[window][key] == after[window][key]
            for key in before_case if key != "outcomes"
        )


def test_exact_anchor_refuses_missing_unclosed_and_non_trade_rows():
    bars, days = _bars(100)
    bars["is_closed"] = True
    bars["has_trade_price"] = 1
    bars.loc[70, "is_closed"] = False
    bars.loc[71, "has_trade_price"] = 0
    for index in (70, 71):
        assert build_symbol_cases(bars, days, {}, anchor=days[index]) == []
    cases = _by_window(build_symbol_cases(bars, days, {}, anchor=days[72]))
    assert cases[20]["start"] == days[51]
    assert cases[20]["calendar_sessions"] == 22
    assert all(case["end"] == days[72] for case in cases.values())
    with pytest.raises(ValueError, match="只能有一条"):
        build_symbol_cases(pd.concat([bars, bars.iloc[:1]]), days, {})


def test_forward_paths_observe_exact_market_sessions_and_signed_drawdown():
    bars, days = _bars()
    anchor = 150
    path = [20., 21., 18.9, 20., 21., 22.]
    for index, price in enumerate(path, anchor):
        bars.loc[index, ["open", "high", "low", "close"]] = [price, price + .1, price - .1, price]
    benchmark = {days[anchor]: 100., days[anchor + 5]: 105.}
    results = build_symbol_cases(bars, days, benchmark, anchor=days[anchor])[0]["outcomes"]

    assert tuple(map(int, results)) == HORIZONS
    assert results["5"]["date"] == days[anchor + 5]
    assert results["5"]["return"] == pytest.approx(.10)
    assert results["5"]["relative_return"] == pytest.approx(.05)
    assert results["5"]["max_drawdown"] == pytest.approx(-.10)
    assert results["10"]["relative_return"] is None

    halt = bars.assign(status="tradable")
    halt.loc[anchor + 7, "status"] = "suspended"
    assert build_symbol_cases(halt, days, benchmark, anchor=days[anchor])[0]["outcomes"] == {"5": results["5"]}


def test_proven_corporate_action_break_preserves_normal_large_moves():
    bars, days = _bars()
    split = 170
    bars.loc[split:, ["open", "high", "low", "close"]] *= .5
    raw = build_symbol_cases(bars, days, {}, anchor=days[split - 2])
    assert raw[0]["outcomes"]["5"]["return"] < -.4

    known = bars.assign(corporate_action=False)
    known.loc[split, "corporate_action"] = True
    assert build_symbol_cases(known, days, {}, anchor=days[split - 2])[0]["outcomes"] == {}
    assert build_symbol_cases(known, days, {}, anchor=days[split]) == []
    recovered = build_symbol_cases(known, days, {}, anchor=days[split + 19])
    assert [case["window"] for case in recovered] == [20]
    assert recovered[0]["start"] == recovered[0]["structure"]["history_start"] == days[split]

    quoted = bars.assign(prev_close=bars["close"].shift())
    quoted.loc[split, "prev_close"] *= .5
    assert build_symbol_cases(quoted, days, {}, anchor=days[split - 2])[0]["outcomes"] == {}


def test_wyckoff_today_and_fvg_confirmation_are_precisely_timestamped():
    bars, days = _bars(50)
    bars.loc[:, ["open", "high", "low", "close"]] = [10., 10.2, 9.8, 10.]
    bars["volume"] = 1_000.
    bars.loc[27, ["low", "volume"]] = [9.6, 1_500.]
    bars.loc[29, ["open", "high", "low", "close"]] = [10.7, 10.9, 10.5, 10.8]
    indexed = {case["end"]: case for case in build_symbol_cases(bars, days, {}, stride=5)}
    assert days[27] in indexed
    spring = indexed[days[27]]
    assert "wyckoff:spring" in spring["tags"]
    assert spring["structure"]["wyckoff"]["confirmed_at"] == days[27]

    prior = build_symbol_cases(bars, days, {}, anchor=days[28])[0]
    assert prior["structure"]["fvg"] is None
    assert "wyckoff:spring" not in prior["tags"]

    same_day = build_symbol_cases(bars, days, {}, anchor=days[29])[0]
    assert "ict:fvg_bullish" in same_day["tags"]
    assert "ict:fvg_active" in same_day["tags"]
    assert same_day["structure"]["fvg"]["confirmed_time"] == days[29]
    assert same_day["structure"]["fvg"]["lifecycle"]["evaluated_through"] == days[29]

    later = build_symbol_cases(bars, days, {}, anchor=days[30])[0]
    assert later["structure"]["fvg"]["lifecycle"]["evaluated_through"] == days[30]
    assert later["structure"]["fvg"]["lifecycle"]["status"] == "closed_through"
