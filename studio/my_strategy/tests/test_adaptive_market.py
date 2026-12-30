import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import adaptive_market as am
from my_strategy.research_workbench import factor_library as library


def _market():
    rng = np.random.default_rng(431)
    dates = pd.bdate_range("2024-01-02", periods=65)
    close = 10 * (1 + rng.normal(0.0, 0.015, (len(dates), 12))).cumprod(axis=0).ravel()
    volume = rng.uniform(1000.0, 100000.0, len(close))
    market = pd.DataFrame(
        {
            "date": dates.repeat(12),
            "stock": np.tile([str(i) for i in range(12)], len(dates)),
            "industry": np.tile(["A"] * 5 + ["B"] * 5 + [None, "unknown"], len(dates)),
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": volume,
            "amount": volume * close,
        }
    )
    bench = pd.DataFrame(
        {"date": dates, "open": 100.0, "close": 100.0 * (1 + rng.normal(0, 0.005, len(dates))).cumprod()}
    )
    return market, bench


def test_factors_and_soft_states_are_prefix_invariant_and_bound_to_calendar():
    market, bench = _market()
    factors, states = library.build(market, bench)
    cutoff = bench.date.iloc[-6]
    prefix = market[market.date <= cutoff].copy()
    prefix["future_return"] = 1e8
    before, history = library.build(prefix, bench[bench.date <= cutoff])
    pd.testing.assert_frame_equal(factors.loc[prefix.index], before)
    pd.testing.assert_frame_equal(states[states.date <= cutoff], history)
    assert factors.index.equals(market.index) and tuple(factors) == library.FACTORS
    eligible = factors.loc[market.date.eq(market.date.max())]
    assert eligible.iloc[:10].notna().all(axis=None)
    assert eligible.f_industry.tail(2).isna().all()
    assert eligible.drop(columns="f_industry").tail(2).notna().all(axis=None)
    assert factors.stack().dropna().between(0, 1).all()
    assert states.date.equals(bench.date)
    assert states.risk.between(0, 1).all() and states.state.isin(library.STATES).all()
    assert states[list(library.DIMENSIONS)].stack().between(0, 100).all()
    np.testing.assert_allclose(states[list(library.PROBABILITIES)].sum(axis=1), 1)
    assert states.loc[0, "warmup"] and not states.iloc[-1].warmup


def test_missing_quotes_interrupt_windows_unknown_industry_stays_missing_and_shock_is_flagged():
    market, bench = _market()
    market.loc[market.stock.eq("0") & market.date.eq(bench.date.iloc[-10]), "close"] = np.nan
    bench.loc[bench.index[-1], "close"] *= 0.9
    factors, states = library.build(market.assign(industry="unknown"), bench)
    assert factors.f_industry.isna().all() and states.rotation.eq(50).all()
    assert factors.f_momentum.iloc[-12:].isna().sum() == 1
    assert factors.f_defense.iloc[-12:].isna().sum() == 1
    assert states.anomaly.iloc[-1] and states.risk.iloc[-1] > states.risk.iloc[-2]


def test_invalid_market_and_calendar_fail_closed():
    market, bench = _market()
    with pytest.raises(ValueError, match="股票日"):
        library.build(pd.concat([market.iloc[:1], market]), bench)
    with pytest.raises(ValueError, match="交易日"):
        library.build(market, bench.drop(index=4))
    for field, value in (("high", 1.0), ("amount", -1.0), ("close", float("inf"))):
        with pytest.raises(ValueError, match="价格"):
            library.build(market.assign(**{field: value}), bench)


def _frame():
    market, bench = _market()
    dates = bench.date
    frame = market[["date", "stock", "industry"]].copy()
    frame["state"] = np.where(frame.date.eq(dates[0]), "下跌", "温和上涨")
    frame["fold"] = np.where(frame.date < dates[40], "oos_1", np.where(frame.date < dates[60], "oos_2", "live"))
    frame["end5"] = frame.date.map(dates.set_axis(dates).shift(-6))
    frame["y5"] = frame.industry.map({"A": 0.02, "B": -0.02}).where(frame.end5.notna())
    frame["knn_v2"] = 0.33
    rng = np.random.default_rng(49)
    frame[list(library.FACTORS)] = rng.random((len(frame), len(library.FACTORS)))
    return frame


def test_conditional_neighbors_group_support_strict_maturity_and_reproducible_order():
    frame = _frame()
    scores = am.conditional_knn(frame)
    audit = scores.attrs["audit"]
    json.dumps(audit, allow_nan=False)
    assert scores.index.equals(frame.index) and scores.between(0.0, 1.0).all()
    assert audit["predicted"] > 0 and audit["predicted"] + audit["fallback"] == len(frame)
    assert all(b["trained_through"] is None or b["trained_through"] < b["start"] for b in audit["blocks"])
    assert scores[frame.industry.isna() | frame.industry.eq("unknown")].eq(0.33).all()
    assert scores[frame.date < frame.date.unique()[20]].eq(0.33).all()
    live = frame.fold.eq("live")
    assert scores[live & frame.industry.eq("A")].min() > scores[live & frame.industry.eq("B")].max()
    changed = frame.copy()
    cutoff = frame.date.unique()[40]
    changed.loc[(frame.end5 >= cutoff) | frame.state.eq("下跌"), "y5"] *= -10000
    prefix = changed.loc[changed.date < frame.date.unique()[50]]
    replay = am.conditional_knn(prefix.sort_values(["date", "stock"], ascending=[True, False]))
    np.testing.assert_allclose(scores.loc[prefix.index], replay.reindex(prefix.index))
    missing = frame.loc[live].copy()
    missing["y5"], missing["end5"], missing["knn_v2"] = np.nan, pd.NaT, np.nan
    assert am.conditional_knn(missing).isna().all()


def test_bad_neighbor_inputs_rejected():
    frame = _frame()
    with pytest.raises(ValueError, match="开发折"):
        am.conditional_knn(frame.assign(fold="oos_3"))
    with pytest.raises(ValueError, match="标签"):
        am.conditional_knn(frame.assign(end5=frame.date))
    with pytest.raises(ValueError, match="分位数"):
        am.conditional_knn(frame.assign(f_volume=2.0))
    with pytest.raises(ValueError, match="股票日"):
        am.conditional_knn(pd.concat([frame, frame.tail(1)], ignore_index=True))
