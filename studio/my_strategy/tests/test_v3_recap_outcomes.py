"""Verify fixed execution clocks, constrained targets, and missing-sample handling."""

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import v3_recap_outcomes as outcomes


def test_independent_open_sides_never_defer_an_untradeable_sample():
    days = pd.bdate_range("2026-04-01", periods=8)
    tape = pd.DataFrame(
        {
            "date": days,
            "stock": "600001.SH",
            "trade_open": [10, 9, 11, 11, 10, 9, 10, 10],
            "open": np.arange(8, dtype=float) + 25,
            "has_trade_price": True,
            "adjusted_verified": True,
            "volume": 1000,
            "market_status": "tradable",
            "provider_preclose": np.nan,
            "prev_trade_close": 10.0,
            "limit_pct": 0.10,
            "board": "sh_main",
        }
    )
    tape.loc[6, "market_status"] = "suspended"
    result = outcomes._realized(tape, days)[1].iloc[:, 0]
    assert result.iloc[0] == pytest.approx(27 / 26 - 1)
    # Upper bound prevents buying, lower bound prevents selling. No later price is substituted.
    assert result.iloc[1:].isna().all()


def test_invalid_samples_and_ties():
    score = np.array([0.2, 0.9, np.nan, 0.9])
    assert outcomes._order(score).tolist() == [1, 3, 0]
    ranked = np.arange(25, dtype=float)
    assert outcomes._ic(ranked, -ranked) == pytest.approx(-1.0)
    assert np.isnan(outcomes._ic(ranked[:19], ranked[:19]))
    assert np.isnan(outcomes._ic(np.ones(25), ranked))
    y = np.array([0.1, np.nan, -0.05])
    assert outcomes._stats(np.arange(3), y) == pytest.approx((2, 0.025, 0.5))
    assert outcomes._stats(np.arange(3), y, np.array([0.3, 0.5, 0.1])) == pytest.approx((2, 0.025, 0.5))


def test_portfolio_expands_past_concentrated_top_eighty():
    n = 105
    symbols = np.array([f"{i:06d}.SZ" for i in range(n)])
    stamp = pd.Timestamp("2026-04-01")
    marks = {
        stock: outcomes.ex.Mark(10.0, stamp, "sz_main" if i < 80 else "star", f"C{i % 9}")
        for i, stock in enumerate(symbols)
    }
    scores = np.linspace(1, 0, n)
    known = pd.DataFrame({"stock": symbols, "score": scores})
    reference = outcomes.ex._targets(known, marks, stamp, outcomes.engine.STRATEGY)
    portfolio = outcomes._target(symbols, marks, stamp, np.arange(n), scores, "V3-14", None)
    assert len(portfolio) == 20 and portfolio == reference
    assert symbols[80] in portfolio
