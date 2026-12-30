"""Research-only RAG coverage properties."""
import pandas as pd
import pytest

from my_strategy.research_workbench import rag_window_study as study


def test_observed_windows_honor_factor_dates_and_neighbor_support():
    dates = pd.bdate_range("2025-01-01", periods=122)
    bars = pd.DataFrame(dict(stock="a", date=dates, close=10., open=10., high=11., low=9.))
    adjusted = pd.DataFrame(dict(stock="a", date=dates, factor_effective_date=dates[0], hfq_factor=1.))
    adjusted.loc[dates >= dates[92], ["factor_effective_date", "hfq_factor"]] = dates[92], 2.
    rag = pd.DataFrame(dict(stock=["a"], rag_q50=.05, rag_neighbors=30))
    day = dates[119].date().isoformat()
    row = study._compare(bars, adjusted, rag, day, 30).iloc[0]
    assert row.published and row.pit_60 and row.multi_window == 20
    assert row.segment == 28 and not row.raw_60 and row.dynamic_scale == 0
    adjusted.loc[100, "factor_effective_date"] = dates[101]
    with pytest.raises(ValueError):
        study._compare(bars, adjusted, rag, day, 30)
    adjusted = adjusted.drop(index=100)
    row = study._compare(bars, adjusted, rag, day, 30).iloc[0]
    assert not row.pit_60 and not row.raw_60 and row.multi_window == 0
    row = study._compare(bars, adjusted, rag.assign(rag_neighbors=15), dates[90].date().isoformat(), 30).iloc[0]
    assert row.raw_60 and row.pit_60 and row.dynamic_scale == .5
