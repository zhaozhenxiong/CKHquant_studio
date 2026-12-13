from __future__ import annotations

import pandas as pd
import pytest

from my_strategy.research_workbench import risk_warning_audit


def _capped_bars(sessions: int = 30) -> pd.DataFrame:
    closes = [10.0]
    for position in range(sessions):
        closes.append(closes[-1] * (1.05 if position % 2 == 0 else 0.95))
    dates = pd.bdate_range("2025-01-02", periods=sessions + 1)
    return pd.DataFrame({"date": dates, "open": closes, "high": closes, "low": closes, "close": closes})


def test_band_evidence_accepts_a_two_sided_five_percent_window():
    bars = _capped_bars()
    day = bars["date"].iloc[-1]
    evidence = risk_warning_audit.band_evidence(bars, day.date().isoformat())
    assert evidence["window_sessions"] == 29
    assert evidence["max_up"] == pytest.approx(0.05)
    assert evidence["min_down"] == pytest.approx(-0.05)
    assert evidence["days_near_upper"] >= 2 and evidence["days_near_lower"] >= 2
    assert evidence["consistent_with_5pct_band"] is True


def test_band_evidence_rejects_a_window_that_traded_through_the_cap():
    bars = _capped_bars()
    bars.loc[5, ["high", "close"]] = bars.loc[4, "close"] * 1.09
    evidence = risk_warning_audit.band_evidence(bars, bars["date"].iloc[-1].date().isoformat())
    assert evidence["max_up"] > 0.05
    assert evidence["consistent_with_5pct_band"] is False


def test_band_evidence_ignores_the_session_under_review():
    bars = _capped_bars()
    last = bars.index[-1]
    bars.loc[last, ["open", "high", "low", "close"]] = bars.loc[last - 1, "close"] * 1.09
    evidence = risk_warning_audit.band_evidence(bars, bars["date"].iloc[last].date().isoformat())
    assert evidence["max_up"] == pytest.approx(0.05)
    assert evidence["consistent_with_5pct_band"] is True


def test_summarize_and_boundary_fills_report_unknown_status_without_claiming_it():
    orders = pd.DataFrame({
        "date": ["2025-07-01", "2025-07-02", "2025-07-03", "2025-07-04"],
        "stock": ["002816.SZ", "600000.SH", "600289.SH", "600070.SH"],
        "board": ["sz_main", "sh_main", "sh_main", "sh_main"],
        "side": ["BUY", "BUY", "SELL", "BUY"],
        "limit_basis": ["approximate_board_limit", "approximate_board_limit",
                        "verified_risk_warning_limit", "approximate_board_limit"],
        "limit_pct_used": [0.10, 0.10, 0.05, 0.10],
        "filled_shares": [6100, 0, 2000, 500],
        "risk_warning_status": ["unknown", "unknown", "confirmed", "unknown"],
        "risk_warning_source": [None, None, "https://example.invalid/a", None],
        "possible_risk_warning_boundary": [True, False, False, True],
    })
    summary = risk_warning_audit.summarize(orders)
    assert summary == {
        "fills": 3, "unknown_status_fills": 2, "confirmed_status_fills": 1,
        "approximate_limit_fills": 2, "verified_limit_fills": 1, "boundary_fills": 2,
    }
    flagged = risk_warning_audit.boundary_fills(orders)
    assert flagged["stock"].tolist() == ["002816.SZ", "600070.SH"]
    assert set(flagged["risk_warning_status"]) == {"unknown"}
