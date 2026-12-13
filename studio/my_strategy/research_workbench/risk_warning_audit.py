"""Evidence audit for fills whose price band came from the approximate board default."""

from __future__ import annotations

import pandas as pd

CAP_TOLERANCE = 0.052
NEAR_LIMIT = 0.048
MIN_SESSIONS = 20


def summarize(orders: pd.DataFrame) -> dict:
    """Count fills by risk-warning status and by how the price band was decided."""
    filled = orders.loc[pd.to_numeric(orders["filled_shares"], errors="coerce").gt(0)]
    return {
        "fills": int(len(filled)),
        "unknown_status_fills": int(filled["risk_warning_status"].eq("unknown").sum()),
        "confirmed_status_fills": int(filled["risk_warning_status"].eq("confirmed").sum()),
        "approximate_limit_fills": int(filled["limit_basis"].eq("approximate_board_limit").sum()),
        "verified_limit_fills": int(filled["limit_basis"].eq("verified_risk_warning_limit").sum()),
        "boundary_fills": int(filled["possible_risk_warning_boundary"].fillna(False).astype(bool).sum()),
    }


def boundary_fills(orders: pd.DataFrame) -> pd.DataFrame:
    """The fills that opened exactly on the 5% band while the 10% default was applied."""
    filled = orders.loc[pd.to_numeric(orders["filled_shares"], errors="coerce").gt(0)]
    flagged = filled.loc[filled["possible_risk_warning_boundary"].fillna(False).astype(bool)]
    return flagged[["date", "stock", "board", "side", "limit_basis", "limit_pct_used",
                    "filled_shares", "risk_warning_status", "risk_warning_source"]].copy()


def band_evidence(bars: pd.DataFrame, day: str, *, window: int = 60) -> dict:
    """Trailing price moves before `day`; a 5% cap is consistent when nothing exceeds it.

    Only sessions strictly before `day` are used, so the answer is what an observer
    could have known at that morning's open.
    """
    ordered = bars.copy()
    ordered["date"] = pd.to_datetime(ordered["date"])
    ordered = ordered.sort_values("date").reset_index(drop=True)
    prior_close = ordered["close"].shift(1)
    up = (ordered["high"] / prior_close - 1).to_numpy(dtype=float)
    down = (ordered["low"] / prior_close - 1).to_numpy(dtype=float)
    cutoff = ordered.index[ordered["date"] >= pd.Timestamp(day)]
    if not len(cutoff):
        raise ValueError(f"行情没有覆盖 {day}")
    start = max(0, int(cutoff[0]) - window)
    window_up, window_down = up[start:cutoff[0]], down[start:cutoff[0]]
    window_up = window_up[~pd.isna(window_up)]
    window_down = window_down[~pd.isna(window_down)]
    return {
        "window_sessions": int(len(window_up)),
        "max_up": float(window_up.max()) if len(window_up) else None,
        "min_down": float(window_down.min()) if len(window_down) else None,
        "days_near_upper": int((window_up >= NEAR_LIMIT).sum()),
        "days_near_lower": int((window_down <= -NEAR_LIMIT).sum()),
        "consistent_with_5pct_band": bool(
            len(window_up) >= MIN_SESSIONS
            and len(window_down) >= MIN_SESSIONS
            and window_up.max() <= CAP_TOLERANCE
            and window_down.min() >= -CAP_TOLERANCE
            and int((window_up >= NEAR_LIMIT).sum()) >= 2
            and int((window_down <= -NEAR_LIMIT).sum()) >= 2
        ),
    }
