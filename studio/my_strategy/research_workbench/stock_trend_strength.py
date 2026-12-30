"""Read-only SuperTrend strength for the stock chart, independent of model scores."""
from __future__ import annotations

from contextlib import closing
from math import isclose, isfinite

import numpy as np
import pandas as pd

from . import stock_chart_api as chart


def missing(reason: str) -> dict:
    return dict(trend_strength=None, trend_direction=None, trend_band=None, trend_strength_reason=reason)


def measure(close: float, factor: float, raw_close: float | None, direction: float, band: float, atr: float,
            *, conflict: bool) -> dict:
    """Project signed ATR-scaled distance; the band alone is converted to today's raw basis."""
    if raw_close is None or not isfinite(raw_close) or raw_close <= 0:
        return missing("当日缺少有效的原价收盘。")
    if not isfinite(close) or not isfinite(factor) or close <= 0 or factor <= 0:
        return missing("当日缺少已核验的后复权行情。")
    if not isclose(close, raw_close * factor, rel_tol=1e-9, abs_tol=1e-8):
        return missing("后复权价格与当日原价不符。")
    if conflict:
        return missing("SuperTrend 方向与归档不符。")
    if not isfinite(band) or direction not in (-1, 1) or not isfinite(atr) or atr <= 0:
        return missing("连续行情不足或 ATR 无效。")
    distance = close - band
    strength = 0.5 + 0.5 * distance / (abs(distance) + atr)
    return dict(trend_strength=float(strength), trend_direction=int(direction),
                trend_band=float(band / factor), trend_strength_reason=None)


def match_raw(adjusted: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Verify the unscored extension against raw OHLC. Gaps restart the ATR warm-up."""
    calendar = adjusted.index
    with closing(chart._connection()) as db:
        raw = chart._read_bars(db, [symbol], str(calendar[0].date()), str(calendar[-1].date()))
    raw = raw.set_index("date").reindex(calendar)
    fields = ["open", "high", "low", "close"]
    prices = raw[["trade_" + name for name in fields]].astype(float)
    valid = (raw.has_trade_price.eq(1) & raw.volume.gt(0)
             & np.isfinite(prices).all(axis=1) & prices.gt(0).all(axis=1)
             & prices.trade_low.le(prices[["trade_open", "trade_close"]].min(axis=1))
             & prices.trade_high.ge(prices[["trade_open", "trade_close"]].max(axis=1)))
    expected = prices.mul(adjusted.factor, axis=0)
    valid &= np.isclose(adjusted[fields], expected, rtol=1e-9).all(axis=1)
    return adjusted.where(valid)
