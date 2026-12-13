"""Point-in-time OHLCV windows and future outcome labels for evidence retrieval."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from .expert_structure_features import (
    CODE_SEMANTIC_VERSION,
    _fvg_geometry,
    _next_fvg_lifecycle,
    derive_structure,
    derive_wyckoff_row,
)

WINDOWS = (20, 60, 120)
HORIZONS = (5, 10, 20)
PRICE_BASIS = "unadjusted"
FEATURE_VERSION = "stock_evidence_features.v1"
VECTOR_DIMENSION = 25
_STRUCTURE_HISTORY = 180
_PRICES = ("open", "high", "low", "close")
_WYCKOFF_TAGS = {
    "Spring 量价参考": "wyckoff:spring",
    "Upthrust 量价参考": "wyckoff:upthrust",
    "放量突破参考": "wyckoff:breakout",
    "放量跌破参考": "wyckoff:breakdown",
}
_STRUCTURE_LABELS = {
    "chan:pen_up": "缠论向上笔",
    "chan:pen_down": "缠论向下笔",
    "chan:fractal_top": "顶分型",
    "chan:fractal_bottom": "底分型",
    "chan:zone": "中枢",
    "chan:divergence_top": "顶背驰",
    "chan:divergence_bottom": "底背驰",
    "ict:fvg_bullish": "看涨 FVG",
    "ict:fvg_bearish": "看跌 FVG",
    "ict:fvg_active": "FVG 未回补",
    "ict:fvg_touched": "FVG 已触及",
    "ict:fvg_filled": "FVG 已回补",
    "ict:fvg_closed_through": "FVG 已收盘穿越",
}
_NONTRADING = ("suspended", "delisted", "not_listed", "missing", "no_trade", "unavailable")


def _day(value: Any) -> str:
    if isinstance(value, str):
        parsed = date.fromisoformat(value)
        if parsed.isoformat() != value:
            raise ValueError(f"日期应为 YYYY-MM-DD：{value!r}")
        return value
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("日期不能为空。")
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("Asia/Shanghai")
    return stamp.date().isoformat()


@lru_cache(maxsize=8)
def _calendar(sessions: tuple[Any, ...]) -> tuple[tuple[str, ...], dict[str, int]]:
    days = tuple(map(_day, sessions))
    if any(a >= b for a, b in zip(days, days[1:])):
        raise ValueError("市场交易日历应严格按日期递增。")
    return days, {day: index for index, day in enumerate(days)}


def _closed_bars(frame: pd.DataFrame) -> tuple[str, list[dict], np.ndarray]:
    required = {"stock", "date", "volume", *_PRICES}
    if missing := sorted(required - set(frame.columns)):
        raise ValueError(f"日线缺少字段：{', '.join(missing)}")
    symbols = frame["stock"].unique()
    if len(symbols) != 1 or not isinstance(symbols[0], str) or not symbols[0].strip():
        raise ValueError("每批证据日线应只包含一只股票。")
    frame = frame.assign(date=[_day(value) for value in frame["date"]]).sort_values("date")
    if frame["date"].duplicated().any():
        raise ValueError("个股每个交易日只能有一条行情记录。")
    observed = ~frame["status"].isin(_NONTRADING) if "status" in frame else pd.Series(True, index=frame.index)
    for flag in ("has_trade_price", "is_closed"):
        if flag in frame:
            observed &= frame[flag].isin((True, 1))
    numeric = frame.loc[observed, [*_PRICES, "volume"]].apply(pd.to_numeric, errors="coerce")
    prices = numeric.loc[:, list(_PRICES)]
    has_price = np.isfinite(prices).all(axis=1) & prices.gt(0).all(axis=1)
    has_price &= numeric["high"].ge(prices.max(axis=1)) & numeric["low"].le(prices.min(axis=1))
    numeric = numeric.loc[has_price]
    numeric["volume"] = numeric["volume"].where(np.isfinite(numeric["volume"]) & numeric["volume"].ge(0))
    quotes = numeric.assign(time=frame.loc[numeric.index, "date"], is_closed=True).to_dict("records")
    for quote in quotes:
        if pd.isna(quote["volume"]):
            quote["volume"] = None

    actions = np.zeros(len(numeric), dtype=bool)
    if "corporate_action" in frame:
        actions |= frame.loc[numeric.index, "corporate_action"].isin((True, 1)).to_numpy()
    if "prev_close" in frame:
        # Only supply prev_close when it comes from a verified daily reference price.
        # Allow one tick of rounding error. Never infer actions from large returns.
        reference = pd.to_numeric(frame.loc[numeric.index, "prev_close"], errors="coerce").to_numpy(dtype=float)
        previous = numeric["close"].shift().to_numpy(dtype=float)
        actions |= (reference > 0) & np.isfinite(reference) & (np.abs(reference - previous) > 0.010001)
    return symbols[0].strip(), quotes, actions


def _replay_structure(
    bars: list[dict], index: int, history_start: int, fvg: dict | None, wyckoff: dict | None,
) -> tuple[dict, list[str]]:
    pens, zones, fractals, divergences = derive_structure(bars[history_start:index + 1])
    structure = {
        "method": CODE_SEMANTIC_VERSION,
        "history_start": bars[history_start]["time"],
        "pen": next((pen for pen in reversed(pens) if pen["display_confirmed"]), None),
        "zone": zones[-1] if zones else None,
        "fractal": fractals[-1] if fractals else None,
        "divergence": divergences[-1] if divergences else None,
        "wyckoff": wyckoff,
        "fvg": {key: value for key, value in fvg.items() if key not in ("start_index", "end_index")} if fvg else None,
    }
    tags = []
    for name, field in (("pen", "direction"), ("fractal", "kind"), ("divergence", "kind")):
        if node := structure[name]:
            tags.append(f"chan:{name}_{node[field]}")
    if structure["zone"]:
        tags.append("chan:zone")
    if wyckoff:
        tags.append(_WYCKOFF_TAGS[wyckoff["event_type"]])
    if fvg:
        tags.extend((f"ict:fvg_{fvg['direction']}", f"ict:fvg_{fvg['lifecycle']['status']}"))
    return structure, tags


def _bounded(value: float, scale: float) -> float:
    return float(np.tanh(value / scale))


def _distance(close: float, bounds: list[float]) -> float:
    low, high = bounds
    return (close - float(np.clip(close, low, high))) / close


def _vector(
    prices: np.ndarray, index: int, window: int, rel_volume: float | None,
    coverage: float, structure: dict,
) -> list[float]:
    ohlc = prices[index - window + 1:index + 1]
    opens, high, low, close = ohlc.T
    log_close = np.log(close)
    sampled = np.interp(np.linspace(0, window - 1, 9), np.arange(window), log_close)
    relative_path = np.tanh(np.diff(sampled) / .075)
    change = np.diff(log_close)
    trough = (close / np.maximum.accumulate(close) - 1).min()
    band = float(high.max() - low.min())
    close_position = (float(close[-1] - low.min()) / band) if band else .5
    daily_range = (high - low) / close
    body = (close - opens) / close
    price_level = float(close[-1])
    zone, fvg = structure["zone"], structure["fvg"]
    volume = _bounded(float(np.log(rel_volume)), 1.0) if rel_volume else 0.
    values = [
        _bounded(float(log_close[-1] - log_close[0]), .25),
        _bounded(float(change.std()), .035), _bounded(float(trough), .2),
        _bounded(float(daily_range.mean()), .05), _bounded(float(body.mean()), .025),
        2. * close_position - 1., coverage, volume, float(rel_volume is not None),
        (1. if structure["pen"]["direction"] == "up" else -1.) if structure["pen"] else 0.,
        (1. if structure["fractal"]["kind"] == "top" else -1.) if structure["fractal"] else 0.,
        (1. if structure["divergence"]["kind"] == "bottom" else -1.) if structure["divergence"] else 0.,
        _bounded(_distance(price_level, [zone["low"], zone["high"]]), .06) if zone else 0.,
        (1. if fvg["direction"] == "bullish" else -1.) if fvg else 0.,
        float(fvg["lifecycle"]["is_active"]) if fvg else 0.,
        _bounded(_distance(price_level, fvg["zone"]), .06) if fvg else 0.,
        (1. if structure["wyckoff"]["side"] == "BUY" else -1.) if structure["wyckoff"] else 0.,
    ]
    return [*relative_path.tolist(), *values]


def _benchmark_return(benchmark: Mapping[str, float], start: str, end: str) -> float | None:
    initial, last = benchmark.get(start), benchmark.get(end)
    if initial is None or last is None:
        return None
    if not (np.isfinite(initial) and np.isfinite(last) and initial > 0 and last > 0):
        return None
    return float(last / initial - 1)


def _outcomes(
    index: int, dates: tuple[str, ...], session_indexes: np.ndarray, closes: np.ndarray,
    actions: np.ndarray, benchmark: Mapping[str, float],
) -> dict:
    results = {}
    for horizon in HORIZONS:
        stop = index + horizon
        # Every market session must have an observed stock close. A halt, listing
        # boundary or a proven corporate action makes the raw outcome incomplete.
        if stop >= len(closes) or session_indexes[stop] - session_indexes[index] != horizon:
            break
        if actions[index + 1:stop + 1].any():
            break
        path = closes[index:stop + 1]
        start_date, end_date = dates[session_indexes[index]], dates[session_indexes[stop]]
        market_return = _benchmark_return(benchmark, start_date, end_date)
        stock_return = float(path[-1] / path[0] - 1)
        results[str(horizon)] = {
            "date": end_date,
            "return": stock_return,
            "relative_return": stock_return - market_return if market_return is not None else None,
            "max_drawdown": float((path / np.maximum.accumulate(path) - 1).min()),
            "price_basis": PRICE_BASIS,
        }
    return results


def _summary(
    start: str, end: str, window: int, change: float, tags: list[str], wyckoff: dict | None,
) -> str:
    event = f" 威科夫事件 {wyckoff['event_type']} 于 {wyckoff['confirmed_at']} 确认。" if wyckoff else ""
    labels = "、".join(_STRUCTURE_LABELS[tag] for tag in tags if tag in _STRUCTURE_LABELS)
    evidence = f" 当前结构含{labels}。" if labels else ""
    return f"{start} 至 {end} 的 {window} 根闭合不复权日K，区间收益 {change:+.2%}。{event}{evidence}"


def build_symbol_cases(
    bars: pd.DataFrame,
    sessions: Sequence[str],
    benchmark: Mapping[str, float],
    *,
    start: str | None = None,
    end: str | None = None,
    stride: int = 5,
    anchor: str | None = None,
) -> list[dict]:
    """Create deterministic daily windows from one symbol's closed raw-price bars.

    Supply a strictly increasing exchange trading calendar and an ISO-day keyed
    map of positive benchmark closing prices. start/end constrain anchor dates.
    For an exact anchor query, supply its date and early enough bars for the
    180-bar structure history. No earlier case is substituted for a missing anchor.

    A stride on the market calendar and each confirmed Wyckoff event are indexed.
    Shape windows use valid bars and record calendar coverage. Proven corporate
    actions reset raw price comparisons. Outcomes use consecutive market sessions
    from the anchor close, with drawdown in signed decimal form. They can mature
    after end when future bars were supplied. Retrieval must gate by outcome date.
    """
    if not isinstance(stride, int) or isinstance(stride, bool) or stride < 1:
        raise ValueError("stride 必须是正整数。")
    start, end, anchor = (_day(value) if value is not None else None for value in (start, end, anchor))
    if start and end and start > end:
        raise ValueError("开始日期应早于或等于结束日期。")
    if bars.empty:
        return []
    symbol, quotes, actions = _closed_bars(bars.reset_index(drop=True))
    if not quotes:
        return []
    dates, positions = _calendar(tuple(sessions))
    try:
        session_indexes = np.fromiter((positions[quote["time"]] for quote in quotes), dtype=int)
    except KeyError as error:
        raise ValueError(f"个股闭合日期不在市场交易日历内：{error.args[0]}") from error
    prices = np.array([[quote[key] for key in _PRICES] for quote in quotes], dtype=float)
    closes = prices[:, 3]
    volume = pd.Series([quote["volume"] for quote in quotes], dtype=float)
    volume_average = volume.shift().rolling(20, min_periods=20).mean().to_numpy()
    cases = []
    gap = None
    segment_start = 0
    for index, quote in enumerate(quotes):
        day = quote["time"]
        if end and day > end or anchor and day > anchor:
            break
        if actions[index]:
            segment_start, gap = index, None
        if index - segment_start >= 2:
            if geometry := _fvg_geometry(quotes, index):
                gap = geometry
                gap["lifecycle"] = {"status": "active", "is_active": True,
                                    "close_through_date": None, "evaluated_through": day,
                                    "intrabar_sequence_inferred": False}
            elif gap:
                gap["lifecycle"] = _next_fvg_lifecycle(gap, gap["lifecycle"], quote)
                # The shared lifecycle freezes its final transition; report the
                # current evidence cutoff independently.
                gap["lifecycle"]["evaluated_through"] = day
        if index - segment_start + 1 < min(WINDOWS) or start and day < start or anchor and day != anchor:
            continue
        relative_volume = (
            quote["volume"] / volume_average[index]
            if quote["volume"] is not None and index - segment_start >= 20 and volume_average[index] > 0
            else None
        )
        _, wyckoff = derive_wyckoff_row(quotes, index, relative_volume)
        if anchor is None and not wyckoff and session_indexes[index] % stride:
            continue
        history_start = max(segment_start, index - _STRUCTURE_HISTORY + 1)
        fresh_gap = gap if gap and gap["start_index"] >= history_start else None
        structure, tags = _replay_structure(quotes, index, history_start, fresh_gap, wyckoff)
        outcomes = _outcomes(index, dates, session_indexes, closes, actions, benchmark)
        for window in WINDOWS:
            first = index - window + 1
            if first < segment_start:
                break
            first_day = quotes[first]["time"]
            calendar_sessions = int(session_indexes[index] - session_indexes[first] + 1)
            coverage = window / calendar_sessions
            vector = _vector(prices, index, window, relative_volume, coverage, structure)
            cases.append({
                "symbol": symbol, "window": window, "start": first_day, "end": day,
                "price_basis": PRICE_BASIS, "calendar_sessions": calendar_sessions,
                "vector": vector, "tags": tags, "structure": structure, "outcomes": outcomes,
                "summary": _summary(first_day, day, window, float(closes[index] / closes[first] - 1), tags, wyckoff),
            })
    return cases
