"""Causal structure features for adjusted research OHLCV bars.

This module is pure: it performs no market-data reads, network access, model
execution, or artifact writes.  Its public batch APIs accept only declared
adjusted prices; the unadjusted bars used by the stock chart are a different
price basis and must not be substituted for model research inputs.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any, Sequence

import pandas as pd


SCHEMA = "khquant_expert_structure_features_v1"
CODE_SEMANTIC_VERSION = "expert_structure_features.v1"
PRICE_BASIS = "adjusted"
PRICES = ("open", "high", "low", "close")
FEATURE_NAMES = (
    "observation_valid", "observation_status",
    "pen_direction", "pen_slope", "pen_age_bars", "pen_confirmation_time",
    "pen_start_time", "pen_end_time", "pen_start_price", "pen_end_price",
    "zone_distance", "zone_position", "zone_age_bars", "zone_confirmation_time", "zone_low", "zone_high",
    "divergence_direction", "divergence_strength", "divergence_age_bars", "divergence_confirmation_time",
    "fractal_kind", "fractal_price", "fractal_age_bars", "fractal_confirmation_time",
    "wyckoff_event", "wyckoff_direction", "relative_volume20", "close_location",
    "fvg_direction", "fvg_zone_distance", "fvg_zone_position", "fvg_age_bars", "fvg_confirmation_time",
    "fvg_zone_low", "fvg_zone_high", "fvg_lifecycle_status", "fvg_is_active", "fvg_close_through_date",
)

_WYCKOFF_NAMES = {
    "Spring 量价参考": "spring",
    "Upthrust 量价参考": "upthrust",
    "放量突破参考": "breakout",
    "放量跌破参考": "breakdown",
}


def _finite(value: Any, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} 必须是有限数值。")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label} 必须是有限数值。") from error
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError(f"{label} 必须是{'正' if positive else '有限'}数值。")
    return result


def _day(value: Any) -> str:
    try:
        stamp = pd.Timestamp(value)
        if pd.isna(stamp):
            raise ValueError("NaT")
        return stamp.date().isoformat()
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("date 无效。") from error


def _missing(value: Any) -> bool:
    return value is None or (not isinstance(value, (list, tuple, dict)) and bool(pd.isna(value)))


def _canonical_rows(bars: pd.DataFrame | Sequence[dict], price_basis: str) -> list[dict]:
    if price_basis != PRICE_BASIS:
        raise ValueError("price_basis 必须显式为 adjusted；不得混入图表未复权行情。")
    frame = bars if isinstance(bars, pd.DataFrame) else pd.DataFrame(bars)
    required = {"stock", "date", *PRICES, "volume"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"复权 OHLCV 缺少字段：{', '.join(missing)}")
    canonical, keys = [], set()
    for original in frame.to_dict(orient="records"):
        stock = original.get("stock")
        if not isinstance(stock, str) or not stock.strip():
            raise ValueError("stock 必须是非空字符串。")
        stock = stock.strip()
        day = _day(original.get("date"))
        key = (stock, day)
        if key in keys:
            raise ValueError("stock/date 必须唯一，快照只能 one-to-one join。")
        keys.add(key)
        status = original.get("status")
        item = {"stock": stock, "date": day, "status": "tradable" if _missing(status) else status or "tradable",
                "open": None, "high": None, "low": None, "close": None, "volume": None,
                "is_closed": True}
        values = [original.get(key) for key in PRICES]
        if all(_missing(value) for value in values):
            if not _missing(original.get("volume")) and _finite(original["volume"], f"{stock} {day} volume") != 0:
                raise ValueError(f"{stock} {day} 非观测槽不能携带非零成交量。")
            canonical.append(item)
            continue
        if any(_missing(value) for value in values):
            raise ValueError(f"{stock} {day} OHLC 必须全部为空或全部为有效闭合价格。")
        if original.get("is_closed", True) is not True:
            raise ValueError(f"{stock} {day} 不是真实闭合日线。")
        for field, value in zip(PRICES, values, strict=True):
            item[field] = _finite(value, f"{stock} {day} {field}", positive=True)
        if item["high"] < max(item["open"], item["low"], item["close"]) or item["low"] > min(item["open"], item["high"], item["close"]):
            raise ValueError(f"{stock} {day} 的 OHLC 几何不一致。")
        if not _missing(original.get("volume")):
            item["volume"] = _finite(original["volume"], f"{stock} {day} volume")
            if item["volume"] < 0:
                raise ValueError(f"{stock} {day} volume 不能为负。")
        item["is_closed"] = True
        canonical.append(item)
    canonical.sort(key=lambda row: (row["stock"], row["date"]))
    return canonical


def _canonical_payload(canonical: list[dict]) -> str:
    return json.dumps({"schema": SCHEMA, "price_basis": PRICE_BASIS, "rows": canonical},
                      ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_input_payload(bars: pd.DataFrame | Sequence[dict], *, price_basis: str = PRICE_BASIS) -> str:
    """Return the deterministic, consumed-input JSON hashed by snapshot metadata."""
    return _canonical_payload(_canonical_rows(bars, price_basis))


def _fractal_kind(bars: list[dict], index: int) -> str | None:
    if index < 1 or index >= len(bars) - 1:
        return None
    left, current, right = bars[index - 1:index + 2]
    top = current["high"] > left["high"] and current["high"] > right["high"] and current["low"] > left["low"] and current["low"] > right["low"]
    bottom = current["low"] < left["low"] and current["low"] < right["low"] and current["high"] < left["high"] and current["high"] < right["high"]
    if not (top or bottom) or right.get("is_closed", True) is not True:
        return None
    return "top" if top else "bottom"


def derive_structure(bars: list[dict], histogram_values: Sequence[float] | None = None) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Derive the chart-compatible structure using only the supplied prefix.

    ``histogram_values`` may be a causal MACD histogram precomputed on the same
    bars.  Supplying a longer series is an error; no future value is consumed.
    """
    fractals = []
    for index in range(1, len(bars) - 1):
        left, current, right = bars[index - 1:index + 2]
        kind = _fractal_kind(bars, index)
        if kind is None:
            continue
        top = kind == "top"
        field = "high" if top else "low"
        if fractals and fractals[-1]["kind"] == kind:
            field, choose = ("high", max) if top else ("low", min)
            if current[field] != choose(current[field], bars[fractals[-1]["index"]][field]):
                fractals[-1] = {"index": index, "time": current["time"], "kind": kind,
                                "price": current[field], "confirmed_at": right["time"], "is_confirmed": True}
            continue
        fractals.append({"index": index, "time": current["time"], "kind": kind,
                         "price": current[field], "confirmed_at": right["time"], "is_confirmed": True})
    pens = []
    for left, right in zip(fractals, fractals[1:]):
        if right["index"] - left["index"] < 2:
            continue
        pens.append({"start_time": left["time"], "end_time": right["time"], "start_price": left["price"],
                     "end_price": right["price"], "direction": "up" if right["kind"] == "top" else "down",
                     "display_confirmed": True, "confirmation_time": right["confirmed_at"],
                     "start_index": left["index"], "end_index": right["index"]})
    if fractals and fractals[-1]["index"] < len(bars) - 1:
        left = fractals[-1]
        tail = bars[left["index"] + 1:]
        rising = left["kind"] == "bottom"
        end = max(tail, key=lambda row: row["high"]) if rising else min(tail, key=lambda row: row["low"])
        pens.append({"start_time": left["time"], "end_time": end["time"], "start_price": left["price"],
                     "end_price": end["high"] if rising else end["low"], "direction": "up" if rising else "down",
                     "display_confirmed": False, "confirmation_time": None,
                     "start_index": left["index"], "end_index": bars.index(end)})
    zones = []
    for group in zip(pens, pens[1:], pens[2:]):
        if not all(pen["display_confirmed"] for pen in group):
            continue
        ranges = [(min(pen["start_price"], pen["end_price"]), max(pen["start_price"], pen["end_price"])) for pen in group]
        low, high = max(item[0] for item in ranges), min(item[1] for item in ranges)
        if low <= high:
            zones.append({"start_time": group[0]["start_time"], "end_time": group[-1]["end_time"], "low": low, "high": high,
                          "direction": group[-1]["direction"], "display_confirmed": True,
                          "confirmation_time": group[-1]["confirmation_time"]})
    if histogram_values is None:
        closes = pd.Series([bar["close"] for bar in bars], dtype=float)
        dif = closes.ewm(span=12, adjust=False).mean() - closes.ewm(span=26, adjust=False).mean()
        histogram = (dif - dif.ewm(span=9, adjust=False).mean()) * 2
    else:
        if len(histogram_values) != len(bars):
            raise ValueError("MACD histogram must match the supplied bar prefix exactly.")
        histogram = pd.Series(list(histogram_values), dtype=float)
    divergences = []
    for previous, current in zip(pens, pens[1:]):
        if not current["display_confirmed"] or previous["direction"] != current["direction"]:
            continue
        rising = current["direction"] == "up"
        old_price = max(previous["start_price"], previous["end_price"]) if rising else min(previous["start_price"], previous["end_price"])
        new_price = max(current["start_price"], current["end_price"]) if rising else min(current["start_price"], current["end_price"])
        old_force = float(histogram.iloc[previous["start_index"]:previous["end_index"] + 1].clip(lower=0).sum()) if rising else float(-histogram.iloc[previous["start_index"]:previous["end_index"] + 1].clip(upper=0).sum())
        new_force = float(histogram.iloc[current["start_index"]:current["end_index"] + 1].clip(lower=0).sum()) if rising else float(-histogram.iloc[current["start_index"]:current["end_index"] + 1].clip(upper=0).sum())
        if (new_price > old_price if rising else new_price < old_price) and new_force < old_force:
            divergences.append({"time": current["end_time"], "confirmed_at": current["confirmation_time"], "kind": "top" if rising else "bottom",
                                "label": "顶背驰参考" if rising else "底背驰参考", "previous_price": old_price, "price": new_price,
                                "previous_macd_area": old_force, "macd_area": new_force, "is_confirmed": True})
    for row in fractals:
        row.pop("index", None)
    for row in pens:
        row.pop("start_index", None)
        row.pop("end_index", None)
    return pens, zones, fractals, divergences


def derive_wyckoff_row(bars: list[dict], index: int, relative_volume20: float | None) -> tuple[dict, dict | None]:
    """Derive one current-bar Wyckoff row from the prior twenty bars only."""
    bar = bars[index]
    previous = bars[max(0, index - 20):index]
    row = {"date": bar["time"], "w_close_location": ((bar["close"] - bar["low"]) / (bar["high"] - bar["low"])
                                                     if bar["high"] > bar["low"] else .5),
           "w_relative_volume20": relative_volume20, "wyckoff_event": "none"}
    if len(previous) < 20 or not relative_volume20:
        return row, None
    low, high = min(item["low"] for item in previous), max(item["high"] for item in previous)
    event = side = None
    if bar["low"] < low < bar["close"] and relative_volume20 > 1:
        event, side = "Spring 量价参考", "BUY"
    elif bar["high"] > high > bar["close"] and relative_volume20 > 1:
        event, side = "Upthrust 量价参考", "SELL"
    elif bar["close"] > high and relative_volume20 >= 1.5:
        event, side = "放量突破参考", "BUY"
    elif bar["close"] < low and relative_volume20 >= 1.5:
        event, side = "放量跌破参考", "SELL"
    if event is None:
        return row, None
    row["wyckoff_event"] = event
    return row, {"source": "wyckoff", "date": bar["time"], "side": side, "event_type": event,
                 "first_available_at": bar["time"], "confirmed_at": bar["time"], "reference_price": bar["close"],
                 "confirmed": True, "input_eligible": True, "candidate_eligible": True, "evidence_visible": True,
                 "excluded": False, "mechanical_rule": "closed_bar_prior_20_geometry_and_relative_volume"}


def _fvg_geometry(bars: list[dict], index: int) -> dict | None:
    if index < 2:
        return None
    first, middle, third = bars[index - 2:index + 1]
    direction = "bullish" if third["low"] > first["high"] else "bearish" if third["high"] < first["low"] else None
    if direction is None:
        return None
    return {"direction": direction, "start_index": index - 2, "end_index": index,
            "candle_dates": [first["time"], middle["time"], third["time"]], "confirmed_time": third["time"],
            "zone": [first["high"], third["low"]] if direction == "bullish" else [third["high"], first["low"]]}


def _next_fvg_lifecycle(gap: dict, lifecycle: dict, bar: dict) -> dict:
    lower, upper = gap["zone"]
    bullish = gap["direction"] == "bullish"
    status = lifecycle["status"]
    close_date = lifecycle["close_through_date"]
    if status == "closed_through":
        return dict(lifecycle)
    if bar["low"] <= upper and bar["high"] >= lower:
        status = "touched"
    if bar["low"] <= lower if bullish else bar["high"] >= upper:
        status = "filled"
    if bar["close"] < lower if bullish else bar["close"] > upper:
        status, close_date = "closed_through", bar["time"]
    return {"status": status, "is_active": status in {"active", "touched"}, "close_through_date": close_date,
            "evaluated_through": bar["time"], "intrabar_sequence_inferred": False}


def derive_ict(bars: list[dict], fractals: list[dict]) -> dict:
    """Chart-compatible ICT geometry; developing sweeps remain unconfirmed."""
    gaps, candidates = [], []
    for index in range(2, len(bars)):
        first, middle, third = bars[index - 2:index + 1]
        gap = _fvg_geometry(bars, index)
        if gap is not None:
            gaps.append(gap)
        for fractal in fractals:
            if fractal["confirmed_at"] >= third["time"]:
                continue
            if fractal["kind"] == "bottom" and third["low"] < fractal["price"] < third["close"]:
                candidates.append({"direction": "long", "sweep": {"time": third["time"], "extreme": third["low"], "reference_price": fractal["price"]},
                                   "mechanical_status": "developing", "reason": "日线几何扫荡候选；MSS、回撤与净盈亏比未确认。"})
            elif fractal["kind"] == "top" and third["high"] > fractal["price"] > third["close"]:
                candidates.append({"direction": "short", "sweep": {"time": third["time"], "extreme": third["high"], "reference_price": fractal["price"]},
                                   "mechanical_status": "developing", "reason": "日线几何扫荡候选；MSS、回撤与净盈亏比未确认。"})
    for gap in gaps:
        lifecycle = {"status": "active", "is_active": True, "close_through_date": None,
                     "evaluated_through": gap["confirmed_time"], "intrabar_sequence_inferred": False}
        for bar in bars[gap["end_index"] + 1:]:
            lifecycle = _next_fvg_lifecycle(gap, lifecycle, bar)
            if lifecycle["status"] == "closed_through":
                break
        lifecycle["evaluated_through"] = bars[-1]["time"]
        gap["lifecycle"] = lifecycle
    return {"status": "completed" if bars else "unavailable", "final_status": "not_assessed", "recent_fvgs": gaps,
            "latest_fvg": gaps[-1] if gaps else None, "candidates": candidates, "latest_candidate": candidates[-1] if candidates else None,
            "notes": [], "warnings": ["仅使用闭合日线做机械几何扫描；不是分钟级 ICT 入场确认。"]}


def _empty_features(status: str, *, observed: bool) -> dict:
    row = {name: None for name in FEATURE_NAMES}
    row.update(observation_valid=observed, observation_status=status)
    if observed:
        row["wyckoff_event"] = "none"
    return row


def _age(confirmation_time: str, positions: dict[str, int], current_index: int) -> int:
    return current_index - positions[confirmation_time]


def _zone_fields(close: float, low: float, high: float, prefix: str) -> dict:
    if close > high:
        distance, position = close - high, "above"
    elif close < low:
        distance, position = low - close, "below"
    else:
        distance, position = 0.0, "inside"
    return {f"{prefix}_zone_distance" if prefix == "fvg" else "zone_distance": distance,
            f"{prefix}_zone_position" if prefix == "fvg" else "zone_position": position}


def _macd_histogram(rows: list[dict]) -> list[float]:
    closes = pd.Series([row["close"] for row in rows if row["open"] is not None], dtype=float)
    dif = closes.ewm(span=12, adjust=False).mean() - closes.ewm(span=26, adjust=False).mean()
    return [float(value) for value in (dif - dif.ewm(span=9, adjust=False).mean()) * 2]


def _stock_snapshots(rows: list[dict]) -> list[dict]:
    history, gaps, snapshots = [], [], []
    positions = {}
    histogram = _macd_histogram(rows)
    structure = ([], [], [], [])
    for original in rows:
        if original["open"] is None:
            snapshots.append({"stock": original["stock"], "date": original["date"],
                              "features": _empty_features(str(original["status"]), observed=False)})
            continue
        history.append({"time": original["date"], "status": original["status"],
                        **{key: original[key] for key in (*PRICES, "volume")}, "is_closed": True})
        index = len(history) - 1
        current = history[-1]
        positions[current["time"]] = index
        if _fractal_kind(history, index - 1) is not None:
            structure = derive_structure(history, histogram[:index + 1])
        pens, zones, fractals, divergences = structure

        gap = _fvg_geometry(history, index)
        if gap is not None:
            gap["lifecycle"] = {"status": "active", "is_active": True, "close_through_date": None,
                                "evaluated_through": current["time"], "intrabar_sequence_inferred": False}
            gaps.append(gap)
        for existing in gaps:
            if existing["end_index"] < index and existing["lifecycle"]["status"] != "closed_through":
                existing["lifecycle"] = _next_fvg_lifecycle(existing, existing["lifecycle"], current)

        previous = history[max(0, index - 20):index]
        mean_volume = (sum(item["volume"] for item in previous) / 20
                       if len(previous) == 20 and all(item.get("volume") is not None for item in previous) else None)
        relative_volume = (current["volume"] / mean_volume
                           if current.get("volume") is not None and mean_volume else None)
        wyckoff, _ = derive_wyckoff_row(history, index, relative_volume)
        row = _empty_features(str(original["status"]), observed=True)
        row.update(relative_volume20=wyckoff["w_relative_volume20"], close_location=wyckoff["w_close_location"])
        if wyckoff["wyckoff_event"] != "none":
            row["wyckoff_event"] = _WYCKOFF_NAMES[wyckoff["wyckoff_event"]]
            row["wyckoff_direction"] = "BUY" if wyckoff["wyckoff_event"] in {"Spring 量价参考", "放量突破参考"} else "SELL"

        confirmed_pens = [pen for pen in pens if pen["display_confirmed"] and pen["confirmation_time"] <= current["time"]]
        if confirmed_pens:
            pen = confirmed_pens[-1]
            row.update(pen_direction=pen["direction"],
                       pen_slope=(pen["end_price"] - pen["start_price"]) / (positions[pen["end_time"]] - positions[pen["start_time"]]),
                       pen_age_bars=_age(pen["confirmation_time"], positions, index),
                       pen_confirmation_time=pen["confirmation_time"], pen_start_time=pen["start_time"],
                       pen_end_time=pen["end_time"], pen_start_price=pen["start_price"], pen_end_price=pen["end_price"])
        confirmed_zones = [zone for zone in zones if zone["display_confirmed"] and zone["confirmation_time"] <= current["time"]]
        if confirmed_zones:
            zone = confirmed_zones[-1]
            row.update(zone_age_bars=_age(zone["confirmation_time"], positions, index),
                       zone_confirmation_time=zone["confirmation_time"], zone_low=zone["low"], zone_high=zone["high"],
                       **_zone_fields(current["close"], zone["low"], zone["high"], "zone"))
        if divergences:
            divergence = divergences[-1]
            previous_force = divergence["previous_macd_area"]
            row.update(divergence_direction=divergence["kind"],
                       divergence_strength=((previous_force - divergence["macd_area"]) / abs(previous_force)
                                            if previous_force else None),
                       divergence_age_bars=_age(divergence["confirmed_at"], positions, index),
                       divergence_confirmation_time=divergence["confirmed_at"])
        if fractals:
            fractal = fractals[-1]
            row.update(fractal_kind=fractal["kind"], fractal_price=fractal["price"],
                       fractal_age_bars=_age(fractal["confirmed_at"], positions, index),
                       fractal_confirmation_time=fractal["confirmed_at"])
        if gaps:
            latest = gaps[-1]
            lifecycle = latest["lifecycle"]
            row.update(fvg_direction=latest["direction"], fvg_age_bars=index - latest["end_index"],
                       fvg_confirmation_time=latest["confirmed_time"], fvg_zone_low=latest["zone"][0],
                       fvg_zone_high=latest["zone"][1], fvg_lifecycle_status=lifecycle["status"],
                       fvg_is_active=lifecycle["is_active"], fvg_close_through_date=lifecycle["close_through_date"],
                       **_zone_fields(current["close"], latest["zone"][0], latest["zone"][1], "fvg"))
        snapshots.append({"stock": original["stock"], "date": original["date"], "features": row})
    return snapshots


def build_structure_snapshots(bars: pd.DataFrame | Sequence[dict], *, price_basis: str = PRICE_BASIS) -> dict:
    """Build one causal feature row per input stock/date, including empty slots.

    Confirmed pens, zones, divergences and fractals are recomputed only when a
    right bar confirms a fractal.  FVG lifecycle is advanced only through the
    current row.  Consequently every prefix is identical to recomputing that
    prefix alone, and later bars cannot alter earlier rows.
    """
    canonical = _canonical_rows(bars, price_basis)
    payload = _canonical_payload(canonical)
    by_stock: dict[str, list[dict]] = {}
    for row in canonical:
        by_stock.setdefault(row["stock"], []).append(row)
    rows = [item for stock in sorted(by_stock) for item in _stock_snapshots(by_stock[stock])]
    dates = [row["date"] for row in canonical]
    metadata = {
        "code_semantic_version": CODE_SEMANTIC_VERSION,
        "price_basis": PRICE_BASIS,
        "input_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "input_rows": len(canonical),
        "stock_count": len(by_stock),
        "date_range": {"first": min(dates) if dates else None, "last": max(dates) if dates else None},
        "join": {"keys": ["date", "stock"], "validate": "one_to_one"},
        "feature_names": list(FEATURE_NAMES),
        "age_unit": "valid_closed_bars_since_confirmation",
        "distance_unit": "adjusted_price",
        "confirmation_policy": {
            "fractal": "right_bar_closed",
            "pen": "confirmation_time_at_or_before_as_of",
            "zone": "third_confirmed_pen_confirmation_time_at_or_before_as_of",
            "divergence": "current_same_direction_pen_confirmation_time_at_or_before_as_of",
            "fvg": "third_bar_closed",
            "fvg_lifecycle": "current_and_prior_closed_bars_only",
            "forming_pen": "excluded",
            "developing_ict_sweep": "excluded",
            "non_observation_slot": "features_unavailable",
        },
    }
    return {"schema": SCHEMA, "metadata": metadata, "rows": rows}


def attach_structure_features(bars: pd.DataFrame | Sequence[dict], *, price_basis: str = PRICE_BASIS) -> tuple[pd.DataFrame, dict]:
    """Attach nested features without changing source values, order, or index.

    Returns ``(attached_frame, metadata)``.  Validation rejects duplicate keys,
    so the added ``structure_features`` column is a one-to-one enrichment.  The
    snapshot API remains preferable for persisting explicit date/stock/features
    records in a later research run.
    """
    snapshot = build_structure_snapshots(bars, price_basis=price_basis)
    source = bars.copy(deep=True) if isinstance(bars, pd.DataFrame) else pd.DataFrame(bars)
    lookup = {(row["stock"], row["date"]): row["features"] for row in snapshot["rows"]}
    keys = [(str(row.get("stock")).strip(), _day(row.get("date"))) for row in source.to_dict(orient="records")]
    source["structure_features"] = [copy.deepcopy(lookup[key]) for key in keys]
    return source, copy.deepcopy(snapshot["metadata"])


__all__ = ["SCHEMA", "CODE_SEMANTIC_VERSION", "FEATURE_NAMES", "canonical_input_payload",
           "build_structure_snapshots", "attach_structure_features", "derive_structure",
           "derive_wyckoff_row", "derive_ict"]
