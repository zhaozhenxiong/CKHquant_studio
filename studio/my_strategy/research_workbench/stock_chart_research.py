"""Derived, read-only layers for the stock research chart.

The adapter consumes the same raw bars and frozen replay evidence as the stock
page. It never downloads prices, runs inference, invents future sessions, or
promotes mechanical geometry into a trading confirmation.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
import copy
from datetime import date
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import latent_api
from .expert_structure_features import derive_ict as _ict
from .expert_structure_features import derive_structure as _structure
from .expert_structure_features import derive_wyckoff_row as _wyckoff_row

SCHEMA = "khquant_stock_research_v1"
PREDICTION_FILE = "reports/stock_research_prediction.json"
PRICES = ("open", "high", "low", "close")
VOLUME_WINDOW = 20
CHIP_WINDOW = 120
NO_TRADE_STATUSES = {"suspended", "delisted", "not_listed"}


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


def _optional(value: Any) -> float | None:
    return float(value) if value is not None and math.isfinite(float(value)) else None


def _day(value: Any, label: str = "日期") -> str:
    try:
        return pd.Timestamp(value).date().isoformat()
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label}无效。") from error


def _validate_bars(rows: Sequence[dict]) -> tuple[list[dict], list[dict]]:
    slots, closed, previous = [], [], None
    for index, original in enumerate(rows):
        day = _day(original.get("time"), f"第 {index} 根日线")
        if previous is not None and day <= previous:
            raise ValueError("日线日期必须严格递增且不能重复。")
        previous = day
        item = {"time": day, "status": original.get("status") or "tradable",
                "open": None, "high": None, "low": None, "close": None, "volume": None,
                "is_closed": False}
        values = [original.get(key) for key in PRICES]
        if all(value is None for value in values):
            item["volume_status"] = "nontrading" if item["status"] in NO_TRADE_STATUSES else "missing"
            slots.append(item)
            continue
        if original.get("is_closed", True) is not True:
            raise ValueError("历史图只接受真实闭合日线。")
        for key, value in zip(PRICES, values, strict=True):
            item[key] = _finite(value, f"{day} {key}", positive=True)
        if item["high"] < max(item["open"], item["low"], item["close"]) or item["low"] > min(item["open"], item["high"], item["close"]):
            raise ValueError(f"{day} 的 OHLC 几何不一致。")
        volume = original.get("volume_shares", original.get("volume"))
        if volume is not None:
            item["volume"] = _finite(volume, f"{day} volume")
            if item["volume"] < 0:
                raise ValueError(f"{day} 成交量不能为负。")
        item["volume_status"] = original.get("volume_status") or (
            "missing" if volume is None else "zero_volume" if item["volume"] == 0 else "reported"
        )
        item["is_closed"] = True
        slots.append(item)
        closed.append(copy.deepcopy(item))
    return slots, closed


def _quantile(rows: list[dict], key: str, probability: float) -> float | None:
    values = sorted(row[key] for row in rows if row.get(key) is not None)
    if not values:
        return None
    position = (len(values) - 1) * probability
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def _chip_profile(sample: list[dict]) -> dict:
    weighted = sorted(((bar["high"] + bar["low"] + bar["close"]) / 3, bar["volume"])
                      for bar in sample if bar["volume"] is not None and bar["volume"] > 0)
    missing = sum(bar["volume"] is None for bar in sample)
    profile = {
        "status": "available" if len(sample) == CHIP_WINDOW and not missing else "partial",
        "window_start": sample[0]["time"], "as_of": sample[-1]["time"],
        "required_bars": CHIP_WINDOW, "observed_bars": len(sample), "weighted_bars": len(weighted),
        "missing_volume_bars": missing, "zero_volume_bars": len(sample) - len(weighted) - missing,
        "chip70_low": None, "chip50": None, "chip70_high": None, "bins": [],
    }
    if not weighted:
        return {**profile, "status": "unavailable"}

    prices, weights = (np.asarray(values) for values in zip(*weighted, strict=True))
    cumulative = np.cumsum(weights)
    total = cumulative[-1]
    low, middle, high = prices[np.searchsorted(cumulative, total * np.asarray([.15, .5, .85]))]
    lower, upper = prices[0], prices[-1]
    edges = np.linspace(lower, upper, 49) if upper > lower else np.asarray([lower - .005, upper + .005])
    masses = np.histogram(prices, bins=edges, weights=weights / total)[0]
    return {**profile, "chip70_low": float(low), "chip50": float(middle), "chip70_high": float(high),
            "bins": [{"price_low": float(edges[index]), "price_high": float(edges[index + 1]), "mass_fraction": float(mass)}
                     for index, mass in enumerate(masses)]}


def _price_sample(bars: list[dict], index: int, length: int) -> list[float]:
    items = bars[max(0, index + 1 - length):index + 1]
    return [item["close"] for item in items if item["status"] != "incomplete"]


def _indicators(bars: list[dict], *, chips: bool, first_visible: int = 0) -> dict:
    rows, profiles = [], {}
    for index in range(first_visible, len(bars)):
        bar = bars[index]
        row = {"time": bar["time"], "is_closed": bar.get("is_closed", True)}
        for window in (5, 10, 20, 60):
            sample = _price_sample(bars, index, window)
            row[f"ma{window}"] = sum(sample) / window if len(sample) == window else None
        sample = _price_sample(bars, index, 20)
        if len(sample) == 20:
            values = np.asarray(sample, dtype=float)
            deviation = float(values.std(ddof=0))
            row.update(boll_mid=float(values.mean()), boll_upper=float(values.mean() + 2 * deviation),
                       boll_lower=float(values.mean() - 2 * deviation))
        else:
            row.update(boll_mid=None, boll_upper=None, boll_lower=None)
        previous = bars[max(0, index - VOLUME_WINDOW):index]
        volumes = [item["volume"] for item in previous if item["volume"] is not None and item["is_closed"]]
        row.update(volume_window_required=VOLUME_WINDOW, volume_window_observed=len(previous),
                   volume_window_valid=len(volumes))
        row["volume_mean20_prior"] = sum(volumes) / VOLUME_WINDOW if len(volumes) == VOLUME_WINDOW else None
        row["relative_volume20"] = (bar["volume"] / row["volume_mean20_prior"]
                                    if bar.get("volume") is not None and row["volume_mean20_prior"] else None)
        if chips:
            profile = _chip_profile(bars[max(0, index + 1 - CHIP_WINDOW):index + 1])
            profiles[bar["time"]] = profile
            row.update(chip70_low=profile["chip70_low"], chip50=profile["chip50"],
                       chip70_high=profile["chip70_high"], chip_status=profile["status"])
        rows.append(row)
    return {"rows": rows, "chip_profiles": profiles,
            "chip_method": "rolling_120_closed_bars_hlc3_volume_weighted;not_shareholder_cost"}


def _sources(bars: list[dict], indicators: dict, fractals: list[dict], first_visible: int) -> tuple[list[dict], list[dict]]:
    events = []
    for fractal in fractals:
        events.append({"source": "structure", "date": fractal["time"], "side": "SELL" if fractal["kind"] == "top" else "BUY",
                       "event_type": ("顶" if fractal["kind"] == "top" else "底") + "分型 · 回溯结构",
                       "first_available_at": fractal["confirmed_at"], "confirmed_at": fractal["confirmed_at"],
                       "reference_price": fractal["price"], "confirmed": True, "input_eligible": True,
                       "candidate_eligible": True, "evidence_visible": True, "excluded": False})
    volume_rows = []
    for index, indicator in enumerate(indicators["rows"], first_visible):
        row, event = _wyckoff_row(bars, index, indicator["relative_volume20"])
        volume_rows.append(row)
        if event:
            events.append(event)
    return events, volume_rows


def _period(key: str, day: str) -> str:
    if key == "月线":
        return day[:7]
    iso = date.fromisoformat(day).isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def _aggregate(slots: list[dict], key: str, trading_sessions: list[str], through: str) -> list[dict]:
    calendar = {}
    for day in trading_sessions:
        calendar.setdefault(_period(key, day), []).append(day)
    groups = {}
    for slot in slots:
        groups.setdefault(_period(key, slot["time"]), []).append(slot)
    result = []
    for period, days in groups.items():
        rows = [slot for slot in days if slot["is_closed"]]
        if not rows:
            continue
        last = rows[-1]
        scheduled = calendar.get(period, [])
        stamp = pd.Timestamp(last["time"])
        boundary = stamp + pd.Timedelta(days=(6 - stamp.weekday()) if key == "周线" else stamp.days_in_month - stamp.day)
        calendar_verified = bool(scheduled and trading_sessions[-1] >= boundary.date().isoformat())
        observed = {slot["time"] for slot in days if slot["is_closed"] or slot["status"] in NO_TRADE_STATUSES}
        due = {day for day in scheduled if day <= through}
        missing = len(due - observed)
        status = "incomplete" if not calendar_verified or missing else "forming" if scheduled[-1] > through else "tradable"
        volumes = [row["volume"] for row in rows if row["volume"] is not None]
        volume = sum(volumes) if not missing and len(volumes) == len(rows) else None
        result.append({"time": last["time"], "period": period, "open": rows[0]["open"],
                       "high": max(row["high"] for row in rows), "low": min(row["low"] for row in rows), "close": last["close"],
                       "period_start": scheduled[0] if calendar_verified else rows[0]["time"],
                       "period_end": scheduled[-1] if calendar_verified else last["time"],
                       "expected_sessions": len(scheduled) if calendar_verified else None, "observed_sessions": len(observed),
                       "missing_sessions": missing if calendar_verified else None, "volume": volume,
                       "volume_status": "missing" if volume is None else "zero_volume" if volume == 0 else "reported",
                       "is_closed": status == "tradable", "status": status})
    return result


def _frozen_prediction(result: dict) -> dict | None:
    if result.get("research_prediction") is not None:
        return result["research_prediction"]
    run_id = result.get("context", {}).get("run_id")
    if not run_id:
        return None
    try:
        folder = latent_api._run_folder(run_id)
        path = latent_api._safe(folder, folder / PREDICTION_FILE)
    except latent_api.RouteError:
        return None
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _empty_prediction(status: str, reason: str) -> dict:
    return {"status": status, "reason": reason, "forecast": [], "dates": [], "samples": [], "quality": {},
            "validation": {"future_sessions_fabricated": False, "inference_triggered_by_chart": False}}


def _path_valid(path: list) -> bool:
    try:
        if len(path) != 5 or any(not isinstance(row, list) or len(row) != 6 for row in path):
            return False
        values = [[_finite(value, "预测样本") for value in row] for row in path]
    except ValueError:
        return False
    return all(row[0] > 0 and row[1] > 0 and row[2] > 0 and row[3] > 0 and row[4] >= 0 and row[5] >= 0
               and row[1] >= max(row[0], row[2], row[3]) and row[2] <= min(row[0], row[1], row[3]) for row in values)


def _prediction(payload: dict | None, symbol: str, bars: list[dict]) -> dict:
    if payload is None:
        return _empty_prediction("not_executed", "当前冻结回放没有已封存的股票预测工件；页面加载不会自动推理。")
    if not isinstance(payload, dict):
        raise ValueError("预测工件必须是 JSON 对象。")
    if payload.get("status") in {"unavailable", "not_executed", "not_requested"}:
        if payload.get("symbol") not in {None, symbol}:
            raise ValueError("预测标的与行情标的不一致。")
        return _empty_prediction("not_executed" if payload["status"] != "unavailable" else "unavailable",
                                 str(payload.get("reason") or "预测未执行。"))
    native = payload.get("schema") == "kcpredict_research_v1"
    forecast_root = payload.get("prediction", payload) if native else payload
    if forecast_root.get("schema") not in {"khquant_stock_prediction_v1", "kronos_forecast_v1"} or forecast_root.get("status") != "completed":
        raise ValueError("预测工件不符合已完成的冻结预测契约。")
    input_info = forecast_root.get("input") or {}
    quality = forecast_root.get("quality") or {}
    if forecast_root.get("symbol") != symbol or input_info.get("symbol", symbol) != symbol:
        raise ValueError("预测标的与行情标的不一致。")
    last = bars[-1]
    for stamp in (forecast_root.get("as_of"), input_info.get("history_end")):
        if stamp is not None and _day(stamp) != last["time"]:
            raise ValueError("预测截止日必须等于最后真实闭合日线。")
    if input_info.get("last_close") is not None and not math.isclose(_finite(input_info["last_close"], "预测末收盘"), last["close"], rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError("预测末收盘与真实历史不一致。")
    if type(quality.get("prediction_usable")) is not bool:
        raise ValueError("预测质量必须明确给出 prediction_usable。")
    identity = forecast_root.get("identity") or {}
    horizon = input_info.get("horizon", (identity.get("parameters") or {}).get("horizon"))
    if type(horizon) is not int or horizon != 5:
        raise ValueError("个股图只展示冻结的五个交易日预测。")
    forecast = copy.deepcopy(forecast_root.get("forecast") or [])
    dates = [_day(row.get("date"), "预测日期") for row in forecast]
    if len(forecast) != horizon or dates != sorted(set(dates)) or any(day <= last["time"] for day in dates):
        raise ValueError("预测必须有五个严格位于历史之后的唯一交易日。")
    if identity.get("future_dates") != dates:
        raise ValueError("预测日期必须与冻结交易日历身份完全一致。")
    for row in forecast:
        row["date"] = _day(row["date"])
        for field in (*PRICES, "close_p10", "close_p90"):
            if field in row or field in {"close", "close_p10", "close_p90"}:
                row[field] = _finite(row.get(field), f"预测 {field}", positive=True)
        if row.get("volume") is not None:
            row["volume"] = _finite(row["volume"], "预测 volume")
        if not row["close_p10"] <= row["close"] <= row["close_p90"]:
            raise ValueError("预测收盘价分位数顺序无效。")
        if all(field in row for field in PRICES) and (row["high"] < max(row["open"], row["low"], row["close"]) or row["low"] > min(row["open"], row["high"], row["close"])):
            raise ValueError("预测中位 OHLC 几何无效。")
    mask = quality.get("valid_mask")
    if not isinstance(mask, list) or not mask or not all(type(value) is bool for value in mask):
        raise ValueError("预测质量缺少布尔 valid_mask。")
    count = sum(mask)
    if bool(count) != bool(forecast):
        raise ValueError("有效预测样本数与未来路径不一致。")
    if quality.get("valid_samples") != count or quality.get("requested_samples") != len(mask):
        raise ValueError("预测样本统计与 valid_mask 不一致。")
    if not math.isclose(_finite(quality.get("valid_fraction"), "预测有效率"), count / len(mask), rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError("预测有效率与 valid_mask 不一致。")
    minimum = _finite(quality.get("minimum_valid_fraction", .8), "预测有效率门槛")
    if not 0 < minimum <= 1:
        raise ValueError("预测有效率门槛必须位于 0 到 1 之间。")
    numerical = count >= quality.get("minimum_valid_samples", 8) and count / len(mask) >= minimum
    if quality["prediction_usable"] and not numerical:
        raise ValueError("prediction_usable 与样本质量门槛矛盾。")
    samples = copy.deepcopy(forecast_root.get("samples") or [])
    if samples:
        if len(samples) != len(mask) or any(len(path) != horizon for path in samples):
            raise ValueError("预测样本形状与 horizon 不一致。")
        if [_path_valid(path) for path in samples] != mask:
            raise ValueError("预测样本有效性与 quality.valid_mask 不一致。")
        valid_paths = [path for path, valid in zip(samples, mask, strict=True) if valid]
        for index, row in enumerate(forecast):
            closes = [float(path[index][3]) for path in valid_paths]
            for field, probability in (("close", .5), ("close_p10", .1), ("close_p90", .9)):
                expected = float(np.quantile(closes, probability))
                if not math.isclose(row[field], expected, rel_tol=1e-7, abs_tol=1e-7):
                    raise ValueError("预测分位数不能由有效样本复算。")
        samples = valid_paths
    status = "pass" if quality["prediction_usable"] else "fail"
    return {"status": status, "reason": "预测质量通过；仍只是模型情景。" if status == "pass" else "预测质量未通过；只保留采样情景，不升级为可用预测。",
            "forecast": forecast, "dates": dates, "samples": samples, "quality": copy.deepcopy(quality),
            "summary": copy.deepcopy(forecast_root.get("summary")), "parameters": copy.deepcopy(identity.get("parameters") or {}),
            "resource": copy.deepcopy(forecast_root.get("resource") or {}),
            "validation": {"symbol_cutoff_last_close": True, "future_calendar_identity": True,
                           "samples_recomputed": bool(samples), "future_sessions_fabricated": False, "inference_triggered_by_chart": False}}


def build_research(
    result: dict,
    prediction_payload: dict | None = None,
    *,
    history_bars: Sequence[dict] | None = None,
    trading_sessions: Iterable[str | date] | None = None,
) -> dict:
    """Calculate on same-source prior observations and return only the requested interval."""
    symbol = result["symbol"]
    slots, closed = _validate_bars(result.get("bars") or [])
    if not closed:
        return {"schema": SCHEMA, "status": "unavailable", "reason": "所选区间没有真实闭合日线。",
                "meta": {"symbol": symbol, "months": 3, "data_end": None}, "bars": slots,
                "layers": {"frequencies": {}, "source_events": [], "volume_rows": []},
                "prediction": _empty_prediction("unavailable", "缺少真实闭合历史，不能评估预测。")}
    history_slots, history_closed = _validate_bars(history_bars if history_bars is not None else [])
    if history_slots and history_slots[-1]["time"] >= slots[0]["time"]:
        raise ValueError("指标预热行情必须早于请求范围的第一根日线。")
    through = _day((result.get("context") or {}).get("end") or slots[-1]["time"])
    if slots[-1]["time"] > through:
        raise ValueError("展示行情晚于请求结束日期。")
    sessions = sorted({_day(day, "交易日历日期") for day in trading_sessions}) if trading_sessions is not None else []
    all_closed = history_closed + closed
    daily_indicators = _indicators(all_closed, chips=True, first_visible=len(history_closed))
    pens, zones, fractals, divergences = _structure(closed)
    events, volume_rows = _sources(all_closed, daily_indicators, fractals, len(history_closed))
    frequencies = {"日线": {"bars": slots, "pens": pens, "zones": zones, "fractals": fractals,
                           "divergences": divergences, "indicators": daily_indicators}}
    for name in ("周线", "月线"):
        aggregates = _aggregate(history_slots + slots, name, sessions, through)
        first_period = _period(name, slots[0]["time"])
        first_visible = next((index for index, bar in enumerate(aggregates) if bar["period"] >= first_period), len(aggregates))
        bars = aggregates[first_visible:]
        indicators = _indicators(aggregates, chips=False, first_visible=first_visible)
        p, z, f, d = _structure(bars) if len(bars) >= 3 else ([], [], [], [])
        frequencies[name] = {"bars": bars, "pens": p, "zones": z, "fractals": f, "divergences": d, "indicators": indicators}
    prediction = _prediction(prediction_payload if prediction_payload is not None else _frozen_prediction(result), symbol, closed)
    return {"schema": SCHEMA, "status": "available", "meta": {"symbol": symbol, "months": 3,
            "data_end": closed[-1]["time"], "price_basis": "unadjusted", "timezone": "Asia/Shanghai",
            "closed_bars": len(closed), "calendar_slots": len(slots), "derivation": "local_closed_daily_bars",
            "history_closed_bars": len(history_closed), "volume_unit": "shares",
            "volume_status_counts": dict(Counter(row["volume_status"] for row in slots))},
            "bars": slots, "layers": {"frequencies": frequencies, "source_events": events, "volume_rows": volume_rows},
            "ict": _ict(closed, fractals), "prediction": prediction,
            "notices": ["结构与 ICT 为日线机械派生参考，非买卖确认。", "筹码使用至多 120 根闭合日线的 HLC/3 与成交量加权，并标明实际覆盖。",
                        "参考结果不代表实际成交；真实信号、模拟成交、部分成交与拒单单独分层。"]}


def attach(
    result: dict,
    *,
    history_bars: Sequence[dict] | None = None,
    trading_sessions: Iterable[str | date] | None = None,
) -> dict:
    """Enrich a chart response without changing its original market/ledger facts."""
    enriched = dict(result)
    sessions = tuple(trading_sessions) if trading_sessions is not None else None
    try:
        enriched["research"] = build_research(result, history_bars=history_bars, trading_sessions=sessions)
        if enriched["research"].get("prediction", {}).get("status") == "unavailable":
            reason = enriched["research"]["prediction"]["reason"]
            enriched["warnings"] = [*result.get("warnings", []), reason]
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
        reason = f"预测工件校验未通过，未展示预测：{error}"
        try:
            fallback = dict(result)
            fallback["research_prediction"] = {"status": "unavailable", "symbol": result.get("symbol"), "reason": reason}
            enriched["research"] = build_research(fallback, history_bars=history_bars, trading_sessions=sessions)
            enriched["research"]["notices"].append(reason)
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            enriched["research"] = {"schema": SCHEMA, "status": "unavailable", "reason": f"研究图层暂不可用：{error}",
                                    "meta": {"symbol": result.get("symbol"), "months": 3},
                                    "prediction": _empty_prediction("unavailable", "研究输入校验未通过，未展示预测。")}
        enriched["warnings"] = [*result.get("warnings", []), enriched["research"]["reason"] if enriched["research"]["status"] == "unavailable" else reason]
    return enriched
