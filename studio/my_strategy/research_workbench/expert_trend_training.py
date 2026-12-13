"""Causal SuperTrend selection contract shared by training and replay."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite

import numpy as np
import pandas as pd

from my_strategy.latent_quant.data import stock_supertrend

DEFAULT_ATR_PERIOD = 14
DEFAULT_MULTIPLIER = 3.0
KNN_WEIGHT_PCT = 68
INDICATORS = ("atr_method", "ema_period")
PARAMETERS = ("atr_period", "multiplier", *INDICATORS)
TREND_FIELDS = frozenset({"trend_training", *(f"trend_{key}" for key in PARAMETERS)})
WEB_DEFAULTS = {"atr_period": DEFAULT_ATR_PERIOD, "multiplier": DEFAULT_MULTIPLIER,
                "atr_method": "wilder", "ema_period": 50}


def parameters(settings: Mapping) -> dict:
    """Interpret archives that predate indicator settings as SMA with EMA disabled."""
    return {
        "atr_period": settings.get("atr_period", DEFAULT_ATR_PERIOD),
        "multiplier": settings.get("multiplier", DEFAULT_MULTIPLIER),
        "atr_method": settings.get("atr_method", "sma"),
        "ema_period": settings.get("ema_period", 0),
    }


def study_parameters(settings: Mapping) -> dict:
    return {f"trend_{key}": settings[key] for key in PARAMETERS if key in settings}


def policy(spec: Mapping | None) -> dict | None:
    """Validate optional study options and return the versioned parameters."""
    options = spec or {}
    enabled = options.get("trend_training", False)
    if type(enabled) is not bool:
        raise ValueError("SuperTrend 上行样本训练开关必须为布尔值。")
    if not enabled:
        return None
    supplied = {key: options[f"trend_{key}"] for key in PARAMETERS if f"trend_{key}" in options}
    values = parameters(supplied)
    period, multiplier = values["atr_period"], values["multiplier"]
    if (type(period) is not int or not 2 <= period <= 250 or type(multiplier) not in (int, float)
            or not isfinite(multiplier) or not 0.5 <= multiplier <= 10):
        raise ValueError("SuperTrend ATR 周期需在 2 至 250，倍数需在 0.5 至 10。")
    if values["atr_method"] not in ("sma", "wilder"):
        raise ValueError("ATR 算法须为简单平均或 Wilder ATR。")
    ema = values["ema_period"]
    if type(ema) is not int or (ema != 0 and not 2 <= ema <= 250):
        raise ValueError("EMA 周期须在 2 至 250，填 0 关闭筛选。")
    return {"atr_period": period, "multiplier": float(multiplier), "knn_weight_pct": KNN_WEIGHT_PCT,
            **{key: values[key] for key in INDICATORS if key in supplied}}


def direction(frame: pd.DataFrame, sessions: pd.DatetimeIndex, *, atr_period: int,
              multiplier: float, atr_method: str = "sma", ema_period: int = 0) -> pd.Series:
    """Calculate states on the full session index. EMA rejects an up-state as zero."""
    frozen = (atr_period, multiplier, atr_method) == (DEFAULT_ATR_PERIOD, DEFAULT_MULTIPLIER, "sma")
    if frozen and not ema_period:
        return frame["st_direction"].rename("supertrend_direction")
    columns = ["date", "stock", "close", "st_direction"] if frozen else ["date", "stock", "high", "low", "close"]
    prices = frame[columns].copy()
    prices["date"] = pd.to_datetime(prices["date"])
    sessions = pd.DatetimeIndex(sessions)
    result = pd.Series(np.nan, index=frame.index, name="supertrend_direction")
    for _, rows in prices.groupby("stock", sort=False):
        by_date = rows.set_index("date").reindex(sessions)
        if frozen:
            states = by_date["st_direction"]
        else:
            values, _, _ = stock_supertrend(by_date, atr_period=atr_period, multiplier=multiplier, atr_method=atr_method)
            states = pd.Series(values, index=sessions)
        if ema_period:
            close = by_date["close"]
            ema = close.groupby(close.isna().cumsum()).ewm(span=ema_period, adjust=False, min_periods=ema_period).mean()
            ema = ema.droplevel(0).reindex(sessions)
            states = states.mask(states.eq(1) & ~close.gt(ema), 0.0)
        result.loc[rows.index] = states.reindex(rows["date"]).to_numpy()
    return result


def fold_counts(frame: pd.DataFrame, window, rising: pd.Series) -> dict:
    """Count available rows and dates after each split's label maturity rule."""
    base = frame["signal_eligible"].eq(True)
    settled = np.isfinite(frame["target"]) & frame["label_end"].gt(frame["date"])
    masks = {name: mask & settled for name, mask in zip(
        ("train", "validation", "calibration"), window.masks(frame), strict=True,
    )}
    masks["evaluation"] = frame["date"].isin(window.evaluate)
    counts = {}
    for name, mask in masks.items():
        before = mask & base
        after = before & rising
        counts[name] = {"before_rows": int(before.sum()), "after_rows": int(after.sum()),
                        "before_dates": int(frame.loc[before, "date"].nunique()),
                        "after_dates": int(frame.loc[after, "date"].nunique())}
    mature = masks["evaluation"] & settled & frame["label_end"].le(window.evaluate[-1])
    mature &= base & rising
    counts["evaluation"]["mature_rows"] = int(mature.sum())
    counts["evaluation"]["mature_dates"] = int(frame.loc[mature, "date"].nunique())
    return counts


def validate_fold(period: str, counts: dict) -> None:
    """Enforce minimum chronological evidence after the rising-trend mask."""
    for stage, minimum in (("train", 100), ("validation", 20), ("calibration", 20)):
        dates = counts[stage]["after_dates"]
        if dates < minimum:
            raise ValueError(f"{period} 上行样本 {stage} 只有 {dates} 个成熟交易日，至少需要 {minimum} 个。")
    if counts["evaluation"]["mature_rows"] == 0:
        raise ValueError(f"{period} 上行样本评估期没有成熟标签。")
