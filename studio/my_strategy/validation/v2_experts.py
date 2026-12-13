"""Pre-fit checks for the sealed development-only expert experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd


def approved_macro(frame: pd.DataFrame, features: tuple[str, ...]) -> pd.DataFrame:
    """Use only releases proven available by that session's archived cutoff."""
    cutoff = pd.to_datetime(frame["cutoff_at"], utc=True, errors="raise")
    available = pd.to_datetime(frame["fomc_available_at"], utc=True, errors="raise")
    if not frame.index.is_unique or not cutoff.dt.tz_convert("Asia/Shanghai").dt.date.eq(frame.index.date).all():
        raise ValueError("宏观数据重复或截点与信号日冲突。")
    ok = (frame["fomc_availability_basis"].eq("official_release_header")
          & available.le(cutoff) & np.isfinite(frame[list(features)]).all(axis=1))
    return frame.loc[ok, list(features)]


def check_panel(frame: pd.DataFrame, sessions: pd.DatetimeIndex, features: tuple[str, ...]) -> None:
    """Validate unique eligible keys, score inputs and the D5 label clock."""
    if (frame.empty or frame.duplicated(["stock", "date"]).any()
            or not frame.date.is_monotonic_increasing or not sessions.is_unique
            or not sessions.is_monotonic_increasing or not frame.date.isin(sessions).all()):
        raise ValueError("合格池日期、股票日或日历异常。")
    if not np.isfinite(frame[list(features)]).all(axis=None):
        raise ValueError("合格池缺少有效模型特征。")
    valid = frame.target.notna()
    if not np.isfinite(frame.loc[valid, "target"]).all():
        raise ValueError("训练目标非有限值。")
    days = sessions.get_indexer(frame.date[valid])
    if ((sessions.get_indexer(frame.trade_date[valid]) != days + 1).any()
            or (sessions.get_indexer(frame.label_end[valid]) != days + 6).any()):
        raise ValueError("D5 标签需要信号后下一开盘和第六个交易日开盘。")


def check_training(train: pd.DataFrame, evaluation_start: pd.Timestamp) -> None:
    """Reject any label or training observation not available before first forecast."""
    if (train.empty or train.target.isna().any() or not train.label_end.lt(evaluation_start).all()
            or not train.date.lt(train.label_end).all()):
        raise ValueError("存在未成熟训练标签或训练集为空。")
