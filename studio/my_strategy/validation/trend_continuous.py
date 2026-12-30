"""Guard the daily trend expert's input identity and strict point-in-time boundary."""

from __future__ import annotations

import pandas as pd


def check_inputs(panel: pd.DataFrame, queries: pd.DataFrame, features: tuple[str, ...]) -> None:
    """Require compatible up-state policies and one observation per stock/session."""
    if ("supertrend_eligible" in panel) != ("supertrend_eligible" in queries):
        raise ValueError("训练及查询必须使用相同的趋势资格规则。")
    gate = "supertrend_eligible" if "supertrend_eligible" in panel else "st_direction"
    for frame, extra in ((panel, ("label_end", "target")), (queries, ())):
        missing = {"stock", "date", gate, *features, *extra} - set(frame)
        if missing:
            raise ValueError(f"趋势 KNN 缺少输入字段 {sorted(missing)}。")
        if (frame.stock.isna().any() or frame.date.isna().any()
                or frame.duplicated(["date", "stock"]).any()):
            raise ValueError("趋势 KNN 股票日缺失或重复。")
        if not pd.api.types.is_datetime64_any_dtype(frame.date) or frame.date.dt.tz is not None:
            raise ValueError("趋势 KNN 需要本地交易日时间戳。")
    observed = panel.target.notna()
    if (panel.loc[observed, "label_end"].isna().any()
            or not panel.loc[observed, "label_end"].gt(panel.loc[observed, "date"]).all()):
        raise ValueError("趋势 KNN 标签结束时间必须晚于信号日。")


def check_training(first: pd.Timestamp, last_signal: pd.Timestamp, last_label: pd.Timestamp) -> None:
    """Check each fitted window before learning either the scale or the distance index."""
    if not (last_signal < first and last_label < first):
        raise ValueError("趋势 KNN 存在未来样本或未成熟标签。")
