"""Point-in-time guards for archived analog label joins."""
from __future__ import annotations

import numpy as np


def mature_only(values: np.ndarray, ends: np.ndarray, queries: np.ndarray, *, required=False) -> np.ndarray:
    """Expose only neighbors whose final price already existed before the close being scored."""
    if values.shape != ends.shape or values.ndim != 2 or queries.shape != (len(ends),):
        raise ValueError("案例值和标签时点的形状不匹配。")
    valid = np.isfinite(values) & ~np.isnat(ends) & (ends < queries[:, None])
    if required and not valid.all():
        raise ValueError("封存的近邻包含缺失或未在信号日前成熟的标签。")
    return np.where(valid, values, np.nan)
