"""Research-only empirical calibration of D+5 paths, independent of portfolio policy."""

from __future__ import annotations

from hashlib import sha256
import json
import logging

import numpy as np
import pandas as pd

from my_strategy.core.paths import ARTIFACT_ROOT

LOG = logging.getLogger(__name__)
CALIBRATIONS = ARTIFACT_ROOT / "stock_forecasts/calibration/v1"
EXPERTS = ("rag", "knn", "multimodal")
LABELS = {"rag": "RAG", "knn": "KNN", "multimodal": "多模态"}


def ranks(experts: dict, day: str) -> dict[str, float]:
    """Use only same-date point-in-time ranks. Missing values never vote."""
    result = {}
    for name in EXPERTS:
        source = experts.get(name) or {}
        rank = source.get("rank")
        if (source.get("as_of") == day and isinstance(rank, (int, float)) and 0 <= rank <= 1
                and all(not source.get(key) or source[key] < day for key in ("fit_label_end", "latest_label_end"))):
            result[name] = rank
    return result


def _fit(observations: list[dict], day: str, names: tuple[str, ...]) -> tuple[dict, dict]:
    rows = [row for row in observations if row["day"] < row["end"] < day
            and all(key in row["ranks"] for key in names)]
    if len(rows) < 6 or len({row["day"] for row in rows}) < 3:
        raise ValueError("已到期的同口径历史样本不足")
    # Unit ridge penalty, no intercept. Neutral expert ranks leave all paths equally likely.
    x = 2 * np.array([[row["ranks"][key] for key in names] for row in rows]) - 1
    y = np.array([row["position"] for row in rows])
    beta = np.linalg.solve(x.T @ x + np.eye(len(names)), x.T @ y)
    return dict(zip(names, beta.tolist(), strict=True)), {
        "n": len(rows), "last_label": max(row["end"] for row in rows), "method": "terminal_rank_ridge_v1"}


def reweight(prediction: dict, current: dict, observations: list[dict], day: str) -> dict:
    """Tilt intact paths by D+5 terminal rank and recompute each day's close quantiles."""
    if prediction["status"] != "pass" or not current:
        raise ValueError("缺少通过质量校验的路径或同日专家评分")
    weights, fit = _fit(observations, day, tuple(current))
    tilt = float(np.clip(sum(weights[k] * (2 * rank - 1) for k, rank in current.items()), -.5, .5))
    closes = np.asarray(prediction["samples"], dtype=float)[:, :, 3]
    order = pd.Series(closes[:, -1]).rank(method="average").to_numpy()
    z = 2 * (order - .5) / len(order) - 1
    # Uniform rank variance is approximately 1/3. Bound the tilt to limit tail leverage.
    mass = np.exp(3 * tilt * z)
    mass /= mass.sum()
    forecast = []
    for date, values in zip(prediction["dates"], closes.T, strict=True):
        indices = np.argsort(values, kind="stable")
        w = mass[indices]
        cdf = np.cumsum(w) - w / 2
        q = np.interp([.1, .5, .9], (cdf - cdf[0]) / (cdf[-1] - cdf[0]), values[indices])
        forecast.append({"date": date, "close_p10": float(q[0]), "close": float(q[1]), "close_p90": float(q[2])})
    return {"forecast": forecast, "weights": weights, "score": 50 * (1 + tilt),
            "fit": fit, "effective_paths": float(1 / (mass @ mass))}


def _calibration() -> tuple[dict, str]:
    latest = max(CALIBRATIONS.glob("*.json"), default=None)
    if not latest:
        raise ValueError("未找到滚动校准记录")
    raw = latest.read_bytes()
    if sha256(raw).hexdigest() != latest.stem.split("_")[-1]:
        raise ValueError("滚动校准记录校验失败")
    data = json.loads(raw)
    if data.get("schema") != "khquant_stock_path_calibration_v1" or not latest.name.startswith(data["run_id"] + "_"):
        raise ValueError("校准记录版本或来源不匹配")
    return data, latest.stem


def for_chart(prediction: dict, symbol: str, day: str, mode: str) -> dict:
    """Augment a verified forecast. Retrieval or calibration failure preserves raw Kronos."""
    base = {"forecast": [], "experts": {}, "weights": {}, "score": None, "agreement": "证据不足"}
    if mode == "kronos":
        return {**base, "status": "disabled", "reason": "仅执行 Kronos"}
    try:
        from .stock_forecast_scores import scores

        base["experts"] = scores(symbol, day)
        current = ranks(base["experts"], day)
        if len(current) > 1:
            signs = {np.sign(value - .5) for value in current.values()}
            base["agreement"] = "一致" if len(signs) == 1 else "分歧"
        if prediction["status"] != "pass":
            raise ValueError("采样质量未通过，不进行路径加权")
        if not current:
            raise ValueError("无可核验的同日专家分量")
        data, identity = _calibration()
        result = reweight(prediction, current, data["observations"], day)
        missing = [LABELS[key] for key in EXPERTS if key not in current]
        reason = "、".join(missing) + " 缺失，已用其余专家校准" if missing else "三类专家参与校准"
        if any(prediction["parameters"].get(k) != v for k, v in data["parameters"].items() if k != "device"):
            reason += "。参数与历史校准不同，沿用基准参数的研究系数"
        return {**base, **result, "status": "available", "reason": reason, "calibration": identity}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, np.linalg.LinAlgError) as error:
        LOG.warning("Expert calibration unavailable %s %s: %s", symbol, day, error)
        return {**base, "status": "unavailable", "reason": f"{error}，仅展示 Kronos。"}
