"""Read-only P1 diagnostics. No fitting, selection, publication or financial backfill."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from copy import deepcopy
from threading import Lock

import numpy as np
import pandas as pd

from my_strategy.validation.leakage import validate_feature_columns_no_lookahead

from . import adaptive_diagnostics as diag
from . import adaptive_portal as portal
from . import ml_rank

LOG = logging.getLogger(__name__)
WAIT = 2.0
_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="p1-diagnostics")
_LOCK = Lock()
_CACHE = {}
_INFLIGHT = {}
SPECS = {
    "momentum_40_10": ("分段动量", "等权合成前 40 至 10 日、前 10 至 2 日复权收益"),
    "reversal_1_3": ("短期反转", "最近 1 日与 3 日复权收益均值取负"),
    "tail_20": ("尾部防御", "最近 20 日最差单日收益，越高越抗跌"),
    "pressure_10": ("量价联动", "最近 10 日收益与对数成交额日变动的相关系数"),
    "efficiency_15": ("路径效率", "最近 15 日收益之和除以绝对收益之和"),
}
LABELS = [f"{key}{h}" for h in diag.HORIZONS for key in ("end", "y")]
FIELDS = ["close", "log_amount"]
PANEL = "signals/panel.parquet"


def _features(part):
    """One fold only. Missing stock sessions interrupt windows, including momentum gaps."""
    day, dates = pd.factorize(part.date)
    code, stocks = pd.factorize(part.stock)

    def wide(name):
        matrix = np.full((len(dates), len(stocks)), np.nan)
        matrix[day, code] = part[name]
        return pd.DataFrame(matrix)

    close = wide("close")
    change = wide("log_amount").diff()
    ret = close.pct_change(fill_method=None)
    momentum = (close.shift(10) / close.shift(40) + close.shift(2) / close.shift(10)) * 0.5 - 1
    short = -(ret + close.pct_change(3, fill_method=None)) * 0.5
    r, v = ret.rolling(10), change.rolling(10)
    cov = (ret * change).rolling(10).mean() - r.mean() * v.mean()
    denom = r.std(ddof=0) * v.std(ddof=0)
    distance = ret.abs().rolling(15).sum()
    factors = [
        momentum.where(close.rolling(41).count() == 41),
        short.where(close.rolling(4).count() == 4),
        ret.rolling(20).min(),
        (cov / denom.where(denom > 1e-12)).clip(-1, 1),
        ret.rolling(15).sum() / distance.where(distance > 0),
    ]
    return np.column_stack([factor.to_numpy()[day, code] for factor in factors])


def _ic(x, target):
    """Exact average-tie Spearman ranks for each pair on this date's common stocks."""
    valid = np.isfinite(x) & np.isfinite(target[:, None])
    n = valid.sum(axis=0)

    def centered(values):
        ranks = pd.DataFrame(np.where(valid, values, np.nan)).rank().to_numpy()
        return np.nan_to_num(ranks - (n + 1) / 2)

    a, b = centered(x), centered(target[:, None])
    ic = diag._divide((a * b).sum(axis=0), np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0)))
    ic[n < diag.MIN_CROSS_SECTION] = np.nan
    return ic, n, int(np.isfinite(target).sum())


def _metrics(history, i):
    result = {}
    for h in diag.HORIZONS:
        daily = np.array([day[h][0][i] for day in history])
        n = sum(int(day[h][1][i]) for day in history)
        total = sum(day[h][2] for day in history)
        result[str(h)] = {
            "rank_ic": diag._mean(daily),
            "ic_days": int(np.isfinite(daily).sum()),
            "labeled": n,
            "coverage": n / total if total else None,
        }
    return result


def _analyze(frame, start, boundary, end, count):
    keys = ["date", "stock", "fold"]
    daily = frame[["date", "fold"]].drop_duplicates()
    if (
        frame.empty
        or len(frame) != count
        or frame[keys].isna().any(axis=None)
        or frame.duplicated(diag.KEYS).any()
        or daily.date.duplicated().any()
        or not frame.date.is_monotonic_increasing
        or frame.date.iloc[0] != pd.Timestamp(start)
        or frame.date.iloc[-1] != pd.Timestamp(end)
        or daily.loc[daily.fold.eq("oos_2"), "date"].min() != pd.Timestamp(boundary)
        or not frame.fold.eq("oos_2").equals(frame.date.ge(pd.Timestamp(boundary)))
        or tuple(daily.fold.drop_duplicates()) != diag.FOLDS
        or not np.isfinite(frame[FIELDS]).all(axis=None)
        or frame.close.le(0).any()
        or not validate_feature_columns_no_lookahead([*FIELDS, *SPECS], label_columns=LABELS)["ok"]
    ):
        raise ValueError("开发期、价格或研究股票日不符。")
    for h in diag.HORIZONS:
        # Validate the exact same-fold T+1 -> T+1+h open clock, including the missing tail.
        ml_rank._target(frame, h)
    folds, correlations = {}, []
    for fold, part in frame.groupby("fold", sort=False, observed=True):
        factors = _features(part[[*diag.KEYS, *FIELDS]])
        peers = part[list(diag.FACTORS)].to_numpy(dtype=float)
        if (peers < 0).any() or (peers > 1).any() or np.isinf(factors).any():
            raise ValueError("开发期因子越界。")
        targets = {h: part[f"y{h}"].to_numpy(dtype=float) for h in diag.HORIZONS}
        days = []
        for idx in part.groupby("date", sort=False).indices.values():
            x = factors[idx]
            days.append({h: _ic(x, y[idx]) for h, y in targets.items()})
            mature = np.isfinite(targets[5][idx])
            if mature.sum() >= diag.MIN_CROSS_SECTION:
                ranked = pd.DataFrame(np.column_stack((x, peers[idx]))[mature]).rank().to_numpy()
                correlations.append(diag._correlation(ranked)[: len(SPECS), len(SPECS) :])
        folds[fold] = days
    records = [row for days in folds.values() for row in days]
    corr = np.asarray(correlations)
    rows = []
    for i, (name, (label, formula)) in enumerate(SPECS.items()):
        horizons = _metrics(records, i)
        stats = {fold: _metrics(days, i) for fold, days in folds.items()}
        peers = {key: diag._mean(corr[:, i, j]) if len(corr) else None for j, key in enumerate(diag.FACTORS)}
        peer = max((k for k, v in peers.items() if v is not None), key=lambda k: abs(peers[k]), default=None)
        rows.append(
            {
                "id": name,
                "label": label,
                "formula": formula,
                "coverage": horizons["5"]["coverage"],
                "available": all(v["ic_days"] > 0 for fold in stats.values() for v in fold.values()),
                "peer": peer,
                "correlation": peers.get(peer),
                "horizons": horizons,
                "folds": stats,
            }
        )
    return rows


def _read(path, start, boundary, end, count):
    frame = pd.read_parquet(
        path,
        columns=[*diag.KEYS, "fold", *FIELDS, *diag.FACTORS, *LABELS],
        filters=[
            ("date", ">=", pd.Timestamp(start)),
            ("date", "<=", pd.Timestamp(end)),
            ("fold", "in", list(diag.FOLDS)),
        ],
    )
    return _analyze(frame, start, boundary, end, count)


def _verified(data, args):
    """The single worker rechecks identity on hits and before caching new summaries."""
    path = portal._signal(data, PANEL)
    key = (data["score_receipt"], path, *args)
    if key not in _CACHE:
        rows = _read(path, *args)
        if portal._signal(data, PANEL) != path:
            raise ValueError("诊断期间评分来源已改变。")
        if len(_CACHE) >= 4:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = rows
    return _CACHE[key]


def extensions(data: dict) -> dict:
    """Bound GET latency and retain only small summaries for verified score receipts."""
    start, end = data["request"]["source"]["start"], data["end"]
    output = {
        "run_id": data["run_id"],
        "start": start,
        "end": end,
        "research_only": True,
        "development_only": True,
        "rows": [],
        "p2": {
            "enabled": False,
            "reason": "开发快照缺少可核验的财报公告时点与历史修订版本，未启用财务因子。",
        },
    }
    pending = dict(output, status="pending", message="正在计算开发折日截面诊断，请稍后刷新。")
    try:
        if (
            data["development_only"] is not True
            or data["research_only"] is not True
            or end != data["request"]["source"]["end"]
            or end >= data["as_of"]
        ):
            raise ValueError("扩展诊断仅允许已完成的开发期。")
        args = (start, data["start"], end, data["coverage"]["development"])
        key = (data["run_id"], data["score_receipt"], *args)
        with _LOCK:
            future = _INFLIGHT.get(key)
            if future is None or future.done():
                if any(not item.done() for item in _INFLIGHT.values()):
                    return pending
                _INFLIGHT.clear()
                future = _INFLIGHT[key] = _POOL.submit(_verified, data, args)
        rows = future.result(timeout=WAIT)
        return dict(
            output,
            status="ready",
            rows=deepcopy(rows),
            message=(
                "两开发折独立预热。按次日开盘起算的已成熟超额收益计算日均秩 IC，每日至少 20 股。"
                "覆盖及与原八项因子的日均秩相关按 5 日成熟样本统计。仅作诊断，未参与选股或晋级。"
            ),
        )
    except TimeoutError:
        return pending
    except portal.ERRORS as exc:
        LOG.warning("扩展因子诊断不可用：%s", exc)
        return dict(output, status="unavailable", message="开发期评分证据或标签时点核验失败。")
