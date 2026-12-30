"""Forward-only diagnostics. The selection code must never read this module's outputs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from my_strategy.latent_quant import execution as ex

from . import v3_engine as engine
from . import v3_evidence_replay as warning
from . import v3_native_fusion as fusion
from .runner import _write_table

HORIZONS = (1, 5, 10, 20)
BASKETS = (5, 10, 20, 50, 100)
EXPERTS = (*fusion.EXPERTS, "factors")
KEYS = engine.KEYS
METHOD = "选中日收盘选股，次日开盘至第 h+1 个交易日开盘。按原价检验进出限幅及成交，复权开盘价计算毛收益。停牌、缺失和受限样本单列。"


def _realized(frame, days):
    """Adjusted open returns for fixed horizons, gated by raw-price opening limits on both sides."""
    trade = frame.trade_open
    ok = (
        frame.has_trade_price.eq(True)
        & frame.adjusted_verified.eq(True)
        & frame.volume.gt(0)
        & frame.open.gt(0)
        & trade.gt(0)
        & ~frame.market_status.isin(["suspended", "delisted"])
    )
    prev = frame.provider_preclose.where(frame.provider_preclose.gt(0), frame.prev_trade_close)
    # Match the broker's fallback by board when the dated warning rule is unavailable.
    band = frame.limit_pct.fillna(pd.Series(np.where(frame.board.eq("star"), 0.20, 0.10), index=frame.index))
    upper = np.floor(prev * (1 + band) * 100 + 0.500000001) / 100
    lower = np.floor(prev * (1 - band) * 100 + 0.500000001) / 100
    valid = ok & prev.gt(0) & trade.ge(lower - 1.0e-8) & trade.le(upper + 1.0e-8)
    prices = frame.set_index(KEYS).open
    buy = prices.where((valid & trade.lt(upper - 1.0e-8)).to_numpy()).unstack().reindex(days)
    sell = prices.where((valid & trade.gt(lower + 1.0e-8)).to_numpy()).unstack().reindex(days)
    entry = buy.shift(-1)
    returns = {}
    for h in HORIZONS:
        returns[h] = sell.shift(-1 - h) / entry - 1
    return returns


def _order(x):
    # Input is already code-sorted, making the tie break identical to the daily ranking.
    good = np.flatnonzero(np.isfinite(x))
    return good[np.argsort(-x[good], kind="stable")]


def _target(symbols, marks, stamp, order, values, arm, returns):
    """Run original sizing only on a sufficient ranked prefix, extending if constraints bind."""
    n = min(len(order), 80)
    if not n:
        return {}
    while True:
        head = order[:n]
        rows = pd.DataFrame({"stock": symbols[head], "score": values[head]})
        audit = []
        weights = ex._targets(rows, marks, stamp, engine.STRATEGY, audit, candidates=rows)
        if len(weights) >= engine.STRATEGY.top_n or n == len(order):
            break
        n = min(len(order), n * 2)
    method = engine.METHODS.get(arm, "equal")
    if method == "equal":
        return weights
    return engine.sizing.resize(
        weights,
        marks,
        stamp,
        engine.STRATEGY,
        {a["stock"]: a for a in audit if a["stock"] in weights},
        method,
        None,
        returns,
    )[0]


def _stats(indices, y, weights=None):
    sample = y[indices]
    valid = np.isfinite(sample)
    count = int(valid.sum())
    if not count:
        return count, np.nan, np.nan
    # Cash buffers remain uninvested. Failed slots contribute zero to the target sleeve, never to its win rate.
    result = sample[valid].mean() if weights is None else weights[valid] @ sample[valid]
    return count, float(result), float((sample[valid] > 0).mean())


def _ic(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 20:
        return np.nan
    left = rankdata(x[valid])
    right = rankdata(y[valid])
    left -= left.mean()
    right -= right.mean()
    denom = np.sqrt((left @ left) * (right @ right))
    return float(left @ right / denom) if denom else np.nan


def _one(stamp, days, index, benchmark, signals, labels, returns, groups, experts):
    symbols = signals.stock.to_numpy()
    row_index = {s: j for j, s in enumerate(symbols)}
    marks = {
        r.stock: ex.Mark(float(r.trade_close), stamp, r.board, ex._name(r.industry))
        for r in signals[["stock", "trade_close", "board", "industry"]].itertuples(index=False)
    }
    for key in (*EXPERTS, *engine.ARMS):
        x = signals[key].to_numpy(float)
        order = _order(x)
        portfolio = key in engine.ARMS
        if portfolio:
            weights = _target(symbols, marks, stamp, order, x, key, returns)
            ids = np.array([row_index[s] for s in weights], dtype=int)
            size = np.array(list(weights.values()), dtype=float)
        for h in HORIZONS:
            end_pos = index + h + 1
            end = days[end_pos] if end_pos < len(days) else pd.NaT
            base = benchmark[end_pos] / benchmark[index + 1] - 1 if end_pos < len(days) else np.nan
            y = labels[h]
            common = (stamp, key, h, end)
            n, avg, rate = _stats(order[:20], y)
            experts.append((*common, n, rate, avg - base, _ic(x, y)))
            if portfolio:
                for top in BASKETS:
                    chosen = order[:top]
                    n, avg, rate = _stats(chosen, y)
                    groups.append((*common, f"Top{top}", len(chosen), n, avg, rate, avg - base))
                n, avg, rate = _stats(ids, y, size)
                groups.append((*common, "目标组合", len(ids), n, avg, rate, avg - base))
                groups.append((*common, "沪深300", 1, int(pd.notna(end)), base, np.nan, base - base))


def _save(path, table):
    """Partition parquet row groups by date range for bounded per-date requests."""
    temp = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
    table.to_parquet(temp, index=False, row_group_size=8192)
    temp.replace(path)


def build(paths: dict[str, Path], dest: Path) -> dict:
    """Calculate one independent set of diagnostics for every strategy and signal date."""
    dest.mkdir(exist_ok=True, parents=True)
    if any((dest / k).exists() for k in ("realized.parquet", "groups.parquet", "experts.parquet")):
        raise FileExistsError("禁止覆盖推荐验证结果。")
    ref = pd.read_parquet(paths["benchmark"], columns=["date", "open"])
    days = pd.DatetimeIndex(ref.date)
    if not len(days) or not days.is_monotonic_increasing or not days.is_unique or not ref.open.gt(0).all():
        raise ValueError("基准开盘价或日历无效。")
    cols = KEYS + [
        "industry",
        "board",
        "trade_open",
        "trade_close",
        "provider_preclose",
        "prev_trade_close",
        "market_status",
        "signal_eligible",
        "has_trade_price",
        "adjusted_verified",
        "volume",
        "open",
    ]
    market = pd.read_parquet(
        paths["market"], columns=cols, filters=[("date", ">=", days[0]), ("date", "<=", days[-1])]
    )
    tape, _, counts = warning._prepare(
        {"frame": market, "evidence": ex.load_market_evidence()},
        pd.read_parquet(paths["warnings"], columns=KEYS + warning.FIELDS),
        False,
    )
    market = tape["frame"]
    raw = _realized(market, days)
    eligible = market.loc[market.signal_eligible.eq(True), KEYS + ["trade_close", "industry", "board"]]
    del market, tape, _
    columns = KEYS + list(engine.ARMS) + fusion.SOURCES
    signals = pd.read_parquet(paths["scores"], columns=columns)
    # Equal mean across available factor scores is a diagnostic baseline only.
    signals["factors"] = signals[[k for k in fusion.SOURCES if k.startswith("f_")]].mean(axis=1)
    signals = signals[KEYS + list(engine.ARMS) + list(EXPERTS)].merge(
        eligible, how="inner", on=KEYS, validate="one_to_one"
    )
    signals = signals.sort_values(KEYS, ignore_index=True)
    if not pd.DatetimeIndex(signals.date.unique()).equals(days):
        raise ValueError("推荐结果缺少交易日。")
    rows = signals[KEYS]
    labels = rows.copy()
    i = days.get_indexer(rows.date)
    j = raw[1].columns.get_indexer(rows.stock)
    if (i < 0).any() or (j < 0).any():
        raise ValueError("个股观察窗口越界。")
    for h in HORIZONS:
        labels[str(h)] = raw[h].to_numpy()[i, j]
    del raw
    _save(dest / "realized.parquet", labels)
    returns = engine._returns(paths, days[-1])
    bench = ref.open.to_numpy(float)
    groups = []
    experts = []
    for idx, (stamp, day) in enumerate(signals.groupby("date", sort=True)):
        data = {h: labels[str(h)].to_numpy()[day.index] for h in HORIZONS}
        _one(stamp, days, idx, bench, day, data, returns, groups, experts)
    shared = ["date", "arm", "horizon", "end"]
    grouped = pd.DataFrame(
        groups, columns=shared + ["group", "total", "count", "return_pct", "win_rate", "excess"]
    )
    expert = pd.DataFrame(experts, columns=shared + ["count", "win_rate", "top20_excess", "rank_ic"])
    if (grouped.end.notna() & grouped.end.le(grouped.date)).any() or grouped["count"].gt(grouped.total).any():
        raise ValueError("验证结果中观察窗口或样本数无效。")
    if grouped.loc[grouped.end.isna(), "return_pct"].notna().any():
        raise ValueError("存在未成熟收益。")
    _write_table(dest / "groups.parquet", grouped)
    _write_table(dest / "experts.parquet", expert)
    return {
        "sessions": len(days),
        "rows": len(rows),
        "research_only": True,
        "publication_allowed": False,
        "warning_coverage": counts,
        "method": METHOD,
        "horizons": list(HORIZONS),
        "through": str(days[-1].date()),
        "files": {
            name: engine._sha(dest / name)
            for name in ("groups.parquet", "experts.parquet", "realized.parquet")
        },
    }


def _rows(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso", double_precision=12))


def read(dest: Path, arm: str, date: str) -> dict:
    """Inspect a selected historical recommendation. History ends at the selected day's close."""
    stamp = pd.Timestamp(date)
    if str(stamp.date()) != date or arm not in engine.ARMS:
        raise ValueError("推荐验证日期或策略无效。")
    rows = pd.read_parquet(dest / "groups.parquet", filters=[("arm", "=", arm), ("date", "<=", stamp)])
    selected = rows[rows.date.eq(stamp)].copy()
    if len(selected) != len(HORIZONS) * (len(BASKETS) + 2):
        raise ValueError("没有完整的分组验证数据。")
    f = [("date", "=", stamp)]
    experts = pd.read_parquet(dest / "experts.parquet", filters=f + [("arm", "in", [*EXPERTS, arm])])
    experts["expert"] = experts.arm.replace({arm: "score"})
    for frame in (selected, experts):
        frame["end"] = frame.end.dt.strftime("%Y-%m-%d")
        del frame["date"], frame["arm"]
    detail = pd.read_parquet(dest / "realized.parquet", filters=f).set_index("stock").drop(columns="date")
    earlier = rows[rows.horizon.eq(1) & rows.end.le(stamp)]
    history = earlier.pivot(index="end", columns="group", values="return_pct")
    history.index.name = "date"
    history = history.reset_index()
    history["date"] = history.date.dt.strftime("%Y-%m-%d")
    return {
        "date": date,
        "arm": arm,
        "method": METHOD,
        "horizons": list(HORIZONS),
        "groups": _rows(selected),
        "experts": _rows(experts),
        "history": _rows(history),
        "by_stock": json.loads(detail.to_json(orient="index", double_precision=12)),
    }
