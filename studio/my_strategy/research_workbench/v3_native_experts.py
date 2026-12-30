"""Native price/volume experts trained solely on completed open-to-open outcomes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors
from torch import nn

from my_strategy.validation.leakage import (
    validate_feature_columns_no_lookahead,
    validate_feature_label_timing,
)

from . import factor_library as factors
from . import v3_native_data as data
from .runner import _write_table, write_json

KEYS = data.KEYS
FACTORS = list(factors.FACTORS)
CONTEXT = [*factors.PROBABILITIES, "risk"]
CHART = [f"bar_{j}_{p}" for j in range(6) for p in data.PRICES]
FLOW = [f"flow_{i}" for i in range(6)]
TABULAR = [*FLOW, *FACTORS, *CONTEXT]
NEIGHBORS = ["f_trend", "f_reversal", "f_volume", "f_momentum", "f_defense"]
CASES = ["f_trend", "f_breakout", "f_industry", "f_liquidity", "risk", "p_up", "p_down"]
MEMORY = 24_000
K, RETRIEVED = 24, 12
CUTOFF = {"oos_1": data.DEV_START, "oos_2": data.VALID_START}
LABELS = [f"{p}{h}" for h in data.HORIZONS for p in ("y", "end")]


def features(bars, benchmark, *, live=False):
    """Trading-session aligned bars. A missing input interrupts that stock's receptive field."""
    if not validate_feature_columns_no_lookahead(CHART + TABULAR, label_columns=LABELS)["ok"]:
        raise ValueError("模型特征含未来字段。")
    if not bars.index.equals(pd.RangeIndex(len(bars))):
        raise ValueError("行情行索引未规范化。")
    factors_frame, states = factors.build(bars, benchmark)
    days = pd.DatetimeIndex(benchmark.date)
    if not days.equals(pd.DatetimeIndex(bars.date.unique())):
        raise ValueError("专家所需行情交易日不符。")
    dates = days.get_indexer(bars.date)
    stocks, symbols = pd.factorize(bars.stock)
    eligible = bars.signal_eligible & factors_frame.notna().all(axis=1)
    eligible &= bars.date.eq(days[-1]) if live else bars.date.ge(data.TRAIN_START)
    idx = np.flatnonzero(eligible)
    d, s = dates[idx], stocks[idx]
    if len(idx) == 0 or d.min() < 6:
        raise ValueError("没有预热完整的股票日。")
    fields = [*KEYS, "industry", "close", "trade_close", "amount"]
    part = bars.loc[idx, fields].join(factors_frame)
    part = part.join(states.set_index("date")[[*CONTEXT, "state", "warmup"]], on="date")
    if part.warmup.any():
        raise ValueError("市场状态仍处于预热期。")

    def matrix(name):
        wide = np.full((len(days), len(symbols)), np.nan)
        wide[dates, stocks] = bars[name].to_numpy(dtype=float)
        return wide

    close = matrix("close")
    features = {}
    for name in data.PRICES:
        price = matrix(name)
        for j in range(6):
            features[f"bar_{j}_{name}"] = ((price[d - j, s] / close[d - j - 1, s] - 1) * 10).clip(-3, 3)
    amount = matrix("amount")
    for j in range(6):
        features[f"flow_{j}"] = np.log(amount[d - j, s] / amount[d - j - 1, s]).clip(-3, 3)
    series = pd.DataFrame(features, index=idx)
    part = part.join(series)
    part = part.loc[np.isfinite(series).all(axis=1)].copy()
    part["fold"] = (
        "live"
        if live
        else np.select(
            [part.date < data.DEV_START, part.date < data.VALID_START], ["train", "oos_1"], default="oos_2"
        )
    )
    return part.reset_index(drop=True), states


def labels(panel, bars, benchmark):
    """Keep exits and entries inside each fold. Missing trades never roll to another open."""
    if not set(panel.fold) <= {"train", "oos_1", "oos_2"} or panel.date.max() > pd.Timestamp(data.DEV_END):
        raise ValueError("禁止对收盘预热或封存期创建回放标签。")
    observed = bars.loc[bars.has_trade_price & bars.adjusted_verified & bars.volume.gt(0)]
    prices = observed.set_index(KEYS).open
    bench = benchmark.set_index("date").open
    clock = panel[["date", "fold"]].drop_duplicates().set_index("date")
    if not clock.index.is_unique or not clock.index.equals(bench.loc[clock.index[0] : clock.index[-1]].index):
        raise ValueError("训练股票池缺少完整交易日。")
    lookup = clock.index.to_series().groupby(clock.fold)

    def price(day):
        return prices.reindex(pd.MultiIndex.from_arrays([day, panel.stock])).to_numpy()

    out = panel[KEYS + ["fold"]].copy()
    entry = panel.date.map(lookup.shift(-1))
    first = price(entry)
    for h in data.HORIZONS:
        exit_day = panel.date.map(lookup.shift(-1 - h))
        out[f"end{h}"] = exit_day
        y = price(exit_day) / first - exit_day.map(bench) / entry.map(bench)
        if (
            np.isinf(y).any()
            or not validate_feature_label_timing(
                out.loc[y.notna(), ["date", f"end{h}"]].drop_duplicates(), label_end_col=f"end{h}"
            )["ok"]
        ):
            raise ValueError("训练标签未通过时点检查。")
        out[f"y{h}"] = y
    return out


class Multimodal(nn.Module):
    """Independent six-candle shape and market/volume encoders with two reliability heads."""

    def __init__(self):
        super().__init__()
        self.chart = nn.Sequential(nn.Linear(len(CHART), 24), nn.GELU(), nn.Linear(24, 12), nn.Tanh())
        self.context = nn.Sequential(nn.Linear(len(TABULAR), 20), nn.GELU(), nn.Linear(20, 12), nn.Tanh())
        self.fusion = nn.Sequential(nn.Linear(24, 12), nn.GELU(), nn.Linear(12, 2), nn.Sigmoid())

    def forward(self, x):
        return self.fusion(
            torch.cat((self.chart(x[:, : len(CHART)]), self.context(x[:, len(CHART) :])), dim=1)
        )


def _tensor(rows):
    return torch.tensor(rows[[*CHART, *TABULAR]].to_numpy(dtype=np.float32))


def fit(panel, targets, fold: str, directory: Path, seed: int):
    """Store JSON parameters and a deterministic subsample of dated training cases."""
    cutoff = pd.Timestamp(CUTOFF[fold])
    if not panel[KEYS + ["fold"]].equals(targets[KEYS + ["fold"]]):
        raise ValueError("训练标签与行情未按股票日对齐。")
    allowed = ["train"] if fold == "oos_1" else ["train", "oos_1"]
    visible = targets.fold.isin(allowed) & targets.date.lt(cutoff)
    if (targets.loc[visible, "y5"].notna() & ~targets.loc[visible, "end5"].lt(cutoff)).any():
        raise ValueError("训练标签越过新预测窗口。")
    known = visible & targets.y5.notna() & targets.end5.lt(cutoff)
    times = targets.loc[known, ["date", "end5"]].drop_duplicates()
    if len(times) < 20 or not validate_feature_label_timing(times, label_end_col="end5")["ok"]:
        raise ValueError("已成熟训练历史不足。")
    valid = targets.loc[known]
    subset = valid.sample(n=min(MEMORY, len(valid)), random_state=seed).sort_index()
    train = panel.loc[subset.index]
    if not np.isfinite(train[CHART + TABULAR]).all(axis=None):
        raise ValueError("训练面板出现非有限数据。")
    memory = train[[*KEYS, "industry", *dict.fromkeys([*NEIGHBORS, *CASES])]].join(subset[["y5", "end5"]])
    rank = valid.groupby("date").y5.rank(pct=True)
    memory["target"] = rank.loc[subset.index]
    if len(memory) < K or not np.isfinite(memory.target).all():
        raise ValueError("有效的连续近邻样本不足。")
    _write_table(directory / f"{fold}_cases.parquet", memory)
    torch.manual_seed(seed)
    model = Multimodal()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    x = _tensor(train)
    y = torch.tensor(memory.target.to_numpy(dtype=np.float32))
    for _ in range(7):
        model.train()
        for idx in torch.randperm(len(x)).split(1024):
            pred = model(x[idx])
            # Independent random subsets give a same-target dispersion signal.
            mask = torch.rand_like(pred).gt(0.20)
            loss = ((pred - y[idx, None]).square() * mask).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    maximum = str(memory.end5.max().date())
    record = {
        "cutoff": str(cutoff.date()),
        "max_label_end": maximum,
        "training_rows": len(valid),
        "memory": len(memory),
        "sessions": len(times),
        "seed": seed,
        "epochs": 7,
        "k": K,
        "retrieved": RETRIEVED,
        "modalities": {"candles": CHART, "context": TABULAR},
        "knn": NEIGHBORS,
        "cases": CASES,
        "params": {key: value.tolist() for key, value in model.state_dict().items()},
    }
    write_json(directory / f"{fold}_network.json", record)
    return {k: v for k, v in record.items() if k != "params"}


def _search(memory, queries, columns, k):
    index = NearestNeighbors(n_neighbors=k, algorithm="kd_tree", leaf_size=32, n_jobs=1)
    index.fit(memory[columns].to_numpy(dtype=float))
    return index.kneighbors(queries[columns].to_numpy(dtype=float))


def infer(panel, memory, network):
    """Score one strictly later window. Retrieval stays in the query's industry."""
    if (
        panel.empty
        or memory.empty
        or not memory.end5.lt(panel.date.min()).all()
        or not memory.date.lt(memory.end5).all()
        or not np.isfinite(memory[["y5", "target"]]).all(axis=None)
        or str(memory.end5.max().date()) != network["max_label_end"]
        or not np.isfinite(panel[CHART + TABULAR]).all(axis=None)
    ):
        raise ValueError("检索记忆或推理输入的时点无效。")
    model = Multimodal()
    model.load_state_dict(
        {key: torch.tensor(value, dtype=torch.float32) for key, value in network["params"].items()}
    )
    model.eval()
    with torch.no_grad():
        prediction = torch.cat([model(x) for x in _tensor(panel).split(8192)]).numpy()
    result = panel.drop(columns=CHART + FLOW + ["warmup"]).copy()
    result["multi"] = prediction.mean(axis=1)
    result["multi_confidence"] = (1 - 5 * np.abs(prediction[:, 0] - prediction[:, 1])).clip(0, 1)
    distance, near = _search(memory, panel, NEIGHBORS, K)
    weights = 1 / (0.02 + distance)
    outcomes = memory.target.to_numpy()[near]
    result["knn"] = np.average(outcomes, axis=1, weights=weights)
    result["knn_distance"] = distance.mean(axis=1)
    result["knn_confidence"] = (1 - outcomes.std(axis=1)) / (1 + distance.mean(axis=1))
    result["knn_neighbors"] = K
    result["train_end"] = memory.end5.max()
    del near, distance, outcomes, weights
    ids = memory.date.dt.strftime("%Y%m%d") + "/" + memory.stock
    future = memory.end5.to_numpy("datetime64[ns]")
    returns = memory.y5.to_numpy()
    n = len(result)
    latest = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")
    top = np.full((n, 3), -1, dtype=int)
    detail = np.full((n, 6), np.nan)
    buckets = memory.groupby("industry", sort=False).indices
    for industry, rows in panel.groupby("industry", sort=False).indices.items():
        cases = buckets.get(industry)
        if cases is None or len(cases) < RETRIEVED or industry in ("unknown", ""):
            continue
        dist, idx = _search(memory.iloc[cases], panel.iloc[rows], CASES, RETRIEVED)
        ids_here = cases[idx]
        sim = np.exp(-dist)
        y = returns[ids_here]
        q10, q90 = np.quantile(y, [0.1, 0.9], axis=1)
        hint = np.average(np.clip(y, -0.20, 0.20), axis=1, weights=sim)
        detail[rows] = np.column_stack(
            (hint, sim.mean(axis=1), q10, q90, (y > 0).mean(axis=1), sim.mean(axis=1) / (1 + q90 - q10))
        )
        latest[rows] = future[ids_here].max(axis=1)
        top[rows] = ids_here[:, :3]
    for k, array in zip(
        ("rag", "rag_mean_similarity", "rag_q10", "rag_q90", "win_5", "rag_confidence"), detail.T, strict=True
    ):
        result[k] = array
    result["rag_latest_label_end"] = latest
    result["rag_neighbors"] = result.rag.notna().astype(int) * RETRIEVED
    result["rag_case_ids"] = pd.Series(top[:, 0], index=result.index).map(ids)
    for i in [1, 2]:
        result["rag_case_ids"] += "|" + pd.Series(top[:, i], index=result.index).map(ids)
    for field in ("knn", "multi", "rag"):
        result[field] = result.groupby("date", sort=False)[field].rank(pct=True)
    return result
