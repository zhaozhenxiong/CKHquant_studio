"""Reproduce frozen RAG neighbors and append strictly matured, executable-open case statistics."""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.validation import v2_case_time
from . import expert_full_rag_round as rounds, expert_replay, v2_ablation
from .runner import _write_table, write_json

HORIZONS = (5, 10, 20)
KEYS = ["date", "stock"]


def outcomes(frame: pd.DataFrame, benchmark: pd.DataFrame) -> pd.DataFrame:
    """Return labels keyed by archived 60-session case id, independent of each later query date."""
    days = pd.DatetimeIndex(benchmark.date)
    if days.has_duplicates or not days.is_monotonic_increasing or not benchmark.open.gt(0).all():
        raise ValueError("交易日历和基准开盘价无效。")
    quotes = frame.set_index(KEYS)
    if not quotes.index.is_unique:
        raise ValueError("案例行情股票日重复。")
    valid = quotes.has_trade_price.eq(True) & quotes.trade_open.gt(0) & quotes.volume.gt(0)
    opens = quotes.open.where(valid & quotes.open.gt(0)).unstack().reindex(days)
    lows = quotes.low.where(valid & quotes.low.gt(0)).unstack().reindex_like(opens)
    labels = quotes.loc[quotes.signal_eligible.eq(True) & np.isfinite(quotes.target), ["label_end", "target"]]
    label_days = labels.index.get_level_values("date")
    stocks = labels.index.get_level_values("stock")
    rows, cols = days.get_indexer(label_days), opens.columns.get_indexer(stocks)
    if np.any(rows < 0) or np.any(cols < 0):
        raise ValueError("案例股票日无法对齐基准。")
    ids = stocks + ":60:" + label_days.strftime("%Y-%m-%d")
    result = pd.DataFrame(index=pd.Index(ids, name="case_id"))
    entry = opens.shift(-1).to_numpy()[rows, cols]
    session = pd.Series(days)
    for h in HORIZONS:
        end = session.shift(-h - 1).to_numpy()[rows]
        exit_open = opens.shift(-h - 1).to_numpy()[rows, cols]
        raw = exit_open / entry - 1
        ref = (benchmark.open.shift(-h - 1) / benchmark.open.shift(-1) - 1).to_numpy()[rows]
        # Intraday lows of the held sessions only. No lows from the exit day.
        trough = lows.rolling(h, min_periods=h).min().shift(-h).to_numpy()[rows, cols]
        result[f"end_{h}"] = end
        result[f"ret_{h}"] = raw
        result[f"excess_{h}"] = raw - ref
        result[f"mae_{h}"] = np.minimum(trough / entry - 1, 0.)
        if h == 5:
            complete = ~np.isnat(end)
            if (not np.array_equal(end[complete], labels.label_end.to_numpy()[complete])
                    or not np.allclose((raw - ref)[complete], labels.target.to_numpy()[complete], atol=1e-12, rtol=0)):
                raise ValueError("D5 标签和冻结开盘价、基准无法对账。")
    return result


def features(queries: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Strictly replay the saved neighbor list. A missing long-horizon label does not count as a loss."""
    if not labels.index.is_unique or queries.duplicated(KEYS).any():
        raise ValueError("重复的案例或查询键。")
    if queries.loc[queries.rag_q50.notna(), "rag_neighbors"].isna().any():
        raise ValueError("可用案例缺少近邻数量。")
    out = []
    columns = {key: labels[key].to_numpy() for key in labels.columns}
    for count, group in queries.loc[queries.rag_q50.notna()].groupby("rag_neighbors"):
        n = int(count)
        if not 1 <= n <= 30 or n != count:
            raise ValueError("近邻数量超出封存范围。")
        for first in range(0, len(group), 10000):
            part = group.iloc[first:first + 10000]
            lists = [value.split("|") for value in part.rag_case_ids]
            if any(len(ids) != n or len(set(ids)) != n for ids in lists):
                raise ValueError("历史案例重复或数量不匹配。")
            pos = labels.index.get_indexer([key for ids in lists for key in ids]).reshape(-1, n)
            if (pos < 0).any():
                raise ValueError("无法复现冻结的案例编号。")
            data = part[KEYS + ["rag_neighbors", "rag_mean_similarity", "rag_q10", "rag_q50", "rag_q90"]].copy()
            dates = part.date.to_numpy()
            for h in HORIZONS:
                ends = columns[f"end_{h}"][pos]
                def mature(key: str) -> np.ndarray:
                    return v2_case_time.mature_only(columns[f"{key}_{h}"][pos], ends, dates, required=h == 5 and key != "mae")
                values, raw, adverse = mature("excess"), mature("ret"), mature("mae")
                if h == 5 and (not np.allclose(np.median(values, axis=1), part.rag_q50, atol=1e-12, rtol=0)
                               or not np.array_equal(ends.max(axis=1), part.rag_latest_label_end.to_numpy())):
                    raise ValueError("近邻中位数或标签截止时间与封存不符。")
                data[f"count_{h}"] = np.isfinite(values).sum(axis=1)
                data[f"mae_count_{h}"] = np.isfinite(adverse).sum(axis=1)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="All-NaN slice encountered|Mean of empty slice", category=RuntimeWarning)
                    data[f"win_{h}"] = np.nanmean(np.where(np.isfinite(raw), raw > 0, np.nan), axis=1)
                    data[f"median_{h}"] = np.nanmedian(raw, axis=1)
                    data[f"excess_{h}"] = np.nanmedian(values, axis=1)
                    data[f"adverse_{h}"] = np.nanmin(adverse, axis=1)
            out.append(data)
    if not out:
        raise ValueError("没有可复核的成熟案例。")
    return pd.concat(out, ignore_index=True)


def run(round_id: str) -> str:
    record = rounds.load(round_id)
    ctx = v2_ablation.begin(record, "v2-cases", {"horizons": list(HORIZONS),
        "case_code": expert_replay._sha(Path(__file__)), "time_guard": expert_replay._sha(Path(v2_case_time.__file__))})
    print(ctx.run_id, flush=True)
    try:
        replay = v2_ablation.inputs(record, ctx)
        end = replay.identity["windows"]["oos_2"]["end"]
        cols = KEYS + ["signal_eligible", "open", "trade_open", "volume", "has_trade_price", "low", "target", "label_end"]
        frame = pd.read_parquet(replay.files["panel.parquet"], columns=cols, filters=[("date", "<=", pd.Timestamp(end))])
        benchmark = pd.read_parquet(replay.files["benchmark.parquet"]).query("date <= @end").reset_index(drop=True)
        frame.loc[frame.label_end.gt(pd.Timestamp(end)), "target"] = np.nan
        labels = outcomes(frame, benchmark)
        scores = features(replay.rag, labels)
        files = {}
        for name, table in [("cases", scores), ("outcomes", labels.reset_index())]:
            path = ctx.subdir("signals") / f"{name}.parquet"
            _write_table(path, table)
            files[name] = expert_replay._sha(path)
        report = {"status": "completed", "run_id": ctx.run_id, "round_id": round_id, "end": end,
                  "sha256": files, "queries": len(replay.rag), "matched": len(scores),
                  "coverage": len(scores) / len(replay.rag), "neighbors": float(scores.rag_neighbors.mean()),
                  "win_rate": float(scores.win_5.mean()), "median_return": float(scores.median_5.median()),
                  "horizons": {str(h): {"valid": int(scores[f"count_{h}"].sum()),
                       "mae_valid": int(scores[f"mae_count_{h}"].sum()),
                       "win_rate": float(scores[f"win_{h}"].mean()),
                       "median_return": float(scores[f"median_{h}"].median()),
                       "median_worst_excursion": float(scores[f"adverse_{h}"].median())} for h in HORIZONS}}
        write_json(ctx.subdir("reports") / "summary.json", report)
        write_json(ctx.run_dir() / "status.json", {"status": "completed",
                   "report_sha256": expert_replay._sha(ctx.subdir("reports") / "summary.json")})
        print(report, flush=True)
    except Exception as exc:
        write_json(ctx.run_dir() / "status.json", {"status": "failed", "message": str(exc)})
        raise
    return ctx.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-id", required=True)
    run(**vars(parser.parse_args()))
