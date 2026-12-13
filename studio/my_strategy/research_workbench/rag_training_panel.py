"""Frozen stock-day inputs for the RAG ablation study."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.paths import artifact_run_dir
from my_strategy.latent_quant.data import BASE_FEATURES as WORKBENCH_BASE_FEATURES
from my_strategy.latent_quant.domestic_runner import BASELINE_ID, FrozenInputs, _load_frozen, _sha
from . import evidence_features, evidence_store
from .expert_research import STRUCTURE_FEATURES, _structure_enrichment


REQUESTED_END = "2026-12-04"
OBSERVATION_WINDOWS = (20, 60, 120)
RETRIEVAL_WINDOW = 60
LABEL_HORIZON = 5
BASE_FEATURES = (
    *WORKBENCH_BASE_FEATURES,
    *(f"{feature}_{window}d"
      for window in OBSERVATION_WINDOWS
      for feature in ("return", "volatility", "drawdown_from_peak", "relative_volume", "csi300_excess")
      if f"{feature}_{window}d" not in WORKBENCH_BASE_FEATURES),
)
_RAG_FIELDS = ("rag_vector", "rag_tags", "rag_start", "rag_summary", "rag_case_id")


def _verify_targets(data: FrozenInputs, benchmark_open: pd.Series) -> dict:
    frame = data.frame
    if frame.duplicated(["stock", "date"]).any():
        raise ValueError("冻结面板含重复的股票和日期。")
    calendar = pd.Series(data.sessions, index=data.sessions)
    labels = frame.loc[frame["target"].notna()].copy()
    entry_days = labels["date"].map(calendar.shift(-1))
    exit_days = labels["date"].map(calendar.shift(-(LABEL_HORIZON + 1)))
    if (frame["target"].count() != len(labels) or labels.empty
            or not labels["trade_date"].eq(entry_days).all()
            or not labels["label_end"].eq(exit_days).all()):
        raise ValueError("冻结标签缺失或不符合 T+1 至 T+6 交易日。")
    eligible = labels["signal_eligible"].eq(True)
    labels, entry_days, exit_days = labels.loc[eligible], entry_days.loc[eligible], exit_days.loc[eligible]
    eligible_open = frame["trade_open"].gt(0) & frame["has_trade_price"].eq(True) & frame["volume"].gt(0)
    adjusted_open = frame.set_index(["stock", "date"])["open"].where(eligible_open.to_numpy())
    starts = pd.MultiIndex.from_arrays([labels["stock"], entry_days], names=["stock", "date"])
    ends = pd.MultiIndex.from_arrays([labels["stock"], exit_days], names=["stock", "date"])
    stock_start, stock_end = adjusted_open.reindex(starts).to_numpy(), adjusted_open.reindex(ends).to_numpy()
    index_start = entry_days.map(benchmark_open).to_numpy()
    index_end = exit_days.map(benchmark_open).to_numpy()
    return_excess = stock_end / stock_start - index_end / index_start
    if (not np.all(np.isfinite(return_excess)) or not np.allclose(labels["target"], return_excess, atol=1e-12, rtol=0)):
        raise ValueError("冻结标签与股票及沪深 300 的开盘价重新计算结果不一致。")
    return {
        "kind": "excess_return_5d_vs_csi300",
        "basis": "verified_adjusted_open_with_executable_raw_open",
        "anchor": "T_close",
        "entry": "T+1_open",
        "exit": "T+6_open",
        "benchmark": "000300.SH",
        "checked_eligible_rows": len(labels),
        "archived_ineligible_labels": int((~eligible).sum()),
        "last_signal_date": labels["date"].max().date().isoformat(),
        "last_label_end": labels["label_end"].max().date().isoformat(),
    }


def load_data(*, requested_end: str = REQUESTED_END) -> FrozenInputs:
    """Read the certified 120-stock cohort up to its verified common cutoff."""
    frozen = _load_frozen()
    cutoff = pd.Timestamp(requested_end)
    if pd.isna(cutoff) or cutoff.strftime("%Y-%m-%d") != requested_end:
        raise ValueError("请求的冻结日期应为 YYYY-MM-DD。")
    sessions = frozen.sessions[frozen.sessions <= cutoff]
    if sessions.empty:
        raise ValueError("请求日期前没有可用的冻结交易日。")
    effective = sessions[-1]
    frame = frozen.frame.loc[frozen.frame["date"].le(effective)].copy()
    frame["trade_date"] = frame["trade_date"].where(frame["trade_date"].le(effective))
    known_target = frame["label_end"].le(effective)
    frame["target"] = frame["target"].where(known_target)
    frame["label_end"] = frame["label_end"].where(known_target)
    market_status = frozen.market_status.loc[frozen.market_status["date"].le(effective)]
    if frozen.benchmark_close is None:
        raise ValueError("冻结样本缺少沪深 300 收盘价。")
    data = replace(
        frozen, frame=frame, sessions=sessions, market_status=market_status,
        benchmark_returns=frozen.benchmark_returns.reindex(sessions),
        benchmark_close=frozen.benchmark_close.reindex(sessions),
    )
    benchmark_path = artifact_run_dir(BASELINE_ID, create=False) / "data_snapshots" / "benchmark.parquet"
    benchmark_open = pd.read_parquet(benchmark_path, columns=["date", "open"]).set_index("date")["open"]
    evidence = {
        "requested_end": requested_end,
        "effective_end": effective.date().isoformat(),
        "first_session": sessions[0].date().isoformat(),
        "sessions": len(sessions),
        "stocks": int(frame["stock"].nunique()),
        "rows": len(frame),
        "source": BASELINE_ID,
        "frozen_input_sha256": frozen.coverage["frozen_input_sha256"],
        "label": _verify_targets(data, benchmark_open.reindex(sessions)),
        "scope": "archived_certified_domestic_120_stock_cohort",
    }
    return replace(data, coverage={**data.coverage, "rag_training": evidence})


def _trailing_features(frame: pd.DataFrame, benchmark_close: pd.Series) -> pd.DataFrame:
    if not frame.index.is_unique:
        raise ValueError("原始训练面板索引不唯一。")
    result = frame.copy()
    valid = result["has_trade_price"].eq(True) & result["close"].gt(0)
    seen = result.loc[valid, ["stock", "date", "close", "volume"]].sort_values(["stock", "date"]).copy()
    seen["index_close"] = seen["date"].map(benchmark_close)
    seen["volume"] = seen["volume"].where(seen["volume"].gt(0))
    g = seen.groupby("stock", sort=False)
    daily_return = seen["close"].div(g["close"].shift()).sub(1)

    for window in OBSERVATION_WINDOWS:
        previous = g["close"].shift(window)
        stock_return = seen["close"].div(previous).sub(1)
        market_return = seen["index_close"].div(g["index_close"].shift(window)).sub(1)
        close_peak = g["close"].transform(lambda values: values.rolling(window).max())
        normal_volume = g["volume"].transform(lambda values: values.shift().rolling(window).mean()).where(lambda values: values.gt(0))
        result[f"return_{window}d"] = stock_return
        volatility_column = f"volatility_{window}d"
        if volatility_column not in frame.columns:
            result[volatility_column] = daily_return.groupby(seen["stock"], sort=False).transform(
                lambda values: values.rolling(window).std(ddof=0)
            )
        result[f"drawdown_from_peak_{window}d"] = seen["close"].div(close_peak).sub(1)
        result[f"relative_volume_{window}d"] = seen["volume"].div(normal_volume)
        result[f"csi300_excess_{window}d"] = stock_return - market_return
    return result


def _attach_rag(frame: pd.DataFrame, index_path: str | Path | None) -> tuple[pd.DataFrame, dict]:
    date_start = frame["date"].min().date().isoformat()
    date_end = frame["date"].max().date().isoformat()
    symbols = sorted(frame["stock"].unique())
    records = []
    missing_symbols = []
    with evidence_store.open_index(index_path) as connection:
        manifest = evidence_store.read_manifest(connection)
        if manifest["status"] != "ready" or manifest["latest_date"] < date_end:
            raise ValueError("RAG 索引尚未覆盖训练面板的最后日期。")
        source_sha = _sha(Path(evidence_features.__file__))
        sessions = tuple(row[0] for row in connection.execute(
            "SELECT date FROM sessions WHERE date <= ? ORDER BY date", (date_end,),
        ))
        for symbol in symbols:
            source = connection.execute(
                "SELECT bars FROM symbol_inputs WHERE symbol = ?", (symbol,),
            ).fetchone()
            if source is None:
                missing_symbols.append(symbol)
                continue
            bars = evidence_store._unpack_bars(source["bars"], symbol)
            bars = bars.loc[bars["date"].le(date_end)]
            archived = {
                row["end"]: (row["start"], row["vector"], row["summary"], row["tags"])
                for row in connection.execute(
                    'SELECT "end","start",vector,summary,tags FROM cases '
                    'WHERE symbol=? AND window=? AND "end" BETWEEN ? AND ?',
                    (symbol, RETRIEVAL_WINDOW, date_start, date_end),
                )
            }
            cases = evidence_features.build_symbol_cases(
                bars, sessions, {}, start=date_start, end=date_end, stride=1,
            )
            for case in cases:
                if case["window"] != RETRIEVAL_WINDOW:
                    continue
                day = case["end"]
                reference = archived.get(day)
                if reference is not None and reference[0] != case["start"]:
                    raise ValueError(f"RAG 索引与按日窗口起点不一致：{symbol} {day}")
                if reference is not None and not np.allclose(
                    np.frombuffer(reference[1], dtype="<f4"), case["vector"], atol=1e-6, rtol=1e-5,
                ):
                    raise ValueError(f"RAG 索引与按日向量不一致：{symbol} {day}")
                if reference is not None and json.loads(reference[3]) != case["tags"]:
                    raise ValueError(f"RAG 索引与按日事件标签不一致：{symbol} {day}")
                records.append({
                    "stock": symbol, "date": pd.Timestamp(day), "rag_start": case["start"],
                    "rag_vector": case["vector"], "rag_tags": case["tags"],
                    "rag_summary": reference[2] if reference is not None else case["summary"],
                    "rag_candidate_anchor": reference is not None,
                    "rag_case_id": f"{symbol}:{RETRIEVAL_WINDOW}:{day}" if reference is not None else None,
                })
    if not records:
        raise ValueError("冻结训练面板未能连接任何精确日期的 RAG 窗口。")
    original_index = frame.index
    daily = pd.DataFrame.from_records(records)
    joined = frame.merge(daily, on=["stock", "date"], how="left", validate="one_to_one", sort=False)
    if len(joined) != len(frame):
        raise ValueError("RAG 连接改变了原面板的股票和日期数。")
    joined.index = original_index
    for column in _RAG_FIELDS:
        joined[column] = joined[column].where(joined[column].notna(), None)
    joined["rag_candidate_anchor"] = joined["rag_candidate_anchor"].eq(True)
    eligible = joined["signal_eligible"].eq(True)
    metadata = {
        "index_run_id": manifest["run_id"],
        "index_revision": manifest["revision"],
        "index_latest_date": manifest["latest_date"],
        "feature_observation_end": date_end,
        "input_reconstruction": manifest["source"]["historical_data_policy"],
        "index_feature_algorithm_sha256": manifest["compatibility"]["algorithms"].get("evidence_features.py"),
        "replayed_feature_algorithm_sha256": source_sha,
        "index_price_basis": manifest["price_basis"],
        "window": RETRIEVAL_WINDOW,
        "query_rows": int(joined["rag_vector"].notna().sum()),
        "eligible_query_rows": int((eligible & joined["rag_vector"].notna()).sum()),
        "eligible_rows": int(eligible.sum()),
        "archived_candidate_rows": int(joined["rag_candidate_anchor"].sum()),
        "archived_candidate_parity": "start, vector and tags verified for all matched published 60-bar anchors",
        "missing_symbols": missing_symbols,
        "label_source": "frozen_adjusted_open_panel_target",
        "embedding_index": evidence_store.RETRIEVAL_INDEX,
    }
    return joined, metadata


def feature_panel(data: FrozenInputs, index_path: str | Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Return a one-to-one feature view on the frozen panel and its input lineage."""
    if data.benchmark_close is None:
        raise ValueError("训练需要冻结的沪深 300 收盘价。")
    base = _trailing_features(data.frame, data.benchmark_close)
    structured, structure, _ = _structure_enrichment(base)
    joined, rag = _attach_rag(structured, index_path)
    if not joined[["stock", "date", "trade_date", "label_end", "target"]].equals(
        data.frame[["stock", "date", "trade_date", "label_end", "target"]]
    ):
        raise ValueError("特征构建改变了冻结样本或标签。")
    return joined, {
        "source": data.coverage["rag_training"], "rag": rag, "structure": structure,
        "price_features": list(BASE_FEATURES), "structure_features": list(STRUCTURE_FEATURES),
    }
