"""Isolated point-in-time RAG input coverage study. Never scores or trades a candidate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd

from my_strategy.core.paths import ARTIFACT_RUNS_ROOT, DATA_ROOT
from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.model_registry.registry import read_only_registry

from . import evidence_store, expert_replay, production_backtest_visuals, score_evidence
from .runner import _write_table, write_json


def _bars(connection, symbols: set[str], day: str) -> pd.DataFrame:
    recent = []
    for stock, payload in connection.execute("SELECT symbol,bars FROM symbol_inputs"):
        if stock in symbols:
            rows = [row for row in json.loads(zlib.decompress(payload)) if row[0] <= day and row[6]]
            recent.extend((stock, *row[:5]) for row in rows[-120:])
    bars = pd.DataFrame(recent, columns=["stock", "date", "open", "high", "low", "close"])
    bars["date"] = pd.to_datetime(bars.date)
    return bars


def _factors(source: dict, day: str) -> pd.DataFrame:
    path = Path(source["path"]).resolve(strict=True)
    if (not any(path.is_relative_to(root.resolve()) for root in (DATA_ROOT, ARTIFACT_RUNS_ROOT))
            or expert_replay._sha(path) != source["sha256"]):
        raise ValueError("研究复权输入不在已核验目录内或摘要发生变化。")
    return score_evidence._factor_rows(path, day)


def _compare(bars: pd.DataFrame, factors: pd.DataFrame, rag: pd.DataFrame, day: str, top_k: int) -> pd.DataFrame:
    bars = bars.loc[bars.date.le(day)].sort_values(["stock", "date"])
    factors = factors.loc[factors.date.le(day)]
    if factors.factor_effective_date.gt(factors.date).any() or top_k <= 0:
        raise ValueError("因子生效时间或检索参数无效。")
    panel = bars.merge(factors, on=["stock", "date"], how="left", validate="one_to_one")
    adjusted = panel[["open", "high", "low", "close"]].mul(panel.hfq_factor, axis=0)
    valid = np.isfinite(adjusted).all(axis=1) & adjusted.gt(0).all(axis=1) & panel.factor_effective_date.notna()
    valid &= adjusted.low.le(adjusted.min(axis=1)) & adjusted.high.ge(adjusted.max(axis=1))
    prior = panel.groupby("stock").hfq_factor.shift()
    split = prior.notna() & ~np.isclose(prior, panel.hfq_factor, rtol=1e-8, atol=0)
    panel["valid"] = valid
    panel["chain"] = (split | ~valid).groupby(panel.stock).cumsum()
    panel["segment"] = valid.groupby([panel.stock, panel.chain]).cumsum()
    panel["pit_60"] = valid.groupby(panel.stock).rolling(60).sum().droplevel(0).eq(60)
    result = rag[["stock", "rag_neighbors"]].assign(published=rag.rag_q50.notna()).merge(
        panel.loc[panel.date.eq(day), ["stock", "segment", "pit_60"]], on="stock", how="left",
        validate="one_to_one")
    result["segment"] = result.segment.fillna(0).astype(int)
    result["pit_60"] = result.pit_60.eq(True)
    result["raw_60"] = result.segment.ge(60)
    result["multi_window"] = np.select(
        [result.segment.ge(n) for n in (120, 60, 20)], [120, 60, 20], default=0)
    # Cap by observed support. A newly eligible window with no retrieved
    # neighbors cannot be promoted to a scored observation by this study.
    result["dynamic_scale"] = result.rag_neighbors.div(top_k).clip(0., 1.).fillna(0.).where(
        result.raw_60 & result.published, 0.)
    return result.sort_values("stock").reset_index(drop=True)


def run(ledger: str, day: str) -> Path:
    """Persist coverage and per-stock diagnostics only for a matching sealed ledger and index."""
    day = expert_replay._day(day)
    with read_only_registry():
        source = production_backtest_visuals.open_run(ledger)
    pinned = score_evidence._pinned(source, day)
    if not pinned:
        raise ValueError("指定账本未封存该日的 RAG 续接输入。")
    path, info = pinned
    proof = info["sources"]["rag"]
    rag = pd.read_parquet(path)
    rag = rag.loc[pd.to_datetime(rag.date).eq(day)].copy()
    if (not len(rag) or rag.stock.duplicated().any()
            or not pd.to_datetime(rag.loc[rag.rag_q50.notna(), "rag_latest_label_end"]).lt(day).all()):
        raise ValueError("RAG 股票日或标签成熟时间不可核验。")
    with evidence_store.open_index() as db:
        meta = evidence_store.read_manifest(db)
        if (meta["revision"], meta["run_id"]) != (proof["index_revision"], proof["index_run_id"]):
            raise ValueError("研究要求原评分日的证据索引版本。")
        bars = _bars(db, set(rag.stock), day)
    original = meta["source"]["files"]["corporate_actions_path"]
    supplement = info["sources"]["input_revision"]["hfq"]
    base, extra = _factors(original, day), _factors(supplement, day)
    combined = pd.concat([base, extra.loc[extra.date.gt(base.date.max())]], ignore_index=True)
    result = _compare(bars, combined, rag, day, proof["top_k"])
    config = dict(date=day, ledger_run_id=ledger, model=source.model_id, index_run_id=meta["run_id"],
                  index_revision=meta["revision"], tail_run_id=info["run_id"], rag_sha256=info["files"]["rag"],
                  base_sha256=original["sha256"], tail_sha256=supplement["sha256"],
                  windows=[20, 60, 120], top_k=proof["top_k"], code_sha256=expert_replay._sha(Path(__file__)))
    context = create_run_context(task="rag-window-study", as_of_date=day, config=config,
                                 data_version=stable_hash(config))
    detail = context.subdir("validation") / "window_coverage.parquet"
    _write_table(detail, result)
    report = context.subdir("reports") / "window_coverage.json"
    summary = dict(stocks=len(result), published=int(result.published.sum()),
                   raw_60=int(result.raw_60.sum()), pit_60=int(result.pit_60.sum()),
                   multi_window=int(result.multi_window.gt(0).sum()),
                   dynamic_supported=int(result.dynamic_scale.gt(0).sum()),
                   published_without_verified_window=int((result.published & ~result.raw_60).sum()),
                   segments={str(n): int(result.multi_window.eq(n).sum()) for n in (120, 60, 20, 0)})
    write_json(report, dict(run=context.to_dict(), inputs=config, coverage=summary,
                            detail_sha256=expert_replay._sha(detail), purpose="research_input_coverage_only",
                            limitations="仅衡量查询输入覆盖。未构建替代检索库，未验证相似案例、预测能力、成本或收益。"))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--day", required=True)
    args = parser.parse_args()
    print(run(args.ledger, args.day))
