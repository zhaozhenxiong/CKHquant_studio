"""Development-only single-parameter trend KNN diagnostics, with no model selection."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant.knn_backend import KNNBackend
from my_strategy.validation import trend_continuous as checks
from . import expert_full_rag_round as rounds, expert_replay, trend_continuous as trend, v2_experts, v2_fusion
from .runner import _write_table, write_json

BASE = {"window": 250, "k": 24, "weighting": "distance"}
VARIANTS = {"reference": BASE, "short": BASE | {"window": 120}, "expanding": BASE | {"window": None},
            "k12": BASE | {"k": 12}, "k48": BASE | {"k": 48}, "uniform": BASE | {"weighting": "uniform"}}
DEV = ("oos_1", "oos_2")


def _check_scope(frame, windows):
    if (set(frame.fold) != set(DEV) or set(windows) != set(DEV) or frame.duplicated(trend.KEYS).any()
            or windows[DEV[0]]["end"] >= windows[DEV[1]]["start"]):
        raise ValueError("敏感性复验只接受两个分离的开发折及唯一股票日。")
    for fold in DEV:
        period = windows[fold]
        part = frame.loc[frame.fold.eq(fold)]
        if (part.date.nunique() != period["sessions"] or not part.date.between(period["start"], period["end"]).all()
                or not part.loc[part.target.notna(), "label_end"].le(period["end"]).all()):
            raise ValueError("开发信号日期或标签越过开发折。")


def _metrics(frame: pd.DataFrame) -> dict:
    """Top and group statistics use D5 excess returns, never portfolio profits."""
    data = v2_experts.health(frame, "knn_rank", "knn_v2")
    day, score = frame.date, frame.knn_rank
    ties = frame.groupby(["date", "knn_rank"]).size().groupby(level=0)
    maxima = ties.max() / ties.sum()
    position = score.groupby(day).rank(ascending=False, method="min")
    # Keep all stocks tied at the cutoff. Do not reselect after removing missing labels.
    top = frame.target.where(position.le(10)).groupby(day).mean()
    spread = top - frame.target.groupby(day).mean()
    return {key: data[key] for key in ("rank_ic", "icir", "ic_days", "label_count", "coverage", "quintiles",
                                       "rank_corr", "tie_rate")} | {
        "rows": len(frame), "sessions": day.nunique(), "neighbor_rate": float(frame.knn_method.eq("neighbor").mean()),
        "median_tie": v2_experts._number(maxima.median()), "max_tie": v2_experts._number(maxima.max()),
        "top10": v2_experts._number(top.mean()), "top10_minus_pool": v2_experts._number(spread.mean()),
        "top10_missing": int((position.le(10) & frame.target.isna()).sum())}


def run(round_id: str, expert_id: str, *, device: str = "cpu") -> dict:
    """Run all six predeclared variants on the same two development folds and archive the scores."""
    started = monotonic()
    record = rounds.load(round_id)
    exp, training, exp_sha = v2_fusion._source(expert_id, "scores")
    source = training["config"]
    windows = record["development"]["windows"]
    if (source["round_id"] != round_id or source["selection"] != record["selection_sha256"]
            or source.get("development_only") is not True or source["windows"] != windows
            or source["source"] != record["standard"]
            or record["trend"]["market_sources"] != record["standard"]["market_sources"]):
        raise ValueError("敏感性研究输入和冻结开发轮次不一致。")
    scores = pd.read_parquet(exp, columns=[*trend.KEYS, "fold", "knn_v2", "target", "label_end"])
    _check_scope(scores, windows)
    panel, baseline, _, _ = v2_experts._inputs(record)
    if not scores.set_index(trend.KEYS).fold.sort_index().equals(baseline.set_index(trend.KEYS).fold.sort_index()):
        raise ValueError("参照专家与训练面板的开发股票日不一致。")
    pool = panel.loc[panel.st_direction.eq(1) & panel.date.isin(scores.date), [*trend.KEYS, *v2_experts.LOCAL]]
    data = pool.merge(scores, on=trend.KEYS, how="inner", validate="one_to_one")
    if len(pool) != len(data) or not data.knn_v2.between(0, 1).all():
        raise ValueError("参考排名未覆盖默认 SuperTrend 上行池。")
    _check_scope(data, windows)
    backend = KNNBackend(device)
    config = {"round_id": round_id, "expert_id": expert_id, "frozen_selection": record["selection_sha256"],
              "source": source["source"], "experts_sha256": exp_sha, "trend_version": trend.VERSION,
              "development_only": True, "selection": False, "windows": windows, "variants": VARIANTS,
              "gate": "st_direction == 1 (SMA 14, multiplier 3)", "device": backend.device,
              "torch": backend.evidence["torch_version"], "numpy": np.__version__, "pandas": pd.__version__,
              "code": {name: expert_replay._sha(Path(path)) for name, path in
                       {"analysis": __file__, "predict": trend.__file__, "validation": checks.__file__,
                        "v2_experts": v2_experts.__file__}.items()}}
    ctx = create_run_context(task="trend-sensitivity", as_of_date=windows[DEV[-1]]["end"], config=config,
                             data_version=stable_hash([source["source"], exp_sha]))
    print(ctx.run_id, flush=True)
    root, results = ctx.run_dir(), {}
    status = root / "status.json"
    try:
        write_json(root / "config/sensitivity.json", config)
        for name, params in VARIANTS.items():
            write_json(status, {"status": "running", "variant": name, "completed": list(results)})
            predicted = trend.predict(panel, pool, **params, device=backend.device)
            frame = data.merge(predicted, on=trend.KEYS, how="inner", validate="one_to_one")
            used = frame.knn_rank.notna()
            if len(frame) != len(data) or not frame.loc[used, "max_label_end"].lt(frame.loc[used, "date"]).all():
                raise ValueError("连续趋势评分的覆盖或标签时点错误。")
            path = root / "signals" / f"{name}.parquet"
            _write_table(path, predicted)
            results[name] = {"params": params, "sha256": expert_replay._sha(path), "combined": _metrics(frame),
                             "folds": {fold: _metrics(frame.loc[frame.fold.eq(fold)]) for fold in DEV}}
            print(name, results[name]["combined"]["rank_ic"], round(monotonic() - started, 2), flush=True)
        summary = {"run": ctx.to_dict(), "config": config, "variants": results,
                   "target": "T+1 to T+6 open return minus CSI 300. No transaction costs. Not portfolio returns.",
                   "rank_corr": "Median daily Spearman correlation with ordinary KNN in the same up-state pool.",
                   "seconds": round(monotonic() - started, 2)}
        report = root / "reports/summary.json"
        write_json(report, summary)
        write_json(status, {"status": "completed", "report_sha256": expert_replay._sha(report)})
        return summary
    except Exception as exc:
        write_json(status, {"status": "failed", "message": str(exc)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--expert-id", required=True)
    parser.add_argument("--device", default="cpu")
    run(**vars(parser.parse_args()))
