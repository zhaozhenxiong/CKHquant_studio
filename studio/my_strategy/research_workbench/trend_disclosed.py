"""Rehearse a finished V2 development decision against an already disclosed third fold only."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from . import expert_full_rag_panel, expert_replay, latent_api, stock_score_v2, trend_policy
from . import trend_study as contest, v2_center, v2_fusion, v2_rotation_expert
from .runner import write_json


def _prior(development_id: str, data: dict, record: dict) -> tuple[dict, dict]:
    root = latent_api._run_folder(development_id)
    receipt = latent_api._read(expert_replay._file(root, "status.json"))
    if receipt.get("status") != "completed" or receipt.get("run_id") != development_id:
        raise ValueError("需要已完成的趋势开发决策。")
    decision = {k: v for k, v in receipt.items() if k != "status"}
    v2_fusion._trend_selection(record, data["sources"]["experts"], data["sources"]["cases"], decision)
    report = latent_api._read(v2_center._verified(root, "reports/summary.json", receipt["report_sha256"]))
    prior = {"frame": pd.read_parquet(v2_center._verified(root, "signals/base.parquet", report["base_sha256"]))}
    for mode in contest.MODES:
        path = v2_center._verified(root, f"signals/{mode}.parquet", report["experiments"][mode]["sha256"])
        prior[mode] = pd.read_parquet(path, columns=[*contest.KEYS, "trend", *trend_policy.SHARES])
    return decision, prior


def _queries(stocks, panel, window):
    dates = pd.DatetimeIndex(sorted(stocks.date.unique()))
    if (len(dates) != window["sessions"] or dates[0] != pd.Timestamp(window["start"])
            or dates[-1] != pd.Timestamp(window["end"]) or not stocks.fold.eq(contest.study.HOLDOUT).all()):
        raise ValueError("冻结股票日与第三折日期不符。")
    # As in stock_score_v2._project, only matured labels enter the lagged regime skill.
    # The KNN training set itself stays frozen even after new labels mature.
    queries = panel.loc[panel.date.isin(dates), [*contest.KEYS, "target", "label_end", *contest.v2_experts.LOCAL]].copy()
    queries["target"] = queries.target.where(queries.label_end.lt(dates[-1]))
    frame = stocks.merge(queries[[*contest.KEYS, "target", "label_end"]], on=contest.KEYS, validate="one_to_one")
    if not len(frame) == len(stocks) == len(queries):
        raise ValueError("冻结评分与标签股票日不一致。")
    return frame, stock_score_v2._frozen(panel, dates), queries.drop(columns=["label_end", "target"])


def run(development_id: str) -> str:
    """Keep comparison evidence separate from the accepted decision and simulated production."""
    data, _ = stock_score_v2._published()
    record = contest.rounds.load(data["round_id"])
    decision, prior = _prior(development_id, data, record)
    stocks, _, manifest = stock_score_v2.load(data)
    window, _, _, _, _ = stock_score_v2._inputs(data, record)
    config = {"round_id": data["round_id"], "decision": decision, "extension": manifest["run_id"],
              "extension_sha256": manifest["files"]["stocks.parquet"], "research_only": True,
              "disclosed_only": True, "periods": [contest.study.HOLDOUT], "window": window,
              "params": record["selected"]["params"], "costs": list(contest.ablation.COSTS),
              "code": contest.implementation() | {Path(__file__).name: expert_replay._sha(Path(__file__))}}
    ctx = create_run_context(task="trend-disclosed", as_of_date=window["end"], config=config,
                             data_version=stable_hash(config))
    print(ctx.run_id, flush=True)
    try:
        replay = contest.ablation.inputs(record, ctx)
        replay.rag, _ = expert_full_rag_panel.load(record["standard"]["rag_panel_run_id"])
        trend = contest.ablation.inputs(record, ctx, "trend")
        contest.rounds._bounds(replay.identity, trend.identity)
        raw = trend_policy.archived(trend, contest.study.HOLDOUT)
        raw = raw.loc[raw.supertrend_eligible.eq(True)].copy()
        del trend
        panel, _ = v2_rotation_expert.load_panel(record["standard"])
        cols = [c for c in contest.FEATURES if c not in ("target", "label_end")]
        if "trend_policy" not in data:
            cols.append("regime")
        frame, train, queries = _queries(pd.read_parquet(stocks, columns=cols), panel, window)
        del panel
        continuous = trend_policy.continuous_inputs(raw, train, queries, decision["device"], fit_before=window["start"])
        if continuous.max_label_end.dropna().ge(pd.Timestamp(window["start"])).any():
            raise ValueError("趋势专家使用了第三折标签训练。")
        del train, queries
        results = contest.compare(replay, ctx, record, frame, raw, continuous, prior=prior)
        report = ctx.subdir("reports") / "summary.json"
        write_json(report, {**config, "run_id": ctx.run_id, "experiments": results})
        write_json(ctx.run_dir() / "status.json", {"status": "completed", "report_sha256": expert_replay._sha(report)})
        return ctx.run_id
    except Exception as error:
        write_json(ctx.run_dir() / "status.json", {"status": "failed", "message": str(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-id", required=True)
    run(**vars(parser.parse_args()))
