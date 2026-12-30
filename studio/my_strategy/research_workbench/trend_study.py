"""V2 trend development contest. Never select with the third fold or mutate an account."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.latent_quant import knn_backend
from . import evolution_review, expert_full_rag_round as rounds, expert_full_rag_study as study
from . import expert_promotion_policy as promotion, expert_replay, v2_ablation as ablation, v2_experts, v2_fusion
from .runner import _write_table, write_json

KEYS = v2_experts.KEYS
DEV = study.DEVELOPMENT
MODES = ("legacy", "multi", "guarded", "continuous", "off")
PARAMS = {"k": 24, "weighting": "distance", "window": 250}
MIN_COVERAGE, MAX_TIE = .90, .10
FEATURES = [*KEYS, "fold", "knn_v1", "multi_v1", "knn_v2", "multi_v2", "knn_confidence",
            "multi_confidence", "state", "rag_rank", "rag_mean_similarity", "rag_neighbors", "rag_q10",
            "rag_q90", "win_5", "target", "label_end"]


def quality(frame: pd.DataFrame, sessions: pd.DatetimeIndex) -> dict:
    """Count only directly evidenced neighbors. Ties cannot identify the prediction method."""
    checked = promotion.quality(frame, sessions)
    counts = frame.groupby(["date", "knn_rank"]).size().groupby(level=0)
    share = counts.max() / counts.sum()
    known = "knn_method" in frame and len(frame) and frame.knn_method.notna().all()
    return {"quality": checked, "median_tie": float(share.median()) if len(share) else None,
            "real_neighbors": float(frame.knn_method.eq("neighbor").mean()) if known else None,
            "methods": frame.knn_method.value_counts().to_dict() if known else {}}


def select(rows: dict) -> dict:
    """Only rank eligible alternatives on the two development windows at double costs."""
    if (set(rows) != set(MODES) or any(tuple(row["folds"]) != DEV for row in rows.values())
            or len({(r["fused"]["ic_days"], r["fused"]["label_count"]) for r in rows.values()}) != 1):
        raise ValueError("趋势开发复验需要同一对开发折、五种方案和相同可评估样本。")
    candidates = []
    blocked = {"legacy": "仅作对照"}
    for mode in ("off", "multi", "guarded", "continuous"):
        row = rows[mode]
        if mode != "off" and not row["quality"]["multimodal_rank"]["passed"]:
            blocked[mode] = "趋势多模态未通过质量检查"
        elif mode in ("guarded", "continuous") and (
                not row["quality"]["knn_rank"]["passed"] or not row["real_neighbors"]):
            blocked[mode] = "趋势 KNN 未通过质量检查"
        elif mode == "continuous":
            controls = [rows[x]["fused"]["rank_ic"] for x in ("multi", "off")]
            ic = row["fused"]["rank_ic"]
            if ((row["real_neighbors"] or 0) < MIN_COVERAGE or row["median_tie"] is None
                    or row["median_tie"] > MAX_TIE):
                blocked[mode] = "连续 KNN 可核验近邻不足或并列过多"
            elif ic is None or None in controls or ic <= max(controls):
                blocked[mode] = "综合分开发 Rank IC 未同时超过纯多模态趋势和无趋势对照"
        if mode not in blocked:
            candidates.append(dict(row["double"]["metrics"], mode=mode, name=mode, params={},
                                   entrypoint="trend"))
    evolution_review._scores(candidates, candidates.copy())
    candidates.sort(key=lambda x: (-x["score"], -x["net_return"], -x["drawdown"], x["turnover"]))
    return {"mode": candidates[0]["mode"], "ranking": candidates, "blocked": blocked}


def _ledger(replay, context, scores, params, folds, mode, cost):
    """Use the same next-open BrokerSimulator, ledger and decision reconciliation for every arm."""
    aligned = {p: replay.tapes(p).scores[KEYS].join(scores, on=KEYS, validate="one_to_one").regime for p in folds}
    if sum(int(s.notna().sum()) for s in aligned.values()) != len(scores):
        raise ValueError("趋势复验评分未覆盖交易面板对应的全部股票日。")
    original = replay.scores
    try:
        replay.scores = lambda period, knn, rag: aligned[period]
        report = replay.summary(folds, params, cost, archive=(context.run_dir(), mode))
    finally:
        replay.scores = original
    frames = []
    for fold in folds:
        daily = pd.read_parquet(context.run_dir() / "backtests" / fold / mode / cost / "daily.parquet")
        daily["baseline"] = daily.benchmark.pct_change(fill_method=None).fillna(0)
        daily["regime"] = np.sign(daily.benchmark.pct_change(20, fill_method=None).shift())
        frames.append(daily)
    days = pd.concat(frames, ignore_index=True)
    stats = ablation.curve_stats(days)
    if abs(stats["net_return"] - study._objective(report)) > 1e-9:
        raise ValueError("趋势回测逐日账本与汇总不一致。")
    metrics = evolution_review._metrics({"entrypoint": "trend", "params": params, "mode": mode}, days, [])
    # One setting per mode. Count winning folds, not fictitious parameter neighbors.
    metrics["stability"] = float(np.mean([r["total_return"] > r["benchmark_return"]
                                         for r in report["folds"].values()]))
    return {"metrics": metrics, "fees": stats["fees"], "trades": stats["trades"], "report": report}


def compare(replay, ctx, record, frame, raw, continuous, *, prior=None):
    """Run all five arms. Disclosed replay carries only pre-existing development observations."""
    from . import trend_policy

    folds = DEV if prior is None else (study.HOLDOUT,)
    dates = pd.DatetimeIndex(sorted(frame.date.unique()))
    params = record["selected"]["params"] | {"knn_weight_pct": None, "rag_weight_pct": None}
    result = {}
    for mode in MODES:
        print("trend", folds, mode, flush=True)
        rows = continuous if mode == "continuous" else raw
        history = None if prior is None else prior[mode]
        parts = trend_policy.combine(rows, mode=mode, history=history)
        f = frame[FEATURES].merge(parts[KEYS + ["trend"]], on=KEYS, how="left", validate="one_to_one")
        if int(f.trend.count()) != int(parts.trend.count()):
            raise ValueError("趋势评分超出 V2 股票池。")
        if history is not None:
            old = prior["frame"].merge(history[KEYS + ["trend"]], on=KEYS, how="left", validate="one_to_one")
            if old.date.max() >= f.date.min():
                raise ValueError("趋势复验开发日期与冻结窗口重叠。")
            f = pd.concat([old, f], ignore_index=True)
        out = v2_fusion.blend(f).iloc[-len(frame):]
        if not out.regime.between(0, 1).all():
            raise ValueError("趋势复验综合分超出范围。")
        if mode == "legacy" and "regime" in frame and not np.allclose(out.regime, frame.regime, atol=1e-11, rtol=0):
            raise ValueError("无法复现原冻结分数。")
        path = ctx.subdir("signals") / f"{mode}.parquet"
        _write_table(path, parts)
        item = {"folds": list(folds), "sha256": expert_replay._sha(path),
                "fused": v2_experts.health(out, "regime"), **quality(rows, dates)}
        if mode != "off":
            item["trend"] = v2_experts.health(out, "trend")
        if mode in ("legacy", "continuous"):
            check = rows.merge(out[[*KEYS, "knn_v2", "target"]], on=KEYS, validate="one_to_one")
            item["knn"] = v2_experts.health(check, "knn_rank", "knn_v2")
        scores = out.set_index(KEYS)["regime"]
        for cost in ablation.COSTS:
            item[cost] = _ledger(replay, ctx, scores, params, folds, mode, cost)
        result[mode] = item
        write_json(ctx.run_dir() / "status.json", {"status": "running", "completed": list(result)})
    return result


def implementation() -> dict:
    from . import trend_continuous, trend_policy

    modules = (trend_policy, trend_continuous, trend_continuous.checks, v2_fusion, v2_experts,
               promotion, evolution_review, study, study.execution, knn_backend)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules)]
    return {f"{p.parent.name}/{p.name}": expert_replay._sha(p) for p in paths}


def development(round_id: str, expert_id: str, case_id: str, *, device: str = "auto") -> dict:
    """Write a standalone development-only receipt and return the selected eligible trend rows' identity."""
    from . import trend_policy

    record = rounds.load(round_id)
    exp, training, exp_sha = v2_fusion._source(expert_id, "scores")
    rag, cases, rag_sha = v2_fusion._source(case_id, "cases")
    if (training["config"]["round_id"] != round_id or cases["round_id"] != round_id
            or training["config"]["selection"] != record["selection_sha256"]):
        raise ValueError("趋势复验的专家或案例来源与轮次不一致。")
    device = knn_backend.KNNBackend(device).device
    config = {"round_id": round_id, "expert_id": expert_id, "case_id": case_id, "device": device,
              "modes": list(MODES), "params": record["selected"]["params"], "continuous": PARAMS,
              "min_coverage": MIN_COVERAGE, "max_tie": MAX_TIE, "weights": promotion.WEIGHTS,
              "stability": "fraction_of_folds_beating_benchmark", "code": implementation(),
              "trend": record["trend"], "experts_sha256": exp_sha, "cases_sha256": rag_sha}
    ctx = ablation.begin(record, "trend-development", config)
    print(ctx.run_id, flush=True)
    try:
        replay = ablation.inputs(record, ctx)
        trend = ablation.inputs(record, ctx, "trend")
        rounds._bounds(replay.identity, trend.identity)
        raw = pd.concat([trend_policy.archived(trend, p) for p in DEV], ignore_index=True)
        raw = raw.loc[raw.supertrend_eligible.eq(True)].copy()
        trend.tapes.cache_clear()
        del trend
        cols = [name for name in FEATURES if name not in (
            "state", "rag_rank", "rag_mean_similarity", "rag_neighbors", "rag_q10", "rag_q90", "win_5")]
        legacy = trend_policy.combine(raw, mode="legacy")
        source = v2_fusion.source_frame(replay, None, pd.read_parquet(exp, columns=cols),
                                        pd.read_parquet(rag), selected=legacy)
        frame = source[FEATURES].copy()
        del legacy, source
        if frame.loc[frame.target.notna(), "label_end"].max() > frame.date.max():
            raise ValueError("开发窗口不允许读取其后的收益标签。")
        base = ctx.subdir("signals") / "base.parquet"
        _write_table(base, frame)
        panel, _, _, _ = v2_experts._inputs(record)
        queries = panel.loc[panel.date.isin(frame.date), [*KEYS, *v2_experts.LOCAL]]
        continuous = trend_policy.continuous_inputs(raw, panel, queries, device)
        del panel, queries
        rows = compare(replay, ctx, record, frame, raw, continuous)
        selection = select(rows)
        mode = selection["mode"]
        path = ctx.subdir("signals") / "trend.parquet"
        _write_table(path, pd.read_parquet(path.with_name(mode + ".parquet")))
        output = {"run_id": ctx.run_id, "mode": mode, "device": device, "signals_sha256": expert_replay._sha(path)}
        report = ctx.subdir("reports") / "summary.json"
        write_json(report, {**config, **selection, **output, "experiments": rows, "development_only": True,
                            "base_sha256": expert_replay._sha(base)})
        output["report_sha256"] = expert_replay._sha(report)
        write_json(ctx.run_dir() / "status.json", {**output, "status": "completed"})
        return output
    except Exception as error:
        write_json(ctx.run_dir() / "status.json", {"status": "failed", "message": str(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--expert-id", required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--device", default="auto")
    print(development(**vars(parser.parse_args())))
