"""Paired development-only trials for continuous experts, confidence and regime conditioning."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from . import expert_full_rag_round as rounds, expert_full_rag_study as study, expert_replay, latent_api
from . import trend_policy, v2_ablation as ablation
from .runner import _write_table, write_json


KEYS = ["date", "stock"]
POLICIES = {"replace_knn": "只替换 KNN · 0%", "replace_multi": "只替换多模态 · 0%",
            "continuous": "连续专家 · 关闭 RAG", "continuous_5": "连续专家 · 固定 5%",
            "confidence": "置信度融合", "with_trend": "置信度与趋势", "regime": "市场状态融合"}


def regimes(benchmark: pd.DataFrame, breadth: pd.Series) -> pd.Series:
    """Use closes available on the signal day. Volatility reference excludes today."""
    ret = benchmark.daily_return
    momentum = benchmark.close.pct_change(20, fill_method=None)
    vol = ret.rolling(20).std()
    normal = vol.shift(1).rolling(120, min_periods=40).median()
    wide = breadth.reindex(benchmark.index)
    trend = np.select([momentum.gt(.05), momentum.lt(-.05)], ["上涨", "下跌"], default="震荡")
    risk = np.select([vol > normal * 1.3, vol < normal * .7], ["高波动", "低波动"], default="常态")
    participation = np.select([wide >= .65, wide <= .35], ["普涨", "普跌"], default="分化")
    return pd.Series([f"{t}·{v}·{p}" for t, v, p in zip(trend, risk, participation, strict=True)],
                     index=benchmark.index).where(normal.notna() & wide.notna(), "样本不足")


def lagged_skill(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Estimate daily Spearman IC using same-regime observations, strictly after their labels mature."""
    dates = pd.DatetimeIndex(sorted(frame.date.unique()))
    state = frame.groupby("date").state.first().reindex(dates)
    if frame.groupby("date").state.nunique().gt(1).any():
        raise ValueError("同日市场状态冲突。")
    values = frame.loc[frame.target.notna() & frame.label_end.notna()]
    if not values.label_end.gt(values.date).all():
        raise ValueError("收益标签截止早于成交。")
    observed = values.groupby("date").label_end.max()
    result = {}
    for key in columns:
        pair = values.loc[values[key].notna(), ["date", key, "target"]]
        groups = pair.groupby("date")
        # Re-rank labels within this expert's eligible universe before computing correlation.
        ranks = groups[[key, "target"]].rank()
        centered = ranks - ranks.groupby(pair.date).transform("mean")
        xy = (centered[key] * centered.target).groupby(pair.date).sum()
        sd = centered.pow(2).groupby(pair.date).sum().prod(axis=1).pow(.5)
        ic = xy.div(sd.where(sd > 0)).where(groups.size() >= 20).dropna()
        series = []
        for day in dates:
            valid = ic.loc[observed.reindex(ic.index).lt(day)].tail(60)
            same = valid.loc[state.reindex(valid.index).eq(state.loc[day])]
            # Shrink small regime samples to the trailing pooled estimate and a neutral prior.
            pooled = valid.sum() / (len(valid) + 20)
            estimate = (same.sum() + 12 * pooled) / (len(same) + 12)
            series.append(float(np.clip(1 + 5 * estimate, .35, 1.65)))
        result[key] = series
    return pd.DataFrame(result, index=dates)


def blend(frame: pd.DataFrame) -> pd.DataFrame:
    """All weights are proportions of the actual score. Never use a future return as a feature."""
    f = frame.copy()
    ranks = ["knn_v2", "multi_v2", "rag_rank", "trend"]
    for key in ranks:
        if not f[key].dropna().between(0., 1.).all():
            raise ValueError(f"排名分数无效 {key}")
    if f[["knn_v2", "multi_v2"]].isna().any(axis=None):
        raise ValueError("连续专家缺少全池有效分数。")
    skill = lagged_skill(f, ranks)
    raw = f[ranks].fillna(0).to_numpy()
    conf = f[["knn_confidence", "multi_confidence"]].fillna(0).clip(0, 1)
    largest = [f.groupby(["date", k])[k].transform("size") / f.groupby("date")[k].transform("size")
               for k in ranks[:2]]
    reliability = np.column_stack([(.1 + .9 * conf.iloc[:, i]) * (1 - .9 * biggest)
                                   for i, biggest in enumerate(largest)])
    similarity = f.rag_mean_similarity.fillna(0).clip(0, 1)
    support = f.rag_neighbors.fillna(0).div(30).clip(0, 1)
    spread = (f.rag_q90 - f.rag_q10).clip(lower=0).fillna(1)
    certainty = (f.win_5 - .5).abs().mul(2).fillna(0)
    case_quality = (support * similarity * (.5 + .5 * certainty) / (1 + 5 * spread)).where(f.rag_rank.notna(), 0)
    f["continuous"] = .68 * f.knn_v2 + .32 * f.multi_v2
    f["continuous_5"] = (.95 * f.continuous + .05 * f.rag_rank).where(f.rag_rank.notna(), f.continuous)
    f["replace_knn"] = .68 * f.knn_v2 + .32 * f.multi_v1
    f["replace_multi"] = .68 * f.knn_v1 + .32 * f.multi_v2
    for mode in ("confidence", "with_trend", "regime"):
        weights = np.column_stack([.68 * reliability[:, 0], .32 * reliability[:, 1],
                                   .16 * case_quality, np.zeros(len(f))])
        if mode != "confidence":
            weights[:, 3] = .15 * f.trend.notna()
        if mode == "regime":
            weights *= skill.reindex(f.date).to_numpy()
        weights /= weights.sum(axis=1, keepdims=True)
        f[mode] = (raw * weights).sum(axis=1)
        for i, name in enumerate(("knn", "multi", "rag", "trend")):
            f[f"{mode}_{name}_weight"] = weights[:, i]
    f["rank"] = f.groupby("date")["regime"].rank(ascending=False, method="min")
    return f


def source_frame(replay, trend, scores: pd.DataFrame, cases: pd.DataFrame, *,
                 trend_mode: str = "guarded", selected: pd.DataFrame | None = None) -> pd.DataFrame:
    frames = []
    for period in study.DEVELOPMENT:
        tape = replay.tapes(period)
        rows = tape.scores.loc[tape.scores.knn_rank.notna(), KEYS].copy()
        if selected is None:
            other = trend.tapes(period).scores
            rows = rows.merge(other, on=KEYS, how="left", validate="one_to_one")
        frames.append(rows.assign(fold=period))
    pool = pd.concat(frames, ignore_index=True)
    if selected is None:
        selected = trend_policy.combine(pool, mode=trend_mode)
        pool = pool[KEYS + ["fold"]]
    cols = [c for c in selected if c == "trend" or c.startswith("trend_")]
    pool = pool.merge(selected[KEYS + cols], on=KEYS, how="left", validate="one_to_one")
    if "trend_mode" in pool:
        if pool.trend_mode.count() != len(selected):
            raise ValueError("趋势开发股票日超出主专家研究池。")
        missing = pool.trend_mode.isna()
        pool.loc[missing, "trend_reason"] = "excluded"
        pool.loc[missing, ["trend_knn_weight", "trend_multimodal_weight"]] = 0.
        pool["trend_mode"] = pool.trend_mode.fillna(trend_mode)
        for field in [*trend_policy.SHARES, "trend_pool_size"]:
            pool[field] = pool.groupby("date")[field].transform("max")
    if len(scores) != len(pool):
        raise ValueError("研究信号与开发池大小不符。")
    frame = pool.merge(scores, on=[*KEYS, "fold"], validate="one_to_one")
    if len(frame) != len(pool):
        raise ValueError("研究信号不覆盖全部开发股票日。")
    if cases.duplicated(KEYS).any():
        raise ValueError("案例查询键重复。")
    expected = replay.rag.loc[replay.rag.rag_q50.notna()].set_index(KEYS).rag_q50
    if len(expected) != len(cases) or not cases.rag_q50.reset_index(drop=True).equals(
            expected.reindex(pd.MultiIndex.from_frame(cases[KEYS])).reset_index(drop=True)):
        raise ValueError("近邻覆盖或分位数与冻结 RAG 不一致。")
    frame = frame.merge(cases, on=KEYS, how="left", validate="one_to_one")
    frame["rag_rank"] = frame.groupby("date").rag_q50.rank(pct=True)
    tape = pd.read_parquet(replay.files["panel.parquet"], columns=[*KEYS, "return_1d"],
                           filters=[("date", "<=", frame.date.max())])
    breadth = tape.dropna(subset=["return_1d"]).groupby("date").return_1d.agg(lambda x: x.gt(0).mean())
    frame["state"] = frame.date.map(regimes(replay.benchmark.loc[:frame.date.max()], breadth))
    return frame


def _source(run_id: str, name: str) -> tuple[Path, dict, str]:
    root = latent_api._run_folder(run_id)
    status = latent_api._read(expert_replay._file(root, "status.json"))
    report_path = expert_replay._file(root, "reports/summary.json")
    if status.get("status") != "completed" or status.get("report_sha256") != expert_replay._sha(report_path):
        raise ValueError("输入未完成或源报告摘要无效。")
    report = latent_api._read(report_path)
    path = expert_replay._file(root, f"signals/{name}.parquet")
    digest = expert_replay._sha(path)
    if digest != (report["sha256"][name] if name == "cases" else report["scores_sha256"]):
        raise ValueError("信号文件核验失败。")
    return path, report, digest


def _trend_selection(record, expert_id, case_id, decision):
    """Bind the selected series to the exact development runs before any frozen projection."""
    from . import trend_study, v2_center
    root = latent_api._run_folder(decision["run_id"])
    status = latent_api._read(expert_replay._file(root, "status.json"))
    report = latent_api._read(v2_center._verified(root, "reports/summary.json", decision["report_sha256"]))
    if ("status" in decision or status != {**decision, "status": "completed"} or report.get("development_only") is not True
            or report["round_id"] != record["run_id"] or report["expert_id"] != expert_id
            or report["case_id"] != case_id or report["trend"] != record["trend"]
            or report["code"] != trend_study.implementation()
            or any(report[k] != v for k, v in decision.items() if k != "report_sha256")
            or trend_study.select(report["experiments"])["mode"] != decision["mode"]):
        raise ValueError("趋势开发对照的轮次、输入、算法或选择证据不匹配。")
    path = v2_center._verified(root, "signals/trend.parquet", decision["signals_sha256"])
    selected = pd.read_parquet(path)
    mode = decision["mode"]
    original = v2_center._verified(root, f"signals/{mode}.parquet", report["experiments"][mode]["sha256"])
    if (not selected.equals(pd.read_parquet(original)) or not selected.trend_mode.eq(mode).all()
            or selected.date.max() > pd.Timestamp(record["development"]["windows"]["oos_2"]["end"])):
        raise ValueError("趋势入选评分与实际参赛版本或开发截止日不符。")
    return selected


def run(round_id: str, expert_id: str, case_id: str, *, decision: dict | None = None) -> str:
    from . import trend_study
    started = monotonic()
    record = rounds.load(round_id)
    exp, training, exp_sha = _source(expert_id, "scores")
    rag, cases, rag_sha = _source(case_id, "cases")
    if (training["config"]["round_id"] != round_id or cases["round_id"] != round_id or
            training["config"]["selection"] != record["selection_sha256"]):
        raise ValueError("融合输入来自不同的训练轮次。")
    if decision is None:
        decision = trend_study.development(round_id, expert_id, case_id)
    selected = _trend_selection(record, expert_id, case_id, decision)
    context = ablation.begin(record, "v2-fusion", {"expert_id": expert_id, "case_id": case_id,
        "trend_policy": decision,
        "fusion_sha256": expert_replay._sha(Path(__file__)), "experts_sha256": exp_sha, "cases_sha256": rag_sha,
        "policies": POLICIES, "params": record["selected"]["params"]})
    print(context.run_id, flush=True)
    rows = []
    try:
        replay = ablation.inputs(record, context)
        cols = [*KEYS, "target", "label_end", "fold", "knn_v2", "multi_v2", "knn_v1", "multi_v1",
                "knn_confidence", "multi_confidence", "knn_neighbors", "knn_distance"]
        frame = source_frame(replay, None, pd.read_parquet(exp, columns=cols), pd.read_parquet(rag),
                             trend_mode=decision["mode"], selected=selected)
        del selected
        frame = blend(frame)
        if not np.isfinite(frame[list(POLICIES)].to_numpy()).all():
            raise ValueError("融合信号含有无效值。")
        out = context.subdir("signals") / "fusion.parquet"
        _write_table(out, frame.drop(columns=["target", "label_end"]))
        details = {"round_id": round_id, "expert_id": expert_id, "case_id": case_id, "trend_policy": decision,
                   "fusion_sha256": expert_replay._sha(out)}
        aligned = {p: replay.tapes(p).scores[KEYS].join(frame.set_index(KEYS)[list(POLICIES)],
                   on=KEYS, validate="one_to_one") for p in study.DEVELOPMENT}
        for cost in ablation.COSTS:
            for mode, label in POLICIES.items():
                # Local Replay only. Preserve the exact execution, ledger and reconciliation code.
                replay.scores = lambda period, knn, rag, key=mode: aligned[period][key]
                pct = {"continuous": 0, "replace_knn": 0, "replace_multi": 0, "continuous_5": 5}.get(mode)
                params = record["selected"]["params"] | {"rag_weight_pct": pct}
                if pct is None:
                    params = params | {"knn_weight_pct": None, "knn_prior_pct": 68, "weight_mode": mode}
                result = ablation.evaluate(replay, context, params, mode, label, cost)
                rows.append(result)
                ablation.save(context, rows, started, len(rows) == len(POLICIES) * len(ablation.COSTS), **details)
    except Exception as exc:
        write_json(context.run_dir() / "status.json", {"status": "failed", "message": str(exc), "completed": len(rows)})
        raise
    return context.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--expert-id", required=True)
    parser.add_argument("--case-id", required=True)
    run(**vars(parser.parse_args()))
