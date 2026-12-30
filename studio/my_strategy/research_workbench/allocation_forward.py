"""Paired shadow accounts on the first sessions strictly after a sealed allocation decision."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant import execution
from my_strategy.latent_quant.allocation_policy import Allocation
from . import allocation_evolution as ev, allocation_inputs, allocation_study as study
from . import expert_lifecycle_checks, latent_api, stock_score_v2 as frozen, stock_score_v2_tail as daily, v2_center
from .allocation_inputs import KEYS, sha
from .evidence_build import _lock
from .runner import _write_table, write_json


def _plan(row: dict):
    params = row["params"]
    return study.grid.Plan(**(params | {"policy": Allocation(**params["policy"])}))


def _panel(scores, frame, source, mode):
    """Remove the exact trend contribution before reranking or applying a retention rule."""
    paired = mode == "continuous" and "continuous_arm" in scores
    ev.check_projection(mode, source, paired=paired)
    weight = scores.regime_trend_weight
    if not weight.between(0, 1, inclusive="left").all() or scores.loc[weight.gt(0), "trend"].isna().any():
        raise ValueError("趋势贡献证据不完整。")
    panel = scores[[*KEYS, "knn_confidence", "multi_confidence", "state", "trend"]].copy()
    panel["multi"] = scores.regime
    if paired:
        if not scores.continuous_arm.between(0, 1).all():
            raise ValueError("连续趋势候选评分不完整。")
        panel["continuous"] = scores.continuous_arm
    panel["off"] = (scores.regime - weight * scores.trend.fillna(0)) / (1 - weight)
    if not np.isfinite(panel[["off", "multi"]]).all().all():
        raise ValueError("前向评分无效。")
    valid = frame.loc[frame.signal_eligible.eq(True), KEYS]
    if not valid.merge(panel[KEYS], how="outer", on=KEYS, validate="one_to_one",
                       indicator=True)._merge.eq("both").all():
        raise ValueError("前向参评股票日不完整。")
    merged = frame[KEYS].merge(allocation_inputs.derived(panel), how="left", on=KEYS, validate="one_to_one")
    # The V2 stream uses ns and the archived market uses us. Reject a lossy conversion.
    converted = merged.date.astype(frame.date.dtype)
    if not merged.date.eq(converted).all():
        raise ValueError("行情与评分交易日精度冲突。")
    merged["date"] = converted
    return study.aligned(merged, frame)


def _market(data, item, plan, stage, dates):
    """Use verified extension market rows and cumulative scores, never an alias of the current account."""
    frozen_path, _, meta = frozen.load(data, stage=stage)
    extension = daily.load(data, meta, stage=stage)
    path, _, tail = extension
    archive = daily.production_backtest._pinned(item["model_id"], None)
    if (archive.report["round_id"] != data["round_id"] or tail["end"] < dates[-1]
            or stable_hash(meta) != item["extension_sha256"]):
        raise ValueError("封存的行情或评分轮次已变化。")
    sessions = pd.DatetimeIndex(dates)
    chunks = []
    for block in tail["rag_chunks"]:
        if block["dates"][-1] >= dates[0] and block["dates"][0] <= dates[-1]:
            root, _ = daily.tape._manifest(archive, block)
            chunks.append(root / "data_snapshots")

    def read(name):
        rows = pd.concat([pd.read_parquet(root / (name + ".parquet")) for root in chunks], ignore_index=True)
        return rows.loc[rows.date.isin(sessions)].reset_index(drop=True)

    frame = read("market")
    status = read("status")
    benchmark = read("benchmark").set_index("date").daily_return
    roster = pd.read_parquet(chunks[0] / "roster.parquet").set_index("stock")
    if (not benchmark.index.equals(sessions) or not np.isfinite(benchmark).all()
            or frame.duplicated(KEYS).any() or status.duplicated(KEYS).any()
            or not roster.index.is_unique or stable_hash(sorted(roster.index)) != archive.report["roster_sha256"]
            or not frame.stock.isin(roster.index).all() or not pd.DatetimeIndex(sorted(frame.date.unique())).equals(sessions)):
        raise ValueError("前向行情日历、名录或股票日期不一致。")
    scores = pd.read_parquet(path, filters=[("date", ">=", sessions[0]), ("date", "<=", sessions[-1])])
    need_volatility = plan.policy.exit_rule == "volatility" or plan.policy.weighting in ("W4", "W5")
    if item.get("pair_sha256") or need_volatility:
        source = frozen.rounds.load(data["round_id"])["standard"]
        inputs, _ = daily.confirmation._inputs(source, dates[0], dates[-1])
        _, history, *_ = daily.confirmation._forecast(inputs, sessions)
    if item.get("pair_sha256"):
        from . import allocation_pair
        scores = allocation_pair.project(data, item, stage, frozen_path, extension, history, scores)
    panel = _panel(scores, frame, plan.source, data["trend_policy"]["mode"])
    if need_volatility:
        panel["volatility"] = frame[KEYS].join(history.set_index(KEYS).volatility_20d, on=KEYS).volatility_20d
    tape = SimpleNamespace(frame=frame, sessions=sessions, benchmark=benchmark, roster=roster, status=status)
    replay = SimpleNamespace(cash=archive.report["initial_cash"], tapes=lambda _: tape,
                             cost=execution.StudyCostModel(**archive.report["expense_model"]),
                             evidence=execution.load_market_evidence())
    return replay, panel, tail


def observation_result(item, dates, periods, summaries):
    cycles = (len(dates) - 1) // max(periods)
    done = len(dates) >= item["required_sessions"] and cycles >= item["required_cycles"]
    winner, baseline = summaries["candidate"]["double"], summaries["baseline"]["double"]
    passed = (winner["total_return"] > baseline["total_return"]
              and winner["max_drawdown"] >= baseline["max_drawdown"]
              and all(r["fills_with_unknown_market_status"] == 0 and r["stale_positions_at_end"] == 0
                      and r["fills_at_possible_risk_warning_boundary"] == 0 and r["trade_count"] > 0
                      for pair in summaries.values() for r in pair.values()))
    message = "按封存规则持续对照，未改生产账户。"
    if done:
        message = "前向对照通过，已完成组合研究验证。" if passed else "前向对照未通过收益、风险或成交检查，保留原方案。"
    return {"status": ("completed" if passed else "blocked") if done else "observing",
            "start": dates[0], "end": dates[-1], "sessions": len(dates), "cycles": cycles,
            "net_return": winner["total_return"], "baseline_return": baseline["total_return"],
            "passed": bool(done and passed), "message": message, "seal": item["seal"]}


def _paired(item, report, data, stage, dates, *, rehearsal=False, previous=None):
    if (not rehearsal and dates[0] <= item["frozen_through"]) or dates != sorted(set(dates)) or len(dates) < 2:
        raise ValueError("模拟交易日须严格晚于封存日且有序。")
    if (report["code"] != study.implementation() or item["development_id"] != data["trend_policy"]["run_id"]
            or data["model_id"] != item["model_id"]):
        raise ValueError("观察期策略版本已改变。")
    plans = {k: _plan(report[v]) for k, v in (("candidate", "selected"), ("baseline", "baseline"))}
    replay, panel, tail = _market(data, item, plans["candidate"], stage, dates)
    base = replace(study.ab.study.BASE_PORTFOLIO, **{k: report["params"][k] for k in study.ab.study.PARAMS})
    config = {"selection": item, "dates": dates, "tail": tail, "research_only": True, "rehearsal": rehearsal,
              "implementation": sha(Path(__file__)), "execution_evidence": execution.execution_evidence_identity()}
    ctx = create_run_context(task="allocation-rehearsal" if rehearsal else "allocation-forward",
                             config=config, as_of_date=dates[-1], data_version=stable_hash(config))
    print(ctx.run_id, flush=True)
    try:
        files, summaries, cache = {}, {}, {}
        for label, plan in plans.items():
            summaries[label] = {}
            for cost in study.ab.COSTS:
                result, checks, _ = study.simulate(replay, "", panel, cache, plan, 0, cost, ctx.run_id, base, events=True)
                risk = expert_lifecycle_checks.risk_constraints(
                    result, replace(base, top_n=plan.count, rebalance_days=plan.period))
                summaries[label][cost] = {**result["metrics"], "verification": checks, "risk": risk}
                for key in ("daily", "positions", "orders", "trades", "selection_daily", *study.evidence.TABLES,
                            "allocation_events"):
                    rel = f"backtests/{label}/{cost}/{key}.parquet"
                    if previous and key in ("daily", "positions", "trades", "orders"):
                        prior, hashes, end = previous
                        original = pd.read_parquet(v2_center._verified(prior, rel, hashes[rel]))
                        current = result[key].loc[result[key].date.le(end)]
                        pd.testing.assert_frame_equal(original.drop(columns="run_id"), current.drop(columns="run_id"),
                                                      check_dtype=False, check_exact=True)
                    path = ctx.run_dir() / rel
                    path.parent.mkdir(parents=True, exist_ok=True)
                    _write_table(path, result[key])
                    files[rel] = sha(path)
        result = observation_result(item, dates, [p.period for p in plans.values()], summaries)
        if rehearsal:
            result.update(status="rehearsal", passed=False, message="历史演练，不计入独立观察。")
        summary = ctx.subdir("reports") / "summary.json"
        write_json(summary, dict(config, summaries=summaries, files=files, result=result))
        receipt = {"run_id": ctx.run_id, "report_sha256": sha(summary), "status": "completed"}
        write_json(ctx.run_dir() / "status.json", receipt)
        return {**result, "run_id": ctx.run_id, "report_sha256": receipt["report_sha256"]}
    except Exception as error:
        write_json(ctx.run_dir() / "status.json", {"status": "failed", "message": str(error)})
        raise


def advance(item, target=None, *, rehearsal=False):
    """Count complete holding cycles only. Replays can never advance an observation cursor."""
    _, report = ev._entry(item)
    home = latent_api._run_folder(item["seal"])
    stage = home / "signals"
    with _lock(home / "forward.lock"):
        data, center = frozen._published(stage)
        if stable_hash(center) != item["center_sha256"]:
            raise ValueError("研究中心快照已改变。")
        meta = frozen.load(data, stage=stage)[2]
        if rehearsal:
            snapshot = daily.load(data, meta, stage=stage)
            end = min(item["frozen_through"], snapshot[2]["end"])
            return _paired(item, report, data, stage, daily.tape._sessions(meta["end"], end), rehearsal=True)
        old = ev.observation(item)
        if old["status"] in ("blocked", "completed") or target <= (old["end"] or item["frozen_through"]):
            return old
        dates = daily.tape._sessions(item["frozen_through"], target)
        if not dates or dates[-1] != target:
            raise ValueError("观察目标不在交易日历内。")
        # Never extend the evaluation interval based on an observed return.
        length = max(item["required_sessions"], item["required_cycles"] * max(
            report[k]["params"]["period"] for k in ("selected", "baseline")) + 1)
        dates = dates[:length]
        daily.extend(data, dates[-1], stage=stage)
        previous = None
        if old.get("run_id"):
            root = latent_api._run_folder(old["run_id"])
            prior = latent_api._read(v2_center._verified(root, "reports/summary.json", old["report_sha256"]))
            if (prior["rehearsal"] or prior["selection"] != item or prior["dates"] != dates[:old["sessions"]]
                    or prior["implementation"] != sha(Path(__file__))):
                raise ValueError("历史观察账本或时点已改变。")
            if old["sessions"] > 1:
                previous = root, prior["files"], old["end"]
        if len(dates) == 1:
            _, _, tail = _market(data, item, _plan(report["selected"]), stage, dates)
            params = {"selection": item, "dates": dates, "tail": tail, "rehearsal": False,
                      "research_only": True, "implementation": sha(Path(__file__))}
            ctx = create_run_context(task="allocation-forward", config=params, as_of_date=dates[0],
                                     data_version=stable_hash(params))
            first = dict(old, start=dates[0], end=dates[0], status="observing", sessions=1, seal=item["seal"],
                         message="首日收盘评分已核验，等待次日开盘模拟。")
            path = ctx.subdir("reports") / "summary.json"
            write_json(path, dict(params, result=first))
            state = dict(first, run_id=ctx.run_id, report_sha256=sha(path))
            write_json(ctx.run_dir() / "status.json", {"status": "completed", "run_id": ctx.run_id,
                                                      "report_sha256": state["report_sha256"]})
        else:
            state = _paired(item, report, data, stage, dates, previous=previous)
        write_json(home / "observation.json", state)
        return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rehearsal", action="store_true", required=True)
    parser.parse_args()
    print(advance(latent_api._read(ev.CURRENT)["active"], rehearsal=True))
