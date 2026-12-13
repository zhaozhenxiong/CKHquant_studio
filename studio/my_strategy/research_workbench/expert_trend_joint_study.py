"""Search blend and execution parameters after a matched SuperTrend research gate."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from random import Random
from statistics import median

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant import execution
from my_strategy.latent_quant.runner import _verify_ledger

from . import expert_decision_evidence, expert_personal_replay as personal, expert_replay, expert_trend_comparison as comparison, latent_api
from .expert_blend_policy import BlendPolicy
from .expert_trend_training import parameters as trend_parameters
from .runner import _write_table, write_json


TASK = "expert-trend-joint-study"
REPORT = "reports/expert_trend_joint_study.json"
DEVELOPMENT = ("oos_1", "oos_2", "oos_3")
DEFAULT_TRIALS = 24
SEARCH_SPACE = {
    "knn_weight_pct": tuple(range(101)),
    "rebalance_days": (5, 10, 15, 20),
    "top_n": (3, 5, 8, 10, 15),
    "max_weight_pct": tuple(range(8, 16)),
    "max_industry_weight_pct": tuple(range(15, 36)),
}


@dataclass(frozen=True)
class Tape:
    frame: pd.DataFrame
    market: pd.DataFrame
    benchmark: pd.Series
    windows: dict[str, pd.DatetimeIndex]


def _read_gate(run_id: str) -> tuple[dict, str]:
    if not isinstance(run_id, str) or latent_api.ID.fullmatch(run_id) is None:
        raise ValueError("联合调优需要有效的同口径对照运行编号。")
    root = latent_api._run_folder(run_id)
    status = latent_api._worker_status(run_id)
    if status.get("status") != "completed" or status.get("run_id") != run_id:
        raise ValueError("三组同口径对照尚未完成。")
    path = expert_replay._file(root, comparison.REPORT)
    digest = expert_replay._sha(path)
    report = latent_api._read(path)
    gate = report.get("research_gate") or {}
    if (report.get("run", {}).get("run_id") != run_id or report["run"].get("task") != comparison.TASK
            or report.get("cutoff_policy") != "historical_research"
            or gate.get("advance_to_joint_tuning") is not True):
        raise ValueError("三组同口径对照未通过阶段二门槛。")
    double = report["costs"]["double"]
    paired = comparison._paired(double["folds"], double["combined"])
    if paired != double["paired"] or comparison._gate(double, complete_development=True) != gate:
        raise ValueError("对照报告上的研究门槛无法从已封存指标复算。")
    if set(double["folds"]) != {*DEVELOPMENT, comparison.CONFIRMATION} or expert_replay._sha(path) != digest:
        raise ValueError("对照报告缺少三个开发折和完整的历史复核折，或在读取期间发生变化。")
    return report, digest


def _candidate_pairs(report: dict, alternates: list[tuple[str, str]]) -> list[tuple[str, str]]:
    conditioned = report["sources"]["conditioned"]
    requested = [(conditioned["source_run_id"], conditioned["model_version"]), *alternates]
    if len(set(requested)) != len(requested):
        raise ValueError("同一上行训练候选只能加入一次。")
    return requested


def _development_tapes(report: dict, pairs: list[tuple[str, str]]) -> tuple:
    request = report["development"]
    source = report["sources"]["incumbent"]
    incumbent = comparison._source(source["source_run_id"], source["model_version"], request["start"], request["end"],
                                  source["initial_cash"])
    costs = {cost: asdict(execution.scaled_study_cost(incumbent.config["cost_multipliers"][cost], incumbent.cost))
             for cost in comparison.COSTS}
    if (incumbent.signature["approval"] != "production_fallback" or incumbent.signature["datasets"] != source["datasets"]
            or asdict(incumbent.strategy) != report["strategy"] or costs != report["execution_costs"]
            or execution.execution_evidence_identity() != report["execution_evidence"]):
        raise ValueError("现行模型、价格、费用或交易限制证据与门槛对照不一致。")

    expected = report["costs"]["double"]["folds"]
    expected_conditioned = report["sources"]["conditioned"]
    tape = None
    variants, score_ranks = {}, {}
    observed_trends = set()
    for run_id, version in pairs:
        trained = comparison._source(run_id, version, request["start"], request["end"], source["initial_cash"])
        trend = trained.signature.get("trend_training")
        if (not trend or trained.signature["datasets"] != expected_conditioned["datasets"]
                or trained.signature.get("frozen_roster_window") != expected_conditioned.get("frozen_roster_window")
                or trained.strategy != incumbent.strategy or not trained.timeline
                or set(version.fold for version in trained.timeline.assignment.values()) - set(DEVELOPMENT)):
            raise ValueError(f"{run_id} 的上行训练、股票池、冻结输入或开发区间与门槛对照不一致。")
        trend_key = tuple(trend_parameters(trend).values())
        if trend_key in observed_trends:
            raise ValueError("候选列表中存在重复的 SuperTrend 参数。")
        observed_trends.add(trend_key)
        frame, market, sessions, benchmark, scores = personal._common_tape(trained)
        windows = comparison._windows(sessions, trained.timeline)
        if (tuple(windows) != DEVELOPMENT or comparison._period(sessions) != request
                or not comparison._matches_training_folds(windows, trained.timeline)
                or any(comparison._period(windows[fold]) != expected[fold]["window"] for fold in DEVELOPMENT)
                or not frame[comparison.KEYS].equals(scores[comparison.KEYS])):
            raise ValueError(f"{run_id} 未逐日对齐门槛对照的三个完整开发折。")
        if tape is None:
            tape = Tape(frame[[column for column in execution._EXECUTION_COLUMNS if column in frame]],
                        market, benchmark, windows)
        elif not tape.frame[comparison.KEYS].equals(frame[comparison.KEYS]):
            raise ValueError(f"{run_id} 的股票日顺序与共同交易行情不一致。")
        rising = frame["conditioned_st_direction"].eq(1)
        score_ranks[run_id] = scores[["knn_rank", "multimodal_rank"]].where(rising, np.nan, axis=0)
        variants[run_id] = {"model_version": version, "trend_training": trend,
                            "source_report_sha256": trained.signature["source_report_sha256"],
                            "source_files": trained.signature["source_files"], "datasets": trained.signature["datasets"]}
    return incumbent, tape, variants, score_ranks


def _base_parameters(incumbent: personal.Source, run_id: str) -> dict:
    strategy = incumbent.strategy
    return {"variant": run_id, "knn_weight_pct": incumbent.signature["blend_policy"]["knn_weight_pct"],
            "rebalance_days": strategy.rebalance_days, "top_n": strategy.top_n,
            "max_weight_pct": round(strategy.max_weight * 100),
            "max_industry_weight_pct": round(strategy.max_industry_weight * 100)}


def _proposals(variants: list[str], base: dict, trials: int, seed: int) -> list[dict]:
    if not len(variants) + 2 <= trials <= 512:
        raise ValueError(f"试验数量需在 {len(variants) + 2} 至 512 之间，以覆盖候选起始配置与两个单专家端点。")
    if any(base[name] not in values for name, values in SEARCH_SPACE.items()):
        raise ValueError("对照使用的起始参数超出了已声明的研究搜索范围。")
    sampler = Random(seed)
    result = [base, base | {"knn_weight_pct": 0}, base | {"knn_weight_pct": 100},
              *(base | {"variant": run_id} for run_id in variants[1:])]
    parameters = ("variant", *SEARCH_SPACE)
    tested = {tuple(item[name] for name in parameters) for item in result}
    while len(result) < trials:
        item = {"variant": sampler.choice(variants),
                **{name: sampler.choice(values) for name, values in SEARCH_SPACE.items()}}
        identity = tuple(item[name] for name in parameters)
        if identity not in tested:
            result.append(item)
            tested.add(identity)
    return result


def _score(ranks: pd.DataFrame, weight: int) -> pd.Series:
    if weight == 0:
        multimodal = ranks["multimodal_rank"]
        return multimodal.where(multimodal.between(0, 1, inclusive="right")).rename("score")
    return BlendPolicy(weight).score(ranks["knn_rank"], ranks["multimodal_rank"]).rename("score")


def _verify_base(summary: dict, admission: dict) -> None:
    reference = admission["costs"]["double"]["folds"]
    fields = ("total_return", "benchmark_return", "excess_return", "max_drawdown", "mean_daily_turnover", "trade_count")
    for fold in DEVELOPMENT:
        expected = reference[fold]["strategies"]["conditioned"]["metrics"]
        actual = summary["folds"][fold]["metrics"]
        if any(not np.isclose(actual[name], expected[name], rtol=0, atol=1e-12) for name in fields):
            raise ValueError(f"{fold} 的起始配置无法复现门槛对照的上行训练账本。")


def _eligible_drawdown(drawdown: float, base: float) -> bool:
    limit = base - comparison.DRAWDOWN_ALLOWANCE
    return drawdown >= limit or bool(np.isclose(drawdown, limit, rtol=0, atol=1e-12))


def _winner(trials: list[dict]) -> dict:
    return max((row for row in trials if row["drawdown_eligible"]),
               key=lambda row: (row["objective"], row["double"]["worst_max_drawdown"], -row["number"]))


def _evaluate(context, tape: Tape, incumbent: personal.Source, ranks: pd.DataFrame, params: dict, cost: str,
              tag: str, evidence: execution.MarketEvidence, *, persist_ledgers: bool = False,
              scores: pd.Series | None = None) -> dict:
    if scores is None:
        scores = _score(ranks, params["knn_weight_pct"])
    strategy = replace(incumbent.strategy, rebalance_days=params["rebalance_days"], top_n=params["top_n"],
                       max_weight=params["max_weight_pct"] / 100,
                       max_industry_weight=params["max_industry_weight_pct"] / 100)
    cash = incumbent.signature["initial_cash"]
    folds = {}
    for name, days in tape.windows.items():
        result = execution.simulate(tape.frame, scores, days, tape.benchmark,
            run_id=f"{context.run_id}-{tag}-{cost}-{name}", initial_cash=cash, strategy=strategy,
            market_status=tape.market, roster=incumbent.roster, base_cost_model=incumbent.cost,
            cost_multiplier=incumbent.config["cost_multipliers"][cost], market_evidence=evidence)
        daily = result["daily"]
        verification = _verify_ledger(result, days, initial_cash=cash)
        metrics = result["metrics"] | {"mean_cash_share": float((daily["cash"] / daily["equity"]).mean()),
                                       "mean_realized_exposure": float((daily["market_value"] / daily["equity"]).mean())}
        if metrics["excess_return"] is None:
            raise ValueError(f"{name} 的基准收益不完整。")
        folds[name] = {"metrics": metrics, "verification": verification}
        if persist_ledgers:
            folds[name]["decision_verification"] = expert_decision_evidence.reconcile(result)
            ledgers = {}
            for field in (*comparison.LEDGERS, *expert_decision_evidence.TABLES):
                path = context.subdir("backtests", tag, cost, name) / f"{field}.parquet"
                _write_table(path, result[field])
                ledgers[field] = {"file": path.relative_to(context.run_dir()).as_posix(),
                                  "sha256": expert_replay._sha(path)}
            folds[name]["ledgers"] = ledgers
    return {"folds": folds, "median_excess_return": float(median(fold["metrics"]["excess_return"] for fold in folds.values())),
            "worst_max_drawdown": min(fold["metrics"]["max_drawdown"] for fold in folds.values()),
            "mean_realized_exposure": float(np.mean([fold["metrics"]["mean_realized_exposure"] for fold in folds.values()]))}


def run(*, comparison_run: str, candidates: list[tuple[str, str]] | None = None,
        trials: int = DEFAULT_TRIALS, seed: int = 42) -> Path:
    """Tune already sealed development predictions without reading the historical reserve."""
    admission, digest = _read_gate(comparison_run)
    pairs = _candidate_pairs(admission, candidates or [])
    if not len(pairs) + 2 <= trials <= 512:
        raise ValueError(f"试验数量需在 {len(pairs) + 2} 至 512 之间。")
    incumbent, tape, variants, score_ranks = _development_tapes(admission, pairs)
    base = _base_parameters(incumbent, pairs[0][0])
    proposals = _proposals(list(variants), base, trials, seed)
    evidence = execution.load_market_evidence()
    identity = {"comparison_run": comparison_run, "comparison_sha256": digest, "research_gate": admission["research_gate"],
                "incumbent": admission["sources"]["incumbent"], "variants": variants,
                "windows": {name: comparison._period(days) for name, days in tape.windows.items()},
                "execution_costs": admission["execution_costs"], "execution_evidence": admission["execution_evidence"],
                "search_space": SEARCH_SPACE | {"variant": list(variants)}, "trials": trials, "seed": seed,
                "objective": "median_development_double_cost_excess_return",
                "worst_development_drawdown_allowance": comparison.DRAWDOWN_ALLOWANCE,
                "sampling": "seeded_random_without_replacement_with_fixed_candidate_and_expert_anchors",
                "optimizer_sha256": expert_replay._sha(Path(__file__))}
    context = create_run_context(task=TASK, as_of_date=admission["development"]["end"], config=identity,
                                 data_version=stable_hash({key: value["datasets"] for key, value in variants.items()}), seed=seed)
    write_json(context.subdir("config") / "search.json", identity)
    root = context.run_dir()
    status = root / "status.json"
    archive = context.subdir("reports") / "trials.json"
    results = []
    try:
        for number, params in enumerate(proposals, 1):
            write_json(status, {"run_id": context.run_id, "status": "running", "phase": "development",
                               "progress": {"completed": number - 1, "total": trials}})
            summary = _evaluate(context, tape, incumbent, score_ranks[params["variant"]], params, "double", f"trial-{number}", evidence)
            if number == 1:
                _verify_base(summary, admission)
            drawdown = summary["worst_max_drawdown"]
            base_drawdown = results[0]["double"]["worst_max_drawdown"] if results else drawdown
            results.append({"number": number, "params": params, "objective": summary["median_excess_return"], "double": summary,
                            "drawdown_eligible": _eligible_drawdown(drawdown, base_drawdown)})
            write_json(archive, {"results": results})
        winner = _winner(results)
        final = {}
        for label, trial in (("base", results[0]), ("selected", winner)):
            params = trial["params"]
            final[label] = {"trial": trial["number"], "params": params, "costs": {
                cost: _evaluate(context, tape, incumbent, score_ranks[params["variant"]], params,
                                cost, label, evidence, persist_ledgers=True) for cost in comparison.COSTS}}
        if execution.execution_evidence_identity() != identity["execution_evidence"]:
            raise ValueError("调优期间撮合证据发生变化。")
        path = root / REPORT
        write_json(path, {"run": context.to_dict(), "research_only": True, "identity": identity,
                          "all_trials": archive.relative_to(root).as_posix(), "all_trials_sha256": expert_replay._sha(archive),
                          "completed_trials": len(results),
                          "drawdown_eligible_trials": sum(row["drawdown_eligible"] for row in results), **final})
    except Exception as error:
        write_json(status, {"run_id": context.run_id, "status": "failed", "phase": "failed", "error": str(error)})
        raise
    write_json(status, {"run_id": context.run_id, "status": "completed", "phase": "complete", "report": REPORT})
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-run", required=True)
    parser.add_argument("--candidate", action="append", nargs=2, metavar=("SOURCE_RUN", "MODEL_VERSION"), default=[])
    parser.add_argument("--trials", default=DEFAULT_TRIALS, type=int)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    try:
        result = run(comparison_run=args.comparison_run, candidates=[tuple(row) for row in args.candidate],
                     trials=args.trials, seed=args.seed)
    except ValueError as error:
        parser.exit(2, f"{error}\n")
    print(result)


if __name__ == "__main__":
    main()
