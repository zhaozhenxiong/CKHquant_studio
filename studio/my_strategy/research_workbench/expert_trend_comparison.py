"""Compare an incumbent with and without the same conditioned SuperTrend pool."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant import execution
from my_strategy.latent_quant.runner import _verify_ledger

from . import expert_api, expert_personal_replay as personal, expert_replay, expert_replay_coverage
from .expert_blend_policy import BlendPolicy
from .runner import _write_table, write_json


TASK = "expert-trend-comparison"
REPORT = "reports/expert_trend_comparison.json"
KEYS = ["date", "stock"]
ARMS = ("incumbent", "same_pool", "conditioned")
COSTS = ("normal", "double")
LEDGERS = ("daily", "orders", "trades", "positions", "selection_candidates")
CONFIRMATION = "historical_replay"
MIN_DEVELOPMENT_FOLDS = 3
DRAWDOWN_ALLOWANCE = 0.02


def _source(run_id: str, model_version: str, start: str, end: str, initial_cash: float) -> personal.Source:
    spec = expert_api._current_replay_spec({"source_run_id": run_id, "model_version": model_version,
        "start": start, "end": end, "symbols": [], "sector_provider": "capco", "initial_cash": initial_cash},
        single=False)
    coverage = expert_replay_coverage.describe(spec)
    if coverage["status"] != "ready":
        raise ValueError(f"{run_id}：{coverage['message']}")
    return personal._sources(spec)


def _matched_tapes(incumbent: personal.Source, conditioned: personal.Source) -> tuple:
    """Verify the shared execution tape and align the independently archived scores."""
    frame, market, _, benchmark, scores = personal._common_tape(incumbent)
    trained_frame, trained_market, trained_sessions, trained_benchmark, trained_scores = personal._common_tape(conditioned)
    requested = incumbent.timeline.requested
    if not requested.equals(conditioned.timeline.requested) or not requested.equals(trained_sessions):
        raise ValueError("三组对照必须覆盖同一请求交易日，且完整覆盖两个模型的有效区间。")
    use = frame["date"].isin(requested)
    frame = frame.loc[use].reset_index(drop=True)
    scores = scores.loc[use].reset_index(drop=True)
    market = market.loc[market["date"].isin(requested)].copy()
    benchmark = benchmark.loc[requested]
    keys = pd.MultiIndex.from_frame(frame[KEYS])
    columns = [column for column in execution._EXECUTION_COLUMNS if column not in KEYS]
    try:
        pd.testing.assert_frame_equal(frame.set_index(KEYS).reindex(columns=columns).sort_index(),
                                      trained_frame.set_index(KEYS).reindex(columns=columns).sort_index(), check_dtype=False,
                                      rtol=0, atol=1e-12)
        pd.testing.assert_frame_equal(market.set_index(KEYS).sort_index(), trained_market.set_index(KEYS).sort_index(),
                                      check_dtype=False)
        pd.testing.assert_series_equal(benchmark, trained_benchmark, check_dtype=False, rtol=0, atol=1e-12)
        stocks = keys.get_level_values("stock").unique().sort_values()
        pd.testing.assert_series_equal(incumbent.roster.loc[stocks, "delist_date"],
                                       conditioned.roster.loc[stocks, "delist_date"], check_dtype=False)
    except (AssertionError, KeyError) as error:
        raise ValueError("两份评分工件的共同价格、交易状态、退市名录或基准不一致。") from error
    if not keys.is_unique or not frame[KEYS].equals(scores[KEYS]):
        raise ValueError("生产评分和共同股票日对齐失败。")
    active = trained_frame.set_index(KEYS)["conditioned_st_direction"].reindex(keys).eq(1)
    trained = trained_scores.set_index(KEYS)["score"].reindex(keys).set_axis(frame.index)
    eligible = active.set_axis(frame.index)
    if trained.loc[~eligible].notna().any():
        raise ValueError("上行样本模型给上行候选池之外的股票日生成了有效分数。")
    return frame, market, requested, benchmark, scores, trained, eligible


def _rerank(scores: pd.DataFrame, eligible: pd.Series, weight: int) -> pd.Series:
    if not scores.index.equals(eligible.index):
        raise ValueError("SuperTrend 上行池无法对齐原专家评分。")
    ranks = []
    for prefix in ("knn", "multimodal"):
        values = scores[f"{prefix}_q50"]
        valid = scores[f"{prefix}_rank"].between(0, 1, inclusive="right") & np.isfinite(values)
        ranks.append(values.where(eligible & valid).groupby(scores["date"]).rank(method="average", pct=True))
    return BlendPolicy(weight).score(*ranks).rename("score")


def _windows(sessions: pd.DatetimeIndex, timeline: expert_replay.Timeline) -> dict[str, pd.DatetimeIndex]:
    groups: dict[str, list] = {}
    for day in sessions:
        groups.setdefault(timeline.assignment[day].fold, []).append(day)
    return {key: pd.DatetimeIndex(days) for key, days in groups.items()}


def _matches_training_folds(windows: dict, timeline: expert_replay.Timeline) -> bool:
    development = {name: days for name, days in windows.items() if name != CONFIRMATION}
    if set(development) != {"oos_1", "oos_2", "oos_3"}:
        return False
    return all(timeline.assignment[days[0]].start == days[0].date().isoformat()
               and timeline.assignment[days[-1]].end == days[-1].date().isoformat()
               for days in development.values())


def _delta(strategies: dict, metric: str) -> float:
    return strategies["conditioned"]["metrics"][metric] - strategies["same_pool"]["metrics"][metric]


def _paired(folds: dict, combined: dict) -> dict:
    development = [entry["strategies"] for name, entry in folds.items() if name != CONFIRMATION]
    differences = [_delta(strategies, "excess_return") for strategies in development]
    return {"development_fold_count": len(differences),
            "development_positive_folds": sum(diff > 0 for diff in differences),
            "development_same_pool_delta_median": median(differences) if differences else None,
            "conditioned_minus_same_pool_return": _delta(combined, "total_return"),
            "conditioned_minus_same_pool_max_drawdown": _delta(combined, "max_drawdown")}


def _gate(double: dict, *, complete_development: bool) -> dict:
    paired = double["paired"]
    median_delta = paired["development_same_pool_delta_median"]
    development_passed = (complete_development and paired["development_fold_count"] == MIN_DEVELOPMENT_FOLDS
                          and paired["development_positive_folds"] >= 2 and median_delta is not None and median_delta > 0
                          and paired["conditioned_minus_same_pool_max_drawdown"] >= -DRAWDOWN_ALLOWANCE)
    confirmation = double["folds"].get(CONFIRMATION)
    held_out = confirmation["strategies"] if confirmation else None
    excess = _delta(held_out, "excess_return") if held_out else None
    drawdown = _delta(held_out, "max_drawdown") if held_out else None
    confirmation_passed = excess is not None and excess > 0 and drawdown >= -DRAWDOWN_ALLOWANCE
    return {"complete_development_folds": complete_development, "development_passed": development_passed,
            "confirmation_excess_delta": excess, "confirmation_max_drawdown_delta": drawdown,
            "confirmation_passed": confirmation_passed, "max_drawdown_allowance": DRAWDOWN_ALLOWANCE,
            "advance_to_joint_tuning": development_passed and confirmation_passed}


def _simulate(context, frame: pd.DataFrame, market: pd.DataFrame, source: personal.Source, scores: dict,
              sessions: pd.DatetimeIndex, benchmark: pd.Series, label: str, cost: str,
              market_evidence: execution.MarketEvidence) -> dict:
    outcomes = {}
    cash = source.signature["initial_cash"]
    for arm, values in scores.items():
        result = execution.simulate(frame, values, sessions, benchmark, run_id=f"{context.run_id}-{label}-{cost}-{arm}",
            initial_cash=cash, strategy=source.strategy, market_status=market, roster=source.roster,
            base_cost_model=source.cost, cost_multiplier=source.config["cost_multipliers"][cost],
            market_evidence=market_evidence)
        verification = _verify_ledger(result, sessions, initial_cash=cash)
        ledgers = {}
        for field in LEDGERS:
            relative = f"backtests/{label}/{cost}/{arm}/{field}.parquet"
            path = context.subdir("backtests", label, cost, arm) / f"{field}.parquet"
            _write_table(path, result[field])
            ledgers[field] = {"file": relative, "sha256": expert_replay._sha(path)}
        daily = result["daily"]
        metrics = result["metrics"] | {"mean_cash_share": float((daily["cash"] / daily["equity"]).mean()),
                                       "mean_realized_exposure": float((daily["market_value"] / daily["equity"]).mean())}
        outcomes[arm] = {"metrics": metrics, "verification": verification, "ledgers": ledgers}
    return outcomes


def _period(sessions: pd.DatetimeIndex) -> dict:
    return {"start": sessions[0].date().isoformat(), "end": sessions[-1].date().isoformat(), "sessions": len(sessions)}


def run(*, incumbent_source: str, incumbent_version: str, conditioned_source: str, conditioned_version: str,
        start: str, end: str, initial_cash: float = 1_000_000, include_confirmation: bool = False) -> Path:
    """Run a research-only comparison against a pinned frozen trained model."""
    incumbent = _source(incumbent_source, incumbent_version, start, end, initial_cash)
    candidate = _source(conditioned_source, conditioned_version, start, end, initial_cash)
    trend = candidate.signature.get("trend_training")
    blend = incumbent.signature.get("blend_policy") or {}
    if (not trend or incumbent.signature.get("trend_training") or not incumbent.timeline or not candidate.timeline
            or incumbent.signature.get("approval") != "production_fallback"
            or trend.get("knn_weight_pct") != blend.get("knn_weight_pct")):
        raise ValueError("需要已登记的现行混合回退和同权重的 SuperTrend 上行训练候选。")
    if incumbent.strategy != candidate.strategy:
        raise ValueError("固定研究的调仓间隔、候选数、个股和行业约束必须与当前版本一致。")
    if not include_confirmation and any(version.fold == CONFIRMATION for version in candidate.timeline.assignment.values()):
        # Avoid reading reserved predictions in the default development-only run.
        requested_dev = [day for day in candidate.timeline.requested if candidate.timeline.assignment[day].fold != CONFIRMATION]
        if len(requested_dev) < 2:
            raise ValueError("所选区间缺少可公开对照的开发交易日。")
        incumbent = _source(incumbent_source, incumbent_version, start, requested_dev[-1].date().isoformat(), initial_cash)
        candidate = _source(conditioned_source, conditioned_version, start, requested_dev[-1].date().isoformat(), initial_cash)
    frame, market, sessions, benchmark, old, trained, eligible = _matched_tapes(incumbent, candidate)
    windows = _windows(sessions, candidate.timeline)
    development = {name: days for name, days in windows.items() if name != CONFIRMATION}
    development_sessions = sessions[sessions.isin([day for days in development.values() for day in days])]
    if len(development_sessions) < 2 or any(len(days) < 2 for days in development.values()):
        raise ValueError("每个参加正式对照的开发折需要至少两个完整交易日。")
    if CONFIRMATION in windows:
        held_out = windows[CONFIRMATION]
        membership = candidate.timeline.assignment[held_out[0]]
        if membership.start != held_out[0].date().isoformat() or membership.end != held_out[-1].date().isoformat():
            raise ValueError("历史复核必须覆盖候选封存的完整保留区间。")
    values = dict(zip(ARMS, (old["score"], _rerank(old, eligible, trend["knn_weight_pct"]), trained), strict=True))
    sources = {"incumbent": incumbent.signature, "conditioned": candidate.signature}
    identity = {"requested": {"start": start, "end": end}, "effective": _period(sessions),
                "include_confirmation": include_confirmation, "sources": sources, "trend_training": trend,
                "strategy": asdict(incumbent.strategy), "execution_costs": {
                    cost: asdict(execution.scaled_study_cost(incumbent.config["cost_multipliers"][cost], incumbent.cost))
                    for cost in COSTS},
                "execution_evidence": execution.execution_evidence_identity(),
                "comparison_code_sha256": expert_replay._sha(Path(__file__))}
    evidence = execution.load_market_evidence()
    context = create_run_context(task=TASK, as_of_date=sessions[-1].date(), config=identity,
                                 data_version=stable_hash({key: value["datasets"] for key, value in sources.items()}))
    write_json(context.subdir("config") / "comparison.json", identity)
    status = context.run_dir() / "status.json"
    path = context.run_dir() / REPORT
    try:
        costs = {}
        for cost in COSTS:
            write_json(status, {"run_id": context.run_id, "status": "running", "phase": "matched_accounts", "cost": cost})
            combined = _simulate(context, frame, market, incumbent, values, development_sessions, benchmark,
                                 "development_combined", cost, evidence)
            folds = {name: {"window": _period(days), "strategies": _simulate(
                context, frame, market, incumbent, values, days, benchmark, name, cost, evidence)}
                for name, days in windows.items()}
            costs[cost] = {"combined": combined, "folds": folds, "paired": _paired(folds, combined)}
        if execution.execution_evidence_identity() != identity["execution_evidence"]:
            raise ValueError("对照运行期间交易限制证据发生变化。")
        report = {"run": context.to_dict(), "cutoff_policy": "historical_research", **identity, "costs": costs,
                  "development": _period(development_sessions), "coverage": {
                      "unique_stocks": int(frame["stock"].nunique()), "rising_stock_days": int(eligible.sum()),
                      "finite_stock_days": {arm: int(series.notna().sum()) for arm, series in values.items()}},
                  "research_gate": _gate(costs["double"], complete_development=_matches_training_folds(windows, candidate.timeline))}
        write_json(path, report)
    except Exception as error:
        write_json(status, {"run_id": context.run_id, "status": "failed", "phase": "failed", "error": str(error)})
        raise
    write_json(status, {"run_id": context.run_id, "status": "completed", "phase": "complete", "report": REPORT})
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("incumbent-source", "incumbent-version", "conditioned-source", "conditioned-version", "start", "end"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--initial-cash", default=1_000_000, type=float)
    parser.add_argument("--include-confirmation", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
