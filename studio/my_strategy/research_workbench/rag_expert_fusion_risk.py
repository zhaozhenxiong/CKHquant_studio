"""Economic qualification and accounting safeguards for the locked fusion policies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re

import numpy as np
import pandas as pd

from my_strategy.latent_quant.evaluation import paired_block_interval
from my_strategy.latent_quant.runner import COSTS, _verify_ledger
from .rag_shadow_paper import _accounting


DEVELOPMENT_FOLDS = 3
FORWARD_SESSIONS = 60
BLOCK_SESSIONS = 20
REGIME_WINDOW = 20
REGIME_CUTOFF = 0.02


def _sessions(values: Sequence) -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex(pd.to_datetime(values, errors="raise"))
    if (dates.tz is not None or dates.hasnans or not dates.is_unique
            or not dates.is_monotonic_increasing or not dates.equals(dates.normalize())):
        raise ValueError("回测日期须为唯一且有序的交易日。")
    return dates


def _ledger(outcome: dict) -> pd.DataFrame:
    daily = outcome["daily"].copy().set_index("date")
    daily.index = _sessions(daily.index)
    if daily.empty:
        raise ValueError("空账本不能用于融合策略验收。")
    fields = ["equity", "benchmark", "net_return", "fees", "modeled_slippage_paid", "turnover", "market_value"]
    values = daily[fields].to_numpy(dtype=float)
    if (not np.isfinite(values).all() or daily[["equity", "benchmark"]].le(0).any().any()
            or daily["net_return"].le(-1).any() or daily[fields[3:]].lt(0).any().any()):
        raise ValueError("日账本存在无效净值、收益或交易成本。")
    prior_equity = daily["equity"].div(1. + daily["net_return"])
    if not np.allclose(prior_equity.iloc[1:], daily["equity"].iloc[:-1], atol=1e-7, rtol=1e-12):
        raise ValueError("日收益与前一交易日账本权益不一致。")
    capital = prior_equity.iloc[0]
    daily["benchmark_return"] = daily["benchmark"].div(daily["benchmark"].shift(fill_value=capital)).sub(1.)
    daily["prior_exposure"] = daily.get("listed_market_value", daily["market_value"]).div(daily["equity"]).shift(fill_value=0.)
    daily["recorded_cost"] = daily["fees"].add(daily["modeled_slippage_paid"]).div(prior_equity)
    return daily


def _paired_ledgers(fold: dict, baseline_name: str) -> dict[str, dict[str, pd.DataFrame]]:
    scenarios = fold["scenarios"]
    if set(scenarios) != set(COSTS) or not scenarios["normal"].keys() == scenarios["double"].keys():
        raise ValueError("融合验收需要同一套策略的正常与双倍成本账本。")
    if baseline_name not in scenarios["normal"] or len(scenarios["normal"]) < 2:
        raise ValueError("融合验收需要基线和至少一个候选。")
    tables = {cost: {arm: _ledger(outcome) for arm, outcome in arms.items()} for cost, arms in scenarios.items()}
    baseline = tables["normal"][baseline_name]
    for arms in tables.values():
        for daily in arms.values():
            if not daily.index.equals(baseline.index) or not np.allclose(
                daily["benchmark_return"], baseline["benchmark_return"], atol=1e-12, rtol=0,
            ):
                raise ValueError("全部成本档和策略必须共享交易日与沪深300基准。")
    return tables


def _summary(periods: list[pd.DataFrame]) -> dict:
    combined = pd.concat(periods)
    returns = combined["net_return"]

    def drawdown(values: pd.Series) -> float:
        equity = np.r_[1., (1. + values).cumprod().to_numpy()]
        return float(np.min(equity / np.maximum.accumulate(equity) - 1.))

    total = float((1. + returns).prod() - 1.)
    benchmark = float((1. + combined["benchmark_return"]).prod() - 1.)
    return {"sessions": len(combined), "net_return": total, "benchmark_return": benchmark,
            "benchmark_excess": total - benchmark, "max_drawdown": drawdown(returns),
            "worst_fold_drawdown": min(drawdown(part["net_return"]) for part in periods),
            "fees": float(combined["fees"].sum()), "slippage": float(combined["modeled_slippage_paid"].sum()),
            "turnover": float(combined["turnover"].sum()),
            "prior_mean_listed_exposure": float(combined["prior_exposure"].mean())}


def _regime_labels(history: pd.Series) -> pd.Series:
    # Set the classification before the evaluated day's open, and leave short histories unknown.
    previous = (1. + history).rolling(REGIME_WINDOW).apply(np.prod, raw=True).sub(1.).shift(1)
    labels = np.select([previous.isna(), previous.ge(REGIME_CUTOFF), previous.le(-REGIME_CUTOFF)],
                       ["unknown", "up", "down"], default="range")
    return pd.Series(labels, index=history.index, name="prior_csi300_regime")


def _attribution(daily: pd.DataFrame, labels: pd.Series) -> dict:
    results = {}
    for regime, rows in daily.groupby(labels.reindex(daily.index).fillna("unknown"), sort=True):
        result = _summary([rows])
        result.pop("max_drawdown")
        result.pop("worst_fold_drawdown")
        benchmark = rows["benchmark_return"]
        exposure = rows["prior_exposure"]
        cost = rows["recorded_cost"]
        results[regime] = {**result, "arithmetic_explicit_cost": float(cost.sum()),
                           "arithmetic_market_exposure_effect": float(((exposure - 1.) * benchmark).sum()),
                           "arithmetic_selection_and_execution_residual": float((
                               rows["net_return"] + cost - exposure * benchmark
                           ).sum()),
                           "arithmetic_excess": float((rows["net_return"] - benchmark).sum())}
    return results


def compare(folds: list[dict], baseline_name: str = "A", *, seed: int = 42,
            benchmark_history: pd.Series | None = None) -> dict:
    """Score aligned 68/32–RAG development folds without opening the held-out window."""
    if not folds or len({fold["fold"] for fold in folds}) != len(folds):
        raise ValueError("融合开发评估需要唯一的验证折。")
    ledgers = [_paired_ledgers(fold, baseline_name) for fold in folds]
    arms = list(ledgers[0]["normal"])
    if any(set(fold["normal"]) != set(arms) for fold in ledgers):
        raise ValueError("每折须评估同一套冻结融合规则。")
    baseline_windows = [fold["normal"][baseline_name] for fold in ledgers]
    realized = pd.concat([window["benchmark_return"] for window in baseline_windows])
    _sessions(realized.index)
    if benchmark_history is not None:
        history = benchmark_history.astype(float).copy()
        history.index = _sessions(history.index)
        history = history.loc[:realized.index[-1]]
        # Native ledgers initialize the benchmark at capital on each fold's first day.
        comparable = realized.drop([window.index[0] for window in baseline_windows])
        if (not np.isfinite(history).all() or history.le(-1).any() or not realized.index.isin(history.index).all()
                or not np.allclose(history.reindex(comparable.index), comparable, atol=1e-12, rtol=0,
        )):
            raise ValueError("行情阶段基准必须覆盖并匹配每个回测日。")
        labels = _regime_labels(history)
    else:
        # Fold gaps are left unknown, rather than rolling across missing trading days.
        labels = pd.concat([_regime_labels(window["benchmark_return"]) for window in baseline_windows])
    block_coverage = min(map(len, baseline_windows)) >= BLOCK_SESSIONS
    complete = len(folds) == DEVELOPMENT_FOLDS
    summaries = {arm: {cost: _summary([fold[cost][arm] for fold in ledgers]) for cost in COSTS} for arm in arms}
    details = [{"fold": spec["fold"], "start": window.index[0].date().isoformat(),
                "end": window.index[-1].date().isoformat(), "sessions": len(window),
                "costs": {cost: {arm: _summary([tables[cost][arm]]) for arm in arms} for cost in COSTS}}
               for spec, window, tables in zip(folds, baseline_windows, ledgers)]
    development = {}
    for arm in (name for name in arms if name != baseline_name):
        wins = sum(fold["costs"]["double"][arm]["net_return"] > fold["costs"]["double"][baseline_name]["net_return"]
                   for fold in details)
        costs = {}
        for cost in COSTS:
            result = summaries[arm][cost]
            ref = summaries[baseline_name][cost]
            paired = paired_block_interval([(fold[cost][arm]["net_return"], fold[cost][baseline_name]["net_return"])
                                            for fold in ledgers], seed=seed, block_size=BLOCK_SESSIONS) if block_coverage else None
            costs[cost] = {**result, "net_difference": result["net_return"] - ref["net_return"], "paired": paired}
        gates = {"three_development_folds": complete, "paired_block_coverage": block_coverage,
                 "normal_and_double_return_gain": all(cost["net_difference"] > 0 for cost in costs.values()),
                 "double_cost_at_least_two_fold_wins": wins >= 2,
                 "worst_fold_drawdown_no_worse": all(costs[cost]["worst_fold_drawdown"] + 1e-12
                                                     >= summaries[baseline_name][cost]["worst_fold_drawdown"] for cost in COSTS)}
        development[arm] = {"passed": all(gates.values()), "gates": gates, "double_cost_wins": wins, "costs": costs}
    accepted = [arm for arm, result in development.items() if result["passed"]]
    winner = min(accepted, key=lambda arm: (-development[arm]["costs"]["double"]["net_difference"],
                                           -summaries[arm]["double"]["worst_fold_drawdown"], arm)) if accepted else None
    reasons = ["all_candidates_failed_development_gates"] if winner is None else []
    if not complete:
        reasons.append("three_development_folds_required")
    if not block_coverage:
        reasons.append("twenty_session_paired_block_missing")
    return {"decision": {"state": "development_gate_passed" if winner else "research_only",
                         "winner": winner, "reasons": reasons},
            "baseline": summaries[baseline_name], "development": development, "folds": details,
            "regimes": {cost: {arm: _attribution(pd.concat([fold[cost][arm] for fold in ledgers]), labels)
                               for arm in arms} for cost in COSTS},
            "metric_policy": {"nav": "chain_returns_from_independently_reset_folds", "prior_regime_window": REGIME_WINDOW,
                              "prior_regime_cutoff": REGIME_CUTOFF, "paired_block_sessions": BLOCK_SESSIONS}}


def accounting_status(fold: dict, *, sessions: Sequence, action_coverage: Mapping | None = None) -> dict:
    """Require payout/share-event evidence; HFQ factor steps alone cannot reconcile cash or shares."""
    dates = _sessions(sessions)
    if dates.empty:
        return {"status": "blocked", "reason": "no_certified_sessions", "unresolved": []}
    if action_coverage and action_coverage.get("complete") is True:
        for event in action_coverage["events"]:
            for field in ("record_date", "effective_date"):
                day = _sessions([event[field]])[0]
                if dates[0] <= day <= dates[-1] and day not in dates:
                    raise ValueError("公司行动的登记日或生效日与交易日日历不符。")
    outcomes = {(cost, arm): outcome for cost, arms in fold["scenarios"].items() for arm, outcome in arms.items()}
    review = _accounting({f"{cost}/{arm}": outcome for (cost, arm), outcome in outcomes.items()}, dates, action_coverage)
    unresolved = review["unresolved"]
    for item in unresolved:
        item["cost"], item["arm"] = item["cost"].split("/", 1)
    for (cost, arm), outcome in outcomes.items():
        metrics = outcome["metrics"]
        if metrics["delist_transition_count"] or metrics["delisted_positions_at_end"]:
            unresolved.append({"cost": cost, "arm": arm, "reason": "delisting_recovery_not_booked",
                               "transition_count": metrics["delist_transition_count"],
                               "stranded_value": metrics["stranded_delisted_value_at_end"]})
    if unresolved and review["status"] == "verified":
        return {**review, "status": "blocked", "reason": "unbooked_delisting_recovery"}
    return review


def forward_gate(fold: dict, *, candidate_name: str, baseline_name: str = "A", first_session,
                 expected_sessions: Sequence, accounting: Mapping, seed: int = 42) -> dict:
    """Require at least 60 exact prospective observations with reconciled next-open ledgers."""
    expected, first = _sessions(expected_sessions), _sessions([first_session])[0]
    expected = expected[expected >= first][:FORWARD_SESSIONS]
    if candidate_name == baseline_name:
        raise ValueError("前瞻候选和基线必须是不同策略。")
    tables = _paired_ledgers(fold, baseline_name)
    if set(tables["normal"]) != {baseline_name, candidate_name}:
        raise ValueError("独立前瞻只评估唯一冻结候选与基线。")
    baseline = tables["double"][baseline_name]
    candidate = tables["double"][candidate_name]
    exact = bool(len(expected) == FORWARD_SESSIONS and expected[0] == first and expected.equals(candidate.index))
    metrics, ref = _summary([candidate]), _summary([baseline])
    paired = paired_block_interval([(candidate["net_return"], baseline["net_return"])],
                                   seed=seed, block_size=BLOCK_SESSIONS) if exact else None
    verified = exact
    observed_days_valid = exact
    if exact:
        for outcomes in fold["scenarios"].values():
            for outcome in outcomes.values():
                daily = outcome["daily"]
                starting_cash = float(daily.iloc[0]["equity"] / (1. + daily.iloc[0]["net_return"]))
                result = _verify_ledger(outcome, expected, initial_cash=starting_cash)
                verified = verified and all(result.values())
                policy_days = outcome.get("fusion_daily")
                observed_days_valid = bool(observed_days_valid and policy_days is not None and
                                           _sessions(policy_days["date"]).equals(expected) and
                                           policy_days["decision"].isin(("base", "rag", "defensive_cash")).all())
    accounting_sha = accounting.get("source_sha256")
    checks = {"exact_sixty_new_sessions": exact, "valid_close_decisions": observed_days_valid,
              "cash_equity_and_next_open_verified": verified,
              "corporate_action_and_recovery_reconciled": bool(accounting.get("status") == "verified"
                  and accounting.get("unresolved") == [] and isinstance(accounting_sha, str)
                  and re.fullmatch(r"[0-9a-f]{64}", accounting_sha)),
              "positive_double_cost_net": metrics["net_return"] > 0,
              "positive_double_cost_csi300_excess": metrics["benchmark_excess"] > 0,
              "paired_double_cost_ci_above_zero": paired is not None and paired["ci95_low"] > 0,
              "double_cost_drawdown_no_worse": metrics["max_drawdown"] + 1e-12 >= ref["max_drawdown"]}
    return {"state": "forward_gate_passed" if all(checks.values()) else "forward_gate_blocked", "checks": checks,
            "observed_sessions": len(candidate), "required_sessions": FORWARD_SESSIONS, "accounting": dict(accounting),
            "candidate_double": metrics, "baseline_double": ref, "paired_double": paired}
