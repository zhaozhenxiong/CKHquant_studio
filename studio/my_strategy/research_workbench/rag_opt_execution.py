"""Frozen-forecast portfolio replays for the RAG optimization study."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from my_strategy.core.run_context import RunContext
from my_strategy.latent_quant.domestic_runner import FrozenInputs
from my_strategy.latent_quant.evaluation import equity_returns, paired_block_interval
from my_strategy.latent_quant.execution import StudyCostModel, simulate
from my_strategy.latent_quant.market_evidence import execution_evidence_identity, load_market_evidence
from my_strategy.latent_quant.runner import COSTS, INITIAL_CASH, PORTFOLIO, _verify_ledger

from . import expert_decision_evidence
from .runner import _write_table


# Double commission on both sides, double slippage on both sides, sell stamp tax
# and both transfer fees. Realized charges still include commission minimums.
DOUBLE_COST_FLOOR = 0.00372
_ARCHIVED_ARMS = frozenset({"numeric", "structure", "online_knn"})
_TRADE_COLUMNS = ("date", "symbol", "action", "shares", "price", "open", "fee")


@dataclass(frozen=True)
class Policy:
    name: str
    forecast: str = "numeric"
    rebalance_days: int = 5
    retain_rank: int | None = None
    min_absolute_return: float | None = None
    weak_half: bool = False


POLICIES = (
    Policy("baseline"),
    Policy("retain15", retain_rank=15),
    Policy("rebalance10", rebalance_days=10),
    Policy("cost_gate", min_absolute_return=DOUBLE_COST_FLOOR),
    Policy("weak_half", weak_half=True),
    Policy("structure", forecast="structure"),
    Policy("online_knn", forecast="online_knn"),
)


def _series(
    forecasts: Mapping[str, pd.Series | pd.DataFrame], name: str,
    columns: tuple[str, ...], index: pd.Index,
) -> pd.Series:
    values = forecasts[name]
    if isinstance(values, pd.DataFrame):
        column = next((column for column in columns if column in values), None)
        if column is None:
            raise ValueError(f"{name} must contain a forecast column from {columns}")
        values = values[column]
    if not values.index.is_unique or not values.index.isin(index).all():
        raise ValueError(f"{name} must align to the frozen panel's unique row index")
    return values.astype(float).replace([np.inf, -np.inf], np.nan)


def _weak_exposure(frame: pd.DataFrame, gross: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Use the top ten finite forecasts available on each signal date."""
    eligible = frame.loc[frame["date"].isin(dates) & frame["signal_eligible"].eq(True), ["date"]].copy()
    eligible["absolute"] = gross.reindex(eligible.index)
    leading = eligible.dropna(subset=["absolute"]).sort_values("absolute", ascending=False).groupby("date").head(10)
    median = leading.groupby("date")["absolute"].median().reindex(dates)
    weak = median.isna() | median.le(0)
    return pd.Series(np.where(weak, 0.5, 1.0), index=dates)


def _policy_inputs(data, forecasts, dates, policy):
    scores = _series(forecasts, policy.forecast, ("score", "q50"), data.frame.index)
    exposure = None
    evidence = {}
    if policy.min_absolute_return is not None or policy.weak_half:
        gross = _series(forecasts, "absolute", ("q50",), data.frame.index)
        eligible = data.frame["date"].isin(dates) & data.frame["signal_eligible"].eq(True)
        scoped = data.frame.index[eligible]
        evidence["gross_forecast_rows"] = int(gross.reindex(scoped).notna().sum())
        if policy.min_absolute_return is not None:
            permitted = gross.reindex(scores.index).ge(policy.min_absolute_return)
            allowed = scores.reindex(scoped).notna() & gross.reindex(scoped).ge(policy.min_absolute_return)
            evidence["score_rows_excluded_by_gate"] = int((scores.reindex(scoped).notna() & ~allowed).sum())
            approved_dates = pd.DatetimeIndex(data.frame.loc[scoped[allowed.to_numpy()], "date"].unique())
            cash_dates = dates.difference(approved_dates)
            evidence["cash_target_signal_days"] = len(cash_dates)
            if len(cash_dates):
                # Keep the eligible ranks available for the engine's existing explicit cash exit.
                exposure = pd.Series(1.0, index=dates)
                exposure.loc[cash_dates] = 0.0
                permitted |= data.frame.loc[scores.index, "date"].isin(cash_dates)
            scores = scores.where(permitted)
        if policy.weak_half:
            exposure = _weak_exposure(data.frame, gross, dates)
            evidence["half_exposure_signal_days"] = int(exposure.eq(0.5).sum())
    strategy = replace(PORTFOLIO, rebalance_days=policy.rebalance_days,
                       selection_mode="cross_sectional_rank", min_score=None)
    return scores, strategy, exposure, evidence


def verify_frozen_replay(outcome: dict, directory: Path, source_arm: str, cost: str) -> dict:
    """Reconcile daily balances and fill economics with the original study."""
    daily = pd.read_parquet(directory / f"{source_arm}_{cost}_daily.parquet")
    trades = pd.read_parquet(directory / f"{source_arm}_{cost}_trades.parquet")
    observed = outcome["daily"]
    balances = ["cash", "market_value", "equity", "benchmark", "fees", "modeled_slippage_paid"]
    if not pd.to_datetime(observed["date"]).equals(pd.to_datetime(daily["date"])):
        raise ValueError(f"{source_arm} {cost} does not match archived session dates")
    np.testing.assert_allclose(observed[balances], daily[balances], atol=1e-6, rtol=0)
    fills = outcome["trades"]
    keys = list(_TRADE_COLUMNS[:4])
    if not fills[keys].astype(str).equals(trades[keys].astype(str)):
        raise ValueError(f"{source_arm} {cost} does not match archived fill keys or quantities")
    prices = list(_TRADE_COLUMNS[4:])
    np.testing.assert_allclose(fills[prices], trades[prices], atol=1e-7, rtol=0)
    return {"status": "matched", "days": len(daily), "fills": len(trades),
            "max_equity_difference": float(np.abs(observed["equity"] - daily["equity"]).max())}


def _pooled(folds: list[dict], returns: list[dict], seed: int) -> dict:
    names = tuple(folds[0]["arms"])
    output = {}
    for arm in names:
        costs = {}
        for cost in COSTS:
            net = pd.concat([fold[cost][arm] for fold in returns])
            if not net.index.is_unique or not net.index.is_monotonic_increasing:
                raise ValueError("Execution replay folds must form ordered, nonoverlapping dates")
            equity = np.r_[1.0, (1 + net.to_numpy()).cumprod()]
            metrics = [fold["arms"][arm]["execution"][cost] for fold in folds]
            benchmark = float(np.prod([1 + item["benchmark_return"] for item in metrics]) - 1)
            deviation = float(net.std())
            costs[cost] = {
                "total_return": float(equity[-1] - 1),
                "benchmark_return": benchmark,
                "excess_return": float(equity[-1] - 1 - benchmark),
                "max_drawdown": float((equity / np.maximum.accumulate(equity) - 1).min()),
                "worst_fold_max_drawdown": min(item["max_drawdown"] for item in metrics),
                "sharpe": float(net.mean() / deviation * np.sqrt(252)) if deviation > 0 else None,
                "mean_daily_turnover": sum(item["turnover"] for item in metrics) / len(net),
                "trade_count": sum(item["trade_count"] for item in metrics),
                "order_count": sum(item["order_count"] for item in metrics),
                "zero_recovery_return": float(np.prod([1 + item["zero_recovery_return"] for item in metrics]) - 1),
                "stranded_delisted_value_at_fold_ends": sum(item["stranded_delisted_value_at_end"] for item in metrics),
                "fees": sum(item["fees"] for item in metrics),
                "modeled_slippage_paid": sum(item["modeled_slippage_paid"] for item in metrics),
                "days": len(net),
            }
        output[arm] = {"execution": costs}
    contrasts = {}
    if "baseline" in names:
        block_size = min(20, min(fold["evaluation_sessions"] for fold in folds))
        contrasts = {
            arm: {
                cost: paired_block_interval([(fold[cost][arm], fold[cost]["baseline"]) for fold in returns],
                                            seed=seed, block_size=block_size)
                for cost in COSTS
            }
            for arm in names if arm != "baseline"
        }
    return {"arms": output, "versus_baseline": contrasts,
            "nav_basis": "chain_returns_from_independently_reset_folds"}


def run_policies(
    data: FrozenInputs, windows: Iterable[tuple[str, pd.DatetimeIndex]],
    forecasts: Mapping[str, Mapping[str, pd.Series | pd.DataFrame]], context: RunContext, *,
    policies: Sequence[Policy] | None = None, source_root: Path | None = None,
) -> tuple[dict, list[dict]]:
    """Replay one fixed policy per arm. Returns raw aligned daily returns for paired tests."""
    if not data.frame.index.is_unique:
        raise ValueError("Frozen panel row index must be unique")
    windows = tuple(windows)
    if not windows or len({period for period, _ in windows}) != len(windows):
        raise ValueError("Unique evaluation folds are required")
    if policies is None:
        names = forecasts[windows[0][0]].keys() - _ARCHIVED_ARMS - {"absolute"}
        policies = (*POLICIES, *(Policy(arm, forecast=arm) for arm in sorted(names)))
    if not policies or len({policy.name for policy in policies}) != len(policies):
        raise ValueError("Unique execution policies are required")

    cost_model = StudyCostModel()
    market_evidence = load_market_evidence()
    folds, returns, parity = [], [], {}
    for period, dates in windows:
        if not dates.isin(data.sessions).all():
            raise ValueError(f"{period} extends outside the frozen calendar")
        arms, archived = {}, {}
        net = {cost: {} for cost in COSTS}
        directory = context.subdir("backtests", period)
        for policy in policies:
            scores, strategy, exposure, evidence = _policy_inputs(data, forecasts[period], dates, policy)
            arm = {"policy": asdict(policy), "signal_filter": evidence, "execution": {}}
            for cost, multiplier in COSTS.items():
                outcome = simulate(
                    data.frame, scores, dates, data.benchmark_returns, run_id=context.run_id,
                    cost_multiplier=multiplier, initial_cash=INITIAL_CASH, strategy=strategy,
                    market_status=data.market_status, roster=data.roster, target_exposure=exposure,
                    retain_rank=policy.retain_rank, base_cost_model=cost_model, market_evidence=market_evidence,
                )
                verified = _verify_ledger(outcome, dates)
                decisions = expert_decision_evidence.reconcile(outcome)
                if (source_root is not None and policy == Policy(policy.name, forecast=policy.forecast)
                        and policy.forecast in _ARCHIVED_ARMS):
                    archived.setdefault(policy.name, {})[cost] = verify_frozen_replay(
                        outcome, source_root / "backtests" / period, policy.forecast, cost,
                    )
                net[cost][policy.name] = equity_returns(outcome["daily"], INITIAL_CASH)
                arm["execution"][cost] = dict(outcome["metrics"], verification=verified,
                                              decision_verification=decisions)
                for table in ("daily", "orders", "trades", "positions", *expert_decision_evidence.TABLES,
                              "selection_daily", "selection_candidates"):
                    _write_table(directory / f"{policy.name}_{cost}_{table}.parquet", outcome[table])
            arms[policy.name] = arm
        folds.append({"period": period, "evaluation_start": dates[0].date().isoformat(),
                      "evaluation_end": dates[-1].date().isoformat(), "evaluation_sessions": len(dates),
                      "arms": arms})
        returns.append(net)
        parity[period] = archived

    report = {
        "folds": folds, "pooled": _pooled(folds, returns, context.seed),
        "baseline_parity": {period: controls.get("baseline", {}) for period, controls in parity.items()},
        "archived_controls_parity": parity, "market_evidence": execution_evidence_identity(),
        "initial_cash": INITIAL_CASH, "cost_multipliers": COSTS, "cost_model": asdict(cost_model),
    }
    return report, returns
