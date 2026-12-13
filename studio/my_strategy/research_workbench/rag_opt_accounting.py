"""Reconcile the frozen numeric-neighbor execution ledger and action exposure."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.run_context import RunContext
from my_strategy.latent_quant.domestic_runner import FrozenInputs, _sha
from my_strategy.latent_quant.execution import StudyCostModel, simulate
from my_strategy.latent_quant.market_evidence import load_market_evidence
from my_strategy.latent_quant.runner import COSTS, INITIAL_CASH, PORTFOLIO
from .runner import _write_table, write_json


def frozen_forecasts(data: FrozenInputs, source: Path, windows) -> dict:
    """Align archived predictions to the original stock/day row identities."""
    index = pd.Series(data.frame.index, index=pd.MultiIndex.from_frame(data.frame[["date", "stock"]]))
    result = {}
    for window in windows:
        directory = source / "backtests" / window.period
        expected = data.frame.loc[
            data.frame["date"].isin(window.evaluate) & data.frame["signal_eligible"].eq(True),
            ["date", "stock"],
        ]
        result[window.period] = {}
        for arm in ("numeric", "structure", "online_knn"):
            old = pd.read_parquet(
                directory / f"{arm}_predictions.parquet",
                columns=["date", "stock", "q10", "q50", "q90", "score"],
            ).sort_values(["date", "stock"], kind="stable")
            if not old[["date", "stock"]].reset_index(drop=True).equals(expected.reset_index(drop=True)):
                raise ValueError(f"{window.period}/{arm} 的冻结信号与股票日不符。")
            keys = pd.MultiIndex.from_frame(old[["date", "stock"]])
            rows = old[["q10", "q50", "q90", "score"]].set_axis(index.loc[keys].to_numpy())
            if not np.isfinite(rows.to_numpy()).all() or not rows["score"].equals(rows["q50"]):
                raise ValueError(f"{window.period}/{arm} 的分位数信号无效。")
            result[window.period][arm] = rows
    return result


def _held_factor_events(data: FrozenInputs, folds: list[tuple[str, pd.DataFrame]]) -> tuple[pd.DataFrame, dict]:
    adjusted = data.coverage["inputs"]["adjusted"]
    location = Path(adjusted["path"])
    if _sha(location) != adjusted["sha256"]:
        raise ValueError("复权源文件与冻结报告哈希不一致。")
    factors = pd.read_parquet(location, columns=["stock", "date", "hfq_factor", "factor_effective_date"],
                              filters=[("date", "<=", data.sessions[-1])])
    factors["date"] = pd.to_datetime(factors["date"])
    factors["factor_effective_date"] = pd.to_datetime(factors["factor_effective_date"])
    factors = factors.loc[factors["stock"].isin(data.roster.index)].sort_values(["stock", "date"])
    factors["previous_factor"] = factors.groupby("stock", sort=False)["hfq_factor"].shift()
    events = factors.loc[
        factors["date"].eq(factors["factor_effective_date"]) & factors["previous_factor"].gt(0)
        & factors["hfq_factor"].gt(0)
        & ~np.isclose(factors["hfq_factor"], factors["previous_factor"], rtol=1e-8, atol=0)
    ]
    next_open = pd.Series(data.sessions, index=data.sessions).shift(-1)
    quotes = data.frame[["stock", "date", "trade_open"]]
    exposed = []
    for period, positions in folds:
        previous = positions[["stock", "date", "shares", "market_value", "position_state"]].copy()
        previous["date"] = pd.to_datetime(previous["date"])
        previous["event_date"] = previous["date"].map(next_open)
        last = previous["date"].max()
        previous = previous.loc[previous["event_date"].le(last)]
        confirmed = previous.merge(events.rename(columns={"date": "event_date"}), on=["stock", "event_date"],
                                   how="inner", validate="one_to_one")
        confirmed = confirmed.merge(quotes.rename(columns={"date": "event_date"}),
                                    on=["stock", "event_date"], how="left", validate="one_to_one")
        confirmed["opening_mark_sensitivity"] = (
            confirmed["shares"] * confirmed["trade_open"] * (confirmed["hfq_factor"] / confirmed["previous_factor"] - 1)
        )
        exposed.append(confirmed.assign(period=period))
    table = pd.concat(exposed, ignore_index=True)
    return table, {
        "source_sha256": adjusted["sha256"], "held_confirmed_factor_changes": len(table),
        "priced_exposures": int(table["opening_mark_sensitivity"].notna().sum()),
        "opening_mark_sensitivity": float(table["opening_mark_sensitivity"].sum()),
        "by_fold": table.groupby("period")["opening_mark_sensitivity"].sum().to_dict(),
        "qualification": "verified_factor_steps_only_need_cash_dividends_and_share_events_for_entitlement",
    }


def audit_accounting(data: FrozenInputs, source: Path, windows, context: RunContext) -> dict:
    """Verify original costs and ledger, then replay diagnostic zero costs."""
    forecasts = frozen_forecasts(data, source, windows)
    policy = replace(PORTFOLIO, selection_mode="cross_sectional_rank", min_score=None)
    market = load_market_evidence()
    free = StudyCostModel(commission=0., stamp_tax=0., slippage=0., min_commission=0., transfer_fee=0.)
    results, positions = [], []
    for window in windows:
        period = window.period
        folder = source / "backtests" / period
        audited = {}
        for name, multiplier, cost in (
            ("normal", COSTS["normal"], StudyCostModel()),
            ("double", COSTS["double"], StudyCostModel()),
            ("zero", 1.0, free),
        ):
            replay = simulate(
                data.frame, forecasts[period]["numeric"]["score"], window.evaluate, data.benchmark_returns,
                run_id=context.run_id, cost_multiplier=multiplier, initial_cash=INITIAL_CASH, strategy=policy,
                market_status=data.market_status, roster=data.roster, base_cost_model=cost, market_evidence=market,
            )
            daily, fills = replay["daily"], replay["trades"]
            archived_difference = None
            if name != "zero":
                archived = pd.read_parquet(folder / f"numeric_{name}_daily.parquet")
                measures = ["equity", "cash", "market_value", "fees", "traded_notional", "modeled_slippage_paid"]
                archived_difference = float(np.abs(archived[measures] - daily[measures]).to_numpy().max())
                if not archived["date"].equals(daily["date"]) or archived_difference > 1e-6:
                    raise ValueError(f"{period}/{name} 的原始净值或交易成本不能逐日复现。")
                original_fills = pd.read_parquet(folder / f"numeric_{name}_trades.parquet")
                keys = ["date", "symbol", "action", "shares", "signal_date"]
                if not original_fills[keys].equals(fills[keys]) or not np.allclose(
                    original_fills[["price", "fee"]], fills[["price", "fee"]], atol=1e-10, rtol=0,
                ):
                    raise ValueError(f"{period}/{name} 的原始成交不能逐笔复现。")
                if name == "double":
                    positions.append((period, replay["positions"]))
            else:
                destination = context.subdir("backtests", "accounting", period)
                _write_table(destination / "zero_daily.parquet", daily)
                _write_table(destination / "zero_trades.parquet", fills)
            audited[name] = {"metrics": replay["metrics"], "max_archived_daily_difference": archived_difference}
        results.append({"period": period, "costs": audited})
    exposed, event_summary = _held_factor_events(data, positions)
    _write_table(context.subdir("validation") / "factor-exposure.parquet", exposed)
    report = {
        "baseline_parity": True, "folds": results,
        "pooled_returns": {
            name: float(np.prod([1 + fold["costs"][name]["metrics"]["total_return"] for fold in results])-1)
            for name in ("normal", "double", "zero")
        },
        "corporate_actions": event_summary,
        "delist_transitions": sum(fold["costs"]["double"]["metrics"]["delist_transition_count"] for fold in results),
        "stranded_delisted_value_at_fold_end": [
            fold["costs"]["double"]["metrics"]["stranded_delisted_value_at_end"] for fold in results
        ],
    }
    write_json(context.subdir("validation") / "accounting.json", report)
    return report
