"""Stratified portfolio diagnostics on paired development folds only."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from hashlib import sha256
import random
from time import monotonic

import numpy as np
import pandas as pd

from my_strategy.latent_quant import execution
from my_strategy.latent_quant.runner import COSTS, _verify_ledger
from . import expert_decision_evidence as decisions, expert_full_rag_study as study, expert_replay
from . import v2_ablation as ablation, v2_stability as stability
from .runner import write_json, _write_table


def sample_grid(budget: int, seed: int) -> list[dict]:
    """Favor uncovered parameter levels first. Sampling is independent of any returns."""
    if type(budget) is not int or not 1 <= budget <= 64:
        raise ValueError("组合预算必须在 1 到 64 组之间。")
    remaining = stability.portfolio_grid()
    random.Random(seed).shuffle(remaining)
    counts, selected = Counter(), []
    for index in range(budget):
        # Pair the zero-cash plan with a zero-RAG control, without using either result to select parameters.
        choices = remaining if index else [row for row in remaining if row["cash_buffer"] == 0.]
        row = min(choices, key=lambda r: sum(counts[key] for key in r.items()))
        selected.append(row | {"knn_weight_pct": 68, "rag_weight_pct": 5})
        remaining.remove(row)
        counts.update(row.items())
    return selected


class DevelopmentGrid:
    """Reuse frozen tapes but pass cash_buffer explicitly to the broker's strategy."""

    allowed_costs = ("double",)

    def __init__(self, source, *, rotation_batches=1, entry_delay=0, retain_rank=None, locked_band=None):
        self.source = source
        self.locked_band = locked_band
        self.rotation_batches = rotation_batches
        self.entry_delay = entry_delay
        self.retain_rank = retain_rank

    def summary(self, periods, params, cost, *, archive):
        if tuple(periods) != study.DEVELOPMENT or cost not in self.allowed_costs:
            raise ValueError("本次组合复验限于预设成本的两个开发窗。")
        strategy = replace(study.BASE_PORTFOLIO, **{k: params[k] for k in stability.GRID})
        root, arm = archive
        replay = self.source
        folds, files = {}, []
        for name in periods:
            tape = replay.tapes(name)
            scores = replay.scores(name, params["knn_weight_pct"], params["rag_weight_pct"])
            result = execution.simulate(
                tape.frame, scores, tape.sessions, tape.benchmark, run_id=replay.run_id, strategy=strategy,
                cost_multiplier=COSTS[cost], initial_cash=replay.cash, base_cost_model=replay.cost,
                market_status=tape.status, roster=tape.roster, market_evidence=replay.evidence,
                rotation_batches=self.rotation_batches, entry_delay=self.entry_delay, retain_rank=self.retain_rank,
                locked_band=self.locked_band)
            checked = _verify_ledger(result, tape.sessions, initial_cash=replay.cash)
            evidence = decisions.reconcile(result)
            planned = result["selection_daily"].loc[lambda df: df.planned_rebalance, "date"]
            schedule = tape.sessions[:-1:strategy.rebalance_days // self.rotation_batches]
            if self.entry_delay:
                schedule = schedule.union(tape.sessions[self.entry_delay:-1:strategy.rebalance_days])
            if not pd.DatetimeIndex(planned).equals(schedule):
                raise ValueError("调仓计划未使用本组指定的交易日间隔。")
            targets = result["decision_candidates"].groupby("signal_date")["target_weight"].sum()
            if (targets > 1.0 - strategy.cash_buffer + 1e-10).any():
                raise ValueError("组合目标超过本组资金预算。")
            row = {key: result["metrics"][key] for key in study.portfolio.METRICS}
            if not np.isfinite([row[k] for k in ("total_return", "benchmark_return", "max_drawdown", "mean_daily_turnover")]).all():
                raise ValueError("组合评估含非有限收益或风险。")
            folds[name] = row | {"sessions": len(tape.sessions), "verification": checked,
                                 "decision_verification": evidence, "planned": len(planned),
                                 "max_target_exposure": float(targets.max()) if len(targets) else 0.,
                                 "score_hash": sha256(pd.util.hash_pandas_object(scores).to_numpy().tobytes()).hexdigest()}
            folder = root / "backtests" / name / arm / cost
            folder.mkdir(parents=True, exist_ok=False)
            for table in ("daily", "orders", "trades", "positions", "selection_daily", *decisions.TABLES):
                path = folder / f"{table}.parquet"
                _write_table(path, result[table])
                files.append({"path": path.relative_to(root).as_posix(), "sha256": expert_replay._sha(path)})
        return {"portfolio": asdict(strategy), "folds": folds,
                "aggregate": study.portfolio._aggregate(folds), "artifacts": files}


def run(round_id: str, budget: int, seed: int) -> str:
    record = ablation.rounds.load(round_id)
    started = monotonic()
    selected = sample_grid(budget, seed)
    control = selected[0] | {"rag_weight_pct": 0}
    settings = {"grid": stability.GRID, "grid_size": len(stability.portfolio_grid()),
                "seed": seed, "budget": budget, "selected": selected, "zero_control": control,
                "costs": ["double"], "grid_sha256": expert_replay._sha(Path(__file__)),
                "sampler_source_sha256": expert_replay._sha(Path(stability.__file__)),
                "execution_sha256": expert_replay._sha(Path(execution.__file__))}
    ctx = ablation.begin(record, "v2-grid", settings)
    print(ctx.run_id, flush=True)
    rows = []
    try:
        engine = DevelopmentGrid(ablation.inputs(record, ctx))
        for index, params in enumerate([control, *selected]):
            mode = f"grid_{index:02}" if index else "control_0"
            label = (f"组合 {index} · {params['top_n']} 只 / {params['rebalance_days']} 日 / "
                     f"现金 {params['cash_buffer']:.0%}") if index else "首组同组合 · 关闭 RAG"
            rows.append(ablation.evaluate(engine, ctx, params, mode, label, "double"))
            ablation.save(ctx, rows, started, index == budget, settings=settings)
        return ctx.run_id
    except Exception as exc:
        write_json(ctx.run_dir() / "status.json", {"run_id": ctx.run_id, "status": "failed",
                   "message": str(exc), "completed": len(rows)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--budget", type=int, default=8)
    run(seed=42, **vars(parser.parse_args()))
