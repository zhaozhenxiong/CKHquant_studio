"""Reproducible allocation comparison. Only the two sealed development folds enter qualification."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from my_strategy.latent_quant import allocation_policy, execution
from my_strategy.latent_quant.runner import _verify_ledger
from . import allocation_grid as grid, allocation_inputs as inputs, expert_decision_evidence as evidence
from . import v2_ablation as ab, v2_stability, v2_center
from .allocation_inputs import DEV, KEYS, completed, sha
from .runner import _write_table, write_json


def implementation() -> dict:
    return {p.name: sha(p) for p in (Path(__file__), *(Path(m.__file__) for m in
            (execution, allocation_policy, grid, inputs, evidence, v2_stability)))}


def aligned(panel, frame):
    """Join by the sealed row identity. Market-wide risk flags apply to unscored holdings too."""
    if not frame[KEYS].reset_index(drop=True).equals(panel[KEYS]) or not frame.index.is_unique:
        raise ValueError("组合评分和交易面板发生错位。")
    panel.index = frame.index
    risk = panel.dropna(subset=["risk"]).groupby("date").risk
    if risk.nunique().gt(1).any() or not panel.date.isin(risk.size().index).all():
        raise ValueError("缺少一致的当日市场风险状态。")
    panel["risk"] = panel.date.map(risk.first()).astype(bool)
    return panel


def _init(input_id, ctx_id, root, hashes):
    global _worker
    if hashes != implementation():
        raise ValueError("组合实现已更新，需要重新发起开发实验。")
    path, config, digest = completed(input_id, "allocation-inputs")
    replay = ab.inputs(ab.rounds.load(config["round_id"]), SimpleNamespace(run_id=ctx_id))
    panels = {}
    for fold in DEV:
        p = v2_center._verified(path, f"signals/{fold}.parquet", config["files"][fold])
        panels[fold] = aligned(pd.read_parquet(p), replay.tapes(fold).frame)
    replay.rag = None
    _worker = replay, panels, {p: {} for p in DEV}, root, config, digest


def simulate(replay, fold, panel, cache, plan, offset, cost, run_id, base, *, events=False):
    tape = replay.tapes(fold)
    sessions = tape.sessions[offset:]
    strategy = replace(base, top_n=plan.count, rebalance_days=plan.period)
    policy = plan.policy if events or plan.policy != allocation_policy.Allocation() else None
    result = execution.simulate(
        tape.frame, panel[plan.source], sessions, tape.benchmark.loc[sessions], run_id=run_id,
        strategy=strategy, initial_cash=replay.cash, cost_multiplier=ab.study.COSTS[cost],
        base_cost_model=replay.cost, market_status=tape.status, roster=tape.roster, market_evidence=replay.evidence,
        capture_selection=False, market_cache=cache, allocation=policy, allocation_inputs=panel if policy else None,
        retain_rank=plan.retain, rotation_batches=plan.batches,
    )
    verification = _verify_ledger(result, sessions, initial_cash=replay.cash)
    audit = evidence.reconcile(result)
    return result, verification, audit


def measures(days, orders: pd.DataFrame, unknown: int) -> dict:
    stats = ab.curve_stats(days)
    r = days.net_return
    excess = stats["net_return"] - float((1 + days.baseline).prod() - 1)
    regimes = (r - days.baseline).groupby(days.regime).mean()
    dd = stats["drawdown"]
    return {k: stats[k] for k in ("net_return", "drawdown", "turnover", "fees", "trades")} | {
        "excess": excess, "regime_win": float((regimes > 0).mean()),
        "sharpe": float(np.sqrt(252) * r.mean() / max(1e-9, r.std())),
        "calmar": float(((1 + stats["net_return"]) ** (252 / len(r)) - 1) / max(1e-6, -dd)),
        "efficiency": -float(days.turnover.mean() + ((days.fees + days.modeled_slippage_paid) / days.equity).mean()),
        "execution": float(orders.status.eq("filled").mean()) if len(orders) else 0.,
        "valid": not unknown and stats["trades"] > 0, "unknown": unknown,
        "exposure": float((days.market_value / days.equity).mean()),
        "slippage": float(days.modeled_slippage_paid.sum())}


def _evaluate(plan, offset, cost, events=False):
    replay, panels, caches, root, config, digest = _worker
    base = replace(ab.study.BASE_PORTFOLIO, **{k: config["params"][k] for k in ab.study.PARAMS})
    name = f"{plan.id}_{offset:02d}_{cost}" + ("_events" if events else "")
    folds, daily, orders, files = {}, [], [], {}
    unknown = 0
    for fold in DEV:
        tape = replay.tapes(fold)
        result, checks, audit = simulate(replay, fold, panels[fold], caches[fold], plan, offset,
                                         cost, replay.run_id, base, events=events)
        m = result["metrics"]
        unknown += m["fills_with_unknown_market_status"]
        days = v2_stability._align_daily(result["daily"], tape.sessions, replay.cash, tape.benchmark)
        days["baseline"] = days.benchmark.pct_change(fill_method=None).fillna(0)
        days["regime"] = tape.regime.to_numpy()
        daily.append(days)
        orders.append(result["orders"])
        folds[fold] = {"checks": checks, "audit": audit, "metrics": m}
        folder = root / "backtests" / fold / name
        folder.mkdir(exist_ok=True, parents=True)
        for key in ("daily", "trades", "orders", "positions", "selection_daily", *evidence.TABLES, "allocation_events"):
            if key not in result:
                continue
            path = folder / f"{key}.parquet"
            _write_table(path, result[key])
            files[path.relative_to(root).as_posix()] = sha(path)
    scores = measures(pd.concat(daily, ignore_index=True), pd.concat(orders, ignore_index=True), unknown)
    row = {"id": plan.id, "offset": offset, "cost": cost, "name": name, **scores}
    report = root / "reports" / f"{name}.json"
    write_json(report, {**row, "input_sha256": digest, "folds": folds, "files": files, "plan": asdict(plan)})
    return {**row, "sha256": sha(report)}


def execute(ctx, pool, rows, tasks):
    todo = {(plan.id, offset, cost): (plan, offset, cost) for plan, offset, cost in tasks
            if (plan.id, offset, cost) not in rows}
    futures = {pool.submit(_evaluate, *args): key for key, args in todo.items()}
    for future in as_completed(futures):
        key = futures[future]
        try:
            rows[key] = future.result()
        except Exception as exc:
            for f in futures:
                f.cancel()
            raise RuntimeError(f"回放失败 {key}: {exc}") from exc
        if len(rows) % 10 == 0 or len(rows) == len(todo):
            print("verified", len(rows), key, flush=True)
            write_json(ctx.run_dir() / "status.json", {"status": "running", "verified": len(rows)})


def _baseline(ctx, pool, rows, config):
    _, development, digest = completed(config["development_id"], "trend-development")
    if digest != config["development_sha256"]:
        raise ValueError("开发输入与原始趋势报告不一致。")
    controls = [p for p in grid.grid() if p.id in ("B", "T0", "T2")]
    if config["params"]["top_n"] != 8 or config["params"]["rebalance_days"] != 12:
        controls = [replace(p, id="original_" + p.id, count=config["params"]["top_n"],
                            period=config["params"]["rebalance_days"]) for p in controls]
    execute(ctx, pool, rows, [(p, 0, c) for p in controls for c in ab.COSTS])
    for p in controls:
        name, mode = p.id, p.source
        for cost in ab.COSTS:
            expected = ab.study._objective(development["experiments"][mode][cost]["report"])
            if abs(rows[name, 0, cost]["net_return"] - expected) > 1e-10:
                raise ValueError(f"原开发账本收益无法复现 {name} {cost}")


def _screen(plans, rows):
    result = []
    for plan in plans:
        phases = [rows[plan.id, i, "double"] for i in range(plan.phases) if (plan.id, i, "double") in rows]
        if all(r["valid"] for r in phases):
            result.append(grid.summarize(plan, phases))
    return grid.rank(result, final=False)


def _study(ctx, pool, config):
    plans, rows = grid.grid(), {}
    _baseline(ctx, pool, rows, config)
    # All families get their full phase distribution before any shortlisting.
    execute(ctx, pool, rows, [(p, i, "double") for p in plans for i in range(p.phases)])
    first = _screen(plans, rows)
    by_id = {p.id: p for p in plans}
    representatives = {}
    for r in first:
        if r["group"] != "baseline":
            representatives.setdefault(r["group"], by_id[r["id"]])
    extra = grid.joint(list(representatives.values()))
    write_json(ctx.subdir("reports") / "shortlist.json", {"screen": first, "joint": [asdict(p) for p in extra]})
    execute(ctx, pool, rows, [(p, i, "double") for p in extra for i in range(p.phases)])
    plans += extra
    by_id = {p.id: p for p in plans}
    screen = _screen(plans, rows)
    finalists = [plans[0]] + [by_id[r["id"]] for r in screen if r["id"] != "B"][:grid.FINALISTS]
    execute(ctx, pool, rows, [(p, 0, "normal") for p in plans])
    finalists_rows = grid.rank([grid.summarize(p, [rows[p.id, i, "double"] for i in range(p.phases)],
                                             rows[p.id, 0, "normal"], final=True) for p in finalists], final=True)
    base = next(r for r in finalists_rows if r["id"] == "B")
    for r in finalists_rows:
        r["eligible"] &= r["median_return"] >= base["median_return"] and r["worst_return"] >= base["worst_return"]
    selected = next((r for r in finalists_rows if r["eligible"]), None)
    if not selected:
        raise ValueError("基准或候选未通过成交与多起点校验。")
    proof = pool.submit(_evaluate, by_id[selected["id"]], 0, "double", True).result()
    if abs(proof["net_return"] - selected["net_return"]) > 1e-10:
        raise ValueError("逐日决策账本与入选结果不同。")
    return {"baseline": base, "selected": selected, "leaderboard": finalists_rows, "proof": proof,
            "screen": screen, "experiments": [rows[k] for k in sorted(rows)], "trials": len(plans),
            "phase_count": sum(k[2] == "double" for k in rows), "policies": [asdict(p) for p in plans]}


def run(input_id: str, workers: int) -> str:
    if not 1 <= workers <= 12:
        raise ValueError("无效进程数。")
    _, config, digest = completed(input_id, "allocation-inputs")
    hashes = implementation()
    if config["code"] != hashes["allocation_inputs.py"]:
        raise ValueError("输入计算实现与封存版本不一致。")
    params = {"input_id": input_id, "input_sha256": digest, "weights": grid.WEIGHTS, "code": hashes,
              "grid": [asdict(p) for p in grid.grid()], "joint_limit": grid.MAX_JOINT, "finalists": grid.FINALISTS}
    ctx = ab.begin(ab.rounds.load(config["round_id"]), "allocation-study", params)
    print(ctx.run_id, flush=True)
    try:
        ctx.subdir("reports")
        with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                                 initargs=(input_id, ctx.run_id, ctx.run_dir(), hashes)) as pool:
            results = _study(ctx, pool, config)
        if implementation() != hashes:
            raise ValueError("运行期间组合代码变更，需重新验证。")
        report = ctx.subdir("reports") / "summary.json"
        write_json(report, {**config, **params, **results, "run_id": ctx.run_id, "research_only": True})
        write_json(ctx.run_dir() / "status.json", {"run_id": ctx.run_id, "status": "completed",
                                                   "report_sha256": sha(report)})
        print(results["selected"], flush=True)
        return ctx.run_id
    except Exception as error:
        write_json(ctx.run_dir() / "status.json", {"status": "failed", "message": str(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-id", required=True)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
