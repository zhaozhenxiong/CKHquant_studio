"""Compare close-based flexible exits on the production recipe's two development folds only."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.run_context import stable_hash
from my_strategy.latent_quant import execution, flexible, flexible_replay
from my_strategy.latent_quant.flexible import Flexible
from my_strategy.latent_quant.runner import _verify_ledger
from . import allocation_grid, allocation_study, expert_replay, latent_api, production_backtest
from . import v2_ablation as ab, v2_center, v2_stability
from .runner import _write_table, write_json


@dataclass(frozen=True)
class Trial:
    id: str
    period: int
    policy: Flexible | None


def _original_trials(period: int) -> list[Trial]:
    """The immutable first-generation search, needed to verify archived development results."""
    full = Flexible()
    prior = replace(full, cooldown=0)
    rank = replace(prior, prior_fraction=1.)
    severe = replace(rank, use_rank=False)
    simple = replace(severe, use_severe=False)
    arms = [None, replace(simple, weak_days=2), simple, severe, rank, prior, replace(prior, trend=True),
            replace(prior, adaptive=True), full]
    plans = [Trial(f"A{i}", period, p) for i, p in enumerate(arms)]
    controls = [replace(full, weak_score=v, severe_score=round(v - .05, 2)) for v in (.45, .50, .60)]
    controls += [replace(full, weak_rank=v, severe_rank=round(v + .20, 2)) for v in (.20, .40)]
    for key, values in (("weak_days", (2, 4)), ("limit", (1, 3)), ("cooldown", (5,)), ("gap", (.05, .15))):
        controls.extend(replace(full, **{key: v}) for v in values)
    plans.extend(Trial(f"S{i:02d}", period, policy) for i, policy in enumerate(controls, 1))
    plans.extend(Trial(f"P{n}", n, full) for n in (5, 8, 12, 15) if n != period)
    return plans


def trials(period: int) -> list[Trial]:
    """Predeclare all stages, including a bounded joint set, before opening development data."""
    plans = _original_trials(period)
    extra = [
        Flexible(weak_score=.40, severe_score=.35), Flexible(weak_score=.65, severe_score=.60),
        Flexible(weak_rank=.50, severe_rank=.60), Flexible(weak_rank=.60, severe_rank=.60),
        Flexible(weak_days=5), Flexible(severe_days=3), Flexible(gap=.20),
        Flexible(trend=True), Flexible(adaptive=True),
        *(Flexible(min_hold=n) for n in (3, 5, 8)), *(Flexible(cooldown=n) for n in (2, 10)),
    ]
    plans.extend(Trial(f"S{i:02d}", period, policy) for i, policy in enumerate(extra, 13))
    plans.extend(Trial(f"P{n}", n, Flexible()) for n in (10, 20) if n != period)
    # Explicit pairs isolate confirmation vs. replacement limits and turnover controls.
    joint = [Flexible(weak_days=2, limit=1), Flexible(weak_days=2, trend=True),
             Flexible(limit=1, gap=.15), Flexible(min_hold=5, cooldown=5)]
    plans.extend(Trial(f"J{i:02d}", period, policy) for i, policy in enumerate(joint, 1))
    return plans


def _implementation() -> dict:
    modules = (execution, flexible, flexible_replay, ab, ab.study, ab.panel, allocation_grid, allocation_study,
               v2_stability)
    return {p.name: expert_replay._sha(p) for p in (Path(__file__), *(Path(m.__file__) for m in modules))}


def _model(model_id: str | None) -> tuple[dict, dict]:
    live = production_backtest.current_model(selection="production", model_id=model_id)
    package = live.get("package_id") or (live.get("production_model") or {}).get("model_id")
    if not package or not live.get("round_id"):
        raise ValueError("需要已归档的全量 RAG 策略包。")
    record = ab.rounds.load(live["round_id"])
    selected = ab.rounds.selected_source(record)
    if (live["model_version"] != record["selection_sha256"] or ab.rounds.rotation_options(selected)
            or record["comparison_cost"] != "double"):
        raise ValueError("正式策略与冻结配方不一致，或当前调仓批次不支持复验。")
    return record, {"model_id": live["model_id"], "package_id": package, "round_id": record["run_id"]}


def _init(run_id: str, record: dict, code: dict) -> None:
    global _worker
    if _implementation() != code:
        raise ValueError("调仓实现发生变化，请重新发起复验。")
    source = ab.rounds.selected_source(record)
    identity, root, report, config = ab.rounds._source(source["source_run_id"], source["rag_panel_run_id"],
                                                      source["mode"])
    if any(source.get(k) != v for k, v in ab.rounds._source_receipt(identity, root, report).items()):
        raise ValueError("开发输入与冻结来源不一致。")
    # Read only rows within the development dates. Hash the complete immutable file first.
    path = v2_center._verified(latent_api._run_folder(source["rag_panel_run_id"]), ab.panel.SCORES,
                               source["scores_sha256"])
    end = pd.Timestamp(identity["windows"][ab.study.DEVELOPMENT[-1]]["end"])
    scores = ab.panel._validated_scores(pd.read_parquet(path, filters=[("date", "<=", end)]))
    replay = ab.study.Replay(identity, root, report, config, scores, run_id)
    if stable_hash(sorted(replay.roster.index)) != record["universe_sha256"]:
        raise ValueError("开发股票池与正式模型不一致。")
    params = source["params"]
    inputs = {}
    for fold in ab.study.DEVELOPMENT:
        tape = replay.tapes(fold)
        if identity["windows"][fold]["fit_end"] >= tape.sessions[0].date().isoformat():
            raise ValueError("开发折预测的标签时间未早于评分日。")
        signal = replay.scores(fold, params["knn_weight_pct"], params["rag_weight_pct"])
        inputs[fold] = tape, signal, {}
    _worker = replay, inputs, record, latent_api._run_folder(run_id)


def _anchor(record: dict, fold: str, result: dict) -> None:
    """Reconcile the unmodified double-cost anchor against the actual frozen simulator ledgers."""
    selected = record["selected"]
    files = {f["path"]: f["sha256"] for f in selected["development_artifacts"]}
    root = latent_api._run_folder(record["run_id"])
    for key, columns in {
        "daily": ["date", "cash", "equity", "fees", "turnover", "modeled_slippage_paid"],
        "orders": ["signal_date", "date", "stock", "status", "filled_shares", "reason"],
        "trades": ["date", "symbol", "action", "shares", "price", "fee", "cash_flow"],
    }.items():
        name = f"backtests/{fold}/candidate-{selected['entrypoint']}/double/{key}.parquet"
        expected = pd.read_parquet(v2_center._verified(root, name, files[name]), columns=columns)
        pd.testing.assert_frame_equal(expected.reset_index(drop=True), result[key][columns].reset_index(drop=True),
                                      check_dtype=False, rtol=0, atol=1e-7)


def _outcomes(events, result, dates, market, samples, details=None):
    """Post-trade diagnostics only. No horizon can cross a development fold boundary."""
    trades = {(t.signal_date, t.symbol): t for t in result["trades"].itertuples()}
    orders = {(t.signal_date, t.stock): t for t in result["orders"].itertuples()} if details is not None else {}
    locations = {d.date().isoformat(): i for i, d in enumerate(dates)}
    for action in events.itertuples():
        sale = trades.get((action.date, action.stock))
        buy = trades.get((action.date, action.replacement))
        if details is not None:
            order = orders.get((action.date, action.stock))
            target = orders.get((action.date, action.replacement))
            item = dict(date=action.date, stock=action.stock,
                        replacement=None if pd.isna(action.replacement) else action.replacement,
                        reason=action.reason, sale=order.status if order else None,
                        buy=target.status if target else None, settlement=order.date if order else None,
                        outcomes={})
            details.append(item)
        if not sale or sale.position_after != 0 or sale.action != "SELL":
            continue
        for horizon, observations in samples.items():
            end = locations[sale.date] + horizon - 1
            if end >= len(dates):
                continue
            marks = market[dates[end]][1]
            if action.stock not in marks or buy and buy.symbol not in marks:
                observations.append(None)
                continue
            original = marks[action.stock].price / sale.price - 1
            replacement = marks[buy.symbol].price / buy.price - 1 if buy else 0.
            observations.append((replacement-original, original > 0))
            if details is not None:
                item["outcomes"][str(horizon)] = replacement - original


def _evaluate(plan: Trial, offset: int, cost: str) -> dict:
    replay, inputs, record, root = _worker
    strategy = replace(execution.Strategy(**record["selected"]["portfolio"]), rebalance_days=plan.period)
    name = f"{plan.id}_{offset:02d}_{cost}"
    days, orders, files, checks = [], [], {}, {}
    unknown = exits = replacements = completed = 0
    samples = {n: [] for n in (1, 3, 5, 10, 20)}
    details = [] if not offset and cost == "double" else None
    for fold, (tape, signal, cache) in inputs.items():
        dates = tape.sessions[offset:]
        result = flexible_replay.simulate(
            tape.frame, signal, dates, tape.benchmark.loc[dates], run_id=replay.run_id, strategy=strategy,
            initial_cash=replay.cash, cost_multiplier=ab.study.COSTS[cost], base_cost_model=replay.cost,
            market_status=tape.status, roster=tape.roster, market_evidence=replay.evidence,
            market_cache=cache, flexible=plan.policy)
        verification = _verify_ledger(result, dates, initial_cash=replay.cash)
        if plan.id == "A0" and offset == 0 and cost == "double":
            _anchor(record, fold, result)
            verification["frozen_ledger"] = True
        checks[fold] = {"verification": verification, "metrics": result["metrics"]}
        unknown += result["metrics"]["fills_with_unknown_market_status"]
        day = v2_stability._align_daily(result["daily"], tape.sessions, replay.cash, tape.benchmark)
        day["baseline"] = day.benchmark.pct_change(fill_method=None).fillna(0.)
        day["regime"] = tape.regime.to_numpy()
        days.append(day)
        orders.append(result["orders"])
        events = result["flexible_events"]
        active = events.loc[events["exit"].eq(True) & events["regular"].eq(False)]
        _outcomes(active, result, dates, cache["inputs"][3], samples, details)
        exits += len(active)
        replacements += int(active.replacement.notna().sum())
        sold = result["trades"].loc[lambda t: t.action.eq("SELL") & t.position_after.eq(0)]
        completed += len(active.merge(sold, left_on=["date", "stock"], right_on=["signal_date", "symbol"],
                                      validate="one_to_one"))
        folder = root / "backtests" / fold / name
        folder.mkdir(parents=True, exist_ok=True)
        for key in ("daily", "positions", "trades", "orders", "flexible_events"):
            path = folder / f"{key}.parquet"
            _write_table(path, result[key])
            files[path.relative_to(root).as_posix()] = expert_replay._sha(path)
    daily = pd.concat(days, ignore_index=True)
    metrics = allocation_study.measures(daily, pd.concat(orders, ignore_index=True), unknown)
    horizons = []
    for horizon, observations in samples.items():
        valid = [v for v in observations if v is not None]
        horizons.append(dict(days=horizon, count=len(valid), missing=len(observations)-len(valid),
                             immature=completed-len(observations),
                             mean_excess=float(np.mean([v[0] for v in valid])) if valid else None,
                             improved=int(sum(v[0] > 0 for v in valid)),
                             rebound_rate=float(np.mean([v[1] for v in valid])) if valid else None))
    row = {"id": plan.id, "offset": offset, "cost": cost, "exit_requests": exits, "exits": completed, "horizons": horizons,
           "replacement_requests": replacements, "annual_turnover": metrics["turnover"] * 252, **metrics}
    if details is not None:
        row["start"], row["end"] = daily.date.iloc[0], daily.date.iloc[-1]
        row["regimes"] = {key: {"sessions": len(group), "net_return": float((1 + group.net_return).prod() - 1)}
                          for key, group in daily.groupby("regime")}
    receipt = root / "reports" / f"{name}.json"
    write_json(receipt, {**row, "policy": asdict(plan), "checks": checks, "files": files, "events": details})
    return {**row, "sha256": expert_replay._sha(receipt)}


def _keys(plan: Trial):
    return [(plan.id, i, "double") for i in range(plan.period)] + [(plan.id, 0, "normal")]


def _rank(period: int, experiments: list[dict], *, original: bool = False) -> dict:
    """Require every phase and keep changed anchors or four-day controls diagnostic only."""
    rows = {(r["id"], r["offset"], r["cost"]): r for r in experiments}
    plans = _original_trials(period) if original else trials(period)
    if len(rows) != len(experiments) or set(rows) != {k for plan in plans for k in _keys(plan)}:
        raise ValueError("调仓对照缺少试验、费用或起点，或存在重复记录。")
    scores = []
    for plan in plans:
        *phases, normal = [rows[key] for key in _keys(plan)]
        returns = np.array([r["net_return"] for r in phases])
        middle, worst = float(np.median(returns)), float(returns.min())
        metrics = {k: float(np.median([r[k] for r in phases])) for k in allocation_grid.WEIGHTS if k != "stability"}
        first = phases[0]
        scores.append({
            **asdict(plan), **metrics, "phases": len(phases), "median_return": middle, "worst_return": worst,
            "stability": worst - float(returns.std()), "net_return": first["net_return"],
            "normal_return": normal["net_return"], "default_drawdown": first["drawdown"],
            "worst_drawdown": min(r["drawdown"] for r in phases), "exits": first["exits"],
            "turnover": first["turnover"], "annual_turnover": first["annual_turnover"],
            "valid": all(r["valid"] for r in [*phases, normal]),
        })
    ranked = allocation_grid.rank(scores, final=True)
    baseline = next(r for r in ranked if r["id"] == "A0")
    if not baseline["valid"]:
        raise ValueError("基线成交或费用验证未通过。")
    for row in ranked:
        policy = row["policy"]
        row["eligible"] = bool(policy and row["valid"] and row["exits"] and row["period"] == period
                               and policy["weak_days"] <= 3 and policy["severe_days"] == 2
                               and row["score"] > baseline["score"]
                               and all(row[k] >= baseline[k] for k in (
                                   "net_return", "normal_return", "median_return", "worst_return",
                                   "drawdown", "default_drawdown")))
    selected = next((r for r in ranked if r["eligible"]), None)
    return {"eligible": selected is not None, "selected": selected, "baseline": baseline, "leaderboard": ranked}


def run(model_id: str | None = None, workers: int = 3) -> str:
    """Run all immutable research arms in an isolated RunContext without moving a production pointer."""
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("并发数必须为 1 至 8。")
    record, model = _model(model_id)
    period = record["selected"]["portfolio"]["rebalance_days"]
    plans = trials(period)
    config = {**model, "period": period, "code": _implementation(), "trials": [asdict(p) for p in plans],
              "weights": allocation_grid.WEIGHTS, "recipe": record["selected"]["params"],
              "portfolio": record["selected"]["portfolio"], "expense_model": record["expense_model"],
              "initial_cash": record["initial_cash"], "selected_source": ab.rounds.selected_source(record),
              "frozen_selection": record["selection_sha256"], "periods": list(ab.study.DEVELOPMENT)}
    ctx = ab.begin(record, "flexible-study", config)
    status = ctx.run_dir() / "status.json"
    total = sum(len(_keys(p)) for p in plans)
    rows = {}
    print(ctx.run_id, flush=True)
    try:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                                 initargs=(ctx.run_id, record, config["code"])) as pool:
            for stage, batch in (("ablation", plans[:9]), ("sensitivity", plans[9:-4]), ("joint", plans[-4:])):
                write_json(status, {"status": "running", "stage": stage, "verified": len(rows), "total": total})
                jobs = {pool.submit(_evaluate, p, key[1], key[2]): key for p in batch for key in _keys(p)}
                for future in as_completed(jobs):
                    key = jobs[future]
                    try:
                        rows[key] = future.result()
                    except Exception as exc:
                        for job in jobs:
                            job.cancel()
                        raise RuntimeError(f"调仓复验失败 {key} {exc}") from exc
                    if len(rows) % 20 == 0:
                        write_json(status, {"status": "running", "stage": stage, "verified": len(rows), "total": total})
        if config["code"] != _implementation():
            raise ValueError("调仓代码发生变化，未发布当前研究。")
        results = [rows[k] for k in sorted(rows)]
        summary = ctx.subdir("reports") / "summary.json"
        write_json(summary, {**config, **_rank(period, results), "experiments": results,
                             "run_id": ctx.run_id, "research_only": True})
        write_json(status, {"status": "completed", "run_id": ctx.run_id, "verified": total,
                            "report_sha256": expert_replay._sha(summary)})
        return ctx.run_id
    except Exception as exc:
        write_json(status, {"status": "failed", "run_id": ctx.run_id, "message": str(exc), "verified": len(rows)})
        raise


def _summary(run_id: str, *, archive: bool = False) -> dict:
    """Reconstruct the complete search. Old implementations may only be displayed as archives."""
    root = latent_api._run_folder(run_id)
    status = latent_api._read(root / "status.json")
    if status.get("status") != "completed" or status.get("run_id") != run_id:
        raise ValueError("调仓实验尚未完成。")
    data = latent_api._read(v2_center._verified(root, "reports/summary.json", status["report_sha256"]))
    original = archive and data["trials"] == [asdict(p) for p in _original_trials(data["period"])]
    schedule = _original_trials(data["period"]) if original else trials(data["period"])
    if (data["run_id"] != run_id or (not archive and data["code"] != _implementation())
            or data["research_only"] is not True
            or data["periods"] != list(ab.study.DEVELOPMENT) or data["weights"] != allocation_grid.WEIGHTS
            or data["trials"] != [asdict(p) for p in schedule]
            or any(data[k] != v for k, v in _rank(data["period"], data["experiments"], original=original).items())):
        raise ValueError("调仓实现或开发复验摘要不一致。")
    return data


def report(run_id: str) -> dict:
    """Check implementation, complete schedule, reconstructed ranking, receipts and underlying ledgers."""
    root = latent_api._run_folder(run_id)
    data = _summary(run_id)
    for row in data["experiments"]:
        name = f"{row['id']}_{row['offset']:02d}_{row['cost']}"
        receipt = latent_api._read(v2_center._verified(root, f"reports/{name}.json", row["sha256"]))
        files = {f"backtests/{fold}/{name}/{key}.parquet" for fold in ab.study.DEVELOPMENT
                 for key in ("daily", "orders", "trades", "positions", "flexible_events")}
        if (set(receipt["files"]) != files or set(receipt["checks"]) != set(ab.study.DEVELOPMENT)
                or receipt["policy"] != next(p for p in data["trials"] if p["id"] == row["id"])
                or any(receipt[k] != v for k, v in row.items() if k != "sha256")
                or any(not all(c["verification"].get(name) is True for name in
                               ("cash_verified", "equity_verified", "next_session_verified"))
                       for c in receipt["checks"].values())
                or any(c["verification"].get("frozen_ledger") is not True for c in receipt["checks"].values()
                       if name == "A0_00_double")):
            raise ValueError("调仓试验与逐折对照记录不一致。")
        for path, digest in receipt["files"].items():
            v2_center._verified(root, path, digest)
    return data


def dashboard(model_id: str, package_id: str | None = None) -> dict:
    """Read only the bound development comparison for the requested model and package."""
    from .flexible_analysis import overview
    return overview(model_id, package_id)


def verified(run_id: str, *, model_id: str, package_id: str, policy: Flexible, period: int) -> bool:
    try:
        data = report(run_id)
        return bool(data["eligible"] and data["model_id"] == model_id and data["package_id"] == package_id
                    and data["selected"]["period"] == period and data["selected"]["policy"] == asdict(policy))
    except (ValueError, KeyError, TypeError, OSError, latent_api.RouteError):
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", help="已冻结的模型编号，默认使用当前正式模型。")
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
