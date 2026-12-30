"""Independent development-only rotation comparisons. No strategy activation or alias writes."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from functools import partial
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median

import pandas as pd

from my_strategy.core.paths import ARTIFACT_ROOT
from my_strategy.core.run_context import stable_hash
from my_strategy.latent_quant import execution, flexible_replay
from my_strategy.latent_quant.flexible import Flexible
from . import expert_replay, flexible_study, latent_api, v2_ablation as ab
from .evidence_build import _lock
from .runner import write_json

HOME = ARTIFACT_ROOT / "rotation_lab"


@dataclass(frozen=True)
class Arm:
    id: str
    label: str
    policy: Flexible | None = Flexible()
    cut: float = 1.
    paired_only: bool = False
    budget_bps: float | None = None


def arms() -> list[Arm]:
    """Change one mechanism at a time relative to the full A8 rule."""
    return [
        Arm("A0", "定期调仓", None),
        Arm("A8", "原规则 · 首次全退"),
        Arm("weak2", "一般走弱两日", Flexible(weak_days=2)),
        Arm("severe3", "严重走弱三日", Flexible(severe_days=3)),
        Arm("trim30", "首次减仓 30%，持续走弱再退出", cut=.3),
        Arm("trim50", "首次减仓 50%，持续走弱再退出", cut=.5),
        Arm("hold", "无合格替代时继续持有", paired_only=True),
        *(Arm(code, f"替换分差至少 {gap:.2f}", Flexible(gap=gap))
          for code, gap in (("S11", .05), ("S12", .15), ("S19", .20), ("gap55", .55))),
        Arm("leaders", "前日全池前 1% 才能替换", Flexible(prior_fraction=.01)),
        Arm("breadth", "上涨占比低于 40% 时改为两日确认", Flexible(adaptive=True)),
        Arm("cool", "退出冷却期八日", Flexible(cooldown=8)),
        Arm("minimum", "至少持有五日", Flexible(min_hold=5)),
        Arm("budget", "临时调仓单日费用及滑点预算 2 个基点", budget_bps=2.),
    ]


def _private(module):
    """Load an isolated namespace for the same source, without patching imported production modules."""
    spec = spec_from_file_location(module.__name__, module.__file__)
    private = module_from_spec(spec)
    spec.loader.exec_module(private)
    return private


def _decide(arm, policy, day, ranked, current, marks, broker, strategy, exposure, regular,
            previous, sold, restricted, cache=None, *, universe=None):
    """Change close intentions only. All next-open constraints and broker fills stay frozen."""
    state, targets, pending = flexible_replay.decide(
        policy, day, ranked, current, marks, broker, strategy, exposure, regular, previous,
        sold, restricted, cache, universe=universe)
    if regular or not state["actions"]:
        return state, targets, pending
    equity = broker.equity({s: marks[s].price for s, qty in broker.positions.items() if qty})
    held = {s: qty * marks[s].price / equity for s, qty in broker.positions.items() if qty}
    if arm.budget_bps is not None:
        # Score gaps are not returns. Bound estimated explicit costs by close equity instead.
        estimated = 0.
        for intent in pending:
            value = intent.requested_shares * intent.mark.price
            if value:
                estimated += broker.cost_model.fees(intent.side, value) + broker.cost_model.slippage * value
        if estimated * 10000 > arm.budget_bps * equity:
            state["actions"] = []
            state["vacancies"] = [a for a in state["vacancies"] if a["refill"]]
            return state, held, []
    if not arm.paired_only and arm.cut == 1.:
        return state, targets, pending
    # First trim leaves cash. A rejected sale is not evidence of a completed first step.
    prior = (previous or {}).get("trim_shares", {})
    state["trim_shares"] = {}
    removed = set()
    for item in state["actions"]:
        if item["refill"]:
            continue
        stock = item["stock"]
        if arm.paired_only and not item["replacement"]:
            targets[stock] = held[stock]
            removed.add(stock)
        elif arm.cut < 1.:
            qty = broker.shares(stock)
            state["trim_shares"][stock] = prior.get(stock, qty)
            if stock in prior and qty < prior[stock]:
                continue
            lot = execution._lot_quantity(int(qty * arm.cut), marks[stock].board, "SELL", qty)
            if stock in prior and lot == 0:
                # A position below a partial trading lot must confirm again before full exit.
                continue
            targets[stock] = held[stock] * (qty - lot) / qty
            targets.pop(item["replacement"], None)
            # A trim never creates an exit request or an empty slot, even on a full trim fill.
            removed.add(stock)
            health = next(row for row in state["health"] if row["stock"] == stock)
            health.update(status="trim" if lot else "watch", reason=health["reason"] +
                          (f"，首次计划减仓 {lot} 股" if lot else "，不足部分卖出单位，次日复核"))
    state["exits"] = [s for s in state["exits"] if s not in removed]
    state["actions"] = [a for a in state["actions"] if a["stock"] not in removed]
    state["vacancies"] = [v for v in state["vacancies"] if v["stock"] not in removed]
    orders = execution._plan(ranked, current, marks, broker, day, strategy, targets=targets)
    return state, targets, [o for o in orders if o.stock not in restricted]


def _fingerprints(result: dict) -> dict:
    """Order sequence, rejections and realized fills matter even when performance is identical."""
    frames = {
        "signals": result["flexible_events"][["date", "stock", "status", "regular", "exit", "replacement"]],
        "orders": result["orders"].drop(columns=["run_id"]),
        "trades": result["trades"].drop(columns=["run_id"]),
    }
    return {k: sha256(pd.util.hash_pandas_object(v, index=False).values.tobytes()).hexdigest()
            for k, v in frames.items()}


def _evaluate(study, engine, arm, period, offset, cost):
    signatures = []
    engine.decide = partial(_decide, arm)
    def capture(*args, **kwargs):
        result = flexible_replay_simulate(*args, **kwargs)
        signatures.append(_fingerprints(result))
        return result
    flexible_replay_simulate = engine.simulate
    engine.simulate = capture
    try:
        row = study._evaluate(study.Trial(arm.id, period, arm.policy), offset, cost)
    finally:
        engine.simulate = flexible_replay_simulate
    if len(signatures) != len(ab.study.DEVELOPMENT):
        raise ValueError("缺少独立开发折的委托与成交证据。")
    return {**row, "fingerprints": signatures}


def _profiles(rows, trials, period):
    results = []
    seen = {}
    for arm in trials:
        sample = [row for row in rows if row["id"] == arm.id]
        if [(v["cost"], v["offset"]) for v in sample] != [
                *(("double", i) for i in range(period)), ("normal", 0)]:
            raise ValueError("起点或成本复验不完整。")
        history = [fold for row in sample for fold in row["fingerprints"]]
        identity = stable_hash([(r["orders"], r["trades"]) for r in history])
        signals = stable_hash([r["signals"] for r in history])
        first, normal = sample[0], sample[-1]
        same, original = seen.get(identity, (None, None))
        seen.setdefault(identity, (arm.id, signals))
        results.append(dict(id=arm.id, label=arm.label, valid=all(r["valid"] for r in sample),
                            net_return=first["net_return"], normal_return=normal["net_return"],
                            median_return=median(r["net_return"] for r in sample[:-1]),
                            drawdown=first["drawdown"], turnover=first["turnover"], exits=first["exits"],
                            same_as=same, signals_match=signals == original if same else None))
    return results, len(seen)


def _index(model_id: str, package_id: str) -> Path:
    return HOME / (stable_hash([model_id, package_id]) + ".json")


def overview(model_id: str, package_id: str) -> dict:
    """Read only the exact model/package diagnostics and verify the compact result."""
    try:
        receipt = latent_api._read(_index(model_id, package_id))
        if not receipt:
            return {"status": "pending"}
        run_id = receipt["run_id"]
        root = latent_api._run_folder(run_id)
        path = root / "reports" / "summary.json"
        if (receipt["status"] != "completed" or receipt != latent_api._read(root / "status.json")
                or receipt["report_sha256"] != expert_replay._sha(path)):
            return {"status": "unverified"}
        report = latent_api._read(path)
        if (report["model_id"] != model_id or report["package_id"] != package_id
                or report["run_id"] != run_id or report["research_only"] is not True):
            return {"status": "unverified"}
        return {"status": "ready", **{k: report[k] for k in ("run_id", "period", "profiles", "unique", "experiments")}}
    except (OSError, ValueError, KeyError, TypeError, latent_api.RouteError):
        return {"status": "unverified"}


def run(model_id: str | None = None) -> dict:
    """Reproduce the sealed double-cost baseline first, then compare fixed development rules."""
    record, model = flexible_study._model(model_id)
    period = record["selected"]["portfolio"]["rebalance_days"]
    trials = arms()
    config = dict(model, period=period, trials=[asdict(t) for t in trials],
                  portfolio=record["selected"]["portfolio"], initial_cash=record["initial_cash"],
                  expense_model=record["expense_model"], selected_source=ab.rounds.selected_source(record),
                  code=flexible_study._implementation(), lab_sha256=expert_replay._sha(Path(__file__)),
                  execution_evidence=execution.execution_evidence_identity())
    ctx = ab.begin(record, "rotation-lab", config)
    status = ctx.run_dir() / "status.json"
    print(ctx.run_id, flush=True)
    progress = dict(run_id=ctx.run_id, status="running", verified=0, total=len(trials) * (period + 1))
    write_json(status, progress)
    rows = []
    try:
        study, engine = _private(flexible_study), _private(flexible_replay)
        study.flexible_replay = engine
        study._init(ctx.run_id, record, config["code"])
        for arm in trials:
            for _, offset, cost in study._keys(study.Trial(arm.id, period, arm.policy)):
                row = _evaluate(study, engine, arm, period, offset, cost)
                if not rows and not row["valid"]:
                    raise ValueError("定期调仓基线无法核验。")
                rows.append(row)
            write_json(status, {**progress, "verified": len(rows), "last": arm.id})
        if (config["code"] != flexible_study._implementation()
                or config["lab_sha256"] != expert_replay._sha(Path(__file__))
                or config["execution_evidence"] != execution.execution_evidence_identity()):
            raise ValueError("实验代码或成交证据发生变化，未发布。")
        profiles, unique = _profiles(rows, trials, period)
        full = ctx.subdir("reports") / "experiments.json"
        write_json(full, {"experiments": rows, **config})
        report = dict(model, run_id=ctx.run_id, research_only=True, period=period,
                      experiments=len(rows), profiles=profiles, unique=unique,
                      experiments_sha256=expert_replay._sha(full))
        summary = ctx.subdir("reports") / "summary.json"
        write_json(summary, report)
        receipt = dict(run_id=ctx.run_id, status="completed", report_sha256=expert_replay._sha(summary))
        write_json(status, receipt)
        index = _index(model["model_id"], model["package_id"])
        HOME.mkdir(parents=True, exist_ok=True)
        with _lock(HOME / "receipt.lock"):
            if latent_api._read(index).get("run_id", "") < ctx.run_id:
                write_json(index, receipt)
        return report
    except Exception as exc:
        write_json(status, dict(run_id=ctx.run_id, status="failed", verified=len(rows), reason=str(exc)))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", help="已冻结的全量 RAG 模型，默认当前模拟账户模型。")
    result = run(parser.parse_args().model_id)
    print("已完成", result["experiments"], "组实验，独立委托与成交路径", result["unique"], "组。")
    for profile in result["profiles"]:
        print(profile["label"], "双倍成本", format(profile["net_return"], ".2%"),
              "多起点中位数", format(profile["median_return"], ".2%"), "同路径", profile["same_as"] or "—")
