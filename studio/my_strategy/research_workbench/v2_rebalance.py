"""Paired, development-only comparison of P7 rebalance schedules in one cash account."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import monotonic

import pandas as pd

from . import expert_replay, v2_ablation as ab, v2_center as center, v2_joint as joint
from .runner import write_json
from .v2_stability import _align_daily


METHODS = {
    "base": {}, "split": {"entry_delay": 5}, "two": {"rotation_batches": 2},
    "four": {"rotation_batches": 4}, "hold12": {"retain_rank": 12}, "hold40": {"retain_rank": 40},
}
LABELS = {"base": "原 20 日调仓", "split": "分两次建仓", "two": "两批轮动",
          "four": "四批轮动", "hold12": "前 12 名保留", "hold40": "前 40 名保留"}
PERIOD = 20
PRIMARY = (5, "double")


def _trial(plan: dict, method: str, offset: int, weight: int, cost: str, *, options: dict | None = None) -> dict:
    ctx = joint._context
    engine = joint._engine
    source = engine.source
    replay = copy(source)

    def shifted(period):
        tape = source.tapes(period)
        sessions = tape.sessions[offset:]
        return replace(tape, sessions=sessions, benchmark=tape.benchmark.loc[sessions])

    replay.tapes = shifted
    replay.scores = lambda fold, knn, rag: engine.score_panel(fold, rag, False)
    mode = f"reb_{method}_{offset:02}_{weight:02}"
    params = plan | {"knn_weight_pct": 68, "rag_weight_pct": weight}
    result = joint.JointGrid(replay, **(options if options is not None else METHODS[method])).summary(
        ab.study.DEVELOPMENT, params, cost, archive=(ctx.run_dir(), mode))
    days = []
    for fold in ab.study.DEVELOPMENT:
        tape = source.tapes(fold)
        path = ctx.run_dir() / "backtests" / fold / mode / cost
        daily = pd.read_parquet(path / "daily.parquet")
        days.append(_align_daily(daily, tape.sessions, source.cash, tape.benchmark))
    full = pd.concat(days, ignore_index=True)
    stats = ab.curve_stats(full)
    if abs(stats["net_return"] - ab.study._objective(result)) > 1e-9:
        raise ValueError("分折与逐日净值不一致。")
    out = {**stats, "mode": mode, "method": method, "offset": offset, "weight": weight,
           "cost": cost, "report": result, "params": params,
           "invested": float((full.market_value / full.equity).mean()),
           "slippage": float(full.modeled_slippage_paid.sum())}
    write_json(ctx.run_dir() / "reports" / cost / (mode + ".json"), out)
    return out


def select(rows: list[dict]) -> str:
    """Predeclared choice among alternatives. Keep the original as a separate reference."""
    sample = [r for r in rows if (r["weight"], r["cost"]) == PRIMARY]
    expected = {(name, phase) for name in METHODS for phase in range(PERIOD)}
    if (len(sample) != len(expected) or {(r["method"], r["offset"]) for r in sample} != expected):
        raise ValueError("主对照必须覆盖全部调仓起点。")

    def key(method):
        returns = [r["net_return"] for r in sample if r["method"] == method]
        return median(returns), min(returns)

    return max((m for m in METHODS if m != "base"), key=key)


def trials(candidate: str | None = None):
    if candidate is None:
        return [(m, i, *PRIMARY) for i in range(PERIOD) for m in METHODS]
    return [(m, i, w, c) for w, c in [(0, "double"), (5, "normal"), (0, "normal")]
            for i in range(PERIOD) for m in ("base", candidate)]


def _reference(view: dict, phase_id: str) -> tuple[dict, dict, dict]:
    record = ab.rounds.load(view["round_id"])
    parent, joint_sha = center._completed("joint", view["sources"]["joint"], record)
    prior, phase_sha = center._completed("joint-phase", phase_id, record)
    config = parent["settings"]
    settings = prior["settings"]
    plan = joint.portfolios(view)[7]
    if (parent["winner"] != "joint_07_00" or config["plans"][7] != plan
            or plan["rebalance_days"] != PERIOD or plan["top_n"] != 8
            or config["experts"] != view["sources"]["experts"] or settings["plan"] != 7
            or settings["joint_id"] != parent["run_id"] or settings["weights"] != [0, 5]
            or settings.get("family", "joint") != "joint" or settings["period"] != PERIOD):
        raise ValueError("P7 来源、对照组或轮次不同。")
    provenance = {"phase_id": phase_id, "phase_sha256": phase_sha, "joint": parent["run_id"],
                  "joint_sha256": joint_sha, "plan": plan, "experts": config["experts"],
                  "score_sha256": config["score_sha256"]}
    return record, prior, provenance


def run(center_id: str, phase_id: str, workers: int) -> str:
    view, digest = joint.snapshot(center_id)
    record, prior, source = _reference(view, phase_id)
    controls = {(r["offset"], r["weight"]): r for r in prior["experiments"]}
    policy = {**source, "center_id": center_id, "center_sha256": digest, "methods": METHODS, "workers": workers,
              "rule": "5% double, max median net return across 20 offsets, then max worst return among alternatives",
              "controls": "base and selected schedule, normal 0/5 and double 0; compare to base before adoption",
              "code": {Path(p).name: expert_replay._sha(Path(p)) for p in
                       (__file__, joint.__file__, joint.grid.__file__, joint.grid.execution.__file__, ab.panel.__file__)}}
    ctx = ab.begin(record, "v2-rebalance", policy)
    print(ctx.run_id, flush=True)
    started = monotonic()
    root = ctx.run_dir()
    rows = []
    pick = None
    total = len(trials()) + len(trials("two"))

    def status(state, **kw):
        write_json(root / "status.json", {"run_id": ctx.run_id, "status": state, "completed": len(rows),
                   "planned": total, "candidate": pick, "seconds": round(monotonic()-started, 2), **kw})

    def collect(pool, cases):
        tasks = [pool.submit(_trial, source["plan"], *case) for case in cases]
        try:
            for future in as_completed(tasks):
                r = future.result()
                if r["method"] == "base" and r["cost"] == "double":
                    ref = controls[r["offset"], r["weight"]]
                    if any(r[k] != ref[k] for k in ("curve", "trades", "fees", "turnover")):
                        raise ValueError("基线与原 P7 同起点的账户不一致。")
                rows.append(r)
                print(len(rows), r["mode"], r["cost"], round(r["net_return"], 6), flush=True)
                status("running")
        except Exception:
            for task in tasks:
                task.cancel()
            raise

    try:
        status("running")
        with ProcessPoolExecutor(max_workers=workers, initializer=joint._worker,
                                 initargs=(ctx, record, source["experts"], source["score_sha256"])) as pool:
            collect(pool, trials())
            pick = select(rows)
            write_json(root / "reports/selection.json", {"candidate": pick, "rule": policy["rule"],
                       "primary": PRIMARY, "control_trials": trials(pick)})
            status("running")
            collect(pool, trials(pick))
        rows.sort(key=lambda r: (r["cost"], r["weight"], r["method"], r["offset"]))
        path = root / center.REPORT
        write_json(path, {"status": "completed", "run_id": ctx.run_id, "research_only": True,
                         "round_id": record["run_id"], "settings": policy, "experiments": rows, "candidate": pick})
        status("completed", report_sha256=expert_replay._sha(path))
        print(pick, flush=True)
    except Exception as exc:
        status("failed", message=str(exc))
        raise
    return ctx.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--center-id", required=True)
    parser.add_argument("--phase-id", required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=2)
    run(**vars(parser.parse_args()))
