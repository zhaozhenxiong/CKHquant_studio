"""Replay two predeclared non-due position policies against the frozen four-batch accounts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import expert_replay, v2_center as center, v2_rebalance as rb
from .runner import write_json


METHODS = {"hold": {"rotation_batches": 4, "locked_band": 1.},
           "band": {"rotation_batches": 4, "locked_band": .02}}
LABELS = {"four": "四批轮动", "hold": "四批仅风控", "band": "四批容差 2 点"}


def cases():
    return [(name, offset, weight, cost) for cost in rb.ab.COSTS for weight in (5, 0)
            for offset in range(rb.PERIOD) for name in ("four", *METHODS)]


def reference(center_id: str):
    """Verify the frozen P7 source and pair each old four-batch ledger with its score identity."""
    view, digest = rb.joint.snapshot(center_id)
    old = view["rebalance"]
    record = rb.ab.rounds.load(view["round_id"])
    primary, main_sha = center._completed("rebalance", old["run_id"], record)
    sources = [primary]
    extra_sha = None
    if old["control"]:
        control, extra_sha = center._completed("rebalance-control", old["control"], record)
        if control["parent_id"] != primary["run_id"]:
            raise ValueError("四批成本对照来源不符。")
        sources.append(control)
    config = primary["settings"]
    record, prior, source = rb._reference(view, config["phase_id"])
    if config["methods"] != rb.METHODS or any(config[k] != v for k, v in source.items()):
        raise ValueError("历史调仓机制或评分来源不符。")
    rows = [row | {"run_id": report["run_id"]} for report in sources
            for row in report["experiments"] if row["method"] == "four"]
    controls = {(r["offset"], r["weight"], r["cost"]): r for r in rows}
    if len(controls) != len(rows) or set(controls) != {case[1:] for case in cases()}:
        raise ValueError("历史四批轮动账户不完整或重复。")
    scores = {(r["offset"], r["weight"]): r["report"]["folds"] for r in prior["experiments"]}
    for (offset, weight, _), row in controls.items():
        check_scores(row, scores[offset, weight])
    policy = {**source, "center_id": center_id, "center_sha256": digest, "methods": METHODS,
              "original_sha256": main_sha, "control_sha256": extra_sha, "anchor_offset": 0}
    return view, record, primary, controls, policy


def check_scores(row: dict, expected: dict) -> None:
    if any(row["report"]["folds"][f]["score_hash"] != expected[f]["score_hash"] for f in rb.ab.study.DEVELOPMENT):
        raise ValueError("各组必须使用同一起点的原始专家评分。")


def run(center_id: str, workers: int) -> str:
    _, record, _, controls, source = reference(center_id)
    config = {**source, "workers": workers, "code": {Path(p).name: expert_replay._sha(Path(p)) for p in
              (__file__, rb.__file__, rb.joint.__file__, rb.joint.grid.__file__,
               rb.joint.grid.execution.__file__, rb.ab.panel.__file__)}}
    ctx = rb.ab.begin(record, "v2-rotation-cost", config)
    print(ctx.run_id, flush=True)
    root = ctx.run_dir()
    jobs = [case for case in cases() if case[0] != "four" or case[1] == source["anchor_offset"]]
    rows = []

    def status(state, **kw):
        write_json(root / "status.json", {"status": state, "completed": len(rows), "planned": len(jobs), **kw})

    try:
        status("running")
        with ProcessPoolExecutor(max_workers=workers, initializer=rb.joint._worker,
                                 initargs=(ctx, record, source["experts"], source["score_sha256"])) as pool:
            tasks = [pool.submit(rb._trial, source["plan"], *case, options=METHODS.get(case[0])) for case in jobs]
            for future in as_completed(tasks):
                row = future.result()
                old = controls[row["offset"], row["weight"], row["cost"]]
                check_scores(row, old["report"]["folds"])
                if row["method"] == "four" and any(row[k] != old[k] for k in
                                                   ("curve", "trades", "fees", "slippage", "turnover")):
                    raise ValueError("原四批轮动账户无法复现。")
                rows.append(row)
                status("running")
        rows.sort(key=lambda r: (r["cost"], r["weight"], r["method"], r["offset"]))
        path = root / center.REPORT
        write_json(path, {"status": "completed", "run_id": ctx.run_id, "research_only": True,
                          "round_id": record["run_id"], "settings": config, "experiments": rows})
        status("completed", report_sha256=expert_replay._sha(path))
    except Exception as exc:
        status("failed", message=str(exc))
        raise
    return ctx.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--center-id", required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=2)
    run(**vars(parser.parse_args()))
