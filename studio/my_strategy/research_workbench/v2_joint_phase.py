"""Stress the paired development leader across every rebalance phase, never tuning the phase."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy
from dataclasses import replace
from pathlib import Path

import pandas as pd

from my_strategy.core.run_context import stable_hash
from . import expert_replay, latent_api, v2_ablation as ab, v2_center as center, v2_joint as joint
from .runner import write_json
from .v2_stability import _align_daily


def pair(rows: list[dict], plans: list[dict]) -> list[dict]:
    """Freeze the winning plan, then compare its strongest positive RAG point against zero."""
    expected = {(i, w) for i in range(len(plans)) for w in ab.WEIGHTS}
    if (len(rows) != len(expected) or {(r["plan"], r["rag_pct"]) for r in rows} != expected
            or any(r["family"] != "joint" or r["cost"] != "double" or r["params"] !=
                   plans[r["plan"]] | {"knn_weight_pct": 68, "rag_weight_pct": r["rag_pct"]} for r in rows)):
        raise ValueError("缺少完整的双倍成本开发矩阵。")
    plan = joint.best(rows)["plan"]
    same = [r for r in rows if r["plan"] == plan]
    return [next(r for r in same if r["rag_pct"] == 0), joint.best([r for r in same if r["rag_pct"] > 0])]


def _trial(params, offset, original=False):
    """Delay the first decision in each fold, leaving capital in cash until then."""
    ctx = joint._context
    source = joint._engine.source
    replay = copy(source)

    def shifted(period):
        tape = source.tapes(period)
        sessions = tape.sessions[offset:]
        return replace(tape, sessions=sessions, benchmark=tape.benchmark.loc[sessions])

    replay.tapes = shifted
    replay.scores = lambda fold, knn, rag: joint._engine.score_panel(fold, rag, original)
    mode = f"phase_{offset:02}_{params['rag_weight_pct']:02}"
    result = joint.JointGrid(replay).summary(ab.study.DEVELOPMENT, params, "double", archive=(ctx.run_dir(), mode))
    days = []
    for fold in ab.study.DEVELOPMENT:
        tape = source.tapes(fold)
        path = ctx.run_dir() / "backtests" / fold / mode / "double"
        calendar = pd.read_parquet(path / "decision_sessions.parquet").signal_date
        planned = tape.sessions[offset:-1:params["rebalance_days"]]
        if not pd.DatetimeIndex(calendar).equals(planned):
            raise ValueError("调仓日期偏离预设起点。")
        daily = pd.read_parquet(path / "daily.parquet")
        days.append(_align_daily(daily, tape.sessions, source.cash, tape.benchmark))
    stats = ab.curve_stats(pd.concat(days, ignore_index=True))
    if abs(stats["net_return"] - ab.study._objective(result)) > 1e-9:
        raise ValueError("错峰收益与独立账户不一致。")
    return {**stats, "mode": mode, "offset": offset, "weight": params["rag_weight_pct"], "report": result}


def run(joint_id: str, workers: int, original: bool = False) -> str:
    root = latent_api._run_folder(joint_id)
    metadata = latent_api._read(expert_replay._file(root, "metadata.json"))
    config = metadata["config"]
    base, digest = joint.snapshot(config["center_id"])
    if (metadata["task"] != "v2-joint" or metadata["run_id"] != joint_id
            or stable_hash(config) != metadata["config_hash"]
            or config["center_sha256"] != digest or config["round_id"] != base["round_id"]
            or config["plans"] != joint.portfolios(base) or config["weights"] != list(ab.WEIGHTS)):
        raise ValueError("联合实验来源不一致。")
    record = ab.rounds.load(config["round_id"])
    if record["selection_sha256"] != config["frozen_selection"]:
        raise ValueError("轮次指纹变动。")
    names = [f"joint_{i:02}_{w:02}" for i in range(len(config["plans"])) for w in ab.WEIGHTS]
    paths = {m: expert_replay._file(root, f"reports/double/{m}.json") for m in names}
    rows = [latent_api._read(p) for p in paths.values()]
    selected = pair(rows, config["plans"])
    period = selected[0]["params"]["rebalance_days"]
    if original:
        references = []
        for row in selected:
            source = row["mode"].replace("joint_", "original_", 1)
            paths[source] = expert_replay._file(root, f"reports/double/{source}.json")
            ref = latent_api._read(paths[source])
            if ref["family"] != "original" or ref["cost"] != "double" or ref["params"] != row["params"]:
                raise ValueError("旧专家的对照参数不一致。")
            references.append(ref)
        selected = references
    policy = {"joint_id": joint_id, "plan": selected[0]["plan"], "period": period,
              "family": "original" if original else "joint",
              "input_sha256": {m: expert_replay._sha(path) for m, path in paths.items()},
              "code_sha256": expert_replay._sha(Path(__file__)), "costs": ["double"],
              "weights": [row["rag_pct"] for row in selected], "diagnostic_only": True,
              "description": "Each fold starts in cash. Compare best positive RAG versus zero at every offset."}
    ctx = ab.begin(record, "v2-joint-phase", policy)
    print(ctx.run_id, flush=True)
    status = ctx.run_dir() / "status.json"
    output = []
    try:
        with ProcessPoolExecutor(max_workers=workers, initializer=joint._worker,
                                 initargs=(ctx, record, config["experts"], config["score_sha256"])) as pool:
            jobs = [pool.submit(_trial, row["params"], i, original) for i in range(period) for row in selected]
            for future in as_completed(jobs):
                result = future.result()
                if result["offset"] == 0:
                    ref = next(r for r in selected if r["rag_pct"] == result["weight"])
                    if any(result[k] != ref[k] for k in ("curve", "net_return", "trades", "fees")):
                        raise ValueError("零偏移未能复现联合实验。")
                output.append(result)
                write_json(status, {"status": "running", "completed": len(output), "planned": len(jobs)})
                print(len(output), result["mode"], round(result["net_return"], 6), flush=True)
        path = ctx.run_dir() / center.REPORT
        output.sort(key=lambda r: (r["offset"], r["weight"]))
        write_json(path, {"status": "completed", "run_id": ctx.run_id, "settings": policy, "experiments": output})
        write_json(status, {"status": "completed", "report_sha256": expert_replay._sha(path)})
    except Exception as exc:
        write_json(status, {"status": "failed", "message": str(exc)})
        raise
    return ctx.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-id", required=True)
    parser.add_argument("--original", action="store_true", help="Run the identical phase pair using both original experts.")
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=2)
    run(**vars(parser.parse_args()))
