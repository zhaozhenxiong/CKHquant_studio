"""Cross the original KNN and rolling multimodal scores with frozen RAG/portfolio choices."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from time import monotonic

import pandas as pd
import pyarrow as pa

from my_strategy.core.run_context import stable_hash
from . import expert_replay, latent_api, v2_ablation as ab, v2_center as center, v2_fusion as fusion
from . import v2_stability_grid as grid
from .runner import write_json


class JointGrid(grid.DevelopmentGrid):
    """Use the same broker and cash constraints in both cost scenarios."""
    allowed_costs = ab.COSTS


def portfolios(view: dict) -> list[dict]:
    """Reproduce the old point and the eight previously sampled portfolios before looking at returns."""
    names = ["fixed_0", *(f"grid_{i:02}" for i in range(1, 9))]
    models = {r["mode"]: r for r in view["experiments"] if r["cost"] == "double"}
    plans = [{key: models[name]["portfolio"][key] for key in grid.stability.GRID} for name in names]
    sampled = [{key: p[key] for key in grid.stability.GRID} for p in grid.sample_grid(8, 42)]
    if plans[1:] != sampled or len({stable_hash(p) for p in plans}) != len(plans):
        raise ValueError("历史组合或抽样顺序不同，不能配对。")
    return plans


def align(original: pd.DataFrame, upgrade: pd.DataFrame) -> pd.DataFrame:
    """Keep the frozen online KNN, replacing just the second score on identical keys."""
    keys = ["date", "stock"]
    merged = original.join(upgrade.set_index(keys)[["knn_v1", "multi_v2"]], on=keys, validate="one_to_one")
    active = merged.knn_rank.notna()
    if (len(upgrade) != int(active.sum()) or not merged.knn_rank.equals(merged.knn_v1)
            or not merged.multi_v2[active].between(0, 1, inclusive="right").all()
            or merged.multi_v2[~active].notna().any()):
        raise ValueError("原 KNN、滚动多模态与开发股票日未完全对齐。")
    return original.assign(multimodal_rank=merged.multi_v2.astype(float))


def _worker(ctx, record, expert_id, digest):
    global _engine, _context
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    _context = ctx
    source = ab.inputs(record, ctx)
    path, report, sha = fusion._source(expert_id, "scores")
    if sha != digest or report["config"]["selection"] != record["selection_sha256"]:
        raise ValueError("滚动专家来源已变化。")
    upgraded = {}
    for fold in ab.study.DEVELOPMENT:
        tape = source.tapes(fold)
        columns = ["date", "stock", "knn_v1", "multi_v2"]
        scores = pd.read_parquet(path, columns=columns, filters=[("fold", "=", fold)])
        upgraded[fold] = align(tape.scores, scores)

    @lru_cache(maxsize=32)
    def scores_for(fold, weight, old):
        tape = source.tapes(fold)
        return ab.panel.blend(tape.scores if old else upgraded[fold], tape.rag,
                              knn_weight_pct=68, rag_weight_pct=weight, fixed_expert_mix=True)

    _engine = JointGrid(source)
    _engine.score_panel = scores_for


def _trial(index, plan, weight, cost, old=False):
    family = "original" if old else "joint"
    label = "原专家" if old else "新多模态"
    mode = f"{family}_{index:02}_{weight:02}"
    name = f"{label} · P{index} · {weight}%"
    params = plan | {"knn_weight_pct": 68, "rag_weight_pct": weight}
    _engine.source.scores = lambda fold, knn, rag: _engine.score_panel(fold, rag, old)
    row = ab.evaluate(_engine, _context, params, mode, name, cost)
    row.update(plan=index, family=family)
    write_json(_context.run_dir() / "reports" / cost / (mode + ".json"), row)
    return row


def tasks(plans):
    for cost in ab.COSTS:
        for w in ab.WEIGHTS:
            for i, plan in enumerate(plans):
                yield (i, plan, w, cost, False)
            yield (1, plans[1], w, cost, True)


def best(rows):
    candidates = [r for r in rows if r["family"] == "joint" and r["cost"] == "double"]
    return min(candidates, key=lambda r: (-r["net_return"], r["plan"], r["rag_pct"]))


def snapshot(center_id: str) -> tuple[dict, str]:
    """Bind to an immutable research snapshot even after the active view moves on."""
    folder = latent_api._run_folder(center_id)
    receipt = latent_api._read(expert_replay._file(folder, "status.json"))
    if receipt.get("run_id") != center_id or receipt.get("status") != "completed":
        raise ValueError("需要已完成的研究中心归档。")
    digest = receipt["report_sha256"]
    view = latent_api._read(center._verified(folder, center.REPORT, digest))
    if (view.get("schema") != center.SCHEMA or view.get("status") != "ready"
            or any(view[key] != receipt[key] for key in ("round_id", "run_id", "schema", "end"))):
        raise ValueError("研究中心归档与发布记录不符。")
    return view, digest


def run(center_id: str, workers: int) -> str:
    start = monotonic()
    view, center_sha = snapshot(center_id)
    record = ab.rounds.load(view["round_id"])
    plans = portfolios(view)
    expert_id = view["sources"]["experts"]
    _, report, sha = fusion._source(expert_id, "scores")
    if (report["config"]["round_id"] != record["run_id"] or report["run"]["run_id"] != expert_id
            or report["config"]["source"] != record["standard"]
            or report["config"]["windows"] != record["development"]["windows"]
            or report["config"]["selection"] != record["selection_sha256"]
            or any(f["max_label_end"] >= f["start"] for f in report["fits"])):
        raise ValueError("滚动专家训练日或冻结轮次不一致。")
    policy = {"center_id": center_id, "center_sha256": center_sha,
              "experts": expert_id, "score_sha256": sha, "plans": plans, "weights": list(ab.WEIGHTS),
              "default_pair": ["knn_v1", "multi_v2"], "knn_pct": 68, "workers": workers,
              "rule": "maximize development double net return; tie break by plan then RAG ascending",
              "controls": "original experts P1 and winning plan, all weights and both costs",
              "code": {Path(p).name: expert_replay._sha(Path(p))
                       for p in (__file__, grid.__file__, grid.execution.__file__, ab.panel.__file__)}}
    ctx = ab.begin(record, "v2-joint", policy)
    print(ctx.run_id, flush=True)
    root = ctx.run_dir()
    rows = []
    jobs = list(tasks(plans))

    def progress(status, **extra):
        write_json(root / "status.json", {"run_id": ctx.run_id, "status": status, "completed": len(rows),
                   "planned": len(jobs), "seconds": round(monotonic() - start, 2), **extra})

    def collect(pool, work):
        futures = [pool.submit(_trial, *t) for t in work]
        try:
            for future in as_completed(futures):
                row = future.result()
                rows.append(row)
                print(len(rows), row["mode"], row["cost"], round(row["net_return"], 6), flush=True)
                progress("running")
        except Exception:
            for future in futures:
                future.cancel()
            raise

    try:
        progress("running")
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker, initargs=(ctx, record, expert_id, sha)) as pool:
            collect(pool, jobs)
            winner = best(rows)
            pick = winner["plan"]
            if pick != 1:
                additional = [(pick, plans[pick], w, cost, True) for w in ab.WEIGHTS for cost in ab.COSTS]
                jobs.extend(additional)
                collect(pool, additional)
        rows.sort(key=lambda r: (r["family"], r["plan"], r["rag_pct"], r["cost"]))
        if len({(r["mode"], r["cost"]) for r in rows}) != len(jobs):
            raise ValueError("试验重号或不完整。")
        result = root / center.REPORT
        write_json(result, {"status": "completed", "run_id": ctx.run_id, "research_only": True,
                           "settings": policy, "round_id": record["run_id"], "experiments": rows,
                           "winner": winner["mode"]})
        progress("completed", report_sha256=expert_replay._sha(result))
        print(winner["mode"], winner["net_return"], flush=True)
    except Exception as exc:
        progress("failed", message=str(exc))
        raise
    return ctx.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--center-id", required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=2)
    run(**vars(parser.parse_args()))
