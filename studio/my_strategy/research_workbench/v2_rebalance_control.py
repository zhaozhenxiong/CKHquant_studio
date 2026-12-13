"""Secondary cost and RAG checks for the four-batch stability observation."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import expert_replay, latent_api, v2_center as center, v2_rebalance as rb
from .runner import write_json


def tasks():
    return [args for args in rb.trials("four") if args[0] == "four"]


def run(parent_id: str, workers: int) -> str:
    root = latent_api._run_folder(parent_id)
    parent = latent_api._read(expert_replay._file(root, "metadata.json"))
    config = parent["config"]
    view, digest = rb.joint.snapshot(config["center_id"])
    record, _, source = rb._reference(view, config["phase_id"])
    primary = [latent_api._read(expert_replay._file(root, f"reports/double/reb_{name}_{i:02}_05.json"))
               for name, i, _, _ in rb.trials()]
    pick = rb.select(primary)
    if (parent["task"] != "v2-rebalance" or config["center_sha256"] != digest
            or any(config[k] != v for k, v in source.items()) or config["methods"] != rb.METHODS
            or config["code"]["execution.py"] != expert_replay._sha(Path(rb.joint.grid.execution.__file__))
            or config["code"]["v2_rebalance.py"] != expert_replay._sha(Path(rb.__file__))
            or parent["config_hash"] != rb.joint.stable_hash(config) or pick == "four"):
        raise ValueError("附加复验与原执行版本不匹配，或已包含四批对照。")
    ctx = rb.ab.begin(record, "v2-rebalance-control", {**source, "parent_id": parent_id,
                    "parent_config_sha256": parent["config_hash"], "primary_pick": pick,
                    "secondary": "four", "exploratory": True, "method": rb.METHODS["four"],
                    "implementation": expert_replay._sha(Path(__file__))})
    print(ctx.run_id, flush=True)
    status = ctx.run_dir() / "status.json"
    jobs = tasks()
    rows = []
    try:
        write_json(status, {"status": "running", "planned": len(jobs)})
        with ProcessPoolExecutor(max_workers=workers, initializer=rb.joint._worker,
                                 initargs=(ctx, record, source["experts"], source["score_sha256"])) as pool:
            futures = [pool.submit(rb._trial, source["plan"], *case) for case in jobs]
            for future in as_completed(futures):
                row = future.result()
                rows.append(row)
                print(len(rows), row["mode"], row["cost"], round(row["net_return"], 6), flush=True)
                write_json(status, {"status": "running", "completed": len(rows), "planned": len(jobs)})
        rows.sort(key=lambda r: (r["cost"], r["weight"], r["offset"]))
        path = ctx.run_dir() / center.REPORT
        write_json(path, {"status": "completed", "run_id": ctx.run_id, "parent_id": parent_id,
                         "experiments": rows, "research_only": True})
        write_json(status, {"status": "completed", "report_sha256": expert_replay._sha(path)})
    except Exception as exc:
        write_json(status, {"status": "failed", "message": str(exc)})
        raise
    return ctx.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-id", required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=2)
    run(**vars(parser.parse_args()))
