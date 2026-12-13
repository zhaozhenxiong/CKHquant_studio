"""Run one checkpointed, research-only validation per sealed candidate."""
from __future__ import annotations

import argparse
from pathlib import Path
import os
import subprocess
import sys
import time

from my_strategy.core.paths import PROJECT_ROOT
from my_strategy.core.run_context import stable_hash
from . import expert_joint_evolution as evolution, expert_retraining, latent_api
from . import expert_replay, v2_center as center
from .evidence_build import _lock
from .runner import write_json


HOME = center.CURRENT.parent
QUEUE = HOME / "queue.json"
BUDGETS = (8, 32, 64)


def pending() -> dict:
    """Read the accepted archive only after training and the original queue have settled."""
    state = evolution._state()
    item = state.get("candidate_replay") or {}
    if item.get("priority_rotation"):
        # This candidate is already the output of the published V2 research snapshot.
        return {}
    round_id = (state.get("rag_round") or {}).get("round_id")
    if (not state.get("training_enabled") or not state.get("rag_round_enabled")
            or state.get("state") not in {"waiting_confirmation", "confirming", "decided"}
            or not round_id or item.get("round_id") != round_id or item.get("status") != "completed"
            or not item.get("model_id") or evolution._alive(state)
            or latent_api._read(center.CURRENT).get("round_id") == round_id
            or expert_retraining._read().get("state") not in (None, "idle", "completed")):
        return {}
    return {"round_id": round_id, "model_id": item["model_id"]}


def recover() -> None:
    """Dispatch at most one worker. Failed inputs are visible and need an explicit CLI retry."""
    request = pending()
    if not request:
        return
    HOME.mkdir(parents=True, exist_ok=True)
    with _lock(HOME / "dispatch.lock"):
        old = latent_api._read(QUEUE)
        same = old.get("request") == request
        if evolution._alive(old) or same and old.get("state") == "failed":
            return
        attempt = (old.get("attempt", 0) if same and old.get("state") == "running" else 0) + 1
        if attempt > 2:
            write_json(QUEUE, old | {"state": "failed"})
            return
        args = ["--round-id", request["round_id"], "--model-id", request["model_id"], "--automatic"]
        with (HOME / "pipeline.log").open("ab") as log:
            child = subprocess.Popen(
                [sys.executable, "-B", "-m", "my_strategy.research_workbench.v2_pipeline", *args],
                cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
        write_json(QUEUE, {"state": "running", "request": request, "attempt": attempt,
                           "worker": {"pid": child.pid, "token": latent_api._process_token(child.pid)}})


def _stages(round_id, model_id, replay_id, budget, runs):
    from . import v2_ablation, v2_cases, v2_experts, v2_fusion, v2_stability, v2_stability_grid

    return {
        "stability": lambda: v2_stability.run_stability(round_id, replay_id, model_id=model_id)["run_id"],
        "experts": lambda: v2_experts.run(round_id)["run"]["run_id"],
        "cases": lambda: v2_cases.run(round_id),
        "ablation": lambda: v2_ablation.run(round_id),
        "fusion": lambda: v2_fusion.run(round_id, runs["experts"], runs["cases"]),
        "grid": lambda: v2_stability_grid.run(round_id, budget, 42),
    }


def run(round_id: str, *, model_id=None, replay_id=None, budget=8, automatic=False) -> str:
    """Restart interrupted stages from their last complete report and verify provenance again."""
    if bool(model_id) == bool(replay_id) or budget not in BUDGETS:
        raise ValueError("需要一个已核验的历史回放或封存模型，以及有效组合预算。")
    record = center.rounds.load(round_id)
    key = stable_hash({"round": record["selection_sha256"], "model": model_id, "replay": replay_id,
                       "budget": budget, "code": {p.name: expert_replay._sha(p)
                                                for p in Path(__file__).parent.glob("v2_*.py")}})
    HOME.mkdir(parents=True, exist_ok=True)
    with _lock(HOME / "pipeline.lock"):
        state_file = HOME / (key + ".json")
        state = latent_api._read(state_file)
        runs, hashes = state.get("runs", {}), state.get("reports", {})
        state.update(round_id=round_id, model_id=model_id, replay_id=replay_id, budget=budget, runs=runs, reports=hashes)
        request = {"round_id": round_id, "model_id": model_id}

        def checkpoint(stage, status):
            state.update(stage=stage, status=status, updated=time.time())
            write_json(state_file, state)
            if automatic:
                write_json(QUEUE, latent_api._read(QUEUE) | {"stage": stage, "state": status})

        try:
            stages = _stages(round_id, model_id, replay_id, budget, runs)
            for task in [*stages, "publish"]:
                if automatic and pending() != request:
                    checkpoint(task, "paused")
                    return ""
                checkpoint(task, "running")
                if task == "publish":
                    break
                if task not in runs:
                    runs[task] = stages[task]()
                _, sha = center._completed(task, runs[task], record)
                if hashes.get(task, sha) != sha:
                    raise ValueError("已完成步骤的报告发生变化。")
                hashes[task] = sha
                checkpoint(task, "running")
            current = center.read_view()
            if current.get("sources") == runs and current.get("round_id") == round_id:
                result = current["run_id"]
            else:
                result = center.publish(round_id, **runs)
            state.update(run_id=result)
            checkpoint("publish", "completed")
            return result
        except Exception:
            checkpoint(state.get("stage", "prepare"), "failed")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-id", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model-id")
    source.add_argument("--replay-id")
    parser.add_argument("--budget", choices=BUDGETS, type=int, default=8)
    parser.add_argument("--automatic", action="store_true")
    print(run(**vars(parser.parse_args())))
