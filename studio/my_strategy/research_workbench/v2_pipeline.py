"""Run one checkpointed, research-only validation per sealed candidate."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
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
JOURNAL = "pending_switch.json"


def pending() -> dict:
    """Read the accepted archive only after training and the original queue have settled."""
    state = evolution._state()
    item = state.get("candidate_replay") or {}
    if item.get("priority_rotation"):
        # This candidate is already the output of the published V2 research snapshot.
        return {}
    round_id = (state.get("rag_round") or {}).get("round_id")
    if item.get("direct"):
        # Direct handover commits to the registry without changing the worker checkpoint.
        state = evolution.publication_progress(state)
        release = state.get("direct_release") or {}
        if (release.get("state") != "active" or release.get("round_id") != round_id
                or not item.get("package_id") or release.get("package_id") != item["package_id"]
                or release.get("active_package_id") != item["package_id"]):
            return {}
    if (not state.get("training_enabled") or not state.get("rag_round_enabled")
            or state.get("state") not in {"waiting_confirmation", "confirming", "decided"}
            or not round_id or item.get("round_id") != round_id or item.get("status") != "completed"
            or not item.get("model_id") or evolution._alive(state)
            or latent_api._read(center.CURRENT).get("round_id") == round_id
            or expert_retraining._read().get("state") not in (None, "idle", "completed")):
        return {}
    return {"round_id": round_id, "model_id": item["model_id"]}


def _prior_close_pending() -> bool:
    """Let the active V2 finish its own close before the pipeline takes the worker slot."""
    from . import stock_score_refresh as refresh

    if latent_api._read(center.CURRENT).get("status") != "completed":
        return False
    job = latent_api._read(refresh.QUEUE)
    if evolution._alive(job):
        return True
    request = refresh._pending()
    if not request:
        return False
    # An exhausted old release must not permanently block a verified replacement.
    if job.get("request") == request:
        if job.get("state") == "completed":
            return False
        if job.get("state") == "failed" and "attempt" in job:
            return bool(job.get("retry_at"))
    return True


def recover() -> None:
    """Dispatch at most one worker. Failed inputs are visible and need an explicit CLI retry."""
    if (HOME / JOURNAL).exists():
        with _lock(HOME / "pipeline.lock"):
            _recover_switch()
    request = pending()
    if not request or _prior_close_pending():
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


@contextmanager
def _pointer_locks():
    from . import stock_score_v2_tail as daily

    with (_lock(HOME / "stock_refresh.lock"), _lock(daily.CURRENT.with_suffix(".lock")),
          _lock(center.CURRENT.with_suffix(".lock"))):
        yield


def _recover_switch() -> None:
    """The center is the commit marker. Restore a prefix interrupted before that final write."""
    from . import stock_score_v2 as frozen, stock_score_v2_tail as daily

    journal = HOME / JOURNAL
    if not journal.exists():
        return
    with _pointer_locks():
        saved = latent_api._read(journal)
        before, after = saved["before"], saved["after"]
        paths = [daily.CURRENT, frozen.CURRENT, center.CURRENT]
        actual = [latent_api._read(path) for path in paths]
        if (stable_hash([before, after]) != saved["digest"] or len(before) != len(after) or len(after) != len(paths)
                or not any(actual == after[:i] + before[i:] for i in range(len(paths) + 1))):
            raise ValueError("研究评分切换记录或版本已变更，拒绝覆盖。")
        if actual != after:
            for i in reversed(range(len(paths))):
                if actual[i] != before[i]:
                    write_json(paths[i], before[i])
        journal.unlink()


def _publish_automatic(request: dict, runs: dict, stage: Path) -> str:
    """Keep serving the previous V2 until all scores for the verified close are available."""
    from . import stock_score_v2 as frozen, stock_score_v2_tail as daily

    target = evolution._ready_target(evolution._latest_update())
    if not target:
        return ""
    paths = [daily.CURRENT, frozen.CURRENT, center.CURRENT]
    previous = [latent_api._read(path) for path in paths]
    stage.mkdir(parents=True, exist_ok=True)
    if not latent_api._read(stage / center.CURRENT.name):
        center.publish(request["round_id"], stage=stage, **runs)
    data, pointer = frozen._published(stage)
    if (any(data[key] != value for key, value in request.items()) or data["sources"] != runs
            or (pointer["end"], pointer["round_id"]) < (previous[-1].get("end", ""), previous[-1].get("round_id", ""))):
        raise ValueError("待发布评分与已核验的轮次、训练输入或时间窗口不符。")
    base = frozen.run(stage=stage)
    if target > base["end"]:
        daily.extend(data, target, stage=stage)
    base = frozen.load(data, stage=stage)[2]
    suffix = daily.load(data, base, stage=stage)
    if (suffix[2] if suffix else base)["end"] != target:
        raise ValueError("新研究评分未覆盖已核验的收盘日。")
    replacement = [suffix[2] if suffix else {}, base, pointer]
    with _pointer_locks():
        if (pending() != request or target != evolution._ready_target(evolution._latest_update())
                or [latent_api._read(path) for path in paths] != previous):
            return ""
        written = 0
        journal = HOME / JOURNAL
        write_json(journal, dict(before=previous, after=replacement, digest=stable_hash([previous, replacement])))
        try:
            for path, value in zip(paths, replacement, strict=True):
                write_json(path, value)
                written += 1
            if [latent_api._read(path) for path in paths] != replacement:
                raise ValueError("研究评分切换后核验失败。")
        except Exception:
            for i in reversed(range(written)):
                write_json(paths[i], previous[i])
            journal.unlink()
            raise
        journal.unlink()
    return pointer["run_id"]


def run(round_id: str, *, model_id=None, replay_id=None, budget=8, automatic=False) -> str:
    """Restart interrupted stages from their last complete report and verify provenance again."""
    if bool(model_id) == bool(replay_id) or budget not in BUDGETS:
        raise ValueError("需要一个已核验的历史回放或封存模型，以及有效组合预算。")
    record = center.rounds.load(round_id)
    from . import trend_study
    key = stable_hash({"round": record["selection_sha256"], "model": model_id, "replay": replay_id,
                       "trend": trend_study.implementation(),
                       "budget": budget, "code": {p.name: expert_replay._sha(p)
                                                for p in Path(__file__).parent.glob("v2_*.py")}})
    HOME.mkdir(parents=True, exist_ok=True)
    with _lock(HOME / "pipeline.lock"):
        _recover_switch()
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
            elif automatic:
                result = _publish_automatic(request, runs, HOME / (key + ".staged"))
                if not result:
                    checkpoint("publish", "paused")
                    return ""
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
    args = parser.parse_args()
    from my_strategy.cli import require_legacy_command

    require_legacy_command()
    print(run(**vars(args)))
