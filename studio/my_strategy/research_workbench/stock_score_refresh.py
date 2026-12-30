"""Resume the V2 research projection after a verified close, outside HTTP handlers."""

from __future__ import annotations

import argparse
import os
import sqlite3
import subprocess
import sys
import time

from my_strategy.core.paths import PROJECT_ROOT
from . import expert_joint_evolution as evolution, expert_replay, expert_retraining, latent_api
from . import stock_score_v2 as frozen, v2_center, v2_pipeline
from .evidence_build import _lock
from .runner import write_json
from .stock_score_v2_tail import ReplayPending

HOME = v2_center.CURRENT.parent
QUEUE = HOME / "stock_refresh.json"
RETRY_DELAYS = (300, 900)
MAX_ATTEMPTS = len(RETRY_DELAYS) + 1


def replay_source(state: dict, data: dict, target: str) -> str | None:
    """A released V2 may keep its own sealed replay when the next round replaces the candidate."""
    best = ((state.get("rag_replay") or {}).get("channels") or {}).get("research_best") or {}
    if (best.get("status") == "completed" and best.get("end") == target
            and best.get("model_id") == data["model_id"]):
        return "research_best"
    candidate = state.get("candidate_replay") or {}
    if (candidate.get("status") == "completed" and not candidate.get("priority_rotation")
            and candidate.get("model_id") == data["model_id"]
            and data.get("round_id") and data["round_id"] == candidate.get("round_id")
            and data["round_id"] == (state.get("rag_round") or {}).get("round_id")):
        try:
            sealed = expert_replay._day(candidate.get("target"))
        except ValueError:
            return None
        if sealed <= target:
            return "candidate"
    if data.get("round_id") and data["round_id"] != (state.get("rag_round") or {}).get("round_id"):
        base = data.get("base_run_id", data.get("run_id"))
        if base and latent_api._read(frozen.CURRENT).get("base_run_id") == base:
            published, _ = frozen._published()
            if (published["run_id"] == base and published["as_of"] <= target
                    and all(published[k] == data[k] for k in ("model_id", "round_id"))):
                # The worker revalidates the frozen files and pins this exact archive before extending it.
                return "published"
    return None


def _pending() -> dict:
    """Use the verified market close even when V2 did not replace the default backtest."""
    if (v2_pipeline.HOME / v2_pipeline.JOURNAL).exists():
        return {}
    published = latent_api._read(v2_center.CURRENT)
    if published.get("status") != "completed":
        return {}
    state = evolution._state()
    if (not all(state.get(k) for k in ("enabled", "training_enabled", "rag_round_enabled"))
            or evolution._alive(state) or evolution._alive(latent_api._read(v2_pipeline.QUEUE))
            or expert_retraining._read().get("state") not in (None, "idle", "completed")):
        return {}
    target = evolution._ready_target(evolution._latest_update())
    if not target:
        return {}
    base = published["run_id"]
    extension = latent_api._read(frozen.CURRENT)
    if extension.get("base_run_id") == base:
        if target <= extension["end"]:
            return {}
        from . import stock_score_v2_tail as daily

        tail = latent_api._read(daily.CURRENT)
        if tail.get("extension_run_id") == extension["run_id"] and tail["end"] >= target:
            return {}
        data = extension
    else:
        data, _ = frozen._published()
        if data["run_id"] != base or target < frozen._frozen_end(data):
            return {}
    if not replay_source(state, data, target):
        return {}
    return {"base": base, "target": target}


def recover() -> None:
    request = _pending()
    if not request:
        return
    with _lock(HOME / "stock_dispatch.lock"):
        previous = latent_api._read(QUEUE)
        if evolution._alive(previous):
            return
        same = previous.get("request") == request
        if same and previous["state"] == "completed":
            return
        # Old failures had no attempt count. Revalidate them once under the new date checks.
        if same and previous["state"] == "failed" and "attempt" in previous:
            if not previous.get("retry_at") or time.time() < previous["retry_at"]:
                return
        attempt = previous.get("attempt", 0) + 1 if same else 1
        if attempt > MAX_ATTEMPTS:
            write_json(QUEUE, {"request": request, "attempt": MAX_ATTEMPTS, "state": "failed",
                               "message": "评分任务多次中断，请核查后重试。"})
            return
        args = [sys.executable, "-B", "-m", "my_strategy.research_workbench.stock_score_refresh",
                "--base", request["base"], "--target", request["target"], "--attempt", str(attempt)]
        with (HOME / "stock_refresh.log").open("ab") as log:
            worker = subprocess.Popen(
                args, cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
        write_json(QUEUE, {"request": request, "attempt": attempt, "state": "running",
                           "worker": {"pid": worker.pid, "token": latent_api._process_token(worker.pid)}})


def refresh(base: str, target: str, *, attempt: int = 1) -> dict:
    """Publish only a matching release, with a separate failure receipt for late inputs."""
    with _lock(HOME / "stock_refresh.lock"):
        receipt = {"request": {"base": base, "target": target}, "attempt": attempt}
        try:
            data, _ = frozen._published()
            if (data["run_id"] != base or target != evolution._ready_target(evolution._latest_update())
                    or target < frozen._frozen_end(data)):
                raise ValueError("研究版本已变化或行情未通过收盘核验。")
            source = replay_source(evolution._state(), data, target)
            if not source:
                raise ValueError("当前 V2 轮次与已核验的 RAG 回放及封存候选均不匹配。")
            receipt.update(model_id=data["model_id"], replay_source=source)
            # A newly released research window needs one chronological fit.
            # Subsequent closes must reuse the sealed window, even after restart.
            if latent_api._read(frozen.CURRENT).get("base_run_id") == base:
                meta = frozen.load(data)[2]
            else:
                meta = frozen.run()
            if meta["base_run_id"] != base:
                raise ValueError("评分生成期间研究版本已变化。")
            if target > meta["end"]:
                from . import stock_score_v2_tail as daily

                meta = daily.extend(data, target)
            if meta["end"] != target:
                raise ValueError("新增评分未覆盖目标日期。")
            receipt.update(state="completed", run_id=meta["run_id"], end=target)
            write_json(QUEUE, receipt)
            return receipt
        except Exception as error:
            receipt.update(state="failed", message=str(error)[:400])
            if attempt < MAX_ATTEMPTS and isinstance(error, (ReplayPending, OSError, sqlite3.OperationalError)):
                receipt["retry_at"] = time.time() + RETRY_DELAYS[attempt - 1]
            write_json(QUEUE, receipt)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--attempt", type=int, choices=range(1, MAX_ATTEMPTS + 1), default=1)
    print(refresh(**vars(parser.parse_args())), flush=True)
