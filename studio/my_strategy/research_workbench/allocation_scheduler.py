"""Resume pinned shadow accounts after verified closes; never publish an execution strategy alias."""
from __future__ import annotations

import argparse
import time
from datetime import datetime

from . import allocation_evolution as ev, expert_joint_evolution as evolution, latent_api, research_queue
from . import stock_score_refresh, stock_score_v2 as frozen, v2_center, v2_pipeline
from .data_update import SHANGHAI


def pending() -> list[dict] | None:
    """None means the inputs are not ready, so no retry history may be pruned."""
    state = latent_api._read(ev.CURRENT)
    if not state:
        return None
    settings = evolution._state()
    if (not all(settings.get(k) for k in ("enabled", "training_enabled", "rag_round_enabled"))
            or any(evolution._alive(w) for w in (settings, latent_api._read(v2_pipeline.QUEUE),
                                                latent_api._read(stock_score_refresh.QUEUE)))):
        return None
    target = evolution._ready_target(evolution._latest_update())
    if not target or target > datetime.now(SHANGHAI).date().isoformat():
        return None
    todo = []
    for item in reversed(state["history"]):
        old = ev.observation(item)
        if old["status"] not in ("blocked", "completed") and target > (old["end"] or item["frozen_through"]):
            todo.append({"action": "advance", "id": item["seal"], "target": target})
    # Only launch a study after the center and the frozen stock extension agree.
    center, meta = latent_api._read(v2_center.CURRENT), latent_api._read(frozen.CURRENT)
    trend = meta.get("trend_policy") or {}
    if (center.get("status") == "completed" and center.get("run_id") == meta.get("base_run_id")
            and meta.get("status") == "completed" and trend.get("run_id")
            and trend["run_id"] not in {r["development_id"] for r in state["history"]}):
        todo.append({"action": "study", "id": trend["run_id"]})
    return todo


def next_request(requests, attempts, now):
    for request in requests:
        previous = attempts.get(ev.stable_hash(request), {})
        if previous.get("attempt", 0) < research_queue.MAX_ATTEMPTS and previous.get("retry_at", 0) <= now:
            return request
    return None


def recover():
    """Serialize jobs per project, limiting retries per immutable input, even across restarts."""
    if not ev.CURRENT.is_file():
        return
    with research_queue.dispatch(ev.QUEUE) as old:
        if old is None:
            return
        jobs = pending()
        if jobs is None:
            return
        keys = {ev.stable_hash(j) for j in jobs}
        attempts = {k: v for k, v in old.get("attempts", {}).items() if k in keys}
        request = next_request(jobs, attempts, time.time())
        if request is None:
            if attempts != old.get("attempts", {}):
                # Legacy completed receipts stored only the request and its hashed attempts.
                previous = old.get("key") or ev.stable_hash(old.get("request", {}))
                if previous not in attempts:
                    if old.get("state") == "completed":
                        old["attempt"] = old["attempts"].get(previous, old).get("attempt", 0)
                    else:
                        old = {"state": "idle"}
                research_queue.write_json(ev.QUEUE, {**old, "attempts": attempts})
            return
        key = ev.stable_hash(request)
        attempts.setdefault(key, {})
        job = dict(key=key, request=request, attempts=attempts)
        research_queue.launch(ev.QUEUE, job, __name__, "--job")


def _perform(request: dict, progress: dict, save) -> dict:
    from . import allocation_forward, allocation_inputs, allocation_study, allocation_attribution

    if request["action"] == "advance":
        item = next(i for i in latent_api._read(ev.CURRENT)["history"] if i["seal"] == request["id"])
        return allocation_forward.advance(item, request["target"])
    if request["action"] != "study":
        raise ValueError("未知组合研究任务。")
    development_id = request["id"]
    for key, action in (
        ("attribution", lambda: allocation_attribution.run(development_id)),
        ("inputs", lambda: allocation_inputs.prepare(development_id)),
        ("study", lambda: allocation_study.run(progress["inputs"], workers=3)),
    ):
        if key not in progress:
            progress[key] = action()
            save()
    return {"seal": ev.seal(progress["study"])}


def worker(ticket: str):
    with research_queue.claim(ev.QUEUE, ticket) as (state, save):
        key = state["key"]
        if key != ev.stable_hash(state["request"]):
            raise ValueError("组合调度输入不符。")
        state["result"] = _perform(state["request"], state["attempts"][key], save)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    worker(parser.parse_args().job)
