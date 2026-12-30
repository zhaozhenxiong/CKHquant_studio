"""Exercise the real Python process and queue without running market or research jobs."""
import os
import subprocess
import sys
import time

import pytest

from my_strategy.research_workbench import allocation_scheduler as alloc, flexible_evolution as flex
from my_strategy.research_workbench import research_queue as q


def prepare(path, **fields):
    state = dict(ticket="test", state="starting", started_at=time.time(), attempt=1, **fields)
    q.write_json(path, state)
    return state


def test_real_venv_worker_claims_once_and_keeps_exclusive_lock(tmp_path):
    path = tmp_path / "queue.json"
    prepare(path)
    command = """
import os, sys, time
from pathlib import Path
from my_strategy.research_workbench import research_queue as q
q.HEARTBEAT = .05
path = Path(sys.argv[1])
with q.claim(path, "test") as (state, save):
    state['result'] = os.getpid()
    save()
    for _ in range(300):
        if (path.parent / "done").exists():
            break
        time.sleep(.05)
    else:
        raise RuntimeError("test timed out")
"""
    with subprocess.Popen([sys.executable, "-B", "-c", command, str(path)]) as p:
        try:
            for _ in range(300):
                state = q.latent_api._read(path)
                if state.get("result") or p.poll() is not None:
                    break
                time.sleep(.05)
            assert state["worker"]["pid"] == state["result"] and q.status(path)["state"] == "running"
            with q.dispatch(path) as old:
                assert old is None
            for _ in range(40):
                if q.status(path)["heartbeat_at"] > state["heartbeat_at"]:
                    break
                time.sleep(.05)
            assert q.status(path)["heartbeat_at"] > state["heartbeat_at"]
        finally:
            (tmp_path / "done").touch()
        assert p.wait(timeout=15) == 0
    assert q.status(path)["state"] == "completed"
    with pytest.raises(RuntimeError, match="票据"):
        with q.claim(path, "test"):
            pytest.fail("duplicate ticket")


def test_old_venv_queue_preserves_progress_and_only_recovers_once(tmp_path):
    path = tmp_path / "queue.json"
    req = {"action": "study", "id": "new"}
    key = q.stable_hash(req)
    q.write_json(path, dict(request=req, attempts={key: dict(attempt=3, inputs="a"), "other": dict(attempt=3)},
                            state="running", worker=dict(pid=os.getpid(), token="reused")))
    with q.dispatch(path) as old:
        assert old["attempts"][key]["inputs"] == "a"
        assert alloc.next_request([req], old["attempts"], time.time()) == req
        old["attempts"][key]["attempt"] = 3
        old.update(state="running", ticket="new")
        q.write_json(path, old)
    for _ in range(2):
        with q.dispatch(path) as old:
            assert old["state"] == "failed"
            assert alloc.next_request([req], old["attempts"], time.time()) is None
            assert q.status(path)["retry_at"] is None


def test_start_timeout_or_crash_are_bounded_and_stale_ticket_cannot_publish(tmp_path):
    path = tmp_path / "queue.json"
    state = prepare(path)
    with pytest.raises(RuntimeError, match="票据"):
        with q.claim(path, "stale"):
            pytest.fail("old ticket")
    assert q.latent_api._read(path) == state
    q.write_json(path, state | {"started_at": 0})
    with q.dispatch(path) as old:
        assert q.status(path)["state"] == "retrying" and old["retry_at"] > time.time()
    q.write_json(path, state | {"attempt": 3})
    with pytest.raises(ValueError, match="terminal"):
        with q.claim(path, "test"):
            raise ValueError("terminal")
    assert q.status(path)["state"] == "failed" and q.status(path)["retry_at"] is None


def test_allocation_success_cannot_hide_other_exhausted_requests(tmp_path, monkeypatch):
    path = tmp_path / "queue.json"
    monkeypatch.setattr(alloc.ev, "QUEUE", path)
    monkeypatch.setattr(alloc.ev, "CURRENT", tmp_path / "current.json")
    alloc.ev.CURRENT.touch()
    monkeypatch.setattr(q.subprocess, "Popen", lambda *args, **kwargs: None)
    a = dict(action="advance", id="seal", target="2026-12-25")
    b = dict(action="study", id="new")
    key = q.stable_hash(a)
    q.write_json(path, dict(request=a, key=key, state="starting", started_at=time.time(), ticket="a",
                            attempts={key:dict(attempt=3)}))
    with pytest.raises(ValueError):
        with q.claim(path, "a"):
            raise ValueError("failed advance")
    monkeypatch.setattr(alloc, "pending", lambda: [a, b])
    alloc.recover()
    current = q.latent_api._read(path)
    assert current["request"] == b
    assert q.status(path)["exhausted"][0]["id"] == a["id"]
    with q.claim(path, current["ticket"]):
        pass
    monkeypatch.setattr(alloc, "pending", lambda: [a])
    alloc.recover()
    issue = q.overview()["allocation"]
    assert issue["state"] == "failed" and issue["attempt"] == 3 and "failed advance" in issue["message"]
    assert issue["action"] == "advance" and issue["target"] == a["target"]
    monkeypatch.setattr(alloc, "pending", lambda: None)
    alloc.recover()
    assert q.status(path) == issue
    monkeypatch.setattr(alloc, "pending", lambda: [])
    alloc.recover()
    assert q.status(path)["state"] == "completed" and not q.status(path)["exhausted"]
    assert not q.latent_api._read(path)["attempts"]


def test_completed_legacy_receipt_without_top_level_key(tmp_path, monkeypatch):
    path = tmp_path / "queue.json"
    monkeypatch.setattr(alloc.ev, "QUEUE", path)
    monkeypatch.setattr(alloc.ev, "CURRENT", tmp_path / "current.json")
    alloc.ev.CURRENT.touch()
    monkeypatch.setattr(alloc, "pending", lambda: [])
    request = dict(action="advance", id="seal", target="2026-12-25")
    q.write_json(path, dict(state="completed", request=request, attempts={q.stable_hash(request): {"attempt": 2}}))
    alloc.recover()
    alloc.recover()
    assert q.status(path)["state"] == "completed" and q.status(path)["attempt"] == 2
    assert not q.latent_api._read(path)["attempts"]


def test_launch_failure_and_version_switch(tmp_path, monkeypatch):
    from my_strategy.research_workbench import flexible_study as study
    path = tmp_path / "queue.json"
    def broken(*args, **kwargs):
        raise OSError("test spawn")
    monkeypatch.setattr(q.subprocess, "Popen", broken)
    with pytest.raises(OSError):
        q.launch(path, {"attempt": 2}, "test", "--worker")
    assert q.status(path)["state"] == "failed" and q.status(path)["attempt"] == 3
    monkeypatch.setattr(flex, "QUEUE", path)
    monkeypatch.setattr(study, "_model", lambda _: (None, dict(model_id="m", package_id="new")))
    monkeypatch.setattr(study, "run", lambda **kwargs: pytest.fail("version mismatch"))
    prepare(path, key="old", code=q.stable_hash(study._implementation()))
    with pytest.raises(ValueError, match="切换"):
        flex.worker("test")
    assert q.status(path)["state"] == "retrying"
