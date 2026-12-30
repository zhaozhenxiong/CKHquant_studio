"""Operational invariants without starting real schedulers, workers or listeners."""

from datetime import datetime
import json
import sqlite3
from threading import Thread
from types import SimpleNamespace
from urllib.request import urlopen

import pandas as pd
import pytest

from my_strategy.research_workbench import cli, data_api, data_update, market_update


@pytest.mark.parametrize("port,disabled,preview", [(8124, False, False), (8124, True, True),
                                                     (8126, False, True), (9210, False, True)])
def test_only_production_port_has_scheduler(port, disabled, preview):
    assert cli._read_only(port, disabled) == preview


def test_preview_identity_and_closed_post_allowlist(tmp_path, monkeypatch):
    raw = tmp_path / "warehouse.db"
    raw.touch()
    monkeypatch.setattr(cli, "raw_db_path", lambda: raw)
    assets, release = cli._release_snapshot(read_only=True)
    assert release["role"] == "preview" and release["read_only"] and release["storage_id"]
    assert b"khquant-read-only" in assets["/"][0]
    assert release["release_id"] != cli._release_snapshot()[1]["release_id"]
    result = []
    request = SimpleNamespace(server=SimpleNamespace(release=release), headers={},
                              _local_request=lambda: True, _json=lambda code, body: result.append((code, body)))
    for endpoint in ("/api/expert/evolution", "/api/expert/retraining", "/api/data/updates",
                     "/api/expert/portfolio-replays", "/api/expert/future-write-route"):
        request.path = endpoint
        cli.WorkbenchHandler.do_POST(request)
        assert result[-1][0] == 403 and result[-1][1]["code"] == "preview_read_only"


def test_warehouse_scheduler_lock_is_exclusive_and_released(monkeypatch, tmp_path):
    monkeypatch.setattr(market_update, "raw_db_path", lambda: tmp_path / "warehouse.db")
    with market_update.scheduler_lock():
        with pytest.raises(market_update.UpdateInProgress):
            with market_update.scheduler_lock():
                pytest.fail("duplicate scheduler")
    with market_update.scheduler_lock():
        pass


def test_missed_close_uses_last_verified_session_and_wall_clock_for_retries(monkeypatch):
    now = datetime.fromisoformat("2026-12-12T09:10:00+08:00")
    monkeypatch.setattr(data_update, "trading_sessions", lambda _: pd.DatetimeIndex(["2026-12-11", "2026-12-14"]))
    monkeypatch.setattr(data_api, "_latest_raw_date", lambda: "2026-12-10")
    calls = []
    monkeypatch.setattr(data_api, "_submit", lambda **kwargs: calls.append(kwargs))
    data_api._automatic_update(now, 15, catch_up=True)
    assert calls == [{"scheduled_at": now, "target_date": "2026-12-11"}]
    monkeypatch.setattr(data_api, "_latest_raw_date", lambda: "2026-12-11")
    monkeypatch.setattr(data_api, "_jobs", lambda: [])
    data_api._automatic_update(now, 15, catch_up=True)
    assert calls[1:] == [{"scheduled_at": now, "target_date": "2026-12-11", "verify_existing": True}]


def test_runtime_readiness_distinguishes_closed_and_published_days(monkeypatch):
    monkeypatch.setattr(data_api, "_target", lambda: "2026-12-11")
    monkeypatch.setattr(data_update, "trading_sessions", lambda: pd.DatetimeIndex(["2026-12-11", "2026-12-14"]))
    monkeypatch.setattr(data_api, "_latest_raw_date", lambda: "2026-12-10")
    monkeypatch.setattr(data_api, "_jobs", lambda: [
        {"target_date": "2026-12-10", "status": "completed", "result": {"coverage": {"passed": True}}}])
    state = data_api.runtime_readiness()
    assert state["last_successful_date"] == "2026-12-10"
    assert state["pending_target"] == "2026-12-11"
    assert state["calendar_remaining_sessions"] == 1
    assert state["calendar_end"] == "2026-12-14"


def test_data_page_reports_real_market_training_and_interrupted_confirmation(monkeypatch):
    from my_strategy.research_workbench import direct_release, expert_retraining, expert_joint_evolution, market_quotes

    monkeypatch.setattr(direct_release, "enabled", lambda: False)
    monkeypatch.setattr(market_quotes, "snapshot", lambda: {"status": "available", "date": "2026-12-11"})
    monkeypatch.setattr(expert_retraining, "_read", lambda: {"state": "training", "target_day": "2026-12-11"})
    monkeypatch.setattr(expert_joint_evolution, "_state", lambda: {
        "training_enabled": True, "enabled": True, "rag_round_enabled": True, "state": "rag_blocked",
        "rag_round": {"status": "blocked", "missed_session": "2026-12-10", "reason": "错过收盘快照。"}})
    phases = data_api._automation_readiness("2026-12-11")
    assert phases["market"]["status"] == "completed"
    assert phases["retraining"]["status"] == "running"
    assert phases["confirmation"]["status"] == "interrupted"
    assert phases["confirmation"]["missed_session"] == "2026-12-10"


def test_watchdog_stops_after_bounded_number_of_failures(monkeypatch):
    from my_strategy.research_workbench import workbench_watchdog as monitor

    calls = []
    monkeypatch.setattr(monitor, "_run_once", lambda *args: calls.append(args) or 1)
    monkeypatch.setattr(monitor.time, "sleep", lambda _: None)
    assert monitor.main(["--port", "8124", "--max-restarts", "2"]) == 1
    assert len(calls) == 3


def test_preview_http_get_cannot_create_schema_migrate_legacy_or_write(monkeypatch, tmp_path):
    from my_strategy.model_registry.registry import ModelRegistry

    path = tmp_path / "registry.sqlite"
    path.touch()
    legacy = tmp_path / "registry.json"
    legacy.write_text("not valid legacy data", encoding="utf-8")

    def inspect(handler, endpoint):
        reader = ModelRegistry(path, snapshot_path=legacy)
        with reader._connect() as connection:
            assert connection.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0] == 0
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                connection.execute("CREATE TABLE mutation(id INTEGER)")
        handler._json(200, {"read_only": True})
        return True

    monkeypatch.setattr(data_api, "handle_get", inspect)
    with cli.WorkbenchHTTPServer(("127.0.0.1", 0), cli.WorkbenchHandler) as server:
        server.release = {"read_only": True, "release_id": "preview"}
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with urlopen(f"http://127.0.0.1:{server.server_port}/api/data/status", timeout=5) as response:
                assert json.load(response) == {"read_only": True}
        finally:
            server.shutdown()
            worker.join(timeout=5)
    assert path.read_bytes() == b""
    assert legacy.read_text(encoding="utf-8") == "not valid legacy data"
    assert ModelRegistry(path, snapshot_path=None).entries() == []


def test_watchdog_never_terminates_reused_pid(monkeypatch):
    from my_strategy.research_workbench import workbench_watchdog as monitor

    monkeypatch.setattr(data_api.latent_api, "_process_token", lambda pid: "other")
    monkeypatch.setattr(monitor.os, "kill", lambda *_: pytest.fail("reused PID"))
    monitor._stop(SimpleNamespace(pid=110, poll=lambda: 0), (111, "original"))


def test_watchdog_recovers_after_three_consecutive_unhealthy_probes(monkeypatch):
    from contextlib import nullcontext
    from my_strategy.research_workbench import workbench_watchdog as monitor

    probes, terminated = [], []
    monkeypatch.setattr(monitor.socket, "socket", lambda: nullcontext(SimpleNamespace(connect_ex=lambda _: 1)))
    monkeypatch.setattr(data_api.latent_api, "_process_token", lambda pid: "original")
    monkeypatch.setattr(monitor, "uuid4", lambda: SimpleNamespace(hex="ours"))

    def probe(_):
        probes.append(True)
        if len(probes) == 3:
            return {"pid": 111, "instance_id": "ours", "role": "production"}
        raise TimeoutError

    def wait(timeout):
        if terminated:
            return 1
        raise monitor.subprocess.TimeoutExpired("fake listener", timeout)

    monkeypatch.setattr(monitor, "_probe", probe)
    monkeypatch.setattr(monitor.subprocess, "Popen", lambda *args, **kwargs: SimpleNamespace(
        pid=111, wait=wait, poll=lambda: None, terminate=lambda: terminated.append(True)))
    assert monitor._run_once(8124, []) == 1
    assert len(probes) == 6 and terminated == [True]


def test_market_worker_does_not_start_a_competing_training_consumer(monkeypatch):
    import threading

    monkeypatch.setattr(threading, "Thread", lambda **kwargs: pytest.fail("market worker started training"))
    assert market_update._notify_retraining()["status"] in {"completed", "skipped"}


def test_training_route_error_reports_heartbeat_and_recovers(monkeypatch):
    from my_strategy.research_workbench import expert_training_scheduler as training

    beats = []
    heartbeat = {}
    stop = SimpleNamespace(is_set=lambda: len(beats) >= 2, wait=lambda _: beats.append(dict(heartbeat)))

    def fail_once():
        if not beats:
            raise data_api.RouteError(409, "test", "retry me")

    monkeypatch.setattr(training, "recover", fail_once)
    monkeypatch.setattr(training.expert_joint_evolution, "recover", lambda: None)
    training._loop(stop, heartbeat)
    assert [beat["status"] for beat in beats] == ["error", "idle"]
    assert all(beat["heartbeat_at"] for beat in beats)
