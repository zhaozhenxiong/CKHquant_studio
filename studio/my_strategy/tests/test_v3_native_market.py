"""V3-only cutover tests. Never use real downloads, worker processes or registry state."""

from contextlib import nullcontext
from datetime import datetime
from email.message import Message
from io import BytesIO
from types import SimpleNamespace

import pytest

from my_strategy import cli
from my_strategy.research_workbench import (
    close_tail,
    data_api,
    market_update,
    production_backtest,
)
from my_strategy.research_workbench import v3_runtime as rt

DAY = "2026-12-29"


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    settings = {"market": False}
    marked, calls = [], []
    monkeypatch.setattr(rt, "enabled", lambda: True)
    monkeypatch.setattr(rt, "settings", lambda: settings.copy())
    monkeypatch.setattr(rt, "_verified", lambda day: None)
    monkeypatch.setattr(rt, "read_report", lambda: {"next_day": DAY})
    monkeypatch.setattr(rt, "mark_verified", lambda day, run: marked.append((day, run)))
    monkeypatch.setattr(market_update, "pipeline_lock", nullcontext)
    monkeypatch.setattr(market_update, "update_lock", nullcontext)
    monkeypatch.setattr(data_api, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(data_api, "make_run_id", lambda task, day: "test-v3-market-one")
    monkeypatch.setattr(data_api, "_jobs", list)
    monkeypatch.setattr(data_api, "latest_complete_session", lambda *a, **k: DAY)
    monkeypatch.setattr(data_api.latent_api, "_submission", nullcontext)
    monkeypatch.setattr(data_api, "_spawn", lambda job, command: calls.append(command) or job)

    def forbidden(*args, **kwargs):
        pytest.fail("must not invoke an old pipeline, real process or raw update")

    for key in ("_run_locked", "_resume_raw", "_downstream", "_prepare_tail", "_notify_retraining"):
        monkeypatch.setattr(market_update, key, forbidden)
    monkeypatch.setattr(cli.subprocess, "run", forbidden)
    monkeypatch.setattr(close_tail, "ensure", forbidden)
    return SimpleNamespace(settings=settings, marked=marked, calls=calls, root=tmp_path)


def post(data=b"{}", *, read_only=False, release="v3"):
    headers = Message()
    headers["Content-Length"] = str(len(data))
    headers["Content-Type"] = "application/json"
    headers["X-KHQuant-Release"] = release
    responses = []
    request = SimpleNamespace(
        headers=headers,
        rfile=BytesIO(data),
        server=SimpleNamespace(release={"read_only": read_only, "release_id": "v3"}),
        _json=lambda *args: responses.append(args),
    )
    assert data_api.handle_post(request, "/api/data/updates")
    return responses[0]


def test_paused_v3_blocks_manual_automatic_resume_and_direct_workers(isolated):
    for resume in [False, True]:
        with pytest.raises(RuntimeError, match="暂停"):
            market_update.run_market_update("market-test", DAY, verify_existing=resume)
    assert data_api._automatic_update(datetime.now(data_api.SHANGHAI), 15, catch_up=True) is None
    assert post()[0] == post(b'{"resume":true}')[0] == 409
    assert data_api._status()["status"] == "paused"
    assert cli.main(["update-data"]) == 2
    assert not isolated.marked and not isolated.calls and not list(isolated.root.iterdir())


def test_v3_rejects_legacy_cli_and_model_fallback(isolated):
    for key in ("train-models", "research-run", "research-rag-training", "screen-fast", "backtest"):
        assert cli.main([key]) == 2
    for role in ("production", "research_best"):
        with pytest.raises(data_api.RouteError, match="接管"):
            production_backtest.current_model(selection=role)
    with pytest.raises(data_api.RouteError, match="接管"):
        production_backtest._pinned("a" * 16, None)


def test_selector_blocks_db_json_and_bootstrap_before_io(isolated, monkeypatch):
    from my_strategy import model_selector as models

    for name in ["get_data_access", "read_db_first", "scan_model_reports", "default_registry"]:
        monkeypatch.setattr(models, name, lambda *a: pytest.fail("legacy access"))
    for read in [
        models.load_best_models,
        models.refresh_best_models,
        lambda: models.select_best_model("ml"),
        lambda: models.best_model_name("deep_learning", False),
    ]:
        with pytest.raises(RuntimeError, match="接管"):
            read()


@pytest.mark.parametrize("enabled", [True, False])
def test_direct_market_script_rejects_unverified_partial_updates(isolated, monkeypatch, enabled):
    from my_strategy.scripts import update_daily_data

    isolated.settings["market"] = enabled
    monkeypatch.setattr(update_daily_data, "load_data_config", lambda *a: pytest.fail("legacy read"))
    for args in [["--today-realtime"], ["--mode", "db"], ["--stocks", "000001.SZ"]]:
        monkeypatch.setattr(update_daily_data.sys, "argv", ["update_daily_data.py", *args])
        with pytest.raises(SystemExit) as exc:
            update_daily_data.main()
        assert exc.value.code == 2


def test_scheduler_heartbeat_while_paused_cannot_start_any_update(isolated, monkeypatch):
    from my_strategy.research_workbench import calendar_renewal

    heartbeat = {}
    stop = SimpleNamespace(is_set=lambda: bool(heartbeat), wait=lambda _: None)
    monkeypatch.setattr(data_api, "_automatic_update", lambda *a, **k: pytest.fail("update"))
    monkeypatch.setattr(calendar_renewal, "refresh_if_due", lambda *a: pytest.fail("calendar"))
    data_api._schedule(stop, 15, heartbeat)
    assert heartbeat["status"] == data_api.current_readiness(DAY)["status"] == "paused"
    assert not isolated.marked and not isolated.calls


def test_v3_calendar_renewal_only_after_resume(isolated, monkeypatch):
    from my_strategy.research_workbench import calendar_renewal
    from my_strategy.research_workbench import v3_runtime as rt

    heartbeat = {}
    stop = SimpleNamespace(is_set=lambda: bool(heartbeat), wait=lambda _: None)
    monkeypatch.setattr(rt, "settings", lambda: {"market": True})
    monkeypatch.setattr(rt, "_verified", lambda day: None)
    monkeypatch.setattr(rt, "read_report", lambda: {"next_day": DAY})
    monkeypatch.setattr(data_api, "_automatic_update", lambda *a, **k: None)
    monkeypatch.setattr(calendar_renewal, "refresh_if_due", lambda *a: "checked")
    data_api._schedule(stop, (data_api.datetime.now(data_api.SHANGHAI).hour + 4) % 24, heartbeat)
    assert heartbeat["calendar"] == "checked" and heartbeat["status"] == "idle"


@pytest.mark.filterwarnings("ignore:.*found in sys.modules.*:RuntimeWarning")
@pytest.mark.parametrize(
    ("module", "args"),
    [
        ("research_workbench.adaptive_evolution", ["--run"]),
        ("research_workbench.expert_joint_evolution", ["--worker"]),
        ("research_workbench.flexible_evolution", ["--bind", "archive"]),
        ("research_workbench.ml_evolution", ["--job", "archive"]),
        ("research_workbench.allocation_evolution", ["--study-id", "archive"]),
        ("research_workbench.data_update", ["--job-id", "blocked", "--end-date", DAY, "--result", "unused"]),
        ("research_workbench.rag_shadow", ["rollback"]),
        ("research_workbench.rag_expert_fusion_cli", ["publish", "--run-id", "archive"]),
        ("research_workbench.v2_pipeline", ["--round-id", "archive", "--model-id", "legacy"]),
        ("scripts.fast_market_screen", []),
        ("run_multi_agent_backtest", []),
        ("train_and_select_models", []),
    ],
)
def test_direct_old_entry_points_are_closed_before_dispatch(isolated, monkeypatch, module, args):
    import runpy
    import sys

    monkeypatch.setattr(sys, "argv", [module, *args])
    monkeypatch.chdir(isolated.root)
    with pytest.raises(SystemExit, match="接管"):
        runpy.run_module("my_strategy." + module, run_name="__main__")
    assert not list(isolated.root.iterdir())


def test_direct_status_is_readable_and_non_v3_guard_is_inert(isolated, monkeypatch):
    from my_strategy.research_workbench import expert_forward

    monkeypatch.setattr(expert_forward, "status", lambda _: {"state": "archived"})
    assert expert_forward.main(["status", "archive"]) == 0
    with pytest.raises(SystemExit, match="接管"):
        expert_forward.main(["promote", "archive"])
    monkeypatch.setattr(rt, "enabled", lambda: False)
    cli.require_legacy_command()


def test_v3_market_requests_require_writable_same_version_and_no_legacy_request(isolated):
    isolated.settings["market"] = True
    assert post(read_only=True)[0] == 403
    assert post(release="stale")[0] == 409
    assert post(b'{"resume":true,"delivery":"old-edition"}')[0] == 409
    assert not isolated.calls
    assert post(b'{"resume":true}')[0] == 202
    (command,) = isolated.calls
    assert command[-2:] == ["--verify-existing", "--local-only"] and "--resume-job-id" not in command
    with pytest.raises(ValueError, match="旧版"):
        market_update.run_market_update("mkt-test", DAY, resume_job_id="prior")
    with pytest.raises(ValueError, match="下一交易日"):
        market_update.run_market_update("mkt-test", "2026-12-30")


@pytest.mark.parametrize("fault", ["pause", "raw", "coverage", "tail", "manifest", "revision", "recheck", None])
def test_only_verified_raw_and_tail_can_schedule_v3_close(isolated, monkeypatch, fault):
    isolated.settings["market"] = True
    manifest = isolated.root / "manifest.json"
    manifest.write_text('{"checked_through":"2026-12-28"}', encoding="utf-8")
    revision = {"tail_manifest": {"path": str(manifest)}, "raw_db": "bars", "benchmark": "index"}
    result = {
        "job_id": "test-v3-market-one",
        "target_date": DAY,
        "status": "completed",
        "raw_status": "completed",
        "coverage": {"passed": fault != "coverage", "target_date": DAY},
        "stock_update": {"validation": {"passed": fault != "raw"}, "target_date": DAY},
        "local_tail_inputs": revision,
    }
    monkeypatch.setattr(market_update, "_run_locked", lambda *a, **kw: result)
    monkeypatch.setattr(market_update, "_publish_pipeline", lambda *a, **kw: None)
    monkeypatch.setattr(market_update, "_recheck_partial", lambda _: {"passed": fault != "recheck"})
    monkeypatch.setattr(
        market_update,
        "input_revision",
        lambda: revision if fault != "revision" else revision | {"raw_db": "other"},
    )
    monkeypatch.setattr(close_tail, "window", lambda target, after: DAY)

    def ensure(target, first, **options):
        if fault == "pause":
            isolated.settings["market"] = False
        if fault != "manifest":
            manifest.write_text('{"checked_through":"2026-12-29"}', encoding="utf-8")
        return {"status": "blocked" if fault == "tail" else "completed", "date": target}

    monkeypatch.setattr(close_tail, "ensure", ensure)
    checked = market_update.run_market_update(result["job_id"], DAY)
    if fault is None:
        assert checked["status"] == "completed" and set(checked["pipeline"]) == {"raw", "tail"}
        assert isolated.marked == [(DAY, result["job_id"])]
    else:
        assert not isolated.marked
        assert checked.get("pipeline_status") != "completed"


def test_scheduled_job_does_not_resubmit_after_verification_or_retry_limit(isolated, monkeypatch):
    isolated.settings["market"] = True
    now = datetime.now(data_api.SHANGHAI)
    monkeypatch.setattr(rt, "_verified", lambda _: {"verified": True})
    assert data_api._automatic_update(now, 15, catch_up=True) is None
    monkeypatch.setattr(rt, "_verified", lambda _: None)
    attempts = [
        {"job_id": f"job-v3-market-{i}", "status": "failed", "target_date": DAY, "origin": "scheduled"}
        for i in range(data_api.SCHEDULED_MAX_ATTEMPTS)
    ]
    monkeypatch.setattr(data_api, "_jobs", lambda: attempts)
    assert data_api._automatic_update(now, 15, catch_up=True) is None
    assert not isolated.calls
