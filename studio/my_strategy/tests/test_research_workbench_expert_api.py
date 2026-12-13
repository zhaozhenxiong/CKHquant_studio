from contextlib import nullcontext
from email.message import Message
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.model_registry import expert_fallback, expert_release
from my_strategy.model_registry.registry import ModelRegistry
from my_strategy.research_workbench import expert_api, expert_hybrid_study, expert_knn_study, expert_replay


@pytest.fixture(autouse=True)
def isolated_training_calendar(tmp_path, monkeypatch):
    """API normalization tests use a local calendar without a production dataset."""
    from my_strategy.research_workbench import expert_config
    path = tmp_path / "calendar.csv"
    days = pd.bdate_range("2024-01-02", "2026-11-20")
    pd.DataFrame({"date": days, "is_trading_day": 1}).to_csv(path, index=False)
    monkeypatch.setitem(expert_config._ARCHIVE, "calendar", path)


def _candidate(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(expert_api, "RUNS", tmp_path)
    monkeypatch.setattr(expert_release, "ARTIFACT_RUNS_ROOT", tmp_path)
    run_id = "fixture-expert-research"
    report = tmp_path / run_id / "reports/expert_research.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({
        "run": {"run_id": run_id},
        "decision": {"state": "research_only", "historical_numerical_gate": False, "point_in_time_verified": False},
        "final_portfolio": {"arm": "fusion"},
    }), encoding="utf-8")
    (report.parent.parent / "status.json").write_text('{"status":"completed"}', encoding="utf-8")
    return run_id, report


def test_bayesian_submit_is_pinned_to_active_production_source(monkeypatch):
    from my_strategy.research_workbench import expert_bayesian_study

    monkeypatch.setattr(expert_api, "_bayesian_overview", lambda _search_kind: {"available": True,
                        "source_run_id": "current-hybrid", "model_as_of": "2026-11-20"})
    monkeypatch.setattr(expert_bayesian_study, "search_identity", lambda spec: dict(spec))
    monkeypatch.setattr(expert_api, "_submit", lambda kind, spec, identity, as_of: (kind, spec, as_of))
    kind, spec, date = expert_api._submit_bayesian({"source_run_id": "current-hybrid", "trials": 48, "seed": 42})
    assert (kind, date, spec["pilot_trials"], spec["input_identity"]["source_run_id"]) == (
        "bayesian", "2026-11-20", 12, "current-hybrid",
    )
    with pytest.raises(expert_api.RouteError) as changed:
        expert_api._submit_bayesian({"source_run_id": "previous-hybrid"})
    assert changed.value.code == "optimization_source_changed"
    with pytest.raises(expert_api.RouteError, match="试验预算"):
        expert_api._submit_bayesian({"trials": True})


def test_weight_job_overview_binds_active_portfolio_and_tracks_only_matching_type(tmp_path, monkeypatch):
    source = "current-hybrid"
    portfolio = {"rebalance_days": 5, "top_n": 10, "max_weight": 0.10, "max_industry_weight": 0.35}
    active = {"status": "production_fallback", "arm": "knn60_multimodal40", "as_of": "2026-11-20",
              "source_run_id": source, "model_id": "current-model", "fallback_manifest_sha256": "a" * 64,
              "portfolio": portfolio.copy()}
    monkeypatch.setattr(expert_api, "RUNS", tmp_path)
    monkeypatch.setattr(expert_api, "current_strategy", lambda: active)
    monkeypatch.setattr(expert_api, "_jobs", lambda: [
        {"kind": "bayesian", "run_id": "old-study", "spec": {}},
        {"kind": "bayesian", "run_id": "weight-study", "spec": {"search_kind": "blend_weight"}},
    ])
    monkeypatch.setattr(expert_api, "_status", lambda job: job["run_id"])
    expert_api.write_json(tmp_path / source / "config" / "study.json", {"portfolio": portfolio})

    weight = expert_api._bayesian_overview("blend_weight")
    assert weight["available"] and weight["latest_job"] == "weight-study"
    assert weight["baseline"] == {"knn_weight_pct": 60} and weight["fixed_portfolio"] == portfolio
    assert weight["defaults"] == {"trials": 24, "seed": 42, "max_trials": 46}
    assert len(weight["search_space"]["knn_weight_pct"]) == 46
    assert expert_api._bayesian_overview()["latest_job"] == "old-study"

    monkeypatch.setattr(expert_api, "_bayesian_engine", lambda mode: SimpleNamespace(search_identity=lambda spec: {"mode": mode, **spec}))
    monkeypatch.setattr(expert_api, "_submit", lambda kind, spec, identity, as_of: spec)
    spec = expert_api._submit_bayesian({"search_kind": "blend_weight", "source_run_id": source})
    assert spec["trials"] == 24 and spec["pilot_trials"] == 0
    assert spec["production_baseline"]["manifest_sha256"] == "a" * 64
    assert spec["input_identity"]["mode"] == "blend_weight"
    with pytest.raises(expert_api.RouteError, match="1 至 46"):
        expert_api._submit_bayesian({"search_kind": "blend_weight", "trials": 47})
    with pytest.raises(expert_api.RouteError, match="混合权重"):
        expert_api._submit_bayesian({"search_kind": "unknown"})
    active["portfolio"]["top_n"] = 9
    assert not expert_api._bayesian_overview("blend_weight")["available"]


def test_joint_job_compares_actual_online_settings_and_pins_scope(monkeypatch):
    from my_strategy.research_workbench import expert_bayesian_joint_study, expert_joint_evolution

    portfolio = {"rebalance_days": 10, "top_n": 5, "max_weight": 0.14, "max_industry_weight": 0.15}
    base = {"status": "production_fallback", "arm": "knn60_multimodal40", "source_run_id": "native-hybrid",
            "release_id": "native-release", "as_of": "2026-11-20", "analysis_start": "2025-03-03"}
    active = base | {"production_source": "tuned_hybrid", "release_id": "active-tuned", "study_run_id": "active-study",
                     "portfolio": portfolio, "blend_policy": {"knn_weight_pct": 82}}

    def scoreable(requested):
        assert requested is base
        return "2026-12-04"

    monkeypatch.setattr(expert_api, "current_strategy", lambda: active)
    monkeypatch.setattr(expert_fallback, "active_hybrid_fallback", lambda: base)
    monkeypatch.setattr(expert_joint_evolution, "latest_evidence_day", scoreable)
    monkeypatch.setattr(expert_api, "_jobs", lambda: [
        {"kind": "bayesian", "run_id": "weights", "spec": {"search_kind": "blend_weight"}},
        {"kind": "bayesian", "run_id": "staging", "spec": {"search_kind": "joint", "registry_context": "staging"}},
        {"kind": "bayesian", "run_id": "combined", "spec": {"search_kind": "joint", "registry_context": "production"}},
    ])
    monkeypatch.setattr(expert_api, "_registry_context", lambda: "production")
    monkeypatch.setattr(expert_api, "_status", lambda job: job["run_id"])
    monkeypatch.setattr(expert_bayesian_joint_study, "search_identity", lambda spec: dict(spec))
    def submit(kind, spec, identity, as_of):
        assert identity == {"inputs": spec["input_identity"], "registry_context": "production"}
        return kind, spec, as_of

    monkeypatch.setattr(expert_api, "_submit", submit)

    view = expert_api._bayesian_overview("joint")
    assert view["baseline"] == {"knn_weight_pct": 82, **portfolio}
    assert view["latest_job"] == "combined" and view["latest_scoreable_date"] == "2026-12-04"
    assert view["date_limits"] == {"min": "2025-03-03", "max": "2026-12-04"}
    assert view["defaults"] == {"trials": 48, "seed": 42, "max_trials": 120,
                                "start": "2025-03-03", "end": "2026-12-04", "pool": "full",
                                "position_caps": expert_bayesian_joint_study.DEFAULT_POSITION_CAPS}
    assert view["search_space"]["max_industry_weight"] == (0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
    kind, spec, as_of = expert_api._submit_bayesian({"search_kind": "joint"})
    assert (kind, as_of, spec["end"], spec["trials"], spec["pilot_trials"]) == (
        "bayesian", "2026-12-04", "2026-12-04", 48, 0,
    )
    assert spec["production_baseline"] == active
    assert (spec["start"], spec["pool"], spec["symbols"], spec["research_only"]) == ("2025-03-03", "full", [], False)
    assert spec["position_caps"] == expert_bayesian_joint_study.DEFAULT_POSITION_CAPS
    fixed_single = {"min_pct": 8, "max_pct": 8, "step_pct": 1}
    _, fixed, _ = expert_api._submit_bayesian({"search_kind": "joint", "position_caps": {"max_weight": fixed_single}})
    assert fixed["input_identity"]["position_caps"] == (
        expert_bayesian_joint_study.DEFAULT_POSITION_CAPS | {"max_weight": fixed_single}
    )
    assert not fixed["research_only"]
    _, pinned, as_of = expert_api._submit_bayesian({"search_kind": "joint", "end": "2026-12-02", "trials": 64})
    assert (pinned["input_identity"]["end"], as_of, pinned["trials"]) == ("2026-12-02", "2026-12-02", 64)
    assert pinned["research_only"]
    _, pinned, as_of = expert_api._submit_bayesian({
        "search_kind": "joint", "start": "2026-03-03", "end": "2026-10-30", "pool": "manual",
        "symbols": [" 002436.sz", "600000.sh", "002436.SZ"],
    })
    assert (pinned["start"], as_of, pinned["symbols"], pinned["research_only"]) == (
        "2026-03-03", "2026-10-30", ["002436.SZ", "600000.SH"], True,
    )
    for body, code in [
        ({"search_kind": "joint", "end": "2026-12-07"}, "optimization_end_unavailable"),
        ({"search_kind": "joint", "start": "2024-10-01"}, "optimization_start_unavailable"),
        ({"search_kind": "joint", "end": "20261204"}, "invalid_optimization"),
        ({"search_kind": "joint", "start": "2026-12-04", "end": "2026-12-01"}, "invalid_optimization"),
        ({"search_kind": "joint", "pool": "manual"}, "invalid_optimization_symbols"),
        ({"search_kind": "joint", "pool": "manual", "symbols": ["002436"]}, "invalid_optimization_symbols"),
        ({"search_kind": "joint", "pool": "full", "symbols": ["002436.SZ"]}, "invalid_optimization_symbols"),
        ({"search_kind": "joint", "pool": "board"}, "invalid_optimization_pool"),
        ({"search_kind": "joint", "research_only": False}, "invalid_optimization"),
        ({"search_kind": "joint", "position_caps": None}, "invalid_optimization_position_caps"),
        ({"search_kind": "joint", "position_caps": {"unknown": fixed_single}}, "invalid_optimization_position_caps"),
        ({"search_kind": "joint", "position_caps": {"max_weight": fixed_single | {"min_pct": True}}},
         "invalid_optimization_position_caps"),
        ({"search_kind": "joint", "position_caps": {"max_weight": fixed_single | {"max_pct": 5}}},
         "invalid_optimization_position_caps"),
        ({"search_kind": "portfolio", "position_caps": {}}, "invalid_optimization"),
        ({"search_kind": "portfolio", "end": "2026-12-04"}, "invalid_optimization"),
    ]:
        with pytest.raises(expert_api.RouteError) as rejected:
            expert_api._submit_bayesian(body)
        assert rejected.value.code == code


def test_joint_preflight_returns_actual_windows_without_submitting(monkeypatch):
    from my_strategy.research_workbench.expert_bayesian_joint_study import position_cap_space

    body = {"search_kind": "joint", "start": "2026-11-21", "pool": "manual", "symbols": ["002436.sz"],
            "end": "2026-12-04", "position_caps": {"max_industry_weight": {"min_pct": 10, "max_pct": 30, "step_pct": 10}}}
    windows = {"custom_development": {"start": "2026-11-23", "end": "2026-11-30", "sessions": 6},
               "historical_replay": {"start": "2026-12-01", "end": "2026-12-04", "sessions": 4}}
    scope = {"request_start": "2026-11-21", "actual_start": "2026-11-23"}
    position_caps, space = position_cap_space(body["position_caps"])
    filled = body | {"symbols": ["002436.SZ"], "research_only": True, "position_caps": position_caps}

    def prepare(payload):
        assert payload == body
        return filled, {"scope": scope, "windows": windows, "position_caps": position_caps,
                        "search_space": space}, "2026-12-04"

    monkeypatch.setattr(expert_api, "_bayesian_request", prepare)
    monkeypatch.setattr(expert_api, "_json_body", lambda _handler, **_kwargs: body)
    monkeypatch.setattr(expert_api, "_submit", lambda *_args: pytest.fail("预览不得提交任务"))
    responses = []
    handler = SimpleNamespace(_json=lambda status, payload: responses.append((status, payload)))
    assert expert_api.handle_post(handler, "/api/expert/bayesian/preflight")
    assert responses.pop() == (200, {
        "settings": {key: filled[key] for key in ("start", "end", "pool", "symbols", "research_only", "position_caps")},
        "position_caps": position_caps, "search_space": space,
        "scope": scope, "windows": windows, "development_folds": ["custom_development"],
        "confirmation_folds": ["historical_replay"],
    })


@pytest.mark.parametrize("search", ["portfolio", "blend_weight", "joint"])
def test_trend_optimization_routes_pin_development_and_exact_incumbent(monkeypatch, search):
    from my_strategy.research_workbench import expert_trend_search
    from my_strategy.research_workbench.expert_bayesian_joint_study import DEFAULT_POSITION_CAPS

    baseline = {"source_run_id": "incumbent", "model_version": "a" * 64, "model_versions": [
        {"fold": "oos_1", "valid_from": "2025-03-03", "valid_through": "2025-09-30"},
        {"fold": "oos_3", "valid_from": "2026-04-01", "valid_through": "2026-07-28"},
        {"fold": "historical_replay", "valid_from": "2026-07-29", "valid_through": "2026-11-20"},
    ]}
    view = {"available": True, "source_run_id": "incumbent", "model_as_of": "2026-11-20",
            "date_limits": {"min": "2025-03-03", "max": "2026-12-04"}, "production_baseline": baseline,
            "defaults": {"position_caps": DEFAULT_POSITION_CAPS}}
    monkeypatch.setattr(expert_api, "_joint_bayesian_overview", lambda: view)
    monkeypatch.setattr(expert_trend_search, "search_identity", lambda spec: {"scope": {"actual_end": spec["end"]}})
    monkeypatch.setattr(expert_trend_search, "preview", lambda spec, identity: {"spec": spec, "identity": identity})
    monkeypatch.setattr(expert_api, "_submit", lambda *args: pytest.fail("预览不应提交任务"))
    body = {"search_kind": search, "trials": 1, "trend": {"mode": "rerank"}}
    result = expert_api._preview_joint_bayesian(body)
    spec = result["spec"]
    assert (spec["start"], spec["end"], spec["research_only"]) == ("2025-03-03", "2026-07-28", True)
    assert spec["production_baseline"] == baseline
    assert spec["search_kind"] == search and spec["trend"]["atr_period"] == 14
    with pytest.raises(expert_api.RouteError) as unavailable:
        expert_api._preview_joint_bayesian(body | {"end": "2026-07-29"})
    assert unavailable.value.code == "optimization_end_unavailable"
    if search != "joint":
        with pytest.raises(expert_api.RouteError) as rejected:
            expert_api._preview_joint_bayesian(body | {"trend": {"mode": "rerank", "search_atr": True}})
        assert rejected.value.code == "invalid_trend_optimization"


def test_trend_optimization_pause_resume_and_completion_are_research_only(tmp_path, monkeypatch):
    from my_strategy.model_registry import expert_tuned_fallback
    from my_strategy.research_workbench import expert_trend_search

    monkeypatch.setattr(expert_api, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(expert_api, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(expert_api.latent_api, "_submission", nullcontext)
    monkeypatch.setattr(expert_api.latent_api, "_process_token", lambda _pid: "live")
    monkeypatch.setattr(expert_tuned_fallback, "record_comparison", lambda *_: pytest.fail("研究结果不得提交生产比较"))
    run = "trend-optimization-fixture"
    folder = expert_api._folder(run)
    folder.mkdir(parents=True)
    task = {"kind": "bayesian", "job_id": run, "run_id": run, "created_at": "2026-12-07", "status": "running",
            "message": "running", "pid": 123, "process_token": "live", "spec": {"trials": 1,
            "search_kind": "joint", "source_run_id": "incumbent", "input_identity": {"same": True},
            "registry_context": expert_api._registry_context(), "trend": {"mode": "rerank"}}}
    expert_api._save_job(task)
    assert expert_api._control_bayesian(run, "pause", {})["pause_requested"] is True

    def execute(*, run_id, spec):
        assert run_id == run and spec == task["spec"]
        if (folder / "bayesian_pause.json").is_file():
            expert_api.write_json(folder / "status.json", {"status": "paused", "phase": "paused"})
            return None
        expert_api.write_json(folder / "status.json", {"status": "completed", "phase": "complete"})
        result = folder / expert_api.BAYESIAN_REPORT
        expert_api.write_json(result, {"search_kind": "joint", "trend": spec["trend"]})
        return result

    monkeypatch.setattr(expert_trend_search, "run", execute)
    expert_api._work(run)
    monkeypatch.setattr(expert_api.latent_api, "_process_token", lambda _pid: None)
    assert expert_api._status(task)["status"] == "paused"
    monkeypatch.setattr(expert_trend_search, "resume_identity", lambda run_id, spec: spec["input_identity"] if run_id == run else {})
    monkeypatch.setattr(expert_api, "_launch", lambda original, *, resume: (original["run_id"], resume))
    assert expert_api._control_bayesian(run, "resume", {}) == (run, True)
    expert_api._work(run)
    assert expert_api._status(task)["status"] == "completed"
    assert not (folder / expert_api.FALLBACK_COMPARISON).exists()


def test_migrated_restore_requires_current_revision_and_explicit_target(monkeypatch):
    from my_strategy.model_registry import strategy_lifecycle
    from my_strategy.research_workbench import expert_lifecycle

    updates = []
    monkeypatch.setattr(strategy_lifecycle, "resolve", lambda _: {"package_id": "a" * 64})
    monkeypatch.setattr(expert_lifecycle, "_refresh_market_views", lambda name: updates.append(name))
    monkeypatch.setattr(strategy_lifecycle, "rollback", lambda **body: {
        "state": "rolled_back" if body.get("expected_target_package_id") == "b" * 64 else "rollback_target_changed"})

    def restore(**body):
        data = json.dumps(body).encode("utf-8")
        responses = []
        handler = SimpleNamespace(_json=lambda status, payload: responses.append((status, payload)),
                                  headers=Message(), rfile=BytesIO(data))
        handler.headers["Content-Type"] = "application/json"
        handler.headers["Content-Length"] = str(len(data))
        assert expert_api.handle_post(handler, "/api/expert/evolution/restore")
        return responses.pop()

    current = {"expected_package_id": "a" * 64, "expected_revision": 2}
    for request in ({"expected_model_id": "legacy"}, {"expected_release_id": "legacy"}, current):
        status, payload = restore(**request)
        assert status == 409 and payload["state"] == "rollback_refresh_required" and payload["message"]
    status, payload = restore(**current, expected_target_package_id="c" * 64)
    assert status == 409 and payload["state"] == payload["code"] == "rollback_target_changed"
    assert payload["message"] and updates == []
    assert restore(**current, expected_target_package_id="b" * 64)[0] == 200
    assert updates == ["production"]


def test_evolution_routes_require_an_explicit_setting_and_current_restore_id(monkeypatch):
    from my_strategy.model_registry import expert_tuned_fallback
    from my_strategy.research_workbench import expert_joint_evolution

    def restore(expected):
        if expected != "current-release":
            raise ValueError("线上版本已经变化。")
        return {"state": "restored", "release_id": "previous-release"}

    settings = {"enabled": True, "promotion_enabled": True, "restorable_release_id": "current-release"}
    from my_strategy.model_registry import strategy_lifecycle
    monkeypatch.setattr(strategy_lifecycle, "resolve", lambda _: None)
    monkeypatch.setattr(expert_joint_evolution, "status", lambda: settings)
    monkeypatch.setattr(expert_joint_evolution, "configure", lambda **changes: changes)
    monkeypatch.setattr(expert_tuned_fallback, "restore_previous", restore)
    responses = []
    handler = SimpleNamespace(_json=lambda status, payload: responses.append((status, payload)))
    endpoint = "/api/expert/evolution"
    assert expert_api.handle_get(handler, endpoint)
    assert responses.pop() == (200, settings)
    for path, body, expected_status, expected_key, expected_value in [
        (endpoint, {"enabled": False}, 200, "enabled", False),
        (endpoint, {"promotion_enabled": False}, 200, "promotion_enabled", False),
        (endpoint, {"enabled": False, "promotion_enabled": True}, 200, "promotion_enabled", True),
        (endpoint, {}, 400, "code", "invalid_evolution_setting"),
        (endpoint, {"enabled": 1}, 400, "code", "invalid_evolution_setting"),
        (endpoint, {"promotion_enabled": None}, 400, "code", "invalid_evolution_setting"),
        (endpoint, {"promotion_enabled": False, "extra": True}, 400, "code", "invalid_evolution_setting"),
        (endpoint + "/restore", {}, 400, "code", "invalid_release"),
        (endpoint + "/restore", {"expected_release_id": "stale-release"}, 409, "code", "restore_unavailable"),
        (endpoint + "/restore", {"expected_release_id": "current-release"}, 200, "release_id", "previous-release"),
    ]:
        data = json.dumps(body).encode("utf-8")
        handler.headers = Message()
        handler.headers["Content-Type"] = "application/json"
        handler.headers["Content-Length"] = str(len(data))
        handler.rfile = BytesIO(data)
        assert expert_api.handle_post(handler, path)
        status, payload = responses.pop()
        assert (status, payload[expected_key]) == (expected_status, expected_value)
        if path == endpoint and status == 200:
            assert payload == body


def test_bayesian_worker_and_control_never_cross_the_promotion_path(tmp_path, monkeypatch):
    from my_strategy.model_registry import expert_tuned_fallback
    from my_strategy.research_workbench import expert_bayesian_study

    monkeypatch.setattr(expert_api, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(expert_api, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(expert_api.latent_api, "_submission", nullcontext)
    monkeypatch.setattr(expert_api.latent_api, "_process_token", lambda _pid: "live")
    monkeypatch.setattr(expert_api, "record_candidate", lambda *args: pytest.fail("optimized trials cannot register"))
    monkeypatch.setattr(expert_fallback, "activate", lambda *args: pytest.fail("optimized trials cannot activate"))
    comparisons = []
    monkeypatch.setattr(expert_tuned_fallback, "record_comparison", comparisons.append)
    monkeypatch.setattr(expert_bayesian_study, "search_identity", lambda _spec: {"same": True})
    run = "bayesian-fixture"
    folder = expert_api._folder(run)
    folder.mkdir(parents=True)
    expert_api.JOBS.mkdir()
    task = {"kind": "bayesian", "job_id": run, "run_id": run, "created_at": "2026-12-03",
            "status": "running", "message": "running", "pid": 123, "process_token": "live",
            "spec": {"trials": 4, "source_run_id": "current-hybrid", "input_identity": {"same": True}}}
    expert_api._save_job(task)
    assert expert_api._control_bayesian(run, "pause", {})["pause_requested"] is True
    assert (folder / "bayesian_pause.json").is_file()

    def paused(*, run_id, spec):
        assert run_id == run and spec == task["spec"]
        expert_api.write_json(folder / "status.json", {"status": "paused", "phase": "paused",
                              "progress": {"completed": 2, "total": 4}})

    monkeypatch.setattr(expert_bayesian_study, "run", paused)
    expert_api._work(run)
    assert comparisons == []
    assert expert_api.latent_api._read(folder / "status.json")["status"] == "paused"
    monkeypatch.setattr(expert_api.latent_api, "_process_token", lambda _pid: None)
    finished = expert_api._status(task)
    assert finished["status"] == "paused" and finished["progress"]["completed"] == 2
    monkeypatch.setattr(expert_api, "_launch", lambda original, *, resume: (original["run_id"], resume))
    assert expert_api._control_bayesian(run, "resume", {}) == (run, True)
    assert not (folder / "bayesian_pause.json").exists()

    monkeypatch.setattr(expert_bayesian_study, "run", lambda **_: folder / expert_bayesian_study.REPORT)
    expert_api._work(run)
    assert comparisons == [folder]


def test_only_approved_release_can_fill_the_main_chart(tmp_path, monkeypatch):
    run_id, report = _candidate(tmp_path, monkeypatch)
    registry = ModelRegistry(tmp_path / "registry.sqlite", snapshot_path=None)
    entry = expert_release.record_candidate(run_id, report, registry)
    assert entry.stage == "candidate"
    assert expert_release.record_candidate(run_id, report, registry).model_id == entry.model_id
    assert expert_release.chart_release(registry)["status"] == "unavailable"
    with pytest.raises((ValueError, FileNotFoundError)):
        expert_release.promote_verified(run_id, registry)
    registry.promote(entry.model_id)
    assert expert_release.chart_release(registry)["status"] == "unavailable"


def test_diagnostic_candidate_replay_is_separate_from_approved_requests(tmp_path, monkeypatch):
    run_id, _ = _candidate(tmp_path, monkeypatch)
    params = {"symbol": "002650.SZ", "start": "2025-09-22", "end": "2025-10-14", "cost": "normal"}
    monkeypatch.setattr(expert_api, "chart_release", lambda: {"status": "unavailable", "reason": "not released"})
    with pytest.raises(expert_api.RouteError) as error:
        expert_api._replay_spec(params | {"release_id": run_id})
    assert error.value.code == "release_unavailable"
    spec = expert_api._replay_spec(params | {"run_id": run_id}, diagnostic=True)
    assert spec["diagnostic"] is True and spec["release"]["status"] == "candidate"
    assert spec["start"] == params["start"] and spec["end"] == params["end"]
    with pytest.raises(expert_api.RouteError) as invalid:
        expert_api._replay_spec(params | {"run_id": run_id, "start": "20250922"}, diagnostic=True)
    assert invalid.value.code == "invalid_scope"


def test_research_settings_normalize_existing_preset_and_custom_scope():
    old = expert_api._study_spec({"preset": "frozen_120"})
    assert old["preset"] == "frozen_v2" and old["commission_bps"] == "3"
    custom = expert_api._study_spec({
        "pool": "manual", "symbols": ["002650.sz", "002436.SZ", "002650.SZ"],
        "start": "2026-04-01", "end": "2026-11-20", "commission_bps": "2.00",
    })
    assert custom["preset"] == "custom" and custom["commission_bps"] == "2"
    assert custom["symbols"] == ["002436.SZ", "002650.SZ"] and custom["end"] == "2026-11-20"
    assert expert_api._study_spec({"seed": 7})["preset"] == "custom"


def test_full_default_uses_latest_cutoff_and_keeps_old_fixed_preset():
    defaults = expert_api._study_defaults()
    assert defaults["pool"] == "full"
    assert defaults["start"] == "2024-10-01"
    assert defaults["frozen_start"] == "2025-03-03"
    assert defaults["date_limits"]["min"] == "2024-01-02"
    assert defaults["date_limits"]["max"] == "2026-11-20"
    assert "冻结研究数据" in defaults["date_limits"]["reason"]
    spec = expert_api._study_spec({"pool": "full"})
    assert (spec["pool"], spec["start"], spec["end"], spec["stock_cap"]) == ("full", "2024-10-01", "2026-11-20", None)
    assert expert_api._study_spec({"pool": "full", "start": "2025-03-03"})["start"] == "2025-03-03"
    assert expert_api._study_spec({"preset": "frozen_120"})["start"] == "2025-03-03"
    assert expert_api._study_spec({"preset": "frozen_120"})["end"] == "2026-07-28"
    expected = {"seed": 42, "rebalance_days": 5, "top_n": 10, "max_weight": 0.1,
                "max_industry_weight": 0.35, "commission_bps": "3", "knn_device": "cuda", "knn_query_chunk": 1024}
    assert {key: defaults[key] for key in expected} == expected
    assert {key: spec[key] for key in expected} == expected


def test_full_training_date_edits_enforce_frozen_input_bounds():
    edited = expert_api._study_spec({"pool": "full", "start": "2024-11-04", "end": "2026-11-19"})
    assert (edited["start"], edited["end"]) == ("2024-11-04", "2026-11-19")
    with pytest.raises(ValueError, match="2026-11-20.*本地行情"):
        expert_api._study_spec({"pool": "full", "end": "2026-12-02"})
    with pytest.raises(ValueError, match="开始日期不能晚于结束日期"):
        expert_api._study_spec({"pool": "full", "start": "2026-11-20", "end": "2026-11-19"})


def test_historical_sector_preflight_blocks_unavailable_ths_before_launch(monkeypatch):
    from my_strategy.research_workbench import expert_config, fuyao_sector

    request = {"pool": "full", "sector_view": True, "sector_provider": "ths_fuyao"}
    preview = {"status": "partial", "last_trade_session": "2026-11-20",
               "selected_symbols": ["002436.SZ"], "blockers": [], "rejections": {}}
    memberships = pd.DataFrame({"stock": ["002436.SZ"], "industry": ["881121.TI"],
                                "effective_from": ["2026-11-20"], "available_at": ["2026-11-20T17:17:00+08:00"]})
    monkeypatch.setattr(expert_api, "_json_body", lambda handler, *, limit: request)
    monkeypatch.setattr(expert_config, "expert_preflight", lambda _spec: preview)
    monkeypatch.setattr(fuyao_sector, "load_latest_snapshot", lambda: {"memberships": memberships})
    monkeypatch.setattr(expert_api, "_submit", lambda *_: pytest.fail("unavailable sector input cannot start training"))
    responses = []
    handler = SimpleNamespace(_json=lambda code, body: responses.append((code, body)))

    assert expert_api.handle_post(handler, "/api/expert/preflight")
    assert responses[-1][0] == 200 and responses[-1][1]["status"] == "blocked"
    assert "CAPCO" in responses[-1][1]["blockers"][-1]
    assert expert_api.handle_post(handler, "/api/expert/runs")
    assert responses[-1][0] == 422 and responses[-1][1]["code"] == "preflight_blocked"
    assert expert_api._study_sector_preflight(request | {"sector_provider": "capco"}, preview) is preview
    memberships.loc[0, "available_at"] = "2026-11-20T14:45:00+08:00"
    assert expert_api._study_sector_preflight(request, preview) is preview


def test_candidate_replay_uses_the_selected_single_expert(tmp_path, monkeypatch):
    run_id, report = _candidate(tmp_path, monkeypatch)
    content = json.loads(report.read_text(encoding="utf-8"))
    content["final_portfolio"]["arm"] = "domestic_gpu"
    report.write_text(json.dumps(content), encoding="utf-8")
    selection = expert_api._replay_spec({"run_id": run_id, "symbol": "002650.SZ", "start": "2025-09-22",
                                        "end": "2025-10-14", "cost": "normal"}, diagnostic=True)
    assert selection["arm"] == selection["release"]["arm"] == "domestic_gpu"


def test_current_strategy_requires_registered_full_pool_evidence(tmp_path, monkeypatch):
    from my_strategy.model_registry import expert_auto_fallback, expert_fallback

    for name in ("active_hybrid_fallback", "active_fallback", "default_fallback"):
        monkeypatch.setattr(expert_fallback, name, lambda: None)
    monkeypatch.setattr(expert_auto_fallback, "current", lambda _registry: None)
    run_id, report = _candidate(tmp_path, monkeypatch)
    registry = ModelRegistry(tmp_path / "registry.sqlite", snapshot_path=None)
    data = json.loads(report.read_text(encoding="utf-8"))
    data["input_coverage"] = {"pool": "full", "first_evaluation_session": "2025-03-03",
                              "last_evaluation_session": "2026-11-20"}
    report.write_text(json.dumps(data), encoding="utf-8")
    entry = expert_release.record_candidate(run_id, report, registry)
    full_version = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
    monkeypatch.setattr("my_strategy.research_workbench.expert_final_fit.verify_final_fit",
                        lambda root: {"run_id": root.name, "model_version": full_version})
    manual_id = "manual-expert"
    manual = tmp_path / manual_id / expert_release.REPORT
    manual.parent.mkdir(parents=True)
    manual.write_text(json.dumps(data | {"run": {"run_id": manual_id}, "input_coverage": {"pool": "manual"}}),
                      encoding="utf-8")
    expert_release.record_candidate(manual_id, manual, registry)
    picked = expert_release.current_strategy(registry)
    assert (picked["status"], picked["run_id"], picked["model_id"]) == ("research_only", run_id, entry.model_id)
    assert (picked["analysis_start"], picked["as_of"]) == ("2025-03-03", "2026-11-20")
    assert picked["model_version"] == full_version and picked["model_id"] == entry.model_id
    assert picked["model_version"] != picked["model_id"]
    assert picked["publication"]["status"] == "unavailable"
    report.write_text(json.dumps(data | {"changed": True}), encoding="utf-8")
    assert expert_release.current_strategy(registry)["status"] == "unavailable"


def test_legacy_production_replay_records_verified_package_and_rejects_stale_revision(monkeypatch):
    from my_strategy.research_workbench import expert_lifecycle
    from my_strategy.model_registry import strategy_lifecycle

    current = {"kind": "expert", "status": "production_fallback", "source_run_id": "legacy",
               "release_id": "legacy", "arm": "fusion", "model_id": "old", "model_version": "a" * 64,
               "portfolio": {"top_n": 5}}
    monkeypatch.setattr(expert_api, "current_strategy", lambda: current)
    monkeypatch.setattr(expert_lifecycle, "resolve_package_backtest", lambda key: current)
    monkeypatch.setattr(strategy_lifecycle, "resolve", lambda name: {"package_id": "b"*64, "revision": 2})
    body = {"symbols": [], "start": "2026-11-18", "end": "2026-11-20", "source_run_id": "legacy",
            "model_version": "a"*64, "package_id": "b"*64, "selection": "production", "lifecycle_revision": 2}
    spec = expert_api._current_replay_spec(body, single=False)
    assert spec["package_id"] == body["package_id"] and spec["lifecycle_revision"] == 2
    with pytest.raises(expert_api.RouteError) as error:
        expert_api._current_replay_spec(body | {"lifecycle_revision": 1}, single=False)
    assert error.value.status == 409
    monkeypatch.setattr(expert_lifecycle, "resolve_package_backtest", lambda key: current | {"portfolio": {"top_n": 8}})
    with pytest.raises(expert_api.RouteError) as error:
        expert_api._current_replay_spec(body, single=False)
    assert error.value.status == 409


def test_unified_replay_scope_pins_current_version_and_normalizes_costs(monkeypatch):
    current = {
        "status": "research_only", "source_run_id": "frozen", "release_id": "frozen", "arm": "fusion",
        "model_id": "registered-id", "model_version": "a" * 64, "research_report_sha256": "hash",
    }
    monkeypatch.setattr(expert_api, "current_strategy", lambda: current)
    dates = {"start": "2026-11-18", "end": "2026-11-20"}
    portfolio = expert_api._current_replay_spec(dates | {"symbols": ["002650.sz", "002436.SZ", "002650.SZ"],
                                                         "initial_cash": 100_000, "commission_bps": "2.00",
                                                         "slippage_bps": 0}, single=False)
    assert portfolio["symbols"] == ["002436.SZ", "002650.SZ"]
    assert portfolio["scope"] == "watchlist" and portfolio["diagnostic"] is True
    assert portfolio["initial_cash"] == 100_000 and portfolio["commission_bps"] == "2" and portfolio["slippage_bps"] == "0"
    assert portfolio["release"]["research_report_sha256"] == "hash" and portfolio["model_id"] == "registered-id"
    assert portfolio["model_version"] == "a" * 64
    single = expert_api._current_replay_spec(dates | {"symbol": "002436.sz"}, single=True)
    assert (single["scope"], single["symbol"], single["source_run_id"]) == ("single_stock", "002436.SZ", "frozen")
    assert expert_api._current_replay_spec(dates | {"symbols": []}, single=False)["symbols"] == []
    filtered = expert_api._current_replay_spec(dates | {
        "symbols": [], "static_name_filter": "archive_non_st_v1",
    }, single=False)
    assert filtered["static_name_filter"] == "archive_non_st_v1"
    with pytest.raises(expert_api.RouteError, match="股票及日期"):
        expert_api._current_replay_spec(dates | {"symbols": [], "run_id": "old"}, single=False)
    with pytest.raises(expert_api.RouteError, match="初始资金"):
        expert_api._current_replay_spec(dates | {"symbols": [], "initial_cash": True}, single=False)


@pytest.mark.parametrize("value", [True, False, "current", "archive_non_st_v2", "../roster.csv", None])
def test_static_name_filter_rejects_ambiguous_request_values(monkeypatch, value):
    monkeypatch.setattr(expert_api, "current_strategy", lambda: {
        "status": "research_only", "source_run_id": "frozen", "release_id": "frozen", "arm": "fusion",
        "model_id": "registered-id", "model_version": "a" * 64, "research_report_sha256": "hash",
    })
    request = {"symbols": [], "start": "2026-11-18", "end": "2026-11-20", "static_name_filter": value}
    with pytest.raises(expert_api.RouteError) as failure:
        expert_api._current_replay_spec(request, single=False)
    assert failure.value.code == "invalid_request"


def test_static_name_filter_is_full_pool_research_only(monkeypatch):
    current = {
        "status": "research_only", "source_run_id": "frozen", "release_id": "frozen", "arm": "fusion",
        "model_id": "registered-id", "model_version": "a" * 64, "research_report_sha256": "hash",
    }
    monkeypatch.setattr(expert_api, "current_strategy", lambda: current)
    dates = {"start": "2026-11-18", "end": "2026-11-20", "static_name_filter": "archive_non_st_v1"}
    with pytest.raises(expert_api.RouteError, match="全池"):
        expert_api._current_replay_spec(dates | {"symbols": ["002436.SZ"]}, single=False)
    with pytest.raises(expert_api.RouteError, match="全池"):
        expert_api._current_replay_spec(dates | {"symbol": "002436.SZ"}, single=True)
    monkeypatch.setattr(expert_api, "current_strategy", lambda: {**current, "status": "approved"})
    with pytest.raises(expert_api.RouteError, match="研究候选"):
        expert_api._current_replay_spec(dates | {"symbols": []}, single=False)


def test_pinned_replay_requires_and_binds_the_sealed_unified_version(tmp_path, monkeypatch):
    run_id, _ = _candidate(tmp_path, monkeypatch)
    request = {"symbols": [], "start": "2026-11-18", "end": "2026-11-20", "source_run_id": run_id}
    with pytest.raises(expert_api.RouteError) as missing:
        expert_api._current_replay_spec(request, single=False)
    assert missing.value.code == "model_version_unavailable"
    full_version = "b" * 64
    manifest_path = tmp_path / run_id / "reports/unified_expert.json"
    manifest_path.write_text(json.dumps({"run_id": run_id, "model_version": full_version}), encoding="utf-8")
    monkeypatch.setattr("my_strategy.research_workbench.expert_final_fit.verify_final_fit",
                        lambda root: {"run_id": run_id, "model_version": full_version,
                                      "research_report_sha256": "sealed-report-hash"})
    spec = expert_api._current_replay_spec(request, single=False)
    assert spec["source_run_id"] == run_id and spec["diagnostic"] is True
    assert spec["model_id"] == run_id and spec["model_version"] == full_version
    assert spec["release"]["research_report_sha256"] == "sealed-report-hash"
    with pytest.raises(expert_api.RouteError) as mismatch:
        expert_api._current_replay_spec(request | {"model_version": "not-the-sealed-version"}, single=False)
    assert mismatch.value.code == "model_version_mismatch"


def test_research_submission_reuses_only_sealed_final_fit_failure(tmp_path, monkeypatch):
    previous_id = "old-research"
    report = tmp_path / previous_id / expert_api.RESEARCH_REPORT
    report.parent.mkdir(parents=True)
    report.write_text("{}", encoding="utf-8")
    previous = {"job_id": previous_id, "run_id": previous_id, "kind": "research", "key": "old-key",
                "spec": {"prediction_key": "prediction-key"}, "status": "failed"}
    monkeypatch.setattr(expert_api, "RUNS", tmp_path)
    monkeypatch.setattr(expert_api, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(expert_api, "_jobs", lambda: [previous])
    monkeypatch.setattr(expert_api, "_status", lambda job: {"status": "failed"} if job["run_id"] == previous_id else {**job, "status": "running"})
    monkeypatch.setattr(expert_api.latent_api, "_submission", nullcontext)
    monkeypatch.setattr(expert_api.latent_api, "_process_token", lambda pid: "token")
    names = iter(("new-research", "ordinary-failure-research"))
    monkeypatch.setattr(expert_api, "make_run_id", lambda *args: next(names))

    class Process:
        pid = 123

    class Thread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

    monkeypatch.setattr(expert_api.subprocess, "Popen", lambda *args, **kwargs: Process())
    monkeypatch.setattr(expert_api, "Thread", Thread)
    reused = expert_api._submit("research", {"prediction_key": "prediction-key"}, {"request": 1}, "2026-11-20")
    assert reused["reuse_run_id"] == previous_id
    report.unlink()
    fresh = expert_api._submit("research", {"prediction_key": "prediction-key"}, {"request": 2}, "2026-11-20")
    assert fresh["reuse_run_id"] is None


def test_candidate_submission_reuses_completed_parent_identity(monkeypatch):
    from my_strategy.research_workbench import expert_candidates

    parent = {"job_id": "job-parent", "run_id": "parent-backtest", "kind": "replay",
              "spec": {"scope": "watchlist", "symbols": [], "start": "2026-11-18", "end": "2026-11-27",
                       "source_run_id": "research", "model_version": "version", "input_identity": {"old": True}}}
    monkeypatch.setattr(expert_api, "_jobs", lambda: [parent])
    monkeypatch.setattr(expert_api, "_status", lambda job: {**job, "status": "completed"})
    monkeypatch.setattr(expert_api, "_result", lambda run_id, kind: (None, {
        "source": {"scope": "watchlist"}, "accounts": {"full_pool": {}},
    }))
    monkeypatch.setattr(expert_replay, "replay_identity", lambda spec: {"candidate_of": spec["candidate_of"]})
    binding = {"start_date": "2026-11-18", "signal_date": "2026-11-20", "trade_date": "2026-11-23"}
    monkeypatch.setattr(expert_candidates, "bind_parent", lambda _root: binding)
    monkeypatch.setattr(expert_candidates, "verify_parent_inputs", lambda _root, _identity: binding)
    captured = {}

    def submit(kind, spec, identity, end):
        captured.update(kind=kind, spec=spec, identity=identity, end=end)
        return {"run_id": "candidate-replay", "status": "queued"}

    monkeypatch.setattr(expert_api, "_submit", submit)
    result = expert_api._submit_candidates({"backtest_run_id": "parent-backtest"})
    assert result["run_id"] == "candidate-replay"
    assert captured["kind"] == "replay" and captured["end"] == "2026-11-20"
    assert captured["spec"]["plan_next"] is True
    assert captured["spec"]["candidate_of"] == "parent-backtest"
    assert captured["spec"]["parent_binding"] == binding
    assert captured["spec"]["model_version"] == "version"
    assert captured["spec"]["input_identity"] == {"candidate_of": "parent-backtest"}
    assert parent["spec"]["input_identity"] == {"old": True}
    monkeypatch.setattr(expert_api, "_result", lambda run_id, kind: (None, {
        "source": {"scope": "watchlist", "static_name_filter": {"mode": "archive_non_st_v1"}},
        "accounts": {"full_pool": {}},
    }))
    with pytest.raises(expert_api.RouteError) as static_parent:
        expert_api._submit_candidates({"backtest_run_id": "parent-backtest"})
    assert static_parent.value.code == "invalid_parent_backtest"
    with pytest.raises(expert_api.RouteError) as invalid:
        expert_api._submit_candidates({"backtest_run_id": "parent-backtest", "plan_next": True})
    assert invalid.value.code == "invalid_request"


def test_online_knn_worker_never_registers_multimodal_candidate(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    root = runs / "knn-job"
    root.mkdir(parents=True)
    monkeypatch.setattr(expert_api, "RUNS", runs)
    monkeypatch.setattr(expert_api, "JOBS", tmp_path / "jobs")
    job = {
        "job_id": "knn-job", "run_id": "knn-job", "kind": "research", "status": "running",
        "spec": {"engine": "online_knn", "research": {"pool": "full"}, "prediction_identity": {"pinned": True}},
    }
    expert_api._save_job(job)
    monkeypatch.setattr(expert_knn_study, "prediction_identity", lambda spec: {"pinned": True})
    called = {}

    def train(*, run_id, spec):
        called["training"] = (run_id, spec)
        return root / expert_api.RESEARCH_REPORT

    monkeypatch.setattr(expert_knn_study, "run", train)
    monkeypatch.setattr(expert_fallback, "activate", lambda folder: {"activated": True, "run_id": folder.name})
    monkeypatch.setattr(
        expert_api, "record_candidate",
        lambda *args: pytest.fail("纯 KNN 不应登记为多模态候选"),
    )
    expert_api._work("knn-job")
    assert called["training"] == ("knn-job", {"pool": "full"})
    assert json.loads((root / "status.json").read_text(encoding="utf-8"))["status"] == "completed"


@pytest.mark.parametrize(("end", "trend", "activate"), [
    ("2026-11-20", False, True), ("2026-11-18", False, False), ("2026-11-20", True, False),
])
def test_hybrid_worker_checks_fallback_only_for_standard_full_dates(tmp_path, monkeypatch, end, trend, activate):
    runs = tmp_path / "runs"
    root = runs / "hybrid-job"
    root.mkdir(parents=True)
    monkeypatch.setattr(expert_api, "RUNS", runs)
    monkeypatch.setattr(expert_api, "JOBS", tmp_path / "jobs")
    spec = {"pool": "full", "knn_device": "cuda", "start": "2025-03-03", "end": end}
    if trend:
        spec["trend_training"] = True
    job = {
        "job_id": "hybrid-job", "run_id": "hybrid-job", "kind": "research", "status": "running",
        "spec": {"engine": "hybrid", "research": spec,
                 "prediction_identity": {"pinned": True}},
    }
    expert_api._save_job(job)
    monkeypatch.setattr(expert_hybrid_study, "prediction_identity", lambda spec: {"pinned": True})
    called = {}

    def train(*, run_id, spec):
        called["training"] = (run_id, spec)
        return root / expert_api.RESEARCH_REPORT

    monkeypatch.setattr(expert_hybrid_study, "run", train)
    monkeypatch.setattr(expert_fallback, "activate", lambda folder: called.setdefault("activation", folder.name))
    monkeypatch.setattr(expert_api, "record_candidate", lambda *args: pytest.fail("混合任务不应写入被指针遮蔽的普通候选"))
    expert_api._work("hybrid-job")
    assert called == {"training": ("hybrid-job", spec)} | ({"activation": "hybrid-job"} if activate else {})
    assert json.loads((root / "status.json").read_text(encoding="utf-8"))["status"] == "completed"


def test_trend_study_defaults_are_pinned_to_current_combination():
    spec = expert_api._study_spec({"trend_training": True})
    assert (spec["pool"], spec["start"], spec["end"]) == ("full", "2025-01-02", "2026-11-20")
    assert (spec["trend_atr_period"], spec["trend_multiplier"], spec["sector_provider"]) == (14, 3.0, "capco")
    assert (spec["rebalance_days"], spec["top_n"], spec["max_weight"], spec["max_industry_weight"]) == (10, 5, 0.15, 0.15)


def test_conditioned_replay_pins_trend_and_rejects_a_second_overlay(monkeypatch):
    trend = {"atr_period": 14, "multiplier": 3.0, "knn_weight_pct": 68}
    strategy = {"status": "research_only", "arm": "knn60_multimodal40", "model_id": "trend",
                "model_version": "a" * 64, "source_run_id": "trend", "release_id": "trend", "trend_training": trend}
    monkeypatch.setattr(expert_api, "_pinned_strategy", lambda *_: strategy)
    body = {"symbols": [], "start": "2025-03-03", "end": "2025-04-03"}
    assert expert_api._current_replay_spec(body, single=False)["release"]["trend_training"] == trend
    with pytest.raises(expert_api.RouteError, match="版本绑定"):
        expert_api._current_replay_spec(body | {"supertrend_filter": True}, single=False)


def test_hybrid_submission_freezes_device_and_weight_identity(tmp_path, monkeypatch):
    captured = {}

    class Handler:
        headers = Message()
        headers["Content-Type"] = "application/json"

    body = {"pool": "full", "knn_device": "cuda", "knn_query_chunk": 64}
    raw = json.dumps(body).encode()
    Handler.headers["Content-Length"] = str(len(raw))
    handler = Handler()
    handler.rfile = __import__("io").BytesIO(raw)
    handler._json = lambda status, payload: captured.setdefault("response", (status, payload))
    monkeypatch.setattr(expert_api, "_submit", lambda kind, spec, identity, end: captured.update(
        kind=kind, spec=spec, identity=identity, end=end,
    ) or {"status": "queued"})

    class Preflight:
        def __call__(self, spec):
            assert not {"knn_device", "knn_query_chunk", "top_n"}.intersection(spec)
            return {"status": "ready", "blockers": [], "rejections": {}}

    import my_strategy.research_workbench.expert_config as config

    monkeypatch.setattr(config, "expert_preflight", Preflight())
    monkeypatch.setattr(config, "verify_full_preflight", lambda spec, preview, stage, manifest: preview)
    monkeypatch.setattr(expert_hybrid_study.research, "_full_freeze", lambda spec: (tmp_path, {}))
    monkeypatch.setattr(expert_hybrid_study.research, "prediction_identity", lambda spec: {
        "spec": spec, "research": {"code_sha256": {}},
    })
    assert expert_api.handle_post(handler, "/api/expert/runs")
    assert captured["spec"]["engine"] == "hybrid"
    assert captured["spec"]["research"]["knn_device"] == "cuda"
    assert captured["spec"]["prediction_identity"]["hybrid"]["knn_weight"] == 0.6
    assert captured["spec"]["prediction_identity"]["hybrid"]["multimodal_weight"] == 0.4
    assert captured["spec"]["prediction_identity"]["knn"]["query_chunk"] == 64

def test_replay_status_exposes_worker_progress(tmp_path, monkeypatch):
    run_id = "replay-progress"
    root = tmp_path / run_id
    root.mkdir()
    (root / "status.json").write_text(json.dumps({
        "status": "running", "phase": "portfolio", "message": "正在回放全池账户 3/8 个交易日。",
        "progress": {"completed": 3, "total": 8, "percent": 36.25},
    }), encoding="utf-8")
    monkeypatch.setattr(expert_api, "RUNS", tmp_path)
    monkeypatch.setattr(expert_api.latent_api, "_process_token", lambda pid: "worker-token")
    job = {
        "job_id": run_id, "run_id": run_id, "kind": "replay", "created_at": "2026-11-27T00:00:00+08:00",
        "status": "running", "message": "正在启动任务。", "pid": 123, "process_token": "worker-token",
    }
    snapshot = expert_api._status(job)
    assert snapshot["status"] == "running"
    assert snapshot["progress"] == {"completed": 3, "total": 8, "percent": 36.25}
    assert snapshot["message"] == "正在回放全池账户 3/8 个交易日。"
    assert snapshot["replay_source"] == {"source_run_id": None, "model_version": None, "approval": None}

    (root / "status.json").write_text(json.dumps({"status": "completed", "phase": "complete"}), encoding="utf-8")
    (root / expert_api.REPLAY_REPORT).parent.mkdir()
    (root / expert_api.REPLAY_REPORT).write_text("{}", encoding="utf-8")
    job["status"] = "completed"
    completed = expert_api._status(job)
    assert completed["message"] == "回测结果已就绪。"
    assert completed["progress"] == {"completed": 1, "total": 1, "percent": 100.0}


@pytest.mark.parametrize(("approval", "model_version"), [("production_fallback", None), ("candidate", "a" * 64)])
def test_replay_submission_and_status_publish_only_validated_source_identity(tmp_path, monkeypatch, approval, model_version):
    from my_strategy.research_workbench import expert_replay_coverage

    run_id = "portfolio-fixture"
    spec = {
        "source_run_id": "frozen-research", "model_version": model_version, "end": "2026-12-02",
        "release": {"status": approval, "private_config": "internal"},
    }
    monkeypatch.setattr(expert_api, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(expert_api, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(expert_api, "make_run_id", lambda *_: run_id)
    monkeypatch.setattr(expert_api, "_json_body", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(expert_api, "_current_replay_spec", lambda *_args, **_kwargs: spec)
    monkeypatch.setattr(expert_replay_coverage, "describe", lambda _spec: {"status": "ready"})
    monkeypatch.setattr(expert_replay, "replay_identity", lambda _spec: {"paths": "private"})
    monkeypatch.setattr(expert_api.latent_api, "_submission", nullcontext)
    monkeypatch.setattr(expert_api.latent_api, "_process_token", lambda _pid: "worker-token")
    monkeypatch.setattr(expert_api.subprocess, "Popen", lambda *_args, **_kwargs: SimpleNamespace(pid=123))
    monkeypatch.setattr(expert_api, "Thread", lambda **_kwargs: SimpleNamespace(start=lambda: None))
    responses = []
    handler = SimpleNamespace(_json=lambda status, payload: responses.append((status, payload)))

    assert expert_api.handle_post(handler, "/api/expert/portfolio-replays")
    status, public = responses.pop()
    assert status == 202
    assert public["replay_source"] == {
        "source_run_id": "frozen-research", "model_version": model_version, "approval": approval,
    }
    assert "spec" not in public and "private" not in json.dumps(public)
    assert expert_api.handle_get(handler, public["status_url"])
    assert responses.pop() == (200, {key: value for key, value in public.items() if key != "cached"})

    job = json.loads(expert_api._job_file(run_id).read_text(encoding="utf-8"))
    job.update(status="queued")
    job.pop("pid")
    job.pop("process_token")
    expert_api._save_job(job)
    assert expert_api.handle_get(handler, public["status_url"])
    assert responses.pop()[1]["replay_source"] == public["replay_source"]

    expert_api._save_job(job | {"run_id": "some-other-run"})
    assert expert_api.handle_get(handler, public["status_url"])
    assert responses.pop()[0] == 404


def test_explicit_source_can_resolve_the_active_verified_fallback(monkeypatch):
    active = {"status": "production_fallback", "source_run_id": "frozen-research", "model_version": None,
              "release_id": "production-release", "model_id": "production-release", "arm": "knn60_multimodal40"}
    monkeypatch.setattr(expert_api, "current_strategy", lambda: active)
    spec = expert_api._current_replay_spec({"symbol": "002436.SZ", "start": "2026-09-02", "end": "2026-12-02",
                                           "source_run_id": "frozen-research"}, single=True)
    assert spec["release"] == active and spec["diagnostic"] is False
    with pytest.raises(expert_api.RouteError) as mismatch:
        expert_api._pinned_strategy("frozen-research", "a" * 64)
    assert mismatch.value.code == "model_version_mismatch"


def test_single_stock_job_exposes_resumable_request_without_saved_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(expert_api, "RUNS", tmp_path)
    spec = {"scope": "single_stock", "symbol": "002436.SZ", "start": "2026-09-02",
            "end": "2026-12-02", "cost": "normal", "input_identity": {"paths": "private"}}
    state = expert_api._status({"status": "failed", "kind": "replay", "job_id": "test-job",
                                "run_id": "test-job", "created_at": "2026-12-03", "message": "failed", "spec": spec})
    assert state["replay_request"] == {key: value for key, value in spec.items() if key != "input_identity"}
    assert "private" not in json.dumps(state)


def test_joint_job_finishes_only_after_production_comparison_is_sealed(tmp_path, monkeypatch):
    from my_strategy.research_workbench.expert_bayesian_joint_study import DEFAULT_POSITION_CAPS, position_cap_space

    monkeypatch.setattr(expert_api, "RUNS", tmp_path)
    folder = tmp_path / "joint-fixture"
    report = folder / expert_api.BAYESIAN_REPORT
    report.parent.mkdir(parents=True)
    report.write_text("{}", encoding="utf-8")
    (folder / "status.json").write_text('{"status":"completed"}', encoding="utf-8")
    job = {"job_id": folder.name, "run_id": folder.name, "kind": "bayesian", "status": "running",
           "message": "running", "created_at": "2026-12-04", "spec": {"search_kind": "joint"}}
    assert expert_api._status(job)["status"] == "failed"
    (folder / expert_api.FALLBACK_COMPARISON).write_text('{"state":"not_replaced"}', encoding="utf-8")
    status = expert_api._status(job)
    assert status["status"] == "completed"
    assert status["settings"]["position_caps"] == DEFAULT_POSITION_CAPS
    archived, _ = position_cap_space({"max_weight": {"min_pct": 10, "max_pct": 15, "step_pct": 5}})
    job["spec"]["input_identity"] = {"position_caps": archived}
    assert expert_api._status(job)["settings"]["position_caps"] == archived


def test_market_run_catalog_lists_ui_and_completed_cli_sector_replays(tmp_path, monkeypatch):
    jobs = [
        {"job_id": "research", "run_id": "research", "kind": "research", "created_at": "2026-11-27T03:00:00+08:00"},
        {"job_id": "running", "run_id": "running", "kind": "replay", "created_at": "2026-11-27T02:00:00+08:00"},
        {"job_id": "next", "run_id": "next", "kind": "replay", "created_at": "2026-11-27T01:30:00+08:00"},
        {"job_id": "full", "run_id": "full", "kind": "replay", "created_at": "2026-11-27T01:00:00+08:00"},
        {"job_id": "single", "run_id": "single", "kind": "replay", "created_at": "2026-11-27T00:00:00+08:00"},
    ]
    reports = {
        "full": {
            "mode": "expert_watchlist", "accounts": {"full_pool": {"downloads": {"daily": "sealed-daily"}}},
            "coverage": {"requested_start": "2026-02-03", "requested_end": "2026-11-27", "model_end": "2026-11-18"},
            "source": {"model_id": "hybrid-model", "cost": "normal"},
            "sector_resonance": {"status": "available"},
        },
        "single": {"accounts": {"single_stock": {}}},
        "next": {"source": {"plan_next": True}, "accounts": {"full_pool": {}}},
    }
    cli = tmp_path / "cli"
    (cli / "reports").mkdir(parents=True)
    (cli / "status.json").write_text('{"status":"completed"}', encoding="utf-8")
    (cli / "reports/expert_stock_replay.json").write_text(json.dumps({
        "mode": "expert_portfolio",
        "run": {"run_id": "cli", "task": expert_replay.TASK, "created_at": "2026-11-30T12:38:02+08:00"},
        "coverage": {"requested_start": "2026-11-23", "requested_end": "2026-11-26",
                     "model_start": "2026-11-23", "model_end": "2026-11-25"},
        "source": {"arm": "knn60_multimodal40", "model_id": "hybrid-cli", "cost": "normal"},
        "ledger_scope": {"start": "2026-11-20", "end": "2026-11-26", "sessions": 3},
        "ledger_metrics": {"total_return": 0.01},
        "sector_resonance": {"status": "available"},
    }), encoding="utf-8")
    ui_daily = tmp_path / "full/backtests/custom/full_pool_normal_daily.parquet"
    cli_daily = cli / "backtests/custom/knn60_multimodal40_normal_daily.parquet"
    for path, run_id, dates in [
        (ui_daily, "full", ["2026-02-03", "2026-11-20"]),
        (cli_daily, "cli", ["2026-11-20", "2026-11-23", "2026-11-26"]),
    ]:
        path.parent.mkdir(parents=True)
        pd.DataFrame({"run_id": run_id, "date": dates}).to_parquet(path, index=False)
    (tmp_path / "unfinished").mkdir()
    monkeypatch.setattr(expert_api, "RUNS", tmp_path)
    monkeypatch.setattr(expert_api, "_jobs", lambda: jobs)
    monkeypatch.setattr(expert_api, "_status", lambda job: {"status": "running" if job["run_id"] == "running" else "completed"})
    monkeypatch.setattr(expert_api, "_result", lambda run_id, kind: (tmp_path / run_id, reports[run_id]))
    assert expert_api._market_runs() == {"runs": [{
        "run_id": "cli", "created_at": "2026-11-30T12:38:02+08:00", "origin": "cli",
        "start": "2026-11-23", "end": "2026-11-26", "model_version": "hybrid-cli",
        "requested_start": "2026-11-23", "requested_end": "2026-11-26",
        "actual_start": "2026-11-23", "actual_end": "2026-11-26",
        "cost": "normal", "sector_status": "available", "portfolio": None,
    }, {
        "run_id": "full", "created_at": "2026-11-27T01:00:00+08:00", "origin": "ui",
        "start": "2026-02-03", "end": "2026-11-20", "model_version": "hybrid-model",
        "requested_start": "2026-02-03", "requested_end": "2026-11-27",
        "actual_start": "2026-02-03", "actual_end": "2026-11-20",
        "cost": "normal", "sector_status": "available", "portfolio": None,
    }], "pagination": {"page": 1, "pages": 1, "total": 2, "page_size": 30}}
    ui_daily.unlink()
    ui = expert_api._market_runs()["runs"][1]
    assert ui["actual_start"] is ui["actual_end"] is ui["end"] is None


@pytest.mark.parametrize("value", ["3%", -2, False, None, float("nan")])
def test_research_rejects_ambiguous_commission_values(value):
    with pytest.raises(expert_api.RouteError) as failure:
        expert_api._study_spec({"commission_bps": value})
    assert failure.value.code == "invalid_commission"
