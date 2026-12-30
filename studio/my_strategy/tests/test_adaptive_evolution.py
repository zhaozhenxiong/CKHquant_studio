"""Isolated tests for the V3 research API, evidence checks and close scheduler."""

from email.message import Message
from io import BytesIO
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.research_workbench import adaptive_evolution as api
from my_strategy.research_workbench import allocation_evolution, flexible_evolution
from my_strategy.research_workbench.runner import write_json


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    source = {
        "model_id": "model",
        "package_id": "package",
        "as_of": "2026-12-28",
        "ledger": "ledger",
    }
    flags = {"enabled": True, "training_enabled": True, "rag_round_enabled": True}
    launched = []
    monkeypatch.setattr(api, "HOME", tmp_path)
    monkeypatch.setattr(api, "QUEUE", tmp_path / "queue.json")
    monkeypatch.setattr(api, "INDEX", tmp_path / "current.json")
    monkeypatch.setattr(api.latent_api, "_run_folder", lambda run_id: tmp_path / run_id)
    monkeypatch.setattr(api.inputs, "binding", lambda: dict(source))
    monkeypatch.setattr(api.adaptive_study, "code", lambda: {"study": "v1"})
    monkeypatch.setattr(
        api.adaptive_study.execution,
        "execution_evidence_identity",
        lambda: {"market": "v1"},
    )
    monkeypatch.setattr(
        api.adaptive_scores, "policy_id", lambda data: "rule-" + data["package_id"]
    )
    monkeypatch.setattr(api.evolution, "_alive", lambda _: False)
    monkeypatch.setattr(api.evolution, "_state", lambda: flags)
    monkeypatch.setattr(api.adaptive_settings.ml_evolution, "SETTINGS", tmp_path / "settings.json")
    monkeypatch.setattr(api.adaptive_settings.ml_evolution.experiment, "HOME", tmp_path)
    monkeypatch.setattr(api.evolution, "_latest_update", dict)
    monkeypatch.setattr(api.evolution, "_ready_target", lambda _: source["as_of"])
    monkeypatch.setattr(api, "run", lambda *_: pytest.fail("no actual experiment"))
    monkeypatch.setattr(
        api.research_queue,
        "launch",
        lambda path, job, module, flag: launched.append(job),
    )
    return SimpleNamespace(root=tmp_path, source=source, flags=flags, launched=launched)


def _handler(body=b"{}", *, read_only=False, version="v3", kind="application/json"):
    headers = Message()
    headers["Content-Length"] = str(len(body))
    headers["Content-Type"] = kind
    headers["X-KHQuant-Release"] = version
    server = SimpleNamespace(release={"release_id": "v3", "read_only": read_only})
    responses = []
    return SimpleNamespace(
        headers=headers,
        server=server,
        rfile=BytesIO(body),
        responses=responses,
        _json=lambda *args: responses.append(args),
    )


def _publish(box, fault=None):
    request = api.request_for(dict(box.source))
    day = box.source["as_of"]
    run = box.root / "result"
    study = box.root / "study/reports/summary.json"
    write_json(study, {"run_id": "study", "research_only": True})
    receipt = {
        "run_id": "scores",
        "status": "completed",
        "as_of": day,
        "policy": request["policy"],
    }
    write_json(box.root / "scores/status.json", receipt)
    summary = {
        **box.source,
        "run_id": run.name,
        "request": request,
        "research_only": True,
        "study_run": "study",
        "study_digest": api.inputs.sha(study),
        "score_run": "scores",
        "score_receipt": api.stable_hash(receipt),
        "coverage": {"live": 2},
        "history": [{"date": day, "fold": "live"}],
    }
    stocks = {
        "run_id": run.name,
        "stocks": [{"date": day, "stock": code} for code in ("000001.SZ", "600000.SH")],
    }
    if fault == "date":
        summary["history"][0]["date"] = "2026-12-25"
    elif fault == "history":
        summary["history"] = []
    elif fault == "model":
        summary["model_id"] = "archived"
    elif fault == "duplicate":
        stocks["stocks"][1]["stock"] = stocks["stocks"][0]["stock"]
    elif fault == "scope":
        summary["research_only"] = False
    elif fault == "coverage":
        summary["coverage"]["live"] = 3
    elif fault == "stocks":
        stocks["run_id"] = "other"
    elif fault == "stock_day":
        stocks["stocks"][1]["date"] = "2026-12-25"
    elif fault == "source":
        summary["request"] = dict(request, policy="another")
    write_json(run / "reports/summary.json", summary)
    write_json(run / "reports/stocks.json", stocks)
    write_json(run / "reports/diagnostics.json", {"diagnostics_only": True})
    files = {key: api.inputs.sha(run / "reports" / key) for key in api.FILES}
    if fault == "manifest":
        files.pop("diagnostics.json")
    index = {
        "run_id": run.name,
        "status": "completed",
        "key": api.stable_hash(request),
        "files": files,
    }
    write_json(run / "status.json", index)
    write_json(api.INDEX, index)
    if fault == "study":
        write_json(study, {"run_id": "other"})
    elif fault == "scores":
        write_json(box.root / "scores/status.json", dict(receipt, status="failed"))
    elif fault == "digest":
        write_json(run / "reports/diagnostics.json", {})
    elif fault == "status":
        write_json(run / "status.json", dict(index, status="failed"))
    return index, request


def test_get_is_read_only_and_filters_only_verified_stocks(sandbox):
    assert api.overview()["status"] == "missing"
    assert not list(sandbox.root.iterdir())
    _publish(sandbox)
    before = {p: p.stat().st_mtime_ns for p in sandbox.root.rglob("*")}
    h = _handler(read_only=True)
    api.handle_get(h, "stock=000001.SZ")
    status, result = h.responses[0]
    assert status == 200 and result["status"] == "ready"
    assert result["research_only"] and not result["can_run"] and "request" not in result
    assert [s["stock"] for s in result["stocks"]] == ["000001.SZ"]
    assert api.overview("000001.BJ")["stocks"] == []
    assert len(api.overview()["stocks"]) == 2
    assert before == {p: p.stat().st_mtime_ns for p in sandbox.root.rglob("*")}
    assert not sandbox.launched


@pytest.mark.parametrize(
    "query",
    [
        "stock",
        "stock=",
        "symbol=000001.SZ",
        "stock=../a",
        "stock=000001.SZ&stock=600000.SH",
        "stock=000001.SZ&run=1",
    ],
)
def test_get_rejects_unscoped_requests(sandbox, query):
    h = _handler()
    api.handle_get(h, query)
    assert h.responses[0][0] == 400 and not sandbox.launched


@pytest.mark.parametrize(
    ("kwargs", "status"),
    [
        ({"read_only": True}, 403),
        ({"version": "old"}, 409),
        ({"kind": "text/plain"}, 400),
        ({"body": b"[]"}, 400),
        ({"body": b""}, 400),
        ({"body": b"{}" + b" " * 1023}, 400),
        ({"body": b'{"action":"promote"}'}, 400),
        ({"body": b"{"}, 400),
        ({"body": b"\xff"}, 400),
    ],
)
def test_invalid_post_never_queues_a_job(sandbox, kwargs, status):
    h = _handler(**kwargs)
    api.handle_post(h)
    assert h.responses[0][0] == status and not sandbox.launched
    assert not api.QUEUE.exists()


def test_manual_post_requires_idle_training_and_queue(sandbox, monkeypatch):
    h = _handler()
    monkeypatch.setattr(api.evolution, "_alive", lambda _: True)
    assert not api.dispatch()
    api.handle_post(h)
    assert h.responses[-1][0] == 409 and not sandbox.launched
    monkeypatch.setattr(api.evolution, "_alive", lambda _: False)
    write_json(api.QUEUE, {"state": "starting", "started_at": api.time.time()})
    assert not api.dispatch()
    h = _handler()
    api.handle_post(h)
    assert h.responses[0][0] == 409 and not sandbox.launched
    write_json(api.QUEUE, {})
    h = _handler()
    api.handle_post(h)
    assert h.responses[0][0] == 202 and len(sandbox.launched) == 1


@pytest.mark.parametrize(
    "fault",
    [
        "manifest",
        "date",
        "history",
        "model",
        "duplicate",
        "scope",
        "coverage",
        "stocks",
        "stock_day",
        "source",
        "study",
        "scores",
        "digest",
        "status",
    ],
)
def test_index_summary_and_parent_evidence_must_match(sandbox, fault):
    index, request = _publish(sandbox, fault)
    with pytest.raises(ValueError):
        api._read_result(index, request)
    assert api.overview()["status"] == "stale"
    assert not sandbox.launched


def test_automatic_dispatch_keys_include_close_and_implementation(sandbox, monkeypatch):
    index, _ = _publish(sandbox)
    assert not api.dispatch()
    sandbox.source["as_of"] = "2026-12-29"
    assert api.overview()["status"] == "stale" and api.dispatch()
    assert sandbox.launched[-1]["key"] != index["key"]
    sandbox.source["as_of"] = "2026-12-28"
    monkeypatch.setattr(api.adaptive_study, "code", lambda: {"study": "v2"})
    assert api.dispatch() and sandbox.launched[-1]["key"] != index["key"]
    for flag in sandbox.flags:
        sandbox.flags[flag] = False
        assert not api.dispatch()
        sandbox.flags[flag] = True
    monkeypatch.setattr(api.adaptive_settings, "automatic", lambda: False)
    assert not api.dispatch() and len(sandbox.launched) == 2


def test_retry_budget_backoff_and_manual_reset(sandbox):
    assert api.dispatch()
    job = sandbox.launched.pop()
    key = job["key"]
    entry = job["attempts"][key]
    job.update(state="failed", message="test failure")
    entry.update(attempt=1, retry_at=api.time.time() + 900, stage="paired")
    write_json(api.QUEUE, job)
    assert api.overview()["status"] == "failed" and not api.dispatch()
    entry.update(retry_at=0)
    write_json(api.QUEUE, job)
    assert api.dispatch() and sandbox.launched[-1]["attempts"][key]["stage"] == "paired"
    entry.update(attempt=api.research_queue.MAX_ATTEMPTS)
    write_json(api.QUEUE, job)
    assert not api.dispatch()
    assert api.dispatch(manual=True) and sandbox.launched[-1]["attempts"][key] == {}


def test_recovery_requires_matching_verified_close(sandbox, monkeypatch):
    monkeypatch.setattr(api.evolution, "_latest_update", dict)
    monkeypatch.setattr(api.evolution, "_ready_target", lambda _: "2026-12-28")
    monkeypatch.setattr(
        api.rotation_control, "_latest", lambda: {"as_of": "2026-12-25"}
    )
    api.recover()
    assert not sandbox.launched
    monkeypatch.setattr(
        api.rotation_control, "_latest", lambda: {"as_of": "2026-12-28"}
    )
    api.recover()
    assert len(sandbox.launched) == 1


@pytest.mark.parametrize("legacy_enabled", [False, True])
@pytest.mark.parametrize("first", ["ml", "adaptive"])
def test_autoresearch_switches_inherit_once_then_remain_independent(sandbox, legacy_enabled, first):
    settings = api.adaptive_settings
    ml = settings.ml_evolution
    if not legacy_enabled:
        write_json(ml.SETTINGS, {"enabled": False})
    original = dict(sandbox.flags)
    projected = api.overview(read_only=True)["settings"]
    assert projected["automatic"] is legacy_enabled and projected["inherited"]
    assert projected["dependencies_ready"] and not projected["can_configure"]
    assert not settings._path().exists()

    def toggle(which, enabled):
        value = b"true" if enabled else b"false"
        if which == "ml":
            handler = _handler(b'{"action":"auto","enabled":' + value + b"}")
            ml.handle_post(handler)
        else:
            handler = _handler(b'{"automatic":' + value + b"}")
            settings.handle_post(handler)
        assert handler.responses[0][0] == 200
        assert handler.responses[0][1]["automatic"] is enabled

    toggle(first, not legacy_enabled)
    assert not settings.public()["inherited"]
    assert ml._automatic() is (legacy_enabled if first == "adaptive" else not legacy_enabled)
    assert settings.automatic() is (legacy_enabled if first == "ml" else not legacy_enabled)
    toggle("adaptive", False)
    toggle("ml", True)
    assert ml._automatic() and not settings.automatic() and not api.dispatch()
    toggle("ml", False)
    toggle("adaptive", True)
    assert not ml._automatic() and settings.public()["effective"]
    assert not sandbox.launched and original == sandbox.flags
    assert api.dispatch()


@pytest.mark.parametrize(
    ("kwargs", "status"),
    [
        ({"read_only": True}, 403),
        ({"version": "old"}, 409),
        ({"kind": "text/plain"}, 400),
        ({"body": b"[]"}, 400),
        ({"body": b"{invalid"}, 400),
        ({"body": b'{"automatic":true}' + b" " * 1024}, 400),
        ({"body": b'{"automatic":1}'}, 400),
        ({"body": b'{"automatic":true,"promotion_enabled":true}'}, 400),
    ],
)
def test_adaptive_settings_reject_unsafe_requests_without_side_effects(sandbox, kwargs, status):
    h = _handler(**({"body": b'{"automatic":false}'} | kwargs))
    api.adaptive_settings.handle_post(h)
    assert h.responses[0][0] == status
    assert not list(sandbox.root.iterdir()) and not sandbox.launched


def test_automatic_gate_reports_missing_dependencies_without_publication_rights(sandbox, monkeypatch):
    settings = api.adaptive_settings
    sandbox.flags["promotion_enabled"] = False
    assert settings.public()["effective"]
    for key, reason in settings.FLAGS.items():
        sandbox.flags[key] = False
        gate = settings.public()
        assert not gate["effective"] and gate["automatic"] and not gate["dependencies_ready"]
        assert reason in gate["reasons"]
        sandbox.flags[key] = True
    monkeypatch.setattr(api.evolution, "_ready_target", lambda _: "2026-12-29")
    assert not settings.public()["dependencies_ready"]
    monkeypatch.setattr(api.evolution, "_ready_target", lambda _: None)
    assert not settings.public()["dependencies_ready"]
    assert not list(sandbox.root.iterdir()) and not sandbox.launched


def test_queue_includes_adaptive_close_and_legacy_version_with_no_dispatch(sandbox, monkeypatch):
    ml = api.adaptive_settings.ml_evolution
    for module, name in ((ml, "ml"), (allocation_evolution, "allocation"), (flexible_evolution, "flexible")):
        monkeypatch.setattr(module, "QUEUE", sandbox.root / f"{name}.json")
    assert set(api.research_queue.overview()) == {"flexible", "allocation", "ml", "adaptive"}
    assert not list(sandbox.root.iterdir())
    request = api.request_for(dict(sandbox.source))
    write_json(
        api.QUEUE,
        {
            "state": "completed",
            "request": request,
            "attempts": {api.stable_hash(request): {"attempt": 1}},
            "result": {"run_id": "close_run"},
        },
    )
    model = {"model_id": "legacy"}
    write_json(
        ml.QUEUE,
        {
            "state": "failed",
            "request": model,
            "attempts": {
                api.stable_hash(model): {"attempt": 1, "retry_at": api.time.time() + 60, "stage": "train"}
            },
        },
    )
    rows = api.research_queue.overview()
    assert rows["adaptive"]["state"] == "completed" and rows["adaptive"]["target"] == sandbox.source["as_of"]
    assert (
        rows["adaptive"]["model_id"] == sandbox.source["model_id"]
        and rows["adaptive"]["run_id"] == "close_run"
    )
    assert rows["ml"]["state"] == "retrying" and rows["ml"]["model_id"] == "legacy"
    assert rows["ml"]["stage"] == "train" and not sandbox.launched


def test_observation_revision_invalidates_report_without_changing_score_policy(sandbox, monkeypatch):
    original = api.request_for(dict(sandbox.source))
    sha = api.inputs.sha
    monkeypatch.setattr(
        api.inputs, "sha", lambda path: "changed" if path.name == "adaptive_observations.py" else sha(path)
    )
    current = api.request_for(dict(sandbox.source))
    assert current["implementation"] != original["implementation"]
    assert dict(current, implementation=original["implementation"]) == original


def test_close_keeps_primary_score_and_passes_all_three_candidate_columns(sandbox):
    day = sandbox.source["as_of"]
    panel = pd.DataFrame(
        {
            "date": pd.Timestamp(day),
            "stock": ["600000.SH", "600001.SH"],
            "fold": "live",
            "base": [0.1, 0.9],
            "knn_confidence": 1.0,
            "multi_confidence": 1.0,
            "knn_distance": 0.01,
            "knn_neighbors": 5,
            "rag_neighbors": 5,
            "rag_mean_similarity": 0.8,
            "rag_case_ids": "case1|case2",
        }
    )
    panel[list(api.adaptive_scores.fusion.SOURCES)] = 0.3
    scores = panel[api.KEYS].copy()
    scores[api.adaptive_scores.WEIGHTS] = 0.0
    scores[api.adaptive_scores.WEIGHTS[0]] = 1.0
    scores["A0"] = panel.base
    scores["A18"] = 0.3
    scores["A17"] = [0.4, 0.6]
    scores["KnnAdd"] = [0.8, 0.2]
    paths = {}
    for name, table in (("panel", panel), ("scores", scores)):
        path = sandbox.root / f"{name}.parquet"
        table.to_parquet(path, index=False)
        paths[f"signals/{name}.parquet"] = path
    stocks, _, observations = api._close(paths, day)
    assert [row["score"] for row in stocks] == [0.3, 0.3]
    assert observations["base"].equals(panel.base)
    for name in ("A18", "A17", "KnnAdd"):
        assert observations[name].equals(scores[name])
