"""Package isolation, read-only requests and restart behavior for the research queue."""
from email.message import Message
from io import BytesIO
import json
from types import SimpleNamespace

import pytest

from my_strategy.research_workbench import ml_evolution as api
from my_strategy.research_workbench import ml_experiment as run
from my_strategy.research_workbench.runner import write_json

MODEL = {"model_id":"model-a", "package_id":"package-a"}


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "HOME", tmp_path)
    monkeypatch.setattr(api, "SETTINGS", tmp_path / "settings.json")
    monkeypatch.setattr(api, "QUEUE", tmp_path / "queue.json")
    monkeypatch.setattr(api, "_active", lambda: MODEL)
    monkeypatch.setattr(run, "implementation", lambda: {"experiment":"v1"})
    monkeypatch.setattr(api.latent_api, "_run_folder", lambda r: tmp_path / r)
    monkeypatch.setattr(api.evolution, "_state", lambda: dict(
        enabled=True, training_enabled=True, rag_round_enabled=True))
    return tmp_path


def publish(home):
    root = home / "research"
    path = root / "reports" / "ml_stocks.json"
    write_json(path, {"002436.SZ":{"symbol":"002436.SZ", "date":"2026-05-22"}})
    report = path.with_name("summary.json")
    write_json(report, dict(**MODEL, run_id=root.name, research_only=True, code=run.implementation(),
        end="2026-05-22", evidence={"reports/ml_stocks.json":api.expert_replay._sha(path)}))
    receipt = dict(run_id=root.name, status="completed", report_sha256=api.expert_replay._sha(report))
    write_json(run.address(**MODEL), receipt)
    write_json(root / "status.json", receipt)
    return report


def handler(body, version="abc"):
    message = json.dumps(body).encode()
    headers = Message()
    headers["Content-Type"] = "application/json"
    headers["Content-Length"] = str(len(message))
    headers["X-KHQuant-Release"] = version
    responses = []
    return SimpleNamespace(headers=headers, server=SimpleNamespace(release={"release_id":"abc"}),
        rfile=BytesIO(message), responses=responses, _json=lambda *args: responses.append(args))


def test_read_only_and_no_automatic_side_effects(home):
    assert api.overview()["status"] == "pending"
    assert list(home.iterdir()) == []
    report = publish(home)
    out = api.overview("002436.SZ", read_only=True)
    assert out["status"] == "ready" and out["stock"]["date"] == out["end"]
    assert not out["can_run"] and not out["can_configure"]
    assert api.overview("000001.SZ")["stock"] is None
    assert not api.dispatch()
    assert not api.QUEUE.exists()
    write_json(report.with_name("ml_stocks.json"), {})
    assert api.overview("002436.SZ")["status"] == "unverified"
    write_json(report, {})
    assert api.overview()["status"] == "unverified"


def test_changed_source_or_current_model_cannot_reuse_results(home, monkeypatch):
    publish(home)
    monkeypatch.setattr(run, "implementation", lambda: {"experiment":"v2"})
    assert api.overview()["status"] == "unverified"
    monkeypatch.setattr(api, "_active", lambda: MODEL | {"package_id":"changed"})
    assert api.overview()["status"] == "pending"
    monkeypatch.setattr(api, "_active", lambda: None)
    assert api.overview()["status"] == "blocked"
    assert not api.dispatch()
    with pytest.raises(RuntimeError):
        api.dispatch(manual=True)


@pytest.mark.parametrize("query", ["symbol=1", "symbol=", "symbol=002436.SZ&symbol=002436.SZ",
                                   "run=1", "symbol=../../test", "symbol"])
def test_unknown_version_or_query_is_rejected(home, query):
    h = handler({})
    api.handle_get(h, query)
    assert h.responses[0][0] == 400


@pytest.mark.parametrize("body", [[], {"action":"auto","enabled":1}, {"action":"run","model":"a"},
                                  {"action":"promote"}, {"action":"auto","enabled":"true"}])
def test_unknown_command_rejected(home, body):
    h = handler(body)
    api.handle_post(h)
    assert h.responses[0][0] == 400
    assert not api.SETTINGS.exists()


def test_dispatch_preview_lock_retry_and_settings(home, monkeypatch):
    h = handler({"action":"run"}, version="stale")
    api.handle_post(h)
    assert h.responses[0][0] == 409
    h = handler({"action":"auto","enabled":False})
    api.handle_post(h)
    assert h.responses[0][0] == 200 and not api.dispatch()
    launch = []
    monkeypatch.setattr(api.research_queue, "launch", lambda path, job, *_: launch.append(job))
    h = handler({"action":"run"})
    api.handle_post(h)
    assert h.responses[0][0] == 202
    job = launch[0]
    key = job["key"]
    write_json(api.SETTINGS, {"enabled":True})
    job.update(state="failed", message="interrupted")
    job["attempts"][key].update(attempt=1, retry_at=api.time.time()+600, run_id="pinned")
    write_json(api.QUEUE, job)
    assert not api.dispatch()
    job["attempts"][key]["retry_at"] = 1
    write_json(api.QUEUE, job)
    assert api.dispatch()
    assert launch[-1]["attempts"][key]["run_id"] == "pinned"
    job["attempts"][key].update(attempt=api.research_queue.MAX_ATTEMPTS)
    write_json(api.QUEUE, job)
    assert not api.dispatch()
    assert api.dispatch(manual=True)
    assert launch[-1]["attempts"][key] == {}


def test_recovery_waits_for_the_matching_verified_close(home, monkeypatch):
    launches = []
    monkeypatch.setattr(api, "dispatch", lambda: launches.append("launched"))
    monkeypatch.setattr(api.evolution, "_latest_update", lambda: {})
    monkeypatch.setattr(api.evolution, "_ready_target", lambda _: "2026-12-28")
    monkeypatch.setattr(api.rotation_control, "_latest", lambda: {"as_of":"2026-12-25"})
    api.recover()
    assert not launches
    monkeypatch.setattr(api.rotation_control, "_latest", lambda: {"as_of":"2026-12-28"})
    api.recover()
    assert len(launches) == 1
    write_json(api.SETTINGS, {"enabled":False})
    api.recover()
    assert len(launches) == 1


def test_history_preserves_missing_session_and_rejects_tampering(home):
    import pandas as pd
    folder = home / "signals"
    folder.mkdir()
    dates = pd.bdate_range("2026-05-20", periods=3)
    path = folder / "hedge.parquet"
    pd.DataFrame(dict(date=dates, knn=[.4,.6,.8])).to_parquet(path, index=False)
    scores = folder / "ml_rank.parquet"
    pd.DataFrame(dict(date=dates[[0,2]], stock="002436.SZ", rank5=[.2,.3], rank14=[.7,.9])).to_parquet(
        scores, index=False)
    report = dict(end="2026-05-22", score_sha256=api.expert_replay._sha(scores),
                  evidence={"signals/hedge.parquet":api.expert_replay._sha(path)})
    assert api._history(home, report, None)[2]["knn"] == .8
    history = api._history(home, report, "002436.SZ")
    assert history[1]["rank5"] is None and history[2]["rank14"] == .9
    scores.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="核验"):
        api._history(home, report, "002436.SZ")


def test_completed_checkpoint_must_verify_files(home):
    path = home / "reports" / "ml_comparison.json"
    proof = home / "positions.parquet"
    proof.write_bytes(b"ledger")
    write_json(path, dict(result={"complete":True}, files={proof.name:api.expert_replay._sha(proof)}))
    args = ((None, None, None, home), None, None, None, {"comparison":api.expert_replay._sha(path)}, None)
    assert run._comparison(*args)["complete"]
    proof.write_bytes(b"changed")
    with pytest.raises(ValueError):
        run._comparison(*args)
    with pytest.raises(ValueError):
        run._comparison(
            *args[:4], {"comparison":"tampered"}, None)
    write_json(path.with_name("ml_ranking.json"), {})
    with pytest.raises(ValueError):
        run._rank(args[0], None, {"ranking":"bad"}, None)
