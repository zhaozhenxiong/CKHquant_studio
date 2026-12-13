import json
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.core.run_context import stable_hash
from my_strategy.research_workbench import expert_config as config, expert_full_data, training_snapshot as snapshots
from my_strategy.research_workbench import expert_retraining as retraining


def seal(tmp_path, monkeypatch):
    monkeypatch.setattr(snapshots, "ROOT", tmp_path)
    stage = tmp_path / "stage"
    stage.mkdir()
    source = stage / "raw.parquet"
    pd.DataFrame({"stock": ["000001.SZ"], "date": pd.to_datetime(["2026-12-11"]), "trade_close": [12.0]}).to_parquet(source)
    identity = {"end": "2026-12-11", "mature_label_signal_end": "2026-12-03", "files": {
        "raw": {"name": "raw.parquet", "sha256": snapshots._sha(source)},
    }}
    snapshot_id = stable_hash(identity)[:32]
    manifest = {"schema": snapshots.SCHEMA, "snapshot_id": snapshot_id, "identity": identity, "created_at": "2026-12-12"}
    (stage / "snapshot.json").write_text(json.dumps(manifest), encoding="utf-8")
    stage.rename(tmp_path / snapshot_id)
    return manifest


def test_snapshot_rejects_tampered_files_identity_and_arbitrary_paths(tmp_path, monkeypatch):
    manifest = seal(tmp_path, monkeypatch)
    identity = manifest["snapshot_id"]
    assert snapshots.latest()["snapshot_id"] == identity
    assert snapshots.load(identity) == manifest
    with pytest.raises(ValueError, match="编号"):
        snapshots.load("../production")
    snapshots.paths(identity)["raw"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="文件校验"):
        snapshots.load(identity)
    file = tmp_path / identity / "snapshot.json"
    manifest["identity"]["end"] = "2026-12-12"
    file.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="身份"):
        snapshots.load(identity, verify=False)


def test_new_dates_require_explicit_snapshot_and_raw_reads_stay_pinned(tmp_path, monkeypatch):
    manifest = seal(tmp_path, monkeypatch)
    snapshot_id = manifest["snapshot_id"]
    with pytest.raises(config.ExpertSpecError, match="冻结研究数据"):
        config.normalize_expert_spec({"pool": "full", "end": "2026-12-11"})
    spec = config.normalize_expert_spec({"pool": "full", "end": "2026-12-11", "snapshot_id": snapshot_id})
    assert spec["snapshot_id"] == snapshot_id
    assert not config.canonical_full_study(spec)
    assert expert_full_data._full_spec(spec)["snapshot_id"] == snapshot_id
    assert snapshot_id in expert_full_data.full_freeze_destination(spec).name
    with pytest.raises(config.ExpertSpecError, match="全量股票池"):
        config.normalize_expert_spec({"snapshot_id": snapshot_id})
    scope = SimpleNamespace(spec=spec, roster=pd.DataFrame(index=["000001.SZ"]), calendar=pd.DatetimeIndex(["2026-12-11"]))
    monkeypatch.setattr(config, "raw_db_path", lambda: pytest.fail("must not read current raw warehouse"))
    assert config._read_raw(scope)["trade_close"].tolist() == [12.0]


def test_joined_prices_never_replaces_archived_rows_with_later_vendor_revision(tmp_path):
    base = pd.DataFrame({"stock": ["000001.SZ"], "date": ["2026-11-20"], "close": [10.0],
                         "factor_effective_date": pd.to_datetime(["2026-11-20"])})
    tail = pd.DataFrame({"stock": ["000001.SZ"] * 2, "date": ["2026-11-20", "2026-11-23"], "close": [99.0, 11.0],
                         "factor_effective_date": ["2026-11-20", "2026-11-23"]})
    first, second = tmp_path / "first.parquet", tmp_path / "second.parquet"
    base.to_parquet(first)
    tail.to_parquet(second)
    result = snapshots._joined_prices(first, second, "2026-11-20", "2026-11-23")
    assert result["close"].tolist() == [10.0, 11.0]
    result.to_parquet(tmp_path / "combined.parquet")
    assert pd.read_parquet(first)["close"].tolist() == [10.0]


def test_retraining_resumes_exact_pair_and_sqlite_is_authoritative(tmp_path, monkeypatch):
    from my_strategy.research_workbench import expert_api, data_update

    monkeypatch.setattr(retraining, "STATE", tmp_path / "state.json")
    monkeypatch.setattr(retraining, "create_run_context", lambda **_: SimpleNamespace(to_dict=lambda: {"run_id": "pair"}))
    manifest = {"snapshot_id": "a" * 32, "identity": {"end": "2026-12-11", "mature_label_signal_end": "2026-12-03"}}
    builds, freezes, submissions = [], [], []
    monkeypatch.setattr(snapshots, "build", lambda day: builds.append(day) or manifest)
    monkeypatch.setattr(snapshots, "load", lambda _: manifest)
    monkeypatch.setattr(expert_full_data, "freeze_expert_full_inputs", lambda spec: freezes.append(spec))
    monkeypatch.setattr(data_update, "trading_sessions", lambda: pd.bdate_range("2026-12-01", "2026-12-25"))
    states = {}

    def submit(mode, value):
        submissions.append((mode, value["snapshot_id"]))
        states[mode] = {"run_id": mode, "status": "running"}
        return {"run_id": mode}

    monkeypatch.setattr(retraining, "_submit", submit)
    monkeypatch.setattr(expert_api, "_job_file", lambda run: tmp_path / run)
    original = retraining.latent_api._read
    monkeypatch.setattr(retraining.latent_api, "_read", lambda path: states.get(path.name, original(path)))
    monkeypatch.setattr(expert_api, "_status", lambda job: job)
    panel_calls = []
    monkeypatch.setattr(retraining, "_panels", lambda value: panel_calls.append(value["snapshot_id"]) or {"standard": "ps", "trend": "pt"})

    assert retraining.step("2026-12-11")["phase"] == "standard"
    assert retraining.step("2026-12-11")["phase"] == "standard"
    states["standard"]["status"] = "completed"
    assert retraining.step("2026-12-11")["phase"] == "trend"
    states["trend"]["status"] = "completed"
    completed = retraining.recover()
    assert completed["source_pair"] == {"standard_run_id": "standard", "trend_run_id": "trend"}
    assert completed["state"] == "completed"
    assert submissions == [("standard", "a" * 32), ("trend", "a" * 32)]
    assert len(builds) == len(freezes) == len(panel_calls) == 1
    assert retraining.step("2026-12-11")["due"] is False
    retraining.STATE.write_text('{"state":"wrong"}', encoding="utf-8")
    assert retraining.status()["status"] == "completed"
    assert retraining.status()["next_run"] == "2026-12-18"
    assert retraining.step("2026-12-11", enabled=False)["scheduling_enabled"] is False
    assert submissions == [("standard", "a" * 32), ("trend", "a" * 32)]


def test_retraining_busy_queue_preserves_snapshot_and_failure(tmp_path, monkeypatch):
    from my_strategy.research_workbench import expert_api

    monkeypatch.setattr(retraining, "STATE", tmp_path / "state.json")
    monkeypatch.setattr(retraining, "create_run_context", lambda **_: SimpleNamespace(to_dict=lambda: {"run_id": "pair"}))
    manifest = {"snapshot_id": "b" * 32}
    monkeypatch.setattr(snapshots, "build", lambda _: manifest)
    monkeypatch.setattr(snapshots, "load", lambda _: manifest)
    monkeypatch.setattr(expert_full_data, "freeze_expert_full_inputs", lambda _: None)
    monkeypatch.setattr(retraining, "_submit", lambda *_: (_ for _ in ()).throw(expert_api.RouteError(409, "job_in_progress", "busy")))
    result = retraining.step("2026-12-11")
    assert result["state"] == "waiting" and result["snapshot_id"] == "b" * 32
    assert retraining._read()["jobs"] == {}
    monkeypatch.setattr(retraining, "_submit", lambda *_: (_ for _ in ()).throw(ValueError("invalid labels")))
    with pytest.raises(ValueError, match="invalid labels"):
        retraining.step("2026-12-11")
    assert retraining._read()["state"] == "failed"
    assert retraining._read()["snapshot_id"] == "b" * 32


def test_manual_request_returns_before_build_and_finishes_when_auto_disabled(tmp_path, monkeypatch):
    from my_strategy.research_workbench import data_update

    monkeypatch.setattr(retraining, "STATE", tmp_path / "manual.json")
    monkeypatch.setattr(data_update, "trading_sessions", lambda: pd.bdate_range("2026-12-01", "2026-12-31"))
    calls = []
    monkeypatch.setattr(snapshots, "build", lambda day: calls.append(day) or (_ for _ in ()).throw(ValueError("expected worker build")))
    queued = retraining.request("2026-12-11")
    assert queued["state"] == "queued" and queued["manual_requested"]
    assert calls == []
    again = retraining.request("2026-12-14")
    assert again["already_running"] and again["target_day"] == "2026-12-11"
    with pytest.raises(ValueError, match="expected worker build"):
        retraining.recover(enabled=False)
    assert calls == ["2026-12-11"]


def test_failed_fit_retries_are_bounded_and_explicit_request_unblocks(tmp_path, monkeypatch):
    from my_strategy.research_workbench import data_update, expert_api

    monkeypatch.setattr(retraining, "STATE", tmp_path / "bounded.json")
    monkeypatch.setattr(retraining, "create_run_context", lambda **_: SimpleNamespace(to_dict=lambda: {"run_id": "pair"}))
    monkeypatch.setattr(data_update, "trading_sessions", lambda: pd.bdate_range("2026-12-01", "2026-12-31"))
    monkeypatch.setattr(snapshots, "build", lambda _: {"snapshot_id": "c" * 32})
    monkeypatch.setattr(snapshots, "load", lambda _: {"snapshot_id": "c" * 32})
    monkeypatch.setattr(expert_full_data, "freeze_expert_full_inputs", lambda _: None)
    submissions = []
    monkeypatch.setattr(retraining, "_submit", lambda *_: submissions.append(len(submissions)) or {"run_id": f"failed-{len(submissions)}"})
    monkeypatch.setattr(expert_api, "_job_file", lambda _: tmp_path / "job")
    monkeypatch.setattr(expert_api, "_status", lambda _: {"status": "failed", "message": "fit error"})
    original = retraining.latent_api._read
    monkeypatch.setattr(retraining.latent_api, "_read", lambda path: {"status": "failed"} if path.name == "job" else original(path))
    for _ in range(4):
        value = retraining.step("2026-12-11")
    assert value["state"] == "blocked" and len(submissions) == 3
    assert retraining.step("2026-12-11")["state"] == "blocked" and len(submissions) == 3
    assert retraining.request("2026-12-11")["retry_requested"]
    retraining.step("2026-12-11", enabled=False)
    assert len(submissions) == 4


def test_automatic_rag_uses_explicit_completed_pair_and_retriggers_on_new_fit(monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_auto as auto

    current = {"state": "completed", "snapshot_id": "a" * 32,
               "source_pair": {"standard_run_id": "std", "trend_run_id": "trend"}}
    monkeypatch.setattr(retraining, "_read", lambda: current)
    monkeypatch.setattr(auto.evidence_store, "status", lambda: {"status": "ready", "latest_date": "2026-12-11", "revision": "r1"})
    monkeypatch.setattr(auto.expert_api, "_rag_panel_overview", lambda: pytest.fail("explicit pair must avoid filename selection"))

    def scope(run_id):
        return None, {"input_coverage": {"input_version": "data1"}}, {
            "initial_cash": 1000, "execution_costs": {}, "model_spec": {"snapshot_id": current["snapshot_id"]},
        }, {"mode": "standard" if run_id == "std" else "supertrend", "scope": "main_star",
            "source_run_id": run_id, "windows": {}, "start": "2025-03-03", "end": "2026-12-11"}

    monkeypatch.setattr(auto.panel, "source_scope", scope)
    assert auto.sources() == current["source_pair"]
    first = auto.evidence_key("2026-12-11")
    current["snapshot_id"] = "b" * 32
    assert auto.evidence_key("2026-12-11") != first
    monkeypatch.setattr(auto.panel, "source_scope", lambda run: (None, {}, {"model_spec": {"snapshot_id": "wrong"}}, {}))
    with pytest.raises(ValueError, match="封存快照"):
        auto.sources()
