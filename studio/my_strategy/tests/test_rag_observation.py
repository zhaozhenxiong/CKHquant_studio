"""The new observation must not re-register, resume or publish the old window."""
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from my_strategy.core.run_context import stable_hash
from my_strategy.model_registry import registry
from my_strategy.research_workbench import rag_observation as observation
from my_strategy.research_workbench.rag_observation import jobs, live, shadow, study, write_json

RUN = "study-new"
FIRST, SECOND = "2026-12-24", "2026-12-25"


def _at(day, time="16:00"):
    return datetime.fromisoformat(f"{day}T{time}:00+08:00")


@pytest.fixture
def lab(tmp_path, monkeypatch):
    # Use real hashes, locks, routing and journals, with no access to the registry or warehouses.
    clock = SimpleNamespace(now=_at("2026-12-23"))
    monkeypatch.setattr(shadow, "_now", lambda: clock.now)
    monkeypatch.setattr(shadow, "root_path", lambda: tmp_path / "shadow")
    monkeypatch.setattr(live, "root_path", lambda: tmp_path / "official")
    monkeypatch.setattr(live, "raw_db_path", lambda: tmp_path / "raw.db")
    monkeypatch.setattr(live, "trading_sessions", lambda: pd.to_datetime(["2026-12-09", FIRST, SECOND, "2026-12-28"]))
    monkeypatch.setattr(study, "study_folder", lambda run: tmp_path / "runs" / run)
    monkeypatch.setattr(live, "_run_dir", study.study_folder)
    monkeypatch.setattr(live, "_development", shadow._read)
    monkeypatch.setattr(study, "load_development_report",
                        lambda run: shadow._read(study.study_folder(run) / "reports" / study.REPORT))
    monkeypatch.setattr(shadow, "_data_dates", lambda: dict(data_date=FIRST, index_date=FIRST, index_revision="a" * 64))
    scope = [f"{i:06d}.SZ" for i in range(1, shadow.SCOPE_COUNT + 1)]
    monkeypatch.setattr(jobs, "_roster", lambda: pd.DataFrame(index=scope))
    monkeypatch.setattr(jobs, "_scorer", Mock())
    identity = {"scope": scope, "model_version": "f" * 64}
    cid = stable_hash(identity)[:16]
    candidate = dict(schema=shadow.SCHEMA, mode="shadow", formal_release_eligible=False, identity=identity,
                     candidate_id=cid, registry_model_id="registered", first_session="2026-12-08")
    candidate["manifest_sha256"] = stable_hash(candidate)
    write_json(shadow._path(shadow.root_path(), cid), candidate)
    shadow.activate(cid)
    lookup = Mock(return_value=SimpleNamespace(model_id="registered"))
    monkeypatch.setattr(registry, "default_registry", lambda: SimpleNamespace(find_by_name=lookup))
    report = dict(run_id=RUN, base_expert_release="expert", base_expert_version="b" * 64, rag_candidate_id=cid,
                  development_cutoff="2026-07-28", scope=scope, capture_gate_eligible=True, prior_holdout_opened=False,
                  decision={"winner": "D10"}, promotion={"winner": "D10"},
                  input_evidence={"market_source": {"sha256": {"panel.parquet": "c" * 64}},
                                  "rag_feature_panel_sha256": "d" * 64})
    path = study.study_folder(RUN) / "reports" / study.REPORT
    write_json(path, report)
    previous = study.study_folder("original") / "reports" / study.REPORT
    write_json(previous, dict(report, run_id="original", promotion={"winner": "D05"}))
    original = live.lock(previous, now=_at("2026-12-08"))
    receipt = dict(schema="khquant_market_update_v1", job_id="job", status="completed", target_date=FIRST,
                   coverage={"passed": True}, raw_db_path=str(live.raw_db_path()),
                   finished_at=_at(FIRST, "15:30").isoformat())
    return SimpleNamespace(clock=clock, lookup=lookup, candidate=candidate, report=report, path=path, original=original,
                           receipt=receipt, old_lock=live.root_path() / "forward-lock.json",
                           route=shadow.root_path() / "routing.json")


def test_prepare_seals_next_session_and_leaves_official_route_alone(lab):
    original = lab.old_lock.read_bytes(), lab.route.read_bytes()
    assert observation._current() is None
    bound = observation.prepare(RUN)
    assert bound == observation.prepare(RUN) == observation._current()
    assert bound["first_session"] == FIRST
    assert bound["frozen_sources"] == {"feature_panel": "c" * 64, "retrieval": "d" * 64}
    left, right = observation._roots(bound)
    assert shadow._active(left) == lab.candidate
    assert live._lock_record(right)["winner"] == "D10"
    assert live._lock_record(live.root_path())["winner"] == "D05"
    assert observation.shadow_root(FIRST, "shadow") == left
    assert observation.shadow_root("2026-12-08", "shadow") == shadow.root_path()
    assert observation.shadow_root(FIRST, "replay") == shadow.root_path()
    lab.lookup.assert_called_once_with(shadow.KIND, "rag-shadow:" + lab.candidate["candidate_id"], stage="candidate")
    jobs._scorer.assert_called_once_with(lab.candidate)
    with pytest.raises(ValueError, match="另一"):
        observation.prepare("another")
    assert (lab.old_lock.read_bytes(), lab.route.read_bytes()) == original


@pytest.mark.parametrize("failure", ["holdout", "gate", "winner", "registry", "original", "healthy"])
def test_prepare_rejects_unverified_or_active_sources(lab, monkeypatch, failure):
    if failure == "holdout":
        lab.report["prior_holdout_opened"] = True
    elif failure == "gate":
        lab.report["capture_gate_eligible"] = False
    elif failure == "winner":
        lab.report["decision"]["winner"] = "D05"
    elif failure == "registry":
        lab.lookup.return_value.model_id = "changed"
    elif failure == "original":
        write_json(lab.old_lock, dict(lab.original, winner="changed"))
    else:
        monkeypatch.setattr(live, "status", lambda: {"status": "collecting"})
    write_json(lab.path, lab.report)
    with pytest.raises(ValueError):
        observation.prepare(RUN)
    assert observation._current() is None


def test_retire_requires_matching_observation_and_preserves_evidence(lab):
    record = observation.prepare(RUN)
    left, right = observation._roots(record)
    with pytest.raises(ValueError, match="不匹配"):
        observation.retire("another")
    assert observation._current() == record
    assert observation.retire(RUN)["status"] == "retired"
    assert observation._current() is None
    assert shadow._active(left) == lab.candidate
    assert live._lock_record(right)["sha256"] == record["lock_sha256"]


def test_changed_original_lock_overrides_old_observation(lab, monkeypatch):
    monkeypatch.setattr(live, "status", lambda: {"status": "blocked"})
    observation.prepare(RUN)
    changed = {k: v for k, v in lab.original.items() if k != "sha256"}
    write_json(lab.old_lock, live._with_hash(dict(changed, winner="replacement")))
    assert observation._current() is None
    assert observation.notify("fusion", lab.receipt) is None
    assert observation.shadow_root(FIRST, "shadow") == shadow.root_path()
    with pytest.raises(ValueError, match="归档"):
        observation.prepare(RUN)


def test_changed_candidate_rejected_even_with_new_manifest_digest(lab):
    left, _ = observation._roots(observation.prepare(RUN))
    copy = {k: v for k, v in lab.candidate.items() if k != "manifest_sha256"}
    copy["registry_model_id"] = "other"
    write_json(shadow._path(left, copy["candidate_id"]), dict(copy, manifest_sha256=stable_hash(copy)))
    with pytest.raises(ValueError, match="冻结记录"):
        observation._current()
    assert observation.status()["status"] == "blocked"
    assert shadow._active(shadow.root_path()) == lab.candidate


def test_notify_checks_clock_calendar_and_missing_first_session(lab, monkeypatch):
    observation.prepare(RUN)
    monkeypatch.setattr(jobs, "capture", Mock(side_effect=AssertionError("unexpected capture")))
    monkeypatch.setattr(live, "capture", Mock(side_effect=AssertionError("unexpected capture")))
    for day, time, receipt_time, reason in [
        ("2026-12-23", "16:00", "15:30", "等待"),
        (FIRST, "14:59", "14:59", "收盘后"),
        (FIRST, "15:05", "15:30", "可用区间"),
        (SECOND, "16:00", "15:30", "交易日缺口"),
        ("2026-12-28", "16:00", "15:30", "下一交易日"),
    ]:
        lab.clock.now = _at(day, time)
        receipt = dict(lab.receipt, target_date=day, finished_at=_at(day, receipt_time).isoformat())
        for stage in ("shadow", "fusion"):
            result = observation.notify(stage, receipt)
            assert result["status"] == "skipped" and reason in result["message"]
    assert "收盘后" in observation.notify("shadow", lab.receipt)["message"]


def test_notify_uses_only_the_bound_roots_and_sources(lab, monkeypatch):
    bound = observation.prepare(RUN)
    left, right = observation._roots(bound)
    lab.clock.now = _at(FIRST)
    shadow_capture = Mock(return_value=dict(status="completed", run_id="paper"))
    fusion_capture = Mock(return_value=dict(status="captured", mode="fusion", run_id="forward"))
    monkeypatch.setattr(jobs, "capture", shadow_capture)
    monkeypatch.setattr(live, "capture", fusion_capture)
    assert observation.notify("shadow", lab.receipt)["run_id"] == "paper"
    shadow_capture.assert_called_once_with(FIRST, root=left, update=lab.receipt, refresh_sources=False,
                                           frozen_sources=bound["frozen_sources"])
    assert observation.notify("fusion", lab.receipt)["run_id"] == "forward"
    fusion_capture.assert_called_once_with(FIRST, root=right, update=lab.receipt, shadow_root=left)
    fusion_capture.return_value["mode"] = "degraded_68_32"
    assert observation.notify("fusion", lab.receipt)["status"] == "skipped"


def test_repeated_receipts_reuse_sealed_snapshots_without_publishing(lab):
    bound = observation.prepare(RUN)
    left, right = observation._roots(bound)
    lab.clock.now = _at(FIRST)
    rows = [dict(symbol=s, status="abstain", reason="fixture") for s in lab.candidate["identity"]["scope"]]
    shadow.publish_day(left, lab.candidate, "shadow", FIRST, rows=rows, metadata={"run_id": "paper"}, ledger=[])
    folder = live._directory(right, FIRST)
    write_json(folder / "plans.json", {})
    for name in live.TABLES:
        pd.DataFrame({"date": [FIRST]}).to_parquet(folder / (name + ".parquet"))
    files = {path.name: live._sha(path) for path in folder.iterdir()}
    record = dict(schema=live.CAPTURE_SCHEMA, status="captured", session=FIRST, next_session=SECOND,
                  sequence=1, mode="fusion", previous_sha256=None, lock_sha256=bound["lock_sha256"],
                  captured_at=lab.clock.now.isoformat(), files=files, run_id="forward",
                  rag={}, expert={}, index_revision="a" * 64)
    write_json(folder / "manifest.json", live._with_hash(record))
    for _ in range(2):
        assert observation.notify("shadow", lab.receipt)["run_id"] == "paper"
        assert observation.notify("fusion", lab.receipt)["run_id"] == "forward"
    assert observation.status()["prospective_sessions"] == 1
    assert live.signal(FIRST, root=right)["run_id"] == "forward"
    assert live.signal(FIRST)["status"] == "abstain"
    assert shadow._days(shadow.root_path(), lab.candidate["candidate_id"], "shadow") == []
    assert live._lock_record(live.root_path()) == lab.original
