import json

import pytest

from my_strategy.model_registry import expert_release, rag_expert_fusion_release as release
from my_strategy.model_registry.registry import ModelRegistry
from my_strategy.research_workbench import rag_expert_fusion_cli as cli
from my_strategy.research_workbench import rag_expert_fusion_live as live
from my_strategy.research_workbench import rag_expert_fusion_study as study


def test_higher_net_return_can_promote_before_first_observation(tmp_path, monkeypatch):
    path = tmp_path / "reports" / study.REPORT
    path.parent.mkdir()
    path.write_text(json.dumps({"development": "fixture"}), encoding="utf-8")
    monkeypatch.setattr(study, "study_folder", lambda _: tmp_path)
    monkeypatch.setattr(release, "artifact_run_dir", lambda *_a, **_k: tmp_path)
    report = {
        "capture_gate_eligible": False, "decision": {"state": "research_only", "winner": None},
        "scope": list(range(120)), "base_expert_version": "fixed-version", "base_expert_release": "fixed-release",
        "development_cutoff": "2026-07-28", "rag_candidate_id": "fixed-rag", "sessions": 343,
        "baseline": {"double": {"sessions": 343, "net_return": -0.203}},
        "development": {"D10": {"passed": False, "costs": {"double": {"sessions": 343, "net_return": -0.0254}}}},
    }
    monkeypatch.setattr(study, "load_development_report", lambda *_a, **_k: report)
    registry = ModelRegistry(tmp_path / "registry.sqlite", snapshot_path=None)
    candidate = release.register_development("release-fixture", registry)
    assert release.register_development("release-fixture", registry).model_id == candidate.model_id
    monkeypatch.setattr(live, "status", lambda: {"development_run_id": "release-fixture", "prospective_sessions": 0})
    with pytest.raises(ValueError, match="比较证据不符"):
        registry.register(name="bypass", kind=release.KIND, stage="champion", run_id="release-fixture")
    assert release.signal(registry=registry)["official"] is False
    assert release.status(registry)["status"] == "ready_for_promotion"

    evidence = candidate.params["development_report_sha256"]
    lock = {"development_run_id": "release-fixture", "development_sha256": evidence, "winner": "D10",
            "first_session": "2026-12-09", "scope": list(range(120)), "sha256": "lock"}
    monkeypatch.setattr(live, "lock", lambda _: lock)
    monkeypatch.setattr(live, "_lock_record", lambda _: {**lock, "winner": "B"})
    with pytest.raises(ValueError, match="不一致"):
        release.publish("release-fixture", registry)
    monkeypatch.setattr(live, "_lock_record", lambda _: lock)
    report["development"]["D10"]["costs"]["double"]["net_return"] = -0.203
    with pytest.raises(ValueError, match="未超过基线"):
        registry.promote(candidate.model_id)
    report["development"]["D10"]["costs"]["double"]["net_return"] = -0.0254
    assert release.publish("release-fixture", registry)["status"] == "approved"
    assert release.status(registry)["qualified_forward_sessions"] == 0
    monkeypatch.setattr(live, "signal", lambda _: {"status": "abstain", "as_of": "2026-12-08"})
    assert release.signal(registry=registry)["status"] == "waiting"
    monkeypatch.setattr(live, "signal", lambda day: {"status": "ready", "as_of": day, "winner": "D10",
                                                       "lock_sha256": "lock"})
    assert release.signal("2027-03-20", registry)["official"] is True
    monkeypatch.setattr(expert_release, "current_strategy", lambda _: {"release_id": "existing-default"})
    assert release.rollback(registry)["fallback_release"] == "existing-default"
    assert registry.champion(release.KIND) is None


def test_compare_requires_the_same_sessions():
    report = {"sessions": 20, "baseline": {"double": {"sessions": 20, "net_return": -0.1}},
              "development": {"B": {"costs": {"double": {"sessions": 19, "net_return": 0.5}}}}}
    with pytest.raises(ValueError, match="同口径"):
        release.compare_returns(report)


def test_read_only_route_rejects_bad_query_and_unapproved_signals(tmp_path, monkeypatch):
    class Handler:
        def _json(self, status, value):
            self.status, self.value = status, value

    monkeypatch.setattr(release, "default_registry", lambda: ModelRegistry(tmp_path / "empty.sqlite", snapshot_path=None))
    handler = Handler()
    assert cli.handle_get(handler, cli.PREFIX + "signal", "") and handler.value["official"] is False
    assert cli.handle_get(handler, cli.PREFIX + "signal", "as_of=2026-02-30") and handler.status == 400
    assert cli.handle_get(handler, cli.PREFIX + "report", "run_id=../../invalid") and handler.status == 400
    assert cli.handle_get(handler, cli.PREFIX + "status", "unexpected=value") and handler.status == 400
