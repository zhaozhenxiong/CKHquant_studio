from contextlib import contextmanager, nullcontext
import sys
from types import SimpleNamespace

import pytest

from my_strategy.model_registry import expert_fallback, expert_release, expert_tuned_evidence, expert_tuned_fallback
from my_strategy.model_registry.registry import ModelRegistry
from my_strategy.research_workbench import expert_joint_evolution, latent_api
from my_strategy.research_workbench.expert_blend_policy import BlendPolicy


def test_tuned_fallback_requires_strictly_better_comparable_returns(tmp_path, monkeypatch):
    monkeypatch.setattr(expert_release, "ARTIFACT_RUNS_ROOT", tmp_path)
    monkeypatch.setattr(expert_release, "chart_release", lambda _: {"status": "unavailable"})
    monkeypatch.setattr(latent_api, "_submission", nullcontext)
    state = tmp_path / "evolution.json"
    monkeypatch.setattr(expert_joint_evolution, "_STATE", state)
    registry = ModelRegistry(tmp_path / "models.sqlite", snapshot_path=None)
    base = {"release_id": "base-release", "source_run_id": "source",
            "fallback_manifest_sha256": "a" * 64, "status": "production_fallback"}
    monkeypatch.setattr(expert_fallback, "active_hybrid_fallback", lambda: dict(base))
    returns = {"equal": -0.22, "upgrade": -0.05, "smaller": -0.19, "better": -0.01}
    windows = [{"period": "oos_3", "start": "2026-04-01", "end": "2026-07-28", "sessions": 80}]
    for run_id in returns:
        path = tmp_path / run_id / expert_tuned_fallback.REPORT
        path.parent.mkdir(parents=True)
        path.write_text('{"sealed":true}', encoding="utf-8")

    def evaluate(root, _base):
        return {"baseline_return": -0.22, "candidate_return": returns[root.name], "windows": windows,
                "study_sha256": expert_release._sha(root / expert_tuned_fallback.REPORT), "trial_id": 3,
                "blend_policy": BlendPolicy(82 if root.name == "better" else 60).identity(),
                "portfolio": {"top_n": 5}, "search_kind": "portfolio"}

    monkeypatch.setattr(expert_tuned_evidence, "evaluate", evaluate)
    assert expert_tuned_fallback.consider(tmp_path / "equal", registry)["state"] == "not_replaced"
    assert expert_tuned_fallback.current(base, registry) is None

    upgrade = expert_tuned_fallback.consider(tmp_path / "upgrade", registry)
    assert upgrade["state"] == "activated" and upgrade["previous_return"] == -0.22
    assert expert_tuned_fallback.consider(tmp_path / "upgrade", registry)["state"] == "already_active"
    assert expert_tuned_fallback.consider(tmp_path / "smaller", registry)["state"] == "not_replaced"
    assert expert_tuned_fallback.current(base, registry)["study_run_id"] == "upgrade"

    state.write_text('{"promotion_enabled":false}', encoding="utf-8")
    disabled = expert_tuned_fallback.consider(tmp_path / "better", registry)
    assert disabled["state"] == "promotion_disabled"
    assert disabled["candidate_return"] == -0.01 and disabled["previous_return"] == -0.05
    assert expert_tuned_fallback.current(base, registry)["study_run_id"] == "upgrade"
    assert [entry.run_id for entry in registry.entries(kind=expert_tuned_fallback.KIND)] == ["upgrade"]

    state.write_text('{"promotion_enabled":true}', encoding="utf-8")
    best = expert_tuned_fallback.consider(tmp_path / "better", registry)
    assert best["state"] == "activated" and best["previous_return"] == -0.05
    release = expert_tuned_fallback.current(base, registry)
    assert release["source_run_id"] == base["source_run_id"] and release["portfolio"]["top_n"] == 5
    assert release["blend_policy"]["knn_weight_pct"] == 82
    assert expert_tuned_fallback.resolve_version(base, upgrade["model_version"], registry)["study_run_id"] == "upgrade"
    assert expert_tuned_fallback.current(base | {"release_id": "different"}, registry) is None

    expert_tuned_fallback.clear_current(registry)
    assert expert_tuned_fallback.current(base, registry) is None
    assert expert_tuned_fallback.resolve_version(base, best["model_version"], registry)["study_run_id"] == "better"


def test_joint_recalculates_online_policy_when_the_pointer_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(expert_release, "ARTIFACT_RUNS_ROOT", tmp_path)
    monkeypatch.setattr(expert_release, "chart_release", lambda _: {"status": "unavailable"})
    state = tmp_path / "evolution.json"
    monkeypatch.setattr(expert_joint_evolution, "_STATE", state)
    registry = ModelRegistry(tmp_path / "models.sqlite", snapshot_path=None)
    base = {"release_id": "base-release", "source_run_id": "source", "label": "KNN base",
            "fallback_manifest_sha256": "a" * 64, "status": "production_fallback"}
    monkeypatch.setattr(expert_fallback, "active_hybrid_fallback", lambda: dict(base))
    locked = False

    @contextmanager
    def submission():
        nonlocal locked
        assert not locked
        locked = True
        try:
            yield
        finally:
            locked = False

    monkeypatch.setattr(latent_api, "_submission", submission)
    for name in ("old-portfolio", "joint-loser", "joint-tie", "joint-winner"):
        path = tmp_path / name / expert_tuned_fallback.REPORT
        path.parent.mkdir(parents=True)
        kind = "joint" if name.startswith("joint-") else "portfolio"
        path.write_text(f'{{"search_kind":"{kind}"}}', encoding="utf-8")

    def evidence(root, kind, baseline_return, candidate_return):
        return {"baseline_return": baseline_return, "candidate_return": candidate_return,
                "windows": [{"period": "recent" if kind == "joint" else "old"}],
                "study_sha256": expert_release._sha(root / expert_tuned_fallback.REPORT), "trial_id": 3,
                "blend_policy": BlendPolicy(72 if kind == "joint" else 60).identity(),
                "portfolio": {"top_n": 5 if kind == "joint" else 10}, "search_kind": kind}

    monkeypatch.setattr(expert_tuned_evidence, "evaluate", lambda root, _: evidence(root, "portfolio", 0.1, 0.2))
    calls = []

    def compare(root, _base, active):
        assert not locked
        calls.append((root.name, active["release_id"]))
        if root.name == "joint-loser" and active["release_id"] == base["release_id"]:
            upgraded = expert_tuned_fallback.consider(tmp_path / "old-portfolio", registry)
            assert upgraded["state"] == "activated"
            actual = 0.1
        else:
            actual = 0.4
        candidate = {"joint-loser": 0.3, "joint-tie": 0.4, "joint-winner": 0.5}[root.name]
        return evidence(root, "joint", actual, candidate) | {
            "compared_model_version": active.get("model_version"), "compared_release_id": active["release_id"],
        }

    monkeypatch.setitem(sys.modules, "my_strategy.research_workbench.expert_bayesian_joint_study",
                        SimpleNamespace(compare=compare))
    lost = expert_tuned_fallback.consider(tmp_path / "joint-loser", registry)
    old = expert_tuned_fallback.current(base, registry)
    assert calls == [("joint-loser", base["release_id"]), ("joint-loser", old["release_id"])]
    assert lost["state"] == "not_replaced" and lost["previous_return"] == 0.4
    assert expert_tuned_fallback.consider(tmp_path / "joint-tie", registry)["state"] == "not_replaced"

    state.write_text('{"enabled":true,"promotion_enabled":false}', encoding="utf-8")
    disabled = expert_tuned_fallback.consider(tmp_path / "joint-winner", registry)
    assert disabled["state"] == "promotion_disabled"
    assert disabled["candidate_return"] == 0.5 and disabled["previous_return"] == 0.4
    assert expert_tuned_fallback.current(base, registry)["release_id"] == old["release_id"]

    state.write_text('{"promotion_enabled":true}', encoding="utf-8")
    won = expert_tuned_fallback.consider(tmp_path / "joint-winner", registry)
    active = expert_tuned_fallback.current(base, registry)
    assert won["state"] == "activated" and won["previous_return"] == 0.4
    assert active["blend_policy"] == BlendPolicy(72).identity() and active["portfolio"] == {"top_n": 5}
    state.write_text('{"promotion_enabled":false}', encoding="utf-8")
    with pytest.raises(ValueError, match="版本已改变"):
        expert_tuned_fallback.restore_previous(old["release_id"], registry)
    assert expert_tuned_fallback.restore_previous(active["release_id"], registry)["release_id"] == old["release_id"]
    assert expert_tuned_fallback.resolve_version(base, active["model_version"], registry)["study_run_id"] == "joint-winner"
    assert expert_tuned_fallback.restore_previous(old["release_id"], registry)["release_id"] == base["release_id"]
    assert expert_tuned_fallback.current(base, registry) is None


def test_custom_joint_study_cannot_replace_production(tmp_path, monkeypatch):
    monkeypatch.setattr(expert_release, "ARTIFACT_RUNS_ROOT", tmp_path)
    monkeypatch.setattr(expert_release, "chart_release", lambda _: {"status": "unavailable"})
    monkeypatch.setattr(expert_fallback, "active_hybrid_fallback", lambda: {"release_id": "native"})
    registry = ModelRegistry(tmp_path / "models.sqlite", snapshot_path=None)
    root = tmp_path / "custom-joint"
    report = root / expert_tuned_fallback.REPORT
    report.parent.mkdir(parents=True)
    report.write_text('{"search_kind":"joint","production_eligible":false}', encoding="utf-8")
    state = expert_tuned_fallback.consider(root, registry)
    assert state["state"] == "research_scope"
    assert registry.champion(expert_tuned_fallback.KIND) is None
