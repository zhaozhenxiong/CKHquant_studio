import pytest

from my_strategy.model_registry import expert_full_rag_release as release
from my_strategy.research_workbench import expert_full_rag_study as study


def _report(baseline: float, candidate: float) -> dict:
    window = {"start": "2026-04-01", "end": "2026-07-28", "sessions": 79}
    verified = dict.fromkeys(("cash_verified", "equity_verified", "next_session_verified"), True)

    def result(value, weights):
        return {"params": weights, "historical_confirmation": {"double": {
            "folds": {study.HOLDOUT: {"total_return": value, "sessions": 79, "verification": verified}},
        }}}

    return {"schema": study.SCHEMA, "search_kind": "joint", "evaluation_window": window,
            "search_identity": {"mode": "standard", "search_kind": "joint", "windows": {study.HOLDOUT: window}},
            "baseline": result(baseline, study.BASELINE), "selected": result(candidate, {"rag_weight_pct": 10}),
            "holdout": {"double": {"baseline_net_return": baseline, "candidate_net_return": candidate,
                                   "net_return_improvement": candidate - baseline,
                                   "better_comparable_net_return": candidate > baseline}}}


def test_only_relative_double_cost_return_decides():
    assert release.compare_returns(_report(-.2, -.1))["better_comparable_net_return"]
    assert not release.compare_returns(_report(.1, .1))["better_comparable_net_return"]
    assert not release.compare_returns(_report(.2, .1))["better_comparable_net_return"]


def test_wrong_fold_or_unverified_ledger_cannot_be_compared():
    report = _report(.1, .2)
    report["selected"]["historical_confirmation"]["double"]["folds"][study.HOLDOUT]["sessions"] = 78
    with pytest.raises(ValueError, match="对账证据"):
        release.compare_returns(report)
    report = _report(.1, .2)
    report["search_kind"] = "portfolio"
    with pytest.raises(ValueError, match="联合优化"):
        release.compare_returns(report)



@pytest.fixture
def automatic(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from my_strategy.model_registry.registry import ModelRegistry
    from my_strategy.research_workbench import latent_api

    reg = ModelRegistry(tmp_path / "registry.sqlite", snapshot_path=None)
    native = {"kind": "expert_hybrid_tuned_fallback", "model_id": "native", "label": "Native 68/32"}
    receipts = {}

    def seal(run, baseline, candidate, incumbent=None):
        path = tmp_path / run / release.CONFIRMATION_REPORT
        path.parent.mkdir(parents=True)
        path.write_text("fixture", encoding="utf-8")
        verified = dict.fromkeys(("cash_verified", "equity_verified", "next_session_verified"), True)

        def accounts(value):
            return {cost: {"total_return": value, "max_drawdown": min(0, value), "sessions": 2,
                           "verification": verified.copy()} for cost in ("normal", "double")}

        report = {
            "schema": release.CONFIRMATION_SCHEMA, "mode": "prospective", "run_id": run, "scope": "main_star",
            "scope_count": 3984, "dates": ["2026-12-10", "2026-12-11"], "locked_at": "2026-12-09T17:00:00+08:00",
            "candidate": {"params": {"knn_weight_pct": 68, "rag_weight_pct": 10}, "source_run_id": "full-expert",
                          "rag_panel_run_id": "full-rag-panel", "mode": "standard",
                          "source_sha256": "c" * 64, "source_config_sha256": "d" * 64,
                          "scores_sha256": "e" * 64,
                          "max_fit_end": "2026-11-20"},
            "incumbent": native.copy() if incumbent is None else incumbent,
            "baseline": accounts(baseline), "selected": accounts(candidate),
            "frozen_selection_sha256": "a" * 64,
        }
        receipts[run] = (path, report, str(run).zfill(64))
        return report

    def checked(run):
        path, report, sha = receipts[run]
        return path, report, release._prospective_returns(report), sha

    monkeypatch.setattr(release, "_native_incumbent", lambda registry: native.copy())
    monkeypatch.setattr(release, "_prospective_checked", checked)
    monkeypatch.setattr(latent_api, "_submission", nullcontext)
    return reg, native, seal


def test_prospective_negatives_and_ties_choose_only_strictly_higher_net(automatic):
    reg, _, seal = automatic
    seal("round-tie", -.20, -.20)
    assert release.consider("round-tie", reg)["state"] == "not_replaced"
    assert reg.champion(release.KIND) is None
    seal("round-lose", -.20, -.25)
    assert release.consider("round-lose", reg)["state"] == "not_replaced"
    seal("round-winning", -.20, -.10)
    assert release.consider("round-winning", reg, enabled=lambda: False)["state"] == "promotion_disabled"
    proof = release.consider("round-winning", reg, enabled=lambda: True)
    assert proof["state"] == "activated"
    assert release.consider("round-winning", reg)["state"] == "already_active"
    assert reg.champion(release.KIND).model_id == proof["model_id"]
    assert release.status(reg)["parameters"]["knn_weight_pct"] == 68



def test_auto_promotion_uses_any_strict_gain_at_the_frozen_cost(automatic):
    reg, _, seal = automatic
    losing = seal("normal-only-win", .01, .009)
    losing["selected"]["normal"]["total_return"] = .05
    assert release.consider("normal-only-win", reg)["state"] == "not_replaced"

    winning = seal("tiny-stress-win", .01, .010000001)
    winning["selected"]["normal"]["total_return"] = .005
    decision = release.consider("tiny-stress-win", reg)
    assert decision["state"] == "activated"
    assert decision["cost"] == "double"
    assert decision["net_return_improvement"] == pytest.approx(1e-9)


def test_replacement_bindings_and_safe_rollback(automatic):
    reg, native, seal = automatic
    seal("round-first", -.20, -.10)
    seal("round-stale", -.20, 0.20)
    first = release.consider("round-first", reg)
    assert release.consider("round-stale", reg)["state"] == "incumbent_changed"
    incumbent = release.current_incumbent(reg)
    assert incumbent["source_sha256"] == "c" * 64
    assert incumbent["source_config_sha256"] == "d" * 64
    assert incumbent["scores_sha256"] == "e" * 64
    assert incumbent["max_fit_end"] == "2026-11-20"
    seal("round-second", .02, .03, incumbent)
    second = release.consider("round-second", reg)
    assert second["state"] == "activated"
    with pytest.raises(ValueError, match="已变化"):
        release.restore_previous(first["model_id"], reg)
    assert release.restore_previous(second["model_id"], reg)["model_id"] == first["model_id"]
    assert reg.champion(release.KIND).model_id == first["model_id"]
    assert release.consider("round-second", reg)["state"] == "retired"
    native["model_id"] = "changed-after-confirmation"
    with pytest.raises(ValueError, match="可恢复版本不同"):
        release.restore_previous(first["model_id"], reg)
    native["model_id"] = "native"
    assert release.restore_previous(first["model_id"], reg)["model_id"] == "native"
    assert reg.champion(release.KIND) is None


def test_registry_atomic_precondition_and_generic_promotion_guard(automatic):
    reg, _, seal = automatic
    seal("round-cas", .01, .02)
    result = release.consider("round-cas", reg, enabled=False)
    model_id = result["model_id"]
    with pytest.raises(ValueError, match="前瞻收益比较"):
        reg.promote(model_id)
    from my_strategy.model_registry.expert_tuned_fallback import KIND as NATIVE_KIND

    guard = {release.KIND: None, NATIVE_KIND: None}
    reg.register(name="concurrent-native", kind=NATIVE_KIND, stage="champion", run_id="native-run")
    assert not reg.replace_full_rag_champion(guard, model_id)
    assert reg.champion(release.KIND) is None


@pytest.mark.parametrize("field,value", [("mode", "rehearsal"), ("locked_at", "2026-12-10T16:00:00+08:00")])
def test_research_and_post_observation_selection_never_qualify(automatic, field, value):
    reg, _, seal = automatic
    report = seal("round-invalid", -.02, .04)
    report[field] = value
    with pytest.raises(ValueError, match="独立记录"):
        release.consider("round-invalid", reg)
    assert reg.champion(release.KIND) is None


def test_first_round_incumbent_uses_original_sealed_source_receipt(automatic, monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_round

    reg, _, seal = automatic
    report = seal("round-legacy-selector", -.02, .04)
    candidate = report["candidate"]
    receipt = {key: candidate.pop(key) for key in ("source_sha256", "source_config_sha256", "scores_sha256")}
    keys = ("mode", "source_run_id", "rag_panel_run_id", "max_fit_end")
    record = {"selected": candidate, "standard": receipt | {key: candidate[key] for key in keys}}
    monkeypatch.setattr(expert_full_rag_round, "load", lambda run_id: record)
    assert release.consider("round-legacy-selector", reg)["state"] == "activated"
    active = release.current_incumbent(reg)
    assert {key: active[key] for key in receipt} == receipt
    assert "source_sha256" not in candidate


def test_new_policy_cannot_bypass_unified_preflight_via_legacy_release(automatic, monkeypatch, tmp_path):
    reg, _, seal = automatic
    report = seal("v2", .01, .3)
    result = release._prospective_returns(report)
    report["selection_policy"] = {"version": "quality_rank_v2"}
    result["promotion_gate"] = {"passed": True}
    monkeypatch.setattr(release, "_prospective_checked", lambda _: (tmp_path / "reports/v2.json", report, result, "a" * 64))
    assert release.consider("v2", reg)["state"] == "unified_lifecycle_required"
    assert reg.champion(release.KIND) is None
