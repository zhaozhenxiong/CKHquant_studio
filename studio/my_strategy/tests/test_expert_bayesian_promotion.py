from copy import deepcopy
from hashlib import sha256
import json

import pandas as pd
import pytest

from my_strategy.model_registry import expert_bayesian_promotion as promotion
from my_strategy.research_workbench import expert_bayesian_blend_study, expert_decision_evidence, expert_forward
from my_strategy.research_workbench.expert_blend_policy import BlendPolicy


def _write(root, relative, value):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, pd.DataFrame):
        value.to_parquet(path, index=False)
    else:
        path.write_text(json.dumps(value), encoding="utf-8")
    return {"file": relative, "sha256": sha256(path.read_bytes()).hexdigest()}


def test_development_leader_never_becomes_a_production_candidate(tmp_path):
    _write(tmp_path, promotion.STUDY_REPORT, {
        "schema_version": 1, "run": {"run_id": tmp_path.name}, "arm": "knn60_multimodal40", "causal_inner": None,
        "selected": {"trial_id": "trial-1", "production_eligible": True},
    })
    result = promotion.readiness(tmp_path)
    assert result["state"] == "development_only"
    assert result["production_eligible"] is False and result["winner"] is None
    assert [item["code"] for item in result["blockers"]] == ["causal_inner_missing", "hybrid_forward_unsupported"]
    assert result["prospective"] == {"valid_captures": 0, "required_captures": 60}


@pytest.fixture
def blend_study(tmp_path):
    ledger_names = (*expert_bayesian_blend_study.LEDGERS, *expert_decision_evidence.TABLES)
    metrics = {
        "sessions": 20,
        "verification": {"cash_verified": True, "equity_verified": True, "next_session_verified": True},
        "decision_verification": {"verified": True},
        "ledgers_sha256": {f"{name}.parquet": "a" * 64 for name in ledger_names},
    }
    windows = ["oos_3", "historical_replay"]
    confirmation = {cost: {"folds": {fold: metrics.copy() for fold in windows}} for cost in promotion.COSTS}
    baseline = {"number": 1, "params": {"knn_weight_pct": 60}}
    selected = {"number": 2, "params": {"knn_weight_pct": 65}}
    source, space = "history", {"knn_weight_pct": list(range(40, 86))}
    return {
        "schema_version": 1, "run": {"run_id": tmp_path.name}, "arm": "knn60_multimodal40",
        "search_kind": "blend_weight", "study_status": "historical_research_only", "source_run_id": source,
        "search_space": space,
        "search_identity": {"search_kind": "blend_weight", "source_run_id": source, "source_report_sha256": "a" * 64,
                            "search_space": space, "trials": 2, "blend_policy": BlendPolicy().identity()},
        "confirmation_folds": windows, "completed_trials": 2, "total_trials": 2,
        "trials": [deepcopy(baseline), deepcopy(selected)],
        "baseline": baseline | {"historical_confirmation": deepcopy(confirmation)},
        "selected": selected | {"historical_confirmation": confirmation},
    }


def test_blend_weight_history_stays_development_only(tmp_path, blend_study, monkeypatch):
    blend_study.update(production_eligible=True, causal_inner={"file": "made-up.json"}, release_candidates=["weight"])
    monkeypatch.setattr(promotion, "_paired_forward",
                        lambda *_: pytest.fail("A weight experiment cannot use the portfolio release path"))
    _write(tmp_path, promotion.STUDY_REPORT, blend_study)

    result = promotion.readiness(tmp_path)

    assert result["state"] == "development_only"
    assert result["production_eligible"] is False and result["winner"] is None
    assert [item["code"] for item in result["blockers"]] == [
        "blend_point_in_time_scores_missing", "blend_forward_unsupported",
    ]
    assert result["prospective"] == {"valid_captures": 0, "required_captures": 60}


@pytest.mark.parametrize("problem", ["mode_missing", "trial_missing", "invalid_weight", "wrong_policy", "wrong_cost", "missing_ledger"])
def test_unbound_blend_weight_history_is_blocked(tmp_path, blend_study, problem):
    selected = blend_study["selected"]
    if problem == "mode_missing":
        blend_study.pop("search_kind")
    if problem == "trial_missing":
        selected["params"]["knn_weight_pct"] = 66
    if problem == "invalid_weight":
        selected["params"]["knn_weight_pct"] = 65.0
    if problem == "wrong_policy":
        blend_study["search_identity"]["blend_policy"]["eligibility"] = "anything"
    if problem == "wrong_cost":
        selected["historical_confirmation"].pop("double")
    if problem == "missing_ledger":
        selected["historical_confirmation"]["normal"]["folds"]["oos_3"]["ledgers_sha256"].pop("daily.parquet")
    _write(tmp_path, promotion.STUDY_REPORT, blend_study)

    result = promotion.readiness(tmp_path)

    assert result["state"] == "blocked"
    assert result["production_eligible"] is False and result["winner"] is None
    assert [item["code"] for item in result["blockers"]] == ["study_unavailable"]


@pytest.fixture
def sealed(tmp_path):
    windows = [
        {"period": "oos-1", "start": "2025-01-13", "end": "2025-01-17"},
        {"period": "oos-2", "start": "2025-02-10", "end": "2025-02-14"},
    ]
    rows = pd.DataFrame([{
        "date": "2025-01-03", "stock": "600001.SH", "training_max_label_date": "2025-01-02",
        "label_end": "2025-01-10", "input_available_at": "2025-01-03T15:00:00+08:00", "score": 0.45,
    }])
    tape = _write(tmp_path, "data/inner.parquet", rows)
    arm = "domestic_gpu"
    inner = {
        "schema_version": 1, "study_run_id": tmp_path.name, "arm": arm,
        "folds": [{"period": window["period"], "outer_start": window["start"], "tape": tape} for window in windows],
    }
    ledgers = {
        cost: {kind: _write(tmp_path, f"ledgers/{cost}/{kind}.parquet", pd.DataFrame({"date": ["2025-02-14"]}))
               for kind in promotion.LEDGERS}
        for cost in promotion.COSTS
    }
    parameters = {"rebalance_days": 5, "top_n": 10, "max_weight": 0.1, "max_industry_weight": 0.35}
    study = {
        "schema_version": 1, "run": {"run_id": tmp_path.name}, "arm": arm, "outer_windows": windows,
        "causal_inner": _write(tmp_path, "data/inner.json", inner),
        "selected": {"trial_id": "trial-1"},
        "release_candidates": ["trial-1"],
        "trials": [{"trial_id": "trial-1", "parameters": parameters, "ledgers": ledgers, "historical_gate": True}],
    }
    winner = {
        "schema_version": 1, "study_run_id": tmp_path.name, "arm": arm, "trial_id": "trial-1",
        "parameters": parameters, "ledgers": ledgers, "last_viewed_session": "2025-02-14",
        "sealed_at": "2025-02-14T16:00:00+08:00",
    }
    _write(tmp_path, "status.json", {"status": "completed"})
    return tmp_path, study, winner, inner, rows


def _write_study(root, study, winner):
    stamp = _write(root, promotion.STUDY_REPORT, study)
    winner["study_sha256"] = stamp["sha256"]
    _write(root, promotion.WINNER_REPORT, winner)


def test_verified_winner_metadata_does_not_substitute_for_forward_evidence(sealed):
    root, study, winner, _, _ = sealed
    _write_study(root, study, winner)
    result = promotion.readiness(root)
    assert result["state"] == "blocked" and not result["production_eligible"]
    assert result["winner"]["parameters"] == winner["parameters"]
    assert [item["code"] for item in result["blockers"]] == ["forward_unverified"]
    assert sorted(path.name for path in root.iterdir()) == ["data", "ledgers", "reports", "status.json"]


@pytest.mark.parametrize("problem", ["multiple", "crossing_label", "late_features", "altered_ledger", "backdated_seal"])
def test_inconsistent_causal_or_unique_winner_evidence_is_rejected(sealed, problem):
    root, study, winner, inner, scores = sealed
    if problem == "multiple":
        study["release_candidates"].append("trial-2")
    if problem in {"crossing_label", "late_features"}:
        column, value = ("label_end", "2025-01-13") if problem == "crossing_label" else (
            "input_available_at", "2025-01-03T19:00:00+08:00",
        )
        scores[column] = value
        inner["folds"][0]["tape"] = _write(root, "data/wrong_inner.parquet", scores)
        study["causal_inner"] = _write(root, "data/inner.json", inner)
    if problem == "backdated_seal":
        winner["sealed_at"] = "2025-02-14T14:59:59+08:00"
    _write_study(root, study, winner)
    if problem == "altered_ledger":
        _write(root, "ledgers/double/trades.parquet", pd.DataFrame({"date": ["2025-02-13"]}))
    result = promotion.readiness(root)
    assert result["production_eligible"] is False and result["winner"] is None
    assert [item["code"] for item in result["blockers"]] == ["winner_unverified"]


def test_unreadable_study_is_not_a_release(sealed):
    root, study, winner, _, _ = sealed
    study["arm"] = []
    _write_study(root, study, winner)
    result = promotion.readiness(root)
    assert result["production_eligible"] is False and result["winner"] is None
    assert result["blockers"][0]["code"] == "study_unavailable"


def test_paired_forward_requires_sixty_new_sessions_and_same_market_tape(sealed, monkeypatch):
    root, study, winner, _, _ = sealed
    arm = "domestic_gpu"
    winner["candidate"] = {"run_id": "challenger", "arm": arm}
    study["incumbent"] = {"run_id": "incumbent", "arm": arm}
    dates = pd.bdate_range("2025-02-18", periods=60).strftime("%Y-%m-%d").tolist()
    evidence = {}
    config = {"portfolio": winner["parameters"], "initial_cash": 1_000_000, "expense_model": {},
              "cost_multipliers": {"normal": 1, "double": 2}, "seed": 42}
    manifest = {"model_versions": [{"available_at": "2025-02-17T16:00:00+08:00"}]}
    for run_id, growth in (("challenger", 1.002), ("incumbent", 1.001)):
        folder = root / run_id
        captures = {}
        for day in dates:
            market = {"files": {role: {"sha256": role} for role in expert_forward.MARKET_ROLES}}
            captures[day] = _write(folder, f"expert_forward/captures/{day}/manifest.json", market)["sha256"]
        artifacts = {}
        for cost in promotion.COSTS:
            leaf = f"{arm}_{cost}_daily.parquet"
            daily = pd.DataFrame({"date": dates, "equity": [1_000_000 * growth ** i for i in range(1, 61)]})
            artifacts[leaf] = _write(folder, f"expert_forward/acceptance/{leaf}", daily)["sha256"]
        receipt = {"sessions": dates.copy(), "capture_manifests": captures, "artifacts": artifacts}
        evidence[run_id] = (folder, manifest, receipt, config)
    monkeypatch.setattr(promotion, "_formal_evidence", lambda root, binding: evidence[binding["run_id"]])

    checked = promotion._paired_forward(root, study, winner)
    assert checked["valid_captures"] == 60 and checked["comparison"]["double"]["ci95_low"] > 0
    reference = evidence["incumbent"][2]
    reference["sessions"].pop()
    with pytest.raises(ValueError, match="窗口"):
        promotion._paired_forward(root, study, winner)
    reference["sessions"].append(dates[-1])
    winner["last_viewed_session"] = dates[0]
    with pytest.raises(ValueError, match="窗口"):
        promotion._paired_forward(root, study, winner)
    winner["last_viewed_session"] = "2025-02-14"
    first = dates[0]
    altered = {"files": {role: {"sha256": "other"} for role in expert_forward.MARKET_ROLES}}
    reference["capture_manifests"][first] = _write(
        evidence["incumbent"][0], f"expert_forward/captures/{first}/manifest.json", altered,
    )["sha256"]
    with pytest.raises(ValueError, match="同一行情"):
        promotion._paired_forward(root, study, winner)
