from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import expert_api, expert_full_rag_panel as panel


def test_three_way_ranks_and_production_fallback_are_date_local():
    scores = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-05"] * 4 + ["2026-01-06"] * 2),
        "stock": ["A", "B", "C", "D", "A", "B"],
        "knn_rank": [1.0, .75, .5, np.nan, .5, 1.0],
        "multimodal_rank": [.5, .75, np.nan, 1.0, 1.0, .5],
    }).set_index(["date", "stock"])
    rag = scores.reset_index().loc[:, ["date", "stock"]].assign(rag_q50=[0, .3, np.nan, 99, .5, .2])
    result = panel.blend(scores, rag, knn_weight_pct=60, rag_weight_pct=20)
    assert result.index.equals(scores.index)
    assert result.tolist()[:3] == pytest.approx([.8, .8, .5])
    assert np.isnan(result.iloc[3])
    assert result.tolist()[4:] == pytest.approx([.70, .80])
    value = panel.blend(scores, rag, knn_weight_pct=68, rag_weight_pct=0)
    assert value.iloc[0] == pytest.approx(.84)
    assert value.iloc[2] == .5


def test_missing_rag_uses_current_production_weights():
    scores = pd.DataFrame({"date": ["2026-01-05"], "stock": ["A"], "knn_rank": [.5], "multimodal_rank": [1.0]})
    rag = pd.DataFrame(columns=["date", "stock", "rag_q50"])
    result = panel.blend(scores, rag, knn_weight_pct=50, rag_weight_pct=25)
    assert result.iloc[0] == pytest.approx(.66)


def test_catalog_rejects_incomplete_archive(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(panel.latent_api, "RUNS", tmp_path)
    item = tmp_path / "rag-test"
    (item / "reports").mkdir(parents=True)
    panel.write_json(item / panel.REPORT, {"schema": panel.SCHEMA, "run_id": item.name})
    panel.write_json(item / "status.json", {"status": "failed"})
    assert panel.catalog() == []
    with pytest.raises(ValueError, match="未完成"):
        panel.metadata(item.name)


def test_rag_search_preserves_pinned_source_and_accepts_all_search_modes(monkeypatch):
    monkeypatch.setattr(panel, "metadata", lambda _: {"source_run_id": "expert-archive", "end": "2026-07-28"})
    for kind in ("blend_weight", "portfolio", "joint"):
        spec = expert_api._rag_bayesian_spec({"rag_panel_run_id": "rag-panel", "search_kind": kind})
        assert spec["source_run_id"] == "expert-archive" and spec["search_kind"] == kind
    with pytest.raises(expert_api.RouteError, match="来源不一致"):
        expert_api._rag_bayesian_spec({"rag_panel_run_id": "rag-panel", "source_run_id": "other"})
    with pytest.raises(expert_api.RouteError, match="冻结归档"):
        expert_api._rag_bayesian_spec({"rag_panel_run_id": "rag-panel", "start": "2026-07-01"})


@pytest.mark.parametrize("kind", ["blend_weight", "portfolio", "joint"])
def test_rag_preflight_and_submission_use_same_limits_and_identity(kind, monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_study as study
    from my_strategy.research_workbench.expert_bayesian_joint_study import position_cap_space

    snapshot = {"source_run_id": "source", "scope": "main_star", "mode": "standard",
                "start": "2025-03-03", "end": "2026-07-28", "windows": {}}
    monkeypatch.setattr(panel, "metadata", lambda _: snapshot)
    monkeypatch.setattr(expert_api, "_submit", lambda _, spec, identity, end: spec)

    def identity(spec):
        space = {"blend": list(study.BLENDS)} if kind != "portfolio" else {}
        if kind != "blend_weight":
            _, grid = position_cap_space(spec["position_caps"])
            space.update({name: list(grid[name]) for name in study.PARAMS})
        return {**spec, "search_space": space, "fixed_blend": study.DEFAULT_BLEND, "initial_cash": 1000000,
                "expense_model": {"commission": .0003}, "comparison_portfolio": study.PORTFOLIO_BASELINE}

    monkeypatch.setattr(study, "search_identity", identity)
    inputs = {"rag_panel_run_id": "panel", "search_kind": kind, "trials": 26}
    caps = {"max_weight": {"min_pct": 8, "max_pct": 11, "step_pct": 2}}
    if kind != "blend_weight":
        inputs["position_caps"] = caps
    preview = expert_api._preview_joint_bayesian(inputs)
    submitted = expert_api._submit_bayesian(inputs)
    assert submitted["input_identity"]["search_space"] == preview["search_space"]
    assert preview["settings"] == {k: v for k, v in submitted.items() if k != "input_identity"}
    if kind == "blend_weight":
        assert preview["limits"]["max_trials"] == 26
        for handler in (expert_api._preview_joint_bayesian, expert_api._submit_bayesian):
            with pytest.raises(expert_api.RouteError, match="26"):
                handler({**inputs, "trials": 27})
            with pytest.raises(expert_api.RouteError, match="仓位"):
                handler({**inputs, "position_caps": caps})
    else:
        assert preview["search_space"]["max_weight"] == [.08, .10]
        assert submitted["position_caps"] == position_cap_space(caps)[0]
        for handler in (expert_api._preview_joint_bayesian, expert_api._submit_bayesian):
            with pytest.raises(expert_api.RouteError, match="单股"):
                handler({**inputs, "position_caps": {"max_weight": {}}})
    if kind == "portfolio":
        fixed = {"min_pct": 20, "max_pct": 20, "step_pct": 1}
        locked = {**inputs, "position_caps": {"max_weight": fixed, "max_industry_weight": fixed}}
        limits = expert_api._preview_joint_bayesian(locked)["limits"]
        assert limits["max_trials"] == limits["independent_combinations"] == 98
        for handler in (expert_api._preview_joint_bayesian, expert_api._submit_bayesian):
            with pytest.raises(expert_api.RouteError, match="98"):
                handler({**locked, "trials": 99})
