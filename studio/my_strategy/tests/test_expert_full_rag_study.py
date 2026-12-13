from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.research_workbench import expert_full_rag_study as study


def test_modes_change_only_their_search_parameters():
    fixed = {"knn_weight_pct": 62, "rag_weight_pct": 15}
    identity = {"fixed_blend": fixed}
    portfolio = study._params(identity, {"top_n": 10})
    assert {name: portfolio[name] for name in fixed} == fixed
    assert {name: portfolio[name] for name in study.PARAMS} == study.PORTFOLIO_BASELINE | {"top_n": 10}
    blend = study._params(identity, {"blend": "63:20"})
    assert blend == study.PORTFOLIO_BASELINE | {"knn_weight_pct": 63, "rag_weight_pct": 20}
    assert study._params(identity, {"blend": "70:10", "rebalance_days": 6}) == (
        study.PORTFOLIO_BASELINE | {"rebalance_days": 6, "knn_weight_pct": 70, "rag_weight_pct": 10}
    )


def test_fixed_portfolio_blend_requires_the_exact_archived_panel(tmp_path, monkeypatch):
    sealed = {"schema": study.SCHEMA, "run_id": "weight-run", "source_run_id": "train-run",
              "rag_panel_run_id": "panel-run", "scores_sha256": "score-hash",
              "search_kind": "blend_weight", "selected": {"params": {"knn_weight_pct": 65, "rag_weight_pct": 20}}}
    study.write_json(tmp_path / study.SELECTION, sealed)
    monkeypatch.setattr(study.latent_api, "_run_folder", lambda run_id: tmp_path)
    snapshot = {"run_id": "panel-run", "scores_sha256": "score-hash", "source_run_id": "train-run"}
    spec = {"search_kind": "portfolio", "blend_study_run_id": "weight-run"}
    assert study._fixed_blend(spec, snapshot, legacy=True) == (sealed["selected"]["params"], "weight-run")
    assert study._fixed_blend(spec, snapshot) == ({"knn_weight_pct": 68, "rag_weight_pct": 20}, "weight-run")
    with pytest.raises(ValueError, match="同一训练"):
        study._fixed_blend(spec, snapshot | {"scores_sha256": "different-hash"})


def test_rag_optimization_seals_development_winner_before_holdout_and_resumes(tmp_path, monkeypatch):
    identity = {
        "trials": 2, "seed": 42, "source_run_id": "train", "rag_panel_run_id": "rag",
        "scores_sha256": "scores", "source_files": {"panel.parquet": "frozen"},
        "search_kind": "blend_weight", "search_space": {"blend": ["61:10", "60:20"]},
        "fixed_blend": study.DEFAULT_BLEND,
        "windows": {study.HOLDOUT: {"start": "2026-04-01", "end": "2026-07-28", "sessions": 80}},
    }
    monkeypatch.setattr(study, "_source", lambda spec: (identity, tmp_path, {}, {}))
    monkeypatch.setattr(study.panel, "load", lambda run_id: (pd.DataFrame(), {}))
    monkeypatch.setattr(study, "create_run_context",
                        lambda **kwargs: SimpleNamespace(to_dict=lambda: {"run_id": kwargs["run_id"]}))
    calls = []

    class Replay:
        def __init__(self, *args):
            pass

        def summary(self, periods, params, cost, *, archive=None):
            calls.append((periods, params["rag_weight_pct"], cost))
            if archive is None and len(calls) == 1:
                study.write_json(tmp_path / study.PAUSE, {})
            if periods == (study.HOLDOUT,):
                selection = study.latent_api._read(tmp_path / study.SELECTION)
                assert selection["selected"]["params"]["rag_weight_pct"] == 20
                result = -.02 if params["rag_weight_pct"] == 20 else -.03
            else:
                result = .01 * params["rag_weight_pct"]
            files = []
            if archive:
                target = (tmp_path / f"{archive[1]}-{periods[0]}-{cost}.csv")
                target.write_text("ledger", encoding="ascii")
                files = [{"path": target.name, "sha256": study.expert_replay._sha(target)}]
            return {"aggregate": {"compounded_return": result},
                    "folds": {period: {"total_return": result} for period in periods}, "artifacts": files}

        def coverage(self, period):
            return {"roster_stocks": 3902}

    monkeypatch.setattr(study, "Replay", Replay)
    assert study._run(tmp_path, "run", {}) is None
    assert calls == [(study.DEVELOPMENT, 10, "double")]
    assert not (tmp_path / study.SELECTION).exists()
    (tmp_path / study.PAUSE).unlink()
    report_path = study._run(tmp_path, "run", {})
    report = study.latent_api._read(report_path)
    assert report["holdout"]["double"]["better_comparable_net_return"]
    assert report["holdout"]["double"]["net_return_improvement"] == pytest.approx(.01)
    assert len(calls) == 10
    assert report["metrics_basis"]["historical_replay_opened"] is False
    assert study._run(tmp_path, "run", {}) == report_path
    assert len(calls) == 10
    (tmp_path / report["artifacts"][0]["path"]).write_text("tampered", encoding="ascii")
    with pytest.raises(ValueError, match="指纹"):
        study._run(tmp_path, "run", {})
