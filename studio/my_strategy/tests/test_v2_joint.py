from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import v2_joint as trial, v2_joint_phase as phase, v2_joint_review as review


def test_pinned_center_remains_readable_after_publication_and_detects_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(trial.latent_api, "_run_folder", lambda _: tmp_path)
    identity = {"schema": trial.center.SCHEMA, "run_id": "old", "round_id": "r1", "end": "2026-05-13"}
    path = tmp_path / trial.center.REPORT
    trial.write_json(path, identity | {"status": "ready"})
    trial.write_json(tmp_path / "status.json", identity | {
        "status": "completed", "report_sha256": trial.expert_replay._sha(path)})
    assert trial.snapshot("old")[0]["run_id"] == "old"
    trial.write_json(path, identity | {"status": "ready", "changed": True})
    with pytest.raises(ValueError, match="核验|校验"):
        trial.snapshot("old")


def test_only_replace_multimodal_and_preserve_missing_rag():
    old = pd.DataFrame({"date": pd.to_datetime(["2025-04-01"] * 3), "stock": ["A", "B", "C"],
                        "knn_rank": [.1, .8, np.nan], "multimodal_rank": [.8, .6, np.nan]}, index=[6, 2, 4])
    source = old.iloc[[1, 0]][["date", "stock"]].assign(knn_v1=[.8, .1], multi_v2=[.3, .9])
    out = trial.align(old, source)
    assert out.knn_rank.equals(old.knn_rank)
    assert old.multimodal_rank.iloc[0] == .8
    rag = old[["date", "stock"]].assign(rag_q50=[.1, np.nan, .9])
    result = trial.ab.panel.blend(out, rag, knn_weight_pct=68, rag_weight_pct=20, fixed_expert_mix=True)
    assert result.loc[6] == pytest.approx(.80 * (.68 * .1 + .32 * .9) + .20)
    assert result.loc[2] == pytest.approx(.68 * .8 + .32 * .3)
    assert np.isnan(result.loc[4])
    for data in (source.iloc[:1], source.assign(knn_v1=.3), source.assign(multi_v2=0.),
                 pd.concat([source, source.iloc[:1]])):
        with pytest.raises(ValueError):
            trial.align(old, data)


def matrix():
    plans = [{"top_n": 8}, {"top_n": 15}]
    rows = []
    for i, p, w, cost, old in trial.tasks(plans):
        rows.append(dict(family="original" if old else "joint", cost=cost, plan=i, rag_pct=w,
                         params=p | {"rag_weight_pct": w, "knn_weight_pct": 68},
                         net_return=100 if old or cost == "normal" else (1 - i - w / 100)))
    return plans, rows


def test_phase_uses_one_plan_and_unchanged_arms_even_if_normal_or_old_scores_higher():
    plans, rows = matrix()
    assert len(list(trial.tasks([{}] * 9))) == 160
    assert len(rows) == 48
    assert trial.best(rows)["plan"] == 0
    double = [r for r in rows if r["family"] == "joint" and r["cost"] == "double"]
    a, b = phase.pair(double, plans)
    assert a["plan"] == b["plan"] == 0 and a["rag_pct"] == 0 and b["rag_pct"] == 5
    for bad in (double[1:], double + [a], double[:-1] + [a], [a | {"params": {}}] + double[1:]):
        with pytest.raises(ValueError):
            phase.pair(bad, plans)


def test_verify_matrix_refuses_a_silent_change_in_scores(monkeypatch):
    plans, rows = matrix()
    for r in rows:
        r["mode"] = f"{r['family']}_{r['plan']:02}_{r['rag_pct']:02}"
        r["report"] = {"portfolio": plans[r["plan"]],
                       "folds": {fold: {"score_hash": "x"} for fold in trial.ab.study.DEVELOPMENT}}
    inputs = {"experts": "e1"}
    settings = {"plans": plans, "center_id": "c1", "center_sha256": "x", "experts": "e1", "score_sha256": "y",
                "knn_pct": 68, "weights": list(trial.ab.WEIGHTS), "default_pair": ["knn_v1", "multi_v2"]}
    report = {"round_id": "r1", "experiments": rows, "settings": settings, "winner": trial.best(rows)["mode"]}
    monkeypatch.setattr(review.latent_api, "_run_folder", lambda _: None)
    monkeypatch.setattr(review.center, "_verified", lambda *_: None)
    monkeypatch.setattr(review.latent_api, "_read", lambda _: {"sources": inputs, "round_id": "r1"})
    monkeypatch.setattr(review, "reports_digest", lambda _: "y")
    monkeypatch.setattr(trial, "portfolios", lambda _: plans)
    with pytest.raises(ValueError, match="不完整"):
        review.verified_modes(inputs, report)
    for r in rows:
        if r["family"] == "joint" and r["plan"] == 1:
            r["net_return"] += 2
    report["winner"] = trial.best(rows)["mode"]
    assert len(review.verified_modes(inputs, report)) == 24
    rows[-1]["report"]["folds"]["oos_1"]["score_hash"] = "tampered"
    with pytest.raises(ValueError, match="分数"):
        review.verified_modes(inputs, report)


def test_joint_engine_never_reads_reserved_fold_or_unsupported_cost():
    engine = trial.JointGrid(SimpleNamespace())
    for periods, cost in [(("oos_3",), "double"), (trial.ab.study.DEVELOPMENT, "free")]:
        with pytest.raises(ValueError):
            engine.summary(periods, {}, cost, archive=None)
