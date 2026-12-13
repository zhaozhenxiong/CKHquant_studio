from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import market_decisions as decisions
from my_strategy.research_workbench import expert_full_rag_panel as panel


def test_components_reconcile_to_the_actual_policy_and_keep_fallbacks_date_local():
    frame = pd.DataFrame({"date": pd.to_datetime(["2026-12-09"] * 4 + ["2026-12-10"] * 2),
                          "stock": ["A", "B", "C", "D", "A", "B"], "signal_eligible": True})
    forecasts = frame[decisions.KEYS].assign(knn_rank=[1., .5, .25, np.nan, .5, 1.],
                                            multimodal_rank=[.5, 1., np.nan, 1., 1., .5])
    rag = frame[decisions.KEYS].assign(rag_q50=[.1, .2, np.nan, 99., .4, .2])
    tables = {"selected": forecasts, "baseline": forecasts, "rag": rag}
    model = {"params": {"knn_weight_pct": 68, "rag_weight_pct": 5}}
    result = decisions.components(frame, tables, "candidate", model)
    expected = panel.blend(forecasts, rag, knn_weight_pct=68, rag_weight_pct=5, fixed_expert_mix=True)
    pd.testing.assert_series_equal(result["score"], expected, check_names=False)
    summed = result[["knn_contribution", "multimodal_contribution", "rag_contribution"]].sum(axis=1, min_count=1)
    np.testing.assert_allclose(summed.loc[expected.notna()], expected.dropna(), atol=1e-12, rtol=0)
    assert result.loc[2, "effective_rag_weight_pct"] == 0
    assert result.loc[2, "fallback_reason"] == "rag_unavailable"
    assert result.loc[3, "fallback_reason"] == "expert_unavailable"
    assert result.loc[4, "rag_rank"] == 1.
    assert result.loc[0, "rag_rank"] == .5
    off = decisions.components(frame, tables, "baseline", {"params": {"knn_weight_pct": 68, "rag_weight_pct": 0}})
    assert off.loc[0, "fallback_reason"] == "rag_disabled"
    assert off.loc[2, "fallback_reason"] == "multimodal_unavailable"
    assert off.loc[3, "fallback_reason"] == "expert_unavailable"
    assert off["effective_rag_weight_pct"].eq(0).all()


def test_components_reject_non_mature_rag_cases():
    frame = pd.DataFrame({"date": pd.to_datetime(["2026-12-09"]), "stock": ["A"]})
    forecasts = frame.assign(knn_rank=1., multimodal_rank=.5)
    rag = frame.assign(rag_q50=.1, rag_latest_label_end="2026-12-09")
    with pytest.raises(ValueError, match="严格早于"):
        decisions.components(frame, {"selected": forecasts, "rag": rag}, "candidate",
                             {"params": {"knn_weight_pct": 68, "rag_weight_pct": 5}})


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(decisions, "ARTIFACT_ROOT", tmp_path / "derived")
    folder = tmp_path / "run"
    daily = pd.DataFrame({"run_id": ["run", "run"], "date": ["2026-12-09", "2026-12-10"]})
    selection = daily.assign(stock="A", score=.8, target_weight=.1)
    score_rows = selection.assign(date=pd.to_datetime(selection["date"]), base_score=.75)
    records = decisions.write(folder, "oos", "candidate", {"daily": daily, "selection_candidates": selection}, score_rows)
    report = {"market_decisions": {"schema": decisions.SCHEMA, "files": records}}

    def verify(account):
        if account not in {"candidate", "baseline"}:
            raise ValueError("unknown account")

    return SimpleNamespace(folder=folder, source_type="run", model_id="a" * 16, run_id="run", cost="double",
                           report=report, accounts=("candidate", "baseline"), verify_account=verify,
                           folds=({"id": "oos", "start": "2026-12-09", "end": "2026-12-10"},))


def test_new_evidence_is_bound_to_its_account_and_can_filter_string_or_timestamp_dates(source):
    assert decisions.catalog(source, "candidate")["tables"] == ["selection_candidates", "score_components"]
    assert len(decisions.read(source, "candidate", day="2026-12-10")) == 1
    scores = decisions.read(source, "candidate", "score_components", day="2026-12-09")
    assert scores.iloc[0]["date"] == "2026-12-09"
    assert decisions.read(source, "baseline") is None
    with pytest.raises(ValueError, match="unknown account"):
        decisions.read(source, "watchlist")


def test_missing_and_legitimate_empty_decisions_are_different(source):
    assert decisions.read(source, "candidate", "decision_candidates") is None
    report = source.report
    daily = pd.DataFrame({"run_id": ["run"], "date": ["2026-12-09"]})
    empty = pd.DataFrame(columns=["signal_date", "stock", "score", "target_weight"])
    report["market_decisions"]["files"] += decisions.write(
        source.folder, "oos", "baseline", {"daily": daily, "decision_candidates": empty},
        pd.DataFrame(columns=["date", "stock", "score"]))
    result = decisions.read(source, "baseline", "decision_candidates")
    assert result is not None and result.empty


def test_reject_modified_cross_run_and_out_of_window_evidence(source):
    item = source.report["market_decisions"]["files"][0]
    path = source.folder / item["path"]
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="摘要"):
        decisions.read(source, "candidate")
    frame = pd.DataFrame({"date": ["2026-12-11"], "stock": ["A"], "run_id": ["run"]})
    frame.to_parquet(path, index=False)
    item["sha256"] = decisions.expert_replay._sha(path)
    with pytest.raises(ValueError, match="越界"):
        decisions.read(source, "candidate")
    frame = frame.assign(date="2026-12-10", run_id="another")
    frame.to_parquet(path, index=False)
    item["sha256"] = decisions.expert_replay._sha(path)
    with pytest.raises(ValueError, match="越界"):
        decisions.read(source, "candidate")


def test_native_archive_decisions_are_read_without_rebuilding_or_mutating_them(source, monkeypatch):
    source.source_type = "archive"
    source.report = {"label": "frozen"}
    relative = "native/candidate/decision_candidates.parquet"
    target = source.folder / relative
    target.parent.mkdir(parents=True)
    pd.DataFrame({"signal_date": ["2026-12-09"], "stock": ["A"],
                  "score": [.8], "target_weight": [.1]}).to_parquet(target, index=False)
    digest = decisions.expert_replay._sha(target)
    archived = SimpleNamespace(report={"artifacts": [{"path": relative, "sha256": digest}]},
                               ledger_path=lambda cost, fold, arm, table: f"native/{arm}/{table}.parquet")
    monkeypatch.setattr(decisions.production_backtest, "_pinned", lambda *_args: archived)
    assert decisions.catalog(source, "candidate")["tables"] == ["decision_candidates"]
    rows = decisions.read(source, "candidate", "decision_candidates", day="2026-12-09")
    assert rows.iloc[0]["target_weight"] == .1
    assert decisions.expert_replay._sha(target) == digest
    assert decisions.read(source, "candidate", "selection_candidates") is None


def test_derived_metadata_is_bound_to_the_original_report_and_payload(source):
    _, binding = decisions._parent(source)
    root = decisions._derived_folder(binding)
    root.mkdir(parents=True)
    path = root / "scores.parquet"
    pd.DataFrame({"date": ["2026-12-09"], "stock": ["A"], "run_id": ["run"]}).to_parquet(path, index=False)
    manifest = {"schema": decisions.SCHEMA, "binding": binding, "files": [
        {"fold": "oos", "account": "baseline", "table": "score_components", "path": "scores.parquet",
         "sha256": decisions.expert_replay._sha(path)}]}
    decisions.write_json(root / "manifest.json", manifest)
    assert decisions.read(source, "baseline", "score_components") is not None
    manifest["binding"] = {**binding, "cost": "normal"}
    decisions.write_json(root / "manifest.json", manifest)
    with pytest.raises(ValueError, match="身份"):
        decisions.read(source, "baseline", "score_components")


def test_auxiliary_market_failure_leaves_a_recoverable_receipt(tmp_path, monkeypatch):
    from my_strategy.core import paths
    from my_strategy.research_workbench import expert_lifecycle, market_context

    monkeypatch.setattr(paths, "ARTIFACT_ROOT", tmp_path)

    def unavailable(selection):
        raise ValueError("frozen input unavailable")

    monkeypatch.setattr(market_context, "refresh_selected_frozen", unavailable)
    result = expert_lifecycle._refresh_market_views("research_best")
    assert result == {"status": "failed", "selection": "research_best", "reason": "frozen input unavailable"}
    import json

    receipt = json.loads((tmp_path / "market_view_status/lifecycle-research_best.json").read_text(encoding="utf-8"))
    assert receipt == result
