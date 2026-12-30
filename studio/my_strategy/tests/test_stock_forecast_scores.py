import json

import pandas as pd
import pytest

from my_strategy.research_workbench import stock_forecast_scores as readers


DAY = "2026-05-14"
SYMBOL = "002558.SZ"


@pytest.fixture
def archive(tmp_path, monkeypatch):
    """One eligible date, one extra RAG row excluded by KNN, one future row."""
    dates = pd.to_datetime([DAY, DAY, DAY, "2026-05-15"])
    keys = {"stock": [SYMBOL, "000006.SZ", "000007.SZ", SYMBOL], "date": dates}
    values = pd.DataFrame(keys)
    for name in readers.EXPERTS:
        values[f"{name}_rank"] = [.5, 1., None, 1.]
        values[f"{name}_q50"] = [-.01, .05, None, .6]
        values[f"{name}_raw_q50"] = [-.005, .045, None, .5]
    values["target"] = 777
    predictions = f"backtests/oos_1/{readers.HYBRID_ARM}_predictions.parquet"
    (tmp_path / predictions).parent.mkdir(parents=True)
    values.to_parquet(tmp_path / predictions, index=False)
    files = {predictions: {"sha256": readers.expert_replay._sha(tmp_path / predictions)}}
    key = {"prediction_key": "test"}
    (tmp_path / readers.expert_research.PREDICTION_EVIDENCE).write_text(json.dumps({**key, "files": files}))
    fold = {"period": "oos_1", "train": {"last_label_end": "2026-02-01"},
            "calibration": {"last_label_end": "2026-05-13"}}
    report = {**key, "prediction_evidence_sha256": readers.stable_hash(files), "folds": [fold]}
    rag = pd.DataFrame(keys).assign(rag_q50=[.01, .05, -.05, -.1], rag_latest_label_end="2026-05-12",
                                    rag_neighbors=30, rag_mean_similarity=.92, rag_reason="ok")
    path = tmp_path / readers.panel.SCORES
    path.parent.mkdir()
    rag.to_parquet(path, index=False)
    window = {"start": DAY, "end": "2026-05-15"}
    scope = {**window, "windows": {"oos_1": window}, "mode": "standard", "scope": "main_star",
             "source_run_id": "base", "source_sha256": "base-sha"}
    meta = {**scope, "run_id": "rag", "index_revision": "hash", "scores_sha256": readers.expert_replay._sha(path),
            "retrieval": {"label_maturity_policy": readers.MATURITY, "label_verification": readers.RECOMPUTED,
                          "window": 60, "min_cases": 10, "index_revision": "hash", "index_latest_date": "2026-05-15"}}
    monkeypatch.setattr(readers.panel, "catalog", lambda: [meta])
    monkeypatch.setattr(readers.panel, "metadata", lambda _: meta)
    monkeypatch.setattr(readers.panel, "source_scope", lambda _: (tmp_path, report, key, scope))
    monkeypatch.setattr(readers.latent_api, "_run_folder", lambda _: tmp_path)
    return meta, fold, path, rag


def test_only_same_day_eligible_scores_and_no_stale_substitution(archive):
    result = readers.scores(SYMBOL, DAY)
    assert all(row["rank"] == .5 and row["as_of"] == DAY for row in result.values())
    assert result["knn"]["fit_label_end"] == "2026-05-13"
    assert result["multimodal"]["score"] == -.01
    assert result["rag"]["latest_label_end"] == "2026-05-12"
    assert result["rag"]["neighbors"] == 30 and result["rag"]["similarity"] == .92
    assert "target" not in json.dumps(result, allow_nan=False)
    for day in ("2026-05-13", "2026-05-18"):
        assert all(row["rank"] is None and row["reason"] for row in readers.scores(SYMBOL, day).values())


def test_reject_fit_labels_at_signal_time(archive):
    _, fold, _, _ = archive
    fold["calibration"]["last_label_end"] = DAY
    assert all(row["rank"] is None and "标签" in row["reason"] for row in readers.scores(SYMBOL, DAY).values())


def test_reject_immature_rag_even_for_another_stock_in_cross_section(archive):
    meta, _, path, rag = archive
    rag.loc[1, "rag_latest_label_end"] = DAY
    rag.to_parquet(path, index=False)
    meta["scores_sha256"] = readers.expert_replay._sha(path)
    result = readers.scores(SYMBOL, DAY)
    assert result["knn"]["rank"] == .5 and result["multimodal"]["rank"] == .5
    assert result["rag"]["rank"] is None and "未成熟" in result["rag"]["reason"]


def test_missing_or_modified_rag_is_not_replaced_by_a_prior_score(archive):
    meta, _, path, rag = archive
    rag.loc[0, ["rag_q50", "rag_neighbors", "rag_mean_similarity", "rag_reason"]] = [
        None, 0, None, "evidence_window_unavailable",
    ]
    rag.to_parquet(path, index=False)
    meta["scores_sha256"] = readers.expert_replay._sha(path)
    result = readers.scores(SYMBOL, DAY)
    assert result["rag"]["neighbors"] == 0 and result["rag"]["rank"] is None
    assert "60 日" in result["rag"]["reason"]
    json.dumps(result, allow_nan=False)
    path.write_bytes(b"tamper")
    result = readers.scores(SYMBOL, DAY)
    assert result["rag"]["rank"] is None and "摘要" in result["rag"]["reason"]
    assert result["knn"]["rank"] == .5
