"""Test the four-way paired replay and its immutable download scope."""

from pathlib import Path

import pandas as pd
import pytest

from my_strategy.research_workbench import expert_trend_ablation as ablation


def _training(mode, **changes):
    source = "standard-run" if mode == "standard" else "trend-run"
    config = {
        "knn": {"neighbors": 12, "query_chunk": 256 if mode == "standard" else 1024},
        "seed": 42, "sources": {Path(name).stem: {"sha256": "same"}
                                for name in ablation.expert_replay.PANEL_FILES},
    } | changes
    window = {"start": "2025-03-03", "end": "2026-07-28"}
    scope = {"mode": mode, "scope": "main_star", "windows": {"oos_1": window}, **window,
             "source_run_id": source}
    report = {
        "folds": [{"period": "oos_1", "evaluation_sessions": 343}],
        "trend_training": {**ablation.expert_trend_training.WEB_DEFAULTS, "knn_weight_pct": 68},
        "input_coverage": {"multimodal_features_used": ["breadth"]},
    }
    return Path(source), report, config, scope


def _panel(standard):
    return {"run_id": "rag-run", "scope": standard[3]["scope"], "windows": standard[3]["windows"],
            "source_files": ablation._market_hashes(standard[2])}


def test_pair_requires_same_market_fold_and_model_settings():
    standard = _training("standard")
    valid = ablation._match(standard, _training("supertrend"), _panel(standard))
    assert valid["sessions"] == 343
    assert valid["trend"] == ablation.expert_trend_training.WEB_DEFAULTS
    with pytest.raises(ValueError, match="模型参数"):
        ablation._match(standard, _training("supertrend", seed=99), _panel(standard))
    wrong = _panel(standard) | {"source_files": {}}
    with pytest.raises(ValueError, match="冻结行情"):
        ablation._match(standard, _training("supertrend"), wrong)


def test_scores_isolate_filter_retraining_rag_and_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(ablation.expert_research, "_sequence_eligibility", lambda frame, features: (
        pd.Series(True, index=frame.index), None,
    ))
    days = pd.date_range("2025-03-03", periods=2, freq="B")
    keys = pd.DataFrame({"date": days.repeat(3), "stock": ["000001.SZ", "000002.SZ", "000003.SZ"] * 2})
    standard = keys.assign(knn_rank=[0.2, 0.8, 1.0] * 2, multimodal_rank=[0.4, 0.9, 0.1] * 2)
    raw = keys.assign(knn_rank=[0.9, 0.4, None] * 2, multimodal_rank=[0.8, 0.6, None] * 2,
                      effective_knn_weight=[0.6, 0.6, 0.0] * 2,
                      effective_multimodal_weight=[0.4, 0.4, 0.0] * 2,
                      supertrend_eligible=[True, True, False] * 2,
                      fallback_reason=[None, None, "supertrend_excluded"] * 2)
    raw["score"] = raw["hybrid_score"] = 0.6 * raw["knn_rank"] + 0.4 * raw["multimodal_rank"]
    path = tmp_path / "predictions.parquet"
    raw.to_parquet(path)
    window = {"path": path.name, "sha256": ablation.expert_replay._sha(path), "size_bytes": path.stat().st_size}
    rag = keys.assign(rag_q50=[0.01, 0.02, 0.5, 0.01, None, 0.5])
    tape = ablation.study.Tape(keys, standard, rag, days, pd.Series(dtype=float), pd.Series(dtype=object),
                               pd.DataFrame(), pd.DataFrame())
    scores, _ = ablation._scores(tape, tmp_path, window, {}, 5)
    assert scores["baseline"].iloc[2] == pytest.approx(0.712)
    assert scores["filter_only"].iloc[0] == scores["baseline"].iloc[0]
    assert pd.isna(scores["filter_only"].iloc[2])
    assert scores["conditioned"].iloc[0] != scores["filter_only"].iloc[0]
    assert scores["conditioned_rag"].iloc[0] == pytest.approx(0.95 * scores["conditioned"].iloc[0] + 0.05 * 0.5)
    assert pd.isna(scores["conditioned_rag"].iloc[2])
    assert scores["conditioned_rag"].iloc[4] == scores["conditioned"].iloc[4]
    raw.loc[2, "supertrend_eligible"] = True
    raw.to_parquet(path)
    window.update(sha256=ablation.expert_replay._sha(path), size_bytes=path.stat().st_size)
    with pytest.raises(ValueError, match="准入标记"):
        ablation._scores(tape, tmp_path, window, {}, 5)


def test_download_verifies_archived_file_and_rejects_unlisted_cost(tmp_path, monkeypatch):
    relative = "backtests/oos_1/baseline/normal/trades.parquet"
    ledger = tmp_path / relative
    ledger.parent.mkdir(parents=True)
    pd.DataFrame({"stock": ["000001.SZ"]}).to_parquet(ledger)
    report_path = tmp_path / ablation.REPORT
    record = {"folds": [{"id": "oos_1"}],
              "artifacts": [{"path": relative, "sha256": ablation.expert_replay._sha(ledger)}]}
    monkeypatch.setattr(ablation, "result", lambda run_id: (report_path, record))
    assert ablation.download("test", "oos_1", "baseline", "normal", "trades") == ledger
    with pytest.raises(ablation.latent_api.RouteError, match="没有此项"):
        ablation.download("test", "oos_1", "baseline", "..", "trades")
    ledger.write_bytes(b"modified")
    with pytest.raises(ValueError, match="摘要"):
        ablation.download("test", "oos_1", "baseline", "normal", "trades")


def test_prepare_rejects_bad_options_before_touching_artifacts(monkeypatch):
    monkeypatch.setattr(ablation, "catalog", lambda: pytest.fail("invalid options reached the artifact catalog"))
    for payload in ({"rag_weight_pct": True}, {"weight": 5}, {"rag_weight_pct": 101}):
        with pytest.raises(ValueError):
            ablation.prepare(payload)
