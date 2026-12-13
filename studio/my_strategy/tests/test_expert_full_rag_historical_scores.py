from pathlib import Path

import pandas as pd
import pytest

from my_strategy.core.run_context import stable_hash
from my_strategy.research_workbench import expert_full_rag_historical_scores as history
from my_strategy.research_workbench.runner import write_json


def _scores(dates):
    return pd.DataFrame({
        "date": dates, "stock": "600000.SH", "rag_q50": [0.03, 0.02],
        "rag_latest_label_end": dates - pd.Timedelta(days=1),
    })


def test_historical_scoring_rejects_a_same_day_label():
    dates = pd.DatetimeIndex(["2026-07-29", "2026-07-30"])
    frame = _scores(dates)
    pd.testing.assert_frame_equal(history._validate(frame, dates), frame)

    frame.loc[1, "rag_latest_label_end"] = dates[1]
    with pytest.raises(ValueError, match="成熟近邻"):
        history._validate(frame, dates)


def test_historical_scores_reuse_verified_cache_after_index_refresh(tmp_path, monkeypatch):
    dates = pd.DatetimeIndex(["2026-07-29", "2026-07-30"])
    frozen = {"run_id": "round", "selection_sha256": "selection"}
    market_sources = {"panel.parquet": "source"}
    monkeypatch.setattr(history, "ARTIFACT_ROOT", tmp_path)
    monkeypatch.setattr(history, "_source_frames", lambda _: ({}, market_sources))
    # The compiled cache keeps the evidence revision even when a new index is active.
    monkeypatch.setattr(history.evidence_store, "status", lambda: {"status": "ready", "revision": "new"})
    identity = {
        "round_id": frozen["run_id"], "selection_sha256": frozen["selection_sha256"],
        "market_sources": market_sources, "dates": dates.strftime("%Y-%m-%d").tolist(),
        "scoring_sha256": history.expert_replay._sha(Path(history.expert_full_rag_evidence.__file__)),
        "index_revision": "frozen",
    }
    folder = tmp_path / history.TASK / stable_hash(identity)
    folder.mkdir(parents=True)
    expected = _scores(dates)
    path = folder / "scores.parquet"
    expected.to_parquet(path, index=False)
    write_json(folder / "manifest.json", {
        "identity": identity, "scores_sha256": history.expert_replay._sha(path),
        "retrieval": {"label_maturity_policy": history.MATURITY, "index_revision": "frozen",
                      "label_verification": history.RECOMPUTED, "index_latest_date": "2026-07-30"},
    })

    scores, proof = history._cached_supplement(frozen, {}, dates)
    assert proof["retrieval"]["index_revision"] == "frozen"
    pd.testing.assert_frame_equal(scores, expected)

    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="缓存"):
        history._cached_supplement(frozen, {}, dates)
