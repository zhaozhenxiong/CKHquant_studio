"""TCN checks use only the generated two-fold ranking fixture."""
import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import ml_rank, ml_tcn as tcn
from my_strategy.tests.test_ml_rank import _worker


def test_no_gap_compression_no_fold_spill_or_cross_stock():
    days = pd.bdate_range("2024-01-02", periods=48)
    frame = pd.MultiIndex.from_product([days, ["A", "B"]], names=ml_rank.KEYS).to_frame(index=False)
    frame["fold"] = np.where(frame.date < days[24], tcn.TRAIN, tcn.VALID)
    frame = frame.loc[~(frame.date.eq(days[10]) & frame.stock.eq("B"))].reset_index(drop=True)
    windows = tcn._windows(frame)
    covered = frame.loc[windows[:, 0] >= 0]
    assert set(covered.date[covered.stock.eq("B")]) == {days[9], *days[20:24], *days[33:]}
    assert set(covered.date[covered.stock.eq("A")]) == {*days[9:24], *days[33:]}
    for index in covered.index:
        rows = frame.iloc[windows[index]]
        assert len(rows) == 10 and rows.stock.nunique() == rows.fold.nunique() == 1
        assert rows.index[-1] == index and rows.date.is_monotonic_increasing


def test_frozen_cpu_weights_no_lookahead_and_model_files(tmp_path):
    torch = pytest.importorskip("torch")
    worker = _worker(tmp_path)
    frame = ml_rank.panel(worker)
    rng, threads = torch.get_rng_state(), torch.get_num_threads()
    report, signals = tcn.run(frame, worker)
    assert torch.equal(rng, torch.get_rng_state()) and torch.get_num_threads() == threads
    assert report["status"] == "ready" and report["train_days"] == 31
    assert report["coverage"] == pytest.approx(28 / 37)
    assert report["last_label"] < report["start"] and report["id"] == "tcn14"
    json.dumps(report, allow_nan=False)
    for fold, (tape, base, _) in worker[1].items():
        assert signals[fold].isna().equals(base.isna())
        assert signals[fold].dropna().between(0, 1).all()
        idx = tape.frame.date.isin(tape.sessions[:9]) if fold == tcn.VALID else base.notna()
        np.testing.assert_allclose(signals[fold][idx], base[idx])
    model = tmp_path / "models/ml_tcn/weights.json"
    manifest = tmp_path / "models/ml_tcn/manifest.json"
    assert tcn.expert_replay._sha(model) == report["weights_sha256"]
    assert tcn.expert_replay._sha(manifest) == report["manifest_sha256"]
    assert json.loads(model.read_text())["weights"]
    assert tcn.expert_replay._sha(tmp_path / "signals/ml_tcn.parquet") == report["score_sha256"]
    frame.loc[frame.fold.eq(tcn.VALID), "y14"] *= -1.
    frame.loc[frame.date.eq(frame.date.max()), "knn"] *= .2
    repeated, second = tcn.run(frame, worker)
    assert repeated["weights_sha256"] == report["weights_sha256"]
    mask = worker[1][tcn.VALID][0].frame.date.ne(frame.date.max())
    pd.testing.assert_series_equal(signals[tcn.VALID][mask], second[tcn.VALID][mask])


@pytest.mark.parametrize("reason", ["unavailable", "insufficient"])
def test_missing_optional_dependency_or_training_labels_keep_incumbent(tmp_path, monkeypatch, reason):
    worker = _worker(tmp_path)
    frame = ml_rank.panel(worker)
    if reason == "unavailable":
        monkeypatch.setattr(tcn, "_torch", lambda: None)
    else:
        pytest.importorskip("torch")
        frame.loc[frame.fold.eq(tcn.TRAIN), "y14"] = np.nan
    report, signals = tcn.run(frame, worker)
    assert report["status"] == reason and report["coverage"] == 0.
    for fold, (_, base, _) in worker[1].items():
        np.testing.assert_allclose(signals[fold], base)


def test_invalid_date_maturity_or_expert_rejected(tmp_path):
    worker = _worker(tmp_path)
    frame = ml_rank.panel(worker)
    frame.at[0, "end14"] = frame.date.max()
    with pytest.raises(ValueError, match="标签"):
        tcn.run(frame, worker)
    frame.at[0, "rag"] = np.inf
    with pytest.raises(ValueError, match="分位"):
        tcn._matrix(frame)
    truncated = frame[frame.date.ne(frame.date.min())].reset_index(drop=True)
    with pytest.raises(ValueError, match="日历"):
        tcn.run(truncated, worker)
    worker[1]["oos_3"] = None
    with pytest.raises(ValueError, match="开发折"):
        tcn.run(frame, worker)
