from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import ml_rank as rank


def _worker(tmp_path):
    rng = np.random.default_rng(103)
    dates = pd.bdate_range("2024-02-01", periods=92)
    symbols = [f"{i:06}.SZ" for i in range(52)]
    market = pd.MultiIndex.from_product([dates, symbols], names=rank.KEYS).to_frame(index=False)
    market["volume"], market["trade_open"], market["has_trade_price"] = 10., 1., True
    market["open"] = 1 + .02 * rng.normal(size=len(market))
    market["close"] = market.open + .1
    for col in (*rank.LOCAL, "breadth"):
        market[col] = rng.random(len(market))
    market.loc[market.stock.eq(symbols[0]) & market.date.eq(dates[3]), "volume"] = 0.
    path = tmp_path / "prices.parquet"
    market.to_parquet(path, index=False)
    benchmark = pd.DataFrame({"open": 100 + np.arange(len(dates))}, index=dates)
    parts = {}
    for fold, sessions in zip(rank.DEVELOPMENT, (dates[:55], dates[55:])):
        frame = market.loc[market.date.isin(sessions)].sample(frac=1, random_state=20).reset_index(drop=True)
        scores = frame[rank.KEYS].assign(knn_rank=rng.random(len(frame)), multimodal_rank=rng.random(len(frame)))
        rag = frame[rank.KEYS].assign(rag_q50=rng.random(len(frame)))
        rag.loc[rag.stock.eq(symbols[1]), "rag_q50"] = np.nan
        tape = SimpleNamespace(frame=frame, sessions=sessions, rag=rag, scores=scores)
        parts[fold] = tape, scores.knn_rank.where(frame.stock.ne(symbols[-1])), {}
    replay = SimpleNamespace(files={"panel.parquet": path}, run_id="test", benchmark=benchmark)
    return replay, parts, {}, tmp_path


def test_rank_maturity_missing_price_and_no_label_spill(tmp_path):
    worker = _worker(tmp_path)
    frame = rank.panel(worker)
    tape = worker[1]["oos_1"][0]
    s = frame.loc[frame.stock.eq("000000.SZ")].reset_index(drop=True)
    assert pd.isna(s.at[1, "y1"])  # A missing third open cannot shift the observation to the fourth.
    assert pd.isna(s.at[2, "y5"])
    prices = tape.frame.loc[tape.frame.stock.eq("000000.SZ")].set_index("date").sort_index().open
    assert s.at[0, "y5"] == pytest.approx(prices.iloc[6] / prices.iloc[1] - 106 / 101)
    assert pd.isna(s.at[49, "end5"])
    assert pd.isna(s.at[49, "y5"])
    assert s.at[48, "end5"] == tape.sessions[-1]
    assert frame.loc[frame.stock.eq("000001.SZ"), "rag"].isna().all()
    frame.loc[0, "end5"] = frame.at[0, "date"]
    with pytest.raises(ValueError, match="标签"):
        rank._target(frame, 5)
    worker[1]["oos_3"] = None
    with pytest.raises(ValueError, match="两个开发折"):
        rank.panel(worker)


def test_rank_held_fixed_second_fold_features_and_replay(tmp_path):
    worker = _worker(tmp_path)
    frame = rank.panel(worker)
    summary, signals = rank.run(worker, frame=frame)
    json.dumps(summary, allow_nan=False)
    assert len(summary["stocks"]) == 51
    assert set(summary["stocks"]["000001.SZ"]["scores"]) == {str(h) for h in rank.HORIZONS}
    assert summary["training_blocks"] == 2 and summary["warmup_days"] == 45
    assert len(signals) == 6
    for folds in signals.values():
        for name, (tape, base, _) in worker[1].items():
            rows = folds[name]
            assert rows.index.equals(tape.frame.index)
            assert rows.isna().equals(base.isna())
            assert rows.dropna().between(0, 1).all()
            if name == "oos_1":
                warm = tape.frame.date.isin(tape.sessions[:45])
                np.testing.assert_allclose(rows[warm], base[warm])
    manifest = json.loads((tmp_path / "models/ml_rank/manifest.json").read_text())
    for model in manifest["models"]:
        assert model["train_end"] < model["last_label"] < model["start"]
        assert model["last_label"] < str(worker[1]["oos_2"][0].sessions[0].date())
        assert rank.expert_replay._sha(tmp_path / model["path"]) == model["sha256"]
    # No change to held-out outcomes or the incumbent blend may affect independently learned ranks.
    changed = frame.copy()
    changed["base"] = .5
    for h in rank.HORIZONS:
        changed.loc[changed.fold.eq("oos_2"), f"y{h}"] *= -1.
    scores, _ = rank._predict(changed, tmp_path / "repeat", 42)
    saved = pd.read_parquet(tmp_path / "signals/ml_rank.parquet")
    pd.testing.assert_frame_equal(saved[scores.columns], scores)


def test_rank_metrics_keep_top20_before_missing_returns():
    dates = pd.Series(pd.date_range("2025-01-01", periods=2).repeat(40))
    score = pd.Series(np.tile(np.arange(40, dtype=float), 2))
    outcome = score.copy()
    outcome.iloc[39] = np.nan
    metrics = rank._quality(dates, outcome, score)
    assert metrics["ic"] == pytest.approx(1.)
    assert metrics["ndcg"] == pytest.approx(1.)
    assert metrics["ndcg_days"] == 1
    assert metrics["top_missing"] == 1 and metrics["top_count"] == 39
    assert metrics["top_excess"] == pytest.approx((29. + 29.5) / 2)
    tied = rank._quality(dates, outcome, score * 0)
    assert tied["ic"] is None
    assert tied["unique_fraction"] == .025


def test_rank_audit_bad_features_and_duplicate_rows(tmp_path, monkeypatch):
    worker = _worker(tmp_path)
    frame = rank.panel(worker)
    frame.at[0, "close"] = np.nan
    with pytest.raises(ValueError, match="特征"):
        rank._features(frame)
    monkeypatch.setattr(rank, "FEATURES", (*rank.FEATURES, "y5"))
    with pytest.raises(ValueError, match="未来"):
        rank._features(frame)
    frame.loc[1, "stock"] = frame.at[0, "stock"]
    with pytest.raises(ValueError, match="股票键"):
        list(rank._blocks(frame))
