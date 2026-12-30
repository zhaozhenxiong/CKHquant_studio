"""Independent V3 temporal isolation, evidence and training tests using generated quotes only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from my_strategy.research_workbench import v3_native as native
from my_strategy.research_workbench import v3_native_data as data
from my_strategy.research_workbench import v3_native_experts as experts
from my_strategy.research_workbench import v3_native_fusion as fusion
from my_strategy.research_workbench import v3_native_training as training


@pytest.fixture
def inputs():
    days = pd.bdate_range("2025-01-02", periods=100)
    n = 32
    rng = np.random.default_rng(87)
    frame = pd.MultiIndex.from_product([days, range(n)], names=data.KEYS).to_frame(index=False)
    frame["stock"] = frame.stock.map(lambda x: f"{600000 + x:06}.SH")
    frame["industry"] = "banks"
    frame["close"] = 9 + rng.random(len(frame))
    frame["open"] = frame.close + 0.02
    frame["low"] = frame.close - 0.5
    frame["high"] = frame.close + 0.5
    frame["amount"] = 1e7 + rng.random(len(frame)) * 1e6
    frame["feature_volume"] = frame["volume"] = 1e6
    frame["trade_close"] = frame.close
    for field in ("has_trade_price", "adjusted_verified", "signal_eligible"):
        frame[field] = True
    bench = pd.DataFrame(
        {"date": days, "open": 100 + rng.random(len(days)), "close": 100 + rng.random(len(days))}
    )
    return frame, bench


def test_price_evidence_fails_closed():
    raw = pd.DataFrame(
        {
            "stock": ["600001.SH"],
            "date": [pd.Timestamp("2025-01-06")],
            "feature_volume": [10],
            "reference_verified": [True],
            "has_trade_price": [True],
        }
    )
    adjusted = raw[data.KEYS].assign(hfq_factor=2.0, factor_effective_date="2025-01-02")
    for field in data.PRICES:
        raw["trade_" + field] = 10.0
        adjusted[field] = 20.0
    assert data._adjust(raw, adjusted).adjusted_verified.all()
    assert data._adjust(raw, adjusted.assign(open=25.0)).close.isna().all()
    with pytest.raises(ValueError, match="未来"):
        data._adjust(raw, adjusted.assign(factor_effective_date="2025-03-01"))


def test_time_aligned_labels_exclude_nontrading_and_cross_fold_entries(inputs):
    frame, bench = inputs
    panel = frame[data.KEYS].assign(fold=np.where(frame.date < bench.date.iloc[60], "train", "oos_1"))
    frame.loc[(frame.date == bench.date.iloc[6]) & frame.stock.eq("600001.SH"), "has_trade_price"] = False
    out = experts.labels(panel, frame, bench)
    assert np.isnan(out.y5.iloc[1])
    assert out.end5.iloc[0] == bench.date.iloc[6]
    assert out.loc[out.date.eq(bench.date.iloc[55]), "y5"].isna().all()
    assert out.loc[out.date.eq(bench.date.iloc[-1]), "y14"].isna().all()
    with pytest.raises(ValueError, match="封存"):
        experts.labels(panel.assign(fold="live"), frame, bench)


def test_feature_window_excludes_future_and_unknown(inputs, monkeypatch):
    frame, bench = inputs
    monkeypatch.setattr(data, "TRAIN_START", str(bench.date.iloc[60].date()))
    first, _ = experts.features(frame, bench)
    frame.loc[frame.date == bench.date.iloc[-1], "amount"] *= 1.5
    frame.loc[frame.index[-1], "signal_eligible"] = False
    after, _ = experts.features(frame, bench)
    pd.testing.assert_frame_equal(first.iloc[:-32], after.loc[after.date < bench.date.iloc[-1]])
    current, _ = experts.features(frame, bench, live=True)
    assert len(current) == 31 and current.date.nunique() == 1


def test_native_expert_fit_reproducible_and_retrieval_maturity(inputs, tmp_path, monkeypatch):
    frame, bench = inputs
    monkeypatch.setattr(data, "TRAIN_START", str(bench.date.iloc[45].date()))
    panel, _ = experts.features(frame, bench)
    cutoff = bench.date.iloc[82]
    monkeypatch.setitem(experts.CUTOFF, "oos_1", str(cutoff.date()))
    panel["fold"] = np.where(panel.date < cutoff, "train", "oos_1")
    labels = experts.labels(panel, frame, bench)
    query = panel.loc[panel.fold.eq("oos_1")].reset_index(drop=True)
    query.loc[0, "industry"] = "unknown"
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        model = experts.fit(panel, labels, "oos_1", tmp_path, 42)
        assert model["max_label_end"] < str(cutoff.date())
        memory = pd.read_parquet(tmp_path / "oos_1_cases.parquet")
        network = training._read(tmp_path / "oos_1_network.json")
        scores = experts.infer(query, memory, network)
        assert pd.isna(scores.rag.iloc[0]) and scores.rag_neighbors.iloc[0] == 0
        assert (scores.rag_latest_label_end.iloc[1:] < scores.date.iloc[1:]).all()
        assert scores.knn.nunique() > 20
        altered = labels.copy()
        altered.loc[altered.fold == "oos_1", "y5"] = 1000
        experts.fit(panel, altered, "oos_1", tmp_path, 42)
        assert training._read(tmp_path / "oos_1_network.json") == network
        with pytest.raises(ValueError, match="时点"):
            experts.infer(query, memory.assign(end5=cutoff), network)


def test_gate_search_only_fit_first_fold_and_later_labels_cannot_change_earlier_scores(inputs):
    bars, bench = inputs
    panel = bars[data.KEYS].copy()
    panel["fold"] = np.where(panel.date < bench.date.iloc[60], "oos_1", "oos_2")
    labels = experts.labels(panel, bars, bench)
    last = panel.date.eq(bench.date.iloc[-1])
    labels.loc[last, "fold"] = panel.loc[last, "fold"] = "live"
    rng = np.random.default_rng(7)
    panel["train_end"] = panel["rag_latest_label_end"] = pd.Timestamp("2024-12-01")
    panel[experts.CONTEXT] = 1 / 6
    panel[fusion.SOURCES + fusion.CONFIDENCE] = rng.random(
        (len(panel), len(fusion.SOURCES + fusion.CONFIDENCE))
    )
    with torch.random.fork_rng(devices=[]):
        scores, trace, model = fusion.fuse(panel, labels, seed=42)
        late = labels.copy()
        late.loc[late.fold == "oos_2", "y5"] *= -1
        rerun, _, model2 = fusion.fuse(panel, late, seed=42)
    assert model == model2 and model["models"][-1]["max_label_end"] < str(bench.date.iloc[60].date())
    early = panel.date <= bench.date.iloc[66]
    pd.testing.assert_frame_equal(scores.loc[early], rerun.loc[early])
    assert (
        trace.loc[trace.feedback_through.notna(), "feedback_through"]
        .lt(trace.date)
        .loc[trace.feedback_through.notna()]
        .all()
    )
    np.testing.assert_allclose(scores[fusion.WEIGHTS].sum(axis=1), 1)
    np.testing.assert_allclose(
        (scores[fusion.SOURCES].to_numpy() * scores[fusion.WEIGHTS].to_numpy()).sum(axis=1), scores["V3-10"]
    )
    assert scores.loc[last, list(fusion.LABELS)].notna().all(axis=None)
    assert scores.loc[last, "V3-10"].equals(scores.loc[last, "V3-11"])
    assert not scores.loc[last, "V3-13"].equals(scores.loc[last, "V3-14"])
    with pytest.raises(ValueError, match="时点"):
        fusion.fuse(panel.assign(rag_latest_label_end=panel.date), labels, seed=42)


def test_observation_stamp_and_invalid_run_id(monkeypatch):
    calendar = pd.bdate_range("2026-12-28", periods=3)
    monkeypatch.setattr(data.data_update, "trading_sessions", lambda: calendar)

    def valid(stamp):
        return native._available("2026-12-28", pd.Timestamp(stamp, tz="Asia/Shanghai"))

    assert not valid("2026-12-28 14:59")
    assert valid("2026-12-28 15:00") and valid("2026-12-29 09:29")
    assert not valid("2026-12-29 09:30")
    with pytest.raises(ValueError):
        native.load("../outside")
