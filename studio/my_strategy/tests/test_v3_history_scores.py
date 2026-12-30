"""Synthetic frozen checkpoints and chronological full-market tapes; no external warehouse or account."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from my_strategy.research_workbench import v3_history_scores as hs

START, END = "2026-05-25", "2026-05-27"


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    calendar = pd.bdate_range(end=END, periods=hs.data.WARM + 2)
    monkeypatch.setattr(hs, "_calendar", lambda digest: calendar)
    monkeypatch.setattr(hs, "WORKERS", 1)
    monkeypatch.setattr(hs, "PART_DAYS", 2)
    rng = np.random.default_rng(123)
    symbols = [f"{i:06d}.SZ" for i in range(30)]
    bars = pd.MultiIndex.from_product([calendar, symbols], names=hs.data.KEYS).to_frame(index=False)
    price = rng.uniform(8.0, 10.0, len(bars))
    bars = bars.assign(
        open=price,
        high=price + 0.5,
        low=price - 0.5,
        close=price,
        trade_close=price,
        amount=rng.uniform(1e5, 1e6, len(bars)),
        feature_volume=rng.uniform(1e4, 1e5, len(bars)),
        industry="A",
        signal_eligible=True,
    )
    bars.loc[bars.stock.eq(symbols[0]), "signal_eligible"] = False
    benchmark = pd.DataFrame(
        {"date": calendar, "open": 100.0, "close": rng.uniform(93.0, 105.0, len(calendar))}
    )
    paths = {key: tmp_path / (key + ".parquet") for key in ("market", "benchmark", *hs.OUTPUTS)}
    for key, table in (("market", bars), ("benchmark", benchmark)):
        table.to_parquet(paths[key], index=False)

    days = pd.bdate_range(end="2026-05-14", periods=123)
    panel = pd.MultiIndex.from_product([days, symbols], names=hs.data.KEYS).to_frame(index=False)
    panel["fold"] = "oos_2"
    for key in hs.fusion.SOURCES:
        panel[key] = rng.random(len(panel))
    for key in hs.experts.CONTEXT:
        panel[key] = np.repeat(rng.random(len(days)), len(symbols))
    labels = panel[[*hs.data.KEYS, "fold"]].assign(
        end5=panel.date + pd.offsets.BDay(6), y5=rng.normal(0.0, 0.04, len(panel))
    )
    memory = pd.DataFrame(
        {
            "date": pd.Timestamp("2025-09-30"),
            "stock": symbols,
            "industry": "A",
            "end5": pd.Timestamp("2025-10-10"),
            "target": rng.random(len(symbols)),
            "y5": rng.normal(0.0, 0.04, len(symbols)),
        }
    )
    for key in set(hs.experts.NEIGHBORS + hs.experts.CASES):
        memory[key] = rng.random(len(memory))
    frozen = {}
    for key, table in (("experts", panel), ("labels", labels), ("oos_2_cases", memory)):
        frozen[key] = tmp_path / (key + ".parquet")
        table.to_parquet(frozen[key], index=False)
    frozen["oos_2"] = tmp_path / "experts.json"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        network = hs.experts.Multimodal()
        gate = torch.nn.Sequential(torch.nn.Linear(7, 12), torch.nn.Tanh(), torch.nn.Linear(12, 3))
    hs.write_json(
        frozen["oos_2"],
        {
            "memory": len(memory),
            "cutoff": hs.data.VALID_START,
            "max_label_end": "2025-10-10",
            "params": {k: v.tolist() for k, v in network.state_dict().items()},
        },
    )
    native = {
        "run_id": "test",
        "training_run": "frozen",
        "policy": "frozen-policy",
        "model_id": "oos",
        "seed": 42,
        "as_of": hs.data.LIVE_START,
        "market": {"files": {"calendar": "test"}},
        "end": hs.data.DEV_END,
        "gate_cutoff": "2025-10-10",
        "coverage": {"prior": 0, "live": 29},
    }
    prior = [1 / 11] * 11
    model = {
        "network": {k: v.tolist() for k, v in gate.state_dict().items()},
        "features": hs.experts.CONTEXT,
        "sources": hs.fusion.SOURCES,
        "date": hs.data.VALID_START,
        "fold": "oos_1",
        "max_label_end": native["gate_cutoff"],
        "pareto": prior,
        "evolution": [{"weights": prior}],
    }
    paths["training"] = tmp_path / "training.json"
    hs.write_json(
        paths["training"],
        {"model_id": "oos", "policy": "frozen-policy", "run_id": "frozen", "fusion": {"models": [model]}},
    )
    monkeypatch.setattr(hs.v3_native, "_identity", lambda name, seed: "frozen-policy")
    monkeypatch.setattr(hs.training, "read", lambda name: ({"model_id": "oos", "seed": 42}, frozen))
    bundle = hs._frozen(native, paths)
    with hs._cpu():
        front = next(hs._days(paths, calendar[: hs.data.WARM], bundle))
    for key, frame in zip(hs.OUTPUTS, front, strict=True):
        frame.to_parquet(paths[key], index=False)
    return SimpleNamespace(
        native=native,
        paths=paths,
        calendar=calendar,
        frozen=frozen,
        dest=tmp_path / "out",
        bars=bars,
        labels=labels,
        front=front,
    )


def test_full_market_frozen_scores_match_standalone_and_do_not_use_future(fixture):
    f = fixture
    result = hs.build(f.native, f.paths, f.dest, START, END)
    assert result["rows"] == 87 and result["sessions"] == 3 and result["warmup"] == 136
    assert result["feedback_through"] == hs.data.DEV_END and result["feedback_days"] == 120
    assert set(result["scored"]) == set(hs.fusion.LABELS) and set(result["scored"].values()) == {87}
    assert result["prior"] == 0 and result["publication_allowed"] is False
    all_scores = pd.read_parquet(f.dest / "scores.parquet")
    assert set(all_scores.fold) == {"live"} and not all_scores.stock.eq("000000.SZ").any()
    pd.testing.assert_frame_equal(all_scores.loc[all_scores.date.eq(START)], f.front[0])
    states = pd.read_parquet(f.dest / "states.parquet")
    assert states.feedback_through.eq(hs.data.DEV_END).all() and states.fit_through.eq("2025-10-10").all()
    # Deliberately change the second day's eligible pool inside the same batch.
    f.bars.loc[f.bars.date.eq("2026-05-26") & f.bars.stock.eq("000001.SZ"), "signal_eligible"] = False
    f.bars.to_parquet(f.paths["market"], index=False)
    after = f.dest.parent / "changed"
    update = hs.build(f.native, f.paths, after, START, END)
    assert update["rows"] == 86
    changed = pd.read_parquet(after / "scores.parquet")
    pd.testing.assert_frame_equal(
        all_scores.loc[all_scores.date.eq(START)], changed.loc[changed.date.eq(START)]
    )


def test_verified_restart_and_corrupt_checkpoint_rejected(fixture, monkeypatch):
    f = fixture
    first = hs.build(f.native, f.paths, f.dest, START, END)
    monkeypatch.setattr(hs.experts, "features", lambda *a, **kw: pytest.fail("should resume verified chunks"))
    assert hs.build(f.native, f.paths, f.dest, START, END) == first
    next((f.dest / "score_parts").glob("*/scores.parquet")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="断点"):
        hs.build(f.native, f.paths, f.dest, START, END)


def test_strict_calendar_no_publication_and_feedback_boundary(fixture):
    f = fixture
    with pytest.raises(ValueError, match="结束后"):
        hs.build(f.native, f.paths, f.dest, "2026-05-22", END)
    with pytest.raises(ValueError, match="首个"):
        hs.build(f.native, f.paths, f.dest, START, "2026-12-28")
    with pytest.raises(ValueError, match="原生信号"):
        hs.build(f.native, f.paths, f.dest.parent, START, END)
    f.bars.loc[f.bars.date.ne(f.calendar[4])].to_parquet(f.paths["market"], index=False)
    with pytest.raises(ValueError, match="跳日"):
        hs.build(f.native, f.paths, f.dest, START, END)
    f.labels.loc[f.labels.end5.eq("2026-05-22"), "end5"] = pd.Timestamp(START)
    f.labels.to_parquet(f.frozen["labels"], index=False)
    with pytest.raises(ValueError, match="越界"):
        hs.build(f.native, f.paths, f.dest, START, END)


def test_parity_checks_all_fourteen_arms_and_refuses_lookahead(fixture, monkeypatch):
    f = fixture
    monkeypatch.setattr(hs.data, "LIVE_START", START)
    original = f.native | {"as_of": START}
    assert hs.compare(original, f.paths)["rank_mismatches"] == 0
    with pytest.raises(ValueError, match="前向反馈"):
        hs.compare(original | {"coverage": {"prior": 1}}, f.paths)
    altered = f.front[0].copy()
    altered.loc[0, "V3-11"] = 0.0
    altered.to_parquet(f.paths["scores"], index=False)
    with pytest.raises(AssertionError):
        hs.compare(original, f.paths)


def test_stock_explanations_use_frozen_development_without_prior(fixture):
    f = fixture
    original = pd.read_parquet(f.frozen["experts"])
    saved, states = f.front
    paths = f.paths | {"labels": f.frozen["labels"], "feedback": f.dest.parent / "empty.parquet"}
    pd.concat([original, saved], ignore_index=True).to_parquet(paths["scores"], index=False)
    saved.iloc[:0].to_parquet(paths["feedback"], index=False)
    state = states.set_index("date")
    model = hs._frozen(f.native, paths)["model"]
    record = saved.iloc[0].to_dict()
    for arm in hs.v3_stock_scores.IC_ARMS:
        by_day = hs.v3_stock_scores._ic_weights(paths, state, arm)
        row = hs.v3_stock_scores._explain(record, state.iloc[0], model, arm, by_day[state.index[0]])
        assert row["verified"] and row["feedback_through"] == hs.data.DEV_END
        assert row["score"] == pytest.approx(sum(x or 0 for x in row["contributions"].values()))
