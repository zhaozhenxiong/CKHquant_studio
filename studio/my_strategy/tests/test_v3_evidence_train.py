"""Timing and input isolation for the F historical training control."""

from pathlib import Path

import pandas as pd
import pytest

from my_strategy.research_workbench import v3_evidence_train as train


def examples():
    dates = pd.bdate_range(train.data.TRAIN_START, train.data.DEV_END)
    panel = pd.DataFrame({"date": dates, "stock": "000001.SZ", "fold": "train"})
    panel.loc[panel.date.ge(train.data.DEV_START), "fold"] = "oos_1"
    panel.loc[panel.date.ge(train.data.VALID_START), "fold"] = "oos_2"
    labels = panel.copy()
    for h in train.data.HORIZONS:
        labels[f"end{h}"] = labels.groupby("fold").date.shift(-1 - h)
        labels[f"y{h}"] = 0.01
        labels.loc[labels[f"end{h}"].isna(), f"y{h}"] = float("nan")
    return panel, labels, dates


@pytest.mark.parametrize(
    "problem", ["duplicate", "cross_fold", "wrong_day", "unmatured", "missing", "swapped"]
)
def test_label_boundaries(problem):
    panel, labels, dates = examples()
    train._validate(panel, labels, dates)
    i = labels.index[labels.fold.eq("oos_1")][-1]
    if problem == "duplicate":
        panel = pd.concat([panel, panel.tail(1)])
        labels = pd.concat([labels, labels.tail(1)])
    elif problem == "cross_fold":
        labels.loc[i, "end5"] = dates[i + 1]
    elif problem == "wrong_day":
        labels.loc[0, "end14"] = dates[14]
    elif problem == "unmatured":
        labels.loc[i, "y5"] = 0.0
    elif problem == "missing":
        labels = labels.iloc[:-1]
        panel = panel.iloc[:-1]
    else:
        panel.loc[i, "fold"] = "train"
        labels.loc[i, "fold"] = "train"
    with pytest.raises(ValueError):
        train._validate(panel, labels, dates)


def test_fold_fit_does_not_receive_current_or_later_panel(tmp_path, monkeypatch):
    panel, labels, dates = examples()
    dates = dates.insert(0, pd.Timestamp(train.data.WARM_START))
    source = {"market": tmp_path / "market.parquet", "benchmark": tmp_path / "benchmark.parquet"}
    frame = pd.DataFrame({"date": dates, "stock": "000001.SZ"})
    for k in [*train.fixed.COLUMNS, "has_trade_price", "adjusted_verified", "volume"]:
        if k not in frame:
            frame[k] = 1
    frame.to_parquet(source["market"], index=False)
    frame[["date"]].to_parquet(source["benchmark"], index=False)
    monkeypatch.setattr(train.experts, "features", lambda *_: (panel, None))
    monkeypatch.setattr(train.experts, "labels", lambda *_: labels)
    seen = []

    def fit(p, t, name, folder, seed):
        assert folder == tmp_path / "models" and seed == 42
        assert p.date.max() < pd.Timestamp(train.experts.CUTOFF[name])
        assert not t.fold.eq(name).any()
        seen.append((name, set(p.fold)))
        return {"max_label_end": str(t.end5.max().date())}

    monkeypatch.setattr(train.experts, "fit", fit)

    def fake(query, dest, name):
        assert query.fold.eq(name).all()
        return query.assign(train_end=pd.Timestamp("2024-10-08"))

    monkeypatch.setattr(train.training, "score", fake)
    dest = {k: tmp_path / v for k, v in train.OUTPUT.items()}
    for path in dest.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    train._fit(source, dest, lambda _: None)
    assert seen == [("oos_1", {"train"}), ("oos_2", {"train", "oos_1"})]
    assert set(pd.read_parquet(dest["labels"]).fold) == {"oos_1", "oos_2"}


def test_separate_package_and_execution_flags():
    assert train.TASK != train.training.TASK and train.REPLAY != train.replay_engine.TASK
    assert train.FLAGS["research_only"]
    for key in ("promotion_allowed", "point_in_time", "execution_allowed", "publication_allowed", "forward"):
        assert not train.FLAGS[key]
    outputs = [Path(name) for name in train.OUTPUT.values()]
    assert all(not p.is_absolute() and ".." not in p.parts for p in outputs)
    assert len(outputs) == len(set(outputs))


def test_mixed_source_stopped_before_context_creation(tmp_path, monkeypatch):
    panel = tmp_path / "reports"
    panel.mkdir()
    (panel / "history.json").write_text("{}")
    monkeypatch.setattr(train.history, "_folder", lambda _: tmp_path)
    expected = {"run_id": "example", "native_run": "native"}
    files = {"market": tmp_path / "market"}
    monkeypatch.setattr(train.history, "load", lambda _: (expected, files.copy()))
    monkeypatch.setattr(train.native, "_verify", lambda _: ({}, {"roster": tmp_path / "roster"}))
    monkeypatch.setattr(train, "create_run_context", lambda **kwargs: pytest.fail("unexpected training"))
    with pytest.raises(ValueError, match="不一致"):
        train.train(expected, {"market": tmp_path / "other"})
