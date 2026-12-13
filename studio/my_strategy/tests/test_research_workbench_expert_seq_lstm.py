"""Integration checks for the native SeqLSTM research adapter."""

import json

import numpy as np
import pandas as pd

from my_strategy.research_workbench import expert_seq_lstm as adapter


def _rows(periods=70):
    dates = pd.bdate_range("2024-01-02", periods=periods)
    count = len(dates)
    frame = pd.DataFrame({
        "date": dates.repeat(2), "stock": ["600001.SH", "600002.SH"] * count,
        "x": np.tile(np.linspace(-1, 1, count), 2),
        "target": np.resize(np.sin(np.arange(count * 2)) * 0.02, count * 2),
        "label_end": np.repeat(pd.Series(dates).shift(-6).to_numpy(), 2),
        "board": "sh_main", "industry": "unknown", "signal_eligible": True,
    })
    return frame


def test_seq_tuning_ignores_evaluation_labels_and_exactly_replays_native_bundle(tmp_path, monkeypatch):
    frame = _rows()
    train = frame.loc[frame["date"].lt(frame["date"].unique()[29])].copy()
    valid = frame.loc[frame["date"].between(frame["date"].unique()[35], frame["date"].unique()[44])].copy()
    predict = frame.loc[frame["date"].gt(frame["date"].unique()[44])].copy()
    monkeypatch.setattr(adapter, "SEQ_GRID", ({
        "lookback": 5, "hidden_size": 4, "num_layers": 1, "dropout": 0.0,
        "learning_rate": 0.001, "weight_decay": 0.0001,
        "epochs": 1, "patience": 1, "batch_size": 32, "max_train_samples": 100,
    },))

    fitted, evidence, first = adapter.tune_seq(train, valid, predict, ("x",), 42, {}, tmp_path / "bundle")
    assert evidence["candidate_budget"] == 1
    assert evidence["winner"]["train_label_end"] < evidence["winner"]["validation_start"]
    assert (tmp_path / "bundle/model.pt").is_file()
    metadata = json.loads((tmp_path / "bundle/metadata.json").read_text(encoding="utf-8"))
    assert metadata["format_version"] == 2 and metadata["target_kind"] == adapter.TARGET_KIND

    changed = predict.copy()
    changed["target"] = 1e9
    _, _, second = adapter.tune_seq(train, valid, changed, ("x",), 42, {}, tmp_path / "other")
    np.testing.assert_array_equal(first, second)
    history = pd.concat([train, valid, predict]).sort_index()
    np.testing.assert_array_equal(adapter.predict_seq(fitted, history, predict, {}), first)


def test_seq_tuning_uses_causal_warmup_without_exposing_its_labels(tmp_path, monkeypatch):
    frame = _rows(periods=45)
    dates = frame["date"].unique()
    first = frame["stock"].eq("600001.SH")
    train = frame.loc[(first & frame["label_end"].lt(dates[20])) | (~first & frame["date"].lt(dates[4]))].copy()
    valid = frame.loc[frame["date"].between(dates[20], dates[23])].copy()
    predict = frame.loc[frame["date"].ge(dates[30])].copy()
    monkeypatch.setattr(adapter, "SEQ_GRID", ({
        "lookback": 10, "hidden_size": 4, "num_layers": 1, "dropout": 0.0,
        "learning_rate": 0.001, "weight_decay": 0.0001,
        "epochs": 1, "patience": 1, "batch_size": 32, "max_train_samples": 100,
    },))

    fitted, evidence, first_prediction = adapter.tune_seq(
        train, valid, predict, ("x",), 42, {}, tmp_path / "bundle", warmup=frame,
    )
    assert evidence["history"]["warmup_only_rows"] > 0
    assert evidence["history"]["through"] == predict["date"].max().isoformat()
    changed = frame.copy()
    reserved = train.index.union(valid.index).union(predict.index)
    changed.loc[changed.index.difference(reserved), "target"] = 1e9
    _, _, second_prediction = adapter.tune_seq(
        train, valid, predict, ("x",), 42, {}, tmp_path / "other", warmup=changed,
    )
    np.testing.assert_array_equal(first_prediction, second_prediction)
    np.testing.assert_array_equal(adapter.predict_seq(fitted, frame, predict, {}), first_prediction)


def test_seq_replay_refuses_evaluation_only_history(tmp_path, monkeypatch):
    frame = _rows()
    train = frame.loc[frame["date"].lt(frame["date"].unique()[29])].copy()
    valid = frame.loc[frame["date"].between(frame["date"].unique()[35], frame["date"].unique()[44])].copy()
    predict = frame.loc[frame["date"].gt(frame["date"].unique()[44])].copy()
    monkeypatch.setattr(adapter, "SEQ_GRID", ({
        "lookback": 5, "hidden_size": 4, "num_layers": 1, "dropout": 0.0,
        "learning_rate": 0.001, "weight_decay": 0.0001,
        "epochs": 1, "patience": 1, "batch_size": 32, "max_train_samples": 100,
    },))
    fitted, _, _ = adapter.tune_seq(train, valid, predict, ("x",), 42, {}, tmp_path / "bundle")
    try:
        adapter.predict_seq(fitted, predict.iloc[:2], predict.iloc[:2], {})
    except ValueError as error:
        assert "lookback" in str(error)
    else:
        raise AssertionError("evaluation-only history must not be accepted")


def test_absolute_seq_target_has_independent_native_bundle_and_calibration(tmp_path, monkeypatch):
    frame = _rows()
    frame["close"] = 10 + np.arange(len(frame)) * 0.01
    frame["absolute_base_price"] = frame["close"]
    frame["absolute_label_end"] = frame["label_end"]
    frame["absolute_target"] = frame.groupby("stock", sort=False)["close"].shift(-6) / frame["close"] - 1
    dates = frame["date"].unique()
    train = frame.loc[frame["date"].lt(dates[29])].copy()
    valid = frame.loc[frame["date"].between(dates[35], dates[44])].copy()
    predict = frame.loc[frame["date"].gt(dates[44])].copy()
    monkeypatch.setattr(adapter, "SEQ_GRID", ({
        "lookback": 5, "hidden_size": 4, "num_layers": 1, "dropout": 0.0,
        "learning_rate": 0.001, "weight_decay": 0.0001,
        "epochs": 1, "patience": 1, "batch_size": 32, "max_train_samples": 100,
    },))
    _, evidence, first = adapter.tune_seq(
        train, valid, predict, ("x",), 42, {}, tmp_path / "price", target_column="absolute_target",
        target_kind=adapter.ABSOLUTE_TARGET_KIND, base_price_column="absolute_base_price",
    )
    assert evidence["target_kind"] == adapter.ABSOLUTE_TARGET_KIND
    metadata = json.loads((tmp_path / "price/metadata.json").read_text(encoding="utf-8"))
    assert metadata["target_column"] == "absolute_target" and metadata["base_price_column"] == "absolute_base_price"
    changed = predict.copy()
    changed["absolute_target"] = 1e9
    _, _, second = adapter.tune_seq(
        train, valid, changed, ("x",), 42, {}, tmp_path / "price-other", target_column="absolute_target",
        target_kind=adapter.ABSOLUTE_TARGET_KIND, base_price_column="absolute_base_price",
    )
    np.testing.assert_array_equal(first, second)
    calibration = predict.loc[predict["date"].le(dates[54])]
    evaluation = predict.loc[predict["date"].gt(dates[54])]
    table, price_evidence = adapter.calibrate_absolute_prices(first, calibration, evaluation)
    assert len(table) == len(evaluation) and price_evidence["execution_input"] is False
    assert table["price_q50"].gt(0).all() and "score" not in table
