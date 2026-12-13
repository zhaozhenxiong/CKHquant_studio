import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench.models import (
    fit_predict,
    fit_predict_quantiles,
    load_predict,
    load_predict_quantiles,
    quantile_metrics,
    sample_training_rows,
    sequence_ready,
)


def _panel() -> tuple[pd.DataFrame, dict]:
    dates = pd.bdate_range("2024-01-02", periods=32)
    generator = np.random.default_rng(42)
    rows = []
    for stock in range(4):
        for step, date in enumerate(dates):
            momentum = generator.normal()
            rows.append({
                "stock": str(stock), "date": date,
                "target": momentum / 100 if step < 30 else np.nan,
                "label_end": dates[step + 2] if step < 30 else pd.NaT,
                "board": "main" if stock < 2 else "growth",
                "industry": "hardware" if step < 12 else "new-sector",
                "concepts": ("exports",) if step < 12 else ("unseen-concept",),
                "momentum": momentum, "volatility": generator.uniform(0.1, 1.0),
            })
    frame = pd.DataFrame(rows).sample(frac=1, random_state=13)
    masks = {
        "train_mask": frame["date"].le(dates[11]),
        "valid_mask": frame["date"].between(dates[14], dates[20]),
        "predict_mask": frame["date"].ge(dates[24]),
    }
    return frame, masks


def test_lightgbm_candidate_uses_train_vocabulary_and_round_trips(tmp_path):
    pytest.importorskip("lightgbm")
    frame, masks = _panel()
    result = fit_predict(
        frame, **masks, feature_columns=["momentum", "volatility"], model="lightgbm",
        static_columns=["board", "industry", "concepts"],
        params={"n_estimators": 8, "min_child_samples": 2, "n_jobs": 1, "task": "classification"},
        bundle_path=tmp_path / "tree",
    )
    assert result.metadata["status"] == "candidate"
    assert result.metadata["prediction_kind"] == "probability_positive"
    assert result.metadata["vocabularies"] == {"board": ["growth", "main"], "industry": ["hardware"], "concepts": ["exports"]}
    assert result.predictions.index.equals(frame.index[masks["predict_mask"]])
    assert result.predictions.between(0.0, 1.0).all()
    assert result.predictions.loc[frame["target"].isna()].notna().all()
    replay = load_predict(frame, bundle_path=tmp_path / "tree", predict_mask=masks["predict_mask"])
    pd.testing.assert_series_equal(result.predictions, replay.predictions)


def test_lstm_unseen_categories_and_future_rows_do_not_change_earlier_predictions(tmp_path):
    torch = pytest.importorskip("torch")
    frame, masks = _panel()
    prior_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        result = fit_predict(
            frame, **masks, feature_columns=["momentum", "volatility"], model="lstm", device="cpu",
            static_columns=["board", "industry", "concepts"], bundle_path=tmp_path / "lstm",
            params={"lookback": 4, "hidden_size": 6, "epochs": 2, "batch_size": 16},
        )
        future = frame.copy()
        final_day = future["date"].eq(future["date"].max())
        future.loc[final_day, "momentum"] += 99.0
        future.loc[masks["predict_mask"], "industry"] = "another-unseen"
        future.loc[masks["predict_mask"], "concepts"] = pd.Series(
            [("another-unseen-concept",)] * int(masks["predict_mask"].sum()), index=frame.index[masks["predict_mask"]],
        )
        replay = load_predict(future, bundle_path=tmp_path / "lstm", predict_mask=masks["predict_mask"])
        early = ~final_day.reindex(result.predictions.index)
        pd.testing.assert_series_equal(result.predictions[early], replay.predictions[early])
        assert result.predictions.notna().all()
        assert not np.allclose(result.predictions[~early], replay.predictions[~early])
        expected_center = frame.loc[masks["train_mask"], ["momentum", "volatility"]].median().to_numpy()
        np.testing.assert_allclose(result.metadata["feature_center"], expected_center)
    finally:
        torch.set_num_threads(prior_threads)


def test_model_rejects_label_lookahead_before_training():
    frame, masks = _panel()
    frame.loc[masks["train_mask"], "label_end"] = frame.loc[masks["valid_mask"], "date"].min()
    with pytest.raises(ValueError, match="training labels must end"):
        fit_predict(frame, **masks, feature_columns=["momentum"], model="lightgbm")


def test_sequence_sampling_balances_stocks_and_ignores_input_row_order():
    frame, masks = _panel()
    ready = sequence_ready(frame, 4)
    for _, group in frame.assign(ready=ready).groupby("stock"):
        assert group.sort_values("date")["ready"].tolist() == [False] * 3 + [True] * 29
    rows = np.flatnonzero(ready & masks["train_mask"])
    sampled = sample_training_rows(frame, rows, 15, seed=42)
    assert len(sampled) == 15
    assert sorted(frame.iloc[sampled]["stock"].value_counts()) == [3, 4, 4, 4]
    changed = frame.iloc[::-1]
    reversed_candidates = (ready & masks["train_mask"]).reindex(changed.index)
    reordered = sample_training_rows(changed, np.flatnonzero(reversed_candidates), 15, seed=42)
    assert set(frame.index[sampled]) == set(changed.index[reordered])


def test_seqlstm_bundle_caps_training_and_reuses_batch_preprocessing(tmp_path):
    torch = pytest.importorskip("torch")
    frame, masks = _panel()
    budget = 13
    prior_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = fit_predict(
            frame, **masks, feature_columns=["momentum", "volatility"], model="seqlstm", device="cpu",
            static_columns=["board", "industry"], bundle_path=tmp_path / "seqlstm",
            params={"lookback": 4, "hidden_size": 6, "epochs": 1, "max_train_samples": budget},
        )
        assert model.metadata["model"] == "seqlstm"
        assert model.metadata["format_version"] == 1
        assert model.metadata["train_sequences"] == budget
        assert model.metadata["vocabularies"]["industry"] == ["hardware"]
        restored = load_predict(frame, bundle_path=tmp_path / "seqlstm", predict_mask=masks["predict_mask"])
        pd.testing.assert_series_equal(model.predictions, restored.predictions)
        with pytest.raises(ValueError, match="quantile"):
            load_predict_quantiles(frame, bundle_path=tmp_path / "seqlstm", predict_mask=masks["predict_mask"])
    finally:
        torch.set_num_threads(prior_threads)


def test_quantile_metrics_compute_pinball_and_coverage_and_reject_invalid_values():
    metrics = quantile_metrics(np.array([2.0]), np.array([[1.0, 1.0, 1.0]]))
    assert metrics["rows"] == 1
    assert metrics["pinball"] == pytest.approx(0.5)
    assert metrics["pinball_by_quantile"] == {"q10": pytest.approx(0.1), "q50": pytest.approx(0.5), "q90": pytest.approx(0.9)}
    assert metrics["coverage_80"] == 0.0
    assert metrics["width_80"] == 0.0
    with pytest.raises(ValueError, match="ordered"):
        quantile_metrics(np.array([0.0]), np.array([[0.2, 0.1, 0.3]]))
    with pytest.raises(ValueError, match="finite"):
        quantile_metrics(np.array([0.0]), np.array([[np.nan, 0.1, 0.3]]))


def test_seqlstm_quantiles_are_deterministic_ordered_and_replay_native_bundle(tmp_path):
    torch = pytest.importorskip("torch")
    frame, masks = _panel()
    prior_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    params = {"lookback": 4, "hidden_size": 6, "epochs": 2, "batch_size": 16, "max_train_samples": 13}
    try:
        first = fit_predict_quantiles(
            frame, **masks, feature_columns=["momentum", "volatility"], static_columns=["board", "industry", "concepts"],
            params=params, seed=7, device="cpu", bundle_path=tmp_path / "quantiles",
        )
        second = fit_predict_quantiles(
            frame, **masks, feature_columns=["momentum", "volatility"], static_columns=["board", "industry", "concepts"],
            params=params, seed=7, device="cpu", bundle_path=tmp_path / "quantiles-second",
        )
        pd.testing.assert_frame_equal(first.predictions, second.predictions)
        assert list(first.predictions.columns) == ["q10", "q50", "q90"]
        assert np.isfinite(first.predictions.to_numpy()).all()
        assert first.predictions.q10.le(first.predictions.q50).all()
        assert first.predictions.q50.le(first.predictions.q90).all()
        assert first.metadata["format_version"] == 2
        assert first.metadata["model"] == "seqlstm"
        assert first.metadata["prediction_kind"] == "return_quantiles"
        assert first.metadata["target_kind"] == "excess_return_5d_vs_csi300"
        assert first.metadata["target_column"] == "target"
        assert first.metadata["label_end_column"] == "label_end"
        assert first.metadata["base_price_column"] is None
        assert first.metadata["quantile_levels"] == [0.1, 0.5, 0.9]
        assert first.metadata["feature_columns"] == ["momentum", "volatility"]
        assert first.metadata["seed"] == 7
        assert first.metadata["libraries"]["torch"] == torch.__version__
        assert first.metadata["device"] == "cpu"
        assert first.metadata["train_sequences"] == 13
        assert first.metadata["validation_metrics"]["rows"] > 0
        assert 0.0 <= first.metadata["validation_metrics"]["coverage_80"] <= 1.0
        replay = load_predict_quantiles(frame, bundle_path=tmp_path / "quantiles", predict_mask=masks["predict_mask"])
        pd.testing.assert_frame_equal(first.predictions, replay.predictions)
        valid = load_predict_quantiles(frame, bundle_path=tmp_path / "quantiles", predict_mask=masks["valid_mask"])
        expected_metrics = quantile_metrics(frame.loc[valid.predictions.index, "target"], valid.predictions)
        assert first.metadata["validation_metrics"] == expected_metrics
        standardized_predictions = (valid.predictions - first.metadata["target_center"]) / first.metadata["target_scale"]
        standardized_target = (
            (frame.loc[valid.predictions.index, "target"] - first.metadata["target_center"]) / first.metadata["target_scale"]
        )
        expected_pinball = quantile_metrics(standardized_target, standardized_predictions)["pinball"]
        assert first.metadata["validation_loss"] == pytest.approx(expected_pinball)
        assert first.metadata["validation_history"][first.metadata["best_iteration"] - 1] == pytest.approx(expected_pinball)
        assert (tmp_path / "quantiles" / "model.pt").is_file()
        assert not list((tmp_path / "quantiles").glob("*.cbm"))
        state = torch.load(tmp_path / "quantiles" / "model.pt", map_location="cpu", weights_only=True)
        assert state["head.2.weight"].shape[0] == 3
        assert "encoder.weight_ih_l0" in state
        with pytest.raises(ValueError, match="unknown research model bundle version"):
            load_predict(frame, bundle_path=tmp_path / "quantiles", predict_mask=masks["predict_mask"])
        future = frame.copy()
        final_day = future.date.eq(future.date.max())
        future.loc[final_day, "momentum"] += 100.0
        changed = load_predict_quantiles(future, bundle_path=tmp_path / "quantiles", predict_mask=masks["predict_mask"])
        early = ~final_day.reindex(first.predictions.index)
        pd.testing.assert_frame_equal(first.predictions.loc[early], changed.predictions.loc[early])
    finally:
        torch.set_num_threads(prior_threads)


def test_seqlstm_quantiles_support_custom_target_metadata_and_purge_labels(tmp_path):
    torch = pytest.importorskip("torch")
    frame, masks = _panel()
    frame["close"] = 100.0 + frame.momentum
    frame["close_return"] = frame.target * 2.0
    frame["close_label_end"] = frame.label_end
    prior_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        result = fit_predict_quantiles(
            frame, **masks, feature_columns=["momentum", "volatility"], target_column="close_return",
            label_end_column="close_label_end", target_kind="close_to_close_return", base_price_column="close",
            params={"lookback": 4, "hidden_size": 4, "epochs": 1, "batch_size": 16}, device="cpu",
        )
        assert result.metadata["target_column"] == "close_return"
        assert result.metadata["label_end_column"] == "close_label_end"
        assert result.metadata["target_kind"] == "close_to_close_return"
        assert result.metadata["base_price_column"] == "close"
        assert result.metadata["prediction_kind"] == "return_quantiles"
        frame.loc[masks["train_mask"], "close_label_end"] = frame.loc[masks["valid_mask"], "date"].min()
        with pytest.raises(ValueError, match="training labels must end"):
            fit_predict_quantiles(
                frame, **masks, feature_columns=["momentum"], target_column="close_return",
                label_end_column="close_label_end", target_kind="close_to_close_return", base_price_column="close",
                params={"lookback": 4, "hidden_size": 4, "epochs": 1}, device="cpu",
            )
    finally:
        torch.set_num_threads(prior_threads)


def test_seqlstm_quantile_prediction_missing_warmup_is_explicit(tmp_path):
    torch = pytest.importorskip("torch")
    frame, masks = _panel()
    prior_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        fit_predict_quantiles(
            frame, **masks, feature_columns=["momentum"], device="cpu", bundle_path=tmp_path / "quantiles",
            params={"lookback": 4, "hidden_size": 4, "epochs": 1, "batch_size": 16},
        )
        latest = frame.date.eq(frame.date.max())
        latest_only = frame.loc[latest]
        predict = pd.Series(True, index=latest_only.index)
        degraded = load_predict_quantiles(latest_only, bundle_path=tmp_path / "quantiles", predict_mask=predict)
        assert degraded.predictions.isna().all(axis=None)
        assert degraded.metadata["prediction_missing_history"] == len(latest_only)
        assert degraded.metadata["prediction_status"] == "degraded_missing_history"
        with pytest.raises(ValueError, match="warm-up history"):
            load_predict_quantiles(
                latest_only, bundle_path=tmp_path / "quantiles", predict_mask=predict, on_missing_history="error",
            )
    finally:
        torch.set_num_threads(prior_threads)
