import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import ml_regime as regime


def _panel():
    rng = np.random.default_rng(912)
    dates = pd.bdate_range("2025-01-02", periods=150)
    phase = np.resize(np.repeat([.012, -.012, 0.], 12), len(dates))
    noise = rng.normal(scale=.003, size=(len(dates), 32))
    close = (1 + phase[:, None] + noise).cumprod(axis=0)
    frame = pd.DataFrame({"date": dates.repeat(32), "stock": np.tile([str(i) for i in range(32)], len(dates)),
                          "close": close.ravel(), "breadth": np.repeat(.5 + 20 * phase, 32)})
    frame["fold"] = np.where(frame.date < dates[108], "oos_1", "oos_2")
    for name in regime.EXPERTS:
        frame[name] = rng.random(len(frame))
    return frame


def test_hmm_fit_filter_anomaly_and_replay(tmp_path):
    frame = _panel()
    frame.loc[frame.date == frame.date.max(), "rag"] = np.nan
    frame.loc[frame.date == frame.date.max(), "knn"] = .5
    summary = regime.run(frame, tmp_path)
    json.dumps(summary, allow_nan=False)
    assert summary["days"] == 42 and summary["train_days"] == 103
    assert summary["expert_drift"]["rag_missing"]["days"] == 1
    assert summary["expert_drift"]["knn_tie"]["days"] == 1
    for name, sha in summary["files"].items():
        assert regime.expert_replay._sha(tmp_path / name) == sha
    trace = pd.read_parquet(tmp_path / "signals/ml_regime.parquet")
    model = json.loads((tmp_path / "models/ml_regime.json").read_text())
    assert model["train_dates"][-1] < trace.date.min().date().isoformat()
    assert trace.fold.eq("oos_2").all()
    assert summary["anomaly_days"] == trace.anomaly.sum()
    current = trace[list(regime.STATES)].to_numpy()
    transition = np.array(model["hmm"]["transition"])
    np.testing.assert_allclose(current.sum(axis=1), 1.)
    np.testing.assert_allclose(transition.sum(axis=1), 1.)
    np.testing.assert_allclose(current[-1] @ transition, list(summary["next_probabilities"].values()))
    np.testing.assert_allclose(1 - current @ transition.diagonal(), trace.transition_probability)
    assert summary["transition_probability"] == pytest.approx(trace.transition_probability.iloc[-1])
    x = (trace[model["features"]].to_numpy() - model["center"]) / np.where(
        np.array(model["scale"]) > 1e-9, model["scale"], 1.)
    forest = regime.IsolationForest(**model["forest"]["params"]).fit(model["forest"]["train_matrix"])
    np.testing.assert_allclose(forest.decision_function(x), trace.isolation_margin)


def test_validation_future_edits_do_not_change_prior_probabilities_or_models(tmp_path):
    frame = _panel()
    regime.run(frame, tmp_path / "long")
    cutoff = frame.date.unique()[-12]
    prefix = frame[frame.date <= cutoff].copy()
    prefix["y5"] = -100.
    regime.run(prefix, tmp_path / "short")
    first, second = [pd.read_parquet(tmp_path / key / "signals/ml_regime.parquet") for key in ("long", "short")]
    pd.testing.assert_frame_equal(first[first.date <= cutoff], second)
    long, short = [json.loads((tmp_path / key / "models/ml_regime.json").read_text()) for key in ("long", "short")]
    assert long["hmm"] == short["hmm"] and long["forest"] == short["forest"]
    assert long["center"] == short["center"] and long["scale"] == short["scale"]


def test_reject_overlap_bad_values_and_unidentifiable_history(tmp_path):
    frame = _panel()
    with pytest.raises(ValueError, match="开发折"):
        regime.run(frame.assign(fold="oos_3"), tmp_path)
    with pytest.raises(ValueError, match="股票日"):
        regime.run(pd.concat([frame.iloc[:1], frame]), tmp_path)
    with pytest.raises(ValueError, match="价格"):
        regime.run(frame.assign(close=0.), tmp_path)
    with pytest.raises(ValueError, match="状态不可识别"):
        regime.run(frame.assign(close=1.), tmp_path)
    assert not (tmp_path / "models/ml_regime.json").exists()
