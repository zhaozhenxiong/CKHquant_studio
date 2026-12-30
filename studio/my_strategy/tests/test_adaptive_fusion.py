import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import adaptive_fusion as fusion


def _panel(n=80, stocks=40):
    rng = np.random.default_rng(32)
    dates = pd.bdate_range("2024-04-01", periods=n)
    day = np.arange(n).repeat(stocks)
    x = np.tile(np.arange(1, stocks + 1) / stocks, n)
    frame = pd.DataFrame(
        {
            "date": dates[day],
            "stock": np.tile(np.arange(stocks), n),
            "fold": np.select([day < 45, day < 70], ["oos_1", "oos_2"], default="live"),
            "base": 0.67,
            "knn_v2": x,
            "multi_v2": 1 - x,
            "rag_rank": rng.random(len(day)),
            "knn_confidence": 0.8,
            "multi_confidence": 0.8,
            "rag_neighbors": 30,
            "rag_mean_similarity": 0.95,
            "rag_q10": -0.04,
            "rag_q90": 0.04,
            "win_5": 0.6,
        }
    )
    up = (day // 17) % 2 == 0
    frame["state"] = np.where(up, "上涨", "下跌")
    frame["risk"] = np.where(up, 0.2, 0.8)
    for col in fusion.moe_gate.FEATURES[:-1]:
        frame[col] = np.where(up, float(col == "p_up"), float(col == "p_down"))
    for name in fusion.FACTORS:
        frame[f"f_{name}"] = rng.random(len(day))
    for h in fusion.HORIZONS:
        ends = pd.Series(dates).groupby(frame.fold.iloc[::stocks].to_numpy()).shift(-1 - h)
        frame[f"end{h}"] = ends.to_numpy()[day]
        y = np.where(up, x, -x) / 10
        frame[f"y{h}"] = np.where(frame[f"end{h}"].notna(), y, np.nan)
    return frame


def test_causal_feedback_moe_determinism_and_model_scope(tmp_path):
    torch = pytest.importorskip("torch")
    original = torch.get_num_threads()
    frame = _panel()
    out, log = fusion.run(frame, model_dir=tmp_path)
    path = tmp_path / "adaptive_fusion.json"
    saved = path.read_bytes()
    spec = json.loads(saved)
    assert torch.get_num_threads() == original
    assert spec["models"][-1]["moe"]["status"] == "ready"
    assert spec["models"][-1]["last_label"] < spec["models"][-1]["start"]
    assert all(row["model_start"] == log[45]["date"] for row in log[45:])
    assert not np.allclose(out.A11.tail(40), out.A10.tail(40))
    assert log[6]["ic"]["knn"] is None and log[7]["ic"]["knn"] > 0.99
    assert log[7]["skill"]["knn"] > log[7]["skill"]["multi"]
    assert log[15]["feedback"]["14"]["days"] == 0 and log[16]["feedback"]["14"]["days"] == 1
    json.dumps(log, allow_nan=False)
    # Change outcomes available at the cutoff or later, including live outcomes.
    cutoff = frame.date.unique()[56]
    for h in fusion.HORIZONS:
        frame.loc[frame[f"end{h}"] >= cutoff, f"y{h}"] *= -1
    replay, trace = fusion.run(frame, model_dir=tmp_path)
    assert saved == path.read_bytes() and log[:57] == trace[:57]
    pd.testing.assert_frame_equal(out.loc[frame.date <= cutoff], replay.loc[frame.date <= cutoff])
    assert not np.allclose(out.A10, replay.A10)
    np.testing.assert_allclose(out[["A5", "A11", "Ridge"]], replay[["A5", "A11", "Ridge"]])


def test_gate_recovery_missing_cases_and_exact_attribution(tmp_path):
    frame = _panel(14)
    frame.loc[frame.date <= frame.date.unique()[4], "knn_v2"] = 0.2
    frame.loc[frame.stock.eq(1), "rag_neighbors"] = 0
    frame.loc[frame.stock.eq(2), ["knn_confidence", "multi_confidence", "rag_rank"]] = np.nan
    frame.loc[frame.stock.eq(3), ["f_" + k for k in fusion.FACTORS]] = np.nan
    result, trace = fusion.run(frame, model_dir=tmp_path)
    assert trace[4]["health"]["knn"] == "同分停用"
    assert trace[8]["health"]["knn"] == "恢复观察" and trace[9]["health"]["knn"] == "正常"
    assert result.w_knn[frame.date < frame.date.unique()[9]].eq(0).all()
    assert result.w_knn[frame.date == frame.date.unique()[9]].gt(0).any()
    assert result.w_rag[frame.stock == 1].eq(0).all()
    assert result.w_base[frame.stock == 2].eq(1).all()
    np.testing.assert_allclose(result.A10[frame.stock == 3], result.A18[frame.stock == 3])
    weights = result[["w_" + n for n in (*fusion.NAMES, "base")]]
    assert weights.ge(0).all(axis=None)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-12)
    values = frame[[*fusion.SOURCES, "base"]].fillna(0)
    np.testing.assert_allclose(result.A18, (values.to_numpy() * weights.to_numpy()).sum(axis=1))
    frame.loc[frame.stock.eq(1), "rag_rank"] = 0.99
    again, _ = fusion.run(frame, model_dir=tmp_path)
    pd.testing.assert_frame_equal(result, again)


def test_matching_state_changes_weights_without_using_today_labels(tmp_path):
    frame = _panel(17)
    first, _ = fusion.run(frame, model_dir=tmp_path)
    frame.loc[frame.date.eq(frame.date.max()), ["p_up", "p_down", "risk"]] = [0.0, 1.0, 0.8]
    second, _ = fusion.run(frame, model_dir=tmp_path)
    assert not np.allclose(first.A9, second.A9)
    np.testing.assert_allclose(first.A8, second.A8)
    pd.testing.assert_frame_equal(first.iloc[:-40], second.iloc[:-40])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("end5", pd.NaT),
        ("end14", pd.Timestamp("2024-04-01")),
        ("fold", "oos_3"),
        ("risk", 0.7),
        ("f_defense", -1.0),
        ("win_5", 1.1),
        ("rag_q10", 0.7),
        ("base", np.nan),
    ],
)
def test_bad_input_fails_closed(tmp_path, key, value):
    frame = _panel(20)
    frame.at[0, key] = value
    with pytest.raises(ValueError):
        fusion.run(frame, model_dir=tmp_path)
    assert not (tmp_path / "adaptive_fusion.json").exists()
