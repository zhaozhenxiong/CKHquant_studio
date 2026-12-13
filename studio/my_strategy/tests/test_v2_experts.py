"""Regression checks for rolling expert diagnostics and strict time boundaries."""

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import v2_experts as v2
from my_strategy.validation import v2_experts as checks


def test_labels_end_strictly_before_the_first_prediction():
    dates = pd.bdate_range("2024-01-01", periods=9)
    frame = pd.DataFrame({"stock": "A", "date": dates[:2], "trade_date": dates[1:3],
                          "label_end": dates[6:8], "target": [.1, -.1], "x": [1., 0.]})
    checks.check_panel(frame, dates, ("x",))
    checks.check_training(frame, dates[-1])
    with pytest.raises(ValueError, match="未成熟"):
        checks.check_training(frame, dates[-2])
    with pytest.raises(ValueError, match="D5"):
        checks.check_panel(frame.assign(label_end=dates[5:7]), dates, ("x",))
    with pytest.raises(ValueError, match="股票日"):
        checks.check_panel(pd.concat([frame, frame]), dates, ("x",))


def test_macro_rejects_post_cutoff_release_and_bad_clock():
    dates = pd.date_range("2024-01-02", periods=2)
    cutoff = dates.tz_localize("UTC") + pd.Timedelta(hours=10)
    x = pd.DataFrame({"fomc_available_at": [cutoff[0], cutoff[1] + pd.Timedelta(seconds=1)],
                      "cutoff_at": cutoff, "fomc_availability_basis": "official_release_header",
                      "macro": [1, 2]}, index=dates)
    assert checks.approved_macro(x, ("macro",)).macro.tolist() == [1]
    with pytest.raises(ValueError, match="截点"):
        checks.approved_macro(x.assign(cutoff_at=cutoff + pd.Timedelta(days=1)), ("macro",))


def test_nested_knn_search_matches_exact_small_matrix():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(330, 5)).astype(np.float32)
    q = rng.normal(size=(4, 5)).astype(np.float32)
    for size, dist, indices in v2.neighbors(x, q, [150, 330], "cpu"):
        pair = np.linalg.norm(q[:, None] - x[None, :size], axis=2)
        assert np.allclose(np.sort(pair)[:, :96], dist, atol=1e-5)
        assert np.array_equal(indices, np.argsort(pair)[:, :96])


def test_health_keeps_unmatured_scores_but_does_not_evaluate_their_target():
    dates = pd.date_range("2024-01-02", periods=2)
    x = pd.DataFrame({"date": np.repeat(dates, 20), "stock": list(range(20)) * 2,
                      "target": [*range(20), *[np.nan] * 20], "s": list(range(20)) * 2})
    stats = v2.health(x, "s")
    assert stats["coverage"] == 1 and stats["label_count"] == 20
    assert stats["rank_ic"] == pytest.approx(1)
    assert stats["top5"] == 17 and stats["tie_rate"] == pytest.approx(.05)
    tied = v2.health(x.assign(s=.5), "s")
    assert tied["rank_ic"] is None and tied["tie_rate"] == 1


def test_rolling_scores_ignore_unavailable_labels_and_future_features(tmp_path):
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(19)
    sessions = pd.bdate_range("2023-01-02", periods=290)
    frame = pd.DataFrame({"date": np.repeat(sessions[:-6], 16), "stock": np.tile(range(16), len(sessions)-6),
                          "label_end": np.repeat(sessions[6:], 16), "trade_date": np.repeat(sessions[1:-5], 16)})
    for key in (*v2.LOCAL, *v2.MACRO_FEATURES, "target"):
        frame[key] = rng.normal(size=len(frame))
    days = sessions[-10:-6]
    folder = tmp_path / "first"
    original, fit = v2._block(frame, sessions, days, folder, "cpu", 42)
    assert fit["max_label_end"] == str(sessions[-11].date())
    assert fit["windows"]["250d"]["actual_sessions"] == 250
    assert fit["windows"]["expanding"]["tree"] == "500d"
    assert (folder / "250d.json").exists()
    frame.loc[frame.label_end.ge(days[0]), "target"] *= -100
    frame.loc[frame.date.gt(days[0]), list(v2.LOCAL)] += 30
    modified, _ = v2._block(frame, sessions, days, tmp_path / "second", "cpu", 42)
    keys = ["knn_v2", "multi_v2", "knn_k96", "knn_decay", "multi_domestic", "knn_confidence"]
    pd.testing.assert_frame_equal(original.iloc[:16][keys], modified.iloc[:16][keys])
    assert original.knn_neighbors.eq(24).all()
    assert original.knn_confidence.between(0, 1).all()


def test_score_publication_preserves_keys_and_masks_cross_fold_labels(tmp_path):
    (tmp_path / "signals").mkdir()
    dates = pd.bdate_range("2025-01-02", periods=24)
    raw = pd.DataFrame({"stock": "A", "date": dates[:18], "label_end": dates[6:], "target": 1.,
                        "knn_v2": .5, "multi_v2": .4, "multi_120d": .3, "multi_expanding": .6})
    original = raw[v2.KEYS].assign(knn_rank=.6, multimodal_rank=.4, fold=["oos_1"]*9 + ["oos_2"]*9)
    scores, _ = v2._publish(tmp_path, [raw], original)
    assert len(scores) == 18 and scores.target.notna().sum() == 6
    assert scores.loc[scores.target.notna(), "label_end"].max() == dates[17]
    with pytest.raises(ValueError, match="股票日"):
        v2._publish(tmp_path, [raw], original.iloc[1:])
