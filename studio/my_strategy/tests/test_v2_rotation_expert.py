"""P7 forward tree must match the rolling research model, without touching KNN or future labels."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import v2_rotation_expert as rot

pytest.importorskip("lightgbm")


@pytest.fixture
def panel():
    rng = np.random.default_rng(19)
    dates = pd.bdate_range("2024-01-02", periods=276)
    frame = pd.DataFrame({"date": np.repeat(dates, 12), "stock": np.tile(range(12), len(dates)),
                          "label_end": np.repeat(pd.Series(dates).shift(-6), 12)})
    for column in rot.FEATURES:
        frame[column] = rng.normal(size=len(frame))
    frame["target"] = (frame.return_5d + .5 * frame.fed_target_lower).where(frame.label_end.notna())
    return frame.reset_index(drop=True), dates


def test_fit_and_daily_ranks_match_rolling_research_and_ignore_late_labels(tmp_path, panel):
    frame, dates = panel
    days = dates[-9:-6]
    expected, _ = rot.v2._block(frame, dates, days, tmp_path / "reference", "cpu", 42)
    frame.loc[frame.label_end.ge(days[0]), "target"] = 999.
    tree, fit = rot.fit_tree(frame, dates, days[0])
    assert fit["actual_sessions"] == 250 and fit["max_label_end"] == str(dates[-10].date())
    scores = rot.rank(tree, frame.loc[frame.date.isin(days)])
    pd.testing.assert_series_equal(scores, expected.groupby("date").multi_v2.rank(pct=True).astype("float32"),
                                   check_names=False)


@pytest.fixture
def rehearsal(tmp_path, monkeypatch, panel):
    frame, dates = panel
    source = {"source_run_id": "standard", "market_sources": {"panel.parquet": "digest"}}
    inputs = SimpleNamespace(identity={"source_run_id": "standard", "datasets": source["market_sources"]})
    monkeypatch.setattr(rot, "load_panel", lambda _: (frame, dates))
    receipt = rot.freeze(source, tmp_path)
    assert receipt["through"] == receipt["max_label_end"] == str(dates[-1].date())
    with pytest.raises(FileExistsError):
        rot.freeze(source, tmp_path)
    future = pd.bdate_range(dates[-1] + pd.Timedelta(days=1), periods=2)
    rows = frame.tail(24).assign(date=np.repeat(future, 12), signal_eligible=True)
    prediction = rows[rot.v2.KEYS].iloc[::-1].assign(knn_rank=.4, multimodal_rank=.2)
    return inputs, rows, prediction, future, receipt


def test_apply_uses_only_asof_local_values_and_preserves_exact_knn(rehearsal):
    inputs, history, prediction, future, receipt = rehearsal
    out = rot.apply(*rehearsal)
    pd.testing.assert_frame_equal(out.drop(columns="multimodal_rank"), prediction.drop(columns="multimodal_rank"))
    assert out.multimodal_rank.between(0, 1, inclusive="right").all()
    assert out.groupby("date").multimodal_rank.nunique().min() > 1
    assert prediction.multimodal_rank.eq(.2).all()
    history[list(rot.v2.MACRO_FEATURES)] = 999.
    history.loc[history.date.eq(future[-1]), list(rot.v2.LOCAL)] = -999.
    changed = rot.apply(inputs, history, prediction, future, receipt)
    pd.testing.assert_frame_equal(out.loc[out.date.eq(future[0])], changed.loc[changed.date.eq(future[0])])


def test_forward_refuses_wrong_day_data_revision_and_artifact(rehearsal):
    inputs, history, prediction, future, receipt = rehearsal
    with pytest.raises(ValueError, match="时点"):
        rot.apply(inputs, history, prediction, pd.DatetimeIndex([receipt["through"]]), receipt)
    with pytest.raises(ValueError, match="股票日"):
        rot.apply(inputs, history, prediction.iloc[1:], future, receipt)
    with pytest.raises(ValueError, match="来源"):
        rot.apply(SimpleNamespace(identity={"source_run_id": "another"}), history, prediction, future, receipt)
    with pytest.raises(ValueError, match="时点"):
        rot.apply(inputs, history, prediction, future, receipt | {"max_label_end": "2023-01-01"})
    Path(receipt["path"]).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="来源"):
        rot.apply(*rehearsal)
