"""KNN signals must not restart at each requested close batch."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.latent_quant.signal_experts import forecast_experts
from my_strategy.research_workbench import expert_stock_inference, expert_tail_replay as replay
from my_strategy.research_workbench.expert_hybrid_study import KNN_ARM


def test_batch_start_does_not_change_crossovers_or_mature_neighbours(tmp_path, monkeypatch):
    rng = np.random.default_rng(1218)
    days = pd.bdate_range("2025-01-02", periods=105)
    frame = pd.MultiIndex.from_product([days, [f"S{i:02}" for i in range(12)]],
                                       names=["date", "stock"]).to_frame(index=False)
    close = rng.uniform(9, 12, len(frame))
    frame = frame.assign(close=close, high=close + .1, low=close - .1, volume=rng.uniform(1, 100, len(frame)),
                         target=rng.normal(0, .04, len(frame)), label_end=frame.date + pd.offsets.BDay(3),
                         trade_date=frame.date + pd.offsets.BDay())
    train = frame.loc[frame.date < days[60]]
    cal = frame.loc[frame.date.between(days[64], days[72])]
    evaluation = frame.loc[frame.date.between(days[77], days[84])]
    eligible = ~((frame.date == days[90]) & (frame.stock == "S01"))
    tail = frame.loc[eligible & frame.date.gt(days[84])]
    last = tail.loc[tail.date >= days[-3]]

    def raw_predictions(selected):
        rows = pd.concat([cal, evaluation, selected])
        return forecast_experts(train, rows, names=(KNN_ARM,))[KNN_ARM].quantiles

    reference = raw_predictions(tail)
    # The previous truncated input changes actual KNN forecasts on this fixture.
    assert not np.array_equal(raw_predictions(last)[-len(last):], reference[-len(last):])
    archived = evaluation[replay.KEYS].copy()
    archived[["knn_raw_q10", "knn_raw_q50", "knn_raw_q90"]] = reference[len(cal):len(cal) + len(evaluation)]
    path = tmp_path / "frozen.parquet"
    archived.to_parquet(path)
    latest = SimpleNamespace(path=tmp_path, fold="test", end=str(days[84].date()), predictions=path)
    monkeypatch.setattr(expert_stock_inference, "archive_files", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(expert_stock_inference, "forecast", lambda archive, panel, rows: (
        pd.DataFrame({"q10": -.02, "q50": .01, "q90": .02}, index=rows.index), {}))

    def forecast(part):
        return replay._forecast_tail(latest=latest, report={}, config={}, fold={}, offsets=np.zeros(3),
                                     hybrid={"knn": {"signal": {"backend": {"requested_device": "cpu"}}}},
                                     code={}, combined=frame, training_eligible=eligible,
                                     train=train, cal=cal, evaluation=evaluation, tail=part)

    full, _ = forecast(tail)
    short, proof = forecast(last)
    pd.testing.assert_frame_equal(short, full.loc[last.index], check_exact=True)
    np.testing.assert_array_equal(short["knn_raw_q50"], reference[-len(last):, 1])
    assert proof["eligible_tail_rows"] == len(last)
    assert proof["knn_continuation"]["rows"] == len(tail)
    assert proof["knn_continuation"]["sessions"] == 20
    # Later rows must not be passed to the forecaster when only an earlier day is requested.
    earlier = tail.loc[tail.date.eq(days[93])]
    partial, proof = forecast(earlier)
    assert proof["knn_continuation"]["sessions"] == 9
    pd.testing.assert_frame_equal(partial, full.loc[earlier.index], check_exact=True)
    with pytest.raises(ValueError, match="连续 KNN 历史"):
        forecast(last.assign(stock="wrong"))
