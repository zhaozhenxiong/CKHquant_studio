"""Frozen and incrementally scored cross-sections share the exact same trend evidence."""
import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import trend_policy, trend_release, stock_score_v2 as frozen


def _daily(n=25):
    dates = pd.bdate_range("2026-09-01", periods=14)
    rows = pd.DataFrame({"date": dates.repeat(n), "stock": np.tile(np.arange(n), len(dates))})
    rank = (rows.stock + 1) / n
    return rows.assign(knn_rank=.5, multimodal_rank=rank, knn_method="neighbor", knn_neighbor_count=12,
                       supertrend_eligible=rows.stock.gt(0))


@pytest.mark.parametrize("mode", ["guarded", "off", "multi"])
def test_daily_append_has_one_streak_and_preserves_cross_section(mode, monkeypatch, tmp_path):
    rows = _daily()
    days = rows.date.unique()
    def select(frame):
        return frame.loc[frame.supertrend_eligible].copy()
    monkeypatch.setattr(trend_release, "verified", lambda *_: {"mode": mode})
    dev = rows[rows.date < days[2]]
    start = tmp_path / "start.parquet"
    trend_policy.combine(dev, mode).to_parquet(start)
    window = rows.loc[rows.date.between(days[2], days[3])]
    middle = trend_release.project({}, {}, window, [start], days[2])
    continuation = tmp_path / "frozen.parquet"
    middle.to_parquet(continuation)
    daily = rows[rows.date > days[3]]
    suffix = trend_release.project({}, {}, select(daily), [start, continuation], days[2])
    joint = trend_release.attach(daily[trend_policy.KEYS], suffix)
    expected = trend_policy.combine(rows, mode).loc[daily.index]
    np.testing.assert_allclose(joint.trend, expected.trend)
    assert joint.trend_knn_weight.eq(0).all()
    assert joint.loc[joint.stock.eq(0), "trend_reason"].eq("excluded").all()
    assert joint.trend_multimodal_weight.eq(expected.trend_multimodal_weight.to_numpy()).all()
    assert joint.trend_pool_size.eq(24).all()
    assert np.allclose(joint.trend_knn_tie_share, 1.)
    with pytest.raises(ValueError):
        trend_release.history([start, continuation, start])


def test_no_decision_preserves_legacy_values_and_schema():
    rows = _daily().drop(columns="supertrend_eligible")
    result = trend_release.project({}, {}, rows, [], None)
    assert list(result) == ["date", "stock", "trend"]
    np.testing.assert_array_equal(result.trend, .68 * rows.knn_rank + .32 * rows.multimodal_rank)


def test_staged_handover_rejects_stale_source_and_restores_every_receipt(tmp_path, monkeypatch):
    from my_strategy.research_workbench import trend_refresh as switch
    paths = [tmp_path / key for key in ("center", "frozen", "tail")]
    old = [{"id": i} for i in range(3)]
    new = [{"id": i + 3} for i in range(3)]
    write = switch.write_json
    for p, data in zip(paths, old, strict=True):
        write(p, data)
    monkeypatch.setattr(switch, "_paths", lambda: paths)
    monkeypatch.setattr(switch, "_read", lambda: (None, [switch.latent_api._read(p) for p in paths]))
    with pytest.raises(ValueError, match="拒绝覆盖"):
        switch._switch(new, old)
    def fail(path, data):
        if path == paths[0] and data == new[0]:
            raise OSError("partial publish")
        write(path, data)
    monkeypatch.setattr(switch, "write_json", fail)
    with pytest.raises(OSError):
        switch._switch(old, new)
    assert switch._read()[1] == old
    monkeypatch.setattr(switch, "write_json", write)
    switch._switch(old, new)
    assert switch._read()[1] == new
    switch._switch(new, old)
    assert switch._read()[1] == old


def test_no_trend_redistributes_without_leaking_future_outcomes():
    rows = _daily()
    score = rows.multimodal_rank
    days = rows.date.unique()
    f = rows.assign(target=score, label_end=rows.date + pd.Timedelta(days=3), state="up",
                    knn_v1=score, knn_v2=score, multi_v1=1-score, multi_v2=1-score,
                    knn_confidence=.4, multi_confidence=.6, trend=np.nan, rag_rank=score,
                    rag_mean_similarity=.8, rag_neighbors=30, rag_q10=-.1, rag_q90=.1, win_5=.6,
                    knn_neighbors=24, knn_distance=.3, fold="oos_3", rag_q50=.01, rag_case_ids=None,
                    trend_mode="off", trend_knn_weight=0., trend_reason="off")
    dev = frozen.v2_fusion.blend(f.loc[f.date < days[4]])
    future = f.loc[f.date >= days[4]].copy()
    result = frozen._fuse(dev, future)
    assert result.regime_trend_weight.eq(0).all() and result.trend.isna().all()
    assert result.trend_mode.eq("off").all() and result.trend_knn_weight.eq(0).all()
    np.testing.assert_allclose(result.filter(regex="^regime_.+_weight$").sum(axis=1), 1.)
    future.loc[future.label_end.ge(days[10]), "target"] *= -1
    replay = frozen._fuse(dev, future)
    before = result.date.le(days[10])
    np.testing.assert_array_equal(replay.regime[before], result.regime[before])
