"""Independent confirmation boundaries, point-in-time rank controls, and study invariants."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import allocation_inputs as inputs, allocation_grid as grid
from my_strategy.research_workbench import allocation_evolution as ev, allocation_study as study
from my_strategy.research_workbench import allocation_forward as fwd, allocation_scheduler as scheduler
from my_strategy.research_workbench import allocation_pair as pair, v2_fusion


def _scores(days=2):
    dates = pd.date_range("2026-12-01", periods=days)
    frame = pd.MultiIndex.from_product([dates, [str(i) for i in range(50)]], names=inputs.KEYS).to_frame(index=False)
    off = np.tile(np.linspace(.99, .88, 50), days)
    trend = np.tile(np.linspace(.02, .97, 50), days)
    return frame.assign(off=off, trend=trend, multi=off * .8 + trend * .2,
                        state="上涨·高波动·普跌", knn_confidence=.7, multi_confidence=.3)


def test_head_rerank_never_promotes_outsiders_or_uses_later_dates():
    scores = _scores()
    result = inputs.derived(scores)
    assert result.iloc[:30].rerank.tolist() != result.iloc[:30].off.tolist()
    assert sorted(result.rerank) == sorted(result.off)
    assert result.iloc[30:50].off.equals(result.iloc[30:50].rerank)
    pd.testing.assert_frame_equal(inputs.derived(scores.iloc[:50]), result.iloc[:50])
    flipped = scores.copy()
    flipped.loc[50:, "trend"] = 1
    pd.testing.assert_frame_equal(inputs.derived(flipped).iloc[:50], result.iloc[:50])


def test_signed_forward_scores_and_market_precision():
    scores = _scores()
    frame = scores[inputs.KEYS].assign(signal_eligible=True)
    frame["date"] = frame.date.astype("datetime64[us]")
    scores["date"] = scores.date.astype("datetime64[ns]")
    scores = scores.assign(regime=scores.multi, regime_trend_weight=.2)
    panel = fwd._panel(scores, frame, "off", "multi")
    np.testing.assert_allclose(panel.off, scores.off, atol=1e-12)
    assert panel.risk.all()
    with pytest.raises(ValueError):
        fwd._panel(scores.iloc[1:], frame, "off", "multi")
    with pytest.raises(ValueError):
        fwd._panel(scores.assign(regime_trend_weight=1), frame, "off", "multi")
    with pytest.raises(ValueError):
        study.aligned(panel.iloc[::-1], frame)


@pytest.mark.parametrize("mode,source", [("continuous","off"), ("multi","continuous"), ("legacy","off"), ("off","multi")])
def test_no_implicit_substitution_on_new_model(mode, source):
    with pytest.raises(ValueError):
        ev.check_projection(mode, source)


def _paired_inputs():
    sample = _scores(8)
    frame = sample.assign(knn_v1=sample.off, knn_v2=sample.off, multi_v1=sample.off, multi_v2=sample.off,
                          rag_rank=.5, rag_neighbors=20, rag_mean_similarity=.9, rag_q90=.01, rag_q10=-.01,
                          win_5=.55, target=sample.trend, label_end=sample.date + pd.Timedelta(days=3))
    ranks = frame[inputs.KEYS].assign(trend_knn_rank=sample.off, trend_multimodal_rank=sample.trend,
                                      trend_multimodal_tie_share=1/50)
    return frame, ranks


def test_pair_reproduces_reference_across_snapshots_and_respects_label_end():
    frame, ranks = _paired_inputs()
    signed = v2_fusion.blend(frame)[inputs.KEYS + ["trend","regime"]].rename(columns={"regime":"multi"})
    rebuilt = pair._rebuild(frame.assign(trend=frame.off), ranks.iloc[::-1])
    pair._match(rebuilt, signed)
    through = frame.date.le(frame.label_end.min())
    revised = frame.copy()
    revised["target"] *= -1
    rerun = pair._rebuild(revised, ranks)
    pd.testing.assert_frame_equal(rebuilt[through], rerun[through])
    assert not rebuilt[~through].equals(rerun[~through])
    pd.testing.assert_frame_equal(rebuilt[through], pair._rebuild(frame[through], ranks[through]))
    with pytest.raises(ValueError, match="同分"):
        pair._rebuild(frame, ranks.assign(trend_multimodal_tie_share=1.))
    with pytest.raises(ValueError, match="缺少"):
        pair._rebuild(frame, ranks.iloc[1:])
    with pytest.raises(ValueError, match="复现"):
        pair._match(rebuilt, signed.assign(multi=0))


def test_paired_projection_preserves_both_distinct_arms_and_fails_closed(tmp_path, monkeypatch):
    frame, ranks = _paired_inputs()
    paths = [tmp_path / f"{index}.parquet" for index in range(3)]
    archive = ranks.merge(frame.drop(columns=["target","label_end"]), on=inputs.KEYS)
    for path, rows in zip(paths, [archive.iloc[:100], archive.iloc[100:300], archive.iloc[300:]]):
        rows.to_parquet(path)
    data = dict(trend_policy={"mode":"continuous"}, round_id="one")
    item = dict(pair_sha256=pair.sha(pair.Path(pair.__file__)))
    tail = paths[2], None, {"end":str(frame.date.max().date())}
    history = frame[inputs.KEYS + ["target","label_end"]]
    scores = frame.iloc[300:].copy().assign(regime=.6, regime_trend_weight=.07)
    monkeypatch.setattr(pair.trend_release, "verified", lambda *args: None)
    monkeypatch.setattr(pair.daily.frozen.rounds, "load", lambda *args: {})
    monkeypatch.setattr(pair.daily.frozen, "_published", lambda stage: (data, {}))
    monkeypatch.setattr(pair, "_center", lambda *args: paths[0])
    def prefix(data, frozen, extension, labels):
        assert labels.loc[labels.label_end.ge(frame.date.max()), "target"].isna().all()
        assert extension is None
        return frame.iloc[:300]
    monkeypatch.setattr(pair.daily, "_prefix", prefix)
    projected = pair.project(data, item, tmp_path, paths[1], tail, history, scores)
    market = scores[inputs.KEYS].assign(signal_eligible=True)
    panel = fwd._panel(projected, market, "continuous", "continuous")
    assert panel.continuous.eq(.6).all() and not panel.multi.eq(.6).any()
    assert scores.regime.eq(.6).all()
    # Rehearse the first session after the second session has already been appended.
    first = scores.iloc[:50]
    cutoff = history.date.le(first.date.max())
    short = pair.project(data, item, tmp_path, paths[1], tail, history[cutoff], first)
    pd.testing.assert_frame_equal(short, projected.iloc[:50])
    future = archive.iloc[300:].copy()
    future.loc[future.date.gt(first.date.max()), "trend_multimodal_tie_share"] = .99
    future.to_parquet(paths[2])
    pd.testing.assert_frame_equal(short, pair.project(data, item, tmp_path, paths[1], tail, history, first))
    with pytest.raises(ValueError, match="尾段"):
        pair.project(data, item, tmp_path, paths[1], (paths[2], None, {"end":str(first.date.max().date())}),
                     history, scores)
    with pytest.raises(ValueError, match="配对"):
        fwd._panel(scores, market, "continuous", "continuous")
    with pytest.raises(ValueError, match="版本"):
        pair.project(data, {"pair_sha256":"wrong"}, tmp_path, paths[1], tail, history, scores)


def test_grid_constraints():
    plans = grid.grid()
    assert len(plans) == len({p.id for p in plans}) == 45
    assert sum(grid.WEIGHTS.values()) == 100
    assert {p.period for p in plans} == {3,5,8,10,12,15,20}
    extra = grid.joint(plans[1:])
    assert 0 < len(extra) <= grid.MAX_JOINT
    for p in plans + extra:
        assert p.period % p.batches == p.count % p.batches == 0
        assert p.phases * p.batches == p.period


def test_complete_offsets_and_default_not_best():
    arm = replace(grid.Plan(), period=3)
    data = [dict({k: .1 for k in grid.WEIGHTS}, id=arm.id, offset=i, net_return=x, cost="double",
                 turnover=.05, valid=True) for i, x in enumerate([-.10, .35, .04])]
    normal = dict(data[0], cost="normal")
    for bad in [data[:1], [data[0]] * 3, [*data[:2], normal]]:
        with pytest.raises(ValueError):
            grid.summarize(arm, bad)
    ranked = grid.summarize(arm, data, normal, final=True)
    assert ranked["net_return"] == -.1 and ranked["median_return"] == .04
    assert ranked["eligible"]
    assert grid.rank([ranked], final=True)[0]["score"] == 100
    with pytest.raises(ValueError):
        grid.rank([ranked, ranked], final=True)
    data[1]["valid"] = False
    assert not grid.summarize(arm, data, normal, final=True)["eligible"]


def _item():
    return {"required_cycles": 5, "required_sessions": 60, "seal": "s", "frozen_through": "2026-12-23"}


def test_forward_needs_both_time_and_completed_cycles():
    a = {"total_return": .2, "max_drawdown": -.05, "fills_with_unknown_market_status": 0, "trade_count": 8,
         "stale_positions_at_end": 0, "fills_at_possible_risk_warning_boundary": 0}
    b = dict(a, total_return=.1)
    rows = {"candidate": dict(double=a, normal=a), "baseline": dict(double=b, normal=b)}
    dates = pd.bdate_range("2026-12-24", periods=101).strftime("%Y-%m-%d").tolist()
    decide = lambda n: fwd.observation_result(_item(), dates[:n], (12,20), rows)
    assert decide(60)["status"] == decide(100)["status"] == "observing"
    assert decide(101)["passed"]
    a["stale_positions_at_end"] = 1
    assert decide(101)["status"] == "blocked"
    with pytest.raises(ValueError):
        fwd._paired(_item(), {}, {}, None, ["2026-12-22", "2026-12-23"])


def test_observation_rejects_rehearsals_and_forged_progress(tmp_path, monkeypatch):
    item = _item()
    monkeypatch.setattr(ev.latent_api, "_run_folder", lambda _: tmp_path)
    folder = tmp_path / "reports"
    folder.mkdir()
    state = dict(seal="s", status="observing", sessions=1, cycles=0, start="2026-12-24", end="2026-12-24")
    for rehearsal in [False, True]:
        ev.write_json(folder / "summary.json", dict(selection=item, rehearsal=rehearsal, result=state, dates=[state["end"]]))
        ref = dict(run_id="r", report_sha256=ev.sha(folder / "summary.json"))
        ev.write_json(tmp_path / "status.json", dict(status="completed", **ref))
        ev.write_json(tmp_path / "observation.json", {**state, **ref})
        if not rehearsal:
            assert ev.observation(item)["sessions"] == 1
        else:
            with pytest.raises(ValueError):
                ev.observation(item)
        ev.write_json(tmp_path / "observation.json", dict(state, **ref, status="completed", sessions=60))
        with pytest.raises(ValueError):
            ev.observation(item)


def test_auto_recovery_is_bounded_and_other_rounds_can_progress():
    a, b = {"id": "a"}, {"id": "b"}
    key = ev.stable_hash(a)
    assert scheduler.next_request([a,b], {key: {"attempt": 3}}, 0) == b
    assert scheduler.next_request([a], {key: {"attempt": 1, "retry_at": 31}}, 30) is None
    assert scheduler.next_request([a], {key: {"attempt": 1, "retry_at": 31}}, 31) == a


def test_no_unsealed_reads_or_background_creation(tmp_path, monkeypatch):
    path = tmp_path / "absent" / "current.json"
    monkeypatch.setattr(ev, "CURRENT", path)
    assert ev.dashboard() == {}
    assert scheduler.recover() is None and not path.parent.exists()
