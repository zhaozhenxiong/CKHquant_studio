"""Date bounds, gaps and after-close dispatch for the stock research panel."""

import json

import pandas as pd
import pytest

from my_strategy.research_workbench import stock_score_history as history
from my_strategy.research_workbench import stock_score_refresh as refresh
from my_strategy.research_workbench import stock_score_sources as sources
from my_strategy.research_workbench import stock_score_v2_tail as daily
from my_strategy.research_workbench import v2_center as center
from my_strategy.research_workbench.runner import write_json

SYMBOL = "002436.SZ"
QUERY = "symbol=002436.SZ&start=2026-09-11&date=2026-12-11"


@pytest.mark.parametrize("suffix", ["&source=bad", "&source=replay", "&replay=../../", "&source=v2&arm=x",
                                    "&focus=2026-09-10", "&focus=2026-12-12", "&date=2026-11-11",
                                    "&end=2026-12-11", "&cost=none", "&extra=test"])
def test_invalid_history_query(suffix):
    with pytest.raises(center.latent_api.RouteError) as exc:
        center.read_view(QUERY + suffix)
    assert exc.value.status == 400


def test_default_stock_source_is_v2_and_keeps_unscored_close_empty(monkeypatch):
    days = ["2026-12-10", "2026-12-11"]
    request = history.parse({"symbol": SYMBOL, "start": days[0], "date": days[1]})
    assert request["source"] == "v2"
    monkeypatch.setattr(history, "_market", lambda *_: (days, {}, days[-1]))
    frame = pd.DataFrame({"date": [days[0]], "score": .9})
    meta = {"run_id": "base", "source_label": "V2", "source_end": days[0]}
    monkeypatch.setattr(history, "_v2", lambda *_: (frame, meta, {}))
    monkeypatch.setattr(history.latent_api, "_read", lambda *_: {})
    result = history.read(request)
    assert result["coverage"]["last"] == days[0] and result["coverage"]["missing"] == [days[1]]
    assert result["stock"]["date"] == days[1] and result["stock"]["score"] is None
    assert "未用其他日期替代" in result["stock"]["reason"]


def test_chart_range_includes_more_than_sixty_sessions_and_keeps_gaps(monkeypatch):
    sessions = pd.bdate_range("2026-09-11", "2026-12-11").strftime("%Y-%m-%d").tolist()
    monkeypatch.setattr(history, "_market", lambda *args: (sessions, {d: 10. for d in sessions}, sessions[-1]))
    monkeypatch.setattr(center, "_structure", lambda *args: [])
    frame = pd.DataFrame({"date": pd.to_datetime(sessions), "score": .25, "rank": 2, "target": pd.NA})
    frame = frame.drop(index=[2, len(frame)-1])
    meta = {"run_id": "active", "source_end": sessions[-2], "source_label": "现任", "top_n": 5}
    monkeypatch.setattr(sources, "load", lambda *a, **kw: (frame, meta))
    result = center.read_view(QUERY + "&source=production")
    assert result["source"] == "production" and result["stock"]["date"] == sessions[-2]
    assert result["coverage"]["missing"] == [sessions[2], sessions[-1]]
    assert result["coverage"]["expected"] == len(sessions) > 60
    assert result["coverage"]["available"] == len(sessions) - 2
    assert result["stock"]["target"] is None and result["stock"]["selected"]
    points = result["stock"]["history"]
    assert points[0]["date"] == sessions[0] and points[-1]["score"] is None
    assert points[2]["score"] is None and points[2]["close"] == 10
    missing = center.read_view(QUERY + "&source=production&focus=" + sessions[2])
    assert missing["stock"]["date"] == sessions[2] and missing["stock"]["score"] is None
    assert missing["stock"]["selected"] is None and missing["stock"]["history"] == points
    json.dumps(missing, allow_nan=False)


def test_out_of_interval_never_substitutes_a_stale_day(monkeypatch):
    monkeypatch.setattr(history, "_market", lambda *args: (["2026-12-11"], {}, "2026-12-11"))
    monkeypatch.setattr(sources, "load", lambda *a, **kw: (
        pd.DataFrame(), {"run_id": "a", "source_end": "2026-05-13", "source_label": "过期"}))
    result = center.read_view(QUERY + "&source=production")
    assert result["status"] == "unavailable" and "stock" not in result
    assert result["coverage"]["available"] == 0 and "2026-05-13" in result["message"]
    for values in (["2026-05-13"], ["2026-12-11", "2026-12-11"]):
        monkeypatch.setattr(sources, "load", lambda *a, **kw: (
            pd.DataFrame({"date": values, "score": .5}), {"source_end": "2026-12-11"}))
        assert center.read_view(QUERY + "&source=production")["status"] == "unavailable"


@pytest.mark.parametrize("strength", [None, 0., .13])
def test_v2_single_day_keeps_technical_trend_without_inventing_a_model_score(monkeypatch, strength):
    from my_strategy.research_workbench import stock_trend

    day = "2026-12-23"
    monkeypatch.setattr(history, "_market", lambda *_: ([day], {day: 25.46}, day))
    monkeypatch.setattr(history, "_v2", lambda *_: (
        pd.DataFrame(), dict(run_id="base", source_label="V2", source_end="2026-12-22"), {}))
    monkeypatch.setattr(history.latent_api, "_read", lambda *_: {})

    def explain(data, meta, symbol, points, rows, focus):
        assert focus == day and not rows
        fields = dict(trend_status="missing", trend_strength=strength,
                      trend_strength_reason="连续行情不足。" if strength is None else None)
        points[0].update(fields)
        return fields, dict(available=0, expected=1, strength_available=int(strength is not None))

    monkeypatch.setattr(stock_trend, "explain", explain)
    req = history.parse(dict(symbol=SYMBOL, start=day, date=day, source="v2"))
    result = history.read(req)
    assert result["coverage"]["available"] == 0 and result["coverage"]["last"] is None
    if strength is None:
        assert result["status"] == "unavailable" and "stock" not in result
        assert "连续行情不足" in result["message"]
        return
    assert result["status"] == "ready"
    stock = result["stock"]
    assert stock["trend_strength"] == stock["history"][0]["trend_strength"] == strength
    assert stock["date"] == day and stock["history"][0]["missing_kind"] == "outside"
    assert stock["score"] is stock["rank"] is stock["trend"] is stock["trend_weight"] is None
    assert stock["cases"] == stock["structure"] == []
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("target,failed", [("2026-12-22", False), ("2026-12-23", True)])
def test_v2_gap_does_not_report_another_sessions_failed_refresh(monkeypatch, target, failed):
    dates = ["2026-12-22", "2026-12-23"]
    monkeypatch.setattr(history, "_market", lambda *_: (dates, {}, dates[-1]))
    monkeypatch.setattr(history, "_v2", lambda *_: (
        pd.DataFrame([dict(date=dates[0], score=.4)]),
        dict(run_id="base", source_label="V2", source_end=dates[0]), {}))
    monkeypatch.setattr(history.latent_api, "_read", lambda *_: dict(
        request=dict(base="base", target=target), state="failed"))
    req = history.parse(dict(symbol=SYMBOL, start=dates[0], date=dates[-1], source="v2"))
    result = history.read(req)
    assert ("盘后评分失败" in result["coverage"]["reason"]) == failed


def test_v2_boundaries_and_unknown_targets(monkeypatch, tmp_path):
    data = {"run_id": "base", "source_run_id": "model", "model_id": "m", "end": "2026-05-13",
            "as_of": "2026-12-11", "top_n": 8}
    origin = tmp_path / "signals"
    origin.mkdir()
    points = pd.DataFrame({"date": pd.to_datetime(["2026-05-13", "2026-05-14", "2026-12-14"]),
                           "stock": SYMBOL, "rank": 1, "regime": [.2, .4, .6], "target_weight": .12})
    path = origin / "stocks.parquet"
    labels = origin / "labels.parquet"
    points.iloc[:1].to_parquet(path)
    labels.write_bytes(b"label")
    points.iloc[1:2].to_parquet(origin / "extension.parquet")
    points.iloc[2:].to_parquet(origin / "tail.parquet")
    files = {p.name: center.expert_replay._sha(p) for p in (path, labels)}
    frozen = {"start": "2026-05-14", "end": "2026-12-11", "run_id": "v2", "base_run_id": "base"}
    monkeypatch.setattr(refresh.frozen, "load", lambda _: (origin / "extension.parquet", labels, frozen))
    monkeypatch.setattr(daily, "load", lambda *_: (origin / "tail.parquet", labels,
                                                   {"start": "2026-12-14", "end": "2026-12-14", "run_id": "t"}))
    frame, meta, _ = history._v2(SYMBOL, "2026-05-13", "2026-12-14", (tmp_path, data, files))
    assert frame.score.tolist() == [.2, .4, .6] and meta["source_end"] == "2026-12-14"
    assert frame.target.notna().tolist() == [True, False, False]
    assert frame.segment.tolist() == ["development", "frozen", "tail"]
    frozen["base_run_id"] = "other"
    with pytest.raises(ValueError, match="版本"):
        history._v2(SYMBOL, "2026-05-14", "2026-12-11", (tmp_path, data, files))


def test_equal_rag_median_cannot_substitute_other_neighbors(monkeypatch, tmp_path):
    pointer = {"run_id": "v", "round_id": "r", "files": {}, "report_sha256": "sha"}
    monkeypatch.setattr(history.latent_api, "_read", lambda path: pointer)
    monkeypatch.setattr(history.latent_api, "_run_folder", lambda value: tmp_path)
    monkeypatch.setattr(history.expert_replay, "_file", lambda *args: tmp_path)
    monkeypatch.setattr(center, "_verified", lambda *args: tmp_path)
    sample = pd.DataFrame([dict(rag_q50=.1, rag_case_ids="a|b", rag_neighbors=2,
                                mean_similarity=.98, segment="frozen")])
    monkeypatch.setattr(history, "_v2", lambda *args: (sample, {}, {"frozen": tmp_path}))
    monkeypatch.setattr(center, "_examples", lambda path, ids, day: ids.split("|"))
    row = {"rag_case_ids": "a|c", "rag_q50": .1}
    assert not history._context_cases(SYMBOL, "2026-12-11", row, {"round_id": "r"})
    assert "mean_similarity" not in row
    row["rag_case_ids"] = "a|b"
    assert history._context_cases(SYMBOL, "2026-12-11", row, {"round_id": "r"}) == ["a", "b"]


def test_refresh_waits_for_verified_market_and_tail_and_is_idempotent(tmp_path, monkeypatch):
    for module, filename in ((center, "current"), (refresh.frozen, "base"), (daily, "tail")):
        monkeypatch.setattr(module, "CURRENT", tmp_path / filename)
    monkeypatch.setattr(refresh, "QUEUE", tmp_path / "queue")
    monkeypatch.setattr(refresh, "HOME", tmp_path)
    monkeypatch.setattr(refresh.v2_pipeline, "QUEUE", tmp_path / "pipeline")
    monkeypatch.setattr(refresh.expert_retraining, "_read", lambda: {"state": "completed"})
    day = "2026-12-14"
    channel = {"status": "completed", "end": day, "model_id": "model"}
    state = {"enabled": True, "training_enabled": True, "rag_round_enabled": True,
             "rag_replay": {"channels": {"research_best": channel}}}
    monkeypatch.setattr(refresh.evolution, "_state", lambda: state)
    monkeypatch.setattr(refresh.evolution, "_latest_update", lambda: {})
    monkeypatch.setattr(refresh.evolution, "_ready_target", lambda receipt: receipt.get("day"))
    write_json(center.CURRENT, {"run_id": "b", "status": "completed"})
    base = {"base_run_id": "b", "run_id": "frozen", "end": "2026-12-11", "model_id": "model"}
    write_json(refresh.frozen.CURRENT, base)
    assert not refresh._pending()
    monkeypatch.setattr(refresh.evolution, "_latest_update", lambda: {"day": day})
    state["training_enabled"] = False
    assert not refresh._pending()
    state["training_enabled"] = True
    channel["model_id"] = "another-model"
    assert not refresh._pending()
    channel["model_id"] = "model"
    assert refresh._pending() == {"base": "b", "target": day}
    data = {"run_id": "b", "as_of": day, "end": "2026-05-13", "stability": {"end": base["end"]}, "model_id": "model"}
    monkeypatch.setattr(refresh.frozen, "_published", lambda: (data, {}))
    monkeypatch.setattr(refresh.frozen, "load", lambda data: (None, None, base))
    monkeypatch.setattr(refresh.frozen, "run", lambda: pytest.fail("a daily close must not refit"))
    def extend(data, target):
        meta = {"extension_run_id": "frozen", "run_id": "daily", "end": target}
        write_json(daily.CURRENT, meta)
        return meta
    monkeypatch.setattr(daily, "extend", extend)
    with pytest.raises(ValueError):
        refresh.refresh("wrong", day)
    assert refresh.latent_api._read(refresh.QUEUE)["state"] == "failed"
    channel["model_id"] = "changed"
    with pytest.raises(ValueError, match="RAG"):
        refresh.refresh("b", day)
    assert "retry_at" not in refresh.latent_api._read(refresh.QUEUE)
    channel["model_id"] = "model"
    with monkeypatch.context() as patch:
        def pending(*args):
            raise refresh.ReplayPending("等待回放")
        patch.setattr(daily, "extend", pending)
        for attempt in range(1, refresh.MAX_ATTEMPTS + 1):
            with pytest.raises(refresh.ReplayPending):
                refresh.refresh("b", day, attempt=attempt)
            job = refresh.latent_api._read(refresh.QUEUE)
            assert job["attempt"] == attempt and job["state"] == "failed"
            assert ("retry_at" in job) == (attempt < refresh.MAX_ATTEMPTS)
    assert refresh.refresh("b", day)["run_id"] == "daily"
    assert not refresh._pending()
    refresh.recover()
    assert refresh.latent_api._read(refresh.QUEUE)["state"] == "completed"


def test_verified_center_refreshes_its_own_close_during_handover(tmp_path, monkeypatch):
    target = "2026-12-25"
    for module, name in ((center, "center"), (refresh.frozen, "frozen"), (daily, "tail")):
        monkeypatch.setattr(module, "CURRENT", tmp_path / name)
    monkeypatch.setattr(refresh, "HOME", tmp_path)
    monkeypatch.setattr(refresh, "QUEUE", tmp_path / "queue")
    monkeypatch.setattr(refresh.v2_pipeline, "QUEUE", tmp_path / "pipeline")
    state = {"enabled": True, "training_enabled": True, "rag_round_enabled": True,
             "state": "waiting_publication", "rag_round": {"round_id": "new"},
             "candidate_replay": {"round_id": "new", "model_id": "winner", "status": "completed", "target": target}}
    monkeypatch.setattr(refresh.evolution, "_state", lambda: state)
    monkeypatch.setattr(refresh.evolution, "_latest_update", lambda: {})
    monkeypatch.setattr(refresh.evolution, "_ready_target", lambda _: target)
    monkeypatch.setattr(refresh.expert_retraining, "_read", lambda: {"state": "completed"})
    data = {"run_id": "old", "round_id": "round", "model_id": "v2", "as_of": "2026-12-18",
            "end": "2026-05-13", "stability": {"end": "2026-12-11"}}
    base = {"run_id": "f", "base_run_id": "old", "round_id": "round", "model_id": "v2", "end": "2026-12-11"}
    write_json(center.CURRENT, {"run_id": "old", "status": "completed"})
    write_json(refresh.frozen.CURRENT, base)
    write_json(daily.CURRENT, {"extension_run_id": "f", "end": "2026-12-24"})
    monkeypatch.setattr(refresh.frozen, "_published", lambda: (data, {}))
    monkeypatch.setattr(refresh.frozen, "load", lambda view: (None, None, base))
    def extend(view, day):
        assert view == data and day == target
        return {"end": day, "run_id": "extended"}
    monkeypatch.setattr(daily, "extend", extend)
    for phase in ("waiting_publication", "decided"):
        state["state"] = phase
        assert refresh._pending() == {"base": "old", "target": target}
    assert refresh.refresh("old", target)["replay_source"] == "published"
    for key in ("model_id", "round_id", "base_run_id"):
        assert not refresh.replay_source(state, base | {key: "changed"}, target)


def test_v2_candidate_continues_without_replacing_default(tmp_path, monkeypatch):
    base, model, day = "new-center", "new-model", "2026-12-18"
    data = {"run_id": base, "model_id": model, "round_id": "new-round", "as_of": day,
            "end": "2026-05-13", "stability": {"end": "2026-12-11"}}
    for module, filename in ((center, "current"), (refresh.frozen, "base"), (daily, "tail")):
        monkeypatch.setattr(module, "CURRENT", tmp_path / filename)
    monkeypatch.setattr(refresh, "QUEUE", tmp_path / "queue")
    monkeypatch.setattr(refresh, "HOME", tmp_path)
    monkeypatch.setattr(refresh.v2_pipeline, "QUEUE", tmp_path / "pipeline")
    monkeypatch.setattr(refresh.expert_retraining, "_read", lambda: {"state": "completed"})
    monkeypatch.setattr(refresh.frozen, "_published", lambda: (data, {}))
    write_json(center.CURRENT, {"run_id": base, "status": "completed"})
    write_json(refresh.frozen.CURRENT, {"base_run_id": "old-center", "end": day, "model_id": "old-model"})
    write_json(refresh.QUEUE, {"request": {"base": "old-center", "target": day}, "state": "completed"})
    best = {"status": "completed", "end": day, "model_id": "old-model"}
    candidate = {"status": "completed", "model_id": model, "round_id": "new-round", "target": day}
    state = {"enabled": True, "training_enabled": True, "rag_round_enabled": True,
             "rag_replay": {"channels": {"research_best": best}}, "candidate_replay": candidate,
             "rag_round": {"round_id": "new-round", "observed_sessions": 0}}
    monkeypatch.setattr(refresh.evolution, "_state", lambda: state)
    update = {"day": day}
    monkeypatch.setattr(refresh.evolution, "_latest_update", lambda: update)
    monkeypatch.setattr(refresh.evolution, "_ready_target", lambda receipt: receipt.get("day"))
    for field, bad in (("status", "pending"), ("round_id", "old-round"), ("model_id", "old-model"),
                       ("priority_rotation", True), ("target", "2026-12-21"), ("target", None), ("target", "1")):
        with monkeypatch.context() as patch:
            patch.setitem(candidate, field, bad)
            assert not refresh._pending()
    state["rag_round"]["round_id"] = "other"
    assert not refresh._pending()
    state["rag_round"]["round_id"] = "new-round"
    assert refresh._pending() == {"base": base, "target": day}
    manifest = {"run_id": "new-frozen", "base_run_id": base, "model_id": model,
                "round_id": "new-round", "end": "2026-12-11"}
    def freeze():
        write_json(refresh.frozen.CURRENT, manifest)
        return manifest
    def append(view, target):
        assert view == data
        meta = {"run_id": "new-daily", "extension_run_id": "new-frozen", "end": target}
        write_json(daily.CURRENT, meta)
        return meta
    monkeypatch.setattr(refresh.frozen, "run", freeze)
    monkeypatch.setattr(daily, "extend", append)
    assert refresh.refresh(base, day)["end"] == day
    assert not refresh._pending()
    update["day"] = "2026-12-21"
    assert refresh._pending() == {"base": base, "target": "2026-12-21"}
    assert best["model_id"] == "old-model" and state["rag_round"]["observed_sessions"] == 0


def test_resume_legacy_failure_wait_for_retry_and_bound_crashes(tmp_path, monkeypatch):
    request = {"base": "b", "target": "2026-12-16"}
    monkeypatch.setattr(refresh, "QUEUE", tmp_path / "queue")
    monkeypatch.setattr(refresh, "HOME", tmp_path)
    monkeypatch.setattr(refresh, "_pending", lambda: request)
    monkeypatch.setattr(refresh.latent_api, "_process_token", lambda pid: "alive")
    monkeypatch.setattr(refresh.time, "time", lambda: 100)
    starts = []
    def launch(args, **kwargs):
        starts.append(args)
        return type("Worker", (), {"pid": 123})()
    monkeypatch.setattr(refresh.subprocess, "Popen", launch)
    old = {"request": request, "state": "failed", "message": "旧版日期校验失败"}
    write_json(refresh.QUEUE, old)
    refresh.recover()
    refresh.recover()
    assert len(starts) == 1 and starts[0][-2:] == ["--attempt", "1"]
    for status in ({"state": "completed"}, {"attempt": 1}, {"attempt": 1, "retry_at": 101}):
        write_json(refresh.QUEUE, old | status)
        refresh.recover()
    assert len(starts) == 1
    write_json(refresh.QUEUE, old | {"attempt": 1, "retry_at": 99})
    refresh.recover()
    assert starts[1][-2:] == ["--attempt", "2"]
    monkeypatch.setattr(refresh.evolution, "_alive", lambda _: False)
    for _ in range(4):
        refresh.recover()
    job = refresh.latent_api._read(refresh.QUEUE)
    assert len(starts) == refresh.MAX_ATTEMPTS and job["state"] == "failed" and "retry_at" not in job
