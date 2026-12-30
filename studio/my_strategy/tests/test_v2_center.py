import json

import pandas as pd
import pytest

from my_strategy.research_workbench import v2_center as center, v2_pipeline as pipeline
from my_strategy.research_workbench.runner import write_json


@pytest.fixture
def view(monkeypatch, tmp_path):
    monkeypatch.setattr(center, "CURRENT", tmp_path / "current.json")
    monkeypatch.setattr(center.latent_api, "RUNS", tmp_path)
    name = "20261213-001758-123456-20261211-v2-center-abcdef012345"
    folder = tmp_path / name
    (folder / "reports").mkdir(parents=True)
    identity = {"schema": center.SCHEMA, "run_id": name, "round_id": "round", "end": "2026-05-13"}
    report = folder / center.REPORT
    write_json(report, identity | {"status": "ready", "top_n": 5, "source_run_id": "source", "model_id": "id"})
    pointer = identity | {"status": "completed", "report_sha256": center.expert_replay._sha(report), "files": {}}
    write_json(folder / "status.json", pointer)
    write_json(center.CURRENT, pointer)
    return folder, pointer


def test_view_requires_completed_unchanged_summary(view):
    folder, pointer = view
    assert center.read_view()["status"] == "ready"
    write_json(center.CURRENT, pointer | {"round_id": "wrong"})
    assert center.read_view()["status"] == "unavailable"
    write_json(center.CURRENT, pointer)
    write_json(folder / center.REPORT, {"status": "ready"})
    assert center.read_view()["status"] == "unavailable"
    center.CURRENT.unlink()
    assert center.read_view()["status"] == "unavailable"


@pytest.mark.parametrize("query", ["date=2026-01-01", "symbol=../../", "symbol=002156.SZ&date=2026-02-29",
                                  "symbol=002156.SZ&symbol=002436.SZ", "alias=production",
                                  "market_date=2026-02-29", "market_date=2026-12-21&symbol=002156.SZ",
                                  "market_date=2026-12-21&industry=../../"])
def test_read_invalid_inputs(query):
    with pytest.raises(center.latent_api.RouteError) as error:
        center.read_view(query)
    assert error.value.status == 400


def test_market_date_uses_verified_daily_files_and_exact_preceding_session(view, monkeypatch, tmp_path):
    from my_strategy.research_workbench import expert_config, stock_chart_api, stock_score_v2, stock_score_v2_tail

    folder, pointer = view
    path = folder / center.REPORT
    write_json(path, center.latent_api._read(path) | {"as_of": "2026-12-11"})
    pointer["report_sha256"] = center.expert_replay._sha(path)
    write_json(folder / "status.json", pointer)
    write_json(center.CURRENT, pointer)
    sessions = ("2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16")
    monkeypatch.setattr(stock_chart_api, "_calendar", lambda: sessions)
    stocks = ["002156.SZ", "002436.SZ", "000001.SZ"]
    monkeypatch.setattr(stock_chart_api, "_roster_names", lambda: {stocks[0]: "甲"})
    history = tmp_path / "industries.csv"
    pd.DataFrame({"stock": stocks, "source": "test", "version": "1", "industry": "A01",
                  "effective_from": sessions[0], "available_at": [sessions[0], sessions[0], sessions[-1]]}).to_csv(history)
    monkeypatch.setitem(expert_config._ARCHIVE, "classification", history)
    scores = pd.DataFrame({"stock": stocks, "date": pd.Timestamp(sessions[0]), "regime": [.6, .9, .4],
                           "rank": [2, 1, 3], "state": "震荡", "rag_rank": [None, .2, .9],
                           "regime_knn_weight": .4, "regime_multi_weight": .4, "regime_rag_weight": .1,
                           "regime_trend_weight": .1})
    frozen, tail = folder / "frozen.parquet", folder / "tail.parquet"
    scores.to_parquet(frozen)
    scores.assign(date=pd.Timestamp(sessions[1]), regime=[.7, .7, .8], rank=[2, 2, 1]).to_parquet(tail)
    meta = {"start": "2026-05-14", "end": sessions[0], "run_id": "f", "base_run_id": pointer["run_id"]}
    monkeypatch.setattr(stock_score_v2, "load", lambda data: (frozen, None, meta))
    monkeypatch.setattr(stock_score_v2_tail, "load", lambda *_: (tail, None, {
        "start": sessions[1], "end": sessions[1], "run_id": "t"}))
    result = center.read_view("market_date=2026-12-14&industry=A01")
    assert result["status"] == "ready" and result["tail_run_id"] == "t"
    market = result["market"]
    assert market["date"] == sessions[1] and market["segment"] == "tail" and market["eligible"] == 3
    assert market["coverage"] == pytest.approx(2 / 3)
    assert market["top"][0]["stock"] == stocks[2] and market["top"][0]["rank_change"] == 2
    assert [r["stock"] for r in market["industry_top"]] == stocks[:2]
    assert [r["industry_rank"] for r in market["industry_top"]] == [1, 1]
    assert market["industry_top"][0]["score_change"] == pytest.approx(.1)
    assert market["industry_top"][0]["name"] == "甲"
    json.dumps(result, allow_nan=False)
    for date in ("2026-12-13", sessions[2]):
        missing = center.read_view("market_date=" + date)
        assert missing["status"] == "unavailable" and "market" not in missing
    meta["base_run_id"] = "other"
    assert center.read_view("market_date=2026-12-14")["status"] == "unavailable"


def test_stock_query_is_as_of_and_fails_closed_on_label_change(view, monkeypatch):
    root, pointer = view
    folder = root / "signals"
    folder.mkdir()
    monkeypatch.setattr(center, "_structure", lambda symbol, day: [])
    key = "000001.SZ:60:2025-01-08"
    rows = pd.DataFrame({"date": pd.to_datetime(["2026-05-11", "2026-05-13"]),
                         "stock": "002436.SZ", "state": "up", "rank": [6, 2], "regime": [.1, .9],
                         "rag_case_ids": key, "target_weight": [float("nan"), .1]})
    for field in ("knn_v2", "multi_v2", "rag_rank", "rag_q50", "rag_mean_similarity", "trend",
                  "knn_neighbors", "knn_distance", "knn_confidence", "multi_confidence",
                  "regime_knn_weight", "regime_multi_weight", "regime_trend_weight", "regime_rag_weight"):
        rows[field] = .25
    rows.to_parquet(folder / "stocks.parquet")
    labels = pd.DataFrame({"case_id": [key], "end_5": pd.to_datetime(["2025-01-16"]),
                           "ret_5": [.05], "excess_5": [.01]})
    labels.to_parquet(folder / "labels.parquet")
    pointer["files"] = {p.name: center.expert_replay._sha(p) for p in folder.iterdir()}
    write_json(center.CURRENT, pointer)
    write_json(root / "status.json", pointer)
    query = "symbol=002436.SZ&date=2026-05-12"
    stock = center.read_view(query)["stock"]
    assert not stock["selected"] and not stock["target"] and stock["top_n"] == 5
    assert stock["history"] == [{"date": "2026-05-11", "score": .1}]
    assert stock["cases"][0]["similarity"] is None
    json.dumps(stock, allow_nan=False)
    assert center.read_view("symbol=002436.SZ&date=2026-05-10")["status"] == "unavailable"
    labels.assign(end_5=pd.Timestamp("2026-05-11")).to_parquet(folder / "labels.parquet")
    assert center.read_view(query)["status"] == "unavailable"
    with pytest.raises(ValueError, match="成熟"):
        center._examples(folder / "labels.parquet", key, "2026-05-11")


def test_pipeline_resumes_verified_steps_and_never_publishes_partial(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "HOME", tmp_path)
    monkeypatch.setattr(center.rounds, "load", lambda _: {"selection_sha256": "hash"})
    monkeypatch.setattr(center, "read_view", lambda: {})
    monkeypatch.setattr(center, "_completed", lambda task, run, record: ({}, "verified"))
    calls = []

    def second():
        if "interrupted" not in calls:
            calls.append("interrupted")
            raise RuntimeError("stop")
        return "new"

    def publish(round_id, **runs):
        assert runs == {"experts": "ok", "cases": "new"}
        calls.append("published")
        return "result"

    monkeypatch.setattr(center, "publish", publish)
    monkeypatch.setattr(pipeline, "_stages", lambda *_: {"experts": lambda: calls.append("first") or "ok",
                                                        "cases": second})
    with pytest.raises(RuntimeError):
        pipeline.run("round", replay_id="x")
    assert calls == ["first", "interrupted"]
    assert pipeline.run("round", replay_id="x") == "result"
    assert calls == ["first", "interrupted", "published"]


def test_ledger_binds_run_cost_mode_and_signal_clock(view):
    folder, pointer = view
    name = "backtests/oos_1/fixed_0/double/trades.parquet"
    path = folder / name
    path.parent.mkdir(parents=True)
    table = pd.DataFrame([dict(date="2026-05-11", signal_date="2026-05-08", symbol="002156.SZ",
                               action="BUY", price=10., shares=100, fee=5., modeled_slippage_paid=.5, cash_after=0.)])
    table.to_parquet(path)
    run = pointer["run_id"]
    row = dict(mode="fixed_0", cost="double", trades=1, run_id=run, ledgers={name: center.expert_replay._sha(path)})
    data = {"run_id": run, "experiments": [row]}
    query = {"run": [run], "mode": ["fixed_0"], "cost": ["double"]}
    assert center._ledger(data, query)["trades"][0]["fold"] == "oos_1"
    for key in query:
        assert center._ledger(data, query | {key: ["other"]})["status"] == "unavailable"
    table.assign(signal_date="2026-05-11").to_parquet(path)
    with pytest.raises(ValueError, match="校验"):
        center._ledger(data, query)
    row["ledgers"][name] = center.expert_replay._sha(path)
    with pytest.raises(ValueError, match="信号"):
        center._ledger(data, query)


def test_worker_retries_interrupted_once_and_reports_second_failure(tmp_path, monkeypatch):
    request = {"round_id": "r", "model_id": "m"}
    monkeypatch.setattr(center, "CURRENT", tmp_path / "current.json")
    monkeypatch.setattr(pipeline, "HOME", tmp_path)
    monkeypatch.setattr(pipeline, "QUEUE", tmp_path / "queue.json")
    monkeypatch.setattr(pipeline, "pending", lambda: request)
    monkeypatch.setattr(pipeline.evolution, "_alive", lambda _: False)
    monkeypatch.setattr(pipeline.latent_api, "_process_token", lambda _: "token")
    launches = []

    def launch(*args, **kwargs):
        launches.append(args)
        return type("Worker", (), {"pid": 45})()

    monkeypatch.setattr(pipeline.subprocess, "Popen", launch)
    for _ in range(4):
        pipeline.recover()
    assert len(launches) == 2
    assert center.latent_api._read(pipeline.QUEUE)["state"] == "failed"


def test_prior_close_has_first_slot_until_recovered_or_exhausted(tmp_path, monkeypatch):
    from my_strategy.research_workbench import stock_score_refresh as refresh

    monkeypatch.setattr(center, "CURRENT", tmp_path / "current.json")
    monkeypatch.setattr(refresh, "QUEUE", tmp_path / "stock_refresh.json")
    write_json(center.CURRENT, dict(status="completed", run_id="old"))
    request = {"base": "old", "target": "2026-12-25"}
    monkeypatch.setattr(refresh, "_pending", lambda: request)
    assert pipeline._prior_close_pending()
    job = dict(state="failed", attempt=1, request=request)
    write_json(refresh.QUEUE, job | {"retry_at": 123})
    assert pipeline._prior_close_pending()
    write_json(refresh.QUEUE, job)
    assert not pipeline._prior_close_pending()
    write_json(refresh.QUEUE, job | {"state": "completed"})
    assert not pipeline._prior_close_pending()
    monkeypatch.setattr(refresh, "_pending", lambda: {})
    assert not pipeline._prior_close_pending()


def test_new_v2_is_staged_and_previous_pointers_survive_failed_publication(tmp_path, monkeypatch):
    from my_strategy.research_workbench import stock_score_v2 as frozen, stock_score_v2_tail as daily

    stage = tmp_path / "stage"
    request = dict(model_id="winner", round_id="new")
    day = "2026-12-25"
    monkeypatch.setattr(pipeline, "HOME", tmp_path)
    monkeypatch.setattr(pipeline, "pending", lambda: request)
    monkeypatch.setattr(pipeline.evolution, "_latest_update", lambda: {})
    monkeypatch.setattr(pipeline.evolution, "_ready_target", lambda _: day)
    for obj, name in ((center, "center"), (frozen, "frozen"), (daily, "tail")):
        monkeypatch.setattr(obj, "CURRENT", tmp_path / name)
        write_json(obj.CURRENT, {"run_id": "old-" + name, "end": "2026-05-13"})
    before = [obj.CURRENT.read_bytes() for obj in (center, frozen, daily)]
    pointer = dict(run_id="new-center", round_id="new", end="2026-05-20")
    data = dict(request, run_id="new-center", sources={"experts": "ok"})
    base = dict(base_run_id="new-center", run_id="new-frozen", end=day)
    def publish(round_id, *, stage, **runs):
        assert round_id == "new" and runs == data["sources"]
        write_json(stage / center.CURRENT.name, pointer)
        return pointer["run_id"]
    monkeypatch.setattr(center, "publish", publish)
    monkeypatch.setattr(frozen, "_published", lambda stage=None: (data, pointer))
    def fit(*, stage):
        write_json(stage / frozen.CURRENT.name, base)
        return base
    monkeypatch.setattr(frozen, "run", fit)
    monkeypatch.setattr(frozen, "load", lambda *a, **kw: (None, None, base))
    monkeypatch.setattr(daily, "load", lambda *a, **kw: None)
    def fail(path, value):
        if path == center.CURRENT:
            raise OSError("interrupted")
        write_json(path, value)
    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "pending", lambda: {})
        assert pipeline._publish_automatic(request, data["sources"], stage) == ""
    assert [obj.CURRENT.read_bytes() for obj in (center, frozen, daily)] == before
    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "write_json", fail)
        with pytest.raises(OSError, match="interrupted"):
            pipeline._publish_automatic(request, data["sources"], stage)
    assert [obj.CURRENT.read_bytes() for obj in (center, frozen, daily)] == before
    def terminate(path, value):
        if path == center.CURRENT:
            raise KeyboardInterrupt()
        write_json(path, value)
    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "write_json", terminate)
        with pytest.raises(KeyboardInterrupt):
            pipeline._publish_automatic(request, data["sources"], stage)
    assert center.latent_api._read(frozen.CURRENT) == base
    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "pending", lambda: {})
        pipeline.recover()
    assert [obj.CURRENT.read_bytes() for obj in (center, frozen, daily)] == before
    assert pipeline._publish_automatic(request, data["sources"], stage) == "new-center"
    assert center.latent_api._read(center.CURRENT) == pointer
    assert center.latent_api._read(frozen.CURRENT) == base
    assert not center.latent_api._read(daily.CURRENT)


def test_scheduler_only_uses_new_sealed_ready_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(center, "CURRENT", tmp_path / "current.json")
    monkeypatch.setattr(pipeline.expert_retraining, "_read", lambda: {"state": "completed"})
    request = {"round_id": "r", "model_id": "m"}
    live = {"rag_round": {"round_id": "r"}, "candidate_replay": request | {"status": "completed"},
            "state": "waiting_confirmation", "training_enabled": True, "rag_round_enabled": True}
    monkeypatch.setattr(pipeline.evolution, "_state", lambda: live)
    assert pipeline.pending() == request
    live["training_enabled"] = False
    assert not pipeline.pending()
    live["training_enabled"] = True
    write_json(center.CURRENT, {"round_id": "r"})
    assert not pipeline.pending()


@pytest.mark.parametrize("phase", ["waiting_publication", "decided"])
def test_direct_research_waits_for_matching_active_winner_before_refresh(tmp_path, monkeypatch, phase):
    monkeypatch.setattr(center, "CURRENT", tmp_path / "current.json")
    monkeypatch.setattr(pipeline.expert_retraining, "_read", lambda: {"state": "completed"})
    request = {"round_id": "new", "model_id": "best"}
    item = request | {"status": "completed", "direct": True, "package_id": "new-package"}
    state = {"rag_round": {"round_id": "new"}, "candidate_replay": item,
             "state": phase, "training_enabled": True, "rag_round_enabled": True}
    monkeypatch.setattr(pipeline.evolution, "_state", lambda: state)
    actual = {"state": "active", "round_id": "new", "active_package_id": "new-package", "package_id": "new-package"}
    monkeypatch.setattr(pipeline.evolution, "publication_progress",
                        lambda saved: saved | {"direct_release": actual, "state": "decided"})
    assert pipeline.pending() == request
    for key, bad in [("state", "pending"), ("state", "blocked"), ("state", "paused"),
                     ("round_id", "rollback"), ("active_package_id", "other"), ("package_id", "old")]:
        original = actual[key]
        actual[key] = bad
        assert not pipeline.pending()
        actual[key] = original
    write_json(center.CURRENT, {"round_id": "new"})
    assert not pipeline.pending()


def test_zero_rag_can_win_new_paired_round():
    rounds = center.rounds
    study = rounds.study
    search_space = {k: [study.PORTFOLIO_BASELINE[k]] for k in study.PARAMS}
    search_space["blend"] = ["68:0", *study.BLENDS]

    class Replay:
        def __init__(self, mode):
            self.mode = mode

        def summary(self, periods, params, cost):
            assert periods == study.DEVELOPMENT and cost == "double"
            return {"aggregate": {"compounded_return": -params["rag_weight_pct"] / 100}, "folds": {}}

    keys = ("source_run_id", "rag_panel_run_id", "max_fit_end", "source_sha256", "source_config_sha256",
            "scores_sha256", "predictions_sha256", "hybrid_sha256")
    sources = {mode: dict.fromkeys(keys, "a" * 64) | {"mode": mode, "search_space": search_space}
               for mode in ("standard", "supertrend")}
    ranked, _ = rounds._select(Replay("standard"), Replay("supertrend"), sources, trials=1, seed=42,
                               status=lambda *_: None, weights=rounds.AUTO_WEIGHTS)
    assert ranked[0]["params"]["rag_weight_pct"] == 0
    assert all(rounds.expert_full_rag_release.candidate_weight_valid(r) for r in ranked)
    assert set(rounds.ENTRYPOINTS) == {row["entrypoint"] for row in ranked}
