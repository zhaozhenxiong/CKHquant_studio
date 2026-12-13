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
                                  "symbol=002156.SZ&symbol=002436.SZ", "alias=production"])
def test_read_invalid_inputs(query):
    with pytest.raises(center.latent_api.RouteError) as error:
        center.read_view(query)
    assert error.value.status == 400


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
