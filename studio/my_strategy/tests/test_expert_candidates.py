from datetime import date
import json

import pandas as pd
import pytest

from my_strategy.research_workbench import expert_api, expert_candidates, expert_personal_replay, expert_replay, latent_api
from my_strategy.tests.test_research_workbench_expert_replay import archive


def _aligned_scores(runs):
    for path in (runs / "expert/backtests").glob("oos_*/fusion_predictions.parquet"):
        frame = pd.read_parquet(path)
        frame["q50"] = frame["score"]
        frame["q10"] = frame["score"] - 0.2
        frame["q90"] = frame["score"] + 0.2
        frame.to_parquet(path, index=False)


def _spec(base, **changes):
    return {
        **base, "scope": "watchlist", "symbols": [], "model_id": "test-model",
        "model_version": "unified-test-version", "plan_next": True,
        "candidate_of": "parent-view", "end": "2025-03-05", **changes,
    }


def _parent(runs, base, **changes):
    spec = _spec(base, **changes)
    expert_replay.run(run_id="parent-view", spec={**spec, "plan_next": False, "candidate_of": None})
    return {**spec, "parent_binding": expert_candidates.bind_parent(runs / "parent-view")}


def test_full_pool_plan_next_projects_pending_orders_without_fills(archive, monkeypatch):
    runs, base = archive
    monkeypatch.setattr(expert_api, "RUNS", runs)
    _aligned_scores(runs)
    spec = _parent(runs, base)
    output = expert_replay.run(run_id="candidate-view", spec=spec)
    report = json.loads(output.read_text(encoding="utf-8"))
    root = runs / "candidate-view"
    pending = pd.read_parquet(root / "backtests/custom/full_pool_pending.parquet")
    assert report["source"]["plan_next"] is True
    assert report["source"]["candidate_of"] == "parent-view"
    assert pending["filled_shares"].fillna(0).eq(0).all()
    assert pending["execution_price"].isna().all()

    payload = expert_candidates.read_replay(root)
    assert payload["status"] == "research_only"
    assert payload["evidence_mode"] == "research_observation"
    assert payload["score_basis"] == "walk_forward_replay"
    assert payload["freshness"] == "stale"
    assert payload["model_version"] == "unified-test-version"
    assert payload["parent_binding"] == spec["parent_binding"]
    assert payload["signal_date"] == "2025-03-05"
    assert payload["trade_date"] > payload["signal_date"]
    responses = []

    class Handler:
        def _json(self, status, body):
            responses.append((status, body))

    route = "/api/expert/replays/candidate-view"
    assert expert_api.handle_get(Handler(), route)
    status, candidate_report = responses.pop()
    assert status == 200
    assert candidate_report["portfolio_context"] == {
        "status": "verified", "parent_run_id": "parent-view",
        "signal_date": payload["signal_date"], "trade_date": payload["trade_date"],
    }
    assert [row["stock"] for row in payload["candidates"]] == ["000001.SZ"], [
        {key: row.get(key) for key in ("stock", "side", "status", "requested_shares", "reason", "score")}
        for row in payload["orders"]
    ]
    assert payload["candidates"][0]["requested_shares"] > 0
    assert all(row["execution_price"] is None for row in payload["orders"])
    assert (root / "backtests/custom/candidates.csv").is_file()
    assert expert_personal_replay.authorized_download(report, "custom--candidates.csv") == "backtests/custom/candidates.csv"
    assert expert_personal_replay.authorized_download(report, "expert_candidates.json") == "reports/expert_candidates.json"

    parent_path = runs / "parent-view/backtests/custom/full_pool_predictions.parquet"
    saved = parent_path.read_bytes()
    parent_path.write_bytes(saved + b"changed")
    with pytest.raises(ValueError, match="期末评分"):
        expert_candidates.read_replay(root)
    assert expert_api.handle_get(Handler(), route)
    status, candidate_report = responses.pop()
    assert status == 200
    assert candidate_report["portfolio_context"]["status"] == "unavailable"
    assert "parent_run_id" not in candidate_report["portfolio_context"]
    parent_path.write_bytes(saved)
    with (root / "backtests/custom/candidates.csv").open("a", encoding="utf-8") as file:
        file.write("tampered\n")
    with pytest.raises(ValueError, match="哈希"):
        expert_candidates.read_replay(root)


def test_empty_candidate_list_and_missing_next_session_are_explicit(archive, monkeypatch):
    runs, base = archive
    _aligned_scores(runs)
    spec = _parent(runs, base, initial_cash=1)
    output = expert_replay.run(run_id="empty-candidates", spec=spec)
    report = json.loads(output.read_text(encoding="utf-8"))
    payload = expert_candidates.read_replay(runs / "empty-candidates")
    assert payload["candidates"] == []
    assert "未形成有效买入预申报" in payload["empty_reason"]
    assert pd.read_parquet(runs / "empty-candidates/backtests/custom/candidates.parquet").empty
    assert expert_personal_replay.authorized_download(report, "custom--candidates.parquet")

    monkeypatch.setattr(expert_personal_replay, "_next_session", lambda *_args, **_kwargs: None)
    with pytest.raises(ValueError, match="下一交易日"):
        expert_replay.replay_identity(spec)


def test_next_session_uses_verified_forward_calendar(tmp_path, monkeypatch):
    calendar = tmp_path / "calendar_20261231.csv"
    calendar.write_text(
        "date,is_trading_day\n2026-11-20,1\n2026-11-21,0\n2026-11-22,0\n2026-11-23,1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(expert_personal_replay.latent_api, "PAPER_CALENDAR", calendar)
    monkeypatch.setattr(expert_personal_replay.forward, "CALENDAR", tmp_path / "missing.csv")

    assert expert_personal_replay._next_session(date(2026, 11, 20)) == "2026-11-23"
    assert expert_replay._next_session(pd.Timestamp("2026-11-20")) == "2026-11-23"
    monkeypatch.setattr(expert_replay.latent_api, "_calendar_path", lambda: tmp_path / "missing.csv")
    assert expert_replay._next_session(pd.Timestamp("2026-11-20")) is None


def test_hybrid_observation_keeps_rank_and_each_model_quantiles():
    day, trade = "2025-03-06", "2025-03-07"
    stocks = ["000001.SZ", "600000.SH"]
    pending = pd.DataFrame({
        "stock": stocks, "signal_date": day, "date": trade, "status": "pending", "side": "BUY",
        "requested_shares": 100, "filled_shares": None, "execution_price": None, "fee": None,
    })
    predictions = pd.DataFrame({
        "stock": stocks, "date": day, "score": [.75, .9], "knn_q10": [-.05, -.1], "knn_q50": [.2, .1],
        "knn_q90": [.4, .3], "multimodal_q10": [None, -.1], "multimodal_q50": [None, .15],
        "multimodal_q90": [None, .3], "effective_knn_weight": [1., .6],
        "effective_multimodal_weight": [0., .4], "fallback_reason": ["multimodal_unavailable", ""],
    })
    orders, candidates = expert_candidates._orders(pending, predictions, day, trade, True)
    assert candidates["stock"].tolist() == stocks[::-1] and candidates["rank"].tolist() == [1, 2]
    assert orders[["q50", "filled_shares", "fee"]].isna().all(axis=None)
    assert candidates["knn_q50"].tolist() == [.1, .2]
    assert candidates["fallback_reason"].tolist() == ["", "multimodal_unavailable"]
    with pytest.raises(ValueError, match="成交"):
        expert_candidates._orders(pending.assign(fee=1.), predictions, day, trade, True)
    pool = predictions.assign(date=pd.Timestamp(day))
    reference = expert_personal_replay._rank(pool, "600001.SH", pd.Timestamp(day), .99, hybrid=True)
    assert reference["rank"] is None and reference["rank_basis"] == "unavailable"


@pytest.mark.parametrize(("run_id", "signal_date", "trade_date", "orders", "buys"), [
    ("20261130-pending-verify-c", "2026-11-23", "2026-11-24", 20, 10),
    ("20261130-pending-verify", "2026-11-26", "2026-11-27", 0, 0),
])
def test_real_cli_observations_read_sealed_pending_and_empty(run_id, signal_date, trade_date, orders, buys, monkeypatch):
    folder = latent_api.RUNS / run_id
    report = folder / f"reports/{expert_replay.REPORT}"
    if not report.is_file():
        pytest.skip("requires the local CLI archive")
    monkeypatch.setattr(expert_api, "RUNS", latent_api.RUNS)

    class Handler:
        def _json(self, status, body):
            self.status, self.body = status, body

    before = report.read_bytes()
    handler = Handler()
    assert expert_api.handle_get(handler, f"/api/expert/replays/{run_id}/candidates")
    result = handler.body
    assert handler.status == 200 and result["status"] == "research_only"
    assert (result["signal_date"], result["trade_date"], result["freshness"]) == (signal_date, trade_date, "stale")
    assert len(result["orders"]) == orders and len(result["candidates"]) == buys
    assert result["score_semantics"] == "rank_blend"
    assert all(row["filled_shares"] is row["execution_price"] is row["fee"] is row["q50"] is None
               for row in result["orders"])
    assert report.read_bytes() == before
