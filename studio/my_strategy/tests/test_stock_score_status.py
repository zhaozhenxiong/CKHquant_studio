"""Stock scoring has independent dates and receipts from the RAG strategy replay."""

import pytest

from my_strategy.research_workbench import data_api, stock_score_refresh as refresh
from my_strategy.research_workbench import stock_score_v2 as frozen, stock_score_v2_tail as daily
from my_strategy.research_workbench.runner import write_json

TARGET = "2026-12-16"
REQUEST = {"base": "current", "target": TARGET}


@pytest.fixture
def scores(tmp_path, monkeypatch):
    for module, filename in ((refresh.v2_center, "center"), (frozen, "frozen"), (daily, "daily")):
        monkeypatch.setattr(module, "CURRENT", tmp_path / filename)
    monkeypatch.setattr(refresh, "QUEUE", tmp_path / "queue")
    data = {"run_id": "current", "model_id": "model", "end": "2026-05-13", "as_of": "2026-12-15",
            "stability": {"end": "2026-12-11"}}
    write_json(refresh.v2_center.CURRENT, data)
    monkeypatch.setattr(frozen, "_published", lambda: (data, {}))
    monkeypatch.setattr(frozen, "_check_sources", lambda *_: None)
    monkeypatch.setattr(frozen, "load", lambda _: (None, None, {"run_id": "extension", "end": "2026-12-11"}))
    monkeypatch.setattr(daily, "load", lambda *_: None)
    monkeypatch.setattr(daily.tape, "_sessions", lambda after, end: [
        d for d in ("2026-12-14", "2026-12-15", TARGET) if after < d <= end])
    monkeypatch.setattr(refresh, "recover", lambda: pytest.fail("status GET attempted to dispatch"))
    return {"enabled": True, "rag_round_enabled": True, "training_enabled": True}


def test_current_failure_uses_verified_development_date_and_retry(scores):
    write_json(frozen.CURRENT, {"base_run_id": "old", "end": TARGET})
    write_json(refresh.QUEUE, {"request": REQUEST, "state": "failed", "attempt": 1,
                               "message": "等待输入", "retry_at": 1800000000})
    before = refresh.QUEUE.read_bytes()
    phase = data_api._stock_score_readiness(TARGET, scores)
    assert phase["date"] == "2026-05-13" and phase["model_id"] == "model"
    assert phase["pending_dates"] == ["2026-12-14", "2026-12-15", TARGET]
    assert phase["status"] == "retrying" and phase["message"] == "等待输入"
    assert phase["attempts"] == 1 and phase["next_retry_at"].endswith("+08:00")
    assert before == refresh.QUEUE.read_bytes()
    paused = data_api._stock_score_readiness(TARGET, scores | {"enabled": False})
    assert paused["status"] == "failed" and "next_retry_at" not in paused


def test_unrelated_model_and_disabled_automation_are_distinct(scores):
    replay = {"channels": {"research_best": {"status": "completed", "model_id": "different", "end": TARGET}}}
    phase = data_api._stock_score_readiness(TARGET, scores | {"rag_replay": replay})
    assert phase["status"] == "blocked" and "不一致" in phase["message"]
    assert data_api._stock_score_readiness(TARGET, scores | {"training_enabled": False})["status"] == "skipped"


def test_matching_candidate_waits_for_own_replay_without_writing(scores, monkeypatch):
    data, _ = frozen._published()
    data["round_id"] = "new-round"
    scores.update(rag_replay={"channels": {"research_best": {
        "status": "completed", "model_id": "old", "end": TARGET}}},
        candidate_replay={"status": "completed", "round_id": "new-round", "model_id": "model", "target": TARGET},
        rag_round={"round_id": "new-round"})
    monkeypatch.setattr(daily.tape, "extend", lambda *_: pytest.fail("GET wrote a replay"))
    phase = data_api._stock_score_readiness(TARGET, scores)
    assert phase["status"] == "waiting" and "独立" in phase["message"]
    assert phase["model_id"] == "model" and not refresh.QUEUE.exists()


def test_published_v2_remains_independent_when_the_next_candidate_is_selected(scores):
    data, _ = frozen._published()
    data["round_id"] = "published"
    write_json(frozen.CURRENT, {"base_run_id": "current"})
    scores.update(rag_round={"round_id": "next"},
                  rag_replay={"channels": {"research_best": {
                      "status": "completed", "model_id": "other", "end": TARGET}}})
    phase = data_api._stock_score_readiness(TARGET, scores)
    assert phase["status"] == "waiting" and "独立" in phase["message"]
    assert phase["date"] == "2026-12-11" and not refresh.QUEUE.exists()


def test_completed_receipt_is_not_coverage_and_old_failure_is_ignored(scores, monkeypatch):
    write_json(frozen.CURRENT, {"base_run_id": "current"})
    write_json(refresh.QUEUE, {"request": REQUEST, "state": "completed", "end": TARGET})
    phase = data_api._stock_score_readiness(TARGET, scores)
    assert phase["date"] == "2026-12-11" and phase["status"] == "blocked"
    write_json(refresh.QUEUE, {"request": REQUEST | {"target": "2026-12-15"}, "state": "failed", "message": "旧故障"})
    phase = data_api._stock_score_readiness(TARGET, scores)
    assert phase["status"] == "waiting" and "旧故障" not in phase["message"]
    monkeypatch.setattr(daily, "load", lambda *_: (None, None, {"end": TARGET}))
    phase = data_api._stock_score_readiness(TARGET, scores)
    assert phase["date"] == TARGET and not phase["pending_dates"] and phase["status"] == "completed"


def test_interruption_and_source_failure_are_visible(scores, monkeypatch):
    from my_strategy.research_workbench import market_quotes

    write_json(frozen.CURRENT, {"base_run_id": "current"})
    write_json(refresh.QUEUE, {"request": REQUEST, "state": "running", "attempt": 1})
    assert data_api._stock_score_readiness(TARGET, scores)["status"] == "interrupted"
    monkeypatch.setattr(refresh.evolution, "_alive", lambda _: True)
    assert data_api._stock_score_readiness(TARGET, scores)["status"] == "running"

    def corrupt(*_):
        raise ValueError("损坏")

    monkeypatch.setattr(daily, "load", corrupt)
    monkeypatch.setattr(market_quotes, "snapshot", lambda: {})
    monkeypatch.setattr(refresh.evolution, "_state", lambda: scores)
    monkeypatch.setattr(refresh.expert_retraining, "_read", lambda: {})
    assert data_api._automation_readiness(TARGET)["stock_score"]["status"] == "unavailable"
