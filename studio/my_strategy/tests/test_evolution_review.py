import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import evolution_review as review


@pytest.mark.parametrize("problem", [None, "wrong_close", "different_package", "late", "stale_account",
                                     "unrelated_event", "unlinked", "unsigned", "naive", "utc_stale"])
def test_weekend_activation_only_for_the_verified_friday(monkeypatch, problem):
    from my_strategy.research_workbench import data_update
    from my_strategy.model_registry.direct_policy import POLICY

    day = "2026-12-25"
    monkeypatch.setattr(data_update, "trading_sessions", lambda: pd.to_datetime([day, "2026-12-28"]))
    production = dict(package_id="winner", evaluation_id="receipt", revision=4,
                      evidence_level="development", run_id="round")
    research = dict(package_id="winner", evaluation_id="study", revision=7)
    stamp = "2026-12-26T11:17:43+08:00"
    preflight = dict(day=day, package_id="winner", model_id="m1")
    publish = dict(production, channel="production", action="activated", created_at=stamp, event_id=9,
                   details=dict(policy_version=POLICY, preflight=preflight, round_id="round"))
    select = dict(research, channel="research_best", action="selected", created_at=stamp, event_id=8,
                  details=dict(policy_version=POLICY))
    account = dict(package_id="winner", model_id="m1", as_of=day, lifecycle_revision=4, status="ready")
    context = dict(production=production, research_best=research, events=[publish, select])
    if problem == "wrong_close":
        preflight["day"] = "2026-12-24"
    elif problem == "different_package":
        select["package_id"] = "alternative"
    elif problem == "late":
        publish["created_at"] = "2026-12-28T09:30:00+08:00"
    elif problem == "stale_account":
        account["lifecycle_revision"] -= 1
    elif problem == "unrelated_event":
        context["events"].append(dict(select, event_id=5))
    elif problem == "unlinked":
        select["event_id"] -= 1
    elif problem == "unsigned":
        publish["evaluation_id"] = "unknown"
    elif problem == "naive":
        publish["created_at"] = "2026-12-25T16:00:00"
    elif problem == "utc_stale":
        publish["created_at"] = select["created_at"] = "2026-12-25T16:01:00Z"
        account["lifecycle_revision"] -= 1
    if problem:
        with pytest.raises(ValueError):
            review._verify_late_events(context, day, account)
    else:
        review._verify_late_events(context, day, account)
        publish["created_at"] = select["created_at"] = "2026-12-25T16:01:00Z"
        review._verify_late_events(context, day, account)


def _fixture(tmp_path, monkeypatch):
    dates = pd.bdate_range("2025-01-01", periods=140)
    windows = {}
    rows = []
    for entry, gain in (("joint", .001), ("single", .0002)):
        candidate = {"entrypoint": entry, "development_artifacts": [], "mode": "standard",
                     "development_folds": {}, "params": {"top_n": 5},
                     "trials": [{"params": {"top_n": 8}, "development_net_return": .25, "mode": "standard"}]}
        for fold, window in zip(("oos_1", "oos_2"), (dates[:70], dates[70:])):
            path = tmp_path / "backtests" / fold / ("candidate-" + entry) / "double/daily.parquet"
            path.parent.mkdir(parents=True)
            returns = np.array([0.] + [gain] * 69)
            frame = pd.DataFrame({"date": window, "net_return": returns, "turnover": .15,
                                  "benchmark": 1 + np.arange(70) / 1e4})
            frame.to_parquet(path)
            candidate["development_artifacts"].append({"path": path.relative_to(tmp_path).as_posix(),
                                                        "sha256": review.expert_replay._sha(path)})
            candidate["development_folds"][fold] = {"total_return": (1 + gain) ** 69 - 1, "benchmark_return": .0069}
            windows[fold] = {"sessions": 70, "start": str(window[0].date()), "end": str(window[-1].date())}
        candidate["development_net_return"] = (1 + gain) ** 138 - 1
        rows.append(candidate)
    record = {"run_id": "frozen", "request": {"as_of_date": "2025-12-01", "standard_run_id": "old"},
              "development": {"windows": windows, "candidates": rows}, "comparison_cost": "double",
              "selected": rows[0]}
    monkeypatch.setattr(review.rounds, "load", lambda _: record)
    monkeypatch.setattr(review.latent_api, "_run_folder", lambda _: tmp_path)
    monkeypatch.setattr(review.expert_joint_evolution, "_state", lambda: {
        "rag_round": {"round_id": "frozen", "observed_sessions": 2, "confirmation_sessions": 20},
        "candidate_replay": {"round_id": "unrelated", "model_id": "wrong"}})
    monkeypatch.setattr(review.expert_retraining, "status", lambda: {
        "state": "completed", "source_pair": {"standard_run_id": "new"}})
    monkeypatch.setattr(review.strategy_lifecycle, "context", lambda: {"events": []})
    return record


def test_review_reads_only_verified_development_and_does_not_reselect(tmp_path, monkeypatch):
    record = _fixture(tmp_path, monkeypatch)
    result = review.build("2025-12-01")
    json.dumps(result, allow_nan=False)
    assert result["status"] == "ready" and result["shadow_only"] and result["training"]["queued"]
    assert result["confirmation"]["observed_sessions"] == 2
    assert result["ranking"][0]["selected"] and result["ranking"][0]["neighbors"] == 1
    assert result["ranking"][0]["calmar"] is None
    assert result["models"][0]["model_id"] is None
    assert [row["sessions"] for row in result["rolling"]] == [5, 20, 60]
    assert result["rolling"][0]["candidate"] == pytest.approx(1.001**5 - 1)
    assert result["rolling"][0]["baseline"] == pytest.approx(1.0069 / 1.0064 - 1)
    assert record["selected"]["entrypoint"] == "joint"


@pytest.mark.parametrize("problem", ["future", "third_fold", "cost", "sha", "net"])
def test_inconsistent_evidence_withholds_entire_ranking(tmp_path, monkeypatch, problem):
    record = _fixture(tmp_path, monkeypatch)
    if problem == "future":
        record["request"]["as_of_date"] = "2026-01-01"
    elif problem == "third_fold":
        record["development"]["windows"]["oos_3"] = {}
    elif problem == "cost":
        record["comparison_cost"] = "normal"
    elif problem == "net":
        record["selected"]["development_net_return"] = .8
    else:
        record["selected"]["development_artifacts"][0]["sha256"] = "bad"
    result = review.build("2025-12-01")
    assert result["status"] == "unavailable" and result["ranking"] == []


def test_invalid_day_fails_before_reading_any_record():
    with pytest.raises(ValueError):
        review.build("2025-02-29")


def test_native_comparison_requires_sealed_matching_package_and_both_ledgers(tmp_path, monkeypatch):
    record = _fixture(tmp_path, monkeypatch)
    model = {"package_id": "production", "revision": 4, "manifest": {"legacy_release": {"model_id": "legacy"}}}
    day = record["request"]["as_of_date"]
    assert review._comparable(record, model, day)["status"] == "unavailable"
    record["incumbent"] = {"model_id": "legacy", "strategy_package_id": "production", "strategy_revision": 4,
                           "params": {"top_n": 5}, "portfolio": {"top_n": 5}}
    current, prior = record["development"]["candidates"]
    prior.update(entrypoint="native", model_id="legacy", package_id="production", revision=4,
                 portfolio={"top_n": 5}, status="verified")
    record["development"].update(candidates=[current], production=prior)
    for candidate, original in ((current, "joint"), (prior, "single")):
        receipts = candidate["development_artifacts"] = []
        for fold in review._FOLDS:
            folder = tmp_path / "backtests" / fold
            source = folder / ("candidate-" + original) / "double/daily.parquet"
            target = folder / ("candidate-" + candidate["entrypoint"]) / "double"
            target.mkdir(parents=True, exist_ok=True)
            for name in review.evolution_guard._TABLES:
                path = target / (name + ".parquet")
                if not path.exists():
                    path.write_bytes(source.read_bytes())
                receipts.append({"path": path.relative_to(tmp_path).as_posix(), "sha256": review.expert_replay._sha(path)})
    comparison = review._comparable(record, model, day)
    assert comparison["sessions"] == 140 and comparison["net_return"] == pytest.approx(prior["development_net_return"])
    assert review._comparable(record, model | {"revision": 5}, day)["status"] == "incomparable"
    current["matches_incumbent"] = True
    with pytest.raises(ValueError, match="同一原生生产配方"):
        review._comparable(record, model, day)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="执行证据"):
        review._comparable(record, model, day)


def test_v2_review_preserves_the_full_search_score_instead_of_reranking_finalists(tmp_path, monkeypatch):
    record = _fixture(tmp_path, monkeypatch)
    record["selection_policy"] = review.rounds.promotion.freeze()
    for i, candidate in enumerate(record["development"]["candidates"]):
        candidate.update(selection_score=70.25 + i, matches_incumbent=bool(i),
                         selection_metrics={"stability": .8, "neighbors": 5})
    data = review._review(record, record["request"]["as_of_date"])
    assert [row["score"] for row in data["ranking"]] == [70.25, 71.25]
    assert data["ranking"][0]["selected"]
    assert "全部去重试验" in data["method"]


def test_priority_nomination_has_no_search_trials_or_competitive_rank(tmp_path, monkeypatch):
    record = _fixture(tmp_path, monkeypatch)
    nomination = record["selected"]
    nomination.pop("trials")
    nomination["entrypoint"] = "rotation"
    record["priority_rotation"] = {"mode": "reb_band_00_05"}
    record["selection_policy"] = review.rounds.promotion.freeze()
    record["development"]["candidates"] = [nomination]
    for item in nomination["development_artifacts"]:
        source = tmp_path / item["path"]
        item["path"] = item["path"].replace("candidate-joint", "candidate-rotation")
        target = tmp_path / item["path"]
        target.parent.mkdir(parents=True)
        target.write_bytes(source.read_bytes())
    data = review._review(record, record["request"]["as_of_date"])
    assert data["ranking"][0]["score"] is None and "单一指定配方" in data["method"]
