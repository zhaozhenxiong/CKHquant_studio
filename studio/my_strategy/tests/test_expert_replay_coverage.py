import json
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.core.run_context import stable_hash
from my_strategy.model_registry import expert_fallback
from my_strategy.research_workbench import expert_api, expert_historical_manifest, expert_replay
from my_strategy.research_workbench import expert_replay_coverage as coverage
from my_strategy.research_workbench import expert_trend_results
from my_strategy.research_workbench.expert_personal_replay import _supertrend_scores
from my_strategy.research_workbench.runner import write_json


def test_replay_preflight_and_submission_share_the_calendar_guard(monkeypatch):
    calendar = pd.bdate_range("2025-01-01", "2025-01-15")
    monkeypatch.setattr(coverage.data_update, "trading_sessions", lambda: calendar)
    spec = {"start": "2025-01-02", "end": "2025-01-10", "source_run_id": "old-research", "model_version": "a" * 64,
            "release": {"replay_mode": expert_historical_manifest.MODE,
                        "historical_sessions": [d.date().isoformat() for d in calendar[3:]]}}
    body = {"start": spec["start"], "end": spec["end"], "symbols": []}
    monkeypatch.setattr(expert_api, "_json_body", lambda *_args, **_kwargs: body)
    monkeypatch.setattr(expert_api, "_current_replay_spec", lambda *_args, **_kwargs: spec)
    responses = []
    handler = SimpleNamespace(_json=lambda status, payload: responses.append((status, payload)))
    assert expert_api.handle_post(handler, "/api/expert/replay-preflight")
    assert expert_api.handle_post(handler, "/api/expert/portfolio-replays")
    assert [status for status, _ in responses] == [200, 422]
    preview = responses[0][1]
    assert responses[1][1] == preview
    assert preview["code"] == "before_model_coverage"
    assert preview["uncovered"]["sessions"] == 2
    assert preview["effective"] is None
    assert preview["suggestion"] == {"start": "2025-01-06", "end": "2025-01-10", "sessions": 5}
    assert coverage.describe(spec | {"start": "2025-01-04"})["effective"] == preview["suggestion"]
    assert coverage.describe(spec | {"start": "2025-01-04", "end": "2025-01-05"})["code"] == "no_trading_sessions"
    spec["release"]["historical_sessions"].remove("2025-01-08")
    gap = coverage.describe(spec | {"start": "2025-01-06"})
    assert gap["code"] == "model_coverage_gap" and gap["suggestion"] is None


@pytest.mark.parametrize("conditioned", [False, True])
def test_historical_score_manifest_checks_labels_and_sealed_predictions(tmp_path, conditioned):
    def record(relative, payload):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    arm = expert_historical_manifest.ARM
    relative = f"backtests/oos_1/{arm}_predictions.parquet"
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    rows = pd.DataFrame({"date": pd.to_datetime(["2025-01-02", "2025-01-03"]), "stock": "000001.SZ",
                         "score": [0.81, float("nan")]})
    rows.to_parquet(path, index=False)
    hashes = {relative: {"sha256": expert_replay._sha(path), "size_bytes": path.stat().st_size}}
    fold = {"period": "oos_1", "evaluation_start": "2025-01-02", "evaluation_end": "2025-01-03",
            "train": {"last_label_end": "2024-12-20"}, "calibration": {"last_label_end": "2024-12-31"},
            "arms": {arm: {"execution": {"normal": {}, "double": {}}}}}
    report = {"run": {"run_id": tmp_path.name}, "training_engine": arm, "decision": {"state": "research_only"},
              "prediction_key": "predictions", "prediction_evidence_sha256": stable_hash(hashes), "folds": [fold]}
    scope = {"trend_training": {"atr_period": 14, "multiplier": 3.0, "knn_weight_pct": 68}} if conditioned else {}
    report.update(scope)
    record("config/study.json", {"prediction_key": "predictions", **scope})
    record("prediction_evidence.json", {"prediction_key": "predictions", "files": hashes})
    serialized_fold = fold | {"evaluation_start": pd.Timestamp(fold["evaluation_start"]),
                              "evaluation_end": pd.Timestamp(fold["evaluation_end"])}
    report_path = tmp_path / f"reports/{expert_replay.SOURCE_REPORT}"
    write_json(report_path, report | {"folds": [serialized_fold]})
    archived_report = json.loads(report_path.read_text(encoding="utf-8"))
    found = expert_historical_manifest.read_manifest(tmp_path, archived_report)
    assert found["historical_sessions"] == (["2025-01-02", "2025-01-03"] if conditioned else ["2025-01-02"])
    if conditioned:
        with pytest.raises(ValueError, match="封存参数"):
            expert_historical_manifest.read_manifest(tmp_path, report | {"trend_training": None})
    expert_historical_manifest.seal(tmp_path)
    assert expert_historical_manifest.read_manifest(tmp_path, archived_report) == found
    with pytest.raises(ValueError, match="标签时点"):
        invalid = fold | {"calibration": {"last_label_end": "2025-01-02"}}
        expert_historical_manifest.read_manifest(tmp_path, report | {"folds": [invalid]})
    rows.assign(score=0.3).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="封存哈希"):
        expert_historical_manifest.read_manifest(tmp_path, report)


def test_supertrend_preserves_scores_only_for_matching_rising_stock_days():
    keys = pd.DataFrame({"date": pd.to_datetime(["2025-01-02"] * 4),
                         "stock": ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"]})
    prices = keys.assign(st_direction=[1, -1, float("nan"), -1])
    scores = keys.assign(score=[0.44, 0.94, 0.99, float("nan")])
    filtered = _supertrend_scores(prices, scores)
    assert filtered["score"].dropna().tolist() == [0.44]
    assert filtered["supertrend_excluded"].tolist() == [False, True, True, False]
    with pytest.raises(ValueError, match="同一股票日"):
        _supertrend_scores(prices.iloc[::-1], scores)


def test_historical_replay_restores_the_training_roster_from_an_enclosing_freeze(tmp_path):
    path = tmp_path / "roster.parquet"
    pd.DataFrame({"stock": ["000001.SZ", "000002.SZ", "000003.SZ"],
                  "list_date": pd.to_datetime(["2024-01-01", "2025-06-10", "2024-05-01"]),
                  "delist_date": pd.to_datetime([None, None, "2024-12-31"])}).to_parquet(path)
    expected = ["000001.SZ", "000003.SZ"]
    inputs = SimpleNamespace(files={"roster.parquet": path}, config={"stock_cap": len(expected)},
                             identity={"frozen_roster_window": {"start": "2024-01-02", "end": "2025-06-06",
                                                                "stocks_sha256": stable_hash(expected)}})
    assert list(expert_replay._roster(inputs).index) == expected
    inputs.identity["frozen_roster_window"]["stocks_sha256"] = stable_hash(["000002.SZ", "000003.SZ"])
    with pytest.raises(ValueError, match="区间名录"):
        expert_replay._roster(inputs)


def test_related_trend_results_require_completed_run_and_exact_version(tmp_path, monkeypatch):
    monkeypatch.setattr(expert_trend_results.latent_api, "RUNS", tmp_path)
    for day, status, version in (("01", "completed", "a"), ("02", "failed", "a"), ("03", "completed", "b")):
        run_id = f"202612{day}-190000-000000-20260606-expert-trend-comparison-test"
        root = tmp_path / run_id
        write_json(root / "status.json", {"status": status})
        write_json(root / expert_trend_results.REPORT, {
            "run": {"run_id": run_id}, "sources": {"conditioned": {"source_run_id": "training", "model_version": version}},
            "effective": {"start": "2025-03-03"}, "costs": {"normal": {"combined": {}, "paired": {}}},
        })
    found, = expert_trend_results.related("training", "a")
    assert found["run_id"].startswith("20261201")


def test_conditioned_archive_cannot_be_sealed_as_production_fallback(tmp_path):
    write_json(tmp_path / "config/study.json", {
        "training_engine": expert_fallback.HYBRID_ENGINE, "model_spec": {"pool": "full"},
        "trend_training": {"atr_period": 14, "multiplier": 3.0, "knn_weight_pct": 68},
    })
    write_json(tmp_path / expert_fallback.STANDARD_REPORT, {"trend_training": True})
    with pytest.raises(ValueError, match="独立前瞻"):
        expert_fallback.write_manifest(tmp_path)
