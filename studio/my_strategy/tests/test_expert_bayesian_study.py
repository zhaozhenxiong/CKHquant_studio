import json
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.latent_quant.execution import Strategy
from my_strategy.research_workbench import expert_bayesian_study as study


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def historical_study(tmp_path, monkeypatch):
    strategy = Strategy(selection_mode="cross_sectional_rank", min_score=None)

    def archive(spec):
        periods = (*study.DEVELOPMENT, *study.CONFIRMATION)
        identity = {
            "trials": spec["trials"], "seed": 42, "pilot_trials": spec.get("pilot_trials", 0),
            "score_tapes": {period: {"end": "2026-11-20"} for period in periods},
            "source_inputs": {}, "search_space": {name: list(values) for name, values in study.SEARCH_SPACE.items()},
            "source_run_id": spec["source_run_id"],
        }
        return SimpleNamespace(strategy=strategy, identity=identity)

    def tapes(_archive, periods):
        return {period: period for period in periods}

    def evaluate(_archive, _tape, period, params, cost, run_id, _market, ledger=None):
        root = tmp_path / run_id
        if period in study.CONFIRMATION:
            journal = _read(root / study.JOURNAL)
            assert len(journal["trials"]) == journal["search_identity"]["trials"]
            assert params in (journal["selected"]["params"], study._params(strategy))
        score = (params["top_n"] / 100 - params["max_industry_weight"] / 100)
        result = {"total_return": score if cost == "double" else score + 0.03, "benchmark_return": 0.02,
                  "max_drawdown": -params["max_weight"], "mean_daily_turnover": 0.1,
                  "sessions": 10, "trade_count": 4}
        if ledger is not None:
            ledger.mkdir(parents=True, exist_ok=True)
            file = ledger / "daily.parquet"
            pd.DataFrame({"value": [score]}).to_parquet(file)
            result["ledgers_sha256"] = {file.name: study.expert_replay._sha(file)}
        return result

    def run_directory(name):
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        return folder

    monkeypatch.setattr(study, "_source", archive)
    monkeypatch.setattr(study, "_tapes", tapes)
    monkeypatch.setattr(study, "_simulate", evaluate)
    monkeypatch.setattr(study, "artifact_run_dir", run_directory)
    monkeypatch.setattr(study, "create_run_context",
                        lambda **kwargs: SimpleNamespace(to_dict=lambda: {"run_id": kwargs["run_id"]}))
    return tmp_path


def test_seeded_tpe_resumes_from_pilot_without_changing_the_trial_schedule(historical_study):
    spec = {"source_run_id": "frozen-hybrid", "trials": 10, "pilot_trials": 7}
    root = historical_study / "resumed"
    assert study.run(run_id="resumed", spec=spec) is None
    pause = _read(root / "status.json")
    assert (pause["status"], pause["progress"]) == ("paused", {"completed": 7, "total": 10})
    checkpoint = _read(root / study.JOURNAL)
    assert checkpoint["selected"] is None and checkpoint["settled"] == {}
    assert not (root / study.REPORT).exists()

    resumed = _read(study.run(run_id="resumed", spec=spec))
    fresh = _read(study.run(run_id="fresh", spec=spec | {"pilot_trials": 0}))
    assert resumed["trials"] == fresh["trials"]
    assert len({study._key(row["params"]) for row in resumed["trials"]}) == 10
    assert resumed["trials"][0]["params"] == {"rebalance_days": 5, "top_n": 10,
                                             "max_weight": 0.1, "max_industry_weight": 0.35}
    assert resumed["tpe_guided_trials"] == 4
    assert resumed["selected"]["params"] == fresh["selected"]["params"]
    assert resumed["selected"]["historical_confirmation"]["normal"]["folds"].keys() == set(study.CONFIRMATION)
    assert resumed["production_eligible"] is False and resumed["causal_inner"] is None
    assert _read(root / "status.json")["progress"] == {"completed": 10, "total": 10}


def test_pause_sentinel_and_resume_reject_changed_run_inputs(historical_study):
    root = study.artifact_run_dir("manual-pause")
    spec = {"source_run_id": "frozen-hybrid", "trials": 1}
    (root / study.PAUSE).write_text("{}", encoding="utf-8")
    assert study.run(run_id=root.name, spec=spec) is None
    assert _read(root / "status.json")["progress"] == {"completed": 0, "total": 1}
    (root / study.PAUSE).unlink()
    with pytest.raises(ValueError, match="暂存试验"):
        study.run(run_id=root.name, spec=spec | {"trials": 2})
    assert _read(study.run(run_id=root.name, spec=spec))["total_trials"] == 1


def test_frozen_scores_require_the_exact_cohort_and_native_sixty_forty():
    sessions = pd.date_range("2026-01-05", periods=2)
    frame = pd.DataFrame({"date": sessions, "stock": ["600001.SH", "600001.SH"]})
    values = frame.assign(score=[0.44, 0.70], hybrid_score=[0.44, 0.70], knn_rank=[0.60, 0.70],
                          multimodal_rank=[0.20, None], effective_knn_weight=[0.60, 1.0],
                          effective_multimodal_weight=[0.40, 0.0])
    eligible = pd.Series([True, True])
    assert study._check_scores(frame, eligible, values, sessions).tolist() == [0.44, 0.70]
    with pytest.raises(ValueError, match="股票日"):
        study._check_scores(frame, eligible, values.iloc[[0, 0]], sessions)
    with pytest.raises(ValueError, match="权重"):
        study._check_scores(frame, eligible, values.assign(effective_knn_weight=[0.50, 1.0]), sessions)
