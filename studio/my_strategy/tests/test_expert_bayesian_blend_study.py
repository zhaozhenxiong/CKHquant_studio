from hashlib import sha256
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.latent_quant.execution import Strategy
from my_strategy.research_workbench import expert_bayesian_blend_study as study


def test_rank_tape_reproduces_baseline_and_distinguishes_missing_arms():
    sessions = pd.date_range("2026-01-05", periods=2)
    frame = pd.DataFrame({"date": [sessions[0], sessions[0], sessions[1], sessions[1]],
                          "stock": ["600001.SH", "600002.SH", "600001.SH", "600002.SH"]})
    scores = pd.Series([0.60 * 0.60 + 0.40 * 0.20, 0.75, None, None])
    tape = SimpleNamespace(frame=frame, scores=scores, sessions=sessions)
    frozen = frame.iloc[:3].assign(knn_rank=[0.60, 0.75, None], multimodal_rank=[0.20, None, 0.45])

    result = study._rank_tape(tape, frozen)

    assert result.coverage == {"sessions": 2, "eligible_stock_days": 3, "both_valid": 1, "knn_fallback": 1, "abstained": 1}
    with pytest.raises(ValueError, match="逐值复现"):
        study._rank_tape(tape, frozen.assign(multimodal_rank=[0.25, None, 0.45]))


@pytest.fixture
def historical_study(tmp_path, monkeypatch):
    periods = (*study.portfolio.DEVELOPMENT, *study.portfolio.CONFIRMATION)
    strategy = Strategy(selection_mode="cross_sectional_rank", min_score=None)

    def archive(spec):
        return SimpleNamespace(strategy=strategy, identity={
            "trials": spec["trials"], "seed": 42, "pilot_trials": spec.get("pilot_trials", 0),
            "score_tapes": {period: {"end": "2026-11-20"} for period in periods},
            "source_inputs": {}, "search_space": {name: list(values) for name, values in study.SEARCH_SPACE.items()},
            "seed_controls": list(study.CONTROLS[:spec["trials"]]), "source_run_id": spec["source_run_id"],
        })

    def tapes(_archive, requested):
        return {period: SimpleNamespace(coverage={"sessions": 10, "eligible_stock_days": 40, "both_valid": 38,
                                                  "knn_fallback": 1, "abstained": 1}) for period in requested}

    def evaluate(_archive, _ranked, period, params, cost, run_id, _market, ledger=None):
        if period in study.portfolio.CONFIRMATION:
            journal = json.loads((tmp_path / run_id / study.JOURNAL).read_text(encoding="utf-8"))
            assert len(journal["trials"]) == journal["search_identity"]["trials"]
            assert journal["selected"] is not None
            assert params in (journal["selected"]["params"], study.BASELINE)
        weight = params["knn_weight_pct"]
        score = 0.28 - abs(weight - 70) / 100
        result = {"total_return": score if cost == "double" else score + 0.03, "benchmark_return": 0.02,
                  "max_drawdown": -0.1, "mean_daily_turnover": 0.1, "sessions": 10, "trade_count": 4}
        if ledger is not None:
            ledger.mkdir(parents=True, exist_ok=True)
            file = ledger / "daily.parquet"
            pd.DataFrame({"value": [score]}).to_parquet(file)
            result["ledgers_sha256"] = {file.name: study.portfolio.expert_replay._sha(file)}
        return result

    def run_directory(name):
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        return folder

    monkeypatch.setattr(study, "_source", archive)
    monkeypatch.setattr(study, "_tapes", tapes)
    monkeypatch.setattr(study, "_evaluate", evaluate)
    monkeypatch.setattr(study, "artifact_run_dir", run_directory)
    monkeypatch.setattr(study.portfolio, "load_market_evidence", lambda: None)
    monkeypatch.setattr(study, "create_run_context",
                        lambda **kwargs: SimpleNamespace(to_dict=lambda: {"run_id": kwargs["run_id"]}))
    return tmp_path


def test_weight_study_resumes_and_preserves_search_boundary(historical_study):
    spec = {"search_kind": "blend_weight", "source_run_id": "frozen-hybrid", "trials": 10, "pilot_trials": 7}
    assert study.run(run_id="paused", spec=spec) is None
    status = json.loads((historical_study / "paused" / "status.json").read_text(encoding="utf8"))
    assert (status["status"], status["progress"]) == ("paused", {"completed": 7, "total": 10})
    resumed = json.loads(study.run(run_id="paused", spec=spec).read_text(encoding="utf8"))
    fresh = json.loads(study.run(run_id="fresh", spec={**spec, "pilot_trials": 0}).read_text(encoding="utf8"))

    assert resumed["trials"] == fresh["trials"]
    assert [row["params"]["knn_weight_pct"] for row in resumed["trials"][:3]] == [60, 50, 70]
    assert len({row["params"]["knn_weight_pct"] for row in resumed["trials"]}) == 10
    assert resumed["tpe_guided_trials"] == 4 and resumed["selected"]["params"]["knn_weight_pct"] == 70
    assert [row["params"]["knn_weight_pct"] for row in resumed["sensitivity"]] == [65, 75]
    assert resumed["selected"]["historical_confirmation"]["double"]["folds"].keys() == set(study.portfolio.CONFIRMATION)
    assert resumed["coverage"].keys() == set((*study.portfolio.DEVELOPMENT, *study.portfolio.CONFIRMATION))
    assert resumed["search_kind"] == "blend_weight" and not resumed["production_eligible"]


@pytest.mark.parametrize("trials", [0, True, 47])
def test_budget_must_fit_finite_unique_grid(trials):
    with pytest.raises(ValueError, match="1 至 46"):
        study.search_identity({"search_kind": "blend_weight", "trials": trials})


def test_execution_proof_can_convert_only_line_endings(tmp_path, monkeypatch):
    files = {"market_evidence.py": b"value = 1\n", "market_evidence.json": b"{\n  \"value\": 1\n}\n"}
    for name, contents in files.items():
        (tmp_path / name).write_bytes(contents)
    monkeypatch.setattr(study.market_evidence, "__file__", str(tmp_path / "market_evidence.py"))
    monkeypatch.setattr(study.market_evidence, "CATALOG", tmp_path / "market_evidence.json")
    live = {name: sha256(contents).hexdigest() for name, contents in files.items()}
    archived = {name: sha256(contents.replace(b"\n", b"\r\n")).hexdigest() for name, contents in files.items()}
    assert study._equivalent_evidence(archived, live) == archived

    with pytest.raises(ValueError, match="归档|当前内容"):
        study._equivalent_evidence({**archived, "market_evidence.json": sha256(b"{}\n").hexdigest()}, live)
