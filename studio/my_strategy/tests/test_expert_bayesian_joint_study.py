from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.latent_quant import execution
from my_strategy.latent_quant.market_evidence import MarketEvidence
from my_strategy.research_workbench import expert_bayesian_joint_study as joint


@pytest.fixture
def joint_study(tmp_path, monkeypatch):
    portfolio = asdict(execution.Strategy(top_n=5, rebalance_days=2, min_score=None,
                                          selection_mode="cross_sectional_rank"))
    base = {"source_run_id": "original", "release_id": "base", "fallback_manifest_sha256": "base-sha",
            "portfolio": portfolio, "analysis_start": "2026-06-01", "as_of": "2026-06-22"}
    sessions = pd.bdate_range("2026-06-01", periods=16)
    windows = {name: joint._window(name, sessions[index * 4:(index + 1) * 4])
               for index, name in enumerate((*joint.DEVELOPMENT, joint.RESERVE))}
    stocks = ["600101.SH", "600102.SH"]
    frame = pd.MultiIndex.from_product([sessions, stocks], names=["date", "stock"]).to_frame(index=False)
    frame = frame.assign(
        trade_open=10.0, trade_close=[10.0, 10.0, 10.04, 9.96, 10.20, 9.80, 10.35, 9.65] * 4,
        has_trade_price=True, amount=20_000_000.0, volume=2_000_000.0, signal_eligible=True,
        board="sh_main", industry="industry",
    )
    ranks = frame[["date", "stock"]].assign(knn_rank=[1.0, 0.5] * 16, multimodal_rank=[0.5, 1.0] * 16,
                                           score=[0.8, 0.7] * 16, effective_multimodal_weight=0.4)
    roster = pd.DataFrame({"delist_date": pd.NaT}, index=pd.Index(stocks, name="stock"))
    status = frame[["date", "stock"]].assign(market_status="active", source="synthetic")
    benchmark = pd.Series(0.0, index=sessions)
    inputs = SimpleNamespace(identity={"local_tail_inputs": None})
    tape_builds = []

    def run_directory(run_id, *, create=True):
        path = tmp_path / run_id
        if create:
            path.mkdir(exist_ok=True)
        return path

    def source(spec):
        active = {"model_version": None, "portfolio": portfolio, "blend_policy": joint.BlendPolicy().identity()}
        scope = spec.get("scope")
        limits, grid = joint.position_cap_space(spec.get("position_caps"))
        requested = sessions if scope is None else sessions[
            (sessions >= scope["request_start"]) & (sessions <= scope["request_end"])
        ]
        return {
            "trials": spec["trials"], "seed": 42, "source_run_id": "original", "search_kind": joint.JOINT,
            "end": str(requested[-1].date()), "base": joint._binding(base), "inputs": {},
            "windows": joint._custom_windows(requested) if scope else windows, "production_baseline": active,
            **({"scope": scope} if scope else {}),
            "engine_sha256": joint.expert_replay._sha(Path(joint.__file__)), "sampler": {"version": version("optuna")},
            **({"position_caps": limits} if "position_caps" in spec else {}),
            "search_space": {name: list(values) for name, values in grid.items()},
            "execution_contract": {"portfolio": portfolio, "initial_cash": 100_000,
                                   "expense_model": asdict(execution.StudyCostModel())},
        }, inputs, SimpleNamespace(requested=requested)

    def tape(_inputs, _timeline):
        tape_builds.append(True)
        return frame, roster, status, sessions, benchmark, ranks

    monkeypatch.setattr(joint, "artifact_run_dir", run_directory)
    monkeypatch.setattr(joint, "_source", source)
    monkeypatch.setattr(joint.expert_replay, "_tape", tape)
    monkeypatch.setattr(joint, "_check_execution", lambda _: MarketEvidence({}, {}))
    monkeypatch.setattr(joint, "create_run_context",
                        lambda **kwargs: SimpleNamespace(to_dict=lambda: {"run_id": kwargs["run_id"]}))
    return run_directory, base, tape_builds


@pytest.mark.parametrize("caps", [None, {"max_weight": {"min_pct": 6, "max_pct": 6, "step_pct": 1}}])
def test_joint_resume_reproduces_seeded_trials_without_tuning_on_reserved_period(joint_study, monkeypatch, caps):
    directory, _, tape_builds = joint_study
    root = directory("joint-resumed")
    summary = joint.Evaluator.summary

    def pause_after_three(evaluator, periods, params, cost, ledger_prefix=None):
        work = directory(evaluator.run_id)
        state = joint.latent_api._read(work / joint.JOURNAL)
        if joint.RESERVE in periods:
            assert len(state["trials"]) == state["search_identity"]["trials"]
        if evaluator.run_id == root.name and periods == joint.DEVELOPMENT and cost == "double":
            if len(state["trials"]) == 2:
                (root / joint.PAUSE).write_text("{}", encoding="utf-8")
        return summary(evaluator, periods, params, cost, ledger_prefix)

    monkeypatch.setattr(joint.Evaluator, "summary", pause_after_three)
    spec = {"trials": 9}
    if caps is not None:
        spec["position_caps"] = caps
    assert joint.run(run_id=root.name, spec=spec) is None
    assert len(joint.latent_api._read(root / joint.JOURNAL)["trials"]) == 3
    (root / joint.PAUSE).unlink()
    live_source = joint._source
    monkeypatch.setattr(joint, "_source", lambda _: pytest.fail("sealed checkpoint must not reread live inputs"))
    assert joint.resume_identity(root.name, spec)["end"] == "2026-06-22"
    if caps is not None:
        with pytest.raises(ValueError, match="暂存联合试验的仓位约束已变化"):
            joint.resume_identity(root.name, spec | {"position_caps": {}})
    resumed = joint.latent_api._read(joint.run(run_id=root.name, spec=spec))
    monkeypatch.setattr(joint, "_source", live_source)
    uninterrupted = joint.latent_api._read(joint.run(run_id="joint-full", spec=spec))

    assert resumed["trials"] == uninterrupted["trials"]
    assert len(tape_builds) == 2
    assert resumed["tpe_guided_trials"] == 3
    assert list(resumed["trials"][1]["params"]) == list(joint.SEARCH_SPACE)
    assert len({trial["params"]["knn_weight_pct"] for trial in resumed["trials"]}) > 1
    assert len({trial["params"]["top_n"] for trial in resumed["trials"]}) > 1
    assert resumed["selected"]["method"] == uninterrupted["selected"]["method"]
    for label in ("baseline", "selected"):
        for period, fold in resumed[label]["development"]["double"]["folds"].items():
            assert set(fold["ledgers"]) == {*joint._LEDGER_FILES, *joint.expert_decision_evidence.TABLES}
            assert all(fold["verification"].values())
            tables = {name: pd.read_parquet(root / item["file"]) for name, item in fold["ledgers"].items()}
            assert joint.expert_decision_evidence.reconcile(tables) == fold["decision_verification"]
            dates = pd.to_datetime(tables["daily"]["date"])
            assert dates.min().strftime("%Y-%m-%d") == resumed["search_identity"]["windows"][period]["start"]
            assert dates.max().strftime("%Y-%m-%d") < resumed["evaluation_window"]["start"]


def test_comparison_reexecutes_actual_incumbent_on_same_sealed_dates(joint_study):
    directory, base, _ = joint_study
    root = directory("joint-comparison")
    report = joint.latent_api._read(joint.run(run_id=root.name, spec={"trials": 1}))
    same = joint.compare(root, base, base)
    active = base | {"model_version": "actual-incumbent", "blend_policy": joint.BlendPolicy(40).identity(),
                     "portfolio": base["portfolio"] | {"top_n": 1}}
    changed = joint.compare(root, base, active)

    assert same["candidate_return"] == same["baseline_return"]
    assert changed["candidate_return"] == same["candidate_return"]
    assert changed["candidate_return"] > changed["baseline_return"]
    assert changed["compared_model_version"] == "actual-incumbent"
    assert changed["windows"] == same["windows"] == [report["evaluation_window"]]
    assert changed["blend_policy"] == joint.BlendPolicy().identity()
    assert changed["portfolio"] == base["portfolio"]
    assert changed["trial_id"] == 1

    # Older completed studies declared only the four account-table digests.
    legacy = joint.latent_api._read(root / joint.REPORT)
    legacy.pop("ledger_evidence_schema")
    for label in ("baseline", "selected"):
        for section in ("development", "historical_confirmation"):
            for summary in legacy[label][section].values():
                for fold in summary["folds"].values():
                    fold.pop("ledgers", None)
    joint.write_json(root / joint.REPORT, legacy)
    assert joint.compare(root, base, active)["candidate_return"] == changed["candidate_return"]
    joint.write_json(root / joint.REPORT, report)

    decision = root / report["selected"]["historical_confirmation"]["double"]["folds"][joint.RESERVE]["ledgers"]["decision_operations"]["file"]
    original = decision.read_bytes()
    decision.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="封存决策"):
        joint.compare(root, base, active)
    decision.write_bytes(original)

    table = root / "joint_inputs/frame.parquet"
    frame = pd.read_parquet(table)
    frame["knn_rank"] = 0.6
    frame.to_parquet(table, index=False)
    with pytest.raises(ValueError, match="指纹"):
        joint.compare(root, base, active)


def test_position_cap_grid_accepts_partial_bounds_and_fixed_values():
    limits, grid = joint.position_cap_space({
        "max_weight": {"min_pct": 6, "max_pct": 17, "step_pct": 5},
        "max_industry_weight": {"min_pct": 22, "max_pct": 22, "step_pct": 1},
    })
    assert grid["max_weight"] == (0.06, 0.11, 0.16)
    assert grid["max_industry_weight"] == (0.22,)
    assert grid["knn_weight_pct"] == joint.SEARCH_SPACE["knn_weight_pct"]
    partial, _ = joint.position_cap_space({"max_weight": limits["max_weight"]})
    assert partial["max_industry_weight"] == joint.DEFAULT_POSITION_CAPS["max_industry_weight"]
    assert joint.position_cap_space(None) == (joint.DEFAULT_POSITION_CAPS, joint.SEARCH_SPACE)


@pytest.mark.parametrize("value", [
    {"unknown": {}},
    {"max_weight": {"min_pct": 0, "max_pct": 10, "step_pct": 1}},
    {"max_weight": {"min_pct": 20, "max_pct": 10, "step_pct": 1}},
    {"max_weight": {"min_pct": 5, "max_pct": 101, "step_pct": 1}},
    {"max_weight": {"min_pct": 5, "max_pct": 10, "step_pct": False}},
    {"max_weight": {"min_pct": 5, "max_pct": 10}},
])
def test_position_cap_grid_rejects_invalid_ranges(value):
    with pytest.raises(ValueError, match="仓位搜索|单股上限"):
        joint.position_cap_space(value)


def test_custom_caps_seal_trial_grid_but_replay_incumbent_outside_it(joint_study):
    directory, base, _ = joint_study
    root = directory("joint-position-caps")
    caps = {
        "max_weight": {"min_pct": 6, "max_pct": 6, "step_pct": 1},
        "max_industry_weight": {"min_pct": 10, "max_pct": 14, "step_pct": 2},
    }
    report_path = joint.run(run_id=root.name, spec={"trials": 3, "position_caps": caps})
    report = joint.latent_api._read(report_path)
    assert report["production_eligible"] is True
    assert report["position_caps"] == report["search_identity"]["position_caps"] == caps
    for trial in report["trials"]:
        assert trial["params"]["max_weight"] == 0.06
        assert trial["params"]["max_industry_weight"] in (0.10, 0.12, 0.14)
    assert report["baseline"]["params"]["max_weight"] == base["portfolio"]["max_weight"] == 0.10
    assert report["baseline"]["params"]["max_industry_weight"] == base["portfolio"]["max_industry_weight"] == 0.35

    result = joint.compare(root, base, base)
    assert result["portfolio"]["max_weight"] == 0.06
    assert result["baseline_return"] == report["baseline"]["historical_confirmation"]["double"]["aggregate"]["compounded_return"]

    report["position_caps"]["max_weight"]["max_pct"] = 7
    joint.write_json(report_path, report)
    with pytest.raises(ValueError, match="报告仓位约束"):
        joint.compare(root, base, base)


def test_custom_scope_filters_frozen_rank_and_cannot_compete_for_production(joint_study, monkeypatch):
    directory, base, _ = joint_study
    root = directory("joint-custom")
    scope = joint._requested_scope(
        {"pool": "manual", "symbols": ["600102.SH"], "start": "2026-06-06", "end": "2026-06-14"},
        base,
    ) | {"actual_start": "2026-06-08", "actual_end": "2026-06-12", "sessions": 5}
    summary = joint.Evaluator.summary

    def verify_disjoint_windows(evaluator, periods, params, cost, ledger_prefix=None):
        if joint.RESERVE in periods:
            state = joint.latent_api._read(root / joint.JOURNAL)
            assert len(state["trials"]) == state["search_identity"]["trials"]
        return summary(evaluator, periods, params, cost, ledger_prefix)

    monkeypatch.setattr(joint.Evaluator, "summary", verify_disjoint_windows)
    report = joint.latent_api._read(joint.run(run_id=root.name, spec={"trials": 2, "scope": scope}))

    assert report["scope"] == scope == report["search_identity"]["scope"]
    assert report["production_eligible"] is False
    assert report["development_folds"] == [joint.CUSTOM_DEVELOPMENT]
    assert report["evaluation_window"] == {"period": joint.RESERVE, "start": "2026-06-11",
                                           "end": "2026-06-12", "sessions": 2}
    table = pd.read_parquet(root / "joint_inputs/frame.parquet")
    assert table["stock"].unique().tolist() == ["600102.SH"]
    assert table["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2026-06-08", "2026-06-09", "2026-06-10", "2026-06-11", "2026-06-12",
    ]
    assert table["knn_rank"].unique().tolist() == [0.5]
    with pytest.raises(ValueError, match="仅用于研究"):
        joint.compare(root, base, base)


def test_custom_scope_cannot_expand_frozen_dates_or_hide_missing_symbols(joint_study):
    directory, base, _ = joint_study
    with pytest.raises(ValueError, match="开始日期"):
        joint._requested_scope({"start": "2026-05-30", "end": "2026-06-22"}, base)
    with pytest.raises(ValueError, match="手选股票池"):
        joint._requested_scope({"pool": "manual", "end": "2026-06-22"}, base)
    with pytest.raises(ValueError, match="至少需要 4 个"):
        joint._custom_windows(pd.bdate_range("2026-06-08", periods=3))
    assert not joint._requested_scope({"end": "2026-06-12"}, base)["production_eligible"]
    scope = joint._requested_scope({"pool": "manual", "symbols": ["600103.SH"], "end": "2026-06-22"}, base)
    with pytest.raises(ValueError, match="没有可用冻结评分：600103.SH"):
        joint.run(run_id=directory("joint-custom-missing").name, spec={"trials": 1, "scope": scope})


def test_historical_custom_scope_can_use_one_archived_fold_and_align_a_weekend_end(tmp_path, monkeypatch):
    sessions = pd.bdate_range("2025-03-03", "2025-03-21")
    benchmark = tmp_path / "benchmark.parquet"
    pd.DataFrame({"date": sessions, "open": 100.0, "close": 100.0}).to_parquet(benchmark, index=False)
    strategy = execution.Strategy()
    base = {"arm": joint.ARM, "analysis_start": "2025-03-03", "as_of": "2025-03-21",
            "source_run_id": "archive", "release_id": "release", "fallback_manifest_sha256": "proof",
            "portfolio": asdict(strategy)}
    model = joint.expert_replay.Version(tmp_path, joint.DEVELOPMENT[0], "2025-03-03", "2025-03-21",
                                        "2025-02-28", None, tmp_path / "predictions.parquet")

    def inputs(spec):
        identity = spec | {"approval": "production_fallback"}
        return joint.expert_replay.Inputs(identity, {"benchmark.parquet": benchmark}, (model,),
                                          {"initial_cash": 100_000}, strategy, execution.StudyCostModel(), 2.0)

    monkeypatch.setattr(joint, "artifact_run_dir", lambda *_a, **_kw: tmp_path)
    monkeypatch.setattr(joint.expert_fallback, "load", lambda _: base)
    monkeypatch.setattr(joint.expert_replay, "_inputs", inputs)
    monkeypatch.setattr(joint.expert_tail_replay, "scoped_revision", lambda *_: None)
    spec = {"search_kind": joint.JOINT, "source_run_id": "archive", "end": "2025-03-15",
            "production_baseline": base}
    result = joint.search_identity(spec)

    assert result["scope"]["request_end"] == "2025-03-15"
    assert result["scope"]["actual_end"] == "2025-03-14"
    assert result["scope"]["production_eligible"] is False
    assert result["windows"][joint.CUSTOM_DEVELOPMENT]["sessions"] == 7
    assert result["windows"][joint.RESERVE]["sessions"] == 3
    with pytest.raises(ValueError, match="三个顺序开发窗口"):
        joint.search_identity(spec | {"end": base["as_of"]})
