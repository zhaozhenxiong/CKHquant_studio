"""Production and research ledgers may differ after a confirmed promotion."""
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.core import paths, run_context
from my_strategy.research_workbench import close_portfolio as close
from my_strategy.research_workbench import market_context, market_update as update
from my_strategy.research_workbench import production_backtest_run as replay


PROD, RESEARCH = "production", "research_best"
DAY, START = "2026-12-18", "2026-12-14"


@pytest.fixture()
def split(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ARTIFACT_ROOT", tmp_path)
    monkeypatch.setattr(paths, "ARTIFACT_RUNS_ROOT", tmp_path / "runs")
    models = {role: dict(selection=role, model_id=key, package_id=key*64, lifecycle_revision=rev,
                         default_cost="double", start=START, replay_basis="historical_training_replay")
              for role, key, rev in [(PROD, "a", 5), (RESEARCH, "b", 8)]}
    channels = {role: dict(status="completed", model_id=model["model_id"], end=DAY)
                for role, model in models.items()}
    calls, reports = [], {}
    failures = set()

    def current(selection=RESEARCH):
        return dict(models[selection])

    def prepare(body):
        return dict(settings=dict(body, symbols=[]), source=dict(study_run_id="arch-"+body["model_id"],
                    study_report=close.stable_hash({"arm":body["model_id"]})))

    def execute(run_id, settings, source):
        role = settings["selection"]
        calls.append(role)
        if role in failures:
            raise ValueError("模拟失败")
        reports[run_id] = dict(run_id=run_id, end=settings["end"], cost=settings["cost"], sessions=5,
                               settings=settings, source=source, report_url="/"+run_id,
                               downloads=[dict(fold="confirmation", arm="candidate", table="daily")])

    def validate(settings):
        model = models[settings["selection"]]
        if any(settings[k] != model[k] for k in ("model_id", "package_id", "lifecycle_revision")):
            raise ValueError("版本已变化")

    monkeypatch.setattr(close.models, "current_model", current)
    monkeypatch.setattr(run_context, "make_run_id", lambda *a: "ledger-"+str(len(calls)))
    monkeypatch.setattr(replay, "prepare", prepare)
    monkeypatch.setattr(replay, "check_revision", validate)
    monkeypatch.setattr(replay, "run", execute)
    monkeypatch.setattr(replay, "result", lambda key: (None, reports[key]))
    monkeypatch.setattr(replay, "download", lambda *a: None)
    monkeypatch.setattr(market_context, "prepare_run_view", lambda *a: {"status": "completed"})
    return SimpleNamespace(models=models, channels=channels, calls=calls, reports=reports, failures=failures,
                           run=lambda: update._daily_ledger(DAY, {"channels":channels}))


def test_production_first_and_idempotent_after_interruption(split):
    split.failures.add(RESEARCH)
    with pytest.raises(ValueError, match="模拟失败"):
        split.run()
    assert split.calls == [PROD, RESEARCH]
    split.failures.clear()
    result = split.run()
    assert result["run_id"] == "ledger-2"
    assert result["ledger_run_ids"] == {PROD:"ledger-0", RESEARCH:"ledger-2"}
    assert split.run() == result
    assert split.calls == [PROD, RESEARCH, RESEARCH]


def test_same_package_with_independent_revisions_shares_research_candidate(split):
    split.models[PROD].update(package_id="b"*64, model_id="b")
    split.channels[PROD]["model_id"] = "b"
    result = split.run()
    assert split.calls == [RESEARCH]
    assert "ledger_run_ids" not in result
    assert close._arm(split.models[PROD], PROD, split.reports[result["run_id"]]["settings"], None) == "candidate"


def test_native_production_preserves_baseline(split):
    split.models[PROD] = dict(kind="expert", model_id="legacy", package_id="p",
                              source_run_id="native", model_version="v1", selection=PROD)
    split.channels[PROD] = {"status":"skipped"}
    result = split.run()
    assert "ledger_run_ids" not in result and split.calls == [RESEARCH]
    archive = SimpleNamespace(report={"incumbent":dict(strategy_package_id="p", model_id="legacy",
                                                       model_version="v1", source_run_id="native")})
    settings = split.reports[result["run_id"]]["settings"]
    assert close._arm(split.models[PROD], PROD, settings, archive) == "baseline"
    archive.report["incumbent"]["model_id"] = "wrong"
    with pytest.raises(ValueError):
        close._arm(split.models[PROD], PROD, settings, archive)


@pytest.mark.parametrize("role", [PROD, RESEARCH])
@pytest.mark.parametrize("changes", [dict(model_id="other"), dict(end=START), dict(status="failed")])
def test_reject_inconsistent_channels(split, role, changes):
    split.channels[role].update(changes)
    with pytest.raises(ValueError):
        split.run()
    assert not split.calls


def test_different_archives_must_not_claim_the_same_package(split):
    split.models[PROD]["package_id"] = split.models[RESEARCH]["package_id"]
    with pytest.raises(ValueError):
        split.run()


def test_mismatched_pointer_does_not_reuse_another_account(split):
    result = split.run()
    split.reports["ledger-0"] = split.reports[result["run_id"]]
    with pytest.raises(ValueError):
        split.run()


@pytest.fixture
def accounts(split, monkeypatch):
    mapping = split.run()["ledger_run_ids"]

    def read(run_id):
        report = split.reports[run_id]
        return SimpleNamespace(run_id=run_id, model_id=report["settings"]["model_id"], cost=report["cost"],
                               report=report, folds=[dict(id="confirmation")])

    def account(source, archive, role, day, next_day, previous, calendar, names):
        arm = close._arm(split.models[role], role, source.report["settings"], archive)
        return dict(status="ready", arm=arm, ledger_run_id=source.run_id)

    monkeypatch.setattr(close.visuals, "open_run", read)
    monkeypatch.setattr(close.models, "_pinned", lambda key, _: SimpleNamespace(
        metadata=dict(run_id="arch-"+key, start=START, default_cost="double"), report={"arm":key}))
    monkeypatch.setattr(close.data_update, "trading_sessions", lambda: pd.bdate_range(START, DAY))
    monkeypatch.setattr(close.stock_chart_api, "_roster_names", lambda: {})
    monkeypatch.setattr(close, "_account", account)
    return mapping


def test_both_accounts_use_their_own_candidate_and_revision(split, accounts):
    result = close.build_accounts(accounts, DAY, None, None)
    for role in (PROD, RESEARCH):
        assert result[role] == dict(status="ready", arm="candidate", ledger_run_id=accounts[role])
    split.models[PROD]["lifecycle_revision"] += 1
    result = close.build_accounts(accounts, DAY, None, None)
    assert result[PROD]["status"] == "blocked"
    assert result[RESEARCH]["status"] == "ready"


def test_reject_swapped_ledgers(accounts):
    bad = {PROD:accounts[RESEARCH], RESEARCH:accounts[PROD]}
    result = close.build_accounts(bad, DAY, None, None)
    assert all(v["status"] == "blocked" for v in result.values())


def test_invalid_production_source_never_substitutes_research(split, accounts):
    split.reports[accounts[PROD]]["source"]["study_report"] = "stale"
    result = close.build_accounts(accounts, DAY, None, None)
    assert result[PROD]["status"] == "blocked"
    assert result[RESEARCH]["status"] == "ready"


def test_independent_production_cannot_be_substituted_by_matching_incumbent(split, accounts):
    active = split.models[PROD] | dict(model_version="old", source_run_id="record")
    archive = SimpleNamespace(report={"incumbent":dict(strategy_package_id=active["package_id"], model_id="a",
                                                       model_version="old", source_run_id="record")})
    with pytest.raises(ValueError):
        close._arm(active, PROD, split.reports[accounts[RESEARCH]]["settings"], archive)


def test_production_must_be_complete_before_research_runs(split):
    split.failures.add(PROD)
    with pytest.raises(ValueError, match="模拟失败"):
        split.run()
    assert split.calls == [PROD]


@pytest.mark.parametrize("ids", [{}, {PROD:"only-one"}, {PROD:"same", RESEARCH:"same"}])
def test_missing_or_aliased_split_identity_fails_closed(ids):
    result = close.build_accounts(ids, DAY, None, None)
    assert all(v["status"] == "blocked" for v in result.values())
