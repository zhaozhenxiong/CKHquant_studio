"""Degraded close receipts must preserve a verified production account, never borrow a candidate."""
from types import SimpleNamespace
import pytest

from my_strategy.research_workbench import data_api, daily_report, market_update as update, production_backtest

DAY = "2026-12-21"


def channels():
    return {"production":{"status":"completed","model_id":"live","end":DAY},
            "research_best":{"status":"failed","reason":"research gap"}}


def test_promoted_production_works_while_research_retries(monkeypatch):
    monkeypatch.setattr(production_backtest, "current_model", lambda selection:
                        dict(model_id="live", selection=selection, package_id="A"))
    monkeypatch.setattr(update, "_model_ledger", lambda target, model: dict(status="completed", run_id="only-live"))
    result = update._operational_replay(DAY, dict(status="partial",channels=channels()))
    assert result["status"] == "completed" and "research_best" in result["repair"]
    receipt = update._operational_ledger(DAY, result)
    assert receipt["only_role"] == "production" and receipt["run_id"] == "only-live"
    wrong = channels()
    wrong["production"]["model_id"] = "another"
    with pytest.raises(ValueError):
        update._operational_ledger(DAY, dict(channels=wrong))


def test_production_failure_does_not_substitute_another_model(monkeypatch):
    result = channels()
    result["production"]["status"] = "failed"
    assert update._operational_replay(DAY, dict(status="failed", channels=result))["status"] == "failed"


def test_changed_package_can_schedule_after_partial_failure(monkeypatch):
    from datetime import datetime
    monkeypatch.setattr(update,"strategy_changed",lambda result: True)
    partial = dict(target_date=DAY,status="partial",result=dict(coverage={"passed":True}, strategy_versions={"production":["v2",2]}))
    assert data_api._scheduled_due([partial],DAY,datetime.fromisoformat(DAY))


def test_new_package_owns_separate_failed_stage_budget():
    jobs = [dict(target_date=DAY,origin=data_api.SCHEDULED_ORIGIN,updated_at=DAY, status="partial",
                 result={"strategy_versions":{"production":[k,1]}, "pipeline":{"ledger":{"status":"failed"}}})
            for k in ["a","a","a","b"]]
    ledger = data_api._retry_plan(jobs,DAY)["ledger"]
    assert ledger["attempts"] == 1 and ledger["next_retry_at"]


def test_native_recovery_pins_matching_baseline(monkeypatch):
    from my_strategy.research_workbench import production_preflight as pre
    current = dict(package_id="A", model_id="legacy", source_run_id="old", model_version="1")
    prior = dict(strategy_package_id="A",model_id="legacy",source_run_id="old",model_version="1")
    monkeypatch.setattr(daily_report, "_catalog", lambda: [{"run_id":"new"},{"run_id":"old"}])
    monkeypatch.setattr(daily_report, "_load_core", lambda x: dict(
        accounts={"production":dict(package_id="A" if x["run_id"]=="old" else "B",status="ready",arm="baseline")},
        source={"model_id":"carrier-"+x["run_id"]}))
    monkeypatch.setattr(production_backtest,"_pinned",lambda k,r:
                        SimpleNamespace(metadata=dict(model_id=k),report={"incumbent":prior}))
    assert pre.native_archive(current).metadata["model_id"] == "carrier-old"
    with pytest.raises(ValueError):
        pre.native_archive({**current,"model_version":"wrong"})


def test_primary_ledger_failure_does_not_retry_or_substitute_research(monkeypatch):
    models = {role:dict(selection=role, package_id=role, model_id=role) for role in ("research_best","production")}
    both = {role:dict(status="completed", end=DAY, model_id=role) for role in models}
    monkeypatch.setattr(production_backtest, "current_model", lambda selection: models[selection])
    calls = []
    def open_ledger(day, model):
        calls.append(model["model_id"])
        if model["model_id"] == broken:
            raise ValueError("bad ledger")
        return dict(status="completed", run_id=model["model_id"])
    monkeypatch.setattr(update, "_model_ledger", open_ledger)
    broken = "production"
    with pytest.raises(ValueError, match="bad ledger"):
        update._operational_ledger(DAY, {"channels":both})
    assert calls == ["production"]
    calls.clear()
    broken = "research_best"
    live = update._operational_ledger(DAY, {"channels":both})
    assert calls == ["production","research_best"]
    assert live["only_role"] == live["run_id"] == "production" and live["repair"]


@pytest.mark.parametrize("native", [False, True])
def test_preflight_pins_costs_and_rechecks_previous_account(monkeypatch, native):
    from my_strategy.research_workbench import production_preflight as pre, expert_lifecycle as lifecycle
    monkeypatch.setattr(pre.data_update, "latest_complete_session", lambda:DAY)
    prior = dict(status="ready", as_of=DAY, package_id="A", lifecycle_revision=2)
    monkeypatch.setattr(daily_report, "_catalog", lambda:[dict(date=DAY, run_id="previous")])
    monkeypatch.setattr(update, "input_revision", lambda:{"calendar":1})
    monkeypatch.setattr(daily_report, "_load_core", lambda entry:dict(
        run_id="previous", accounts={"production":prior}, source={"inputs":pre.stable_hash({"calendar":1})}))
    active = dict(package_id="B", model_id="next", kind="expert" if native else "archived_rag")
    monkeypatch.setattr(lifecycle, "resolve_package_backtest", lambda key:active)
    archive = SimpleNamespace(metadata=dict(model_id="carrier" if native else "next", start=DAY,
                        default_cost="double", selection="research_best", package_id="wrong"))
    monkeypatch.setattr(pre, "native_archive", lambda a:archive)
    monkeypatch.setattr(production_backtest, "_pinned", lambda key,r:archive)
    monkeypatch.setattr(pre, "ensure_coverage", lambda a,day:None)
    def run(day, model):
        assert "selection" not in model and model.get("package_id") == (None if native else "B")
        return dict(status="completed", run_id=model["default_cost"])
    monkeypatch.setattr(update, "_model_ledger", run)
    monkeypatch.setattr(pre, "_preview", lambda *args:dict(equity=10000, plan={
        "items":[{"estimated_fee":5,"estimated_slippage":2}]}))
    prepared = pre.prepare("B", DAY, expected_package_id="A", expected_revision=2)
    assert prepared["ledger_run_id"] == "double" and prepared["switch_cost"] == pytest.approx(.0007)
    assert prepared["costs"] == {"normal":"normal","double":"double"}
    pre.validate(prepared)
    prior["lifecycle_revision"] += 1
    with pytest.raises(ValueError):
        pre.validate(prepared)
    with pytest.raises(ValueError):
        pre.prepare("B", DAY, expected_package_id="A", expected_revision=2)
