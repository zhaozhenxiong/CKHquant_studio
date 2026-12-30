"""Dated close projections, next-day trial settlement, recovery and opt-in activation."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.latent_quant import execution as ex, flexible_replay
from my_strategy.latent_quant.flexible import Flexible
from my_strategy.research_workbench import close_flexible as cf, close_portfolio as cp
from my_strategy.research_workbench import flexible_performance as perf, flexible_evolution as ev
from my_strategy.tests.test_flexible_replay import A, B, DAYS, DATES, STRATEGY, inputs

POLICY = Flexible(prior_fraction=.7)


@pytest.fixture()
def sequence(monkeypatch):
    frame, scores = inputs()
    settings = dict(start=DATES[0], initial_cash=1_000_000., commission_bps=3., slippage_bps=5.,
                    cost="double", selection="research_best", package_id="p", model_id="m", lifecycle_revision=1)
    active = dict(model_id="m", package_id="p", label="模拟", lifecycle_revision=1)
    archive = SimpleNamespace(report={"candidate": {"portfolio": asdict(STRATEGY)}})
    monkeypatch.setattr(ev, "proposal", lambda *args: (POLICY, "study", "已核验"))
    monkeypatch.setattr(ev.evolution, "_state", lambda: dict(enabled=True, promotion_enabled=True, rag_round_enabled=True))

    def run(n, previous=None):
        dates = DAYS[:n]
        day = DATES[n-1]
        market = frame.loc[frame.date.isin(dates)].copy()
        result = ex.simulate(market, scores, dates, pd.Series(0., index=dates), strategy=STRATEGY, run_id="test",
                             cost_multiplier=2., base_cost_model=ex.StudyCostModel())
        source = SimpleNamespace(run_id="test", model_id="m", cost="double", accounts=("candidate",),
            report={"settings": {**settings, "end": day}, "source": {"execution_evidence": ex.execution_evidence_identity()}},
            folds=[dict(id="confirmation", start=DATES[0], end=day)], source_type="run",
            read=lambda arm, key, **kwargs: result[key], downloads=lambda *a, **kw: {})
        monkeypatch.setattr(cf.projection.market_decisions, "read",
                            lambda source, arm, day: result["selection_candidates"].loc[lambda d: d.date.eq(day)])
        monkeypatch.setattr(cf.projection.tape, "base_tape", lambda _: {
            "market": market, "status": pd.DataFrame(columns=["stock", "date", "market_status", "source"]),
            "roster": market[["stock", "delist_date"]].drop_duplicates()})
        value = cp._account(source, archive, "production", day, DATES[n], previous, DATES, {}, active=active)
        return json.loads(json.dumps(value, allow_nan=False))
    return run, frame, scores, active


def test_isolated_account_restarts_and_matches_full_replay(sequence):
    run, frame, scores, _ = sequence
    base = run(2)
    prior = run(3, base)
    assert prior["plan"]["status"] == "hold"
    assert prior["flexible"]["mode"] == "shadow"
    assert prior["flexible"]["actions"][0]["replacement"] == B
    assert prior["flexible"]["actions"][0]["estimated_fee"] > 0
    assert prior == run(3, base)
    account = run(4, prior)
    assert account["positions"][0]["stock"] == A
    assert account["flexible"]["shadow_holdings"] == [B]
    assert account["flexible"]["progress"]["events"] == 1
    assert account["flexible"]["progress"]["days"] == 2
    for n in range(5, 9):
        account = run(n, account)
    sim = flexible_replay.simulate(frame, scores, DAYS, pd.Series(0., index=DAYS), strategy=STRATEGY, run_id="test",
                                  cost_multiplier=2., flexible=POLICY, base_cost_model=ex.StudyCostModel())
    assert account["_flexible"]["book"]["equity"] == pytest.approx(sim["daily"].equity.iloc[7])
    assert account["flexible"]["performance"]["horizons"][1]["count"] == 1
    assert account["flexible"]["health"][0]["history"][0]["date"] == DATES[3]


def test_unfilled_exit_does_not_pay_for_new_stock(sequence):
    run, frame, _, _ = sequence
    prior = run(3, run(2))
    frame.loc[(frame.stock == A) & (frame.date == DAYS[3]), "suspended"] = True
    account = run(4, prior)
    assert account["flexible"]["shadow_holdings"] == [A]
    assert account["flexible"]["progress"]["events"] == 0
    assert account["flexible"]["performance"]["unfilled"] == 2
    assert account["flexible"]["health"][0]["status"] == "restricted"
    assert account["_flexible"]["book"]["order_records"][1]["reason"] == "replacement_not_sold"


def test_activation_retains_cash_and_shares_and_requires_verified_observation(sequence, monkeypatch):
    run, _, _, _ = sequence
    prior = run(2)
    stats = prior["_flexible"]["stats"]
    stats.update(days=20, exits=10)
    assert run(3, prior)["flexible"]["mode"] == "shadow"
    # Simulate a verified trial with a higher marked value, while the original account stays untouched.
    prior["_flexible"]["book"]["cash"] += 1000
    prior["_flexible"]["book"]["equity"] += 1000
    prior["_flexible"]["book"]["zero_recovery_equity"] += 1000
    prior["_flexible"]["book"]["history"][-1]["equity"] += 1000
    prior["flexible"]["progress"].update(days=20, events=10, eligible=True)
    with monkeypatch.context() as patch:
        patch.setattr(ev.evolution, "_state", lambda: dict(enabled=True, promotion_enabled=False, rag_round_enabled=True))
        assert run(3, prior)["flexible"]["mode"] == "shadow"
    activated = run(3, prior)
    assert activated["flexible"]["mode"] == "active"
    assert activated["cash"] == prior["cash"]
    assert activated["plan"]["instructions"]["requires_exit"] == {B: A}
    assert activated["continuation"]["anchor"] == DATES[0]
    today = run(4, activated)
    assert today["flexible"]["mode"] == "active"
    assert today["positions"][0]["stock"] == B
    assert today["flexible"]["shadow_holdings"] == [A]
    assert today["reconciliation"]["status"] == "matched"
    assert today["flexible"]["cooldown"] == {A: 3}


def test_corrupt_parallel_book_cannot_corrupt_formal_account(sequence):
    run, _, _, _ = sequence
    old = run(2)
    damaged = deepcopy(old)
    damaged["_flexible"]["book"]["cash"] += 5
    result = run(3, damaged)
    assert result["flexible"]["mode"] == "blocked"
    assert result["plan"] == run(3, old)["plan"]
    assert result["status"] == "ready"


def test_zero_budget_still_keeps_next_open_audit(sequence):
    run, frame, _, _ = sequence
    frame.loc[(frame.stock == A) & (frame.date == DAYS[2]), "amount"] = 1.
    prior = run(3, run(2))
    plan = prior["_flexible"]["book"]["plan"]
    assert not any(x["delta_shares"] for x in plan["items"])
    assert plan["status"] == "ready"
    today = run(4, prior)
    assert [r["filled_shares"] for r in today["flexible"]["settlements"]] == [0, 0]


def test_new_model_and_same_day_rollover_break_the_chain(sequence):
    run, _, _, model = sequence
    old = run(2)
    model["lifecycle_revision"] += 1
    updated = run(3, old)
    assert updated["flexible"]["health"][0]["weak_days"] == 1
    assert updated["flexible"]["progress"]["days"] == 0
    assert not updated["flexible"]["actions"]
    assert updated["plan"]["rebalance_due"]
    model["lifecycle_revision"] += 1
    same = run(3, updated)
    assert same["cash"] == updated["cash"]
    assert same["flexible"]["health"][0]["weak_days"] == 1


def test_net_advantage_alone_cannot_unlock():
    account = dict(as_of=DATES[0], equity=100.)
    stats = perf.advance(None, [], account, account, {})
    stats.update(days=20, exits=10)
    higher = dict(account, equity=105.)
    assert not perf.summarize(stats, higher, account, False)[1]["eligible"]
    assert perf.summarize(stats, higher, account, True)[1]["eligible"]
    for fault in ({"days": 19}, {"exits": 9}, {"drawdown": -.01}):
        assert not perf.summarize({**stats, **fault}, higher, account, True)[1]["eligible"]


def test_disjoint_package_receipt_fails_closed(tmp_path, monkeypatch):
    from my_strategy.research_workbench import flexible_study as study
    monkeypatch.setattr(ev, "HOME", tmp_path)
    sample = dict(run_id="test", model_id="a", package_id="p", round_id="r", eligible=False)
    monkeypatch.setattr(study, "report", lambda _: sample)
    monkeypatch.setattr(ev, "_comparison", lambda _: {})
    ev.bind("test")
    assert ev.proposal(sample, 12)[1] is None
    assert ev.proposal(dict(sample, package_id="q"), 12)[1] is None
    with monkeypatch.context() as patch:
        patch.setattr(study, "report", lambda _: {**sample, "package_id": "q"})
        with pytest.raises(ValueError):
            ev.proposal(sample, 12)


def test_scheduler_uses_ready_session_and_dispatches_once(tmp_path, monkeypatch):
    from my_strategy.research_workbench import daily_report as dr, flexible_study as study
    monkeypatch.setattr(ev, "HOME", tmp_path)
    monkeypatch.setattr(ev, "QUEUE", tmp_path / "queue.json")
    monkeypatch.setattr(ev.evolution, "_state", lambda: dict(enabled=True, training_enabled=True, rag_round_enabled=True))
    monkeypatch.setattr(ev.evolution, "_latest_update", lambda: {})
    monkeypatch.setattr(ev.evolution, "_ready_target", lambda _: DATES[0])
    monkeypatch.setattr(ev.latent_api, "_process_token", lambda _: "token")
    entry = dict(status="partial", date=DATES[0])
    account = dict(model_id="test", package_id="p", status="ready")
    monkeypatch.setattr(dr, "_catalog", lambda: [entry])
    monkeypatch.setattr(dr, "_load_core", lambda _: dict(accounts=dict(production=account)))
    calls = []
    def start(args, **kwargs):
        calls.append(args)
        return SimpleNamespace(pid=42)
    monkeypatch.setattr(ev.research_queue.subprocess, "Popen", start)
    ev.recover()
    assert not calls
    entry["status"] = "ready"
    ev.recover()
    ev.recover()
    job = ev.latent_api._read(ev.QUEUE)
    assert len(calls) == 1 and calls[0][-1] == job["ticket"] and job["key"] == ev._key(account)
    assert job["attempt"] == 1 and job["state"] == "starting"
    job.update(attempt=3, started_at=0)
    ev.write_json(ev.QUEUE, job)
    ev.recover()
    assert len(calls) == 1 and ev.latent_api._read(ev.QUEUE)["state"] == "failed"
    account["package_id"] = "next"
    ev.recover()
    assert len(calls) == 2
    receipt = dict(implementation=ev.stable_hash(study._implementation()))
    ev.write_json(tmp_path / f"{ev._key(account)}.json", receipt)
    ev.write_json(ev.QUEUE, {})
    ev.recover()
    assert len(calls) == 2


def test_first_upgrade_reconstructs_verified_streak_without_crediting_observation_days(sequence, monkeypatch):
    from my_strategy.research_workbench import daily_report as dr
    run, _, scores, _ = sequence
    scores.iloc[[3, 6, 9]] = .52
    first = run(2)
    second = run(3, first)
    for account in (first, second):
        account.pop("_flexible")
        account.pop("flexible")
    catalog = [dict(run_id="second", date=DATES[2]), dict(run_id="first", date=DATES[1])]
    monkeypatch.setattr(dr, "_catalog", lambda: catalog)
    def read(entry):
        return dict(accounts=dict(production=second if entry == catalog[0] else first), source=dict(prior_run_id="first"))
    monkeypatch.setattr(dr, "_load_core", read)
    today = run(4, second)["flexible"]
    assert today["health"][0]["weak_days"] == 3
    assert today["actions"][0]["stock"] == A
    assert today["progress"]["days"] == 0
