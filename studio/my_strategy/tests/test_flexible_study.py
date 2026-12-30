"""Guarded development search, evidence checks and forward handoff boundaries."""
from dataclasses import asdict
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.research_workbench import flexible_analysis, flexible_evolution as evolution, flexible_study as study


def _rows(plans=None):
    results = []
    for plan in plans or study.trials(12):
        # The fixed-frequency controls win the raw ranking. Only A8 matches the eligible policy.
        value = 0.6 if plan.period != 12 or (plan.policy and plan.policy.weak_days == 4) else {
            "A0": 0.2, "A8": 0.3,
        }.get(plan.id, 0.1)
        for name, offset, cost in study._keys(plan):
            metrics = {k: value for k in study.allocation_grid.WEIGHTS}
            results.append({**metrics, "id": name, "offset": offset, "cost": cost, "net_return": value,
                            "valid": True, "exits": int(plan.policy is not None), "turnover": .12,
                            "annual_turnover": 30., "drawdown": -.15})
    return results


def test_ablation_and_sensitivity_are_unique_and_only_use_predeclared_development():
    plans = study.trials(12)
    assert tuple(study.ab.study.DEVELOPMENT) == ("oos_1", "oos_2")
    assert [p.id for p in plans[:9]] == [f"A{i}" for i in range(9)]
    assert len({(p.period, p.policy) for p in plans}) == len(plans)
    assert plans[0].policy is None
    assert plans[8].policy == study.Flexible()
    assert {p.period for p in plans} == {5, 8, 10, 12, 15, 20}
    assert {p.policy.weak_days for p in plans if p.policy} == {2, 3, 4, 5}
    assert {p.policy.severe_days for p in plans if p.policy} == {2, 3}
    assert {p.policy.min_hold for p in plans if p.policy} == {2, 3, 5, 8}
    assert {p.policy.cooldown for p in plans if p.policy} >= {2, 3, 5, 10}
    assert {p.policy.gap for p in plans if p.policy} == {.05, .10, .15, .20}
    assert {p.policy.weak_score for p in plans if p.policy} == {.40, .45, .50, .55, .60, .65}
    assert {p.policy.weak_rank for p in plans if p.policy} == {.20, .30, .40, .50, .60}
    assert [p.id for p in plans[-4:]] == ["J01", "J02", "J03", "J04"]
    assert len(plans) == 44 and sum(len(study._keys(p)) for p in plans) == 570
    result = study._rank(12, _rows())
    assert result["eligible"] and result["selected"]["id"] == "A8"
    assert result["leaderboard"][0]["id"] != "A8"


@pytest.mark.parametrize("fault", ["missing", "duplicate", "other_cost", "invalid_baseline", "nonfinite"])
def test_partial_ledger_invalidates_ranking(fault):
    rows = _rows()
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows.append(rows[0])
    elif fault == "other_cost":
        rows[0]["cost"] = "other"
    elif fault == "invalid_baseline":
        rows[0]["valid"] = False
    else:
        rows[0]["net_return"] = float("nan")
    with pytest.raises(ValueError):
        study._rank(12, rows)


def test_gate_counts_require_the_same_period_and_separate_diagnostics():
    rows = _rows()
    for row in rows:
        if row["id"] == "A8" and row["cost"] == "normal":
            row["net_return"] = .19
    record = study._rank(12, rows)
    gates = flexible_analysis.gate_counts(record)
    assert not record["eligible"] and gates["qualified"] == 0
    assert gates["comparable"] + gates["diagnostic"] == len(record["leaderboard"]) - 1
    assert gates["diagnostic"] > 0
    counts = {m["key"]: m["passed"] for m in gates["metrics"]}
    assert counts["net_return"] == 1 and counts["normal_return"] == 0
    assert counts["drawdown"] == gates["comparable"]


@pytest.mark.parametrize("fault", ["worst_phase", "normal", "risk", "execution", "no_exits"])
def test_validation_requires_phase_cost_drawdown_and_execution_proof(fault):
    rows = _rows()
    winner = [r for r in rows if r["id"] == "A8"]
    if fault == "worst_phase":
        winner[5]["net_return"] = 0.19
    elif fault == "normal":
        winner[-1]["net_return"] = 0.19
    elif fault == "risk":
        winner[0]["drawdown"] = -.25
    elif fault == "execution":
        winner[2]["valid"] = False
    else:
        winner[0]["exits"] = 0
    result = study._rank(12, rows)
    assert not result["eligible"] and result["selected"] is None


def test_study_receipt_binds_model_package_rule_and_period(monkeypatch):
    policy = study.Flexible()
    selected = {"period": 12, "policy": asdict(policy)}
    data = {"eligible": True, "model_id": "m", "package_id": "p", "selected": selected}
    monkeypatch.setattr(study, "report", lambda _: data)
    config = {"model_id": "m", "package_id": "p", "period": 12, "policy": policy}
    assert study.verified("r", **config)
    for field, value in (("model_id", "n"), ("package_id", "q"), ("period", 8), ("policy", study.Flexible(gap=.05))):
        assert not study.verified("r", **(config | {field: value}))
    data.update(eligible=False, selected=None)
    assert not study.verified("r", **config)


def test_report_rejects_tampered_or_unfinished_results(tmp_path, monkeypatch):
    monkeypatch.setattr(study.latent_api, "_run_folder", lambda run_id: tmp_path)
    status = tmp_path / "status.json"
    study.write_json(status, {"status": "running", "run_id": "r"})
    with pytest.raises(ValueError):
        study.report("r")
    study.write_json(status, {"status": "completed", "run_id": "r", "report_sha256": "0" * 64})
    study.write_json(tmp_path / "reports/summary.json", {"eligible": True})
    assert not study.verified("r", model_id="m", package_id="p", period=12, policy=study.Flexible())


def test_outcomes_conserve_partial_missing_and_unexpired_samples():
    dates = pd.bdate_range("2026-01-02", periods=4)
    signal = dates[0].date().isoformat()
    settlement = dates[1].date().isoformat()
    events = pd.DataFrame([
        dict(date=signal, stock="A", replacement="B", reason="连续走弱"),
        dict(date=signal, stock="C", replacement=None, reason="退出留现"),
        dict(date=signal, stock="D", replacement="E", reason="部分卖出"),
    ])
    trades = pd.DataFrame([dict(signal_date=signal, date=settlement, symbol=s, position_after=position,
                                action=action, price=10.) for s, action, position in
                           [("A", "SELL", 0), ("B", "BUY", 100), ("C", "SELL", 0), ("D", "SELL", 100)]])
    orders = trades.assign(stock=trades.symbol, status=["filled", "filled", "filled", "partial"])
    samples = {k: [] for k in (1, 3, 5, 10, 20)}
    details = []
    market = {d: ({}, {"A": SimpleNamespace(price=11.), "B": SimpleNamespace(price=13.)}) for d in dates}
    market[dates[1]][1]["C"] = SimpleNamespace(price=9.)
    study._outcomes(events, {"trades": trades, "orders": orders}, dates, market, samples, details)
    assert len(details) == 3 and details[2]["sale"] == "partial" and details[2]["outcomes"] == {}
    assert details[0]["outcomes"]["1"] == pytest.approx(.2)
    assert details[1]["outcomes"]["1"] == pytest.approx(.1)
    assert samples[1][0][1] and not samples[1][1][1] and samples[3][1] is None
    assert all(samples[n] == [] for n in (5, 10, 20))


@pytest.mark.parametrize("original", [True, False])
def test_dashboard_version_locked_summary_and_archived_nonpromotion(tmp_path, monkeypatch, original):
    monkeypatch.setattr(evolution, "HOME", tmp_path)
    monkeypatch.setattr(study.latent_api, "_run_folder", lambda run: tmp_path)
    assert study.dashboard("m", "p")["status"] == "pending"
    plans = study._original_trials(12) if original else study.trials(12)
    code = {"old.py": "archived"} if original else study._implementation()
    rows = _rows(plans)
    for r in rows:
        r.update(exit_requests=r["exits"], replacement_requests=0, horizons=[], fees=10., slippage=5.)
    origin = next(r for r in rows if r["id"] == "A8" and r["offset"] == 0 and r["cost"] == "double")
    detail = tmp_path / "reports/A8_00_double.json"
    study.write_json(detail, origin if original else {**origin, "events": [{"stock": "A"}]})
    origin["sha256"] = study.expert_replay._sha(detail)
    record = {**study._rank(12, rows, original=original), "run_id": "r", "model_id": "m", "package_id": "p",
              "round_id": "dev", "period": 12, "code": code, "weights": study.allocation_grid.WEIGHTS,
              "research_only": True, "periods": list(study.ab.study.DEVELOPMENT), "experiments": rows,
              "trials": [asdict(p) for p in plans]}
    summary = tmp_path / "reports/summary.json"
    study.write_json(summary, record)
    study.write_json(tmp_path / "status.json", dict(status="completed", run_id="r",
                                                   report_sha256=study.expert_replay._sha(summary)))
    receipt = {k: record[k] for k in ("model_id", "package_id", "run_id", "round_id", "eligible")}
    index = tmp_path / f"{evolution._key(record)}.json"
    study.write_json(index, {**receipt, "implementation": study.stable_hash(code),
                             "comparison": evolution._comparison(record)})
    result = study.dashboard("m", "p")
    assert result["trials"] == len(plans) and result["experiments"] == len(rows)
    assert result["status"] == ("archived" if original else "ready")
    assert result["selected"] == (None if original else "A8")
    brief = flexible_analysis.overview("m", "p", summary=True)
    assert brief["status"] == result["status"]
    assert brief["gates"] == result["gates"]
    assert brief["package_id"] == "p" and "leaderboard" not in brief
    assert brief["comparison"]["run_id"] == record["run_id"]
    assert result["eligible"] == (not original)
    assert result["events"] == ([] if original else [{"stock": "A"}])
    assert study.dashboard("m", "other")["status"] == "pending"
    if original:
        with pytest.raises(ValueError):
            study.report("r")
    study.write_json(detail, {"tampered": True})
    assert study.dashboard("m", "p")["status"] == "blocked"
    assert flexible_analysis.overview("m", "p", summary=True)["status"] == "blocked"
