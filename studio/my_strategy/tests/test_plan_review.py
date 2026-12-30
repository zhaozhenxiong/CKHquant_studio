"""Read-side reconciliation may never change a released plan."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from my_strategy.research_workbench import daily_report as dr, daily_risk


@pytest.fixture()
def pair(monkeypatch):
    day, tomorrow = "2026-12-22", "2026-12-23"
    plan = dict(status="ready", signal_date=day, execution_date=tomorrow, items=[
        dict(stock="A", name="*ST示例", status="ready", delta_shares=100, target_weight=.25, amount=730, industry="C"),
        dict(stock="B", name="正常", status="ready", delta_shares=-400, target_weight=.15, amount=600, industry="C")])
    identity = dict(status="ready", arm="candidate", cost="double", model_id="m", package_id="pkg",
                    lifecycle_revision=3, start="2025-03-01", initial_cash=1200000, commission_bps=3, slippage_bps=5)
    first = dict(run_id="first", date=day, next_day=tomorrow, source=dict(ledger_run_id="la"),
                 accounts={"production":dict(identity, as_of=day, ledger_run_id="la", plan=plan)})
    rows = [dict(stock="A", planned_shares=100, filled_shares=100, order_status="filled", reason="一致"),
            dict(stock="B", planned_shares=-400, filled_shares=-400, order_status="filled", reason="一致")]
    trades = [dict(signal_date=day, date=tomorrow, stock=r["stock"], shares=abs(r["filled_shares"]),
                   action="买入" if i == 0 else "卖出") for i, r in enumerate(rows)]
    orders = [dict(signal_date=day, date=tomorrow, stock=r["stock"], filled_shares=abs(r["filled_shares"]),
                   side="BUY" if i == 0 else "SELL", status="filled", run_id="lb") for i, r in enumerate(rows)]
    second = dict(run_id="next", date=tomorrow, source=dict(ledger_run_id="lb", prior_run_id="first", prior_day=day),
                  accounts={"production":dict(identity, as_of=tomorrow, ledger_run_id="lb", trades=trades,
                    order_records=orders, execution={"orders": 2}, reconciliation=dict(status="matched", items=rows))})
    monkeypatch.setattr(dr, "_load_core", lambda entry: second if entry["run_id"] == "next" else first)
    return first, second


def check(pair):
    first, second = pair
    catalog = [dict(date=x["date"], run_id=x["run_id"], status="ready") for x in (second, first)]
    return dr.plan_reviews(first, catalog, second["date"])["production"]["execution"]


def test_settlements_are_separate_from_frozen_plan(pair):
    original = deepcopy(pair)
    settled = check(pair)
    assert settled["status"] == "settled"
    assert settled["run_id"] == "next" and settled["items"][1]["filled_shares"] == -400
    assert pair == original
    first, second = pair
    assert dr.plan_reviews(first, [], first["date"])["production"]["execution"] is None
    assert dr.plan_reviews(first, [], second["date"])["production"]["execution"]["status"] == "unverified"


def _handover(pair, *, revision_only=False):
    _, second = pair
    account = second["accounts"]["production"]
    account.update(lifecycle_revision=4,
                   continuation=dict(anchor=second["date"], execution_package_id="pkg", execution_revision=3,
                                     source_ledger="la", prior_package_id="pkg", prior_revision=3))
    if not revision_only:
        account.update(package_id="pkg2", model_id="m2")
    return account


@pytest.mark.parametrize("revision_only", [False, True])
def test_next_day_handover_verified_by_opening_owner(pair, revision_only):
    _handover(pair, revision_only=revision_only)
    assert check(pair)["status"] == "settled"


def test_same_day_revision_follows_original_receipt(pair, monkeypatch):
    first, second = pair
    original = deepcopy(second)
    original["run_id"] = "opened"
    second["source"]["handover_run_id"] = "opened"
    _handover(pair, revision_only=True)
    monkeypatch.setattr(dr, "_load_core", lambda entry: entry)
    outcome = dr._execution(first, "production", [second, original, first], second["date"])
    assert outcome["status"] == "settled" and outcome["run_id"] == "opened"


@pytest.mark.parametrize("damage", [
    lambda a: a["continuation"].update(anchor="2026-12-22"),
    lambda a: a["continuation"].update(execution_revision=4),
    lambda a: a["continuation"].update(prior_revision=4),
    lambda a: a["continuation"].update(prior_package_id="pkg2"),
    lambda a: a["continuation"].update(execution_package_id="pkg2"),
    lambda a: a["continuation"].update(source_ledger="bad"),
    lambda a: a.update(commission_bps=1),
    lambda a: a.update(slippage_bps=1),
    lambda a: a.update(initial_cash=1),
    lambda a: a.pop("order_records"),
    lambda a: a["order_records"][0].update(signal_date="2026-12-21"),
    lambda a: a["trades"][0].update(shares=0),
])
def test_handover_without_evidence_not_settled(pair, damage):
    damage(_handover(pair))
    assert check(pair)["status"] == "unverified"


def test_research_never_uses_production_carry(pair):
    _handover(pair)
    first, second = pair
    for report in pair:
        report["accounts"]["research_best"] = report["accounts"].pop("production")
    outcome = dr.plan_reviews(first, [second, first], second["date"])
    assert outcome["research_best"]["execution"]["status"] == "unverified"


def test_rejected_and_partial_orders(pair):
    second = pair[1]["accounts"]["production"]
    second["reconciliation"]["status"] = "difference"
    second["trades"] = [dict(second["trades"][1], shares=200)]
    for i, state, count in ((0, "rejected", 0), (1, "partial", -200)):
        second["order_records"][i].update(status=state, filled_shares=abs(count))
        second["reconciliation"]["items"][i].update(order_status=state, filled_shares=count)
    assert check(pair)["status"] == "settled"


@pytest.mark.parametrize("mutation", [
    lambda x: x.update(model_id="other"),
    lambda x: x.update(package_id="other"),
    lambda x: x.update(cost="normal"),
    lambda x: x.update(as_of="2026-12-24"),
    lambda x: x.update(ledger_run_id="other"),
    lambda x: x["trades"][0].update(signal_date="2026-12-21"),
    lambda x: x["order_records"][0].update(side="SELL"),
    lambda x: x["order_records"][0].update(filled_shares=0),
    lambda x: x["reconciliation"]["items"].pop(),
    lambda x: x["reconciliation"]["items"][0].update(planned_shares=200),
])
def test_never_attach_unverified_orders(pair, mutation):
    mutation(pair[1]["accounts"]["production"])
    assert check(pair)["status"] == "unverified"


def test_unrelated_following_report_not_trusted(pair):
    pair[1]["source"]["prior_run_id"] = "unrelated"
    assert check(pair)["status"] == "unverified"


def test_replacement_and_bad_archive(pair, monkeypatch):
    first, second = pair
    newer = deepcopy(first)
    newer["run_id"] = "newer"
    second["source"]["prior_run_id"] = "newer"
    monkeypatch.setattr(dr, "_load_core", lambda e: second if e["run_id"] == "next" else newer)
    result = dr.plan_reviews(first, [second, newer, first], second["date"])["production"]["execution"]
    assert result["status"] == "replaced"
    monkeypatch.setattr(dr, "_load_core", lambda e: (_ for _ in ()).throw(ValueError("corrupt")))
    assert check(pair)["status"] == "unverified"


def test_previous_holdings_do_not_expose_old_plans(pair, monkeypatch):
    first, second = pair
    account = first["accounts"]["production"]
    account.update(equity=100, cash=25, label="model", positions=[dict(stock="A", shares=5, risk="hidden")])
    old = dr.last_holdings(second["date"], [dict(first, status="ready")])
    assert old["date"] == first["date"] and old["run_id"] == first["run_id"]
    assert "plan" not in old["accounts"]["production"]
    assert "risk" not in old["accounts"]["production"]["positions"][0]
    assert dr.last_holdings(first["date"], [dict(first, status="ready")]) is None
    account["as_of"] = "2026-12-21"
    assert dr.last_holdings(second["date"], [dict(first, status="ready")]) is None


def test_latest_partial_close_has_independently_verified_holdings(pair, monkeypatch):
    first, second = pair
    a = first["accounts"]["production"]
    a.update(equity=100, cash=25, label="model", positions=[])
    first["accounts"]["research_best"] = dict(status="blocked")
    first["status"] = "partial"
    same_day = dict(deepcopy(first), run_id="replaced", status="ready")
    older = dict(deepcopy(first), date="2026-12-21", run_id="old", status="ready")
    older["accounts"]["production"]["as_of"] = older["date"]
    catalog = [dict(second, status="ready"), first, same_day, older]
    monkeypatch.setattr(dr, "_load_core", lambda e: e)
    old = dr.last_holdings(second["date"], catalog)
    assert old["run_id"] == "first" and set(old["accounts"]) == {"production"}
    for change in [dict(status="blocked"), dict(as_of="2026-12-20"), dict(ledger_run_id="lb")]:
        first["accounts"]["production"] = dict(a, **change)
        assert dr.last_holdings(second["date"], catalog) is None
    first["accounts"]["production"] = a
    first["status"] = "failed"
    assert dr.last_holdings(second["date"], catalog) is None
    first["status"] = "partial"
    monkeypatch.setattr(dr, "_load_core", lambda e: (_ for _ in ()).throw(ValueError("corrupt")) if e is first else e)
    assert dr.last_holdings(second["date"], catalog) is None


def test_plan_risk_only_uses_prior_evidence(pair, monkeypatch):
    first = pair[0]
    plan = first["accounts"]["production"]["plan"]
    def event(stock, kind, day):
        assert stock == "A" and kind == "risk_warning" and day.isoformat() == first["date"]
        return None
    evidence = SimpleNamespace(event=event)
    risk = daily_risk.proposed_buys(plan, evidence)
    assert risk["unknown"] == risk["hints"] == 1 and risk["confirmed"] == 0
    assert risk["hint_weight"] == .25 and risk["hint_amount"] == 730
    assert risk["max_stock"] == .25 and risk["max_industry"] == .40
    evidence.event = lambda *args: object()
    assert daily_risk.proposed_buys(plan, evidence)["confirmed"] == 1
    assert daily_risk.proposed_buys(dict(plan, status="hold"), evidence) is None
