"""Personal rotation must never rewrite the user's simulated or manually supplied portfolio."""
from copy import deepcopy
from dataclasses import asdict, replace

import pandas as pd
import pytest

from my_strategy.core.run_context import RunContext
from my_strategy.latent_quant.flexible import Flexible, observe
from my_strategy.latent_quant.market_evidence import MarketEvidence
from my_strategy.research_workbench import intent_engine as engine, intent_prices as prices, intent_rotation


A, B, C, NEW = "002436.SZ", "002156.SZ", "002579.SZ", "688156.SH"
D = ["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24"]
CONTEXT = RunContext("fixture", D[-1], "test", "fixture", "test")


@pytest.fixture
def tape(monkeypatch):
    symbols = [A, B, C, NEW]
    data = prices.Tape(D, "2026-12-25", {(d,s):prices.Bar(10.,10.,1., "sz_main", "C39", 10., 1000000.)
        for d in D for s in symbols}, {d:100.+i for i,d in enumerate(D)},
        {s:s for s in symbols}, MarketEvidence({},{}), pools=dict(zip(D,[3760,3768,3765,3767])))
    rows = [
        [(.50,1800),(.56,1500),(.57,1400)],
        [(.4086,2896),(.446,2435),(.4425,2488)],
        [(.3815,3137),(.4472,2361),(.3921,3023)],
        [(.5419,1274),(.4153,2688),(.4356,2441)]]
    data.scores = {(d,s):value for d,values in zip(D,rows) for s,value in zip(symbols,values)}
    data.scores.update({(d,NEW):(.98,1) for d in D})
    data.full = {d:100000. for d in D}
    monkeypatch.setattr(prices, "load", lambda *args, **kwargs:deepcopy(data))
    return data


def cfg(**kwargs):
    return dict(dict(id="test", name="独立演算", initial_cash=100000., model="production",
        mode="backtest", rebalance=0, policy="equal", fee_bps=3.,slippage_bps=5.,
        cash_buffer=.01, max_weight=1., industry_limit=1.,
        events=[dict(type="allocation", date=D[0], items=[dict(stock=s) for s in (A,B,C)])]), **kwargs)


def run(**kwargs):
    return engine.build(cfg(**kwargs), D[-1], CONTEXT)


def test_sparse_full_pool_ranks_and_queue(tape):
    report = run()
    v = report["rotation"]
    assert v["status"]=="ready" and "simulation" not in v
    assert v["pool"] == 3767 and len(v["health"]) == 3
    assert v["records"][2]["actions"][0]["stock"] == A
    assert [r["stock"] for r in v["health"] if r["status"] == "queued"] == [A,C]
    assert v["exits"] == [B]
    assert len(report["trades"]) == 3
    data = next(h for h in v["health"] if h["stock"] == A)
    assert (data["rank"], data["severe_days"], data["weak_days"]) == (1274,0,3)


def test_trial_does_not_change_any_original_fills_or_cash(tape):
    original = run()
    alt = run(rotation=dict(mode="simulate"))
    for key in ("history","trades","positions","orders","plan","equity","cash"):
        assert original[key] == alt[key]
    sim = alt["rotation"]["simulation"]
    assert [x["key"] for x in alt["comparisons"]][-2:] == ["flexible","fixed"]
    assert {p["stock"] for p in sim["positions"]} == {B,C}
    last = sim["trades"][-1]
    assert (last["signal_date"],last["date"],last["action"],last["stock"]) == (D[2],D[3],"SELL",A)
    assert sim["cash"] > alt["cash"]
    assert not sim["actions"][0]["replacement"]
    assert run(rotation=dict(mode="simulate")) == alt


@pytest.mark.parametrize("scope",["reserve","market"])
def test_explicit_pool_and_halted_sell_blocks_paired_buy(tape,scope):
    options = dict(mode="simulate", scope=scope, reserve=[NEW] if scope=="reserve" else [])
    trial = run(rotation=options)["rotation"]["simulation"]
    assert [(t["action"],t["stock"]) for t in trial["trades"][-2:]]==[("SELL",A),("BUY",NEW)]
    assert trial["records"][2]["actions"][0]["replacement"] == NEW
    tape.bars[D[3], A] = replace(tape.bars[D[3], A], trade_open=9.)
    blocked = run(rotation=options)["rotation"]["simulation"]
    assert len(blocked["trades"]) == 3 and len(blocked["orders"]) == 5
    assert blocked["orders"][-1]["reason"] == "配对卖出未完成，取消替代买入"
    assert {p["stock"] for p in blocked["positions"]} == {A,B,C}


def test_no_admission_without_prior_rank_or_liquidity(tape):
    options = dict(mode="simulate",scope="market")
    tape.scores[D[1],NEW] = (.75,405)
    assert not run(rotation=options)["rotation"]["records"][2]["actions"][0]["replacement"]
    tape.scores[D[1],NEW] = (.95,1)
    tape.bars[D[2],NEW] = replace(tape.bars[D[2],NEW], volume=200)
    assert not run(rotation=options)["rotation"]["records"][2]["actions"][0]["replacement"]


def test_partial_sale_prevents_buy_and_does_not_start_cooldown(tape):
    tape.bars[D[2],A] = replace(tape.bars[D[2],A], volume=10000.)
    sim = run(rotation=dict(mode="simulate",scope="market"))["rotation"]["simulation"]
    assert sim["orders"][-2]["status"] == "partial" and sim["orders"][-2]["filled_shares"] == 200
    assert sim["orders"][-1]["status"] == "blocked"
    assert A not in sim["cooldown"]


def test_policy_alias_or_pool_gap_interrupts_confirmation(tape):
    pins = {d:prices._pin(tape, [A,B,C], d) for d in D}
    pins[D[1]]["package_id"]="previous"
    tape.source["signals"] = pins
    assert not run()["rotation"]["records"][2]["actions"]
    pins[D[1]]["package_id"]=None
    pins[D[1]]["pool_size"]=None
    assert not run()["rotation"]["records"][2]["actions"]
    pins[D[1]]["pool_size"]=3768
    pins[D[2]]["missed_open"]=True
    sim = run(rotation=dict(mode="simulate"))["rotation"]["simulation"]
    assert len(sim["trades"]) == 3 and "晚于" in sim["records"][2]["message"]


def test_follow_uses_only_sealed_active_policy(tape):
    options = dict(mode="follow")
    pins = {d:prices._pin(tape, [A,B,C], d) for d in D}
    tape.source["signals"] = pins
    assert len(run(rotation=options)["rotation"]["simulation"]["trades"]) == 3
    for day in D[1:]:
        pins[day]["rotation"]["active"]=dict(version="v1",policy=asdict(Flexible()))
    assert len(run(rotation=options)["rotation"]["simulation"]["trades"]) == 4


def test_historical_follow_binds_timely_scores_and_rule_each_day(tape,monkeypatch):
    from my_strategy.research_workbench import daily_report

    options = dict(mode="follow",limit=3)
    catalog = [dict(date=D[2],run_id="late")] + [dict(date=d,run_id=d) for d in D]
    monkeypatch.setattr(daily_report,"_catalog",lambda:catalog)
    published = dict(tape.scores)
    # A refreshed final model is excellent on D1, while the real D1 publication was weak.
    tape.scores[D[1],A] = (.9,5)

    def read(old, symbols, role, *, bound_run):
        day, = old.days
        stamp = D[3]+"T09:30:00+08:00" if bound_run=="late" else day+"T18:00:00+08:00"
        old.source.update(report_run=bound_run, report_date=day, report_created_at=stamp,
                          model_id="formal", package_id="package", ledger_run_id="ledger-"+day)
        old.account.update(flexible=dict(mode="active",as_of=day,policy=asdict(Flexible(limit=1)),version="v1"))
        old.pools[day] = tape.pools[day]
        old.scores.update({(day,s):published[day,s] for s in symbols})

    monkeypatch.setattr(prices,"_model",read)
    result = run(rotation=options)
    trial = result["rotation"]["simulation"]
    assert len(result["trades"]) == 3 and "signals" not in result["source"]
    assert len(trial["trades"]) == 4
    assert trial["trades"][-1]["stock"] == A
    assert [r["report_run"] for r in trial["records"]] == D
    assert all(r["rule_version"]=="v1" for r in trial["records"])
    assert len(trial["records"][2]["actions"]) == 1
    catalog.pop(2)  # no publication on the first day of weakness
    missing = run(rotation=options)["rotation"]
    assert missing["status"] == "partial" and missing["skipped"] == 1
    assert "当日无" in missing["records"][1]["message"]
    assert not missing["records"][2]["actions"]
    assert len(missing["simulation"]["trades"]) == 3
    catalog.pop(2)  # only a late reissue exists for D2
    late = run(rotation=options)["rotation"]
    assert late["skipped"] == 2 and "晚于" in late["records"][2]["message"]
    catalog.clear()
    absent = run(rotation=options)["rotation"]
    assert absent["skipped"] == 4 and "simulation" not in absent


def test_explicit_target_precedes_trigger_and_is_not_limited(tape):
    events = cfg()["events"] + [dict(type="allocation",date=D[2],items=[])]
    v = run(events=events,rotation=dict(mode="simulate",limit=1))["rotation"]
    assert "个人目标" in v["records"][2]["message"] and not v["records"][2]["actions"]
    assert not v["simulation"]["positions"] and len(v["simulation"]["trades"])==6


def test_daily_limit_and_score_gap_cannot_repurchase_cooling_stock(tape):
    report = run(rotation=dict(mode="simulate",limit=2))
    assert len(report["rotation"]["records"][2]["actions"]) == 2
    tape.pools.pop(D[-1])
    sim = run(rotation=dict(mode="simulate"),rebalance=3)["rotation"]["simulation"]
    assert next(row for row in sim["plan"]["items"] if row["stock"]==A)["delta_shares"] == 0


def test_old_read_only_preview_matches_and_detects_disagreement(tape):
    orig = run()
    orig["source"]["report_run"] = "same"
    tape.source["report_run"]="same"
    old = deepcopy(orig)
    assert intent_rotation.preview(cfg(),orig)["exits"] == [B]
    assert orig == old
    orig["history"][1]["equity"] -= 1
    assert intent_rotation.preview(cfg(),orig)["status"]=="blocked"


def test_prior_pin_never_mutated_by_compatibility_metadata(tape):
    old = dict(date=D[0],source=dict(signals={D[0]:dict(scores={A:[.5,1800]},equity=100.)}))
    tape.days = D[:1]
    prices.freeze_signals(tape,[A],"production",old,"9999-12-31")
    tape.source["signals"][D[0]]["pool_size"] = 3760
    assert "pool_size" not in old["source"]["signals"][D[0]]


def test_unchanged_regular_anchor_and_quarantine(tape):
    report = run(rotation=dict(mode="simulate"), rebalance=3)
    sim = report["rotation"]["simulation"]
    assert sim["records"][2]["actions"][0]["stock"] == A
    assert sim["cooldown"][A] == 3
    assert next(row for row in sim["plan"]["items"] if row["stock"]==A)["delta_shares"] == 0


@pytest.mark.parametrize("bad",[
    {"pool_size":1}, {"pool_size":True}, {"ranks":{A:3,B:3}},
    {"scores":{A:.95,B:.96}}, {"scores":{A:.95,B:float("inf")}},
    {"stocks":[B,A]}, {"scores":{A:.95}}])
def test_sparse_ranks_checked_before_use(bad):
    cache = dict(stocks=[A,B], ranks={A:3,B:1300}, scores={A:.95,B:.4}, pool_size=2000)
    cache.update(bad)
    with pytest.raises(ValueError, match="sparse"):
        observe(Flexible(),pd.Timestamp(D[0]),None,set(),set(),{},{},None,set(),cache=cache)
