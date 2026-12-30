"""Isolated checks for close-sized, next-open personal portfolio accounting."""
from copy import deepcopy

import pandas as pd
import pytest

from my_strategy.core.run_context import RunContext
from my_strategy.latent_quant.market_evidence import MarketEvidence
from my_strategy.research_workbench import intent_engine as engine, intent_prices as prices


A, B = "000001.SZ", "002436.SZ"
D = ["2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02"]
CTX = RunContext("fixture", D[-1], "test", "fixture", "test")


def bar(price=10., *, opening=None, factor=1., board="sz_main"):
    return prices.Bar(opening or price, price, factor, board, "C39")


def allocation(i, *items):
    return dict(type="allocation", date=D[i], items=list(items))


def cfg(**changes):
    conf = dict(id="sample", name="组合", mode="track", policy="equal", rebalance=0,
                model="production", initial_cash=10000, fee_bps=3, slippage_bps=5,
                max_weight=1., industry_limit=1., cash_buffer=0.,
                events=[allocation(0, dict(stock=A))])
    return {**conf, **changes}


@pytest.fixture()
def tape(monkeypatch):
    data = prices.Tape(D, "2026-12-03", {(d,s):bar() for d in D for s in (A,B)},
        {d: 100.+i for i,d in enumerate(D)}, {A:"银行", B:"制造"}, MarketEvidence({},{}),
        scores={(d,s):(.8-i/10,i+1) for d in D for i,s in enumerate((A,B))},
        full={d:10000.-i for i,d in enumerate(D)})
    def load(symbols, start, end, role):
        part = deepcopy(data)
        part.days = [d for d in D if start <= d <= end]
        part.next_day = next((d for d in D if d > end), data.next_day)
        return part
    monkeypatch.setattr(prices,"load",load)
    return data


def run(config, end=D[-1]):
    return engine.build(config, end, CTX)


def test_no_future_prices_or_instructions_and_fees(tape):
    config = cfg()
    plan = run(config,D[0])
    assert not plan["trades"] and plan["plan"]["items"][0]["delta_shares"] == 900
    config["events"].append(allocation(2, dict(stock=B)))
    tape.bars[D[1],A] = bar(9.5, opening=10.2)
    assert run(config,D[0]) == plan
    result = run(config)
    first = result["trades"][0]
    assert first["signal_date"] == D[0] and first["date"] == D[1]
    assert first["price"] == pytest.approx(10.2 * 1.0005)
    assert first["shares"] == 900 and first["fee"] > 5 and first["slippage"] > 0
    assert all(r["date"] > r["signal_date"] for r in result["trades"])
    assert result["trades"][1]["action"] == "SELL"
    assert result["trades"][1]["date"] == D[3]
    assert all(t["run_id"] == "fixture" for t in result["trades"])
    assert result["fees"] == pytest.approx(sum(d["fees"] for d in result["history"]))
    assert result["total_pnl"] == pytest.approx(sum(r["total_pnl"] for r in result["attribution"]))
    assert result["benchmark_return"] == pytest.approx(.03)
    assert {p["period"] for p in result["periods"]} == {"week","month","quarter"}
    assert len([p for p in result["periods"] if p["period"] == "month"]) == 2


def test_cash_and_manual_securities_transfer_not_performance(tape):
    config = cfg(mode="manual",initial_cash=0,events=[
        allocation(0,dict(stock=A,shares=100,cost=8)),
        dict(date=D[1],type="flow",amount=3000),dict(date=D[1],type="flow",amount=-2000),
        allocation(2,dict(stock=A,shares=200,cost=9)),allocation(3)])
    tape.bars[D[1],A] = bar(11.)
    tape.bars[D[2],A] = tape.bars[D[3],A] = bar(11.)
    partial = run(config,D[1])
    assert partial["positions"][0]["pnl"] == 300
    assert partial["positions"][0]["daily_pnl"] == 100
    result = run(config)
    assert result["total_return"] == pytest.approx(.1)
    assert result["total_pnl"] == pytest.approx(100)
    assert not result["trades"] and not result["positions"] and result["cash"] == 1000
    assert result["history"][2]["flow"] == 1100
    assert result["history"][3]["flow"] == -2200


def test_corporate_adjustment_applies_only_to_prior_holders(tape):
    tape.bars[D[1],A] = bar(5.,factor=2)
    manual = run(cfg(mode="manual",initial_cash=0,events=[allocation(0,dict(stock=A,shares=100,cost=8))]),D[1])
    assert manual["positions"][0]["shares"] == 200
    assert manual["positions"][0]["cost_price"] == 4
    assert manual["total_return"] == 0 and manual["adjustments"][0]["ratio"] == 2
    buy = run(cfg(),D[1])
    assert buy["trades"][0]["shares"] == 1800
    assert not buy["adjustments"]


@pytest.mark.parametrize("action",["suspended","limit","delisted"])
def test_halted_or_limit_at_open_rejects_order(tape, action):
    if action == "limit":
        tape.bars[D[1],A] = bar(10.5,opening=11.)
    else:
        tape.states[A,pd.Timestamp(D[1])] = action, "fixture"
        del tape.bars[D[1],A]
    result = run(cfg(),D[1])
    assert result["orders"][0]["status"] == "blocked"
    assert not result["trades"] and result["equity"] == 10000


def test_limit_down_cannot_exit(tape):
    tape.bars[D[2],A] = bar(9.)
    result = run(cfg(events=[allocation(0,dict(stock=A)),allocation(1)]),D[2])
    assert result["orders"][-1]["status"] == "blocked"
    assert result["positions"][0]["shares"] == 900


def test_model_order_and_missing_model_never_changes_equal(tape):
    config = cfg(policy="model", events=[allocation(0,dict(stock=B),dict(stock=A))])
    result = run(config)
    assert result["trades"][0]["stock"] == A
    assert result["trades"][0]["target_weight"] == pytest.approx(2/3)
    assert all(c["status"] == "ready" for c in result["comparisons"])
    del tape.scores[D[0],B]
    with pytest.raises(ValueError,match="冻结评分"):
        run(config)
    result = run(dict(config,policy="equal"))
    assert next(c for c in result["comparisons"] if c["key"]=="model")["status"]=="unavailable"


def test_equal_scores_are_not_weighted_by_code(tape):
    tape.scores[D[0], B] = (tape.scores[D[0], A][0], 2)
    report = run(cfg(policy="model", events=[allocation(0,dict(stock=A),dict(stock=B))]))
    assert {t["stock"]: t["target_weight"] for t in report["trades"]} == {A: .5, B: .5}


def test_industry_single_stock_and_lot_limits(tape):
    result = run(cfg(events=[allocation(0,dict(stock=A),dict(stock=B))],industry_limit=.5,max_weight=.4))
    assert sum(r["target_weight"] for r in result["trades"]) == pytest.approx(.5)
    assert all(r["shares"] == 200 for r in result["trades"])
    assert not run(cfg(initial_cash=100))["trades"]


def test_unknown_bar_never_treated_as_suspension(tape):
    del tape.bars[D[2],A]
    with pytest.raises(ValueError,match="估值"):
        run(cfg())
    tape.states[A,pd.Timestamp(D[2])] = "suspended","fixture"
    assert "停牌" in run(cfg(),D[2])["positions"][0]["status"]


@pytest.mark.parametrize("changes",[
    dict(initial_cash=-1),dict(slippage_bps=float("inf")),dict(rebalance=-1),
    dict(events=[allocation(0,dict(stock=A),dict(stock=A))]),
    dict(events=[allocation(0,dict(stock="000001"))]),
    dict(policy="weight",events=[allocation(0,dict(stock=A,weight=.6),dict(stock=B,weight=.5))]),
    dict(events=[allocation(0,dict(stock=A)),dict(type="flow",date=D[1],amount=-10000)]),
])
def test_bad_instructions_rejected(tape,changes):
    with pytest.raises(ValueError):
        run(cfg(**changes))


def test_initial_close_scores_without_fake_positions_or_returns(tape):
    report = run(cfg(policy="model"), D[0])
    assert report["total_return"] == report["pnl"] == report["market_value"] == 0
    assert report["equity"] == report["cash"] == 10000
    assert not report["trades"] and not report["positions"] and not report["attribution"]
    assert report["plan"]["execution_date"] == D[1]
    assert report["plan"]["items"][0]["rank"] == 1
    assert report["plan"]["items"][0]["score"] == .8
    assert all(c["total_return"] == 0 for c in report["comparisons"])
    empty = run(cfg(events=[allocation(0)]))
    assert not empty["positions"] and not empty["plan"]["items"] and empty["cash"] == 10000


def test_historical_scores_bind_to_selected_role_and_ledger(monkeypatch):
    from my_strategy.research_workbench import daily_report, market_decisions, production_backtest_visuals

    reports = []
    for cut in [3, 1]:
        day = D[cut]
        common = dict(as_of=day, ledger_run_id="ledger", package_id="p", status="ready",
                      history=[dict(date=d, equity=100+i) for i,d in enumerate(D[:cut+1])])
        accounts = {"production":dict(**common, arm="baseline", model_id="prod"),
                    "research_best":dict(**common, arm="candidate", model_id="research")}
        reports.append(dict(date=day,source={"ledger_run_id":"ledger"},accounts=accounts,run_id="report-"+day))
    monkeypatch.setattr(daily_report,"_catalog",lambda:reports)
    monkeypatch.setattr(daily_report,"_load",lambda r:r)
    monkeypatch.setattr(production_backtest_visuals,"open_run",lambda run:run)

    def read(run, arm, table):
        assert run == "ledger" and table == "score_components"
        rows = [dict(stock=s,date=d,score=.4 if s == B else .8 if arm == "baseline" else .2,
                     signal_eligible=True) for d in D for s in (A,B)]
        return pd.DataFrame(rows)

    monkeypatch.setattr(market_decisions,"read",read)
    data = prices.Tape(D[:2], D[2], {}, {}, {}, MarketEvidence({},{}))
    prices._model(data,[A],"production")
    assert data.source["report_date"] == D[1] and data.source["arm"] == "baseline"
    assert data.scores == {(d,A):(.8,1) for d in D[:2]}
    prices._model(data,[A],"research_best")
    assert data.source["model_id"] == "research" and data.source["arm"] == "candidate"
    assert data.scores == {(d,A):(.2,2) for d in D[:2]}
    reports[-1]["source"]["ledger_run_id"] = "foreign"
    with pytest.raises(ValueError,match="模型账本不一致"):
        prices._model(data,[A],"research_best")


def test_tracking_pins_old_ranks_when_production_reverses():
    data = prices.Tape(D[:2], D[2], {}, {}, {}, MarketEvidence({},{}),
                       scores={(d,A):(.1,2) for d in D[:2]} | {(d,B):(.9,1) for d in D[:2]},
                       full={D[0]:500,D[1]:550}, source={"report_run":"new","package_id":"B"})
    old = dict(date=D[0], source={"signals":{D[0]:dict(equity=100,package_id="A",
                      scores={A:[.8,1], B:[.2,2]})}})
    prices.freeze_signals(data, [A,B], "production", old, "9999-12-31")
    assert data.scores[D[0],A] == (.8,1) and data.scores[D[1],A] == (.1,2)
    assert data.source["signals"][D[0]]["package_id"] == "A" and data.full[D[0]] == 100
    assert data.source["signals"][D[1]]["package_id"] == "B"


def test_only_unbound_holes_can_be_repaired_and_only_from_their_own_close(monkeypatch):
    from my_strategy.research_workbench import daily_report
    data = prices.Tape(D[:3], D[3], {}, {}, {}, MarketEvidence({},{}),
                       scores={(d,A):(.1,2) for d in D[:3]}, full={d:500 for d in D[:3]},
                       source=dict(report_run="new", package_id="B", report_date=D[2]))
    old = dict(date=D[1], source={"signals":{
        D[0]:dict(report_run="real", equity=100, package_id="A", scores={}),
        D[1]:dict(report_run=None, equity=None, package_id=None, scores={})}})
    monkeypatch.setattr(daily_report, "_catalog", lambda: [dict(date=D[1], run_id="day1")])

    def exact(tape, symbols, role, *, bound_run):
        assert bound_run == "day1" and tape.days == [D[1]]
        tape.source.update(report_run=bound_run, report_date=D[1], package_id="A")
        tape.scores[D[1],A] = (.7,1)
        tape.full[D[1]] = 110

    monkeypatch.setattr(prices, "_model", exact)
    prices.freeze_signals(data, [A], "production", old, "9999-12-31")
    assert (D[0],A) not in data.scores and data.full[D[0]] == 100
    assert data.scores[D[1],A] == (.7,1) and data.full[D[1]] == 110
    assert data.source["signals"][D[1]]["report_run"] == "day1"
    assert data.scores[D[2],A] == (.1,2)


def test_late_report_cannot_invent_a_model_order_after_open(tape, monkeypatch):
    from my_strategy.research_workbench import daily_report
    tape.model_error = "等待日报"
    tape.scores.clear()
    tape.full.clear()
    early = run(cfg(policy="model"),D[0])
    assert early["plan"]["status"] == "pending" and not early["positions"]
    tape.model_error = ""
    tape.source = dict(report_run="today",report_date=D[1],model_id="new")
    tape.scores[D[1],A] = (.8,1)
    tape.full[D[1]] = 101.
    monkeypatch.setattr(daily_report, "_catalog", lambda: [dict(date=D[0], run_id="yesterday")])

    def late(tape, symbols, role, *, bound_run):
        tape.source.update(report_run=bound_run, report_date=D[0], model_id="old",
                           report_created_at=D[1]+"T09:31:00+08:00")
        tape.scores[D[0],A] = (.7,1)
        tape.full[D[0]] = 100.

    monkeypatch.setattr(prices, "_model", late)
    latest = run(cfg(policy="model",_previous=early), D[1])
    assert not latest["trades"] and not latest["orders"] and latest["cash"] == early["cash"]
    assert latest["source"]["signals"][D[0]]["missed_open"]
    assert any("未执行" in risk["message"] for risk in latest["risks"])


def test_unscored_tracked_target_blocks_only_that_plan_and_never_invents_an_order(tape):
    config = cfg(policy="model", rebalance=1, events=[allocation(0,dict(stock=A),dict(stock=B))])
    del tape.scores[D[1],B]
    report = run(config,D[1])
    assert report["positions"] and len(report["trades"]) == 2
    assert report["plan"]["status"] == "blocked" and B in report["plan"]["message"]
    assert all(row["delta_shares"] == 0 for row in report["plan"]["items"])
    with pytest.raises(ValueError,match="冻结评分"):
        run(dict(config,mode="backtest"),D[1])
    tape.scores[D[1],B] = (.99,1)
    later = run(dict(config,_previous=report),D[2])
    assert later["orders"] == report["orders"] and later["history"][:-1] == report["history"]


def test_first_session_model_out_of_pool_keeps_cash_with_explicit_status(tape, monkeypatch):
    tape.account = dict(model_id="fixture")
    tape.source.update(report_run="close", report_date=D[0], account="production", model_id="fixture")
    del tape.scores[D[0],A]
    monkeypatch.setattr(prices,"_snapshot",lambda *args:dict(rows={A:dict(rank=None,score=None)}))
    report = run(cfg(policy="model"),D[0])
    assert report["score_state"] == "unavailable" and report["cash"] == report["equity"] == 10000
    assert report["plan"]["status"] == "blocked" and "未进入" in report["score_message"]
    assert report["source"]["signals"][D[0]]["blocked_scores"] == [A]


def test_archive_tail_bounds_and_conflict_detection(tmp_path):
    path, tail = tmp_path/"archive.parquet", tmp_path/"tail.parquet"
    rows = pd.DataFrame(dict(stock=[A,A,A,B], date=D, close=[1.,2.,3.,4.]))
    rows.to_parquet(path)
    rows["date"] = pd.to_datetime(rows.date).dt.date
    rows.to_parquet(tail)
    result = prices._bounded([path,tail],["close"],[A],D[1],D[1])
    assert len(result) == 1 and result.iloc[0].close == 2
    rows.loc[1,"close"] = 5.
    rows.to_parquet(tail)
    with pytest.raises(ValueError,match="冲突"):
        prices._bounded([path,tail],["close"],[A],D[1],D[1])
