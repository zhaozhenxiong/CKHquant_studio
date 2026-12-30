"""Drive the actual market context and detail endpoints across a model/ledger split."""
from urllib.parse import parse_qs, urlsplit
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.research_workbench import daily_report, market_context as market, market_quotes, latent_api
from my_strategy.model_registry import strategy_lifecycle

DAY, PRIOR, NEXT = "2026-12-21", "2026-12-18", "2026-12-22"
RUN, REPORT = "close-ledger", "published-close"
LIVE, RESEARCH = "1"*64, "2"*64
LEGACY, CARRIER = "3"*16, "4"*16


@pytest.fixture
def ledger(monkeypatch):
    def account(package, model, arm, equity):
        return dict(package_id=package, model_id=model, label=arm, cost="double", lifecycle_revision=2,
                    as_of=DAY, status="ready", ledger_run_id=RUN, arm=arm, positions=[
                        dict(stock="000001.SZ", shares=100, market_value=100, industry="A01", stranded_delisted=False)],
                    equity=equity, cash=equity-100, fees=0., market_value=100, net_return=0., stranded_value=0.,
                    plan=dict(status="ready", signal_date=DAY, execution_date=NEXT, rebalance_due=True,
                              items=[dict(stock="000001.SZ", industry="A01", action="卖出", requested_shares=100)]))
    versions = {k:dict(package_id=v, revision=2) for k,v in (("production",LIVE),("research_best",RESEARCH))}
    data = dict(run_id=REPORT, date=DAY, next_day=NEXT, accounts={
        "production":account(LIVE,LEGACY,"baseline",200), "research_best":account(RESEARCH,CARRIER,"candidate",300)},
        source=dict(date=DAY, model_id=CARRIER, ledger_run_id=RUN, versions=versions))
    def read(arm, table):
        equity = 200 if arm == "baseline" else 300
        if table == "daily":
            return pd.DataFrame([dict(date=d, fold="confirmation", equity=equity, cash=equity-100, market_value=100,
                                      net_return=0., fees=0., finite_scores=1) for d in [PRIOR,DAY]])
        if table == "positions":
            return pd.DataFrame([dict(date=d,fold="confirmation", stock="000001.SZ", shares=100,
                                      position_state="active", market_value=100) for d in [PRIOR,DAY]])
        return pd.DataFrame(columns=["date","fold","signal_date"])
    def decision(source,arm,table,day=None):
        return pd.DataFrame([dict(date=day,fold="confirmation",stock="000001.SZ",industry="A01",
                                  global_rank=1, score=.6 if day==DAY else .4)]) if table=="selection_candidates" else None
    settings = dict(start=PRIOR,end=DAY,model_id=CARRIER,package_id=RESEARCH,cost="double",symbols=[],
                    selection="research_best",lifecycle_revision=2)
    src = SimpleNamespace(source_type="run", run_id=RUN, cost="double", model_id=CARRIER, read=read,
        report=dict(settings=settings, package_id=RESEARCH, label="研究归档", end=DAY), accounts=("baseline","candidate"),
        folds=[dict(id="confirmation", start=PRIOR, end=DAY)], downloads=lambda account:{})
    live = {k:dict(v) for k,v in versions.items()}
    monkeypatch.setattr(strategy_lifecycle,"resolve",lambda role:live[role])
    monkeypatch.setattr(daily_report,"_catalog",lambda:[dict(run_id=REPORT,date=DAY)])
    monkeypatch.setattr(daily_report,"_load_core",lambda entry:data)
    monkeypatch.setattr(market.visuals,"open_run",lambda run:src)
    monkeypatch.setattr(market,"_catalog",lambda *a:dict(tables=["selection_candidates"], revision="proof"))
    monkeypatch.setattr(market,"_decision",decision)
    monkeypatch.setattr(market_quotes,"snapshot",lambda day=None:dict(date=day or DAY, dates=[PRIOR,DAY]))
    monkeypatch.setattr(market.production_backtest,"current_model",lambda **kw:pytest.fail("opened old model archive"))
    return SimpleNamespace(data=data, src=src, live=live, production=data["accounts"]["production"])


def test_default_uses_production_close_and_not_research_archive(ledger):
    s = market.context()["strategy"]
    assert s["close_run"] == REPORT and s["account"]=="baseline" and s["synced"]
    assert (s["package_id"],s["model_id"],s["ledger_package_id"]) == (LIVE,LEGACY,RESEARCH)
    assert s["signal_date"] == s["date"] == s["ledger_end"] == DAY
    assert s["summary"]["equity"] == 200 and s["score_count"]==1
    link = parse_qs(urlsplit(s["backtest_url"][1:]).query)
    assert link["account"]==["baseline"] and link["package_id"]==[RESEARCH] and link["date"]==[DAY]
    r = market.context("selection=research_best")["strategy"]
    assert r["account"] == "candidate" and r["summary"]["equity"]==300
    assert r["revision"] != s["revision"]


def test_details_use_same_report_and_do_not_mix_signals_or_fills(ledger):
    q = f"mode=latest&selection=production&close_run={REPORT}&account=baseline&cost=double&package_id={LIVE}&date={DAY}"
    rows = market.strategy(q+"&table=candidates&industry=A01")["rows"]
    assert rows[0]["rank"] == 1 and rows[0]["score_change"] == pytest.approx(.2)
    assert market.strategy(q+"&table=candidates&industry=B01")["rows"] == []
    plan = market.strategy(q+"&table=plan")["rows"]
    assert plan[0]["execution_date"] == NEXT and plan[0]["action"] == "卖出"
    assert market.strategy(q+"&table=trades")["rows"] == []
    assert market.strategy(q+"&table=targets")["rows"] == []


@pytest.mark.parametrize("bad",["cost=normal","account=candidate",f"package_id={RESEARCH}","run=other","model_id="+CARRIER])
def test_pinned_close_rejects_foreign_inputs(ledger,bad):
    with pytest.raises(latent_api.RouteError) as error:
        market.context(f"mode=latest&close_run={REPORT}&selection=production&"+bad)
    assert error.value.status == 409


def test_history_does_not_borrow_future_plan_or_account_date(ledger):
    x = market.context("date="+PRIOR)["strategy"]
    assert x["date"] == x["signal_date"] == PRIOR and x["ledger_end"] == DAY
    assert x["plan"] is None
    assert market.strategy("date="+PRIOR+"&table=plan")["status"]=="unavailable"


def test_revision_drift_blocks_live_but_not_explicit_archive(ledger):
    ledger.live["production"]["revision"] += 1
    assert market.context()["strategy"]["status"]=="unavailable"
    assert market.context("mode=latest&close_run="+REPORT)["strategy"]["date"] == DAY


def test_continuation_overrides_replayed_holdings_and_cash(ledger):
    ledger.production.update(continuation={"anchor":PRIOR}, cash=432, equity=532, order_records=[], ledger_entries=[])
    ledger.production["positions"][0]["stock"]="000002.SZ"
    assert market.context()["strategy"]["summary"]["cash"]==432
    assert market.strategy("table=positions")["rows"][0]["stock"]=="000002.SZ"


def test_handover_does_not_compare_two_models_or_relabel_an_old_fill(ledger, monkeypatch):
    ledger.production.update(continuation=dict(anchor=DAY, execution_package_id=RESEARCH),
                             ledger_entries=[dict(date=DAY, signal_date=PRIOR, symbol="000003.SZ", shares=100)])
    monkeypatch.setattr(market, "_catalog", lambda *a: dict(tables=["decision_sessions", "selection_candidates"],
                                                           revision="shadow"))
    original = market._decision
    monkeypatch.setattr(market, "_decision", lambda src, arm, table, day=None:
                        pd.DataFrame([dict(date=PRIOR)]) if table == "decision_sessions" else original(src,arm,table,day))
    detail = market.strategy("table=candidates")
    assert detail["context"]["last_rebalance"] is None
    assert detail["rows"][0]["rank"] == 1 and detail["rows"][0].get("previous_rank") is None
    assert detail["rows"][0].get("score_change") is None
    assert detail["score_summary"]["comparison_basis"] == "same_model_replay"
    assert detail["score_summary"]["comparison_date"] == PRIOR
    assert detail["rows"][0]["replay_previous_rank"] == 1
    assert detail["rows"][0]["replay_rank_change"] == 0
    assert detail["rows"][0]["replay_previous_score"] == pytest.approx(.4)
    assert detail["rows"][0]["replay_score_change"] == pytest.approx(.2)
    trade = market.strategy("table=trades")
    assert trade["rows"][0]["stock"] == "000003.SZ"
    assert trade["context"]["execution_package_id"] == RESEARCH
    assert market.strategy("table=positions&date="+PRIOR)["status"] == "unavailable"
    history = market.context("date="+PRIOR)["strategy"]
    assert history["summary"] == {} and history["valuation_date"] is None


def test_invalid_daily_receipt_keeps_quotes(ledger):
    ledger.production["ledger_run_id"] = "unrelated"
    x=market.context()
    assert x["strategy"]["status"]=="unavailable" and x["market"]["date"]==DAY
    assert "账本" in x["strategy"]["reason"]


@pytest.mark.parametrize("query", ["table=candidates&score_status=other", "score_status=normal",
                                   "table=positions&score_status=unknown", "table=candidates&score_status="])
def test_status_filters_are_scoped_to_daily_scores(ledger, query):
    with pytest.raises(latent_api.RouteError) as error:
        market.strategy(query)
    assert error.value.status == 400


def test_daily_score_filters_count_scope_before_paging_and_preserve_global_rank(ledger, monkeypatch):
    def read(source, arm, table, day=None):
        assert source is ledger.src and arm == "baseline"
        if table != "selection_candidates":
            return None
        return pd.DataFrame([dict(date=day, stock=f"{i:06}.SZ", industry="A01" if i < 105 else "B01",
                                  fold="confirmation", qualified=True, global_rank=i, score=1-i/200,
                                  rag_weight_pct=5, effective_rag_weight_pct=0 if i%2==0 else 5,
                                  fallback_reason="rag_unavailable" if i%2==0 else "")
                             for i in range(1, 107) if day == DAY or i != 104])
    monkeypatch.setattr(market, "_decision", read)
    q = "table=candidates&industry=A01&score_status=fallback&page=2"
    detail = market.strategy(q)
    summary = detail["score_summary"]
    assert summary["pool_size"] == 106 and summary["comparable"] == 105
    assert summary["comparison_basis"] == "same_model"
    assert summary["counts"]["fallback"] == 53 and summary["scope_counts"]["fallback"] == 52
    assert summary["scope_rag_coverage"] == .5
    assert detail["pagination"] == dict(page=2, pages=2, total=52, page_size=50)
    current, new = detail["rows"]
    assert current["rank"] == 102 and current["rank_change"] == 0 and current["score_change"] == 0
    assert current["score_status"] == "fallback" and "RAG" in current["score_label"]
    assert new["rank"] == 104 and new["rank_change"] is None and "前日" in new["comparison_reason"]
    empty = market.strategy("table=candidates&score_status=unknown")
    assert not empty["rows"] and empty["score_summary"]["counts"]["normal"] == 53
    first = market.strategy("table=candidates&date="+PRIOR)
    assert first["score_summary"]["comparison_date"] is None and "首日" in first["rows"][0]["comparison_reason"]


def test_normal_cost_does_not_silently_borrow_double(ledger):
    assert market.context("selection=production&cost=normal")["strategy"]["status"]=="unavailable"


def test_non_rebalance_global_ranks_precede_sector_filter_and_break_ties_by_stock(ledger, monkeypatch):
    def candidates(source, arm, table, day=None):
        if table != "selection_candidates":
            return None
        return pd.DataFrame([dict(date=day, stock=s, industry=sector, qualified=ok, global_rank=None, score=score)
                             for s, sector, ok, score in [
                                 ("000002.SZ", "A01", True, .8), ("000001.SZ", "B01", True, .8 if day == DAY else .6),
                                 ("000003.SZ", "A01", False, .9)]])
    monkeypatch.setattr(market, "_decision", candidates)
    rows = market.strategy("table=candidates&industry=A01")["rows"]
    assert rows[0]["rank"] is None
    assert rows[1]["rank"] == 2 and rows[1]["rank_change"] == -1


def test_bad_plan_or_unpublished_day_cannot_be_presented_as_a_trade(ledger):
    ledger.production["plan"]["execution_date"] = DAY
    assert market.context()["strategy"]["plan"]["status"] == "blocked"
    assert market.strategy("table=plan")["status"] == "unavailable"
    assert market.strategy("table=trades")["rows"] == []


def test_pinned_unknown_id_has_no_fallback(ledger):
    for suffix, status in [("",400), ("not-found",404)]:
        with pytest.raises(latent_api.RouteError) as error:
            market.context("close_run="+suffix)
        assert error.value.status == status


def test_same_day_republication_cannot_silently_keep_the_old_close(ledger, monkeypatch):
    ledger.data["source"]["revision"] = "old"
    monkeypatch.setattr(market_quotes, "snapshot", lambda day=None: dict(
        date=day or DAY, dates=[PRIOR, DAY], industry_date=day or DAY, revision="new", status="available"))
    x = market.context()
    assert x["market"]["date"] == DAY
    assert not x["strategy"]["synced"] and "版本" in x["strategy"]["reason"]
    assert not x["strategy"].get("plan")
    assert market.strategy("table=plan")["status"] == "unavailable"
    assert market.strategy(f"close_run={REPORT}&table=plan")["status"] == "available"
    assert market.context("date="+PRIOR)["strategy"]["signal_date"] == PRIOR


def test_newer_market_has_no_old_trade_instructions(ledger, monkeypatch):
    monkeypatch.setattr(market_quotes, "snapshot", lambda day=None: dict(
        date=day or NEXT, dates=[PRIOR, DAY, NEXT], industry_date=day or NEXT))
    x = market.context()
    assert x["market"]["date"] == NEXT and x["strategy"]["date"] == DAY
    assert not x["strategy"]["synced"] and x["strategy"]["plan"] is None
    assert market.strategy("table=plan")["status"] == "unavailable"
