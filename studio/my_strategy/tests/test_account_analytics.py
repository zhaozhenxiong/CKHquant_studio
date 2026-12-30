"""Daily analytics must not mix ledgers after production becomes a distinct full-pool candidate."""
from copy import deepcopy
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.research_workbench import daily_insights, daily_recap, daily_report, daily_risk


DAYS = ["2026-12-17", "2026-12-18"]
ROLES = {"production": "prod-run", "research_best": "research-run"}


@pytest.fixture
def analytics(tmp_path, monkeypatch):
    runs, accounts = {}, {}
    for i, (role, ledger) in enumerate(ROLES.items()):
        gain = 4 + i
        stock = ("000001.SZ", "000002.SZ")[i]
        daily = pd.DataFrame(dict(date=DAYS, equity=[100., 100. + gain], benchmark=100., exposure=0.,
                                  net_return=[0., gain/100], fees=0., turnover=0., modeled_slippage_paid=0.,
                                  order_records=[0, 1], fill_count=[0, 1]))
        tables = dict(daily=daily,
                      positions=pd.DataFrame([dict(date=DAYS[-1], stock=stock, market_value=50. + gain,
                                                   industry="A", position_state="listed", market_status="tradable")]),
                      trades=pd.DataFrame([dict(date=DAYS[-1], symbol=stock, cash_flow=-50., action="BUY")]),
                      score_components=pd.DataFrame(dict(date=DAYS, stock=stock, industry="A", score=.7+i/10,
                                                         signal_eligible=True, knn_rank=.6, multimodal_rank=.1,
                                                         rag_rank=.1, knn_contribution=.6, multimodal_contribution=.1,
                                                         rag_contribution=0., effective_rag_weight_pct=0.)))
        def read(arm, table, dataset=tables):
            assert arm == "candidate"
            return dataset[table].copy()

        runs[ledger] = SimpleNamespace(run_id=ledger, cost="double", model_id=role, read=read,
                                       report={"settings": {"package_id": role + "-package"}})
        accounts[role] = dict(status="ready", as_of=DAYS[-1], ledger_run_id=ledger, cost="double", arm="candidate",
                              model_id=role, package_id=role+"-package", label=role, drawdown=0., max_drawdown=0.,
                              initial_cash=100., equity=100. + gain, cash=50., stranded_value=0., fees=0., slippage=0.,
                              positions=[dict(name=stock, market_value=50. + gain, weight=(50. + gain)/(100. + gain),
                                              stranded_delisted=False, restricted=False, status="tradable")],
                              plan=dict(items=[], status="hold", message="hold"), risks=[], net_return=gain/100,
                              daily_excess_return=gain/100, execution=dict(orders=1, shortfalls=0, reasons=[]),
                              history=daily.to_dict("records"), reconciliation=dict(status="matched", message="ok"))
    monkeypatch.setattr(daily_insights.production_backtest_visuals, "open_run", runs.__getitem__)
    monkeypatch.setattr(daily_insights.market_decisions, "read", lambda run, arm, table: run.read(arm, table))
    prices = pd.DataFrame({"000001.SZ": [5., 5.4], "000002.SZ": [5., 5.5]}, index=pd.to_datetime(DAYS))
    source = dict(date=DAYS[-1], ledger_run_id=ROLES["research_best"], ledger_run_ids=ROLES.copy())
    market = dict(industries=[], history=[], regime="震荡", signals=[], exposure_band=[0., 1.],
                  summary=dict(traded_count=2, price_count=2))
    context = SimpleNamespace(subdir=lambda *parts: tmp_path, run_id="frozen", as_of_date=DAYS[-1])
    return SimpleNamespace(context=context, market=market, source=source, prices=prices, accounts=accounts, runs=runs)


def test_distinct_candidate_ledgers_drive_each_published_view(analytics, monkeypatch, tmp_path):
    a = analytics
    review = daily_insights.review(ROLES, a.accounts, a.prices, a.prices, context=a.context)
    risk = daily_risk.enrich(a.accounts, a.market, a.source, None)
    recap = daily_recap.build(a.context, a.source, a.accounts, a.market, {})
    report = dict(run_id="frozen", date=DAYS[-1], source=a.source, market=a.market, accounts=a.accounts, recap=recap)
    original = deepcopy(report)
    monkeypatch.setattr(daily_report, "payload", lambda run: {"report": report})
    for i, (role, ledger) in enumerate(ROLES.items()):
        assert review[role]["evidence"]["ledger_run_id"] == ledger
        assert pd.read_parquet(tmp_path / f"{role}.parquet").stock.unique().tolist() == [a.prices.columns[i]]
        assert review[role]["risk"]["stress_loss"] == pytest.approx((54 + i) * .1)
        assert risk[role]["change"]["pnl"] == 4 + i
        full = daily_recap.older(dict(run="frozen", account=role))
        assert full["ledger_run_id"] == recap[role]["ledger_run_id"] == ledger
        assert full["periods"]["day"][0]["pnl"] == 4 + i
    assert report == original


@pytest.mark.parametrize("bad", ["arm", "ledger_run_id", "as_of", "mapping"])
def test_wrong_identity_rejected_before_analysis(analytics, bad):
    a = analytics
    if bad == "mapping":
        a.source["ledger_run_ids"].pop("production")
    else:
        a.accounts["production"][bad] = dict(arm="baseline", ledger_run_id=ROLES["research_best"], as_of=DAYS[0])[bad]
    with pytest.raises(ValueError):
        daily_insights.review(a.source["ledger_run_ids"], a.accounts, a.prices, a.prices)
    with pytest.raises(ValueError):
        daily_risk.enrich(a.accounts, a.market, a.source, None)
    with pytest.raises(ValueError):
        daily_recap.build(a.context, a.source, a.accounts, a.market, {})


@pytest.mark.parametrize("bad", ["run_id", "cost", "model_id", "package_id"])
def test_reject_crossed_candidate_on_historical_and_new_review(analytics, monkeypatch, bad):
    a = analytics
    recap = daily_recap.build(a.context, a.source, a.accounts, a.market, {})
    report = dict(run_id="frozen", date=DAYS[-1], source=a.source, market=a.market, accounts=a.accounts, recap=recap)
    monkeypatch.setattr(daily_report, "payload", lambda run: {"report": report})
    run = a.runs["prod-run"]
    if bad == "package_id":
        run.report["settings"][bad] = "other"
    else:
        setattr(run, bad, "other")
    with pytest.raises(ValueError):
        daily_recap.older(dict(run="frozen", account="production"))
    with pytest.raises(ValueError):
        daily_insights.review(ROLES, a.accounts, a.prices, a.prices)
    assert daily_recap.older(dict(run="frozen", account="research_best"))["ledger_run_id"] == "research-run"


def test_single_ledger_contract_retained(analytics):
    a = analytics
    source = dict(date=DAYS[-1], ledger_run_id="research-run")
    a.accounts["production"].update(ledger_run_id="research-run", arm="baseline")
    run = a.runs["research-run"]
    original = run.read
    run.read = lambda arm, table: original("candidate", table) if arm == "candidate" else a.runs["prod-run"].read("candidate", table)
    outputs = daily_insights.review("research-run", a.accounts, a.prices, a.prices, context=a.context)
    assert all(v["evidence"]["ledger_run_id"] == "research-run" for v in outputs.values())
    assert daily_risk.enrich(a.accounts, a.market, source, None)["production"]["change"]["pnl"] == 4
    assert daily_recap.build(a.context, source, a.accounts, a.market, {})["production"]["periods"]["day"][0]["pnl"] == 4
