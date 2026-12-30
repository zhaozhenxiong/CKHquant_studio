"""Reproducible tests for the decision, review and retrospective stock panels."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import daily_insights as insight, daily_recap, daily_risk, daily_shadow, daily_stock


def test_close_marks_separate_unavailable_equity_and_project_costs_once():
    account = dict(equity=1000., cash=200., stranded_value=50., positions=[
        dict(market_value=value, stranded_delisted=stranded, restricted=restricted)
        for value, stranded, restricted in [(700., False, False), (50., False, True), (50., True, True)]],
        plan=dict(items=[
            dict(status="ready", delta_shares=-1, amount=80., estimated_slippage=1., estimated_fee=2.),
            dict(status="ready", delta_shares=2, amount=100., estimated_slippage=2., estimated_fee=1.),
            dict(status="blocked", delta_shares=0, amount=50.)]))
    totals = daily_risk._totals(account)
    assert (totals["gross_exposure"], totals["listed_exposure"], totals["tradable_exposure"]) == (.8,.75,.7)
    assert totals["estimated_cash"] == 174 and totals["blocked"] == 1
    account["cash"] += 1
    with pytest.raises(ValueError, match="不平"):
        daily_risk._totals(account)


def test_no_cross_version_or_fabricated_comparison():
    current = dict(package_id="abc", cost="double", reconciliation=dict(status="matched"))
    source = dict(prior_day="2026-12-17")
    prior = dict(current, as_of=source["prior_day"], status="ready")
    assert daily_risk._continuity(current, None, source) == "first"
    assert daily_risk._continuity(current, None, dict(source, previous_missing=True)) == "gap"
    assert daily_risk._continuity(current, prior, source) == "matched"
    assert daily_risk._continuity(current, dict(prior, cost="normal"), source) == "changed"
    assert daily_risk._continuity(current, dict(prior, package_id="other"), source) == "changed"


def test_realized_labels_separate_unmatured_missing_and_prevent_lookahead():
    days = pd.bdate_range("2026-11-02", periods=7)
    prices = pd.DataFrame({"A": [5, 10, np.nan, 6, 4, 8, 10]}, index=days)
    opening = pd.DataFrame({"A": 5.}, index=days)
    picks = pd.DataFrame(dict(date=days, stock="A", rank=1))
    trades = picks.rename(columns={"stock":"symbol"}).assign(action="BUY")
    r = insight._outcomes(trades, prices, opening, picks, 2)
    assert (r["observations"], r["immature"], r["price_missing"]) == (4,2,1)
    assert r["buy_immature"] == r["sell_immature"] + 1 and r["buy_price_missing"] == 1
    x = picks.copy()
    insight._realized(x, prices, opening)
    assert x.forward_5.iloc[0] == pytest.approx(.6) and x.forward_5.iloc[2:].isna().all()
    prices.iloc[-1] *= 10
    insight._realized(picks, prices, opening)
    assert picks.forward_5.iloc[0] == x.forward_5.iloc[0]
    with pytest.raises(ValueError,match="无法对齐"):
        insight._realized(x, prices, opening.iloc[::-1])


def test_common_ic_uses_identical_population_and_handles_zero_coverage():
    d = pd.Timestamp("2026-11-13")
    x = pd.DataFrame(dict(date=[d]*4, score=[1., 2., 3., 4.], knn_rank=[4.,3.,2.,1.],
                          multimodal_rank=[4.,1.,2.,3.], rag_rank=[1.,2.,3.,np.nan],
                          forward_5=[.02,.03,.04,-.1]))
    experts, matrix = insight._experts(x)
    assert all(e["common_observations"] == 3 and e["interval"] is None for e in experts)
    assert experts[0]["common_rank_ic"] == pytest.approx(1)
    assert experts[0]["rank_ic"] != experts[0]["common_rank_ic"]
    assert matrix[0]["values"][1] == pytest.approx(-1)
    x["rag_rank"] = np.nan
    experts, matrix = insight._experts(x)
    assert not matrix and all(e["common_rank_ic"] is None for e in experts)
    values = pd.Series([.1, .5, -.2, -.3]*12)
    assert insight._interval(values) == insight._interval(values)


def test_drawdown_recovers_then_stays_open():
    episodes = daily_recap._underwater(pd.Series([100., 90., 95., 100., 105., 95.]))
    assert len(episodes) == 2 and episodes[0]["sessions"] == 2 and episodes[0]["recovery"] == 3
    assert episodes[1]["peak"] == 4 and episodes[1]["recovery"] is None


def test_exit_retains_prior_sector_and_net_fees():
    days = pd.Index(["2026-12-01","2026-12-02","2026-12-03"])
    pos = pd.DataFrame([dict(date=days[1], stock="A", market_value=100., industry="First")])
    fills = pd.DataFrame(dict(date=days[1:], symbol="A", cash_flow=[-96., 98.]))
    equity = pd.Series([200.,204.,202.], index=days)
    pnl, industry = daily_recap._attribution(pos, fills, days, equity)
    assert pnl.A.tolist() == [0.,4.,-2.] and industry.A.iloc[-1] == "First"
    with pytest.raises(ValueError,match="贡献"):
        daily_recap._attribution(pos, fills, days, equity + [0.,0.,1.])


def test_regime_classification_uses_preceding_close_only():
    ledger = pd.DataFrame(dict(benchmark=[1.,1.,1.], net_return=[0.,.04,-.03], turnover=0.),index=["a","b","c"])
    result = daily_recap._regimes(ledger, dict(history=[dict(date=d,regime=d) for d in ledger.index]))
    assert [(v["regime"],v["mean"]) for v in result] == [("a",.04),("b",-.03)]


def test_roll_forward_preserves_published_exposure_and_rejects_gaps():
    days = pd.bdate_range("2026-12-14", periods=5)
    last = dict(date="2026-12-17",shadow=dict(status="ready",model_id="version",exposure_start="2026-12-15",
                exposure_path={"2026-12-15":.9,"2026-12-16":.5,"2026-12-17":.5}))
    obs = pd.Series([np.nan, np.nan, .8, .9, .6],index=days)
    assert daily_shadow._anchored(days,obs,last,"version").dropna().tolist()==[.9,.5,.5,.6]
    assert daily_shadow._anchored(days,obs,last,"new").equals(obs)
    bad = deepcopy(last)
    del bad["shadow"]["exposure_path"]["2026-12-16"]
    with pytest.raises(ValueError,match="历史路径"):
        daily_shadow._anchored(days,obs,bad,"version")


@pytest.mark.parametrize("query", ["symbols=../../foo", "symbols=600000.SH&account=missing",
                                   "symbols=600000.SH&symbols=600000.SH","symbols=600000.SH,600000.SH",
                                   "symbols=600000.SH&path=c", "symbols=600000.SH&run="])
def test_stock_request_allowlist(query):
    with pytest.raises(ValueError):
        daily_stock.handle_get(None,query)


def test_similarity_uses_signal_features_only():
    days = pd.bdate_range("2026-11-02",periods=25)
    x = pd.DataFrame(dict(date=days, score=.4, industry="A", rank=1, decile=1, eligible=1,
                          industry_rank=1, industry_count=1, knn_rank=np.arange(25)/25., multimodal_rank=.2,
                          rag_rank=np.nan, knn_contribution=.2, multimodal_contribution=.2,
                          rag_contribution=0., effective_rag_weight_pct=0.))
    for n in [1,5,10,20]:
        x["forward_"+str(n)] = pd.Series(.1,index=x.index).shift(-n)
    asof = days[-1].date().isoformat()
    a = daily_stock._history(x,asof)
    assert len(a["history"])==25 and "forward_1" not in a["current"]
    assert a["calibration"][-1]["count"] == 1
    x["forward_1"] = -1.
    b = daily_stock._history(x,asof)
    assert [r["date"] for r in a["similar"]] == [r["date"] for r in b["similar"]]
    assert not daily_stock._history(x.iloc[:-1],asof)["similar"]


def test_walk_forward_ignores_unmatured_labels_and_includes_closed_horizon():
    days = pd.bdate_range("2026-01-02", periods=80)
    frame = pd.DataFrame({"date":days, "decile":1})
    for n in (1, 5, 10, 20):
        frame[f"forward_{n}"] = .02
        frame.loc[len(days)-n:, f"forward_{n}"] = -.1
    rows = insight._calibration(frame, days)
    for row in rows:
        assert row["groups"][0]["latest"] == 1
        assert row["groups"][0]["fitted"] == 60
    frame.loc[59,"forward_20"] = -.2
    assert insight._calibration(frame, days)[-1]["groups"][0]["latest"] == pytest.approx(59/60)
