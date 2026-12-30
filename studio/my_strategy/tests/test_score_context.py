"""Regressions for report identities, tie ranges and non-substitution of independent price research."""
import json

import pandas as pd
import pytest

from my_strategy.research_workbench import (
    daily_stock, price_repair, score_context, stock_score_history as history, stock_score_sources as sources,
)


SYMBOL = "003012.SZ"
DAYS = ["2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"]


def query(**values):
    return history.parse(dict({"symbol": SYMBOL, "source": "report", "account": "research_best", "run": "original",
                               "start": DAYS[0], "date": DAYS[-1]}, **values))


@pytest.mark.parametrize("bad", [{"account":"candidate"}, {"run":"../x"}, {"replay":"x"}, {"cost":"double"},
                                  {"source":"v2"}, {"run":""}])
def test_report_rejects_other_context(bad):
    with pytest.raises(ValueError):
        query(**bad)


def binding(monkeypatch):
    a = dict(as_of=DAYS[-1], status="ready", arm="candidate", model_id="research", package_id="pkg",
             ledger_run_id="ledger", cost="double", label="优选")
    report = {"date": DAYS[-1], "run_id":"original", "accounts": {"research_best": a},
              "source":{"ledger_run_id":"ledger"}}
    monkeypatch.setattr(score_context.daily_report, "payload", lambda run: {"report":report})
    meta = dict(run_id="ledger", account="candidate", model_id="research", package_id="pkg",
                source_start=DAYS[1], source_end=DAYS[-1], cost="double")
    def frozen(symbol, start, end, run, account, cost, fold):
        assert (symbol, run, account, cost, fold) == (SYMBOL, "ledger", "candidate", "double", "")
        return pd.DataFrame({"date":[pd.Timestamp(DAYS[3])], "stock":SYMBOL, "score":.2}), meta
    monkeypatch.setattr(sources, "_configured", frozen)
    monkeypatch.setattr(sources.production, "current_model", lambda **kw: pytest.fail("live model resolved"))
    return meta


@pytest.mark.parametrize("key", ["run_id","account","model_id","package_id","source_end","cost"])
def test_wrong_binding_is_refused(monkeypatch,key):
    meta=binding(monkeypatch)
    meta[key]="wrong"
    with pytest.raises(ValueError):
        score_context.report_scores(SYMBOL,DAYS[0],DAYS[-1],"original","research_best")


def test_frozen_missing_session_keeps_original_gaps(monkeypatch):
    binding(monkeypatch)
    monkeypatch.setattr(history,"_market",lambda *a:(DAYS,{day:1. for day in DAYS},DAYS[-1]))
    diagnostic=dict(status="ready",stock=SYMBOL,snapshot_id="study",run_id="repair",
                    rows=[{"date":d,"reason":r,"score":.99,"rank":1} for d,r in zip(
                        DAYS,["price_mismatch","volume_mismatch","warmup","eligible","invalid_features"])])
    monkeypatch.setattr(price_repair,"symbol",lambda *a: diagnostic)
    result=history.read(query())
    assert result["report_run"]=="original" and result["run_id"]=="ledger"
    assert result["stock"]["date"]==DAYS[-1] and result["stock"]["score"] is None
    assert [r["kind"] for r in result["coverage"]["gaps"]]==["outside","verification","warmup","other"]
    assert [r["score"] for r in result["stock"]["history"]]==[None,None,None,.2,None]
    assert result["price_audit"]["run_id"]=="repair"
    json.dumps(result,allow_nan=False)
    with pytest.raises(ValueError):
        score_context.report_scores(SYMBOL,DAYS[0],"2026-12-21","original","research_best")


def test_ties_keep_ordinal_and_skip_ineligible():
    frame=pd.DataFrame({"date":pd.Timestamp(DAYS[1]),"score":[.8,.9,.8,.8,.7],
                        "stock":["000001.SZ","000002.SZ",SYMBOL,"000003.SZ","000009.SZ"],
                        "signal_eligible":[True,True,True,False,True]})
    row=sources._ranked(frame,SYMBOL).iloc[0]
    assert [row[k] for k in ("rank","rank_from","rank_to","eligible")]==[3,2,3,4]


def test_daily_snapshot_stops_on_foreign_ledger():
    with pytest.raises(ValueError):
        daily_stock._evidence({"review":{"production":{"evidence":dict(run_id="x",ledger_run_id="a",date=DAYS[0])}},
                               "date":DAYS[0],"source":dict(ledger_run_id="b"),
                               "accounts":{"production":dict(status="ready",ledger_run_id="a")}}, "production", [SYMBOL])


def test_repaired_rule_cannot_be_mixed_with_report(monkeypatch):
    row=dict(stock=SYMBOL, date=DAYS[0], eligible_after=True, restored=True, score=.6,
             rank=5, rank_from=4, rank_to=6, pool_size=7)
    record=dict(status="ready",stock=SYMBOL,run_id="study",snapshot_id="archive",
                start=DAYS[0],end=DAYS[-1],research_only=True,rows=[row])
    monkeypatch.setattr(price_repair,"symbol",lambda *args:record)
    result,meta=sources.load(SYMBOL,DAYS[0],DAYS[-1],source="repair")
    assert meta["research_only"] and meta["run_id"]=="study" and result.iloc[0].eligible==7
    assert result.iloc[0].rank_from==4 and result.iloc[0].rank_to==6
    with pytest.raises(ValueError):
        query(source="repair")
    record["research_only"]=False
    with pytest.raises(ValueError):
        sources.load(SYMBOL,DAYS[0],DAYS[-1],source="repair")
