"""Longer historical performance must exactly reproduce the frozen snapshot without writes."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.research_workbench import daily_recap as recap, daily_report


ARGS={"run":"frozen-run","account":"production"}


@pytest.fixture
def archive(monkeypatch):
    days=pd.bdate_range("2026-01-05",periods=130).strftime("%Y-%m-%d").tolist()
    ledger=pd.DataFrame(dict(date=days,equity=100.,benchmark=100.,net_return=0.,
                             turnover=0.,fees=0.,modeled_slippage_paid=0.,fill_count=0,order_records=0))
    positions=pd.DataFrame(dict(date=days, stock="003012.SZ", market_value=0.,industry="C30"))
    trades=pd.DataFrame(columns=["date","action","symbol","cash_flow"])
    tables=dict(daily=ledger,positions=positions,trades=trades)
    def read(arm,table):
        assert arm=="baseline"
        return tables[table].copy()
    source=SimpleNamespace(run_id="ledger",cost="double",read=read)
    monkeypatch.setattr(recap.visuals,"open_run",lambda run:source)
    account=dict(as_of=days[-1],ledger_run_id="ledger",model_id="model",arm="baseline",cost="double",status="ready",
                 equity=100.,initial_cash=100.,history=ledger[["date","equity","benchmark"]].to_dict("records"))
    market=dict(industries=[],history=[])
    identity=dict(ledger_run_id="ledger",date=days[-1])
    monkeypatch.setattr(recap,"write_json",lambda *args:None)
    frozen=recap.build(SimpleNamespace(subdir=lambda *a:Path(".")),identity,
                       dict(production=account),market,{})
    report=dict(run_id=ARGS["run"],accounts=dict(production=account),recap=frozen,date=days[-1],
                source=identity,market=market)
    monkeypatch.setattr(recap,"write_json",lambda *a:pytest.fail("modified published report"))
    monkeypatch.setattr(daily_report,"payload",lambda run:{"report":report})
    return report,tables,source


def test_long_history_preserves_publication_and_periods(archive):
    report,_,_=archive
    original=deepcopy(report)
    result=recap.older(ARGS)
    assert report==original
    assert len(report["recap"]["production"]["periods"]["day"])==24
    assert len(result["periods"]["day"])==130 and len(result["periods"]["week"])==26
    for key,rows in result["periods"].items():
        assert rows[:24]==report["recap"]["production"]["periods"][key]
        assert rows[-1]["start"]=="2026-01-05" and rows[0]["end"]==result["date"]
        assert sum(r["sessions"] for r in rows)==130
    json.dumps(result,allow_nan=False)


@pytest.mark.parametrize("args",[{},{"run":"r"},{"run":"..","account":"production"},
                                  {"run":"r","account":"candidate"}, dict(ARGS,extra="x")])
def test_reject_unknown_identifiers(args):
    with pytest.raises(ValueError):
        recap.older(args)


@pytest.mark.parametrize("error",["report","account","model","date","ledger","cash","sector","recent","gap","cost"])
def test_fail_closed_when_evidence_changes(archive,error):
    report,tables,source=archive
    if error=="report":report["run_id"]="other"
    if error=="account":report["accounts"]["production"]["status"]="waiting"
    if error=="model":report["recap"]["production"]["model_id"]="other"
    if error=="date":report["date"]="2026-12-01"
    if error=="ledger":source.run_id="other"
    if error=="cash":tables["daily"].loc[4,"equity"]=102.
    if error=="sector":tables["positions"].loc[4,"date"]="2029-12-31"
    if error=="recent":report["recap"]["production"]["periods"]["week"][0]["fees"]=2.
    if error=="gap":tables["daily"]=tables["daily"].drop(index=45)
    if error=="cost":source.cost="normal"
    with pytest.raises(ValueError):
        recap.older(ARGS)
