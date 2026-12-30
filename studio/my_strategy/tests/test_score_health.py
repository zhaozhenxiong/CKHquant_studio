"""Read-only score quality tests with tie, missing, stale and corrupted evidence cases."""
import json
from hashlib import sha256

import pandas as pd
import pytest

from my_strategy.research_workbench import score_health as health


def sample():
    days = pd.date_range("2026-09-01", periods=5)
    return pd.DataFrame([dict(date=d, stock=str(i), score=.52+i*1e-8, knn_rank=.944 if i < 4 else .2,
                              multimodal_rank=None, rag_rank=None if i < 2 else .6)
                         for d in days for i in range(5)])


def test_valuation_does_not_complete_the_scoring_stage(tmp_path, monkeypatch):
    store = health.intent_store
    monkeypatch.setattr(store, "ROOT", tmp_path)
    day, identity = "2026-12-22", "a"*32
    cfg = dict(mode="track", model="production", name="组合", events=[dict(date=day)])
    db = store._db(True)
    with db:
        db.execute("INSERT INTO instructions(id,revision,saved,config,digest,request_id) VALUES(?,?,?,?,?,?)",
                   (identity,1,day,json.dumps(cfg),"hash","request"))
        db.execute("INSERT INTO editions(run,id,revision,day,signature,digest,created) VALUES(?,?,?,?,?,?,?)",
                   ("edition",identity,1,day,"signature","hash",day))
    db.close()
    report = dict(id=identity,revision=1,positions=[dict(stock="s")],plan=dict(items=[]))
    monkeypatch.setattr(store, "_read_report", lambda _: report)
    assert health.portfolio_stage(day,"new")["status"] == "pending"
    report["score_message"] = "等待当前版本收盘报告。"
    assert "。。" not in health.portfolio_stage(day,"new")["message"]
    report.update(score_state="ready", score_snapshot=dict(account="production",date=day,report_run="old"))
    assert health.portfolio_stage(day,"new")["status"] == "pending"
    report["score_snapshot"].update(report_run="new", rows={"s":{"rank":None}})
    assert health.portfolio_stage(day,"new")["status"] == "pending"
    report["score_snapshot"]["rows"]["s"].update(rank=10,score=.1)
    # Matching dates and non-null numbers cannot certify an old, unchecked edition.
    assert health.portfolio_stage(day,"new")["status"] == "pending"


def test_exact_ties_and_missing():
    result = health.dispersion(sample(), "2026-09-05")
    combined, knn, multi, rag = result["metrics"]
    assert combined["unique"] == 5
    assert knn["high_streak"] == 5 and knn["concentration"] == .8
    assert multi["missing"] == 5 and multi["concentration"] is None
    assert rag["valid"] == 3 and rag["concentration"] == 1
    assert result["history"][0]["date"] == "2026-09-01"
    json.dumps(result, allow_nan=False)


def test_invalid_rows_rejected():
    data = sample()
    with pytest.raises(ValueError):
        health.dispersion(data, "2026-09-04")
    with pytest.raises(ValueError):
        health.dispersion(pd.concat([data, data.iloc[[0]]]), "2026-09-05")
    with pytest.raises(ValueError):
        health.dispersion(data.assign(knn_rank=float("inf")), "2026-09-05")


def test_verified_tape(tmp_path, monkeypatch):
    target = tmp_path / "reports" / "review" / "production.parquet"
    target.parent.mkdir(parents=True)
    sample().to_parquet(target, index=False)
    digest = sha256(target.read_bytes()).hexdigest()
    monkeypatch.setattr(health, "artifact_run_dir", lambda *a, **kw: tmp_path)
    assert health._measure("fixture", "production", digest, 25, "2026-09-05")["sessions"] == 5
    with pytest.raises(ValueError):
        health._measure("fixture", "production", "0"*64, 25, "2026-09-05")
    with pytest.raises(ValueError):
        health._measure("fixture", "production", digest, 24, "2026-09-05")


@pytest.mark.parametrize("args", [{"account":"fake"}, {"symbol":"000001"}, {"run":"past"}])
def test_invalid_queries(args):
    with pytest.raises(ValueError):
        health.payload(args)


def test_price_report_independent(monkeypatch):
    monkeypatch.setattr(health.daily_report, "_catalog", lambda: [])
    monkeypatch.setattr(health.price_repair, "summary", lambda: dict(status="ready", start="s", end="e", run_id="r"))
    assert health.payload({})["study"]["status"] == "ready"
    monkeypatch.setattr(health.price_repair, "symbol", lambda *a: dict(status="ready", run_id="other"))
    with pytest.raises(ValueError):
        health.payload({"symbol": "003012.SZ"})
