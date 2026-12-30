"""The ST experiment blocks before simulation when a single candidate has unknown status."""
from dataclasses import asdict
from datetime import date
from hashlib import sha256
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.latent_quant import execution as ex
from my_strategy.latent_quant.market_evidence import MarketEvidence
from my_strategy.research_workbench import risk_warning_pair as pair


HEADER = "date,stock,risk_warning,available_at,source_url"
ROW = "2026-12-22,600000.SH,1,2026-12-22T15:00:00+08:00,https://exchange.test/ann"
URL = "https://www.sse.com.cn/archive/example.csv"


def sources(tmp_path, days, stocks, *, late_open=False):
    source = tmp_path / "source.csv"
    rows = []
    for i, day in enumerate(days):
        for j, stock in enumerate(stocks):
            clock = "15:00:00" if i == 0 or (late_open and i == 1) else "09:30:00"
            warning = ("*ST" if i == 0 else "ST") if not j else "normal"
            rows.append(f"{day.date()},{stock},{warning},{day.date()}T{clock}+08:00,{URL}")
    source.write_text(HEADER + "\n" + "\n".join(rows), encoding="utf8")
    digest = sha256(source.read_bytes()).hexdigest()
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps({"sources":[dict(file=source.name, url=URL, sha256=digest)]}), encoding="utf8")
    content = [HEADER + ",source_sha256,effective_from,effective_through"]
    content.extend(row + "," + digest + "," + row[:10] + "," + row[:10] for row in rows)
    return "\n".join(content).encode(), manifest


def test_archive_proof_requires_original_and_separate_cutoffs(tmp_path):
    raw, manifest = sources(tmp_path, pd.bdate_range("2026-12-22", periods=2), ["600000.SH"])
    book = pair._lookup(raw, manifest)
    assert book.status("2026-12-22", "600000.SH") == "*ST"
    assert book.status("2026-12-22", "600000.SH", opening=True) == "unknown"
    assert book.status("2026-12-23", "600000.SH", opening=True) == "ST"
    assert book.status("2026-12-24", "600000.SH") == "unknown"
    assert pair._lookup((HEADER+"\n"+ROW).encode()).status("2026-12-22", "600000.SH") == "unknown"
    with pytest.raises(ValueError):
        pair._lookup(raw.replace(b"2026-12-22,2026-12-22", b"2026-12-23,2026-12-24"), manifest)
    with pytest.raises(ValueError):
        pair._lookup(raw.replace(b"www.sse.com.cn", b"www.sse.com.cn.example.com"), manifest)
    (tmp_path / "source.csv").write_text("modified", encoding="utf8")
    with pytest.raises(ValueError, match="摘要"):
        pair._lookup(raw, manifest)


def test_official_conflict_untrusted_domain_and_vendor_time_are_rejected(tmp_path):
    days = pd.bdate_range("2026-12-22", periods=1)
    raw, manifest = sources(tmp_path, days, ["600000.SH"])
    warning = pair._lookup(raw, manifest)
    regular = pair._lookup(raw.replace(b"*ST", b"normal"), manifest)
    regular.catalog = MarketEvidence({("600000.SH", "risk_warning"): (next(iter(warning.rows.values()))[1],)}, {})
    with pytest.raises(ValueError, match="冲突"):
        regular.status("2026-12-22", "600000.SH")
    assert regular.event("600000.SH", "risk_warning", date(2026, 12, 22)) is None
    doc = json.loads(manifest.read_text(encoding="utf8"))
    item = doc["sources"][0]
    item["url"] = "https://www.sse.com.cn.untrusted.invalid/archive/example.csv"
    manifest.write_text(json.dumps(doc), encoding="utf8")
    with pytest.raises(ValueError, match="未核验"):
        pair._lookup(raw.replace(URL.encode(), item["url"].encode()), manifest)
    item["url"] = "https://tushare.pro/example.csv"
    vendor = raw.replace(URL.encode(), item["url"].encode())
    manifest.write_text(json.dumps(doc), encoding="utf8")
    with pytest.raises(ValueError, match="发布时间"):
        pair._lookup(vendor, manifest)
    item["published_at"] = "2026-12-22T07:01:00Z"
    manifest.write_text(json.dumps(doc), encoding="utf8")
    with pytest.raises(ValueError, match="早于原文"):
        pair._lookup(vendor, manifest)


@pytest.mark.parametrize("row", [ROW.replace("15:00:00", "15:00:01"), ROW.replace("+08:00", ""),
                                ROW.replace(",1,", ",unknown,"), ROW.replace("https", "file"), ROW + "\n" + ROW])
def test_late_or_unverifiable_proof_must_fail(row):
    with pytest.raises(ValueError):
        pair._lookup((HEADER + "\n" + row).encode())


def test_summary_receipt_cannot_cross_packages_or_hide_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(pair, "HOME", tmp_path / "index")
    monkeypatch.setattr(pair.latent_api, "RUNS", tmp_path)
    assert pair.overview("m", "p") == {"status": "pending"}
    root = tmp_path / "r"
    report = dict(run_id="r", model_id="m", package_id="p", status="blocked", research_only=True,
                  totals={"unknown": 3}, batches=[], flexible_coverage={}, execution_coverage={}, reason="缺证")
    pair._publish(root, report)
    assert pair.overview("m", "p")["status"] == "blocked"
    assert pair.overview("m", "p")["reason"] == "缺证"
    assert pair.overview("m", "other")["status"] == "pending"
    pair.write_json(pair._index("m", "other"), pair.latent_api._read(pair._index("m", "p")))
    assert pair.overview("m", "other")["status"] == "unverified"
    pair.write_json(root / "reports" / "summary.json", {"modified":True})
    assert pair.overview("m", "p")["status"] == "unverified"


def test_pair_replays_both_costs_and_blocks_without_full_coverage(tmp_path, monkeypatch):
    days = pd.bdate_range("2026-12-22", periods=4)
    frame = pd.MultiIndex.from_product([days, ["600000.SH", "600001.SH"]], names=["date", "stock"]).to_frame(index=False)
    frame = frame.assign(trade_open=10., trade_close=10., has_trade_price=True, amount=50_000_000.,
                         volume=5_000_000., board="sh_main", industry="C01", signal_eligible=True,
                         delist_date=pd.NaT, suspended=False)
    frame.loc[frame.date.eq(days[0]), "amount"] = 6_000_000.
    scores = pd.Series([.95, .90] * len(days))
    tape = SimpleNamespace(sessions=days, frame=frame, status=None, roster=None, benchmark=pd.Series(0., index=days))
    replay = SimpleNamespace(cash=1_000_000., cost=ex.StudyCostModel(), evidence=MarketEvidence({}, {}))
    strategy = ex.Strategy(top_n=1, rebalance_days=5, selection_mode="cross_sectional_rank", min_score=None)
    record = {"selected":{"portfolio":asdict(strategy)}}
    def folder(*parts):
        out = tmp_path.joinpath(*parts)
        out.mkdir(parents=True, exist_ok=True)
        return out
    ctx = SimpleNamespace(run_id="test", subdir=folder)
    inputs = {fold:(tape, scores, {}) for fold in pair.ab.study.DEVELOPMENT}
    raw, manifest = sources(tmp_path, days, ["600000.SH"])
    known = pair._lookup(raw, manifest)
    blocked = pair._pair(ctx, record, replay, inputs, known)
    assert blocked["status"] == "blocked" and blocked["experiments"] == []
    assert blocked["coverage"]["oos_1"] == {"required":2,"missing":1,"excluded":1}
    assert not (tmp_path / "backtests").exists()
    assert "600001.SH" in (tmp_path / "validation/oos_1_missing.csv").read_text()
    assert blocked["batches"][0]["unknown"] == 1
    batch = pd.read_csv(tmp_path / blocked["batches"][0]["file"])
    assert batch.status.tolist() == ["*ST", "unknown"]
    assert batch.source_sha256.notna().sum() == 1
    assert blocked["execution_coverage"]["status"] == "waiting_signals"
    checked = []
    monkeypatch.setattr(pair.study, "_anchor", lambda r, fold, result: checked.append(fold))
    raw, manifest = sources(tmp_path, days[:1], ["600000.SH", "600001.SH"])
    flex_missing = pair._pair(ctx, record, replay, inputs, pair._lookup(raw, manifest))
    assert flex_missing["status"] == "blocked" and flex_missing["totals"]["unknown"] == 0
    assert flex_missing["flexible_coverage"]["unknown"] > 0 and not checked
    raw, manifest = sources(tmp_path, days, ["600000.SH", "600001.SH"], late_open=True)
    late = pair._pair(ctx, record, replay, inputs, pair._lookup(raw, manifest))
    assert late["status"] == "blocked" and not late["experiments"]
    assert late["execution_coverage"]["unknown"] == 2
    assert not (tmp_path / "backtests").exists()
    checked.clear()
    raw, manifest = sources(tmp_path, days, ["600000.SH", "600001.SH"])
    result = pair._pair(ctx, record, replay, inputs, pair._lookup(raw, manifest))
    assert checked == list(pair.ab.study.DEVELOPMENT)
    assert result["status"] == "completed" and len(result["experiments"]) == 16
    assert result["execution_coverage"]["unknown"] == 0
    assert {e["arm"] for e in result["experiments"]} == {"baseline", "exclude_st", "liquidity", "flexible"}
    assert result["execution_coverage"]["ordinary"] == 1
    for row in result["experiments"]:
        assert all(row["verification"].values())
        assert row["metrics"]["max_industry_weight"] > 0
        assert row["metrics"]["rejection_rate"] == 0
        assert row["metrics"]["worst_daily_return"] <= 0
        assert row["execution_limits"]["unknown_status_fills"] == 0
        trades = pd.read_parquet(tmp_path / "backtests" / row["fold"] / row["cost"] / row["arm"] / "trades.parquet")
        assert trades.symbol.tolist() == (["600000.SH"] if row["arm"] == "baseline" else ["600001.SH"])
        assert trades.date.tolist() == ["2026-12-23"]
        assert trades.shares.iloc[0] == (6000 if row["arm"] == "liquidity" else 10000)
    assert scores.tolist() == [.95, .90] * len(days)
