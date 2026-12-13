"""Market views are causal, versioned, read-only and independent of backtests."""

import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import market_quotes as market


@pytest.fixture
def tape():
    days = pd.bdate_range("2026-06-01", periods=90)
    frames = []
    for stock, industry, direction in (("000001.SZ", "J66", 1), ("600000.SH", "unknown", -0.3)):
        close = 100 + direction * np.arange(len(days))
        frames.append(pd.DataFrame({"date": days, "stock": stock, "industry": industry, "open": close,
                                    "high": close + 1, "low": close - 1, "close": close,
                                    "amount": 1000., "turnover": 1., "has_trade_price": True}))
    frame = pd.concat(frames, ignore_index=True)
    benchmark = pd.Series(1000 + np.arange(len(days)), index=days)
    return frame, benchmark, days


@pytest.fixture
def published(tmp_path, monkeypatch, tape):
    frame, benchmark, days = tape
    root = tmp_path / "views"
    signature = {"raw": "original"}
    monkeypatch.setattr(market, "ROOT", root)
    monkeypatch.setattr(market, "_signature", lambda: dict(signature))
    monkeypatch.setattr(market, "_inputs", lambda target: (frame, benchmark, days[-25:], {"frozen": "sha"}))
    market._read_version.cache_clear()
    market.refresh()
    return root, signature, days


def test_market_derivation_is_causal_and_classification_preserved(tape):
    frame, benchmark, days = tape
    whole_summary, whole_sector = market.derive(frame, benchmark)
    cutoff = days[69]
    summary, sectors = market.derive(frame.loc[frame["date"].le(cutoff)], benchmark)
    pd.testing.assert_frame_equal(summary, whole_summary.loc[whole_summary["date"].le(cutoff)].reset_index(drop=True))
    pd.testing.assert_frame_equal(sectors, whole_sector.loc[whole_sector["date"].le(cutoff)].reset_index(drop=True))
    assert whole_summary.iloc[-1]["advance_count"] == whole_summary.iloc[-1]["decline_count"] == 1
    assert whole_summary.iloc[-1]["amount"] == 2000
    assert whole_summary.iloc[-1]["breadth_above_ma20"] == .5
    assert "unknown" in whole_sector["industry"].values


def test_unavailable_prices_are_missing_not_zero_advances(tape):
    frame, benchmark, days = tape
    frame.loc[frame["date"].eq(days[-1]), ["open", "high", "low", "close"]] = np.nan
    view = market.frame_snapshot(frame, benchmark)
    assert view["summary"]["traded_count"] == 2
    assert view["summary"]["advance_count"] is None
    assert view["summary"]["breadth_above_ma20"] is None
    assert view["coverage"]["industry"]["status"] == "unavailable"


def test_reader_never_builds_or_queries_raw_when_unpublished(tmp_path, monkeypatch):
    monkeypatch.setattr(market, "ROOT", tmp_path / "absent")
    monkeypatch.setattr(market, "refresh", lambda *_: pytest.fail("read triggered build"))
    monkeypatch.setattr(market, "_inputs", lambda *_: pytest.fail("read touched warehouse"))
    assert market.snapshot()["status"] == "pending"


def test_published_dates_and_industry_chart_are_exact(published):
    _, _, days = published
    view = market.snapshot()
    assert view["date"] == days[-1].strftime("%Y-%m-%d")
    assert len(view["dates"]) == 25
    assert view["industry_date"] == view["date"]
    assert view["source"] == "capco_synthetic"
    cutoff = days[-10].strftime("%Y-%m-%d")
    chart = market.industry(cutoff, "J66")
    assert max(row["date"] for row in chart["rows"]) == cutoff
    assert all("amount" in row for row in chart["rows"])
    with pytest.raises(ValueError, match="交易日"):
        market.snapshot("2026-01-01")


def test_new_input_keeps_verified_view_and_reports_stale(published):
    _, signature, _ = published
    prior = market.snapshot()
    signature["raw"] = "new"
    stale = market.snapshot()
    assert stale["status"] == "stale"
    assert stale["revision"] == prior["revision"]
    assert stale["date"] == prior["date"]


def test_failed_refresh_never_changes_current_pointer(published, monkeypatch):
    root, _, _ = published
    before = (root / "current.json").read_bytes()
    monkeypatch.setattr(market, "_inputs", lambda *_: (_ for _ in ()).throw(ValueError("missing close")))
    with pytest.raises(ValueError, match="missing close"):
        market.refresh()
    assert (root / "current.json").read_bytes() == before


def test_tampered_published_table_is_rejected_even_after_cache(published):
    root, _, _ = published
    market.snapshot()
    revision = json.loads((root / "current.json").read_text())["revision"]
    path = root / revision / "industries.parquet"
    frame = pd.read_parquet(path)
    frame.loc[0, "close"] *= 2
    frame.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="摘要不符"):
        market.snapshot()


def test_changed_inputs_during_build_do_not_publish(published, monkeypatch):
    root, _, _ = published
    before = (root / "current.json").read_bytes()
    values = iter([{"raw": 1}, {"raw": 2}])
    monkeypatch.setattr(market, "_signature", lambda: next(values))
    with pytest.raises(ValueError, match="输入发生变化"):
        market.refresh()
    assert (root / "current.json").read_bytes() == before


def test_frozen_projection_uses_only_archive_inputs_and_retains_parent_identity(published, tape, monkeypatch):
    _, signature, _ = published
    frame, benchmark, days = tape
    identity = {"run_id": "archive", "model_id": "candidate", "report_sha256": "proof"}
    reference = market.publish_frozen(frame, benchmark, identity)
    assert market.frozen_reference(identity) == reference
    signature["raw"] = "later data"
    monkeypatch.setattr(market, "_inputs", lambda *_: pytest.fail("frozen reader touched warehouse"))
    frozen = market.frozen_snapshot(reference, days[-2].strftime("%Y-%m-%d"))
    assert frozen["status"] == "available" and frozen["date"] == days[-2].strftime("%Y-%m-%d")
    assert frozen["source_label"].startswith("封存行情")
    assert market.frozen_industry(reference, frozen["date"], "J66")["rows"][-1]["date"] == frozen["date"]
    changed = frame.copy()
    changed.loc[0, "close"] += 1
    with pytest.raises(ValueError, match="输入发生变化"):
        market.publish_frozen(changed, benchmark, identity)
    with pytest.raises(ValueError, match="父回测身份"):
        market.frozen_snapshot({**reference, "source_sha256": "different"})


def test_raw_execution_prices_cannot_be_called_adjusted_sector_index(published, tape):
    frame, benchmark, _ = tape
    with pytest.raises(ValueError, match="复权价格"):
        market.publish_frozen(frame, benchmark, {"run_id": "archive"}, adjusted=False)


def test_update_market_stage_dispatches_selected_archive_after_latest_view(monkeypatch):
    from my_strategy.research_workbench import market_context, market_update

    calls = []
    monkeypatch.setattr(market, "refresh", lambda day: calls.append(("latest", day)) or {"status": "completed"})
    monkeypatch.setattr(market_context, "refresh_selected_frozen",
                        lambda: calls.append(("archive", None)) or {"status": "completed"})
    assert market_update._refresh_market("2026-12-11")["status"] == "completed"
    assert calls == [("latest", "2026-12-11"), ("archive", None)]
