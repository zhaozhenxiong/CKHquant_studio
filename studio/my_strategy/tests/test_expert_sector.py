import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.latent_quant.domestic_runner import FrozenInputs
from my_strategy.latent_quant.execution import Strategy, simulate
from my_strategy.research_workbench import expert_api, expert_replay, expert_research, expert_sector, latent_api


def _archive(tmp_path, monkeypatch, *, industry="technology", session_count=10):
    root = tmp_path / "sector-run"
    root.mkdir()
    days = pd.bdate_range("2026-01-02", periods=80)
    frame = pd.MultiIndex.from_product([days, ["600000.SH", "600001.SH"]], names=["date", "stock"]).to_frame(index=False)
    technology = frame["stock"].eq("600001.SH")
    frame["industry"] = technology.map({True: industry, False: "banks"})
    frame["board"] = "sh_main"
    frame["close"] = 10 + frame.groupby("stock").cumcount() * technology.map({True: 0.08, False: 0.02})
    frame["open"] = frame["close"] * 0.998
    frame["high"] = frame[["open", "close"]].max(axis=1) * 1.01
    frame["low"] = frame[["open", "close"]].min(axis=1) * 0.99
    frame["trade_open"] = frame["open"]
    frame["trade_close"] = frame["close"]
    frame["has_trade_price"] = True
    frame["amount"] = 20_000_000 + frame.groupby("stock").cumcount() * 100_000
    frame["volume"] = 2_000_000
    frame["turnover"] = 0.02
    frame["suspended"] = False
    frame["signal_eligible"] = True
    benchmark = pd.Series(1.001 ** pd.RangeIndex(len(days)), index=days)
    sessions = days[-session_count:]
    outcome = simulate(
        frame, pd.Series(technology.map({True: 0.03, False: 0.01}), index=frame.index), sessions,
        benchmark.pct_change(fill_method=None), run_id="sector-run",
        strategy=Strategy(rebalance_days=2, top_n=1, selection_mode="cross_sectional_rank", min_score=None),
    )
    report = expert_sector.write_sector_artifacts(
        root, frame, benchmark, outcome["selection_candidates"], outcome["sector_candidate_daily"],
    )
    ledger_dir = root / "backtests/custom"
    ledger_dir.mkdir(parents=True)
    for name in ("daily", "selection_candidates", "sector_candidate_daily"):
        outcome[name].to_parquet(ledger_dir / f"full_pool_normal_{name}.parquet", index=False)
    assert report["status"] == "available"
    assert report["classification"] == "point_in_time_capco"
    (root / "status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    replay = {
        "mode": "expert_watchlist", "run": {"run_id": root.name, "task": "expert-stock-portfolio-replay"},
        "source": {"cost": "normal", "selection_policy": {"rebalance_days": 2}},
        "accounts": {"full_pool": {"downloads": {"daily": "full_pool_normal_daily.parquet"}}},
    }
    (root / "reports/expert_stock_replay.json").write_text(json.dumps(replay), encoding="utf-8")
    monkeypatch.setattr(latent_api, "_run_folder", lambda run_id: root if run_id == root.name else tmp_path / run_id)
    return root, outcome, sessions


def test_sector_overview_chart_and_candidate_drilldown_reconcile(tmp_path, monkeypatch):
    root, outcome, sessions = _archive(tmp_path, monkeypatch)
    selected = str(sessions[0].date())
    overview = expert_sector.overview(root.name, f"date={selected}")
    assert overview["status"] == "available"
    assert overview["totals"]["purchase_candidate_count"] == 1
    assert overview["totals"]["fill_count"] == len(outcome["trades"].loc[outcome["trades"]["signal_date"].eq(selected)])
    assert overview["execution_totals"] == {
        "date": selected, "status": "unavailable", "order_count": None, "fill_count": None,
    }
    technology = next(row for row in overview["sectors"] if row["industry"] == "technology")
    assert technology["purchase_candidate_count"] == technology["target_count"] == 1
    assert technology["market_trend_score"] == 3
    assert technology["resonance_state"] == "strong_up"
    assert overview["resonance_basis"] == "capco_full"
    assert technology["resonance_evidence"] == {
        "status": "available", "reason": None, "price": True, "relative_strength": True,
        "breadth": True, "activity": True,
    }
    assert technology["sparkline"]

    chart = expert_sector.chart(root.name, "technology", f"start={selected}&end={sessions[-1].date()}")
    assert chart["status"] == "available"
    assert len(chart["series"]) == len(sessions)
    benchmark = pd.Series(1.001 ** pd.RangeIndex(len(days := pd.bdate_range("2026-01-02", periods=80))))
    assert chart["series"][0]["benchmark_normalized"] == pytest.approx(
        1.008 * float(benchmark.iloc[-len(sessions)] / benchmark.iloc[0]),
    )
    assert chart["series"][-1]["benchmark_normalized"] / chart["series"][0]["benchmark_normalized"] == pytest.approx(
        float(benchmark.iloc[-1] / benchmark.iloc[-len(sessions)]),
    )
    assert chart["downloads"]["chart_csv"].endswith(".csv")
    assert chart["series"][1]["selection_reason"] == "NOT_REBALANCE_DAY"

    candidates = expert_sector.candidates(root.name, "technology", f"date={selected}")
    assert len(candidates["rows"]) == 1
    assert candidates["rows"][0]["stock"] == "600001.SH"
    assert candidates["rows"][0]["purchase_candidate"] is True
    assert candidates["rows"][0]["order_count"] == 1
    relative = expert_sector.authorized_download(root, {}, "sector_daily.csv")
    assert (root / relative).is_file()


def test_sector_actual_execution_dates_do_not_relabel_signal_totals(tmp_path, monkeypatch):
    root, outcome, sessions = _archive(tmp_path, monkeypatch)
    ledger = root / "backtests/custom"
    orders, trades = (ledger / f"full_pool_normal_{kind}.parquet" for kind in ("orders", "trades"))
    outcome["orders"].to_parquet(orders, index=False)
    outcome["trades"].to_parquet(trades, index=False)
    signal_day, execution_day = (str(day.date()) for day in sessions[:2])
    signal = expert_sector.overview(root.name, f"date={signal_day}")
    execution = expert_sector.overview(root.name, f"date={execution_day}")
    assert signal["totals"]["order_count"] == signal["totals"]["fill_count"] == 1
    assert signal["execution_totals"] == {
        "date": signal_day, "status": "available", "order_count": 0, "fill_count": 0,
    }
    assert execution["totals"]["order_count"] == execution["totals"]["fill_count"] == 0
    assert execution["execution_totals"] == {
        "date": execution_day, "status": "available", "order_count": 1, "fill_count": 1,
    }

    orders.unlink()
    partial = expert_sector.overview(root.name, f"date={execution_day}")
    assert partial["execution_totals"] == {
        "date": execution_day, "status": "partial", "order_count": None, "fill_count": 1,
    }


def test_replay_uses_the_submitted_native_snapshot_after_latest_moves(monkeypatch):
    earlier = {"snapshot": "earlier", "manifest_sha256": "a" * 64}
    later = {"snapshot": "later", "manifest_sha256": "b" * 64}
    monkeypatch.setattr("my_strategy.research_workbench.fuyao_sector.snapshot_identity", lambda: later)
    spec = {"sector_provider": "ths_fuyao", "scope": "watchlist"}
    assert expert_replay._sector_snapshot(spec) == later
    assert expert_replay._sector_snapshot({**spec, "input_identity": {"sector_snapshot": earlier}}) == earlier
    assert expert_replay._sector_snapshot({**spec, "sector_provider": "capco"}) is None


@pytest.mark.parametrize(("session_count", "due_at_end"), [(9, True), (10, False)])
def test_legacy_capco_names_and_terminal_schedule_are_resolved_on_read(tmp_path, monkeypatch, session_count, due_at_end):
    root, _, sessions = _archive(tmp_path, monkeypatch, industry="R87", session_count=session_count)
    report_path = root / "reports/sector_resonance.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    name = "广播、电视、电影和录音制作业"
    assert report["industries"]["R87"]["name"] == name
    report["industries"]["R87"]["name"] = "R87"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    features_path = root / "features/sector_daily.parquet"
    features = pd.read_parquet(features_path)
    features["industry_name"] = features["industry"]
    features.to_parquet(features_path, index=False)
    snapshots = [path.read_bytes() for path in (features_path, report_path)]

    overview = expert_sector.overview(root.name, "")
    row = next(row for row in overview["sectors"] if row["industry"] == "R87")
    assert row["industry_name"] == name and row["is_rebalance"] is False
    assert overview["decision_reason"] == "END_OF_EVALUATION"
    assert overview["rebalance_due"] is due_at_end
    assert overview["previous_rebalance_date"] == str(sessions[-(3 if due_at_end else 2)].date())
    assert overview["totals"]["purchase_candidate_count"] == 0
    chart = expert_sector.chart(root.name, "R87", "")
    assert chart["industry_name"] == chart["series"][-1]["industry_name"] == name
    assert chart["series"][-1]["rebalance_due"] is due_at_end
    assert chart["series"][-1]["selection_reason"] == "END_OF_EVALUATION"
    assert [path.read_bytes() for path in (features_path, report_path)] == snapshots


def test_sector_overview_separates_requested_effective_and_warmup_ranges(tmp_path, monkeypatch):
    root, _, sessions = _archive(tmp_path, monkeypatch)
    report_path = root / "reports/expert_stock_replay.json"
    replay = json.loads(report_path.read_text(encoding="utf-8"))
    replay["coverage"] = {
        "requested_start": str(sessions[2].date()),
        "requested_end": str((sessions[-1] + pd.Timedelta(days=7)).date()),
        "model_start": str(sessions[2].date()),
        "model_end": str(sessions[-2].date()),
    }
    report_path.write_text(json.dumps(replay), encoding="utf-8")

    overview = expert_sector.overview(root.name, "")
    expected_dates = [str(day.date()) for day in sessions[2:]]
    assert overview["date"] == overview["summary_date"] == expected_dates[-1]
    assert overview["dates"] == expected_dates
    assert overview["requested_range"] == {
        "start": str(sessions[2].date()), "end": str((sessions[-1] + pd.Timedelta(days=7)).date()),
    }
    assert overview["effective_range"] == {"start": expected_dates[0], "end": expected_dates[-1]}
    assert overview["available_range"] == {"start": "2026-01-02", "end": expected_dates[-1]}
    with pytest.raises(expert_api.RouteError, match="实际回测区间"):
        expert_sector.overview(root.name, f"date={sessions[0].date()}")
    with pytest.raises(expert_api.RouteError) as outside:
        expert_sector.candidates(root.name, "technology", f"date={sessions[0].date()}")
    assert outside.value.code == "unknown_sector_date"

    requested_end = replay["coverage"]["requested_end"]
    chart = expert_sector.chart(root.name, "technology", f"start={sessions[0].date()}&end={requested_end}")
    assert [row["date"] for row in chart["series"]] == expected_dates
    with pytest.raises(expert_api.RouteError) as disjoint:
        expert_sector.chart(root.name, "technology", f"start={sessions[0].date()}&end={sessions[1].date()}")
    assert disjoint.value.code == "empty_sector_range"


def test_sector_defaults_to_terminal_ledger_day_with_missing_industry_evidence(tmp_path, monkeypatch):
    root, _, sessions = _archive(tmp_path, monkeypatch)
    end = str(sessions[-1].date())
    previous = str(sessions[-2].date())
    for path in (
        root / "features/sector_daily.parquet",
        root / "features/sector_candidate_daily.parquet",
        root / "backtests/custom/full_pool_normal_selection_candidates.parquet",
    ):
        frame = pd.read_parquet(path)
        frame.loc[pd.to_datetime(frame["date"]).lt(sessions[-1])].to_parquet(path, index=False)

    overview = expert_sector.overview(root.name, "")
    assert overview["date"] == overview["summary_date"] == overview["dates"][-1] == end
    assert overview["effective_range"]["end"] == end
    assert overview["available_range"]["end"] == previous
    assert overview["previous_price_date"] == previous
    assert {row["industry"] for row in overview["industry_catalog"]} == {"banks", "technology"}
    assert overview["sectors"] == []
    assert overview["candidate_status"] == overview["market_status"] == "unavailable"

    detail = expert_sector.candidates(root.name, "technology", "")
    assert (detail["date"], detail["status"], detail["rows"]) == (end, "unavailable", [])
    assert expert_sector.candidates(root.name, "technology", f"date={previous}")["rows"]
    chart = expert_sector.chart(root.name, "technology", f"start={end}&end={end}")
    assert chart["status"] == "unavailable" and [row["date"] for row in chart["series"]] == [end]
    assert chart["series"][0]["availability"] == {"price": "missing", "breadth": "missing", "candidates": "missing"}


def test_sector_sparklines_preserve_internal_trading_day_gaps(tmp_path, monkeypatch):
    root, _, sessions = _archive(tmp_path, monkeypatch)
    prices = root / "features/sector_daily.parquet"
    rows = pd.read_parquet(prices)
    missing = sessions[-2]
    rows.loc[~(rows["industry"].eq("technology") & pd.to_datetime(rows["date"]).eq(missing))].to_parquet(prices, index=False)

    response = expert_sector.overview(root.name, "")
    series = next(row["sparkline"] for row in response["sectors"] if row["industry"] == "technology")
    assert [point["date"] for point in series] == sessions.strftime("%Y-%m-%d").tolist()
    assert series[-2]["value"] is None
    assert series[-3]["value"] is not None and series[-1]["value"] is not None

    monkeypatch.setattr(expert_sector, "_view", lambda *_: (root, {"view": "ths_verified", "available_views": []}))
    chart = expert_sector.chart(root.name, "technology", "view=ths_verified")
    assert "chart_csv" not in chart["downloads"]
    assert "sector-view--ths_verified--sector_daily.csv" in chart["downloads"]["sector_daily"]


def test_sector_overview_http_route(tmp_path, monkeypatch):
    root, _, sessions = _archive(tmp_path, monkeypatch)
    monkeypatch.setattr(expert_api, "_folder", lambda run_id: root if run_id == root.name else tmp_path / run_id)

    class Handler:
        def _json(self, status, payload):
            self.result = status, payload

        def _send(self, status, body, content_type):
            self.download = status, body, content_type

    handler = Handler()
    assert expert_api.handle_get(
        handler, f"/api/expert/replays/{root.name}/sectors", f"date={sessions[0].date()}",
    )
    status, payload = handler.result
    assert status == 200
    assert payload["status"] == "available"
    assert payload["totals"]["purchase_candidate_count"] == 1

    key = expert_sector.sector_key("technology")
    assert expert_api.handle_get(
        handler, f"/api/expert/replays/{root.name}/downloads/sector--{key}--chart.png", "",
    )
    status, body, content_type = getattr(handler, "download", (None, None, None))
    assert status == 200, getattr(handler, "result", None)
    assert content_type == "image/png"
    assert body.startswith(b"\x89PNG")


def test_sector_training_view_uses_only_market_features_and_supports_leave_one_out(tmp_path, monkeypatch):
    _archive(tmp_path, monkeypatch)
    days = pd.bdate_range("2026-01-02", periods=80)
    stocks = pd.MultiIndex.from_product([days, ["600000.SH", "600001.SH"]], names=["date", "stock"]).to_frame(index=False)
    stocks["industry"] = stocks["stock"].eq("600001.SH").map({True: "technology", False: "banks"})
    stocks["open"] = stocks["close"] = stocks["high"] = stocks["low"] = 10.0
    stocks["amount"] = 20_000_000.0
    stocks["turnover"] = 0.02
    benchmark = pd.Series(1.001 ** pd.RangeIndex(len(days)), index=days)
    data = FrozenInputs(stocks, days, benchmark.pct_change(fill_method=None), pd.DataFrame(), pd.DataFrame(), {}, benchmark)
    attached, evidence = expert_research._verified_sector(data, True)
    assert evidence["candidate_features_used"] is False
    assert "sector_market_trend_score" in attached.frame
    assert not any("candidate" in column for column in evidence["features"])
    assert attached.frame["sector_relative_strength_20d"].notna().any()
    unchanged, disabled = expert_research._verified_sector(data, False)
    assert unchanged.frame is stocks and disabled["enabled"] is False

    weights = {"supertrend_atr": 0.25, "domestic_gpu": 0.5, "sector_gpu": 0.25}
    ablations = expert_research._ablations(weights, {"domestic_gpu": (), "sector_gpu": ()})
    without = ablations["fusion_no_sector"]["weights"]
    assert "sector_gpu" not in without
    assert sum(without.values()) == pytest.approx(1.0)
    assert ablations["fusion_no_sector"]["extra_models_fitted"] is False


def test_empty_candidate_ledgers_return_explicit_empty_results(tmp_path, monkeypatch):
    root, _, sessions = _archive(tmp_path, monkeypatch)
    end = str(sessions[-1].date())
    selection = root / "backtests/custom/full_pool_normal_selection_candidates.parquet"
    for path in (
        root / "features/sector_candidate_daily.parquet",
        selection,
    ):
        pd.read_parquet(path).iloc[0:0].to_parquet(path, index=False)

    overview = expert_sector.overview(root.name, "")
    assert overview["status"] == "available"
    assert overview["candidate_status"] == "available"
    assert overview["dates"] == [str(day.date()) for day in sessions]
    assert overview["date"] == end and overview["sectors"]
    assert all(value == 0 for value in overview["totals"].values())
    assert all(row["selection_reason"] == "NO_CANDIDATE_ROWS" for row in overview["sectors"])

    chart = expert_sector.chart(root.name, "technology", "")
    assert chart["status"] == "available" and chart["series"]
    assert all(row["purchase_candidate_count"] == 0 for row in chart["series"])
    detail = expert_sector.candidates(root.name, "technology", "")
    assert (detail["date"], detail["status"], detail["rows"]) == (end, "available", [])

    selection.unlink()
    missing = expert_sector.candidates(root.name, "technology", "")
    assert (missing["date"], missing["status"], missing["rows"]) == (end, "unavailable", [])
    incomplete = expert_sector.overview(root.name, "")
    assert incomplete["candidate_status"] == "unavailable"
    assert all(value is None for value in incomplete["totals"].values())


def test_candidates_survive_missing_market_table_and_ledger_tampering_is_rejected(tmp_path, monkeypatch):
    root, _, sessions = _archive(tmp_path, monkeypatch)
    selected = str(sessions[0].date())
    market = root / "features/sector_daily.parquet"
    saved = market.with_suffix(".saved")
    market.rename(saved)
    missing = expert_sector.overview(root.name, "")
    assert missing["status"] == "available"
    assert missing["market_status"] == "unavailable" and missing["candidate_status"] == "available"
    candidate_chart = expert_sector.chart(root.name, "technology", "")
    assert candidate_chart["coverage"]["price"]["sessions"] == 0
    assert candidate_chart["coverage"]["candidates"]["sessions"] == len(sessions)
    saved.rename(market)

    path = root / "features/sector_candidate_daily.parquet"
    changed = pd.read_parquet(path)
    changed.loc[changed.index[0], "purchase_candidate_count"] += 1
    changed.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="不一致"):
        expert_sector.overview(root.name, f"date={selected}")


def test_native_ths_archive_separates_display_classification_and_preserves_execution_counts(tmp_path, monkeypatch):
    root, outcome, sessions = _archive(tmp_path, monkeypatch)
    days = pd.bdate_range("2026-01-02", periods=80)
    daily = []
    for code, growth in (("881270.TI", 1.002), ("881273.TI", 1.001)):
        close = 100 * growth ** np.arange(len(days))
        daily.append(pd.DataFrame({
            "date": days, "industry": code, "industry_name": "元件" if code == "881270.TI" else "白酒",
            "open": close * 0.999, "high": close * 1.001, "low": close * 0.998, "close": close,
            "amount": 1e9 + np.arange(len(days)) * 1e6,
        }))
    native_daily = pd.concat(daily, ignore_index=True)
    memberships = pd.DataFrame([
        {"stock": "600001.SH", "industry": "881270.TI", "industry_name": "元件", "effective_from": days[0]},
        {"stock": "600000.SH", "industry": "881273.TI", "industry_name": "白酒", "effective_from": days[0]},
    ])
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps({"provider": "ths_fuyao"}), encoding="utf-8")
    snapshot = {
        "root": root, "daily": native_daily, "memberships": memberships,
        "manifest": {"observed_at": "2026-01-02T09:00:00+08:00", "effective_from": "2026-01-02",
                     "catalog_rows": 2, "classified_stocks": 2},
    }
    monkeypatch.setattr("my_strategy.research_workbench.fuyao_sector.load_latest_snapshot", lambda: snapshot)
    days_index = pd.DatetimeIndex(days)
    stocks = pd.MultiIndex.from_product([days_index, ["600000.SH", "600001.SH"]], names=["date", "stock"]).to_frame(index=False)
    stocks["industry"] = stocks["stock"].eq("600001.SH").map({True: "technology", False: "banks"})
    stocks["open"] = stocks["close"] = stocks["high"] = stocks["low"] = 10.0
    stocks["amount"] = 20_000_000.0
    benchmark = pd.Series(1.001 ** np.arange(len(days)), index=days)
    report = expert_sector.write_sector_artifacts(
        root, stocks, benchmark, outcome["selection_candidates"], outcome["sector_candidate_daily"], provider="ths_fuyao",
    )
    assert report["provider"] == "ths_fuyao" and report["price_basis"] == "ths_native_index"
    assert set(report["industries"]) == {"881270.TI", "881273.TI"}
    overview = expert_sector.overview(root.name, f"date={sessions[0].date()}")
    assert overview["provider"] == "ths_fuyao"
    assert overview["resonance_basis"] == "ths_native_trend"
    expected_orders = int(outcome["sector_candidate_daily"].loc[
        outcome["sector_candidate_daily"]["date"].eq(str(sessions[0].date())), "order_count",
    ].sum())
    assert overview["totals"]["order_count"] == expected_orders
    technology = next(row for row in overview["sectors"] if row["industry"] == "881270.TI")
    assert technology["industry_name"] == "元件" and technology["purchase_candidate_count"] == 1
    assert technology["breadth_above_ma20"] is None and technology["constituent_count"] is None
    assert technology["resonance_evidence"] == {
        "status": "native_trend_only", "reason": "MISSING_BREADTH", "price": True,
        "relative_strength": True, "breadth": False, "activity": True,
    }
    chart = expert_sector.chart(root.name, "881270.TI", f"start={sessions[0].date()}&end={sessions[-1].date()}")
    assert chart["industry_name"] == "元件"
    assert all(row["resonance_state"] == "insufficient" for row in chart["series"])
    assert all(row["resonance_evidence"]["status"] == "native_trend_only" for row in chart["series"])
    assert all(row["breadth_above_ma20"] is None for row in chart["series"])
    detail = expert_sector.candidates(root.name, "881270.TI", f"date={sessions[0].date()}")
    assert detail["rows"][0]["stock"] == "600001.SH"
    assert detail["downloads"]["selection_candidates"].endswith("sector_selection_candidates.parquet")
    relative = expert_sector.authorized_download(root, {}, "sector_selection_candidates.parquet")
    assert (root / relative).is_file()

    late_memberships = memberships.copy()
    late_memberships["effective_from"] = days[-1]
    snapshot["memberships"] = late_memberships
    expert_sector.write_sector_artifacts(
        root, stocks, benchmark, outcome["selection_candidates"], outcome["sector_candidate_daily"], provider="ths_fuyao",
    )
    before_snapshot = expert_sector.overview(root.name, f"date={sessions[0].date()}")
    assert set(row["industry"] for row in before_snapshot["sectors"]) == {"881270.TI", "881273.TI", "unknown"}
    native_rows = [row for row in before_snapshot["sectors"] if row["industry"] != "unknown"]
    assert all(row["purchase_candidate_count"] is None for row in native_rows)
    assert all(row["selection_reason"] == "NO_POINT_IN_TIME_MEMBERSHIP" for row in native_rows)
    unknown = next(row for row in before_snapshot["sectors"] if row["industry"] == "unknown")
    assert unknown["purchase_candidate_count"] == 1
    native_chart = expert_sector.chart(
        root.name, "881270.TI", f"start={sessions[0].date()}&end={sessions[0].date()}",
    )
    assert native_chart["series"][0]["purchase_candidate_count"] is None
    assert native_chart["series"][0]["selection_reason"] == "NO_POINT_IN_TIME_MEMBERSHIP"
    unknown_chart = expert_sector.chart(root.name, "unknown", f"date={sessions[0].date()}")
    assert unknown_chart["status"] == "available"
    assert unknown_chart["series"][0]["availability"]["price"] == "missing"
    assert unknown_chart["series"][0]["purchase_candidate_count"] == 1
    unknown_detail = expert_sector.candidates(root.name, "unknown", f"date={sessions[0].date()}")
    assert len(unknown_detail["rows"]) == 2
    early_detail = expert_sector.candidates(root.name, "881270.TI", f"date={sessions[0].date()}")
    assert early_detail["availability"] == "membership_unavailable" and early_detail["unclassified_available"] is True

    # Preserve a real zero candidate with coverage even when the native candle is missing.
    snapshot["daily"] = native_daily.loc[native_daily["date"].lt(days[-1])]
    snapshot["memberships"] = memberships.assign(
        effective_from=days[-2],
        observed_at=f"{days[-2].date()}T17:17:00+08:00",
    )
    pinned = {"snapshot": "verified-native", "manifest_sha256": "a" * 64}

    def load_pinned(identity):
        assert identity == pinned
        return snapshot

    monkeypatch.setattr("my_strategy.research_workbench.fuyao_sector.load_snapshot", load_pinned)
    revised = expert_sector.write_sector_artifacts(
        root, stocks, benchmark, outcome["selection_candidates"], outcome["sector_candidate_daily"],
        provider="ths_fuyao", snapshot_identity=pinned, include_figures=False,
    )
    assert revised["breadth_scope"] == "point_in_time_replay_universe"
    short = expert_sector.chart(root.name, "881270.TI", f"start={days[-1].date()}&end={days[-1].date()}")
    assert short["start"] == short["end"] == str(days[-1].date())
    row = short["series"][0]
    assert (row["industry_name"], row["purchase_candidate_count"], row["breadth_above_ma20"]) == ("元件", 0, 0)
    assert row["availability"] == {"price": "missing", "breadth": "available", "candidates": "available"}
    assert row["resonance_evidence"]["status"] == "unavailable"
    assert row["resonance_evidence"]["reason"] == "MISSING_PRICE"
    assert short["coverage"]["breadth"]["sessions"] == 1
    previous = expert_sector.chart(root.name, "881270.TI", f"start={days[-2].date()}&end={days[-2].date()}")
    assert previous["series"][0]["availability"]["candidates"] == "membership_unavailable"
    assert previous["series"][0]["breadth_above_ma20"] is None
