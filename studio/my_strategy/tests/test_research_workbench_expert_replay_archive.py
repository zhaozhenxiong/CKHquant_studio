"""Exercise the legacy CLI full-pool archive through its existing API routes."""

import json

import pandas as pd
import pytest

from my_strategy.research_workbench import expert_api, expert_replay, latent_api, stock_chart_api


RUN = "test-cli-replay"
ARM = "knn60_multimodal40"
SYMBOL = "000001.SZ"
DAYS = ["2025-01-02", "2025-01-03", "2025-01-06"]


@pytest.fixture
def cli_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(expert_api, "RUNS", tmp_path)
    monkeypatch.setattr(latent_api, "RUNS", tmp_path)
    monkeypatch.setattr(expert_api, "_jobs", lambda: [])
    root = tmp_path / RUN
    tables = root / "backtests/custom"
    tables.mkdir(parents=True)
    (root / "reports").mkdir()
    (root / "status.json").write_text('{"status":"completed"}', encoding="utf-8")
    report = {
        "mode": "expert_portfolio", "run": {"run_id": RUN, "task": expert_replay.TASK},
        "source": {"arm": ARM, "cost": "normal", "source_run_id": "prior-model", "approval": "production_fallback"},
        "coverage": {"model_start": DAYS[1], "model_end": DAYS[2], "generated_tail": {"generated_dates": DAYS[1:]}},
        "ledger_scope": {"start": DAYS[0], "end": DAYS[2], "sessions": 3},
        "window": {"start": DAYS[1], "end": DAYS[2], "sessions": 2, "opening_equity": 1000., "window_return": -.05},
        "ledger_metrics": {"total_return": -.05},
        "verification": {"cash_verified": True, "equity_verified": True, "next_session_verified": True},
        "sector_resonance": None,
        "pending_orders": {"status": "pending", "execution_date": "2025-01-07", "orders": [{"stock": SYMBOL}]},
    }
    (root / f"reports/{expert_replay.REPORT}").write_text(json.dumps(report), encoding="utf-8")
    daily = pd.DataFrame({
        "date": DAYS, "cash": [500., 500., 500.], "equity": [1000., 1100., 950.],
        "benchmark": [200., 190., 220.], "stale_positions": [0, 0, 0],
        "market_value": [500., 600., 450.], "listed_market_value": [500., 600., 450.],
        "stranded_delisted_value": [0., 0., 0.],
    })
    orders = pd.DataFrame([{
        "date": DAYS[0], "signal_date": "2024-12-31", "stock": SYMBOL, "side": "BUY",
        "status": "filled", "reason": None, "requested_shares": 100, "filled_shares": 100,
        "target_weight": .5, "reference_close": 5., "reference_date": "2024-12-31", "open": 5.,
    }])
    trades = pd.DataFrame([{
        "date": DAYS[0], "signal_date": "2024-12-31", "symbol": SYMBOL, "action": "BUY",
        "price": 5., "shares": 100, "fee": 0., "cash_flow": -500., "holding_cost_after": 5.,
        "position_after": 100, "target_weight": .5, "reason": None,
    }])
    positions = pd.DataFrame([{
        "date": DAYS[2], "stock": SYMBOL, "shares": 100, "mark_price": 4.5,
        "mark_date": DAYS[2], "market_value": 450.,
    }])
    for kind, table in (("daily", daily), ("orders", orders), ("trades", trades), ("positions", positions)):
        table.assign(run_id=RUN).to_parquet(tables / f"{ARM}_normal_{kind}.parquet", index=False)
    return root, tables


class _Handler:
    def _json(self, status, payload):
        self.status, self.payload = status, payload


def _get(route="", query=""):
    handler = _Handler()
    assert expert_api.handle_get(handler, f"/api/expert/replays/{RUN}{route}", query)
    return handler.status, handler.payload


def test_cli_report_uses_reported_window_and_prior_sealed_session(cli_archive, monkeypatch):
    root, tables = cli_archive
    path = root / f"reports/{expert_replay.REPORT}"
    stored = path.read_bytes()
    status, report = _get()
    assert status == 200
    assert report["archive"]["ledger_scope"]["sessions"] == 3
    assert report["archive"]["window"]["sessions"] == 2
    assert report["archive"]["performance"] == {
        "status": "available", "basis": "sealed_daily_ledger", "base_date": DAYS[0],
        "base_kind": "prior_ledger_session", "equity_base": 1000., "benchmark_base": 200.,
    }
    equity, benchmark = report["performance"]["series"]
    assert report["performance"]["benchmark"] == "000300.SH"
    assert [row["date"] for row in equity["points"]] == DAYS[1:]
    assert [row["nav"] for row in equity["points"]] == pytest.approx([1.1, .95])
    assert equity["points"][-1]["drawdown"] == pytest.approx(.95 / 1.1 - 1)
    assert [row["nav"] for row in benchmark["points"]] == pytest.approx([.95, 1.1])
    assert benchmark["points"][0]["drawdown"] == pytest.approx(-.05)
    assert report["pending_orders"] == json.loads(stored)["pending_orders"]
    assert path.read_bytes() == stored
    assert set(report["accounts"]) == {"full_pool"}
    url = report["accounts"]["full_pool"]["downloads"]["daily"]
    assert url == f"/api/expert/replays/{RUN}/downloads/custom--{ARM}_normal_daily.parquet"
    monkeypatch.setattr(latent_api, "_download", lambda handler, file: handler._json(200, file))
    assert _get(url.partition(RUN)[2]) == (200, tables / f"{ARM}_normal_daily.parquet")
    assert _get(f"/downloads/custom--{ARM}_double_daily.parquet")[0] == 404
    assert _get("/downloads/custom--watchlist_normal_daily.parquet")[0] == 404
    catalog = _Handler()
    assert expert_api.handle_get(catalog, "/api/expert/market-runs")
    entry, = catalog.payload["runs"]
    assert (entry["run_id"], entry["origin"], entry["sector_status"]) == (RUN, "cli", "unavailable")


def test_cli_diagnostics_report_missing_benchmark_and_untrusted_ledger(cli_archive):
    _, tables = cli_archive
    path = tables / f"{ARM}_normal_daily.parquet"
    daily = pd.read_parquet(path).drop(columns="benchmark")
    daily.to_parquet(path, index=False)
    status, report = _get()
    assert status == 200 and report["archive"]["performance"]["status"] == "partial"
    assert [row["id"] for row in report["performance"]["series"]] == ["full_pool"]
    assert report["performance"]["benchmark"] is None
    daily.loc[0, "run_id"] = None
    daily.to_parquet(path, index=False)
    status, report = _get()
    assert status == 200 and report["archive"]["performance"]["status"] == "unavailable"
    assert report["performance"]["series"] == []
    assert _get("/activity")[0] == 409
    assert _get("/holdings")[0] == 409


def test_cli_account_serves_sealed_activity_holdings_and_stock_bars(cli_archive, monkeypatch):
    _, tables = cli_archive
    pd.DataFrame({
        "stock": [SYMBOL] * 3, "date": [*DAYS[1:], "2025-01-07"],
        "trade_open": [5., 5., 99.], "trade_high": [6., 5., 99.], "trade_low": [5., 4.5, 99.],
        "trade_close": [6., 4.5, 99.], "volume": [100, 100, 100], "source": ["sealed"] * 3,
    }).to_parquet(tables / f"{ARM}_generated_tail_panel.parquet", index=False)
    monkeypatch.setattr(stock_chart_api, "view", lambda *args, **kwargs: pytest.fail("CLI chart read live history"))
    status, activity = _get("/activity")
    assert status == 200 and activity["summary"]["sessions"] == 2
    assert activity["summary"]["trades"] == activity["summary"]["orders"] == 0
    assert activity["evidence"]["basis"] == "unavailable"
    status, holdings = _get("/holdings")
    assert status == 200 and holdings["summary"]["status"] == "verified"
    assert holdings["as_of"] == DAYS[2] and holdings["context"]["cost_history_start"] == DAYS[0]
    assert holdings["holdings"][0]["cost_per_share"] == 5.
    status, chart = _get("/stock-chart", f"symbol={SYMBOL}&start={DAYS[0]}&end=2025-01-07")
    assert status == 200 and chart["context"]["price_source"] == "frozen_raw"
    assert [row["time"] for row in chart["bars"]] == DAYS[1:]
    assert chart["strategies"][0]["events"] == []
    assert chart["strategies"][0]["positions"][0]["shares"] == 100
    assert chart["strategies"][0]["decision_evidence"]["status"] == "unavailable"
    for route, query in (("/activity", ""), ("/holdings", ""), ("/stock-chart", f"&symbol={SYMBOL}")):
        assert _get(route, f"account=watchlist{query}")[0] == 404
