"""Archived expert stock charts bind raw history to the authorized replay ledger."""

import json

import pandas as pd
import pytest

from my_strategy.research_workbench import (
    expert_api,
    expert_backtest_chart as api,
    expert_replay,
    expert_tail_replay,
    latent_api,
    stock_chart_api,
)


@pytest.fixture
def archived_chart(tmp_path, monkeypatch):
    monkeypatch.setattr(latent_api, "RUNS", tmp_path)
    run = "test-chart"
    folder = tmp_path / run
    table = folder / "backtests/custom"
    table.mkdir(parents=True)
    (folder / "reports").mkdir()
    (folder / "status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    days = ["2025-01-02", "2025-01-03"]
    report = {
        "mode": "expert_watchlist", "run": {"run_id": run, "task": expert_replay.TASK},
        "source": {"cost": "double", "arm": "domestic_gpu", "approval": "research_only",
                   "source_run_id": "source-research", "model_version": "full-model-version",
                   "requested_model_sessions": days},
        "coverage": {"requested_start": days[0], "requested_end": days[-1]},
        "window": {"start": days[0], "end": days[-1]},
        "accounts": {"full_pool": {"downloads": {
            "daily": "daily", "orders": "orders", "trades": "trades", "positions": "positions",
        }},
                     "watchlist": {"downloads": {}}},
    }
    (folder / f"reports/{expert_replay.REPORT}").write_text(json.dumps(report), encoding="utf-8")
    orders = pd.DataFrame([
        {"date": "2025-01-02", "signal_date": "2025-01-01", "stock": "000001.SZ", "side": "BUY",
         "status": "filled", "reason": None, "requested_shares": 100, "target_weight": .1,
         "reference_close": 10., "reference_date": "2025-01-01", "open": 10.1},
        {"date": "2025-01-03", "signal_date": "2025-01-02", "stock": "000001.SZ", "side": "SELL",
         "status": "pretrade_rejected", "reason": "suspended", "requested_shares": 0, "target_weight": 0.,
         "reference_close": 10.2, "reference_date": "2025-01-02", "open": None},
        {"date": "2025-01-02", "signal_date": "2025-01-01", "stock": "000002.SZ", "side": "BUY",
         "status": "filled", "reason": None, "requested_shares": 200, "target_weight": .1,
         "reference_close": 20., "reference_date": "2025-01-01", "open": 20.1},
    ])
    trades = pd.DataFrame([
        {"date": "2025-01-02", "signal_date": "2025-01-01", "symbol": "000001.SZ", "action": "BUY",
         "price": 10.1, "shares": 100, "fee": 1., "transfer_fee_paid": .1, "target_weight": .1, "reason": None},
        {"date": "2025-01-02", "signal_date": "2025-01-01", "symbol": "000002.SZ", "action": "BUY",
         "price": 20.1, "shares": 200, "fee": 1., "transfer_fee_paid": .1, "target_weight": .1, "reason": None},
    ])
    positions = pd.DataFrame([
        {"date": "2025-01-02", "stock": "000001.SZ", "shares": 100, "mark_price": 10.1,
         "mark_date": "2025-01-02", "market_value": 1010.},
        {"date": "2025-01-02", "stock": "000002.SZ", "shares": 200, "mark_price": 20.1,
         "mark_date": "2025-01-02", "market_value": 4020.},
    ])
    daily = pd.DataFrame({"date": days})
    for kind, frame in (("daily", daily), ("orders", orders), ("trades", trades), ("positions", positions)):
        frame.to_parquet(table / f"full_pool_double_{kind}.parquet", index=False)

    calls = []

    def raw_view(symbol, *, start=None, end=None):
        calls.append({"symbol": symbol, "start": start, "end": end})
        return {
            "symbol": symbol, "name": "测试股票", "bars": [{"time": "2025-01-02", "open": 10., "high": 10.2,
                                                             "low": 9.9, "close": 10.1, "volume": 1000}],
            "nontrading": [], "strategies": [], "warnings": [], "sources": [{"kind": "raw_warehouse"}],
            "context": {"run_id": None, "profile": None, "fold": None, "cost": None,
                        "start": start or "2025-01-02", "end": end or "2025-01-03",
                        "coverage_start": "2025-01-02", "coverage_end": "2025-01-03"},
            "research": {"status": "available"},
        }

    monkeypatch.setattr(stock_chart_api, "view", raw_view)
    return run, folder, calls


def test_chart_binds_archive_cost_and_filters_authorized_stock_ledger(archived_chart):
    run, _, calls = archived_chart
    result = api.chart(run, "symbol=000001.SZ&start=2025-01-01&end=2025-01-03")
    assert calls == [{"symbol": "000001.SZ", "start": "2025-01-02", "end": "2025-01-03"}]
    assert result["bars"][0]["close"] == 10.1
    assert result["context"]["run_id"] == run and result["context"]["profile"] == "expert"
    assert result["context"]["cost"] == "double" and result["context"]["fold"] is None
    assert result["context"]["replay"]["mode"] == "expert_portfolio_archive"
    assert result["context"]["replay"]["source_run_id"] == "source-research"
    assert result["context"]["replay"]["coverage"] == {
        "requested_start": "2025-01-02", "requested_end": "2025-01-03", "model_start": None, "model_end": None,
    }
    assert result["context"]["price_source"] == "raw_warehouse_archive_window"
    assert "未封存" in result["sources"][0]["label"]
    assert len(result["strategies"]) == 1
    strategy = result["strategies"][0]
    assert strategy["id"] == "full_pool" and strategy["status"] == "covered"
    assert [(event["stage"], event.get("action") or event.get("side")) for event in strategy["events"]] == [
        ("fill", "BUY"), ("rejected", "SELL"),
    ]
    assert strategy["events"][0]["signal_date"] == "2025-01-01"
    assert all(event["source_url"].startswith(f"/api/expert/replays/{run}/downloads/custom--full_pool_double_")
               for event in strategy["events"])
    assert len(strategy["positions"]) == 1 and strategy["positions"][0]["shares"] == 100
    assert strategy["predictions"] == []
    assert result["sources"][-1]["report_url"] == f"/api/expert/replays/{run}"
    assert "指定回放" in result["warnings"][-1]


@pytest.mark.parametrize("query", [
    "account=benchmark&symbol=000001.SZ", "symbol=000001", "symbol=../secret",
    "symbol=000001.SZ&symbol=000002.SZ", "symbol=000001.SZ&start=2025-1-02",
    "symbol=000001.SZ&start=2025-01-03&end=2025-01-02", "symbol=000001.SZ&cost=normal",
])
def test_invalid_archive_chart_queries_are_rejected_before_run_lookup(query):
    with pytest.raises(latent_api.RouteError) as error:
        api.chart("not-a-run", query)
    assert error.value.status == 400


def test_archive_chart_requires_an_authorized_account(archived_chart):
    run, folder, calls = archived_chart
    with pytest.raises(latent_api.RouteError) as error:
        api.chart(run, "account=watchlist&symbol=000001.SZ")
    assert error.value.status == 404

    (folder / "backtests/custom/full_pool_double_daily.parquet").unlink()
    with pytest.raises(latent_api.RouteError) as unavailable:
        api.chart(run, "symbol=000001.SZ")
    assert unavailable.value.status == 409
    assert unavailable.value.code == "archive_range_unavailable"
    assert calls == []

    (folder / "status.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")
    with pytest.raises(latent_api.RouteError) as unfinished:
        api.chart(run, "symbol=000001.SZ")
    assert unfinished.value.status == 404


def test_http_archive_chart_route_uses_query_and_completed_run(archived_chart):
    run, folder, calls = archived_chart
    path = folder / f"reports/{expert_replay.REPORT}"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["coverage"].update(requested_end="2025-01-10", model_start="2025-01-02", model_end="2025-01-03")
    path.write_text(json.dumps(report), encoding="utf-8")

    class Handler:
        def _json(self, status, data):
            self.result = (status, data)

    handler = Handler()
    assert expert_api.handle_get(handler, f"/api/expert/replays/{run}/stock-chart", "symbol=000001.SZ")
    status, result = handler.result
    assert status == 200 and result["context"]["cost"] == "double"
    assert calls == [{"symbol": "000001.SZ", "start": "2025-01-02", "end": "2025-01-03"}]
    assert result["context"]["archive_end"] == result["context"]["replay"]["coverage"]["model_end"] == "2025-01-03"
    fill = next(event for event in result["strategies"][0]["events"] if event["stage"] == "fill")
    assert fill["filled_shares"] == 100


def test_ui_archive_uses_sealed_prices_through_the_daily_ledger_end(archived_chart):
    run, folder, calls = archived_chart
    path = folder / f"reports/{expert_replay.REPORT}"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["coverage"].update(requested_end="2025-01-10", model_start="2025-01-02", model_end="2025-01-02")
    report["chart"] = {
        "symbol": "000001.SZ", "name": "封存标的", "context": {"run_id": run, "price_source": "frozen_raw"},
        "bars": [
            {"time": day, "open": close, "high": close, "low": close, "close": close, "volume": 100}
            for day, close in (("2025-01-01", 9.), ("2025-01-02", 10.), ("2025-01-03", 11.), ("2025-01-06", 99.))
        ],
    }
    path.write_text(json.dumps(report), encoding="utf-8")
    chart = api.chart(run, "symbol=000001.SZ&start=2025-01-01&end=2025-01-10")
    assert calls == []
    assert chart["name"] == "封存标的"
    assert [(bar["time"], bar["close"]) for bar in chart["bars"]] == [("2025-01-02", 10.), ("2025-01-03", 11.)]
    assert chart["context"]["price_source"] == "frozen_raw"
    assert chart["context"]["archive_start"] == chart["context"]["start"] == "2025-01-02"
    assert chart["context"]["archive_end"] == chart["context"]["end"] == "2025-01-03"
    assert chart["context"]["replay"]["coverage"]["model_end"] == "2025-01-02"
    assert [source["kind"] for source in chart["sources"]] == ["frozen_raw", "expert_portfolio_archive"]


def test_ui_archive_preserves_ledger_when_historical_prices_are_unavailable(archived_chart, monkeypatch):
    run, _, _ = archived_chart

    def no_local_stock(*args, **kwargs):
        raise latent_api.RouteError(404, "unknown_stock", "没有本地日线。")

    monkeypatch.setattr(stock_chart_api, "view", no_local_stock)
    result = api.chart(run, "symbol=000001.SZ")
    assert result["context"]["price_source"] is None
    assert result["bars"] == []
    assert any("没有可用" in warning for warning in result["warnings"])
    assert result["strategies"][0]["events"][0]["stage"] == "fill"


@pytest.mark.parametrize("tampered", [False, True])
def test_ui_archive_recovers_only_verified_raw_tail_prices(archived_chart, monkeypatch, tampered):
    run, folder, calls = archived_chart
    symbol = "000001.SZ"
    first, tail_day = "2025-01-02", "2025-01-03"
    path = folder / f"reports/{expert_replay.REPORT}"
    report = json.loads(path.read_text(encoding="utf-8"))
    tables = {name: folder / name for name in ("panel.parquet", "market_status.parquet", "roster.parquet")}
    digests = {name: "a" * 64 for name in tables}
    raw = pd.DataFrame([dict(date=first, stock=symbol, source="frozen", volume=1000, amount=10000.,
                             trade_open=10., trade_high=10.2, trade_low=9.9, trade_close=10.)])
    raw.to_parquet(tables["panel.parquet"], index=False)
    pd.DataFrame({"date": [first], "stock": [symbol], "market_status": ["traded"], "source": ["frozen"]}).to_parquet(
        tables["market_status.parquet"], index=False,
    )
    pd.DataFrame({"stock": [symbol]}).to_parquet(tables["roster.parquet"], index=False)
    raw = raw.assign(date=pd.Timestamp(tail_day), trade_close=10.1)
    recorded = {tail_day: {"raw_traded": 1}}
    revision = {"raw_db": {"path": str(folder / "raw.db")}}
    report["source"].update(local_tail_inputs=revision, datasets=digests)
    report["coverage"]["generated_tail"] = {
        "generated_dates": [tail_day], "input_revision": revision, "daily_input_coverage": recorded,
        "raw_bars_sha256": expert_tail_replay._tail_raw_sha(raw),
    }
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(expert_replay, "_source", lambda *_: (folder, {}, {}))
    monkeypatch.setattr(expert_replay, "_data_files", lambda *_: (tables, digests))
    monkeypatch.setattr(expert_tail_replay, "_pinned_market_paths", lambda *_: {"raw_db": folder / "raw.db"})
    monkeypatch.setattr(expert_tail_replay, "_read_tail_bars",
                        lambda *args, **kwargs: raw.assign(trade_close=99.) if tampered else raw.copy())
    status = pd.DataFrame({"date": [tail_day], "stock": [symbol], "market_status": ["traded"], "source": ["pinned"]})
    monkeypatch.setattr(expert_tail_replay, "_preflight_prices", lambda frame, *args, **kwargs: (
        frame.assign(raw_trade_verified=True, reference_verified=True), status, None, recorded,
    ))

    chart = api.chart(run, f"symbol={symbol}")
    assert calls == []
    assert chart["context"]["price_source"] == "frozen_raw"
    assert chart["last_date"] == (first if tampered else tail_day)
    assert [bar["close"] for bar in chart["bars"]] == ([10.] if tampered else [10., 10.1])
    assert any("补齐日期" in warning for warning in chart["warnings"]) is tampered
    assert chart["strategies"][0]["events"]


def test_chart_uses_authorized_watchlist_without_full_pool_fallback(archived_chart):
    run, folder, calls = archived_chart
    report_path = folder / f"reports/{expert_replay.REPORT}"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["accounts"]["watchlist"]["downloads"] = dict(report["accounts"]["full_pool"]["downloads"])
    report_path.write_text(json.dumps(report), encoding="utf-8")
    for kind in ("daily", "orders", "trades", "positions"):
        source = folder / f"backtests/custom/full_pool_double_{kind}.parquet"
        ledger = pd.read_parquet(source)
        ledger.loc[ledger["date"].eq("2025-01-02")].to_parquet(
            folder / f"backtests/custom/watchlist_double_{kind}.parquet", index=False,
        )

    result = api.chart(run, "account=watchlist&symbol=000001.SZ")
    assert calls == [{"symbol": "000001.SZ", "start": "2025-01-02", "end": "2025-01-02"}]
    assert result["context"]["archive_end"] == "2025-01-02"
    strategy = result["strategies"][0]
    assert strategy["id"] == "watchlist" and strategy["label"] == "多模态专家 · 关注股归档账本"
    assert strategy["events"] and strategy["positions"]
    assert all(event["source_url"].startswith(f"/api/expert/replays/{run}/downloads/custom--watchlist_double_")
               for event in strategy["events"])


def test_chart_reads_sealed_research_scores_prices_and_decision_evidence(archived_chart):
    run, folder, _ = archived_chart
    source = folder.parent / "source-research"
    (source / "reports").mkdir(parents=True)
    (source / "backtests/oos_1").mkdir(parents=True)
    (source / "config").mkdir()
    (source / "status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    research = {"run": {"run_id": "source-research"}, "folds": [{
        "period": "oos_1", "price_research": {"target_kind": "absolute_return_5d_close_to_close"},
    }]}
    (source / "reports/expert_research.json").write_text(json.dumps(research), encoding="utf-8")
    (source / "config/study.json").write_text("{}", encoding="utf-8")
    predictions = pd.DataFrame([{
        "date": "2025-01-02", "stock": "000001.SZ", "label_end": "2025-01-09", "target": .02,
        "q10": -.01, "q50": .02, "q90": .05, "score": .02,
    }])
    predictions.to_parquet(source / "backtests/oos_1/domestic_gpu_predictions.parquet", index=False)
    prices = predictions.assign(absolute_label_end=predictions["label_end"], absolute_base_price=10.,
                                price_q10=9.9, price_q50=10.2, price_q90=10.5)
    prices.to_parquet(source / "backtests/oos_1/price_seq_lstm_predictions.parquet", index=False)
    evidence_files = {
        "backtests/oos_1/domestic_gpu_predictions.parquet": {
            "sha256": expert_replay._sha(source / "backtests/oos_1/domestic_gpu_predictions.parquet"),
        },
        "backtests/oos_1/price_seq_lstm_predictions.parquet": {
            "sha256": expert_replay._sha(source / "backtests/oos_1/price_seq_lstm_predictions.parquet"),
        },
    }
    (source / "prediction_evidence.json").write_text(json.dumps({"files": evidence_files}), encoding="utf-8")
    research["prediction_evidence_sha256"] = expert_replay.stable_hash(evidence_files)
    (source / "reports/expert_research.json").write_text(json.dumps(research), encoding="utf-8")

    report_path = folder / f"reports/{expert_replay.REPORT}"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["accounts"]["full_pool"]["decision_verification"] = {"verified": True}
    report["source"].update({
        "source_report_sha256": expert_replay._sha(source / "reports/expert_research.json"),
        "model_versions": [{"run_id": "source-research", "fold": "oos_1", "valid_from": "2025-01-02",
                            "valid_through": "2025-01-03", "training_max_label_date": "2025-01-01", "available_at": None}],
        "source_files": {"source-research/oos_1": {
            "config_sha256": expert_replay._sha(source / "config/study.json"),
            "report_sha256": expert_replay._sha(source / "reports/expert_research.json"),
            "predictions_sha256": expert_replay._sha(source / "backtests/oos_1/domestic_gpu_predictions.parquet"),
        }},
    })
    report_path.write_text(json.dumps(report), encoding="utf-8")
    sessions = pd.DataFrame([{"signal_date": "2025-01-02", "finite_score_rows": 1, "qualified_candidates": 1,
                              "selected_targets": 1, "max_score": .02}])
    candidates = pd.DataFrame([{"signal_date": "2025-01-02", "stock": "000001.SZ", "score": .02,
                                "score_rank": 1, "target_weight": .1, "exclusion_reason": None}])
    operations = pd.DataFrame([{"signal_date": "2025-01-02", "stock": "000001.SZ", "side": "BUY", "target_weight": .1,
                                "desired_shares": 100, "requested_shares": 100, "filled_shares": 100,
                                "order_date": "2025-01-03", "order_status": "filled", "plan_reason": None,
                                "order_reason": None, "execution_price": 10.1, "fill_count": 1, "fill_shares": 100}])
    for kind, table in (("decision_sessions", sessions), ("decision_candidates", candidates),
                        ("decision_operations", operations)):
        table.to_parquet(folder / f"backtests/custom/full_pool_double_{kind}.parquet", index=False)

    result = api.chart(run, "symbol=000001.SZ&start=2025-01-02&end=2025-01-03")
    strategy = result["strategies"][0]
    assert strategy["predictions"][0]["score"] == .02
    assert strategy["decision_evidence"]["status"] == "verified_at_creation"
    assert strategy["decision_evidence"]["operations"][0]["filled_shares"] == 100
    assert result["price_research"]["status"] == "available"
    assert result["price_research"]["predictions"][0]["price_q50"] == 10.2
    assert result["price_research"]["execution_input"] is False

    sealed_report = (source / "reports/expert_research.json").read_bytes()
    (source / "reports/expert_research.json").write_text("{}", encoding="utf-8")
    with pytest.raises(latent_api.RouteError) as changed_report:
        api.chart(run, "symbol=000001.SZ&start=2025-01-02&end=2025-01-03")
    assert changed_report.value.status == 409
    (source / "reports/expert_research.json").write_bytes(sealed_report)
    predictions.assign(q50=.03).to_parquet(source / "backtests/oos_1/domestic_gpu_predictions.parquet", index=False)
    with pytest.raises(latent_api.RouteError) as changed_predictions:
        api.chart(run, "symbol=000001.SZ&start=2025-01-02&end=2025-01-03")
    assert changed_predictions.value.status == 409


@pytest.mark.parametrize(("symbol", "bars", "last_date"), [
    ("600070.SH", 28, "2025-04-10"),
    ("600811.SH", 29, "2025-04-14"),
    ("603388.SH", 169, "2025-11-10"),
])
def test_real_replay_stock_charts_retain_history_and_archive_cost_ledgers(symbol, bars, last_date):
    run = "sample-expert-replay-multiview"
    if not (latent_api.RUNS / run / "status.json").is_file():
        pytest.skip("requires the local completed replay")
    report = latent_api._read(latent_api.RUNS / run / f"reports/{expert_replay.REPORT}")
    cost = report["source"]["cost"]
    result = api.chart(run, f"symbol={symbol}")
    assert len(result["bars"]) == bars
    assert result["bars"][0]["time"] == "2025-03-03" and result["last_date"] == last_date
    assert result["context"]["run_id"] == run and result["context"]["cost"] == cost
    assert result["context"]["price_source"] == "frozen_raw"
    assert result["context"]["archive_end"] == "2026-11-20"
    strategy = result["strategies"][0]
    assert strategy["id"] == "full_pool" and strategy["events"] and strategy["positions"]
    assert all(event["source_url"].startswith(f"/api/expert/replays/{run}/downloads/custom--full_pool_{cost}_")
               for event in strategy["events"])
