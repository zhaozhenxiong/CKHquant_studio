import json

import pandas as pd
import pytest

from my_strategy.research_workbench import (
    expert_backtest_activity,
    expert_replay,
    expert_personal_replay,
)
from my_strategy.tests.test_research_workbench_expert_replay import archive


def test_watchlist_returns_common_normalized_results_and_independent_costs(archive):
    runs, base = archive
    scope = {**base, "scope": "watchlist", "symbols": ["600000.SH", "600000.SH"],
             "model_id": "test-model", "initial_cash": 765000, "commission_bps": "12"}
    identity = expert_replay.replay_identity(scope)
    assert identity == expert_replay.replay_identity({**scope, "symbols": ["600000.SH"]})
    output = expert_replay.run(run_id="watchlist-view", spec={**scope, "input_identity": identity})
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["source"]["model_id"] == "test-model"
    assert report["source"]["initial_cash"] == 765000
    assert report["source"]["execution_costs"]["commission"] == 0.0012
    assert set(report["accounts"]) == {"full_pool", "watchlist"}
    assert all(all(data["verification"].values()) for data in report["accounts"].values())
    series = {series["id"]: series["points"] for series in report["performance"]["series"]}
    assert set(series) == {"full_pool", "watchlist", "benchmark"}
    assert all(row[0]["nav"] == 1 for row in series.values())
    assert [[point["date"] for point in rows] for rows in series.values()] == [
        ["2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06", "2025-03-07"]
    ] * 3
    path = runs / "watchlist-view/backtests/custom/watchlist_normal_trades.parquet"
    trades = pd.read_parquet(path)
    assert set(trades["symbol"]) == {"600000.SH"}
    assert trades["commission_rate"].eq(0.0012).all()
    assert report["accounts"]["full_pool"]["downloads"]["trades"].endswith("custom--full_pool_normal_trades.parquet")
    with pytest.raises(KeyError):
        expert_personal_replay.authorized_download(report, "../reports/expert_research.json")

    no_filter = expert_replay.run(run_id="no-watchlist", spec={**scope, "symbols": []})
    report = json.loads(no_filter.read_text(encoding="utf-8"))
    assert list(report["accounts"]) == ["full_pool"]
    assert [entry["id"] for entry in report["performance"]["series"]] == ["full_pool", "benchmark"]
    full = "backtests/custom/full_pool_normal_trades.parquet"
    assert (runs / "watchlist-view" / full).samefile(runs / "no-watchlist" / full)


def test_independent_latest_order_is_pending_and_separate_from_fills(archive):
    runs, base = archive
    scope = {**base, "scope": "single_stock", "symbol": "000001.SZ", "end": "2025-03-05"}
    output = expert_replay.run(run_id="independent-view", spec=scope)
    report = json.loads(output.read_text(encoding="utf-8"))
    latest = report["latest_action"]
    assert latest["state"] == "buy" and latest["current_shares"] == 0 and latest["rebalance_due"]
    assert latest["signal_date"] == "2025-03-05" and latest["next_trade_date"] == "2025-03-06"
    assert latest["original_pool"]["rank"] == 1
    assert latest["pending_order"]["status"] == "pending"
    assert latest["pending_order"]["date"] == "2025-03-06"
    for strategy in report["chart"]["strategies"]:
        assert {row["stage"] for row in strategy["events"]} == {"signal"}
        assert all(row["status"] == "pending" and row["time"] == "2025-03-05" for row in strategy["events"])
    for account in ("single_stock", "full_pool"):
        suffix = f"{account}_pending.parquet"
        assert expert_personal_replay.authorized_download(report, f"custom--{suffix}") == f"backtests/custom/{suffix}"
        path = runs / "independent-view/backtests/custom" / suffix
        assert pd.read_parquet(path)["status"].tolist() == ["pending"]
    assert pd.read_parquet(runs / "independent-view/backtests/custom/single_stock_normal_trades.parquet").empty

    panel_path = runs / "base/data_snapshots/panel.parquet"
    panel = pd.read_parquet(panel_path)
    panel.loc[panel["date"].gt(pd.Timestamp("2025-03-05")), "trade_open"] *= 4
    panel.to_parquet(panel_path, index=False)
    coverage_path = runs / "expert/data_snapshots/coverage.json"
    coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    coverage["frozen_input_sha256"]["panel.parquet"] = expert_replay._sha(panel_path)
    coverage_path.write_text(json.dumps(coverage), encoding="utf-8")
    after = expert_replay.run(run_id="future-input-changed", spec=scope)
    checked = json.loads(after.read_text(encoding="utf-8"))
    assert checked["latest_action"] == latest


def test_independent_replay_reports_scored_non_rebalance_end_and_keeps_previous_fill(archive):
    runs, base = archive
    config_path = runs / "expert/config/study.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["portfolio"]["rebalance_days"] = 2
    config_path.write_text(json.dumps(config), encoding="utf-8")
    scope = {**base, "scope": "single_stock", "symbol": "000001.SZ", "end": "2025-03-06"}
    output = expert_replay.run(run_id="non-rebalance-end", spec=scope)
    report = json.loads(output.read_text(encoding="utf-8"))
    latest = report["latest_action"]
    assert report["coverage"]["model_end"] == latest["signal_date"] == "2025-03-06"
    assert latest["eligible"] is True and latest["score"] == 1
    assert latest["state"] == "hold" and latest["rebalance_due"] is False
    assert "未到独立账户调仓日" in latest["reason"]
    assert latest["pending_order"] is None

    independent, = [strategy for strategy in report["chart"]["strategies"] if strategy["id"] == "single_stock"]
    assert [(item["stage"], item["time"]) for item in independent["events"]] == [
        ("signal", "2025-03-05"), ("fill", "2025-03-06"),
    ]
    signal, fill = independent["events"]
    assert signal["filled_shares"] is None and signal["fee"] is None
    assert fill["signal_date"] == "2025-03-05"
    assert fill["filled_shares"] > 0 and fill["fee"] > 0
    fill_id = fill["source_url"].rsplit("/", 1)[1]
    relative = expert_personal_replay.authorized_download(report, fill_id)
    trades = pd.read_parquet(runs / "non-rebalance-end" / relative)
    assert trades[["date", "signal_date", "shares"]].iloc[fill["source_row"]].to_dict() == {
        "date": "2025-03-06", "signal_date": "2025-03-05", "shares": fill["filled_shares"],
    }


def _static_archive_scope(archive):
    runs, base = archive
    source = runs / "expert"
    roster = source / "data_snapshots/roster.csv"
    pd.DataFrame([
        {"stock": "600000.SH", "stock_name": "ST样例"},
        {"stock": "000001.SZ", "stock_name": "正常公司"},
    ]).to_csv(roster, index=False)
    report_path = source / "reports/expert_research.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["input_coverage"] = {
        "pool": "full",
        "input_cutoff": "2026-11-20",
        "input_identity": {"inputs": {"roster": {"path": str(roster), "sha256": expert_replay._sha(roster)}}},
    }
    report_path.write_text(json.dumps(report), encoding="utf-8")
    return runs, {
        **base, "scope": "watchlist", "symbols": [], "model_id": "test-model",
        "static_name_filter": "archive_non_st_v1",
    }


@pytest.mark.parametrize(("name", "reason"), [
    ("ST加加", "st_name"), ("*ST华幸", "st_name"), ("退市样例", "delisting_name"),
    ("", "missing_name"), (None, "missing_name"), ("兴森科技", None),
])
def test_static_name_filter_has_explicit_reasons(name, reason):
    assert expert_personal_replay._name_exclusion(name) == reason


def test_static_non_st_replay_filters_scores_orders_and_cache_identity(archive):
    runs, scope = _static_archive_scope(archive)
    identity = expert_replay.replay_identity(scope)
    filtered = identity["static_name_filter"]
    assert filtered["mode"] == "archive_non_st_v1"
    assert filtered["input_cutoff"] == "2026-11-20"
    assert filtered["point_in_time_verified"] is False
    assert filtered["original_count"] == 2 and filtered["retained_count"] == 1
    assert filtered["excluded_count"] == 1 and filtered["reason_counts"] == {"st_name": 1}
    assert filtered["excluded"] == [{"stock": "600000.SH", "stock_name": "ST样例", "reason": "st_name"}]
    assert identity != expert_replay.replay_identity({key: value for key, value in scope.items() if key != "static_name_filter"})

    output = expert_replay.run(run_id="static-non-st", spec={**scope, "input_identity": identity})
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["source"] == identity
    assert report["window"]["stock_count"] == 1
    assert report["coverage"]["static_name_filter"]["excluded_count"] == 1
    assert report["research_status"]["state"] == "research_only"
    assert any("未来信息" in warning for warning in report["warnings"])
    for kind in ("orders", "trades", "positions"):
        table = pd.read_parquet(runs / f"static-non-st/backtests/custom/full_pool_normal_{kind}.parquet")
        column = "symbol" if kind == "trades" else "stock"
        assert not table.empty and set(table[column]) == {"000001.SZ"}
    assert report["accounts"]["full_pool"]["decision_verification"]["verified"] is True
    for kind in ("decision_sessions", "decision_candidates", "decision_operations"):
        relative = f"full_pool_normal_{kind}.parquet"
        assert (runs / f"static-non-st/backtests/custom/{relative}").is_file()
        assert report["accounts"]["full_pool"]["downloads"][kind].endswith(f"custom--{relative}")
        assert expert_personal_replay.authorized_download(report, f"custom--{relative}") == f"backtests/custom/{relative}"
    activity = expert_backtest_activity.activity("static-non-st")
    assert activity["evidence"]["basis"] == "pinned_archive"
    assert sum(month["eligible_stock_days"] for month in activity["months"]) == 5
    sessions = pd.read_parquet(runs / "static-non-st/backtests/custom/full_pool_normal_decision_sessions.parquet")
    visible = activity["effective_range"]
    qualified = sessions.loc[sessions["signal_date"].between(visible["start"], visible["end"]), "qualified_candidates"]
    assert qualified.sum() == 2
    assert sum(month["rebalance_days"] for month in activity["months"]) == len(qualified)
    assert sum(month["positive_on_rebalance"] for month in activity["months"]) == qualified.sum()
    assert sum(month["positive_off_rebalance"] for month in activity["months"]) == 1

    plain_scope = {key: value for key, value in scope.items() if key != "static_name_filter"}
    plain_output = expert_replay.run(run_id="static-non-st-control", spec=plain_scope)
    plain = json.loads(plain_output.read_text(encoding="utf-8"))
    assert plain["window"]["stock_count"] == 2 and "static_name_filter" not in plain["source"]
    relative = "backtests/custom/full_pool_normal_trades.parquet"
    assert not (runs / "static-non-st" / relative).samefile(runs / "static-non-st-control" / relative)
    assert set(pd.read_parquet(runs / "static-non-st-control" / relative)["symbol"]) == {"600000.SH", "000001.SZ"}


def test_static_non_st_replay_rejects_changed_roster_and_non_full_pool(archive):
    runs, scope = _static_archive_scope(archive)
    with pytest.raises(ValueError, match="全池"):
        expert_replay.replay_identity({**scope, "symbols": ["000001.SZ"]})
    report_path = runs / "expert/reports/expert_research.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["input_coverage"]["pool"] = "manual"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="全池"):
        expert_replay.replay_identity(scope)
    report["input_coverage"]["pool"] = "full"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    roster = runs / "expert/data_snapshots/roster.csv"
    roster.write_text(roster.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="名录"):
        expert_replay.replay_identity(scope)
