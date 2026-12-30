"""Execution timing and run identity for the single-stock acceptance command."""

import json
from unittest.mock import Mock

import pandas as pd
import pytest

from my_strategy import run_multi_agent_backtest as backtest
from my_strategy.run_multi_agent_backtest import simulate_trades
from my_strategy.scripts.strategy_acceptance import _find_report_for_run


def _example():
    bars = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-09", "2026-01-12", "2026-01-13", "2026-01-14"]),
        "open": [7., 7., 7., 7.],
        "close": [7., 7., 7., 7.],
        "trade_open": [9., 11., 12., 13.],
        "trade_close": [10., 10., 10., 10.],
    })
    decisions = pd.DataFrame({
        "date": bars.date,
        "final_action": ["buy", "reduce", "sell", "buy"],
        "final_score": [1., .2, 0., .9],
        "target_weight": [.7, .2, 0., 1.],
        "risk_action": ["pass"] * 4,
        "reason_json": ["one", "two", "three", "last"],
    })
    return bars, decisions, {"stock": "002436.SZ", "run_id": "test"}


def test_closed_signals_execute_at_next_open_and_keep_broker_actions():
    bars, decisions, config = _example()
    daily, trades = simulate_trades(bars, decisions, config)
    assert daily.final_action.tolist() == decisions.final_action.tolist()
    assert daily.shares.iloc[0] == daily.shares.iloc[-1] == 0
    assert trades.action.tolist() == ["BUY", "REDUCE", "SELL"]
    assert trades.side.tolist() == ["BUY", "SELL", "SELL"]
    assert trades.reason.tolist() == ["one", "two", "three"]
    assert trades.price.tolist() == pytest.approx([11 * 1.0005, 12 * .9995, 13 * .9995])
    assert pd.to_datetime(trades.signal_date).tolist() == bars.date.tolist()[:-1]
    assert pd.to_datetime(trades.date).tolist() == bars.date.tolist()[1:]
    assert (trades.fee > 0).all()
    assert daily.cash.iloc[-1] == pytest.approx(100000 + trades.cash_flow.sum())
    bars.loc[1, "trade_close"] = 20.
    _, changed = simulate_trades(bars, decisions, config)
    pd.testing.assert_series_equal(trades.iloc[0], changed.iloc[0])


def test_missing_open_expires_and_last_day_does_not_fill():
    bars, decisions, config = _example()
    bars.loc[1, "trade_open"] = float("nan")
    daily, trades = simulate_trades(bars, decisions.iloc[[0, 3]], config)
    assert trades.empty and len(daily) == 4
    assert {"symbol", "date", "price", "shares", "action", "signal_date", "side"} <= set(trades)


def test_gap_up_sizes_to_cash_and_out_of_order_input_is_rejected():
    bars, decisions, config = _example()
    bars.loc[1, "trade_open"] = 30.
    daily, trades = simulate_trades(bars, decisions.iloc[:1], config)
    assert trades.shares.tolist() == [3300]
    assert daily.cash.min() >= 0
    with pytest.raises(ValueError, match="date"):
        simulate_trades(bars.iloc[::-1], decisions, config)


@pytest.mark.parametrize("field, value", [("is_suspended", 1), ("limit_up", 11.)])
def test_order_cannot_fill_at_an_unavailable_open(field, value):
    bars, decisions, config = _example()
    bars.loc[1, field] = value
    daily, trades = simulate_trades(bars, decisions.iloc[:1], config)
    assert trades.empty and not daily.shares.any()


def test_no_sql_still_emits_a_run_scoped_ledger_without_database_writes(tmp_path, monkeypatch):
    bars, decisions, config = _example()
    config.update(backtest={"initial_cash": 100000}, run_context={"run_id": "test"},
                  outputs={"root_dir": str(tmp_path), "no_sql": True})
    storage = Mock()
    storage.settings.mode = "db"
    monkeypatch.setattr(backtest, "get_data_access", lambda: storage)
    monkeypatch.setattr(backtest, "resolve_stock_name", lambda stock: stock)
    monkeypatch.setattr(backtest, "artifact_run_dir", lambda run_id: tmp_path / "artifacts" / run_id)
    monkeypatch.setattr(backtest, "plot_multi_agent_chart", lambda *args: args[4].touch())
    daily, trades = simulate_trades(bars, decisions, config)
    paths = backtest.save_outputs(config["stock"], decisions, daily, trades, config)
    assert not storage.method_calls
    assert _find_report_for_run(tmp_path, "test") == paths["report"]
    assert paths["artifact_trades"].is_relative_to(tmp_path / "artifacts" / "test")
    ledger = pd.read_csv(paths["artifact_trades"])
    assert ledger.side.tolist() == ["BUY", "SELL", "SELL"]
    assert (pd.to_datetime(ledger.signal_date) < pd.to_datetime(ledger.date)).all()


def test_report_lookup_uses_unique_embedded_run_id(tmp_path):
    root = tmp_path / "reports"
    root.mkdir()
    (root / "broken_multi_agent_report.json").write_text("{")
    (root / "new-run_multi_agent_report.json").write_text('{"run_context":{"run_id":"new-run-1"}}')
    selected = root / "002436_SZ_multi_agent_report.json"
    payload = json.dumps({"run_context": {"run_id": "new-run"}})
    selected.write_text(payload, encoding="utf-8-sig")
    assert _find_report_for_run(tmp_path, "new-run") == selected
    (root / "other_multi_agent_report.json").write_text(payload)
    with pytest.raises(ValueError, match="new-run"):
        _find_report_for_run(tmp_path, "new-run")
