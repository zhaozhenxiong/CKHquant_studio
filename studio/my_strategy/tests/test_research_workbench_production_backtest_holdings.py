"""Verify configured and archived RAG positions against their terminal fold ledger."""

import pandas as pd
import pytest

from my_strategy.research_workbench import latent_api
from my_strategy.research_workbench.production_backtest_holdings import holdings


class ReplaySource:
    run_id = "rag-replay"
    model_id = "rag-model"
    cost = "double"
    accounts = ("candidate", "baseline")
    folds = ({"id": "earlier"}, {"id": "terminal"})

    def __init__(self, frames, *, configured=False):
        self.frames = frames
        self.report = {"model_version": "model-sha"}
        if configured:
            self.report["settings"] = {"initial_cash": 1_000.}
            self.folds = ({"id": "terminal"},)

    def read(self, account, table, *, final_fold=False):
        assert final_fold, "Independent folds must not be combined for terminal positions"
        return self.frames[account][table]

    def downloads(self, account, *, final_fold=False):
        assert final_fold
        return {"trades": f"/download?fold=terminal&arm={account}&table=trades"}


@pytest.fixture
def frames():
    start, end = "2025-01-06", "2025-01-09"
    daily = pd.DataFrame([
        (start, 1_000., 1_000., 0., 0., 0.),
        ("2025-01-07", 925., 1_000., 75., 75., 0.),
        ("2025-01-08", 938., 988., 50., 50., 0.),
        (end, 954., 1_014., 60., 60., 0.),
    ], columns=["date", "cash", "equity", "market_value", "listed_market_value", "stranded_delisted_value"])
    positions = pd.DataFrame([
        (end, "000001.SZ", 2, 30., end, 60., "listed", False),
    ], columns=["date", "stock", "shares", "mark_price", "mark_date", "market_value", "position_state", "mark_is_stale"])
    trades = pd.DataFrame([
        ("2025-01-08", "000001.SZ", 13., 25., 2),
        ("2025-01-07", "000001.SZ", -75., 25., 3),
        (end, "000002.SZ", -50., 25., 2),
        (end, "000002.SZ", 66., 0., 0),
    ], columns=["date", "symbol", "cash_flow", "holding_cost_after", "position_after"])
    empty_daily = daily.copy()
    empty_daily.loc[3, ["cash", "equity", "market_value", "listed_market_value"]] = [1_016., 1_016., 0., 0.]
    return {
        "candidate": {"daily": daily, "positions": positions, "trades": trades},
        "baseline": {"daily": empty_daily, "positions": positions.iloc[:0], "trades": trades.iloc[2:]},
    }


def test_archive_terminal_fold_keeps_held_and_liquidated_profit_separate(frames):
    result = holdings(ReplaySource(frames))
    assert result["as_of"] == "2025-01-09"
    assert result["context"] == {
        "run_id": "rag-replay", "model_id": "rag-model", "model_version": "model-sha",
        "cost": "double", "replay_basis": None, "fold": "terminal", "fold_count": 2,
        "fold_start": "2025-01-06", "fold_end": "2025-01-09",
    }
    assert "最后一个独立回测折" in result["research_notice"]
    assert "fold=terminal&arm=candidate" in result["downloads"]["trades"]
    assert result["summary"]["status"] == "verified"
    assert result["reconciliation"]["passed"]
    assert all(value == 0 for value in result["reconciliation"]["differences"].values())
    row, = result["holdings"]
    assert row["realized_pnl"] == -12.
    assert row["unrealized_pnl"] == 10.
    assert row["total_pnl"] == -2.
    assert "research_advice" not in row
    assert result["account_pnl"] == {"realized_pnl": 4., "unrealized_pnl": 10., "total_pnl": 14.}


def test_configured_baseline_can_be_empty_after_liquidations(frames):
    result = holdings(ReplaySource(frames, configured=True), "account=baseline")
    assert result["holdings"] == []
    assert result["summary"]["positions"] == 0
    assert result["summary"]["status"] == "verified"
    assert result["reconciliation"]["passed"]
    assert result["account_pnl"] == {"realized_pnl": 16., "unrealized_pnl": 0., "total_pnl": 16.}


@pytest.mark.parametrize("query", ["account=watchlist", "account=", "account", "fold=earlier",
                                  "account=candidate&account=baseline"])
def test_unavailable_account_and_invalid_scope_are_rejected(frames, query):
    with pytest.raises(latent_api.RouteError) as error:
        holdings(ReplaySource(frames), query)
    assert error.value.status == 400


def test_cash_ledger_mismatch_is_reported(frames):
    frames["candidate"]["daily"].loc[3, "cash"] += 1.
    result = holdings(ReplaySource(frames, configured=True))
    assert result["summary"]["status"] == "unavailable"
    assert not result["reconciliation"]["passed"]
    assert result["reconciliation"]["differences"]["cash"] == -1.
    assert result["account_pnl"]["total_pnl"] is None
