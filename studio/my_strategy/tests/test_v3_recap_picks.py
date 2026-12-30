"""Cross-section, hypothetical execution and strictly separated ex-post evaluation."""

import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import v3_recap_outcomes as outcomes
from my_strategy.research_workbench import v3_recap_picks as picks


@pytest.fixture
def tape(tmp_path, monkeypatch):
    monkeypatch.setattr(picks.names, "_roster_names", dict)
    days = pd.bdate_range("2026-01-05", periods=24)
    symbols = [f"60{i:04d}.SH" for i in range(12)] + [f"00{i:04d}.SZ" for i in range(12)]
    keys = pd.MultiIndex.from_product([days, symbols], names=["date", "stock"]).to_frame(index=False)
    number = np.tile(np.arange(len(symbols)), len(days))
    stamp = np.repeat(np.arange(len(days)), len(symbols))
    market = keys.assign(
        industry="C" + (keys.stock.str[-4:-3]).astype(str),
        board=np.where(number < 12, "sh_main", "sz_main"),
        trade_open=10.0,
        trade_close=10.0,
        provider_preclose=10.0,
        prev_trade_close=10.0,
        market_status="tradable",
        signal_eligible=True,
        has_trade_price=True,
        adjusted_verified=True,
        volume=1_000_000.0,
        open=25 + stamp * (number + 1) * 0.01,
        close=25 + stamp * (number + 1) * 0.01,
        suspended=False,
        amount=np.where(number == 22, 5.0, 100_000_000.0),
    )
    market.loc[(number == 23) & (stamp == 8), "trade_open"] = 11.0
    score = np.where((stamp == 7) & (number == 0), 1.0, (number + 1) / 25.0)
    scores = keys.assign(
        **{k: score for k in [*picks.engine.ARMS, *picks.fusion.SOURCES]},
        **{k: 1.0 for k in picks.fusion.CONFIDENCE},
    )
    scores.loc[stamp == 0, "V3-01"] = np.nan
    roster = pd.DataFrame({"stock": symbols, "list_date": days[0], "delist_date": pd.NaT})
    warnings = keys.assign(
        warning_open="normal",
        warning_close=np.where(number == 0, "*ST", "normal"),
        warning_url="https://www.sse.com.cn/notices/123",
        warning_sha256="0" * 64,
        available_at=keys.date + pd.to_timedelta(np.where(number == 23, 16, 8), unit="h"),
    )
    datasets = {
        "market": market,
        "scores": scores,
        "roster": roster,
        "warnings": warnings,
        "status": keys.iloc[:0].assign(market_status="tradable", source="test"),
        "benchmark": pd.DataFrame({"date": days, "open": 100 + np.arange(len(days))}),
    }
    paths = {}
    for k, frame in datasets.items():
        paths[k] = tmp_path / (k + ".parquet")
        frame.to_parquet(paths[k], index=False)
    return days, symbols, paths


def _stock(rows, stock):
    return next(r for r in rows if r["stock"] == stock)


def test_ranks_and_budget_at_signal_close(tape):
    days, stocks, paths = tape
    args = (paths, "V3-01", str(days[7].date()), pd.DataFrame(), 1e6, 1e6, "double")
    result = picks.day(*args)
    rows = result["stocks"]
    assert result["ranked"] == 24 and result["weights"]["knn"] == 1.0
    assert rows[0]["stock"] == stocks[0]
    assert rows[0]["rank_5"] == rows[0]["rank_change"] == 23
    assert rows[0]["streak"] == 1 and rows[0]["rank_10"] is None
    assert rows[0]["reason"].startswith("*ST") and rows[1]["warning"] == "unknown"
    for row in rows[:2]:
        assert row["target_weight"] > 0 and row["action"] == "受限"
        assert row["original_action"] == "买入" and "买入" in row["reason"]
        assert row["delta_shares"] == row["amount"] == row["estimated_fee"] == row["estimated_slippage"] == 0
    assert rows[3]["action"] == "买入" and rows[3]["warning"] == "normal"
    assert rows[3]["delta_shares"] * 10 == rows[3]["amount"] > 0
    assert rows[3]["estimated_fee"] > 0 and rows[3]["estimated_slippage"] > 0
    assert rows[2]["target_weight"] > 0 and rows[2]["action"] == "受限" and rows[2]["amount"] == 0
    assert sum(r["amount"] + r["estimated_fee"] + r["estimated_slippage"] for r in rows) <= 950_000.0
    # Changing the next execution and all later scores cannot change the close's recommendations.
    for k in ("scores", "market"):
        frame = pd.read_parquet(paths[k])
        frame[frame.date <= days[7]].to_parquet(paths[k], index=False)
    assert picks.day(*args) == result
    json.dumps(result, allow_nan=False)


def test_positions_validation_and_warmup(tape):
    dates, stocks, paths = tape
    pos = pd.DataFrame(
        [
            {
                "date": dates[0],
                "stock": stocks[1],
                "position_state": "live",
                "mark_date": dates[0],
                "mark_price": 10.0,
                "shares": 500,
                "market_value": 5000.0,
                "board": "sh_main",
                "industry": "C1",
                "mark_is_stale": False,
            }
        ]
    )

    def read(idx):
        return picks.day(paths, "V3-01", str(dates[idx].date()), pos, 1e6, 995_000.0, "normal")

    start = read(0)
    assert start["ranked"] == start["target_count"] == 0
    assert _stock(start["stocks"], stocks[1])["action"] == "持有"
    with pytest.raises(ValueError):
        read(7)
    pos["date"] = pos["mark_date"] = dates[7]
    sold = _stock(read(7)["stocks"], stocks[1])
    assert sold["action"] == "卖出" and sold["delta_shares"] == -500 and sold["weight"] == 0.005
    pos["stock"] = stocks[0]
    blocked = _stock(read(7)["stocks"], stocks[0])
    assert blocked["original_action"] == "加仓" and "加仓" in blocked["reason"]
    assert blocked["action"] == "受限" and blocked["delta_shares"] == blocked["amount"] == 0
    assert blocked["estimated_fee"] == blocked["estimated_slippage"] == 0
    pos["date"] = pos["mark_date"] = dates[6]
    exit_row = _stock(read(6)["stocks"], stocks[0])
    assert exit_row["warning"] == "*ST" and exit_row["action"] == "卖出" and exit_row["delta_shares"] == -500
    pos["date"] = dates[7]
    pos["mark_date"] = dates[8]
    with pytest.raises(ValueError):
        read(7)


def test_diagnostics_and_history_are_independent(tape, tmp_path):
    days, stocks, paths = tape
    dest = tmp_path / "outcomes"
    meta = outcomes.build(paths, dest)
    assert all(picks.engine._sha(dest / k) == v for k, v in meta["files"].items())
    assert meta["rows"] == 24 * 24 and not meta["publication_allowed"]
    with pytest.raises(FileExistsError):
        outcomes.build(paths, dest)

    def get(i):
        return outcomes.read(dest, "V3-01", str(days[i].date()))

    sample = get(7)
    assert len(sample["experts"]) == 20 and len(sample["groups"]) == 28
    assert sample["history"][-1]["date"] == str(days[7].date())
    assert sample["by_stock"][stocks[0]]["1"] == pytest.approx(25.09 / 25.08 - 1)
    assert sample["by_stock"][stocks[-1]]["1"] is None
    top = next(r for r in sample["groups"] if r["group"] == "Top5" and r["horizon"] == 1)
    assert top["total"] == 5 and top["count"] == 4 and top["end"] == str(days[9].date())
    assert top["excess"] == pytest.approx(top["return_pct"] - (109 / 108 - 1))
    assert not get(0)["history"]
    assert all(r["return_pct"] is None and r["end"] is None for r in get(-1)["groups"])
    json.dumps(sample, allow_nan=False)


def test_entry_evidence_is_from_selected_book(tmp_path):
    item = {"stock": "000001.SZ", "shares": 500, "price": 12.0}
    result = {"stocks": [item]}
    trades = pd.DataFrame(
        [
            {
                "date": "2026-03-03",
                "signal_date": "2026-03-02",
                "position_before": 0,
                "position_after": 100,
                "holding_cost_after": 9.0,
            },
            {
                "date": "2026-03-04",
                "signal_date": "2026-03-03",
                "position_before": 100,
                "position_after": 500,
                "holding_cost_after": 10.0,
            },
            {
                "date": "2026-03-05",
                "signal_date": "2026-03-04",
                "position_before": 500,
                "position_after": 0,
                "holding_cost_after": 0.0,
            },
        ]
    )
    trades.assign(symbol=item["stock"]).to_parquet(tmp_path / "trades.parquet", index=False)
    pd.DataFrame(
        [{"stock": item["stock"], "signal_date": "2026-03-02", "score": 0.98, "score_rank": 3}]
    ).to_parquet(tmp_path / "decision_candidates.parquet", index=False)
    picks.enrich(result, tmp_path, "2026-03-04")
    assert item["entry_rank"] == 3 and item["entry_score"] == 0.98
    assert item["cost_price"] == 10 and item["return_pct"] == pytest.approx(0.20)
    assert item["entry_date"] == "2026-03-03"
    live = {
        "as_of": "2026-03-04",
        "package_id": "current",
        "positions": [
            dict(item, cost_price=9, entry_signal_date="2026-03-02", entry_package_id="superseded")
        ],
    }
    picks.enrich(result, tmp_path, "2026-03-04", live)
    assert item["entry_rank"] is None and item["entry_score"] is None and item["cost_price"] == 9
    with pytest.raises(ValueError):
        picks.enrich(result, tmp_path, "2026-03-05", live)
