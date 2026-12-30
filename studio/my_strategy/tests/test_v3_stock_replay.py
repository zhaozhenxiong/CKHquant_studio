"""Replay invariants with a synthetic ledger and isolated RunContext storage."""

from __future__ import annotations

import json
from dataclasses import asdict

import pandas as pd
import pytest

from my_strategy.core import paths as core
from my_strategy.research_workbench import v3_stock_replay as replay

SYMBOL = "000001.SZ"
CALENDAR = pd.bdate_range("2025-03-03", periods=17)
DATES = CALENDAR.strftime("%Y-%m-%d").tolist()
REPORT = {"run_id": "account", "engine_run": "study"}
BODY = {"run": "account", "stock": SYMBOL, "arm": "V3-14", "fold": "oos_1", "start": DATES[0], "end": DATES[-1]}


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    engine = replay.engine
    monkeypatch.setattr(core, "ARTIFACT_RUNS_ROOT", tmp_path / "output")
    monkeypatch.setattr(replay.rt, "ROOT", tmp_path)
    folder = tmp_path / "study/v3_engine"
    folder.mkdir(parents=True)
    summary = folder / "summary.json"
    summary.write_text("{}", encoding="utf8")
    data = {
        "run_id": "study",
        "native_run": "native",
        "strategy_id": "exact",
        "portfolio": asdict(engine.STRATEGY),
        "costs": engine.COSTS,
        "evidence": {"version": "fixture"},
        "windows": {"oos_1": {"start": DATES[0], "end": DATES[-1], "sessions": len(DATES)}},
    }
    market = pd.DataFrame(
        {
            "date": CALENDAR,
            "stock": SYMBOL,
            "fold": "oos_1",
            "industry": "J66",
            "board": "sz_main",
            "signal_eligible": True,
            "trade_open": 10.0,
            "trade_close": 10.0,
            "amount": 5e6,
            "suspended": False,
            "volume": 10000,
            "has_trade_price": True,
            "provider_preclose": 10.0,
        }
    )
    status = pd.DataFrame(
        {"date": CALENDAR[:1], "stock": [SYMBOL], "market_status": ["tradable"], "source": ["synthetic"]}
    )
    frames = {
        "scores": market[["date", "stock", "fold"]].assign(**{"V3-14": 0.8}),
        "market": market,
        "benchmark": pd.DataFrame({"date": CALENDAR, "benchmark": 0.0}),
        "roster": pd.DataFrame({"stock": [SYMBOL], "delist_date": [pd.NaT]}),
        "status": status,
    }
    paths = {k: tmp_path / (k + ".parquet") for k in frames}
    for k, v in frames.items():
        v.to_parquet(paths[k], index=False)
    candidates = pd.DataFrame(
        {
            "stock": SYMBOL,
            "signal_date": [DATES[0], DATES[14]],
            "score": [0.8, 0.2],
            "score_rank": [1, 300],
            "target_weight": [0.0475, 0.0],
            "exclusion_reason": ["", "top_n_capacity"],
        }
    )
    table = {
        "daily": pd.DataFrame({"date": DATES}),
        "decision_candidates": candidates,
        "decision_sessions": pd.DataFrame({"signal_date": [DATES[0], DATES[14]], "finite_score_rows": 1000}),
    }
    monkeypatch.setattr(engine, "strategy_id", lambda: "exact")
    monkeypatch.setattr(engine, "_read", lambda root: (folder, data))
    monkeypatch.setattr(engine.ex, "execution_evidence_identity", lambda: data["evidence"])
    monkeypatch.setattr(replay.v3_native, "load", lambda _: paths)
    monkeypatch.setattr(engine, "tables", lambda *args, **kwargs: table)

    def seal():
        market.to_parquet(paths["market"], index=False)
        data["source"] = engine._manifest(paths)
        return REPORT | {"engine_sha256": replay.rt.checksum(summary)}

    return seal, market, table


def test_replay_keeps_frozen_weights_next_open_costs_and_artifacts(fixture, tmp_path):
    seal, market, _ = fixture
    market.loc[1, "trade_open"] = 10.2
    result = replay.run(seal(), BODY | {"commission": 4, "slippage": 10, "cost": "double"})
    assert result["research_only"] and not result["publication_allowed"]
    assert result["metrics"]["orders"] == 2 and result["metrics"]["fills"] == 2
    buy, sell = result["trades"]
    assert buy["signal_date"] == DATES[0] and buy["date"] == DATES[1]
    assert buy["shares"] == 4700 and buy["price"] == pytest.approx(10.2 * 1.002)
    assert buy["commission_paid"] == pytest.approx(buy["shares"] * buy["price"] * 0.0008)
    assert sell["signal_date"] == DATES[14] and sell["date"] == DATES[15] and sell["stamp_tax_paid"] > 0
    assert sell["position_after"] == 0 and result["metrics"]["fees"] == pytest.approx(
        sum(t["fee"] for t in (buy, sell))
    )
    assert result["metrics"]["equity"] == pytest.approx(1e6 + sum(t["cash_flow"] for t in (buy, sell)))
    target = tmp_path / "output" / result["run_id"]
    assert pd.read_parquet(target / "backtests/trades.parquet").to_dict("records") == result["trades"]
    assert json.loads((target / "reports/summary.json").read_text("utf8")) == result
    receipt = json.loads((target / "status.json").read_text("utf8"))
    assert receipt["status"] == "completed" and all(
        replay.rt.checksum(target / k) == v for k, v in receipt["files"].items()
    )
    metadata = json.loads((target / "metadata.json").read_text("utf8"))
    assert metadata["config"]["study_run"] == "study" and metadata["task"] == "v3-stock-replay"


def test_no_past_intent_forced_liquidation_or_order_beyond_end(fixture):
    seal, _, _ = fixture
    report = seal()
    cut = replay.run(report, BODY | {"end": DATES[14]})
    assert cut["metrics"]["shares"] == 4700 and len(cut["orders"]) == 1
    missing = replay.run(report, BODY | {"start": DATES[1]})
    assert missing["metrics"]["equity"] == 1e6 and not missing["orders"] and not missing["trades"]
    with pytest.raises(ValueError, match="同一封存折"):
        replay.run(report, BODY | {"start": "2025-02-01"})


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("suspended", True, "suspended"),
        ("trade_open", 11.0, "approximate_price_limit"),
        ("volume", 0, "zero_volume_bar"),
    ],
)
def test_rejections_are_not_retried(fixture, field, value, reason):
    seal, market, _ = fixture
    market.loc[1, field] = value
    result = replay.run(seal(), BODY)
    assert result["metrics"]["rejected"] == 1 and result["orders"][0]["reason"] == reason
    assert not result["trades"] and result["metrics"]["net_return"] == 0


def test_stale_marks_and_changed_source_fail_closed(fixture):
    seal, market, table = fixture
    market.loc[3, "suspended"] = True
    market.loc[3, "trade_close"] = 50.0
    report = seal()
    result = replay.run(report, BODY)
    assert result["daily"][3]["stale"] and result["daily"][3]["market_value"] == 47000
    with pytest.raises(ValueError, match="发生变更"):
        replay.run(report | {"engine_sha256": "changed"}, BODY)
    table["decision_sessions"].loc[0, "signal_date"] = DATES[1]
    with pytest.raises(ValueError, match="调仓起点"):
        replay.run(report, BODY)


@pytest.mark.parametrize(
    "override",
    [
        {"run": "old"},
        {"arm": "A18"},
        {"fold": "live"},
        {"offset": 1},
        {"cash": True},
        {"cash": 99},
        {"cash": 1e11},
        {"commission": -1},
        {"slippage": 101},
        {"cost": "free"},
        {"stock": "../abc"},
    ],
)
def test_invalid_payload_never_opens_a_run(override):
    with pytest.raises(ValueError):
        replay.run(REPORT, BODY | override)
