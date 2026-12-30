"""Boundary tests for frozen-day observations and post-release trading evidence."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import adaptive_inputs as ai


def _history(tmp_path, monkeypatch):
    dates = pd.bdate_range("2025-02-03", periods=305)
    day = dates[140]
    market = pd.DataFrame(
        {
            "date": dates,
            "stock": "000001.SZ",
            "open": 50.0,
            "close": 52.0,
            "high": 54.0,
            "low": 49.0,
            "volume": 100.0,
            "feature_volume": 10000.0,
            "amount": 2e7,
            "industry": "C39",
            "trade_open": 8.0,
            "has_trade_price": True,
            "target": 1.0,
            "label_end": dates[-1],
        }
    )
    market.loc[market.date.eq(day), ["trade_open", "has_trade_price"]] = [np.nan, False]
    bench = pd.DataFrame({"date": dates, "open": 3000.0, "close": 3010.0})
    files = {"benchmark.parquet": tmp_path / "benchmark.parquet", "panel.parquet": tmp_path / "panel.parquet"}
    bench.to_parquet(files["benchmark.parquet"])
    market.to_parquet(files["panel.parquet"])
    (tmp_path / "config").mkdir()
    model = tmp_path / "config/study.json"
    model.write_text("{}", encoding="utf-8")
    hashes = {name: ai.sha(path) for name, path in files.items()}
    stamp = day.date().isoformat()
    scope = {"end": stamp, "source_sha256": "source"}
    standard = {
        "source_run_id": "training",
        "market_sources": hashes,
        "source_sha256": "source",
        "source_config_sha256": ai.sha(model),
        "max_fit_end": dates[50].date().isoformat(),
    }
    record = {"standard": standard, "request": {"as_of_date": stamp}}
    monkeypatch.setattr(ai.confirmation.panel, "source_scope", lambda _: (tmp_path, {}, {}, scope))
    monkeypatch.setattr(ai.expert_replay, "_data_files", lambda *_: (files, hashes))
    return day, record, market, bench


def test_last_frozen_close_uses_bound_prices_only(tmp_path, monkeypatch):
    day, record, _, _ = _history(tmp_path, monkeypatch)
    monkeypatch.setattr(ai.confirmation, "_inputs", lambda *_: pytest.fail("forward model on frozen close"))
    prices, bench, proof = ai._market_history(record, day)
    assert proof["origin"] == "archived_market" and proof["through"] == day.date().isoformat()
    assert len(bench) == 136 and prices.date.max() == bench.date.max() == day
    assert {"target", "label_end"}.isdisjoint(prices)
    assert prices.iloc[-1].open == 50.0 and pd.isna(prices.iloc[-1].trade_open)
    assert not prices.iloc[-1].has_trade_price
    record["standard"]["max_fit_end"] = proof["through"]
    with pytest.raises(ValueError, match="封存日行情"):
        ai._market_history(record, day)


def test_tail_retains_earliest_observation_and_raw_trade_proof(tmp_path, monkeypatch):
    day, record, market, bench = _history(tmp_path, monkeypatch)
    current = bench.date.iloc[-2]
    monkeypatch.setattr(ai.confirmation, "_inputs", lambda *args: (args, None))
    timeline = SimpleNamespace(benchmark=bench.set_index("date"))
    monkeypatch.setattr(ai.confirmation, "_forecast", lambda *_: (timeline, market, None, None, {"tail": True}))
    prices, observed, proof = ai._market_history(record, current)
    assert proof["tail"] and len(observed) > 136
    assert observed.date.min() == day == prices.date.min() and observed.date.max() == current
    assert not prices.iloc[0].has_trade_price and pd.isna(prices.iloc[0].trade_open)
    assert prices.iloc[0].volume == 100.0 and prices.iloc[0].feature_volume == 10000.0
    timeline.benchmark = timeline.benchmark.drop(index=current)
    with pytest.raises(ValueError, match="基准"):
        ai._market_history(record, current)


@pytest.mark.parametrize(
    "fault", [None, "digest", "alias", "repeat", "identity", "version", "duplicate", "status"]
)
def test_component_receipt_matches_ledger_before_eligibility_filter(tmp_path, monkeypatch, fault):
    stamp = "2025-06-02"
    day = pd.Timestamp(stamp)
    root = tmp_path / "ledger"
    relative = "market_decisions/confirmation/candidate/score_components.parquet"
    path = root / relative
    path.parent.mkdir(parents=True)
    rows = pd.DataFrame(
        {
            "date": day,
            "run_id": "ledger",
            "stock": ["A", "B"],
            "score": [0.75, np.nan],
            "signal_eligible": [True, False],
        }
    )
    if fault == "identity":
        rows.loc[1, "run_id"] = "other"
    if fault == "duplicate":
        rows.loc[1, "stock"] = "A"
    rows.to_parquet(path)
    item = {
        "fold": "confirmation",
        "account": "candidate",
        "table": "score_components",
        "path": relative if fault != "alias" else "other",
        "sha256": ai.sha(path) if fault != "digest" else "bad",
    }
    source = {
        "model_id": "model",
        "arm": "candidate",
        "round_id": "round",
        "package_id": "package",
        "as_of": stamp,
        "ledger": "ledger",
    }
    record = {"run_id": "round", "selection_sha256": "selected"}
    report = {
        "run_id": "ledger",
        "model_id": "model",
        "round_id": "round",
        "package_id": "package",
        "end": stamp,
        "model_version": "selected" if fault != "version" else "old",
        "folds": [{"id": "confirmation", "start": stamp, "end": stamp}],
        "market_decisions": {"files": [item, item] if fault == "repeat" else [item]},
    }
    (root / "reports").mkdir()
    ai.write_json(root / "reports/production_rag_replay.json", report)
    ai.write_json(
        root / "status.json", {"run_id": "ledger", "status": "completed" if fault != "status" else "failed"}
    )
    monkeypatch.setattr(ai.latent_api, "_run_folder", lambda _: root)
    if fault:
        with pytest.raises(ValueError):
            ai._components(record, source, day)
    else:
        eligible, digest = ai._components(record, source, day)
        assert eligible.stock.tolist() == ["A"] and digest == ai.sha(path)
