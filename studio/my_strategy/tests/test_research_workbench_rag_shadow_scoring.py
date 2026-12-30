"""Point-in-time and market evidence checks for the numeric shadow candidate."""

from __future__ import annotations

from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import rag_shadow_scoring as scoring


DAY = "2025-03-07"
ROSTER = ["000001.SZ", "600000.SH"]
REVISION = "a" * 64


def _write_bundle(path, *, change=None):
    stock, suspended = ROSTER
    prices = {"open": 10., "high": 11., "low": 9., "close": 10.5}
    known = pd.DataFrame({
        "stock": stock, "date": DAY, "mode": "numeric", "rank": np.arange(1, 11),
        "neighbor_stock": suspended, "neighbor_date": pd.date_range("2023-01-02", periods=10, freq="28D"),
        "neighbor_start": pd.date_range("2023-01-01", periods=10, freq="28D"),
        "neighbor_label_end": pd.date_range("2023-01-10", periods=10, freq="28D"),
        "neighbor_target": np.linspace(-.03, .03, 10), "similarity": np.full(10, .72, dtype=np.float32),
        "neighbor_window": 60,
    })
    features = dict.fromkeys(scoring._STRUCTURED, 1.0)
    summary = scoring._summarize(known["neighbor_target"].to_numpy(), known["similarity"].to_numpy(),
                                 known["neighbor_date"].to_numpy(), 10)
    augmented = dict(zip(scoring.NUMERIC_FEATURES, summary, strict=True))
    tables = {
        "raw": pd.DataFrame([
            dict(stock=stock, date=DAY, has_trade_price=True, market_status="tradable", source="x", **prices),
            dict(stock=suspended, date=DAY, has_trade_price=False, market_status="suspended", source="y"),
        ]),
        "hfq": pd.DataFrame([{
            "stock": stock, "date": DAY, "hfq_factor": 2., "factor_effective_date": "2024-01-02",
            **{name: value * 2 for name, value in prices.items()},
        }]),
        "execution_reference": pd.DataFrame([dict(
            stock=stock, date=DAY, amount=100000., volume=10000., provider_preclose=10.1, **prices,
        )]),
        "benchmark": pd.DataFrame([dict(stock="000300.SH", date=DAY, open=4000., close=4100.)]),
        "calendar": pd.DataFrame({"date": pd.date_range(DAY, "2025-03-10"), "is_trading_day": [1, 0, 0, 1]}),
        "feature_panel": pd.DataFrame([
            dict(stock=stock, date=DAY, signal_eligible=True, ineligible_reason="", industry="bank", board="main",
                 rag_start="2024-12-01", **features, **augmented),
            dict(stock=suspended, date=DAY, signal_eligible=False, ineligible_reason="suspended", industry="bank",
                 board="main"),
        ]),
        "retrieval": known,
    }
    if change is not None:
        role, column, value = change
        tables[role].loc[0, column] = value
    files = {}
    for role, table in tables.items():
        artifact = path / f"{role}.parquet"
        table.to_parquet(artifact, index=False)
        files[role] = {"path": artifact.name, "sha256": sha256(artifact.read_bytes()).hexdigest()}
    manifest = {
        "schema": scoring.BUNDLE_SCHEMA, "date": DAY, "next_session": "2025-03-10",
        "available_at": f"{DAY}T15:25:00+08:00", "index_day": DAY, "index_revision": REVISION,
        "roster": ROSTER, "source_versions": dict.fromkeys(files, "test fixture"), "files": files,
    }
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _load(path, *, index_revision=REVISION):
    return scoring.load_daily_bundle(path, day=DAY, roster=ROSTER, index_revision=index_revision, index_day=DAY)


def test_observation_binds_development_sources_and_label_cutoff(tmp_path, monkeypatch):
    from my_strategy.research_workbench import rag_shadow

    _write_bundle(tmp_path)
    file = tmp_path / "manifest.json"
    manifest = json.loads(file.read_text(encoding="utf-8"))
    sources = {"feature_panel": "test fixture", "retrieval": "test fixture"}

    def load():
        file.write_text(json.dumps(manifest), encoding="utf-8")
        return scoring.load_daily_bundle(tmp_path, day=DAY, roster=ROSTER, index_revision=REVISION,
                                         index_day=DAY, frozen_sources=sources)

    with pytest.raises(ValueError, match="开发版本"):
        load()
    monkeypatch.setattr(rag_shadow, "DEVELOPMENT_END", "2024-01-01")
    manifest["retrieval_development_end"] = "2024-01-01"
    assert len(load()[0]) == 2
    sources["retrieval"] = "wrong panel"
    with pytest.raises(ValueError, match="开发版本"):
        load()
    sources["retrieval"] = "test fixture"
    monkeypatch.setattr(rag_shadow, "DEVELOPMENT_END", "2023-01-10")
    manifest["retrieval_development_end"] = "2023-01-10"
    with pytest.raises(ValueError, match="标签晚于"):
        load()


def test_same_day_bundle_has_reconciled_raw_market_and_benchmark(tmp_path):
    _write_bundle(tmp_path)
    rows, evidence = _load(tmp_path)
    assert rows["stock"].tolist() == ROSTER
    assert rows["signal_eligible"].tolist() == [True, False]
    assert rows.loc[0, "trade_close"] == 10.5
    assert rows.loc[0, "provider_preclose"] == 10.1
    assert pd.isna(rows.loc[1, "trade_open"])
    assert rows.loc[1, "market_status"] == "suspended"
    assert evidence["benchmark_close"] == 4100.
    assert evidence["calendar"] == [DAY, "2025-03-10"]
    assert evidence["eligible_rows"] == 1
    assert set(evidence["sources_sha256"]) == set(scoring.SOURCE_ROLES)
    neighbors = evidence["neighbors"][ROSTER[0]]
    assert len(neighbors) == 5
    assert neighbors[0] == {
        "symbol": ROSTER[1], "start": "2023-01-01", "date": "2023-01-02", "window": 60, "score": .72,
        "evidence_url": f"/api/research-evidence/case?symbol={ROSTER[1]}&window=60&end=2023-01-02&as_of={DAY}&revision={REVISION}",
    }


@pytest.mark.parametrize("change", [
    ("raw", "close", 10.6),
    ("raw", "market_status", "suspended"),
    ("raw", "source", ""),
    ("hfq", "factor_effective_date", "2025-03-10"),
    ("execution_reference", "amount", 0.),
    ("calendar", "is_trading_day", 0),
    ("benchmark", "close", 0.),
    ("feature_panel", "industry", "unknown"),
    ("feature_panel", "rag_numeric_q50", 0.10),
    ("retrieval", "neighbor_label_end", pd.Timestamp(DAY)),
    ("retrieval", "rank", 2),
])
def test_contradictory_inputs_refuse_bundle_even_with_current_hashes(tmp_path, change):
    _write_bundle(tmp_path, change=change)
    with pytest.raises(ValueError):
        _load(tmp_path)


def test_stale_index_and_tampered_market_file_refuse_bundle(tmp_path):
    _write_bundle(tmp_path)
    with pytest.raises(ValueError, match="RAG"):
        _load(tmp_path, index_revision="b" * 64)
    with (tmp_path / "raw.parquet").open("ab") as handle:
        handle.write(b"unexpected")
    with pytest.raises(ValueError, match="raw.parquet"):
        _load(tmp_path)


class _FixedModel:
    def __init__(self, prediction):
        self.prediction = prediction

    def predict(self, frame, *, thread_count):
        return np.repeat(self.prediction, len(frame))


def test_replays_calibration_order_and_selects_structure_when_neighbors_unavailable():
    numeric = scoring._QuantileModel(scoring._NUMERIC, np.array([0.5, 0., -.5]),
                                     tuple(_FixedModel(value) for value in [2., 1., 1.25]), {})
    structure = scoring._QuantileModel(scoring._STRUCTURED, np.zeros(3),
                                       tuple(_FixedModel(value) for value in [4., 3., 2.]), {})
    model = scoring.ShadowScorer(numeric, structure, numeric, "2025-02-28", "2025-03-03", DAY, {})
    values = dict.fromkeys(scoring._NUMERIC, 1.)
    rows = pd.DataFrame([
        {**values, "stock": ROSTER[0], "date": DAY, "signal_eligible": True},
        {**values, "stock": ROSTER[1], "date": DAY, "signal_eligible": True, "rag_numeric_available": 0.},
    ])
    result = scoring.score_day(model, rows, DAY)
    assert result[["q10", "q50", "q90"]].to_numpy().tolist() == [[1.25, 1.5, 1.5], [2., 3., 4.]]
    assert result["absolute_q50"].tolist() == [1.5, 1.5]
    assert result["rag_available"].tolist() == [True, False]
    with pytest.raises(ValueError):
        scoring.score_day(model, rows, model.last_label_end)
