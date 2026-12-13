from dataclasses import replace
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from my_strategy.latent_quant.domestic_runner import FrozenInputs
from my_strategy.research_workbench import evidence_features, evidence_store, rag_training_panel as panel


def _training_data():
    sessions = pd.bdate_range("2024-01-01", periods=150)
    benchmark = pd.Series(np.linspace(100, 120, len(sessions)), index=sessions)
    frame = pd.DataFrame({
        "stock": "600001.SH",
        "date": sessions,
        "close": np.linspace(10, 18, len(sessions)),
        "volume": np.linspace(1000, 1800, len(sessions)),
        "has_trade_price": True,
        "signal_eligible": True,
    })
    frame["open"] = frame["close"] * 0.995
    frame["trade_open"] = frame["open"]
    frame["trade_date"] = frame["date"].shift(-1)
    frame["label_end"] = frame["date"].shift(-6)
    frame["target"] = (
        frame["open"].shift(-6) / frame["open"].shift(-1)
        - frame["label_end"].map(benchmark) / frame["trade_date"].map(benchmark)
    )
    data = FrozenInputs(
        frame, sessions, benchmark.pct_change(), pd.DataFrame(), pd.DataFrame(), {}, benchmark,
    )
    return data


def test_open_to_open_target_verifies_real_calendar_and_detects_corruption():
    data = _training_data()
    checked = panel._verify_targets(data, data.benchmark_close)
    assert checked["checked_eligible_rows"] == 144
    assert checked["entry"] == "T+1_open"
    assert checked["exit"] == "T+6_open"

    wrong_day = data.frame.copy()
    wrong_day.loc[0, "label_end"] = wrong_day.loc[7, "date"]
    with pytest.raises(ValueError, match=r"T\+1 .* T\+6"):
        panel._verify_targets(replace(data, frame=wrong_day), data.benchmark_close)

    wrong_return = data.frame.copy()
    wrong_return.loc[0, "target"] += 0.05
    with pytest.raises(ValueError, match="开盘价"):
        panel._verify_targets(replace(data, frame=wrong_return), data.benchmark_close)


def test_trailing_adjusted_features_are_prior_only_and_skip_invalid_bars():
    data = _training_data()
    without_trade = data.frame.copy()
    without_trade.loc[40, "has_trade_price"] = False
    through = 130
    full = panel._trailing_features(without_trade, data.benchmark_close)
    prefix = panel._trailing_features(without_trade.iloc[:through + 1], data.benchmark_close.iloc[:through + 1])

    pd.testing.assert_frame_equal(full.iloc[:through + 1], prefix)
    assert pd.isna(full.loc[40, "return_20d"])
    assert full.loc[130, "return_120d"] == pytest.approx(full.loc[130, "close"] / full.loc[9, "close"] - 1)
    market_move = data.benchmark_close.iloc[130] / data.benchmark_close.iloc[9] - 1
    assert full.loc[130, "csi300_excess_120d"] == pytest.approx(full.loc[130, "return_120d"] - market_move)


def test_exact_anchor_replays_nearby_nonindexed_events_and_tracks_reference(tmp_path):
    data = _training_data()
    full = data.frame.assign(
        high=lambda rows: rows["close"] * 1.01, low=lambda rows: rows["open"] * 0.99,
        corporate_action=False,
    )
    source = full.copy()
    source["date"] = source["date"].dt.strftime("%Y-%m-%d")
    sessions = tuple(source["date"])
    stock = full["stock"].iloc[0]
    start, end = sessions[-3], sessions[-1]
    exact = evidence_features.build_symbol_cases(source, sessions, {}, start=start, end=end, stride=1)
    published = next(case for case in exact if case["window"] == 60 and case["end"] == start)
    db = tmp_path / "evidence.sqlite"
    manifest = {
        "status": "ready", "latest_date": end, "run_id": "fixture", "revision": "r1",
        "source": {"historical_data_policy": "fixture"},
        "compatibility": {"algorithms": {}}, "price_basis": "unadjusted",
    }
    with sqlite3.connect(db) as connection:
        connection.executescript(f"""
            PRAGMA application_id={evidence_store.APPLICATION_ID};
            PRAGMA user_version={evidence_store.SCHEMA_VERSION};
            CREATE TABLE manifest(id INTEGER PRIMARY KEY, payload TEXT);
            CREATE TABLE sessions(date TEXT PRIMARY KEY);
            CREATE TABLE symbol_inputs(symbol TEXT PRIMARY KEY, bars BLOB);
            CREATE TABLE cases(symbol TEXT, window INTEGER, start TEXT, end TEXT, vector BLOB, summary TEXT, tags TEXT);
        """)
        connection.execute("INSERT INTO manifest VALUES(1,?)", (json.dumps(manifest),))
        connection.executemany("INSERT INTO sessions VALUES (?)", ((day,) for day in sessions))
        connection.execute("INSERT INTO symbol_inputs VALUES (?,?)", (stock, evidence_store._pack_bars(source)))
        connection.execute("INSERT INTO cases VALUES (?,?,?,?,?,?,?)", (
            stock, 60, published["start"], start, np.asarray(published["vector"], dtype="<f4").tobytes(),
            published["summary"], json.dumps(published["tags"]),
        ))

    current, metadata = panel._attach_rag(full.iloc[-3:], db)
    assert current.index.equals(full.index[-3:])
    assert metadata["query_rows"] == 3 and metadata["archived_candidate_rows"] == 1
    assert current["rag_case_id"].iloc[0] == f"{stock}:60:{start}"
    assert pd.isna(current["rag_case_id"].iloc[1])
    assert current["rag_candidate_anchor"].tolist() == [True, False, False]
    assert len(current["rag_vector"].iloc[1]) == evidence_features.VECTOR_DIMENSION

    with sqlite3.connect(db) as connection:
        connection.execute("UPDATE cases SET tags=?", ('["wrong-event"]',))
    with pytest.raises(ValueError, match="事件标签"):
        panel._attach_rag(full.iloc[-3:], db)


def test_trailing_features_preserve_the_existing_volatility_column_and_register_it_once():
    data = _training_data()
    frame = data.frame.assign(volatility_20d=np.linspace(0.01, 0.02, len(data.frame)))
    actual = panel._trailing_features(frame, data.benchmark_close)
    pd.testing.assert_series_equal(actual["volatility_20d"], frame["volatility_20d"])
    assert len(panel.BASE_FEATURES) == len(set(panel.BASE_FEATURES))
