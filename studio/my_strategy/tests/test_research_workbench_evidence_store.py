"""Exercise frozen anchors, incremental labels and atomic evidence publication."""

from contextlib import closing
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from my_strategy.core import paths
from my_strategy.research_workbench import evidence_build, evidence_store, stock_chart_volume


@pytest.fixture
def market(tmp_path, monkeypatch):
    raw = tmp_path / "market.sqlite"
    dates = pd.bdate_range("2025-01-02", periods=93).strftime("%Y-%m-%d").tolist()
    with closing(sqlite3.connect(raw)) as connection, connection:
        connection.executescript("""
            CREATE TABLE securities (stock TEXT, name TEXT, exchange TEXT, first_date TEXT,
                last_date TEXT, raw_rows INTEGER);
            CREATE TABLE stock_daily_normalized (stock TEXT, date TEXT, volume REAL, amount REAL,
                turnover REAL, source TEXT, source_file TEXT, has_trade_price INTEGER, close REAL);
            CREATE TABLE stock_daily_raw (stock TEXT, date TEXT, source_file TEXT, row_number INTEGER,
                trade_open REAL, trade_high REAL, trade_low REAL, trade_close REAL);
            CREATE TABLE data_update_runs (update_id TEXT, end_date TEXT, finished_at TEXT);
        """)
        for symbol in ("000001.SZ", "600001.SH"):
            connection.execute("INSERT INTO securities VALUES (?,?,?,?,?,?)",
                               (symbol, symbol, symbol[-2:], dates[0], dates[-1], len(dates)))
            for position, day in enumerate(dates):
                close = 10 + position / 100 + np.sin(position / 2) * 0.1
                volume = 100000 + position * 10
                tradable = int(symbol != "600001.SH" or position != 43)
                connection.execute("INSERT INTO stock_daily_normalized VALUES (?,?,?,?,?,?,?,?,?)",
                                   (symbol, day, volume, volume * close, 0.1, "fixture", "fixture", tradable, close))
                connection.execute("INSERT INTO stock_daily_raw VALUES (?,?,?,?,?,?,?,?)",
                                   (symbol, day, "fixture", 1, close - 0.01, close + 0.08, close - 0.08, close))
    calendar = tmp_path / "calendar.csv"
    pd.DataFrame({"date": dates, "is_trading_day": 1}).to_csv(calendar, index=False)
    benchmark = tmp_path / "benchmark.csv"
    prices = 3000 + np.arange(len(dates))
    pd.DataFrame({"date": dates, "open": prices, "close": prices}).to_csv(benchmark, index=False)
    monkeypatch.setenv("KHQUANT_RAW_DB", str(raw))
    monkeypatch.setattr(evidence_build, "SOURCE_ROOT", tmp_path / "without-default-inputs")
    monkeypatch.setattr(evidence_build, "REFERENCES", ())
    monkeypatch.setattr(stock_chart_volume, "REFERENCES", ())
    monkeypatch.setattr(paths, "ARTIFACT_RUNS_ROOT", tmp_path / "runs")
    return raw, dates, {"calendar_path": calendar, "benchmark_path": benchmark}


def _contents(path):
    with evidence_store.open_index(path) as connection:
        return [tuple(row) for row in connection.execute("SELECT * FROM cases ORDER BY symbol, window, end")]


def test_readonly_generation_preserves_frozen_anchor_after_source_revision(market, tmp_path):
    raw, dates, inputs = market
    target = tmp_path / "index.sqlite"
    result = evidence_build.build(output=target, end=dates[68], **inputs)
    original = evidence_store.load_query_case("000001.SZ", dates[46], 20, path=target)
    assert result["latest_date"] == dates[68]
    assert result["symbols"] == 2
    assert original["end"] == dates[46] and original["outcomes"] == {}
    assert evidence_store.load_query_case("600001.SH", dates[43], 20, path=target) is None
    assert evidence_store.load_query_case("000001.SZ", dates[69], 20, path=target) is None
    with evidence_store.open_index(target) as connection:
        assert evidence_store.read_manifest(connection)["run_id"] == result["run_id"]
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute("DELETE FROM cases")
    with closing(sqlite3.connect(raw)) as connection, connection:
        connection.execute("UPDATE stock_daily_raw SET trade_open = trade_open - 0.05 WHERE stock=? AND date=?",
                           ("000001.SZ", dates[46]))
    assert evidence_store.load_query_case("000001.SZ", dates[46], 20, path=target) == original
    assert evidence_store.refresh(dates[68], path=target)["revision"] != result["revision"]
    revised = evidence_store.load_query_case("000001.SZ", dates[46], 20, path=target)
    assert revised["vector"] != original["vector"]


def test_incremental_generation_matches_cold_build_and_matures_old_anchors(market, tmp_path):
    _, dates, inputs = market
    target = tmp_path / "index.sqlite"
    kwargs = {"start": dates[20], "stride": 3, **inputs}
    first = evidence_build.build(output=target, end=dates[64], **kwargs)
    repeated = evidence_build.build(output=target, end=dates[64], **kwargs)
    assert repeated["run_id"] == first["run_id"]
    before = _contents(target)
    full_target = tmp_path / "full.sqlite"
    refreshed = evidence_store.refresh(dates[-1], path=target)
    evidence_build.build(output=full_target, end=dates[-1], **kwargs)
    after = _contents(target)
    assert refreshed["latest_date"] == dates[-1]
    assert len(after) > len(before)
    assert after == _contents(full_target)
    anchors_after = {(row[0], row[1], row[3]): json.loads(row[9]) for row in after}
    assert any("20" not in json.loads(row[9]) and "20" in anchors_after[(row[0], row[1], row[3])] for row in before)


def test_failed_stage_preserves_published_index_and_can_resume(market, tmp_path, monkeypatch):
    _, dates, inputs = market
    target = tmp_path / "index.sqlite"
    first = evidence_build.build(output=target, end=dates[60], **inputs)
    prepare = evidence_build._prepare_symbol

    def interrupt(*args, **kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(evidence_build, "_prepare_symbol", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        evidence_store.refresh(dates[-1], path=target)
    assert evidence_store.status(target)["revision"] == first["revision"]
    assert target.with_suffix(".sqlite.staging").is_file()
    monkeypatch.setattr(evidence_build, "_prepare_symbol", prepare)
    assert evidence_store.refresh(dates[-1], path=target)["latest_date"] == dates[-1]
    assert not target.with_suffix(".sqlite.staging").exists()


def test_factor_change_first_observable_day_flags_split(tmp_path):
    actions = tmp_path / "corporate-actions.parquet"
    pd.DataFrame({
        "stock": ["000001.SZ"] * 4,
        "date": ["2026-01-05", "2026-01-08", "2026-01-09", "2026-01-12"],
        "hfq_factor": [1.0, 2.0, 2.0, 3.0],
        "factor_effective_date": ["2025-12-01", "2026-01-06", "2026-01-06", "2026-01-13"],
    }).to_parquet(actions)
    events, coverage = evidence_build._corporate_actions(actions, "2026-01-12")
    assert events == {"000001.SZ": {"2026-01-08"}}
    assert coverage["identified_changes"] == 1


def test_optimize_clones_original_and_ranks_from_covering_index(market, tmp_path):
    _, dates, inputs = market
    source = tmp_path / "source.sqlite"
    target = tmp_path / "optimized.sqlite"
    original = evidence_build.build(output=source, end=dates[-1], **inputs)
    with closing(sqlite3.connect(source)) as connection, connection:
        connection.execute(f"DROP INDEX {evidence_store.RETRIEVAL_INDEX}")
    optimized = evidence_build.optimize(source=source, output=target)
    assert optimized["revision"] == original["revision"]
    assert optimized["optimization"]["parent_run_id"] == original["run_id"]
    assert optimized["optimization"]["run_id"] != original["run_id"]
    assert _contents(source) == _contents(target)
    with evidence_store.open_index(source) as connection:
        assert evidence_store.RETRIEVAL_INDEX not in {row["name"] for row in connection.execute("PRAGMA index_list(cases)")}
    with evidence_store.open_index(target) as connection:
        plan = connection.execute(
            f'EXPLAIN QUERY PLAN SELECT symbol, end, start, vector, text_vector, tags '
            f'FROM cases INDEXED BY {evidence_store.RETRIEVAL_INDEX} WHERE window=? AND end<? AND industry=?',
            (20, dates[-1], "unknown"),
        ).fetchone()
        assert f"USING COVERING INDEX {evidence_store.RETRIEVAL_INDEX}" in plan["detail"]
    assert evidence_build.optimize(source=source, output=target) == optimized
