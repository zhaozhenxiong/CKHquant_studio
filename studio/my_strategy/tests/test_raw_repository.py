from contextlib import closing
import sqlite3

import pandas as pd
import pytest

from my_strategy.storage.access_layer import DataAccessLayer
from my_strategy.storage.raw_repository import RawMarketRepository


def _bars(code, *dates):
    return pd.DataFrame({
        "date": dates, "code": code, "open": 12.0, "high": 12.3, "low": 11.9, "close": 12.2,
        "trade_open": 12.0, "trade_high": 12.3, "trade_low": 11.9, "trade_close": 12.2,
        "volume": 10000,
    })


def _log_update(access, code, day):
    row = {"code": code, "last_date": day, "last_update_time": day, "rows": 1, "source": "test", "status": "success"}
    access.merge_stock_daily(code, _bars(code, day), source="test")
    access.update_source_status(row)
    access.append_update_log({**row, "time": day, "action": "update", "start_date": day, "end_date": day})


@pytest.mark.parametrize("caught", [False, True])
def test_daily_batch_rolls_back_all_symbols_if_second_log_fails(tmp_path, caught):
    access = DataAccessLayer(tmp_path / "raw.db", tmp_path / "processed.db")
    first, second, day = "000001.SZ", "000002.SZ", "2026-12-01"
    with closing(access.raw.connect()) as conn, conn:
        conn.execute(
            "CREATE TRIGGER bad_log BEFORE INSERT ON update_log WHEN NEW.code = '000002.SZ' "
            "BEGIN SELECT RAISE(ABORT, 'injected log failure'); END"
        )
    expected = RuntimeError if caught else sqlite3.IntegrityError
    with pytest.raises(expected):
        with access.daily_update_batch():
            _log_update(access, first, day)
            if caught:
                with pytest.raises(sqlite3.IntegrityError):
                    _log_update(access, second, day)
            else:
                _log_update(access, second, day)
    with closing(sqlite3.connect(access.raw.db_path)) as conn:
        for table in ("stock_daily_raw", "stock_daily_normalized", "securities", "data_source_status", "update_log"):
            assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


def test_daily_batch_publishes_only_after_commit_and_preserves_prior_writes_on_noop(tmp_path):
    access = DataAccessLayer(tmp_path / "raw.db", tmp_path / "processed.db")
    first, second, day = "000001.SZ", "000002.SZ", "2026-12-01"
    with access.daily_update_batch():
        _log_update(access, first, day)
        assert access.merge_stock_daily(first, _bars(first, day)) == 0
        _log_update(access, second, day)
        assert access.stock_update_states(day) == {}
        with pytest.raises(RuntimeError, match="批次"):
            access.read_stock_daily(first)
    assert set(access.stock_update_states(day)) == {first, second}
    with closing(sqlite3.connect(access.raw.db_path)) as conn, conn:
        assert conn.execute("SELECT COUNT(*) FROM update_log").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM data_source_status").fetchone()[0] == 2
        conn.execute("UPDATE warehouse_meta SET updated_at = 'preserved' WHERE key = 'schema_version'")
    with access.daily_update_batch():
        assert access.merge_stock_daily(first, _bars(first, day)) == 0
    with closing(sqlite3.connect(access.raw.db_path)) as conn:
        assert conn.execute("SELECT updated_at FROM warehouse_meta WHERE key = 'schema_version'").fetchone() == ("preserved",)


def test_daily_batch_without_operations_does_not_open_warehouse(tmp_path):
    access = DataAccessLayer(tmp_path / "raw.db", tmp_path / "processed.db")
    with access.daily_update_batch():
        with pytest.raises(RuntimeError, match="嵌套"), access.daily_update_batch():
            pass
    assert not access.raw.db_path.exists()


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize(
    "statement",
    [
        "BEFORE INSERT ON stock_daily_normalized WHEN NEW.date = '2026-12-01'",
        "AFTER UPDATE ON securities WHEN NEW.last_date = '2026-12-01'",
    ],
)
def test_daily_write_rolls_back_all_tables(tmp_path, statement, incremental):
    repo = RawMarketRepository(tmp_path / "raw.db")
    stock = "000001.SZ"
    existing = pd.DataFrame([{
        "date": "2026-11-30", "code": stock, "open": 12.0, "high": 12.3, "low": 11.9,
        "close": 12.2, "trade_close": 12.2, "volume": 10000, "amount": None,
    }])
    repo.upsert_stock_daily(stock, existing, source="initial")

    tables = ("stock_daily_raw", "stock_daily_normalized", "securities")
    with closing(repo.connect()) as conn, conn:
        before = {table: [tuple(row) for row in conn.execute(f"SELECT * FROM {table}")] for table in tables}
        conn.execute(
            f"CREATE TRIGGER fail_daily_write {statement} "
            "BEGIN SELECT RAISE(ABORT, 'injected write failure'); END"
        )

    update = pd.concat([existing, existing.assign(date="2026-12-01")], ignore_index=True)
    with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
        if incremental:
            repo.merge_stock_daily(stock, update, source="new", replace_dates=("2026-11-30",))
        else:
            repo.upsert_stock_daily(stock, update, source="new")

    with closing(sqlite3.connect(repo.db_path)) as conn:
        after = {table: conn.execute(f"SELECT * FROM {table}").fetchall() for table in tables}
    assert after == before


def test_incremental_daily_write_preserves_history_and_requires_exact_correction_dates(tmp_path):
    access = DataAccessLayer(tmp_path / "raw.db", tmp_path / "processed.db")
    repo = access.raw
    code = "000001.SZ"
    old = _bars(code, "2026-11-26", "2026-11-30")
    repo.upsert_stock_daily(code, old, source="first")
    with closing(repo.connect()) as conn, conn:
        conn.execute("UPDATE securities SET name = ? WHERE stock = ?", ("existing name", code))

    tables = ("stock_daily_raw", "stock_daily_normalized")

    def read_rows(table):
        with closing(sqlite3.connect(repo.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            return {
                row["date"]: dict(row)
                for row in conn.execute(f"SELECT rowid, * FROM {table} WHERE stock = ?", (code,))
            }

    before = {table: read_rows(table) for table in tables}
    candidate = _bars(code, "2026-11-26", "2026-11-27", "2026-11-30", "2026-12-01")
    assert access.merge_stock_daily(code, candidate, source="tail") == 2
    after = {table: read_rows(table) for table in tables}
    assert access.merge_stock_daily(code, candidate, source="retry") == 0
    with pytest.raises(ValueError, match="重复交易日"):
        access.merge_stock_daily(code, _bars(code, "2026-12-02", "2026-12-02"), source="retry")
    for table in tables:
        assert read_rows(table) == after[table]
        assert {day: after[table][day] for day in before[table]} == before[table]
        assert after[table]["2026-12-01"]["source"] == "tail"

    correction = _bars(code, "2026-11-26", "2026-11-30").assign(trade_close=12.1)
    assert access.merge_stock_daily(code, correction, source="repair", replace_dates=("2026-11-27", "2026-11-30")) == 1
    for table in tables:
        current = read_rows(table)
        assert set(current) == set(after[table])
        assert current["2026-11-30"]["source"] == "repair"
        assert current["2026-11-26"] == before[table]["2026-11-26"]
        assert current["2026-11-27"] == after[table]["2026-11-27"]
        assert current["2026-12-01"] == after[table]["2026-12-01"]

    with closing(sqlite3.connect(repo.db_path)) as conn:
        metadata = conn.execute("SELECT name, first_date, last_date, raw_rows FROM securities WHERE stock = ?", (code,)).fetchone()
    assert metadata == ("existing name", "2026-11-26", "2026-12-01", 4)


@pytest.mark.parametrize("target", ["factor_only", "raw_open_missing", "zero_volume", "bad_ohlc", "bad_normalized", "raw_only"])
def test_stock_update_states_requires_real_target_trade_evidence(tmp_path, target):
    access = DataAccessLayer(tmp_path / "raw.db", tmp_path / "processed.db")
    valid, broken, empty = "000001.SZ", "000002.SZ", "000003.SZ"
    first, end = "2026-11-30", "2026-12-01"
    access.save_stock_daily(valid, _bars(valid, first, end), source="test")
    old = _bars(broken, first)
    bad = _bars(broken, end)
    if target == "factor_only":
        bad["trade_close"] = None
    elif target == "raw_open_missing":
        bad["trade_open"] = None
    elif target == "zero_volume":
        bad["volume"] = 0
    else:
        bad["trade_high"] = 11.0
    access.save_stock_daily(broken, pd.concat([old, bad], ignore_index=True), source="test")
    with closing(access.raw.connect()) as conn, conn:
        if target == "bad_normalized":
            conn.execute("UPDATE stock_daily_normalized SET high = 11 WHERE stock = ? AND date = ?", (broken, end))
        elif target == "raw_only":
            conn.execute("DELETE FROM stock_daily_normalized WHERE stock = ? AND date = ?", (broken, end))
        conn.execute("INSERT INTO securities (stock, last_date, raw_rows, imported_at) VALUES (?, ?, ?, 'test')",
                     (empty, end, 999))
    states = access.stock_update_states(end)
    recorded = {"rows": 2, "last_date": end, "has_trade_price": True, "target_present": True, "target_raw_present": True}
    incomplete = {**recorded, "target_trade_valid": False}
    if target == "raw_only":
        incomplete.update(rows=1, last_date=first, target_present=False)
    assert states == {
        valid: {**recorded, "target_trade_valid": True},
        broken: incomplete,
        empty: {"rows": 0, "last_date": "", "has_trade_price": False, "target_present": False,
                "target_raw_present": False, "target_trade_valid": False},
    }
    repaired = access.merge_stock_daily(broken, _bars(broken, end), source="target-preservation")
    assert repaired == 0
    assert access.merge_stock_daily(broken, _bars(broken, end), source="repair", replace_dates=(end,)) == 1
    assert access.stock_update_states(end)[broken]["target_trade_valid"] is True
