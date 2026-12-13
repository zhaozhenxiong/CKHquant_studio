"""Build and publish the derived evidence database from a consistent raw-market read."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from datetime import date
from functools import partial
from pathlib import Path
import json
import logging
import os
import shutil
import sqlite3
import time

import numpy as np
import pandas as pd

from my_strategy.core.paths import DATA_ROOT
from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant.data import _status_evidence
from my_strategy.storage.db_paths import raw_db_path

from . import evidence_store as store
from .data import (
    _fingerprint, _known_board, _load_benchmark, _read_bars,
    attach_point_in_time_classifications, load_classification_history,
)
from .data_update import trading_sessions
from .latent_api import _calendar_path
from .stock_chart_volume import REFERENCES, resolve as resolve_volume

LOG = logging.getLogger(__name__)
SOURCE_ROOT = DATA_ROOT / "raw" / "workbench_universe" / "20261120"
STOCK_COLUMNS = ("symbol", "name", "industry", "exchange", "board")
PRICES = ("open", "high", "low", "close")
SCHEMA = """
CREATE TABLE manifest (id INTEGER PRIMARY KEY CHECK(id = 1), payload TEXT NOT NULL);
CREATE TABLE staging (id INTEGER PRIMARY KEY CHECK(id = 1), build_key TEXT NOT NULL);
CREATE TABLE checkpoint (symbol TEXT PRIMARY KEY) WITHOUT ROWID;
CREATE TABLE sessions (date TEXT PRIMARY KEY, benchmark_close REAL) WITHOUT ROWID;
CREATE TABLE symbol_meta (
    symbol TEXT PRIMARY KEY, name TEXT NOT NULL, industry TEXT NOT NULL,
    exchange TEXT NOT NULL, board TEXT NOT NULL
) WITHOUT ROWID;
CREATE TABLE symbol_inputs (symbol TEXT PRIMARY KEY, bar_count INTEGER NOT NULL, bars BLOB NOT NULL)
    WITHOUT ROWID;
CREATE TABLE cases (
    symbol TEXT NOT NULL, window INTEGER NOT NULL, start TEXT NOT NULL, end TEXT NOT NULL,
    vector BLOB NOT NULL, text_vector BLOB NOT NULL, tags TEXT NOT NULL, summary TEXT NOT NULL,
    structure TEXT NOT NULL, outcomes TEXT NOT NULL, industry TEXT NOT NULL,
    classification_version TEXT NOT NULL,
    PRIMARY KEY (symbol, window, end)
) WITHOUT ROWID;
CREATE INDEX cases_window_end ON cases(window, end);
CREATE INDEX cases_industry_window_end ON cases(industry, window, end);
"""


def _iso(value: str | None) -> str | None:
    if value is not None and date.fromisoformat(value).isoformat() != value:
        raise ValueError("行情日期必须采用 YYYY-MM-DD。")
    return value


def _files(path: str | Path | None, default: Path, *, required: bool = False) -> Path | None:
    result = (Path(path) if path is not None else default).resolve()
    if path is not None or required:
        return result.resolve(strict=True)
    return result if result.is_file() else None


@contextmanager
def _lock(path: Path):
    """Use a process-owned lock, automatically released on failure or termination."""
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("同一个证据索引已有构建任务。") from error
        else:
            import fcntl

            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError("同一个证据索引已有构建任务。") from error
        yield


def _add_retrieval_index(connection: sqlite3.Connection) -> None:
    # Keep large source narratives and outcomes on the primary table; ranking
    # scans this covering index and follows the primary key only for finalists.
    connection.execute(
        f"CREATE INDEX IF NOT EXISTS {store.RETRIEVAL_INDEX} "
        """ON cases(window, "end", symbol, "start", industry, vector, text_vector, tags)"""
    )


def _check_integrity(connection: sqlite3.Connection) -> None:
    if connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
        raise RuntimeError("发布前索引完整性检查未通过。")


def _publish(stage: Path, target: Path) -> None:
    # Short-lived readers on Windows may briefly keep the published file open.
    for attempt in range(10):
        try:
            stage.replace(target)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.2)


def _corporate_actions(path: Path | None, through: str) -> tuple[dict[str, set[str]], dict]:
    if path is None:
        return {}, {"source": "unavailable", "observations": 0}
    fields = ["stock", "date", "hfq_factor", "factor_effective_date"]
    data = pd.read_parquet(path, columns=fields).sort_values(["stock", "date"], ignore_index=True)
    data = data.loc[data["date"].astype(str).le(through)]
    if data.duplicated(["stock", "date"]).any():
        raise ValueError("除权因子表有重复的股票和日期。")
    previous = data.groupby("stock", sort=False)["hfq_factor"].shift()
    changed = previous.notna() & data["hfq_factor"].notna() & ~np.isclose(
        previous, data["hfq_factor"], rtol=1e-8, atol=0,
    )
    days = pd.to_datetime(data["date"], errors="raise")
    previous_day = days.groupby(data["stock"], sort=False).shift()
    effective_day = pd.to_datetime(data["factor_effective_date"], errors="raise")
    documented = effective_day.gt(previous_day) & effective_day.le(days)
    events = data.loc[changed & documented, ["stock", "date"]]
    return (
        {str(symbol): set(group["date"].astype(str)) for symbol, group in events.groupby("stock", sort=False)},
        {"source": str(path), "observations": len(data), "symbols": data["stock"].nunique(),
         "first_date": str(data["date"].min()) if len(data) else None,
         "last_date": str(data["date"].max()) if len(data) else None, "identified_changes": len(events)},
    )


def _sessions(connection: sqlite3.Connection, calendar: Path, benchmark: Path, start: str, end: str) -> list[tuple]:
    verified = list(trading_sessions(calendar).strftime("%Y-%m-%d"))
    if not verified:
        raise ValueError("已核验交易日历没有可用交易日。")
    prices = _load_benchmark(benchmark)["close"].dropna()
    indexed = dict(zip(prices.index.strftime("%Y-%m-%d"), prices))
    # The forward calendar starts in 2023. Earlier sessions use the dated
    # benchmark and the market-wide dates confirmed by the existing raw warehouse.
    historical = {str(row[0]) for row in connection.execute(
        "SELECT DISTINCT date FROM stock_daily_normalized WHERE date >= ? AND date <= ? AND date < ? AND has_trade_price=1",
        (start, end, verified[0]),
    )}
    historical.update(day for day in indexed if start <= day <= end and day < verified[0])
    days = sorted(historical.union(day for day in verified if start <= day <= end))
    if not days or days[-1] != end:
        raise ValueError(f"索引截止日 {end} 缺少已核验交易日历。")
    return [(day, indexed.get(day)) for day in days]


def _security_list(connection: sqlite3.Connection, roster: Path | None, end: str) -> list[dict]:
    names = pd.read_csv(roster, dtype=str, keep_default_na=False, encoding="utf-8-sig").set_index("stock") if roster else None
    securities = []
    for symbol, raw_name, exchange in connection.execute(
        "SELECT stock,name,exchange FROM securities WHERE raw_rows > 0 AND first_date <= ? ORDER BY stock", (end,),
    ):
        listed = names.loc[symbol] if names is not None and symbol in names.index else None
        name = (str(listed.get("stock_name", "")) if listed is not None else "") or raw_name or symbol
        board = str(listed.get("board", "")) if listed is not None else _known_board(symbol, exchange or "")
        securities.append({"symbol": symbol, "name": name, "exchange": exchange or "", "board": board})
    return securities


def _classify(dates: list[str], identity: dict, classification: pd.DataFrame | None) -> pd.DataFrame:
    anchors = pd.DataFrame({
        "stock": identity["symbol"], "date": pd.to_datetime(dates), "exchange": identity["exchange"],
    })
    return attach_point_in_time_classifications(
        anchors, classification, board_reference=pd.Series({identity["symbol"]: identity["board"]}),
    )


def _select(securities: list[dict], limit: int | None, through: str, classification: pd.DataFrame,
            include: list[str] | None) -> list[dict]:
    symbols = [item["symbol"] for item in securities]
    dates = pd.DataFrame({
        "stock": symbols, "date": pd.Timestamp(through), "exchange": [item["exchange"] for item in securities],
    })
    boards = pd.Series({item["symbol"]: item["board"] for item in securities})
    classifications = attach_point_in_time_classifications(dates, classification, board_reference=boards)
    includes = set(include or ())
    if includes.difference(symbols):
        raise ValueError(f"股票仓缺少指定证券：{sorted(includes.difference(symbols))}")
    if limit is not None and len(includes) > limit:
        raise ValueError("指定纳入的证券数超过试点数量。")
    selected: list[dict] = []
    pools: dict[str, deque] = {}
    for item, group in zip(securities, classifications["industry"], strict=True):
        item["industry"] = str(group)
        if item["symbol"] in includes:
            selected.append(item)
        else:
            pools.setdefault(str(group), deque()).append(item)
    if limit is None or limit >= len(securities):
        return securities
    while pools and len(selected) < limit:
        for key in sorted(pools, key=lambda key: (key == "unknown", key)):
            selected.append(pools[key].popleft())
            if not pools[key]:
                del pools[key]
            if len(selected) == limit:
                return selected
    return selected


def _source_bars(frame: pd.DataFrame, symbol: str, sessions: set[str], nontrading: set[str],
                 corporate_actions: set[str]) -> pd.DataFrame:
    volume = resolve_volume(frame, symbol, warehouse=True)
    if volume.empty:
        return pd.DataFrame(columns=("stock", *store.BAR_COLUMNS))
    days = volume["date"].dt.strftime("%Y-%m-%d")
    source = volume[[f"trade_{price}" for price in PRICES]].apply(pd.to_numeric, errors="coerce")
    source.columns = list(PRICES)
    valid_prices = np.isfinite(source).all(axis=1) & source.gt(0).all(axis=1)
    valid_prices &= source["high"].ge(source[["open", "close"]].max(axis=1))
    valid_prices &= source["low"].le(source[["open", "close"]].min(axis=1))
    valid = valid_prices & volume["has_trade_price"].eq(1) & ~days.isin(nontrading)
    source["stock"] = symbol
    source["date"] = days
    source["volume"] = volume["volume_shares"]
    source["has_trade_price"] = valid.astype(int)
    observed = valid & days.isin(sessions)
    observed_days = pd.Index(days[observed])
    positions = (observed_days.searchsorted(sorted(corporate_actions))
                 if corporate_actions else np.empty(0, dtype=int))
    changed_days = observed_days.take(positions[positions < len(observed_days)])
    source["corporate_action"] = days.isin(changed_days)
    return source.loc[days.isin(sessions)].reset_index(drop=True)


def _vector(values, encode_size: int | None = None) -> bytes:
    array = np.asarray(values, dtype="<f4")
    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
        raise ValueError("证据向量不是有限的一维数组。")
    if encode_size is not None and array.size != encode_size:
        raise ValueError("证据向量维数不匹配。")
    return array.tobytes()


def _stage_database(stage: Path, target: Path, key: str) -> sqlite3.Connection:
    if stage.exists() and stage.stat().st_size:
        with closing(sqlite3.connect(stage)) as connection:
            if connection.execute("PRAGMA application_id").fetchone()[0] != store.APPLICATION_ID:
                raise ValueError("构建暂存路径已被其他文件占用。")
            marker = connection.execute("SELECT build_key FROM staging WHERE id=1").fetchone()
        if marker is not None and marker[0] == key:
            return sqlite3.connect(stage)
        stage.unlink()
    if target.exists():
        with store.open_index(target):
            pass
        shutil.copyfile(target, stage)
    connection = sqlite3.connect(stage)
    try:
        if not target.exists():
            connection.executescript(
                f"PRAGMA application_id={store.APPLICATION_ID}; PRAGMA user_version={store.SCHEMA_VERSION}; " + SCHEMA,
            )
        connection.execute("DELETE FROM checkpoint")
        connection.execute("INSERT OR REPLACE INTO staging VALUES (1,?)", (key,))
        connection.commit()
        return connection
    except BaseException:
        connection.close()
        raise


def _prepare_symbol(job: tuple, *, dates: list[str], session_set: set[str], benchmark: dict,
                    start: str, end: str, stride: int, incremental_from: str | None) -> tuple:
    from .evidence_features import build_symbol_cases
    from .evidence_text import TEXT_DIMENSION, encode_text

    identity, frame, nontrading, corporate_actions, classifications, previous = job
    symbol = identity["symbol"]
    bars = _source_bars(frame, symbol, session_set, nontrading, corporate_actions)
    packed = store._pack_bars(bars)
    append_only = bool(
        previous and incremental_from and len(bars) >= previous[0]
        and store._pack_bars(bars.iloc[:previous[0]]) == previous[1]
    )
    floor = incremental_from if append_only else start
    records = build_symbol_cases(bars, dates, benchmark, start=floor, end=end, stride=stride) if not bars.empty else []
    industries = {}
    if records:
        anchors = sorted({record["end"] for record in records})
        classified = _classify(anchors, identity, classifications)
        industries = dict(zip(anchors, zip(classified["industry"], classified["classification_version"])))
    rows = [
        (*[row[key] for key in ("symbol", "window", "start", "end")], _vector(row["vector"]),
         _vector(encode_text(row["summary"], row["tags"]), TEXT_DIMENSION), store._encoded(row["tags"]), row["summary"],
         store._encoded(row["structure"]), store._encoded(row["outcomes"]), *industries[row["end"]])
        for row in records
    ]
    return symbol, identity, len(bars), packed, incremental_from if append_only else None, rows


def _write_symbol(connection: sqlite3.Connection, prepared: tuple) -> None:
    symbol, identity, bar_count, packed, replace_from, rows = prepared
    if replace_from:
        connection.execute("DELETE FROM cases WHERE symbol=? AND end>=?", (symbol, replace_from))
    else:
        connection.execute("DELETE FROM cases WHERE symbol=?", (symbol,))
    connection.executemany(
        """INSERT INTO cases (symbol,window,start,end,vector,text_vector,tags,summary,structure,outcomes,
            industry,classification_version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        rows,
    )
    connection.execute("INSERT OR REPLACE INTO symbol_meta VALUES (?,?,?,?,?)",
                       tuple(identity[column] for column in STOCK_COLUMNS))
    connection.execute("INSERT OR REPLACE INTO symbol_inputs VALUES (?,?,?)", (symbol, bar_count, packed))
    connection.execute("INSERT INTO checkpoint VALUES (?)", (symbol,))


def _incremental_floor(previous: dict, compatibility: dict, dates: list[str], sessions: list[tuple],
                       retained: list[tuple], begin: str) -> str | None:
    if previous.get("compatibility") != compatibility or retained != sessions[:len(retained)] or not retained:
        return None
    return max(begin, dates[max(0, len(retained) - 21)])


def _revision(path: Path, connection: sqlite3.Connection, end: str) -> dict:
    def stat(file: Path) -> list[int] | None:
        if not file.exists():
            return None
        info = file.stat()
        return [info.st_size, info.st_mtime_ns]

    row = connection.execute(
        "SELECT update_id,finished_at FROM data_update_runs WHERE end_date<=? ORDER BY finished_at DESC LIMIT 1",
        (end,),
    ).fetchone()
    return {"path": str(path), "update_id": row[0] if row else None, "updated_at": row[1] if row else None,
            "snapshot_file": stat(path), "snapshot_wal": stat(Path(f"{path}-wal"))}


def build(*, output: str | Path | None = None, start: str | None = None, end: str | None = None,
          limit: int | None = None, stride: int = 5, benchmark_path: str | Path | None = None,
          classification_path: str | Path | None = None, roster_path: str | Path | None = None,
          calendar_path: str | Path | None = None, corporate_actions_path: str | Path | None = None,
          cohort: list[str] | None = None, include_symbol: list[str] | None = None, workers: int = 1) -> dict:
    """Publish a validated index generation; resume only an identical source snapshot."""
    _iso(start)
    _iso(end)
    if not 1 <= workers <= 32:
        raise ValueError("构建并发进程数必须在 1 至 32 之间。")
    if stride < 1 or limit is not None and limit < 1:
        raise ValueError("股票试点数量和窗口抽样间隔必须是正整数。")
    raw = raw_db_path().resolve(strict=True)
    target = (Path(output) if output is not None else store.index_path()).resolve()
    if target == raw:
        raise ValueError("索引输出必须独立于行情仓。")
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = target.with_suffix(target.suffix + ".staging")
    benchmark_file = _files(benchmark_path, raw.parent / "external_market" / "csi300.parquet", required=True)
    calendar_file = _files(calendar_path, _calendar_path(), required=True)
    classification_file = _files(classification_path, SOURCE_ROOT / "industries" / "capco-industries.csv")
    roster_file = _files(roster_path, SOURCE_ROOT / "roster.csv")
    actions_file = _files(corporate_actions_path, SOURCE_ROOT / "hfq-market" / "verified_market_hfq.parquet")
    status_file = SOURCE_ROOT / "verified_nontrading_evidence.csv"
    input_files = {"benchmark_path": benchmark_file, "calendar_path": calendar_file, "roster_path": roster_file,
                   "classification_path": classification_file, "corporate_actions_path": actions_file}
    source_files = {
        "nontrading": status_file if status_file.is_file() else None,
        **{f"volume_reference_{i}": path for i, path in enumerate(REFERENCES) if path.is_file()},
        **input_files,
    }
    fingerprints = {name: {"path": str(path), "sha256": _fingerprint(path)}
                    for name, path in source_files.items() if path}
    code_path = Path(__file__).parent
    algorithms = {name: _fingerprint(code_path / name) for name in (
        "evidence_features.py", "evidence_text.py", "expert_structure_features.py", "stock_chart_volume.py",
        "evidence_build.py", "evidence_store.py", "data.py",
    )}
    history = load_classification_history(classification_file) if classification_file else pd.DataFrame()
    histories = {symbol: frame for symbol, frame in history.groupby("stock", sort=False)} if len(history) else {}
    with _lock(target.with_suffix(target.suffix + ".lock")), closing(sqlite3.connect(f"{raw.as_uri()}?mode=ro", uri=True)) as source:
        source.execute("BEGIN")
        first, latest = source.execute("SELECT MIN(first_date),MAX(last_date) FROM securities WHERE raw_rows>0").fetchone()
        if not first or not latest or end is not None and end > latest:
            raise ValueError(f"行情仓没有已请求的截止日 {end}，最新数据为 {latest}。")
        cutoff = end or latest
        earliest = start or first
        if earliest > cutoff:
            raise ValueError("索引起点必须早于或等于截止日。")
        sessions = _sessions(source, calendar_file, benchmark_file, first, cutoff)
        dates = [day for day, _ in sessions]
        benchmark = {day: close for day, close in sessions if close is not None}
        actions, actions_coverage = _corporate_actions(actions_file, cutoff)
        tickers = _security_list(source, roster_file, cutoff)
        if cohort is not None:
            cohort_set = set(cohort)
            tickers = [record for record in tickers if record["symbol"] in cohort_set]
        tickers = _select(tickers, limit, cutoff, history, include_symbol) if tickers else []
        if not tickers:
            raise ValueError("证据库范围没有可索引的证券。")
        selected = sorted(record["symbol"] for record in tickers)
        nontrading = _status_evidence(
            [status_file] if status_file.is_file() else [], selected, pd.to_datetime(dates),
        )
        pauses = {str(symbol): set(frame["date"].dt.strftime("%Y-%m-%d"))
                  for symbol, frame in nontrading.groupby("stock", sort=False)}
        raw_revision = _revision(raw, source, cutoff)
        config = {"start": earliest, "limit": limit, "stride": stride, "cohort": selected if limit is not None else cohort,
                  **{name: str(path) if path is not None else None for name, path in input_files.items()}}
        compatibility = {"start": earliest, "stride": stride, "raw": str(raw), "algorithms": algorithms}
        build_key = stable_hash([config, cutoff, raw_revision, fingerprints, compatibility, selected])
        published = store.status(target)
        if published.get("revision") == build_key:
            return published
        context = create_run_context(task="research-evidence-index", as_of_date=cutoff, config=config, data_version=build_key)
        with closing(_stage_database(stage, target, build_key)) as connection:
            old = connection.execute("SELECT payload FROM manifest WHERE id=1").fetchone()
            previous = json.loads(old[0]) if old else {}
            retained = connection.execute("SELECT date,benchmark_close FROM sessions ORDER BY date").fetchall()
            incremental = _incremental_floor(previous, compatibility, dates, sessions, retained, earliest)
            if previous.get("source", {}).get("files", {}).get("classification_path") != fingerprints.get("classification_path"):
                incremental = None
            checkpoint = {row[0] for row in connection.execute("SELECT symbol FROM checkpoint")}
            remaining = [item for item in tickers if item["symbol"] not in checkpoint]
            prepare = partial(
                _prepare_symbol, dates=dates, session_set=set(dates), benchmark=benchmark,
                start=earliest, end=cutoff, stride=stride, incremental_from=incremental,
            )
            pool_context = ProcessPoolExecutor(max_workers=workers) if workers > 1 and remaining else nullcontext()
            batch_size = max(16, workers * 4)
            with pool_context as pool:
                for base in range(0, len(remaining), batch_size):
                    batch = remaining[base:base + batch_size]
                    frame = _read_bars(source, [record["symbol"] for record in batch], first, cutoff)
                    empty = frame.iloc[:0]
                    grouped = {symbol: rows for symbol, rows in frame.groupby("stock", sort=False)}
                    jobs = []
                    for record in batch:
                        symbol = record["symbol"]
                        previous = connection.execute(
                            "SELECT bar_count,bars FROM symbol_inputs WHERE symbol=?", (symbol,),
                        ).fetchone() if incremental else None
                        jobs.append((record, grouped.get(symbol, empty), pauses.get(symbol, set()),
                                     actions.get(symbol, set()), histories.get(symbol), previous))
                    ready = pool.map(prepare, jobs, chunksize=1) if pool else map(prepare, jobs)
                    with connection:
                        for result in ready:
                            _write_symbol(connection, result)
                    if (base // batch_size + 1) % 4 == 0:
                        LOG.info("证据索引进度 %d / %d",
                                 min(base + batch_size, len(remaining)) + len(checkpoint), len(tickers))
            with connection:
                indexed = {row[0] for row in connection.execute("SELECT symbol FROM symbol_meta")}
                for symbol in sorted(indexed.difference(selected)):
                    for table in ("cases", "symbol_inputs", "symbol_meta"):
                        connection.execute(f"DELETE FROM {table} WHERE symbol=?", (symbol,))
                count, symbols, from_date, through = connection.execute(
                    "SELECT COUNT(*),COUNT(DISTINCT symbol),MIN(end),MAX(end) FROM cases",
                ).fetchone()
                if not count:
                    raise ValueError("当前范围未产生任何可检索窗口。")
                coverage = {
                    "requested_symbols": len(tickers), "symbols_without_cases": len(tickers) - symbols,
                    "candidate_first_date": from_date, "candidate_latest_date": through,
                    "market_sessions": len(sessions), "benchmark_missing_sessions": len(sessions) - len(benchmark),
                    "corporate_actions": actions_coverage,
                }
                manifest = {
                    "status": "ready", "version": store.SCHEMA_VERSION, "run_id": context.run_id,
                    "revision": build_key, "start": earliest, "latest_date": cutoff, "symbols": symbols, "cases": count,
                    "price_basis": "unadjusted", "build_config": {**config, "workers": workers},
                    "retrieval_index": store.RETRIEVAL_INDEX,
                    "compatibility": compatibility,
                    "source": {"raw": raw_revision, "files": fingerprints, "benchmark": "000300.SH",
                               "historical_data_policy": "current_raw_revision_reconstructed_backfill",
                               "calendar_policy": "verified_calendar_with_earlier_warehouse_benchmark_sessions",
                               "volume_unit": "verified_shares", "corporate_action_policy": "flag_verified_factor_changes"},
                    "coverage": coverage,
                }
                connection.execute("DELETE FROM sessions")
                connection.executemany("INSERT INTO sessions VALUES (?,?)", sessions)
                _add_retrieval_index(connection)
                connection.execute("INSERT OR REPLACE INTO manifest VALUES (1,?)", (store._encoded(manifest),))
            _check_integrity(connection)
        for name, fingerprint in fingerprints.items():
            if _fingerprint(Path(fingerprint["path"])) != fingerprint["sha256"]:
                raise RuntimeError(f"索引构建期间来源发生变化：{name}。请按新版本重试。")
        _publish(stage, target)
        context.write_metadata({"research_evidence": manifest, "output": str(target)})
        return manifest


def optimize(*, source: str | Path | None = None, output: str | Path | None = None) -> dict:
    """Add the ranking index to a private copy, preserving the original cases."""
    origin = (Path(source) if source is not None else store.index_path()).resolve(strict=True)
    target = (Path(output) if output is not None else origin).resolve()
    stage = target.with_suffix(target.suffix + ".indexing")
    target.parent.mkdir(parents=True, exist_ok=True)
    with _lock(target.with_suffix(target.suffix + ".lock")):
        with store.open_index(origin) as connection:
            original = store.read_manifest(connection)
        if target.exists():
            with store.open_index(target) as connection:
                current = store.read_manifest(connection)
                if current["latest_date"] > original["latest_date"]:
                    raise ValueError("已有索引日期更新，请使用独立优化输出路径。")
                indexed = connection.execute(
                    "SELECT 1 FROM sqlite_schema WHERE type='index' AND name=?", (store.RETRIEVAL_INDEX,),
                ).fetchone()
                if indexed and current["revision"] == original["revision"]:
                    return current
        if stage.exists():
            with store.open_index(stage):
                pass
        LOG.info("复制已发布证据索引以构建覆盖索引")
        shutil.copyfile(origin, stage)
        with closing(sqlite3.connect(stage)) as connection:
            manifest = store.read_manifest(connection)
            config = {"source": str(origin), "parent_run_id": manifest["run_id"],
                      "retrieval_index": store.RETRIEVAL_INDEX}
            context = create_run_context(task="research-evidence-optimize", as_of_date=manifest["latest_date"],
                                         config=config, data_version=manifest["revision"])
            manifest["retrieval_index"] = store.RETRIEVAL_INDEX
            manifest["optimization"] = {"run_id": context.run_id, **config}
            LOG.info("构建向量检索覆盖索引")
            with connection:
                _add_retrieval_index(connection)
                connection.execute("UPDATE manifest SET payload=? WHERE id=1", (store._encoded(manifest),))
            LOG.info("检查已优化索引的完整性")
            _check_integrity(connection)
        context.write_metadata({"research_evidence": manifest, "output": str(target)})
        _publish(stage, target)
        return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="建立、追加并发布 KHQuant 日线结构证据索引")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("build")
    for option in ("output", "start", "end", "benchmark-path", "classification-path", "roster-path",
                   "calendar-path", "corporate-actions-path"):
        command.add_argument(f"--{option}")
    command.add_argument("--limit", type=int)
    command.add_argument("--symbol", action="append", dest="cohort", help="仅索引指定证券，可重复")
    command.add_argument("--include-symbol", action="append", help="保证指定证券纳入试点，可重复")
    command.add_argument("--stride", type=int, default=5)
    command.add_argument("--workers", type=int, default=1)
    command = commands.add_parser("optimize")
    command.add_argument("--source", help="已发布索引，默认使用当前索引")
    command.add_argument("--output", help="优化副本目标，默认原子替换源索引")
    args = vars(parser.parse_args())
    action = build if args.pop("command") == "build" else optimize
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(action(**args), ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
