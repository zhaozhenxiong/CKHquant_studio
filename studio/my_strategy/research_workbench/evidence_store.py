"""Read the versioned research evidence index without touching the market warehouse."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import date
import json
import os
from pathlib import Path
import sqlite3
import zlib

import pandas as pd

from my_strategy.core.paths import PROCESSED_DATA_ROOT, project_path


APPLICATION_ID = 0x4B485245  # KHRE
SCHEMA_VERSION = 1
RETRIEVAL_INDEX = "cases_retrieval_cover"
BAR_COLUMNS = ("date", "open", "high", "low", "close", "volume", "has_trade_price", "corporate_action")


def index_path() -> Path:
    """Return the configured path to the published, read-only evidence database."""
    return project_path(os.environ.get("KHQUANT_EVIDENCE_DB", str(PROCESSED_DATA_ROOT / "research_evidence.sqlite")))


def _encoded(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _pack_bars(bars: pd.DataFrame) -> bytes:
    return zlib.compress(bars.loc[:, BAR_COLUMNS].to_json(orient="values", double_precision=15).encode(), level=1)


def _unpack_bars(payload: bytes, symbol: str) -> pd.DataFrame:
    bars = pd.DataFrame(json.loads(zlib.decompress(payload)), columns=BAR_COLUMNS)
    bars.insert(0, "stock", symbol)
    return bars


@contextmanager
def open_index(path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open one immutable generation; a refresh publishes a separate generation."""
    target = (Path(path) if path is not None else index_path()).resolve(strict=True)
    with closing(sqlite3.connect(f"{target.as_uri()}?mode=ro&immutable=1", uri=True)) as connection:
        if connection.execute("PRAGMA application_id").fetchone()[0] != APPLICATION_ID:
            raise ValueError("该文件不是 KHQuant 结构证据索引。")
        if connection.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
            raise ValueError("结构证据索引架构版本不匹配。")
        connection.row_factory = sqlite3.Row
        yield connection


def read_manifest(connection: sqlite3.Connection) -> dict:
    """Return the manifest from the caller's open index generation."""
    row = connection.execute("SELECT payload FROM manifest WHERE id = 1").fetchone()
    if row is None:
        raise ValueError("结构证据索引缺少发布清单。")
    return json.loads(row[0])


def status(path: str | Path | None = None) -> dict:
    """Return one published manifest or an explicit unavailable state."""
    try:
        with open_index(path) as connection:
            return read_manifest(connection)
    except FileNotFoundError:
        return {"status": "unavailable", "latest_date": None, "symbols": 0, "cases": 0}
    except (OSError, sqlite3.Error, ValueError) as error:
        return {"status": "unavailable", "latest_date": None, "symbols": 0, "cases": 0, "error": str(error)}


def load_query_case(
    symbol: str, as_of: str, window: int, *, path: str | Path | None = None,
    connection: sqlite3.Connection | None = None,
) -> dict | None:
    """Calculate an exact-session query from a frozen input, even between index anchors."""
    from .evidence_features import build_symbol_cases

    if date.fromisoformat(as_of).isoformat() != as_of or window not in (20, 60, 120):
        raise ValueError("结构证据查询需要 YYYY-MM-DD 日期和 20/60/120 日窗口。")
    if connection is None:
        with open_index(path) as current:
            return load_query_case(symbol, as_of, window, connection=current)
    config = read_manifest(connection)
    if as_of > config["latest_date"]:
        return None
    source = connection.execute(
        "SELECT bars FROM symbol_inputs WHERE symbol = ?", (symbol,),
    ).fetchone()
    if source is None:
        return None
    bars = _unpack_bars(source[0], symbol)
    sessions = [
        row[0] for row in connection.execute("SELECT date FROM sessions WHERE date <= ? ORDER BY date", (as_of,))
    ]
    cases = build_symbol_cases(
        bars.loc[bars["date"].le(as_of)], sessions, {}, anchor=as_of,
    )
    return next((case for case in cases if case["window"] == window), None)


def refresh(end: str, *, path: str | Path | None = None) -> dict:
    """Rebuild the existing scope after the upstream market update passes validation."""
    from .evidence_build import build

    target = Path(path) if path is not None else index_path()
    current = status(target)
    if current["status"] != "ready" or end < current["latest_date"]:
        return current
    return build(output=target, end=end, **current["build_config"])


if __name__ == "__main__":
    from .evidence_build import main

    raise SystemExit(main())
