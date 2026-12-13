"""Point-in-time similarity retrieval and structured evidence for the workbench."""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from heapq import heappush, heapreplace
import json
import logging
import re
import sqlite3
from typing import Any
from urllib.parse import parse_qs, urlencode

import numpy as np

from . import evidence_store
from .evidence_text import TEXT_DIMENSION, TEXT_VERSION, encode_text

LOGGER = logging.getLogger(__name__)
WINDOWS = (20, 60, 120)
HORIZONS = ("5", "10", "20")
MODES = ("mixed", "numeric", "events", "baseline")
SOURCE = "research_evidence_v1"
PREFIX = "/api/research-evidence/"
SYMBOL = re.compile(r"[0-9]{6}\.(?:SH|SZ|BJ)")
DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
LARGE_SAMPLE = 30
MIN_OUTCOMES = 10
MAX_CASES_PER_ANCHOR = 3
SHORTLIST = 512


def _day(value: str) -> str:
    if not DATE.fullmatch(value):
        raise ValueError("日期格式应为 YYYY-MM-DD。")
    return date.fromisoformat(value).isoformat()


def _symbol(value: str) -> str:
    code = value.strip().upper()
    if not SYMBOL.fullmatch(code):
        raise ValueError("股票代码应包含交易所后缀，例如 002650.SZ。")
    return code


def _bounded_int(value: str, label: str, minimum: int, maximum: int) -> int:
    if not value.isascii() or not value.isdecimal() or len(value) > 3:
        raise ValueError(f"{label}应为整数。")
    number = int(value)
    if not minimum <= number <= maximum:
        raise ValueError(f"{label}应介于 {minimum} 和 {maximum}。")
    return number


def _window(value: str) -> int:
    window = _bounded_int(value, "观察窗口", min(WINDOWS), max(WINDOWS))
    if window not in WINDOWS:
        raise ValueError("观察窗口应为 20、60 或 120。")
    return window


def _query_string(query: str, allowed: set[str]) -> dict[str, str]:
    groups = parse_qs(query, keep_blank_values=True, max_num_fields=10)
    if set(groups) - allowed or any(len(group) != 1 for group in groups.values()):
        raise ValueError("查询参数不存在或重复。")
    return {key: group[0] for key, group in groups.items()}


def _similarities(rows: list[sqlite3.Row], query: dict, mode: str, text: np.ndarray) -> np.ndarray:
    if mode == "baseline":
        # Deterministic spread across dates and symbols, independent of prices and outcomes.
        days = np.asarray([date.fromisoformat(row["end"]).toordinal() for row in rows], dtype=np.int64)
        codes = np.asarray([int(row["symbol"][:6]) for row in rows], dtype=np.int64)
        return ((days * 83492791) ^ (codes * 73856093)) % 104729 / 104729
    if mode == "events":
        wanted = set(query["tags"])
        included = [set(json.loads(row["tags"])) for row in rows]
        return np.asarray([len(wanted & tags) / max(len(wanted | tags), 1) for tags in included])

    vector = np.asarray(query["vector"], dtype="<f4")
    matrix = np.frombuffer(b"".join(row["vector"] for row in rows), dtype="<f4").reshape(len(rows), len(vector))
    norm = np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector)
    numeric = np.divide(np.sum(matrix * vector, axis=1), norm, out=np.zeros(len(rows), dtype=np.float32), where=norm > 0)
    numeric = np.clip(numeric, -1.0, 1.0)
    if mode == "numeric" or not np.any(text):
        return numeric
    documents = np.frombuffer(b"".join(row["text_vector"] for row in rows), dtype="<f4").reshape(-1, TEXT_DIMENSION)
    lexical = np.clip(np.sum(documents * text, axis=1), -1.0, 1.0)
    return 0.75 * numeric + 0.25 * lexical


def _rank(connection: sqlite3.Connection, query: dict, mode: str, words: str, scope: str, industry: str) -> list[tuple]:
    symbol, window, anchor = query["symbol"], query["window"], query["end"]
    filters = ['c.window=?', 'c."end"<?', '(c.symbol<>? OR c."end"<?)']
    args: list[Any] = [window, anchor, symbol, query["start"]]
    if scope == "stock":
        filters.append("c.symbol=?")
        args.append(symbol)
    if industry:
        filters.append("c.industry=?")
        args.append(industry)
    text = encode_text(words) if words else encode_text("", query["tags"])
    columns = {
        "baseline": "", "events": ",c.tags", "numeric": ",c.vector",
        "mixed": ",c.vector,c.text_vector" if np.any(text) else ",c.vector",
    }[mode]
    use_cover = scope == "market" and connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='index' AND name='cases_retrieval_cover'",
    ).fetchone() is not None
    table = "cases c INDEXED BY cases_retrieval_cover" if use_cover else "cases c"
    cursor = connection.execute(
        'SELECT c.symbol,c."start",c."end"' + columns + f" FROM {table}"
        + " WHERE " + " AND ".join(filters), args,
    )
    best: list[tuple] = []
    while rows := cursor.fetchmany(8192):
        scores = _similarities(rows, query, mode, text)
        eligible = np.flatnonzero(np.isfinite(scores) & (scores > 0 if mode == "events" else True))
        if len(eligible) > SHORTLIST:
            # Preserve the deterministic date/code tie-break at the truncation boundary.
            threshold = np.partition(scores[eligible], len(eligible) - SHORTLIST)[-SHORTLIST]
            eligible = eligible[scores[eligible] >= threshold]
        for index in eligible:
            row = rows[index]
            candidate = (float(scores[index]), row["end"], row["symbol"], row["start"])
            if len(best) < SHORTLIST:
                heappush(best, candidate)
            elif candidate > best[0]:
                heapreplace(best, candidate)
    return sorted(best, reverse=True)


def _stats(samples: dict[str, list[dict]]) -> dict:
    results = {}
    for horizon in HORIZONS:
        cases = samples.get(horizon, [])
        observations = [case["outcomes"][horizon] for case in cases]
        returns = [item["return"] for item in observations]
        relative = [item["relative_return"] for item in observations if item["relative_return"] is not None]
        drawdown = [item["max_drawdown"] for item in observations]
        count = len(observations)
        results[horizon] = {
            "n": count, "relative_n": len(relative), "sufficient": count >= MIN_OUTCOMES,
            "distinct_anchor_dates": len({case["end"] for case in cases}),
            "distinct_symbols": len({case["symbol"] for case in cases}),
            "positive_fraction": sum(result > 0 for result in returns) / count if count else None,
            "median_return": float(np.median(returns)) if count else None,
            "p25_return": float(np.quantile(returns, 0.25)) if count else None,
            "p75_return": float(np.quantile(returns, 0.75)) if count else None,
            "median_relative_return": float(np.median(relative)) if relative else None,
            "median_max_drawdown": float(np.median(drawdown)) if count else None,
        }
    return results


def _evidence(row: sqlite3.Row, cutoff: str, score: float | None = None, *, revision: str = "") -> dict:
    args = {"symbol": row["symbol"], "window": row["window"], "end": row["end"], "as_of": cutoff}
    if revision:
        args["revision"] = revision
    outcomes = json.loads(row["outcomes"])
    return {
        "id": f'{row["symbol"]}:{row["window"]}:{row["end"]}',
        "symbol": row["symbol"], "name": row["name"], "industry": row["industry"],
        "window": row["window"], "start": row["start"], "end": row["end"],
        "summary": row["summary"], "tags": json.loads(row["tags"]), "structure": json.loads(row["structure"]),
        "score": round(max(0.0, min(score, 1.0)), 6) if score is not None else None,
        "outcomes": {key: value for key, value in outcomes.items() if value["date"] <= cutoff},
        "evidence_url": PREFIX + "case?" + urlencode(args),
        "chart_url": "/api/stock-chart/view?" + urlencode(
            {"symbol": row["symbol"], "start": row["start"], "end": row["end"]},
        ),
    }


def _row(connection: sqlite3.Connection, symbol: str, window: int, end: str) -> sqlite3.Row | None:
    return connection.execute(
        'SELECT c.symbol,c.window,c."start",c."end",c.tags,c.summary,c.structure,c.outcomes,m.name,c.industry '
        'FROM cases c LEFT JOIN symbol_meta m ON m.symbol=c.symbol WHERE c.symbol=? AND c.window=? AND c."end"=?',
        (symbol, window, end),
    ).fetchone()


def _select(connection: sqlite3.Connection, query: dict, mode: str, words: str,
            scope: str, industry: str, cutoff: str, limit: int,
            revision: str) -> tuple[list[dict], dict[str, list[dict]]]:
    ranked = _rank(connection, query, mode, words, scope, industry)
    accepted: dict[str, list[tuple[str, str]]] = defaultdict(list)
    samples: dict[str, list[dict]] = {horizon: [] for horizon in HORIZONS}
    date_counts = {horizon: defaultdict(int) for horizon in HORIZONS}
    results = []
    for score, end, symbol, start in ranked:
        if any(start <= seen_end and end >= seen_start for seen_start, seen_end in accepted[symbol]):
            continue
        row = _row(connection, symbol, query["window"], end)
        if row is None:
            continue
        case = _evidence(row, cutoff, score, revision=revision)
        accepted[symbol].append((start, end))
        if len(results) < limit:
            results.append(case)
        for horizon in case["outcomes"].keys() & samples.keys():
            if len(samples[horizon]) < LARGE_SAMPLE and date_counts[horizon][end] < MAX_CASES_PER_ANCHOR:
                samples[horizon].append(case)
                date_counts[horizon][end] += 1
        if len(results) == limit and all(len(sample) == LARGE_SAMPLE for sample in samples.values()):
            break
    return results, samples


def search(symbol: str, *, as_of: str | None = None, window: int = 60, words: str = "",
           limit: int = 8, mode: str = "mixed", scope: str = "market", industry: str = "",
           path=None) -> dict:
    """Find prior cases and summarize only outcomes known by the requested close."""
    try:
        with evidence_store.open_index(path) as connection:
            index = evidence_store.read_manifest(connection)
            as_of = as_of or index["latest_date"]
            empty = {
                "schema": SOURCE, "status": "insufficient", "index": index,
                "query": {"symbol": symbol, "as_of": as_of, "window": window},
                "cases": [], "statistics": _stats({}), "counterexamples": [], "minimum_samples": MIN_OUTCOMES,
            }
            if as_of > index["latest_date"]:
                return {**empty, "message": "该日期晚于已发布索引截点。"}
            cutoff = as_of
            query = evidence_store.load_query_case(symbol, cutoff, window, connection=connection)
            if query is None:
                return {**empty, "message": "该股票或日期没有足够的已索引闭合日线。"}
            cases, samples = _select(
                connection, query, mode, words, scope, industry, cutoff, limit, index.get("revision", ""),
            )
    except FileNotFoundError:
        return {"schema": SOURCE, "status": "unavailable", "index": evidence_store.status(path),
                "message": "结构证据索引待构建。"}
    stats = _stats(samples)
    failed_by_id = {
        case["id"]: case for horizon, cases_at_horizon in samples.items()
        for case in cases_at_horizon if case["outcomes"][horizon]["return"] < 0
    }
    failures = sorted(failed_by_id.values(), key=lambda case: (-case["score"], case["id"]))
    return {
        **empty, "status": "ready" if cases else "insufficient",
        "query": {"symbol": symbol, "as_of": as_of, "anchor": query["end"], "window": window,
                  "start": query["start"], "summary": query["summary"], "tags": query["tags"],
                  "structure": query["structure"], "effective_cutoff": cutoff, "mode": mode, "scope": scope,
                  "industry": industry, "text_query": words},
        "cases": cases, "statistics": stats, "counterexamples": failures[:3],
        "assessment": "historical_comparison" if all(item["sufficient"] for item in stats.values()) else "limited_sample",
        "sample_size": max(len(sample) for sample in samples.values()), "sample_limit": LARGE_SAMPLE, "text_version": TEXT_VERSION,
        "message": "相似案例的已观察后续表现。盘后研究按索引的价格口径计算历史收益与回撤。",
    }


def handle_get(handler: Any, path: str, query: str) -> bool:
    if not path.startswith(PREFIX):
        return False
    route = path.removeprefix(PREFIX)
    try:
        if route == "status":
            _query_string(query, set())
            handler._json(200, evidence_store.status())
        elif route == "search":
            params = _query_string(query, {"symbol", "as_of", "window", "q", "limit", "mode", "scope", "industry"})
            mode, scope = params.get("mode", "mixed"), params.get("scope", "market")
            if mode not in MODES or scope not in {"market", "stock"}:
                raise ValueError("检索方式或股票范围无效。")
            words, industry = params.get("q", "").strip(), params.get("industry", "").strip()
            if len(words) > 200 or len(industry) > 80:
                raise ValueError("检索文本过长。")
            handler._json(200, search(
                _symbol(params.get("symbol", "")), as_of=_day(params["as_of"]) if params.get("as_of") else None,
                window=_window(params.get("window", "60")), words=words,
                limit=_bounded_int(params.get("limit", "8"), "结果数量", 1, 20),
                mode=mode, scope=scope, industry=industry,
            ))
        elif route == "case":
            params = _query_string(query, {"symbol", "window", "end", "as_of", "revision"})
            symbol = _symbol(params.get("symbol", ""))
            window, end = _window(params.get("window", "")), _day(params.get("end", ""))
            as_of = _day(params.get("as_of", ""))
            with evidence_store.open_index() as connection:
                index = evidence_store.read_manifest(connection)
                if params.get("revision") and params["revision"] != index["revision"]:
                    handler._json(409, {"code": "evidence_revision_changed", "message": "索引版本已更新，请重新检索。"})
                    return True
                cutoff = min(as_of, index["latest_date"])
                row = _row(connection, symbol, window, end) if end <= cutoff else None
            if row is None:
                handler._json(404, {"code": "case_unavailable", "message": "该截点没有此历史案例。"})
            else:
                handler._json(200, {"schema": SOURCE, "case": _evidence(row, cutoff, revision=index.get("revision", "")), "index": index})
        else:
            handler._json(404, {"code": "unknown_route", "message": "没有此结构证据接口。"})
    except ValueError as error:
        handler._json(400, {"code": "invalid_query", "message": str(error)})
    except (OSError, sqlite3.Error) as error:
        LOGGER.warning("Research evidence index unavailable: %s", error)
        handler._json(503, {"code": "index_unavailable", "message": "暂时无法读取结构证据索引。"})
    return True
