"""Explicit static-name research scenario for new full-pool replays."""

from __future__ import annotations

from collections import Counter
from datetime import date
from hashlib import file_digest
from pathlib import Path
import re

import pandas as pd

from my_strategy.core.run_context import stable_hash


MODE = "archive_non_st_v1"
_REASONS = {"st_name", "delisting_name", "missing_name"}
_SHA = re.compile(r"[0-9a-f]{64}")


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def name_exclusion(name) -> str | None:
    if name is None or pd.isna(name) or not str(name).strip():
        return "missing_name"
    normalized = str(name).strip().upper()
    if "ST" in normalized:
        return "st_name"
    if "退" in normalized:
        return "delisting_name"
    return None


def _iso(value) -> str:
    text = str(value or "")
    if date.fromisoformat(text).isoformat() != text:
        raise ValueError("静态名称名录截止日无效。")
    return text


def build(report: dict, config: dict, roster: pd.DataFrame, mode: str | None) -> dict | None:
    if mode is None:
        return None
    if mode != MODE:
        raise ValueError("静态名称筛选模式无效。")
    pool = config.get("model_spec", {}).get("pool") or report.get("input_coverage", {}).get("pool")
    if pool != "full":
        raise ValueError("静态名称筛选仅支持全池研究候选。")
    coverage = report.get("input_coverage", {})
    identity = coverage.get("input_identity", {})
    reference = identity.get("inputs", {}).get("roster", {})
    if not isinstance(reference, dict) or not isinstance(reference.get("path"), str):
        raise ValueError("封存研究缺少可核验的名录。")
    path = Path(reference["path"])
    expected = reference.get("sha256")
    if (not path.is_absolute() or not isinstance(expected, str) or not _SHA.fullmatch(expected)
            or not path.is_file() or _sha(path) != expected):
        raise ValueError("封存名录缺失或哈希不一致，不能执行静态名称筛选。")
    names = pd.read_csv(path, usecols=["stock", "stock_name"], dtype=str)
    if names["stock"].isna().any() or names["stock"].duplicated().any():
        raise ValueError("封存名录的股票代码无效或重复。")
    names = dict(zip(names["stock"], names["stock_name"], strict=True))
    excluded = []
    for stock in sorted(str(item) for item in roster.index):
        name = names.get(stock)
        reason = name_exclusion(name)
        if reason:
            excluded.append({"stock": stock, "stock_name": "" if name is None or pd.isna(name) else str(name).strip(),
                             "reason": reason})
    original = len(roster)
    counts = dict(sorted(Counter(row["reason"] for row in excluded).items()))
    return {
        "mode": MODE,
        "input_cutoff": _iso(coverage.get("input_cutoff")),
        "roster_sha256": expected,
        "filter_code_sha256": _sha(Path(__file__)),
        "point_in_time_verified": False,
        "original_count": original,
        "retained_count": original - len(excluded),
        "excluded_count": len(excluded),
        "reason_counts": counts,
        "excluded": excluded,
        "excluded_sha256": stable_hash(excluded),
    }


def excluded_symbols(source: dict) -> set[str]:
    details = source.get("static_name_filter")
    if details is None:
        return set()
    if not isinstance(details, dict) or details.get("mode") != MODE \
            or details.get("point_in_time_verified") is not False:
        raise ValueError("静态名称筛选身份无法核验。")
    _iso(details.get("input_cutoff"))
    if not isinstance(details.get("roster_sha256"), str) or not _SHA.fullmatch(details["roster_sha256"]):
        raise ValueError("静态名称筛选名录哈希无效。")
    rows = details.get("excluded")
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or set(row) != {"stock", "stock_name", "reason"}
        or not isinstance(row["stock"], str) or not isinstance(row["stock_name"], str)
        or row["reason"] not in _REASONS for row in rows
    ):
        raise ValueError("静态名称排除清单无效。")
    if rows != sorted(rows, key=lambda row: row["stock"]) or len({row["stock"] for row in rows}) != len(rows) \
            or stable_hash(rows) != details.get("excluded_sha256"):
        raise ValueError("静态名称排除清单摘要不一致。")
    counts = dict(sorted(Counter(row["reason"] for row in rows).items()))
    values = [details.get(key) for key in ("original_count", "retained_count", "excluded_count")]
    if any(type(value) is not int or value < 0 for value in values) \
            or values != [details.get("original_count"), details.get("retained_count"), len(rows)] \
            or values[0] != values[1] + values[2] or details.get("reason_counts") != counts:
        raise ValueError("静态名称筛选数量不一致。")
    return {row["stock"] for row in rows}
