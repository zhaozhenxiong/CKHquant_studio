"""Read immutable D10 market and score sources for date-extended replays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from my_strategy.core.paths import artifact_run_dir
from my_strategy.core.run_context import stable_hash
from my_strategy.latent_quant.domestic_runner import FrozenInputs, _sha

from . import rag_expert_fusion_live as live, rag_shadow
from .data_update import trading_sessions
from .rag_expert_fusion import KEYS
from .rag_shadow_jobs import _roster


HISTORY_SCHEMA = "khquant_rag_backtest_history_v1"
HISTORY_FILES = {"market.parquet", "scores.parquet", "benchmark.parquet"}
SCORE_FIELDS = [*KEYS, "base_score", "rag_rank", "absolute_q50"]
_EXPECTED_ERRORS = (OSError, ValueError, KeyError, TypeError, sqlite3.Error, rag_shadow.ShadowIntegrityError)


@dataclass(frozen=True)
class SourceDay:
    session: str
    kind: str
    sha256: str
    mode: str | None = None


def history_folder(archive) -> Path:
    return live.root_path() / "backtest-history" / archive.metadata["model_id"]


def _history(archive) -> dict | None:
    folder = history_folder(archive)
    path = folder / "manifest.json"
    if not path.is_file():
        return None
    record = live._checked(path, HISTORY_SCHEMA)
    if (record["model_id"] != archive.metadata["model_id"]
            or record["study_run_id"] != archive.metadata["run_id"]
            or record["study_report"] != stable_hash(archive.report)
            or set(record["files"]) != HISTORY_FILES
            or not isinstance(record["sessions"], list) or not record["sessions"]):
        raise ValueError("历史补算包与登记模型或封存报告不匹配。")
    if any(_sha(folder / name) != digest for name, digest in record["files"].items()):
        raise ValueError("历史补算包的行情、评分或基准摘要不一致。")
    return record


def _forward(archive, calendar: pd.DatetimeIndex, *, through: str | None = None) -> list[dict]:
    root = live.root_path()
    if not (root / "forward-lock.json").is_file():
        return []
    locked = live._lock_record(root)
    if locked["development_run_id"] != archive.metadata["run_id"]:
        return []
    if (locked["winner"] != archive.metadata["policy_id"] or locked["scope"] != sorted(archive.report["scope"])
            or any(locked[field] != archive.report[field]
                   for field in ("base_expert_release", "base_expert_version", "rag_candidate_id"))):
        raise ValueError("生产模型与前瞻锁定版本不匹配。")
    return live._journal(root, locked, calendar, through=through)


def _market_end() -> str | None:
    try:
        return rag_shadow._data_dates()["data_date"]
    except _EXPECTED_ERRORS:
        return None


def _date_blocks(rows: list[SourceDay]) -> list[dict]:
    blocks = []
    for row in rows:
        if not blocks or blocks[-1]["kind"] != row.kind:
            blocks.append({"kind": row.kind, "start": row.session, "end": row.session,
                           "sessions": 0, "degraded_sessions": 0})
        blocks[-1]["sessions"] += 1
        blocks[-1]["end"] = row.session
        blocks[-1]["degraded_sessions"] += row.mode == "degraded_68_32"
    return blocks


def _sources(archive, calendar: pd.DatetimeIndex, *, through: str | None = None) -> tuple[list[SourceDay], str | None, str | None]:
    calendar_dates = calendar[calendar > pd.Timestamp(archive.metadata["end"])].strftime("%Y-%m-%d").tolist()
    if through is not None:
        calendar_dates = [day for day in calendar_dates if day <= through]
    history, forward = [], []
    reason = None
    try:
        if record := _history(archive):
            sessions = record["sessions"]
            if through is not None:
                sessions = [day for day in sessions if day <= through]
            if sessions != calendar_dates[:len(sessions)]:
                raise ValueError("历史补算包缺少连续交易日。")
            daily = record.get("source", {}).get("daily_coverage", {})
            history = [SourceDay(day, "historical", record["sha256"], daily.get(day, {}).get("mode"))
                       for day in sessions]
        forward = [SourceDay(row["session"], "forward", row["sha256"], row["mode"])
                   for row in _forward(archive, calendar, through=through)]
    except _EXPECTED_ERRORS as error:
        reason = str(error)
    rows = {row.session: row for row in history}
    for row in forward:
        rows.setdefault(row.session, row)
    verified = []
    for day in calendar_dates:
        if day not in rows:
            return verified, day, reason
        verified.append(rows[day])
    return verified, None, reason


def coverage(archive) -> dict:
    """Publish the contiguous verified prefix with an explicit first gap."""
    archive_end = archive.metadata["end"]
    market_end = _market_end()
    try:
        rows, gap, reason = _sources(archive, trading_sessions())
    except _EXPECTED_ERRORS as error:
        rows, gap, reason = [], None, str(error)
    end = rows[-1].session if rows else archive_end
    if reason:
        message = f"续接证据暂不可用（{reason}）。"
    elif gap and market_end and gap <= market_end:
        message = f"{gap} 缺少已核验的 D10 历史评分或成交证据。"
    elif gap:
        message = f"等待 {gap} 收盘后的行情及 D10 快照。"
    else:
        message = "已核验交易日历尚无下一交易日。"
    return {"dates": [row.session for row in rows], "archive_end": archive_end, "market_end": market_end,
            "end": end, "next_required_session": gap, "message": message, "provenance": _date_blocks(rows)}


def _identities(rows: list[SourceDay]) -> list[dict]:
    return [{"session": row.session, "kind": row.kind, "sha256": row.sha256} for row in rows]


def pin(archive, end: str) -> dict:
    """Freeze the score and execution source identities through the requested session."""
    rows, _, reason = _sources(archive, trading_sessions(), through=end)
    if not rows or rows[-1].session != end:
        raise ValueError(reason or "缺少目标日之前的连续 D10 续接证据。")
    return {"sessions": _identities(rows)}


def _last_archived_close(archive) -> float:
    source = archive.report["input_evidence"]["market_source"]
    path = artifact_run_dir(source["run_id"], create=False) / "data_snapshots" / "benchmark.parquet"
    if _sha(path) != source["sha256"]["benchmark.parquet"]:
        raise ValueError("归档沪深 300 基准摘要不符。")
    rows = pd.read_parquet(path, columns=["close"], filters=[("date", "==", pd.Timestamp(archive.metadata["end"]))])
    if len(rows) != 1:
        raise ValueError("归档沪深 300 缺少续接前收盘价。")
    return float(rows.iloc[0]["close"])


def _read_tail(archive, rows: list[SourceDay]) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    sources = {name: [] for name in ("market", "scores", "benchmark")}
    history = [row.session for row in rows if row.kind == "historical"]
    if history:
        folder = history_folder(archive)
        filters = [("date", ">=", pd.Timestamp(history[0])), ("date", "<=", pd.Timestamp(history[-1]))]
        for name in sources:
            sources[name].append(pd.read_parquet(folder / f"{name}.parquet", filters=filters))
    for row in rows:
        if row.kind != "forward":
            continue
        folder = live._directory(live.root_path(), row.session)
        for name in ("market", "scores"):
            sources[name].append(pd.read_parquet(folder / f"{name}.parquet"))
        sources["benchmark"].append(pd.DataFrame({"date": [pd.Timestamp(row.session)],
            "close": [live._read(folder / "manifest.json")["benchmark_close"]]}))
    market, scores, benchmark = (pd.concat(sources[name], ignore_index=True) for name in sources)
    benchmark = benchmark.set_index("date").sort_index()
    if not benchmark.index.is_unique:
        raise ValueError("续接沪深 300 交易日重复。")
    closes = benchmark["close"].astype(float)
    first = pd.Timestamp(archive.metadata["end"])
    values = pd.concat([pd.Series({first: _last_archived_close(archive)}), closes], verify_integrity=True)
    returns = values.pct_change().iloc[1:]
    if (not np.isfinite(values).all() or not values.gt(0).all()
            or not returns.index.equals(pd.DatetimeIndex([row.session for row in rows]))):
        raise ValueError("续接沪深 300 基准不完整。")
    if history and not np.allclose(returns.loc[history], benchmark.loc[history, "daily_return"], rtol=0, atol=1e-10):
        raise ValueError("历史补算基准收益与收盘价不能对账。")
    scored = scores[SCORE_FIELDS].set_index(KEYS)
    market = market.sort_values(["date", "stock"]).reset_index(drop=True)
    keys = pd.MultiIndex.from_frame(market[KEYS])
    scope = pd.MultiIndex.from_product([sorted(archive.report["scope"]), returns.index], names=KEYS)
    if (not keys.sort_values().equals(scope) or not scored.index.is_unique
            or not keys.sort_values().equals(scored.index.sort_values())
            or not market["market_status"].isin({"trading", "tradable", "suspended", "delisted", "unknown"}).all()
            or market["source"].astype("string").fillna("").str.strip().eq("").any()):
        raise ValueError("续接评分与冻结股票池的成交键或状态不一致。")
    return market, market[KEYS].join(scored, on=KEYS, validate="one_to_one"), returns, closes


def load(archive, pinned: dict, start: str, end: str) -> tuple[FrozenInputs, pd.DataFrame, list[dict]]:
    """Load a pinned tail. Selected ranges keep the original prior close for their daily returns."""
    rows, _, reason = _sources(archive, trading_sessions(), through=end)
    if not rows or rows[-1].session != end or pinned != {"sessions": _identities(rows)}:
        raise ValueError(reason or "提交时冻结的 D10 续接来源已变化。")
    market, scores, returns, closes = _read_tail(archive, rows)
    roster = _roster()
    if sorted(roster.index) != sorted(archive.report["scope"]):
        raise ValueError("续接成交面板与生产模型的股票池不一致。")
    sessions = returns.index[returns.index >= pd.Timestamp(start)]
    mask = market["date"].isin(sessions)
    market = market.loc[mask].reset_index(drop=True)
    status = market[["stock", "date", "market_status", "source"]]
    return (FrozenInputs(market, sessions, returns.loc[sessions], status, roster, {}, closes.loc[sessions]),
            scores.loc[mask].reset_index(drop=True), _date_blocks([row for row in rows if row.session >= start]))
