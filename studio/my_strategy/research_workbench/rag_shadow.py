"""State and immutable output for the local RAG shadow candidate."""

from __future__ import annotations

import argparse
import csv
from datetime import date, datetime
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
from urllib.parse import parse_qs
from zoneinfo import ZoneInfo

from my_strategy.core.paths import ARTIFACT_ROOT, project_path
from my_strategy.core.run_context import stable_hash
from my_strategy.storage.db_paths import raw_db_path
from . import evidence_store
from .evidence_build import _lock
from .runner import write_json

LOG = logging.getLogger(__name__)
KIND = "rag_shadow_candidate"
SCHEMA = "khquant_rag_shadow_v1"
PREFIX = "/api/rag-shadow/"
REFERENCE = "sample-rag-portfolio-optimization-reference"
SOURCE_STUDY = "sample-rag-training-study-reference"
DEVELOPMENT_END = "2026-07-28"
REQUIRED_SESSIONS = 60
SCOPE_COUNT = 120
SYMBOL = re.compile(r"[0-9]{6}\.(?:SH|SZ|BJ)")
CANDIDATE = re.compile(r"[a-f0-9]{16}")
SCORE_FIELDS = ("q10", "q50", "q90")
MARKET_TIME = ZoneInfo("Asia/Shanghai")


class ShadowIntegrityError(RuntimeError):
    pass


def root_path() -> Path:
    return project_path(os.environ.get("KHQUANT_RAG_SHADOW_ROOT", str(ARTIFACT_ROOT / "rag_shadow")))


def input_root() -> Path:
    from my_strategy.core.paths import DATA_ROOT
    return project_path(os.environ.get("KHQUANT_RAG_SHADOW_INPUT_ROOT", str(DATA_ROOT / "rag_shadow_inputs")))


def _now() -> datetime:
    return datetime.now(MARKET_TIME)


def _read(path: Path) -> dict:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ShadowIntegrityError("影子运行记录无法解析。") from error
    if not isinstance(document, dict):
        raise ShadowIntegrityError("影子运行记录不是对象。")
    return document


def _day(text: str) -> str:
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", text):
        raise ValueError("日期应为 YYYY-MM-DD。")
    return date.fromisoformat(text).isoformat()


def _candidate(text: str) -> str:
    if not CANDIDATE.fullmatch(text):
        raise ValueError("候选版本编号无效。")
    return text


def _path(root: Path, candidate_id: str) -> Path:
    return root / "versions" / _candidate(candidate_id) / "candidate.json"


def _pointer(root: Path) -> dict:
    try:
        item = _read(root / "routing.json")
    except FileNotFoundError:
        return {"selected": None, "previous": None}
    for role in ("selected", "previous"):
        value = item.get(role)
        if value is not None and (not isinstance(value, str) or not CANDIDATE.fullmatch(value)):
            raise ShadowIntegrityError("影子路由中的候选版本无效。")
        item.setdefault(role, None)
    return item


def _record(root: Path, candidate_id: str) -> dict:
    document = _read(_path(root, candidate_id))
    if document.get("schema") != SCHEMA or document.get("candidate_id") != candidate_id:
        raise ShadowIntegrityError("影子候选清单与选择的版本不一致。")
    if document.get("mode") != "shadow" or document.get("formal_release_eligible") is not False:
        raise ShadowIntegrityError("此生产入口只接受研究候选。")
    if (stable_hash(document.get("identity"))[:16] != candidate_id
            or document.get("manifest_sha256") != stable_hash({k: v for k, v in document.items() if k != "manifest_sha256"})):
        raise ShadowIntegrityError("候选清单校验失败。")
    return document


def _active(root: Path) -> dict | None:
    selected = _pointer(root)["selected"]
    return _record(root, selected) if selected is not None else None


def _set_route(root: Path, selected: str | None, previous: str | None) -> dict:
    pointer = {"selected": selected, "previous": previous, "changed_at": _now().isoformat(timespec="seconds")}
    write_json(root / "routing.json", pointer)
    return pointer


def activate(candidate_id: str, *, root: Path | None = None) -> dict:
    root = root or root_path()
    root.mkdir(parents=True, exist_ok=True)
    with _lock(root / "state.lock"):
        _record(root, candidate_id)
        previous = _pointer(root)
        return previous if previous["selected"] == candidate_id else _set_route(root, candidate_id, previous["selected"])


def rollback(*, root: Path | None = None) -> dict:
    root = root or root_path()
    root.mkdir(parents=True, exist_ok=True)
    with _lock(root / "state.lock"):
        previous = _pointer(root)
        selected = previous["previous"]
        if selected is not None:
            _record(root, selected)
        return _set_route(root, selected, previous["selected"])


def _version_dir(root: Path, candidate_id: str, kind: str) -> Path:
    if kind not in {"replay", "shadow"}:
        raise ValueError("影子报告类型无效。")
    return root / "versions" / _candidate(candidate_id) / kind


def _snapshot_path(root: Path, candidate_id: str, kind: str, as_of: str) -> Path:
    return _version_dir(root, candidate_id, kind) / f"{_day(as_of)}.json"


def _validate_rows(rows: list[dict]) -> None:
    symbols = [row["symbol"] for row in rows]
    if len(set(symbols)) != len(symbols) or any(not SYMBOL.fullmatch(symbol) for symbol in symbols):
        raise ValueError("影子评分存在重复或无效证券代码。")
    for row in rows:
        if row.get("status") == "abstain":
            if not row.get("reason") or row.get("eligible") is True:
                raise ValueError("弃权必须提供原因且不得进入组合。")
            continue
        if row.get("status") != "ready":
            raise ValueError("影子评分必须标识已评分或弃权。")
        intervals = [[row[mode][key] for key in SCORE_FIELDS] for mode in ("relative", "absolute")]
        if any(not all(math.isfinite(x) for x in values) or values != sorted(values) for values in intervals):
            raise ValueError("影子评分必须是有限并已排序的分位数。")


def publish_day(
    root: Path, candidate: dict, kind: str, as_of: str, *, rows: list[dict], metadata: dict, ledger: list[dict],
) -> dict:
    day = _day(as_of)
    identity = candidate["candidate_id"]
    path = _snapshot_path(root, identity, kind, day)
    _validate_rows(rows)
    if sorted(row["symbol"] for row in rows) != sorted(candidate["identity"]["scope"]):
        raise ValueError("影子快照须覆盖全部锁定证券，包括逐股弃权。")
    payload = {
        "schema": SCHEMA, "state": kind, "status": "ready",
        "candidate_id": identity, "as_of": day, "metadata": metadata, "rows": rows, "ledger": ledger,
    }
    digest = stable_hash(payload)
    with _lock(root / "state.lock"):
        if path.is_file():
            old = _snapshot(root, identity, kind, day)
            if old["sha256"] != digest:
                raise ValueError("同一候选及交易日已封存另一份输出。")
            return old
        written = {**payload, "sha256": digest, "published_at": _now().isoformat(timespec="seconds")}
        write_json(path, written)
        return written


def _snapshot(root: Path, candidate_id: str, kind: str, as_of: str) -> dict:
    doc = _read(_snapshot_path(root, candidate_id, kind, as_of))
    hashed = {key: value for key, value in doc.items() if key not in {"sha256", "published_at"}}
    if (doc.get("schema") != SCHEMA or doc.get("candidate_id") != candidate_id
            or doc.get("state") != kind or doc.get("as_of") != as_of
            or stable_hash(hashed) != doc.get("sha256")):
        raise ShadowIntegrityError("候选日快照校验失败。")
    return doc


def _days(root: Path, candidate_id: str, kind: str) -> list[str]:
    directory = _version_dir(root, candidate_id, kind)
    return sorted(path.stem for path in directory.glob("????-??-??.json")
                  if re.fullmatch(r"\d{4}-\d{2}-\d{2}", path.stem))


def _data_dates() -> dict:
    from contextlib import closing
    with closing(sqlite3.connect(raw_db_path().resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as conn:
        raw_date = conn.execute("SELECT MAX(date) FROM stock_daily_normalized").fetchone()[0]
    evidence = evidence_store.status()
    return {"data_date": raw_date, "index_date": evidence.get("latest_date"), "index_revision": evidence.get("revision")}


def gap_evidence(target: str, *, root: Path | None = None) -> dict:
    """Identify the first missed session without crediting a replay as a forward day."""
    from .rag_shadow_jobs import trading_sessions

    root = root or root_path()
    candidate = _active(root)
    if not candidate:
        return {}
    identity = candidate["candidate_id"]
    days = [d for d in _days(root, identity, "shadow") if d < target]
    if not days:
        return {}
    sealed = set(days)
    try:
        calendar = trading_sessions()
    except (OSError, ValueError):
        return {"recovery": "交易日历无法核验，先检查日历与封存证据，缺口不补记。"}
    missing = next((d for d in (v.date().isoformat() for v in calendar)
                    if days[0] < d < target and d not in sealed), None)
    if not missing:
        return {}
    last = max(d for d in days if d < missing)
    _snapshot(root, identity, "shadow", last)
    return {"last_verified": last, "first_missing": missing,
            "recovery": "保留原账本，重新封存独立候选，从新观察期首个交易日起逐日采集，缺口不补记。"}


def status(*, root: Path | None = None) -> dict:
    from .rag_shadow_accounting import review

    root = root or root_path()
    candidate = _active(root)
    common = {"schema": SCHEMA, "state": "shadow", "required_sessions": REQUIRED_SESSIONS,
              "prospective_sessions": 0, "scope_count": SCOPE_COUNT}
    if candidate is None:
        return {**common, "status": "unavailable", "message": "影子研究候选尚未配置。"}
    identity = candidate["candidate_id"]
    replay = _days(root, identity, "replay")
    shadows = _days(root, identity, "shadow")
    attempt_path = root / "versions" / identity / "attempt.json"
    attempt = _read(attempt_path) if attempt_path.is_file() else {}
    dates = _data_dates()
    day = shadows[-1] if shadows else None
    current = day is not None and day == dates["data_date"] == dates["index_date"]
    current_snapshot = _snapshot(root, identity, "shadow", day) if current else None
    current = current_snapshot is not None and current_snapshot["metadata"]["index_revision"] == dates["index_revision"]
    today_abstained = attempt.get("as_of") == dates["data_date"] and attempt.get("status") == "abstain"
    state = "ready" if current else "abstain" if today_abstained else "waiting"
    ready_reason = "当日影子信号已封存。"
    next_reason = f'等待 {candidate["first_session"]} 起的已核验盘后输入。'
    return {
        **common, **dates, "status": state, "as_of": day, "candidate_id": identity,
        "model_version": candidate["identity"]["model_version"], "model_registry_stage": "candidate",
        "historical_gate": False, "first_session": candidate["first_session"],
        "engineering_shadow_days": len(shadows), "latest_replay": {"as_of": replay[-1]} if replay else None,
        **({"accounting_review": review(root, candidate, current_snapshot)} if current else {}),
        "message": ready_reason if current else attempt["message"] if today_abstained else next_reason,
        "attempt": attempt if attempt.get("as_of") == dates["data_date"] else None,
        **(gap_evidence(dates["data_date"], root=root)
           if state == "abstain" and "交易日缺口" in attempt["message"] else {}),
    }


def stock_result(symbol: str, *, as_of: str | None = None, mode: str = "shadow", root: Path | None = None) -> dict:
    if not SYMBOL.fullmatch(symbol):
        raise ValueError("股票代码格式无效。")
    if mode not in {"shadow", "replay"}:
        raise ValueError("报告类型无效。")
    root = root or root_path()
    candidate = _active(root)
    common = {"schema": SCHEMA, "state": mode, "symbol": symbol}
    if candidate is None:
        return {**common, "status": "unavailable", "message": "影子研究候选尚未配置。"}
    if as_of is None:
        if mode == "shadow":
            overview = status(root=root)
            if overview["status"] != "ready":
                return {**common, "status": overview["status"], "message": overview["message"]}
            as_of = overview["as_of"]
        else:
            days = _days(root, candidate["candidate_id"], mode)
            as_of = days[-1] if days else None
    if as_of is None:
        return {**common, "status": "waiting", "message": "当前没有此类型已封存快照。"}
    try:
        doc = _snapshot(root, candidate["candidate_id"], mode, as_of)
    except FileNotFoundError:
        return {**common, "status": "unavailable", "as_of": as_of, "message": "该交易日尚无已封存快照。"}
    if mode == "shadow":
        dates = _data_dates()
        if as_of == dates["data_date"] and (as_of != dates["index_date"]
                                             or doc["metadata"].get("index_revision") != dates["index_revision"]):
            return {**common, "status": "waiting", "as_of": as_of, "message": "当日快照的索引版本待核对。"}
    common.update(as_of=as_of, candidate_id=doc["candidate_id"], index_revision=doc["metadata"].get("index_revision"),
                  model_version=candidate["identity"]["model_version"])
    metadata = doc["metadata"]
    common["accounting"] = metadata.get("accounting") or (metadata.get("settlement") or {}).get("accounting")
    common["execute_date"] = (metadata.get("plan") or {}).get("execute_date")
    if mode == "shadow":
        from .rag_shadow_accounting import review

        common["accounting_review"] = review(root, candidate, doc)
        common["intents"] = {cost: [item for item in package["intents"] if item["stock"] == symbol]
                             for cost, package in (metadata.get("plan") or {}).get("scenarios", {}).items()}
    ledger_day = as_of if doc["ledger"] else metadata.get("last_ledger_day")
    if ledger_day:
        common["ledger_as_of"] = ledger_day
        common["ledger_url"] = f"{PREFIX}ledger?mode={mode}&as_of={ledger_day}"
    for row in doc["rows"]:
        if row["symbol"] == symbol:
            return {**common, **row}
    return {**common, "status": "abstain", "reason": "该证券缺少本候选可用的当日输入或不在固定股票池。"}



def handle_get(handler, path: str, query: str) -> bool:
    if not path.startswith(PREFIX):
        return False
    route = path.removeprefix(PREFIX)
    expected = {"status": set(), "stock": {"symbol", "mode", "as_of"}, "ledger": {"mode", "as_of"}}
    if route not in expected:
        handler._json(404, {"code": "unknown_route", "message": "此影子候选接口不存在。"})
        return True
    try:
        groups = parse_qs(query, max_num_fields=4, keep_blank_values=True)
        if set(groups) - expected[route] or any(len(values) != 1 for values in groups.values()):
            raise ValueError("影子查询参数未知或重复。")
        args = {key: values[0] for key, values in groups.items()}
        mode = args.get("mode", "shadow")
        if mode not in {"shadow", "replay"}:
            raise ValueError("报告类型无效。")
        day = _day(args["as_of"]) if "as_of" in args else None
        from . import rag_observation
        root = rag_observation.shadow_root(day, mode)
        if route == "status":
            summary = status(root=root)
            if observation := rag_observation.status():
                summary["observation"] = observation
                if root != root_path():
                    replay = _days(root_path(), summary["candidate_id"], "replay")
                    summary["latest_replay"] = {"as_of": replay[-1]} if replay else None
                    summary["first_session"] = observation.get("first_session")
                    if summary["status"] == "waiting":
                        summary["message"] = "独立观察等待同日盘后输入。"
            handler._json(200, summary)
        elif route == "stock":
            handler._json(200, stock_result(args.get("symbol", ""), as_of=day, mode=mode, root=root))
        else:
            if day is None:
                raise ValueError("账本请求需要交易日期。")
            candidate = _active(root)
            if candidate is None:
                raise FileNotFoundError
            doc = _snapshot(root, candidate["candidate_id"], mode, day)
            if not doc["ledger"]:
                raise FileNotFoundError
            output = io.StringIO()
            fields = list(dict.fromkeys(key for row in doc["ledger"] for key in row))
            writer = csv.DictWriter(output, fields)
            writer.writeheader()
            writer.writerows(doc["ledger"])
            handler._send(200, output.getvalue().encode("utf-8-sig"), "text/csv; charset=utf-8")
    except FileNotFoundError:
        handler._json(404, {"code": "shadow_artifact_missing", "message": "此交易日的影子账本不可用。"})
    except ValueError as error:
        handler._json(400, {"code": "invalid_shadow_request", "message": str(error)})
    except (OSError, sqlite3.Error, ShadowIntegrityError):
        handler._json(503, {"code": "shadow_unavailable", "message": "影子证据暂时无法读取。"})
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("status")
    actions.add_parser("freeze")
    actions.add_parser("rollback")
    command = actions.add_parser("activate")
    command.add_argument("candidate_id", type=_candidate)
    command = actions.add_parser("replay")
    command.add_argument("--start", required=True, type=_day)
    command.add_argument("--end", required=True, type=_day)
    command = actions.add_parser("capture")
    command.add_argument("--date", required=True, type=_day)
    command.add_argument("--refresh-sources", action="store_true", help="补采并核验欠缺的尾段成交和复权证据。")
    args = parser.parse_args()
    if args.action != "status":
        from my_strategy.cli import require_legacy_command

        require_legacy_command()
    if args.action in {"freeze", "replay", "capture"}:
        from . import rag_shadow_jobs

    if args.action == "status":
        outcome = status()
    elif args.action == "freeze":
        outcome = rag_shadow_jobs.freeze_candidate()
    elif args.action == "activate":
        outcome = activate(args.candidate_id)
    elif args.action == "rollback":
        outcome = rollback()
    elif args.action == "replay":
        outcome = rag_shadow_jobs.replay(args.start, args.end)
    else:
        outcome = rag_shadow_jobs.capture(args.date, refresh_sources=args.refresh_sources)
    print(json.dumps(outcome, ensure_ascii=False, indent=2))
    return 2 if args.action == "capture" and outcome.get("status") == "abstain" else 0


if __name__ == "__main__":
    raise SystemExit(main())
