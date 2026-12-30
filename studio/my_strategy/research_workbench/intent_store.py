"""Personal close portfolios. Append-only instructions and separately sealed account editions."""
from __future__ import annotations

from contextlib import closing
from datetime import date, datetime
from hashlib import sha256
import json
import logging
import math
from pathlib import Path
import re
import sqlite3
import time
from uuid import uuid4

from my_strategy.core.paths import ARTIFACT_ROOT, artifact_run_dir
from my_strategy.core.run_context import create_run_context, stable_hash
from . import data_update, stock_chart_api
from .runner import write_json

ROOT = ARTIFACT_ROOT / "intent_portfolios"
LOG = logging.getLogger(__name__)
ID = re.compile("[a-f0-9]{32}")
DEFAULTS = dict(initial_cash=100000., mode="track", fee_bps=3., slippage_bps=5., policy="equal",
                rebalance=0, max_weight=1., industry_limit=1., cash_buffer=0., model="production")
ROTATION = dict(mode="alert", scope="list", limit=1, reserve=[])
SCHEMA = """
CREATE TABLE IF NOT EXISTS instructions (
 id TEXT NOT NULL, revision INTEGER NOT NULL, saved TEXT NOT NULL, config TEXT NOT NULL,
 request_id TEXT UNIQUE NOT NULL, digest TEXT NOT NULL, PRIMARY KEY(id,revision));
CREATE TABLE IF NOT EXISTS editions (
 run TEXT PRIMARY KEY, id TEXT NOT NULL, revision INTEGER NOT NULL, day TEXT NOT NULL,
 signature TEXT NOT NULL, digest TEXT NOT NULL, created TEXT NOT NULL,
 UNIQUE(id,revision,day,signature));
CREATE TABLE IF NOT EXISTS attempts (
 id TEXT PRIMARY KEY, revision INTEGER NOT NULL, day TEXT NOT NULL, signature TEXT NOT NULL,
 tried INTEGER NOT NULL, retry REAL NOT NULL, message TEXT NOT NULL);
"""


class Conflict(ValueError):
    """A concurrent edit or ambiguous resubmission must not replace a saved revision."""


def _db(write: bool = False):
    path = ROOT / "accounts.sqlite3"
    if write:
        ROOT.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(path, timeout=10)
        db.executescript(SCHEMA)
    else:
        if not path.exists():
            return None
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def stamp() -> str:
    return datetime.now(data_update.SHANGHAI).isoformat(timespec="seconds")


def _number(value, label: str, minimum: float, maximum: float, *, integer=False):
    if (type(value) not in ((int,) if integer else (int, float))
            or not minimum <= value <= maximum or not math.isfinite(value)):
        raise ValueError(f"{label}须在 {minimum:g} 到 {maximum:g} 之间" + ("，且为整数。" if integer else "。"))
    return value


def _text(value, size: int, label: str) -> str:
    if not isinstance(value, str) or len(value) > size or any(ord(c) < 32 for c in value):
        raise ValueError(f"{label}限 {size} 字且不能含控制字符。")
    return value.strip()


def _day(value, ceiling):
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value or value > ceiling:
        raise ValueError("请使用有效日期，不能使用未来日期。")
    return value


def _allocation(config: dict, payload: dict, day: str, *, allow_empty=False) -> dict:
    items = payload.get("items")
    if not isinstance(items, list) or (not items and not allow_empty) or len(items) > 100:
        raise ValueError("新建组合需选择股票，单次最多 100 只。")
    roster = {r["symbol"]: r for r in stock_chart_api._securities()}
    selected = {}
    for row in items:
        if not isinstance(row, dict):
            raise ValueError("证券记录格式错误。")
        code = _text(row.get("stock"), 9, "股票代码").upper()
        if code not in roster or not stock_chart_api.SYMBOL.fullmatch(code):
            raise ValueError(f"{code} 不在本地行情仓中。")
        if code in selected:
            raise ValueError(f"组合内重复证券 {code}。")
        if roster[code].get("first_date") and roster[code]["first_date"] > day:
            raise ValueError(f"{code} 在所选起始日尚无本地交易记录。")
        entry = dict(stock=code, name=roster[code]["name"])
        if config["mode"] == "manual":
            entry.update(shares=_number(row.get("shares"), "股数", 1, 10**9, integer=True),
                         cost=_number(row.get("cost"), "持仓成本", .000001, 10**7))
        elif config["policy"] == "weight":
            entry["weight"] = _number(row.get("weight"), "目标权重", .000001, 1)
        else:
            entry["weight"] = (1-config["cash_buffer"])/len(items)
        selected[code] = entry
    if sum(v.get("weight", 0.) for v in selected.values()) > 1-config["cash_buffer"]+1e-9:
        raise ValueError("目标权重加预留现金超过 100%。")
    return dict(type="allocation", date=day, items=list(selected.values()))


def rotation_options(config: dict, value: dict) -> dict:
    """Personal preferences never grant permission to alter the primary ledger."""
    if not isinstance(value, dict) or value.keys() - ROTATION.keys():
        raise ValueError("灵活调仓参数无效。")
    result = {**ROTATION, **value}
    if result["mode"] not in ("off", "alert", "simulate", "follow"):
        raise ValueError("未知灵活调仓模式。")
    if config["mode"] == "manual" and result["mode"] in ("simulate", "follow"):
        raise ValueError("手工录入仅支持关闭或提醒，请另存历史试算来比较模拟换仓。")
    if result["mode"] == "follow" and config["model"] != "production":
        raise ValueError("跟随调仓仅支持当前正式策略的已验证版本。")
    if result["scope"] not in ("list", "reserve", "market"):
        raise ValueError("未知候选范围。")
    _number(result["limit"], "每日换仓上限", 1, 3, integer=True)
    reserve = result["reserve"]
    if (not isinstance(reserve, list) or len(reserve) > 100 or
            (result["scope"] == "reserve") != bool(reserve)):
        raise ValueError("选择备用范围时须指定 1 至 100 只备用证券，其他范围请清空备用名单。")
    if reserve:
        symbols = [_text(s, 9, "备用代码").upper() for s in reserve]
        valid = {r["symbol"] for r in stock_chart_api._securities()}
        if (len(set(symbols)) != len(symbols) or not set(symbols) <= valid
                or any(not stock_chart_api.SYMBOL.fullmatch(s) for s in symbols)):
            raise ValueError("备用名单存在重复或无效的证券代码。")
        result["reserve"] = sorted(symbols)
    return result


def _instruction(payload: dict, previous: dict | None, today: str, target: str) -> dict:
    action = payload.get("action")
    if action == "create" and previous is None:
        cfg = {key: payload.get(key, default) for key, default in DEFAULTS.items()}
        if cfg["mode"] not in ("track", "manual", "backtest") or cfg["policy"] not in ("equal", "weight", "model"):
            raise ValueError("请选择组合模式和配置方法。")
        if cfg["model"] not in ("production", "research_best"):
            raise ValueError("请选择有效的参考模型。")
        for key, title, low, high in (
            ("initial_cash", "初始资金", 0 if cfg["mode"] == "manual" else .01, 10**10),
            ("fee_bps", "佣金", 0, 500), ("slippage_bps", "滑点", 0, 500),
            ("rebalance", "调仓间隔", 0, 1000), ("cash_buffer", "现金预留", 0, .99),
            ("max_weight", "个股上限", .001, 1), ("industry_limit", "行业上限", .001, 1)):
            _number(cfg[key], title, low, high, integer=key == "rebalance")
        cfg.update(id=uuid4().hex, name=_text(payload.get("name"), 40, "名称"),
                   note=_text(payload.get("note",""), 240, "备注"), events=[],
                   origin=_text(payload.get("origin","个人新建"), 100, "来源"))
        if not cfg["name"]:
            raise ValueError("请填写组合名称。")
        sessions = data_update.trading_sessions().strftime("%Y-%m-%d").tolist()
        day = today if today in sessions else target
        if cfg["mode"] == "backtest":
            cfg["end"] = _day(payload.get("end"), target)
            day = _day(payload.get("start"), cfg["end"])
            if day >= cfg["end"] or day not in sessions or cfg["end"] not in sessions:
                raise ValueError("历史试算的起止日须为已知交易日，起始日须早于结束日。")
        elif cfg["mode"] == "manual":
            day = target
            cfg.update(policy="equal", rebalance=0)
        event = _allocation(cfg, payload, day)
        if "rotation" in payload:
            cfg["rotation"] = rotation_options(cfg, payload["rotation"])
    elif previous and action == "rotation" and previous["mode"] != "backtest":
        return dict(previous, rotation=rotation_options(previous, payload.get("rotation")))
    elif previous and action in ("allocate", "flow"):
        cfg = previous
        if cfg["mode"] == "backtest":
            raise ValueError("已封存的历史试算请另存为新组合。")
        day = target if cfg["mode"] == "manual" or today not in data_update.trading_sessions().strftime("%Y-%m-%d") else today
        if day < cfg["events"][-1]["date"]:
            raise ValueError("不能回写历史指令。")
        if action == "flow":
            amount = _number(payload.get("amount"), "出入金", -10**10, 10**10)
            if not amount:
                raise ValueError("出入金金额不能为零。")
            event = dict(date=day, type="flow", amount=amount)
        else:
            event = _allocation(cfg, payload, day, allow_empty=True)
            if not event["items"] and payload.get("confirm_cash") is not True:
                raise ValueError("请确认将全部证券移出组合。")
            # Multiple edits to the same close replace that day's target, retaining the older revision.
            cfg["events"] = [e for e in cfg["events"] if (e["date"], e["type"]) != (day, "allocation")]
    else:
        raise ValueError("请求操作与组合不匹配。")
    cfg["events"].append(event)
    cfg["events"].sort(key=lambda e: (e["date"], e["type"] != "allocation"))
    return cfg


def _lookup(db, identity: str, revision=None):
    row = db.execute("SELECT revision,config FROM instructions WHERE id=? AND (? IS NULL OR revision=?) "
                     "ORDER BY revision DESC LIMIT 1", (identity, revision, revision)).fetchone()
    if not row:
        raise FileNotFoundError(identity)
    return row["revision"], json.loads(row["config"])


def save(payload: dict) -> dict:
    """Commit one revision. Reused request keys are safe only with identical content."""
    if not isinstance(payload, dict) or not isinstance(payload.get("request_id"), str) or not re.fullmatch("[a-zA-Z0-9-]{12,72}", payload["request_id"]):
        raise ValueError("缺少有效请求标识。")
    now, target = stamp(), data_update.latest_complete_session()
    key, digest = payload["request_id"], stable_hash(payload)
    with closing(_db(True)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        known = db.execute("SELECT id, revision,digest FROM instructions WHERE request_id=?", (key,)).fetchone()
        if known:
            if known["digest"] != digest:
                raise Conflict("请求编号已用于另一笔修改。")
            return dict(id=known["id"], revision=known["revision"])
        identity = payload.get("id")
        revision, previous = 0, None
        if identity is not None:
            if not isinstance(identity, str) or not ID.fullmatch(identity):
                raise ValueError("组合编号无效。")
            revision, previous = _lookup(db, identity)
            if type(payload.get("revision")) is not int or payload["revision"] != revision:
                raise Conflict("组合已被更新，请刷新并重新核对。")
        cfg = _instruction(payload, previous, now[:10], target)
        if previous and payload["action"] == "flow" and payload["amount"] < 0:
            last = db.execute("SELECT run,digest,day FROM editions WHERE id=? AND revision=? ORDER BY rowid DESC LIMIT 1",
                              (identity,revision)).fetchone()
            pending = sum(e["amount"] for e in cfg["events"] if e["type"] == "flow" and e["date"] > target)
            delta = pending if cfg["events"][-1]["date"] > target else payload["amount"]
            if not last or last["day"] != target or _read_report(last)["cash"] + delta < 0:
                raise ValueError("可用现金不足或最新账本尚未完成。")
        db.execute("INSERT INTO instructions(id,revision,saved,config,request_id,digest) VALUES(?,?,?,?,?,?)",
                   (cfg["id"],revision+1,now,json.dumps(cfg, ensure_ascii=False, allow_nan=False),key,digest))
    return dict(id=cfg["id"], revision=revision+1)


def _read_report(entry) -> dict:
    path = artifact_run_dir(entry["run"], create=False) / "reports" / "intent.json"
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != entry["digest"]:
        raise ValueError("个人组合账本摘要不符，请重新核验。")
    result = json.loads(raw)
    if result["run_id"] != entry["run"] or result["date"] != entry["day"]:
        raise ValueError("组合日期或编号不一致。")
    return result


def portfolios(db):
    return [dict(id=r["id"], revision=r["revision"], saved=r["saved"],
                 name=json.loads(r["config"])["name"], mode=json.loads(r["config"])["mode"])
            for r in db.execute("SELECT id,revision,saved,config FROM instructions AS i "
                                "WHERE revision=(SELECT MAX(revision) FROM instructions WHERE id=i.id) ORDER BY rowid DESC")]


def payload(identity="", run="", revision=None) -> dict:
    live = not run and revision is None
    target = data_update.latest_complete_session()
    sessions = data_update.trading_sessions().strftime("%Y-%m-%d")
    result = dict(today=stamp()[:10], target=target, portfolios=[], history=[], report=None, config=None,
                  sessions=[d for d in sessions if d <= target][-121:])
    db = _db()
    if db is None:
        if run or identity:
            raise FileNotFoundError(identity)
        return result
    with closing(db):
        result["portfolios"] = portfolios(db)
        if not identity and not run and not result["portfolios"]:
            return result
        if not identity:
            portfolios_by_mode = result["portfolios"]
            identity = min(portfolios_by_mode, key=lambda p: {"track": 0, "manual": 1}.get(p["mode"], 2))["id"]
        entries = db.execute("SELECT * FROM editions WHERE id=? ORDER BY rowid DESC", (identity,)).fetchall()
        result["history"] = [dict(run=r["run"],date=r["day"],revision=r["revision"]) for r in entries]
        selected = next((r for r in entries if r["run"] == run), None) if run else None
        if run and not selected:
            raise FileNotFoundError(run)
        revision,cfg = _lookup(db,identity,selected["revision"] if selected else revision)
        result.update(revision=revision,config=cfg,versions=[dict(r) for r in db.execute(
            "SELECT revision,saved FROM instructions WHERE id=? ORDER BY revision DESC",(identity,))])
        entry = selected or next((e for e in entries if e["revision"] == revision),None)
        failure = db.execute("SELECT message,tried,retry FROM attempts WHERE id=? AND revision=? AND day=?",
                             (identity, revision, cfg.get("end",target))).fetchone()
        if entry:
            report = _read_report(entry)
            if report["id"] != identity or report["revision"] != revision:
                raise ValueError("组合身份不一致。")
            result["report"] = report
            if live and cfg["mode"] != "backtest" and entry["day"] == target:
                from . import daily_report
                current = daily_report._catalog()
                latest = current[0]["run_id"] if current and current[0]["date"] == target else None
                result["score_refresh_pending"] = latest != report["source"].get("report_run")
        if not run and failure:
            result["failure"] = dict(failure)
        result["status"] = ("archived" if run else "blocked" if failure else
                            "ready" if entry and entry["day"] == cfg.get("end",target) else "pending")
        return result

def _inputs(target: str) -> dict | None:
    """Price-only portfolios do not wait for model training or a new close report."""
    from . import daily_report, expert_joint_evolution, market_update
    receipt = expert_joint_evolution._latest_update()
    stages = receipt.get("pipeline", {})
    if receipt.get("target_date") != target or not all(stages.get(k, {}).get("status") == "completed"
                                                        for k in ("raw", "tail")):
        return None
    if receipt.get("local_tail_inputs") != market_update.input_revision():
        return None
    catalog = daily_report._catalog()
    report = None
    if catalog and catalog[0]["date"] == target:
        # Do not bind a superseded alias or an unpublished preview while the
        # replacement account is still being prepared.
        current = daily_report._latest(target, catalog)
        if current.get("run_id") == catalog[0]["run_id"] and current["status"] in ("completed","partial"):
            report = current["run_id"]
    return dict(tail=receipt["local_tail_inputs"], report=report)


def _continuity(previous: dict, report: dict, manual: bool, change_day: str) -> None:
    """Do not retroactively change a settled close when rolling to a new model or price version."""
    actual = {row["date"]: row for row in report["history"]}
    for old in previous["history"]:
        if old["date"] >= change_day and manual:
            continue
        row = actual.get(old["date"])
        if not row or any(abs(row[k]-old[k]) > .01 for k in ("cash", "equity")):
            raise ValueError(f"{old['date']} 账本与已封存版本不一致，保留历史结果。请核对数据版本。")
    def settled(rows):
        return [{k:v for k,v in row.items() if k != "run_id"} for row in rows
                if row["date"] <= previous["date"]]

    for field in ("orders", "trades", "adjustments"):
        if settled(report[field]) != settled(previous[field]):
            raise ValueError("已结算委托、成交或股数调整不一致，保留历史结果。")


def _score_status(report: dict) -> str:
    state = report.get("score_state", "ready")
    return "completed" if state == "ready" else "score_" + state


def _refresh(db, item, target, inputs, *, retry=False):
    identity = item["id"]
    rev, cfg = _lookup(db, identity)
    end = cfg.get("end",target)
    if end < cfg["events"][0]["date"]:
        return "waiting"
    previous = db.execute("SELECT * FROM editions WHERE id=? ORDER BY rowid DESC LIMIT 1",(identity,)).fetchone()
    if (previous and previous["revision"] == rev and previous["day"] == end and cfg["mode"] != "backtest"
            and inputs.get("report", "") is None and _read_report(previous)["source"].get("report_run")):
        return "score_pending"
    # Old reports could permanently bind an empty day. Republish live portfolios
    # once under the new contract, retaining historical runs and frozen trials.
    evaluated_at = stamp()
    opening = None
    signature_fields = dict(config=cfg, inputs=inputs, end=end, score_schema=2, rotation_schema=1)
    if cfg["mode"] == "track":
        following = next((d for d in data_update.trading_sessions().strftime("%Y-%m-%d") if d > end), None)
        if following:
            opening = following + "T09:30:00"
        # Only a waiting model proposal expires. Crossing 09:30 must not cause
        # a previously sealed decision to be recomputed with the same inputs.
        if opening and evaluated_at >= opening and cfg["policy"] == "model" and inputs.get("report") is None:
            signature_fields["missed_open"] = True
    signature = stable_hash(signature_fields)
    if previous and previous["revision"] == rev and (previous["signature"] == signature or cfg["mode"] == "backtest"):
        report = _read_report(previous)
        if db.execute("SELECT 1 FROM attempts WHERE id=? AND revision=?", (identity, rev)).fetchone():
            with db:
                db.execute("DELETE FROM attempts WHERE id=? AND revision=?", (identity, rev))
        return _score_status(report)
    failure = db.execute("SELECT * FROM attempts WHERE id=? AND revision=? AND signature=?",
                         (identity,rev,signature)).fetchone()
    if failure and not retry and (failure["tried"] >= 3 or failure["retry"] > time.time()):
        return "blocked"
    from . import intent_engine
    try:
        context = create_run_context(task="intent-close", as_of_date=end, config=cfg, data_version=signature)
        effective = {**cfg, "events": [e for e in cfg["events"] if e["date"] <= end]}
        if cfg["mode"] == "track":
            effective["_evaluated_at"] = evaluated_at
        if cfg["mode"] != "backtest" and "report" in inputs:
            effective["_live_report"] = inputs["report"] or ""
        if previous and cfg["mode"] != "backtest":
            old = _read_report(previous)
            old_cfg = _lookup(db, identity, previous["revision"])[1]
            # A preference change cannot unlock a historical allocation or re-pin its scores.
            edit_day = cfg["events"][-1]["date"] if cfg["events"] != old_cfg["events"] else "9999-12-31"
            effective.update(_previous=old, _change_day=edit_day)
        result = intent_engine.build(effective, end, context)
        edition = signature
        if cfg["mode"] != "backtest" and inputs.get("report"):
            bound = result["source"].get("report_run")
            if bound and (bound != inputs["report"] or result["source"].get("report_date") != end):
                raise ValueError("当日模型报告未通过组合评分核验。")
            if result["score_state"] == "pending":
                if previous and previous["revision"] == rev and previous["day"] == end:
                    raise ValueError(result["score_message"])
                # Publish the valuation once. Keep the verified input signature
                # available for the completed edition and bounded retries.
                edition = stable_hash(dict(pending_scores=signature))
            elif not bound:
                raise ValueError("当日组合缺少对应收盘报告。")
        if (result["id"] != identity or result["date"] != end or result["run_id"] != context.run_id
                or result["status"] != "ready" or abs(result["cash"]+result["market_value"]-result["equity"]) > .01):
            raise ValueError("组合账本未通过权益与版本核验。")
        if previous and cfg["mode"] != "backtest":
            # Same-close modifications may change only that close. Cash flows also settle at the close.
            _continuity(old, result, rev != previous["revision"], edit_day)
        if _inputs(target) != inputs:
            raise ValueError("行情或评分版本变化，等待重新核验。")
        result.update(revision=rev, signature=edition, generated_at=stamp())
        path = context.subdir("reports") / "intent.json"
        write_json(path, result)
        digest = sha256(path.read_bytes()).hexdigest()
        with db:
            db.execute("BEGIN IMMEDIATE")
            if opening and evaluated_at < opening <= stamp():
                # The proposal crossed the cutoff during the calculation.
                return "pending"
            if _lookup(db,identity)[0] != rev:
                return "pending"
            db.execute("INSERT INTO editions(run,id,revision,day,signature,digest,created) VALUES(?,?,?,?,?,?,?)",
                       (context.run_id,identity,rev,end,edition,digest,stamp()))
            db.execute("DELETE FROM attempts WHERE id=?", (identity,))
        return _score_status(result)
    except (ValueError, RuntimeError, OSError, LookupError, TypeError, ArithmeticError, sqlite3.Error) as exc:
        LOG.exception("Personal close failed for %s revision %s", identity, rev)
        tried = 1 if retry or not failure else failure["tried"]+1
        message = str(exc)[:260] if isinstance(exc,ValueError) else f"账本暂不可用（{type(exc).__name__}），请检查日志。"
        with db:
            db.execute("INSERT OR REPLACE INTO attempts(id,revision,day,signature,tried,retry,message) "
                       "VALUES(?,?,?,?,?,?,?)",(identity,rev,end,signature,tried,time.time()+tried*60,message))
        return "blocked"


def run_once() -> dict:
    from .evidence_build import _lock
    if not (ROOT / "accounts.sqlite3").is_file():
        return dict(status="idle", count=0)
    with _lock(ROOT / ".scheduler.lock"), closing(_db(True)) as db:
        items = portfolios(db)
        target = data_update.latest_complete_session()
        inputs = _inputs(target)
        if not inputs:
            return dict(status="waiting", date=target, count=len(items), message="等待行情和复权核验。")
        states = {}
        for item in items:
            try:
                states[item["id"]] = _refresh(db, item, target, inputs)
            except (OSError, ValueError, sqlite3.Error, LookupError, TypeError) as error:
                LOG.exception("Cannot load portfolio %s: %s", item["id"], type(error).__name__)
                states[item["id"]] = "blocked"
        counts = {state:list(states.values()).count(state) for state in
                  ("score_pending","score_partial","score_unavailable","waiting","blocked")}
        partial = any(value not in ("completed", "waiting") for value in states.values())
        return dict(status="partial" if partial else "completed", date=target,
                    count=len(items), states=states, **counts)


def request_retry(identity: str, revision: int):
    if not isinstance(identity, str) or not ID.fullmatch(identity) or type(revision) is not int:
        raise ValueError("请指定组合和版本。")
    with closing(_db(True)) as db, db:
        db.execute("UPDATE attempts SET tried=0,retry=0 WHERE id=? AND revision=?", (identity, revision))
        if _lookup(db,identity)[0] != revision:
            raise Conflict("只能重试最新版本。")
    return dict(id=identity, revision=revision)
