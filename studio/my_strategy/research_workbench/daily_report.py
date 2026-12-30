"""Publish an immutable after-close report only after all dated inputs agree."""
from __future__ import annotations

import argparse
from copy import deepcopy
from contextlib import contextmanager
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
import json
import logging
from pathlib import Path
import re
import sqlite3
import threading
import time
from urllib.parse import parse_qs

import pandas as pd

from my_strategy.core.paths import ARTIFACT_ROOT, artifact_run_dir
from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.model_registry.registry import read_only_registry
from . import data_update, expert_joint_evolution, market_update
from .evidence_build import _lock
from .runner import _write_table, write_json

ROOT = ARTIFACT_ROOT / "daily_reports"
VERSION = 2
MAX_ATTEMPTS = 3
STAGES = {"core": "模拟持仓与市场", "review": "复盘", "evolution": "模型进化", "shadow": "动态仓位对照",
          "challenger": "封存候选模拟", "recap": "收盘复盘", "exports": "日报导出"}
FORMATS = {"html": "text/html; charset=utf-8", "pdf": "application/pdf",
           "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}
ACCOUNTS = ("production", "research_best")
LOG = logging.getLogger(__name__)


class ReviewEvidenceError(ValueError):
    """The dated review no longer matches its underlying per-stock evidence."""


@lru_cache(maxsize=64)
def _review_digest(path: Path, signature: tuple) -> str:
    """Cache by file identity, length and nanosecond timestamps, never by run ID alone."""
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _account_ledgers(source: dict) -> str | dict[str, str]:
    """Keep the original single-run contract unless two distinct full-pool runs are sealed."""
    shared = source["ledger_run_id"]
    if "ledger_run_ids" not in source:
        return shared
    runs = source["ledger_run_ids"]
    if (not isinstance(runs, dict) or set(runs) != set(ACCOUNTS)
            or runs["research_best"] != shared or runs["production"] == shared
            or not all(isinstance(key, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", key)
                       for key in runs.values())):
        raise ReviewEvidenceError("生产与研究账本的身份映射无效。")
    return runs


def role_ledger(source: dict, role: str) -> str:
    """Resolve a report's original account without consulting mutable aliases."""
    if role not in ACCOUNTS:
        raise ValueError("未知的日报账户。")
    runs = _account_ledgers(source)
    return runs[role] if isinstance(runs, dict) else runs


def _verify_split_accounts(source: dict, accounts: dict) -> None:
    if "ledger_run_ids" not in source and not source.get("only_role"):
        return
    for role in ACCOUNTS:
        account = accounts[role]
        if account.get("status") != "ready":
            continue
        version = source["versions"][role]
        arm = "baseline" if role == "production" and source.get("native_baseline") else "candidate"
        if (source.get("only_role",role) != role or account.get("ledger_run_id") != role_ledger(source, role)
                or account.get("arm") != arm
                or not version.get("package_id") or account.get("package_id") != version["package_id"]
                or not version.get("revision") or account.get("lifecycle_revision") != version["revision"]):
            raise ReviewEvidenceError("日报账户与独立账本或生产版本不一致。")


def _verify_review(review: dict, run_id: str, day: str, ledger: str | dict[str, str]) -> None:
    for role in ACCOUNTS:
        if role not in review:
            continue
        proof = review[role].get("evidence") or {}
        expected = ledger.get(role) if isinstance(ledger, dict) else ledger
        if (not expected or not isinstance(run_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", run_id)
                or proof.get("run_id") != run_id or proof.get("date") != day or proof.get("ledger_run_id") != expected):
            raise ReviewEvidenceError("复盘明细的日期、来源或账本版本不一致。")
        path = artifact_run_dir(run_id, create=False) / "reports" / "review" / f"{role}.parquet"
        try:
            stat = path.stat()
            signature = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            digest = _review_digest(path, signature)
        except OSError as exc:
            raise ReviewEvidenceError("复盘明细缺失或暂时不可读。") from exc
        if digest != proof.get("sha256"):
            raise ReviewEvidenceError("复盘明细与发布校验码不符。")


def _read(name: str, fallback):
    path = ROOT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else fallback


def _versions() -> dict:
    """Only an applied strategy revision changes the account, never background research progress."""
    from my_strategy.model_registry import strategy_lifecycle

    def select(record, *keys):
        return {k: (record or {}).get(k) for k in keys}

    versions = {}
    for role in ACCOUNTS:
        try:
            versions[role] = select(strategy_lifecycle.resolve(role), "package_id", "revision")
        except market_update._STAGE_ERRORS:
            if role == "production":
                raise
            LOG.exception("Cannot verify research alias")
            versions[role] = select({}, "package_id", "revision")
    return versions


def _source(day: str) -> dict:
    """Fail closed on stale prices, incomplete score/market work or a changed input receipt."""
    update = expert_joint_evolution._latest_update()
    if update.get("target_date") != day:
        raise ValueError("等待目标交易日的收盘数据校验完成。")
    if market_update.strategy_changed(update):
        raise ValueError("策略版本已变化，等待重建该日评分和账本。")
    stages = update.get("pipeline") or {}
    for key, title in (("raw", "行情与基准"), ("tail", "后复权与成交参考"), ("evidence", "结构证据"),
                       ("replay", "评分与回测"), ("ledger", "交易账本"), ("market", "市场视图")):
        stage = stages.get(key) or {}
        if stage.get("status") != "completed":
            raise ValueError(f"等待{title}完成，暂不发布操作预案。")
        # Older receipts did not repeat the date on every stage.
        if stage.get("date", day) != day or (stage.get("result") or {}).get("date", day) != day:
            raise ValueError(f"{title}回执与收盘日期不一致，等待重新核验。")
    if update.get("local_tail_inputs") != market_update.input_revision():
        raise ValueError("收盘后行情或日历输入已变化，等待重新核验。")
    sessions = data_update.trading_sessions().strftime("%Y-%m-%d").tolist()
    i = sessions.index(day)
    prior_day = sessions[i-1] if i else None
    history = [entry for entry in _catalog() if entry["date"] < day]
    prior = next((entry for entry in history if entry["date"] == prior_day), None)
    prior_run = None
    if prior:
        try:
            prior_run = _load_core(prior)["run_id"]
        except (ValueError, KeyError, OSError):
            LOG.warning("Prior close report is unverifiable for %s; skipping reconciliation", prior_day)
    market = stages["market"].get("result") or {}
    replay = stages["replay"].get("result") or {}
    ledger = stages["ledger"].get("result") or {}
    channels = replay.get("channels") or {}
    frozen = (market.get("frozen_strategies") or {}).get("selections") or {}
    for role in ACCOUNTS:
        if ledger.get("only_role", role) != role:
            continue
        channel = channels.get(role) or {}
        if channel.get("status") != "completed":
            continue  # The native incumbent may use a separately verified baseline.
        view = frozen.get(role) or {}
        if (not channel.get("model_id") or channel.get("end") != day
                or (view.get("status") == "completed" and view.get("model_id") != channel["model_id"])):
            raise ValueError("市场策略与收盘评分日期或模型不一致。")
    if "channels" in replay:
        role = ledger.get("only_role", "research_best")
        if role == "production" and ledger.get("native_baseline"):
            if not replay.get("native_model_id") or replay["native_model_id"] != ledger.get("native_model_id"):
                raise ValueError("独立基线与回放版本不一致。")
            replay = dict(replay, model_id=replay["native_model_id"])
        else:
            replay = (replay["channels"] or {}).get(role) or {}
        if replay.get("status") != "completed":
            raise ValueError("日报对应策略回放尚未完成。")
    evidence = stages["evidence"].get("result") or {}
    if not (replay.get("model_id") and ledger.get("run_id") and market.get("revision") and evidence.get("revision")):
        raise ValueError("收盘回执缺少策略、账本或数据版本。")
    if market.get("date") != day or replay.get("end") != day or evidence.get("latest_date") != day:
        raise ValueError("市场、评分和证据日期不一致。")
    source = {"schema": VERSION, "account_evidence_revision": 2,
            "date": day, "next_day": sessions[i+1] if i+1 < len(sessions) else None,
            "prior_day": prior_day, "prior_run_id": prior_run, "previous_missing": bool(history and not prior_run),
            "ledger_run_id": ledger["run_id"], "versions": _versions(),
            "model_id": replay["model_id"], "revision": market["revision"],
            "evidence": evidence["revision"], "inputs": stable_hash(update["local_tail_inputs"])}
    if "ledger_run_ids" in ledger:
        source["ledger_run_ids"] = ledger["ledger_run_ids"]
        _account_ledgers(source)
        if channels:
            production = channels.get("production") or {}
            if production.get("status") != "completed":
                raise ValueError("独立生产账本缺少当日生产评分。")
            source["production_model_id"] = production["model_id"]
    if ledger.get("only_role"):
        if ledger["only_role"] != "production" or "ledger_run_ids" in source:
            raise ValueError("生产独立发布来源冲突。")
        source.update(only_role="production", native_baseline=bool(ledger.get("native_baseline")))
    if ledger.get("native_ledger"):
        source.update(native_baseline=True, native_model_id=ledger["native_model_id"],
                      ledger_run_ids={"production":ledger["native_ledger"], "research_best":ledger["run_id"]})
        _account_ledgers(source)
    current = source["versions"]["production"]
    if (channels and not source.get("only_role") and current.get("package_id")
            and current["package_id"] == source["versions"]["research_best"].get("package_id")):
        production = channels.get("production") or {}
        if production.get("status") != "completed" or production.get("model_id") != source["model_id"]:
            raise ValueError("共享策略包的生产与研究评分版本不一致。")
    for entry in _catalog() if current.get("package_id") else ():
        if entry["date"] != day:
            continue
        prior_report = _load_core(entry)
        prior_live = prior_report["accounts"].get("production", {})
        if prior_live.get("status") != "ready":
            continue
        if (prior_live.get("package_id"), prior_live.get("lifecycle_revision")) != (
                current.get("package_id"), current.get("revision")):
            source["handover_run_id"] = entry["run_id"]
        elif prior_id := prior_report["source"].get("handover_run_id"):
            source["handover_run_id"] = prior_id
        # Preserve pre-upgrade fingerprints only when all operational inputs still agree.
        archived = prior_report["source"]
        registered = {k: v for k, v in archived["versions"].items() if k not in {"training", "round", "candidate"}}
        if dict(archived, versions=registered) == source:
            return archived
        break
    return source


def _catalog() -> list:
    return _read("index.json", {"reports": []})["reports"]


def _file(entry: dict, filename: str) -> bytes:
    run_id = entry["run_id"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", run_id):
        raise ValueError("日报标识无效。")
    root = artifact_run_dir(run_id, create=False)
    try:
        contents = (root / "reports" / filename).read_bytes()
    except FileNotFoundError as exc:
        raise ValueError("日报存档缺失，请重新生成。") from exc
    if entry["files"].get(filename) != sha256(contents).hexdigest():
        raise ValueError("日报内容与发布校验码不符，已阻止读取。")
    return contents


def _load_core(entry: dict) -> dict:
    """Verify the account snapshot without requiring its optional review sidecar."""
    report = json.loads(_file(entry, "daily_core.json" if entry.get("preview") else "daily_report.json"))
    if entry.get("preview"):
        report["status"] = "partial"
        _protect_rotation(report, entry["run_id"])
    if any(report.get(k) != entry[k] for k in ("date", "status", "run_id")):
        raise ValueError("日报索引与快照不一致。")
    _verify_split_accounts(report.get("source", {}), report.get("accounts", {}))
    return report


def _load(entry: dict) -> dict:
    report = _load_core(entry)
    if report.get("schema", 1) >= 2 and report.get("review"):
        review_run = entry.get("stages", {}).get("review", {}).get("run_id", report["run_id"])
        _verify_review(report["review"], review_run, report["date"], _account_ledgers(report["source"]))
    return report


def _verify(entry: dict) -> dict:
    report = _load(entry)
    if not entry.get("exports_ready", True):
        return report
    for role, account in report.get("accounts", {}).items():
        if role in ACCOUNTS and account["status"] == "ready":
            for fmt in FORMATS:
                _file(entry, f"{role}.{fmt}")
    return report


def _generate(context, source: dict, previous: dict | None) -> dict:
    from . import close_portfolio, daily_insights, daily_risk, score_consistency
    day, ledger = source["date"], source["ledger_run_id"]
    market, prices, opening = daily_insights.market(day, source["revision"])
    daily_insights.add_limits(market, ledger, day)
    prior = previous
    if source.get("handover_run_id"):
        entry = next(e for e in _catalog() if e["run_id"] == source["handover_run_id"])
        prior = {"accounts":{**(previous or {}).get("accounts", {}),
                            "production":_load_core(entry)["accounts"]["production"]}}
    if source.get("only_role"):
        from . import stock_chart_api
        selection = None if source.get("native_baseline") else "production"
        run, archive = close_portfolio._open_ledger(ledger, day, selection)
        account = close_portfolio._account(run, archive, "production", day, source["next_day"],
                    (prior or {}).get("accounts", {}).get("production"),
                    data_update.trading_sessions().strftime("%Y-%m-%d").tolist(), stock_chart_api._roster_names())
        accounts = {"production":account, "research_best":close_portfolio._blocked("",day,"研究账本待恢复。")}
    else:
        options = {"native_baseline":True} if source.get("native_baseline") else {}
        accounts = close_portfolio.build_accounts(_account_ledgers(source), day, source["next_day"], prior, **options)
    prior_live = (prior or {}).get("accounts", {}).get("production")
    if (source.get("previous_missing") and not source.get("handover_run_id")
            or previous and (not prior_live or prior_live.get("status") != "ready")):
        accounts["production"] = close_portfolio._blocked(role_ledger(source,"production"),day,
                                                           "前日生产账户缺失，暂停续算，禁止重置持仓。")
    _verify_split_accounts(source, accounts)
    score_consistency.verify_close(source, accounts)
    if not any(a.get("status") == "ready" for a in accounts.values()):
        raise ValueError("两套模拟账本都未通过核验。" + accounts["production"].get("message", ""))
    _rotation_deadline(dict(accounts=accounts, date=day, next_day=source["next_day"]), _now())
    risk_center = daily_risk.enrich(accounts, market, source, previous)
    alerts = []
    for role, account in accounts.items():
        if account["status"] != "ready":
            alerts.append(dict(level="error", account=role, title="生产策略" if role == "production" else "研究最优",
                               message=account["message"]))
        elif account["plan"]["status"] == "blocked":
            alerts.append(dict(level="warning", account=role, title=account["label"], message=account["plan"]["message"]))
    if not source["next_day"]:
        alerts.append(dict(level="error", title="交易日历不足", message="未找到下一交易日，已暂停生成调仓预案。"))
    if source.get("previous_missing"):
        alerts.append(dict(level="warning", title="上期日报缺失", message="无法核验上一交易日预案，本日仅展示已核验账本。"))
    from . import direct_release
    report = dict(schema=VERSION, run_id=context.run_id, date=day, next_day=source["next_day"], created_at=context.created_at,
                status="partial" if alerts else "ready", source=source, accounts=accounts, market=market,
                alerts=alerts, previous_run_id=previous["run_id"] if previous else None, risk_center=risk_center,
                _review_data=(prices, opening))
    if direct_release.enabled():
        # The alias controls which account is visible. Its observation history is optional.
        report["direct"] = {"enabled": True, "state": "pending", "reason": "等待核验交接观察记录。"}
    return report


def _analytics(context, source: dict, previous: dict | None, report: dict, review_data, state: dict) -> None:
    """Attach independently checkpointed research results. No extension can unblock an account."""
    from . import daily_insights, daily_risk, daily_shadow, evolution_review

    day, ledger = source["date"], source["ledger_run_id"]
    accounts, market = report["accounts"], report["market"]
    extras = {}

    def review():
        prices, opening = review_data or daily_insights.market(day, source["revision"])[1:]
        if source.get("native_baseline") and "ledger_run_ids" in source:
            value = {}
            for role, account in accounts.items():
                value.update(daily_insights.review(role_ledger(source, role), {role:account},
                                                  prices, opening, context=context))
        else:
            value = daily_insights.review(_account_ledgers(source), accounts, prices, opening, context=context)
        missing = [a.get("label", key) for key, a in accounts.items() if a.get("status") == "ready"
                   and a.get("arm") and not value.get(key, {}).get("evidence")]
        if missing:
            value.update(status="unavailable", message="、".join(missing) + "缺少评分明细，保留其他账户复盘。")
        return value

    def recap():
        from . import daily_recap
        return daily_recap.build(context, source, accounts, market, extras)

    def evolution():
        from . import direct_release
        direct = direct_release.context(report=report, history=True) if report.get("direct") else None
        value = evolution_review.for_execution(
            evolution_review.build(day, review=extras["review"], accounts=accounts), direct)
        if direct:
            value["direct"] = direct
        return value

    def run(key, operation, *dependencies):
        # If a missing upstream analysis becomes available, refresh only its consumers.
        inputs = {name: state["stages"][name].get("files") for name in dependencies}
        result = _component(state, key, operation, inputs)
        step = state["stages"][key]
        if step["status"] in {"retrying", "blocked"}:
            report["alerts"].append(dict(level="warning", title=STAGES[key], message=step["message"]))
        return result

    extras["review"] = run("review", review, "core")
    extras["evolution"] = run("evolution", evolution, "core", "review")
    if direct := extras["evolution"].pop("direct", None):
        report["direct"] = direct
    for role, monitor in extras["evolution"].get("monitoring", {}).items():
        daily_risk.include_monitor(report.get("risk_center", {}).get(role), monitor)
    extras["shadow"] = run("shadow", lambda: daily_shadow.compare(
        context, ledger, day, source["revision"], previous=previous))
    challenger = run("challenger", lambda: daily_shadow.challenger(
        context, ledger, extras["evolution"]), "evolution")
    extras["shadow"]["challenger"] = challenger
    report["recap"] = run("recap", recap, "core", "review", "evolution", "shadow", "challenger")
    report.update(extras)


def _publish_files(context, report: dict) -> dict:
    from . import daily_exports
    folder = context.subdir("reports")
    write_json(folder / "market_analysis.json", report["market"])
    write_json(context.subdir("risk") / "risk_report.json",
               {k: {"risks": a.get("risks", []), "risk": report["review"].get(k, {}).get("risk"),
                    "monitoring": report.get("evolution", {}).get("monitoring", {}).get(k),
                    "status": a["status"], "message": a["message"]} for k, a in report["accounts"].items()})
    for key, account in report["accounts"].items():
        if account["status"] != "ready":
            continue
        plan = account["plan"]
        target = [i for i in plan["items"] if (i.get("target_weight") or 0) > 0]
        for group, name, rows in (("portfolio", "holdings", account["positions"]),
                                  ("portfolio", "next_session_plan", plan["items"]),
                                  ("portfolio", "target_positions", target),
                                  ("attribution", "daily_contribution", account["attribution"])):
            _write_table(context.subdir(group, key) / f"{name}.parquet", pd.DataFrame(rows))
        for fmt in FORMATS:
            data = daily_exports.generate(report, key, fmt)
            if not data:
                raise ValueError("日报导出文件为空。")
            path = folder / f"{key}.{fmt}"
            temp = path.with_suffix(f".{fmt}.tmp")
            temp.write_bytes(data)
            temp.replace(path)
    write_json(folder / "daily_report.json", report)
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()}
    write_json(context.subdir("validation") / "verification.json",
               {"run_id": context.run_id, "status": report["status"], "files": hashes,
                "accounts": {k: a["status"] for k, a in report["accounts"].items()}})
    return hashes


def _now() -> str:
    return datetime.now(data_update.SHANGHAI).isoformat(timespec="seconds")


def _checkpoint(run_id: str, key: str, content: dict) -> dict:
    path = artifact_run_dir(run_id, create=False) / "reports" / f"daily_{key}.json"
    write_json(path, content)
    return {path.name: sha256(path.read_bytes()).hexdigest()}


def _pending(key: str) -> dict:
    return dict(status="pending", message=f"等待{STAGES[key]}。", attempts=0,
                max_attempts=MAX_ATTEMPTS, next_retry_at=None)


def _failure(step: dict, message: str) -> None:
    remaining = step["attempts"] < MAX_ATTEMPTS
    stamp = time.time() + 60 * step["attempts"]
    step.update(status="retrying" if remaining else "blocked", message=message[:250],
                retry_after=stamp if remaining else None,
                next_retry_at=datetime.fromtimestamp(stamp, data_update.SHANGHAI).isoformat(timespec="seconds")
                if remaining else None)


def _component(state: dict, key: str, operation, inputs: dict) -> dict:
    """Reuse verified results only for the same source and same upstream checkpoints."""
    stages = state["stages"]
    step = stages[key]
    if step.get("inputs", inputs) != inputs:
        step = stages[key] = _pending(key)
    if step["status"] == "running" and step["attempts"] >= MAX_ATTEMPTS:
        _failure(step, f"{STAGES[key]}执行中断，已达自动重试上限。")
    if (step["status"] in {"completed", "skipped", "blocked"}
            or (step.get("retry_after") or 0) > time.time()):
        if step.get("files"):
            try:
                cached = json.loads(_file(step, f"daily_{key}.json"))
                if key == "review":
                    _verify_review(cached, step["run_id"], state["date"], _account_ledgers(state))
                return cached
            except ValueError:
                LOG.exception("Invalid %s checkpoint", key)
                step = stages[key] = _pending(key)
        elif step["status"] in {"blocked", "retrying"}:
            if key == "core":
                raise ValueError(step["message"])
            return {} if key in {"review", "exports"} else dict(status="unavailable", message=step["message"])

    step.update(status="running", attempts=step["attempts"] + 1, inputs=inputs, run_id=state["run_id"],
                message=f"正在生成{STAGES[key]}。", started_at=_now(), next_retry_at=None, retry_after=None)
    step.pop("files", None)
    state["message"] = step["message"]
    write_json(ROOT / "state.json", state)
    try:
        result = operation()
        if not isinstance(result, dict):
            raise ValueError(f"{STAGES[key]}缺少结果。")
        if key == "review":
            _verify_review(result, step["run_id"], state["date"], _account_ledgers(state))
        if key != "exports":
            step["files"] = _checkpoint(state["run_id"], key, result)
        errors = [a.get("message", "账户不可用") for a in result.get("accounts", {}).values()
                  if a.get("status") != "ready"] if key == "core" else []
        if key == "core":
            errors.extend(a["plan"]["message"] for a in result.get("accounts", {}).values()
                          if (a.get("plan") or {}).get("recoverable"))
        if errors:
            _failure(step, "；".join(errors))
        elif result.get("status") == "unavailable" and key == "challenger":
            step.update(status="skipped", message=result["message"])
        elif result.get("status") in {"unavailable", "failed", "blocked"}:
            _failure(step, result.get("message") or f"{STAGES[key]}不可用。")
        else:
            step.update(status="completed", message=f"{STAGES[key]}已核验。")
    except Exception as exc:
        LOG.exception("Daily %s failed for %s", key, state["run_id"])
        info = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        _failure(step, f"{STAGES[key]}未完成（{info}）。")
        if key == "core":
            raise
        result = {} if key in {"review", "exports"} else dict(status="unavailable", message=step["message"])
    step["finished_at"] = _now()
    write_json(ROOT / "state.json", state)
    return result


def _check_source(source: dict) -> None:
    day = source["date"]
    if data_update.latest_complete_session() != day or _source(day) != source:
        raise ValueError("日报生成期间收盘输入发生变化，已阻止发布。")


def _rotation_deadline(report: dict, now: str, *, check_only: bool = False) -> None:
    """A late first publication cannot acquire a past opening fill or forward-test credit."""
    account = report.get("accounts", {}).get("production", {})
    view = account.get("flexible") or {}
    opening = report.get("next_day")
    if not opening or now[:16] < opening + "T09:30" or view.get("mode") not in ("active", "shadow", "fixed"):
        return
    if check_only:
        raise ValueError("发布时已越过次日开盘，须重新核验调仓预案。")
    reason = "发布时已过下一交易日开盘，停止新增换仓和并行计数，未回填成交。"
    plan = account["plan"]
    if plan.get("status") == "ready":
        account["plan"] = dict(status="hold", signal_date=report["date"], execution_date=opening,
                               next_rebalance_date=plan.get("next_rebalance_date"), items=[], message=reason)
        if not account.get("continuation"):
            account["continuation"] = dict(anchor=account["start"], slots={}, settlements=[],
                source_ledger=account["ledger_run_id"], execution_package_id=account["package_id"],
                execution_revision=account["lifecycle_revision"],
                base=dict(ledger=account["ledger_run_id"], arm=account["arm"], through=report["date"]))
    account.pop("_flexible", None)
    account["flexible"] = dict(mode="blocked", as_of=report["date"], message=reason)


def _protect_rotation(report: dict, core_id: str) -> bool:
    """A repair inherits the first published decisions, including missed-open cancellations."""
    account = report.get("accounts", {}).get("production", {})
    if not account.get("flexible"):
        return False
    sealed = next((e for e in reversed(_catalog()) if not e.get("preview") and e["date"] == report["date"]
                   and e.get("stages", {}).get("core", {}).get("run_id") == core_id), None)
    if sealed:
        report["accounts"]["production"] = _load_core(sealed)["accounts"]["production"]
        return True
    _rotation_deadline(report, _now())
    return False


def _build(context, source: dict, previous: dict | None, state: dict) -> dict:
    stages = state["stages"]
    review_data = None

    def core():
        nonlocal review_data
        value = _generate(context, source, previous)
        review_data = value.pop("_review_data", None)
        return value

    report = _component(state, "core", core, {})
    # Reusing a published core to repair a failed optional review must leave its orders intact.
    sealed = _protect_rotation(report, stages["core"]["run_id"])
    _check_source(source)
    step = stages["core"]
    state["preview"] = dict(run_id=step["run_id"], date=source["date"], fingerprint=state["fingerprint"],
                            status="partial", exports_ready=False, preview=True, files=step["files"])
    write_json(ROOT / "state.json", state)

    report.update(run_id=context.run_id, created_at=context.created_at)
    report.setdefault("alerts", [])
    core_ready = report["status"] == "ready" and not report["alerts"]
    _analytics(context, source, previous, report, review_data, state)
    if report["alerts"]:
        report["status"] = "partial"
    # An export belongs to this exact edition. Previously published files remain immutable.
    if stages["exports"]["status"] == "completed":
        stages["exports"] = _pending("exports")
    files = _component(state, "exports", lambda: _publish_files(context, report), {})
    if not files:
        report["status"] = "partial"
        report["alerts"].append(dict(level="warning", title="日报导出", message=stages["exports"]["message"]))
        files = _checkpoint(context.run_id, "report", report)
    _check_source(source)
    secondary = any(stages[k]["status"] in {"blocked", "retrying"} for k in ("evolution", "shadow", "challenger"))
    core_ready = core_ready and all(stages[k]["status"] == "completed" for k in ("core", "review", "recap", "exports"))
    return dict(run_id=context.run_id, date=source["date"], status=report["status"], fingerprint=state["fingerprint"],
                core_status="completed" if core_ready else "partial", secondary_pending=secondary,
                files=files, stages=stages, rotation_sealed=sealed, exports_ready=stages["exports"]["status"] == "completed")


def _challenger_recovery(day: str, report: dict, steps: dict) -> str | None:
    """Allow one fresh retry budget per verified input, including legacy missing-tape failures."""
    from . import daily_shadow, latent_api
    step = steps.get("challenger", {})
    if (step.get("status") not in {"blocked", "retrying"}
            or "结束日期缺少已核验的全量 RAG 续接输入" not in step.get("message", "")):
        return None
    try:
        evidence = daily_shadow.challenger_evidence(day, report.get("evolution", {}))
    except (KeyError, OSError, ValueError, TypeError, sqlite3.Error, latent_api.RouteError) as exc:
        LOG.debug("Challenger evidence unavailable for %s: %s", day, exc)
        return None
    return evidence if evidence != step.get("replay_evidence") else None


def _execute(*, retry: bool = False) -> dict:
    day = data_update.latest_complete_session()
    try:
        source = _source(day)
    except ValueError as exc:
        return dict(date=day, status="pending", message=str(exc))
    fingerprint = stable_hash(source)
    catalog = _catalog()
    last = _read("state.json", {})
    if last.get("fingerprint") != fingerprint:
        last = {}
    retry = retry or last.get("retry_requested", False)
    if catalog and catalog[0]["fingerprint"] == fingerprint:
        entry = catalog[0]
        try:
            report = _verify(entry)
            steps = last.get("stages") or entry.get("stages", {})
            evidence = _challenger_recovery(day, report, steps) if not retry else None
            due = any(step.get("status") == "retrying" and step["retry_after"] <= time.time()
                      for step in steps.values())
            if report["status"] == "ready" or (
                steps and not retry and not due and not evidence and last.get("status") not in {"running", "blocked"}
            ):
                return _summary(entry)
            last.setdefault("stages", deepcopy(steps))
            if evidence:
                last["stages"]["challenger"] = dict(_pending("challenger"), replay_evidence=evidence)
        except ReviewEvidenceError:
            LOG.exception("Rebuilding invalid review evidence")
            last.setdefault("stages", deepcopy(entry.get("stages", {})))["review"] = _pending("review")
        except ValueError:
            LOG.exception("Rebuilding invalid daily report")
            if last.get("status") not in {"running", "blocked"}:
                last = {}

    # A crash in an add-on spends that add-on's allowance, never the allowance for core publication.
    interrupted = last.get("status") == "running" and any(
        step["status"] == "running" for key, step in last.get("stages", {}).items() if key != "core")
    attempts = 0 if retry or interrupted or last.get("status") == "partial" else last.get("attempts", 0)
    if last.get("status") in {"blocked", "running"} and (
        attempts >= MAX_ATTEMPTS or (attempts and last.get("retry_after", 0) > time.time())
    ):
        if last["status"] == "running":
            last.update(status="blocked", message="日报任务已中断，已达到自动重试上限。")
            write_json(ROOT / "state.json", last)
        return last
    stages = {key: (last.get("stages") or {}).get(key, _pending(key)) for key in STAGES}
    if last.get("status") == "blocked" and stages["core"]["status"] == "retrying":
        stages["core"]["retry_after"] = 0
    for key, step in stages.items():
        if retry and step["status"] not in {"completed", "skipped"}:
            stages[key] = _pending(key)
    state = dict(date=day, status="running", fingerprint=fingerprint, ledger_run_id=source["ledger_run_id"],
                 attempts=attempts+1, stages=stages,
                 started_at=_now(), message="正在核对模拟持仓、次日预案及影子回放。")
    if "ledger_run_ids" in source:
        state["ledger_run_ids"] = source["ledger_run_ids"]
    write_json(ROOT / "state.json", state)
    try:
        prior = next((r for r in catalog if r["run_id"] == source["prior_run_id"]), None)
        previous = _load_core(prior) if prior else None
        context = create_run_context(task="close-daily", as_of_date=day, config=source, data_version=fingerprint)
        state["run_id"] = context.run_id
        entry = _build(context, source, previous, state)
        checked = _verify(entry)
        receipt = expert_joint_evolution._latest_update()
        if (receipt.get("target_date") == day and stable_hash(receipt.get("local_tail_inputs")) == source.get("inputs")
                and receipt["pipeline"]["ledger"]["result"]["run_id"] == source["ledger_run_id"]):
            entry["tail_verified_at"] = ((receipt.get("pipeline") or {}).get("tail") or {}).get("finished_at")
            if receipt.get("job_id"):
                entry["market_job_id"] = receipt["job_id"]
        entry["published_at"] = _now()
        if not entry.pop("rotation_sealed", False):
            _rotation_deadline(checked, entry["published_at"], check_only=True)
        write_json(ROOT / "index.json", {"reports": [entry, *catalog]})
        state.update(_summary(entry))
        state.pop("preview", None)
    except Exception as exc:
        LOG.exception("Daily report publication failed for %s", day)
        info = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        state.update(status="blocked", message=f"收盘日报未发布。{info}"[:250],
                     retry_after=time.time() + 60 * (attempts+1))
    state["finished_at"] = _now()
    write_json(ROOT / "state.json", state)
    return state


def run_once(*, retry: bool = False) -> dict:
    """One writer per warehouse. An interrupted attempt is reclaimed when the OS releases its lock."""
    from . import market_delivery

    ROOT.mkdir(parents=True, exist_ok=True)
    with _lock(ROOT / "publish.lock"), read_only_registry():
        result = _execute(retry=retry)
        if result.get("status") in {"completed", "partial"}:
            # The report is already immutable. Keep downstream read failures out of its retry budget.
            try:
                delivery = market_delivery.reconcile(result)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                LOG.exception("Could not record market checks for %s", result["run_id"])
                delivery = dict(status="blocked", message=f"未能记录市场核对结果（{type(exc).__name__}）。")
            return dict(result, delivery=delivery)
        return result


def request_retry(day: str) -> bool:
    """Queue one manual recovery against today's verified inputs for the existing scheduler."""
    if day != data_update.latest_complete_session() or not ROOT.is_dir():
        return False
    with _lock(ROOT / "publish.lock"), read_only_registry():
        if _latest(day, _catalog())["status"] not in {"partial", "blocked"}:
            return False
        fingerprint = stable_hash(_source(day))
        state = _read("state.json", {})
        if state.get("fingerprint") != fingerprint:
            state = dict(date=day, fingerprint=fingerprint)
        state.update(retry_requested=True, status="queued", message="已排队恢复未完成的日报阶段。")
        write_json(ROOT / "state.json", state)
        return True


def _summary(entry: dict) -> dict:
    ready = entry["status"] == "ready"
    stages = entry.get("stages", {})
    pending = [STAGES[key] for key, step in stages.items() if step["status"] == "retrying" and key in STAGES]
    message = "模拟持仓、操作预案与分析已发布。" if ready else "日报部分可用，请查看风险提示。"
    if pending:
        message = f"日报部分可用，{'、'.join(pending)}等待自动重试。"
    return dict(date=entry["date"], run_id=entry["run_id"], status="completed" if ready else "partial",
                core_status=entry.get("core_status", "completed" if ready else "partial"),
                secondary_pending=entry.get("secondary_pending", False),
                message=message, stages=stages, exports_ready=entry.get("exports_ready", True))


@contextmanager
def scheduler(health: dict):
    stop = threading.Event()

    def loop():
        while not stop.is_set():
            try:
                result = run_once()
                if result.get("status") in {"completed", "partial"}:
                    from . import direct_release
                    try:
                        handover = direct_release.process()
                    except market_update._STAGE_ERRORS as exc:
                        LOG.exception("Model handover unavailable after daily publication")
                        handover = {"state": "blocked", "reason": f"收盘报告已发布，模型交接暂不可用（{type(exc).__name__}）。"}
                    if handover["state"] == "activated":
                        result = dict(result, status="pending", message="研究第一名已接管，正在更新评分、账本及次日预案。")
                    elif handover["state"] == "blocked":
                        result = dict(result, status="partial", message=handover["reason"])
                health.update({k: result.get(k) for k in ("status", "message", "date", "run_id", "delivery")},
                              checked_at=_now())
            except Exception as exc:
                LOG.exception("Daily scheduler")
                health.update(status="blocked", message=f"日报调度未完成（{type(exc).__name__}）。", checked_at=_now())
            stop.wait(45)

    worker = threading.Thread(target=loop, name="close-daily", daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join(timeout=2)


def _latest(day: str, catalog: list) -> dict:
    try:
        with read_only_registry():
            key = stable_hash(_source(day))
    except ValueError as exc:
        return dict(status="pending", date=day, message=str(exc))
    state = _read("state.json", {})
    current = state.get("fingerprint") == key and state["status"] in {"running", "blocked"}
    if current and state.get("preview") and not (
        catalog and catalog[0]["fingerprint"] == key and catalog[0]["run_id"] == state["preview"]["run_id"]
    ):
        try:
            _verify(state["preview"])
            return dict(_summary(state["preview"]), stages=state["stages"], message=state["message"])
        except ValueError as exc:
            return dict(status="blocked", date=day, message=str(exc))
    if catalog and catalog[0]["fingerprint"] == key:
        try:
            _verify(catalog[0])
            summary = _summary(catalog[0])
            if current:
                summary.update(stages=state.get("stages", {}), message=state["message"])
            if state.get("fingerprint") == key and state.get("retry_requested"):
                summary["message"] = state["message"]
            return summary
        except ValueError as exc:
            return dict(status="blocked", date=day, message=str(exc))
    if current:
        return {k: state.get(k) for k in ("date", "status", "message", "stages")}
    return dict(status="pending", date=day, message="等待生成本次收盘日报。")


def stage(day: str) -> dict:
    try:
        return _latest(day, _catalog())
    except (ValueError, OSError, KeyError, TypeError, sqlite3.Error) as exc:
        return dict(status="blocked", date=day, message=f"日报索引无法核验（{type(exc).__name__}）。")


def payload(run_id: str | None = None) -> dict:
    catalog = _catalog()
    day = data_update.latest_complete_session()
    history = [{k: r[k] for k in ("run_id", "date", "status")} for r in catalog]
    selected = next((r for r in catalog if r["run_id"] == run_id), None) if run_id else None
    if selected:
        state = _summary(selected)
    else:
        # A link from the early account view may precede publication to the archive.
        # Only the currently verified preview can be resolved outside that archive.
        state = _latest(day, catalog)
        if run_id and state.get("run_id") != run_id:
            raise FileNotFoundError(run_id)
        selected = next((r for r in catalog if r["run_id"] == state.get("run_id")), None)
        if state.get("run_id") and selected is None:
            preview = _read("state.json", {}).get("preview") or {}
            if preview.get("run_id") == state["run_id"]:
                selected = preview
            else:
                selected = next((r for r in _catalog() if r["run_id"] == state["run_id"]), None)
        if run_id and selected is None:
            raise FileNotFoundError(run_id)
    report = _load(selected) if selected else None
    if report:
        account = report.get("accounts", {}).get("production") or {}
        account.pop("_flexible", None)
        if (not account.get("flexible") and account.get("status") == "ready"
                and account.get("continuation") and catalog and selected == catalog[0]
                and selected["date"] == day and selected.get("files", {}).get("daily_report.json")):
            from . import close_flexible
            account["flexible"] = close_flexible.preview(selected["run_id"], selected["files"]["daily_report.json"])
    status = report["status"] if report else ("unavailable" if state["status"] == "pending" else state["status"])
    return dict(status=status, target_date=day, message=state["message"], history=history, report=report,
                core_status=state.get("core_status"), secondary_pending=state.get("secondary_pending", False),
                stages=state.get("stages") or {}, exports_ready=state.get("exports_ready", False))


def _version_changed(before: dict, after: dict) -> bool:
    return any(before.get(k) != after.get(k) for k in ("model_id", "package_id", "lifecycle_revision"))


def _settled_items(before: dict, after: dict, day: str, role: str) -> list[dict]:
    """Check the next close's signed reconciliation against the frozen budget, orders and actual fills."""
    plan = before["plan"]
    identity = ("cost", "arm", "initial_cash", "start", "commission_bps", "slippage_bps")
    if (not before.get("model_id") or not before.get("package_id")
            or any(before.get(k) is None or before[k] != after.get(k) for k in identity)):
        raise ValueError("预案与结算的账户口径不同。")
    continuation = after.get("continuation") or {}
    # A new close model can take over after the old model's opening instructions were executed.
    if _version_changed(before, after):
        if (role != "production" or continuation.get("anchor") != day
                or not after.get("model_id") or not after.get("package_id")
                or not before.get("lifecycle_revision") or not after.get("lifecycle_revision")
                or continuation.get("prior_package_id") != before["package_id"]
                or continuation.get("prior_revision") != before["lifecycle_revision"]
                or not before.get("ledger_run_id") or not after.get("order_records")):
            raise ValueError("模型交接未提供完整的原预案归属和开盘委托。")
    if continuation and (continuation.get("execution_package_id") != before["package_id"]
                         or continuation.get("execution_revision") != before.get("lifecycle_revision")
                         or continuation.get("source_ledger") != before["ledger_run_id"]):
        raise ValueError("结算未继承原信号账本。")
    reconciliation = after["reconciliation"]
    if reconciliation["status"] not in ("matched", "difference"):
        raise ValueError("结算尚未对账。")
    planned = {i["stock"]: i["delta_shares"] for i in plan["items"] if i["delta_shares"]}
    fills = {}
    for trade in after["trades"]:
        if trade["signal_date"] != plan["signal_date"] or trade["date"] != day:
            raise ValueError("成交日期或信号日不符。")
        sign = {"买入":1, "加仓":1, "卖出":-1, "减仓":-1}[trade["action"]]
        stock = trade["stock"]
        fills[stock] = fills.get(stock, 0) + sign * trade["shares"]
    orders = {}
    for row in after.get("order_records", []):
        if (row["run_id"] != after["ledger_run_id"] or row["signal_date"] != plan["signal_date"]
                or row["date"] != day or row["stock"] in orders):
            raise ValueError("委托来源不一致或重复。")
        orders[row["stock"]] = row
    items = reconciliation["items"]
    seen = set()
    count = 0
    for row in items:
        stock, status = row["stock"], row["order_status"]
        n = row["filled_shares"]
        if (stock in seen or planned.get(stock, 0) != row["planned_shares"] or fills.get(stock, 0) != n
                or status not in (None, "filled", "partial", "rejected", "pretrade_rejected")
                or bool(n) != (status in ("filled", "partial")) or n * planned.get(stock, 0) < 0):
            raise ValueError("预案、成交或对账明细不一致。")
        count += status is not None
        seen.add(stock)
        if "order_records" in after and status:
            order = orders[stock]
            sign = {"BUY":1, "SELL":-1}[order["side"]]
            if (order["status"] != status or order["filled_shares"] * sign != n
                    or sign * planned.get(stock, 0) < 0):
                raise ValueError("委托与对账结果不一致。")
    if (not items or not (planned.keys() | fills.keys()) <= seen or count != after["execution"]["orders"]
            or "order_records" in after and len(orders) != count):
        raise ValueError("结算记录不完整。")
    return items


def _execution(report: dict, role: str, catalog: list, target: str) -> dict | None:
    """Resolve only the dated successor of this exact published close, never a moving model alias."""
    before = report["accounts"][role]
    plan = before["plan"]
    day = plan.get("execution_date")
    if not day or day > target:
        return None
    unknown = dict(status="unverified", items=[])
    entry = next((r for r in catalog if r["date"] == day), None)
    if not entry or day <= report["date"] or report.get("next_day") != day:
        return unknown
    try:
        newer = _load_core(entry)
        source = newer["source"]
        if source["prior_day"] != report["date"]:
            return unknown
        if source["prior_run_id"] != report["run_id"]:
            prior = next((r for r in catalog if r["date"] == report["date"]), None)
            if prior and prior["run_id"] == source["prior_run_id"] and _load_core(prior)["accounts"][role]["status"] == "ready":
                return dict(status="replaced", run_id=prior["run_id"], items=[])
            return unknown
        after = newer["accounts"][role]
        # Same-day model handovers preserve the opening settlement of the outgoing package.
        if role == "production" and source.get("handover_run_id") and _version_changed(before, after):
            original = next((e for e in catalog if e["run_id"] == source["handover_run_id"] and e["date"] == day), None)
            if original is None:
                return unknown
            newer = _load_core(original)
            source = newer["source"]
            after = newer["accounts"][role]
            if source["prior_run_id"] != report["run_id"] or source["prior_day"] != report["date"]:
                return unknown
        if (after.get("status") != "ready" or after.get("as_of") != day
                or role_ledger(report["source"], role) != before["ledger_run_id"]
                or role_ledger(source, role) != after["ledger_run_id"]):
            return unknown
        return dict(status="settled", run_id=newer["run_id"], date=day, items=_settled_items(before, after, day, role))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        LOG.warning("预案 %s 的 %s 执行结果未核验：%s", report["run_id"], role, exc)
        return unknown


def plan_reviews(report: dict, catalog: list, target: str) -> dict:
    """Presentation-only diagnostics. Do not include subsequent fills in daily snapshots or model inputs."""
    from my_strategy.latent_quant.market_evidence import load_market_evidence
    from .daily_risk import proposed_buys

    try:
        evidence = load_market_evidence()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        LOG.warning("预案风险警示证据不可用：%s", exc)
        evidence = None
    results = {}
    for role in ACCOUNTS:
        account = report.get("accounts", {}).get(role, {})
        plan = account.get("plan") or {}
        if (account.get("status") != "ready" or account.get("as_of") != report["date"]
                or plan.get("status") != "ready" or plan.get("signal_date") != report["date"]):
            continue
        results[role] = dict(execution=_execution(report, role, catalog, target), risk=proposed_buys(plan, evidence))
    return results


def last_holdings(target: str, catalog: list) -> dict | None:
    """Keep the latest verified positions separate from today's pending report and signals."""
    # Pin the newest earlier edition first. Failed checks must never resurrect a superseded account.
    entry = next((r for r in catalog if r["date"] < target), None)
    if entry is None or entry.get("status") not in ("ready", "partial"):
        return None
    try:
        report = _load_core(entry)
        accounts = {}
        for role in ACCOUNTS:
            a = report["accounts"].get(role, {})
            if (a.get("status") != "ready" or a.get("as_of") != report["date"] or not a.get("ledger_run_id")
                    or a["ledger_run_id"] != role_ledger(report["source"], role)):
                continue
            fields = ("stock", "name", "shares", "weight", "market_value", "score", "rank")
            accounts[role] = dict(equity=a["equity"], cash=a["cash"], label=a["label"], as_of=a["as_of"],
                                  positions=[{k: r.get(k) for k in fields} for r in a["positions"]])
        if accounts:
            return dict(date=report["date"], run_id=report["run_id"], accounts=accounts)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        LOG.warning("上一份持仓快照无法核验：%s", exc)
    return None


def handle_get(handler, path: str, query: str) -> None:
    args = parse_qs(query, keep_blank_values=True, strict_parsing=True, max_num_fields=3)
    export = path.endswith("/export")
    allowed = {"run", "format", "account"} if export else {"run"}
    if set(args) - allowed or any(len(v) != 1 or not v[0] for v in args.values()):
        raise ValueError("日报请求参数无效。")
    run_id = args.get("run", [None])[0]
    if run_id and not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", run_id):
        raise ValueError("日报标识无效。")
    if not export:
        result = payload(run_id)
        if result["report"]:
            catalog = _catalog()
            report = result["report"]
            result["plan_reviews"] = plan_reviews(report, catalog, result["target_date"])
            account = report.get("accounts", {}).get("production") or {}
            if (not run_id and catalog and catalog[0]["run_id"] == report["run_id"]
                    and report["date"] == result["target_date"] == catalog[0]["date"]
                    and account.get("status") == "ready" and account.get("as_of") == report["date"]
                    and account.get("flexible") and account.get("ledger_run_id")
                    and account["ledger_run_id"] == role_ledger(report["source"], "production")):
                from . import rotation_control
                try:
                    result["rotation_status"] = rotation_control.research_status(account)
                except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                    LOG.warning("调仓研究状态暂不可用：%s", exc)
        elif not run_id:
            result["last_holdings"] = last_holdings(result["target_date"], _catalog())
        handler._json(200, result)
        return
    fmt = args.get("format", [""])[0]
    role = args.get("account", ["production"])[0]
    if not run_id or fmt not in FORMATS or role not in ACCOUNTS:
        raise ValueError("请选择已有日报、模拟账户和导出格式。")
    entry = next((r for r in _catalog() if r["run_id"] == run_id), None)
    if not entry or f"{role}.{fmt}" not in entry["files"]:
        raise FileNotFoundError(run_id)
    _load(entry)
    handler._send(200, _file(entry, f"{role}.{fmt}"), FORMATS[fmt], filename=f"KHQuant-{run_id}-{role}.{fmt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="核验并生成最近完整交易日的模拟组合日报")
    parser.add_argument("--retry", action="store_true", help="重试失败或部分完成的日报，不覆盖成功版本")
    result = run_once(retry=parser.parse_args().retry)
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(0 if result["status"] == "completed" else 1)
