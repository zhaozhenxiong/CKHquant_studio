"""Durable V3-only cutover, close receipts and strictly separate research jobs."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sqlite3
import time as clock
from contextlib import contextmanager
from datetime import datetime, time
from threading import Event, Thread

from my_strategy.core.paths import ARTIFACT_ROOT, ARTIFACT_RUNS_ROOT
from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.model_registry import v3_lifecycle as life
from my_strategy.model_registry.registry import read_only_registry

from . import data_update, latent_api, research_queue
from .evidence_build import _lock
from .runner import write_json

HOME = ARTIFACT_ROOT / "v3_production"
ROOT = ARTIFACT_RUNS_ROOT
MODULE = "my_strategy.research_workbench.v3_runtime"
LOG = logging.getLogger(__name__)
ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, sqlite3.Error, latent_api.RouteError)
DEFAULTS = {"market": False, "research": True, "training": True, "promotion": True}
CLOCK = data_update.SHANGHAI
BUSY = {"running", "starting", "stalled"}


def enabled():
    """A lost registry must fail closed after a completed or interrupted transition."""
    return (HOME / "cutover.json").is_file() or life.enabled()


def settings() -> dict:
    raw = latent_api._read(HOME / "settings.json")
    if (HOME / "settings.json").is_file() and (
        set(raw) != set(DEFAULTS) or any(type(v) is not bool for v in raw.values())
    ):
        raise ValueError("V3 自动化设置损坏，已停止调度。")
    return raw or DEFAULTS.copy()


def configure(options: dict) -> dict:
    if (
        not isinstance(options, dict)
        or not options
        or set(options) - DEFAULTS.keys()
        or any(type(v) is not bool for v in options.values())
    ):
        raise ValueError("只接受已登记的布尔开关。")
    with _lock(HOME / "settings.lock"):
        current = settings() | options
        write_json(HOME / "settings.json", current)
        return current


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def folder(run_id):
    if not isinstance(run_id, str) or not latent_api.ID.fullmatch(run_id):
        raise ValueError("运行编号无效。")
    path = (ROOT / run_id).resolve()
    if path.parent != ROOT.resolve() or path.name != run_id or not path.is_dir():
        raise ValueError("缺少完整运行目录。")
    return path


def read_report(receipt: dict | None = None) -> dict:
    receipt = receipt if receipt is not None else latent_api._read(HOME / "current.json")
    root = folder(receipt["run_id"])
    status = latent_api._read(root / "status.json")
    if status != receipt or status["status"] != "completed":
        raise ValueError("V3 日结回执未完成。")
    path = root / "reports/v3_account.json"
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != status["sha256"]:
        raise ValueError("V3 日结哈希不一致。")
    report = json.loads(content)
    if (
        report["run_id"] != receipt["run_id"]
        or report["production"]["as_of"] != report["date"]
        or report["production"]["ledger_run_id"] != report["run_id"]
    ):
        raise ValueError("V3 账户与日结日期不一致。")
    return report


def channels(registry=None):
    with read_only_registry():
        context = life.context(registry=registry)
    if not context["enabled"] or any(
        context[role]["kind"] != "adaptive_v3" for role in ("production", "research_best")
    ):
        raise ValueError("V3 通道未通过核验，禁止退回旧模型。")
    return context


def _channel(row):
    result = {
        k: row.get(k) for k in ("package_id", "model_id", "revision", "label", "candidate", "protected", "kind")
    }
    if row.get("evidence_level") == "manual_simulation":
        result.update(
            evidence_level="manual_simulation",
            appointed_at=row["manifest"]["appointed_at"],
            effective_after=row["manifest"]["effective_after"],
        )
    return result


def _next(day):
    days = data_update.trading_sessions().strftime("%Y-%m-%d").tolist()
    if day not in days or days[-1] == day:
        raise ValueError("交易日历不足。")
    return days[days.index(day) + 1]


def in_window(day, following, now=None):
    stamp = (now or datetime.now(CLOCK)).astimezone(CLOCK)
    return (
        datetime.combine(datetime.fromisoformat(day).date(), time(15), CLOCK)
        <= stamp
        < datetime.combine(datetime.fromisoformat(following).date(), time(9, 30), CLOCK)
    )


def validate_carry(prior, account):
    """Prohibit balance changes during a same-day strategy transition."""
    import math

    def shares(a):
        rows = a["positions"]
        by_stock = {r["stock"]: (r["shares"], r.get("cost_price"), r.get("cost")) for r in rows}
        if len(by_stock) != len(rows):
            raise ValueError("交接账户存在重复持仓。")
        return by_stock

    if shares(prior) != shares(account) or any(
        not math.isfinite(prior[k]) or not math.isfinite(account[k]) or abs(prior[k] - account[k]) > 0.01
        for k in ("cash", "equity", "market_value", "initial_cash", "stranded_value")
    ):
        raise ValueError("同日交接改变了持仓、现金、权益或滞留资产。")
    if prior["history"] != account["history"] or prior.get("order_records") != account.get("order_records"):
        raise ValueError("同日交接重复结算或更改历史。")


def _initial(anchor):
    path = folder(anchor["run_id"]) / "reports/daily_report.json"
    if checksum(path) != anchor["report"]["sha256"]:
        raise ValueError("历史账户已改变。")
    account = latent_api._read(path)["accounts"]["production"]
    if stable_hash(account) != anchor["account_sha256"]:
        raise ValueError("历史持仓证据不一致。")
    return account


def _publish(report, ctx):
    path = ctx.run_dir() / "reports/v3_account.json"
    write_json(path, report)
    status = {"status": "completed", "run_id": ctx.run_id, "sha256": checksum(path)}
    write_json(ctx.run_dir() / "status.json", status)
    read_report(status)
    write_json(HOME / "history" / (ctx.run_id + ".json"), status)
    write_json(HOME / "current.json", status)
    return report


def _engine_ready(run):
    from . import v3_engine

    data = v3_engine.load(folder(run))
    if data["strategy_id"] != v3_engine.strategy_id():
        raise ValueError("执行制度已变，需重新验证。")
    return data


def _native_ready(run):
    from . import v3_native

    report = v3_native.report(run)
    if report["policy"] != v3_native._identity(report["model_id"], report["seed"]):
        raise ValueError("模型实现身份不一致。")
    return report


def _assert_identity(row, native, engine):
    if row["protected"]:
        return
    manifest = row["manifest"]
    if manifest["strategy_id"] != engine["strategy_id"] or manifest["policy"] != native["policy"]:
        raise ValueError("策略包与模型实现不一致，停止生成新信号。")


def _holding_only(account):
    plan = account["plan"]
    if (
        plan["status"] != "hold"
        or plan.get("instructions")
        or plan.get("instruction_hash")
        or any(item["delta_shares"] != 0 for item in plan["items"])
    ):
        raise ValueError("手动交接仅允许无待执行指令的持有预案。")


def _manual_carry(previous, account):
    """A manual appointment may refresh ranks, never amend fills or an outstanding order."""
    validate_carry(previous, account)
    _holding_only(previous)
    _holding_only(account)
    if (
        previous["anchor"] != account["anchor"]
        or account["plan"].get("rebalance_due")
        or any(previous.get(k) != account.get(k) for k in ("ledger_entries", "trades", "execution"))
        or any(
            previous["plan"].get(k) != account["plan"].get(k)
            for k in ("signal_date", "execution_date", "next_rebalance_date", "next_execution_date")
        )
    ):
        raise ValueError("手动接入不能改变调仓节奏、历史成交或已封存日的执行记录。")


def _manual_valuation(production, native, following):
    if production.get("evidence_level") != "manual_simulation":
        return False
    day = native["as_of"]
    return (
        day <= production["manifest"]["effective_after"] or not native["on_time"] or not in_window(day, following)
    )


def _manual_metadata(account, production, valuation):
    """Show actual appointment time independently of the historical valuation date."""
    manifest = production["manifest"]
    account.update(
        evidence_level="manual_simulation",
        appointed_at=manifest["appointed_at"],
        effective_after=manifest["effective_after"],
        valuation_only=valuation,
    )
    if valuation:
        _holding_only(account)
        message = "手动接入，仅更新估值和可用评分，不追溯新订单。"
        account["plan"]["message"] = message
        for item in account["plan"]["items"]:
            if item["status"] == "hold":
                item["reason"] = message


def _manual_marks(account, targets, top_n):
    """Attach the day's displayed research ranks without generating an order projection."""
    _holding_only(account)
    held = {p["stock"]: p for p in account["positions"]}
    ranks = targets["ranks"]
    scores = targets["scores"]
    for row in [*account["positions"], *account["plan"]["items"]]:
        stock = row["stock"]
        row.update(
            rank=ranks.get(stock),
            score=scores.get(stock),
            score_package_id=account["package_id"] if stock in scores else None,
        )
    account["watchlist"] = [
        {
            "stock": s,
            "name": held.get(s, {}).get("name", s),
            "rank": ranks[s],
            "industry": held.get(s, {}).get("industry"),
            "score": scores[s],
        }
        for s in list(ranks)[:top_n]
    ]


def settle(native_run, engine_run, *, registry=None, anchor=None, initial=False):
    """Publish an immutable daily account or a same-close revision without backdating observations."""
    from . import v3_engine

    state = channels(registry)
    production, best = state["production"], state["research_best"]
    native = _native_ready(native_run)
    engine = _engine_ready(engine_run)
    day = native["as_of"]
    following = _next(day)
    _assert_identity(production, native, engine)
    prior_receipt = latent_api._read(HOME / "current.json")
    if prior_receipt:
        old = read_report(prior_receipt)
        previous = old["production"]
        same = old["date"] == day
        if not same and old["next_day"] != day:
            raise ValueError("不允许跳过未结算交易日。")
        prev_run = old["previous_run"] if same else old["run_id"]
        prev_digest = old["previous_sha256"] if same else prior_receipt["sha256"]
    else:
        if not initial or not anchor or anchor["as_of"] != day or not production["protected"]:
            raise ValueError("初始保护账户必须与已核验的交接日一致。")
        previous = _initial(anchor)
        old = {}
        same = True
        prev_run, prev_digest = anchor["run_id"], anchor["report"]["sha256"]
    arm = production.get("candidate")
    manual = production.get("evidence_level") == "manual_simulation"
    valuation = _manual_valuation(production, native, following)
    if not same and arm and not valuation and not in_window(day, following):
        raise ValueError("已错过开盘前封存时限，禁止补发历史订单。")
    config = {
        "native_run": native_run,
        "engine_run": engine_run,
        "production": _channel(production),
        "research_best": _channel(best),
        "previous_run": prev_run,
        "previous_sha256": prev_digest,
    }
    if (
        old
        and same
        and all(old[k] == v for k, v in config.items() if k != "production")
        and previous["package_id"] == production["package_id"]
        and previous["lifecycle_revision"] == production["revision"]
    ):
        return old
    ctx = create_run_context(
        task="v3-account", as_of_date=day, config=config, data_version=stable_hash(config), seed=42
    )
    action = v3_engine.prepare if same else v3_engine.advance
    # On late catch-up days settle a previously sealed plan only. Pass no arm to
    # the planning stage so even a missed rebalance cannot place a backdated order.
    valuation_step = valuation and not same
    account = action(
        native_run,
        previous,
        None if valuation_step else arm,
        day,
        following,
        package_id=production["package_id"],
        run_id=ctx.run_id,
    )
    if manual:
        if same and previous["package_id"] != production["package_id"]:
            _manual_carry(previous, account)
        if valuation_step:
            account.update(arm=arm, message="V3 手动接入 · 仅估值")
            _manual_marks(account, v3_engine.targets(native_run, arm, day), v3_engine.STRATEGY.top_n)
        _manual_metadata(account, production, valuation)
    if same:
        validate_carry(previous, account)
    if arm is None and (
        account["plan"]["status"] == "ready"
        or any(item.get("delta_shares", 0) for item in account["plan"]["items"])
    ):
        raise ValueError("保护模式拒绝接续未执行的订单。")
    if (
        account.get("status") != "ready"
        or account["as_of"] != day
        or account["plan"]["execution_date"] != following
    ):
        raise ValueError("连续账本或下一交易日身份不一致。")
    account.update(
        model_id=production["model_id"],
        lifecycle_revision=production["revision"],
        label=production["label"],
        protected=production["protected"],
        kind=production["kind"],
    )
    candidate = best.get("candidate")
    obs = old.get("observation") if same and candidate and candidate != arm else None
    message = (
        "当前 V3 候选已接管。" if candidate and candidate == arm else "尚无通过开发及验证的候选，独立观察未开始。"
    )
    if candidate and candidate != arm:
        prior = old.get("observation")
        if prior and prior["package_id"] != best["package_id"]:
            prior = None
            obs = None
        if not same or not obs:
            if not valuation and native["on_time"] and in_window(day, following):
                try:
                    _assert_identity(best, native, engine)
                    obs = v3_engine.observe(
                        native_run,
                        prior,
                        candidate,
                        day,
                        following,
                        package_id=best["package_id"],
                        run_id=ctx.run_id,
                        incumbent_arm=arm,
                    )
                    if not in_window(day, following):
                        raise ValueError("观察封存超过开盘时限。")
                except ERRORS as exc:
                    LOG.exception("V3 independent observation was not sealed")
                    obs = None
                    message = f"观察中断，未回填。{exc}"
            else:
                message = "已错过本日采集窗口，从下一个有效收盘开始。"
        if obs:
            message = "独立观察仅累计真实收盘，不回填历史。"
    if arm and not same and not valuation and not in_window(day, following):
        raise ValueError("日结超时，禁止补发。")
    if manual and not account["plan"].get("next_rebalance_date"):
        dates = data_update.trading_sessions().strftime("%Y-%m-%d").tolist()
        offset = dates.index(day)
        step = v3_engine.PERIOD
        target = offset + step - (offset - dates.index(account["anchor"])) % step
        if target + 1 < len(dates):
            account["plan"].update(next_rebalance_date=dates[target], next_execution_date=dates[target + 1])
    verify = channels(registry)
    if any(_channel(verify[k]) != _channel(state[k]) for k in ("production", "research_best")):
        raise ValueError("日结期间策略包发生变化。")
    start = old.get("start") or {
        "date": day,
        "equity": account["equity"],
        "run_id": ctx.run_id,
        "legacy_report": prev_run,
        "legacy_sha256": prev_digest,
    }
    report = {
        **config,
        "production": account,
        "run_id": ctx.run_id,
        "date": day,
        "next_day": following,
        "observation": obs,
        "observation_message": message,
        "start": start,
        "engine_sha256": checksum(folder(engine_run) / "v3_engine/summary.json"),
        "native_policy": native["policy"],
        "verification": _verified(day) if not same else old.get("verification"),
        "created_at": datetime.now(CLOCK).isoformat(timespec="seconds"),
    }
    return _publish(report, ctx)


def research(native_run, progress=print):
    from . import v3_engine

    data = _native_ready(native_run)
    config = {"native_run": native_run, "research_only": True, "strategy_id": v3_engine.strategy_id()}
    ctx = create_run_context(
        task="v3-engine", as_of_date=data["as_of"], config=config, data_version=stable_hash(config), seed=42
    )
    v3_engine.run(ctx, native_run, progress=progress)
    _engine_ready(ctx.run_id)
    return ctx.run_id


def bootstrap(anchor, engine_run, *, registry=None, apply=False):
    """Run exactly the same transition against a rehearsal registry or the serving registry."""
    engine = _engine_ready(engine_run)
    native_run = engine["native_run"]
    native = _native_ready(native_run)
    old = _initial(anchor)
    if old["plan"]["status"] == "ready" or any(item.get("delta_shares", 0) for item in old["plan"]["items"]):
        raise ValueError("旧账户仍有未执行预案，不能将旧指令带入 V3。")
    if native["as_of"] != anchor["as_of"] or old["as_of"] != native["as_of"]:
        raise ValueError("模型、账户与收盘日期不匹配。")
    HOME.mkdir(exist_ok=True, parents=True)
    with _lock(HOME / "account.lock"):
        args = {
            "expected_package_id": old["package_id"],
            "expected_revision": old["lifecycle_revision"],
            "backup_dir": HOME / "backups",
            "registry": registry,
        }
        preview = life.migrate(anchor, apply=False, **args)
        if not apply:
            return preview
        marker = {"anchor": anchor, "engine_run": engine_run}
        if (HOME / "cutover.json").is_file() and latent_api._read(HOME / "cutover.json") != marker:
            raise ValueError("已存在不同的 V3 交接记录。")
        if (HOME / "current.json").exists():
            current = read_report()
            if (
                current["start"]["legacy_report"] != anchor["run_id"]
                or channels(registry)["production"]["package_id"] != current["production"]["package_id"]
            ):
                raise ValueError("既有交接记录与当前登记不符。")
            return {
                "result": preview,
                "run_id": current["run_id"],
                "protected": current["production"]["protected"],
            }
        write_json(HOME / "cutover.json", marker)
        receipt = life.migrate(anchor, apply=True, **args)
        active = channels(registry)["production"]
        life.sync_research(
            engine_run,
            expected_package_id=active["package_id"],
            expected_revision=active["revision"],
            registry=registry,
        )
        current = settle(native_run, engine_run, registry=registry, anchor=anchor, initial=True)
        return {"result": receipt, "run_id": current["run_id"], "protected": current["production"]["protected"]}


def appoint_simulation(account_run, arm, reason, *, apply=False, runs_root=None):
    """Explicit local-only appointment. No HTTP trigger, research alias switch or historical order."""
    from . import v3_engine, v3_intent

    with _lock(HOME / "account.lock"):
        old = read_report()
        previous = old["production"]
        if old["run_id"] != account_run or not previous["protected"] or arm not in v3_engine.ARMS:
            raise ValueError("仅允许从指定的最新保护日结手动接入已封存的 V3 模拟策略。")
        if queue_status()["state"] in BUSY:
            raise ValueError("日结任务仍在运行，请等待完成。")
        _holding_only(previous)
        params = {
            "account_run": account_run,
            "expected_package_id": previous["package_id"],
            "expected_revision": previous["lifecycle_revision"],
            "arm": arm,
            "reason": reason,
            "runs_root": runs_root,
        }
        trial = life.manual_simulation(**params)
        check = v3_engine.prepare(
            old["native_run"],
            previous,
            arm,
            old["date"],
            old["next_day"],
            package_id=trial["package_id"],
            run_id=account_run,
        )
        _manual_carry(previous, check)
        if not apply:
            return {
                "state": "preview",
                "arm": arm,
                "account_run": account_run,
                "positions": len(check["positions"]),
                "next_rebalance_date": check["plan"]["next_rebalance_date"],
            }
        result = life.manual_simulation(**params, apply=True)
        current = settle(old["native_run"], old["engine_run"])
        if (
            current["production"]["package_id"] != result["package_id"]
            or current["production"]["arm"] != arm
            or current["research_best"] != old["research_best"]
            or current["observation"] is not None
        ):
            raise ValueError("手动接入后的生产包、研究通道或观察状态不正确。")
        sync = v3_intent.update(current)
        if sync["blocked"]:
            raise ValueError("生产账户已手动接入，个人组合有待核验项。")
        return {
            "state": result["state"],
            "run_id": current["run_id"],
            "arm": arm,
            "package_id": result["package_id"],
            "personal": sync,
        }


def _switch(report, *, rollback=False, target=None):
    current = channels()
    active = current["production"]
    if report["production"]["plan"]["status"] == "ready":
        raise ValueError("本期预案已封存，待成交结算后再交接。")
    args = {
        "account_run": report["run_id"],
        "expected_package_id": active["package_id"],
        "expected_revision": active["revision"],
    }
    if not in_window(report["date"], report["next_day"]):
        raise ValueError("当前不在收盘后到下一交易日开盘前的交接窗口。")
    if rollback:
        result = life.rollback(expected_target_package_id=target, **args)
    else:
        result = life.activate(expected_candidate_id=current["research_best"]["package_id"], **args)
    if result["state"] in {"activated", "rolled_back", "rollback"}:
        return settle(report["native_run"], report["engine_run"])
    return report


def mark_verified(target: str, run_id: str):
    """Accept only the next expected date after all raw and reference checks."""
    from .expert_tail_replay import input_revision

    if not settings()["market"] or target != read_report()["next_day"] or not latent_api.ID.fullmatch(run_id):
        raise ValueError("市场任务已暂停、日期不连续或核验编号无效。")
    write_json(
        HOME / "verified" / (target + ".json"),
        {
            "date": target,
            "job_id": run_id,
            "verified": True,
            "checked_at": datetime.now(CLOCK).isoformat(timespec="seconds"),
            "inputs": stable_hash(input_revision()),
        },
    )


def _verified(day):
    proof = latent_api._read(HOME / "verified" / (day + ".json"))
    return proof if proof.get("verified") is True and proof.get("date") == day and proof.get("job_id") else None


def _training_due(old):
    days = data_update.trading_sessions().strftime("%Y-%m-%d").tolist()
    return (days.index(old["next_day"]) - days.index(old["start"]["date"])) % 5 == 0


def queue_status():
    path = HOME / "job.json"
    job = latent_api._read(path)
    return research_queue.status(path, job) | {
        key: job.get(key) for key in ("action", "target", "stage", "result")
    }


def submit(action="close", *, manual=False):
    if action not in {"study", "train", "close", "resume"} or not enabled():
        raise ValueError("只支持 V3 日结、恢复、复验和训练。")
    path = HOME / "job.json"
    with research_queue.dispatch(path) as last:
        if last is None:
            if manual:
                raise ValueError("另一个 V3 任务仍在运行。")
            return
        old = read_report()
        day = old["next_day"] if action == "close" else old["date"]
        proof = _verified(day) if action == "close" else None
        if action == "close" and (not proof or not settings()["market"]):
            if manual:
                raise ValueError("待原始行情及成交参考核验通过后再进行日结。")
            return
        key = stable_hash([action, day, old["run_id"], proof])
        job = {"action": action, "target": day, "key": key, "account_run": old["run_id"], "proof": proof}
        if last.get("key") == key and not manual:
            row = research_queue.status(path, last)
            if row["state"] in {"completed", "failed"} or (row["retry_at"] or 0) > clock.time():
                return
            job["attempt"] = row["attempt"]
        research_queue.launch(path, job, MODULE, "--job")
    return queue_status()


def _run_job(job, save):
    from . import v3_intent, v3_native, v3_rolling
    from .expert_tail_replay import input_revision

    def log(message):
        job["stage"] = str(message)[:300]
        save()

    with _lock(HOME / "account.lock"):
        old = read_report()
        if old["run_id"] != job["account_run"]:
            raise ValueError("调度后日结已改变，旧请求失效。")
        channels()
        day = job["target"]
        close = job["action"] == "close"
        cfg = settings()
        if close and (
            not cfg["market"] or not job["proof"] or job["proof"] != _verified(day) or day != old["next_day"]
        ):
            raise ValueError("日结核验回执无效。")
        if close and job["proof"].get("inputs") != stable_hash(input_revision()):
            write_json(
                HOME / "verified" / (day + ".json"),
                {**job["proof"], "verified": False, "reason": "inputs_changed"},
            )
            raise ValueError("行情输入已改变，需要重新核验。")
        src = _native_ready(old["native_run"])
        if close or job["action"] == "train":
            train = job["action"] == "train" or (cfg["training"] and _training_due(old))
            prior = old["native_run"] if close else src.get("previous_run")
            data = v3_native.run(
                day, training_run=None if train else src["training_run"], previous_run=prior, progress=log
            )
            if data["policy"] != src["policy"]:
                raise ValueError("训练产生了新策略身份，需单独验证后再启用。")
        else:
            data = src
        if job["action"] in {"train", "study"}:
            job["result"] = research(data["run_id"], progress=log)
            log("冻结研究窗口复验完成，仅作复现，不改动日结和前向样本。")
            return
        if close and (not settings()["market"] or job["proof"].get("inputs") != stable_hash(input_revision())):
            raise ValueError("核验输入改变或市场任务被暂停。")
        log("核验策略通道与账本")
        current = settle(data["run_id"], old["engine_run"]) if close else old
        job["result"] = current["run_id"]
        log("刷新个人意向组合")
        job["personal"] = v3_intent.update(current)
        if (
            cfg["research"]
            and data["on_time"]
            and not current["production"].get("valuation_only")
            and in_window(day, current["next_day"])
        ):
            log("按交易日封存滚动验证证据")
            rolling = v3_rolling.advance(current)
            job["rolling"] = rolling["stage"]
            run = rolling.get("engine_run")
            if run and run != current["engine_run"] and rolling["stage"] == "completed":
                if not in_window(day, current["next_day"]):
                    raise ValueError("滚动验证结束时已超过交接时限。")
                active = channels()["production"]
                life.sync_research(
                    run, expected_package_id=active["package_id"], expected_revision=active["revision"]
                )
                current = settle(data["run_id"], run)
        obs = current.get("observation") or {}
        if (
            obs.get("passed")
            and current["production"]["plan"]["status"] != "ready"
            and settings()["promotion"]
            and in_window(day, current["next_day"])
            and obs["package_id"] == current["research_best"]["package_id"] != current["production"]["package_id"]
        ):
            current = _switch(current)
        if current["run_id"] != job["result"]:
            job["result"] = current["run_id"]
            job["personal"] = v3_intent.update(current)
        if job["personal"].get("blocked"):
            raise ValueError("正式日结已完成，部分个人组合需核对。")
        log("完成")


def rollback(target, account_run):
    with _lock(HOME / "account.lock"):
        report = read_report()
        if report["run_id"] != account_run or not target:
            raise ValueError("账户已改变，请刷新后核对回退目标。")
        updated = _switch(report, rollback=True, target=target)
        return {"run_id": updated["run_id"]}


@contextmanager
def scheduler(heartbeats):
    """No legacy trainers, selection jobs, close jobs or intent rotation run after cutover."""
    stop = Event()

    def tick():
        while not stop.is_set():
            try:
                current = read_report()
                cfg = settings()
                row = queue_status()
                ready = cfg["market"] and bool(_verified(current["next_day"]))
                if ready and row["state"] not in BUSY:
                    submit()
                    row = queue_status()
                status = (
                    "waiting_evidence" if not ready and row["state"] in {"idle", "completed"} else row["state"]
                )
                heartbeats["daily"].update(
                    status=status,
                    version="v3",
                    target=current["next_day"],
                    checked_at=datetime.now(CLOCK).isoformat(timespec="seconds"),
                )
                for name in ("training", "research", "promotion"):
                    heartbeats.setdefault(name, {}).update(
                        status="enabled" if cfg[name] else "disabled", version="v3"
                    )
            except ERRORS as exc:
                LOG.exception("V3 scheduler blocked")
                heartbeats["daily"].update(status="blocked", message=str(exc))
            stop.wait(30)

    thread = Thread(target=tick, name="v3-account", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--job")
    group.add_argument("--bootstrap")
    group.add_argument("--manual-simulation")
    parser.add_argument("--account-run")
    parser.add_argument("--reason")
    group.add_argument("--reconcile", action="store_true")
    parser.add_argument("--anchor")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.job:
        with research_queue.claim(HOME / "job.json", args.job) as (job, save):
            _run_job(job, save)
    elif args.manual_simulation:
        if not args.account_run or not args.reason:
            parser.error("手动模拟接入需要 --account-run 和 --reason。")
        print(
            json.dumps(
                appoint_simulation(args.account_run, args.manual_simulation, args.reason, apply=args.apply),
                ensure_ascii=False,
            )
        )
    elif args.reconcile:
        with _lock(HOME / "account.lock"):
            old = read_report()
            active = channels()["production"]
            safe_manual = active.get("evidence_level") == "manual_simulation" and old["production"]["protected"]
            if not in_window(old["date"], old["next_day"]) and not active["protected"] and not safe_manual:
                raise ValueError("交接已超时，禁止补发历史订单。")
            print(settle(old["native_run"], old["engine_run"])["run_id"])
    elif args.anchor:
        result = bootstrap(life.make_anchor(args.anchor), args.bootstrap, apply=args.apply)
        print(json.dumps(result, ensure_ascii=False))
    else:
        parser.error("请指定 --anchor")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
