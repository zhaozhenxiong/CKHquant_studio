"""Personal rotation uses the account's own dated score evidence and a separate broker."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, replace
import logging
from math import floor
import sqlite3

import pandas as pd

from my_strategy.core.run_context import stable_hash
from my_strategy.latent_quant.execution import Mark
from my_strategy.latent_quant.flexible import Flexible, observe
from . import intent_prices as prices, intent_store, latent_api

LOG = logging.getLogger(__name__)
_ERRORS = (ValueError, TypeError, OSError, RuntimeError, KeyError, ArithmeticError, IndexError,
           sqlite3.Error, latent_api.RouteError)


def _historical_follow(tape: prices.Tape, role: str) -> prices.Tape:
    """Replay only the account, scores and policy published together before the next open."""
    from . import daily_report

    dates = defaultdict(list)
    for entry in daily_report._catalog():
        if not entry.get("preview"):
            dates[entry["date"]].append(entry["run_id"])
    pins, scores, pools = {}, {}, {}
    symbols = sorted(tape.names)
    for i, day in enumerate(tape.days):
        opening = tape.days[i+1] if i+1 < len(tape.days) else tape.next_day
        reason = "当日无已发布的正式日报，跳过跟随。"
        for run in dates[day]:
            old = replace(tape, days=[day], source={}, scores={}, full={}, account={}, pools={})
            try:
                prices._model(old, symbols, role, bound_run=run)
                if old.source.get("report_date") != day or old.source.get("report_run") != run:
                    raise ValueError("日报日期或运行号不符。")
                if not old.source.get("report_created_at"):
                    reason = "当日缺少可核验的发布时间，跳过跟随。"
                    break
                if prices._late(old.source, opening, None):
                    # A later reissue must not hide an earlier, timely edition.
                    reason = "日报晚于下一交易日开盘，跳过跟随。"
                    continue
                pin = prices._pin(old, symbols, day)
                pin["published_at"] = old.source["report_created_at"]
                pins[day] = pin
                pools[day] = pin["pool_size"]
                scores.update({(day,s):score for s,score in pin["scores"].items()})
                break
            except _ERRORS:
                LOG.warning("Cannot verify historical follow edition %s on %s", run, day, exc_info=True)
                reason = "当日正式账户评分或策略版本不可核验，跳过跟随。"
                break
        if day not in pins:
            pins[day] = dict(scores={}, pool_size=None, missed_open=True, unavailable=reason)
    # The original trial still owns its selected model and baseline cash flows.
    return replace(tape, scores=scores, pools=pools, source=dict(tape.source, signals=pins))


def _inputs(tape: prices.Tape, options: dict, role: str) -> tuple[prices.Tape, dict]:
    """Keep the primary tape untouched. Expand only against the report sealed for each date."""
    pins = deepcopy(tape.source.get("signals", {}))
    grouped = defaultdict(list)
    names = set(tape.names)
    reserve = set(options["reserve"])
    market = options["scope"] == "market"
    scores = dict(tape.scores)
    extra = set(reserve)
    for day in tape.days:
        if day not in pins:
            pins[day] = prices._pin(tape, sorted(names), day)
        pin = pins[day]
        run = pin.get("report_run")
        if run and (market or reserve or "pool_size" not in pin):
            grouped[run].append(day)
    for run, days in grouped.items():
        bounded = replace(tape, days=days, source={}, scores={}, full={}, account={}, pools={})
        prices._model(bounded, None if market else sorted(names | reserve), role, bound_run=run)
        if market:
            # Only a day's own top names may be bought. Loading the union here merely
            # provides prices for subsequent marks and the previous session's ranks.
            extra.update(s for (_, s), (_, rank) in bounded.scores.items() if rank <= 8)
        for day in days:
            pin = pins[day]
            if any(pin.get(k) != bounded.source.get(k) for k in ("package_id", "ledger_run_id", "model_id")):
                raise ValueError(f"{day} 调仓来源版本不匹配。")
            size = bounded.pools.get(day)
            if pin.get("pool_size") and size and pin["pool_size"] != size:
                raise ValueError(f"{day} 调仓合格池数量发生变化。")
            for s, row in pin.get("scores", {}).items():
                if bounded.scores.get((day, s)) != tuple(row):
                    raise ValueError(f"{day} {s} 评分与封存值不一致。")
            pin.update(pool_size=size, rotation=prices.rotation_source(bounded.account, day))
            if "pool_size" not in tape.source.get("signals", {}).get(day, {}) and day in tape.source.get("signals", {}):
                # One-time compatibility metadata. Do not change a sealed price, score or instruction.
                tape.source["signals"][day].update(pool_size=size, rotation=pin["rotation"])
        for (day, stock), value in bounded.scores.items():
            if day in days and stock in extra and stock not in names:
                scores[day, stock] = value
    # Recover previous-day leadership for names that first appeared in a later report.
    # Leadership of a future candidate is checked using the prior publication only.
    if market and len(grouped) > 1:
        for run, days in grouped.items():
            if not any((d, s) not in scores for d in days for s in extra - names):
                continue
            old = replace(tape, days=days, source={}, scores={}, full={}, account={}, pools={})
            prices._model(old, sorted(extra - names), role, bound_run=run)
            scores.update({k:v for k,v in old.scores.items() if k[0] in days})
    out = replace(tape, scores=scores, source=deepcopy(tape.source))
    missing = sorted(extra - names)
    if missing:
        more = prices.load(missing, tape.days[0], tape.days[-1], role, live_report="")
        out = replace(out, names=tape.names | more.names, bars=tape.bars | more.bars,
                      states=tape.states | more.states, delisted=tape.delisted | more.delisted)
        out.source["extra_prices"] = more.source.get("price_digest")
    return out, pins


class Rotation:
    """Evaluate health at each close. A trade is never counted until the broker fills it."""

    def __init__(self, config: dict, options: dict, tape: prices.Tape, pins: dict):
        self.config, self.options, self.tape, self.pins = config, options, tape, pins
        self.by_day = defaultdict(dict)
        for (day, stock), row in tape.scores.items():
            self.by_day[day][stock] = row
        self.held, self.state, self.pairs = set(), {}, {}
        self.records = []
        self.version = None
        self.vacancies = []

    def step(self, day: str, values: dict, equity: float, items: dict, explicit: bool, due: bool) -> dict:
        pin = self.pins[day]
        meta = pin.get("rotation") or {}
        following = self.options["mode"] == "follow"
        active = meta.get("active") if following else None
        policy = Flexible(**active["policy"]) if active else Flexible()
        policy = replace(policy, limit=min(policy.limit, self.options["limit"]) if following else self.options["limit"])
        version = (pin.get("package_id"), pin.get("model_id"), meta.get("revision"),
                   active.get("version") if active else None, policy)
        reset = self.version is not None and self.version != version
        if reset:
            self.state = {"cooldown": self.state.get("cooldown", {})}
            self.vacancies.clear()
        self.version = version
        held = set(values)
        sold = self.held - held
        self.held = held
        stamp = pd.Timestamp(day)
        marks = {}
        for s in held:
            if self.tape.state(day, s) == "tradable":
                bar = self.tape.bars[day, s]
                marks[s] = Mark(bar.trade_close, stamp, bar.board, bar.industry)
        pool = pin.get("pool_size") or 0
        scores = self.by_day[day] if pool else {}
        cache = dict(stocks=sorted(scores, key=lambda s:scores[s][1]), pool_size=pool,
                     ranks={s:v[1] for s,v in scores.items()}, scores={s:v[0] for s,v in scores.items()})
        if policy.adaptive:
            cache["breadth"] = meta.get("breadth")
        previous = self.state
        state = observe(policy, stamp, None, held, held - marks.keys(), marks, {}, previous, sold, cache=cache)
        self.state = state
        self.pairs = {}
        health = {r["stock"]:r for r in state["health"]}
        for s, row in health.items():
            row["name"] = self.tape.names.get(s, s)
        reason = ""
        if pin.get("unavailable"):
            reason = pin["unavailable"]
        elif not pool:
            reason = "缺少合格池记录，暂停判断。"
        elif pin.get("blocked_scores") and due and self.config["policy"] == "model":
            reason = "个人目标评分不全，本日暂停模型预案。"
        elif pin.get("missed_open"):
            reason = "评分晚于开盘，跳过本次模拟。"
        elif following and not active:
            reason = "当日正式策略未启用灵活调仓，沿用组合原计划。"
        elif explicit and self.config["mode"] != "manual":
            reason = "本日优先执行个人目标调整。"
        elif reset:
            reason = "模型或规则版本变化，重新累计。"
        if self.config["mode"] == "manual":
            reason = reason or "仅观察手工持仓，不生成委托。"
        state.update(model_id=pin.get("model_id"), policy=asdict(policy), message=reason,
                     report_run=pin.get("report_run"), rule_version=active.get("version") if active else None)
        overrides = {}
        if due or explicit:
            self.vacancies.clear()
        if due and not explicit:
            overrides.update({s:0. for s in state["cooldown"] if s in items and s not in held})
        if not reason:
            # A scheduled adjustment and rotation produce a single order per stock.
            needs = [dict(stock=s, score=health[s]["score"], weight=values[s]/equity,
                          reason=health[s]["reason"], refill=False) for s in state["exits"]]
            for row in self.vacancies:
                if ((row["refill"] or row["stock"] in sold) and row.get("replacement") not in held
                        and row["stock"] not in held):
                    needs.append(dict(row, refill=True, reason="前次退出后现金待配置"))
            allowed = set(items) | set(self.options["reserve"])
            market = self.options["scope"] == "market"
            leaders = set(previous.get("leaders", []))
            candidates = [s for s in cache["stocks"] if s not in held and s not in state["cooldown"]
                          and (scores[s][1] <= 8 if market else s in allowed)
                          and (policy.prior_fraction == 1 or s in leaders)]
            self.vacancies = []
            industry = defaultdict(float)
            for s, value in values.items():
                if s not in state["exits"] and s in marks:
                    industry[marks[s].industry] += value/equity
            for row in needs:
                s = row["stock"]
                row = {k:row[k] for k in ("stock", "score", "weight", "reason", "refill")}
                if len(state["actions"]) >= policy.limit:
                    self.vacancies.append(row)
                    continue
                if not row["refill"]:
                    overrides[s] = 0.
                row["replacement"] = None
                for new in candidates:
                    score, rank = scores[new]
                    if (new in overrides or new == s or score-row["score"] + 1e-12 < policy.gap
                            or self.tape.state(day, new) != "tradable"):
                        continue
                    bar = self.tape.bars[day, new]
                    if not bar.industry or not bar.volume:
                        continue
                    room = min(row["weight"], self.config["max_weight"],
                               self.config["industry_limit"]-industry[bar.industry],
                               bar.volume*.02*bar.trade_close/equity)
                    if floor(room*equity/bar.trade_close) < (200 if bar.board == "star" else 100):
                        continue
                    overrides[new] = room
                    industry[bar.industry] += room
                    row.update(replacement=new, replacement_score=score, replacement_rank=rank,
                               gap=score-row["score"], target_weight=room)
                    if not row["refill"]:
                        self.pairs[new] = s
                    break
                if not row["refill"] or row["replacement"]:
                    state["actions"].append(row)
                self.vacancies.append(row)
        self.records.append(dict(date=day, model_id=pin.get("model_id"), report_run=pin.get("report_run"),
                                 package_id=pin.get("package_id"), ledger_run_id=pin.get("ledger_run_id"),
                                 published_at=pin.get("published_at"), skipped=bool(pin.get("unavailable")),
                                 rule_version=state["rule_version"], pool=pool, message=reason,
                                 actions=state["actions"]))
        return overrides

    def view(self):
        return {**{k:v for k,v in self.state.items() if k not in ("leaders", "vacancies")}, "records":self.records}


def evaluate(config, tape, snapshots, allocations, flows, policy, comparisons):
    """Isolate all optional analytics and trade a second simulated account only on opt-in."""
    from . import intent_engine as engine

    options = {**intent_store.ROTATION, **config.get("rotation", {})}
    result = dict(options=options, status="off")
    if options["mode"] == "off":
        return result
    try:
        if config["mode"] == "backtest" and options["mode"] == "follow" and not tape.source.get("signals"):
            tape = _historical_follow(tape, config["model"])
        work, pins = _inputs(tape, options, config["model"])
        monitor = Rotation(config, options, work, pins)
        for snapshot in snapshots:
            monitor.step(*snapshot)
        result.update(status="ready", **monitor.view())
        gaps = sum(bool(pin.get("unavailable")) for pin in pins.values())
        if gaps:
            result.update(status="partial", skipped=gaps)
        if options["mode"] not in ("simulate", "follow") or policy == "manual":
            return result
        if not any(p.get("pool_size") for p in pins.values()):
            raise ValueError("没有可核验的全池序位，暂不生成模拟曲线。")
        trial = Rotation(config, options, work, pins)
        report = engine._simulate(config, work, allocations, flows, policy, rotation=trial)
        result["simulation"] = {**trial.view(), **{k:report[k] for k in (
            "history", "trades", "orders", "positions", "plan", "fees", "slippage", "adjustments",
            "total_return", "max_drawdown", "cash", "equity", "risks")}}
        result["simulation"].update(price_digest=work.source.get("extra_prices"), score_digest=stable_hash(
            [[d, s, sc, rank] for (d, s), (sc, rank) in sorted(work.scores.items())]))
        label = "跟随已验证规则" if options["mode"] == "follow" else "灵活调仓模拟"
        comparisons.append(engine._comparison("flexible", label, [
            (row["date"],1+row["total_return"]) for row in report["history"]]))
        reference = engine._simulate(dict(config, rebalance=0 if config["rebalance"] else 12, _previous={}),
                                     work, allocations, flows, policy)
        key, label = ("hold", "仅按个人指令") if config["rebalance"] else ("fixed", "定期调仓 · 12 日")
        comparisons.append(engine._comparison(key, label, [
            (row["date"],1+row["total_return"]) for row in reference["history"]]))
    except _ERRORS as exc:
        LOG.warning("Personal rotation unavailable for %s", config["id"], exc_info=True)
        message = str(exc) if isinstance(exc, ValueError) else f"调仓依据未通过核验（{type(exc).__name__}）。"
        result.update(status="partial" if result.get("health") is not None else "blocked", message=message)
    return result


def preview(config: dict, report: dict) -> dict:
    """Read an old edition using its own pins. No scheduling, persistence or retrospective fills."""
    from . import intent_engine as engine

    try:
        bound = report["source"].get("report_run")
        if not bound or (config["mode"] == "track" and not report["source"].get("signals")):
            raise ValueError("原报告没有逐日评分来源，无法回看灵活调仓。")
        allocations, flows, symbols = engine._events(config, report["date"])
        tape = prices.load(symbols, report["start"], report["date"], config["model"], live_report=bound)
        if tape.source.get("report_run") != bound:
            raise ValueError("原评分来源暂不可核验。")
        if config["mode"] == "track":
            prices.freeze_signals(tape, symbols, config["model"], report, "9999-12-31")
        snapshots = []
        cfg = dict(config, run_id=report["run_id"], rotation=intent_store.ROTATION)
        replay = engine._simulate(cfg, tape, allocations, flows, report["policy"], snapshots=snapshots)
        intent_store._continuity(report, replay, False, "9999-12-31")
        result = evaluate(cfg, tape, snapshots, allocations, flows, report["policy"], [])
        return dict(result, preview=True)
    except _ERRORS:
        LOG.warning("Cannot verify legacy rotation preview for %s", report.get("run_id"), exc_info=True)
        return dict(status="blocked", message="缺少可核验的历史调仓依据，原报告保持只读。")
