"""Continuous trial account for a close-known, package-bound replacement rule."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache
import json
import logging

import pandas as pd

from my_strategy.core.run_context import stable_hash
from my_strategy.latent_quant import execution as ex
from my_strategy.latent_quant.flexible import Flexible, observe
from . import close_portfolio_carry as carry, close_portfolio_plan as projection
from . import flexible_evolution, flexible_performance, latent_api, rotation_control

LOG = logging.getLogger(__name__)
_KEYS = ("model_id", "package_id", "lifecycle_revision", "initial_cash", "cost", "commission_bps", "slippage_bps")
_ERRORS = (ValueError, OSError, TypeError, IndexError, KeyError, ArithmeticError, RuntimeError, latent_api.RouteError)


def _seed(source, prior, policy, strategy, before, remaining=4):
    """Warm up from a contiguous chain of matching, sealed accounts. Never count trial days here."""
    from . import daily_report as dr
    if not prior or prior.get("status") != "ready" or prior.get("as_of") != before:
        return None
    frame = projection.market_decisions.read(source, prior["arm"], day=before)
    if frame is None or frame.empty or not frame.date.eq(before).all():
        return None
    ranked = ex._qualified(frame.loc[frame.score.notna()], strategy).sort_values(
        ["score", "stock"], ascending=[False, True])
    held = {p["stock"]: p for p in prior["positions"] if not p["stranded_delisted"]}
    marks = {s: ex.Mark(p["mark_price"], pd.Timestamp(p["mark_date"]), p["board"], p["industry"])
             for s, p in held.items()}
    earlier = None
    if remaining > 1 and len(prior["history"]) > 1 and not prior.get("flexible"):
        entries = dr._catalog()
        for entry in entries:
            if entry["date"] != before:
                continue
            report = dr._load_core(entry)
            sealed = report["accounts"]["production"]
            if (sealed.get("ledger_run_id") != prior["ledger_run_id"] or sealed.get("positions") != prior["positions"]
                    or not _same(sealed, prior, before)):
                continue
            parent = next((e for e in entries if e["run_id"] == report["source"].get("prior_run_id")), None)
            if parent and parent["date"] == prior["history"][-2]["date"]:
                older = dr._load_core(parent)["accounts"]["production"]
                if _same(older, prior, parent["date"]) and not older.get("flexible"):
                    earlier = _seed(source, older, policy, strategy, parent["date"], remaining-1)
            break
    result = observe(policy, pd.Timestamp(before), ranked, set(held),
                     {s for s, p in held.items() if p["restricted"]}, marks, {}, earlier,
                     {t["stock"] for t in prior["trades"] if t["action"] == "卖出"})
    if any(h["score"] != held[h["stock"]].get("score") or h["rank"] != held[h["stock"]].get("rank")
           for h in result["health"]):
        return None
    return result


def _actions(state, plan, names):
    items = {p["stock"]: p for p in plan["items"]}
    for action in state["actions"]:
        stock, nxt = action["stock"], action["replacement"]
        members = ([stock] if not action["refill"] else []) + ([nxt] if nxt else [])
        action.update(name=names.get(stock, stock), replacement_name=names.get(nxt, nxt),
                      execution_date=plan["execution_date"], target_weight=items[nxt]["target_weight"] if nxt else 0.,
                      replacement_rank=items[nxt]["rank"] if nxt else None,
                      constraints=[items[s]["reason"] for s in members if items[s]["status"] == "blocked"])
        for field in ("estimated_fee", "estimated_slippage"):
            action[field] = sum(items[s][field] for s in members)
        for s in members:
            if items[s]["status"] == "ready":
                items[s]["reason"] = ("灵活退出，" if s == stock else "灵活补位，") + action["reason"]


def _impact(plan: dict, portfolio: dict) -> dict:
    """Estimate only budgeted changes. Retain the full value of blocked or unsold holdings."""
    before, after = {}, {}
    cash, equity = portfolio["cash"], portfolio["equity"]
    fees = 0.
    for item in plan["items"]:
        key = item.get("industry") or "未知"
        before[key] = before.get(key, 0.) + item["weight"]
        amount = item["amount"] if item["delta_shares"] > 0 else -item["amount"]
        cost = item["estimated_fee"] + item["estimated_slippage"]
        fees += cost
        cash -= amount + cost
        after[key] = after.get(key, 0.) + item["weight"] * equity + amount
    if equity <= fees:
        raise ValueError("预计换仓费用超过可用权益。")
    return dict(cash=cash, fees=fees, prior_cash=portfolio["cash"], blocked=sum(
        i["status"] == "blocked" for i in plan["items"]), industries=[
        dict(industry=k, before=before[k], after=after[k] / (equity - fees))
        for k in sorted(before) if abs(before[k] * equity - after[k]) > .01])


def _parallel(source, archive, daily, account, old, names):
    """Retain compact balances and the T-close order envelope in the immutable report."""
    keys = (*_KEYS, "as_of", "status", "cash", "market_value", "equity", "positions", "history", "max_drawdown",
            "stranded_value", "zero_recovery_equity", "net_return", "fees", "slippage", "turnover", "trades")
    if old:
        previous = old["book"]
        carry._validate(previous, account, account["as_of"], daily.date.iloc[-2])
        if previous["as_of"] != daily.date.iloc[-2]:
            raise ValueError("并行账户缺少前一交易日。")
        result = {k: account[k] for k in (*_KEYS, "as_of", "status")}
        result.update(carry._advance(source, archive, daily, previous, names))
    else:
        result = {k: deepcopy(account[k]) for k in keys}
    result["history"] = result["history"][-1:]
    return result


def _project(source, archive, daily, calendar, account, portfolio, model_shares, names, strategy, rotation,
             policy, prior):
    observed = None
    if policy:
        observed = dict(policy=policy, previous=prior,
                        sold={r["stock"] for r in portfolio["trades"] if r["action"] == "卖出"})
    book = daily.copy()
    for k in ("cash", "equity", "zero_recovery_equity"):
        book.loc[book.index[-1], k] = portfolio[k]
    plan, _ = projection.project(source, archive, account["arm"], book, calendar, account["plan"]["execution_date"],
                                 deepcopy(portfolio["positions"]), names, strategy, rotation,
                                 continuation=account.get("continuation") or {"anchor": daily.date.iloc[0], "slots": {}},
                                 model_shares=model_shares, flexible=observed)
    if plan["status"] not in ("hold", "ready") or plan["rebalance_due"] != account["plan"]["rebalance_due"]:
        raise ValueError("换仓日历、委托或同日评分未核验。")
    if observed is not None:
        _actions(observed["state"], plan, names)
        for h in observed["state"]["health"]:
            h["name"] = names.get(h["stock"], h["stock"])
    return plan, observed


def _version(account, strategy, policy, experiment):
    return stable_hash(dict(rule=1, model={k: account.get(k) for k in _KEYS}, strategy=asdict(strategy),
                            policy=asdict(policy), experiment=experiment))


def _same(previous, account, before):
    return (previous and previous.get("as_of") == before
            and all(previous.get(k) == account.get(k) for k in _KEYS))


def _build(source, archive, daily, calendar, account, previous, names, strategy, rotation, model_shares,
           *, preview=False, frozen=False):
    from .close_portfolio import _REASONS
    from . import flexible_study

    day, before = daily.date.iloc[-1], daily.date.iloc[-2]
    if account["plan"]["status"] not in ("ready", "hold") or account["as_of"] != day:
        raise ValueError("当日计划未通过核验。")
    controls = rotation_control.settings()
    flags = controls["values"]
    if frozen:
        previous_view = previous["flexible"]
        policy, study = Flexible(**previous_view["policy"]), previous_view["study_run_id"]
        message = "换模后继续独立验证，结果只归属原版本。"
    elif preview:
        policy, study, message = Flexible(), None, "按当时已核验的正式评分回看。"
    else:
        policy, study, message = flexible_evolution.proposal(account, strategy.rebalance_days)
    signature = _version(account, strategy, policy, study)
    code = stable_hash(flexible_study._implementation())
    prior = previous if _same(previous, account, before) else None
    old = (prior or {}).get("_flexible")
    if prior and (prior.get("flexible") or {}).get("mode") == "blocked":
        prior = None
        old = None
    if old and (old["version"] != signature or old.get("code") != code):
        old = None
        prior = None
    seed = None
    if old and old.get("health_only"):
        seed, old = old["formal"], None
        if seed["date"] != before:
            raise ValueError("持仓健康记录与账本日期不符。")
    if old and (old["stats"]["date"] != before or old["formal"]["date"] != before):
        raise ValueError("前日灵活换仓记录与账本不符。")
    if frozen and (not old or old["active"]):
        raise ValueError("独立观察账户与原版本不一致。")
    automatic = not frozen and flags["mode"] == "auto"
    # A switch out of active execution starts a new comparison from today's settled balances.
    # Never swap trial and formal histories to reuse old gate evidence.
    if old and old["active"] and not automatic:
        seed, old = old["formal"], None
    active = bool(old and study and old["active"] and automatic)
    if old and study and not active and automatic and flags["promotion"]:
        carry._validate(old["book"], account, day, before)
        if old["book"]["as_of"] != before:
            raise ValueError("对照账户日期错位。")
        eligible = flexible_performance.summarize(old["stats"], old["book"], prior, True)[1]["eligible"]
        if eligible and flexible_evolution.evolution.promotion_policy(flexible_evolution.evolution._state())["enabled"]:
            active = True
    seed = old["formal"] if old else seed or _seed(source, prior, policy, strategy, before)
    proposed, formal = _project(source, archive, daily, calendar, account, account, model_shares, names,
                                strategy, rotation, policy, seed)
    state = formal["state"]
    view = dict(mode="preview" if preview else "active" if active else "shadow", as_of=day,
                message=message, version=signature[:12], policy=asdict(policy), study_run_id=study,
                comparison=None if frozen else flexible_evolution.comparison(account),
                settings_revision=controls["revision"], period=strategy.rebalance_days, pool=state["pool"],
                regular=state["regular"], impact=_impact(proposed, account),
                health=state["health"], actions=state["actions"], cooldown=state["cooldown"])
    if preview:
        return view, None, None
    if flags["mode"] == "fixed" and not frozen:
        state.update(actions=[], vacancies=[])
        view.update(mode="fixed", actions=[], impact=None, message="已恢复定期调仓。仅记录持仓健康，停止新增并行试算。")
        return view, dict(health_only=True, version=signature, formal=state, code=code), None
    if flags["mode"] == "observe" and not frozen:
        message += " 已暂停正式灵活换仓，继续并行观察。"
    # On activation the real holdings are retained. Start a fresh fixed-period comparator at this close.
    switched = active and not old["active"]
    ongoing = None if switched else old
    book = _parallel(source, archive, daily, account, ongoing, names)
    if not ongoing and not active:
        book["plan"] = proposed
        shadow = state
    else:
        book["plan"], observed = _project(source, archive, daily, calendar, account, book, model_shares, names,
                                          strategy, rotation, None if active else policy,
                                          ongoing["shadow"] if ongoing else None)
        shadow = observed["state"] if observed else {}
    candidate, control = (account, book) if active else (book, account)
    yesterday = (ongoing["formal"] if active else ongoing["shadow"]) if ongoing else {}
    stats = flexible_performance.advance(ongoing["stats"] if ongoing else None, yesterday.get("actions", []),
                                         candidate, control, formal["current"])
    performance, progress = flexible_performance.summarize(stats, candidate, control, bool(study) and not frozen)
    if active:
        progress = prior["flexible"]["progress"]
        message = "历史与并行验证已通过，收益对照从启用日重新计算。"
    if state["regular"]:
        message += " 今日按定期调仓统一生成预案。"
    settlements = [dict(date=day, stock=r["stock"], side=r["side"], filled_shares=r["filled_shares"],
                        requested_shares=r["requested_shares"], status=r["status"],
                        reason=_REASONS.get(r["reason"], r["reason"]))
                   for r in candidate.get("order_records", []) if ongoing and any(
                       r["stock"] in (x["stock"], x.get("replacement")) for x in yesterday.get("actions", []))]
    view.update(message=message, performance=performance, progress=progress, settlements=settlements,
                shadow_actions=shadow.get("actions", []), shadow_holdings=[p["stock"] for p in book["positions"]])
    private = dict(version=signature, active=active, book=book, stats=stats, formal=state, shadow=shadow,
                   code=code)
    return view, private, proposed if active else None


def attach(source, archive, daily, calendar, account, previous, names, strategy, rotation, model_shares,
           *, frozen=False) -> None:
    """Attach trial evidence without turning an unavailable trial into a blocked fixed account."""
    try:
        view, private, activated = _build(source, archive, daily, calendar, account, previous, names,
                                          strategy, rotation, model_shares, frozen=frozen)
        json.dumps([view, private, activated], allow_nan=False)
    except _ERRORS as exc:
        LOG.warning("Flexible evaluation paused on %s: %s", account["as_of"], exc, exc_info=True)
        account["flexible"] = dict(mode="blocked", as_of=account["as_of"],
                                   message="灵活调仓证据待核验，沿用原账户预案，连续记录中断。")
        return
    if activated is not None:
        if "continuation" not in account:
            account["continuation"] = dict(anchor=daily.date.iloc[0], slots={}, settlements=[],
                source_ledger=source.run_id, execution_package_id=account["package_id"],
                execution_revision=account["lifecycle_revision"],
                base=dict(ledger=source.run_id, arm=account["arm"], through=account["as_of"]))
        account["plan"] = activated
    account.update(flexible=view, _flexible=private)


@lru_cache(maxsize=3)
def preview(run_id: str, digest: str) -> dict:
    """Read the latest pre-upgrade report and its own dated inputs. No settlement or writes."""
    from . import close_portfolio as cp, daily_report as dr
    try:
        entries = {r["run_id"]: r for r in dr._catalog()}
        entry = entries[run_id]
        if entry["files"]["daily_report.json"] != digest:
            raise ValueError("旧版日报内容已更改。")
        report = dr._load_core(entry)
        source = report["source"]
        previous = entries.get(source.get("prior_run_id"))
        prior = dr._load_core(previous)["accounts"]["production"] if previous else None
        a = report["accounts"]["production"]
        selection = None if source.get("native_baseline") else (
            "production" if "ledger_run_ids" in source or source.get("only_role") else "research_best")
        run, archive = cp._open_ledger(a["ledger_run_id"], a["as_of"], selection)
        arm = a["arm"]
        daily = run.read(arm, "daily")
        positions = run.read(arm, "positions")
        model_shares = positions.loc[positions.date.eq(a["as_of"]) & positions.position_state.eq("listed")
                                     ].set_index("stock").shares.to_dict()
        model = cp.replay._historical_model(archive, arm)
        calendar = cp.data_update.trading_sessions().strftime("%Y-%m-%d").tolist()
        return _build(run, archive, daily, calendar, a, prior, cp.stock_chart_api._roster_names(),
                      ex.Strategy(**cp.replay._historical_portfolio(model)), cp.rotation_options(model),
                      model_shares, preview=True)[0]
    except _ERRORS as exc:
        LOG.warning("Flexible preview unavailable for %s: %s", run_id, exc)
        return dict(mode="blocked", message="旧版日报缺少灵活调仓所需的同版证据。")
