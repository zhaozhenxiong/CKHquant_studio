"""Explain verified positions and close signals. Diagnostics do not send or alter orders."""
from __future__ import annotations

from collections import Counter
from datetime import date
from math import isclose
from statistics import stdev

LEVELS = ("normal", "attention", "warning", "critical")
GROUPS = {"portfolio": "组合", "stock": "个股", "industry": "行业与板块", "market": "市场",
          "model": "模型", "data": "数据", "execution": "执行"}


def proposed_buys(plan: dict, evidence) -> dict | None:
    """Review planned weights and evidence known at the signal open. Never alter the broker inputs."""
    buys = [r for r in plan.get("items", []) if r.get("status") == "ready" and r.get("delta_shares", 0) > 0]
    if plan.get("status") != "ready" or not buys:
        return None
    day = date.fromisoformat(plan["signal_date"])
    weights = Counter()
    for row in plan["items"]:
        if row.get("target_weight") is not None:
            weights[row.get("industry") or "未分类"] += row["target_weight"]
    entries = []
    for row in buys:
        event = evidence.event(row["stock"], "risk_warning", day) if evidence else None
        name = row.get("name") or ""
        entries.append(dict(stock=row["stock"], name=name, amount=row["amount"], weight=row["target_weight"],
                            confirmed=event is not None, name_hint="ST" in name.upper()))
    hints = [r for r in entries if r["name_hint"]]
    confirmed = sum(r["confirmed"] for r in entries)
    return dict(signal_date=plan["signal_date"], items=entries, hints=len(hints), confirmed=confirmed,
                unknown=len(entries)-confirmed, evidence_available=evidence is not None,
                hint_weight=sum(r["weight"] for r in hints), hint_amount=sum(r["amount"] for r in hints),
                max_stock=max(r.get("target_weight") or 0 for r in plan["items"]),
                max_industry=max(weights.values(), default=0), industry=weights.most_common(1)[0][0] if weights else None)


def _totals(account: dict) -> dict:
    rows = account["positions"]
    equity, cash = account["equity"], account["cash"]
    gross = sum(r["market_value"] for r in rows)
    stranded = sum(r["market_value"] for r in rows if r["stranded_delisted"])
    restricted = sum(r["market_value"] for r in rows if r["restricted"])
    if (equity <= 0 or not isclose(gross + cash, equity, abs_tol=.01)
            or not isclose(stranded, account["stranded_value"], abs_tol=.01)):
        raise ValueError("账户、持仓与受限市值不平。")
    items = account["plan"]["items"]
    orders = [r for r in items if r["status"] == "ready" and r["delta_shares"]]
    buy = sum(r["amount"] for r in orders if r["delta_shares"] > 0)
    sell = sum(r["amount"] for r in orders if r["delta_shares"] < 0)
    fees = sum(r["estimated_fee"] for r in orders)
    slippage = sum(r["estimated_slippage"] for r in orders)
    return dict(gross_exposure=gross/equity, listed_exposure=(gross-stranded)/equity,
                tradable_exposure=(gross-restricted)/equity, restricted_value=restricted, stranded_value=stranded,
                cash=cash, estimated_cash=cash + sell - buy - fees - slippage, buy_amount=buy, sell_amount=sell,
                fees=fees, slippage=slippage, adjustments=len(orders), blocked=sum(r["status"] == "blocked" for r in items),
                hold=sum(r["status"] == "hold" for r in items))


def _continuity(account, previous, source):
    carry = account.get("continuation")
    if carry and carry["anchor"] == source["date"]:
        return "handover"
    if previous is None:
        return "gap" if source.get("previous_missing") else "first"
    if previous.get("as_of") != source.get("prior_day") or previous.get("status") != "ready":
        return "gap"
    if any(account.get(k) != previous.get(k) for k in ("model_id", "package_id", "lifecycle_revision", "cost",
            "commission_bps", "slippage_bps", "initial_cash", "start")):
        return "changed"
    return account["reconciliation"]["status"]


def model_evidence(account: dict) -> tuple[list[str], str | None]:
    """Separate account history, same-date model replay and results earned after handover."""
    history = account["history"]
    carry = account.get("continuation") or {}
    details = [f"当前模型 · {account['label']} · {account['model_id']}"]
    alert = None

    def excess(rows, n):
        first, last = rows[-n-1], rows[-1]
        return last["equity"] / first["equity"] - last["benchmark"] / first["benchmark"]

    if carry:
        anchor = carry.get("anchor")
        index = next((i for i, row in enumerate(history) if row["date"] == anchor), None)
        if index is None:
            details.append("无法核验交接日，暂停计算接管后表现。")
        elif index == len(history) - 1:
            details.append(f"{anchor} 收盘交接，尚无接管后交易日。")
        else:
            n = len(history) - index - 1
            details.append(f"接管后 {n} 日超额 {excess(history, n):+.2%} · {anchor} 收盘至 {history[-1]['date']}")
    label = "连续账户" if carry else "模拟账户"
    for n in (5, 20, 60):
        if len(history) > n:
            value = excess(history, n)
            line = f"{label}近 {n} 日超额 {value:+.2%} · {history[-n-1]['date']} 至 {history[-1]['date']}"
            details.append(line)
            if n == 20 and value < 0:
                alert = line
    if carry:
        replay = account.get("model_history") or []
        for n in (5, 20, 60):
            if len(replay) > n and len(history) > n and all(
                    x["date"] == y["date"] for x, y in zip(replay[-n-1:], history[-n-1:])):
                details.append(f"当前模型历史回测近 {n} 日超额 {excess(replay, n):+.2%}")
    return details, alert


def _assess(a, market, source, prior, ledger_id):
    checks = []
    details = {k: [] for k in GROUPS}

    def flag(group, level, code, title, message):
        checks.append(dict(category=group, level=level, code=code, title=title, message=message))

    if a.get("status") != "ready":
        flag("data", "critical", "unverified", "账户未通过核验", a["message"])
        return dict(level="critical", summary=a["message"], groups=[], checks=checks, totals={},
                    continuity="blocked", change={})
    expected_arm = ("baseline" if source.get("native_baseline")
                    and (source.get("ledger_run_ids") or {}).get("production") == ledger_id else "candidate")
    if (a.get("as_of") != source["date"] or a.get("ledger_run_id") != ledger_id
            or "ledger_run_ids" in source and a.get("arm") != expected_arm):
        raise ValueError("风险来源与账本不一致。")
    totals = _totals(a)
    history = a["history"]
    pnl = a["equity"] - history[-2]["equity"]
    change = dict(pnl=pnl, equity=a["net_return"], excess_return=a["daily_excess_return"],
                  exposure=totals["listed_exposure"] - history[-2]["exposure"])
    daily = [r["net_return"] for r in history]
    streak = next((n for n, value in enumerate(reversed(daily)) if value >= 0), len(daily))
    vol = stdev(daily[-20:]) * 252 ** .5 if len(daily) >= 20 else None
    details["portfolio"] = [f"当前回撤 {a['drawdown']:.2%} · 历史最大 {a['max_drawdown']:.2%}",
                            f"连续亏损 {streak} 日", f"在市头寸下跌 10% 时估计损失 {a['equity']*totals['listed_exposure']*.1:,.2f} 元"]
    if vol is not None:
        details["portfolio"].append(f"近 20 日年化波动 {vol:.2%}")
    if a["drawdown"] < 0 and a["drawdown"] <= min(r["drawdown"] for r in history[:-1]):
        flag("portfolio", "warning", "drawdown", "回撤触及历史低点", details["portfolio"][0])
    if streak >= 3:
        flag("portfolio", "attention", "losses", "连续亏损", details["portfolio"][1])
    for r in a["risks"]:
        category = {"stock": "stock", "board": "industry", "industry": "industry"}.get(r.get("code"))
        if not category:
            category = "stock" if "受限" in r["title"] else "execution"
        flag(category, "critical" if r["level"] == "error" else "warning", r.get("code", r["title"]),
             r["title"], r["message"])
    details["stock"] = [f"{p['name']} · {p['weight']:.2%} · {p['status']}" for p in a["positions"]]
    industries = {}
    for p in a["positions"]:
        if not p["stranded_delisted"]:
            key = p.get("industry") or "未分类"
            industries[key] = industries.get(key, 0.) + p["weight"]
    names = {s["industry"]: s.get("label") for s in market["industries"]}
    details["industry"] = [f"{names.get(k) or k} · 占总权益 {weight:.2%}"
                           for k, weight in sorted(industries.items(), key=lambda row: -row[1])]
    stats = market["summary"]
    details["market"] = [market["regime"], *(f"{s['label']} {s['value']}" for s in market["signals"])]
    floor, ceiling = market["exposure_band"]
    if not floor <= totals["listed_exposure"] <= ceiling:
        flag("market", "attention", "band", "仓位偏离研究区间",
             f"在市仓位 {totals['listed_exposure']:.2%}，环境参考 {floor:.0%}–{ceiling:.0%}。仅作对照，预案遵循已封存策略。")
    if market["regime"] == "恐慌下跌":
        flag("market", "warning", "stress", "市场压力", market["advice"])
    details["model"], alert = model_evidence(a)
    if alert:
        flag("model", "attention", "recent", "账户近 20 日落后基准", alert)
    coverage = stats["traded_count"] - stats["price_count"]
    details["data"] = [f"原始仓 {stats['traded_count']:,} 只成交 · {stats['price_count']:,} 只有效复权价格",
                       f"账本与信号均核验至 {source['date']}"]
    if coverage:
        flag("data", "attention", "coverage", "复权统计范围", f"原始仓 {coverage:,} 只未计入价格统计，含策略池外证券。")
    continuity = _continuity(a, prior, source)
    rec = a["reconciliation"]
    if continuity in {"gap", "changed"}:
        change = {}
    if continuity == "handover":
        flag("execution", "attention", "handover", "生产策略交接",
             "已承接现金、持仓和成本。已结算成交沿用原信号，收盘后按新策略生成预案。")
    message = {"first": "首次建账，尚无上一交易日预案。", "gap": "上一交易日报告缺失或未通过核验，无法还原预案。",
               "changed": "账户或策略版本变化，停止跨版本对账。"}.get(continuity, rec["message"])
    if continuity in ("gap", "changed", "first", "unavailable"):
        flag("execution", "warning" if continuity == "gap" else "attention", continuity, "预案对账", message)
    execution = a["execution"]
    details["execution"] = [message, f"当日委托 {execution['orders']} 笔，未完全成交 {execution['shortfalls']} 笔",
                            *execution["reasons"], f"实际费用 {a['fees']:,.2f} 元，模拟滑点 {a['slippage']:,.2f} 元"]
    if execution["shortfalls"]:
        flag("execution", "warning", "fill", "委托未完全成交", "、".join(execution["reasons"]))
    if totals["estimated_cash"] < -.01:
        raise ValueError("调仓预算透支，停止发布。")
    groups = []
    for key, title in GROUPS.items():
        matches = [r for r in checks if r["category"] == key]
        worst = max(matches, key=lambda r: LEVELS.index(r["level"]), default={})
        groups.append(dict(key=key, title=title, level=worst.get("level", "normal"),
                           message=worst.get("message", "未触发提示"), details=details[key]))
    checks.sort(key=lambda r: LEVELS.index(r["level"]), reverse=True)
    plan = a["plan"]
    action = (f"预计调整 {totals['adjustments']} 只，待次日开盘复核。" if plan["status"] == "ready" else plan["message"])
    summary = (f"{market['regime']}，模拟组合当日 {a['net_return']:+.2%}，相对沪深300 {a['daily_excess_return']:+.2%}。"
               f"在市仓位 {totals['listed_exposure']:.2%}。{action}")
    return dict(level=checks[0]["level"] if checks else "normal", checks=checks, groups=groups, summary=summary,
                continuity=continuity, change=change, totals=totals)


def include_monitor(center: dict | None, monitor: dict) -> None:
    """Add close diagnostics to the account risk view without changing orders or portfolio limits."""
    if not center or not center.get("groups") or monitor.get("status") == "stable":
        return
    checks = center["checks"]
    level = "warning" if monitor.get("status") in {"review_retrain", "review_rollback"} else "attention"
    fees = next((row for row in monitor.get("checks", []) if row["key"] == "fees"), None)
    if fees and fees["alert"] is True:
        text = f"账户费用占期初净值从此前 20 日的 {fees['previous']:.4%} 升至近 20 日的 {fees['recent']:.4%}。"
    elif fees and fees["alert"] is None:
        text = "近 40 日的费用记录未通过核验，无法比较费用。"
    else:
        text = ""
    message = text + monitor.get("message", "")
    if not message or any(c.get("code") == "account_monitor" for c in checks):
        return
    checks.append(dict(category="model", level=level, code="account_monitor",
                       title="账户监测", message=message))
    checks.sort(key=lambda c: LEVELS.index(c["level"]), reverse=True)
    center["level"] = checks[0]["level"]
    for group in center["groups"]:
        if group["key"] == "model" and LEVELS.index(group["level"]) < LEVELS.index(level):
            group.update(level=level, message=message)


def enrich(accounts: dict, market: dict, source: dict, previous: dict | None) -> dict:
    """Summarize account-specific close risks. Only verified T-1 reports qualify for comparison."""
    from . import daily_report

    prior = (previous or {}).get("accounts", {})
    return {k: _assess(a, market, source, prior.get(k), daily_report.role_ledger(source, k))
            for k, a in accounts.items()}
