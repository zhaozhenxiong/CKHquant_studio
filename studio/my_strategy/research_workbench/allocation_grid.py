"""Predeclared research arms. The first arm reproduces the unmodified trend-study portfolio."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from my_strategy.latent_quant.allocation_policy import Allocation

WEIGHTS = {"excess": 25, "drawdown": 15, "sharpe": 10, "calmar": 10, "stability": 15,
           "regime_win": 10, "efficiency": 10, "execution": 5}
MAX_JOINT = 16
FINALISTS = 4


@dataclass(frozen=True)
class Plan:
    id: str = "B"
    name: str = "基准 · 趋势多模态"
    group: str = "baseline"
    period: int = 12
    count: int = 8
    batches: int = 1
    retain: int | None = None
    source: str = "multi"
    policy: Allocation = Allocation()

    @property
    def phases(self) -> int:
        return self.period // self.batches


def grid() -> list[Plan]:
    base = Plan()
    result = [base]
    for period in (3, 5, 8, 10, 15, 20):
        result.append(Plan(f"R{period}", f"{period} 日调仓", "period", period=period))
    for n in (2, 4):
        result.append(Plan(f"L{n}", f"{n} 批轮动", "rotation", batches=n))
    for n in (12, 16, 24):
        result.append(Plan(f"H{n}", f"保留前 {n} 名", "retention", retain=n))
    result.append(Plan("HG", "换股分差 0.02", "retention", policy=Allocation(min_gap=.02)))
    for n in (10, 12, 16, 20):
        result.append(Plan(f"P{n}", f"分散至 {n} 只", "size", count=n))
    for i, name in enumerate(("等权递补", "排名加权", "置信度加权", "逆波动率", "排名与逆波动率"), 1):
        result.append(Plan(f"W{i}", name, "weight", policy=Allocation(weighting=f"W{i}", min_weight=.03)))
    for key, label, source, action in (
        ("T0", "关闭趋势", "off", "none"), ("T2", "连续趋势 KNN", "continuous", "none"),
        ("T3", "趋势重排前 30 名", "rerank", "none"), ("T4", "趋势辅助买入", "off", "entry"),
        ("T5", "趋势辅助留仓", "off", "retain"), ("T6", "趋势调整权重", "off", "weight"),
        ("T7", "下跌状态关闭趋势", "adaptive", "none"),
    ):
        result.append(Plan(key, label, "trend", source=source, retain=16 if action == "retain" else None,
                           policy=Allocation(trend_action=action)))
    for rule, label in (("rank", "排名"), ("score", "评分"), ("trend", "趋势"), ("time", "持有期限"),
                        ("volatility", "波动"), ("trailing", "移动回撤"), ("risk", "高波动普跌")):
        for fraction, text in ((1., "退出"), (.5, "减半")):
            result.append(Plan(f"X{rule}{int(2*fraction)}", label + text, "exit",
                               policy=Allocation(exit_rule=rule, exit_fraction=fraction)))
    for mode, label in (("replace", "递补"), ("redistribute", "再分配")):
        result.append(Plan(f"X{mode}", "排名退出后" + label, "exit", policy=Allocation(exit_rule="rank", proceeds=mode)))
    return result


def joint(shortlist: list[Plan]) -> list[Plan]:
    """Mix compatible independent changes. Avoid duplicating or overriding controls."""
    result = []
    base = asdict(Plan())
    for left, right in combinations(shortlist, 2):
        if left.group == right.group:
            continue
        params, policy = {}, {}
        for arm in (left, right):
            args = asdict(arm)
            policy.update({k: v for k, v in args.pop("policy").items() if base["policy"][k] != v})
            params.update({k: v for k, v in args.items() if k not in ("id", "name", "group") and base[k] != v})
        if left.retain and right.retain or {left.group, right.group} == {"trend", "retention"}:
            continue
        plan = Plan(f"J{len(result)+1:02}", f"{left.name} · {right.name}", "joint",
                    policy=Allocation(**policy), **params)
        if (plan.count % plan.batches or plan.period % plan.batches or (plan.retain and plan.retain <= plan.count)
                or (plan.source == "off" and plan.policy.exit_rule == "trend")
                or (plan.policy.trend_action == "weight" and plan.policy.weighting != "W0")
                or (plan.batches > 1 and plan.policy.exit_rule != "none")):
            continue
        result.append(plan)
        if len(result) == MAX_JOINT:
            break
    return result


def rank(rows: list[dict], *, final: bool) -> list[dict]:
    """Percentile scoring, average ties. Never rank an incomplete set of phase results for release."""
    if not rows or len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("参数集为空或重复。")
    weights = {k: v for k, v in WEIGHTS.items() if final or k != "stability"}
    data = pd.DataFrame(rows)[list(weights)]
    if not np.isfinite(data).all().all():
        raise ValueError("评分指标不完整。")
    points = data.rank(pct=True).mul(pd.Series(weights)).sum(axis=1) * 100 / sum(weights.values())
    return sorted([dict(r, score=float(points[i])) for i, r in enumerate(rows)],
                  key=lambda r: (-r["score"], r["id"]))


def summarize(plan: Plan, phases: list[dict], normal: dict | None = None, *, final=False) -> dict:
    offsets = sorted(row["offset"] for row in phases)
    if (offsets != list(range(plan.phases)) or not phases
            or any(r["id"] != plan.id or r["cost"] != "double" for r in phases)
            or (final and (not normal or normal["id"] != plan.id or normal["cost"] != "normal"
                           or normal["offset"] != 0))):
        raise ValueError("调仓起点、成本或候选证据不完整。")
    first = next(row for row in phases if not row["offset"])
    returns = np.array([r["net_return"] for r in phases])
    middle, worst = float(np.median(returns)), float(returns.min())
    metrics = {k: float(np.median([r[k] for r in phases])) for k in WEIGHTS if k != "stability"}
    values = asdict(plan)
    return {**metrics, "id": plan.id, "name": plan.name, "group": plan.group, "params": values,
            "description": f"{plan.period} 日 · {plan.count} 只 · {plan.batches} 批 · {plan.policy.weighting}",
            "phases": len(phases), "net_return": first["net_return"], "turnover": first["turnover"],
            "default_drawdown": first["drawdown"], "default_sharpe": first["sharpe"],
            "normal_return": normal["net_return"] if normal else None, "median_return": middle, "worst_return": worst,
            "stability": worst - float(np.std(returns)), "worst_drawdown": min(r["drawdown"] for r in phases),
            "eligible": bool(final and all(r["valid"] for r in [*phases, normal]))}
