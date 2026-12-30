"""Close-only holding health and local replacement policy shared by replay and daily plans."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import floor, isfinite

import pandas as pd


@dataclass(frozen=True)
class Flexible:
    weak_score: float = .55
    severe_score: float = .50
    weak_rank: float = .30
    severe_rank: float = .50
    weak_days: int = 3
    severe_days: int = 2
    limit: int = 2
    cooldown: int = 3
    min_hold: int = 2
    gap: float = .10
    prior_fraction: float = .10
    use_rank: bool = True
    use_severe: bool = True
    trend: bool = False
    adaptive: bool = False

    def __post_init__(self):
        if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in (
                self.weak_score, self.severe_score, self.weak_rank, self.severe_rank,
                self.gap, self.prior_fraction)):
            raise ValueError("Flexible score thresholds and proportions must be in [0, 1]")
        if (not self.prior_fraction or self.severe_score > self.weak_score
                or self.use_rank and self.severe_rank < self.weak_rank):
            raise ValueError("Invalid flexible signal thresholds")
        if any(type(v) is not int or v < low for v, low in (
                (self.weak_days, 2), (self.severe_days, 2), (self.limit, 1),
                (self.cooldown, 0), (self.min_hold, 1))) or self.weak_days > 5 or self.severe_days > 5:
            raise ValueError("Invalid flexible holding or confirmation period")
        if any(type(v) is not bool for v in (self.use_rank, self.use_severe, self.trend, self.adaptive)):
            raise ValueError("Flexible switches must be boolean")


def _breadth(current: dict) -> float | None:
    moves = []
    for row in current.values():
        close, ref = getattr(row, "trade_close", None), getattr(row, "provider_preclose", None)
        if pd.isna(ref) or not float(ref) > 0:
            ref = getattr(row, "prev_trade_close", None)
        if pd.notna(close) and pd.notna(ref) and close > 0 and ref > 0:
            moves.append(close > ref)
    return float(sum(moves) / len(moves)) if moves else None


def observe(policy: Flexible, day, ranked, held: set, restricted: set, marks: dict, current: dict,
            previous: dict | None, sold: set, *, cache: dict | None = None) -> dict:
    """Advance once per verified session. Callers break the chain on a date or version gap.

    ranked is sorted by descending formal score, then symbol. Only *filled* full exits
    start a cooldown. Restricted or unscored holdings break both streaks.
    """
    date = day.date().isoformat()
    old = previous or {}
    if old.get("date", "") >= date:
        raise ValueError("Duplicate or reversed flexible signal day")
    cached = cache if cache is not None else {}
    if "ranks" not in cached:
        stocks = ranked.stock.tolist()
        if len(set(stocks)) != len(stocks):
            raise ValueError("Duplicate stock in flexible signal pool")
        scores = dict(zip(stocks, ranked.score.tolist()))
        if any(not isfinite(v) for v in scores.values()):
            raise ValueError("Non-finite flexible score")
        cached.update(stocks=stocks, ranks=dict(zip(stocks, range(1, len(stocks) + 1))), scores=scores)
    stocks, ranks, scores = cached["stocks"], cached["ranks"], cached["scores"]
    # A personal portfolio stores only its own rows from the sealed full-pool ranking.
    # Never renumber these sparse rows or use the portfolio length as the denominator.
    pool = cached.get("pool_size", len(ranks))
    if "pool_size" in cached:
        if (type(pool) is not int or pool < len(stocks) or len(stocks) != len(ranks)
                or set(stocks) != set(ranks) or set(stocks) != set(scores)
                or len(set(ranks.values())) != len(ranks)
                or any(type(v) is not int or not 1 <= v <= pool for v in ranks.values())
                or any(type(v) not in (int, float) or not isfinite(v) for v in scores.values())
                or stocks != sorted(stocks, key=ranks.get)
                or stocks != sorted(stocks, key=lambda s: (-scores[s], s))):
            raise ValueError("Invalid sparse flexible signal pool")
    if policy.adaptive and "breadth" not in cached:
        cached["breadth"] = _breadth(current)
    breadth = cached.get("breadth") if policy.adaptive else None
    required = max(2, policy.weak_days - int(breadth is not None and breadth < .40))
    cooldown = {s: n - 1 for s, n in old.get("cooldown", {}).items() if n > 1}
    if policy.cooldown:
        cooldown.update(dict.fromkeys(sold - held, policy.cooldown))
    prior = {h["stock"]: h for h in old.get("health", [])}
    health = []
    for stock in sorted(held):
        prev = prior.get(stock, {})
        rank, score = ranks.get(stock), scores.get(stock)
        mark = marks.get(stock)
        stale = stock in restricted or not mark or mark.date != day
        price = None if stale else float(mark.price)
        history = [*prev.get("history", [])[-4:], dict(date=date, score=score, rank=rank, price=price)]
        age = prev.get("age", 0) + 1
        weak = severe = 0
        status, reason = "normal", "未达到弱势条件"
        if stale:
            status, reason = "restricted", "交易受限或估值非当日，连续计数中断"
        elif rank is None:
            status, reason = "missing", "缺少当日合格池评分，连续计数中断"
        else:
            fraction = rank / pool
            if score < policy.weak_score and (not policy.use_rank or fraction > policy.weak_rank):
                weak = prev.get("weak_days", 0) + 1
                if policy.use_severe and score < policy.severe_score and (
                        not policy.use_rank or fraction > policy.severe_rank):
                    severe = prev.get("severe_days", 0) + 1
                status = "watch" if weak == 1 else "weak"
                reason = f"一般走弱 {weak}/{required} 日"
                if severe:
                    reason += f"，严重走弱 {severe}/{policy.severe_days} 日"
                if weak >= required or severe >= policy.severe_days:
                    if age < policy.min_hold:
                        reason += "，未满最短持有期"
                    elif policy.trend and (len(history) < 2 or not history[-2]["price"]
                                           or price >= history[-2]["price"]):
                        reason += "，价格未确认走弱"
                    else:
                        status = "confirmed"
        health.append(dict(stock=stock, rank=rank, score=score, age=age, weak_days=weak, severe_days=severe,
                           history=history, reason=reason, status=status))
    queue = sorted((h for h in health if h["status"] == "confirmed"),
                   key=lambda h: (h["severe_days"] < policy.severe_days, h["score"], -h["rank"], h["stock"]))
    for h in queue[policy.limit:]:
        h.update(status="queued", reason=h["reason"] + "，超过当日名额，次日重评")
    cutoff = floor(pool * policy.prior_fraction)
    leaders = stocks[:cutoff] if "pool_size" not in cached else [s for s in stocks if ranks[s] <= cutoff]
    return dict(date=date, health=health, cooldown=cooldown, pool=pool, breadth=breadth,
                leaders=leaders if policy.prior_fraction < 1 else [],
                exits=[h["stock"] for h in queue[:policy.limit]], actions=[], vacancies=[])


def local_targets(policy: Flexible, state: dict, previous: dict | None, ranked, day, current: dict,
                  marks: dict, weights: dict, strategy, exposure: float, equity: float, sold: set) -> dict:
    """Keep continuing shares unchanged. Refill only proven flexible vacancies, never generic cash."""
    old = previous or {}
    exiting = set(state["exits"])
    health = {h["stock"]: h for h in state["health"]}
    needs = [dict(stock=s, score=health[s]["score"], rank=health[s]["rank"], reason=health[s]["reason"],
                  refill=False) for s in state["exits"]]
    vacancies = [v for v in old.get("vacancies", []) if (v["refill"] or v["stock"] in sold)
                 and v["stock"] not in weights and v.get("replacement") not in weights]
    free = max(0, strategy.top_n - len(weights))
    needs.extend(dict(v, refill=True, reason="前次退出后保留现金，重新筛选") for v in vacancies[:free])
    targets = {s: w for s, w in weights.items() if s not in exiting}
    boards, industries = Counter(), Counter()
    for s, weight in targets.items():
        boards[marks[s].board] += weight
        industries[marks[s].industry] += weight
    leaders = set(old.get("leaders", []))
    candidates = [(s, float(score)) for s, score in zip(ranked.stock.iloc[:strategy.top_n], ranked.score.iloc[:strategy.top_n])
                  if s not in weights and s not in state["cooldown"] and (policy.prior_fraction == 1 or s in leaders)]
    for i, need in enumerate(needs):
        item = {k: need[k] for k in ("stock", "score", "rank", "refill", "reason")}
        item["replacement"] = None
        if i < policy.limit:
            for s, score in candidates:
                m = marks.get(s)
                if (s in targets or s == need["stock"] or not m or m.date != day
                        or score - need["score"] + 1e-12 < policy.gap or not m.industry):
                    continue
                room = min(strategy.max_weight, (1 - strategy.cash_buffer) * exposure / strategy.top_n,
                           (1 - strategy.cash_buffer) * exposure - sum(targets.values()),
                           strategy.max_board_weight - boards[m.board],
                           strategy.max_industry_weight - industries[m.industry])
                amount = getattr(current.get(s), "amount", None)
                lot = 200 if m.board == "star" else 100
                if (room * equity < lot * m.price or pd.isna(amount) or not isfinite(amount)
                        or amount * strategy.participation < lot * m.price):
                    continue
                boards[m.board] += room
                industries[m.industry] += room
                targets[s] = room
                item.update(replacement=s, replacement_score=score, gap=score - need["score"])
                break
            if not item["refill"] or item["replacement"]:
                state["actions"].append(item)
        state["vacancies"].append(item)
    return targets
