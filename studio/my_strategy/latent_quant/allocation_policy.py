"""Opt-in, close-known sizing and position management for simulated portfolios."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import median
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .execution import Mark, Strategy

EPS = 1e-12


@dataclass(frozen=True)
class Allocation:
    """W0 maintains legacy sizing. W1–W5 redistribute within the same risk budget."""

    weighting: str = "W0"
    min_weight: float = 0.
    min_gap: float = 0.
    trend_action: str = "none"
    trend_floor: float = .5
    exit_rule: str = "none"
    exit_fraction: float = 1.
    exit_rank: int = 16
    exit_days: int = 5
    score_floor: float = .5
    volatility_limit: float = .05
    drawdown_limit: float = .10
    proceeds: str = "cash"

    def __post_init__(self) -> None:
        for name, allowed in (
            ("weighting", ("W0", "W1", "W2", "W3", "W4", "W5")),
            ("trend_action", ("none", "entry", "retain", "weight")),
            ("exit_rule", ("none", "rank", "score", "trend", "time", "volatility", "trailing", "risk")),
            ("proceeds", ("cash", "replace", "redistribute")),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"Invalid allocation {name}")
        for name in ("min_weight", "min_gap", "trend_floor", "exit_fraction", "score_floor",
                     "volatility_limit", "drawdown_limit"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid allocation fraction: {name}")
            if value == 0 and name in ("exit_fraction", "volatility_limit", "drawdown_limit"):
                raise ValueError(f"Allocation {name} must be positive")
        for name in ("exit_rank", "exit_days"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"Invalid allocation {name}")

    def attach(self, rows: pd.DataFrame, index: pd.Index, inputs: pd.DataFrame | None,
               strategy: Strategy) -> None:
        """Attach only required, strictly row-aligned features to the private simulation rows."""
        if self.min_weight > min(strategy.max_weight, (1 - strategy.cash_buffer) / strategy.top_n) + EPS:
            raise ValueError("Allocation min_weight exceeds the strategy's per-slot budget")
        required = set()
        if self.weighting == "W3":
            required.add("confidence")
        if self.weighting in ("W4", "W5") or self.exit_rule == "volatility":
            required.add("volatility")
        if self.trend_action != "none" or self.exit_rule == "trend":
            required.add("trend")
        if self.exit_rule == "risk":
            required.add("risk")
        if inputs is not None and (not inputs.index.equals(index) or not index.is_unique or not inputs.columns.is_unique):
            raise ValueError("Allocation inputs must be aligned to unique execution rows")
        for name in sorted(required):
            if inputs is None or name not in inputs:
                raise ValueError(f"Missing allocation input: {name}")
            series = inputs[name].reindex(rows.index)
            if name == "risk":
                if not pd.api.types.is_bool_dtype(series.dtype) or series.isna().any():
                    raise ValueError("Allocation risk must contain explicit booleans")
                rows[name] = series
            else:
                values = pd.to_numeric(series, errors="raise").to_numpy(dtype=float, na_value=np.nan)
                valid = values[~np.isnan(values)]
                if (not np.isfinite(valid).all()
                        or (name == "volatility" and (valid <= 0).any())
                        or (name != "volatility" and ((valid < 0) | (valid > 1)).any())):
                    raise ValueError(f"Invalid allocation input: {name}")
                rows[name] = values

    def blocks_entry(self, row) -> str:
        if self.exit_rule == "risk" and row.risk:
            return "risk_excluded"
        if self.trend_action == "entry" and row.trend < self.trend_floor:
            return "trend_entry_filter"
        return ""

def _spread(weights: dict[str, float], preference: dict[str, float], marks: dict[str, Mark],
            strategy: Strategy, budget: float) -> dict[str, float]:
    """Allocate residual budget proportionally until every remaining route hits a cap."""
    groups = defaultdict(list)
    for stock in weights:
        mark = marks[stock]
        groups["board", mark.board].append(stock)
        if mark.industry is not None:
            groups["industry", mark.industry].append(stock)
    limits = [(group, getattr(strategy, f"max_{kind}_weight")) for (kind, _), group in groups.items()]
    limits.extend(([s], strategy.max_weight) for s in weights)
    active = dict(preference)
    while active and (cash := budget - sum(weights.values())) > EPS:
        step = cash / sum(active.values())
        blocked = ()
        for group, cap in limits:
            rate = sum(active.get(s, 0.) for s in group)
            if rate > 0:
                room = cap - sum(weights[s] for s in group)
                if room / rate < step:
                    step, blocked = max(0., room / rate), group
        for stock, factor in active.items():
            weights[stock] += step * factor
        if not blocked:
            break
        for stock in blocked:
            active.pop(stock, None)
    return weights


def resize(allocation: Allocation, selected: dict, marks: dict[str, Mark], strategy: Strategy,
           budget: float) -> dict[str, float]:
    """Starting from the minimum, split the budget using same-session measurements only."""
    base = {stock: allocation.min_weight for stock in selected}
    vol = [row.volatility for _, row in selected.values() if pd.notna(getattr(row, "volatility", None))]
    neutral_vol = median(vol) if vol else 1.
    pref = {}
    for stock, (rank, row) in selected.items():
        value = 1.
        if allocation.weighting in ("W2", "W5"):
            value /= sqrt(rank)
        if allocation.weighting == "W3":
            value = max(row.confidence, .001) if pd.notna(row.confidence) else .5
        if allocation.weighting in ("W4", "W5"):
            value /= max(row.volatility if pd.notna(row.volatility) else neutral_vol, 1e-6)
        if allocation.trend_action == "weight" and pd.notna(row.trend):
            value *= .5 + row.trend
        pref[stock] = value
    return _spread(base, pref, marks, strategy, budget)


@dataclass
class Holding:
    """Signal-day state for one uninterrupted, actually filled position."""

    entry_rank: int | None
    first: int
    peak: float
    previous: float | None = None
    streak: int = 0
    cut_to: float | None = None

    def check(self, policy: Allocation, index: int, row, rank: int | None,
              close: float | None, shares: int) -> float | None:
        """Return a share ceiling; a continuous signal cuts once and retries failed sales."""
        if close is not None:
            self.peak = max(self.peak, close)
        score = float(row.score) if rank is not None else None
        rule = policy.exit_rule
        if rule == "rank":
            active = rank is not None and rank > policy.exit_rank
        elif rule == "score":
            active = score is not None and score < policy.score_floor
        elif rule == "trend":
            active = (score is not None and self.previous is not None and score < self.previous
                      and row.trend < policy.trend_floor)
        elif rule == "volatility":
            active = row is not None and row.volatility >= policy.volatility_limit
        elif rule == "risk":
            active = row is not None and row.risk
        elif rule == "time":
            active = index - self.first + 1 >= policy.exit_days
        elif rule == "trailing":
            active = close is not None and close <= self.peak * (1 - policy.drawdown_limit)
        else:
            active = False
        self.previous = score
        self.streak = self.streak + 1 if active else 0
        triggered = self.streak >= (2 if rule in ("rank", "score") else 1)
        if triggered and self.cut_to is None:
            self.cut_to = shares * (1 - policy.exit_fraction)
        if not triggered and self.cut_to is not None and shares <= self.cut_to + EPS:
            self.cut_to = None
        return self.cut_to


def exit_targets(policy: Allocation, strategy: Strategy, weights: dict[str, float],
                 cuts: dict[str, float], marks: dict[str, Mark], day: pd.Timestamp,
                 ranked: pd.DataFrame, budget: float) -> dict[str, float]:
    """Use only the freed capital on non-scheduled exits. Never buy a stale mark."""
    targets = {s: w for s, w in (weights | cuts).items() if w > EPS}
    if policy.proceeds == "cash":
        return targets
    budget = min(budget, sum(weights.values()))
    if policy.proceeds == "redistribute":
        eligible = set(ranked.stock)
        active = {s: w for s, w in targets.items()
                  if s not in cuts and marks[s].date == day and s in eligible}
        return _spread(targets, active, marks, strategy, budget)
    for row in ranked.itertuples(index=False):
        free = budget - sum(targets.values())
        if len(targets) >= strategy.top_n or free <= EPS:
            break
        mark = marks.get(row.stock)
        if row.stock in weights or not mark or mark.date != day or policy.blocks_entry(row):
            continue
        room = min(free, strategy.max_weight)
        for field in ("board", "industry"):
            key = getattr(mark, field)
            if key is not None:
                used = sum(w for s, w in targets.items() if getattr(marks[s], field) == key)
                room = min(room, getattr(strategy, f"max_{field}_weight") - used)
        if room > EPS and room + EPS >= policy.min_weight:
            targets[row.stock] = room
    return targets
