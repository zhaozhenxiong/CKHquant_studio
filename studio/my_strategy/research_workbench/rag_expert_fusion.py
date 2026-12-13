"""Freeze and apply the 68/32 versus RAG fusion policies on a shared stock-day panel."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from my_strategy.latent_quant.domestic_runner import FrozenInputs
from my_strategy.latent_quant.execution import Strategy, StudyCostModel, simulate
from my_strategy.latent_quant.market_evidence import MarketEvidence
from my_strategy.latent_quant.runner import COSTS, INITIAL_CASH
from .expert_blend_policy import BlendPolicy
from .rag_opt_execution import DOUBLE_COST_FLOOR

BASE_EXPERT_RELEASE = "tuned-hybrid-0000000000000000"
BASE_EXPERT_VERSION = "0000000000000000000000000000000000000000000000000000000000000000"
RAG_VERSION = "1111111111111111"
DEVELOPMENT_CUTOFF = "2026-07-28"
BLEND = BlendPolicy(68)
PORTFOLIO = Strategy(top_n=5, rebalance_days=10, max_weight=0.15,
                     max_industry_weight=0.15, min_score=None, selection_mode="cross_sectional_rank")
MIN_RAG_COVERAGE = 0.80
KEYS = ["stock", "date"]


@dataclass(frozen=True)
class Policy:
    rag_weight: float = 0.0
    cost_gate: bool = False


POLICIES = {
    "A": Policy(),
    "B": Policy(cost_gate=True),
    "C10": Policy(0.10),
    "C20": Policy(0.20),
    "D10": Policy(0.10, True),
    "D20": Policy(0.20, True),
}


def _component(rows: pd.DataFrame, columns: list[str], data: FrozenInputs) -> pd.DataFrame:
    scoped = rows[[*KEYS, *columns]].copy()
    scoped["date"] = pd.to_datetime(scoped["date"], errors="raise")
    if (scoped.duplicated(KEYS).any() or not scoped["stock"].isin(data.roster.index).all()
            or not scoped["date"].isin(data.sessions).all()):
        raise ValueError("融合输入出现重复键、超出锁定池的证券或超出评估窗口的日期。")
    return scoped


def _finite(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="raise").astype(float)
    return values.where(np.isfinite(values))


def build_scores(data: FrozenInputs, expert: pd.DataFrame, rag: pd.DataFrame) -> pd.DataFrame:
    """Align components by stock/day and rank over the same eligibility universe."""
    base = data.frame[[*KEYS, "signal_eligible"]].copy()
    if (not base.index.is_unique or base.duplicated(KEYS).any()
            or not base["stock"].isin(data.roster.index).all()
            or not base["date"].isin(data.sessions).all()):
        raise ValueError("融合行情输入的锁定证券和每日日历必须唯一且一致。")
    components = _component(expert, ["knn_score", "multimodal_score"], data)
    columns = ["rag_score", "absolute_q50"]
    if "rag_available" in rag.columns:
        columns.append("rag_available")
    analogs = _component(rag, columns, data)
    joined = base.merge(components, how="left", on=KEYS, validate="one_to_one")
    joined = joined.merge(analogs, how="left", on=KEYS, validate="one_to_one")
    joined.index = base.index
    eligible = joined["signal_eligible"].eq(True)
    for column in ("knn_score", "multimodal_score", "rag_score", "absolute_q50"):
        joined[column] = _finite(joined[column]).where(eligible)
    if "rag_available" in joined:
        valid = joined["rag_available"].dropna()
        if not valid.isin([True, False]).all():
            raise ValueError("RAG 覆盖标志无效。")
        joined[["rag_score", "absolute_q50"]] = joined[["rag_score", "absolute_q50"]].where(
            joined["rag_available"].eq(True), axis=0,
        )
    raw = joined[["knn_score", "multimodal_score"]]
    ranks = raw.groupby(joined["date"], sort=False).rank(method="average", pct=True)
    joined["knn_rank"] = ranks["knn_score"]
    joined["multimodal_rank"] = ranks["multimodal_score"]
    joined["base_score"] = BLEND.score(ranks["knn_score"], ranks["multimodal_score"])
    joined["rag_rank"] = joined["rag_score"].where(joined["base_score"].notna()).groupby(
        joined["date"], sort=False,
    ).rank(method="average", pct=True)
    joined["cost_evidence"] = np.select(
        [joined["base_score"].isna(), joined["absolute_q50"].isna(), joined["absolute_q50"].ge(DOUBLE_COST_FLOOR)],
        ["expert_unavailable", "rag_unavailable", "passed"], default="below_floor",
    )
    return joined


def decision_scores(scored: pd.DataFrame, sessions: pd.DatetimeIndex, policy_id: str
                    ) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Label incomplete evidence separately from measured poor expected returns."""
    policy = POLICIES[policy_id]
    in_window = scored["date"].isin(sessions)
    daily_key = scored["date"]
    basis = scored["base_score"].where(in_window)
    absolute = scored["absolute_q50"].notna()
    rank = scored["rag_rank"].notna()
    relevant = basis.notna()
    usable = relevant & (rank if policy.rag_weight else True) & (absolute if policy.cost_gate else True)
    passes = relevant & scored["absolute_q50"].ge(DOUBLE_COST_FLOOR)
    actionable = passes & (rank if policy.rag_weight else True)
    counts = pd.DataFrame({"base_rows": relevant, "rag_rows": usable, "cost_gate_passed": passes,
                           "actionable_passed_rows": actionable,
                           "measured_absolute_rows": relevant & absolute}).groupby(daily_key, sort=False).sum()
    counts = counts.reindex(sessions, fill_value=0)
    counts["rag_coverage"] = counts["rag_rows"].div(counts["base_rows"].where(counts["base_rows"].gt(0))).fillna(0.)
    enough = counts["rag_coverage"].ge(MIN_RAG_COVERAGE)
    no_pass = counts["cost_gate_passed"].eq(0)
    complete = counts["measured_absolute_rows"].eq(counts["base_rows"])
    defensive_cash = enough & no_pass & complete if policy.cost_gate else enough & False
    use_rag = enough & (counts["actionable_passed_rows"].gt(0) | defensive_cash) if policy.cost_gate else enough
    if policy == POLICIES["A"]:
        use_rag = enough & False
    counts["decision"] = np.select(
        [counts["base_rows"].eq(0), defensive_cash, use_rag], ["abstain", "defensive_cash", "rag"], default="base",
    )
    active = daily_key.map(use_rag).eq(True)
    scores = basis.copy()
    if policy.rag_weight:
        weighted = (1.0 - policy.rag_weight) * basis + policy.rag_weight * scored["rag_rank"]
        applied = active & rank
        scores.loc[applied] = weighted.loc[applied]
    if policy.cost_gate:
        cash = daily_key.map(defensive_cash).eq(True)
        scores = scores.where(~active | cash | actionable)
    exposure = pd.Series(1.0, index=sessions).mask(defensive_cash, 0.)
    return scores, exposure, counts.rename_axis("date")


def run_policy(data: FrozenInputs, scored: pd.DataFrame, sessions: pd.DatetimeIndex, policy_id: str, *,
               run_id: str, cost: str, market_evidence: MarketEvidence | None = None) -> dict:
    """Run the native next-open simulator and attach daily policy audit fields."""
    scores, exposure, audit = decision_scores(scored, sessions, policy_id)
    outcome = simulate(
        data.frame, scores, sessions, data.benchmark_returns, run_id=run_id, strategy=PORTFOLIO,
        initial_cash=INITIAL_CASH, cost_multiplier=COSTS[cost], base_cost_model=StudyCostModel(),
        market_status=data.market_status, roster=data.roster, target_exposure=exposure, market_evidence=market_evidence,
    )
    audit.index = audit.index.strftime("%Y-%m-%d")
    outcome["fusion_daily"] = audit.reset_index()
    return outcome
