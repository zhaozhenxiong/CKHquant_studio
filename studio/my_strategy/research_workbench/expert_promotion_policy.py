"""Versioned gates for newly sealed paired rounds. Historical v1 rounds retain their rules."""

from __future__ import annotations

from hashlib import sha256
from math import isfinite, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.run_context import stable_hash

VERSION = "quality_rank_v2"
KNN_CHOICES = (0, 20, 40, 68)
TIE_LIMIT, TIE_SESSIONS = .80, 5
# Conservative deployment limits, frozen before the first independent date.
# They are risk budgets, not estimates fitted to confirmation data.
GATES = {"min_sessions": 20, "min_edge": .001, "drawdown_tolerance": .01,
         "turnover_ratio": 1.5, "turnover_tolerance": .01, "stress_multiplier": 3.0}
WEIGHTS = {"excess_return": 25, "drawdown": 20, "sharpe": 15, "calmar": 10,
           "turnover": 10, "stability": 10, "regime_win_rate": 10}


def implementation() -> str:
    """Bind prediction, ranking and execution sources, independent of UI, market date and paths."""
    files = ("expert_tail_replay.py", "expert_full_rag_evidence.py", "expert_blend_policy.py",
             "expert_research.py", "expert_hybrid_study.py", "expert_calibration.py",
             "../latent_quant/signal_experts.py", "../latent_quant/knn_backend.py",
             "inference_source.py", "expert_stock_inference.py", "expert_full_rag_round.py",
             "expert_full_rag_study.py", "expert_full_rag_historical_inputs.py",
             "expert_replay.py", "expert_decision_evidence.py", "v2_rotation_expert.py",
             "v2_rotation_candidate.py", "v2_joint.py", "v2_stability_grid.py",
             "../latent_quant/models.py", "../latent_quant/data.py", "data.py", "rag_training_retrieval.py",
             "evidence_features.py", "evidence_text.py",
             "expert_full_rag_panel.py", "expert_full_rag_confirmation.py", "expert_promotion_policy.py",
             "expert_lifecycle_checks.py", "../latent_quant/execution.py", "../execution/cost_model.py",
             "../execution/broker.py", "../execution/ledger.py", "../execution/order.py")
    base = Path(__file__).parent
    sources = {name: sha256((base / name).read_text(encoding="utf-8").encode()).hexdigest()
               for name in files}
    # The review module also renders unrelated status copy. Bind only the shared ranking math.
    import ast
    review = ast.parse((base / "evolution_review.py").read_text(encoding="utf-8"))
    sources.update({f"ranking.{node.name}": sha256(ast.dump(node).encode()).hexdigest()
                    for node in review.body if isinstance(node, ast.FunctionDef)
                    and node.name in ("_total", "_stability", "_metrics", "_scores")})
    return stable_hash(sources)


def freeze() -> dict:
    """Snapshot the full search and publication policy before development or observation."""
    return {"version": VERSION, "implementation": implementation(), "knn_weights": list(KNN_CHOICES),
            "tie_limit": TIE_LIMIT, "tie_sessions": TIE_SESSIONS, "gates": dict(GATES), "weights": dict(WEIGHTS)}


def quality(frame: pd.DataFrame, sessions: pd.DatetimeIndex) -> dict:
    """Measure consecutive tied cross-sections per expert on ordered development sessions only."""
    if (not len(sessions) or not sessions.is_unique or not sessions.is_monotonic_increasing
            or frame.duplicated(["date", "stock"]).any() or not frame.date.isin(sessions).all()):
        raise ValueError("专家质量检查缺少有序且唯一的开发股票日。")
    result = {}
    for field in ("knn_rank", "multimodal_rank"):
        values = frame[field]
        valid = values.between(0, 1, inclusive="right").fillna(False)
        counts = frame.loc[valid].groupby(["date", field], observed=True).size()
        days = counts.groupby(level=0)
        shares = (days.max() / days.sum()).reindex(sessions)
        tied = shares.ge(TIE_LIMIT)
        longest = int(tied.groupby((~tied).cumsum()).sum().max())
        min_sample = int(days.sum().reindex(sessions).fillna(0).min())
        result[field] = {"longest_streak": longest, "missing_days": int(shares.isna().sum()),
                         "valid": int(valid.sum()), "sessions": len(sessions),
                         "max_tie": float(shares.max()) if shares.notna().any() else None,
                         "min_sample": min_sample,
                         "passed": bool(min_sample >= 2 and shares.notna().all() and longest < TIE_SESSIONS)}
    return result


def choices(checked: dict) -> list[int]:
    """Exclude degraded experts before search. Zero means no KNN fallback, even on sparse days."""
    if not checked["multimodal_rank"]["passed"]:
        return []
    return list(KNN_CHOICES) if checked["knn_rank"]["passed"] else [0]


def ledger_metrics(daily: pd.DataFrame) -> dict:
    """Rebuild the confirmation risk evidence from verified next-open cash ledgers."""
    returns = daily["net_return"].astype(float)
    equity = daily["equity"].astype(float)
    turnover = daily["turnover"].astype(float)
    if (len(daily) < 2 or not np.isfinite(pd.concat([returns, equity, turnover])).all()
            or (turnover < 0).any() or (equity <= 0).any()):
        raise ValueError("确认期风险账本缺失或包含无效数值。")
    volatility = float(returns.std())
    cut = len(returns) // 2
    return {"max_drawdown": float((equity / equity.cummax() - 1).min()),
            "mean_daily_turnover": float(turnover.mean()),
            "sharpe": float(returns.mean() / volatility * sqrt(252)) if volatility else 0.,
            "half_returns": [float((1 + period).prod() - 1) for period in (returns.iloc[:cut], returns.iloc[cut:])]}


def assess(report: dict, switch_cost: float | None = None) -> dict:
    """Compare a verified prospective pair. Costs and returns are fractions of equity."""
    policy = report["selection_policy"]
    if policy.get("version") != VERSION or policy.get("gates") != GATES:
        raise ValueError("晋升规则与封存版本不一致。")
    limits = policy["gates"]
    if switch_cost is None:
        # Full liquidation and repurchase estimate until the handover preview supplies a value.
        from my_strategy.latent_quant.execution import StudyCostModel, scaled_study_cost
        expense = scaled_study_cost(2, StudyCostModel(**report["expense_model"]))
        orders = sum(report[key]["params"]["top_n"] for key in ("candidate", "incumbent"))
        switch_cost = (2 * (expense.commission + expense.transfer_fee + expense.slippage)
                       + expense.stamp_tax + orders * expense.min_commission / report["initial_cash"])
    if type(switch_cost) not in (int, float) or not isfinite(switch_cost) or switch_cost < 0:
        raise ValueError("交接成本必须是非负有限的净值比例。")
    blocks = []
    if report["sessions"] < limits["min_sessions"]:
        blocks.append("独立确认交易日不足")
    floor = switch_cost + limits["min_edge"]
    gains = {}
    for cost in ("normal", "double", "stress"):
        old, new = (report[key][cost] for key in ("baseline", "selected"))
        for leg in (old, new):
            values = [leg[k] for k in ("total_return", "max_drawdown", "mean_daily_turnover", "sharpe")]
            if (len(leg["half_returns"]) != 2 or any(type(v) not in (int, float) or not isfinite(v)
                    for v in (*values, *leg["half_returns"]))):
                raise ValueError("晋升检查缺少有效的分段收益和成本证据。")
        gains[cost] = new["total_return"] - old["total_return"]
        if gains[cost] <= (floor if cost == "double" else 0) + 1e-12:
            blocks.append({"normal": "常规成本下未领先", "double": "双倍成本优势未覆盖交接成本和最低增益",
                           "stress": "压力成本下未领先"}[cost])
        if new["max_drawdown"] < old["max_drawdown"] - limits["drawdown_tolerance"]:
            blocks.append("最大回撤恶化超限")
        if cost == "double":
            if new["mean_daily_turnover"] > limits["turnover_ratio"] * old["mean_daily_turnover"] + limits["turnover_tolerance"]:
                blocks.append("换手率异常增加")
            if new["sharpe"] < old["sharpe"]:
                blocks.append("收益风险比下降")
            if any(a < b - limits["drawdown_tolerance"] for a, b in zip(new["half_returns"], old["half_returns"])):
                blocks.append("分段收益落后超限")
    blocks = list(dict.fromkeys(blocks))
    return {"version": VERSION, "passed": not blocks, "blockers": blocks, "reason": "；".join(blocks),
            "switch_cost": switch_cost, "required_edge": floor, "gains": gains}
