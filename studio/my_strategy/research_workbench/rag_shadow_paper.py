"""Close-known RAG paper plans and next-open simulated ledgers."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Mapping

import numpy as np
import pandas as pd

from my_strategy.latent_quant.domestic_runner import FrozenInputs
from my_strategy.latent_quant.execution import StudyCostModel, simulate
from my_strategy.latent_quant.market_evidence import MarketEvidence, execution_evidence_identity
from my_strategy.latent_quant.runner import COSTS, _verify_ledger
from .expert_decision_evidence import reconcile
from .rag_opt_execution import POLICIES, _policy_inputs


_POLICY = next(policy for policy in POLICIES if policy.name == "cost_gate")
_KEYS = ["stock", "date"]
_SCORES = ["q10", "q50", "q90", "absolute_q50"]
_INTENT_FIELDS = [
    "signal_date", "stock", "side", "signal_equity", "reference_close", "reference_date",
    "prior_amount", "target_weight", "desired_shares", "requested_shares", "plan_reason",
]
_TARGET_FIELDS = ["stock", "score", "score_rank", "board", "industry", "target_weight"]
_QUOTES = {"stock", "date", "signal_eligible", "trade_open", "trade_close", "has_trade_price",
           "amount", "volume", "board", "industry"}


def _date(value) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tz is not None or stamp != stamp.normalize():
        raise ValueError("Session must be an unambiguous exchange date")
    return stamp


def _calendar(values) -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex(values)
    if (dates.empty or dates.tz is not None or dates.has_duplicates or dates.hasnans
            or not dates.is_monotonic_increasing or not dates.equals(dates.normalize())):
        raise ValueError("The verified calendar must contain unique ordered exchange dates")
    return dates


def _scope(data: FrozenInputs, calendar: pd.DatetimeIndex, start, through) -> FrozenInputs:
    first, last = _date(start), _date(through)
    if first > last or first not in calendar or last not in calendar:
        raise ValueError("Paper replay boundaries must be verified trading sessions")
    sessions = calendar[(calendar >= first) & (calendar <= last)]
    observed = pd.DatetimeIndex(data.sessions)
    observed = observed[(observed >= first) & (observed <= last)]
    if not observed.equals(sessions):
        raise ValueError("Verified session is missing in the bounded market input")
    if not _QUOTES.issubset(data.frame):
        raise ValueError("Paper input is missing required execution quote fields")
    frame = data.frame.loc[data.frame["date"].isin(sessions)].copy()
    if (not frame.index.is_unique or frame.duplicated(_KEYS).any()
            or not sessions.isin(frame["date"]).all()):
        raise ValueError("Paper input has missing dates or conflicting stock/day keys")
    if data.roster is None or not data.roster.index.is_unique or not frame["stock"].isin(data.roster.index).all():
        raise ValueError("Paper input contains stocks outside the frozen universe")
    if not data.benchmark_returns.index.is_unique:
        raise ValueError("Benchmark sessions are duplicated")
    benchmark = data.benchmark_returns.reindex(sessions)
    if not np.isfinite(benchmark.to_numpy(dtype=float)).all():
        raise ValueError("Benchmark return is unavailable for a paper session")
    market_status = data.market_status
    if not market_status.empty:
        market_status = market_status.loc[market_status["date"].isin(sessions)].copy()
        if market_status.duplicated(_KEYS).any():
            raise ValueError("Duplicate securities market status cannot be replayed")
    return replace(data, frame=frame, sessions=sessions, market_status=market_status, benchmark_returns=benchmark)


def _forecasts(data: FrozenInputs, scores: pd.DataFrame, *, include_final: bool) -> tuple[dict, pd.DataFrame]:
    if not set((*_KEYS, *_SCORES)).issubset(scores):
        raise ValueError("A sealed forecast must supply stock/day, three relative quantiles and absolute Q50")
    sealed = scores[[*_KEYS, *_SCORES]].copy()
    sealed["date"] = pd.to_datetime(sealed["date"], errors="raise")
    if sealed.duplicated(_KEYS).any() or not sealed["date"].isin(data.sessions).all():
        raise ValueError("Forecast contains duplicate or out-of-scope stock/day keys")
    value = sealed[_SCORES].astype("float64")
    if not np.isfinite(value.to_numpy()).all() or not value["q10"].le(value["q50"]).all() or not value["q50"].le(value["q90"]).all():
        raise ValueError("Forecast quantiles must be finite and ordered")
    sealed[_SCORES] = value
    days = data.sessions if include_final or sealed["date"].eq(data.sessions[-1]).any() else data.sessions[:-1]
    scheduled = data.frame.loc[data.frame["date"].isin(days) & data.frame["signal_eligible"].eq(True), _KEYS]
    expected = pd.MultiIndex.from_frame(scheduled)
    indexed = sealed.set_index(_KEYS)
    if not indexed.index.difference(expected).empty or not expected.difference(indexed.index).empty:
        raise ValueError("Sealed scores must match the eligible securities for each completed signal day")
    rows = indexed.reindex(expected)
    rows.index = scheduled.index
    passed = sealed["absolute_q50"].ge(_POLICY.min_absolute_return)
    audit = passed.groupby(sealed["date"]).agg(["sum", "size"]).reindex(days, fill_value=0).astype("Int64")
    audit = audit.rename(columns={"sum": "cost_gate_passed_rows", "size": "sealed_score_rows"})
    audit["cost_gate_rejected_rows"] = audit["sealed_score_rows"] - audit["cost_gate_passed_rows"]
    audit["absolute_q50_minimum"] = _POLICY.min_absolute_return
    audit.index = audit.index.strftime("%Y-%m-%d")
    return {"numeric": rows["q50"], "absolute": rows["absolute_q50"]}, audit


def _run(
    data: FrozenInputs, forecasts: dict, run_id: str, multiplier: float, market_evidence: MarketEvidence | None,
) -> dict:
    scores, strategy, exposure, _ = _policy_inputs(data, forecasts, data.sessions, _POLICY)
    return simulate(
        data.frame, scores, data.sessions, data.benchmark_returns, run_id=run_id, strategy=strategy,
        target_exposure=exposure, roster=data.roster, market_status=data.market_status,
        base_cost_model=StudyCostModel(), cost_multiplier=multiplier, market_evidence=market_evidence,
    )


def _records(frame: pd.DataFrame) -> list[dict]:
    return frame.astype(object).where(frame.notna(), None).to_dict(orient="records")


def _evidence_identity(market_evidence: MarketEvidence | None) -> dict:
    if market_evidence is not None:
        return {"source": "injected", "catalog_files": {}}
    return {"source": "catalog", "catalog_files": execution_evidence_identity()}


def plan_paper(
    data: FrozenInputs, scores: pd.DataFrame, *, start, signal_date, calendar, run_id: str,
    market_evidence: MarketEvidence | None = None,
) -> dict:
    """Return next-session intents without consuming any next-session market row."""
    calendar = _calendar(calendar)
    data = _scope(data, calendar, start, signal_date)
    forecasts, gate = _forecasts(data, scores, include_final=True)
    signal = data.sessions[-1]
    offset = calendar.get_loc(signal) + 1
    if offset == len(calendar):
        raise ValueError("Next trading date is missing from the verified calendar")
    next_day = calendar[offset]
    # The simulator emits plans when it has a subsequent calendar slot. That
    # placeholder carries no future quote and never leaves this planning view.
    sessions = data.sessions.append(pd.DatetimeIndex([next_day]))
    planning = replace(data, sessions=sessions, benchmark_returns=data.benchmark_returns.reindex(sessions, fill_value=0.))
    day = signal.date().isoformat()
    scenarios = {}
    for name, multiplier in COSTS.items():
        result = _run(planning, forecasts, run_id, multiplier, market_evidence)
        plans = result["decision_operations"].loc[
            result["decision_operations"]["signal_date"].eq(day), _INTENT_FIELDS,
        ]
        targets = result["decision_candidates"]
        targets = targets.loc[targets["signal_date"].eq(day) & targets["target_weight"].gt(0), _TARGET_FIELDS]
        selection = result["selection_daily"].join(gate, on="date")
        scenarios[name] = {
            "targets": _records(targets), "intents": _records(plans),
            "selection": _records(selection.loc[selection["date"].eq(day)])[0],
        }
    return {
        "status": "planned", "run_id": run_id, "signal_date": day, "execute_date": next_day.date().isoformat(),
        "observed_through": day, "scenarios": scenarios,
        "market_evidence": _evidence_identity(market_evidence),
    }


def _accounting(
    scenarios: Mapping[str, dict], sessions: pd.DatetimeIndex, coverage: Mapping | None,
) -> dict:
    unresolved = []
    if not coverage or coverage.get("complete") is not True:
        return {"status": "blocked", "reason": "unverified_corporate_action_coverage", "unresolved": unresolved}
    first, last = _date(coverage.get("from_date")), _date(coverage.get("through"))
    digest = coverage.get("sha256")
    events = coverage.get("events")
    if (first > sessions[0] or last < sessions[-1]
            or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
            or not isinstance(events, list)):
        raise ValueError("Corporate-action coverage must span the replay with a verified source digest")
    ids = set()
    for event in events:
        action_id, stock = event["event_id"], event["stock"]
        effective, record = _date(event["effective_date"]), _date(event["record_date"])
        kind = event["kind"]
        if (not isinstance(action_id, str) or not action_id or action_id in ids or not isinstance(stock, str)
                or record >= effective or not first <= effective <= last
                or kind not in {"cash_dividend", "share_split"}):
            raise ValueError("Invalid verified corporate action")
        ids.add(action_id)
        value = float(event["cash_per_share"] if kind == "cash_dividend" else event["share_ratio"])
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Corporate-action quantities must be finite and positive")
        if effective not in sessions:
            continue
        for cost, outcome in scenarios.items():
            positions = outcome["positions"]
            holdings = positions.loc[
                positions["stock"].eq(stock) & positions["date"].eq(record.date().isoformat()), "shares"
            ]
            shares = int(holdings.sum())
            if shares:
                unresolved.append({
                    "cost": cost, "event_id": action_id, "stock": stock, "kind": kind,
                    "record_date": record.date().isoformat(), "effective_date": effective.date().isoformat(),
                    "record_shares": shares,
                    "cash_entitlement": value * shares if kind == "cash_dividend" else None,
                    "post_split_share_equivalent": value * shares if kind == "share_split" else None,
                    "reason": "entitlement_not_booked_in_execution_ledger",
                })
    return {
        "status": "blocked" if unresolved else "verified",
        "reason": "unbooked_verified_corporate_actions" if unresolved else "",
        "source_sha256": digest, "unresolved": unresolved,
    }


def replay_paper(
    data: FrozenInputs, scores: pd.DataFrame, *, start, through, calendar, run_id: str,
    action_coverage: Mapping | None = None, market_evidence: MarketEvidence | None = None,
) -> dict:
    """Replay sequential sealed scores against observed opens and reconcile the native ledger."""
    data = _scope(data, _calendar(calendar), start, through)
    if len(data.sessions) < 2:
        raise ValueError("Next-open replay requires at least two completed sessions")
    forecasts, gate = _forecasts(data, scores, include_final=False)
    scenarios, verification = {}, {}
    for name, multiplier in COSTS.items():
        result = _run(data, forecasts, run_id, multiplier, market_evidence)
        verification[name] = {**_verify_ledger(result, data.sessions), "decisions": reconcile(result)}
        result["selection_daily"] = result["selection_daily"].join(gate, on="date")
        scenarios[name] = result
    accounting = _accounting(scenarios, data.sessions, action_coverage)
    return {
        "status": "accounting_blocked" if accounting["status"] == "blocked" else "reconciled",
        "run_id": run_id, "first_session": data.sessions[0].date().isoformat(),
        "observed_through": data.sessions[-1].date().isoformat(), "sessions": len(data.sessions),
        "scenarios": scenarios, "verification": verification, "accounting": accounting,
        "market_evidence": _evidence_identity(market_evidence),
    }
