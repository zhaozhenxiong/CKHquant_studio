"""Derive publication checks from sealed execution and observation evidence."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import expert_decision_evidence as decisions, expert_promotion_policy as promotion


RISK_SCHEMA = "khquant_order_risk_evidence_v1"
KNN_TIE_LIMIT = promotion.TIE_LIMIT
KNN_TIE_SESSIONS = promotion.TIE_SESSIONS


def portfolio_policy(model: dict):
    from my_strategy.latent_quant import execution
    from . import expert_full_rag_study as study

    return (execution.Strategy(**model["portfolio"]) if model.get("portfolio") else
            replace(study.BASE_PORTFOLIO, **{key: model["params"][key] for key in study.PARAMS}))

def _position_limits(result: dict, top_n: int) -> dict:
    """Count active broker slots and reconcile delisted positions kept at a frozen mark."""
    positions = result["positions"]
    states = positions["position_state"]
    if (not np.isfinite(positions["shares"].to_numpy(dtype=float)).all() or not positions["shares"].gt(0).all()
            or not states.isin(("listed", "stranded_delisted")).all()
            or positions[["date", "stock"]].isna().any().any()
            or positions.duplicated(["date", "stock"]).any()):
        raise ValueError("实际持仓状态或股票交易日记录无效。")
    listed = positions.loc[states.eq("listed")]
    listed_counts = listed.groupby("date")["stock"].size()
    if listed_counts.gt(top_n).any():
        raise ValueError("实际在市持股数量超过组合限制。")

    daily = result["daily"].set_index("date")
    if daily.empty or daily.index.hasnans or not daily.index.is_unique or not daily.index.is_monotonic_increasing:
        raise ValueError("日账本的交易日记录无效。")
    stranded = positions.loc[states.eq("stranded_delisted")]
    counts = stranded.groupby("date")["stock"].size().reindex(daily.index, fill_value=0)
    values = stranded.groupby("date")["market_value"].sum().reindex(daily.index, fill_value=0)
    if (not positions["date"].isin(daily.index).all()
            or not counts.eq(daily["delisted_positions"]).all()
            or not np.allclose(values.to_numpy(dtype=float), daily["stranded_delisted_value"].to_numpy(dtype=float),
                               atol=1e-7, rtol=0)):
        raise ValueError("退市挂账日数量或市值与账户账本不一致。")
    if stranded.empty:
        if daily["delist_transitions"].ne(0).any():
            raise ValueError("日账本的退市事件缺少挂账持仓。")
        return {}

    traded = result["trades"]
    listed_keys = listed.set_index(["date", "stock"])
    transitions = []
    frozen = ["shares", "mark_price", "mark_date", "market_value"]
    for stock, history in stranded.groupby("stock", sort=True):
        history = history.sort_values("date")
        row = history.iloc[0]
        when = row["detached_on"]
        if not isinstance(when, str) or when not in daily.index:
            raise ValueError("退市挂账缺少有效脱离日。")
        slot = daily.index.get_loc(when)
        prior = (daily.index[slot - 1], stock) if slot else None
        source = row["market_status_source"]
        operations = traded.loc[traded["symbol"].eq(stock)]
        signed_shares = operations["shares"].where(operations["action"].eq("BUY"), -operations["shares"])
        if (prior is None or prior not in listed_keys.index
                or not pd.Index(history["date"], name="date").equals(daily.index[slot:])
                or not history["detached_on"].eq(when).all()
                or not history["market_status"].eq("delisted").all()
                or not isinstance(source, str) or source.strip() in {"", "unavailable", "bar_status"}
                or not history["market_status_source"].eq(source).all()
                or not history["mark_is_stale"].eq(True).all()
                or not history["listed_market_value"].eq(0).all()
                or not isinstance(row["mark_date"], str) or row["mark_date"] >= when
                or not history[frozen].eq(listed_keys.loc[prior, frozen]).all().all()
                or not operations["action"].isin(("BUY", "SELL", "REDUCE")).all()
                or operations["date"].ge(when).any() or signed_shares.sum() != row["shares"]):
            raise ValueError(f"{stock} 退市挂账未能和脱离日、前一交易日持仓或成交逐笔核对。")
        transitions.append({"stock": stock, "detached_on": when, "source": source})

    by_date = pd.Series([row["detached_on"] for row in transitions]).value_counts()
    if not by_date.reindex(daily.index, fill_value=0).eq(daily["delist_transitions"]).all():
        raise ValueError("退市脱离事件与账户日账本不一致。")
    return {"detached_positions": {"max_active_listed": int(listed_counts.max()) if len(listed_counts) else 0,
                                   "count_at_end": int(counts.iloc[-1]), "marked_value_at_end": float(values.iloc[-1]),
                                   "transitions": transitions}}

def risk_constraints(result: dict, strategy) -> dict:
    """Check signal targets and buy-time cash; daily price drift is allowed.

    Raises ValueError for inconsistent decisions or violated explicit portfolio
    limits. Active positions consume named slots. Delisted assets remain in
    equity with independently reconciled detachment and frozen valuation.
    """
    policy = asdict(strategy) if is_dataclass(strategy) else dict(strategy)
    limits = {key: policy[key] for key in ("top_n", "max_weight", "max_industry_weight", "cash_buffer")}
    if (type(limits["top_n"]) is not int or limits["top_n"] < 1
            or not all(np.isfinite(limits[key]) and 0 < limits[key] <= 1
                       for key in ("max_weight", "max_industry_weight"))
            or not np.isfinite(limits["cash_buffer"]) or not 0 <= limits["cash_buffer"] < 1):
        raise ValueError("风控证据缺少有效组合约束。")
    reconciled = decisions.reconcile(result)
    daily = result["daily"]
    if (not np.isfinite(daily[["cash", "equity"]]).all().all()
            or daily["cash"].lt(-1e-7).any() or daily["equity"].le(0).any()):
        raise ValueError("实际账户现金或权益违反有效性约束。")
    candidates = result["decision_candidates"].copy()
    weights = pd.to_numeric(candidates["target_weight"], errors="raise")
    if not np.isfinite(weights).all() or weights.lt(-1e-12).any() or weights.gt(limits["max_weight"] + 1e-12).any():
        raise ValueError("信号目标权重超过个股限制。")
    selected = candidates.loc[weights.gt(0)].copy()
    selected["target_weight"] = weights.loc[selected.index]
    if (selected.groupby("signal_date").size().gt(limits["top_n"]).any()
            or selected.groupby("signal_date")["target_weight"].sum().gt(1 - limits["cash_buffer"] + 1e-12).any()):
        raise ValueError("信号目标数量或现金缓冲约束被违反。")
    sectors = selected.loc[selected["industry"].notna() & selected["industry"].astype(str).str.strip().ne("")]
    if sectors.groupby(["signal_date", "industry"])["target_weight"].sum().gt(limits["max_industry_weight"] + 1e-12).any():
        raise ValueError("信号目标行业权重超过限制。")
    trades = result["trades"].rename(columns={"symbol": "stock"})
    purchases = trades.loc[trades["action"].eq("BUY")]
    if not purchases.empty:
        checked = purchases.merge(result["orders"][["signal_date", "stock", "signal_equity"]],
                                  on=["signal_date", "stock"], how="left", validate="many_to_one")
        if (not np.isfinite(checked[["cash_after", "signal_equity"]]).all().all()
                or checked["cash_after"].lt(checked["signal_equity"] * limits["cash_buffer"] - 1e-7).any()):
            raise ValueError("买入成交后的现金低于下单时现金缓冲。")
    exposure = _position_limits(result, limits["top_n"])
    return {"schema": RISK_SCHEMA, "verified": True, "constraints": limits,
            "decision": reconciled, "basis": "signal_targets_and_buy_time_cash; marked_weight_drift_allowed", **exposure}


def _knn_dispersion_verified(root: Path, report: dict) -> bool:
    """Check every sealed candidate cross-section after verified_report validated its hashes."""
    fields = ["knn_rank"] if report["candidate"]["params"]["knn_weight_pct"] else []
    if report.get("selection_policy"):
        fields.append("multimodal_rank")
    if not fields:
        return False
    days = report["dates"]
    limit = min(KNN_TIE_SESSIONS, len(days))
    if not limit or len(report["observations"]) != len(days):
        return False
    streak = dict.fromkeys(fields, 0)
    for day, item in zip(days, report["observations"], strict=True):
        path = root / "confirmation-observations" / day / "selected.parquet"
        try:
            rows = pd.read_parquet(path, columns=["date", "stock", *fields])
        except (OSError, ValueError, KeyError):
            return False
        proof = (item["source"].get("experts") or {}).get("selected") or {}
        if (item["session"] != day or proof.get("generated_dates") != [day]
                or len(rows) < 2 or len(rows) != proof.get("eligible_tail_rows", len(rows))
                or not pd.to_datetime(rows["date"], errors="coerce").eq(pd.Timestamp(day)).all()
                or rows["stock"].isna().any() or not rows["stock"].is_unique):
            return False
        for field in fields:
            observed = rows[field].dropna() if field == "multimodal_rank" else rows[field]
            ranks = pd.to_numeric(observed, errors="coerce")
            if len(ranks) < 2 or not ranks.between(0, 1, inclusive="right").fillna(False).all():
                return False
            share = ranks.value_counts().max() / len(ranks)
            streak[field] = streak[field] + 1 if share >= KNN_TIE_LIMIT else 0
            if streak[field] >= limit:
                return False
    return True


def prospective_checks(report: dict, record: dict) -> dict[str, bool]:
    """Return six explicit checks; missing legacy decision evidence fails risk.

    The confirmation reader rehashes and reconciles real ledgers before any
    flags are derived.  Retrospective rehearsals cannot supply this evidence.
    """
    from . import expert_full_rag_confirmation as confirmation, expert_full_rag_panel as panel, expert_replay
    from . import latent_api

    validated = confirmation.verified_report(report["run_id"])
    if validated != report:
        raise ValueError("发布检查与已核验的确认报告不一致。")
    costs = report["costs"] if "selection_policy" in record else confirmation.COSTS
    folds = [report[arm][cost] for arm in confirmation.ARMS for cost in costs]
    checks = {short: all(row.get("verification", {}).get(long) is True for row in folds)
              for short, long in (("cash", "cash_verified"), ("equity", "equity_verified"),
                                  ("next_session", "next_session_verified"))}
    dates, observations = report["dates"], report["observations"]
    locked = confirmation.clock._timestamp(record["frozen_at"])
    now = confirmation.clock._now()
    independent = (report.get("mode") == "prospective" and report["locked_at"] == record["frozen_at"]
                   and report["candidate"] == record["selected"] and report["incumbent"] == record["incumbent"]
                   and len(dates) == len(observations) == record["confirmation_sessions"]
                   and bool(dates) and locked.date().isoformat() < dates[0])
    for day, item in zip(dates, observations, strict=True):
        stamp = confirmation.clock._timestamp(item["observed_at"])
        independent = (independent and item["session"] == day and stamp.date().isoformat() == day
                       and stamp.hour >= 15 and locked < stamp <= now)
    checks["independent_oos"] = bool(independent)
    causal = bool(independent)
    for field in ("selected", "incumbent"):
        model = record[field]
        try:
            _, source_report, _, _ = panel.source_scope(model["source_run_id"])
            causal = causal and all(expert_replay._fit_end(fold) < dates[0] for fold in source_report["folds"])
        except (OSError, ValueError, KeyError, TypeError, latent_api.RouteError):
            causal = False
    root = latent_api._run_folder(report["run_id"])
    for item in observations:
        for arm in confirmation.ARMS:
            proof = (item["source"].get("experts") or {}).get(arm, {})
            tree = record[confirmation.ARMS[arm]].get("rotation_expert")
            if tree:
                causal = (causal and proof.get("rotation_expert_sha256") == tree["sha256"]
                          and tree["max_label_end"] <= tree["through"] < item["session"])
            causal = causal and proof.get("online_update_rule") == "label_end_strictly_before_signal_date" and proof.get("generated_dates") == [item["session"]]
        rag = pd.read_parquet(root / "confirmation-observations" / item["session"] / "rag.parquet")
        if "rag_latest_label_end" not in rag or "rag_q50" not in rag:
            causal = False
            continue
        known = rag["rag_q50"].notna()
        maturity = pd.to_datetime(rag.loc[known, "rag_latest_label_end"], errors="raise")
        signals = pd.to_datetime(rag.loc[known, "date"], errors="raise")
        causal = causal and bool(known.any()) and maturity.notna().all() and maturity.lt(signals).all()
    checks["no_leakage"] = bool(causal)
    checks["risk_constraints"] = (independent and report.get("decision_evidence_schema") == RISK_SCHEMA
                                  and all(row.get("risk_verification", {}).get("verified") is True for row in folds)
                                  and _knn_dispersion_verified(root, report))
    return checks


def development_checks(root: Path, candidate: dict, record: dict) -> dict[str, bool]:
    """Reconcile each entrypoint winner's archived targets against its own policy."""
    from . import expert_full_rag_study as study, expert_replay

    checks = {"risk_constraints": False, "decision_reconciled": False}
    artifacts = candidate.get("development_artifacts") or []
    if not artifacts:
        return checks
    for row in artifacts:
        if expert_replay._sha(expert_replay._file(root, row["path"])) != row["sha256"]:
            raise ValueError("开发候选账本摘要发生变化。")
    expected = {f"backtests/{period}/candidate-{candidate['entrypoint']}/{record['comparison_cost']}/{table}.parquet"
                for period in study.DEVELOPMENT for table in ("daily", "orders", "trades", "positions", *decisions.TABLES)}
    if not expected.issubset({row["path"] for row in artifacts}):
        return checks
    policy = portfolio_policy(candidate)
    for period in study.DEVELOPMENT:
        folder = root / "backtests" / period / f"candidate-{candidate['entrypoint']}" / record["comparison_cost"]
        ledger = {table: pd.read_parquet(folder / f"{table}.parquet")
                  for table in ("daily", "orders", "trades", "positions", *decisions.TABLES)}
        try:
            risk_constraints(ledger, policy)
        except (ValueError, KeyError, TypeError):
            return checks
    return {"risk_constraints": True, "decision_reconciled": True}
