"""Read-only reconciliation of portfolio targets, orders and actual fills."""

from __future__ import annotations

import numpy as np
import pandas as pd


_KEYS = ["signal_date", "stock"]
TABLES = ("decision_sessions", "decision_candidates", "decision_operations")


def _unique(frame: pd.DataFrame, name: str) -> None:
    if frame.duplicated(_KEYS).any():
        raise ValueError(f"{name}存在重复的信号日股票证据。")


def reconcile(result: dict) -> dict:
    """Fail when the decision evidence no longer matches the authoritative ledger."""
    sessions = result["decision_sessions"]
    candidates = result["decision_candidates"]
    operations = result["decision_operations"]
    orders = result["orders"]
    trades = result["trades"].rename(columns={"symbol": "stock"})
    if sessions["signal_date"].duplicated().any():
        raise ValueError("调仓日决策证据重复。")
    for frame, name in ((candidates, "候选"), (operations, "目标操作"), (orders, "订单")):
        _unique(frame, name)

    candidate_counts = candidates.groupby("signal_date").size()
    selected_counts = candidates.loc[candidates["target_weight"].gt(0)].groupby("signal_date").size()
    for row in sessions.itertuples(index=False):
        if row.qualified_candidates != int(candidate_counts.get(row.signal_date, 0)):
            raise ValueError("调仓日候选数量与明细不一致。")
        if row.selected_targets != int(selected_counts.get(row.signal_date, 0)):
            raise ValueError("调仓日目标数量与明细不一致。")

    expected = operations[[
        *_KEYS, "side", "target_weight", "desired_shares", "requested_shares",
        "signal_equity", "reference_close", "reference_date", "prior_amount",
    ]]
    actual = orders[[
        *_KEYS, "side", "target_weight", "desired_shares", "requested_shares",
        "signal_equity", "reference_close", "reference_date", "prior_amount", "filled_shares", "status",
    ]]
    joined = expected.merge(actual, on=_KEYS, how="outer", indicator=True, suffixes=("_plan", "_order"))
    if joined["_merge"].ne("both").any():
        raise ValueError("目标操作与真实订单不能一一对应。")
    for column in ("side", "desired_shares", "requested_shares"):
        if joined[f"{column}_plan"].ne(joined[f"{column}_order"]).any():
            raise ValueError(f"目标操作与订单的{column}不一致。")
    for column in ("target_weight", "signal_equity", "reference_close", "prior_amount"):
        left = pd.to_numeric(joined[f"{column}_plan"], errors="coerce").to_numpy(dtype=float)
        right = pd.to_numeric(joined[f"{column}_order"], errors="coerce").to_numpy(dtype=float)
        if not np.allclose(left, right, rtol=0, atol=1e-12, equal_nan=True):
            raise ValueError("目标权重或订单计划数值与真实订单不一致。" if column == "target_weight" else f"订单字段{column}不一致。")

    selected = candidates.loc[candidates["target_weight"].gt(0), [*_KEYS, "target_weight"]]
    target_check = selected.merge(operations[[*_KEYS, "target_weight"]], on=_KEYS, how="left", suffixes=("_candidate", "_operation"))
    present = target_check["target_weight_operation"].notna()
    if present.any() and not np.allclose(
        target_check.loc[present, "target_weight_candidate"].to_numpy(dtype=float),
        target_check.loc[present, "target_weight_operation"].to_numpy(dtype=float),
        rtol=0, atol=1e-12,
    ):
        raise ValueError("候选目标权重与目标操作不一致。")

    if trades.empty:
        fills = pd.DataFrame(columns=[*_KEYS, "fill_count", "fill_shares"])
    else:
        if trades["signal_date"].isna().any():
            raise ValueError("真实成交缺少来源信号日。")
        fills = trades.groupby(_KEYS, as_index=False).agg(fill_count=("shares", "size"), fill_shares=("shares", "sum"))
    fill_check = operations[[*_KEYS, "fill_count", "fill_shares", "filled_shares"]].merge(
        fills, on=_KEYS, how="outer", suffixes=("_recorded", "_actual"), indicator=True,
    )
    recorded = fill_check["_merge"].eq("both")
    if not recorded.all():
        unmatched = fill_check.loc[~recorded]
        if unmatched["fill_shares_actual"].fillna(0).ne(0).any() or unmatched["fill_shares_recorded"].fillna(0).ne(0).any():
            raise ValueError("成交明细与目标操作不一致。")
    for column in ("fill_count", "fill_shares"):
        expected_values = fill_check.loc[recorded, f"{column}_recorded"].fillna(0)
        actual_values = fill_check.loc[recorded, f"{column}_actual"].fillna(0)
        if expected_values.ne(actual_values).any():
            raise ValueError("成交数量与真实成交账本不一致。")
    if fill_check["filled_shares"].fillna(0).ne(fill_check["fill_shares_actual"].fillna(0)).any():
        raise ValueError("订单成交股数与真实成交账本不一致。")

    return {
        "verified": True, "rebalances": len(sessions), "candidates": len(candidates),
        "operations": len(operations), "orders": len(orders), "fills": len(trades),
        "contract": "same_targets_then_next_open_orders_then_ledger_fills",
    }
