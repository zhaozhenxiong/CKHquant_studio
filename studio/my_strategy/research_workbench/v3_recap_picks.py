"""As-of V3 cross section and hypothetical trades. Never create orders or change a portfolio."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.latent_quant import execution as ex

from . import close_portfolio_plan as planning
from . import stock_chart_api as names
from . import v3_engine as engine
from . import v3_evidence_replay as warning
from . import v3_native_fusion as fusion
from . import v3_stock_scores as components

KEYS = engine.KEYS
REASONS = {
    "top_n_capacity": "目标组合已满",
    "missing_same_day_mark": "无当日有效估值",
    "board_industry_capacity": "板块或行业仓位已达上限",
    "sizing_zero_weight": "仓位优化后目标为零",
}


def _weights(scores, arm, stamp, paths):
    """Mean of per-stock effective weights, checked against the sealed composite."""
    if scores.empty:
        return {}
    values = scores[fusion.SOURCES].to_numpy(float)
    quality = np.isfinite(values).astype(float)
    quality[:, :3] *= scores[fusion.CONFIDENCE].fillna(0).to_numpy(float)
    w = np.zeros_like(quality)
    if arm in engine.ARMS[:3]:
        w[:, int(arm[-1]) - 1] = 1.0
    elif arm == "V3-04":
        w[:, :3] = quality[:, :3] > 0
    elif arm in engine.ARMS[8:12]:
        w = scores[fusion.WEIGHTS].to_numpy(float, copy=True)
        if arm == "V3-09":
            fixed = quality[:, 3:].any(axis=1, keepdims=True) * 0.2
            w[:, :3] = fusion._normalize(w[:, :3]) * (1 - fixed)
            w[:, 3:] = fusion._normalize(quality[:, 3:]) * fixed
    elif arm in components.IC_ARMS:
        states = pd.read_parquet(paths["states"], filters=[("date", "=", stamp)])
        keys = [f"ic_{int(arm[-1])}_{k}" for k in fusion.EXPERTS]
        if states.empty or not set(keys).issubset(states) or states[keys].isna().any(axis=None):
            return {}
        if len(states) != 1 or not states.feedback_through.lt(stamp).all():
            raise ValueError("复盘日权重存在尚未成熟的反馈。")
        w[:, :3] = quality[:, :3] * states[keys].iloc[0].to_numpy(float)
    else:
        models = json.loads(paths["training"].read_text(encoding="utf8"))["fusion"]["models"]
        active = [v for v in models if pd.Timestamp(v["date"]) <= stamp]
        if not active:
            return {}
        model = active[-1]
        if (
            pd.Timestamp(model["max_label_end"]) >= pd.Timestamp(model["date"])
            or model["sources"] != fusion.SOURCES
        ):
            raise ValueError("融合模型与评分日期或特征不一致。")
        if arm == "V3-08":
            state = pd.read_parquet(paths["states"], filters=[("date", "=", stamp)]).iloc[0]
            w[:, :3] = quality[:, :3] * components._gate(model, state)
        else:
            w = quality * np.asarray(model["pareto"] if arm == "V3-13" else model["evolution"][-1]["weights"])
    w = fusion._normalize(w)
    if not np.allclose((np.nan_to_num(values) * w).sum(axis=1), scores[arm], atol=1.0e-10, rtol=0):
        raise ValueError("复盘日权重未能还原已封存评分。")
    means = w.mean(axis=0)
    return {**dict(zip(fusion.EXPERTS, means[:3].tolist(), strict=True)), "factors": float(means[3:].sum())}


def _rankings(paths, arm, stamp):
    calendar = pd.DatetimeIndex(
        pd.read_parquet(paths["benchmark"], columns=["date"], filters=[("date", "<=", stamp)]).date
    )
    if (
        calendar.empty
        or calendar[-1] != stamp
        or not calendar.is_unique
        or not calendar.is_monotonic_increasing
    ):
        raise ValueError("不是可复盘的交易日。")
    # Do not look past a missing session. Consecutive improvement is capped at 20 comparisons.
    window = calendar[-21:]
    filters = [("date", ">=", window[0]), ("date", "<=", stamp)]
    score = pd.read_parquet(paths["scores"], columns=KEYS + [arm], filters=filters)
    panel = pd.read_parquet(paths["market"], columns=KEYS + ["signal_eligible"], filters=filters)
    eligible = score.merge(panel, on=KEYS, validate="one_to_one", how="left")
    chosen = eligible[eligible.signal_eligible.eq(True) & eligible[arm].notna()].sort_values(
        ["date", "stock"]
    )
    if not chosen[arm].between(0, 1).all():
        raise ValueError("无效的历史评分。")
    ranks = chosen.groupby("date")[arm].rank(method="first", ascending=False)
    matrix = chosen.assign(rank=ranks).pivot(index="date", columns="stock", values="rank").reindex(window)
    out = pd.DataFrame({"rank": matrix.iloc[-1]})
    for n, key in [(1, "rank_change"), (5, "rank_5"), (10, "rank_10"), (20, "rank_20")]:
        out[key] = matrix.iloc[-1 - n] - out["rank"] if len(matrix) > n else np.nan
    out["streak"] = matrix.diff().lt(0).iloc[::-1].cumprod().sum()
    for n, key in [(1, "score_change"), (5, "score_5"), (10, "score_10"), (20, "score_20")]:
        if len(window) > n:
            past = chosen.loc[chosen.date.eq(window[-1 - n])].set_index("stock")[arm]
            out[key] = chosen[chosen.date.eq(stamp)].set_index("stock")[arm] - past
        else:
            out[key] = np.nan
    return out.loc[out["rank"].notna()]


def _targets(known, marks, stamp, arm, paths):
    if known.empty:
        return {}, {}, "warmup"
    audit = []
    weights = ex._targets(known, marks, stamp, engine.STRATEGY, audit)
    method = engine.METHODS.get(arm, "equal")
    returns = engine._returns(paths, stamp) if method != "equal" else None
    final, reason = engine.sizing.resize(
        weights,
        marks,
        stamp,
        engine.STRATEGY,
        {x["stock"]: x for x in audit if x["stock"] in weights},
        method,
        None,
        returns,
    )
    skipped = {x["stock"]: REASONS.get(x["exclusion_reason"], "") for x in audit}
    for stock in weights.keys() - final.keys():
        skipped[stock] = REASONS["sizing_zero_weight"]
    return final, skipped, reason


def _budget(stamp, current, marks, targets, positions, cash, cost, warnings):
    if not targets:
        return {}
    broker = ex.BrokerSimulator(
        initial_cash=engine.CASH,
        cost_model=ex.scaled_study_cost(engine.COSTS[cost]),
        run_id="v3-recap-hypothetical",
    )
    broker.cash = float(cash)
    live = dict(marks)
    for row in positions.itertuples(index=False):
        if row.position_state == "stranded_delisted":
            continue
        broker.positions[row.stock] = int(row.shares)
        live[row.stock] = ex.Mark(
            float(row.mark_price), pd.Timestamp(row.mark_date), row.board, ex._name(row.industry)
        )
    intents = ex._plan(pd.DataFrame(), current, live, broker, stamp, engine.STRATEGY, targets=targets)
    orders = {}
    for intent in intents:
        # Veto exposure increases before the budget projection, preserving cash and capacity for other names.
        stock = intent.stock
        if intent.side == "BUY" and warnings.get(stock, "unknown") != "normal":
            action = "加仓" if broker.shares(stock) else "买入"
            orders[stock] = {
                "action": "受限",
                "original_action": action,
                "status": "blocked",
                "reason": f"模型拟{action}，风险警示状态未确认正常，禁止增加仓位",
                "requested_shares": 0,
                "delta_shares": 0,
                "amount": 0.0,
                "estimated_fee": 0.0,
                "estimated_slippage": 0.0,
            }
        else:
            orders[stock] = planning._budget(intent, broker, live, engine.STRATEGY)
    return orders


def day(
    paths: dict[str, Path],
    arm: str,
    date: str,
    positions: pd.DataFrame,
    equity: float,
    cash: float,
    cost: str,
) -> dict:
    """Build one close's V3 ranking and optional, non-executable rebalance estimate."""
    stamp = pd.Timestamp(date)
    if (
        str(stamp.date()) != date
        or arm not in engine.ARMS
        or cost not in engine.COSTS
        or not np.isfinite([equity, cash]).all()
        or equity <= 0
        or cash < 0
        or cash > equity + 1.0e-5
    ):
        raise ValueError("策略、账本或复盘参数无效。")
    if not positions.empty and "stranded_delisted" in positions and "position_state" not in positions:
        positions = positions.assign(
            date=positions.get("date", stamp),
            position_state=np.where(positions.stranded_delisted, "stranded_delisted", "listed"),
            mark_is_stale=positions.restricted | pd.to_datetime(positions.mark_date).ne(stamp),
        )
    if not positions.empty and (
        positions.stock.duplicated().any()
        or not pd.to_datetime(positions.date).eq(stamp).all()
        or pd.to_datetime(positions.mark_date).gt(stamp).any()
        or not positions.shares.gt(0).all()
    ):
        raise ValueError("复盘持仓与选中日不一致。")
    f = [("date", "=", stamp)]
    market = pd.read_parquet(paths["market"], filters=f)
    score = pd.read_parquet(paths["scores"], filters=f)
    status = pd.read_parquet(paths["status"], filters=f)
    roster = pd.read_parquet(paths["roster"]).set_index("stock")
    warnings = pd.read_parquet(paths["warnings"], filters=f, columns=KEYS + warning.FIELDS)
    if (
        not roster.index.is_unique
        or any(t.stock.duplicated().any() for t in (market, score, status))
        or market.empty
    ):
        raise ValueError("当日行情或警示存在重复或缺失。")
    evidence, states, delisted, _ = ex._market_cache(None, market, status, roster, None)
    _, info, _ = warning._prepare({"frame": market, "evidence": evidence}, warnings, False)
    warnings = info.warning_close.droplevel("date")
    current, marks = ex._market_day(market, stamp, states, delisted, evidence)
    changes = _rankings(paths, arm, stamp)
    known = score[score.stock.isin(changes.index)].sort_values([arm, "stock"], ascending=[False, True])
    weights = _weights(known, arm, stamp, paths)
    targets, skipped, reason = _targets(
        known[["stock", arm]].rename(columns={arm: "score"}), marks, stamp, arm, paths
    )
    orders = _budget(stamp, current, marks, targets, positions, cash, cost, warnings)
    active = roster[roster.list_date.le(stamp) & (roster.delist_date.isna() | roster.delist_date.gt(stamp))]
    held = {x.stock: x for x in positions.itertuples(index=False)}
    pool = active.index.union(pd.Index(held)).union(market.stock)
    tab = market.set_index("stock")[["industry", "trade_close", "board"]].reindex(pool)
    tab = tab.join(score.set_index("stock")[[arm, *fusion.EXPERTS]]).join(changes)
    tab["score"] = tab.pop(arm)
    tab["warning"] = warnings.reindex(tab.index).fillna("unknown")
    tab["target_weight"] = pd.Series(targets, dtype=float).reindex(tab.index, fill_value=0.0)
    tab["industry_rank"] = tab.groupby("industry")["rank"].rank(method="first", ascending=True)
    tab["consensus"] = (
        tab[fusion.EXPERTS]
        .where(tab["rank"].notna(), axis=0)
        .rank(ascending=False, pct=True)
        .le(0.30)
        .all(axis=1)
    )
    tab["grade"] = pd.cut(
        tab["rank"] / max(1, len(known)),
        bins=[0, 0.01, 0.05, 0.10, 0.30, 1.0],
        labels=["S", "A", "B", "C", "D"],
    )
    tab["shares"] = pd.Series({k: v.shares for k, v in held.items()}, dtype=int).reindex(
        tab.index, fill_value=0
    )
    tab["weight"] = pd.Series({k: v.market_value / equity for k, v in held.items()}, dtype=float).reindex(
        tab.index, fill_value=0.0
    )
    tab = tab.sort_values("rank", kind="stable")
    tab.index.name = "stock"
    tab["price"] = tab.pop("trade_close")
    labels = names._roster_names()
    tab["name"] = tab.index.map(lambda symbol: labels.get(symbol, symbol))
    for col in ("rank", "rank_change", "rank_5", "rank_10", "rank_20", "industry_rank", "streak"):
        tab[col] = tab[col].astype("Int64")
    rows = json.loads(tab.reset_index().to_json(orient="records", double_precision=12))
    for item in rows:
        key = item["stock"]
        item.update(
            action="观察",
            reason=skipped.get(key, "未进入目标组合"),
            delta_shares=0,
            amount=0.0,
            estimated_fee=0.0,
            estimated_slippage=0.0,
        )
        if key not in marks or (key in held and held[key].mark_is_stale):
            item.update(action="受限", reason="缺少当日成交价或持仓估值已过期", price=None)
        elif not targets:
            item.update(action="持有" if key in held else "观察", reason="当日无可用目标，禁止按空组合清仓")
        elif key in orders:
            item.update(orders[key])
            if item["action"] == "暂缓执行":
                item["action"] = "受限"
            elif not item["target_weight"] and skipped.get(key):
                item["reason"] += " · " + skipped[key]
        elif key in held:
            item.update(action="持有", reason="无需调整或不足一个交易单位")
        elif item["target_weight"] > 0:
            item.update(action="受限", reason="目标金额不足一个交易单位")
        elif item["rank"] is None:
            item.update(action="受限", reason="无有效评分或不具备参选资格")
        if item["warning"] != "normal":
            label = {"ST": "ST", "*ST": "*ST", "delisting": "退市整理", "conflict": "警示冲突"}.get(
                item["warning"], "警示未核实"
            )
            item["reason"] = label + " · " + item["reason"]
    return {
        "stocks": rows,
        "weights": weights,
        "sizing": engine.METHODS.get(arm, "equal"),
        "sizing_status": reason,
        "ranked": len(known),
        "target_count": len(targets),
        "target_exposure": sum(targets.values()),
    }


def enrich(result: dict, folder: Path, day: str, account: dict | None = None) -> None:
    """Attach the held lot's latest booked cost and original entry evidence in-place.

    Only the selected book can supply this evidence. Never borrow historical
    ranks from a superseded production package or a later trade.
    """
    held = {r["stock"]: r for r in result["stocks"] if r["shares"]}
    if account is not None:
        if account["as_of"] != day:
            raise ValueError("账户持仓日期与复盘日不一致。")
        live = {r["stock"]: r for r in account["positions"]}
        if held.keys() != live.keys() or any(held[k]["shares"] != p["shares"] for k, p in live.items()):
            raise ValueError("账户持仓与复盘持仓不一致。")
        for stock, pos in live.items():
            same = bool(
                account.get("package_id")
                and pos.get("entry_package_id") == account["package_id"]
                and pos.get("entry_signal_date")
                and pos["entry_signal_date"] < day
            )
            held[stock].update(
                cost_price=pos.get("cost_price"),
                return_pct=pos.get("return_pct"),
                entry_date=pos.get("entry_date"),
                entry_rank=pos.get("entry_rank") if same else None,
                entry_score=pos.get("entry_score") if same else None,
            )
        return
    if not held:
        return
    trades = pd.read_parquet(
        folder / "trades.parquet",
        columns=["date", "symbol", "signal_date", "holding_cost_after", "position_before", "position_after"],
        filters=[("date", "<=", day), ("symbol", "in", list(held))],
    )
    trades = trades.sort_values("date", kind="stable")
    latest = trades.drop_duplicates("symbol", keep="last").set_index("symbol")
    opening = trades[trades.position_before.eq(0) & trades.position_after.gt(0)].drop_duplicates(
        "symbol", keep="last"
    )
    if set(opening.symbol) != held.keys() or not opening.signal_date.lt(opening.date).all():
        raise ValueError("复盘持仓缺少有效的建仓信号。")
    opening = opening.set_index("symbol")
    entry = opening.signal_date
    records = pd.read_parquet(
        folder / "decision_candidates.parquet",
        columns=["signal_date", "stock", "score", "score_rank"],
        filters=[("signal_date", "in", entry.unique().tolist()), ("stock", "in", list(held))],
    ).set_index(["signal_date", "stock"])
    for stock, item in held.items():
        last = latest.loc[stock]
        price = float(last.holding_cost_after)
        if last.position_after != item["shares"] or not np.isfinite(price) or price <= 0:
            raise ValueError("复盘持仓数量或持仓成本不符。")
        signal = records.loc[(entry[stock], stock)]
        item.update(
            cost_price=price,
            entry_date=opening.at[stock, "date"],
            return_pct=item["price"] / price - 1 if item["price"] is not None else None,
            entry_rank=int(signal.score_rank),
            entry_score=float(signal.score),
        )
