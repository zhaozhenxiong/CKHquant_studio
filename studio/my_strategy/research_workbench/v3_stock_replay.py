"""Independent single-security diagnostics driven solely by sealed V3 portfolio targets."""

from __future__ import annotations

from dataclasses import asdict, fields
from datetime import date
from math import isclose, isfinite

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.execution import BrokerSimulator, LedgerEntry
from my_strategy.latent_quant import execution as ex

from . import stock_chart_api, v3_native
from . import v3_engine as engine
from . import v3_runtime as rt
from .runner import _write_table, write_json

DEFAULTS = {"cash": 1_000_000, "commission": 3, "slippage": 5, "cost": "normal"}
FLAGS = {"research_only": True, "publication_allowed": False}
RULES = [
    "从空仓与指定现金开始，仅复用所选折、策略和成本档起点 0 的调仓目标权重，未投入资金留在现金。",
    "延续原组合的调仓日期。已调仓但未入选的目标为零。全池无可用评分时不调仓。",
    "收盘生成委托，只在下一交易日开盘尝试一次，保留未成交原因。区间末日仅估值，不强平或补做区间外交易。",
    "佣金与滑点按基点输入。成本档同步放大佣金、最低佣金和滑点，印花税与过户费按原口径。",
    "沪深300以区间首个收盘为起点。使用原价成交与估值，遇到停牌或退市保留上次估值并标注。",
]


def _request(report, body):
    if not isinstance(body, dict):
        raise TypeError("需要单股回放参数。")
    cfg = DEFAULTS | body
    if (
        set(cfg) != set(DEFAULTS) | {"run", "stock", "arm", "fold", "start", "end"}
        or cfg["run"] != report["run_id"]
    ):
        raise ValueError("单股回放参数或账户日结版本不符。")
    if not all(isinstance(cfg[k], str) for k in ("stock", "arm", "fold", "start", "end", "cost")):
        raise ValueError("单股回放版本、股票、日期和成本必须为文本。")
    if not stock_chart_api.SYMBOL.fullmatch(cfg["stock"]):
        raise ValueError("请输入标准股票代码，例如 001205.SZ。")
    engine._prefix(cfg["fold"], cfg["arm"], cfg["cost"], 0)
    for key, minimum, maximum in (("cash", 100, 1e10), ("commission", 0, 100), ("slippage", 0, 100)):
        value = cfg[key]
        if type(value) not in (int, float) or not minimum <= value <= maximum or not isfinite(value):
            raise ValueError("初始现金、佣金或滑点超出范围。")
    if any(len(cfg[k]) != 10 or date.fromisoformat(cfg[k]).isoformat() != cfg[k] for k in ("start", "end")):
        raise ValueError("回放日期须为 YYYY-MM-DD。")
    return cfg


def _inputs(report, cfg):
    root = rt.folder(report["engine_run"])
    folder, study = engine._read(root)
    window = study["windows"][cfg["fold"]]
    if not window["start"] <= cfg["start"] < cfg["end"] <= window["end"]:
        raise ValueError("开始和结束日期须在同一封存折内。")
    if (
        rt.checksum(folder / "summary.json") != report["engine_sha256"]
        or study["strategy_id"] != engine.strategy_id()
        or study["evidence"] != ex.execution_evidence_identity()
        or study["portfolio"] != asdict(engine.STRATEGY)
        or study["costs"] != engine.COSTS
    ):
        raise ValueError("日结对应的组合回放、执行口径或市场证据发生变更。")
    if "rolling" in study:
        from . import v3_rolling

        v3_rolling.verify(study)
        paths = v3_rolling._paths(root)
    else:
        paths = v3_native.load(study["native_run"])
        if engine._manifest(paths) != study["source"]:
            raise ValueError("行情与复验时使用的原生文件不一致。")
    table = engine.tables(root, cfg["arm"], fold=cfg["fold"], cost=cfg["cost"], offset=0)
    if rt.checksum(folder / "summary.json") != report["engine_sha256"]:
        raise ValueError("读取调仓明细期间组合回放已变化。")
    sessions = pd.DatetimeIndex(table["daily"].date)
    if (
        not sessions.is_unique
        or not sessions.is_monotonic_increasing
        or len(sessions) != window["sessions"]
        or str(sessions[0].date()) != window["start"]
        or str(sessions[-1].date()) != window["end"]
        or table["decision_sessions"].signal_date.tolist()
        != sessions[: -1 : engine.PERIOD].strftime("%Y-%m-%d").tolist()
    ):
        raise ValueError("交易日历、调仓起点或回放窗口不符。")
    sessions = sessions[(sessions >= cfg["start"]) & (sessions <= cfg["end"])]
    if len(sessions) < 2:
        raise ValueError("回放区间至少须含两个交易日。")
    symbol = cfg["stock"]
    filters = [("date", ">=", sessions[0]), ("date", "<=", sessions[-1]), ("stock", "=", symbol)]
    frame = pd.read_parquet(paths["market"], filters=filters)
    status = pd.read_parquet(paths["status"], filters=filters)
    roster = pd.read_parquet(paths["roster"], filters=[("stock", "=", symbol)]).set_index("stock")
    if (
        len(roster) != 1
        or frame.empty
        or not frame.date.is_unique
        or not frame.fold.eq(cfg["fold"]).all()
        or not frame.date.isin(sessions).all()
        or not status.date.is_unique
    ):
        raise ValueError("指定股票在本折没有可核验的唯一证券或行情记录。")
    signals = _signals(table, cfg)
    return study, signals, sessions, engine._series(paths, sessions), frame, status, roster


def _signals(table, cfg):
    candidates = table["decision_candidates"]
    selected = candidates.loc[candidates.stock.eq(cfg["stock"])].set_index("signal_date").to_dict("index")
    result = []
    for decision in table["decision_sessions"].itertuples(index=False):
        day = decision.signal_date
        if cfg["start"] <= day <= cfg["end"]:
            item = selected.get(day)
            weight = float(item["target_weight"]) if item else 0.0
            if not 0 <= weight <= engine.STRATEGY.max_weight + 1e-10 or (
                weight and not decision.finite_score_rows
            ):
                raise ValueError("封存调仓目标超出仓位上限或缺少评分。")
            reason = item["exclusion_reason"] if item else "无参选资格或评分"
            if not decision.finite_score_rows:
                reason = "全池无有效评分，暂不调仓"
            result.append(
                {
                    "date": day,
                    "score": float(item["score"]) if item else None,
                    "rank": int(item["score_rank"]) if item else None,
                    "target_weight": weight,
                    "rebalance": bool(decision.finite_score_rows),
                    "reason": reason or "已入选",
                }
            )
    return result


def _trades(broker, orders, cost):
    trades = broker.ledger.to_frame().reindex(columns=[f.name for f in fields(LedgerEntry)])
    fills = [o for o in orders if o["filled_shares"]]
    if len(trades) != len(fills):
        raise ValueError("订单与交易账本数量不一致。")
    for key in ("signal_date", "open", "modeled_slippage_paid"):
        trades[key] = [o[key] for o in fills]
    notional = trades.price.astype(float) * trades.shares.astype(float)
    trades["commission_paid"] = (notional * cost.commission).clip(lower=cost.min_commission)
    trades["stamp_tax_paid"] = (notional * cost.stamp_tax).where(trades.action.isin(("SELL", "REDUCE")), 0.0)
    trades["transfer_fee_paid"] = notional * cost.transfer_fee
    fees = trades.commission_paid + trades.stamp_tax_paid + trades.transfer_fee_paid
    if not np.allclose(fees, trades.fee.astype(float), rtol=0, atol=1e-8) or not isclose(
        broker.initial_cash + trades.cash_flow.sum(), broker.cash, abs_tol=0.01, rel_tol=0
    ):
        raise ValueError("单股回放的逐笔费用或现金未对平。")
    return trades


def _simulate(run_id, cfg, signals, sessions, benchmark, frame, status, roster):
    cost = ex.scaled_study_cost(
        engine.COSTS[cfg["cost"]],
        ex.StudyCostModel(commission=cfg["commission"] / 1e4, slippage=cfg["slippage"] / 1e4),
    )
    broker = BrokerSimulator(initial_cash=cfg["cash"], cost_model=cost, run_id=run_id)
    symbol = cfg["stock"]
    evidence, states, delisted, _ = ex._market_cache(None, frame, status, roster, None)
    tape = {day: bars for day, bars in frame.groupby("date")}
    decisions = {s["date"]: s for s in signals}
    marks, orders, daily, pending = {}, [], [], []
    previous = peak = index_value = float(cfg["cash"])
    for i, day in enumerate(sessions):
        stamp = day.date().isoformat()
        current, updates = ex._market_day(tape.get(day), day, states, delisted, evidence)
        bar = current.get(symbol)
        state = ex._market_status(symbol, day, bar, states, delisted, evidence)
        first = len(broker.ledger.entries)
        for intent in pending:
            if not i or intent.signal_date != sessions[i - 1]:
                raise ValueError("委托必须来自前一个交易日。")
            orders.append(ex._fill(intent, bar, state, marks, broker, cost, day, engine.STRATEGY, evidence))
        pending = []
        marks.update(updates)
        held = broker.shares(symbol)
        value = held * marks[symbol].price if held else 0.0
        equity = broker.cash + value
        if not isfinite(equity) or equity <= 0 or broker.cash < -0.01:
            raise ValueError("回放现金或市值异常。")
        peak = max(peak, equity)
        if i:
            index_value *= 1 + float(benchmark.loc[day])
        fills = broker.ledger.entries[first:]
        daily.append(
            {
                "date": stamp,
                "cash": broker.cash,
                "market_value": value,
                "equity": equity,
                "net_return": equity / previous - 1,
                "drawdown": equity / peak - 1,
                "benchmark": index_value,
                "shares": held,
                "fees": sum(t.fee for t in fills),
                "turnover": sum(t.shares * t.price for t in fills) / previous,
                "market_status": state[0],
                "stale": bool(held and marks[symbol].date != day),
                "mark_date": marks[symbol].date.date().isoformat() if held else None,
            }
        )
        previous = equity
        signal = decisions.get(stamp)
        if not signal or not signal["rebalance"]:
            continue
        if i == len(sessions) - 1:
            signal["reason"] = "区间末日，不发出跨期委托"
            continue
        weight = signal["target_weight"]
        if weight and (symbol not in updates or not bar.signal_eligible):
            raise ValueError("正目标缺少合格的同日收盘行情。")
        if state[0] == "delisted":
            continue
        pending = ex._plan(
            pd.DataFrame(),
            current,
            marks,
            broker,
            day,
            engine.STRATEGY,
            targets={symbol: weight} if weight else {},
        )
        if weight and not pending:
            signal["reason"] = "已入选，未达到整手调整数量"
    trades = _trades(broker, orders, cost)
    net = previous / cfg["cash"] - 1
    reference = index_value / cfg["cash"] - 1
    metrics = {
        "initial_cash": cfg["cash"],
        "equity": previous,
        "net_return": net,
        "benchmark_return": reference,
        "excess": net - reference,
        "drawdown": min(x["drawdown"] for x in daily),
        "fees": sum(x["fees"] for x in daily),
        "turnover": sum(x["turnover"] for x in daily),
        "slippage": sum(o["modeled_slippage_paid"] for o in orders),
        "shares": daily[-1]["shares"],
        "orders": len(orders),
        "fills": len(trades),
        "rejected": sum(not o["filled_shares"] for o in orders),
        "partial": sum(o["status"] == "partial" for o in orders),
        "signals": len(signals),
        "selected": sum(s["target_weight"] > 0 for s in signals),
        "stale_days": sum(r["stale"] for r in daily),
        "stale": daily[-1]["stale"],
        "sessions": len(daily),
    }
    return metrics, daily, orders, trades, asdict(cost)


def run(report: dict, body: dict) -> dict:
    """Replay one symbol in a single verified fold, with no writes to any strategy or account pointer."""
    cfg = _request(report, body)
    study, signals, *inputs = _inputs(report, cfg)
    source = {
        "study_run": study["run_id"],
        "native_run": study["native_run"],
        "study_sha256": report["engine_sha256"],
        "strategy_id": study["strategy_id"],
        "offset": 0,
    }
    config = {**cfg, **source, **FLAGS}
    ctx = create_run_context(
        task="v3-stock-replay", as_of_date=cfg["end"], config=config, data_version=stable_hash(source), seed=42
    )
    root = ctx.run_dir()
    try:
        metrics, daily, orders, trades, cost = _simulate(ctx.run_id, cfg, signals, *inputs)
        result = {
            **config,
            "run_id": ctx.run_id,
            "rules": list(RULES),
            "effective_cost": cost,
            "metrics": metrics,
            "daily": daily,
            "orders": orders,
            "trades": trades.to_dict("records"),
            "signals": signals,
        }
        files = {}
        for name in ("daily", "orders", "signals", "trades"):
            path = root / "backtests" / (name + ".parquet")
            _write_table(path, trades if name == "trades" else pd.DataFrame(result[name]))
            files[path.relative_to(root).as_posix()] = rt.checksum(path)
        path = root / "reports" / "summary.json"
        write_json(path, result)
        files["reports/summary.json"] = rt.checksum(path)
        write_json(root / "status.json", {"status": "completed", "run_id": ctx.run_id, "files": files, **FLAGS})
        return result
    except Exception as exc:
        write_json(root / "status.json", {"status": "failed", "run_id": ctx.run_id, "message": str(exc), **FLAGS})
        raise
