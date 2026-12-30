"""Paired, costed flexible-rotation research on the frozen production development folds.

The A8 simulator supplies point-in-time decision states. An individual intervention
executes only its own next-open orders; all other shares stay fixed for five closes.
These are local training targets. Strategy returns come from a separate path replay.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import pandas as pd

from my_strategy.latent_quant import execution as ex, flexible_replay as fr
from my_strategy.latent_quant.evaluation import paired_block_interval
from my_strategy.latent_quant.flexible import Flexible
from my_strategy.latent_quant.runner import _verify_ledger
from my_strategy.validation.leakage import validate_feature_columns_no_lookahead, validate_feature_label_timing
from . import allocation_study, expert_replay, flexible_study, rotation_lab, v2_stability
from .runner import _write_table, write_json

HORIZON, MIN_DAYS, REFIT = 5, 30, 10
FEATURES = ("score", "rank_fraction", "weak_days", "severe_days", "age", "gap",
            "holding_weight", "new_weight", "same_industry", "trim_fraction")
ACTIONS = ("trim", "swap")


@dataclass
class _Opportunity:
    row: dict
    broker: ex.BrokerSimulator
    marks: dict
    orders: dict


def _clone(broker):
    # Trading constraints depend on these fields and today's own fills only.
    other = replace(broker, positions={s: n for s, n in broker.positions.items() if n},
                    avg_cost=dict(broker.avg_cost), ledger=type(broker.ledger)())
    other.cash = broker.cash
    return other


def _opportunity(state, action, day, broker, marks, strategy, current, ranked, targets, pending):
    stock, new = action["stock"], action["replacement"]
    health = next(h for h in state["health"] if h["stock"] == stock)
    prices = {s: marks[s].price for s, n in broker.positions.items() if n}
    equity = broker.equity(prices)
    count = broker.shares(stock)
    weight = count * prices[stock] / equity
    trim = ex._lot_quantity(count // 2, marks[stock].board, "SELL", count)
    trim_target = weight * (count - trim) / count
    trim_orders = ex._plan(ranked, current, marks, broker, day, strategy,
                           targets={stock: trim_target}, only_exits=set())
    row = dict(date=day, stock=stock, replacement=new, initial_equity=equity, initial_cash=broker.cash,
               score=health["score"], rank_fraction=health["rank"] / state["pool"],
               weak_days=health["weak_days"], severe_days=health["severe_days"],
               age=health["age"], gap=action.get("gap", 0.), holding_weight=weight,
               new_weight=targets.get(new, 0.), same_industry=int(bool(new) and
               marks[stock].industry == marks[new].industry), trim_fraction=trim / count)
    held = {s: marks[s] for s in prices}
    if new:
        held[new] = marks[new]
    return _Opportunity(row, _clone(broker), held, {
        "trim": trim_orders, "swap": [i for i in pending if i.stock in (stock, new)]})


def _label(event: _Opportunity, sessions, inputs, strategy, records) -> dict:
    """Fork the close account after replay. Never pass opening/terminal marks into the policy."""
    row = event.row.copy()
    i = sessions.get_loc(row["date"])
    if i + HORIZON >= len(sessions):
        return {**row, "label_status": "immature"}
    day, end = sessions[i + 1], sessions[i + HORIZON]
    evidence, statuses, delisted, market = inputs
    current = market[day][0]
    marks = event.marks.copy()
    for t in sessions[i + 1:i + HORIZON + 1]:
        updates = market[t][1]
        marks.update({s: updates[s] for s in marks if s in updates})
    prices = {s: m.price for s, m in marks.items()}
    hold = event.broker.equity(prices)
    row.update(label_end=end, hold_equity=hold, label_status="mature",
               stock_end=prices[row["stock"]], replacement_end=prices.get(row["replacement"]))
    paired = {row["replacement"]: row["stock"]} if row["replacement"] else {}
    if not paired:
        row["label_status"] = "no_replacement"
    for action, intents in event.orders.items():
        broker = _clone(event.broker)
        orders = []
        for order in intents:
            stock = order.stock
            status = ex._market_status(stock, day, current.get(stock), statuses, delisted, evidence)
            orders.append(fr.fill(order, current.get(stock), status, event.marks, broker, broker.cost_model,
                                  day, strategy, evidence, paired, strict=True))
        trades = broker.ledger.to_frame()
        records["orders"].extend({**o, "decision_date": row["date"], "original": row["stock"],
                                  "branch": action} for o in orders)
        records["trades"].extend({**t, "decision_date": row["date"], "original": row["stock"],
                                  "branch": action} for t in trades.to_dict("records"))
        if any(m.date != end and broker.shares(s) != event.broker.shares(s) for s, m in marks.items()):
            row["label_status"] = "missing_terminal_price"
        fees = float(trades.fee.sum()) if len(trades) else 0.
        if abs(event.broker.cash + sum(t.cash_flow for t in broker.ledger.entries) - broker.cash) > 1e-6:
            raise ValueError("换仓分叉的账本现金流未对平。")
        value = broker.equity(prices)
        # A local swap leaves all unrelated positions unchanged. Account delta must also
        # reconcile from the fill ledger plus signed terminal value of changed shares.
        delta = sum(t.cash_flow + (t.position_after - t.position_before) * prices[t.symbol]
                    for t in broker.ledger.entries)
        if not np.isfinite(delta) or abs(value - hold - delta) > 1e-6:
            raise ValueError("换仓净值差与成交账本不一致。")
        row.update({f"{action}_equity": value, f"{action}_fees": fees,
                    f"{action}_slippage": sum(o["modeled_slippage_paid"] for o in orders),
                    f"{action}_rejected": sum(o["filled_shares"] == 0 for o in orders),
                    f"{action}_delta": delta / row["initial_equity"]})
    if row["label_status"] != "mature":
        row.update(trim_delta=None, swap_delta=None)
    return row


def _fit(rows: pd.DataFrame, day: pd.Timestamp) -> dict | None:
    """Fit using only prior, resolved labels. Normalize total sample weight per signal date."""
    from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    past = rows.loc[rows.label_status.eq("mature") & rows.label_end.lt(day)]
    if past.date.nunique() < MIN_DAYS:
        return None
    if (not validate_feature_columns_no_lookahead(list(FEATURES))["ok"]
            or not validate_feature_label_timing(past, label_end_col="label_end")["ok"]
            or past.duplicated(["date", "stock"]).any()):
        raise ValueError("换仓样本标签时间无效或交易日与股票重复。")
    weights = 1 / past.groupby("date").date.transform("size").to_numpy()
    x = past[list(FEATURES)].to_numpy(dtype=float)
    scaler = StandardScaler().fit(x, sample_weight=weights)
    x = scaler.transform(x)
    snapshot = dict(as_of=day.date().isoformat(), through=past.label_end.max().date().isoformat(),
                    samples=len(past), dates=int(past.date.nunique()), mean=scaler.mean_.tolist(),
                    scale=scaler.scale_.tolist())
    for action in ACTIONS:
        y = past[action + "_delta"].to_numpy() * 10000.
        if not np.isfinite(y).all():
            raise ValueError("换仓净值差标签非有限。")
        if len(np.unique(y > 0)) != 2:
            continue
        models = {"ridge": Ridge(alpha=10.), "huber": HuberRegressor(alpha=1., max_iter=500),
                  "logistic": LogisticRegression(C=.25, max_iter=500, random_state=42)}
        snapshot[action] = {}
        for name, estimator in models.items():
            estimator.fit(x, y > 0 if name == "logistic" else y, sample_weight=weights)
            if estimator.max_iter is not None and np.max(estimator.n_iter_) >= estimator.max_iter:
                raise ValueError(f"换仓模型 {name} 未收敛。")
            snapshot[action][name] = [float(np.ravel(estimator.intercept_)[0]), *estimator.coef_.ravel().tolist()]
    return snapshot if any(a in snapshot for a in ACTIONS) else None


def _predict(row, model):
    """Use agreement on positive net value and an auxiliary direction check. Values in bp."""
    result = dict(choice="hold", model_date=None, best_bps=0.)
    if not model or not row["replacement"]:
        return result
    if not model["through"] < model["as_of"] <= row["date"].date().isoformat():
        raise ValueError("换仓预测使用了该交易日尚未成熟的样本。")
    result["model_date"] = model["as_of"]
    z = (np.array([row[k] for k in FEATURES]) - model["mean"]) / model["scale"]
    if not np.isfinite(z).all():
        raise ValueError("换仓特征非有限。")
    for action in ACTIONS:
        if action not in model or (action == "trim" and not row["trim_fraction"]):
            continue
        estimates = {k: float(np.dot([1., *z], v)) for k, v in model[action].items()}
        logit = estimates["logistic"]
        result[action + "_logit"] = logit
        calibration = model.get("calibration", {}).get(action)
        if calibration:
            logit = calibration["slope"] * logit + calibration["bias"]
        prob = float(1 / (1 + np.exp(-np.clip(logit, -40, 40))))
        edge = min(estimates["ridge"], estimates["huber"])
        result.update({action + "_ridge_bps": estimates["ridge"], action + "_huber_bps": estimates["huber"],
                       action + "_prob": prob})
        if prob > .5 and edge > result["best_bps"]:
            result.update(choice=action, best_bps=edge)
    return result


def _decide(capture, models, decisions, policy, day, ranked, current, marks, broker, strategy, exposure,
            regular, previous, sold, restricted, cache=None, *, universe=None):
    """Capture A8 opportunities or filter irregular requests without changing scheduled picks."""
    state, targets, pending = fr.decide(policy, day, ranked, current, marks, broker, strategy, exposure,
                                        regular, previous, sold, restricted, cache, universe=universe)
    if regular:
        if capture is None and not ranked.empty:
            state.update(actions=[], exits=[], vacancies=[])
            targets = fr._basket(ranked, marks, day, strategy)
            pending = ex._plan(ranked, current, marks, broker, day, strategy, targets=targets)
        return state, targets, pending
    chosen, orders = [], []
    for action in state["actions"]:
        if action["refill"]:
            continue
        event = _opportunity(state, action, day, broker, marks, strategy, current, ranked, targets, pending)
        if capture is not None:
            capture.append(event)
            continue
        output = _predict(event.row, models.get(day))
        decisions.append({**event.row, **output})
        choice = output["choice"]
        if choice == "swap":
            chosen.append(action)
        if choice != "hold":
            orders.extend(event.orders[choice])
        else:
            targets[action["stock"]] = event.row["holding_weight"]
        if choice != "swap":
            targets.pop(action["replacement"], None)
        if choice == "trim":
            targets[action["stock"]] = event.row["holding_weight"] * (1 - event.row["trim_fraction"])
    if capture is not None:
        return state, targets, pending
    # A sale that did not fund its buy stays in cash until the next scheduled rebalance.
    state.update(actions=chosen, exits=[a["stock"] for a in chosen], vacancies=[])
    return state, targets, sorted(orders, key=lambda o: o.side == "BUY")


def _calibrate(previous, day):
    """Calibrate only predictions issued before their own outcomes were known."""
    from sklearn.linear_model import LogisticRegression

    prior = [s for s in previous if s["end"] < day]
    if len({s["day"] for s in prior}) < MIN_DAYS:
        return {}
    result = {}
    for action in ACTIONS:
        available = [s for s in prior if s.get(action + "_logit") is not None]
        source = pd.DataFrame(available)
        if source.empty or source.day.nunique() < MIN_DAYS or source[action].nunique() < 2:
            continue
        weights = 1 / source.groupby("day").day.transform("size")
        fitted = LogisticRegression(C=.5, max_iter=500, random_state=42).fit(
            source[[action + "_logit"]], source[action], sample_weight=weights)
        result[action] = dict(slope=float(fitted.coef_[0, 0]), bias=float(fitted.intercept_[0]),
                              samples=len(source), through=source.end.max().date().isoformat())
    return result


def _schedule(rows, dates):
    by_day, history = {}, []
    forecasts = []
    grouped = {d:group.to_dict("records") for d,group in rows.groupby("date")}
    for i, day in enumerate(dates):
        if i % REFIT == 0:
            active = _fit(rows, day)
            if active:
                active["calibration"] = _calibrate(forecasts, day)
                history.append(active)
        by_day[day] = active
        if active:
            for event in grouped.get(day, []):
                if event["label_status"] == "mature":
                    forecasts.append(dict(day=day, end=event["label_end"], **_predict(event, active),
                                          **{a: event[a + "_delta"] > 0 for a in ACTIONS}))
    return by_day, history


def _replay(ctx, worker, name, offset, cost, *, models=None):
    replay, inputs, record, root = worker
    strategy = ex.Strategy(**record["selected"]["portfolio"])
    engine = rotation_lab._private(fr)
    captures, labels, decisions, files, curves, orders = [], [], [], {}, {}, []
    branch = {"orders": [], "trades": []}
    engine.decide = partial(_decide, captures if name == "A8" else None, models, decisions)
    unknown = 0
    for fold in flexible_study.ab.study.DEVELOPMENT:
        tape, series, cache = inputs[fold]
        sessions = tape.sessions[offset:]
        result = engine.simulate(tape.frame, series, sessions, tape.benchmark.loc[sessions],
            run_id=ctx.run_id, flexible=None if name == "A0" else Flexible(), strategy=strategy,
            initial_cash=replay.cash, cost_multiplier=flexible_study.ab.study.COSTS[cost],
            base_cost_model=replay.cost, market_status=tape.status, roster=tape.roster,
            market_evidence=replay.evidence, market_cache=cache)
        _verify_ledger(result, sessions, initial_cash=replay.cash)
        if name == "A0" and not offset and cost == "double":
            flexible_study._anchor(record, fold, result)
        unknown += result["metrics"]["fills_with_unknown_market_status"]
        day = v2_stability._align_daily(result["daily"], tape.sessions, replay.cash, tape.benchmark)
        day["baseline"] = day.benchmark.pct_change(fill_method=None).fillna(0.)
        day["regime"] = tape.regime.to_numpy()
        curves[fold] = day
        orders.append(result["orders"])
        folder = ctx.subdir("backtests", fold, f"ml_swap_{name}_{offset:02d}_{cost}")
        tables = {k: result[k] for k in ("daily", "positions", "orders", "trades")}
        if captures:
            for event in captures:
                labels.append({"fold": fold, **_label(event, sessions, cache["inputs"], strategy, branch)})
            captures.clear()
            for key, values in branch.items():
                tables["paired_" + key] = pd.DataFrame(values)
                values.clear()
        if decisions:
            tables["decisions"] = pd.DataFrame(decisions)
            decisions.clear()
        for k, v in tables.items():
            path = folder / (k + ".parquet")
            _write_table(path, v)
            files[path.relative_to(root).as_posix()] = expert_replay._sha(path)
    stats = allocation_study.measures(pd.concat(curves.values(), ignore_index=True),
                                      pd.concat(orders, ignore_index=True), unknown)
    if unknown:
        raise ValueError("交易状态未证实的成交不可用于换仓研究。")
    row = dict(id=name, offset=offset, cost=cost, files=files, **stats)
    return row, labels, [v.set_index("date").net_return for v in curves.values()]


def _signals(labels, dates):
    frame = pd.DataFrame(labels)
    if "label_end" not in frame:
        frame["label_end"] = pd.NaT
    if frame.empty:
        return frame, {}, []
    models, history = _schedule(frame, dates)
    rows = []
    for row in labels:
        estimates = _predict(row, models[row["date"]])
        choice = estimates["choice"]
        if row["label_status"] == "mature":
            estimates["chosen_delta"] = row.get(choice + "_delta", 0.)
        rows.append({**row, **estimates})
    return pd.DataFrame(rows), models, history


def run(ctx, record: dict, *, worker=None, quick: bool = False) -> dict:
    """Generate immutable development-only labels, model snapshots and paired broker ledgers.

    A quick run compares only the default phase at both cost levels. A full run adds all
    remaining double-cost phase shifts. No candidate can activate from this diagnostic.
    """
    if worker is None:
        study = rotation_lab._private(flexible_study)
        study._init(ctx.run_id, record, flexible_study._implementation())
        worker = study._worker
    replay, inputs, frozen, root = worker
    folds = flexible_study.ab.study.DEVELOPMENT
    if (tuple(inputs) != folds or replay.run_id != ctx.run_id or root != ctx.run_dir()
            or frozen["selection_sha256"] != record["selection_sha256"]
            or frozen["run_id"] != record["run_id"]):
        raise ValueError("换仓研究运行号、开发折或策略来源不匹配。")
    dates = inputs[folds[0]][0].sessions.append(inputs[folds[1]][0].sessions)
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("换仓研究开发日期乱序或重叠。")
    period = record["selected"]["portfolio"]["rebalance_days"]
    baseline, _, control = _replay(ctx, worker, "A0", 0, "double")
    prior, labels, _ = _replay(ctx, worker, "A8", 0, "double")
    signals, models, history = _signals(labels, dates)
    file = ctx.subdir("signals") / "ml_swap.parquet"
    _write_table(file, signals)
    fitted = ctx.subdir("models") / "ml_swap.json"
    write_json(fitted, dict(features=list(FEATURES), horizon=HORIZON, min_dates=MIN_DAYS,
                           refit=REFIT, snapshots=history, run_id=ctx.run_id, training_cost="double",
                           params=dict(ridge_alpha=10., huber_alpha=1., logistic_C=.25, seed=42)))
    candidate, _, returns = _replay(ctx, worker, "ML", 0, "double", models=models)
    interval = paired_block_interval(list(zip(returns, control, strict=True)), seed=42)
    rows = [baseline, prior, candidate]
    diff = [candidate["net_return"] - baseline["net_return"]]
    for offset in range(1, 1 if quick else period):
        ref = _replay(ctx, worker, "A0", offset, "double")[0]
        trial = _replay(ctx, worker, "ML", offset, "double", models=models)[0]
        rows.extend((ref, trial))
        diff.append(trial["net_return"] - ref["net_return"])
    normal_ref = _replay(ctx, worker, "A0", 0, "normal")[0]
    normal = _replay(ctx, worker, "ML", 0, "normal", models=models)[0]
    rows.extend((normal_ref, normal))
    experiments = ctx.subdir("reports") / "ml_swap_experiments.json"
    write_json(experiments, {"experiments": rows, "run_id": ctx.run_id})
    mature = signals.loc[signals.label_status.eq("mature")] if len(signals) else signals
    valid = mature.loc[mature.model_date.notna()] if len(mature) else mature
    ready = bool(len(valid) and all(r["valid"] for r in rows))
    report = dict(status="ready" if ready else "insufficient", research_only=True, eligible=False,
                  run_id=ctx.run_id, round_id=record["run_id"], quick=quick, folds=list(folds),
                  start=dates[0].date().isoformat(), end=dates[-1].date().isoformat(),
                  count=len(signals), mature=len(mature), oof=len(valid), horizon=HORIZON,
                  label_counts=signals.label_status.value_counts().to_dict() if len(signals) else {},
                  choices=valid.choice.value_counts().to_dict() if len(valid) else {},
                  improved=int((mature.swap_delta > 0).sum()) if len(mature) else 0,
                  mean_net_delta=float(mature.swap_delta.mean()) if len(mature) else None,
                  oof_swap_delta=float(valid.swap_delta.mean()) if len(valid) else None,
                  oof_choice_delta=float(valid.chosen_delta.mean()) if len(valid) else None,
                  snapshots=len(history), calibrated_snapshots=sum(bool(m["calibration"]) for m in history),
                  brier={a:float(((valid[a + "_prob"] - (valid[a + "_delta"] > 0).astype(float))**2).mean())
                         for a in ACTIONS if len(valid) and a + "_prob" in valid and valid[a + "_prob"].notna().any()},
                  net_return=candidate["net_return"],
                  baseline_return=baseline["net_return"], normal_return=normal["net_return"],
                  baseline_normal_return=normal_ref["net_return"], drawdown=candidate["drawdown"],
                  turnover=candidate["turnover"], interval=interval, phases=len(diff),
                  wins=sum(int(v > 1e-12) for v in diff), median_delta=float(np.median(diff)),
                  candidates=[{k: v for k, v in r.items() if k != "files"} for r in rows[:3]],
                  files={p.relative_to(root).as_posix(): expert_replay._sha(p) for p in (file, fitted, experiments)})
    write_json(ctx.subdir("reports") / "ml_swap.json", report)
    return report
