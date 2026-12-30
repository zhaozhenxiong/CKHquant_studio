"""Fixed-budget proposal search on development 1 and paired ledgers on development 2."""
from __future__ import annotations

from hashlib import sha256
from itertools import product
from math import ceil

import numpy as np
import pandas as pd

from my_strategy.core.run_context import stable_hash
from my_strategy.latent_quant import execution
from my_strategy.latent_quant.evaluation import paired_block_interval
from my_strategy.latent_quant.runner import _verify_ledger
from . import allocation_study, expert_replay, flexible_study, ml_policy, ml_rank, v2_stability
from .runner import _write_table, write_json

TRAIN, VALID = ml_rank.DEVELOPMENT
LABELS = dict(A0="正式配方 · 定期调仓", ridge5="岭回归 · 5 日", ridge14="岭回归 · 14 日",
              lgb5="树回归 · 5 日", lgb14="树回归 · 14 日", rank5="LambdaRank · 5 日",
              rank14="LambdaRank · 14 日", tcn14="TCN · 14 日", hedge="在线专家加权", risk="协方差约束",
              single="单目标搜索", multi="多目标搜索")
BUDGET = 12
DOMAIN = {"model": ["rank5", "rank14", "lgb5", "lgb14", "ridge5", "ridge14"],
          "weight": [.25, .5, .75, 1.], "other": ["A0", "hedge"], "risk": [False, True]}


def _signature(result):
    return stable_hash({k: sha256(pd.util.hash_pandas_object(
        result[k].drop(columns=["run_id"]), index=False).values.tobytes()).hexdigest()
        for k in ("orders", "trades")})


def replay_one(worker, fold, score, arm, offset, cost, history=None):
    """Execute on the unchanged calendar with the pinned account's fill constraints."""
    replay, inputs, record, root = worker
    tape, base, cache = inputs[fold]
    dates = tape.sessions[offset:]
    if (not score.index.equals(base.index) or not score.isna().equals(base.isna())
            or not np.isfinite(score.dropna()).all()):
        raise ValueError("候选分数与冻结全池错位或含无效数值。")
    counts = {}
    simulate = execution.simulate if history is None else ml_policy.risk_simulator(history, counts)
    result = simulate(tape.frame, score, dates, tape.benchmark.loc[dates], run_id=replay.run_id,
                      strategy=execution.Strategy(**record["selected"]["portfolio"]),
                      cost_multiplier=flexible_study.ab.study.COSTS[cost], initial_cash=replay.cash,
                      base_cost_model=replay.cost, market_status=tape.status, roster=tape.roster,
                      market_evidence=replay.evidence, market_cache=cache, capture_selection=False)
    _verify_ledger(result, dates, initial_cash=replay.cash)
    if arm == "A0" and offset == 0 and cost == "double":
        flexible_study._anchor(record, fold, result)
    days = v2_stability._align_daily(result["daily"], tape.sessions, replay.cash, tape.benchmark)
    days["baseline"] = days.benchmark.pct_change(fill_method=None).fillna(0)
    days["regime"] = tape.regime.to_numpy()
    metrics = allocation_study.measures(days, result["orders"], result["metrics"]["fills_with_unknown_market_status"])
    folder = root / "backtests" / fold / f"evolution_{arm}_{offset:02d}_{cost}"
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in ("daily", "positions", "orders", "trades"):
        path = folder / f"{name}.parquet"
        _write_table(path, result[name])
        files[path.relative_to(root).as_posix()] = expert_replay._sha(path)
    curve = days.set_index("date").net_return
    return dict(id=arm, offset=offset, cost=cost, fold=fold, signature=_signature(result),
                sizing=counts, files=files, **metrics), curve


def _mix(scores, fold, params):
    w = params["weight"]
    return w * scores[params["model"]][fold] + (1. - w) * scores[params["other"]][fold]


def _objective(row):
    return row["reference_score"]


def _relative_score(trial, base, median):
    """Use the same fixed units for proposal selection and later validation."""
    score = 0.
    for k, weight, unit in (("excess",25,.10), ("drawdown",20,.05), ("sharpe",15,1.),
                            ("calmar",10,1.), ("turnover",-10,.05), ("regime_win",10,.25)):
        score += weight * np.tanh((trial[k] - base[k]) / unit)
    return float(score + 10 * np.tanh(median / .1))


def search(evaluate, *, seed=42, budget=BUDGET):
    """Pair equal budgets. Only search-fold ledgers are visible to the proposer."""
    import optuna
    if not 1 <= budget <= 84:
        raise ValueError("搜索预算超出唯一候选数量。")
    domain = [dict(zip(DOMAIN, values)) for values in product(*DOMAIN.values())
              if values[1] != 1. or values[2] == "A0"]
    # Remove zero-weight aliases before sampling. Sample fields, not arbitrary integer IDs.
    cache, trials, winners = {}, [], {}
    for mode in ("single", "multi"):
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=4)
        study = optuna.create_study(sampler=sampler, directions=["maximize"] * (3 if mode == "multi" else 1))
        seen = set()
        rng = np.random.default_rng(seed)
        while len(seen) < budget:
            t = study.ask()
            recipe = {k: ("A0" if k == "other" and t.params["weight"] == 1. else
                          t.suggest_categorical(k, values)) for k, values in DOMAIN.items()}
            index = domain.index(recipe)
            if index in seen:
                study.tell(t, state=optuna.trial.TrialState.PRUNED)
                index = int(rng.choice(sorted(set(range(len(domain))) - seen)))
                study.enqueue_trial({k:v for k,v in domain[index].items()
                                     if k != "other" or domain[index]["weight"] != 1.})
                continue
            seen.add(index)
            t.set_user_attr("recipe", index)
            if index not in cache:
                cache[index] = evaluate(domain[index], index)
            row = cache[index]
            valid = row["valid"]
            values = [_objective(row)] if mode == "single" else [row["excess"], row["drawdown"], -row["turnover"]]
            if valid:
                study.tell(t, values)
            else:
                study.tell(t, state=optuna.trial.TrialState.FAIL)
            trials.append(dict(mode=mode, recipe=index, params=domain[index], score=_objective(row), metrics=row))
        best = study.best_trials
        if not best:
            raise ValueError("没有通过成交验证的搜索候选。")
        frontier = [t.user_attrs["recipe"] for t in best]
        chosen = max(frontier, key=lambda i: (_objective(cache[i]), -i))
        winners[mode] = domain[chosen]
    return dict(trials=len(trials), unique=len(cache), pareto=len(frontier), frontier=frontier,
                seed=seed, proposals=winners, domain=DOMAIN, train=TRAIN, validation=VALID), trials


def assess(rows, control, interval, same_as, *, period):
    """Screen research candidates against identical starts; never authorize a production release."""
    expected = [("double", i) for i in range(period)] + [("normal", 0)]
    for batch in (rows, control):
        if [(r["cost"], r["offset"]) for r in batch] != expected:
            raise ValueError("对照组起点或交易成本不完整。")
    base, trial = control[0], rows[0]
    delta = np.array([a["net_return"] - b["net_return"] for a, b in zip(rows[:-1], control[:-1])])
    wins = int((delta > 1e-10).sum())
    median = float(np.median(delta))
    anchor = trial["id"] == "A0"
    reasons = []
    checks = [(all(r["valid"] for r in rows + control), "成交证据不完整"),
              (rows[-1]["net_return"] >= control[-1]["net_return"], "常规成本收益低于基准"),
              (delta[0] > 1e-10, "双倍成本收益未改善"),
              (trial["drawdown"] >= base["drawdown"], "最大回撤扩大"),
              (wins >= ceil(9 * period / 14), "胜出起点不足"),
              (median > 0, "配对净收益差中位数未改善"),
              (interval["ci95_low"] > 0, "配对区块区间下限未超过零"),
              (not same_as, "与已有候选的成交路径相同")]
    if not anchor:
        reasons = [why for ok, why in checks if not ok]
    # Fixed-reference score, never a percentile within a changing proposal set.
    score = _relative_score(trial, base, median)
    return {k:v for k,v in trial.items() if k not in ("files","signature")} | dict(
        label=LABELS[trial["id"]], normal_return=rows[-1]["net_return"], wins=wins, offsets=period,
        median_delta=median, qualified=not anchor and not reasons, reasons=reasons, score=float(score),
        interval=interval, same_as=same_as, paired_differences=delta.tolist())


def evaluate(worker, frame, signals, progress):
    replay, inputs, record, root = worker
    params = record["selected"]["portfolio"]
    period = params["rebalance_days"]
    hedge, trace = ml_policy.hedge(frame, params["top_n"])
    signals.update(ml_rank._signals(inputs, frame, hedge.to_frame()))
    signals["A0"] = {fold: data[1] for fold, data in inputs.items()}
    signals["risk"] = signals["A0"]
    _write_table(root / "signals" / "hedge.parquet", trace)
    final = trace.iloc[-1]
    weights = dict(knn=final.knn, multimodal=final.multi, rag=final.rag)
    history = frame.pivot(index="date", columns="stock", values="close").pct_change(fill_method=None)
    # No validation prices are visible to the search, including for covariance estimation.
    hist = history.loc[:inputs[TRAIN][0].sessions[-1]]
    progress("优化第一开发折的组合参数")
    offsets = sorted({0, period // 3, 2 * period // 3})
    anchors = [replay_one(worker, TRAIN, signals["A0"][TRAIN], "A0", i, "double")[0] for i in offsets]
    if not all(a["valid"] for a in anchors):
        raise ValueError("第一开发折对照无有效成交或状态未知。")
    def trial(recipe, index):
        score = _mix(signals, TRAIN, recipe)
        results = [replay_one(worker, TRAIN, score, f"trial{index}", i, "double",
                              hist if recipe["risk"] else None)[0] for i in offsets]
        gap = np.median([r["net_return"] - a["net_return"] for r, a in zip(results, anchors)])
        return results[0] | dict(reference_score=_relative_score(results[0], anchors[0], gap),
                                 valid=all(r["valid"] for r in results), additional_starts=results[1:])
    search_report, trials = search(trial)
    search_report["training_offsets"] = offsets
    write_json(root / "reports" / "ml_search.json", dict(anchors=anchors, trials=trials, search=search_report))
    recipes = search_report["proposals"]
    for key, recipe in recipes.items():
        signals[key] = {VALID:_mix(signals, VALID, recipe)}
    all_rows, profiles, seen = [], [], {}
    for key, label in LABELS.items():
        progress("第二开发折复验 · " + label)
        use_risk = key == "risk" or recipes.get(key, {}).get("risk")
        rows = []
        for offset, cost in [*((i, "double") for i in range(period)), (0, "normal")]:
            row, curve = replay_one(worker, VALID, signals[key][VALID], key, offset, cost,
                                    history if use_risk else None)
            if not rows:
                returns = curve
            rows.append(row)
        if key == "A0":
            control, reference = rows, returns
            if not all(r["valid"] for r in rows):
                raise ValueError("第二开发折对照无有效成交或状态未知。")
        identity = stable_hash([r["signature"] for r in rows])
        same_as = seen.get(identity)
        seen.setdefault(identity, key)
        interval = paired_block_interval([(returns, reference)], seed=42, block_size=max(10, period))
        profiles.append(assess(rows, control, interval, same_as, period=period))
        all_rows.extend(rows)
    write_json(root / "reports" / "ml_ledgers.json", {"runs":all_rows, "run_id":replay.run_id})
    winner = max((r for r in profiles if r["qualified"]), key=lambda r: r["score"], default={})
    dates = inputs[VALID][0].sessions
    return dict(profiles=profiles, paths=len(seen), winner=winner.get("id"), search=search_report,
                hedge=dict(weights=weights, updates=int(final.updates)), start=str(dates[0].date()),
                end=str(dates[-1].date()), period=period, top_n=params["top_n"])
