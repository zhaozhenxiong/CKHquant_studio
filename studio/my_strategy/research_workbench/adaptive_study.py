"""Matched next-open broker comparisons with restartable immutable arm receipts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant import execution
from my_strategy.latent_quant.evaluation import paired_block_interval
from my_strategy.latent_quant.runner import _verify_ledger

from . import (
    adaptive_inputs as inputs,
)
from . import (
    adaptive_scores,
    allocation_study,
    flexible_study,
    latent_api,
    ml_evaluation,
    ml_policy,
    v2_center,
    v2_stability,
)
from .evidence_build import _lock
from .runner import _write_table, write_json

NAMES = [
    "正式固定配方",
    "纯 V2 多模态",
    "纯连续 KNN",
    "仅有案例的 RAG",
    "等权三专家",
    "训练折固定融合",
    "原 V2 市场融合",
    "原在线 Hedge",
    "质量加权",
    "状态适配",
    "状态与在线反馈",
    "PyTorch 门控",
    "等权八因子",
    "叠加趋势动量",
    "叠加均值回归",
    "叠加行业轮动",
    "叠加防御",
    "固定因子预算",
    "动态专家与因子",
    "动态风险与协方差",
]
LABELS = {f"A{i}": label for i, label in enumerate(NAMES)} | {
    "Ridge": "岭回归",
    "KnnState": "同行业同状态近邻",
    "LightGBM": "五日因子树",
    "MultiSwap": "固定配方更换多模态",
    "KnnAdd": "多模态内加入 20% 连续 KNN",
    "TPE": "单目标搜索",
    "NSGA": "多目标非支配搜索",
}
COSTS = {"normal": 1.0, "double": 2.0, "stress": 3.0}
TRAIN, VALID = "oos_1", "oos_2"
KEYS = inputs.KEYS
HOME = inputs.HOME / "studies"
BUDGET = 12


def code():
    return flexible_study._implementation() | {
        p.name: inputs.sha(p)
        for p in (
            Path(__file__),
            Path(ml_evaluation.__file__),
            Path(ml_policy.__file__),
            Path(allocation_study.__file__),
            Path(v2_stability.__file__),
        )
    }


def _replay(worker, fold, key, score, offset, cost, *, risk=None):
    replay, tapes, record, root = worker
    tape, base, cache = tapes[fold]
    dates = tape.sessions[offset:]
    if (
        not score.index.equals(base.index)
        or (score.notna() & base.isna()).any()
        or (key != "A3" and not score.isna().equals(base.isna()))
        or not score.dropna().between(0, 1).all()
    ):
        raise ValueError(f"评分覆盖或范围错误 {key}")
    counts = {}
    simulator, exposure = execution.simulate, None
    if risk is not None:
        returns, exposure = risk
        simulator = ml_policy.risk_simulator(returns, counts)
    result = simulator(
        tape.frame,
        score,
        dates,
        tape.benchmark.loc[dates],
        run_id=replay.run_id,
        strategy=execution.Strategy(**record["selected"]["portfolio"]),
        cost_multiplier=COSTS[cost],
        initial_cash=replay.cash,
        base_cost_model=replay.cost,
        market_status=tape.status,
        roster=tape.roster,
        market_evidence=replay.evidence,
        market_cache=cache,
        capture_selection=False,
        target_exposure=exposure,
    )
    _verify_ledger(result, dates, initial_cash=replay.cash)
    if key == "A0" and offset == 0 and cost == "double":
        flexible_study._anchor(record, fold, result)
    days = v2_stability._align_daily(result["daily"], tape.sessions, replay.cash, tape.benchmark)
    days["baseline"] = days.benchmark.pct_change(fill_method=None).fillna(0)
    days["regime"] = tape.regime.to_numpy()
    metrics = result["metrics"]
    outcome = allocation_study.measures(days, result["orders"], metrics["fills_with_unknown_market_status"])
    # The frozen baseline itself can hit a suspected ST limit. Keep the measured
    # outcomes for comparison and veto qualification for either side of any pair.
    outcome.update(
        stale=metrics["stale_positions_at_end"],
        warning_fills=metrics["fills_at_possible_risk_warning_boundary"],
        unknown_warning=metrics["fills_with_unknown_risk_warning_status"],
    )
    folder = root / "backtests" / fold / f"{key}_{offset:02d}_{cost}"
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in ("daily", "positions", "orders", "trades"):
        path = folder / f"{name}.parquet"
        _write_table(path, result[name])
        files[path.relative_to(root).as_posix()] = inputs.sha(path)
    return dict(
        id=key,
        offset=offset,
        cost=cost,
        fold=fold,
        signature=ml_evaluation._signature(result),
        files=files,
        sizing=counts,
        **outcome,
    ), days.set_index("date").net_return


def assess(rows, control, interval, duplicate, period):
    """Predeclared paired gates. Limited-coverage RAG is a separate diagnostic."""
    grid = [("double", i) for i in range(period)] + [("normal", 0), ("stress", 0)]
    if any([(r["cost"], r["offset"]) for r in arm] != grid for arm in (rows, control)):
        raise ValueError("三档成本或调仓起点不完整。")
    a, b = rows[0], control[0]
    key = a["id"]
    gaps = np.asarray([x["net_return"] - y["net_return"] for x, y in zip(rows, control, strict=True)])
    wins, median = int((gaps[:period] > 1e-10).sum()), float(np.median(gaps[:period]))
    reasons = (
        [
            reason
            for ok, reason in (
                (all(r["valid"] for r in rows + control), "成交或市场状态证据不足"),
                (
                    not any(r["stale"] or r["warning_fills"] for r in rows + control),
                    "候选或基准存在期末陈旧估值或风险警示边界成交",
                ),
                (gaps[-2] >= 0, "常规成本落后"),
                (gaps[0] > 1e-10, "双倍成本未改善"),
                (gaps[-1] >= 0, "三倍成本落后"),
                (a["drawdown"] >= b["drawdown"], "最大回撤扩大"),
                (wins >= int(np.ceil(period * 9 / 14)), "胜出起点不足"),
                (median > 0, "配对中位数未改善"),
                (interval["ci95_low"] > 0, "配对区间下限未超过零"),
                (not duplicate, "成交路径重复"),
                (key != "A3", "案例子池，不能晋升"),
            )
            if not ok
        ]
        if key != "A0"
        else []
    )
    return {k: v for k, v in a.items() if k not in ("files", "signature")} | {
        "affected_paths": sum(bool(r["stale"] or r["warning_fills"]) for r in rows),
        "label": LABELS[key],
        "delta": float(gaps[0]),
        "normal_return": rows[-2]["net_return"],
        "stress_return": rows[-1]["net_return"],
        "stress_delta": float(gaps[-1]),
        "wins": wins,
        "offsets": period,
        "median_delta": median,
        "ci95_low": interval["ci95_low"],
        "ci95_high": interval["ci95_high"],
        "interval": interval,
        "score": ml_evaluation._relative_score(a, b, median),
        "same_as": duplicate,
        "reasons": reasons,
        "passed": key != "A0" and not reasons,
        "differences": gaps[:period].tolist(),
    }


def _search(worker, aligned, period):
    """Bounded unique recipes. Use only the first development fold for both optimizers."""
    import optuna

    offsets = sorted({0, period // 3, 2 * period // 3})
    baseline = [_replay(worker, TRAIN, "A0", aligned["A0"], i, "double")[0] for i in offsets]
    if not all(r["valid"] for r in baseline):
        raise ValueError("第一开发折冻结账本无效。")
    trials, recipes, cached = [], {}, {}
    domain = [
        (arm, share)
        for arm in ("A8", "A9", "A10", "A11", "A17", "A18", "Ridge")
        for share in (0.2, 0.4, 0.6, 0.8, 1.0)
    ]
    for mode, sampler in (
        ("TPE", optuna.samplers.TPESampler(seed=42, n_startup_trials=4)),
        ("NSGA", optuna.samplers.NSGAIISampler(seed=42, population_size=4)),
    ):
        study = optuna.create_study(sampler=sampler, directions=["maximize"] * (1 if mode == "TPE" else 3))
        seen = set()
        while len(seen) < BUDGET:
            trial = study.ask()
            arm = trial.suggest_categorical("arm", list(dict.fromkeys(k for k, _ in domain)))
            w = trial.suggest_categorical("share", [0.2, 0.4, 0.6, 0.8, 1.0])
            index = domain.index((arm, w))
            if index in seen:
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                alt, amount = next(pair for i, pair in enumerate(domain) if i not in seen)
                study.enqueue_trial({"arm": alt, "share": amount})
                continue
            seen.add(index)
            trial.set_user_attr("index", index)
            if index not in cached:
                signal = w * aligned[arm] + (1 - w) * aligned["A0"]
                results = [_replay(worker, TRAIN, f"trial{index}", signal, i, "double")[0] for i in offsets]
                gap = np.median([r["net_return"] - a["net_return"] for r, a in zip(results, baseline)])
                cached[index] = {
                    "reference": ml_evaluation._relative_score(results[0], baseline[0], gap),
                    "valid": all(r["valid"] for r in results),
                    "results": results,
                }
            item = cached[index]
            r = item["results"][0]
            values = [item["reference"]] if mode == "TPE" else [r["excess"], r["drawdown"], -r["turnover"]]
            if item["valid"]:
                study.tell(trial, values)
            else:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
            trials.append({"mode": mode, "index": index, "arm": arm, "share": w})
        frontier = [t.user_attrs["index"] for t in study.best_trials]
        chosen = max(frontier, key=lambda i: (cached[i]["reference"], -i))
        arm, share = domain[chosen]
        recipes[mode] = {"arm": arm, "share": share, "frontier": frontier}
    return {
        "trials": trials,
        "results": {str(k): v for k, v in cached.items()},
        "recipes": recipes,
        "domain": domain,
        "anchors": baseline,
        "offsets": offsets,
        "seed": 42,
    }


def align(worker, panel, scores, fold):
    tape, base, _ = worker[1][fold]
    use = panel.fold.eq(fold)
    keys = pd.MultiIndex.from_frame(panel.loc[use, KEYS])
    expected = pd.MultiIndex.from_frame(tape.frame.loc[base.notna(), KEYS])
    if not keys.is_unique or len(keys) != len(expected) or not keys.isin(expected).all():
        raise ValueError("开发评分与券商股票池不一致。")
    block = scores.loc[use].set_axis(keys).reindex(pd.MultiIndex.from_frame(tape.frame[KEYS]))
    block.index = base.index
    if not np.allclose(block.A0, base, equal_nan=True, atol=1e-12, rtol=0):
        raise ValueError("正式评分复算失败。")
    return block


def _check_files(root, rows):
    for row in rows:
        expected = {
            f"backtests/{row['fold']}/{row['id']}_{row['offset']:02d}_{row['cost']}/{k}.parquet"
            for k in ("daily", "positions", "orders", "trades")
        }
        if set(row["files"]) != expected:
            raise ValueError("恢复时账本清单不完整。")
        for path, digest in row["files"].items():
            v2_center._verified(root, path, digest)


def _verify_stage(root, name, digest):
    value = latent_api._read(v2_center._verified(root, "reports/" + name, digest))
    if name == "search.json":
        _check_files(root, value["anchors"] + [r for v in value["results"].values() for r in v["results"]])
    else:
        if value["run_id"] != root.name:
            raise ValueError("阶段回执与运行身份冲突。")
        _check_files(root, value["rows"])
    return value


def evaluate(worker, panel, scores, progress):
    replay, tables, record, root = worker
    params = record["selected"]["portfolio"]
    period = params["rebalance_days"]
    if not scores[KEYS].equals(panel[KEYS]) or set(panel.fold) != {TRAIN, VALID}:
        raise ValueError("评分、股票日或开发折不一致。")
    scores = scores[[k for k in LABELS if k not in ("TPE", "NSGA")]]
    progress("第一开发折 · 单目标与多目标搜索")
    checkpoint = root / "validation" / "progress.json"
    saved_files = latent_api._read(checkpoint)

    def save(path, value):
        write_json(path, value)
        saved_files[path.name] = inputs.sha(path)
        write_json(checkpoint, saved_files)

    search_file = root / "reports/search.json"
    if search_file.name in saved_files:
        study = _verify_stage(root, search_file.name, saved_files[search_file.name])
    else:
        study = _search(worker, align(worker, panel, scores, TRAIN), period)
        save(search_file, study)
    aligned = align(worker, panel, scores, VALID)
    for name, recipe in study["recipes"].items():
        w = recipe["share"]
        aligned[name] = w * aligned[recipe["arm"]] + (1 - w) * aligned.A0
    returns = panel.pivot(index="date", columns="stock", values="close").pct_change(fill_method=None)
    exposure = (1.0 - 0.65 * panel.drop_duplicates("date").set_index("date").risk).clip(0.35, 1.0)
    risk = (returns, exposure)
    seen, profiles, files = {}, [], {}
    for key, label in LABELS.items():
        progress(f"第二开发折 · {key} {label} · {len(profiles) + 1}/{len(LABELS)}")
        path = root / "reports" / f"arm_{key}.json"
        if path.name in saved_files:
            saved = _verify_stage(root, path.name, saved_files[path.name])
            rows = saved["rows"]
            if saved["run_id"] != replay.run_id or any(r["id"] != key or r["fold"] != VALID for r in rows):
                raise ValueError("恢复的实验身份不符。")
            curve = pd.Series(saved["curve"], index=tables[VALID][0].sessions, dtype=float)
        else:
            rows = []
            for offset, cost in [*((i, "double") for i in range(period)), (0, "normal"), (0, "stress")]:
                row, daily = _replay(
                    worker, VALID, key, aligned[key], offset, cost, risk=risk if key == "A19" else None
                )
                if not rows:
                    curve = daily
                rows.append(row)
            save(path, {"run_id": replay.run_id, "rows": rows, "curve": curve.tolist()})
        files[path.name] = inputs.sha(path)
        if key == "A0":
            reference, control = curve, rows
            if not all(r["valid"] for r in rows):
                raise ValueError("现任策略基准不能通过成交核验。")
        identity = stable_hash([r["signature"] for r in rows])
        interval = paired_block_interval([(curve, reference)], seed=42, block_size=max(10, period))
        profiles.append(assess(rows, control, interval, seen.get(identity), period))
        seen.setdefault(identity, key)
    winner = max((r for r in profiles if r["passed"]), key=lambda r: r["score"], default={})
    lookup = {row["id"]: row["net_return"] for row in profiles}
    costs = [
        ("KnnAdd", "A0", "加入连续 KNN"),
        ("MultiSwap", "A0", "仅换多模态"),
        ("A9", "A8", "市场适配"),
        ("A10", "A9", "在线反馈"),
        ("A17", "A10", "固定因子"),
        ("A18", "A17", "因子动态分配"),
        ("A19", "A18", "风险与仓位"),
    ]
    attribution = [
        {"name": label, "candidate": a, "reference": b, "delta": lookup[a] - lookup[b]} for a, b, label in costs
    ]
    sessions = tables[VALID][0].sessions
    return {
        "profiles": profiles,
        "winner": winner.get("id"),
        "paths": len(seen),
        "attribution": attribution,
        "period": period,
        "top_n": params["top_n"],
        "start": str(sessions[0].date()),
        "end": str(sessions[-1].date()),
        "search": study["recipes"],
        "trials": len(study["trials"]),
        "unique": len(study["results"]),
        "replays": len(profiles) * (period + 2) + (1 + len(study["results"])) * len(study["offsets"]),
        "files": files | {"search.json": inputs.sha(search_file)},
    }


def run(source, scores_receipt, progress=print):
    """Only historical inputs participate in selecting recipes. No alias mutation."""
    policy = scores_receipt["policy"]
    if policy != adaptive_scores.policy_id(source) or scores_receipt["as_of"] != source["as_of"]:
        raise ValueError("历史复验要求同一评分版本。")
    config = {
        "policy": policy,
        "code": code(),
        "portfolio_source": source["package_id"],
        "seed": 42,
        "research_only": True,
        "development_only": True,
        "budget": BUDGET,
        "costs": COSTS,
        "execution": execution.execution_evidence_identity(),
        "periods": [TRAIN, VALID],
        "candidates": LABELS,
    }
    key = stable_hash(config)
    index = HOME / (key + ".json")
    HOME.mkdir(exist_ok=True, parents=True)
    with _lock(HOME / (key + ".lock")):
        if index.exists():
            item = latent_api._read(index)
            root = latent_api._run_folder(item["run_id"])
            if item["config_hash"] != key:
                raise ValueError("策略研究来源不符。")
            if item["status"] == "completed":
                if latent_api._read(root / "status.json") != item:
                    raise ValueError("策略研究回执不一致。")
                report = latent_api._read(v2_center._verified(root, "reports/summary.json", item["report_sha256"]))
                if report["policy"] != policy or report["run_id"] != root.name:
                    raise ValueError("复验配方与回执身份冲突。")
                for file, digest in report["files"].items():
                    _verify_stage(root, file, digest)
                return report
        else:
            ctx = create_run_context(
                task="adaptive-study", as_of_date=source["end"], config=config, data_version=stable_hash(config)
            )
            root = ctx.run_dir()
            item = {
                "status": "running",
                "run_id": ctx.run_id,
                "config_hash": key,
                "scores_run": scores_receipt["run_id"],
            }
            write_json(index, item)
        print(item["run_id"], flush=True)
        try:

            def update(message):
                write_json(root / "status.json", dict(item, stage=message))
                progress(message)

            pinned = latent_api._read(latent_api._run_folder(item["scores_run"]) / "status.json")
            if pinned["policy"] != policy:
                raise ValueError("续跑评分策略不一致。")
            paths = adaptive_scores.load(pinned)
            filters = [("date", "<=", pd.Timestamp(source["end"]))]
            panel = pd.read_parquet(
                paths["signals/panel.parquet"], filters=filters, columns=KEYS + ["fold", "risk", "close"]
            )
            scores = pd.read_parquet(paths["signals/scores.parquet"], filters=filters)
            worker = inputs.worker_for(item["run_id"], source)
            report = evaluate(worker, panel, scores, update)
            if code() != config["code"] or execution.execution_evidence_identity() != config["execution"]:
                raise ValueError("实验期间代码或成交证据变化。")
            target = root / "reports/summary.json"
            report.update(run_id=item["run_id"], policy=policy, research_only=True, development_only=True)
            write_json(target, report)
            receipt = dict(item, status="completed", report_sha256=inputs.sha(target))
            write_json(root / "status.json", receipt)
            write_json(index, receipt)
            return report
        except Exception as exc:
            write_json(root / "status.json", dict(item, status="failed", reason=str(exc)))
            raise


if __name__ == "__main__":
    current = inputs.binding()
    print(run(current, adaptive_scores.generate(current))["winner"])
