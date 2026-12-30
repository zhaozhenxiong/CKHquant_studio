"""F: isolated V3 retraining on a verified historical repair. Never publish a model or a signal."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from my_strategy.core.run_context import create_run_context, stable_hash

from . import v3_history as history
from . import v3_history_feedback as feedback
from . import v3_history_replay as replay_engine
from . import v3_history_scores as fixed
from . import v3_native as native
from . import v3_native_data as data
from . import v3_native_experts as experts
from . import v3_native_fusion as fusion
from . import v3_native_training as training
from .runner import _write_table, write_json

TASK = "v3-evidence-train"
REPLAY = "v3-evidence-replay"
SEED = 42
FLAGS = {
    **replay_engine.FLAGS,
    "origin": "retrospective_retraining",
    "point_in_time": False,
    "execution_allowed": False,
}
MODELS = {
    k: v for k, v in training.FILES.items() if k not in ("roster", "market", "benchmark", "status", "states")
}
MODELS["gate"] = "models/gate.json"
OUTPUT = {
    **MODELS,
    **{k: f"signals/{k}.parquet" for k in fixed.OUTPUTS},
    **{"frozen_" + k: f"signals/frozen/{k}.parquet" for k in fixed.OUTPUTS},
}


def _digest(module):
    return stable_hash(Path(module.__file__).read_text(encoding="utf-8-sig"))


def _source(doc, files):
    path = history._folder(doc["run_id"]) / "reports/history.json"
    pointer = {"run_id": doc["run_id"], "sha256": data.sha(path)}
    verified, original = history.load(pointer)
    n, src = native._verify(verified["native_run"])
    original["roster"] = src["roster"]
    if (
        verified != doc
        or any(
            Path(files[k]).resolve() != p.resolve()
            for k, p in original.items()
            if k != "roster" or k in files
        )
        or n["policy"] != doc["policy"]
        or n["market"]["files"]["roster"] != doc["roster"]
        or n["market"]["files"]["calendar"] != doc["calendar"]
        or n["seed"] != SEED
    ):
        raise ValueError("训练输入与原始历史回执不一致。")
    config = {
        **FLAGS,
        "history": pointer,
        "native_run": n["run_id"],
        "seed": SEED,
        "windows": experts.CUTOFF,
        "sources": {k: doc["files"][k] for k in history.MARKET},
        "roster": data.sha(src["roster"]),
        "implementation": training.code(),
        "module": stable_hash(Path(__file__).read_text(encoding="utf-8-sig")),
        "components": {m.__name__: _digest(m) for m in [native, fusion, fixed, feedback]},
    }
    return config, n, original


def _validate(panel, labels, days):
    """Prove each retained label exits at the right open within its own fold."""
    cols = [*data.KEYS, "fold"]
    if (
        panel.duplicated(data.KEYS).any()
        or not panel[cols].equals(labels[cols])
        or not panel.date.is_monotonic_increasing
        or panel.date.max() > pd.Timestamp(data.DEV_END)
        or days.has_duplicates
        or not days.is_monotonic_increasing
    ):
        raise ValueError("训练标签与历史股票日不一致。")
    expected = days[(days >= data.TRAIN_START) & (days <= data.DEV_END)]
    clocks = panel[["date", "fold"]].drop_duplicates()
    if not pd.DatetimeIndex(clocks.date).equals(expected):
        raise ValueError("训练日历缺失或跨折。")
    dates = clocks.date
    truth = pd.Series("train", index=clocks.index)
    truth[dates.ge(data.DEV_START)] = "oos_1"
    truth[dates.ge(data.VALID_START)] = "oos_2"
    if not clocks.fold.eq(truth).all():
        raise ValueError("开发或验证折日期不合法。")
    for h in data.HORIZONS:
        end = labels[f"end{h}"]
        due = dates.groupby(truth).shift(-1 - h).set_axis(dates)
        allowed = labels.date.map(due)
        if not end.equals(allowed) or (labels[f"y{h}"].notna() & ~end.gt(labels.date)).any():
            raise ValueError("标签未成熟、跨折或超出开盘时间窗。")


def _fit(paths, dest, progress):
    filters = [("date", ">=", pd.Timestamp(data.WARM_START)), ("date", "<=", pd.Timestamp(data.DEV_END))]
    bars = pd.read_parquet(
        paths["market"],
        columns=[*fixed.COLUMNS, "has_trade_price", "adjusted_verified", "volume"],
        filters=filters,
    ).reset_index(drop=True)
    bench = pd.read_parquet(paths["benchmark"], filters=filters).reset_index(drop=True)
    if (
        bench.date.iloc[0] != pd.Timestamp(data.WARM_START)
        or bench.date.iloc[-1] != pd.Timestamp(data.DEV_END)
        or bars.duplicated(data.KEYS).any()
    ):
        raise ValueError("历史训练缺少完整、唯一的预热行情。")
    progress("从复核行情重新生成两折特征和标签")
    panel, _ = experts.features(bars, bench)
    labels = experts.labels(panel, bars, bench)
    _validate(panel, labels, pd.DatetimeIndex(bench.date))
    del bars
    kept = labels[labels.fold.ne("train")].reset_index(drop=True)
    _write_table(dest["labels"], kept)
    fits, outputs = {}, []
    for name, cutoff in experts.CUTOFF.items():
        progress("重训三专家并生成样本外预测 " + name)
        # Even in memory, fit() gets no evaluation rows from its own fold.
        mask = panel.date.lt(cutoff)
        fits[name] = experts.fit(panel.loc[mask], labels.loc[mask], name, dest[name].parent, SEED)
        query = panel.loc[panel.fold.eq(name)].reset_index(drop=True)
        scores = training.score(query, dest, name)
        if fits[name]["max_label_end"] >= cutoff or not scores.train_end.lt(scores.date).all():
            raise ValueError("重训专家的样本或预测越过折边界。")
        outputs.append(scores)
    forecasts = pd.concat(outputs, ignore_index=True)
    if not forecasts[data.KEYS + ["fold"]].equals(kept[data.KEYS + ["fold"]]):
        raise ValueError("专家面板与折内标签错位。")
    _write_table(dest["experts"], forecasts)
    return fits


def _gate(paths, dest, calendar):
    # The first live cross-section is unlabeled. It only completes the native fold schedule.
    filters = [("date", ">=", calendar[0]), ("date", "<=", calendar[data.WARM - 1])]
    bars = pd.read_parquet(paths["market"], columns=fixed.COLUMNS, filters=filters).reset_index(drop=True)
    bench = pd.read_parquet(paths["benchmark"], filters=filters).reset_index(drop=True)
    query, _ = experts.features(bars, bench, live=True)
    first = training.score(query, dest, "oos_2")
    if not first.date.eq(pd.Timestamp(fixed.FIRST)).all():
        raise ValueError("首个回放时点不正确。")
    placeholder = first[data.KEYS + ["fold"]].copy()
    for h in data.HORIZONS:
        placeholder[f"end{h}"] = pd.NaT
        placeholder[f"y{h}"] = float("nan")
    _, _, models = fusion.fuse(
        pd.concat([pd.read_parquet(dest["experts"]), first], ignore_index=True),
        pd.concat([pd.read_parquet(dest["labels"]), placeholder], ignore_index=True),
        seed=SEED,
    )
    model = models["models"][-1]
    if model["date"] != data.VALID_START or any(
        m["fold"] != "oos_1" or m["max_label_end"] >= m["date"] or m["date"] > data.VALID_START
        for m in models["models"]
    ):
        raise ValueError("进化或门控使用了验证折，禁止复盘。")
    write_json(dest["gate"], models)
    return dict(model=model, files=dest, **fixed._feedback(dest))


def _score(n, src, root, bundle, identity, calendar, workers, progress):
    folder = root / "signals" / "frozen"
    sessions = calendar[data.WARM - 1 :]
    jobs = []
    for i in range(0, len(sessions), fixed.PART_DAYS):
        part = calendar[i : i + fixed.PART_DAYS + data.WARM - 1]
        slot = folder / "parts" / str(i)
        jobs.append((src, part, bundle, slot, stable_hash([identity, i])))
    if workers == 1:
        result = [fixed._part(job) for job in jobs]
    else:
        result = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for r in pool.map(fixed._part, jobs):
                result.append(r)
                progress(f"重训复盘评分 {len(result)}/{len(jobs)}")
    digests = {
        k: fixed._join(folder, jobs, result, k, pq.read_schema(jobs[0][3] / (k + ".parquet")))
        for k in fixed.OUTPUTS
    }
    base = {
        "files": digests,
        "start": fixed.FIRST,
        "end": fixed.LAST,
        "sessions": len(sessions),
        "rows": sum(x["rows"] for x in result),
        "prior": 0,
        "source": identity,
        **FLAGS,
    }
    return feedback.simulate(n, src, folder, root / "signals", base, bundle=bundle)


def train(doc, files, *, workers=3, progress=print) -> dict:
    """Fit F in its own RunContext; daily outcomes may update IC only after maturity."""
    if type(workers) is not int or not 1 <= workers <= fixed.WORKERS:
        raise ValueError("历史重训进程数无效。")
    config, n, src = _source(doc, files)
    ctx = create_run_context(
        task=TASK, as_of_date=fixed.LAST, seed=SEED, config=config, data_version=stable_hash(config)
    )
    root = ctx.run_dir()
    dest = {k: root / rel for k, rel in OUTPUT.items()}
    progress("独立重训 " + ctx.run_id)
    base = dict(
        run_id=ctx.run_id, config_hash=ctx.config_hash, seed=SEED, source_history=doc["run_id"], **FLAGS
    )
    try:
        calendar = fixed._clock(n, fixed.FIRST, fixed.LAST)
        with fixed._cpu():
            fits = _fit(src, dest, progress)
            progress("用首折成熟截面重新拟合门控与进化权重")
            bundle = _gate(src, dest, calendar)
        hashes = {k: data.sha(dest[k]) for k in MODELS}
        model_id = stable_hash(hashes)
        progress("逐日复算 136 日窗口及已成熟的滚动反馈")
        scoring = _score(n, src, root, bundle, model_id, calendar, workers, progress)
        if _source(doc, files)[0] != config or any(data.sha(dest[k]) != v for k, v in hashes.items()):
            raise ValueError("训练中来源、算法或模型发生变化。")
        report = {
            **base,
            "status": "completed",
            "scoring": scoring,
            "fits": fits,
            "gate_cutoff": bundle["model"]["max_label_end"],
            "model_id": model_id,
            "files": {k: data.sha(p) for k, p in dest.items()},
        }
        write_json(root / "status.json", report)
        return report
    except Exception as error:
        write_json(root / "status.json", {**base, "status": "failed", "error": str(error)[:500]})
        raise


def _load(run_id):
    receipt, files, config = training.verify(run_id, TASK, OUTPUT)
    doc, original = history.load(config["history"])
    valid, _, paths = _source(doc, original)
    if (
        valid != config
        or receipt["model_id"] != stable_hash({k: receipt["files"][k] for k in MODELS})
        or receipt["source_history"] != doc["run_id"]
        or any(receipt.get(k) != v for k, v in FLAGS.items())
    ):
        raise ValueError("独立重训结果与历史证据不符。")
    return receipt, {**paths, **{k: files[k] for k in fixed.OUTPUTS}}, doc


def load(run_id: str) -> dict[str, Path]:
    """Return verified F inputs compatible with engine._inputs for fold='live'."""
    return _load(run_id)[1]


def replay(run_id: str, *, progress=print) -> dict:
    """Run all 14 independent double-cost portfolios with the frozen F close scores."""
    receipt, paths, doc = _load(run_id)
    engine = replay_engine.engine
    config = {
        **FLAGS,
        "training": run_id,
        "model_id": receipt["model_id"],
        "scores": receipt["scoring"]["files"],
        "history": doc["run_id"],
        "strategy_id": engine.strategy_id(),
        "execution": engine.ex.execution_evidence_identity(),
        "code": _digest(replay_engine),
        "cost": replay_engine.COST,
        "period": engine.PERIOD,
        "seed": SEED,
    }
    ctx = create_run_context(
        task=REPLAY, as_of_date=fixed.LAST, config=config, seed=SEED, data_version=stable_hash(config)
    )
    base = {
        **FLAGS,
        "run_id": ctx.run_id,
        "source_history": doc["run_id"],
        "training": run_id,
        "model_id": receipt["model_id"],
        "config_hash": ctx.config_hash,
    }
    root = ctx.run_dir()
    progress("独立 F 复盘 " + ctx.run_id)
    try:
        tape, coverage = replay_engine._inputs(paths, {**doc, "scoring": receipt["scoring"]})
        arms, hashes = [], {}
        for arm in engine.ARMS:
            checkpoint = replay_engine._arm(ctx, tape, arm)
            arms.append(checkpoint["metrics"])
            hashes[arm] = data.sha(root / "backtests" / arm / "receipt.json")
            progress(f"已复核 F 账本 {arm}")
        if (
            _load(run_id)[0] != receipt
            or config["strategy_id"] != engine.strategy_id()
            or config["execution"] != engine.ex.execution_evidence_identity()
        ):
            raise ValueError("回放来源、模型或执行规则发生变化。")
        result = {
            **base,
            "status": "completed",
            "start": fixed.FIRST,
            "end": fixed.LAST,
            "cost": replay_engine.COST,
            "period": engine.PERIOD,
            "initial_cash": engine.CASH,
            "sessions": len(tape["sessions"]),
            "coverage": coverage,
            "arms": arms,
            "benchmark_return": arms[0]["benchmark_return"],
            "checkpoints": hashes,
            "note": "事后独立重训对照，未向交易账户、前向观察或策略晋级写入结果。",
        }
        target = root / "reports/summary.json"
        write_json(target, result)
        write_json(
            root / "status.json", {**base, "status": "completed", "files": {"summary": data.sha(target)}}
        )
        return result
    except Exception as error:
        write_json(root / "status.json", {**base, "status": "failed", "error": str(error)[:500]})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--replay", action="store_true", help="use an already verified independent F training run"
    )
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    if args.replay:
        result = replay(args.run_id)
    else:
        path = history._folder(args.run_id) / "reports/history.json"
        doc, files = history.load({"run_id": args.run_id, "sha256": data.sha(path)})
        result = train(doc, files, workers=args.workers)
        if not args.train_only:
            result = replay(result["run_id"])
    print(result["run_id"], result["status"])


if __name__ == "__main__":
    main()
