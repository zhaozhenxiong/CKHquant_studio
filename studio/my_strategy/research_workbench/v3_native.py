"""Native V3 training and close-only scoring in independent, immutable research runs."""

from __future__ import annotations

import argparse
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from my_strategy.core.run_context import create_run_context, stable_hash

from . import v3_native_data as data
from . import v3_native_experts as experts
from . import v3_native_fusion as fusion
from . import v3_native_training as training
from .runner import _write_table, write_json

TASK = "v3-native"
LABELS = fusion.LABELS
FILES = {
    **{key: training.FILES[key] for key in ("market", "status", "roster", "labels", "benchmark", "states")},
    "scores": "signals/scores.parquet",
    "feedback": "signals/feedback.parquet",
    "training": "models/training.json",
    "summary": "reports/summary.json",
}


def implementation() -> dict:
    """Use checkout-independent LF hashes. A day and its quotes do not define a policy."""
    return training.code() | {
        "policy": {
            p.name: sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in (Path(__file__), Path(fusion.__file__))
        }
    }


def _identity(model_id, seed):
    return stable_hash({"model_id": model_id, "seed": seed, "labels": LABELS, "code": implementation()})


def _verify(run_id):
    receipt, paths, config = training.verify(run_id, TASK, FILES)
    summary = training._read(paths["summary"])
    if (
        summary["run_id"] != run_id
        or summary["status"] != "completed"
        or summary["research_only"] is not True
        or summary["policy"] != config["policy"]
        or receipt["policy"] != summary["policy"]
        or summary["model_id"] != config["model_id"]
        or summary["as_of"] != config["as_of"]
        or summary["training_run"] != config["training_run"]
        or summary["seed"] != config["seed"]
    ):
        raise ValueError("模型、日期或原生研究回执不匹配。")
    return summary, paths


def load(run_id: str) -> dict[str, Path]:
    """Resolve and verify every referenced file in a completed native scoring run."""
    return _verify(run_id)[1]


def report(run_id: str) -> dict:
    """Return a verified immutable research summary without touching any active pointers."""
    return _verify(run_id)[0]


def _available(as_of, now):
    calendar = data.data_update.trading_sessions()
    next_days = calendar[calendar > as_of]
    return bool(
        len(next_days)
        and pd.Timestamp(as_of, tz=data.data_update.SHANGHAI) + pd.Timedelta(hours=15)
        <= now
        < next_days[0].tz_localize(data.data_update.SHANGHAI) + pd.Timedelta(hours=9, minutes=30)
    )


def _observed(previous, policy, market, benchmark, current):
    """Only a previous on-time close may supply feedback. No historical forecast reconstruction."""
    if previous is None:
        return current.iloc[:0].copy()
    summary, paths = _verify(previous)
    if summary["policy"] != policy or summary["as_of"] >= str(current.date.iloc[0].date()):
        raise ValueError("前序研究的日期或策略身份不一致。")
    prior = pd.read_parquet(paths["feedback"])
    prior = prior.loc[prior.date >= benchmark.date.min()].reset_index(drop=True)
    if prior.empty:
        return current.iloc[:0].copy()
    if (
        prior.date.max() >= current.date.min()
        or not prior.date.isin(benchmark.date).all()
        or not prior.fold.eq("live").all()
        or prior.duplicated(data.KEYS).any()
    ):
        raise ValueError("已记录的收盘观察存在时点冲突。")
    return prior[current.columns]


def _outcomes(prior, market, benchmark):
    out = prior[data.KEYS + ["fold"]].copy()
    traded = market.has_trade_price & market.adjusted_verified & market.volume.gt(0)
    price = market.loc[traded].set_index(data.KEYS).open
    bench = benchmark.set_index("date").open
    days = bench.index.to_series()

    def lookup(dates):
        return price.reindex(pd.MultiIndex.from_arrays([dates, prior.stock])).to_numpy()

    entry = out.date.map(days.shift(-1))
    for h in data.HORIZONS:
        end = out.date.map(days.shift(-h - 1))
        # Keep the current close's exits out of the feedback set.
        end = end.where(end.lt(days.iloc[-1]))
        out[f"end{h}"] = end
        out[f"y{h}"] = lookup(end) / lookup(entry) - end.map(bench) / entry.map(bench)
    return out


def _assemble(paths, frozen, snapshot, scores, trace, live_states, as_of, prior, current, in_window):
    bars, benchmark, status = snapshot
    bars["fold"] = np.where(bars.date.eq(as_of), "live", "warmup")
    bars["signal_eligible"] = pd.MultiIndex.from_frame(bars[data.KEYS]).isin(
        pd.MultiIndex.from_frame(current[data.KEYS])
    )
    for key, table in [("market", bars), ("benchmark", benchmark), ("status", status)]:
        combined = pd.concat([pd.read_parquet(frozen[key]), table], ignore_index=True)
        _write_table(paths[key], combined)
    live_day = live_states.loc[live_states.date.eq(as_of)]
    clocks = pd.concat([pd.read_parquet(frozen["states"]), live_day], ignore_index=True)
    daily = clocks.merge(trace, on="date", validate="one_to_one", how="left")
    if daily.fold.isna().any():
        raise ValueError("逐日能力轨迹与收盘日不完整。")
    _write_table(paths["states"], daily)
    _write_table(paths["scores"], scores.loc[scores.date.le(data.DEV_END) | scores.date.eq(as_of)])
    observed = pd.concat([prior, current], ignore_index=True) if in_window else prior
    _write_table(paths["feedback"], observed)
    _write_table(paths["labels"], pd.read_parquet(frozen["labels"]))


def run(
    as_of: str,
    *,
    seed: int = 42,
    training_run: str | None = None,
    previous_run: str | None = None,
    progress=print,
) -> dict:
    """Train or restore one native package, then score a verified date. Never update an alias."""
    if training_run is None:
        training_run = training.train(as_of, seed=seed, progress=progress)["run_id"]
    receipt, frozen = training.read(training_run)
    if receipt["seed"] != seed:
        raise ValueError("重用训练包需要相同种子。")
    policy = _identity(receipt["model_id"], seed)
    config = {
        "research_only": True,
        "training_run": training_run,
        "model_id": receipt["model_id"],
        "policy": policy,
        "as_of": as_of,
        "seed": seed,
        "previous_run": previous_run,
        "code": implementation(),
    }
    ctx = create_run_context(task=TASK, as_of_date=as_of, seed=seed, config=config, data_version=policy)
    root = ctx.run_dir()
    paths = {k: root / v for k, v in FILES.items()}
    progress("独立收盘评分 " + ctx.run_id)
    try:
        _, snapshot, roster, evidence = data.read(as_of, live_only=True)
        market, benchmark, _ = snapshot
        _write_table(paths["roster"], roster)
        if evidence["files"]["roster"] != receipt["evidence"]["files"]["roster"]:
            raise ValueError("证券生命周期与冻结开发训练不一致。")
        live, live_states = experts.features(market, benchmark, live=True)
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            current = training.score(live, frozen, "oos_2")
            prior = _observed(previous_run, policy, market, benchmark, current)
            online = pd.concat([prior, current], ignore_index=True)
            dev = pd.read_parquet(frozen["experts"])
            targets = pd.concat(
                [pd.read_parquet(frozen["labels"]), _outcomes(online, market, benchmark)], ignore_index=True
            )
            progress("训练第一折门控与组合搜索，逐日释放成熟反馈")
            scores, trace, models = fusion.fuse(
                pd.concat([dev, online], ignore_index=True), targets, seed=seed
            )
        training_info = {
            "model_id": receipt["model_id"],
            "run_id": training_run,
            "fits": receipt["fits"],
            "fusion": models,
            "policy": policy,
        }
        write_json(paths["training"], training_info)
        now = datetime.now(data.data_update.SHANGHAI)
        in_window = _available(as_of, now)
        progress("封存评分、市场与执行证据")
        _assemble(paths, frozen, snapshot, scores, trace, live_states, as_of, prior, current, in_window)
        today = scores.loc[scores.date.eq(as_of)]
        effective = today[fusion.WEIGHTS].sum(axis=1)
        total = np.nansum(today[fusion.SOURCES].to_numpy() * today[fusion.WEIGHTS].to_numpy(), axis=1)
        if (
            today.empty
            or len(today) != len(current)
            or not np.allclose(effective, 1, atol=1e-10)
            or not np.allclose(total, today["V3-10"], atol=1e-10)
            or not current.date.eq(pd.Timestamp(as_of)).all()
            or _identity(receipt["model_id"], seed) != policy
            or (in_window and not _available(as_of, datetime.now(data.data_update.SHANGHAI)))
        ):
            raise ValueError("收盘评分、权重或封存截止时点核验未通过。")
        summary = {
            "run_id": ctx.run_id,
            "status": "completed",
            "research_only": True,
            "training_run": training_run,
            "model_id": receipt["model_id"],
            "policy": policy,
            "seed": seed,
            "as_of": as_of,
            "previous_run": previous_run,
            "start": data.DEV_START,
            "validation_start": data.VALID_START,
            "end": data.DEV_END,
            "labels": LABELS,
            "market": evidence,
            "captured_at": now.isoformat(),
            "on_time": in_window,
            "coverage": {
                "development": len(dev),
                "live": len(today),
                "prior": len(prior),
                "rag_scored": int(today.rag.count()),
                "unscored": evidence["roster"] - len(today),
            },
            "weights": dict(zip(fusion.NAMES, today[fusion.WEIGHTS].mean().tolist(), strict=True)),
            "state": str(today.state.iloc[0]),
            "risk": float(today.risk.iloc[0]),
            "fits": receipt["fits"],
            "gate_cutoff": models["models"][-1]["max_label_end"],
        }
        write_json(paths["summary"], summary)
        hashes = {k: data.sha(path) for k, path in paths.items()}
        ctx.write_metadata({"config": config, "data_version": stable_hash(evidence)})
        write_json(
            root / "status.json",
            {
                "run_id": ctx.run_id,
                "status": "completed",
                "policy": policy,
                "config_hash": ctx.config_hash,
                "files": hashes,
                "research_only": True,
            },
        )
        return summary
    except Exception as exc:
        write_json(root / "status.json", {"run_id": ctx.run_id, "status": "failed", "error": str(exc)[:350]})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="独立 V3 研究，不修改正式模型或账户")
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--training-run")
    parser.add_argument("--previous-run")
    parser.add_argument("--seed", type=int, default=42)
    options = parser.parse_args()
    print(
        run(
            options.as_of,
            training_run=options.training_run,
            previous_run=options.previous_run,
            seed=options.seed,
        )["run_id"]
    )
