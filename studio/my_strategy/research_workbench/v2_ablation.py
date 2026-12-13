"""Paired expert and RAG development experiments, isolated from release decisions."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from . import expert_full_rag_panel as panel, expert_full_rag_round as rounds
from . import expert_full_rag_study as study, expert_replay
from .runner import write_json

WEIGHTS = rounds.AUTO_WEIGHTS
COSTS = ("double", "normal")


def begin(record: dict, task: str, config: dict):
    identity = {"round_id": record["run_id"], "frozen_selection": record["selection_sha256"],
                "source": record["standard"], "periods": list(study.DEVELOPMENT),
                "costs": list(COSTS), "research_only": True,
                "ablation_sha256": expert_replay._sha(Path(__file__)), **config}
    return create_run_context(task=task, as_of_date=record["request"]["as_of_date"],
                              config=identity, data_version=stable_hash(identity))


def inputs(record: dict, context, mode: str = "standard"):
    source = record[mode]
    identity, root, report, config = rounds._source(source["source_run_id"], source["rag_panel_run_id"], source["mode"])
    if rounds._source_receipt(identity, root, report) != source:
        raise ValueError("专家训练来源与已冻结轮次不一致。")
    scores, _ = panel.load(source["rag_panel_run_id"])
    end = identity["windows"][study.DEVELOPMENT[-1]]["end"]
    scores = scores.loc[scores.date.le(pd.Timestamp(end))].copy()
    replay = study.Replay(identity, root, report, config, scores, context.run_id)
    if stable_hash(sorted(replay.roster.index)) != record["universe_sha256"]:
        raise ValueError("开发复验的名录指纹不一致。")
    return replay


def curve_stats(frame: pd.DataFrame) -> dict:
    """Link independent development accounts using returns, never their nominal cash."""
    days = pd.DatetimeIndex(frame.date)
    returns = frame.net_return.to_numpy(dtype=float)
    if (not len(days) or days.has_duplicates or not days.is_monotonic_increasing
            or not np.isfinite(returns).all() or np.any(returns < -1)):
        raise ValueError("开发折日期重叠或净收益无效。")
    nav = np.cumprod(1 + returns)
    dd = nav / np.maximum.accumulate(np.maximum(1., nav)) - 1
    months = pd.Series(1 + returns, index=days).groupby(days.strftime("%Y-%m")).prod() - 1
    return {"start": days[0].date().isoformat(), "end": days[-1].date().isoformat(),
            "net_return": float(nav[-1] - 1), "drawdown": float(dd.min()),
            "turnover": float(frame.turnover.mean()), "fees": float(frame.fees.sum()),
            "trades": int(frame.fill_count.sum()),
            "curve": [{"date": day.date().isoformat(), "nav": float(value), "drawdown": float(loss)}
                      for day, value, loss in zip(days, nav, dd, strict=True)],
            "monthly": [{"month": month, "net_return": float(value)} for month, value in months.items()]}


def evaluate(replay, context, params: dict, name: str, label: str, cost: str) -> dict:
    root = context.run_dir()
    report = replay.summary(study.DEVELOPMENT, params, cost, archive=(root, name))
    days = pd.concat([pd.read_parquet(root / "backtests" / fold / name / cost / "daily.parquet")
                      for fold in study.DEVELOPMENT], ignore_index=True)
    stats = curve_stats(days)
    if abs(stats["net_return"] - study._objective(report)) > 1e-9:
        raise ValueError("逐日账本与开发复合收益不一致。")
    return {**stats, "mode": name, "name": label, "rag_pct": params["rag_weight_pct"],
            "cost": cost, "params": params, "report": report}


def save(context, rows: list, started: float, done: bool = False, **extras) -> None:
    last = rows[-1]
    print(last["name"], last["cost"], round(last["net_return"], 6), flush=True)
    payload = {"run_id": context.run_id, "research_only": True, "status": "completed" if done else "running",
               "elapsed_seconds": round(monotonic() - started, 3), "experiments": rows, **extras}
    write_json(context.subdir("reports") / "summary.json", payload)
    write_json(context.run_dir() / "status.json", {k: payload[k] for k in ("run_id", "status", "elapsed_seconds")}
               | {"completed": len(rows)})


def run(round_id: str) -> str:
    started = monotonic()
    record = rounds.load(round_id)
    params = record["selected"]["params"]
    ctx = begin(record, "v2-ablation", {"params": params, "weights": list(WEIGHTS)})
    print(ctx.run_id, flush=True)
    rows = []
    try:
        replay = inputs(record, ctx)
        for cost in COSTS:
            for pct in WEIGHTS:
                trial = params | {"rag_weight_pct": pct}
                rows.append(evaluate(replay, ctx, trial, f"fixed_{pct}", f"固定融合 {pct}%", cost))
                save(ctx, rows, started, len(rows) == len(COSTS) * len(WEIGHTS))
        return ctx.run_id
    except Exception as exc:
        write_json(ctx.run_dir() / "status.json", {"status": "failed", "message": str(exc), "completed": len(rows)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-id", required=True)
    run(**vars(parser.parse_args()))
