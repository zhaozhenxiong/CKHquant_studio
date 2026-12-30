"""Research-only exposure comparison using the same fills, costs and sealed score tape."""
from __future__ import annotations

import numpy as np
import pandas as pd

from my_strategy.core.run_context import stable_hash
from . import daily_insights, market_quotes, production_backtest_run as bt, production_backtest_visuals
from .expert_full_rag_round import rotation_options


def _metrics(daily, initial):
    return dict(net_return=float(daily.equity.iloc[-1] / initial - 1),
                max_drawdown=float((daily.equity / daily.equity.cummax().clip(lower=initial) - 1).min()),
                turnover=float(daily.turnover.sum()), fees=float(daily.fees.sum()))


def _inputs(archive, days, pinned):
    model = bt._historical_model(archive, "candidate")
    data, tables = bt._historical_inputs(archive, days, pinned)
    scores = bt._historical_scores(data.frame, tables, "candidate", model)
    return data, scores, model


def _replay(context, name, archive, settings, pinned, days, exposure, prepared=None):
    data, scores, model = prepared or _inputs(archive, days, pinned)
    spec = {"portfolio": bt._historical_portfolio(model), "cost_model": archive.report["expense_model"],
            "costs": archive.report["costs"]}
    result = bt._simulate_fold(data, data.frame, scores, days, context=context, settings=settings,
                               spec=spec, exposure=exposure, evidence=bt.load_market_evidence(),
                               symbols=[], rotation=rotation_options(model))
    proof = bt._verify_ledger(result, days, initial_cash=settings["initial_cash"])
    for key in bt.production_backtest._TABLES:
        bt._write_table(context.subdir("backtests", name) / f"{key}.parquet", result[key])
    return result, proof


def _candidate_archive(evolution: dict):
    """Resolve only the model sealed in this report, independent of today's strategy aliases."""
    candidate = next((m for m in evolution.get("models", []) if m["role"] == "candidate"), {})
    model_id = candidate.get("model_id")
    if not model_id:
        return None
    archive = bt.production_backtest._pinned(model_id, None)
    if (archive.metadata["model_id"] != model_id or archive.metadata["round_id"] != evolution["round_id"]
            or archive.report["round_id"] != evolution["round_id"]):
        raise ValueError("封存候选的模型或轮次与日报不符。")
    return archive


def challenger_evidence(day: str, evolution: dict) -> str | None:
    """Identify newly available, verified replay inputs without generating any on a scheduler poll."""
    archive = _candidate_archive(evolution)
    if archive is None or day <= archive.metadata["end"]:
        return None
    chunks = bt.full_tail.pin(archive, day)
    return stable_hash({"day": day, "model": archive.metadata["model_id"], "round": evolution["round_id"],
                        "chunks": chunks})


def challenger(context, run_id: str, evolution: dict) -> dict:
    """Reconstruct the frozen challenger separately. Never record a confirmation observation."""
    archive = _candidate_archive(evolution)
    if archive is None:
        return dict(status="unavailable", message="暂未封存可回放的独立候选。")
    model_id = archive.metadata["model_id"]
    source = production_backtest_visuals.open_run(run_id)
    settings = source.report["settings"]
    base = bt.production_backtest._pinned(source.model_id, None)
    if (settings["cost"] != "double"
            or any(archive.report[k] != base.report[k] for k in ("roster_sha256", "expense_model", "costs"))):
        raise ValueError("候选轮次、股票池或交易成本与对照不符。")
    day = settings["end"]
    pinned = bt.full_tail.pin(archive, day) if day > archive.metadata["end"] else []
    days = bt._full_window(archive, settings["start"], day, pinned)
    settings = {k: settings[k] for k in ("initial_cash", "cost", "commission_bps", "slippage_bps", "start", "end")}
    bt.write_json(context.subdir("config") / "challenger.json",
                  dict(model_id=model_id, round_id=evolution["round_id"], settings=settings, full_tail=pinned))
    result, proof = _replay(context, "challenger", archive, settings, pinned, days, None)
    fixed = source.read("candidate", "daily")
    daily = result["daily"]
    if (not pd.DatetimeIndex(fixed.date).equals(days)
            or not np.allclose(daily.benchmark, fixed.benchmark, rtol=1e-10)):
        raise ValueError("候选与参照的交易日或基准不一致。")
    positions = result["positions"]
    return dict(status="ready", model_id=model_id, date=day, verification=proof, start=settings["start"],
                message="封存候选模拟 · 同期双倍成本历史回放，不计入独立确认。",
                count=int(pd.to_datetime(positions.date).eq(days[-1]).sum()), equity=float(daily.equity.iloc[-1]),
                cash=float(daily.cash.iloc[-1]), **_metrics(daily, settings["initial_cash"]))


def _anchored(days, observations, previous, model_id):
    """Keep T-1's frozen exposure history when the 252-session market view rolls forward."""
    prior = (previous or {}).get("shadow") or {}
    path = prior.get("exposure_path")
    if prior.get("model_id") == model_id and prior.get("status") == "ready":
        if previous["date"] != days[-2].date().isoformat():
            raise ValueError("动态仓位衔接缺少前一交易日。")
        if not path:
            path = {r["date"]: r["exposure"] for r in previous["market"]["history"]
                    if r["date"] >= prior["exposure_start"] and r.get("exposure") is not None}
        frozen = pd.Series(path, dtype=float)
        frozen.index = pd.DatetimeIndex(frozen.index)
        expected = days[(days >= prior["exposure_start"]) & (days < days[-1])]
        if (not frozen.index.equals(expected) or not frozen.between(0, 1).all()
                or frozen.empty or not np.isfinite(observations.iloc[-1])):
            raise ValueError("动态仓位历史路径与核验版本不符。")
        return pd.concat([frozen, observations.tail(1)]).reindex(days)
    return observations


def compare(context, run_id: str, day: str, revision: str, *, previous=None) -> dict:
    """Replay the research strategy with exposure applied at signal time, before next-open fills."""
    source = production_backtest_visuals.open_run(run_id)
    report = source.report
    settings = report["settings"]
    if (settings["end"] != day or settings["symbols"] or settings["cost"] != "double"
            or report["source"]["execution_evidence"] != bt.execution_evidence_identity()):
        raise ValueError("影子对照的账本范围、费用或执行证据发生变化。")
    archive = bt.production_backtest._pinned(settings["model_id"], None)
    pinned = report["source"].get("full_tail", [])
    days = bt._full_window(archive, settings["start"], day, pinned)
    manifest, summary, _ = market_quotes._published()
    if manifest["revision"] != revision:
        raise ValueError("影子回放未能锁定市场版本。")
    observations = _anchored(days, daily_insights.regimes(summary).exposure.reindex(days), previous, settings["model_id"])
    valid = observations.dropna()
    if valid.empty or observations.loc[valid.index[0]:].isna().any():
        raise ValueError("影子回放的市场状态不连续。")
    fixed = source.read("candidate", "daily")
    if not pd.DatetimeIndex(fixed.date).equals(days):
        raise ValueError("固定仓位账本的交易日不一致。")
    prepared = _inputs(archive, days, pinned)
    result, proof = _replay(context, "exposure", archive, settings, pinned, days, observations.fillna(1.), prepared)
    initial = settings["initial_cash"]
    dynamic = result["daily"].reset_index(drop=True)
    first = days.get_loc(valid.index[0])
    if (not np.allclose(dynamic.benchmark, fixed.benchmark, rtol=1e-10)
            or not np.allclose(dynamic.equity.iloc[:first+1], fixed.equity.iloc[:first+1], rtol=1e-10)):
        raise ValueError("影子回放在切换仓位前与固定账本不一致。")
    start = valid.index[0].date().isoformat()
    del result
    sensitivity = []
    for offset, name in ((-.1, "exposure_low"), (.1, "exposure_high")):
        scaled = (observations + offset).clip(0, 1).fillna(1.)
        trial, _ = _replay(context, name, archive, settings, pinned, days, scaled, prepared)
        sensitivity.append(dict(offset=offset, **_metrics(trial["daily"], initial)))
        del trial
    windows = []
    for n in (20, 60, 120):
        if n >= len(valid):
            continue
        f = fixed.equity.iloc[-1] / fixed.equity.iloc[-1-n] - 1
        g = dynamic.equity.iloc[-1] / dynamic.equity.iloc[-1-n] - 1
        windows.append(dict(days=n, fixed=float(f), dynamic=float(g), excess=float(g-f)))
    return dict(status="ready", model_id=settings["model_id"], ledger_run_id=run_id,
                exposure_path={d.date().isoformat(): float(v) for d, v in valid.items()},
                windows=windows, sensitivity=sensitivity,
                history=[dict(date=date, fixed=float(a/initial-1), dynamic=float(b/initial-1))
                         for date, a, b in zip(fixed.date, fixed.equity, dynamic.equity)],
                message=f"研究最优 · 双倍成本。{start} 起按环境区间中点在调仓日缩放目标权重，之前沿用固定仓位。仅作对照。",
                start=settings["start"], end=day, exposure_start=start, verification=proof,
                fixed=_metrics(fixed, initial), dynamic=_metrics(dynamic, initial))
