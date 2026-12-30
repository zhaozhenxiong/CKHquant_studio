"""Offline, retrospective-only 14-arm replay over the sealed V3 history gap."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, fields
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from my_strategy.core.run_context import RunContext, create_run_context, stable_hash

from . import v3_engine as engine
from . import v3_history as history
from . import v3_native as native
from .runner import write_json
from .v3_history_scores import FIRST, LAST
from .v3_stock_structure import _calendar

TASK = "v3-history-replay"
COST = "double"
SUMMARY = {"summary": "reports/summary.json"}
FLAGS = {**history.FLAGS, "forward": False, "promotion_allowed": False}
NOTE = (
    "事后研究复盘，使用冻结模型和事后核验行情。各策略独立起算，不计入账户、前向观察或策略晋级。"
    "历史风险警示缺证时沿用板块涨跌幅近似规则。"
)


def _source(history_run, paths):
    receipt = history._folder(history_run) / "reports/history.json"
    pointer = {"run_id": history_run, "sha256": engine._sha(receipt)}
    doc, frozen = history.load(pointer)
    n, src = native._verify(doc["native_run"])
    frozen["roster"] = src["roster"]
    if (
        doc["policy"] != n["policy"]
        or doc["model"] != n["model_id"]
        or doc["roster"] != n["market"]["files"]["roster"]
        or doc["calendar"] != n["market"]["files"]["calendar"]
        or any(
            k not in paths or Path(paths[k]).resolve(strict=True) != p.resolve(strict=True)
            for k, p in frozen.items()
        )
    ):
        raise ValueError("回放输入不属于同一历史版本与冻结模型。")
    config = dict(
        **FLAGS,
        source_history=history_run,
        history_sha256=pointer["sha256"],
        policy=doc["policy"],
        model=doc["model"],
        inputs=doc["files"] | {"roster": engine._sha(src["roster"])},
        cost=COST,
        period=engine.PERIOD,
        portfolio=asdict(engine.STRATEGY),
        initial_cash=engine.CASH,
        strategy_id=engine.strategy_id(),
        evidence=engine.ex.execution_evidence_identity(),
        replay_code=stable_hash(Path(__file__).read_text(encoding="utf-8-sig")),
    )
    return config, doc


def _inputs(paths, doc):
    info = doc["scoring"]
    clock = _calendar(doc["calendar"])
    sessions = clock[(clock >= FIRST) & (clock <= LAST)]
    if (
        info["start"] != FIRST
        or info["end"] != LAST
        or info["sessions"] != len(sessions)
        or len(sessions) <= engine.PERIOD
        or sessions[0] != pd.Timestamp(FIRST)
        or sessions[-1] != pd.Timestamp(LAST)
        or sessions.has_duplicates
        or not sessions.is_monotonic_increasing
    ):
        raise ValueError("历史回放交易日不完整。")
    states = pd.read_parquet(paths["states"])
    if (
        not pd.DatetimeIndex(states.date).equals(sessions)
        or not states.fold.eq("live").all()
        or not states.warmup.eq(False).all()
        or states[["fit_through", "feedback_through", "state"]].isna().any(axis=None)
        or not states.fit_through.lt(states.date).all()
        or not states.feedback_through.lt(states.date).all()
    ):
        raise ValueError("市场状态日历、训练或反馈时点越界。")
    panel = pd.read_parquet(paths["scores"], columns=["date", "train_end", "rag", "rag_latest_label_end"])
    used = panel.rag.notna()
    if (
        len(panel) != info["rows"]
        or not panel.date.isin(sessions).all()
        or not panel.train_end.lt(panel.date).all()
        or not panel.loc[used, "rag_latest_label_end"].lt(panel.loc[used, "date"]).all()
    ):
        raise ValueError("历史评分缺失或存在未成熟标签。")
    coverage = pd.read_parquet(paths["coverage"]).set_index("date").sort_index().loc[FIRST:LAST]
    if (
        not coverage.index.equals(sessions)
        or coverage.verified.le(0).any()
        or not coverage.expected.eq(coverage.verified + coverage.explained + coverage.missing).all()
    ):
        raise ValueError(f"交易日缺失或行情覆盖账不相符，缺口 {int(coverage.missing.sum())}。")
    tape = engine._inputs(paths, sessions, "live")
    frame = tape["frame"]
    traded = frame.has_trade_price.eq(True)
    eligible = frame.signal_eligible.eq(True)
    score = tape["scores"]
    if (
        not tape["state"].eq(states.set_index("date").state).all()
        or not frame.fold.eq("live").all()
        or not traded.groupby(frame.date).sum().eq(coverage.verified).all()
        or not eligible.groupby(frame.date).sum().eq(coverage.eligible).all()
        or not frame.loc[traded, "reference_verified"].eq(True).all()
        or not frame.loc[traded, ["trade_open", "trade_close", "volume"]].gt(0).all(axis=None)
        or not np.isfinite(frame.loc[traded, ["trade_open", "trade_close", "volume"]]).all(axis=None)
        or not (traded & frame.adjusted_verified.eq(True) & ~frame.suspended.eq(True))[eligible].all()
        or score.loc[~eligible].notna().any(axis=None)
        or not score.count().eq(pd.Series(info["scored"])).all()
    ):
        raise ValueError("历史行情与评分、交易资格或状态记录冲突。")
    status = tape["status"]
    if (
        status[["market_status", "source"]].isna().any(axis=None)
        or not frame.loc[traded].merge(status, on=engine.KEYS, how="inner").empty
    ):
        raise ValueError("成交与停牌或退市证据冲突。")
    tape["frame"] = frame.copy(deep=False)
    # A missing quote cannot establish a tradable opening or erase a holding.
    tape["frame"]["suspended"] = frame.suspended.astype("boolean").where(traded | frame.market_status.notna())
    return tape, {
        **coverage.sum().astype(int).to_dict(),
        "missing_sessions": int(coverage.missing.gt(0).sum()),
    }


def _checkpoint(root, arm, identity):
    folder = root / "backtests" / arm
    if folder.resolve() != root.resolve() / "backtests" / arm:
        raise ValueError("回放目录越界。")
    data = history._json(folder / "receipt.json")
    if (
        data["identity"] != identity
        or data["metrics"]["id"] != arm
        or data["run_id"] != root.name
        or set(data["files"]) != set(engine.TABLES)
        or any(data.get(k) != val for k, val in FLAGS.items())
    ):
        raise ValueError("复盘断点与本次任务不一致。")
    for key, digest in data["files"].items():
        engine.v2_center._verified(folder, key + ".parquet", digest)
    return data


def _arm(ctx, tape, arm):
    root = ctx.run_dir()
    dest = root / "backtests" / arm
    if not dest.exists():
        # _scenario uses fold only to name its scratch directory. The tape is the
        # historical live slice; never leave an oos_2 validation label in the archive.
        with TemporaryDirectory(dir=root / "backtests") as tmp:
            scratch = Path(tmp)
            stats, _, files = engine._scenario(tape, ctx, scratch, engine.VALID, arm, COST, 0)
            folder = scratch / engine._prefix(engine.VALID, arm, COST, 0)
            stats.update(fold=history.SOURCE, label=native.LABELS[arm])
            daily = pd.read_parquet(folder / "daily.parquet")
            stats["ending_equity"] = float(daily.equity.iloc[-1])
            stats["benchmark_return"] = float(daily.benchmark.iloc[-1] / engine.CASH - 1)
            orders = pd.read_parquet(folder / "orders.parquet")
            blocked = orders[orders.filled_shares.eq(0)]
            stats["blocked"] = len(blocked)
            stats["blocked_reasons"] = blocked.reason.fillna("unknown").value_counts().to_dict()
            stats["stale_position_days"] = int(daily.stale_positions.sum())
            if stats["unknown"] or not stats["checks"]["next_session_verified"]:
                raise ValueError(f"{arm} 存在未知交易状态成交或未按下一交易日执行。")
            receipt = dict(
                run_id=ctx.run_id,
                identity=ctx.config_hash,
                metrics=stats,
                files={Path(name).stem: sha for name, sha in files.items()},
                **FLAGS,
            )
            write_json(folder / "receipt.json", receipt)
            folder.rename(dest)
    return _checkpoint(root, arm, ctx.config_hash)


def _resume(run, config):
    if not isinstance(run, str) or not re.fullmatch(r"[0-9-]+-v3-history-replay-[a-z0-9]{7,16}", run):
        raise ValueError("无效的历史复盘运行号。")
    root = history.rt.folder(run)
    meta = history._json(root / "metadata.json")
    if (
        meta["task"] != TASK
        or meta["run_id"] != run
        or meta["config_hash"] != stable_hash(config)
        or stable_hash(meta["config"]) != meta["config_hash"]
        or (root / SUMMARY["summary"]).exists()
        or (root / "backtests").resolve() != root / "backtests"
    ):
        raise ValueError("历史复盘已封存或输入已变化，无法续算。")
    ctx = RunContext(**{field.name: meta[field.name] for field in fields(RunContext)})
    if ctx.run_dir().resolve() != root:
        raise ValueError("回放运行目录发生变化。")
    return ctx


def build(history_run: str, paths: dict, progress=print, *, resume=None) -> dict:
    """Replay the sealed history, using its native roster. Resume only an identical unfinished job."""
    config, doc = _source(history_run, paths)
    ctx = (
        _resume(resume, config)
        if resume
        else create_run_context(
            task=TASK, as_of_date=LAST, config=config, data_version=stable_hash(config), seed=42
        )
    )
    root = ctx.run_dir()
    base = dict(run_id=ctx.run_id, config_hash=ctx.config_hash, source_history=history_run, **FLAGS)
    progress("独立复盘 " + ctx.run_id)
    try:
        tape, coverage = _inputs(paths, doc)
        arms = []
        hashes = {}
        for arm in engine.ARMS:
            checkpoint = _arm(ctx, tape, arm)
            arms.append(checkpoint["metrics"])
            hashes[arm] = engine._sha(root / "backtests" / arm / "receipt.json")
            progress(f"{arm} 交易账本已核对 {len(arms)}/{len(engine.ARMS)}")
        if _source(history_run, paths)[0] != config:
            raise ValueError("复盘期间来源、模型或执行规则已变化。")
        complete = coverage["missing"] == 0
        caveat = (
            ""
            if complete
            else f" 原价覆盖不完整，{coverage['missing_sessions']} 日共 {coverage['missing']} 个证券日无可用报价。缺价禁止成交，已有持仓沿用最近核验价。"
        )
        result = dict(
            **base,
            status="completed",
            note=NOTE + caveat,
            coverage_complete=complete,
            start=FIRST,
            end=LAST,
            sessions=len(tape["sessions"]),
            coverage=coverage,
            period=engine.PERIOD,
            cost=COST,
            cost_multiplier=engine.COSTS[COST],
            initial_cash=engine.CASH,
            portfolio=asdict(engine.STRATEGY),
            benchmark_return=arms[0]["benchmark_return"],
            arms=arms,
            checkpoints=hashes,
        )
        path = root / SUMMARY["summary"]
        write_json(path, result)
        write_json(
            root / "status.json", dict(**base, status="completed", files={"summary": engine._sha(path)})
        )
        return summary(ctx.run_id, history_run)
    except Exception as exc:
        write_json(root / "status.json", dict(**base, status="failed", reason=str(exc)))
        raise


def _read(run_id, history_run):
    receipt, paths, config = native.training.verify(run_id, TASK, SUMMARY)
    report = history._json(paths["summary"])
    if (
        any(
            row.get("source_history") != history_run or any(row.get(k) != v for k, v in FLAGS.items())
            for row in (receipt, config, report)
        )
        or report["config_hash"] != receipt["config_hash"]
        or report["run_id"] != run_id
        or report["status"] != "completed"
        or [x["id"] for x in report["arms"]] != list(engine.ARMS)
        or set(report["checkpoints"]) != set(engine.ARMS)
        or engine._sha(history._folder(history_run) / "reports/history.json") != config["history_sha256"]
    ):
        raise ValueError("复盘回执不完整或历史版本不一致。")
    return report


def summary(run_id: str, history_run: str) -> dict:
    """Return JSON-ready retrospective metrics for the specified sealed source only."""
    report = _read(run_id, history_run)
    report.pop("checkpoints")
    return report


def detail(run_id: str, history_run: str, arm: str, *, compact: bool = False) -> dict:
    """Return verified JSON-ready daily values, fills, orders, holdings and decisions. No writes."""
    if arm not in engine.ARMS:
        raise ValueError("无效的历史复盘策略。")
    report = _read(run_id, history_run)
    root = history.rt.folder(run_id)
    folder = root / "backtests" / arm
    engine.v2_center._verified(root, f"backtests/{arm}/receipt.json", report["checkpoints"][arm])
    checkpoint = _checkpoint(root, arm, report["config_hash"])
    if checkpoint["metrics"] != report["arms"][engine.ARMS.index(arm)]:
        raise ValueError("策略指标与封存回执不符。")
    keys = ("daily", "positions", "orders", "trades", "decision_sessions") if compact else engine.TABLES
    tables = {key: pd.read_parquet(folder / (key + ".parquet")) for key in keys}
    dates = pd.DatetimeIndex(tables["daily"].date)
    engine._verify_ledger(tables, dates, initial_cash=report["initial_cash"])
    if len(dates) != report["sessions"] or not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError("复盘日历缺失或乱序。")
    result = {
        k: report[k]
        for k in (
            "run_id",
            "source_history",
            "note",
            "start",
            "end",
            "sessions",
            "cost",
            "period",
            "benchmark_return",
            "coverage_complete",
            "initial_cash",
            "coverage",
        )
    }
    result.update(arm=arm, metrics=checkpoint["metrics"], **FLAGS)
    for key, table in tables.items():
        result[key] = json.loads(table.to_json(orient="records", date_format="iso", double_precision=15))
    return result
