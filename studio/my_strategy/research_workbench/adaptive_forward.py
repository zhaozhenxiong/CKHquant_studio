"""Prospective paired A18/base research accounts. No backfill or publication privileges."""

from __future__ import annotations

import logging
import re
from datetime import datetime, time
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.run_context import stable_hash
from my_strategy.latent_quant import execution
from my_strategy.latent_quant.runner import _verify_ledger
from my_strategy.model_registry.registry import read_only_registry

from . import (
    adaptive_inputs as inputs,
)
from . import (
    data_update,
    expert_decision_evidence,
    expert_lifecycle_checks,
    flexible_study,
    latent_api,
    production_backtest,
    v2_center,
)
from . import (
    full_rag_replay_tail as tape,
)
from .evidence_build import _lock
from .runner import _write_table, write_json

LOG = logging.getLogger(__name__)
MIN_SESSIONS, MIN_CYCLES = 60, 5
COSTS = {"normal": 1.0, "double": 2.0, "triple": 3.0}
ARMS = ("base", "A18")
LEDGERS = ("daily", "orders", "trades", "positions")
TABLES = (*LEDGERS, "selection_daily", *expert_decision_evidence.TABLES)
IDENTITY = ("model_id", "package_id", "round_id", "arm", "revision", "center", "frozen")


def _now():
    return datetime.now(data_update.SHANGHAI)


def _window(calendar, day):
    index = calendar.get_loc(day)
    if index + 1 >= len(calendar):
        raise ValueError("缺少下一交易日，不能确认封存截止时刻。")
    return (
        datetime.combine(calendar[index].date(), time(15), data_update.SHANGHAI),
        datetime.combine(calendar[index + 1].date(), time(9, 30), data_update.SHANGHAI),
    )


def _first(calendar, now):
    """Choose the first signal close whose execution open has not occurred."""
    start = calendar.searchsorted(pd.Timestamp(now.date()))
    if start < len(calendar) and calendar[start].date() == now.date() and now.time() >= time(9, 30):
        start += 1
    if not 0 < start < len(calendar):
        raise ValueError("无法从交易日历确定前向观察首日。")
    return calendar[start - 1].date().isoformat()


def _append(path, payload):
    """All callers hold the per-policy lock. Never replace a prior signed file."""
    if path.exists():
        raise ValueError("拒绝覆盖已封存的前向证据。")
    write_json(path, {"data": payload, "sha256": stable_hash(payload)})


def _read(path):
    receipt = latent_api._read(path)
    if receipt["sha256"] != stable_hash(receipt["data"]):
        raise ValueError("前向证据摘要不一致。")
    return receipt["data"]


def _rows(scores, day):
    if (
        scores.empty
        or not scores.date.eq(pd.Timestamp(day)).all()
        or scores.stock.isna().any()
        or not scores.stock.is_unique
        or not np.isfinite(scores[list(ARMS)]).all(axis=None)
        or any(not scores[k].between(0, 1).all() for k in ARMS)
    ):
        raise ValueError("收盘评分日期、股票键或分数无效。")
    return scores[["stock", *ARMS]].sort_values("stock").to_dict("records")


def _archive(source):
    with read_only_registry():
        record, model = flexible_study._model(None)
        archive = production_backtest._pinned(source["model_id"], None)
    if (
        any(source[k] != v for k, v in model.items())
        or not tape.supported(archive)
        or archive.report["round_id"] != source["round_id"]
    ):
        raise ValueError("正式策略包与前向行情来源不符。")
    return archive, execution.Strategy(**record["selected"]["portfolio"])


def _market(archive, records):
    """Only read files from the immutable full-RAG chunks pinned at the original closes."""
    dates = [r["date"] for r in records]
    sessions = pd.DatetimeIndex(dates)
    chunks = {}
    for r in records:
        part = r["chunk"]
        if r["date"] not in part["dates"]:
            raise ValueError("执行行情缺少已封存交易日。")
        if part["run_id"] not in chunks:
            root, _ = tape._manifest(archive, part)
            chunks[part["run_id"]] = root / "data_snapshots", part
        elif chunks[part["run_id"]][1] != part:
            raise ValueError("前向行情来源冲突。")

    def read(name):
        table = pd.concat(
            [pd.read_parquet(root / f"{name}.parquet") for root, _ in chunks.values()], ignore_index=True
        )
        return table.loc[table.date.isin(sessions)].reset_index(drop=True)

    frame, status = read("market"), read("status")
    benchmark = read("benchmark").set_index("date").daily_return
    roster = pd.read_parquet(next(iter(chunks.values()))[0] / "roster.parquet").set_index("stock")
    scores = pd.concat(
        [pd.DataFrame(r["scores"]).assign(date=pd.Timestamp(r["date"])) for r in records], ignore_index=True
    )
    joined = frame[inputs.KEYS].merge(scores, how="outer", on=inputs.KEYS, validate="one_to_one", indicator=True)
    if (
        not benchmark.index.equals(sessions)
        or not np.isfinite(benchmark).all()
        or not roster.index.is_unique
        or stable_hash(sorted(roster.index)) != archive.report["roster_sha256"]
        or not frame.stock.isin(roster.index).all()
        or status.duplicated(inputs.KEYS).any()
        or joined._merge.eq("right_only").any()
        or not pd.DatetimeIndex(sorted(frame.date.unique())).equals(sessions)
    ):
        raise ValueError("交易日历、股票池或市场状态与封存资料不符。")
    signals = frame[inputs.KEYS].join(scores.set_index(inputs.KEYS), on=inputs.KEYS, validate="one_to_one")
    if not signals.base.notna().eq(frame.signal_eligible.eq(True)).all():
        raise ValueError("前向账户评分未完整覆盖可评股票。")
    return frame, signals, sessions, benchmark, status, roster


def _evaluate(ctx, archive, strategy, market, previous):
    frame, signals, sessions, benchmark, status, roster = market
    cash = archive.report["initial_cash"]
    cost = execution.StudyCostModel(**archive.report["expense_model"])
    evidence = execution.load_market_evidence()
    summaries, files, cache = {}, {}, {}
    for arm in ARMS:
        summaries[arm] = {}
        for label, multiplier in COSTS.items():
            sim = execution.simulate(
                frame,
                signals[arm],
                sessions,
                benchmark,
                run_id=ctx.run_id,
                strategy=strategy,
                initial_cash=cash,
                base_cost_model=cost,
                cost_multiplier=multiplier,
                market_status=status,
                roster=roster,
                market_evidence=evidence,
                market_cache=cache,
                capture_selection=False,
            )
            checks = _verify_ledger(sim, sessions, initial_cash=cash)
            risk = expert_lifecycle_checks.risk_constraints(sim, strategy)
            summaries[arm][label] = dict(**sim["metrics"], checks=checks, risk=risk)
            for key in TABLES:
                rel = f"backtests/adaptive_forward/{arm}/{label}/{key}.parquet"
                if previous and key in LEDGERS:
                    root = latent_api._run_folder(previous["run_id"])
                    old = pd.read_parquet(v2_center._verified(root, rel, previous["files"][rel]))
                    current = sim[key].loc[sim[key].date.le(previous["end"])]
                    pd.testing.assert_frame_equal(
                        old.drop(columns="run_id"),
                        current.drop(columns="run_id"),
                        check_exact=True,
                        check_dtype=False,
                    )
                path = ctx.run_dir() / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                _write_table(path, sim[key])
                files[rel] = inputs.sha(path)
    return {"run_id": ctx.run_id, "end": sessions[-1].date().isoformat(), "summaries": summaries, "files": files}


def _result(seal, records, evaluation):
    n = len(records)
    cycles = max(n - 1, 0) // seal["period"]
    done = n >= MIN_SESSIONS and cycles >= MIN_CYCLES
    result = {
        "sessions": n,
        "cycles": cycles,
        "executed_sessions": max(n - 1, 0),
        "min_sessions": MIN_SESSIONS,
        "min_cycles": MIN_CYCLES,
        "first_session": seal["first_session"],
        "start": records[0]["date"] if records else None,
        "end": records[-1]["date"] if records else None,
        "research_only": True,
        "policy": seal["policy"],
        "passed": False,
        "seal_run_id": seal["run_id"],
        "status": "观察中" if n else "已登记",
        "message": "已锁定观察规则，等待首个有效收盘。"
        if not n
        else "收盘评分已封存，次日开盘开始模拟。"
        if n == 1
        else "持续对照，未达到固定观察期。",
    }
    if evaluation:
        arms = evaluation["summaries"]
        diffs = {k: arms["A18"][k]["total_return"] - arms["base"][k]["total_return"] for k in COSTS}
        result.update(
            run_id=evaluation["run_id"],
            summaries=arms,
            delta=diffs,
            net_return=arms["A18"]["double"]["total_return"],
            baseline_return=arms["base"]["double"]["total_return"],
        )
        if done:
            passed = (
                diffs["normal"] >= 0
                and diffs["double"] > 0
                and diffs["triple"] >= 0
                and arms["A18"]["double"]["max_drawdown"] >= arms["base"]["double"]["max_drawdown"]
                and all(
                    r["trade_count"] > 0
                    and not r["fills_with_unknown_market_status"]
                    and not r["fills_at_possible_risk_warning_boundary"]
                    and not r["stale_positions_at_end"]
                    for arm in arms.values()
                    for r in arm.values()
                )
            )
            result.update(
                passed=bool(passed),
                status="完成·通过" if passed else "完成·未通过",
                message="已完成固定窗口研究对照，未改变正式账户。",
            )
    return result


def _advance(home, ctx, source, scores, config):
    calendar = data_update.trading_sessions()
    day = source["as_of"]
    now = _now()
    binding = inputs.binding()
    if day not in calendar or any(source.get(k) != value for k, value in binding.items()):
        raise ValueError("收盘来源已切换或交易日无效。")
    source = binding
    path = home / "seal.json"
    if not path.exists():
        _append(
            path, dict(**config, first_session=_first(calendar, now), run_id=ctx.run_id, sealed_at=now.isoformat())
        )
    seal = _read(path)
    first = seal["first_session"]
    if (
        any(seal.get(k) != v for k, v in config.items())
        or _first(calendar, datetime.fromisoformat(seal["sealed_at"])) != first
    ):
        raise ValueError("观察策略、模型版本或交易日历已变化。")
    limit = max(MIN_SESSIONS, MIN_CYCLES * config["period"] + 1)
    expected = calendar[calendar >= first].strftime("%Y-%m-%d").tolist()[:limit]
    paths = sorted((home / "signals").glob("*.json"))
    if [p.stem for p in paths] != expected[: len(paths)]:
        raise ValueError("已封存信号存在交易日缺口。")
    records, previous = [], stable_hash(seal)
    for p in paths:
        row = _read(p)
        close, opening = _window(calendar, p.stem)
        stamp = datetime.fromisoformat(row["captured_at"])
        if (
            row["date"] != p.stem
            or row["previous"] != previous
            or not close <= stamp < opening
            or stamp < datetime.fromisoformat(seal["sealed_at"])
            or stamp > now
        ):
            raise ValueError("已封存前向信号链或采集时点不符。")
        records.append(row)
        previous = stable_hash(row)
    latest = None
    evaluations = sorted((home / "evaluations").glob("*.json"))
    if evaluations:
        p = evaluations[-1]
        latest = _read(p)
        if (
            p.stem != latest["end"]
            or not records
            or p.stem > records[-1]["date"]
            or latest["snapshot"] != stable_hash(records[expected.index(p.stem)])
        ):
            raise ValueError("已有账本未绑定本轮评分。")
        root = latent_api._run_folder(latest["run_id"])
        required = {
            f"backtests/adaptive_forward/{arm}/{cost}/{key}.parquet"
            for arm in ARMS
            for cost in COSTS
            for key in TABLES
        }
        if set(latest["files"]) != required:
            raise ValueError("前向观察账本清单不完整。")
        for rel, digest in latest["files"].items():
            v2_center._verified(root, rel, digest)
    if day < first and not records:
        if now >= _window(calendar, first)[1]:
            raise ValueError("已错过首个交易日，禁止补采。")
        return _result(seal, records, None)
    archive, strategy = _archive(source)
    if strategy.rebalance_days != seal["period"]:
        raise ValueError("前向周期与正式策略不一致。")
    if len(records) == limit and latest and latest["end"] == records[-1]["date"]:
        _market(archive, records)
        return _result(seal, records, latest)
    rows = _rows(scores, day)
    if records and day == records[-1]["date"]:
        if rows != records[-1]["scores"] or source != records[-1]["source"]:
            raise ValueError("同日信号已封存，拒绝更换。")
        if len(records) == 1 or latest and latest["end"] == day:
            _market(archive, records)
            return _result(seal, records, latest)
    elif len(records) >= len(expected) or expected[len(records)] != day:
        raise ValueError("缺少前一交易日收盘快照，禁止事后补采。")
    fresh = not records or day != records[-1]["date"]
    if fresh:
        close, opening = _window(calendar, day)
        if not close <= now < opening:
            raise ValueError("仅在信号日收盘至次日开盘前允许封存。")
        items = tape.pin(archive, day)
        (chunk,) = [item for item in items if day in item["dates"]]
        if chunk["dates"][-1] != day:
            raise ValueError("执行行情包含信号日之后的资料。")
        records.append(
            {
                "date": day,
                "source": source,
                "previous": previous,
                "run_id": ctx.run_id,
                "scores": rows,
                "chunk": chunk,
            }
        )
    market = _market(archive, records)
    if fresh:
        if inputs.binding() != source:
            raise ValueError("核验期间收盘账户发生变化。")
        stamp = _now()
        if not close <= stamp < opening:
            raise ValueError("封存已超过下一交易日开盘时刻。")
        records[-1]["captured_at"] = stamp.isoformat()
        _append(home / "signals" / f"{day}.json", records[-1])
    if len(records) >= 2:
        latest = _evaluate(ctx, archive, strategy, market, latest)
        latest["snapshot"] = stable_hash(records[-1])
        _append(home / "evaluations" / f"{day}.json", latest)
    return _result(seal, records, latest)


def observe(ctx, source: dict, scores: pd.DataFrame, *, policy: str, period: int) -> dict:
    """Freeze one verified close under the caller's RunContext, never replay a missed snapshot.

    Invalid or unavailable forward evidence blocks only this shadow observation.
    The caller can still report its independent offline research.
    """
    try:
        if not re.fullmatch("[0-9a-f]{64}", policy) or type(period) is not int or period < 1:
            raise ValueError("前向观察策略标识或调仓周期无效。")
        config = {
            "policy": policy,
            "period": period,
            "account": {k: source[k] for k in IDENTITY},
            "costs": COSTS,
            "implementation": inputs.sha(Path(__file__)),
            "execution": inputs.sha(Path(execution.__file__)),
            "evidence": execution.execution_evidence_identity(),
        }
        home = inputs.HOME / "forward" / stable_hash({"policy": policy, "account": config["account"]})
        home.mkdir(exist_ok=True, parents=True)
        with _lock(home / "observe.lock"):
            return _advance(home, ctx, source, scores, config)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        AssertionError,
        IndexError,
        latent_api.RouteError,
    ) as exc:
        LOG.warning("前向研究保持隔离，核验未通过：%s", exc)
        return {
            "status": "观察受阻",
            "message": str(exc)[:240],
            "sessions": 0,
            "cycles": 0,
            "min_sessions": MIN_SESSIONS,
            "min_cycles": MIN_CYCLES,
            "policy": policy,
            "passed": False,
            "research_only": True,
        }
