"""Manual, development-only V3 portfolio experiments on a pinned historical score release."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path
from urllib.parse import parse_qs

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant import execution
from my_strategy.latent_quant.evaluation import paired_block_interval
from my_strategy.latent_quant.runner import _verify_ledger
from my_strategy.validation.leakage import validate_feature_columns_no_lookahead

from . import adaptive_fusion as fusion
from . import adaptive_inputs as inputs
from . import adaptive_lab_sizing as sizing
from . import adaptive_portal as portal
from . import (
    adaptive_scores,
    allocation_study,
    expert_decision_evidence,
    expert_lifecycle_checks,
    flexible_study,
    latent_api,
    ml_evaluation,
    research_queue,
    rotation_lab,
    v2_center,
    v2_stability,
)
from . import adaptive_study as study
from . import expert_full_rag_round as rounds
from .runner import _write_table, write_json

LOG = logging.getLogger(__name__)
HOME = inputs.HOME / "lab"
QUEUE = HOME / "queue.json"
MODULE = "my_strategy.research_workbench.adaptive_lab"
TASK = "adaptive-lab"
SIGNALS = (*(f"A{i}" for i in range(19)), "Ridge", "KnnState", "LightGBM", "MultiSwap", "KnnAdd")
DEFAULTS = {
    "mode": "single",
    "signal": "A18",
    "top_n": 20,
    "period": 14,
    "max_weight": 0.13,
    "max_industry_weight": 0.40,
    "max_board_weight": 0.50,
    "cash_buffer": 0.05,
    "exposure": 1.0,
    "risk": "none",
    "sizing": "equal",
    "batches": 1,
    "trials": 8,
}
LIMITS = {
    "max_weight": (0.02, 0.35),
    "max_industry_weight": (0.05, 1.0),
    "max_board_weight": (0.1, 1.0),
    "cash_buffer": (0.0, 0.5),
    "exposure": (0.1, 1.0),
}
TABLES = ("daily", "orders", "trades", "positions", "selection_daily", *expert_decision_evidence.TABLES)
SEED = 42
KEYS = inputs.KEYS


def parse(body: dict) -> dict:
    """Validate the entire recipe before touching a queue. All percentages are unit fractions."""
    if not isinstance(body, dict) or set(body) - DEFAULTS.keys() - {"weights", "source_run"}:
        raise ValueError("实验只接受已登记的 JSON 参数。")
    p = DEFAULTS | body
    if "source_run" in p and (
        not isinstance(p["source_run"], str) or not latent_api.ID.fullmatch(p["source_run"])
    ):
        raise ValueError("研究来源编号无效。")
    for key, choices in (
        ("mode", ("single", "search")),
        ("signal", ("fixed", *SIGNALS)),
        ("sizing", sizing.METHODS),
        ("risk", ("none", "market")),
    ):
        if p[key] not in choices:
            raise ValueError(f"不支持的实验参数 {key}。")
    for key, low, high in (("top_n", 3, 50), ("period", 2, 30), ("batches", 1, 5), ("trials", 2, 24)):
        if type(p[key]) is not int or not low <= p[key] <= high:
            raise ValueError(f"{key} 必须是 {low} 至 {high} 的整数。")
    if p["top_n"] % p["batches"] or p["period"] % p["batches"]:
        raise ValueError("持仓数量与调仓周期均须能被批次数整除。")
    for key, (low, high) in LIMITS.items():
        if type(p[key]) not in (float, int) or not low <= p[key] <= high:
            raise ValueError(f"{key} 必须在 {low:g} 至 {high:g} 之间。")
    if p["signal"] == "fixed":
        w = p.get("weights")
        if (
            not isinstance(w, dict)
            or set(w) - set(fusion.NAMES)
            or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in w.values())
            or abs(sum(w.values()) - 1.0) > 1e-7
        ):
            raise ValueError("固定配比仅支持三位专家及八种因子，非负权重之和必须为 1。")
        p["weights"] = {k: float(w.get(k, 0)) for k in fusion.NAMES}
    elif "weights" in p:
        raise ValueError("仅固定配比接受权重，已归档信号不能改写。")
    if p["mode"] == "search" and p["signal"] == "LightGBM":
        raise ValueError("五日因子树仅有第二折预测，可做单次实验，不能用于第一折搜索。")
    return p


def _recipes(p):
    """Bounded deterministic search. Keep all risk ceilings and zero-weight exclusions fixed."""
    proposals = [p.copy()]
    if p["mode"] == "single":
        return proposals
    rng = np.random.default_rng(SEED)
    step = p["batches"]
    choices = {
        k: [p[k] + i * step for i in (-1, 0, 1) if lo <= p[k] + i * step <= hi]
        for k, lo, hi in (("period", 2, 30), ("top_n", 3, 50))
    }
    for _ in range(p["trials"] * 100):
        if len(proposals) == p["trials"]:
            return proposals
        item = p | dict(
            sizing=str(rng.choice(sizing.METHODS)),
            risk=str(rng.choice(["none", "market"])),
            **{k: int(rng.choice(v)) for k, v in choices.items()},
        )
        if p["signal"] == "fixed":
            keys = [k for k, v in p["weights"].items() if v > 0]
            values = rng.dirichlet([0.2 + 15 * p["weights"][k] for k in keys])
            item["weights"] = p["weights"] | dict(zip(keys, values.tolist()))
        else:
            item["signal"] = str(
                rng.choice(list(dict.fromkeys([p["signal"], "A8", "A9", "A10", "A11", "A17", "A18"])))
            )
        if item not in proposals:
            proposals.append(item)
    raise ValueError("未能生成足够的唯一实验组合。")


def _inputs(data, run_id):
    """Verify historical files directly. Never resolve a newer alias or read the sealed third fold."""
    source = data["request"]["source"]
    _, meta, receipt = portal._receipt(data["score_run"], "adaptive-scores")
    if stable_hash(receipt) != data["score_receipt"] or receipt["policy"] != data["policy"]:
        raise ValueError("原始评分回执不匹配。")
    paths = adaptive_scores.load(receipt)
    record = rounds.load(source["round_id"])
    saved = meta["config"]["source"]
    if (
        any(saved[k] != record["selected"][k] for k in ("params", "portfolio"))
        or rounds.rotation_options(rounds.selected_source(record))
        or source["package_id"] != data["package_id"]
    ):
        raise ValueError("原始组合与开发折来源不一致，或不支持该轮调仓规则。")
    private = rotation_lab._private(flexible_study)
    private._init(run_id, record, flexible_study._implementation())
    fields = [*fusion.SOURCES, *fusion.EVIDENCE, "risk", "close"]
    if not validate_feature_columns_no_lookahead(fields)["ok"]:
        raise ValueError("实验输入中含有未来字段。")
    window = [("date", ">=", pd.Timestamp(source["start"])), ("date", "<=", pd.Timestamp(source["end"]))]
    panel = pd.read_parquet(paths["signals/panel.parquet"], filters=window, columns=KEYS + ["fold", *fields])
    scores = pd.read_parquet(paths["signals/scores.parquet"], filters=window, columns=KEYS + list(SIGNALS))
    return private._worker, panel, scores


def _prepare(worker, panel, scores):
    if (
        not panel[KEYS].equals(scores[KEYS])
        or panel.duplicated(KEYS).any()
        or not panel.date.is_monotonic_increasing
        or panel[KEYS + ["fold"]].isna().any(axis=None)
        or not panel.index.equals(pd.RangeIndex(len(panel)))
        or set(panel.fold) != {study.TRAIN, study.VALID}
        or not np.isfinite(panel.close).all()
        or not panel.close.gt(0).all()
        or not panel.risk.between(0, 1).fillna(False).all()
        or panel.groupby("date").risk.nunique().ne(1).any()
    ):
        raise ValueError("实验评分、市场风险或开发时点不一致。")
    if panel.loc[panel.fold.eq(study.TRAIN), "date"].max() >= panel.loc[panel.fold.eq(study.VALID), "date"].min():
        raise ValueError("两个开发窗口交叉。")
    values = panel[list(fusion.SOURCES)].to_numpy(dtype=float)
    quality = fusion._quality(panel, values)
    bad, good = np.zeros((2, len(fusion.NAMES)), dtype=int)
    blocked = np.zeros(len(fusion.NAMES), dtype=bool)
    for rows in panel.groupby("date", sort=False).indices.values():
        block = slice(rows[0], rows[-1] + 1)
        fusion._health(values[block], quality[block], bad, good, blocked)
    aligned = {}
    for fold in (study.TRAIN, study.VALID):
        tape, base, _ = worker[1][fold]
        keep = panel.fold.eq(fold)
        index = pd.MultiIndex.from_frame(tape.frame[KEYS])
        loc = index.get_indexer(pd.MultiIndex.from_frame(panel.loc[keep, KEYS]))
        aligned[fold] = {
            "signals": study.align(worker, panel, scores[list(SIGNALS)], fold),
            "valid": quality[keep] > 0,
            "values": np.nan_to_num(values[keep]),
            "loc": loc,
        }
        if (
            not base.index.equals(tape.frame.index)
            or (loc < 0).any()
            or not pd.DatetimeIndex(panel.loc[keep, "date"].unique()).equals(tape.sessions)
        ):
            raise ValueError("评分未覆盖冻结成交日历。")
    positive = np.count_nonzero(quality[:, :3], axis=1)
    confidence = np.divide(
        quality[:, :3].sum(axis=1), positive, out=np.full(len(panel), np.nan), where=positive > 0
    )
    aligned["confidence"] = (
        panel[KEYS].assign(confidence=confidence).pivot(index="date", columns="stock", values="confidence")
    )
    aligned["returns"] = panel.pivot(index="date", columns="stock", values="close").pct_change(fill_method=None)
    aligned["risk"] = panel.drop_duplicates("date").set_index("date").risk
    return aligned


def _signal(aligned, p):
    if p["signal"] != "fixed":
        result = aligned["signals"][p["signal"]]
    else:
        weights = np.array([p["weights"][k] for k in fusion.NAMES])
        active = aligned["valid"] * weights
        total = active.sum(axis=1)
        result = pd.Series(np.nan, index=aligned["signals"].index)
        # Fixed weights renormalize within available evidence only. No evidence means abstain.
        result.iloc[aligned["loc"]] = np.divide(
            (active * aligned["values"]).sum(axis=1), total, out=np.full(len(total), np.nan), where=total > 0
        )
    if not result.dropna().between(0, 1).all() or not result.notna().any():
        raise ValueError("评分越界或没有可参与的股票。")
    return result


def _replay(worker, aligned, fold, params, name, cost, files):
    replay, tapes, record, root = worker
    tape, base, cache = tapes[fold]
    strategy = execution.Strategy(**record["selected"]["portfolio"])
    exposure, batches, counts, score, simulate = None, 1, {}, base, execution.simulate
    if name != "base":
        strategy = replace(
            strategy,
            top_n=params["top_n"],
            rebalance_days=params["period"],
            **{k: params[k] for k in LIMITS if k != "exposure"},
        )
        score = _signal(aligned[fold], params)
        exposure = pd.Series(params["exposure"], index=tape.sessions, dtype=float)
        if params["risk"] == "market":
            exposure *= 1 - 0.65 * aligned["risk"].reindex(tape.sessions)
        batches = params["batches"]
        simulate = sizing.simulator(params["sizing"], aligned["confidence"], aligned["returns"], counts)
    result = simulate(
        tape.frame,
        score,
        tape.sessions,
        tape.benchmark.loc[tape.sessions],
        run_id=replay.run_id,
        initial_cash=replay.cash,
        base_cost_model=replay.cost,
        cost_multiplier=study.COSTS[cost],
        market_evidence=replay.evidence,
        market_cache=cache,
        market_status=tape.status,
        roster=tape.roster,
        strategy=strategy,
        target_exposure=exposure,
        rotation_batches=batches,
        capture_selection=False,
    )
    checks = _verify_ledger(result, tape.sessions, initial_cash=replay.cash)
    risk = expert_lifecycle_checks.risk_constraints(result, strategy)
    if name == "base" and cost == "double":
        flexible_study._anchor(record, fold, result)
    for key in TABLES:
        rel = f"backtests/{fold}/{name}/{cost}/{key}.parquet"
        path = root / rel
        path.parent.mkdir(exist_ok=True, parents=True)
        _write_table(path, result[key])
        files[rel] = inputs.sha(path)
    daily = v2_stability._align_daily(result["daily"], tape.sessions, replay.cash, tape.benchmark)
    daily["baseline"] = daily.benchmark.pct_change(fill_method=None).fillna(0)
    daily["regime"] = tape.regime.to_numpy()
    metrics = result["metrics"]
    stats = allocation_study.measures(daily, result["orders"], metrics["fills_with_unknown_market_status"])
    summary = dict(
        **stats,
        excess_return=stats["excess"],
        trade_count=stats["trades"],
        sizing=counts,
        stale=metrics["stale_positions_at_end"],
        warning_fills=metrics["fills_at_possible_risk_warning_boundary"],
        unknown_warning=metrics["fills_with_unknown_risk_warning_status"],
        risk=risk,
        checks=checks,
        effective_cost=metrics["effective_cost"],
        signature=ml_evaluation._signature(result),
        missing_scores=int((base.notna() & score.isna()).sum()),
        scored=int(score.count()),
    )
    return summary, daily.set_index("date")


def evaluate(worker, panel, scores, params, progress):
    """Search on the first fold only. Verify the frozen choice and A0 on identical second-fold dates."""
    aligned = _prepare(worker, panel, scores)
    recipes, trials, files = _recipes(params), [], {}
    selected, train_base = recipes[0], None
    if params["mode"] == "search":
        progress("核验第一开发折 A0 双倍成本基准")
        train_base, _ = _replay(worker, aligned, study.TRAIN, None, "base", "double", files)
        if not train_base["valid"]:
            raise ValueError("第一折基准未通过成交检查。")
        for i, recipe in enumerate(recipes):
            progress(f"第一开发折 · 比较实验 {i + 1}/{len(recipes)}")
            label = f"trial{i + 1:02d}"
            stats, _ = _replay(worker, aligned, study.TRAIN, recipe, label, "double", files)
            delta = stats["net_return"] - train_base["net_return"]
            score = ml_evaluation._relative_score(stats, train_base, delta)
            trials.append(dict(id=label, params=recipe, score=score, delta=delta, **stats))
        eligible = [r for r in trials if r["valid"]]
        if not eligible:
            raise ValueError("第一折无有效实验成交，不再进入第二折。")
        selected = max(eligible, key=lambda r: r["score"])["params"]
    frozen = {
        "trials": trials,
        "baseline": train_base,
        "selected": selected,
        "seed": SEED,
        "search_fold": study.TRAIN if trials else None,
        "validation_fold": study.VALID,
    }
    path = worker[3] / "reports/selection.json"
    write_json(path, frozen)
    files["reports/selection.json"] = inputs.sha(path)
    metrics, curves = {"base": {}, "candidate": {}}, {}
    for label, target in metrics.items():
        for cost in study.COSTS:
            progress(f"第二开发折 · {'A0 基准' if label == 'base' else '选定方案'} · {study.COSTS[cost]:g} 倍成本")
            target[cost], days = _replay(worker, aligned, study.VALID, selected, label, cost, files)
            if cost == "double":
                curves[label] = days
    control, candidate = metrics["base"], metrics["candidate"]
    a, b = candidate["double"], control["double"]
    block = max(10, worker[2]["selected"]["portfolio"]["rebalance_days"], selected["period"])
    interval = paired_block_interval(
        [(curves["candidate"].net_return, curves["base"].net_return)], seed=SEED, block_size=block
    )
    all_rows = [*control.values(), *candidate.values()]
    reasons = [
        message
        for issue, message in (
            (any(not r["valid"] for r in all_rows), "缺少成交或存在交易状态不明的成交"),
            (any(r["stale"] or r["warning_fills"] for r in all_rows), "存在陈旧估值或风险警示边界成交"),
            (any(r["missing_scores"] for r in candidate.values()), "部分股票缺分，按实际可评分范围参评"),
            (a["signature"] == b["signature"], "与 A0 成交路径相同"),
            (a["net_return"] <= b["net_return"], "双倍成本未优于 A0"),
            (a["drawdown"] < b["drawdown"], "最大回撤扩大"),
            (
                any(candidate[k]["net_return"] < control[k]["net_return"] for k in ("normal", "stress")),
                "常规或三倍成本落后",
            ),
            (interval["ci95_low"] <= 0, "配对区间下限未高于零"),
        )
        if issue
    ]
    equity = pd.DataFrame({name: (1 + df.net_return).cumprod() for name, df in curves.items()})
    equity["benchmark"] = (1 + curves["base"].baseline).cumprod()
    return {
        "mode": params["mode"],
        "params": params,
        "selected": selected,
        "trials": trials,
        "start": equity.index[0],
        "end": equity.index[-1],
        "sessions": len(equity),
        "baseline": control,
        "candidate": candidate,
        "delta": a["net_return"] - b["net_return"],
        "ci95_low": interval["ci95_low"],
        "ci95_high": interval["ci95_high"],
        "interval": interval,
        "reasons": reasons,
        "equity": equity.reset_index().to_dict("records"),
        "files": files,
        "evaluation_fold": study.VALID,
        "search_baseline": train_base,
        "search_rule": "第一开发折双倍成本相对 A0 的综合分，固定种子 42，第二折仅验证" if trials else None,
        "research_only": True,
        "development_only": True,
        "publication_allowed": False,
    }


def _implementation():
    modules = (
        Path(__file__),
        Path(sizing.__file__),
        Path(fusion.__file__),
        Path(study.__file__),
        Path(sizing.allocation_policy.__file__),
        Path(expert_lifecycle_checks.__file__),
        Path(expert_decision_evidence.__file__),
    )
    return study.code() | {p.name: inputs.sha(p) for p in modules}


def _request(body):
    params = parse(body)
    data = portal.report(params.get("source_run"))
    params["source_run"] = data["run_id"]
    return {
        "params": params,
        "source_run": data["run_id"],
        "score_run": data["score_run"],
        "score_receipt": data["score_receipt"],
        "package_id": data["package_id"],
        "policy": data["policy"],
        "source": data["request"]["source"],
        "costs": study.COSTS,
        "evidence": execution.execution_evidence_identity(),
        "code": _implementation(),
        "seed": SEED,
    }


def run(request, progress):
    """Evaluate an explicitly queued recipe. Only lab history and this run's evidence are written."""
    params = request["params"]
    if _request(params) != request:
        raise ValueError("排队后研究代码或来源已发生变化。")
    data = portal.report(request["source_run"])
    config = {"request": request, "research_only": True, "development_only": True}
    ctx = create_run_context(
        task=TASK, as_of_date=data["end"], config=config, data_version=stable_hash(request), seed=SEED
    )
    root = ctx.run_dir()
    print(ctx.run_id, flush=True)
    try:

        def stage(message):
            write_json(root / "status.json", {"status": "running", "run_id": ctx.run_id, "message": message})
            progress(message)

        stage("核验 V3 归档和冻结开发评分")
        worker, panel, scores = _inputs(data, ctx.run_id)
        result = evaluate(worker, panel, scores, params, stage)
        if _request(params) != request or result["start"] != data["start"] or result["end"] != data["end"]:
            raise ValueError("复验期间研究来源、代码或开发日期变化。")
        result.update(
            run_id=ctx.run_id,
            source_run=request["source_run"],
            score_run=request["score_run"],
            package_id=request["package_id"],
            policy=request["policy"],
            run=ctx.to_dict(),
        )
        summary = root / "reports/summary.json"
        write_json(summary, result)
        receipt = {
            "run_id": ctx.run_id,
            "status": "completed",
            "config_hash": ctx.config_hash,
            "summary_sha256": inputs.sha(summary),
            "source_run": request["source_run"],
            "mode": params["mode"],
            "signal": result["selected"]["signal"],
            "delta": result["delta"],
        }
        for rel, digest in result["files"].items():
            v2_center._verified(root, rel, digest)
        write_json(root / "status.json", receipt)
        write_json(HOME / "history" / f"{ctx.run_id}.json", receipt)
        return ctx.run_id
    except Exception as error:
        write_json(root / "status.json", {"run_id": ctx.run_id, "status": "failed", "reason": str(error)})
        raise


def _result(run_id):
    if not isinstance(run_id, str) or not latent_api.ID.fullmatch(run_id) or "-adaptive-lab-" not in run_id:
        raise ValueError("无效的实验编号。")
    root, meta, status = portal._receipt(run_id, TASK)
    if status != latent_api._read(HOME / "history" / f"{run_id}.json"):
        raise ValueError("实验索引与已完成回执不一致。")
    request = meta["config"]["request"]
    result = latent_api._read(v2_center._verified(root, "reports/summary.json", status["summary_sha256"]))
    if (
        result["run_id"] != run_id
        or result["params"] != request["params"]
        or status["config_hash"] != meta["config_hash"]
        or meta["data_version"] != stable_hash(request)
        or any(result[k] != request[k] for k in ("source_run", "score_run", "policy", "package_id"))
        or result["publication_allowed"] is not False
        or result["development_only"] is not True
    ):
        raise ValueError("实验回执与来源不一致。")
    paths = {"reports/selection.json"}
    for arm in ("base", "candidate"):
        for cost in study.COSTS:
            paths.update(f"backtests/{study.VALID}/{arm}/{cost}/{key}.parquet" for key in TABLES)
    if result["mode"] == "search":
        for arm in ("base", *(r["id"] for r in result["trials"])):
            paths.update(f"backtests/{study.TRAIN}/{arm}/double/{key}.parquet" for key in TABLES)
    files = result.pop("files")
    if paths != set(files):
        raise ValueError("实验账本清单不完整。")
    for rel, digest in files.items():
        v2_center._verified(root, rel, digest)
    result.pop("run")
    return result


def overview(run_id=None, *, read_only=False):
    """Read the queue and verified results. No GET can create a run, repair data or start a worker."""
    job = latent_api._read(QUEUE)
    state = research_queue.status(QUEUE, job)
    busy = state["state"] in {"starting", "running", "stalled"}
    recent = sorted((HOME / "history").glob("*.json"), reverse=True)[:50]
    history = []
    for path in recent:
        item = latent_api._read(path)
        if (
            item["run_id"] != path.stem
            or item["status"] != "completed"
            or latent_api._read(latent_api._run_folder(path.stem) / "status.json") != item
        ):
            raise ValueError("历史实验索引损坏。")
        history.append({k: item[k] for k in ("run_id", "mode", "signal", "source_run", "delta")})
    info = {"research_only": True, "can_run": not busy and not read_only, "history": history, "result": None}
    if not run_id and busy:
        detail = job["attempts"][job["key"]].get("stage")
        return dict(info, status="running", message=state["message"] or detail or "实验正在启动")
    if not run_id and state["state"] in ("failed", "retrying", "interrupted"):
        return dict(info, status="failed", message="上次实验未完成，可检查输入后重新提交。")
    if not run_id and not history:
        return dict(info, status="idle", message="尚无自定义实验。")
    result = _result(run_id or history[0]["run_id"])
    return info | {"status": "ready", "result": result, "message": "仅为开发折研究，未参与正式账户或独立观察。"}


def dispatch(body):
    request = _request(body)
    key = stable_hash(request)
    HOME.mkdir(exist_ok=True, parents=True)
    with research_queue.dispatch(QUEUE) as previous:
        if previous is None:
            raise RuntimeError("已有自定义实验正在运行。")
        job = {"key": key, "request": request, "attempts": {key: {}}}
        research_queue.launch(QUEUE, job, MODULE, "--job")


def worker(ticket):
    with research_queue.claim(QUEUE, ticket) as (job, save):
        if stable_hash(job["request"]) != job["key"]:
            raise ValueError("实验请求与调度票据不符。")

        def update(message):
            job["attempts"][job["key"]]["stage"] = message
            save()

        job["result"] = {"run_id": run(job["request"], update)}


def handle_get(handler, query):
    """GET /api/adaptive/lab with an optional immutable lab run_id."""
    try:
        params = parse_qs(query, keep_blank_values=True, strict_parsing=True)
        if params and (set(params) != {"run_id"} or len(params["run_id"]) != 1 or not params["run_id"][0]):
            raise ValueError("仅接受一个实验编号。")
        result = overview(params.get("run_id", [None])[0], read_only=handler.server.release.get("read_only", True))
        handler._json(200, result)
    except ValueError as exc:
        handler._json(400, {"status": "failed", "message": str(exc)})
    except (KeyError, TypeError, OSError, latent_api.RouteError):
        LOG.exception("Cannot read V3 lab receipt")
        handler._json(503, {"status": "failed", "message": "实验记录未通过核验。"})


def _strict_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("参数名不能重复。")
    return obj


def handle_post(handler):
    """Queue a new isolated run only when the local client and production release match."""
    release = handler.server.release
    if release.get("read_only", True) or release.get("role") != "production":
        return handler._json(403, {"message": "预览页面不能提交自定义实验。"})
    if not release.get("release_id") or handler.headers.get("X-KHQuant-Release") != release["release_id"]:
        return handler._json(409, {"message": "当前工作台已更新，请刷新页面。"})
    try:
        size = int(handler.headers.get("Content-Length", 0))
        if not 0 < size <= 4096 or handler.headers.get_content_type() != "application/json":
            raise ValueError("仅接受不超过 4KB 的 JSON 参数。")
        body = json.loads(handler.rfile.read(size).decode("utf-8"), object_pairs_hook=_strict_object)
        dispatch(body)
        handler._json(202, {"status": "running", "message": "已提交独立实验。"})
    except (ValueError, RecursionError) as exc:
        handler._json(400, {"message": str(exc)})
    except RuntimeError as exc:
        handler._json(409, {"message": str(exc)})
    except (OSError, TypeError, KeyError, latent_api.RouteError):
        LOG.exception("Cannot submit V3 lab run")
        handler._json(503, {"message": "实验提交失败，请核对本地研究来源。"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    worker(parser.parse_args().job)
