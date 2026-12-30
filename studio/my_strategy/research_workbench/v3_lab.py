"""Manual experiments on sealed native V3 development scores only. Never update an account or registry."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from my_strategy.core.paths import ARTIFACT_ROOT
from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant.evaluation import paired_block_interval
from my_strategy.validation.leakage import validate_feature_columns_no_lookahead

from . import adaptive_lab as lab
from . import latent_api, research_queue, v3_runtime
from . import v3_engine as engine
from . import v3_native as native
from .runner import write_json

HOME = ARTIFACT_ROOT / "v3_lab"
QUEUE = HOME / "queue.json"
TASK = "v3-lab"
MODULE = "my_strategy.research_workbench.v3_lab"
MAX_TRIALS = 8
NAMES = native.fusion.NAMES
EQUAL = {k: 1 / 3 if k in native.fusion.EXPERTS else 0.0 for k in NAMES}
DEFAULTS = lab.DEFAULTS | {"signal": "fixed", "weights": EQUAL, "trials": 4}
SIGNALS = {"fixed": "自定义权重", **native.LABELS}
FLAGS = {"research_only": True, "development_only": True, "publication_allowed": False, "forward": False}
DATES = (native.data.DEV_START, native.data.VALID_START, native.data.DEV_END)
BASE = {**lab.DEFAULTS, "signal": engine.CONTROL}
SUMMARY = {"summary": "reports/summary.json"}


def parse(body: dict) -> dict:
    """Validate a V3-only recipe; use unit fractions for all limits and weights."""
    if not isinstance(body, dict) or set(body) - DEFAULTS.keys() - {"native_run"}:
        raise ValueError("实验只接受 V3 参数。")
    signal = body.get("signal", "fixed")
    if not isinstance(signal, str) or signal not in SIGNALS:
        raise ValueError("只允许原生 V3 信号或自定义权重。")
    if signal != "fixed" and "weights" in body:
        raise ValueError("原生评分不可改写权重。")
    recipe = {k: v for k, v in body.items() if k != "native_run"}
    recipe.setdefault("sizing", engine.METHODS.get(signal, "equal"))
    # Reuse only fixed-recipe validation. Never resolve historical aliases or dynamic recipes.
    parsed = lab.parse(DEFAULTS | recipe | {"signal": "fixed"})
    if parsed["trials"] > MAX_TRIALS:
        raise ValueError(f"实验最多允许 {MAX_TRIALS} 组。")
    if signal != "fixed":
        parsed.pop("weights")
        parsed["signal"] = signal
    return parsed


def _recipes(params):
    if params["signal"] == "fixed":
        return lab._recipes(params)
    # Pin the chosen native column, varying only allocation and rebalancing parameters.
    items = lab._recipes(params | {"signal": "fixed", "weights": {"knn": 1.0}})
    for proposal in items:
        proposal.pop("weights")
        proposal["signal"] = params["signal"]
    return items


def _request(body):
    params = parse(body)
    source = body["native_run"] if "native_run" in body else v3_runtime.read_report()["native_run"]
    if not isinstance(source, str) or not latent_api.ID.fullmatch(source) or "-v3-native-" not in source:
        raise ValueError("仅接受封存的 V3 原生评分运行编号。")
    summary, paths = native._verify(source)
    if (
        tuple(summary[k] for k in ("start", "validation_start", "end")) != DATES
        or tuple(NAMES) != lab.fusion.NAMES
        or lab.study.COSTS != engine.COSTS
    ):
        raise ValueError("开发时点、评分字段或费用口径不符。")
    return {
        "params": params,
        "native_run": source,
        "policy": summary["policy"],
        "model_id": summary["model_id"],
        "native_receipt": native.data.sha(latent_api._run_folder(source) / "status.json"),
        "dates": list(DATES),
        "seed": lab.SEED,
        "control": engine.CONTROL,
        "costs": engine.COSTS,
        "strategy_id": engine.strategy_id(),
        "code": {
            p.name: stable_hash(p.read_text(encoding="utf-8-sig"))
            for p in [
                Path(__file__),
                Path(lab.__file__),
                Path(engine.ml_evaluation.__file__),
                Path(engine.allocation_study.__file__),
            ]
        },
    }, paths


def _alignment(panel, frame, sessions, fold):
    fields = [*native.fusion.SOURCES, *native.fusion.CONFIDENCE, "risk"]
    if not validate_feature_columns_no_lookahead(fields)["ok"]:
        raise ValueError("实验评分含有未来字段。")
    rag = panel.rag.notna()
    if (
        not panel.fold.eq(fold).all()
        or panel.duplicated(engine.KEYS).any()
        or not panel.train_end.lt(panel.date).all()
        or not panel.loc[rag, "rag_latest_label_end"].lt(panel.loc[rag, "date"]).all()
        or not pd.DatetimeIndex(panel.date.unique()).equals(sessions)
        or not panel.risk.between(0, 1).all()
        or panel.groupby("date").risk.nunique().ne(1).any()
    ):
        raise ValueError("实验样本重复、日期不一致或训练与检索时点不合规。")
    values = panel[native.fusion.SOURCES].to_numpy(dtype=float)
    quality = panel[native.fusion.CONFIDENCE].to_numpy(dtype=float)
    if any((x < 0).any() or (x > 1).any() for x in (values, quality)):
        raise ValueError("分值或置信度越界。")
    loc = pd.MultiIndex.from_frame(frame[engine.KEYS]).get_indexer(
        pd.MultiIndex.from_frame(panel[engine.KEYS])
    )
    if (loc < 0).any():
        raise ValueError("实验分数未对齐成交行情。")
    valid = np.isfinite(values)
    valid[:, :3] &= quality > 0
    confidence = panel[native.fusion.CONFIDENCE].where(valid[:, :3]).mean(axis=1)
    return (
        {"loc": loc, "values": np.nan_to_num(values), "valid": valid},
        panel[engine.KEYS]
        .assign(confidence=confidence)
        .pivot(index="date", columns="stock", values="confidence"),
        panel.drop_duplicates("date").set_index("date").risk,
    )


def _inputs(ctx, paths, fold):
    if fold not in {engine.DEV, engine.VALID}:
        raise ValueError("实验只能回放两个开发折。")
    start, op, stop = (DATES[0], "<", DATES[1]) if fold == engine.DEV else (DATES[1], "<=", DATES[2])
    window = [("date", ">=", pd.Timestamp(start)), ("date", op, pd.Timestamp(stop))]
    dates = pd.read_parquet(paths["benchmark"], columns=["date"], filters=window)
    sessions = pd.DatetimeIndex(dates.date).sort_values()
    if (
        len(sessions) <= 30
        or sessions[0] != pd.Timestamp(start)
        or sessions.has_duplicates
        or (fold == engine.VALID and sessions[-1] != pd.Timestamp(stop))
    ):
        raise ValueError("实验交易日区间不完整。")
    tape = engine._inputs(paths, sessions, fold)
    fields = engine.KEYS + [
        "fold",
        "train_end",
        "rag_latest_label_end",
        "risk",
        *native.fusion.SOURCES,
        *native.fusion.CONFIDENCE,
    ]
    panel = pd.read_parquet(paths["scores"], columns=fields, filters=window)
    data, confidence, risk = _alignment(panel, tape["frame"], sessions, fold)
    aligned = {
        fold: data | {"signals": tape["scores"]},
        "confidence": confidence,
        "risk": risk,
        "returns": tape["returns"],
    }
    replay = SimpleNamespace(
        run_id=ctx.run_id, cash=engine.CASH, cost=engine.ex.StudyCostModel(), evidence=tape["evidence"]
    )
    packet = SimpleNamespace(**tape, regime=tape["state"])
    tapes = {fold: (packet, tape["scores"][engine.CONTROL], tape["cache"])}
    worker = (replay, tapes, {"selected": {"portfolio": asdict(engine.STRATEGY)}}, ctx.run_dir())
    return worker, aligned


def _replay(pair, fold, params, name, cost, files):
    # "control" is a native recipe. The legacy "base" branch and its external anchor are never used.
    stats, days = lab._replay(*pair, fold, params, name, cost, files)
    method = params["sizing"]
    if method != "equal" and not stats["sizing"].get(method):
        stats["valid"] = False
    return stats, days


def _select(ctx, paths, params, files, progress):
    proposals = _recipes(params)
    trials, selected, base = [], params, None
    if params["mode"] == "search":
        progress("第一开发折 · 三专家等权对照")
        pair = _inputs(ctx, paths, engine.DEV)
        base, _ = _replay(pair, engine.DEV, BASE, "control", "double", files)
        if not base["valid"]:
            raise ValueError("第一折对照未通过成交核验。")
        for i, p in enumerate(proposals, 1):
            progress(f"第一开发折 · 比较 {i}/{len(proposals)}")
            label = f"trial{i:02d}"
            stats, _ = _replay(pair, engine.DEV, p, label, "double", files)
            delta = stats["net_return"] - base["net_return"]
            score = engine.ml_evaluation._relative_score(stats, base, delta)
            trials.append({"id": label, "params": p, "score": score, "delta": delta, **stats})
        valid = [r for r in trials if r["valid"]]
        if not valid:
            raise ValueError("第一折没有能通过成交和仓位检查的实验。")
        selected = max(valid, key=lambda r: r["score"])["params"]
    frozen = {
        "selected": selected,
        "trials": trials,
        "search_baseline": base,
        "search_fold": engine.DEV if trials else None,
        "evaluation_fold": engine.VALID,
        "search_rule": "第一折双倍成本相对 V3-04 综合分，第二折仅验证" if trials else None,
    }
    path = ctx.run_dir() / "reports/selection.json"
    write_json(path, frozen)
    files["reports/selection.json"] = native.data.sha(path)
    return frozen


def _evaluate(ctx, paths, params, progress):
    files = {}
    frozen = _select(ctx, paths, params, files, progress)
    progress("第二开发折 · 载入行情和冻结评分")
    pair = _inputs(ctx, paths, engine.VALID)
    result, curves = {}, {}
    for key, p in (("control", BASE), ("candidate", frozen["selected"])):
        label = "baseline" if key == "control" else key
        result[label] = {}
        for cost, multiplier in engine.COSTS.items():
            progress(
                f"第二开发折 · {'V3-04 对照' if key == 'control' else '自定义组合'} · 费用 {multiplier:g} 倍"
            )
            stats, days = _replay(pair, engine.VALID, p, key, cost, files)
            result[label][cost] = stats
            if cost == "double":
                curves[label] = days
    a, b = result["candidate"]["double"], result["baseline"]["double"]
    rows = [r for branch in result.values() for r in branch.values()]
    interval = paired_block_interval(
        [(curves["candidate"].net_return, curves["baseline"].net_return)],
        seed=lab.SEED,
        block_size=max(engine.PERIOD, frozen["selected"]["period"]),
    )
    reasons = [
        message
        for issue, message in [
            (any(not r["valid"] for r in rows), "存在未知成交状态、无成交或仓位法未生效"),
            (any(r["stale"] or r["warning_fills"] for r in rows), "存在陈旧估值或风险警示边界成交"),
            (a["missing_scores"], "部分股票缺分，按可评分范围回放"),
            (a["signature"] == b["signature"], "与 V3-04 成交路径相同"),
            (a["net_return"] <= b["net_return"], "双倍成本未优于 V3-04"),
            (a["drawdown"] < b["drawdown"], "最大回撤扩大"),
            (
                any(
                    result["candidate"][k]["net_return"] < result["baseline"][k]["net_return"]
                    for k in ("normal", "stress")
                ),
                "常规或三倍成本落后",
            ),
            (interval["ci95_low"] <= 0, "配对区间下限未高于零"),
        ]
        if issue
    ]
    equity = pd.DataFrame(
        {("base" if k == "baseline" else k): (1 + d.net_return).cumprod() for k, d in curves.items()}
    )
    equity["benchmark"] = (1 + curves["baseline"].baseline).cumprod()
    return {
        **FLAGS,
        **result,
        **frozen,
        "params": params,
        "mode": params["mode"],
        "control": engine.CONTROL,
        "start": DATES[1],
        "end": DATES[2],
        "sessions": len(equity),
        "delta": a["net_return"] - b["net_return"],
        "ci95_low": interval["ci95_low"],
        "ci95_high": interval["ci95_high"],
        "interval": interval,
        "reasons": reasons,
        "equity": equity.reset_index().to_dict("records"),
        "files": files,
    }


def _verify_files(root, result):
    required = {"reports/selection.json"}
    scenarios = [(engine.VALID, k, cost) for k in ("control", "candidate") for cost in engine.COSTS]
    if result["mode"] == "search":
        n = result["params"]["trials"]
        if type(n) is not int or not 2 <= n <= MAX_TRIALS or len(result["trials"]) != n:
            raise ValueError("实验搜索记录不完整。")
        scenarios += [
            (engine.DEV, k, "double") for k in ("control", *(f"trial{i:02d}" for i in range(1, n + 1)))
        ]
    required.update(
        f"backtests/{fold}/{arm}/{cost}/{key}.parquet" for fold, arm, cost in scenarios for key in lab.TABLES
    )
    if required != set(result["files"]):
        raise ValueError("实验账本清单不完整。")
    for rel, digest in result["files"].items():
        engine.v2_center._verified(root, rel, digest)


def run(body: dict, progress=print, *, expected=None) -> str:
    """Run a pinned recipe, writing only separate experiment artifacts and its history receipt."""
    request, paths = _request(body)
    if expected is not None and request != expected:
        raise ValueError("实验排队后原生评分、配方或算法发生变化。")
    params, source = request["params"], request["native_run"]
    config = {"request": request, **FLAGS}
    ctx = create_run_context(
        task=TASK, as_of_date=DATES[2], config=config, data_version=stable_hash(request), seed=lab.SEED
    )
    root = ctx.run_dir()
    try:
        progress("核验原生开发折及实验参数")
        result = _evaluate(ctx, paths, params, progress)
        if _request(params | {"native_run": source})[0] != request:
            raise ValueError("验证期间原生评分或实验算法发生变化。")
        _verify_files(root, result)
        result.update(
            run_id=ctx.run_id, native_run=source, policy=request["policy"], model_id=request["model_id"]
        )
        path = root / SUMMARY["summary"]
        write_json(path, result)
        receipt = {
            "run_id": ctx.run_id,
            "status": "completed",
            "config_hash": ctx.config_hash,
            "files": {"summary": native.data.sha(path)},
            "native_run": source,
            "mode": params["mode"],
            "signal": params["signal"],
            "delta": result["delta"],
            **FLAGS,
        }
        write_json(root / "status.json", receipt)
        write_json(HOME / "history" / f"{ctx.run_id}.json", receipt)
        return ctx.run_id
    except Exception as exc:
        write_json(
            root / "status.json", {"run_id": ctx.run_id, "status": "failed", "reason": str(exc), **FLAGS}
        )
        raise


def _result(run_id):
    receipt, paths, config = native.training.verify(run_id, TASK, SUMMARY)
    request = config["request"]
    result = latent_api._read(paths["summary"])
    if (
        receipt != latent_api._read(HOME / "history" / f"{run_id}.json")
        or result["run_id"] != run_id
        or any(result.get(k) is not v or config.get(k) is not v for k, v in FLAGS.items())
        or any(result[k] != request[k] for k in ("native_run", "policy", "model_id", "params"))
        or result["control"] != engine.CONTROL
        or result["evaluation_fold"] != engine.VALID
        or result["start"] != DATES[1]
        or result["end"] != DATES[2]
        or request["native_receipt"]
        != native.data.sha(latent_api._run_folder(request["native_run"]) / "status.json")
    ):
        raise ValueError("实验身份、检验窗口或原生评分版本不符。")
    _verify_files(latent_api._run_folder(run_id), result)
    result.pop("files")
    return result


def overview(run_id=None, *, read_only=False) -> dict:
    """Read a verified historical result or current queue state; never start workers from GET."""
    job = latent_api._read(QUEUE)
    state = research_queue.status(QUEUE, job)
    busy = state["state"] in {"starting", "running", "stalled"}
    source = v3_runtime.read_report()["native_run"] if (v3_runtime.HOME / "current.json").is_file() else None
    history = []
    for path in sorted((HOME / "history").glob("*.json"), reverse=True)[:50]:
        item = latent_api._read(path)
        if (
            not latent_api.ID.fullmatch(path.stem)
            or "-v3-lab-" not in path.stem
            or item["run_id"] != path.stem
            or item["status"] != "completed"
            or item != latent_api._read(latent_api._run_folder(path.stem) / "status.json")
            or any(item.get(k) is not v for k, v in FLAGS.items())
        ):
            raise ValueError("实验历史索引异常。")
        history.append({k: item[k] for k in ("run_id", "mode", "signal", "native_run", "delta")})
    info = {
        **FLAGS,
        "can_run": bool(source and not busy and not read_only),
        "history": history,
        "result": None,
        "native_run": source,
        "defaults": DEFAULTS,
        "signals": SIGNALS,
        "weights": NAMES,
        "sizing": lab.sizing.METHODS,
        "limits": lab.LIMITS,
        "max_trials": MAX_TRIALS,
        "control": engine.CONTROL,
    }
    if run_id is None and busy:
        detail = job["attempts"][job["key"]].get("stage")
        return dict(info, status="running", message=state["message"] or detail or "正在载入实验")
    if run_id is None and state["state"] in ("failed", "retrying", "interrupted"):
        return dict(info, status="failed", message="上次实验未完成，请核对参数与运行日志。")
    if run_id is None and not history:
        return dict(info, status="idle", message="暂无自定义实验。")
    result = _result(history[0]["run_id"] if run_id is None else run_id)
    return dict(info, status="completed", result=result, message="开发期回放，仅供研究。")


def dispatch(body: dict) -> dict:
    """Queue one frozen native experiment after the caller has checked writable mode and release ID."""
    request, _ = _request(body)
    key = stable_hash(request)
    HOME.mkdir(parents=True, exist_ok=True)
    with research_queue.dispatch(QUEUE) as old:
        if old is None:
            raise RuntimeError("已有独立实验正在运行。")
        job = {"key": key, "request": request, "attempts": {key: {}}}
        research_queue.launch(QUEUE, job, MODULE, "--job")
    return {"status": "starting", "native_run": request["native_run"], "key": key, **FLAGS}


def worker(ticket):
    with research_queue.claim(QUEUE, ticket) as (job, save):
        request = job["request"]
        if stable_hash(request) != job["key"]:
            raise ValueError("实验参数与票据不符。")

        def update(message):
            job["attempts"][job["key"]]["stage"] = message
            save()

        body = request["params"] | {"native_run": request["native_run"]}
        job["result"] = {"run_id": run(body, update, expected=request)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    worker(parser.parse_args().job)
