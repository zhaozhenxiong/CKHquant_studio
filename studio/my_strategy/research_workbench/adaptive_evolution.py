"""V3 close-by-close research. Published artifacts have no strategy-alias write path."""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path
from urllib.parse import parse_qs

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash

from . import (
    adaptive_diagnostics,
    adaptive_forward,
    adaptive_observations,
    adaptive_scores,
    adaptive_settings,
    adaptive_study,
    latent_api,
    research_queue,
    rotation_control,
    v2_center,
)
from . import (
    adaptive_inputs as inputs,
)
from . import (
    expert_joint_evolution as evolution,
)
from .evidence_build import _lock
from .runner import write_json

HOME = inputs.HOME
QUEUE = HOME / "queue.json"
INDEX = HOME / "current.json"
LOG = logging.getLogger(__name__)
MODULE = "my_strategy.research_workbench.adaptive_evolution"
KEYS = inputs.KEYS
FILES = ("summary.json", "stocks.json", "diagnostics.json")


def request_for(source):
    code = adaptive_study.code() | {
        p.name: inputs.sha(p)
        for p in (
            Path(__file__),
            Path(adaptive_diagnostics.__file__),
            Path(adaptive_forward.__file__),
            Path(adaptive_observations.__file__),
        )
    }
    return {
        "source": source,
        "policy": adaptive_scores.policy_id(source),
        "implementation": stable_hash(code),
        "evidence": adaptive_study.execution.execution_evidence_identity(),
    }


def _close(paths, day):
    filt = [("date", "=", pd.Timestamp(day))]
    panel = pd.read_parquet(paths["signals/panel.parquet"], filters=filt)
    scores = pd.read_parquet(paths["signals/scores.parquet"], filters=filt)
    if (
        not len(panel)
        or not panel.fold.eq("live").all()
        or panel.duplicated(KEYS).any()
        or not panel[KEYS].equals(scores[KEYS])
        or not np.allclose(panel.base, scores.A0)
    ):
        raise ValueError("收盘研究评分与对应面板不一致。")
    adaptive_scores.verify_weights(panel, scores)
    names = [*adaptive_scores.fusion.NAMES, "base"]
    weights = scores[adaptive_scores.WEIGHTS].set_axis(names, axis=1)
    values = panel[[*adaptive_scores.fusion.SOURCES, "base"]].set_axis(names, axis=1)
    stocks = panel[
        [
            "stock",
            "base",
            "knn_confidence",
            "multi_confidence",
            "knn_distance",
            "knn_neighbors",
            "rag_neighbors",
            "rag_mean_similarity",
        ]
    ].copy()
    stocks["date"] = day
    stocks["rag_case_ids"] = panel.rag_case_ids.map(
        lambda x: x.split("|")[:10] if isinstance(x, str) and x else []
    )
    stocks["score"] = scores.A18
    stocks["rank"] = scores.A18.rank(ascending=False, method="min").astype(int)
    stocks["scores"] = values.replace({np.nan: None}).to_dict("records")
    stocks["weights"] = weights.to_dict("records")
    top = set(stocks.nlargest(20, "score").stock)
    overlap = len(top.intersection(stocks.nlargest(20, "base").stock))
    observation = panel[KEYS + ["base"]].join(scores[["A18", *adaptive_observations.ADDITIONAL]])
    return (
        stocks.sort_values(["rank", "stock"]).replace({np.nan: None}).to_dict("records"),
        overlap,
        observation,
    )


def _diagnose(paths, candidates, end):
    filt = [("date", "<=", pd.Timestamp(end))]
    panel = pd.read_parquet(
        paths["signals/panel.parquet"],
        filters=filt,
        columns=KEYS
        + ["state", "fold", "industry", "y5", "end5", "y14", "end14", *adaptive_diagnostics.SOURCES],
    )
    scores = pd.read_parquet(paths["signals/scores.parquet"], columns=KEYS + candidates, filters=filt)
    if not panel[KEYS].equals(scores[KEYS]):
        raise ValueError("诊断候选与开发股票日错位。")
    result = adaptive_diagnostics.analyze(panel, scores[candidates])
    # This comparator is trained once on fold 1. Its warm-up copy of A0 has no predictive interpretation.
    result["folds"]["oos_1"]["signals"].pop("LightGBM", None)
    for signal in result["folds"]["oos_1"]["signals"].values():
        signal["correlation"].pop("LightGBM", None)
    return result


def run(request, progress=print):
    """Run, verify and publish a research-only summary for the active closing account."""
    source = request["source"]
    if request_for(inputs.binding()) != request:
        raise ValueError("收盘研究版本不一致。")
    ctx = create_run_context(
        task="adaptive-evolution",
        as_of_date=source["as_of"],
        seed=42,
        config={"request": request, "research_only": True},
        data_version=stable_hash(request),
    )
    root = ctx.run_dir()
    print(ctx.run_id, flush=True)

    def status(message):
        write_json(root / "status.json", {"status": "running", "stage": message, "run_id": ctx.run_id})
        progress(message)

    try:
        status("核验冻结来源，计算实际收盘的专家、市场与八类因子")
        receipt = adaptive_scores.generate(source)
        if receipt["policy"] != request["policy"]:
            raise ValueError("冻结配方发生变化。")
        paths = adaptive_scores.load(receipt)
        trace = latent_api._read(paths["reports/trajectory.json"])
        status("核验开发折与三档费用账本")
        result = adaptive_study.run(source, receipt, status)
        status("核算日截面 IC、行业暴露、相关性及因子消融")
        diagnostics = _diagnose(paths, trace["candidates"], result["end"])
        write_json(root / "reports/diagnostics.json", diagnostics)
        stocks, overlap, observation = _close(paths, source["as_of"])
        write_json(root / "reports/stocks.json", {"run_id": ctx.run_id, "stocks": stocks})
        metrics = {}
        for k in adaptive_scores.fusion.FACTORS:
            horizon = diagnostics["folds"]["oos_2"]["signals"]["f_" + k]["horizons"]
            metrics[k] = {h: dict(v, days=v["ic_days"]) for h, v in horizon.items()}
        status("核验独立收盘采集时限与版本")
        if request_for(inputs.binding()) != request:
            raise ValueError("研究期间正式版本或行情已变更。")
        observations = adaptive_observations.observe(
            ctx, source, observation, policy=receipt["policy"], period=result["period"]
        )
        meta = latent_api._read(latent_api._run_folder(receipt["run_id"]) / "metadata.json")
        history = [{k: v for k, v in row.items() if k != "feedback"} for row in trace["history"]]
        if history[-1]["date"] != source["as_of"] or not history[-1]["fold"] == "live":
            raise ValueError("末日专家轨迹与当前收盘不符。")
        report = {k: v for k, v in result.items() if k not in ("files", "run_id")}
        report.update(
            request=request,
            run_id=ctx.run_id,
            study_run=result["run_id"],
            score_run=receipt["run_id"],
            model_id=source["model_id"],
            package_id=source["package_id"],
            as_of=source["as_of"],
            params=meta["config"]["source"]["params"],
            metrics=metrics,
            history=history,
            forward=observations["A18"],
            observations=observations,
            coverage=trace["coverage"],
            overlap=overlap,
            score_receipt=stable_hash(receipt),
            study_digest=inputs.sha(latent_api._run_folder(result["run_id"]) / "reports/summary.json"),
        )
        write_json(root / "reports/summary.json", report)
        index = {
            "status": "completed",
            "run_id": ctx.run_id,
            "key": stable_hash(request),
            "files": {name: inputs.sha(root / "reports" / name) for name in FILES},
        }
        with _lock(HOME / "publish.lock"):
            if request_for(inputs.binding()) != request:
                raise ValueError("发布前数据版本变化。")
            write_json(root / "status.json", index)
            write_json(INDEX, index)
        return report
    except Exception as exc:
        write_json(root / "status.json", {"status": "failed", "run_id": ctx.run_id, "reason": str(exc)})
        raise


def _read_result(index, request, symbol=None):
    root = latent_api._run_folder(index["run_id"])
    if (
        index.get("status") != "completed"
        or index.get("key") != stable_hash(request)
        or index != latent_api._read(root / "status.json")
        or set(index["files"]) != set(FILES)
    ):
        raise ValueError("研究回执与当前版本不匹配。")
    files = {k: v2_center._verified(root, "reports/" + k, v) for k, v in index["files"].items()}
    data = latent_api._read(files["summary.json"])
    stocks = latent_api._read(files["stocks.json"])
    if (
        data["request"] != request
        or not data["research_only"]
        or data["run_id"] != index["run_id"]
        or any(data[k] != request["source"][k] for k in ("as_of", "model_id", "package_id"))
        or not data["history"]
        or data["history"][-1]["fold"] != "live"
        or data["history"][-1]["date"] != request["source"]["as_of"]
        or stocks["run_id"] != data["run_id"]
        or not stocks["stocks"]
        or len({s["stock"] for s in stocks["stocks"]}) != len(stocks["stocks"])
        or len(stocks["stocks"]) != data["coverage"]["live"]
        or any(s["date"] != data["as_of"] for s in stocks["stocks"])
    ):
        raise ValueError("评分日期或收盘证据不匹配。")
    study = latent_api._run_folder(data["study_run"])
    v2_center._verified(study, "reports/summary.json", data["study_digest"])
    scores = latent_api._run_folder(data["score_run"])
    if stable_hash(latent_api._read(scores / "status.json")) != data["score_receipt"]:
        raise ValueError("评分来源已变化。")
    data.pop("request")
    data["stocks"] = [s for s in stocks["stocks"] if not symbol or s["stock"] == symbol]
    return dict(data, status="ready", message="独立研究，未变更正式账户。")


def overview(symbol=None, *, read_only=False):
    if symbol is not None and not re.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)", symbol):
        raise ValueError("请提供完整股票代码。")
    info = {"research_only": True, "can_run": not read_only, "settings": adaptive_settings.public(read_only)}
    job = latent_api._read(QUEUE)
    state = research_queue.status(QUEUE, job)
    if state["state"] in ("starting", "running", "stalled"):
        entry = job["attempts"][job["key"]]
        return dict(
            info,
            status="running",
            can_run=False,
            message=entry.get("stage") or state["message"] or "正在启动研究",
        )
    try:
        request = request_for(inputs.binding())
        if job.get("request") == request and state["state"] in ("failed", "interrupted", "retrying"):
            return dict(info, status="failed", message=state["message"])
        index = latent_api._read(INDEX)
        if not index:
            return dict(info, status="missing", message="尚无 V3 收盘研究。")
        if index.get("key") != stable_hash(request):
            return dict(info, status="stale", message="上一次研究不属于当前配方、实现或收盘日。")
        return _read_result(index, request, symbol) | info
    except (ValueError, KeyError, TypeError, OSError, latent_api.RouteError):
        LOG.warning("V3 research evidence unavailable", exc_info=True)
        return dict(info, status="stale", message="当前收盘来源或研究文件未通过一致性校验。")


def dispatch(*, manual=False):
    """Daily deduplication uses both the model signature and the verified close, not just a model id."""
    settings = evolution._state()
    if not manual and (
        not adaptive_settings.automatic() or not all(settings.get(k) is True for k in adaptive_settings.FLAGS)
    ):
        return False
    if evolution._alive(settings):
        if manual:
            raise RuntimeError("正式模型正在重训或切换，请稍候。")
        return False
    request = request_for(inputs.binding())
    key = stable_hash(request)
    HOME.mkdir(parents=True, exist_ok=True)
    with research_queue.dispatch(QUEUE) as previous:
        if previous is None:
            if manual:
                raise RuntimeError("已有自适应研究正在运行。")
            return False
        entry = previous.get("attempts", {}).get(key, {})
        if not manual:
            if latent_api._read(INDEX).get("key") == key:
                return False
            if (
                entry.get("attempt", 0) >= research_queue.MAX_ATTEMPTS
                or entry.get("retry_at", 0) > time.time()
            ):
                return False
        job = {"key": key, "request": request, "attempts": {key: {} if manual else dict(entry)}}
        research_queue.launch(QUEUE, job, MODULE, "--job")
    return True


def recover():
    if not adaptive_settings.automatic():
        return
    target = evolution._ready_target(evolution._latest_update())
    if not target or rotation_control._latest().get("as_of") != target:
        return
    try:
        dispatch()
    except (ValueError, KeyError, latent_api.RouteError):
        LOG.info("自适应研究等待同版本收盘和 V2 增量。", exc_info=True)


def worker(ticket):
    with research_queue.claim(QUEUE, ticket) as (job, save):
        if stable_hash(job["request"]) != job["key"]:
            raise ValueError("自适应研究任务身份错误。")

        def update(message):
            job["attempts"][job["key"]]["stage"] = message
            save()
            print(message, flush=True)

        result = run(job["request"], update)
        job["result"] = {"run_id": result["run_id"], "winner": result["winner"]}


def handle_get(handler, query):
    try:
        params = parse_qs(query, keep_blank_values=True, strict_parsing=True)
        if params and (set(params) != {"stock"} or len(params["stock"]) != 1):
            raise ValueError("仅接受一个股票代码。")
        result = overview(
            params.get("stock", [None])[0], read_only=handler.server.release.get("read_only", False)
        )
        handler._json(200, result)
    except ValueError as exc:
        handler._json(400, {"message": str(exc)})


def handle_post(handler):
    if handler.server.release.get("read_only"):
        return handler._json(403, {"message": "只读预览无法发起研究。"})
    if handler.headers.get("X-KHQuant-Release") != handler.server.release["release_id"]:
        return handler._json(409, {"message": "请刷新工作台后提交。"})
    try:
        size = int(handler.headers.get("Content-Length", 0))
        if not 0 < size <= 1024 or handler.headers.get_content_type() != "application/json":
            raise ValueError("仅接受小于 1KB 的 JSON。")
        if json.loads(handler.rfile.read(size).decode("utf-8")) != {}:
            raise ValueError("该入口只接受空对象，不能变更策略、成本或发布设置。")
        dispatch(manual=True)
        handler._json(202, {"status": "running", "message": "自适应研究已提交。"})
    except ValueError as exc:
        handler._json(400, {"message": str(exc)})
    except RuntimeError as exc:
        handler._json(409, {"message": str(exc)})
    except (KeyError, OSError, TypeError, latent_api.RouteError):
        LOG.exception("Cannot start adaptive research")
        handler._json(503, {"message": "收盘研究所需证据不完整。"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", help="Single-use worker ticket")
    parser.add_argument("--run", action="store_true", help="Submit a local research-only job")
    args = parser.parse_args()
    from my_strategy.cli import require_legacy_command

    require_legacy_command()
    if args.job and not args.run:
        worker(args.job)
    elif args.run and not args.job:
        dispatch(manual=True)
    else:
        parser.error("Specify exactly one of --run or --job.")
