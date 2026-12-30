"""One recoverable research job per published package. No lifecycle publication rights."""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from urllib.parse import parse_qs

from my_strategy.core.run_context import stable_hash
from my_strategy.model_registry import strategy_lifecycle
from my_strategy.model_registry.registry import read_only_registry
from . import (expert_joint_evolution as evolution, expert_replay, latent_api,
               ml_experiment as experiment, research_queue, rotation_control)
from .evidence_build import _lock
from .runner import write_json

QUEUE = experiment.HOME / "queue.json"
SETTINGS = experiment.HOME / "settings.json"


def _active():
    with read_only_registry():
        account = rotation_control._latest()
        if not account:
            return None
        model = strategy_lifecycle.resolve("production") or {}
    if (not account.get("model_id") or not account.get("package_id")
            or account["package_id"] != model.get("package_id")
            or account.get("lifecycle_revision") != model.get("revision")
            or model.get("kind") != "expert_full_rag"):
        return None
    return {k:account[k] for k in ("model_id", "package_id")}


def _automatic():
    return not SETTINGS.exists() or latent_api._read(SETTINGS).get("enabled") is True


def _request(model):
    return dict(**model, implementation=stable_hash(experiment.implementation()))


def _history(root, report, symbol):
    """Read only the last development sessions. Leave score gaps at missing stock dates."""
    import pandas as pd
    relative = "signals/hedge.parquet"
    path = expert_replay._file(root, relative)
    if expert_replay._sha(path) != report["evidence"][relative]:
        raise ValueError("专家权重轨迹未通过核验。")
    trace = pd.read_parquet(path).set_index("date").tail(60)
    if (trace.empty or not trace.index.is_monotonic_increasing or not trace.index.is_unique
            or trace.index[-1] != pd.Timestamp(report["end"])):
        raise ValueError("专家权重轨迹时点无效。")
    if symbol:
        scores = expert_replay._file(root, "signals/ml_rank.parquet")
        if expert_replay._sha(scores) != report["score_sha256"]:
            raise ValueError("多周期评分轨迹未通过核验。")
        trace = pd.read_parquet(scores, columns=["date", "rank5", "rank14"],
                                filters=[("date", ">=", trace.index[0]), ("stock", "=", symbol)]
                                ).set_index("date").reindex(trace.index)
    return [{"date":str(day.date()), **{k:None if pd.isna(v) else float(v)
             for k,v in row.items() if k != "updates"}} for day,row in trace.iterrows()]


def _verified(model, symbol=None, *, details=False):
    receipt = latent_api._read(experiment.address(**model))
    if not receipt:
        return None
    root = latent_api._run_folder(receipt["run_id"])
    summary = expert_replay._file(root, "reports/summary.json")
    if (receipt.get("status") != "completed" or receipt != latent_api._read(root / "status.json")
            or expert_replay._sha(summary) != receipt["report_sha256"]):
        raise ValueError("研究摘要校验失败。")
    report = latent_api._read(summary)
    if (any(report[k] != v for k,v in model.items()) or report["run_id"] != receipt["run_id"]
            or report["research_only"] is not True or report["code"] != experiment.implementation()):
        raise ValueError("研究结果与当前版本不一致。")
    report["stock"] = None
    if symbol:
        relative = "reports/ml_stocks.json"
        path = expert_replay._file(root, relative)
        if expert_replay._sha(path) != report["evidence"][relative]:
            raise ValueError("个股研究文件校验失败。")
        stock = latent_api._read(path).get(symbol)
        if stock and (stock["date"] != report["end"] or stock["symbol"] != symbol):
            raise ValueError("研究评分日期或股票不匹配。")
        if stock and report.get("score_sha256"):
            stock["history"] = _history(root, report, symbol)
        report["stock"] = stock
    if details and "hedge" in report:
        report["hedge"]["history"] = _history(root, report, None)
    for key in ("code", "evidence"):
        report.pop(key)
    return report


def overview(symbol=None, *, read_only=False, details=False):
    """A GET can never launch, resume or publish an experiment."""
    if symbol is not None and not re.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)", symbol):
        raise ValueError("请使用完整股票代码。")
    info = dict(automatic=_automatic(), can_configure=not read_only, research_only=True, can_run=False)
    model = _active()
    if not model:
        return dict(info, status="blocked", message="等待收盘账户和正式策略包核对一致。")
    info.update(model)
    job = latent_api._read(QUEUE)
    state = research_queue.status(QUEUE, job)
    own = job.get("request") == _request(model)
    busy = state["state"] in ("starting", "running", "stalled")
    info.update(can_run=not read_only and not busy)
    if busy and not own:
        return dict(info, status="blocked", message="上一个版本的研究仍在收尾。")
    if own:
        info.update(attempt=state["attempt"])
        progress = job["attempts"][job["key"]]
        if state["state"] in ("interrupted", "retrying", "stalled", "failed", "starting", "running"):
            message = state["message"]
            if state["state"] == "retrying":
                message += " 正在等待限次重试。"
            return dict(info, status=state["state"] if busy and state["state"] != "stalled" else "failed",
                        run_id=progress.get("run_id"), stage=progress.get("stage"), message=message)
    try:
        report = _verified(model, symbol, details=details)
    except (OSError, KeyError, TypeError, ValueError, latent_api.RouteError):
        return dict(info, status="unverified", message="研究版本或文件未通过校验，请重新运行。")
    if not report:
        return dict(info, status="pending", message="尚无此版本的研究回执。")
    return {**report, **info, "status":"ready"}


def dispatch(*, manual=False):
    settings = evolution._state()
    if not manual and (not _automatic() or not all(settings.get(k) for k in
                       ("enabled", "training_enabled", "rag_round_enabled"))):
        return False
    if evolution._alive(settings):
        if manual:
            raise RuntimeError("正式策略正在训练或换版，请稍后重试。")
        return False
    model = _active()
    if not model:
        if manual:
            raise RuntimeError("请等待正式策略与收盘账户一致。")
        return False
    request = _request(model)
    key = stable_hash(request)
    experiment.HOME.mkdir(exist_ok=True, parents=True)
    with research_queue.dispatch(QUEUE) as old:
        if old is None:
            if manual:
                raise RuntimeError("已有机器学习研究正在运行。")
            return False
        if not manual:
            try:
                if _verified(model):
                    return False
            except (ValueError, KeyError, OSError, TypeError, latent_api.RouteError):
                logging.warning("当前研究回执失效，等待该版本的限次复验。")
        last = old.get("attempts", {}).get(key, {})
        if not manual and (last.get("attempt", 0) >= research_queue.MAX_ATTEMPTS
                           or last.get("retry_at", 0) > time.time()):
            return False
        # Explicit reruns get a fresh context. An interrupted automatic retry resumes verified stages.
        entry = {} if manual else dict(last)
        if old.get("state") == "completed":
            entry = {"attempt":entry.get("attempt", 0)}
        job = dict(key=key, request=request, attempts={key:entry})
        research_queue.launch(QUEUE, job, __name__, "--job")
        return True


def recover():
    # Only a verified account for the most recent market receipt may start background work.
    # A user can still replay the currently published frozen package while a close is pending.
    if not _automatic():
        return
    target = evolution._ready_target(evolution._latest_update())
    if target and rotation_control._latest().get("as_of") == target:
        dispatch()


def worker(ticket: str):
    with research_queue.claim(QUEUE, ticket) as (job, save):
        request = job["request"]
        model = _active()
        if not model or request != _request(model) or stable_hash(request) != job["key"]:
            raise RuntimeError("当前模型、研究实现或任务标识发生变化。")
        checkpoint = job["attempts"][job["key"]]
        result = experiment.run(expected=model, checkpoint=checkpoint, save=save)
        job["result"] = {"run_id":result["run_id"], "winner":result["winner"]}


def handle_get(handler, query):
    try:
        params = parse_qs(query, keep_blank_values=True, strict_parsing=True)
        details = params == {"details":["1"]}
        if params and not details and (set(params) != {"symbol"} or len(params["symbol"]) != 1):
            raise ValueError("查询仅支持单个股票代码或研究详情。")
        symbol = params.get("symbol", [None])[0]
        handler._json(200, overview(symbol, read_only=handler.server.release.get("read_only", False), details=details))
    except ValueError as exc:
        handler._json(400, {"message":str(exc)})
    except (KeyError, OSError, TypeError, RuntimeError, latent_api.RouteError):
        logging.exception("ML evolution overview failed")
        handler._json(503, {"message":"研究状态暂时无法核验。"})


def handle_post(handler):
    if handler.headers.get("X-KHQuant-Release") != handler.server.release["release_id"]:
        return handler._json(409, {"message":"工作台已换版，请刷新。"})
    try:
        size = int(handler.headers.get("Content-Length", 0))
        if not 0 < size <= 1024 or handler.headers.get_content_type() != "application/json":
            raise ValueError("请提交 1KB 以内的 JSON。")
        body = json.loads(handler.rfile.read(size).decode("utf-8"))
        if body == {"action":"run"}:
            dispatch(manual=True)
            return handler._json(202, {"status":"starting"})
        if (not isinstance(body, dict) or set(body) != {"action", "enabled"}
                or body["action"] != "auto" or type(body["enabled"]) is not bool):
            raise ValueError("仅支持启动研究或切换自动研究。")
        experiment.HOME.mkdir(exist_ok=True, parents=True)
        with _lock(experiment.HOME / "settings.lock"):
            from . import adaptive_settings
            adaptive_settings.preserve_initial()
            write_json(SETTINGS, dict(enabled=body["enabled"], updated_at=time.time()))
        handler._json(200, {"automatic":body["enabled"]})
    except ValueError as exc:
        handler._json(400, {"message":str(exc)})
    except RuntimeError as exc:
        handler._json(409, {"message":str(exc)})
    except (OSError, KeyError, TypeError, latent_api.RouteError):
        logging.exception("ML evolution dispatch failed")
        handler._json(503, {"message":"研究设置或任务暂时不可用。"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    from my_strategy.cli import require_legacy_command

    require_legacy_command()
    worker(args.job)
