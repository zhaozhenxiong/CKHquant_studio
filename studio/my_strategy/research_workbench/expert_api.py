"""Local job and result routes for the integrated expert research workflow."""

from __future__ import annotations

import argparse
import copy
from contextlib import closing
from dataclasses import asdict
from datetime import date
from decimal import Decimal, InvalidOperation
import json
from math import prod
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from threading import Thread
from urllib.parse import parse_qs, urlencode

from my_strategy.core.paths import ARTIFACT_RUNS_ROOT, PROJECT_ROOT
from my_strategy.core.run_context import make_run_id, stable_hash
from my_strategy.model_registry.expert_release import chart_release, source_strategy as current_strategy, record_candidate
from my_strategy.model_registry.expert_tuned_fallback import COMPARISON as FALLBACK_COMPARISON
from my_strategy.model_registry.registry import DEFAULT_REGISTRY_PATH
from my_strategy.research_workbench import expert_trend_training, latent_api
from my_strategy.research_workbench.expert_blend_policy import (
    BASELINE_KNN_WEIGHT_PCT, BLEND_WEIGHT, BLEND_WEIGHT_DEFAULT_TRIALS, BLEND_WEIGHT_RANGE,
)
from my_strategy.research_workbench.expert_static_name_filter import MODE as STATIC_NAME_FILTER
from my_strategy.research_workbench.runner import write_json

RUNS = ARTIFACT_RUNS_ROOT
JOBS = RUNS.parent / "expert_workbench_jobs"
RESEARCH_REPORT = "reports/expert_research.json"
REPLAY_REPORT = "reports/expert_stock_replay.json"
BAYESIAN_REPORT = "reports/expert_bayesian_study.json"
RAG_PANEL_LINK = "reports/expert_full_rag_link.json"
JOINT_SEARCH = "joint"
JOINT_MAX_TRIALS = 120
JOINT_MAX_SYMBOLS = 1000
JOINT_SCOPE_FIELDS = ("start", "end", "pool", "symbols", "research_only")
_JOB_REPORTS = {"research": ("runs", RESEARCH_REPORT, "研究结果已就绪。"),
                "replay": ("replays", REPLAY_REPORT, "回测结果已就绪。"),
                "rag-replay": ("backtest-runs", "reports/production_rag_replay.json", "RAG 策略回测结果已就绪。"),
                "bayesian": ("bayesian", BAYESIAN_REPORT, "优化结果已封存。"),
                "rag-panel": ("rag-panels", "reports/expert_full_rag_panel.json", "全量 RAG 分数已封存。"),
                "trend-ablation": ("trend-comparison", "reports/expert_trend_ablation.json", "四组对照已封存。")}
RouteError = latent_api.RouteError
PRESET = {"id": "frozen_120", "label": "120 股冻结样本", "start": "2025-03-03", "end": "2026-07-28"}
STUDY_FIELDS = {"preset", "start", "end", "pool", "boards", "symbols", "stock_cap", "seed", "commission_bps", "snapshot_id",
                "universe_policy", "sector_view", "sector_provider", "rebalance_days", "top_n", "max_weight", "max_industry_weight",
                "knn_device", "knn_query_chunk"} | expert_trend_training.TREND_FIELDS
STRATEGY_BOUNDS = {"rebalance_days": (1, 30, int), "top_n": (1, 100, int),
                   "max_weight": (0.01, 1.0, float), "max_industry_weight": (0.01, 1.0, float)}
WORKBENCH_FULL_STUDY_START = "2024-10-01"
STUDY_PORTFOLIO_DEFAULTS = {"rebalance_days": 5, "top_n": 10, "max_weight": 0.10, "max_industry_weight": 0.35}
TREND_PORTFOLIO_DEFAULTS = {"rebalance_days": 10, "top_n": 5, "max_weight": 0.15, "max_industry_weight": 0.15}
EXPERIMENT_SCHEMA = 4
REPLAY_FIELDS = {"release_id", "symbol", "start", "end", "cost", "sector_provider"}
ACCOUNT_SETTINGS = {"start", "end", "cost", "initial_cash", "commission_bps", "slippage_bps", "sector_provider", "static_name_filter", "supertrend_filter"}
STOCK_CODE = re.compile(r"\d{6}\.(SH|SZ|BJ)")
RESEARCH_ARMS = {"domestic_gpu", "fusion", "online_knn_volume_trend", "knn60_multimodal40"}
ACTIVE = {"queued", "running"}
_RAG_LEDGER_VIEWS = {"activity", "holdings", "ledger"}


def _folder(run_id: str) -> Path:
    if not latent_api.ID.fullmatch(run_id):
        raise RouteError(400, "invalid_id", "运行编号无效。")
    return latent_api._safe(RUNS, RUNS / run_id)


def _job_file(job_id: str) -> Path:
    if not latent_api.ID.fullmatch(job_id):
        raise RouteError(400, "invalid_id", "任务编号无效。")
    return latent_api._safe(JOBS, JOBS / f"{job_id}.json")


def _save_job(job: dict) -> None:
    write_json(_job_file(job["job_id"]), job)


def _job_progress(value, state: str, *, preserve_counts: bool = False) -> dict | None:
    if state == "completed" and not preserve_counts:
        return {"completed": 1, "total": 1, "percent": 100.0}
    if not isinstance(value, dict):
        return None
    percent = value.get("percent")
    if type(percent) not in (int, float) or not 0 <= percent <= 100:
        percent = None
    completed, total = value.get("completed"), value.get("total")
    valid_counts = type(completed) is int and type(total) is int and 0 <= completed <= total and total > 0
    if not valid_counts:
        completed = total = None
    if percent is None and valid_counts:
        percent = 100.0 * completed / total
    if percent is None:
        return None
    return {"completed": completed, "total": total, "percent": float(percent)}


def _status(job: dict) -> dict:
    state = job["status"]
    kind = job["kind"]
    route, report, ready = _JOB_REPORTS[kind]
    folder = _folder(job["run_id"])
    progress = latent_api._read(folder / "status.json")
    phase = progress.get("phase") or state
    message = progress.get("message") or job["message"]
    if state in ACTIVE and (not job.get("process_token") or latent_api._process_token(job["pid"]) != job["process_token"]):
        state = "completed" if (folder / report).is_file() and progress.get("status") == "completed" else "failed"
        if kind == "research" and job["spec"].get("rag_index_revision") and not (folder / RAG_PANEL_LINK).is_file():
            state = "failed"
        if kind == "bayesian" and progress.get("status") == "paused":
            state = phase = "paused"
        if state == "failed":
            phase = "failed"
            message = progress.get("error") or "任务已结束，未生成可用结果。"
    if (state == "completed" and kind == "bayesian" and job["spec"].get("search_kind") == JOINT_SEARCH
            and not (job["spec"].get("trend") or job["spec"].get("rag_panel_run_id"))
            and not (folder / FALLBACK_COMPARISON).is_file()):
        state = "failed"
        progress["error"] = "联合试验结果已封存，生产比较未完成。恢复任务可继续比较。"
    registration = progress.get("phase") in {"register_package", "lifecycle_registration"}
    receipt = {}
    if (state == "failed" and progress.get("status") == "completed" and progress.get("report_sha256")
            and kind in {"research", "bayesian"}):
        # A retry can finish the receipt and lose power before the job index is updated.
        registration = True
    if state == "completed" and kind in {"research", "bayesian"} and job.get("spec", {}).get("lifecycle_required"):
        receipt = latent_api._read(folder / "reports/report.package.json")
        if (receipt.get("run_id") != job["run_id"] or receipt.get("kind", kind) != kind
                or receipt.get("status") not in {"registered", "legacy_unmanaged"}):
            state = "failed"
            registration = True
            progress["error"] = "训练结果已封存，完整策略包登记尚未完成。请恢复登记任务。"
    if state in {"completed", "failed"}:
        phase = state
        message = (progress.get("error") or job["message"] or progress.get("message")) if state == "failed" else ready
    result = {key: job[key] for key in ("job_id", "run_id", "kind", "created_at")} | {
        "status": state, "phase": phase, "message": message,
        "progress": _job_progress(progress.get("progress"), state, preserve_counts=kind in {"bayesian", "trend-ablation"}),
        "reused_predictions_from": job.get("reuse_run_id"),
        "status_url": f"/api/expert/jobs/{job['job_id']}", "result_url": f"/api/expert/{route}/{job['run_id']}",
    }
    if (registration and state == "failed" and kind in {"research", "bayesian"}
            and (folder / report).is_file()):
        result.update(phase="lifecycle_registration", registration_retryable=True,
                      message=progress.get("error") or "计算已完成，结果已封存。仅需重试登记。")
    elif state == "completed" and receipt.get("status") == "registered":
        result.update(registration_status="registered", message="结果已封存，候选策略包已登记。")
    if kind == "research" and _is_trend_study(job):
        result["trend_training"] = True
    if kind == "rag-replay":
        settings = job["spec"]["settings"]
        result.update(model_id=settings["model_id"], settings=settings)
    if kind == "bayesian":
        spec = job["spec"]
        search_kind = spec.get("search_kind", "portfolio")
        fields = ("source_run_id", "trials", "seed")
        if spec.get("rag_panel_run_id"):
            fields += ("rag_panel_run_id", "blend_study_run_id")
        settings = {"search_kind": search_kind}
        if search_kind == JOINT_SEARCH or spec.get("trend"):
            fields += tuple(key for key in JOINT_SCOPE_FIELDS if key in spec)
        if spec.get("trend"):
            settings["trend"] = copy.deepcopy(spec["trend"])
        if search_kind == JOINT_SEARCH or (spec.get("rag_panel_run_id") and search_kind == "portfolio"):
            from .expert_bayesian_joint_study import DEFAULT_POSITION_CAPS

            saved_limits = (spec.get("input_identity") or {}).get("position_caps", spec.get("position_caps", DEFAULT_POSITION_CAPS))
            settings["position_caps"] = copy.deepcopy(saved_limits)
        result.update(search_kind=search_kind, settings=settings | {key: spec.get(key) for key in fields},
                      pause_requested=(folder / "bayesian_pause.json").is_file() and state in ACTIVE,
                      leader=progress.get("leader"))
    if job["kind"] == "replay":
        spec = job.get("spec")
        spec = spec if isinstance(spec, dict) else {}
        release = spec.get("release")
        approval = release.get("status") if isinstance(release, dict) else None
        source_run_id, model_version = spec.get("source_run_id"), spec.get("model_version")
        result["replay_source"] = {
            "source_run_id": source_run_id if isinstance(source_run_id, str) and latent_api.ID.fullmatch(source_run_id) else None,
            "model_version": model_version if isinstance(model_version, str) and re.fullmatch(r"[0-9a-f]{64}", model_version) else None,
            "approval": approval if approval in ("approved", "candidate", "research_only", "production_fallback") else None,
        }
        if re.fullmatch(r"[0-9a-f]{64}", str(spec.get("package_id", ""))):
            result["replay_source"]["package_id"] = spec["package_id"]
        if spec.get("scope") == "single_stock":
            symbol, start, end, cost = (spec.get(key) for key in ("symbol", "start", "end", "cost"))
            if (isinstance(symbol, str) and STOCK_CODE.fullmatch(symbol) and cost in ("normal", "double")
                    and all(isinstance(day, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", day) for day in (start, end))):
                result["replay_request"] = {"scope": "single_stock", "symbol": symbol, "start": start, "end": end, "cost": cost}
    return result


def _jobs() -> list[dict]:
    jobs = []
    for file in JOBS.glob("*.json"):
        if not latent_api.ID.fullmatch(file.stem):
            continue
        job = latent_api._read(_job_file(file.stem))
        if job.get("job_id") == file.stem and job.get("kind") in _JOB_REPORTS:
            jobs.append(job)
    return sorted(jobs, key=lambda item: item["created_at"], reverse=True)


def _market_entry(run_id: str, created_at: str, report: dict, origin: str) -> dict:
    coverage, source = report.get("coverage", {}), report.get("source", {})
    window = report.get("window", {})
    requested_start = coverage.get("requested_start") or source.get("start") or window.get("start")
    requested_end = coverage.get("requested_end") or source.get("end") or window.get("end")
    return {
        "run_id": run_id, "created_at": created_at, "origin": origin,
        "start": requested_start, "end": None,
        "requested_start": requested_start, "requested_end": requested_end,
        "actual_start": None, "actual_end": None,
        "model_version": source.get("model_version") or source.get("model_id"),
        "portfolio": source.get("selection_policy"),
        "cost": source.get("cost"), "sector_status": (report.get("sector_resonance") or {}).get("status", "unavailable"),
    }


def _market_runs(options: dict | None = None) -> dict:
    from . import expert_replay_archive, expert_replay_window
    from . import production_backtest_run

    options = options or {}
    try:
        page, page_size = int(options.get("page", 1)), int(options.get("page_size", 30))
        if set(options) - {"page", "page_size"} or page < 1 or not 1 <= page_size <= 100:
            raise ValueError("Invalid catalog page")
    except (TypeError, ValueError) as error:
        raise RouteError(400, "invalid_market_catalog", "市场档案页码或每页数量不合法。") from error

    runs, known, reports = [], set(), {}
    for job in _jobs():
        if job["kind"] == "rag-replay" and _status(job)["status"] == "completed":
            _, report = production_backtest_run.result(job["run_id"])
            runs.append({"run_id": job["run_id"], "created_at": job["created_at"], "origin": "ui",
                         "kind": "rag-replay", "start": report["start"], "end": report["end"],
                         "requested_start": report["requested_start"], "requested_end": report["requested_end"],
                         "actual_start": report["start"], "actual_end": report["end"], "cost": report["cost"],
                         "model_id": report["model_id"], "model_version": report.get("model_version"),
                         "package_id": report.get("package_id"), "label": report.get("label"),
                         "sector_status": "unavailable"})
            known.add(job["run_id"])
            continue
        if job["kind"] != "replay" or _status(job)["status"] != "completed":
            continue
        folder, report = _result(job["run_id"], "replays")
        if "full_pool" not in report.get("accounts", {}) or (report.get("source") or {}).get("plan_next"):
            continue
        runs.append(_market_entry(job["run_id"], job["created_at"], report, "ui"))
        known.add(job["run_id"])
        reports[job["run_id"]] = (folder, report)
    for folder in RUNS.iterdir() if RUNS.is_dir() else ():
        if folder.name in known or not latent_api.ID.fullmatch(folder.name) or not folder.is_dir():
            continue
        try:
            status = latent_api._read(folder / "status.json")
            if status.get("status") == "completed" and (folder / production_backtest_run.REPORT).is_file():
                _, rag = production_backtest_run.result(folder.name)
                runs.append({"run_id": folder.name, "created_at": status.get("created_at") or folder.name,
                             "origin": "cli", "kind": "rag-replay", "start": rag["start"], "end": rag["end"],
                             "actual_start": rag["start"], "actual_end": rag["end"],
                             "requested_start": rag["requested_start"], "requested_end": rag["requested_end"],
                             "cost": rag["cost"], "model_id": rag["model_id"], "model_version": rag.get("model_version"),
                             "package_id": rag.get("package_id"), "label": rag.get("label"), "sector_status": "unavailable"})
                continue
            report = latent_api._read(folder / REPLAY_REPORT)
        except (OSError, ValueError, KeyError, TypeError, RouteError):
            continue
        if status.get("status") != "completed" or report.get("run", {}).get("run_id") != folder.name:
            continue
        if not isinstance(report.get("sector_resonance"), dict) and not (
            report.get("mode") == expert_replay_archive.CLI_MODE and expert_replay_archive.completed(folder, report)
        ):
            continue
        created_at = report["run"].get("created_at") or ""
        runs.append(_market_entry(folder.name, created_at, report, "cli"))
        reports[folder.name] = (folder, report)
    runs.sort(key=lambda item: (item["created_at"], item["run_id"]), reverse=True)
    total = len(runs)
    pages = max(1, (total + page_size - 1) // page_size)
    page = min(page, pages)
    result = runs[(page - 1) * page_size:page * page_size]
    for entry in result:
        if entry.get("kind") == "rag-replay":
            continue
        try:
            window = expert_replay_window.resolve(*reports[entry["run_id"]])
        except (OSError, ValueError, KeyError, TypeError, RouteError):
            continue
        entry.update(actual_start=window.start, actual_end=window.end, end=window.end)
    return {"runs": result, "pagination": {"page": page, "pages": pages, "total": total, "page_size": page_size}}


def _finish(process: subprocess.Popen, job: dict) -> None:
    code = process.wait()
    _, report, ready_message = _JOB_REPORTS[job["kind"]]
    folder = _folder(job["run_id"])
    if job["kind"] == "bayesian":
        with latent_api._submission():
            latest = latent_api._read(_job_file(job["job_id"]))
            if (latest.get("pid"), latest.get("process_token")) != (job.get("pid"), job.get("process_token")):
                return
            state = latent_api._read(folder / "status.json")
            if code == 0 and state.get("status") == "paused":
                _save_job(job | {"status": "paused", "message": "优化已暂停，已完成的试验已保存。"})
                return
            complete = code == 0 and (folder / report).is_file() and state.get("status") == "completed"
            _save_job(job | {"status": "completed" if complete else "failed",
                             "message": ready_message if complete else f"任务退出码 {code}，请查看运行日志。"})
        return
    complete = code == 0 and (folder / report).is_file()
    if job["kind"] == "trend-ablation":
        complete = complete and latent_api._read(folder / "status.json").get("status") == "completed"
    if job["kind"] == "research" and job["spec"].get("rag_index_revision"):
        complete = complete and (folder / RAG_PANEL_LINK).is_file()
    _save_job(job | {"status": "completed" if complete else "failed",
                     "message": ready_message if complete else f"任务退出码 {code}，请查看运行日志。"})


def _submit(kind: str, spec: dict, identity: dict, as_of: str) -> dict:
    if kind in {"research", "bayesian"}:
        from my_strategy.model_registry.strategy_lifecycle import resolve

        spec = {**spec, "lifecycle_required": resolve("production") is not None}
    key = stable_hash({"kind": kind, "identity": identity})
    with latent_api._submission():
        running = 0
        reuse_run_id = None
        for previous in _jobs():
            if previous["kind"] != kind or (kind == "bayesian" and not _bayesian_job_visible(previous)):
                continue
            prior = _status(previous)
            cached_states = {*ACTIVE, "completed", "paused", "failed"} if kind == "bayesian" else {*ACTIVE, "completed"}
            if previous["key"] == key and (prior["status"] in cached_states or prior.get("registration_retryable")):
                if kind == "replay" and spec.get("scope") == "single_stock" and prior["status"] == "completed":
                    _, result = _result(prior["run_id"], "replays")
                    prediction = (result.get("chart") or {}).get("research", {}).get("prediction", {})
                    if prediction.get("status") not in {"pass", "fail"}:
                        continue
                return prior | {"cached": True}
            running += prior["status"] in ACTIVE
            reusable_failure = (kind == "research" and prior["status"] == "failed"
                                and (_folder(previous["run_id"]) / RESEARCH_REPORT).is_file())
            if (kind == "research" and reuse_run_id is None
                    and (prior["status"] == "completed" or reusable_failure)
                    and spec.get("prediction_key") and previous["spec"].get("prediction_key") == spec["prediction_key"]):
                reuse_run_id = previous["run_id"]
        if running >= (2 if kind == "replay" else 1):
            raise RouteError(409, "job_in_progress", "已有同类任务运行中，请稍后重试。")
        run_id = make_run_id(f"expert-{kind}", as_of)
        JOBS.mkdir(parents=True, exist_ok=True)
        job = {"job_id": run_id, "run_id": run_id, "kind": kind, "key": key, "spec": spec, "reuse_run_id": reuse_run_id,
               "status": "queued", "message": "正在启动任务。", "created_at": latent_api._timestamp()}
        return _launch(job) | {"cached": False}


def _launch(job: dict, *, resume: bool = False) -> dict:
    run_id = job["run_id"]
    _save_job(job)
    try:
        if resume:
            progress_path = _folder(run_id) / "status.json"
            previous = latent_api._read(progress_path)
            write_json(progress_path, {key: previous[key] for key in ("progress", "leader") if key in previous}
                       | {"run_id": run_id, "status": "running", "phase": "verify_inputs", "message": job["message"]})
        with (JOBS / f"{run_id}.log").open("ab" if resume else "xb") as log:
            child = subprocess.Popen(
                [sys.executable, "-B", "-m", __name__, "--worker", run_id], cwd=PROJECT_ROOT,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
    except OSError as error:
        _save_job(job | {"status": "failed", "message": "研究进程未能启动。"})
        raise RouteError(503, "worker_unavailable", "研究进程未能启动。") from error
    job.update(status="running", pid=child.pid, process_token=latent_api._process_token(child.pid))
    _save_job(job)
    Thread(target=_finish, args=(child, job), daemon=True).start()
    return _status(job)


def _json_body(handler, *, limit: int) -> dict:
    try:
        size = int(handler.headers.get("Content-Length", "0"))
        if not 0 < size <= limit or handler.headers.get_content_type() != "application/json":
            raise ValueError("Invalid body size or content type")
        body = json.loads(handler.rfile.read(size))
        if not isinstance(body, dict):
            raise ValueError("Expected JSON object")
        return body
    except (ValueError, TypeError) as error:
        raise RouteError(400, "invalid_request", "请求字段或 JSON 格式无效。") from error


def _body(handler, fields: set[str]) -> dict:
    body = _json_body(handler, limit=4096)
    if set(body) != fields or not all(isinstance(value, str) for value in body.values()):
        raise RouteError(400, "invalid_request", "请求字段无效。")
    return body


def _bayesian_job(run_id: str) -> dict:
    job = latent_api._read(_job_file(run_id))
    if (job.get("job_id") != run_id or job.get("run_id") != run_id or job.get("kind") != "bayesian"
            or not _bayesian_job_visible(job)):
        raise RouteError(404, "unknown_optimization", "没有此贝叶斯优化任务。")
    return job


def _bayesian_job_visible(job: dict) -> bool:
    spec = job.get("spec", {})
    return (spec.get("search_kind") != JOINT_SEARCH and not spec.get("trend") and "registry_context" not in spec
            or spec.get("registry_context") == _registry_context())


def _registry_context() -> str:
    return stable_hash(str(DEFAULT_REGISTRY_PATH.resolve()))


def _bayesian_search_kind(value: object) -> str:
    if not isinstance(value, str) or value not in ("portfolio", BLEND_WEIGHT, JOINT_SEARCH):
        raise RouteError(400, "invalid_optimization", "请选择联合优化、组合参数或混合权重试验。")
    return value


def _bayesian_engine(search_kind: str, *, trend: bool = False):
    if trend:
        from . import expert_trend_search

        return expert_trend_search
    if search_kind == JOINT_SEARCH:
        from . import expert_bayesian_joint_study

        return expert_bayesian_joint_study
    if search_kind == BLEND_WEIGHT:
        from . import expert_bayesian_blend_study

        return expert_bayesian_blend_study
    from . import expert_bayesian_study

    return expert_bayesian_study


def _bayesian_overview(search_kind: str = "portfolio") -> dict:
    if search_kind == JOINT_SEARCH:
        return _joint_bayesian_overview()
    from my_strategy.model_registry import expert_fallback

    from .expert_bayesian_gpu import report_path
    from .expert_bayesian_study import SEARCH_SPACE

    active = current_strategy()
    source_id = active.get("source_run_id")
    supported = active.get("status") in {"approved", "production_fallback"} and active.get("arm") == "knn60_multimodal40"
    study = latent_api._read(_folder(source_id) / "config/study.json") if supported and source_id else {}
    reference = expert_fallback.active_hybrid_fallback() if active.get("production_source") == "tuned_hybrid" else active
    keys = ("rebalance_days", "top_n", "max_weight", "max_industry_weight")
    weight_search = search_kind == BLEND_WEIGHT
    available = all(key in study.get("portfolio", {}) for key in keys)
    production_baseline = None
    if available and weight_search:
        reference = reference or {}
        manifest = reference.get("fallback_manifest_sha256") or reference.get("manifest_sha256")
        available = (reference.get("portfolio") == study["portfolio"] and bool(reference.get("model_id"))
                     and isinstance(manifest, str) and bool(re.fullmatch(r"[0-9a-f]{64}", manifest)))
        if available:
            production_baseline = {"model_id": reference["model_id"], "status": reference["status"],
                                   "manifest_sha256": manifest}
    gpu = {}
    gpu_issue = None
    if available:
        try:
            gpu = latent_api._read(report_path(source_id))
        except (OSError, ValueError):
            gpu_issue = "CUDA 基准报告暂不可读。"
    if gpu.get("schema") != "khquant_bayesian_gpu_v1" or gpu.get("source_run_id") != source_id:
        if gpu:
            gpu_issue = "CUDA 基准报告与当前来源无法核对。"
        gpu = {}
    latest = next((job for job in _jobs() if job["kind"] == "bayesian"
                   and not job["spec"].get("rag_panel_run_id")
                   and job["spec"].get("search_kind", "portfolio") == search_kind and _bayesian_job_visible(job)), None)
    portfolio = {key: study["portfolio"][key] for key in keys} if available else {}
    return {
        "search_kind": search_kind,
        "available": available,
        "reason": None if available else "当前没有可核验的完整混合策略生产基线。",
        "source_run_id": source_id if available else None,
        "model_as_of": active.get("as_of") if available else None,
        "active_tuned_run_id": active.get("study_run_id"),
        "baseline": {"knn_weight_pct": BASELINE_KNN_WEIGHT_PCT} if available and weight_search else portfolio,
        "fixed_portfolio": portfolio if weight_search else None,
        "production_baseline": production_baseline,
        "query_chunk": study.get("knn", {}).get("query_chunk"),
        "gpu_profile": gpu or None,
        "gpu_profile_issue": gpu_issue,
        "search_space": {"knn_weight_pct": BLEND_WEIGHT_RANGE} if weight_search else SEARCH_SPACE,
        "defaults": {"trials": BLEND_WEIGHT_DEFAULT_TRIALS if weight_search else 48, "seed": 42,
                     "max_trials": len(BLEND_WEIGHT_RANGE) if weight_search else 48},
        "latest_job": _status(latest) if latest else None,
    }


def _joint_bayesian_overview() -> dict:
    from my_strategy.model_registry import expert_fallback

    from .expert_bayesian_joint_study import position_cap_space
    from .expert_joint_evolution import latest_evidence_day

    active = current_strategy()
    supported = active.get("status") == "production_fallback" and active.get("arm") == "knn60_multimodal40"
    portfolio = active.get("portfolio") or {}
    keys = ("rebalance_days", "top_n", "max_weight", "max_industry_weight")
    reference = None
    if supported and active.get("source_run_id") and active.get("release_id") and all(key in portfolio for key in keys):
        reference = expert_fallback.active_hybrid_fallback() if active.get("production_source") == "tuned_hybrid" else active
    reason = ("手动试验的旧版混合基线未启用。收盘自动进化使用独立的策略包。"
              if active.get("production_source") == "strategy_dependency" else "当前没有可核验的混合策略生产基线。")
    start = end = None
    if reference and reference.get("source_run_id") == active["source_run_id"]:
        start = reference.get("analysis_start")
        end = latest_evidence_day(reference)
        reason = "还没有可用于联合比较的评分与行情证据。"
    available = bool(start and end and start <= end)
    latest = next((job for job in _jobs() if job["kind"] == "bayesian"
                   and not job["spec"].get("rag_panel_run_id")
                   and job["spec"].get("search_kind") == JOINT_SEARCH and _bayesian_job_visible(job)), None)
    weight = (active.get("blend_policy") or {}).get("knn_weight_pct", BASELINE_KNN_WEIGHT_PCT)
    position_caps, search_space = position_cap_space(None)
    return {
        "search_kind": JOINT_SEARCH,
        "available": available,
        "reason": None if available else reason,
        "source_run_id": active.get("source_run_id") if available else None,
        "model_as_of": active.get("as_of") if available else None,
        "latest_scoreable_date": end,
        "date_limits": {"min": start, "max": end},
        "max_symbols": JOINT_MAX_SYMBOLS,
        "active_tuned_run_id": active.get("study_run_id"),
        "baseline": {"knn_weight_pct": weight, **{key: portfolio[key] for key in keys}} if available else {},
        "production_baseline": active if available else None,
        "search_space": search_space,
        "defaults": {"trials": 48, "seed": 42, "max_trials": JOINT_MAX_TRIALS,
                     "start": start, "end": end, "pool": "full", "position_caps": position_caps},
        "latest_job": _status(latest) if latest else None,
    }


def _trend_optimization_limits(source: dict) -> dict:
    versions = (source.get("production_baseline") or {}).get("model_versions", [])
    development = [row for row in versions if row.get("fold") in {"oos_1", "oos_2", "oos_3"}]
    if not development:
        return {"min": None, "max": None}
    return {"min": min(row["valid_from"] for row in development),
            "max": max(row["valid_through"] for row in development)}


def _trend_optimization_view(search_kind: str, legacy: dict) -> dict:
    from .expert_historical_manifest import MANIFEST

    source = legacy if search_kind == JOINT_SEARCH else _joint_bayesian_overview()
    limits = _trend_optimization_limits(source)
    candidates = []
    single_runs = {job["run_id"] for job in _jobs() if job["kind"] == "research" and _is_trend_study(job)
                   and _status(job)["status"] == "completed"}
    joint_fits = {path.name for path in RUNS.glob("*-expert-trend-fit-*")
                  if latent_api.ID.fullmatch(path.name) and latent_api._worker_status(path.name).get("status") == "completed"}
    for run_id in sorted(single_runs | joint_fits, reverse=True):
        folder = _folder(run_id)
        manifest = latent_api._read(folder / MANIFEST)
        trend = manifest.get("trend_training")
        dates, version = manifest.get("historical_sessions"), manifest.get("model_version")
        if (not isinstance(trend, dict) or not dates or not isinstance(version, str)
                or not re.fullmatch(r"[0-9a-f]{64}", version)):
            continue
        config = latent_api._read(folder / "config/study.json")
        candidates.append({"run_id": run_id, "model_version": version,
                           "start": dates[0], "end": dates[-1], **expert_trend_training.parameters(trend),
                           "knn_provenance": bool(config.get("knn", {}).get("provenance_schema"))})
        if len(candidates) == 12:
            break
    return {"available": bool(source["available"] and limits["min"]),
            "reason": source["reason"] or ("当前策略缺少已封存的开发窗口。" if not limits["min"] else None),
            "source_run_id": source["source_run_id"], "trend_limits": limits,
            "model_as_of": source["model_as_of"], "baseline": source["baseline"],
            "defaults": {**expert_trend_training.WEB_DEFAULTS, "variant_budget": 4},
            "conditioned_candidates": candidates}


def _joint_optimization_scope(body: dict, view: dict) -> dict:
    minimum, maximum = (view["date_limits"][key] for key in ("min", "max"))
    start, end = body.get("start", minimum), body.get("end", maximum)
    try:
        valid = all(isinstance(day, str) and date.fromisoformat(day).isoformat() == day for day in (start, end))
    except ValueError:
        valid = False
    if not valid or start > end:
        raise RouteError(400, "invalid_optimization", "请填写 YYYY-MM-DD 的优化开始和结束日期，结束日期须不早于开始日期。")
    if not minimum <= start <= maximum:
        raise RouteError(409, "optimization_start_unavailable", f"优化开始日期须在 {minimum} 至 {maximum} 之间。")
    if not minimum <= end <= maximum:
        raise RouteError(409, "optimization_end_unavailable", f"优化结束日期须在 {minimum} 至 {maximum} 之间。")
    pool, values = body.get("pool", "full"), body.get("symbols", [])
    if pool not in ("full", "manual"):
        raise RouteError(400, "invalid_optimization_pool", "请选择全量股票池或手选股票。")
    if not isinstance(values, list) or len(values) > JOINT_MAX_SYMBOLS:
        raise RouteError(400, "invalid_optimization_symbols", f"手选名单最多填写 {JOINT_MAX_SYMBOLS} 只股票。")
    if (pool == "full" and values) or (pool == "manual" and not values):
        raise RouteError(400, "invalid_optimization_symbols", "请选择手选股票并提供名单，或使用全量股票池。")
    if any(not isinstance(value, str) or not STOCK_CODE.fullmatch(value.strip().upper()) for value in values):
        raise RouteError(400, "invalid_optimization_symbols", "股票代码须含交易所后缀，例如 002436.SZ。")
    return {"start": start, "end": end, "pool": pool, "symbols": sorted({value.strip().upper() for value in values}),
            "research_only": pool == "manual" or (start, end) != (minimum, maximum)}


def _trend_optimization_options(payload: object, search_kind: str) -> dict | None:
    if payload is None or payload == {"mode": "off"}:
        return None
    from .expert_trend_search import options

    try:
        return options(payload, search_kind)
    except (ValueError, TypeError) as error:
        raise RouteError(400, "invalid_trend_optimization", str(error)) from error


def _position_caps(body: dict) -> tuple[dict, dict]:
    from .expert_bayesian_joint_study import position_cap_space

    if "position_caps" in body and not isinstance(body["position_caps"], dict):
        raise RouteError(400, "invalid_optimization_position_caps", "请提供单股或行业仓位上限的搜索范围。")
    try:
        return position_cap_space(body.get("position_caps"))
    except ValueError as error:
        raise RouteError(400, "invalid_optimization_position_caps", str(error)) from error


def _bayesian_request(body: dict) -> tuple[dict, dict, str]:
    if "rag_panel_run_id" in body:
        from . import expert_full_rag_study

        spec = _rag_bayesian_spec(body)
        identity = expert_full_rag_study.search_identity(spec)
        return spec, identity, spec["end"]
    search_kind = _bayesian_search_kind(body.get("search_kind", "portfolio"))
    trend = _trend_optimization_options(body.get("trend"), search_kind)
    allowed = {"trials", "seed", "source_run_id", "search_kind", "trend"}
    if search_kind == JOINT_SEARCH or trend:
        allowed.update(("start", "end", "pool", "symbols"))
    if search_kind == JOINT_SEARCH:
        allowed.add("position_caps")
    if set(body) - allowed:
        raise RouteError(400, "invalid_optimization", "试验请求包含不支持的字段。")
    weight_search = search_kind == BLEND_WEIGHT
    maximum = {BLEND_WEIGHT: len(BLEND_WEIGHT_RANGE), JOINT_SEARCH: JOINT_MAX_TRIALS}.get(search_kind, 48)
    trials = body.get("trials", BLEND_WEIGHT_DEFAULT_TRIALS if weight_search else 48)
    seed = body.get("seed", 42)
    if type(trials) is not int or not 1 <= trials <= maximum or type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise RouteError(400, "invalid_optimization", f"试验预算应为 1 至 {maximum}，随机种子应为有效整数。")
    view = _joint_bayesian_overview() if trend else _bayesian_overview(search_kind)
    if not view["available"]:
        raise RouteError(409, "optimization_unavailable", view["reason"])
    if body.get("source_run_id", view["source_run_id"]) != view["source_run_id"]:
        raise RouteError(409, "optimization_source_changed", "生产来源已更新，请刷新并核对新基线。")
    as_of = view["model_as_of"]
    spec = {"source_run_id": view["source_run_id"], "trials": trials, "seed": seed,
            "pilot_trials": 12 if search_kind == "portfolio" and trials > 12 else 0}
    if search_kind != "portfolio" or trend:
        spec.update(search_kind=search_kind, production_baseline=view["production_baseline"])
    if search_kind == JOINT_SEARCH:
        spec["position_caps"], _ = _position_caps(body)
    if search_kind == JOINT_SEARCH or trend:
        scope_view = view
        if trend:
            limits = _trend_optimization_limits(view)
            if not limits["min"]:
                raise RouteError(409, "optimization_unavailable", "当前策略缺少已封存的开发窗口。")
            scope_view = view | {"date_limits": limits}
        spec.update(_joint_optimization_scope(body, scope_view))
        as_of = spec["end"]
        spec["registry_context"] = _registry_context()
    if trend:
        spec.update(trend=trend, research_only=True)
        spec.setdefault("position_caps", copy.deepcopy(view["defaults"]["position_caps"]))
    engine = _bayesian_engine(search_kind, trend=True) if trend else _bayesian_engine(search_kind)
    identity = engine.search_identity(spec)
    if search_kind == JOINT_SEARCH or trend:
        as_of = identity.get("scope", {}).get("actual_end", as_of)
    return spec, identity, as_of


def _submit_bayesian(body: dict) -> dict:
    spec, identity, as_of = _bayesian_request(body)
    dedup = ({"inputs": identity, "registry_context": spec["registry_context"]}
             if "registry_context" in spec and "rag_panel_run_id" not in spec else identity)
    return _submit("bayesian", {**spec, "input_identity": identity}, dedup, as_of)


def _preview_joint_bayesian(body: dict) -> dict:
    if "rag_panel_run_id" in body:
        from . import expert_full_rag_panel

        spec, identity, _ = _bayesian_request(body)
        panels = expert_full_rag_panel.metadata(spec["rag_panel_run_id"])
        return {"settings": spec, "scope": {"start": panels["start"], "end": panels["end"], "pool": "full",
                                             "actual_start": panels["start"], "actual_end": panels["end"]},
                "limits": _rag_bayesian_limits(spec["search_kind"], spec),
                "search_space": identity["search_space"], "position_caps": identity.get("position_caps"),
                "fixed_blend": identity["fixed_blend"] if spec["search_kind"] == "portfolio" else None,
                "fixed_portfolio": identity["comparison_portfolio"] if spec["search_kind"] == BLEND_WEIGHT else None,
                "expense_model": identity["expense_model"], "initial_cash": identity["initial_cash"],
                "windows": identity.get("windows", panels["windows"]), "development_folds": list(expert_full_rag_panel.FOLDS[:-1]),
                "confirmation_folds": list(expert_full_rag_panel.FOLDS[-1:]), "rag_panel": panels}
    search_kind = _bayesian_search_kind(body.get("search_kind", "portfolio"))
    trend = _trend_optimization_options(body.get("trend"), search_kind)
    if trend:
        spec, identity, _ = _bayesian_request(body)
        return _bayesian_engine(search_kind, trend=True).preview(spec, identity=identity)
    if search_kind != JOINT_SEARCH:
        raise RouteError(400, "invalid_optimization", "口径预览用于联合优化或 SuperTrend 研究。")
    from .expert_bayesian_joint_study import RESERVE

    spec, identity, _ = _bayesian_request(body)
    windows = identity["windows"]
    return {"settings": {key: spec[key] for key in (*JOINT_SCOPE_FIELDS, "position_caps")},
            "position_caps": identity["position_caps"], "search_space": identity["search_space"],
            "scope": identity["scope"], "windows": windows,
            "development_folds": [key for key in windows if key != RESERVE], "confirmation_folds": [RESERVE]}


def _rag_bayesian_limits(kind: str, body: dict) -> dict:
    """Expose the same independent grid and budget to the form, preview and execution."""
    from . import expert_full_rag_study as study
    from .expert_bayesian_study import STARTUP_TRIALS

    if kind == BLEND_WEIGHT and "position_caps" in body:
        raise RouteError(400, "invalid_optimization", "混合权重优化锁定组合仓位。")
    limits, grid = _position_caps(body)
    weights = [int(pair.split(":")[1]) for pair in study.BLENDS]
    base = len(weights) if kind != "portfolio" else 1
    if kind != BLEND_WEIGHT:
        base *= prod(len(grid[key]) for key in study.PARAMS if key not in limits)
    combinations = base if kind == BLEND_WEIGHT else base * prod(len(grid[key]) for key in limits)
    maximum = min(JOINT_MAX_TRIALS, combinations)
    return {"trials": min(24, maximum), "max_trials": maximum, "independent_combinations": combinations,
            "combinations_without_caps": base,
            "seed": 42, "max_seed": 2**32 - 1, "startup_trials": STARTUP_TRIALS,
            "position_caps": limits if kind != BLEND_WEIGHT else None,
            "rag_weights_pct": weights if kind != "portfolio" else [],
            "default_blend": study.DEFAULT_BLEND, "baseline": study.PORTFOLIO_BASELINE}


def _rag_bayesian_spec(body: dict) -> dict:
    from . import expert_full_rag_panel

    if set(body) - {"rag_panel_run_id", "source_run_id", "search_kind", "trials", "seed", "blend_study_run_id", "position_caps"}:
        raise RouteError(400, "invalid_optimization", "全量 RAG 优化使用冻结归档的股票池和日期。")
    panel = body["rag_panel_run_id"]
    if not isinstance(panel, str) or not latent_api.ID.fullmatch(panel):
        raise RouteError(400, "invalid_rag_panel", "请选择全量 RAG 分数归档。")
    report = expert_full_rag_panel.metadata(panel)
    source = report["source_run_id"]
    if body.get("source_run_id", source) != source:
        raise RouteError(409, "rag_panel_source_mismatch", "RAG 分数与 Expert 模型归档的来源不一致。")
    kind = _bayesian_search_kind(body.get("search_kind", "portfolio"))
    limits = _rag_bayesian_limits(kind, body)
    trials, seed = body.get("trials", limits["trials"]), body.get("seed", limits["seed"])
    if (type(trials) is not int or not 1 <= trials <= limits["max_trials"]
            or type(seed) is not int or not 0 <= seed <= limits["max_seed"]):
        raise RouteError(400, "invalid_optimization", f"试验组数应为 1 至 {limits['max_trials']}，随机种子应为 0 至 {limits['max_seed']} 的整数。")
    spec = {"rag_panel_run_id": panel, "source_run_id": source, "search_kind": kind, "trials": trials,
            "seed": seed, "end": report["end"], "registry_context": _registry_context()}
    if limits["position_caps"]:
        spec["position_caps"] = limits["position_caps"]
    if "blend_study_run_id" in body:
        study = body["blend_study_run_id"]
        if kind != "portfolio" or not isinstance(study, str) or not latent_api.ID.fullmatch(study):
            raise RouteError(400, "invalid_blend_study", "请为组合参数优化选择有效的三路权重研究。")
        spec["blend_study_run_id"] = study
    return spec


def _register_sealed(job: dict, settled: dict, digest: str) -> None:
    from .expert_result_package import register_result

    run_id = job["run_id"]
    path = _folder(run_id) / "status.json"
    marker = {"run_id": run_id, "report_sha256": digest}
    write_json(path, marker | {"status": "running", "phase": "register_package",
                               "message": "计算已完成，正在核验封存结果并登记策略包。"})
    try:
        register_result(run_id, job["kind"])
        write_json(path, settled | marker)
    except Exception as error:
        write_json(path, marker | {"status": "failed", "phase": "lifecycle_registration",
                                   "error": f"结果已封存，策略包登记失败：{error}"})
        raise


def _retry_registration(run_id: str, body: dict) -> dict:
    """Retry only the final receipt. Never launch or resume a search for a sealed job."""
    from . import expert_replay

    if body:
        raise RouteError(400, "invalid_registration", "登记重试只接受空对象。")
    with latent_api._submission():
        job = latent_api._read(_job_file(run_id))
        kind, spec = job.get("kind"), job.get("spec", {})
        if (kind not in {"research", "bayesian"} or job.get("job_id") != run_id or job.get("run_id") != run_id
                or (kind == "bayesian" and not _bayesian_job_visible(job))):
            raise RouteError(404, "unknown_expert_job", "未找到当前登记库对应的训练或优化任务。")
        status = _status(job)
        if not status.get("registration_retryable") and status["status"] != "completed":
            raise RouteError(409, "registration_unavailable", "只有封存完成的登记任务可重试。")
        folder = _folder(run_id)
        progress = latent_api._read(folder / "status.json")
        receipt = _package_receipt(folder, run_id, kind)
        if receipt and receipt.get("verified") and status["status"] == "completed":
            return status
        if not status.get("registration_retryable") or (receipt and receipt.get("status") not in {"failed", "registered"}):
            raise RouteError(409, "registration_unavailable", "登记收据无法核验，不能重写。")
        path = expert_replay._file(folder, _JOB_REPORTS[kind][1])
        digest = expert_replay._sha(path)
        report = latent_api._read(path)
        # Older markers lack the digest. Require the original prediction identity
        # or the archived RAG selection, both independently checked by the registrar.
        expected = progress.get("report_sha256")
        pinned = spec.get("input_identity")
        legacy_rag = bool(spec.get("rag_panel_run_id") and pinned and report.get("selection_sha256"))
        legacy_fit = (kind == "research" and spec.get("prediction_identity")
                      and report.get("prediction_key") == stable_hash(spec["prediction_identity"]))
        matches = expected == digest if expected else legacy_rag or legacy_fit
        if (progress.get("run_id") != run_id or report.get("run", {}).get("run_id") != run_id
                or not matches
                or (spec.get("rag_panel_run_id") and pinned and report.get("search_identity") != pinned)):
            raise RouteError(409, "registration_changed", "封存报告与原任务的编号或摘要不符。")
        settled = {"run_id": run_id, "status": "completed", "phase": "completed", "report_sha256": digest}
        if receipt and receipt.get("verified"):
            write_json(folder / "status.json", settled)
        else:
            _register_sealed(job, settled, digest)
        updated = job | {"status": "completed", "message": _JOB_REPORTS[kind][2]}
        _save_job(updated)
        return _status(updated)


def _control_bayesian(run_id: str, action: str, body: dict) -> dict:
    if body:
        raise RouteError(400, "invalid_optimization", "任务控制只接受空对象。")
    if action == "resume" and _status(_bayesian_job(run_id)).get("registration_retryable"):
        return _retry_registration(run_id, body)
    with latent_api._submission():
        job = _bayesian_job(run_id)
        status = _status(job)
        pause = _folder(run_id) / "bayesian_pause.json"
        if action == "pause" and status["status"] in ACTIVE:
            if status["phase"] == "production_comparison":
                raise RouteError(409, "optimization_comparing", "试验已完成，正在核对线上策略。")
            pause.parent.mkdir(parents=True, exist_ok=True)
            write_json(pause, {"requested_at": latent_api._timestamp()})
            return status | {"pause_requested": True}
        if action == "resume" and status["status"] in {"paused", "failed"}:
            if any(other["kind"] == "bayesian" and other["job_id"] != run_id and _status(other)["status"] in ACTIVE
                   for other in _jobs()):
                raise RouteError(409, "job_in_progress", "已有贝叶斯优化任务运行中。")
            spec = job["spec"]
            search_kind = _bayesian_search_kind(spec.get("search_kind", "portfolio"))
            trend = bool(spec.get("trend"))
            if spec.get("rag_panel_run_id"):
                from . import expert_full_rag_study as engine

                identity = engine.search_identity(spec)
            else:
                engine = _bayesian_engine(search_kind, trend=True) if trend else _bayesian_engine(search_kind)
                identity = engine.resume_identity(run_id, spec) if search_kind == JOINT_SEARCH or trend else engine.search_identity(spec)
            if identity != spec["input_identity"]:
                raise RouteError(409, "optimization_source_changed", "封存输入已变化，原任务无法恢复。")
            pause.unlink(missing_ok=True)
            return _launch(job | {"status": "queued", "message": "正在恢复贝叶斯优化。"}, resume=True)
        raise RouteError(409, "optimization_control_unavailable", "当前任务状态不支持此操作。")


def _basis_points(value, *, field: str, label: str) -> str:
    try:
        raw = str(value)
        if not re.fullmatch(r"[0-9]{1,10}(?:\.[0-9]{1,8})?", raw):
            raise ValueError("Invalid commission")
        rate = Decimal(raw)
        if not 0 <= rate < 10000:
            raise ValueError("Invalid commission")
        return format(rate.normalize(), "f")
    except (ValueError, InvalidOperation) as error:
        raise RouteError(400, f"invalid_{field}", f"{label}使用万分之数字，需大于等于 0 且小于 10000。") from error


def _commission(value) -> str:
    return _basis_points(value, field="commission", label="佣金")


def _study_spec(body: dict) -> dict:
    from my_strategy.research_workbench.expert_config import DEFAULT_KNN_QUERY_CHUNK, normalize_expert_spec, study_date_limits

    if set(body) - STUDY_FIELDS or body.get("preset", PRESET["id"]) not in (PRESET["id"], "custom"):
        raise RouteError(400, "invalid_research_settings", "研究配置包含未知字段或预设。")
    data = {key: value for key, value in body.items()
            if key not in {"preset", "commission_bps", "knn_device", "knn_query_chunk", *STRATEGY_BOUNDS}}
    trend = data.get("trend_training") is True
    default_pool = "frozen_120" if body.get("preset") == "frozen_120" else "full"
    full = data.get("pool", default_pool) == "full"
    if full and "snapshot_id" not in data:
        snapshot_id = study_date_limits().get("snapshot_id")
        if snapshot_id:
            data["snapshot_id"] = snapshot_id
    default_start = "2025-01-02" if trend else WORKBENCH_FULL_STUDY_START if full else PRESET["start"]
    default_end = study_date_limits(data.get("snapshot_id"))["max"] if full else PRESET["end"]
    data = {"pool": default_pool, "start": default_start, "end": default_end, **data}
    if trend:
        data.setdefault("sector_provider", "capco")
    fixed = (data["pool"] == "frozen_120" and data.get("seed", 42) == 42
             and (data["start"], data["end"]) == (PRESET["start"], PRESET["end"]))
    if fixed:
        data["preset"] = "frozen_v2"
    spec = normalize_expert_spec(data)
    defaults = TREND_PORTFOLIO_DEFAULTS if trend else STUDY_PORTFOLIO_DEFAULTS
    for key, (minimum, maximum, kind) in STRATEGY_BOUNDS.items():
        value = body.get(key, defaults[key])
        allowed = (int, float) if kind is float else (int,)
        if isinstance(value, bool) or not isinstance(value, allowed) or not minimum <= value <= maximum:
            raise RouteError(400, "invalid_strategy_settings", f"{key} 需在 {minimum} 至 {maximum} 之间。")
        spec[key] = value
    spec["commission_bps"] = _commission(body.get("commission_bps", "3"))
    device = body.get("knn_device", "cuda")
    chunk = body.get("knn_query_chunk", DEFAULT_KNN_QUERY_CHUNK)
    if device not in {"auto", "cpu", "cuda"} or type(chunk) is not int or not 1 <= chunk <= 4096:
        raise RouteError(400, "invalid_knn_device", "KNN 设备或查询分块无效。")
    spec["knn_device"], spec["knn_query_chunk"] = device, chunk
    return spec


def _is_trend_study(job: dict) -> bool:
    return ((job.get("spec") or {}).get("research") or {}).get("trend_training") is True


def _rag_panel_overview() -> dict:
    from . import expert_full_rag_panel

    jobs = _jobs()
    optimizations = {}
    for job in jobs:
        spec = job.get("spec", {})
        panel_id, kind = spec.get("rag_panel_run_id"), spec.get("search_kind")
        if (job["kind"] == "bayesian" and panel_id and _bayesian_job_visible(job)
                and kind not in optimizations.get(panel_id, {})):
            optimizations.setdefault(panel_id, {})[kind] = _status(job)
    candidates = [current_strategy().get("source_run_id"), *(job["run_id"] for job in jobs
                  if job["kind"] == "research" and (job["spec"].get("research") or {}).get("pool") == "full"
                  and _status(job)["status"] == "completed")]
    sources = []
    for run_id in dict.fromkeys(run_id for run_id in candidates if run_id):
        try:
            _, _, _, scope = expert_full_rag_panel.source_scope(run_id)
        except (OSError, ValueError, KeyError, RouteError):
            continue
        sources.append(scope)
    try:
        revision = expert_full_rag_panel.index_revision()
    except ValueError:
        revision = None
    return {"index_ready": revision is not None, "index_revision": revision,
            "latest_optimizations": optimizations,
            "optimization_limits": {kind: _rag_bayesian_limits(kind, {}) for kind in (BLEND_WEIGHT, "portfolio", JOINT_SEARCH)},
            "items": expert_full_rag_panel.catalog(), "sources": sources}


def _submit_rag_panel(body: dict) -> dict:
    from . import expert_full_rag_panel

    source = body.get("source_run_id")
    if set(body) != {"source_run_id"} or not isinstance(source, str) or not latent_api.ID.fullmatch(source):
        raise RouteError(400, "invalid_rag_source", "请选择已完成的全量 Expert 训练归档。")
    _, _, _, scope = expert_full_rag_panel.source_scope(source)
    revision = expert_full_rag_panel.index_revision()
    spec = {"source_run_id": source, "expected_revision": revision}
    return _submit("rag-panel", spec, {**scope, **spec}, scope["end"])


def _study_defaults() -> dict:
    from my_strategy.latent_quant.execution import StudyCostModel
    from my_strategy.research_workbench.expert_config import DEFAULT_KNN_QUERY_CHUNK, study_date_limits

    dates = study_date_limits()
    return {"pool": "full", "start": WORKBENCH_FULL_STUDY_START, "end": dates["max"],
            "frozen_start": PRESET["start"], "frozen_end": PRESET["end"], "seed": 42,
            "stock_cap": 120, "commission_bps": "3", "boards": ["sh_main", "sz_main", "star"], "sector_view": False,
            "knn_device": "cuda", "knn_query_chunk": DEFAULT_KNN_QUERY_CHUNK, "date_limits": dates,
            "trend_training_defaults": {"pool": "full", "start": "2025-01-02", **TREND_PORTFOLIO_DEFAULTS,
                                        **expert_trend_training.study_parameters(expert_trend_training.WEB_DEFAULTS)},
            "base_cost": asdict(StudyCostModel()),
            **STUDY_PORTFOLIO_DEFAULTS}



def _attribution_model(current: dict) -> dict | None:
    from . import production_backtest

    def has_reconstructed_history(report: dict) -> bool:
        return any(segment["kind"] == "reconstructed_history" for segment in report.get("segments", []))

    if has_reconstructed_history(current):
        return {key: current[key] for key in ("model_id", "label")}
    history = max((report for report in production_backtest._rehearsals() if has_reconstructed_history(report)),
                  key=lambda report: (report["end"], report["sessions"], report["run_id"]), default=None)
    if history is None:
        return None
    weight = history["candidate"]["params"]["rag_weight_pct"]
    return {"model_id": production_backtest._rehearsal_id(history), "label": f"RAG · 全量融合（{weight}%）"}


def _training_context() -> dict:
    """Show the research snapshot and registry lanes used by the training page."""
    from my_strategy.model_registry.expert_full_rag_release import COMPARISON_COST
    from my_strategy.model_registry.registry import default_registry
    from . import direct_release, expert_full_rag_panel, expert_joint_evolution, production_backtest
    from .cli import _market

    release = current_strategy()
    registry = default_registry()
    current = production_backtest.current_model(registry)
    is_candidate = current.get("status") == "candidate"
    registered = current.get("production_model")
    from my_strategy.model_registry import strategy_lifecycle

    operational = strategy_lifecycle.resolve("production", registry)
    if operational and operational["kind"] not in {"expert_full_rag", "rag_expert_fusion_120"}:
        registered = None
        # This collapsed compatibility section lists an archived RAG version;
        # the authoritative production identity is in the lifecycle card.
        from my_strategy.model_registry.rag_expert_fusion_release import KIND as ARCHIVED_RAG_KIND

        if archived := registry.champion(ARCHIVED_RAG_KIND):
            registered = {"model_id": archived.model_id, "label": "RAG · D10"}
    if not is_candidate and current.get("kind") == "archived_rag":
        registered = {key: current[key] for key in ("model_id", "label")}
    candidate = current if is_candidate else production_backtest._current_rehearsal(registry)
    saved = expert_joint_evolution._state()
    round_state = saved.get("rag_round") or {}
    direct = direct_release.context() if operational and operational.get("package_id") else {"enabled": False}
    dates = _study_defaults()["date_limits"]
    try:
        ready = bool(expert_full_rag_panel.index_revision())
    except ValueError:
        ready = False
    return {
        "market_date": _market()["latest_date"],
        "research_snapshot_date": dates["max"],
        "evaluation": {key: dates[key] for key in ("max", "first_possible_evaluation")},
        "expert_fallback": {key: release.get(key) for key in ("status", "label", "as_of")},
        "registered_rag": registered,
        "attribution_model": _attribution_model(current),
        "candidate": {key: candidate.get(key) for key in (
            "label", "model_id", "start", "end", "scope_count", "confirmation_status"
        )} if candidate else None,
        "rag": {"index_ready": ready},
        "direct": direct,
        "promotion": {
            "enabled": direct["state"] != "paused", "cost": COMPARISON_COST,
            "policy": direct["policy"], "status": direct["state"], "observation_only": True,
        } if direct["enabled"] else {
            "enabled": bool(saved["enabled"] and saved["rag_round_enabled"] and saved["promotion_enabled"]),
            "cost": COMPARISON_COST, "minimum_gain": 0,
            **{key: round_state.get(key) for key in (
                "status", "first_session", "observed_sessions", "confirmation_sessions"
            )},
        },
    }


def _study_sector_preflight(spec: dict, preview: dict) -> dict:
    if (preview["status"] == "blocked" or not spec.get("sector_view")
            or spec.get("sector_provider") != "ths_fuyao"):
        return preview

    import pandas as pd

    from .fuyao_sector import SnapshotNotPrepared, apply_membership_snapshots, load_latest_snapshot

    try:
        memberships = load_latest_snapshot()["memberships"]
    except SnapshotNotPrepared as error:
        blocker = f"{error} 历史训练可使用 CAPCO 点时行业。"
    else:
        last_session = pd.DataFrame({"date": preview["last_trade_session"], "stock": preview["selected_symbols"]})
        if apply_membership_snapshots(last_session, memberships)["industry"].ne("unknown").any():
            return preview
        blocker = "所选区间内没有可用的同花顺点时成分。历史训练可使用 CAPCO 点时行业。"
    return preview | {"status": "blocked", "blockers": [*preview["blockers"], blocker]}


def _replay_spec(body: dict, *, diagnostic: bool = False) -> dict:
    provider = body.get("sector_provider", "ths_fuyao")
    if provider not in {"capco", "ths_fuyao"}:
        raise RouteError(400, "invalid_sector_provider", "板块数据提供方无效。")
    body = {**body, "sector_provider": provider}
    try:
        start, end = date.fromisoformat(body["start"]), date.fromisoformat(body["end"])
        if (start.isoformat() != body["start"] or end.isoformat() != body["end"] or start > end
                or (end - start).days > 3653 or body["cost"] not in {"normal", "double"}
                or not re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", body["symbol"])):
            raise ValueError("Invalid dates, cost or security")
    except (ValueError, TypeError) as error:
        raise RouteError(400, "invalid_scope", "股票、日期或成本范围无效。") from error
    if diagnostic:
        source_run = body["run_id"]
        folder, report = _result(source_run, "runs")
        if (report.get("run", {}).get("run_id") != source_run or report.get("decision", {}).get("state") != "research_only"
                or latent_api._read(folder / "status.json").get("status") != "completed"):
            raise RouteError(409, "diagnostic_unavailable", "没有可复核的候选研究结果。")
        arm = report.get("final_portfolio", {}).get("arm", "fusion")
        if arm not in RESEARCH_ARMS:
            raise RouteError(409, "diagnostic_unavailable", "没有可复核的主策略账本。")
        release = {"status": "candidate", "source_run_id": source_run, "release_id": source_run, "arm": arm}
        return body | {"diagnostic": True, "release": release, **{name: release[name] for name in ("source_run_id", "release_id", "arm")}}
    release = chart_release()
    if release["status"] != "approved":
        raise RouteError(409, "release_unavailable", release["reason"])
    if body["release_id"] != release["release_id"]:
        raise RouteError(409, "release_changed", "当前发布版本已变化，请刷新后重跑。")
    return body | {"release": release, "source_run_id": release["source_run_id"], "arm": release["arm"]}


def _pinned_strategy(source_run_id: str | None, model_version: str | None) -> dict:
    if source_run_id is None:
        if model_version is not None:
            raise RouteError(400, "invalid_model_context", "模型版本必须同时指定来源研究运行。")
        return current_strategy()
    if (not isinstance(source_run_id, str) or not latent_api.ID.fullmatch(source_run_id)
            or model_version is not None and not isinstance(model_version, str)):
        raise RouteError(400, "invalid_model_context", "来源研究运行或模型版本无效。")
    active = current_strategy()
    if active.get("status") == "production_fallback" and active.get("source_run_id") == source_run_id:
        if model_version is None or model_version == active.get("model_version"):
            return active
    if model_version is not None:
        from my_strategy.model_registry import expert_fallback, expert_tuned_fallback

        folder = _folder(source_run_id)
        if (folder / expert_fallback.MANIFEST).is_file():
            base = expert_fallback.load(folder)
            if tuned := expert_tuned_fallback.resolve_version(base, model_version):
                return tuned
        if active.get("status") == "production_fallback" and active.get("source_run_id") == source_run_id:
            raise RouteError(409, "model_version_mismatch", "模型版本与可核验的生产回退不一致。")
    folder, report = _result(source_run_id, "runs")
    if (report.get("run", {}).get("run_id") != source_run_id
            or report.get("decision", {}).get("state") != "research_only"
            or latent_api._read(folder / "status.json").get("status") != "completed"):
        raise RouteError(409, "diagnostic_unavailable", "没有可复核的候选研究结果。")
    arm = report.get("final_portfolio", {}).get("arm", "fusion")
    if arm not in RESEARCH_ARMS:
        raise RouteError(409, "diagnostic_unavailable", "没有可复核的主策略账本。")
    manifest_path = folder / "reports/unified_expert.json"
    manifest = None
    if manifest_path.is_file():
        from .expert_final_fit import verify_final_fit

        try:
            manifest = verify_final_fit(folder)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise RouteError(409, "model_closure_invalid", "统一模型包或研究报告哈希校验失败。") from error
    if manifest is None and report.get("training_engine") == "knn60_multimodal40":
        from .expert_historical_manifest import read_manifest

        try:
            manifest = read_manifest(folder, report)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise RouteError(409, "historical_replay_unavailable", f"历史评分无法核验。{error}") from error
    if model_version is not None and (not manifest or manifest.get("model_version") != model_version):
        raise RouteError(409, "model_version_mismatch", "统一模型版本与来源研究运行不一致。")
    if manifest and manifest.get("run_id") != source_run_id:
        raise RouteError(409, "model_version_mismatch", "统一模型清单与来源研究运行不一致。")
    coverage = report.get("input_coverage", {})
    from .expert_replay import _sha

    historical = bool(manifest and manifest.get("replay_mode") == "frozen_historical_scores")
    sessions = manifest["historical_sessions"] if historical else ()
    trend = manifest.get("trend_training") if historical else None
    label = "KNN 60%＋多模态 40% · 历史研究评分" if historical else "多模态专家 · 指定统一研究候选"
    if trend:
        weight = trend["knn_weight_pct"]
        label = f"SuperTrend 上行样本 · KNN {weight}%＋多模态 {100 - weight}%"
    return {
        "status": "research_only", "run_id": source_run_id, "source_run_id": source_run_id,
        "release_id": source_run_id, "model_id": source_run_id, "model_version": manifest.get("model_version") if manifest else None,
        "arm": arm, "label": label,
        "research_report_sha256": manifest["research_report_sha256"] if manifest else _sha(folder / RESEARCH_REPORT),
        "analysis_start": sessions[0] if historical else coverage.get("first_evaluation_session"),
        "as_of": sessions[-1] if historical else coverage.get("last_evaluation_session"),
        **({name: manifest[name] for name in ("replay_mode", "model_versions", "historical_sessions")} if historical else {}),
        **({"trend_training": trend} if trend else {}),
    }


def _current_replay_spec(body: dict, *, single: bool) -> dict:
    field = "symbol" if single else "symbols"
    allowed = ACCOUNT_SETTINGS | {field, "source_run_id", "model_version", "package_id", "selection", "lifecycle_revision"}
    if set(body) - allowed or not {"start", "end", field} <= body.keys():
        raise RouteError(400, "invalid_request", "请提供股票及日期、有效费用和模型上下文。")
    try:
        start, end = (date.fromisoformat(body[key]) for key in ("start", "end"))
        cost = body.get("cost", "normal")
        if ((start.isoformat(), end.isoformat()) != (body["start"], body["end"])
                or start > end or (end - start).days > 3653 or cost not in ("normal", "double")):
            raise ValueError("Invalid dates or cost scenario")
        values = [body[field]] if single else body[field]
        if not isinstance(values, list) or len(values) > 10000:
            raise ValueError("Invalid watchlist")
        symbols = []
        for value in values:
            if not isinstance(value, str) or not STOCK_CODE.fullmatch(value.strip().upper()):
                raise ValueError("Invalid stock symbol")
            symbols.append(value.strip().upper())
        symbols = sorted(set(symbols))
    except (TypeError, ValueError) as error:
        raise RouteError(400, "invalid_scope", "股票、日期或成本范围无效。") from error

    settings = {"sector_provider": body.get("sector_provider", "ths_fuyao")}
    if settings["sector_provider"] not in {"capco", "ths_fuyao"}:
        raise RouteError(400, "invalid_sector_provider", "板块数据提供方无效。")
    static_filter = body.get("static_name_filter")
    if "static_name_filter" in body and static_filter != STATIC_NAME_FILTER:
        raise RouteError(400, "invalid_request", "静态名称筛选模式无效。")
    if static_filter and (single or symbols):
        raise RouteError(400, "invalid_request", "静态名称筛选仅支持空关注股名单的全池账户。")
    if "initial_cash" in body:
        cash = body["initial_cash"]
        if type(cash) not in (int, float) or not 0 < cash <= 1_000_000_000_000:
            raise RouteError(400, "invalid_cash", "初始资金需大于 0 且不超过 1 万亿元。")
        settings["initial_cash"] = float(cash)
    if "commission_bps" in body:
        settings["commission_bps"] = _commission(body["commission_bps"])
    if "slippage_bps" in body:
        settings["slippage_bps"] = _basis_points(body["slippage_bps"], field="slippage", label="滑点")

    strategy = _pinned_strategy(body.get("source_run_id"), body.get("model_version"))
    if {"package_id", "selection", "lifecycle_revision"}.intersection(body):
        from . import expert_lifecycle, production_backtest_run

        settings.update(production_backtest_run.package_settings(body))
        pinned = expert_lifecycle.resolve_package_backtest(settings["package_id"])
        if (pinned.get("kind") != "expert" or not strategy.get("model_version")
                or any(strategy.get(key) != pinned.get(key)
                       for key in ("source_run_id", "model_version", "model_id", "portfolio"))):
            raise RouteError(409, "strategy_package_mismatch", "完整策略包与专家版本或组合参数不一致。")
        production_backtest_run.check_revision(settings)
    if strategy["status"] == "unavailable":
        raise RouteError(409, "strategy_unavailable", strategy["reason"])
    if strategy["status"] != "production_fallback" and not re.fullmatch(r"[0-9a-f]{64}", strategy.get("model_version") or ""):
        raise RouteError(409, "model_version_unavailable", "当前研究无法恢复并核验完整统一模型版本，已阻止新回放提交。")
    if static_filter and strategy["status"] != "research_only":
        raise RouteError(409, "invalid_request", "静态名称筛选仅支持历史研究候选。")
    if static_filter:
        settings["static_name_filter"] = static_filter
    overlay = body.get("supertrend_filter", False)
    if type(overlay) is not bool:
        raise RouteError(400, "invalid_request", "SuperTrend 开关必须为布尔值。")
    if overlay:
        if strategy.get("trend_training"):
            raise RouteError(409, "trend_filter_already_applied", "此上行样本模型已使用版本绑定的 SuperTrend。")
        if strategy["status"] == "approved":
            raise RouteError(409, "trend_evidence_unavailable", "正式版前瞻归档缺少同口径的 SuperTrend 历史证据。")
        settings["supertrend_filter"] = True
    diagnostic = strategy["status"] == "research_only"
    release = {key: strategy[key] for key in ("source_run_id", "release_id", "arm")}
    detail = release | {"status": "candidate"} if diagnostic else (
        strategy["publication"] if strategy["status"] == "approved" else strategy
    )
    if diagnostic:
        detail.update({name: strategy[name] for name in ("analysis_start", "as_of", "research_report_sha256",
                       "replay_mode", "model_version", "model_versions", "historical_sessions", "trend_training") if name in strategy})
    return {
        "scope": "single_stock" if single else "watchlist", field: symbols[0] if single else symbols,
        "start": start.isoformat(), "end": end.isoformat(), "cost": cost, "diagnostic": diagnostic,
        "release": detail, "model_id": strategy["model_id"], "model_version": strategy.get("model_version"),
        **release, **settings,
    }


def _submit_candidates(body: dict) -> dict:
    if set(body) != {"backtest_run_id"} or not isinstance(body["backtest_run_id"], str) \
            or not latent_api.ID.fullmatch(body["backtest_run_id"]):
        raise RouteError(400, "invalid_request", "请提供一个已完成的全池回测编号。")
    parent_id = body["backtest_run_id"]
    parent = next((job for job in _jobs() if job["run_id"] == parent_id and job["kind"] == "replay"), None)
    if parent is None or _status(parent)["status"] != "completed":
        raise RouteError(409, "backtest_incomplete", "父回测不存在或尚未完成。")
    root, report = _result(parent_id, "replays")
    source = report.get("source", {})
    if source.get("scope") != "watchlist" or source.get("plan_next") or source.get("static_name_filter") \
            or "full_pool" not in report.get("accounts", {}):
        raise RouteError(409, "invalid_parent_backtest", "次日候选必须引用未生成预申报的全池组合回测。")
    from .expert_candidates import bind_parent, verify_parent_inputs

    try:
        binding = bind_parent(root)
    except (KeyError, OSError, TypeError, ValueError, RouteError) as error:
        raise RouteError(409, "candidate_evidence_unavailable", str(error)) from error
    spec = copy.deepcopy(parent["spec"])
    spec.pop("input_identity", None)
    spec.update(plan_next=True, candidate_of=parent_id, parent_binding=binding,
                start=binding["start_date"], end=binding["signal_date"])
    from my_strategy.research_workbench.expert_replay import replay_identity

    try:
        identity = replay_identity(spec)
        verify_parent_inputs(root, identity)
    except (KeyError, OSError, TypeError, ValueError, RouteError) as error:
        raise RouteError(409, "candidate_evidence_unavailable", str(error)) from error
    return _submit("replay", spec | {"input_identity": identity}, identity, spec["end"])


def _result(run_id: str, kind: str) -> tuple[Path, dict]:
    folder = _folder(run_id)
    report = RESEARCH_REPORT if kind == "runs" else REPLAY_REPORT
    file = latent_api._safe(folder, folder / report)
    payload = latent_api._read(file)
    if not payload:
        raise RouteError(404, "unknown_result", "没有此专家任务结果。")
    if (kind == "replays" and payload.get("mode") == "expert_independent_stock"
            and isinstance(payload.get("chart"), dict) and payload["chart"].get("forecast_artifact")):
        from .stock_chart_forecast import restore

        payload["chart"] = restore(folder, payload["chart"])
    return folder, payload


def _package_receipt(folder: Path, run_id: str, kind: str = "research") -> dict | None:
    """Read presentation metadata, leaving the sealed research report unchanged."""
    receipt = latent_api._read(folder / "reports/report.package.json")
    if not receipt:
        return None
    try:
        if kind not in {"research", "bayesian"} or receipt.get("run_id") != run_id or receipt.get("kind") != kind:
            raise ValueError("策略包收据与结果运行不一致。")
        if receipt.get("status") != "registered":
            return receipt
        with closing(sqlite3.connect(DEFAULT_REGISTRY_PATH.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as conn:
            row = conn.execute("SELECT p.manifest_json, e.evidence_json FROM strategy_packages p "
                               "JOIN strategy_evaluations e ON e.package_id=p.package_id "
                               "WHERE p.package_id=? AND e.evaluation_id=?",
                               (receipt["package_id"], receipt["evaluation_id"])).fetchone()
        if row is None:
            raise ValueError("策略包或核验记录未在统一登记库中找到。")
        manifest, evidence = map(json.loads, row)
        if (stable_hash(manifest) != receipt["package_id"] or manifest.get("run_id") != run_id
                or stable_hash(evidence) != receipt["evaluation_id"]
                or evidence.get("package_id") != receipt["package_id"]
                or evidence.get("checks") != receipt.get("checks")):
            raise ValueError("策略包收据、登记摘要或检查结果不一致。")
        from .expert_replay import _sha

        report = (folder / (RESEARCH_REPORT if kind == "research" else BAYESIAN_REPORT)).resolve(strict=True)
        if (Path(evidence["report"]["path"]).resolve() != report or evidence["report"]["sha256"] != _sha(report)):
            raise ValueError("策略包与封存研究报告摘要不一致。")
        return {**receipt, "checks": evidence["checks"], "policy_version": evidence["policy_version"],
                "evidence_level": manifest.get("evidence_level"), "blend": manifest.get("blend"), "verified": True,
                "production_eligible": False}
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        return {"status": "unverified", "run_id": run_id, "error": str(error), "production_eligible": False}


def _download(handler, parts: list[str], folder: Path, report: dict) -> None:
    file_id = parts[-1]
    individual = {"report.json": RESEARCH_REPORT if parts[0] == "runs" else REPLAY_REPORT,
                  "costs.csv": "reports/cost_and_prediction.csv", "parameters.json": "reports/selected_hyperparameters.json"}
    relative = individual.get(file_id)
    if not relative and (match := re.fullmatch(
        r"(oos_[1-3]|historical_replay)--((fusion|domestic_gpu|online_knn_volume_trend|knn60_multimodal40)_(?:normal|double)_(?:daily|orders|positions|trades)\.parquet)", file_id,
    )):
        reported = [*report.get("folds", []), report.get("historical_review") or {}]
        if any(fold.get("period") == match[1] and match[3] in fold.get("arms", {}) for fold in reported):
            relative = f"backtests/{match[1]}/{match[2]}"
    if not relative:
        raise RouteError(404, "unknown_download", "没有此证据文件。")
    latent_api._download(handler, latent_api._safe(folder, folder / relative))


def _rag_ledger_view(resource: str, source, query: str) -> dict:
    if resource == "holdings":
        from .production_backtest_holdings import holdings

        return holdings(source, query)
    from . import production_backtest_visuals

    operation = production_backtest_visuals.activity if resource == "activity" else production_backtest_visuals.ledger
    return operation(source, query)


def handle_get(handler, path: str, query: str = "") -> bool:
    if not path.startswith("/api/expert/"):
        return False
    try:
        parts = path.removeprefix("/api/expert/").split("/")
        if parts == ["release"]:
            handler._json(200, chart_release())
        elif parts == ["account-scores"]:
            from . import score_context

            try:
                result = score_context.account_scores(query)
            except ValueError as error:
                raise RouteError(400, "invalid_account_score_query", str(error)) from error
            handler._json(200, result)
        elif parts == ["research-v2"]:
            from .v2_center import read_view

            handler._json(200, read_view(query))
        elif len(parts) == 2 and parts[0] == "market" and parts[1] in {"context", "strategy", "industry"}:
            from . import market_context

            handler._json(200, getattr(market_context, parts[1])(query))
        elif parts == ["current"]:
            from my_strategy.model_registry.expert_release import current_strategy as production_strategy

            handler._json(200, production_strategy())
        elif parts == ["source-current"] and not query:
            handler._json(200, current_strategy())
        elif parts == ["lifecycle"] and not query:
            from .expert_lifecycle import context

            handler._json(200, context())
        elif parts == ["lifecycle", "recovery"] and not query:
            from my_strategy.model_registry.strategy_lifecycle import recovery_context

            handler._json(200, recovery_context())
        elif len(parts) == 2 and parts[0] == "backtest-archive" and parts[1] in _RAG_LEDGER_VIEWS | {"attribution"}:
            from . import production_backtest_visuals

            try:
                options = parse_qs(query, keep_blank_values=True, max_num_fields=16)
                model, cost = [options.pop(key, []) for key in ("model_id", "cost")]
            except ValueError as error:
                raise RouteError(400, "invalid_backtest_request", "生产回测账本请求参数无效。") from error
            if len(model) != 1 or len(cost) != 1 or not model[0] or not cost[0]:
                raise RouteError(400, "invalid_backtest_request", "请指定回测模型编号和成本档位。")
            source = production_backtest_visuals.open_archive(model[0], cost[0])
            filters = urlencode(options, doseq=True)
            if parts[1] == "attribution":
                from .expert_rag_attribution import attribution

                handler._json(200, attribution(source, filters))
            else:
                handler._json(200, _rag_ledger_view(parts[1], source, filters))
        elif parts[0] in {"backtest-model", "backtest-archive"}:
            from . import production_backtest

            fields = {("backtest-model",): set(),
                      ("backtest-archive",): {"model_id", "cost"},
                      ("backtest-archive", "download"): {"model_id", "cost", "fold", "arm", "table"}}
            required = fields.get(tuple(parts))
            try:
                params = parse_qs(query, keep_blank_values=True, max_num_fields=5)
            except ValueError as error:
                raise RouteError(400, "invalid_backtest_request", "生产回测请求参数无效。") from error
            if parts == ["backtest-model"]:
                required = set(params) if set(params) <= {"selection", "model_id"} else None
            if required is None or set(params) != required or any(len(values) != 1 or not values[0] for values in params.values()):
                raise RouteError(400, "invalid_backtest_request", "生产回测请求参数无效。")
            options = {key: values[0] for key, values in params.items()}
            if parts == ["backtest-model"]:
                if options.get("selection", "research_best") not in {"production", "research_best"}:
                    raise RouteError(400, "invalid_backtest_selection", "请选择当前生产、研究最优或指定历史版。")
                handler._json(200, production_backtest.current_model(**options))
            elif parts == ["backtest-archive", "download"]:
                latent_api._download(handler, production_backtest.download(**options))
            else:
                handler._json(200, production_backtest.view(**options))
        elif parts == ["backtest-config"]:
            from . import production_backtest_run

            params = parse_qs(query, keep_blank_values=True)
            if (set(params) not in ({"model_id"}, {"model_id", "package_id"})
                    or any(len(values) != 1 or not values[0] for values in params.values())):
                raise RouteError(400, "invalid_backtest_request", "请指定 RAG 策略版本编号。")
            model_id = params["model_id"][0]
            if "package_id" in params:
                production_backtest_run.validate_package(params["package_id"][0], model_id)
            config = production_backtest_run.configuration(model_id, params.get("package_id", [None])[0])
            if "package_id" in params:
                config["package_id"] = params["package_id"][0]
            handler._json(200, config)
        elif parts[0] == "backtest-runs":
            from . import production_backtest_run

            if len(parts) == 2 and not query:
                _, report = production_backtest_run.result(parts[1])
                handler._json(200, report)
            elif len(parts) == 3 and parts[2] in _RAG_LEDGER_VIEWS:
                from . import production_backtest_visuals

                source = production_backtest_visuals.open_run(parts[1])
                handler._json(200, _rag_ledger_view(parts[2], source, query))
            elif len(parts) == 3 and parts[2] == "report.json" and not query:
                file, _ = production_backtest_run.result(parts[1])
                latent_api._download(handler, file)
            elif len(parts) == 3 and parts[2] == "download":
                params = parse_qs(query, keep_blank_values=True)
                if set(params) != {"fold", "arm", "table"} or any(len(value) != 1 for value in params.values()):
                    raise RouteError(400, "invalid_backtest_request", "回测账本请求参数无效。")
                file = production_backtest_run.download(parts[1], **{key: value[0] for key, value in params.items()})
                latent_api._download(handler, file)
            else:
                raise RouteError(404, "unknown_route", "没有此 RAG 策略回测接口。")
        elif parts == ["strategy-context"]:
            options = parse_qs(query, keep_blank_values=True)
            if set(options) != {"source_run", "model_version"} or any(len(value) != 1 for value in options.values()):
                raise RouteError(400, "invalid_model_context", "请指定一个来源研究和模型版本。")
            handler._json(200, _pinned_strategy(options["source_run"][0], options["model_version"][0]))
        elif parts == ["overview"]:
            research_jobs = [job for job in _jobs() if job["kind"] == "research"]
            latest = next(iter(research_jobs), None)
            latest_trend = next((job for job in research_jobs if _is_trend_study(job)), None)
            latest_standard = next((job for job in research_jobs if not _is_trend_study(job)), None)
            handler._json(200, {"release": chart_release(), "preset": PRESET, "study_defaults": _study_defaults(),
                                "latest_job": _status(latest) if latest else None,
                                "latest_standard_job": _status(latest_standard) if latest_standard else None,
                                "latest_trend_job": _status(latest_trend) if latest_trend else None})
        elif parts == ["training-context"] and not query:
            handler._json(200, _training_context())
        elif parts[0] == "trend-comparison":
            from . import expert_trend_ablation

            if len(parts) == 1 and not query:
                latest = next((job for job in _jobs() if job["kind"] == "trend-ablation"), None)
                handler._json(200, expert_trend_ablation.catalog() | {"latest_job": _status(latest) if latest else None})
            elif len(parts) == 2 and not query:
                _, report = expert_trend_ablation.result(parts[1])
                handler._json(200, report)
            elif len(parts) == 3 and parts[2] == "report.json" and not query:
                report_path, _ = expert_trend_ablation.result(parts[1])
                latent_api._download(handler, report_path)
            elif len(parts) == 3 and parts[2] == "download":
                try:
                    params = parse_qs(query, keep_blank_values=True, max_num_fields=4)
                    if set(params) != {"fold", "arm", "cost", "table"} or any(
                            len(values) != 1 or not values[0] for values in params.values()):
                        raise ValueError("Invalid ledger filters")
                except ValueError as error:
                    raise RouteError(400, "invalid_trend_download", "请指定回测段、账户、成本和账本。") from error
                path = expert_trend_ablation.download(parts[1], **{key: values[0] for key, values in params.items()})
                latent_api._download(handler, path)
            else:
                raise RouteError(404, "unknown_route", "没有此四组对照接口。")
        elif parts == ["market-runs"]:
            try:
                values = parse_qs(query, keep_blank_values=True, max_num_fields=2)
                if any(len(items) != 1 for items in values.values()):
                    raise ValueError("Duplicate catalog fields")
            except ValueError as error:
                raise RouteError(400, "invalid_market_catalog", "市场档案请求参数不合法。") from error
            handler._json(200, _market_runs({key: items[0] for key, items in values.items()}))
        elif parts == ["rag-panels"]:
            handler._json(200, _rag_panel_overview())
        elif len(parts) == 2 and parts[0] == "rag-panels":
            from . import expert_full_rag_panel

            handler._json(200, expert_full_rag_panel.metadata(parts[1]))
        elif len(parts) == 3 and parts[0] == "rag-rounds" and not query:
            run_id, resource = parts[1:]
            if not latent_api.ID.fullmatch(run_id):
                raise RouteError(400, "invalid_id", "运行编号无效。")
            if resource == "development.json":
                from . import expert_full_rag_round

                handler._json(200, expert_full_rag_round.load(run_id))
            elif resource == "confirmation.json":
                from . import expert_full_rag_confirmation

                if not (_folder(run_id) / expert_full_rag_confirmation.REPORT).is_file():
                    raise RouteError(404, "rag_confirmation_pending", "该轮独立确认尚未完成。")
                report = expert_full_rag_confirmation.verified_report(run_id)
                handler._json(200, report)
            elif resource == "rehearsal.json":
                from . import expert_full_rag_confirmation

                if not (_folder(run_id) / expert_full_rag_confirmation.REPORT).is_file():
                    raise RouteError(404, "rag_rehearsal_missing", "没有此轮历史复验报告。")
                handler._json(200, expert_full_rag_confirmation.verified_rehearsal(run_id))
            else:
                raise RouteError(404, "unknown_route", "没有此全量 RAG 报告。")
        elif parts == ["rag-release"]:
            from my_strategy.model_registry import expert_full_rag_release

            handler._json(200, expert_full_rag_release.status())
        elif parts == ["evolution"]:
            from .expert_joint_evolution import status

            handler._json(200, status())
        elif parts == ["bayesian"]:
            requested = parse_qs(query, keep_blank_values=True).get("search_kind", ["portfolio"])
            if len(requested) != 1:
                raise RouteError(400, "invalid_optimization", "只能选择一种试验类型。")
            search = _bayesian_search_kind(requested[0])
            overview = _bayesian_overview(search)
            handler._json(200, overview | {"trend_optimization": _trend_optimization_view(search, overview)})
        elif len(parts) in {2, 3} and parts[0] == "bayesian":
            from my_strategy.model_registry.expert_bayesian_promotion import readiness

            job = _bayesian_job(parts[1])
            folder = _folder(parts[1])
            file = latent_api._safe(folder, folder / BAYESIAN_REPORT)
            result = latent_api._read(file)
            if not result:
                raise RouteError(404, "unknown_result", "优化仍未生成完整结果。")
            search_kind = job["spec"].get("search_kind", "portfolio")
            if result.get("search_kind", "portfolio") != search_kind:
                raise RouteError(409, "optimization_result_mismatch", "优化结果与任务类型不符。")
            if len(parts) == 2:
                from my_strategy.model_registry.expert_tuned_fallback import COMPARISON

                trend = bool(job["spec"].get("trend"))
                rag = bool(job["spec"].get("rag_panel_run_id"))
                receipt = _package_receipt(folder, parts[1], "bayesian")
                publication = readiness(folder) if not receipt and search_kind != JOINT_SEARCH and not (trend or rag) else {}
                handler._json(200, result | {"search_kind": search_kind, "publication": publication,
                                            "automatic_fallback": {} if receipt or trend or rag else latent_api._read(folder / COMPARISON),
                                            **({"package_receipt": receipt} if receipt else {})})
            elif parts[2] == "report.json":
                latent_api._download(handler, file)
            else:
                raise RouteError(404, "unknown_download", "没有此优化证据文件。")
        elif len(parts) == 2 and parts[0] == "jobs":
            job = latent_api._read(_job_file(parts[1]))
            if (job.get("job_id") != parts[1] or job.get("run_id") != parts[1]
                    or (job.get("kind") == "bayesian" and not _bayesian_job_visible(job))):
                raise RouteError(404, "unknown_job", "没有此专家任务。")
            handler._json(200, _status(job))
        elif len(parts) in {3, 4} and parts[0] == "runs" and parts[2] == "explain":
            from my_strategy.research_workbench.expert_explain import explain

            _result(parts[1], "runs")
            symbol = parts[3] if len(parts) == 4 else None
            if symbol and not re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", symbol):
                raise RouteError(400, "invalid_symbol", "请输入标准股票代码。")
            handler._json(200, explain(parts[1], symbol=symbol))
        elif len(parts) == 3 and parts[0] == "runs" and parts[2] == "forward-status":
            from my_strategy.research_workbench.expert_forward import status

            _result(parts[1], "runs")
            handler._json(200, status(parts[1]))
        elif len(parts) == 3 and parts[0] == "replays" and parts[2] == "candidates":
            from my_strategy.research_workbench.expert_candidates import read_view

            folder, report = _result(parts[1], "replays")
            handler._json(200, read_view(folder, report))
        elif len(parts) == 3 and parts[0] == "replays" and parts[2] == "stock-chart":
            from my_strategy.research_workbench.expert_backtest_chart import chart

            handler._json(200, chart(parts[1], query))
        elif len(parts) == 3 and parts[0] == "replays" and parts[2] == "holdings":
            from my_strategy.research_workbench.expert_backtest_holdings import holdings

            handler._json(200, holdings(parts[1], query))
        elif len(parts) == 3 and parts[0] == "replays" and parts[2] == "activity":
            from my_strategy.research_workbench.expert_backtest_activity import activity

            handler._json(200, activity(parts[1], query))
        elif len(parts) in {3, 5} and parts[0] == "replays" and parts[2] == "sectors":
            from my_strategy.research_workbench import expert_sector

            if len(parts) == 3:
                handler._json(200, expert_sector.overview(parts[1], query))
            elif parts[4] == "chart":
                handler._json(200, expert_sector.chart(parts[1], parts[3], query))
            elif parts[4] == "candidates":
                handler._json(200, expert_sector.candidates(parts[1], parts[3], query))
            else:
                raise RouteError(404, "unknown_route", "没有此板块接口。")
        elif len(parts) in {2, 4} and parts[0] in {"runs", "replays"}:
            folder, data = _result(parts[1], parts[0])
            if len(parts) == 2:
                if parts[0] == "runs":
                    from my_strategy.research_workbench.expert_score_health import inspect_archive

                    data = dict(data)
                    if package_receipt := _package_receipt(folder, parts[1]):
                        data["package_receipt"] = package_receipt
                    unified = folder / "reports/unified_expert.json"
                    if unified.is_file():
                        data["unified"] = latent_api._read(unified)
                    if rag_panel := latent_api._read(folder / RAG_PANEL_LINK):
                        data["rag_panel"] = rag_panel
                    if data.get("training_engine") == "knn60_multimodal40" and data.get("decision", {}).get("state") == "research_only":
                        try:
                            strategy = _pinned_strategy(parts[1], None)
                            data["historical_replay"] = {"status": "available", **{
                                name: strategy.get(name) for name in ("source_run_id", "model_version", "analysis_start", "as_of")
                            }}
                        except (RouteError, OSError, ValueError, KeyError, TypeError) as error:
                            data["historical_replay"] = {"status": "unavailable", "reason": str(error)}
                        replay_version = data["historical_replay"].get("model_version")
                        if data.get("trend_training") and replay_version:
                            from .expert_trend_results import related

                            data["trend_comparisons"] = related(parts[1], replay_version)
                    try:
                        data["score_health"] = inspect_archive(folder, data)
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        data["score_health"] = {"status": "unavailable", "reason": str(error)}
                elif data.get("mode") == "expert_portfolio":
                    from .expert_replay_archive import present

                    data = present(folder, data)
                if parts[0] == "replays" and (data.get("source") or {}).get("plan_next") is True:
                    from .expert_candidates import portfolio_context

                    data["portfolio_context"] = portfolio_context(folder, data)
                if parts[0] == "replays" and data.get("accounts"):
                    from . import expert_replay_window

                    account = next((key for key in ("full_pool", "watchlist", "single_stock") if key in data["accounts"]), None)
                    if account is not None:
                        try:
                            window = expert_replay_window.resolve(folder, data, account)
                            data["actual_window"] = {"status": "available", **window.describe(), "dates": window.sessions}
                        except (OSError, ValueError, KeyError, TypeError, RouteError):
                            data["actual_window"] = {"status": "unavailable", "reason": "此回放缺少可核验的日账本区间。"}
                handler._json(200, data)
            elif parts[2] == "downloads":
                if parts[0] == "replays":
                    from my_strategy.research_workbench.expert_replay import download

                    download(handler, parts[1], parts[3])
                else:
                    _download(handler, parts, folder, data)
            else:
                raise RouteError(404, "unknown_route", "没有此专家接口。")
        else:
            raise RouteError(404, "unknown_route", "没有此专家接口。")
    except RouteError as error:
        handler._json(error.status, {"message": str(error), "code": error.code})
    except sqlite3.Error as error:
        handler._json(503, {"message": f"统一登记库暂不可读。{error}", "code": "expert_registry_unavailable"})
    except (OSError, ValueError, KeyError, TypeError) as error:
        handler._json(500, {"message": f"专家结果读取失败。{error}", "code": "expert_read_failed"})
    return True


def handle_post(handler, path: str) -> bool:
    if not path.startswith("/api/expert/"):
        return False
    try:
        if path == "/api/expert/evolution":
            from .expert_joint_evolution import configure

            body = _json_body(handler, limit=128)
            switches = {"enabled", "promotion_enabled", "rag_round_enabled", "training_enabled"}
            if (not body or body.keys() - (switches | {"training_interval_sessions"})
                    or any(type(body[key]) is not bool for key in body.keys() & switches)):
                raise RouteError(400, "invalid_evolution_setting", "请指定自动联合优化或自动升级生产的开关。")
            try:
                configured = configure(**body)
            except RuntimeError as error:
                raise RouteError(409, "training_configuration_busy", "训练快照正在封存，请稍后保存周期设置。") from error
            handler._json(200, configured)
            return True
        elif path == "/api/expert/retraining":
            from . import expert_retraining, expert_joint_evolution

            body = _json_body(handler, limit=128)
            if set(body) != {"force"} or body["force"] is not True:
                raise RouteError(400, "invalid_training_request", "立即重训请求须明确 force=true。")
            target = expert_joint_evolution._ready_target(expert_joint_evolution._latest_update())
            if target is None:
                raise RouteError(409, "training_data_unready", "等待已核验的收盘行情与成交输入。")
            handler._json(202, expert_retraining.request(target, force=True))
            return True
        elif path == "/api/expert/replay-recovery":
            from .expert_joint_evolution import request_replay_recovery

            body = _json_body(handler, limit=256)
            if (set(body) != {"expected_round_id"} or not isinstance(body["expected_round_id"], str)
                    or not latent_api.ID.fullmatch(body["expected_round_id"])):
                raise RouteError(400, "invalid_replay_recovery", "请指定要恢复的封存候选运行编号。")
            handler._json(202, request_replay_recovery(body["expected_round_id"]))
            return True
        elif path == "/api/expert/evolution/restore":
            from my_strategy.model_registry import strategy_lifecycle
            from .expert_lifecycle import _refresh_market_views, rollback_preflight

            body = _json_body(handler, limit=256)
            selectors = {"expected_package_id", "expected_revision"}
            if set(body) == selectors | {"expected_target_package_id"}:
                if (any(not isinstance(body[key], str) or not re.fullmatch(r"[0-9a-f]{64}", body[key])
                        for key in ("expected_package_id", "expected_target_package_id"))
                        or type(body["expected_revision"]) is not int or body["expected_revision"] < 1):
                    raise RouteError(400, "invalid_release", "请指定生产策略包、版本序号和目标策略包。")
                current = {"package_id": body["expected_package_id"], "revision": body["expected_revision"]}
                restored = strategy_lifecycle.rollback(**body, preflight=lambda target: rollback_preflight(target, current))
                if restored["state"] == "rolled_back":
                    _refresh_market_views("production")
                    handler._json(200, restored)
                else:
                    code = restored["state"]
                    message = restored.get("reason") or {
                        "incumbent_changed": "当前生产版本已变化，请刷新后重新核对。",
                        "rollback_target_changed": "回滚目标已变化，请刷新后重新核对。",
                        "no_predecessor": "当前生产版本没有可恢复的上一版。",
                    }.get(code, "当前无法回滚，请核对生产版本。")
                    handler._json(409, {**restored, "code": code, "message": message})
                return True
            if (set(body) == selectors or (set(body) in ({"expected_release_id"}, {"expected_model_id"})
                                           and strategy_lifecycle.resolve("production") is not None)):
                handler._json(409, {"state": "rollback_refresh_required", "code": "rollback_refresh_required",
                                    "message": "请刷新模型与训练页，在当前生产版本下核对目标后回滚。"})
                return True
            field = next(iter(body)) if len(body) == 1 else None
            expected = body.get(field)
            if (field not in {"expected_release_id", "expected_model_id"} or not isinstance(expected, str)
                    or not latent_api.ID.fullmatch(expected)):
                raise RouteError(400, "invalid_release", "请指定页面所示的线上版本。")
            if field == "expected_model_id":
                from my_strategy.model_registry.expert_full_rag_release import restore_previous
            else:
                from my_strategy.model_registry.expert_tuned_fallback import restore_previous
            try:
                restored = restore_previous(expected)
            except ValueError as error:
                raise RouteError(409, "restore_unavailable", str(error)) from error
            handler._json(200, restored)
            return True
        elif path in {"/api/expert/bayesian", "/api/expert/bayesian/preflight"}:
            body = _json_body(handler, limit=16384)
            if path.endswith("/preflight"):
                handler._json(200, _preview_joint_bayesian(body))
                return True
            job = _submit_bayesian(body)
        elif path == "/api/expert/trend-comparison":
            from . import expert_trend_ablation

            prepared = expert_trend_ablation.prepare(_json_body(handler, limit=2048))
            spec, identity = prepared["spec"], prepared["identity"]
            job = _submit("trend-ablation", spec | {"input_identity": identity}, identity, spec["end"])
        elif path == "/api/expert/rag-panels":
            job = _submit_rag_panel(_json_body(handler, limit=512))
        elif path == "/api/expert/backtest-runs":
            from . import production_backtest_run

            spec = production_backtest_run.prepare(_json_body(handler, limit=8192))
            job = _submit("rag-replay", spec, spec, spec["settings"]["end"])
        elif match := re.fullmatch(r"/api/expert/jobs/([^/]+)/retry-registration", path):
            job = _retry_registration(match[1], _json_body(handler, limit=128))
        elif match := re.fullmatch(r"/api/expert/bayesian/([^/]+)/(pause|resume)", path):
            job = _control_bayesian(match[1], match[2], _json_body(handler, limit=128))
        elif path in {"/api/expert/runs", "/api/expert/preflight"}:
            from my_strategy.research_workbench.expert_config import expert_preflight
            from my_strategy.research_workbench.expert_hybrid_study import prediction_identity

            body = _json_body(handler, limit=16384)
            rag_full = body.pop("rag_full", False)
            if type(rag_full) is not bool:
                raise RouteError(400, "invalid_rag_setting", "全量 RAG 开关需为布尔值。")
            spec = _study_spec(body)
            rag_revision = None
            if rag_full:
                from . import expert_full_rag_panel

                if spec["pool"] != "full":
                    raise RouteError(400, "invalid_rag_pool", "全量 RAG 只用于完整股票池。")
                rag_revision = expert_full_rag_panel.index_revision()
            model_inputs = {key: value for key, value in spec.items()
                            if key not in {*STRATEGY_BOUNDS, "knn_device", "knn_query_chunk"}}
            preview = _study_sector_preflight(spec, expert_preflight(model_inputs))
            if spec["pool"] == "full" and preview["status"] != "blocked":
                from .expert_config import verify_full_preflight
                from .expert_research import _full_freeze

                stage, manifest = _full_freeze(model_inputs)
                preview = verify_full_preflight(model_inputs, preview, stage, manifest)
            if path.endswith("/preflight"):
                handler._json(200, preview | {"spec": spec | ({"rag_full": True} if rag_full else {}),
                                              **({"rag_index_revision": rag_revision} if rag_full else {})})
                return True
            if preview["status"] == "blocked":
                details = [*preview.get("blockers", []), *(f"{stock} · {reason}" for stock, reason in preview["rejections"].items())]
                raise RouteError(422, "preflight_blocked", "研究预检未通过。" + "；".join(details[:8]))
            inputs = prediction_identity(spec)
            prepared = {"engine": "hybrid", "research": spec, "prediction_identity": inputs}
            identity = {"schema": EXPERIMENT_SCHEMA, "engine": "hybrid", "predictions": inputs, "research": spec}
            if rag_full:
                prepared["rag_index_revision"] = identity["rag_index_revision"] = rag_revision
            job = _submit("research", prepared, identity, spec["end"])
        elif path == "/api/expert/candidates":
            job = _submit_candidates(_json_body(handler, limit=4096))
        elif path in {"/api/expert/replay-preflight", "/api/expert/stock-replays", "/api/expert/portfolio-replays"}:
            from .expert_replay import replay_identity
            from .expert_replay_coverage import describe

            body = _json_body(handler, limit=131072)
            preview = path.endswith("/replay-preflight")
            single = "symbol" in body if preview else path.endswith("/stock-replays")
            spec = _current_replay_spec(body, single=single)
            coverage = describe(spec)
            if preview:
                handler._json(200, coverage)
                return True
            if coverage["status"] != "ready":
                handler._json(422, coverage)
                return True
            identity = replay_identity(spec)
            job = _submit("replay", spec | {"input_identity": identity}, identity, spec["end"])
        elif path in {"/api/expert/replays", "/api/expert/diagnostic-replays"}:
            from my_strategy.research_workbench.expert_replay import replay_identity

            diagnostic = path.endswith("/diagnostic-replays")
            fields = (REPLAY_FIELDS - {"release_id"}) | {"run_id"} if diagnostic else REPLAY_FIELDS
            body = _body(handler, fields)
            spec = _replay_spec(body, diagnostic=diagnostic)
            identity = replay_identity(spec)
            job = _submit("replay", spec | {"input_identity": identity}, identity, body["end"])
        else:
            raise RouteError(404, "unknown_route", "没有此专家接口。")
        handler._json(200 if job["status"] == "completed" else 202, job)
    except RouteError as error:
        handler._json(error.status, {"message": str(error), "code": error.code})
    except sqlite3.Error as error:
        handler._json(503, {"message": f"统一登记库暂不可用，请稍后恢复任务。{error}", "code": "expert_registry_unavailable"})
    except (OSError, ValueError, KeyError, TypeError) as error:
        handler._json(422, {"message": f"专家任务无法执行。{error}", "code": "expert_inputs_unavailable"})
    return True


def _work(job_id: str) -> None:
    job = latent_api._read(_job_file(job_id))
    folder = _folder(job_id)
    try:
        if job["kind"] == "trend-ablation":
            from . import expert_trend_ablation

            expert_trend_ablation.run(run_id=job_id, spec=job["spec"])
            return
        if job["kind"] == "rag-panel":
            from . import expert_full_rag_panel

            expert_full_rag_panel.build(run_id=job_id, **job["spec"])
            return
        if job["kind"] == "rag-replay":
            from . import market_context, production_backtest_run

            production_backtest_run.run(job_id, **job["spec"])
            write_json(folder / "status.json", {"run_id": job_id, "status": "completed", "phase": "completed"})
            market_context.prepare_run_view(job_id, job["spec"]["settings"]["cost"])
            return
        if job["kind"] == "bayesian":
            spec = job["spec"]
            search_kind = _bayesian_search_kind(spec.get("search_kind", "portfolio"))
            if not _bayesian_job_visible(job):
                raise ValueError("贝叶斯任务运行环境与提交时的生产注册表不一致。")
            if spec.get("rag_panel_run_id"):
                from . import expert_full_rag_study

                if expert_full_rag_study.search_identity(spec) != spec["input_identity"]:
                    raise ValueError("全量 RAG 优化输入在运行前发生变化。")
                expert_full_rag_study.run(run_id=job_id, spec=spec)
                return
            if spec.get("trend"):
                _bayesian_engine(search_kind, trend=True).run(run_id=job_id, spec=spec)
                return
            engine = _bayesian_engine(search_kind)
            if search_kind != JOINT_SEARCH and engine.search_identity(spec) != spec["input_identity"]:
                raise ValueError("贝叶斯试验输入在运行前发生变化。")
            if engine.run(run_id=job_id, spec=spec) is not None:
                from my_strategy.model_registry.expert_tuned_fallback import record_comparison

                if search_kind == JOINT_SEARCH:
                    path = folder / "status.json"
                    progress = latent_api._read(path)
                    write_json(path, progress | {"status": "running", "phase": "production_comparison",
                                                 "message": "正在同区间复算线上策略并核对自动升级条件。"})
                record_comparison(folder)
                if search_kind == JOINT_SEARCH:
                    write_json(path, progress | {"message": "联合优化结果和生产比较已封存。"})
            return
        if job["kind"] == "research":
            saved = job["spec"]
            spec = saved.get("research")
            if saved.get("engine") in {"online_knn", "hybrid"}:
                if saved.get("engine") == "hybrid":
                    from my_strategy.research_workbench.expert_hybrid_study import prediction_identity, run
                else:
                    from my_strategy.research_workbench.expert_knn_study import prediction_identity, run

                if prediction_identity(spec) != saved["prediction_identity"]:
                    raise ValueError("输入文件在任务领取前变更，请重新提交。")
                report = run(run_id=job_id, spec=spec)
                from my_strategy.research_workbench.expert_config import canonical_full_study

                if rag_revision := saved.get("rag_index_revision"):
                    from . import expert_full_rag_panel

                    rag_report = expert_full_rag_panel.build(source_run_id=job_id, expected_revision=rag_revision)
                    fields = ("run_id", "source_run_id", "scope", "mode", "start", "end", "coverage", "index_revision")
                    write_json(folder / RAG_PANEL_LINK, {key: rag_report[key] for key in fields})
                elif not (spec or {}).get("trend_training") and (saved["engine"] == "online_knn" or canonical_full_study(spec)):
                    from my_strategy.model_registry import expert_fallback

                    expert_fallback.activate(folder)
            else:
                from my_strategy.research_workbench.expert_research import prediction_identity, research_inputs, run

                if spec is not None:
                    if prediction_identity(spec) != saved["prediction_identity"]:
                        raise ValueError("输入文件在任务领取前变更，请重新提交。")
                    report = run(run_id=job_id, spec=spec, reuse_run_id=job.get("reuse_run_id"))
                else:
                    if research_inputs() != saved["input_identity"]:
                        raise ValueError("输入文件在任务领取前变更，请重新提交。")
                    report = run(run_id=job_id)
                record_candidate(job_id, Path(report))
        else:
            from my_strategy.research_workbench.expert_replay import run

            run(run_id=job_id, spec=job["spec"])
        write_json(folder / "status.json", {"run_id": job_id, "status": "completed", "phase": "completed"})
    except Exception as error:
        failed = {"run_id": job_id, "status": "failed", "phase": "failed", "error": str(error)}
        current = latent_api._read(folder / "status.json")
        if (job.get("kind") == "bayesian" or current.get("status") == "failed") and current.get("progress") is not None:
            failed["progress"] = current["progress"]
        write_json(folder / "status.json", failed)
        raise
    finally:
        if job["kind"] in {"research", "bayesian"} and latent_api._read(folder / "status.json").get("status") == "completed":
            from my_strategy.model_registry import strategy_lifecycle

            if job["spec"].get("lifecycle_required") or strategy_lifecycle.resolve("production"):
                from .expert_replay import _file, _sha

                settled = latent_api._read(folder / "status.json")
                _register_sealed(job, settled, _sha(_file(folder, _JOB_REPORTS[job["kind"]][1])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True)
    _work(parser.parse_args().worker)
