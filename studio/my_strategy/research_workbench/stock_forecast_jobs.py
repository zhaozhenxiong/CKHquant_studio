"""Single-flight, local-only chart forecasts. The replay ledger is never changed."""

from __future__ import annotations

from hashlib import sha256
import json
import logging
import math
from pathlib import Path
import re
from threading import RLock, Thread
from time import monotonic

from my_strategy.core.paths import ARTIFACT_RUNS_ROOT
from my_strategy.core.run_context import create_run_context, stable_hash
from . import latent_api, stock_chart_api as api, stock_chart_forecast as model
from .runner import write_json

LOG = logging.getLogger(__name__)
TASK = "stock-forecast"
_LOCK = RLock()
_active: str | None = None


def _settings(body: dict) -> dict:
    allowed = {"symbol", "as_of", "close", "mode", "lookback", "samples", "temperature", "top_p", "seed"}
    if (not isinstance(body, dict) or set(body) - allowed
            or not all(isinstance(body.get(key), str) for key in ("symbol", "as_of"))):
        raise ValueError("请指定股票代码、实际截止日与收盘价。")
    symbol = api._symbol(body["symbol"])
    day = api._date(body["as_of"])
    mode = body.get("mode", "fusion")
    if mode not in ("fusion", "kronos"):
        raise ValueError("请选择多专家融合或 Kronos。")
    params = model.PARAMETERS | {k: v for k, v in body.items() if k in model.PARAMETERS}
    for key in ("lookback", "samples"):
        if type(params[key]) is not int or params[key] not in (128, 256, 512):
            raise ValueError("历史窗口及采样数仅支持 128、256、512。")
    if type(params["seed"]) is not int or not 0 <= params["seed"] <= 2147483647:
        raise ValueError("随机种子超出范围。")
    for key, value, limit in (("temperature", params["temperature"], 2), ("top_p", params["top_p"], 1),
                              ("close", body.get("close"), math.inf)):
        if type(value) not in (float, int) or not math.isfinite(value) or not 0 < value <= limit:
            raise ValueError(f"{key} 超出范围。")
    return {"symbol": symbol, "as_of": day, "close": body["close"], "mode": mode, "parameters": params}


def _folder(run_id: str) -> Path:
    if not re.fullmatch(r"\d{8}-\d{6}-\d{6}-\d{8}-stock-forecast-(?:[a-f0-9]{7,12}|NO_GIT)", run_id):
        raise latent_api.RouteError(404, "unknown_forecast", "找不到该预测任务。")
    return latent_api._safe(ARTIFACT_RUNS_ROOT, ARTIFACT_RUNS_ROOT / run_id / "reports")


def _status(run_id: str) -> dict:
    folder = _folder(run_id)
    # A Windows reader can race the worker's atomic replace, including within submit().
    with _LOCK:
        status = latent_api._read(latent_api._safe(folder, folder / "forecast_status.json"))
        active = _active
    if status.get("run_id") != run_id:
        raise latent_api.RouteError(404, "unknown_forecast", "找不到该预测任务。")
    if status["status"] in {"running", "queued"} and run_id != active:
        status.update(status="failed", message="服务重启中断了预测，请重新执行。")
    return status


def history(symbol: str, as_of: str) -> dict:
    """List jobs for precisely the active symbol and historical close date."""
    runs = []
    for root in sorted(ARTIFACT_RUNS_ROOT.glob(f"*-{as_of.replace('-', '')}-{TASK}-*"), reverse=True):
        if not (root / "reports/forecast_status.json").is_file():
            continue
        job = _status(root.name)
        if job["symbol"] == symbol and job["as_of"] == as_of:
            runs.append(job)
    return {"runs": runs}


def read(run_id: str) -> dict:
    """Return a validated job or restore its immutable result without resampling."""
    job = _status(run_id)
    if job["status"] != "completed":
        return job
    folder = _folder(run_id)
    path = latent_api._safe(folder, folder / "forecast.json")
    raw = path.read_bytes()
    model._check_sha(sha256(raw).hexdigest(), job["sha256"], path.name)
    archive = json.loads(raw)
    if archive["run_id"] != run_id or archive["config"] != {k: job[k] for k in archive["config"]}:
        raise ValueError("预测记录身份不一致。")
    result = model._validate_result(archive["request"], archive["result"])
    prediction = model.stock_chart_research._prediction(
        result, job["symbol"], [{"time": job["as_of"], "close": job["close"]}])
    prediction["fusion"] = archive["fusion"]
    prediction["run_id"] = run_id
    prediction["validation"]["inference_triggered_by_chart"] = True
    return {**job, "prediction": prediction}


def _execute(job: dict, config: dict) -> None:
    global _active
    started = monotonic()
    folder = _folder(job["run_id"])

    def update(status: str, progress: int, message: str) -> None:
        job.update(status=status, progress=progress, message=message, elapsed=round(monotonic() - started, 2))
        with _LOCK:
            write_json(folder / "forecast_status.json", job)

    try:
        from . import stock_forecast_fusion

        day, symbol = job["as_of"], job["symbol"]
        update("running", 8, "核验收盘价、历史量价与未来交易日历")
        frame, market, _, _, _ = api._warehouse_series(api._security(symbol), day, day)
        bars, _ = api._bars(frame, market, day, day)
        chart = {"symbol": symbol, "bars": bars}
        if not math.isclose(model._last_bar(chart)["close"], job["close"], rel_tol=1e-8):
            raise ValueError("图表收盘价与原价仓不一致，请重新载入。")
        request, proof = model._input(chart, None, parameters=job["parameters"])
        update("running", 30, f"Kronos 正在生成 {job['parameters']['samples']} 条路径")
        result = model._infer(request)
        prediction = model._set_forecast(chart, result)["research"]["prediction"]
        job.update(device=result["resource"]["actual_device"], quality_status=prediction["status"])
        update("running", 80, "核验采样与专家证据")
        fusion = stock_forecast_fusion.for_chart(prediction, symbol, day, job["mode"])
        path = folder / "forecast.json"
        write_json(path, {"schema": "khquant_stock_path_v1", "run_id": job["run_id"], "config": config,
                          "request": request, "references": proof, "result": result, "fusion": fusion})
        job["sha256"] = model._sha(path)
        update("completed", 100, prediction["reason"])
    except Exception as error:
        LOG.exception("Stock forecast failed for %s", job["run_id"])
        update("failed", 100, f"预测不可用：{str(error)[:320]}")
    finally:
        with _LOCK:
            _active = None


def submit(body: dict) -> dict:
    """Deduplicate concurrent requests, keeping explicit reruns as separate archives."""
    global _active
    config = _settings(body)
    with _LOCK:
        if _active:
            job = _status(_active)
            if all(job[key] == value for key, value in config.items()):
                return job
            raise latent_api.RouteError(409, "forecast_busy", "另一项个股预测正在使用 GPU，请稍后重试。")
        ctx = create_run_context(task=TASK, as_of_date=config["as_of"], config=config,
                                 data_version=stable_hash([config["symbol"], config["as_of"], config["close"]]),
                                 seed=config["parameters"]["seed"])
        job = {**config, "run_id": ctx.run_id, "created_at": ctx.created_at, "status": "queued", "progress": 0,
               "message": "已提交预测", "device": "CUDA", "elapsed": 0}
        write_json(_folder(ctx.run_id) / "forecast_status.json", job)
        _active = ctx.run_id
        try:
            Thread(target=_execute, args=(dict(job), config), name=TASK, daemon=True).start()
        except RuntimeError as error:
            _active = None
            raise latent_api.RouteError(503, "forecast_start_failed", "启动预测任务失败。") from error
        return job
