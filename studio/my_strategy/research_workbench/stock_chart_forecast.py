"""Produce and restore the optional price forecast for an explicit single-stock replay."""

from __future__ import annotations

from hashlib import file_digest, sha256
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd

from my_strategy.core.paths import DATA_ROOT
from my_strategy.core.run_context import stable_hash
from . import expert_tail_replay, latent_api, stock_chart_research
from .runner import write_json


LOG = logging.getLogger(__name__)
SCHEMA = "khquant_single_stock_forecast_evidence_v1"
PARAMETERS = {"lookback": 128, "horizon": 5, "samples": 128, "seed": 42,
              "device": "cuda", "temperature": 0.8, "top_p": 0.9}
KLC_ROOT = DATA_ROOT / "raw/workbench_universe/20261120/hfq-market"
KLC_FILE = "sina_klc_market_reference.parquet"
KLC_MANIFEST = "sina_klc_market_manifest.json"
KLC_SOURCE = "https://finance.sina.com.cn/realstock/company/{symbol}/hisdata_klc2/klc_kl.js"
OHLCV = (*stock_chart_research.PRICES, "volume", "amount")


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _check_sha(actual: str, expected: str, label: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{64}", expected or "") or actual != expected:
        raise ValueError(f"冻结证据哈希不一致：{label}。")


def _last_bar(chart: dict) -> dict:
    _, closed = stock_chart_research._validate_bars(chart.get("bars") or [])
    if not closed:
        raise ValueError("当前回放没有可作为预测锚点的真实收盘。")
    return closed[-1]


def _revision_path(revision: dict, name: str) -> tuple[Path, str]:
    proof = revision[name]
    path = latent_api._safe(DATA_ROOT, Path(proof["path"]))
    return path, proof["sha256"]


def _references(as_of: str, revision: dict | None) -> list[tuple[Path, str, str]]:
    manifest_path = KLC_ROOT / KLC_MANIFEST
    content = manifest_path.read_bytes()
    manifest = json.loads(content)
    if manifest["source"] != KLC_SOURCE:
        raise ValueError("新浪原价来源清单不符。")
    baseline_sha = manifest["files"][KLC_FILE]["sha256"]
    files = [(KLC_ROOT / KLC_FILE, baseline_sha, sha256(content).hexdigest())]
    if as_of <= manifest["time_scope"]["end"]:
        return files
    if revision is not None:
        path, expected = _revision_path(revision, "execution_reference")
        tail_manifest, manifest_sha = _revision_path(revision, "tail_manifest")
    else:
        _, path, _ = expert_tail_replay._tail_evidence_paths()
        tail_manifest = path.parent / "manifest.json"
        expected = None
        manifest_sha = None
    raw_manifest = tail_manifest.read_bytes()
    digest = sha256(raw_manifest).hexdigest()
    if manifest_sha is not None:
        _check_sha(digest, manifest_sha, tail_manifest.name)
    tail_sha = json.loads(raw_manifest)["files"][path.name]
    if expected is not None:
        _check_sha(tail_sha, expected, path.name)
    return [*files, (path, tail_sha, digest)]


def _calendar(revision: dict | None) -> tuple[pd.DatetimeIndex, dict]:
    if revision is not None:
        path, expected = _revision_path(revision, "calendar")
        scope = revision["calendar"].get("scope")
    else:
        path, expected = latent_api._calendar_path(), None
        scope = None
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if expected is not None and scope is None:
        _check_sha(digest, expected, path.name)
    calendar = pd.read_csv(io.BytesIO(raw))
    dates = pd.to_datetime(calendar["date"], format="%Y-%m-%d", errors="raise")
    if dates.isna().any() or dates.duplicated().any() or not calendar["is_trading_day"].isin([0, 1]).all():
        raise ValueError("已核验交易日历存在空值、重复交易日期或无效标记。")
    sessions = pd.DatetimeIndex(dates[calendar["is_trading_day"].eq(1)]).sort_values()
    proof = {"source": path.name, "sha256": digest}
    if scope is not None:
        # Same date material as expert_tail_replay._window_digest, from the
        # already-snapshotted bytes used to choose the future sessions below.
        scoped = sessions[(sessions >= scope["start"]) & (sessions <= scope["end"])]
        _check_sha(stable_hash(scoped.strftime("%Y-%m-%d").tolist()), expected, path.name)
        proof.update(replay_scope=scope, replay_scope_sha256=expected)
    return sessions, proof


def _input(chart: dict, revision: dict | None, *, parameters: dict | None = None) -> tuple[dict, list[dict]]:
    settings = parameters or PARAMETERS
    symbol = chart["symbol"]
    last = _last_bar(chart)
    as_of = last["time"]
    references, evidence = [], []
    for path, digest, manifest_sha in _references(as_of, revision):
        with path.open("rb") as handle:
            _check_sha(file_digest(handle, "sha256").hexdigest(), digest, path.name)
            handle.seek(0)
            frame = pd.read_parquet(handle, columns=["stock", "date", *OHLCV, "source"],
                                    filters=[("stock", "=", symbol)])
        dates = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
        if dates.isna().any():
            raise ValueError("冻结日线来源含无效记录日期。")
        frame["date"] = dates
        references.append(frame.loc[dates.le(pd.Timestamp(as_of))])
        evidence.append({"path": path.relative_to(DATA_ROOT).as_posix(), "sha256": digest,
                         "manifest_sha256": manifest_sha, "source": "sina_klc_reported"})
    observations = pd.concat(references, ignore_index=True).drop_duplicates()
    if observations["date"].duplicated().any():
        raise ValueError("冻结原价包含内容冲突的同日行情。")
    observations = observations.sort_values("date").tail(settings["lookback"]).copy()
    if len(observations) < settings["lookback"]:
        raise ValueError(f"新浪原价冻结样本不足 {settings['lookback']} 根。")
    if not observations["source"].eq("sina_klc_reported").all():
        raise ValueError("预测历史缺少受支持的新浪未复权来源。")
    cut = pd.Timestamp(as_of)
    end = observations.iloc[-1]
    if end["date"] != cut or not math.isclose(float(end["close"]), last["close"], rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError("冻结预测输入截止或末收盘与回放行情不一致。")
    observations[list(OHLCV)] = observations[list(OHLCV)].apply(pd.to_numeric, errors="raise")
    if (not np.isfinite(observations[list(OHLCV)].to_numpy(dtype=float)).all()
            or observations[list(OHLCV)].le(0).any(axis=None)):
        raise ValueError("新浪原价样本缺少有效未复权价格、成交股数或人民币成交额。")
    sessions, calendar = _calendar(revision)
    if not observations["date"].isin(sessions).all():
        raise ValueError("历史行情日期超出已核验交易日历。")
    future = sessions[sessions > cut][:PARAMETERS["horizon"]]
    if len(future) != PARAMETERS["horizon"]:
        raise ValueError("已核验交易日历无法提供截止后的五个交易日。")
    available = sessions[(sessions >= observations["date"].iloc[0]) & (sessions <= future[-1])]
    calendar["history_and_forecast_sessions_sha256"] = stable_hash(available.strftime("%Y-%m-%d").tolist())
    observations["date"] = observations["date"].dt.strftime("%Y-%m-%d")
    request = {"symbol": symbol, "as_of": as_of, "calendar": calendar, "parameters": dict(settings),
               "history": observations.loc[:, ["date", *OHLCV]].to_dict("records"),
               "future_dates": future.strftime("%Y-%m-%d").tolist()}
    return request, evidence


def _worker(request: dict | list[dict]) -> dict | list[dict]:
    interpreter = os.environ.get("KCPREDICT_PYTHON", "").strip()
    if not Path(interpreter).is_file():
        raise ValueError("未配置已安装的独立 KCPredict Python 运行时。")
    worker = Path(__file__).with_name("stock_chart_forecast_worker.py")
    try:
        process = subprocess.run(
            [interpreter, "-I", "-B", str(worker)], input=json.dumps(request, allow_nan=False).encode("utf-8"),
            capture_output=True, timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as error:
        raise ValueError("KCPredict 离线推理超过 180 秒。") from error
    if process.returncode:
        reason = process.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"KCPredict 离线推理失败：{reason[:320] or process.returncode}。")
    return json.loads(process.stdout)


def _validate_result(request: dict, result: dict) -> dict:
    expected = request["parameters"]
    cutoff = result.get("input", {})
    identity = result.get("identity", {})
    settings = identity.get("parameters", {})
    if not result.get("forecast") and result.get("quality", {}).get("valid_samples") == 0:
        raise ValueError("全部采样路径未通过量价检查，无法计算分位区间。")
    if (cutoff.get("rows") != expected["lookback"] or cutoff.get("history_end") != request["as_of"]
            or cutoff.get("history_start") != request["history"][0]["date"]
            or identity.get("future_dates") != request["future_dates"]
            or identity.get("calendar") != {"identity": request["calendar"], "verified": True}
            or any(settings.get(key) != value for key, value in expected.items() if key != "device")
            or len(result.get("samples") or []) != expected["samples"]
            or not str(result.get("resource", {}).get("actual_device", "")).startswith("cuda:")
            or not cutoff.get("data_sha256") or len(identity.get("assets") or []) != 4):
        raise ValueError("冻结预测返回的行情、日历或模型身份不一致。")
    return result


def _infer(request: dict) -> dict:
    return _validate_result(request, _worker(request))


def _set_forecast(chart: dict, forecast: dict) -> dict:
    bars = [] if forecast.get("status") == "unavailable" else [_last_bar(chart)]
    prediction = stock_chart_research._prediction(forecast, chart["symbol"], bars)
    chart.setdefault("research", {})["prediction"] = prediction
    return chart


def restore(root: Path, chart: dict) -> dict:
    """Read a forecast published by this run and keep the archived ledger intact."""
    proof = chart.get("forecast_artifact")
    if not proof:
        return chart
    try:
        path = latent_api._safe(root, root / stock_chart_research.PREDICTION_FILE)
        raw = path.read_bytes()
        _check_sha(sha256(raw).hexdigest(), proof["sha256"], path.name)
        forecast = json.loads(raw)
        evidence = forecast["khquant_evidence"]
        expected = _last_bar(chart)["time"] if evidence["as_of"] is not None else None
        if (evidence["schema"] != SCHEMA or evidence["replay_run_id"] != root.name
                or evidence["symbol"] != chart["symbol"] or evidence["as_of"] != expected):
            raise ValueError("冻结预测与本次回放的标的、日期或运行标识不一致。")
        return _set_forecast(chart, forecast)
    except (KeyError, OSError, TypeError, ValueError, latent_api.RouteError) as error:
        chart.setdefault("research", {})["prediction"] = stock_chart_research._empty_prediction(
            "unavailable", f"冻结预测工件校验失败：{error}",
        )
        return chart


def attach(root: Path, chart: dict, *, revision: dict | None = None) -> dict:
    """Publish once per explicit single-stock task without making forecast a ledger dependency."""
    if chart.get("forecast_artifact"):
        return restore(root, chart)
    evidence = {"schema": SCHEMA, "replay_run_id": root.name, "symbol": chart.get("symbol"), "as_of": None}
    path = root / stock_chart_research.PREDICTION_FILE
    if path.is_file():
        chart["forecast_artifact"] = {"path": stock_chart_research.PREDICTION_FILE,
                                      "schema": SCHEMA}
        try:
            chart["forecast_artifact"]["sha256"] = _sha(path)
        except OSError as error:
            LOG.warning("Single-stock price forecast could not be read for %s: %s", root.name, error)
        return restore(root, chart)
    try:
        evidence["as_of"] = _last_bar(chart)["time"]
        request, references = _input(chart, revision)
        evidence.update(references=references, **{key: request[key] for key in ("future_dates", "calendar", "parameters")})
        evidence["history_sha256"] = sha256(json.dumps(request["history"], sort_keys=True, allow_nan=False)
                                           .encode("utf-8")).hexdigest()
        forecast = _infer(request)
        _set_forecast(chart, forecast)
    except Exception as error:
        LOG.info("Single-stock price forecast unavailable for %s", root.name, exc_info=True)
        reason = f"本次冻结预测不可用：{error}"
        forecast = {"status": "unavailable", "symbol": chart.get("symbol"), "reason": reason}
        chart.setdefault("research", {})["prediction"] = stock_chart_research._empty_prediction("unavailable", reason)
    try:
        write_json(path, {**forecast, "khquant_evidence": evidence})
        chart["forecast_artifact"] = {"path": stock_chart_research.PREDICTION_FILE, "sha256": _sha(path),
                                      "schema": SCHEMA, "as_of": evidence["as_of"]}
    except (OSError, TypeError, ValueError) as error:
        LOG.warning("Single-stock price forecast could not be archived for %s: %s", root.name, error)
        chart.setdefault("research", {})["prediction"] = stock_chart_research._empty_prediction(
            "unavailable", "本次预测工件无法封存，保留已生成的回放账本。",
        )
    return chart
