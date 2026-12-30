"""Identity, evidence and compact read models shared by the four V3 views."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from urllib.parse import parse_qs

import numpy as np
import pandas as pd

from my_strategy.core.run_context import stable_hash

from . import adaptive_evolution as evolution
from . import adaptive_inputs as inputs
from . import latent_api, research_queue, v2_center

LOG = logging.getLogger(__name__)
ERRORS = (OSError, KeyError, TypeError, ValueError, IndexError, latent_api.RouteError)
FACTORS = evolution.adaptive_scores.fusion.FACTORS
EXPERTS = ("knn", "multi", "rag")
SYMBOL = re.compile(r"[0-9]{6}\.(SH|SZ|BJ)")
SCORE_WEIGHTS = {
    "excess": 25,
    "drawdown": 15,
    "sharpe": 10,
    "calmar": 10,
    "stability": 10,
    "market": 10,
    "cost": 10,
    "recent": 5,
    "reliability": 5,
}


def _receipt(run_id, task):
    root = latent_api._run_folder(run_id)
    meta = latent_api._read(inputs.expert_replay._file(root, "metadata.json"))
    status = latent_api._read(inputs.expert_replay._file(root, "status.json"))
    if (
        meta["task"] != task
        or meta["run_id"] != run_id
        or status["run_id"] != run_id
        or status["status"] != "completed"
        or meta["config"].get("research_only") is not True
        or meta["config_hash"] != stable_hash(meta["config"])
    ):
        raise ValueError("指定版本未完成或登记信息不一致。")
    return root, meta, status


def _identity(run_id):
    root, meta, index = _receipt(run_id, "adaptive-evolution")
    request = meta["config"]["request"]
    if (
        index["key"] != stable_hash(request)
        or meta["data_version"] != index["key"]
        or set(index["files"]) != set(evolution.FILES)
    ):
        raise ValueError("研究回执与来源不一致。")
    data = latent_api._read(v2_center._verified(root, "reports/summary.json", index["files"]["summary.json"]))
    source = request["source"]
    if (
        data["run_id"] != run_id
        or data["request"] != request
        or data["policy"] != request["policy"]
        or data["research_only"] is not True
        or data["development_only"] is not True
        or any(data[k] != source[k] for k in ("model_id", "package_id", "as_of"))
        or data["as_of"] != meta["as_of_date"]
        or data["end"] != source["end"]
        or not data["history"]
        or data["history"][-1]["date"] != data["as_of"]
        or data["history"][-1]["fold"] != "live"
    ):
        raise ValueError("研究日期、策略包或模型不一致。")
    return data, index, meta


def report(run_id: str | None = None) -> dict:
    """Read a verified archived summary or require exact current source and implementation."""
    current = run_id is None
    pointer = latent_api._read(evolution.INDEX) if current else None
    if current:
        if not pointer:
            raise ValueError("尚无已完成的自适应研究。")
        run_id = pointer["run_id"]
    if not isinstance(run_id, str) or not latent_api.ID.fullmatch(run_id) or "-adaptive-evolution-" not in run_id:
        raise ValueError("无效的自适应研究编号。")
    data, index, _ = _identity(run_id)
    if current and (pointer != index or data["request"] != evolution.request_for(inputs.binding())):
        raise ValueError("研究正在等待同日同版收盘证据。")
    folder, meta, status = _receipt(data["study_run"], "adaptive-study")
    if (
        meta["config"]["portfolio_source"] != data["package_id"]
        or meta["config"]["policy"] != data["policy"]
        or status["config_hash"] != meta["config_hash"]
        or data["study_digest"] != status["report_sha256"]
    ):
        raise ValueError("开发复验的策略或版本不符。")
    study = latent_api._read(v2_center._verified(folder, "reports/summary.json", data["study_digest"]))
    if study["run_id"] != data["study_run"] or any(
        data[k] != study[k]
        for k in (
            "policy",
            "profiles",
            "start",
            "end",
            "period",
            "top_n",
            "winner",
            "research_only",
            "development_only",
        )
    ):
        raise ValueError("复验结果与自适应研究不一致。")
    _, meta, receipt = _receipt(data["score_run"], "adaptive-scores")
    if (
        stable_hash(receipt) != data["score_receipt"]
        or meta["config_hash"] != receipt["config_hash"]
        or receipt["policy"] != data["policy"]
        or receipt["as_of"] != data["as_of"]
        or meta["config"]["source"]["params"] != data["params"]
        or any(meta["config"]["source"].get(k) != v for k, v in data["request"]["source"].items())
    ):
        raise ValueError("评分与策略来源不一致。")
    return data


def _evidence(data, name):
    root, _, status = _receipt(data["run_id"], "adaptive-evolution")
    return v2_center._verified(root, "reports/" + name, status["files"][name])


def _signal(data, name):
    root, _, receipt = _receipt(data["score_run"], "adaptive-scores")
    if stable_hash(receipt) != data["score_receipt"]:
        raise ValueError("评分版本已变化。")
    return v2_center._verified(root, name, receipt["files"][name])


def allocation(params: dict, coverage: float) -> dict:
    """Convert within-expert KNN share and effective RAG coverage to portfolio-wide score shares."""
    k = params["knn_weight_pct"] / 100
    r = params["rag_weight_pct"] / 100
    if not all(0 <= v <= 1 for v in (k, r, coverage)):
        raise ValueError("权重或覆盖率越界。")

    def shares(rag):
        return {"knn": k * (1 - rag), "multi": (1 - k) * (1 - rag), "rag": rag, "factors": 0.0, "base": 0.0}

    return {"nominal": shares(r), "effective": shares(r * coverage)}


@lru_cache(maxsize=8)
def _weights(path, digest, day, knn_pct, rag_pct):
    frame = pd.read_parquet(
        path,
        columns=[
            "date",
            "stock",
            "knn",
            "multi",
            "rag",
            "base",
            "knn_v2",
            "knn_confidence",
            "multi_confidence",
            "rag_mean_similarity",
        ],
    )
    if frame.empty or frame.stock.duplicated().any() or not frame.date.eq(pd.Timestamp(day)).all():
        raise ValueError("当日股票池无法核对。")
    valid = frame.rag.notna()
    k = knn_pct / 100
    r = valid.astype(float) * rag_pct / 100
    baseline = (frame.knn * k + frame.multi * (1 - k)) * (1 - r) + frame.rag.fillna(0) * r
    if not np.allclose(baseline, frame.base, atol=1e-10, rtol=0):
        raise ValueError("正式评分与逐股贡献不符。")

    def mean(name):
        value = frame[name].mean()
        return float(value) if pd.notna(value) else None

    return {
        "pool": len(frame),
        "with_rag": int(valid.sum()),
        "old_knn_ties": int(frame.knn.value_counts().max()),
        "knn_unique": int(frame.knn_v2.nunique()),
        "confidence": {
            "knn": mean("knn_confidence"),
            "multi": mean("multi_confidence"),
            "rag": mean("rag_mean_similarity"),
        },
    }


def summary(data):
    p = data["params"]
    path = _signal(data, "signals/close.parquet")
    stats = _weights(path, data["score_receipt"], data["as_of"], p["knn_weight_pct"], p["rag_weight_pct"])
    if stats["pool"] != data["coverage"]["live"] or stats["with_rag"] != data["coverage"]["rag_scored"]:
        raise ValueError("研究覆盖与实际股票池不符。")
    latest = data["history"][-1]
    weights = latest["weights"]
    adaptive = {k: weights[k] for k in EXPERTS} | {
        "factors": sum(weights[k] for k in FACTORS),
        "base": latest["base_weight"],
    }
    if min(adaptive.values()) < 0 or abs(sum(adaptive.values()) - 1) > 2e-6:
        raise ValueError("当日分配合计不符。")
    source = data["request"]["source"]
    result = {
        k: data[k]
        for k in (
            "run_id",
            "model_id",
            "package_id",
            "score_run",
            "study_run",
            "as_of",
            "start",
            "end",
            "period",
            "top_n",
            "winner",
            "overlap",
            "coverage",
            "params",
            "policy",
            "research_only",
            "replays",
        )
    }
    observations = data.get("observations") or {"A18": data["forward"]}
    return result | {
        "status": "ready",
        "last": latest,
        "stats": stats,
        "adaptive": adaptive,
        **allocation(p, stats["with_rag"] / stats["pool"]),
        "revision": source["revision"],
        "ledger": source["ledger"],
        "round_id": source["round_id"],
        "observations": {
            k: {i: v for i, v in obs.items() if i not in ("summaries", "files")} for k, obs in observations.items()
        },
        "profiles": [
            {
                k: v[k]
                for k in (
                    "id",
                    "label",
                    "net_return",
                    "delta",
                    "drawdown",
                    "passed",
                    "wins",
                    "offsets",
                    "affected_paths",
                    "reasons",
                )
            }
            for v in data["profiles"]
        ],
    }


def archive():
    """Use only completed research roots. Never infer score dates from filenames."""
    records, invalid = [], 0
    for root in sorted(latent_api.RUNS.glob("*-adaptive-evolution-*"), reverse=True):
        try:
            d, _, meta = _identity(root.name)
            records.append(
                {
                    "run_id": root.name,
                    "as_of": d["as_of"],
                    "created": meta["created_at"],
                    "model_id": d["model_id"],
                    "revision": d["request"]["source"]["revision"],
                    "policy": d["policy"],
                    "winner": d["winner"],
                    "forward": d["forward"]["status"],
                }
            )
        except ERRORS:
            invalid += 1
    return {"records": records, "incomplete": invalid}


def quality(data):
    details = latent_api._read(_evidence(data, "diagnostics.json"))["folds"]["oos_2"]
    trajectory = latent_api._read(_signal(data, "reports/trajectory.json"))
    if trajectory["history"][-1]["date"] != data["as_of"]:
        raise ValueError("反馈轨迹不属于该收盘日。")
    signals = details["signals"]
    diag = {}
    for name in [*EXPERTS, *FACTORS]:
        source = {"knn": "knn_v2", "multi": "multi_v2", "rag": "rag_rank"}.get(name, "f_" + name)
        signal = signals[source]
        corr = {
            k: v for k, v in signal["correlation"].items() if k.startswith("f_") and k != source and v is not None
        }
        peer = max(corr, key=lambda i: abs(corr[i]), default=None)
        diag[name] = {
            "horizons": signal["horizons"],
            "peer": peer,
            "correlation": corr.get(peer),
            "ablation": details["ablation"].get(source),
        }
    return {"feedback": trajectory["history"][-1]["feedback"], "diagnostics": diag}


def rating(profile, base, recent, coverage):
    """Parallel research rating. Does not participate in promotion or model selection."""

    def scaled(gap, unit):
        return float(0.5 + 0.5 * np.tanh(gap / unit))

    values = {
        k: scaled(profile[k] - base[k], unit)
        for k, unit in (
            ("excess", 0.10),
            ("drawdown", 0.05),
            ("sharpe", 1.0),
            ("calmar", 1.0),
            ("regime_win", 0.25),
        )
    }
    values["market"] = values.pop("regime_win")
    values["stability"] = float(
        np.mean([1.0 if x > 1e-10 else 0.0 if x < -1e-10 else 0.5 for x in profile["differences"]])
    )
    values["cost"] = (
        scaled(base["turnover"] - profile["turnover"], 0.05)
        + scaled(
            (base["normal_return"] - base["stress_return"])
            - (profile["normal_return"] - profile["stress_return"]),
            0.03,
        )
    ) / 2
    values["recent"] = scaled(recent, 0.05)
    values["reliability"] = (
        coverage * (1 - profile["affected_paths"] / (profile["offsets"] + 2)) if profile["valid"] else 0
    )
    if not all(np.isfinite(v) and 0 <= v <= 1 for v in values.values()):
        raise ValueError("研究评分证据越界。")
    points = {k: round(values[k] * weight, 3) for k, weight in SCORE_WEIGHTS.items()}
    return {"points": points, "total": round(sum(points.values()), 2), "recent_delta": recent}


def ratings(data):
    folder = latent_api._run_folder(data["study_run"])
    study = latent_api._read(v2_center._verified(folder, "reports/summary.json", data["study_digest"]))
    recent = {}
    for row in study["profiles"]:
        filename = "arm_" + row["id"] + ".json"
        arm = latent_api._read(v2_center._verified(folder, "reports/" + filename, study["files"][filename]))
        values = np.asarray(arm["curve"], dtype=float)
        if (
            arm["run_id"] != data["study_run"]
            or len(values) < 20
            or arm["rows"][0]["id"] != row["id"]
            or not np.isclose(np.prod(1 + values) - 1, row["net_return"])
        ):
            raise ValueError("默认起点曲线与账本不符。")
        recent[row["id"]] = float(np.prod(1 + values[-20:]) - 1)
    base = next(r for r in study["profiles"] if r["id"] == "A0")
    signals = latent_api._read(_evidence(data, "diagnostics.json"))["folds"]["oos_2"]["signals"]
    if study["search"] != data["search"]:
        raise ValueError("第一折选定配方与回放不一致。")
    scores = {}
    for r in study["profiles"]:
        name = r["id"]
        # The two first-fold optimizers mix the selected score with fully covered A0.
        # Missing entries in either signal propagate through this arithmetic.
        source = study["search"][name]["arm"] if name in ("TPE", "NSGA") else name
        if source != name and signals["A0"]["coverage"] != 1:
            raise ValueError("原评分缺失，无法核实混合配方覆盖。")
        coverage = signals[source]["coverage"]
        scores[name] = rating(r, base, recent[name] - recent["A0"], coverage)
    return scores


def stock_rows(data, symbols):
    """Read one verified close, keeping missing symbols visible in the caller's original order."""
    wanted = set(symbols)
    if (
        not 1 <= len(symbols) <= 100
        or len(wanted) != len(symbols)
        or not all(SYMBOL.fullmatch(s) for s in symbols)
    ):
        raise ValueError("请提供 1 至 100 个不重复且含交易所的股票代码。")
    items = latent_api._read(_evidence(data, "stocks.json"))
    if items["run_id"] != data["run_id"]:
        raise ValueError("股票证据与报告不符。")
    rows = [r for r in items["stocks"] if r["stock"] in wanted]
    by_symbol = {r["stock"]: r for r in rows}
    if len(rows) != len(by_symbol) or any(r["date"] != data["as_of"] for r in rows):
        raise ValueError("股票日期或数量不符。")
    return {s: by_symbol.get(s) for s in symbols}


def handle_get(handler, query, view):
    from . import adaptive_settings

    read_only = handler.server.release.get("read_only", True)
    settings = None
    try:
        params = parse_qs(query, keep_blank_values=True, strict_parsing=True)
        if set(params) - ({"run", "stock", "symbols"} if view == "summary" else {"run"}) or any(
            len(v) != 1 or not v[0] for v in params.values()
        ):
            raise ValueError("不支持该研究查询。")
        run = params.get("run", [None])[0]
        if view == "history":
            if params:
                raise ValueError("版本列表不接受筛选参数。")
            return handler._json(200, archive())
        settings = adaptive_settings.public(read_only=bool(read_only or run))
        if not run:
            job = latent_api._read(evolution.QUEUE)
            state = research_queue.status(evolution.QUEUE, job)["state"]
            if state in ("running", "starting", "stalled"):
                stage = job.get("attempts", {}).get(job.get("key"), {}).get("stage")
                return handler._json(
                    200, {"status": "running", "settings": settings, "message": stage or "正在准备研究。"}
                )
        data = report(run)
        if not run and state in ("failed", "interrupted", "retrying") and job.get("request") == data["request"]:
            return handler._json(
                200, {"status": "failed", "settings": settings, "message": "同版研究任务未完成，请检查任务记录。"}
            )
        if view == "extensions":
            from .adaptive_extensions import extensions

            return handler._json(200, extensions(data))
        if view == "detail":
            if not run:
                raise ValueError("历史查询需要明确运行编号。")
            result = evolution._read_result(
                latent_api._read(latent_api._run_folder(run) / "status.json"), data["request"]
            )
            return handler._json(200, result | {"can_run": False})
        result = summary(data) | {"settings": settings, "pinned": bool(run)}
        if view == "diagnostics":
            result.update(
                quality(data), ratings=ratings(data), rating_weights=SCORE_WEIGHTS, search=data.get("search", {})
            )
        elif "symbols" in params:
            if "stock" in params:
                raise ValueError("不能同时指定多股与单股。")
            keys = ("as_of", "run_id", "revision", "model_id", "package_id", "research_only", "status", "ledger")
            result = {k: result[k] for k in keys} | {"stocks": stock_rows(data, params["symbols"][0].split(","))}
        elif "stock" in params:
            symbol = params["stock"][0]
            result["stock"] = stock_rows(data, [symbol])[symbol]
        return handler._json(200, result)
    except ERRORS:
        LOG.info("Cannot verify V3 context for %s", view, exc_info=True)
        return handler._json(
            409 if query else 200,
            {
                "status": "stale",
                "settings": settings,
                "message": "未找到同日同版的完整研究记录。请核对研究编号和证据。",
            },
        )
