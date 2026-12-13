"""Bind completed hybrid research scores to a historical replay version."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.run_context import stable_hash
from . import expert_replay as replay, latent_api
from .runner import write_json

MANIFEST = "reports/expert_historical_replay.json"
MODE = "frozen_historical_scores"
ARM = "knn60_multimodal40"


def read_manifest(root: Path, report: dict) -> dict:
    """Validate the sealed score files and derive the same version for older runs."""
    if (report.get("training_engine") != ARM or report.get("run", {}).get("run_id") != root.name
            or report.get("decision", {}).get("state") != "research_only"):
        raise ValueError("来源不是已封存的混合专家历史研究。")
    config_path = replay._file(root, "config/study.json")
    config = latent_api._read(config_path)
    archived = latent_api._read(replay._file(root, "prediction_evidence.json"))
    hashes = archived.get("files")
    key = report.get("prediction_key")
    if (not key or not isinstance(hashes, dict) or key != archived.get("prediction_key")
            or key != config.get("prediction_key") or stable_hash(hashes) != report.get("prediction_evidence_sha256")):
        raise ValueError("历史预测清单与训练报告不一致。")
    trend = config.get("trend_training")
    if trend != report.get("trend_training"):
        raise ValueError("SuperTrend 训练报告与封存参数不一致。")
    accounts = ("normal", "double")
    versions, sessions, files = [], [], {}
    for fold in replay._reported_folds(report):
        name = fold["period"]
        first, last = (replay._day(fold[field][:10]) for field in ("evaluation_start", "evaluation_end"))
        label_end = replay._fit_end(fold)
        if (name not in latent_api.FOLDS or label_end >= first or last < first
                or (versions and first <= versions[-1]["valid_through"])
                or not set(accounts).issubset(fold.get("arms", {}).get(ARM, {}).get("execution", {}))):
            raise ValueError("历史评分的分折、成本账本或标签时点无法核验。")
        relative = f"backtests/{name}/{ARM}_predictions.parquet"
        path = replay._file(root, relative)
        evidence = hashes.get(relative) or {}
        digest = replay._sha(path)
        if evidence.get("sha256") != digest or evidence.get("size_bytes") != path.stat().st_size:
            raise ValueError(f"{name} 历史评分文件与封存哈希不符。")
        rows = pd.read_parquet(path, columns=["date", "stock", "score"])
        days = pd.to_datetime(rows["date"], errors="raise").dt.strftime("%Y-%m-%d")
        if (days.isna().any() or not days.between(first, last).all() or rows.assign(date=days).duplicated(["date", "stock"]).any()):
            raise ValueError(f"{name} 历史评分日期超界或有重复股票日。")
        # A conditioned archive still records sessions when the upward pool is empty.
        valid_dates = sorted((days if trend else days.loc[np.isfinite(rows["score"])]).unique().tolist())
        if not valid_dates:
            raise ValueError(f"{name} 缺少可回放的历史评分。")
        versions.append({"run_id": root.name, "fold": name, "valid_from": first, "valid_through": last,
                         "training_max_label_date": label_end, "available_at": None})
        sessions.extend(valid_dates)
        files[relative] = digest
    if not sessions:
        raise ValueError("历史研究缺少可回放的评分区间。")
    identity = {
        "schema_version": 1, "replay_mode": MODE, "run_id": root.name, "arm": ARM,
        "research_report_sha256": replay._sha(replay._report_path(root)),
        "config_sha256": replay._sha(config_path), "prediction_evidence_sha256": report["prediction_evidence_sha256"],
        "model_versions": versions, "historical_sessions": sessions, "predictions_sha256": files,
    }
    if trend:
        from .expert_blend_policy import BlendPolicy

        BlendPolicy(trend["knn_weight_pct"])
        identity["trend_training"] = trend
    result = identity | {"model_version": stable_hash(identity)}
    path = root / MANIFEST
    if path.exists() and latent_api._read(replay._file(root, MANIFEST)) != result:
        raise ValueError("历史回放版本与已登记的封存内容不一致。")
    return result


def seal(root: Path) -> None:
    """Seal the serialized report used later by replay readers."""
    report = latent_api._read(replay._report_path(root))
    write_json(root / MANIFEST, read_manifest(root, report))
