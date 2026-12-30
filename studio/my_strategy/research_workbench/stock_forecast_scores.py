"""Point-in-time folds from the full-pool research archive, not live trading signals."""

from __future__ import annotations

from functools import lru_cache
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.run_context import stable_hash
from my_strategy.model_registry.expert_fallback import HYBRID_ARM
from . import expert_full_rag_panel as panel, expert_replay, expert_research, latent_api
from .expert_full_rag_historical_scores import MATURITY, RECOMPUTED


LOG = logging.getLogger(__name__)
EXPERTS = ("knn", "multimodal")
ARCHIVE_ERRORS = (OSError, ValueError, KeyError, TypeError, latent_api.RouteError)


def _number(value) -> float | None:
    return float(value) if pd.notna(value) and math.isfinite(value) else None


@lru_cache(maxsize=8)
def _verified(path: Path, digest: str, revision: tuple) -> None:
    if expert_replay._sha(path) != digest:
        raise ValueError("评分文件与冻结摘要不一致。")


@lru_cache(maxsize=12)
def _daily(path: Path, digest: str, revision: tuple, day: str, columns: tuple) -> pd.DataFrame:
    _verified(path, digest, revision)
    # Never read the target, evaluation outcome or next entry price from expert files.
    frame = pd.read_parquet(path, columns=["date", "stock", *columns], filters=[("date", "=", pd.Timestamp(day))])
    if frame["stock"].isna().any() or not frame["stock"].is_unique or not frame["date"].eq(pd.Timestamp(day)).all():
        raise ValueError("评分截面存在无效标的或日期。")
    return frame.set_index("stock")


def _read(folder: Path, relative: str, digest: str, day: str, columns: tuple) -> pd.DataFrame:
    path = expert_replay._file(folder, relative)
    stat = path.stat()
    return _daily(path, digest, (stat.st_ino, stat.st_size, stat.st_mtime_ns), day, columns)


def _experts(meta: dict, day: str) -> tuple[pd.DataFrame, dict]:
    root, report, config, scope = panel.source_scope(meta["source_run_id"])
    if any(meta[key] != value for key, value in scope.items()):
        raise ValueError("专家归档与 RAG 绑定的来源、窗口或版本不同。")
    folds = [name for name, win in scope["windows"].items() if win["start"] <= day <= win["end"]]
    if len(folds) != 1:
        raise ValueError("当日没有唯一的样本外折。")
    fold = folds[0]
    fit = expert_replay._fit_end(next(row for row in report["folds"] if row["period"] == fold))
    if fit >= day:
        raise ValueError("专家拟合标签未在预测日前成熟。")
    proof = latent_api._read(expert_replay._file(root, expert_research.PREDICTION_EVIDENCE))
    key = report["prediction_key"]
    if (not key or key != config["prediction_key"] or key != proof["prediction_key"]
            or stable_hash(proof["files"]) != report["prediction_evidence_sha256"]):
        raise ValueError("逐折专家预测清单与训练来源不一致。")
    relative = f"backtests/{fold}/{HYBRID_ARM}_predictions.parquet"
    digest = proof["files"][relative]["sha256"]
    columns = tuple(f"{name}_{field}" for name in EXPERTS for field in ("rank", "q50", "raw_q50"))
    return _read(root, relative, digest, day, columns), {
        "source": root.name, "sha256": digest, "fit_label_end": fit, "fold": fold,
    }


def _rag(meta: dict, day: str, symbol: str, ranks: pd.Series) -> dict:
    proof = meta["retrieval"]
    if (proof["label_maturity_policy"] != MATURITY or proof["label_verification"] != RECOMPUTED
            or proof["index_revision"] != meta["index_revision"] or proof["index_latest_date"] < day):
        raise ValueError("RAG 索引或标签时点证据不可用。")
    columns = ("rag_q50", "rag_latest_label_end", "rag_neighbors", "rag_mean_similarity", "rag_reason")
    frame = _read(latent_api._run_folder(meta["run_id"]), panel.SCORES, meta["scores_sha256"], day, columns)
    mature = pd.to_datetime(frame["rag_latest_label_end"]).lt(pd.Timestamp(day))
    available = frame["rag_q50"].notna()
    if (available & ~mature).any():
        raise ValueError("当日 RAG 截面包含未成熟近邻。")
    qualified = (frame["rag_neighbors"].ge(proof["min_cases"]) & frame["rag_reason"].eq("ok")
                 & np.isfinite(frame["rag_q50"]))
    if (available & ~qualified.fillna(False)).any():
        raise ValueError("当日 RAG 截面的近邻数量或资格未通过。")
    if symbol not in frame.index:
        raise ValueError("当日 RAG 截面缺少该股票。")
    row = frame.loc[symbol]
    valid = ranks.between(0, 1, inclusive="right")
    # Match the eligible cross-section used by expert_full_rag_panel.blend.
    values = frame["rag_q50"].reindex(ranks.index).where(valid)
    rank = _number(values.rank(pct=True).get(symbol))
    reason = "当日 RAG 排名不可用。" if rank is None else ""
    if row["rag_reason"] == "evidence_window_unavailable":
        reason = f"缺少有效的 {proof['window']} 日历史相似窗口。"
    elif row["rag_reason"] == "insufficient_mature_neighbors":
        reason = "成熟的相似案例不足。"
    return {
        "rank": rank, "score": _number(row["rag_q50"]), "neighbors": int(row["rag_neighbors"]),
        "similarity": _number(row["rag_mean_similarity"]), "source": meta["run_id"],
        "sha256": meta["scores_sha256"], "index_revision": meta["index_revision"],
        "latest_label_end": pd.Timestamp(row["rag_latest_label_end"]).date().isoformat() if mature[symbol] else None,
        "reason": reason, "retrieval_reason": row["rag_reason"], "window": proof["window"],
    }


def scores(symbol: str, as_of: str) -> dict:
    """Read one session's reconstructed research ranks and five-session excess q50s.

    No stale-date substitution. A missing archive or failed binding returns explicit gaps.
    Dates refer to the original signal close, not publication of the retrospective study.
    """
    day = expert_replay._day(as_of)
    result = {name: {"source": None, "rank": None, "score": None, "reason": "当日无完整全池评分归档。",
                     "as_of": day, "basis": "reconstructed_oof"} for name in (*EXPERTS, "rag")}
    try:
        selected = next((item for item in panel.catalog() if item["scope"] == "main_star"
                         and item["mode"] == "standard" and item["start"] <= day <= item["end"]), None)
        if not selected:
            return result
        meta = panel.metadata(selected["run_id"])
        frame, identity = _experts(meta, day)
        if symbol not in frame.index:
            raise ValueError("当日专家截面缺少该股票。")
        row = frame.loc[symbol]
        for name in EXPERTS:
            rank, score = _number(row[f"{name}_rank"]), _number(row[f"{name}_q50"])
            ok = rank is not None and 0 < rank <= 1 and score is not None
            result[name].update(identity, rank=rank if ok else None, score=score if ok else None,
                                raw_q50=_number(row[f"{name}_raw_q50"]), reason="" if ok else "当日专家评分不可用。")
        result["rag"].update(_rag(meta, day, symbol, frame["knn_rank"]))
    except ARCHIVE_ERRORS as error:
        LOG.warning("Forecast expert evidence unavailable: %s %s: %s", symbol, day, error)
        for leg in result.values():
            if leg["source"] is None:
                leg["reason"] = str(error) if isinstance(error, ValueError) else "当日评分来源缺失或核验失败。"
    return result
