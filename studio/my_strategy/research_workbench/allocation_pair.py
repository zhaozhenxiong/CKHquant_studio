"""Independently reconstruct the allocation reference from frozen V2 multimodal ranks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import latent_api, stock_score_v2_tail as daily, trend_policy, trend_release, v2_center, v2_fusion
from .allocation_inputs import DEV, KEYS, completed, sha

RANKS = ["trend_knn_rank", "trend_multimodal_rank", "trend_multimodal_tie_share"]


def _rebuild(frame: pd.DataFrame, ranks: pd.DataFrame) -> pd.DataFrame:
    """Recalibrate the multi arm over the full prefix, never with continuous-arm weights."""
    raw = frame[KEYS].merge(ranks, how="left", on=KEYS, validate="one_to_one", indicator=True)
    if len(raw) != len(ranks) or not raw._merge.eq("both").all():
        raise ValueError("多模态对照缺少同版股票日。")
    inputs = raw[KEYS].assign(knn_rank=raw.trend_knn_rank, multimodal_rank=raw.trend_multimodal_rank)
    parts = trend_policy.combine(inputs, mode="multi")
    if not np.allclose(parts.trend_multimodal_tie_share, raw.trend_multimodal_tie_share,
                       rtol=0, atol=1e-12, equal_nan=True):
        raise ValueError("多模态股票池与同分保护证据不一致。")
    # lagged_skill uses only target labels with label_end strictly before each signal.
    result = v2_fusion.blend(frame.assign(trend=parts.trend.to_numpy()))
    return result[KEYS + ["trend", "regime", "regime_trend_weight"]]


def _center(data: dict, receipt: dict) -> Path:
    root = latent_api._run_folder(data["run_id"])
    return v2_center._verified(root, "signals/stocks.parquet", receipt["files"]["stocks.parquet"])


def _match(rebuilt: pd.DataFrame, reference: pd.DataFrame) -> None:
    joined = rebuilt.merge(reference.dropna(subset=["multi"]), on=KEYS, how="inner", validate="one_to_one")
    if (len(joined) != len(rebuilt) or len(joined) != reference.multi.count()
            or not np.array_equal(joined.trend_x, joined.trend_y, equal_nan=True)
            or not np.allclose(joined.regime, joined.multi, rtol=0, atol=1e-11)):
        raise ValueError("封存的多模态对照未能逐股逐日复现。")


def verify(data: dict, receipt: dict, report: dict) -> str:
    """Require exact development trend scores and the same fused scores as the sealed allocation input."""
    folder, meta, digest = completed(report["input_id"], "allocation-inputs")
    root, development, version = completed(report["development_id"], "trend-development")
    trend_release.verified(data, daily.frozen.rounds.load(data["round_id"]))
    if (digest != report["input_sha256"] or version != data["trend_policy"]["report_sha256"]
            or development["mode"] != "continuous" or meta["development_sha256"] != version):
        raise ValueError("连续融合与多模态对照版本不一致。")
    base = pd.read_parquet(v2_center._verified(root, "signals/base.parquet", development["base_sha256"]))
    ranks = pd.read_parquet(_center(data, receipt), columns=KEYS + RANKS)
    rebuilt = _rebuild(base, ranks)
    frames = [pd.read_parquet(v2_center._verified(folder, f"signals/{fold}.parquet", meta["files"][fold]),
                              columns=KEYS + ["multi", "trend"]) for fold in DEV]
    _match(rebuilt, pd.concat(frames, ignore_index=True))
    return sha(Path(__file__))


def project(data, item, stage, frozen_path, tail, history, scores):
    """Project the verified pair using the pinned center, frozen period and complete forward history."""
    if item["pair_sha256"] != sha(Path(__file__)) or data["trend_policy"]["mode"] != "continuous":
        raise ValueError("多模态配对算法或评分版本已改变。")
    trend_release.verified(data, daily.frozen.rounds.load(data["round_id"]))
    _, receipt = daily.frozen._published(stage)
    paths = [_center(data, receipt), frozen_path, tail[0]]
    end = scores.date.max()
    if pd.Timestamp(tail[2]["end"]) < end:
        raise ValueError("配对观察区间与封存尾段不匹配。")
    labels = history.loc[history.date.le(end), KEYS + ["target", "label_end"]].copy()
    labels["target"] = labels.target.where(labels.label_end.lt(end))
    # A rehearsal may end before the cumulative tail. Read only the prefix
    # requested, without writing a shorter snapshot over the sealed archive.
    base = daily._prefix(data, frozen_path, None, labels)
    filters = [("date", "<=", end)]
    fields = [key for key in base if key not in ("target", "label_end")]
    suffix = pd.read_parquet(tail[0], columns=fields, filters=filters)
    extended = suffix.merge(labels, on=KEYS, validate="one_to_one")
    if len(extended) != len(suffix) or base.date.max() >= suffix.date.min() or suffix.date.max() != end:
        raise ValueError("配对观察区间与历史股票日不一致。")
    frame = pd.concat([base, extended], ignore_index=True)
    ranks = pd.concat([pd.read_parquet(path, columns=KEYS + RANKS, filters=filters) for path in paths], ignore_index=True)
    rebuilt = _rebuild(frame, ranks)
    pair = scores.assign(continuous_arm=scores.regime).drop(columns=["regime", "trend", "regime_trend_weight"])
    pair = pair.merge(rebuilt, on=KEYS, how="left", validate="one_to_one")
    if not pair.regime.between(0, 1).all():
        raise ValueError("多模态前向对照评分不完整。")
    return pair
