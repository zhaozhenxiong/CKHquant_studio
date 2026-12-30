"""Apply one pinned V2 development winner to both frozen and daily stock projections."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import expert_replay, latent_api, trend_policy, v2_center, v2_rotation_expert

KEYS = trend_policy.KEYS


def verified(data: dict, record: dict) -> dict | None:
    """An absent binding denotes a legacy archive. Reject incomplete or mismatched new bindings."""
    if "trend_policy" not in data:
        return None
    receipt = data["trend_policy"]
    root = latent_api._run_folder(receipt["run_id"])
    report = latent_api._read(v2_center._verified(root, "reports/summary.json", receipt["report_sha256"]))
    status = latent_api._read(expert_replay._file(root, "status.json"))
    if (status != {**receipt, "status": "completed"} or report.get("development_only") is not True
            or report["round_id"] != record["run_id"] or report["trend"] != record["trend"]
            or report["expert_id"] != data["sources"]["experts"] or report["case_id"] != data["sources"]["cases"]
            or receipt["mode"] not in set(trend_policy.MODES) - {"legacy"}
            or any(report[k] != v for k, v in receipt.items() if k != "report_sha256")
            or report["mode"] != report["ranking"][0]["mode"]):
        raise ValueError("冻结趋势方案与已验证的开发记录不一致。")
    for name in ("research_workbench/trend_continuous.py", "validation/trend_continuous.py",
                 "research_workbench/trend_policy.py", "research_workbench/v2_fusion.py",
                 "research_workbench/expert_promotion_policy.py", "research_workbench/v2_experts.py",
                 "latent_quant/knn_backend.py"):
        if report["code"][name] != expert_replay._sha(Path(__file__).parents[1] / name):
            raise ValueError(f"趋势评分实现已变更，请重新生成研究版本 {name}。")
    return receipt


def history(paths: list[Path]) -> pd.DataFrame:
    """Read only the daily cross-sectional evidence. Never restart streaks at a file boundary."""
    pieces = []
    for path in paths:
        rows = pd.read_parquet(path, columns=["date", *trend_policy.SHARES]).drop_duplicates()
        if rows.date.duplicated().any() or (pieces and pieces[-1].date.max() >= rows.date.min()):
            raise ValueError("趋势评分历史同日冲突或窗口重叠。")
        pieces.append(rows)
    return pd.concat(pieces, ignore_index=True)


def project(data, record, rows, prior_files, fit_before, *, queries=None):
    """Compute trend inputs for one verified interval. Only a new release may change modes."""
    decision = verified(data, record)
    if decision is None:
        legacy = trend_policy.combine(rows, mode="legacy")
        return legacy[KEYS + ["trend"]]
    mode = decision["mode"]
    if mode == "continuous":
        panel, _ = v2_rotation_expert.load_panel(record["standard"])
        if queries is None:
            queries = panel.loc[panel.date.isin(rows.date.unique())]
        keep = rows.supertrend_eligible.eq(True) if "supertrend_eligible" in rows else rows.knn_rank.notna()
        if keep.any():
            predicted = trend_policy.continuous_inputs(rows.loc[keep], panel, queries, decision["device"],
                                                       fit_before=fit_before)
            rows = rows[KEYS].merge(predicted, on=KEYS, how="left", validate="one_to_one")
        else:
            rows = rows.assign(knn_method="unavailable", knn_confidence=0.)
    elif "knn_method" not in rows:
        rows = rows.assign(knn_method="unknown")
    parts = trend_policy.combine(rows, mode=mode, history=history(prior_files))
    return parts[KEYS + [key for key in parts if key == "trend" or key.startswith("trend_")]]


def attach(scores: pd.DataFrame, parts: pd.DataFrame) -> pd.DataFrame:
    """Join the up-state subset without dropping other stocks or losing the daily denominators."""
    out = scores.merge(parts, on=KEYS, how="left", validate="one_to_one")
    if out.trend.count() != parts.trend.count():
        raise ValueError("趋势评分与行情股票日不一致。")
    if "trend_mode" in parts:
        for key in ("trend_mode", "trend_pool_size", *trend_policy.SHARES):
            out[key] = out.groupby("date")[key].transform("first")
        out["trend_reason"] = out.trend_reason.fillna("excluded")
        for key in ("trend_knn_weight", "trend_multimodal_weight"):
            out[key] = out[key].fillna(0.)
    return out
