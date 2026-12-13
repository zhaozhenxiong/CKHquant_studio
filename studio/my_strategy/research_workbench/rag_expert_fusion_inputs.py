"""Load causally bounded component forecasts for the expert–RAG development comparison."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.paths import artifact_run_dir
from my_strategy.core.run_context import stable_hash
from my_strategy.latent_quant.domestic_runner import BASELINE_ID, FrozenInputs, _sha
from . import rag_shadow
from .rag_shadow_jobs import _engineering_inputs
from .rag_shadow_scoring import _NUMERIC, _latest_label, load_scorer, score_day


EXPERT_RUN = "knn60-multimodal40-full-v1"
EXPERT_ARM = "knn60_multimodal40"
EXPERT_RELEASE = "tuned-hybrid-0000000000000000"
EXPERT_VERSION = "0000000000000000000000000000000000000000000000000000000000000000"
_KEYS = ["date", "stock"]
_QUANTILES = ("q10", "q50", "q90")
_FOLDS = (
    ("oos_1", "2025-03-03", "2025-09-30"),
    ("oos_2", "2025-10-09", "2026-03-31"),
    ("oos_3", "2026-04-01", rag_shadow.DEVELOPMENT_END),
)


def _slice(start: str, end: str) -> list[tuple]:
    if not "2025-03-03" <= start <= end <= rag_shadow.DEVELOPMENT_END:
        raise ValueError("融合开发只允许读取批准的开发日期范围。")
    return [("date", ">=", pd.Timestamp(start)), ("date", "<=", pd.Timestamp(end))]


def _assert_window(report: dict, fold: str, start: str, end: str) -> None:
    first, last = (pd.Timestamp(report[key]).date().isoformat()
                   for key in ("evaluation_start", "evaluation_end"))
    if report["period"] != fold or (first, last) != (start, end):
        raise ValueError(f"{fold} 的冻结预测范围与授权开发范围不一致。")


def _assert_keys(table: pd.DataFrame, description: str) -> None:
    if (table.empty or table[_KEYS].isna().any(axis=None) or table.duplicated(_KEYS).any()
            or not table["stock"].str.fullmatch(r"[0-9]{6}\.(SH|SZ)").all()):
        raise ValueError(f"{description} 缺少唯一且有效的股票交易日键。")


def _decision_component(table: pd.DataFrame, name: str) -> pd.Series:
    """Verify source ranks before taking their calibrated, unranked Q50."""
    fields = [f"{name}_{q}" for q in _QUANTILES]
    low, middle, high = table[fields].to_numpy(dtype=float).T
    valid = np.isfinite(low) & np.isfinite(middle) & np.isfinite(high) & (low <= middle) & (middle <= high)
    scores = table[fields[1]].where(valid)
    rank = scores.groupby(table["date"]).rank(method="average", pct=True)
    if not np.allclose(rank, table[f"{name}_rank"], atol=1e-12, rtol=0, equal_nan=True):
        raise ValueError(f"{name} 校准后的分位数无法复现归档的同日排名。")
    return scores


def _expert_fold(root: Path, manifest: dict, fold: str, start: str, end: str,
                 roster: pd.Index) -> tuple[pd.DataFrame, dict]:
    boundaries = _slice(start, end)
    report_file = root / f"reports/{fold}.json"
    report = rag_shadow._read(report_file)
    _assert_window(report, fold, start, end)
    last_label = _latest_label(report, start)
    hybrid_file = root / f"models/{fold}/hybrid.json"
    model = rag_shadow._read(hybrid_file)
    knn = model["knn"]["signal"]
    if (model["engine"] != EXPERT_ARM or knn["update_rule"] != "label_end_strictly_before_signal_date"
            or knn["scaler"] != "initial_train_only"
            or report["hybrid"]["rank"] != "same_date_finite_calibrated_q50_average_pct"):
        raise ValueError(f"{fold} 缺少线上 KNN 和多模态的时点契约。")
    path = root / f"backtests/{fold}/{EXPERT_ARM}_predictions.parquet"
    digest = _sha(path)
    if digest != manifest["prediction_sha256"][fold]:
        raise ValueError(f"{fold} 专家归档预测与冻结证据哈希不一致。")
    columns = [*_KEYS, *(f"{name}_{field}" for name in ("knn", "multimodal") for field in (*_QUANTILES, "rank"))]
    table = pd.read_parquet(path, columns=columns, filters=boundaries)
    _assert_keys(table, f"{fold} 专家预测")
    scores = table[_KEYS].assign(knn_score=_decision_component(table, "knn"),
                                 multimodal_score=_decision_component(table, "multimodal"))
    return scores.loc[scores["stock"].isin(roster)].reset_index(drop=True), {
        "run_id": root.name, "fold": fold, "last_calibration_label": last_label,
        "predictions_sha256": digest, "report_sha256": _sha(report_file), "hybrid_manifest_sha256": _sha(hybrid_file),
        "multimodal_fusion_sha256": _sha(root / f"models/{fold}/fusion.json"),
        "knn_outcome_maturity": knn["update_rule"], "rank_input": "calibrated_component_q50",
    }


def _rag_fold(relative: Path, absolute: Path, archive_hashes: dict, fold: str, start: str, end: str,
              roster: pd.Index) -> tuple[pd.DataFrame, dict]:
    boundaries = _slice(start, end)
    scorer = load_scorer(relative, absolute, fold=fold)
    _assert_window({**scorer.manifest, "period": fold}, fold, start, end)
    relative_file = relative / f"backtests/{fold}/numeric_predictions.parquet"
    absolute_file = absolute / f"models/{fold}/absolute/optimization_forecasts.parquet"
    relative_hash = _sha(relative_file)
    if relative_hash != archive_hashes[f"{fold}/numeric"]:
        raise ValueError(f"{fold} RAG 相对预测哈希与优化归档不一致。")
    series = pd.read_parquet(relative_file, columns=[*_KEYS, *_QUANTILES, "rag_used"], filters=boundaries)
    gross = pd.read_parquet(absolute_file, columns=[*_KEYS, *_QUANTILES], filters=boundaries)
    _assert_keys(series, f"{fold} RAG 相对预测")
    _assert_keys(gross, f"{fold} 独立绝对预测")
    features = pd.read_parquet(relative / "data_snapshots/feature-panel.parquet", filters=boundaries,
                               columns=[*_KEYS, "signal_eligible", *_NUMERIC])
    features = features.loc[features["stock"].isin(roster)]
    actual = pd.concat([score_day(scorer, part, when.date().isoformat())
                        for when, part in features.groupby("date", sort=True)], ignore_index=True)
    actual = actual.set_index(_KEYS).sort_index()
    differences = {}
    for name, original, columns in (
        ("relative", series, _QUANTILES), ("absolute", gross, tuple(f"absolute_{q}" for q in _QUANTILES)),
    ):
        original = original.loc[original["stock"].isin(roster)].set_index(_KEYS).sort_index()
        if not actual.index.equals(original.index):
            raise ValueError(f"{fold} RAG {name} 双版本评分股票日键不一致。")
        expected = original[list(_QUANTILES)].to_numpy(dtype=float)
        observed = actual[list(columns)].to_numpy(dtype=float)
        if not np.allclose(observed, expected, atol=1e-8, rtol=0):
            raise ValueError(f"{fold} RAG {name} 预测复算失败。")
        differences[name] = float(np.max(np.abs(observed - expected)))
        if name == "relative" and not original["rag_used"].equals(actual["rag_available"].rename("rag_used")):
            raise ValueError(f"{fold} RAG 结构回退状态无法复算。")
    return actual.reset_index()[[*_KEYS, "q50", "absolute_q50", "rag_available"]].rename(columns={"q50": "rag_score"}), {
        "relative_run_id": relative.name, "absolute_run_id": absolute.name, "scorer": scorer.manifest,
        "last_calibration_label": scorer.last_label_end, "relative_forecasts_sha256": relative_hash,
        "absolute_forecasts_sha256": _sha(absolute_file), "forecast_max_absolute_difference": differences,
    }


def _retrieval_timing(relative: Path, start: str, end: str) -> dict:
    path = relative / "data_snapshots/neighbor-evidence.parquet"
    audit = pd.read_parquet(path, columns=["date", "neighbor_date", "neighbor_label_end"],
                            filters=[*_slice(start, end), ("mode", "=", "numeric")])
    if audit.empty or not (audit["neighbor_date"].lt(audit["neighbor_label_end"])
                           & audit["neighbor_label_end"].lt(audit["date"])).all():
        raise ValueError("开发窗口的纯量价近邻缺少严格早于查询日的成熟标签。")
    return {"sha256": _sha(path), "audited_numeric_neighbors": len(audit), "strict_label_maturity": True}


def load_development() -> tuple[FrozenInputs, pd.DataFrame, pd.DataFrame, dict]:
    """Return the fixed 120-stock execution tape and independent development predictions.

    The expert components are genuine per-fold OOS predictions. The 68/32 policy
    was selected later, so their new combination is a development diagnostic.
    No realized evaluation labels are loaded from the three prediction archives.
    """
    expert = artifact_run_dir(EXPERT_RUN, create=False)
    relative = artifact_run_dir(rag_shadow.SOURCE_STUDY, create=False)
    absolute = artifact_run_dir(rag_shadow.REFERENCE, create=False)
    baseline = artifact_run_dir(BASELINE_ID, create=False) / "data_snapshots"
    fallback_path = expert / "reports/expert_production_fallback.json"
    fallback = rag_shadow._read(fallback_path)
    if (rag_shadow._read(expert / "status.json")["status"] != "completed"
            or fallback["run_id"] != EXPERT_RUN or fallback["arm"] != EXPERT_ARM
            or fallback["data_source_run_id"] != BASELINE_ID or fallback["direct_archive"] is not True):
        raise ValueError("缺少与现行 68/32 基线对应的冻结专家预测来源。")
    optimization = rag_shadow._read(absolute / "reports/rag-optimization.json")
    if optimization["locked_history"] is not None:
        raise ValueError("已有锁定历史结果的优化运行不属于本次研发来源。")
    start, end = _FOLDS[0][1], _FOLDS[-1][2]
    data = _engineering_inputs(start, end)
    roster = data.roster.index
    if not roster.is_unique or len(roster) != rag_shadow.SCOPE_COUNT:
        raise ValueError("融合研发需要唯一且固定的 120 股池。")
    _assert_keys(data.frame, "融合研发行情面板")
    bench_path = baseline / "benchmark.parquet"
    close = pd.read_parquet(bench_path, columns=["date", "close"], filters=_slice(start, end)).set_index("date")["close"]
    if not close.index.is_unique or not np.isfinite(close.reindex(data.sessions)).all():
        raise ValueError("融合研发缺少完整的沪深 300 收盘基准。")
    data = replace(data, benchmark_close=close.reindex(data.sessions))
    core_keys = pd.MultiIndex.from_frame(data.frame[_KEYS])
    experts, rags, folds = [], [], []
    for fold, first, last in _FOLDS:
        exp, exp_info = _expert_fold(expert, fallback, fold, first, last, roster)
        rag, rag_info = _rag_fold(relative, absolute, optimization["development"]["source_prediction_sha256"],
                                  fold, first, last, roster)
        sessions = data.sessions[(data.sessions >= first) & (data.sessions <= last)]
        expected = pd.DatetimeIndex(sessions)
        for part in (exp, rag):
            if (not expected.equals(pd.DatetimeIndex(part["date"].unique()).sort_values())
                    or not pd.MultiIndex.from_frame(part[_KEYS]).isin(core_keys).all()):
                raise ValueError(f"{fold} 的日期或股票超出同池执行面板。")
        experts.append(exp)
        rags.append(rag)
        support = exp[_KEYS].merge(rag[_KEYS], on=_KEYS, how="outer", validate="one_to_one", indicator=True)
        folds.append({"fold": fold, "start": first, "end": last, "sessions": len(sessions),
                      "forecast_coverage": {str(k): int(v) for k, v in support["_merge"].value_counts().items()},
                      "rag_retrieval_available_rows": int(rag["rag_available"].sum()), "expert": exp_info, "rag": rag_info})
    if sum(fold["sessions"] for fold in folds) != len(data.sessions):
        raise ValueError("开发窗切分缺少交易日或有重叠。")
    provenance = {
        "study_scope": "retrospective_development_diagnostic", "independent_forward": False,
        "date_bound": end, "folds": folds, "roster_count": len(roster), "roster_sha256": stable_hash(roster.tolist()),
        "expert_release_id": EXPERT_RELEASE, "expert_model_version": EXPERT_VERSION,
        "expert_policy": {"knn_weight_pct": 68, "multimodal_weight_pct": 32,
                          "selection_basis": "current_fixed_policy_selected_after_development_windows"},
        "expert_source_manifest_sha256": _sha(fallback_path),
        "market_source": {"run_id": BASELINE_ID, "sha256": {
            name: _sha(baseline / name) for name in ("panel.parquet", "market_status.parquet", "roster.parquet", "benchmark.parquet")}},
        "rag_feature_panel_sha256": _sha(relative / "data_snapshots/feature-panel.parquet"),
        "retrieval": _retrieval_timing(relative, start, end),
    }
    return data, pd.concat(experts, ignore_index=True), pd.concat(rags, ignore_index=True), provenance
