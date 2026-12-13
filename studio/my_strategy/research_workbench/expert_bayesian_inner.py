"""Reconstruct historical inner hybrid scores with explicit training and label cutoffs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.paths import artifact_run_dir
from my_strategy.core.run_context import create_run_context, make_run_id, stable_hash
from my_strategy.latent_quant import models, signal_experts

from . import expert_hybrid_study as hybrid, expert_replay, expert_research, latent_api
from .runner import _write_table, write_json

TASK = "expert-bayesian-inner"
REPORT = "reports/expert_bayesian_inner.json"
KEYS = ["date", "stock"]
PANEL_COLUMNS = [*KEYS, "label_end", "target", "signal_eligible", "close", "high", "low", "volume"]
QUANTILES = list(models.QUANTILE_COLUMNS)


def _reconstruct_block(frame: pd.DataFrame, native: pd.DataFrame, boundary: dict, chunk: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    fitted, requested = (boundary[kind] for kind in ("trained", "out_of_fold"))
    start, end = pd.Timestamp(requested["start"]), pd.Timestamp(requested["end"])
    train = frame.loc[frame["date"].between(pd.Timestamp(fitted["start"]), pd.Timestamp(fitted["end"]))
                      & frame["label_end"].lt(start)]
    block = native.loc[native["date"].between(start, end)].copy()
    if train.empty or block.empty or models._sample_evidence(train) != fitted or models._sample_evidence(block) != requested:
        raise ValueError("归档内层的训练样本或折外区间与原分段证据不一致。")
    row_index = frame.set_index(KEYS).index.get_indexer(pd.MultiIndex.from_frame(block[KEYS]))
    if (row_index < 0).any():
        raise ValueError("内层折外股票日缺少冻结输入。")
    rows = frame.iloc[row_index]
    for key in ("label_end", "target"):
        if not np.array_equal(rows[key].to_numpy(), block[key].to_numpy()):
            raise ValueError(f"内层 {key} 与冻结面板不一致。")
    if not rows["label_end"].gt(rows["date"]).all():
        raise ValueError("内层样本标签必须晚于对应的信号日。")
    result = signal_experts.forecast_experts(
        train, rows, names=(hybrid.KNN_ARM,), knn_device="cpu", knn_query_chunk=chunk,
    )[hybrid.KNN_ARM]
    block[QUANTILES] = result.quantiles
    return block, train, result.evidence


def _fit_and_score(first: pd.DataFrame, second: pd.DataFrame, candidates: list[dict], train: pd.DataFrame,
                   second_start: pd.Timestamp, outer_start: pd.Timestamp, fixed_training_end: str) -> tuple[pd.DataFrame, dict]:
    if (first.empty or second.empty or first["date"].max() >= second_start or second["date"].min() != second_start
            or not second["label_end"].lt(outer_start).all() or not train["label_end"].lt(second_start).all()
            or pd.Timestamp(fixed_training_end) >= second_start):
        raise ValueError("内层校准、评分训练或外层评估的标签时点相交。")
    arms = sorted(set().union(*(weights.keys() for weights in candidates)))
    if not arms or any(not weights or any(value <= 0 or not np.isfinite(value) for value in weights.values())
                       or not np.isclose(sum(weights.values()), 1) for weights in candidates):
        raise ValueError("冻结多模态内层的权重搜索范围无法核验。")
    native_columns = {arm: [f"{arm}_{name}" for name in QUANTILES] for arm in arms}
    cols = [*QUANTILES, *(key for names in native_columns.values() for key in names)]
    fit = first.loc[first["label_end"].lt(second_start) & np.isfinite(first[cols]).all(axis=1)]
    if fit.empty or not np.isfinite(fit["target"]).all():
        raise ValueError("第二内层评分之前没有完整且已成熟的校准标签。")
    first_raw = {arm: fit[names].to_numpy(dtype=float) for arm, names in native_columns.items()}
    second_raw = {arm: second[names].to_numpy(dtype=float) for arm, names in native_columns.items()}
    weights = min(candidates, key=lambda item: (expert_research._pinball(fit, expert_research._fuse(item, first_raw)), len(item)))
    labels = fit["target"].to_numpy(dtype=float)
    fused_raw = np.vstack((expert_research._fuse(weights, first_raw), expert_research._fuse(weights, second_raw)))
    knn_raw = np.vstack((fit[QUANTILES].to_numpy(dtype=float), second[QUANTILES].to_numpy(dtype=float)))
    fused, fusion_calibration = models._calibrate(fused_raw, labels)
    knn, knn_calibration = models._calibrate(knn_raw, labels)
    knn_table = models._prediction_table(knn, second.index).assign(date=second["date"])
    native_table = models._prediction_table(fused, second.index).assign(date=second["date"])
    scores = second[[*KEYS, "label_end"]].join(hybrid._blend_predictions(knn_table, native_table))

    # The maximum known label is an upper bound; the engine may use a smaller same-state neighbor set.
    observed_labels = pd.DatetimeIndex(pd.concat([train["label_end"], second["label_end"]]).unique()).sort_values()
    cutoffs = observed_labels.searchsorted(second["date"], side="left") - 1
    if (cutoffs < 0).any():
        raise ValueError("内层 KNN 评分没有可追溯的先前标签边界。")
    fixed = max(pd.Timestamp(fixed_training_end), fit["label_end"].max())
    scores["fixed_training_max_label_date"] = fixed
    scores["knn_online_label_date_upper_bound"] = observed_labels[cutoffs]
    scores["training_max_label_date_upper_bound"] = scores[["fixed_training_max_label_date", "knn_online_label_date_upper_bound"]].max(axis=1)
    if not scores["training_max_label_date_upper_bound"].lt(scores["date"]).all():
        raise ValueError("内层 KNN 或多模态学习截止越过了信号时点。")
    return scores, {
        "weights": weights, "selection_rows": len(fit), "selection_days": fit["date"].nunique(),
        "immature_label_rows": int(first["label_end"].ge(second_start).sum()),
        "complete_mature_rows_excluded": int(first["label_end"].lt(second_start).sum()) - len(fit),
        "selection_last_label": fit["label_end"].max().date().isoformat(),
        "calibration": {"knn": knn_calibration, "multimodal": fusion_calibration},
    }


def run(source_run_id: str, *, run_id: str | None = None) -> Path:
    """Seal an independent numerical reconstruction for historical research."""
    source, archived, config = expert_replay._source(source_run_id)
    if (archived.get("training_engine") != hybrid.ARM or config.get("training_engine") != hybrid.ARM
            or config.get("knn", {}).get("query_chunk", 0) < 1):
        raise ValueError("需要具有固定计算口径的已完成原生混合研究。")
    files, digests = expert_replay._data_files(source, config)
    manifest = expert_replay._file(source, expert_research.PREDICTION_EVIDENCE)
    evidence = latent_api._read(manifest)
    pins = evidence.get("files", {})
    if (not archived.get("prediction_key") or config.get("prediction_key") != archived["prediction_key"]
            or evidence.get("prediction_key") != archived["prediction_key"]
            or stable_hash(pins) != archived.get("prediction_evidence_sha256")):
        raise ValueError("冻结内层预测清单与原研究不一致。")
    folds = expert_replay._reported_folds(archived)
    if len(folds) < 2:
        raise ValueError("历史内层数值重建需有至少两个已封存对应外层窗口。")
    tapes = {}
    for fold in folds:
        relative = f"backtests/{fold['period']}/inner_oof.parquet"
        path = expert_replay._file(source, relative)
        if pins.get(relative) != {"sha256": expert_replay._sha(path), "size_bytes": path.stat().st_size}:
            raise ValueError(f"{fold['period']} 的原始内层评分指纹不符。")
        tapes[fold["period"]] = path

    run_id = run_id or make_run_id(TASK, config["end"])
    if not latent_api.ID.fullmatch(run_id) or artifact_run_dir(run_id, create=False).exists():
        raise ValueError("内层研究运行号无效或已存在。")
    identity = {
        "source_run_id": source_run_id, "arm": hybrid.ARM, "source_inputs": digests,
        "source_report_sha256": expert_replay._sha(expert_replay._report_path(source)),
        "native_inner_manifest_sha256": expert_replay._sha(manifest),
        "native_inner_sha256": {period: pins[path.relative_to(source).as_posix()]["sha256"] for period, path in tapes.items()},
        "knn_query_chunk": config["knn"]["query_chunk"], "knn_device": "cpu",
        "code_sha256": {path.name: expert_replay._sha(path) for path in (
            Path(__file__), Path(expert_research.__file__), Path(hybrid.__file__), Path(signal_experts.__file__),
            Path(models.__file__), Path(signal_experts.__file__).with_name("knn_backend.py"),
        )},
    }
    context = create_run_context(task=TASK, as_of_date=config["end"], config=identity,
                                 data_version=stable_hash(digests), seed=config["seed"], run_id=run_id)
    root = context.run_dir()
    status = root / "status.json"
    write_json(status, {"status": "running", "phase": "load_frozen_panel", "run_id": run_id})
    try:
        frame = pd.read_parquet(files["panel.parquet"], columns=PANEL_COLUMNS)
        if frame.duplicated(KEYS).any():
            raise ValueError("冻结历史面板存在重复股票日期。")
        eligible, _ = expert_research._sequence_eligibility(frame, config["features"])
        frame = frame.loc[eligible & np.isfinite(frame["target"]) & frame["label_end"].gt(frame["date"])]
        output = []
        for number, fold in enumerate(folds, start=1):
            period = fold["period"]
            write_json(status, {"status": "running", "phase": period, "run_id": run_id,
                                "progress": {"completed": number - 1, "total": len(folds)}})
            native = pd.read_parquet(tapes[period])
            boundaries = fold["fusion"]["subfolds"]
            if len(boundaries) != 2 or native.duplicated(KEYS).any() or sum(row["out_of_fold"]["rows"] for row in boundaries) != len(native):
                raise ValueError(f"{period} 缺少两个可逐一核验的原始内层评分区间。")
            first, _, first_audit = _reconstruct_block(frame, native, boundaries[0], identity["knn_query_chunk"])
            second, train, second_audit = _reconstruct_block(frame, native, boundaries[1], identity["knn_query_chunk"])
            outer = pd.Timestamp(fold["evaluation_start"])
            scores, fit = _fit_and_score(first, second, [row["weights"] for row in fold["fusion"]["candidates"]], train,
                                         pd.Timestamp(boundaries[1]["out_of_fold"]["start"]), outer,
                                         boundaries[1]["trained"]["last_label_end"])
            path = context.subdir("backtests", period) / "inner_hybrid_scores.parquet"
            _write_table(path, scores)
            output.append({
                "period": period, "outer_start": outer.date().isoformat(), "source_subfolds": boundaries,
                "score_artifact": {"file": path.relative_to(root).as_posix(), "sha256": expert_replay._sha(path)},
                "score_rows": len(scores), "score_days": scores["date"].nunique(), "finite_scores": int(scores["score"].notna().sum()),
                "fit": fit, "knn": {"first_oof": first_audit, "second_oof": second_audit},
            })
        path = root / REPORT
        write_json(path, {
            "schema_version": 1, "run": context.to_dict(), "arm": hybrid.ARM, "source_run_id": source_run_id,
            "identity": identity, "folds": output, "state": "historical_numerical_reconstruction",
            "earliest_scorable_block": "second_inner_oof_block",
            "timing_rule": "weights_and_calibration_fit_on_complete_first_block_labels_strictly_before_second_block",
            "label_timestamp_scope": "historical_trading_date_only",
            "point_in_time_evidence": archived.get("input_coverage", {}).get("point_in_time", {}),
            "source_input_available_at_verified": False, "production_eligible": False,
        })
        write_json(status, {"status": "completed", "phase": "completed", "run_id": run_id,
                            "progress": {"completed": len(folds), "total": len(folds)},
                            "report_sha256": expert_replay._sha(path)})
        return path
    except Exception as error:
        write_json(status, {"status": "failed", "phase": "failed", "run_id": run_id, "error": str(error)})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run-id", required=True)
    parser.add_argument("--run-id")
    options = parser.parse_args()
    print(run(options.source_run_id, run_id=options.run_id))


if __name__ == "__main__":
    main()
