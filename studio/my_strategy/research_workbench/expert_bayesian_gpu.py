"""Measure CUDA query chunks against the archived hybrid KNN calls, without changing production."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd

from my_strategy.core.paths import ARTIFACT_RUNS_ROOT
from my_strategy.latent_quant import models
from my_strategy.research_workbench import expert_replay, latent_api
from my_strategy.research_workbench.expert_hybrid_study import ARM, KNN_ARM
from my_strategy.research_workbench.inference_source import load_knn_forecaster
from my_strategy.research_workbench.runner import write_json


CHUNKS = (64, 128, 256, 512, 1024)
FOLD = "historical_replay"


def report_path(source_run_id: str) -> Path:
    if not isinstance(source_run_id, str) or not latent_api.ID.fullmatch(source_run_id):
        raise ValueError("CUDA 基准需要合法的冻结研究运行编号。")
    root = ARTIFACT_RUNS_ROOT.parent / "expert_bayesian_gpu"
    return latent_api._safe(root, root / f"{source_run_id}.json")


def _samples(frame: pd.DataFrame, evidence: dict, eligible: pd.Series) -> pd.DataFrame:
    rows = frame.loc[eligible & frame["date"].between(pd.Timestamp(evidence["start"]), pd.Timestamp(evidence["end"]))
                     & np.isfinite(frame["target"]) & frame["label_end"].gt(frame["date"])
                     & frame["label_end"].le(pd.Timestamp(evidence["last_label_end"]))]
    observed = models._sample_evidence(rows)
    if any(observed[key] != evidence[key] for key in observed):
        raise ValueError("CUDA 基准无法重建冻结 KNN 的成熟标签样本。")
    return rows


def profile(source_run_id: str, *, repeats: int = 3) -> dict:
    if type(repeats) is not int or not 1 <= repeats <= 5:
        raise ValueError("CUDA 基准重复次数应为 1 至 5。")
    root, report, config = expert_replay._source(source_run_id)
    if config.get("training_engine") != ARM or config.get("knn", {}).get("requested_device") != "cuda":
        raise ValueError("CUDA 基准要求已封存的混合策略及 CUDA KNN。")
    window = next(item for item in expert_replay._reported_folds(report) if item["period"] == FOLD)
    files, digests = expert_replay._data_files(root, config)
    frame = pd.read_parquet(files["panel.parquet"])
    for key in ("date", "label_end"):
        frame[key] = pd.to_datetime(frame[key], errors="raise")
    eligible = frame["signal_eligible"].eq(True)
    train = _samples(frame, window["models"]["train"], eligible)
    cal = _samples(frame, window["models"]["calibration"], eligible)
    evaluation = frame.loc[eligible & frame["date"].between(pd.Timestamp(window["evaluation_start"]),
                                                           pd.Timestamp(window["evaluation_end"]))]
    rows = pd.concat([cal, evaluation])
    forecaster, archived_source = load_knn_forecaster(root, config)
    namespace = forecaster.__globals__
    backend_type = namespace["KNNBackend"]
    baseline_chunk = int(config["knn"]["query_chunk"])
    calls = []

    class CapturingBackend(backend_type):
        def quantiles(self, samples, targets, queries, *, neighbors=12):
            values = super().quantiles(samples, targets, queries, neighbors=neighbors)
            calls.append((samples.copy(), targets.copy(), queries.copy(), neighbors, values.copy()))
            return values

    namespace["KNNBackend"] = CapturingBackend
    try:
        reference = forecaster(train, rows, names=(KNN_ARM,), knn_device="cuda", knn_query_chunk=baseline_chunk)[KNN_ARM]
    finally:
        namespace["KNNBackend"] = backend_type
    if not calls:
        raise ValueError("冻结区间没有实际 CUDA 查询。")

    prediction_path = expert_replay._file(root, f"backtests/{FOLD}/{ARM}_predictions.parquet")
    names = [f"knn_raw_{name}" for name in models.QUANTILE_COLUMNS]
    archived = pd.read_parquet(prediction_path, columns=["date", "stock", *names]).reset_index(drop=True)
    archived["date"] = pd.to_datetime(archived["date"])
    keys = evaluation[["date", "stock"]].reset_index(drop=True)
    values = reference.quantiles[len(cal):]
    if not archived[["date", "stock"]].equals(keys) or not np.allclose(archived[names].to_numpy(float), values, rtol=0, atol=1e-12):
        raise ValueError("CUDA 基准没有逐值复现冻结区间的原始 KNN 分位数。")

    trials = []
    query_rows = sum(len(queries) for _, _, queries, _, _ in calls)
    for chunk in dict.fromkeys((*CHUNKS, baseline_chunk)):
        backend = backend_type("cuda", query_chunk=chunk)
        exact, deviation, elapsed = True, 0.0, []
        try:
            samples, targets, queries, neighbors, _ = calls[0]
            backend.quantiles(samples, targets, queries, neighbors=neighbors)
            for _ in range(repeats):
                before = perf_counter()
                results = [backend.quantiles(samples, targets, queries, neighbors=neighbors)
                           for samples, targets, queries, neighbors, _ in calls]
                elapsed.append(perf_counter() - before)
                for result, (*_, expected) in zip(results, calls, strict=True):
                    exact = exact and bool(np.array_equal(expected, result))
                    deviation = max(deviation, float(np.max(np.abs(expected - result))))
        except RuntimeError as error:
            if "out of memory" not in str(error).lower():
                raise
            backend.torch.cuda.empty_cache()
            trials.append({"chunk": chunk, "status": "out_of_memory"})
            continue
        speed = median(elapsed)
        trials.append({"chunk": chunk, "status": "equivalent" if exact else "different_output",
                       "elapsed_seconds": speed, "queries_per_second": query_rows / speed,
                       "peak_memory_bytes": backend.evidence["peak_memory_bytes"], "max_delta": deviation,
                       "repeats": elapsed})
    viable = [trial for trial in trials if trial["status"] == "equivalent"]
    if not viable:
        raise ValueError("无分块通过冻结 CUDA 输出等价校验。")
    winner = min(viable, key=lambda item: (item["elapsed_seconds"], item["peak_memory_bytes"], item["chunk"]))
    identity = reference.evidence["backend"]
    return {"schema": "khquant_bayesian_gpu_v1", "source_run_id": source_run_id, "fold": FOLD,
            "measured_at": latent_api._timestamp(), "archived_backend": archived_source,
            "archive_sha256": expert_replay._sha(prediction_path), "panel_sha256": digests["panel.parquet"],
            "baseline_chunk": baseline_chunk, "recommended_chunk": winner["chunk"], "evaluation_rows": len(evaluation),
            "query_rows": query_rows, "calls": len(calls), "archive_tolerance": 1e-12,
            "candidate_requirement": "exact_full_kernel_output_equality",
            "quantiles_sha256": sha256(values.tobytes()).hexdigest(), "hardware": identity, "trials": trials}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    output = report_path(args.source_run)
    write_json(output, profile(args.source_run, repeats=args.repeats))
    print(output)


if __name__ == "__main__":
    main()
