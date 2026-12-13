"""Chronologically refit continuous KNN and multimodal experts on sealed development folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.validation import v2_experts as checks

from . import expert_full_rag_round as rounds, expert_replay
from .expert_research import MACRO_FEATURES
from .runner import _write_table, write_json

HISTORY = {"120d": 120, "250d": 250, "500d": 500, "expanding": None}
K = (12, 24, 48, 96)
NEAR = ("return_5d", "volume_change_5d", "volatility_20d", "return_1d", "range_pct", "st_distance")
LOCAL = (*NEAR, "open_gap", "intraday_return", "log_amount", "atr_pct", "st_direction", "breadth")
KEYS = ["date", "stock"]
STEP = 29
TREE = {"objective": "regression", "num_leaves": 15, "num_threads": 3, "learning_rate": .07,
        "min_data_in_leaf": 256, "verbosity": -1, "force_col_wise": True, "deterministic": True}
ITERATIONS = 48


def _inputs(record: dict):
    source = record["standard"]
    folder, report, config = expert_replay._source(source["source_run_id"])
    files, digest = expert_replay._data_files(folder, config)
    evidence = json.loads(expert_replay._file(folder, "prediction_evidence.json").read_text(encoding="utf-8"))
    if (source["mode"] != "standard" or source["market_sources"] != digest
            or expert_replay._sha(expert_replay._file(folder, "config/study.json")) != source["source_config_sha256"]
            or expert_replay._sha(expert_replay._report_path(folder)) != source["source_sha256"]
            or stable_hash(evidence["files"]) != report["prediction_evidence_sha256"]):
        raise ValueError("冻结普通专家的行情或预测证据不一致。")
    windows = record["development"]["windows"]
    if set(windows) != {"oos_1", "oos_2"} or windows["oos_1"]["end"] >= windows["oos_2"]["start"]:
        raise ValueError("需要两个时序隔离的开发窗口。")
    end = pd.Timestamp(windows["oos_2"]["end"])
    bound = [("date", "<=", end)]
    sessions = pd.DatetimeIndex(pd.read_parquet(files["benchmark.parquet"], columns=["date"], filters=bound).date)
    macro_path = expert_replay._file(expert_replay.latent_api._run_folder(config["overseas_run_id"]),
                                     "data_snapshots/overseas.parquet")
    if expert_replay._sha(macro_path) != config["sources"]["overseas"]["sha256"]:
        raise ValueError("海外宏观快照与研究来源不一致。")
    macro = pd.read_parquet(macro_path, filters=bound, columns=[
        "date", *MACRO_FEATURES, "fomc_availability_basis", "fomc_available_at", "cutoff_at"]).set_index("date")
    approved = checks.approved_macro(macro, MACRO_FEATURES)
    # Do not materialize post-development labels even for the tail of the second fold.
    filters = [*bound, ("signal_eligible", "=", True)]
    panel = pd.read_parquet(files["panel.parquet"], filters=filters, columns=[*KEYS, "trade_date", "label_end", *LOCAL])
    labels = pd.read_parquet(files["panel.parquet"], filters=[*filters, ("label_end", "<=", end)],
                             columns=[*KEYS, "target"])
    panel = panel.merge(labels, on=KEYS, how="left", validate="one_to_one").sort_values(KEYS, ignore_index=True)
    panel = panel.join(approved, on="date", validate="many_to_one")
    checks.check_panel(panel, sessions, LOCAL)
    if sessions[-1] != end:
        raise ValueError("开发期日历缺少末日。")
    scores = []
    for name in ("oos_1", "oos_2"):
        w = windows[name]
        days = sessions[(sessions >= w["start"]) & (sessions <= w["end"])]
        relative = f"backtests/{name}/knn60_multimodal40_predictions.parquet"
        path = expert_replay._file(folder, relative)
        if (expert_replay._sha(path) != evidence["files"][relative]["sha256"]
                or len(days) != w["sessions"] or days[0] != pd.Timestamp(w["start"]) or days[-1] != pd.Timestamp(w["end"])):
            raise ValueError(f"{name} 预测或开发期日历与来源不一致。")
        baseline = pd.read_parquet(path, columns=[*KEYS, "knn_rank", "multimodal_rank"])
        if not baseline.date.isin(days).all() or len(baseline) != panel.date.isin(days).sum():
            raise ValueError(f"{name} 原评分股票日不一致。")
        scores.append(baseline.assign(fold=name))
    return panel, pd.concat(scores, ignore_index=True), sessions, len(approved)


def neighbors(x: np.ndarray, query: np.ndarray, sizes: list[int], device: str):
    """Search nested recent-first histories once. Yield (size, L2 distances, row indices)."""
    k = max(K)
    if not sizes or sizes != sorted(set(sizes)) or sizes[0] < k or sizes[-1] > len(x):
        raise ValueError("近邻历史长度不足或未排序。")
    if device == "cpu":
        from scipy.spatial import cKDTree

        for n in sizes:
            distance, indices = cKDTree(x[:n], leafsize=32).query(query, k=k, workers=3)
            yield n, distance, indices
        return

    import torch

    a, b = (torch.as_tensor(np.ascontiguousarray(v), device=device) for v in (x, query))
    sq = (a * a).sum(dim=1)
    distance = torch.full((len(b), k), torch.inf, device=device, dtype=a.dtype)
    indices = torch.zeros_like(distance, dtype=torch.long)
    first = 0
    for n in sizes:
        for start in range(first, n, 65536):
            stop = min(n, start + 65536)
            for i in range(0, len(b), 1024):
                rows = slice(i, i + 1024)
                delta = torch.addmm(sq[start:stop], b[rows], a[start:stop].T, alpha=-2)
                tile, ix = delta.topk(min(k, stop - start), largest=False, sorted=False)
                best, order = torch.cat((distance[rows], tile), dim=1).topk(k, largest=False)
                indices[rows] = torch.cat((indices[rows], ix + start), dim=1).gather(1, order)
                distance[rows] = best
        first = n
        actual = ((b * b).sum(dim=1, keepdim=True) + distance).clamp_min(0).sqrt()
        yield n, actual.cpu().numpy(), indices.cpu().numpy()


def _forecast(train, future, sizes, ages, y, device, result, model):
    """Fix one training-only metric across nested windows and vary one parameter at a time."""
    raw = train[list(NEAR)].to_numpy(dtype=float)
    center, scale = raw[:sizes["120d"]].mean(0), raw[:sizes["120d"]].std(0)
    scale[scale < 1e-12] = 1
    model.update(center=center.tolist(), scale=scale.tolist())
    x, query = [np.clip((v - center) / scale, -8, 8).astype("float32")
                for v in (raw, future[list(NEAR)].to_numpy(dtype=float))]
    for width in (len(NEAR), 3):
        histories = sorted(set(sizes.values())) if width == len(NEAR) else [sizes["250d"]]
        for n, d, ix in neighbors(x[:, :width], query[:, :width], histories, device):
            values, weights = y[ix], 1 / (.1 + d)

            def estimate(k, decay=False):
                w = weights[:, :k]
                if decay:
                    w = w * np.exp2(-ages[ix[:, :k]] / 120)
                return (values[:, :k] * w).sum(1) / w.sum(1)

            if width == 3:
                result["knn_core"] = estimate(24)
                continue
            for key, count in sizes.items():
                if count == n:
                    result["knn_v2" if key == "250d" else "knn_" + key] = estimate(24)
            if n == sizes["250d"]:
                for k in K:
                    if k != 24:
                        result[f"knn_k{k}"] = estimate(k)
                result["knn_decay"] = estimate(24, True)
                result["knn_neighbors"] = 24
                result["knn_distance"] = d[:, :24].mean(axis=1)
                lo, mid, hi = np.quantile(values[:, :24], [.1, .5, .9], axis=1)
                result["knn_q10"], result["knn_q50"], result["knn_q90"] = lo, mid, hi
                result["knn_confidence"] = 1 / (1 + result.knn_distance + (hi - lo) / max(y[:n].std(), 1e-8))


def _block(panel, sessions, days, folder, device, seed):
    import lightgbm as lgb

    first, last = days[0], days[-1]
    train = panel.loc[panel.label_end.lt(first) & panel.target.notna()].iloc[::-1]
    future = panel.loc[panel.date.isin(days)]
    checks.check_training(train, first)
    result = future[[*KEYS, "target", "label_end"]].copy()
    offsets = sessions.get_indexer(train.date)
    ages = offsets[0] - offsets
    sizes = {key: int(np.searchsorted(ages, limit)) if limit else len(train) for key, limit in HISTORY.items()}
    meta = {"start": str(first.date()), "end": str(last.date()), "max_label_end": str(train.label_end.max().date()),
            "last_train_signal": str(train.date.max().date()), "rows": len(future), "windows": {}}
    for name, n in sizes.items():
        meta["windows"][name] = {"rows": n, "first_signal": str(train.date.iloc[n-1].date()),
                                 "actual_sessions": int(ages[n-1]) + 1}
    y = train.target.to_numpy(dtype=np.float32)
    _forecast(train, future, sizes, ages, y, device, result, meta)
    fitted = {}
    for key, n in {**sizes, "domestic": sizes["250d"]}.items():
        fields = list(LOCAL) if key == "domestic" else [*LOCAL, *MACRO_FEATURES]
        if (n, len(fields)) not in fitted:
            data = lgb.Dataset(train.iloc[:n][fields].astype("float32"), label=y[:n])
            tree = lgb.train(TREE | {"seed": seed}, data, num_boost_round=ITERATIONS)
            fitted[n, len(fields)] = (key, tree.predict(future[fields], num_threads=TREE["num_threads"]))
            write_json(folder / f"{key}.json", {"model": tree.model_to_string(), "features": fields})
        fitted_as, scores = fitted[n, len(fields)]
        meta["windows"].setdefault(key, {})["tree"] = fitted_as
        result["multi_v2" if key == "250d" else "multi_" + key] = scores
    shift = ((future[list(NEAR)].mean().to_numpy() - meta["center"]) / meta["scale"])
    meta["mean_shift_z"] = dict(zip(NEAR, shift.tolist()))
    write_json(folder / "fit.json", meta)
    return result, meta


def _number(x):
    return float(x) if np.isfinite(x) else None


def health(scores: pd.DataFrame, column: str, reference: str | None = None) -> dict:
    """Calculate daily rank correlations and uncensored Top-N membership before dropping missing labels."""
    days = scores.date
    s = scores[column]
    valid = s.notna() & scores.target.notna()
    by_day = s.groupby(days, sort=False)
    position = by_day.rank(method="first", ascending=False)
    ranked = s.where(valid).groupby(days).rank()
    truth = scores.target.where(valid).groupby(days).rank()
    ic = ranked.groupby(days).corr(truth).dropna()
    biggest = scores.groupby(["date", column], sort=False).size().groupby(level=0).max()
    groups = np.ceil(by_day.rank(pct=True) * 5)
    stats = {"rank_ic": _number(ic.mean()), "icir": _number(ic.mean() / ic.std()) if ic.std() > 0 else None,
             "ic_days": len(ic), "label_count": int(valid.sum()), "coverage": float(s.notna().mean()),
             "tie_rate": _number((biggest / by_day.count()).mean()),
             "quintiles": [_number(v) for v in scores.target.groupby([days, groups]).mean().groupby(level=1)
                           .mean().reindex(range(1, 6)).to_numpy()]}
    for k in (5, 10, 20):
        selected = position.le(k)
        stats[f"top{k}"] = _number(scores.target.where(selected).groupby(days).mean().mean())
        stats[f"top{k}_missing"] = int((selected & ~valid).sum())
    if reference:
        old = scores[reference].groupby(days)
        origin = old.rank(method="first", ascending=False)
        stats["top10_overlap"] = _number(origin.le(10)[position.le(10)].mean())
        stats["rank_corr"] = _number(by_day.rank().groupby(days).corr(old.rank()).median())
    return stats


def _publish(root, chunks, baseline):
    raw = pd.concat(chunks, ignore_index=True)
    frame = raw.merge(baseline, on=KEYS, validate="one_to_one").rename(
        columns={"knn_rank": "knn_v1", "multimodal_rank": "multi_v1"})
    if len(frame) != len(raw) or len(frame) != len(baseline):
        raise ValueError("原专家与复验模型的股票日不完全匹配。")
    fields = [name for name in raw if name.startswith(("knn_", "multi_"))
              and name not in {"knn_distance", "knn_neighbors", "knn_confidence", "knn_q10", "knn_q50", "knn_q90"}]
    if not np.isfinite(frame[fields]).all(axis=None):
        raise ValueError("新预测缺失或包含非有限分数。")
    for name in fields:
        frame[name] = frame[name].groupby(frame.date, sort=False).rank(pct=True).astype("float32")
    frame["multi_confidence"] = 1 - (frame.multi_120d - frame.multi_expanding).abs()
    for v in ("v1", "v2"):
        frame[f"base_{v}"] = .68 * frame[f"knn_{v}"] + .32 * frame[f"multi_{v}"]
    frame["date"] = frame.date.astype("datetime64[ns]")
    frame["label_end"] = frame.label_end.astype("datetime64[ns]")
    frame["target"] = frame.target.where(frame.label_end.le(frame.groupby("fold").date.transform("max")))
    path = root / "signals/scores.parquet"
    _write_table(path, frame)
    return frame, [*fields, "knn_v1", "multi_v1", "base_v1", "base_v2"]


def run(round_id: str, *, device: str = "auto", seed: int = 42) -> dict:
    """Fit and persist research-only models, development scores and provenance in a new run."""
    start = monotonic()
    import lightgbm as lgb

    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("未知的计算设备。")
    if device != "cpu":
        try:
            import torch
        except ImportError:
            if device == "cuda":
                raise
            device = "cpu"
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
    record = rounds.load(round_id)
    panel, baseline, sessions, approved = _inputs(record)
    config = {"schema": "khquant_v2_experts_1", "round_id": round_id, "selection": record["selection_sha256"],
              "source": record["standard"], "windows": record["development"]["windows"],
              "development_only": True, "device": device, "step": STEP, "history": HISTORY,
              "near": NEAR, "neighbors": K, "features": [*LOCAL, *MACRO_FEATURES],
              "tree": TREE, "iterations": ITERATIONS, "seed": seed, "lightgbm": lgb.__version__,
              "torch": torch.__version__ if device == "cuda" else None,
              "default_model": {"history": 250, "neighbors": 24, "decay": False, "macro": True},
              "code": {Path(f).name + suffix: expert_replay._sha(Path(f)) for f, suffix in
                       [(__file__, ""), (checks.__file__, ":checks")]}}
    context = create_run_context(task="v2-experts", as_of_date=str(sessions[-1].date()), config=config,
                                 data_version=stable_hash(record["standard"]), seed=seed)
    root = context.run_dir()
    print(context.run_id, flush=True)
    write_json(root / "config/experts.json", config)
    write_json(root / "validation/checks.json", {"verified_macro_sessions": approved, "calendar_sessions": len(sessions),
                                                "signal_rows": len(baseline), "valid_label_clock": True})
    status = root / "status.json"
    chunks, fits = [], []
    try:
        for name, window in config["windows"].items():
            period = sessions[(sessions >= window["start"]) & (sessions <= window["end"])]
            for i in range(0, len(period), STEP):
                progress = {"status": "running", "fold": name, "block": i // STEP, "device": device}
                write_json(status, progress)
                days = period[i:i+STEP]
                folder = root / "models" / name / str(days[0].date())
                try:
                    result, fit = _block(panel, sessions, days, folder, device, seed)
                except RuntimeError as error:
                    if device != "cuda" or not isinstance(error, torch.cuda.OutOfMemoryError):
                        raise
                    print("CUDA memory exhausted, retrying on CPU.", flush=True)
                    device = "cpu"
                    result, fit = _block(panel, sessions, days, folder, device, seed)
                fits.append({**fit, "fold": name, "device": device})
                chunks.append(result)
                print(name, fit["start"], len(result), round(monotonic() - start, 2), flush=True)
        del panel
        frame, fields = _publish(root, chunks, baseline)
        del chunks
        write_json(status, {"status": "running", "phase": "health"})
        metrics = {}
        for field in fields:
            prior = field[:-1] + "1" if field.endswith("_v2") else None
            metrics[field] = health(frame, field, prior)
        summary = {"run": context.to_dict(), "config": config, "rows": len(frame), "stocks": frame.stock.nunique(),
                   "folds": frame.groupby("fold").size().to_dict(), "approved_macro_sessions": approved,
                   "fits": fits, "health": metrics, "seconds": round(monotonic() - start, 2),
                   "score_file": "signals/scores.parquet", "scores_sha256": expert_replay._sha(root / "signals/scores.parquet")}
        write_json(root / "reports/summary.json", summary)
        write_json(status, {"status": "completed", "report_sha256": expert_replay._sha(root / "reports/summary.json")})
        return summary
    except Exception as exc:
        write_json(status, {"status": "failed", "message": str(exc)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    summary = run(**vars(parser.parse_args()))
    print(summary["rows"], summary["seconds"], summary["health"]["base_v2"])
