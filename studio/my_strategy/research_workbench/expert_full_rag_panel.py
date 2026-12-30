"""Share one immutable, point-in-time RAG panel across full-pool Expert studies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from . import evidence_store, expert_replay, latent_api
from .expert_blend_policy import BlendPolicy
from .expert_promotion_policy import KNN_CHOICES
from .runner import write_json


SCHEMA = "khquant_expert_full_rag_panel_v1"
TASK = "expert-full-rag-panel"
REPORT = "reports/expert_full_rag_panel.json"
SCORES = "signals/expert_full_rag_scores.parquet"
FOLDS = ("oos_1", "oos_2", "oos_3")
BASE_KNN_WEIGHT = 68
KEYS = ["date", "stock"]
FEATURES = ["rag_q10", "rag_q50", "rag_q90", "rag_neighbors", "rag_case_ids"]


def index_revision() -> str:
    status = evidence_store.status()
    if status.get("status") != "ready" or not status.get("revision"):
        raise ValueError("结构证据索引尚未发布。")
    return status["revision"]


def source_scope(run_id: str) -> tuple[Path, dict, dict, dict]:
    folder, report, config = expert_replay._source(run_id)
    model_spec = config.get("model_spec") or {}
    coverage = report.get("input_coverage") or {}
    if (model_spec.get("pool") != "full" or model_spec.get("stock_cap") is not None
            or report.get("training_engine") != "knn60_multimodal40"):
        raise ValueError("全量 RAG 需要已完成的无股票上限 Expert 混合训练归档。")
    folds = {fold["period"]: fold for fold in report["folds"]}
    if not set(FOLDS).issubset(folds):
        raise ValueError("全量 RAG 需要三个时间顺序固定的样本外折。")
    windows = {}
    prior = ""
    for name in FOLDS:
        fold = folds[name]
        start, end = (expert_replay._day(fold[field][:10]) for field in ("evaluation_start", "evaluation_end"))
        if not prior < start <= end or expert_replay._fit_end(fold) >= start:
            raise ValueError(f"{name} 的模型时点或样本外区间无法核验。")
        windows[name] = {"start": start, "end": end}
        prior = end
    scope = {"scope": coverage.get("universe_policy") or model_spec.get("universe_policy") or "main_star",
             "mode": "supertrend" if report.get("trend_training") else "standard",
             "start": windows[FOLDS[0]]["start"], "end": windows[FOLDS[-1]]["end"], "windows": windows,
             "source_run_id": run_id, "source_sha256": expert_replay._sha(expert_replay._report_path(folder))}
    return folder, report, config, scope


def _validated_scores(scores: pd.DataFrame) -> pd.DataFrame:
    audit = [key for key in ("rag_latest_label_end", "rag_mean_similarity", "rag_reason") if key in scores]
    scores = scores.loc[:, [*KEYS, *FEATURES, *audit]].copy()
    scores["date"] = pd.to_datetime(scores["date"], errors="raise")
    if scores[KEYS].isna().any().any() or scores.duplicated(KEYS).any():
        raise ValueError("全量 RAG 分数表缺少唯一的股票交易日键。")
    quantiles = scores[["rag_q10", "rag_q50", "rag_q90"]].to_numpy(dtype=float, na_value=np.nan)
    available = np.isfinite(quantiles).all(axis=1)
    if (np.isinf(quantiles).any() or (np.isfinite(quantiles).any(axis=1) != available).any()
            or (np.diff(quantiles[available], axis=1) < 0).any()):
        raise ValueError("全量 RAG 分位数无效或缺失状态不一致。")
    if "rag_latest_label_end" in scores:
        maturity = pd.to_datetime(scores["rag_latest_label_end"], errors="raise")
        if maturity.ge(scores["date"]).any() or maturity[available].isna().any():
            raise ValueError("全量 RAG 分数引用了尚未成熟的历史案例。")
    return scores


def _shared_panel(identity: dict) -> dict | None:
    bindings = ("scope", "windows", "index_revision", "source_files", "scoring_sha256")
    for path in sorted(latent_api.RUNS.glob(f"*/{REPORT}"), reverse=True):
        try:
            item = metadata(path.parents[1].name)
        except (latent_api.RouteError, ValueError, OSError):
            continue
        if all(item.get(key) == identity[key] for key in bindings):
            return item
    return None


def build(*, source_run_id: str, run_id: str | None = None, expected_revision: str | None = None) -> dict:
    from . import expert_full_rag_evidence

    revision = index_revision()
    if expected_revision is not None and expected_revision != revision:
        raise ValueError("结构证据索引已更新，请重新提交任务。")
    source, _, config, scope = source_scope(source_run_id)
    files, hashes = expert_replay._data_files(source, config)
    identity = {"schema": SCHEMA, **scope, "index_revision": revision, "source_files": hashes,
                "scoring_sha256": expert_replay._sha(Path(expert_full_rag_evidence.__file__)),
                "panel_sha256": expert_replay._sha(Path(__file__))}
    context = create_run_context(task=TASK, as_of_date=scope["end"], config=identity,
                                 data_version=stable_hash(identity), run_id=run_id)
    root = context.run_dir()
    write_json(root / "status.json", {"status": "running", "phase": "load_rag_panel", "run_id": context.run_id})
    try:
        if shared := _shared_panel(identity):
            source_path = expert_replay._file(latent_api._run_folder(shared["run_id"]), SCORES)
            path = root / SCORES
            temp = path.with_suffix(".tmp")
            copyfile(source_path, temp)
            if expert_replay._sha(temp) != shared["scores_sha256"]:
                raise ValueError("复用的全量 RAG 分数校验失败。")
            temp.replace(path)
            report = {**identity, "run_id": context.run_id, "run": context.to_dict(), "reused_from": shared["run_id"],
                      **{key: shared[key] for key in ("coverage", "retrieval", "scores_sha256")}}
            write_json(root / REPORT, report)
            write_json(root / "status.json", {"run_id": context.run_id, "status": "completed", "phase": "completed"})
            return report
        cutoff = pd.Timestamp(scope["end"])
        frame = pd.read_parquet(files["panel.parquet"], filters=[("date", "<=", cutoff)],
                                columns=[*KEYS, "signal_eligible", "target", "label_end", "board",
                                         "open", "trade_open", "has_trade_price", "volume"])
        benchmark = pd.read_parquet(files["benchmark.parquet"], filters=[("date", "<=", cutoff)])
        sessions = pd.DatetimeIndex(benchmark["date"]).sort_values()
        session_masks = [sessions[(sessions >= window["start"]) & (sessions <= window["end"])]
                         for window in scope["windows"].values()]
        score_dates = session_masks[0].union(session_masks[1]).union(session_masks[2])
        mask = frame["signal_eligible"].eq(True) & frame["date"].isin(score_dates)
        query_keys = frame.loc[mask, KEYS].sort_values(KEYS).reset_index(drop=True)
        unobserved = frame["label_end"].ge(cutoff)
        frame.loc[unobserved, "label_end"] = pd.NaT
        frame.loc[unobserved, "target"] = np.nan
        write_json(root / "status.json", {"status": "running", "phase": "score_rag_panel", "run_id": context.run_id,
                                         "message": "正在为全量合格股票日检索已成熟的历史案例。"})
        def progress(stage: str, done: int, total: int) -> None:
            write_json(root / "status.json", {"status": "running", "phase": stage, "run_id": context.run_id,
                                             "message": "正在为全量合格股票日检索已成熟的历史案例。",
                                             "progress": {"completed": done, "total": total}})

        scored, retrieval = expert_full_rag_evidence.score(frame, sessions, benchmark, query_keys=query_keys, progress=progress)
        if index_revision() != revision or retrieval.get("index_revision", revision) != revision:
            raise ValueError("结构证据索引在全量计算期间发生变化，请重新提交任务。")
        scores = query_keys.merge(_validated_scores(scored), on=KEYS, how="outer", indicator=True, validate="one_to_one")
        if scores["_merge"].eq("right_only").any():
            raise ValueError("RAG 分数包含冻结资格池以外的股票日。")
        scores = scores.drop(columns="_merge")
        if query_keys.empty or not scores["rag_q50"].notna().any():
            raise ValueError("此全量训练区间没有可核验的 RAG 分数。")
        hits = scores["rag_q50"].notna()
        scope_rows = scores.join(frame.loc[mask, [*KEYS, "board"]].set_index(KEYS), on=KEYS)
        coverage = {"eligible_rows": len(scores), "eligible_stocks": scores["stock"].nunique(),
                    "scored_rows": int(hits.sum()), "scored_stocks": scores.loc[hits, "stock"].nunique(),
                    "fallback_rows": int((~hits).sum()), "by_board": {
                        str(board): {"eligible_rows": len(rows), "scored_rows": int(rows["rag_q50"].notna().sum()),
                                     "eligible_stocks": rows["stock"].nunique()}
                        for board, rows in scope_rows.groupby("board", dropna=False)}}
        path = root / SCORES
        temp = path.with_suffix(".tmp")
        scores.to_parquet(temp, index=False)
        temp.replace(path)
        report = {**identity, "run_id": context.run_id, "run": context.to_dict(), "coverage": coverage,
                  "retrieval": retrieval, "scores_sha256": expert_replay._sha(path)}
        write_json(root / REPORT, report)
        write_json(root / "status.json", {"run_id": context.run_id, "status": "completed", "phase": "completed"})
        return report
    except Exception as error:
        write_json(root / "status.json", {"run_id": context.run_id, "status": "failed", "phase": "failed", "error": str(error)})
        raise


def metadata(run_id: str) -> dict:
    root = latent_api._run_folder(run_id)
    report = latent_api._read(root / REPORT)
    status = latent_api._read(root / "status.json")
    if report.get("schema") != SCHEMA or report.get("run_id") != run_id or status.get("status") != "completed":
        raise ValueError("全量 RAG 分数归档不存在或未完成。")
    return report


def load(run_id: str) -> tuple[pd.DataFrame, dict]:
    report = metadata(run_id)
    path = expert_replay._file(latent_api._run_folder(run_id), SCORES)
    if expert_replay._sha(path) != report["scores_sha256"]:
        raise ValueError("封存的全量 RAG 分数校验失败。")
    return _validated_scores(pd.read_parquet(path)), report


def catalog() -> list[dict]:
    items = []
    fields = ("run_id", "source_run_id", "scope", "mode", "start", "end", "windows", "coverage", "index_revision")
    for path in sorted(latent_api.RUNS.glob(f"*/{REPORT}"), reverse=True):
        try:
            item = metadata(path.parents[1].name)
        except (latent_api.RouteError, ValueError, OSError):
            continue
        items.append({key: item[key] for key in fields} | {"reused_from": item.get("reused_from")})
    return items


def base_scores(knn: pd.Series, multi: pd.Series, weight: int) -> pd.Series:
    """A zero-weight KNN cannot substitute for missing multimodal observations."""
    if not weight:
        return multi.where(multi.between(0, 1, inclusive="right") & np.isfinite(multi))
    return BlendPolicy(weight).score(knn, multi)


def blend(scores: pd.DataFrame, rag: pd.DataFrame, *, knn_weight_pct: int, rag_weight_pct: int,
          fixed_expert_mix: bool = False) -> pd.Series:
    """Combine same-session ranks. Missing evidence uses the production two-leg policy."""
    if (type(knn_weight_pct) is not int or type(rag_weight_pct) is not int or not 0 <= knn_weight_pct <= 100
            or not 0 <= rag_weight_pct <= 100
            or (fixed_expert_mix and rag_weight_pct and knn_weight_pct not in KNN_CHOICES)
            or (not fixed_expert_mix and (not knn_weight_pct or knn_weight_pct + rag_weight_pct > 100))):
        raise ValueError("专家与 RAG 权重不符合封存配方。")
    index = scores.index
    ranked = scores.reset_index() if not set(KEYS).issubset(scores) else scores
    knn, multi = ranked["knn_rank"], ranked["multimodal_rank"]
    if not rag_weight_pct:
        return base_scores(knn, multi, knn_weight_pct).set_axis(index)
    values = rag.loc[:, [*KEYS, "rag_q50"]].copy()
    values["date"] = pd.to_datetime(values["date"], errors="raise")
    values["rag_q50"] = pd.to_numeric(values["rag_q50"], errors="raise").astype(float)
    keys = ranked.loc[:, KEYS].assign(date=lambda rows: pd.to_datetime(rows["date"], errors="raise"))
    if keys.isna().any().any() or keys.duplicated().any():
        raise ValueError("专家分数需要唯一且有效的股票交易日。")
    aligned = keys.join(values.set_index(KEYS), on=KEYS, validate="one_to_one")
    base = base_scores(knn, multi, knn_weight_pct if fixed_expert_mix else BASE_KNN_WEIGHT)
    rag_values = aligned["rag_q50"].where(base.notna() & np.isfinite(aligned["rag_q50"]))
    rag_rank = rag_values.groupby(aligned["date"]).rank(pct=True)
    both_weight = 100 - rag_weight_pct
    if fixed_expert_mix:
        return base.where(rag_rank.isna(), (base * both_weight + rag_rank * rag_weight_pct) / 100).set_axis(index)
    valid_multi = multi.between(0, 1, inclusive="right")
    weighted = (knn * knn_weight_pct + multi * (both_weight - knn_weight_pct)).where(valid_multi, knn * both_weight)
    return base.where(rag_rank.isna(), (weighted + rag_rank * rag_weight_pct) / 100).set_axis(index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run-id", required=True)
    args = parser.parse_args()
    result = build(source_run_id=args.source_run_id)
    print(json.dumps({"run_id": result["run_id"], "coverage": result["coverage"]}, ensure_ascii=False))
