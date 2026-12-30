"""Append verified post-close V2 signals without touching model selection or confirmation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from . import expert_full_rag_confirmation as confirmation, expert_full_rag_panel as panel
from . import expert_replay, expert_tail_replay, full_rag_replay_tail as tape, latent_api, production_backtest
from . import stock_score_v2 as frozen, trend_release, v2_cases, v2_center, v2_experts, v2_fusion, v2_rotation_expert
from .evidence_build import _lock
from .runner import write_json

CURRENT = frozen.CURRENT.with_name("stock_extension_tail.json")
SCHEMA = "khquant_stock_score_v2_tail_1"
KEYS = v2_experts.KEYS


class ReplayPending(ValueError):
    """The verified close has not arrived yet. Mismatched archives stay blocked."""


def load(data: dict, manifest: dict, *, stage: Path | None = None) -> tuple[Path, Path, dict] | None:
    """Read only the immutable cumulative suffix for the current center and frozen model."""
    try:
        meta = latent_api._read(CURRENT if stage is None else stage / CURRENT.name)
        if not meta or meta["extension_run_id"] != manifest["run_id"]:
            return None
        if (meta["schema"] != SCHEMA or meta["status"] != "completed" or meta["base_run_id"] != data["run_id"]
                or meta.get("trend_policy") != manifest.get("trend_policy")
                or manifest.get("trend_policy") != data.get("trend_policy")
                or meta["base_run_id"] != manifest["base_run_id"] or meta["extension_hash"] != stable_hash(manifest)
                or meta["start"] <= manifest["end"] or meta["end"] < meta["start"]):
            raise ValueError("增量评分没有绑定当前冻结模型。")
        root = latent_api._run_folder(meta["run_id"])
        if meta != latent_api._read(expert_replay._file(root, "status.json")):
            raise ValueError("增量评分清单与任务不符。")
        stocks = v2_center._verified(root, "signals/stocks.parquet", meta["files"]["stocks.parquet"])
        labels = v2_center._verified(root, "signals/labels.parquet", meta["files"]["labels.parquet"])
        return stocks, labels, meta
    except (KeyError, TypeError, OSError, latent_api.RouteError) as exc:
        raise ValueError("增量评分来源或文件无法核验。") from exc


def _predict(record: dict, manifest: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Use the exact training prefix, metric, trees and per-session ranks of the frozen expert."""
    import lightgbm as lgb

    folder = latent_api._run_folder(manifest["frozen_run_id"])
    files = {name: v2_center._verified(folder, name, digest) for name, digest in manifest["frozen_files"].items()}
    report = latent_api._read(files["reports/summary.json"])
    fit = report["fit"]
    if (report["run_id"] != manifest["frozen_run_id"] or report["round_id"] != record["run_id"]
            or fit["max_label_end"] != manifest["fit_end"] or fit["max_label_end"] >= manifest["start"]
            or rows.empty or rows.date.min() <= pd.Timestamp(manifest["end"]) or rows.duplicated(KEYS).any()
            or not np.isfinite(rows[list(v2_experts.LOCAL)]).all(axis=None)):
        raise ValueError("新增股票日越界、缺少特征或冻结模型身份异常。")
    base, sessions = v2_rotation_expert.load_panel(record["standard"])
    train = base.loc[base.label_end.lt(manifest["start"]) & base.target.notna()].iloc[::-1]
    offsets = sessions.get_indexer(train.date)
    sizes = {k: fit["windows"][k]["rows"] for k in v2_experts.HISTORY}
    if (len(train) != sizes["expanding"] or str(train.label_end.max().date()) != manifest["fit_end"]
            or not train.date.is_monotonic_decreasing):
        raise ValueError("连续 KNN 训练样本不符。")
    result = rows[KEYS].copy()
    metric = {}
    v2_experts._forecast(train, rows, sizes, offsets[0] - offsets, train.target.to_numpy(dtype=np.float32),
                         manifest["device"], result, metric)
    if any(metric[key] != fit[key] for key in ("center", "scale")):
        raise ValueError("连续 KNN 标准化参数与冻结版本不符。")
    result = result[[*KEYS, "knn_confidence", "knn_distance", "knn_neighbors", "knn_v2"]].copy()
    result["knn_v2"] = result.groupby("date").knn_v2.rank(pct=True).astype("float32")
    inputs = rows[list(v2_experts.LOCAL)].copy()
    inputs[list(v2_experts.MACRO_FEATURES)] = np.nan
    ranks = {}
    for key in ("120d", "250d", "expanding"):
        name = fit["windows"][key]["tree"]
        saved = latent_api._read(files[f"models/{name}.json"])
        if saved["features"] != list(inputs.columns):
            raise ValueError("多模态特征版本不一致。")
        tree = lgb.Booster(model_str=saved["model"])
        score = tree.predict(inputs, num_threads=v2_experts.TREE["num_threads"])
        ranks[key] = pd.Series(score, index=rows.index).groupby(rows.date).rank(pct=True).astype("float32")
    result["multi_v2"] = ranks["250d"]
    result["multi_confidence"] = 1 - (ranks["120d"] - ranks["expanding"]).abs()
    return result


def _archive_inputs(data: dict, manifest: dict, requests: list[str]) -> tuple[pd.DataFrame, list]:
    """The score worker may extend only its own verified archive, never a strategy alias."""
    archive = production_backtest._pinned(data["model_id"], None)
    history = data.get("stability", {}).get("end", manifest["end"])
    if (not tape.supported(archive) or archive.metadata["round_id"] != data["round_id"]
            or archive.metadata["model_id"] != data["model_id"]
            or archive.metadata["end"] != history or archive.report["round_id"] != data["round_id"]
            or manifest["end"] != data.get("frozen_end", history)
            or (manifest["end"] > history and tape.pin(archive, manifest["end"]) != data.get("frozen_replay"))):
        raise ValueError("RAG 续接版本与冻结 V2 来源不一致。")
    items = tape._head(archive)
    after = items[-1]["dates"][-1] if items else manifest["end"]
    if after < requests[-1]:
        try:
            updated = tape.extend(archive, requests[-1])
        except RuntimeError as error:
            # The shared replay lock wraps an OS lock conflict in RuntimeError.
            if not isinstance(error.__cause__, OSError):
                raise
            raise ReplayPending("回放文件暂不可用，等待重新核验。") from error
        if updated["end"] < requests[-1]:
            raise ReplayPending("结束日期缺少已核验的全量 RAG 续接输入。")
    chunks = tape.pin(archive, requests[-1])
    parts = []
    for item in chunks:
        if item["dates"][-1] < requests[0]:
            continue
        root, info = tape._manifest(archive, item)
        evidence = info["sources"]["rag"]
        if (evidence["index_latest_date"] < item["dates"][-1]
                or evidence["label_maturity_policy"] != "neighbor_label_end_strictly_before_query_session"):
            raise ValueError("新增 RAG 索引或标签成熟证据不足。")
        parts.append(pd.read_parquet(root / "data_snapshots/rag.parquet"))
    queries = panel._validated_scores(pd.concat(parts, ignore_index=True))
    queries = queries[queries.date.isin(pd.to_datetime(requests))]
    if (not queries.groupby("date").rag_q50.count().reindex(pd.to_datetime(requests), fill_value=0).gt(0).all()
            or "rag_latest_label_end" not in queries):
        raise ValueError("当日无可复核的成熟 RAG 评分。")
    return queries, chunks


def _prefix(data: dict, frozen_path: Path, previous, history: pd.DataFrame) -> pd.DataFrame:
    """Reproduce all existing weights, including labels which have matured since the last publication."""
    cols = [*KEYS, "regime", "knn_v1", "multi_v1", "knn_v2", "multi_v2", "knn_confidence",
            "multi_confidence", "trend", "state", "rag_rank", "rag_mean_similarity", "rag_neighbors",
            "rag_q10", "rag_q90", "win_5"]
    root = latent_api._run_folder(data["run_id"])
    old = pd.read_parquet(root / "signals/stocks.parquet", columns=cols)
    source, _, _ = v2_fusion._source(data["sources"]["experts"], "scores")
    development = old.merge(pd.read_parquet(source, columns=[*KEYS, "target", "label_end"]),
                            on=KEYS, validate="one_to_one")
    prior = [pd.read_parquet(frozen_path, columns=cols)]
    if previous:
        prior.append(pd.read_parquet(previous[0], columns=cols))
    prior = pd.concat(prior, ignore_index=True)
    extended = prior.merge(history[KEYS + ["target", "label_end"]], on=KEYS, validate="one_to_one")
    if len(extended) != len(prior) or len(development) != len(old):
        raise ValueError("历史标签对齐丢失股票日。")
    return pd.concat([development, extended], ignore_index=True)


def _compute(data, manifest, path, previous, dates, rag):
    record = frozen.rounds.load(data["round_id"])
    sessions = pd.DatetimeIndex(dates)
    standard, _ = confirmation._inputs(record["standard"], dates[0], dates[-1])
    trend, _ = confirmation._inputs(record["trend"], dates[0], dates[-1])
    if (standard.identity["datasets"] != record["standard"]["market_sources"]
            or trend.identity["datasets"] != standard.identity["datasets"]):
        raise ValueError("普通和趋势市场来源与已冻结数据不符。")
    timeline, history, states, expert, evidence = confirmation._forecast(standard, sessions)
    other, history2, states2, trend_scores, trend_evidence = confirmation._forecast(trend, sessions)
    if not states.equals(states2) or not timeline.benchmark.equals(other.benchmark):
        raise ValueError("新增行情基准或股票状态不一致。")
    fields = [*KEYS, "signal_eligible", *v2_experts.LOCAL]
    rows = history.loc[history.date.isin(sessions), fields]
    if not rows.equals(history2.loc[history2.date.isin(sessions), fields]):
        raise ValueError("新增普通模型与趋势模型使用了不同的量价。")
    del history2
    rows = rows.loc[rows.signal_eligible.eq(True)].copy()
    scores = _predict(record, manifest, rows)
    base = expert[KEYS + ["knn_rank", "multimodal_rank"]].rename(
        columns={"knn_rank": "knn_v1", "multimodal_rank": "multi_v1"})
    scores = scores.merge(base, on=KEYS, validate="one_to_one")
    if manifest.get("trend_policy") != data.get("trend_policy"):
        raise ValueError("盘后增量与冻结趋势方案不一致。")
    prior_files = [latent_api._run_folder(data["run_id"]) / "signals/stocks.parquet", path]
    if previous:
        prior_files.append(previous[0])
    parts = trend_release.project(data, record, trend_scores, prior_files, manifest["start"], queries=rows)
    scores = trend_release.attach(scores, parts)
    history["target"] = history.target.where(history.label_end.lt(sessions[-1]))
    benchmark = timeline.benchmark.loc[:sessions[-1]]
    labels = v2_cases.outcomes(history, benchmark.rename_axis("date").reset_index())
    features = v2_cases.features(rag, labels)
    scores = scores.merge(rag[KEYS + ["rag_case_ids"]], on=KEYS, validate="one_to_one")
    scores = scores.merge(features, on=KEYS, how="left", validate="one_to_one")
    scores = scores.merge(history[KEYS + ["target", "label_end"]], on=KEYS, validate="one_to_one")
    if len(scores) != len(rows) or len(scores) != len(rag) or len(scores) != len(expert):
        raise ValueError("新增股票日覆盖不一致。")
    scores["fold"] = "tail"
    scores["rag_rank"] = scores.groupby("date").rag_q50.rank(pct=True)
    breadth = history.return_1d.dropna().gt(0).groupby(history.date).mean()
    scores["state"] = scores.date.map(v2_fusion.regimes(benchmark, breadth))
    prior = _prefix(data, path, previous, history)
    result = frozen._fuse(prior, scores)
    if previous:
        result = pd.concat([pd.read_parquet(previous[0]), result], ignore_index=True)
    return result, labels[["end_5", "ret_5", "excess_5"]].reset_index(), stable_hash([evidence, trend_evidence])


def extend(data: dict, target: str, *, stage: Path | None = None) -> dict:
    """Append one or more verified exchange days. Never create prospective confirmation records."""
    target = expert_replay._day(target)
    pointer_path = CURRENT if stage is None else stage / CURRENT.name

    def read_base():
        return frozen.load(data) if stage is None else frozen.load(data, stage=stage)

    with _lock(pointer_path.with_suffix(".lock")):
        path, _, manifest = read_base()
        previous = load(data, manifest, stage=stage)
        latest = previous[2] if previous else manifest
        after = latest["end"]
        if target <= after:
            return {"end": after, "added": 0, "run_id": latest["run_id"]}
        dates = tape._sessions(after, target)
        if target > (tape.market_end() or ""):
            raise ReplayPending("尚无指定交易日的已入库行情。")
        if not dates or dates[-1] != target:
            raise ValueError("增量评分目标不是已知交易日。")
        rag, items = _archive_inputs(data, manifest, dates)
        revision = expert_tail_replay.input_revision()
        config = {"schema": SCHEMA, "base_run_id": data["run_id"], "extension_run_id": manifest["run_id"],
                  "extension_hash": stable_hash(manifest), "previous": previous[2]["run_id"] if previous else None,
                  "trend_policy": data.get("trend_policy"), "trend_release_sha256": expert_replay._sha(Path(trend_release.__file__)),
                  "research_only": True, "rag_chunks": items, "dates": dates, "module_sha256": expert_replay._sha(Path(__file__))}
        ctx = create_run_context(task="stock-v2-daily", as_of_date=target, config=config,
                                 data_version=stable_hash(revision))
        root = ctx.run_dir()
        try:
            scores, labels, evidence = _compute(data, manifest, path, previous, dates, rag)
            expected = tape._sessions(manifest["end"], target)
            if (sorted(scores.date.dt.strftime("%Y-%m-%d").unique()) != expected or scores.duplicated(KEYS).any()
                    or scores.target_weight.notna().any()):
                raise ValueError("增量评分交易日不连续、重复或含推测目标。")
            hashes = {}
            for name, frame, keys in (("stocks", scores, ["stock", "date"]), ("labels", labels, ["case_id"])):
                dest = root / f"signals/{name}.parquet"
                frame.sort_values(keys).to_parquet(dest, index=False, row_group_size=8192)
                hashes[dest.name] = expert_replay._sha(dest)
            if expert_tail_replay.input_revision() != revision or read_base()[2] != manifest:
                raise ValueError("评分期间归档或输入更新，停止发布。")
            meta = {**config, "run_id": ctx.run_id, "status": "completed", "start": expected[0], "end": target,
                    "days": len(expected), "rows": len(scores), "files": hashes, "forecast_sha256": evidence,
                    "has_rebalance_targets": False}
            write_json(root / "status.json", meta)
            write_json(pointer_path, meta)
            return {**meta, "added": len(dates)}
        except Exception as exc:
            write_json(root / "status.json", {"status": "failed", "message": str(exc)})
            raise
