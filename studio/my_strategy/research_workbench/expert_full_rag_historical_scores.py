"""Load causal full-pool scores for the archived portion of a RAG rehearsal."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.paths import ARTIFACT_ROOT
from my_strategy.core.run_context import create_run_context, stable_hash

from . import evidence_store, expert_full_rag_evidence, expert_full_rag_panel as panel
from . import expert_full_rag_round, expert_replay, latent_api
from .evidence_build import _lock
from .runner import _write_table, write_json


LOG = logging.getLogger(__name__)
TASK = "expert-full-rag-historical-scores"
KEYS = panel.KEYS
FIELDS = [*KEYS, "rag_q50", "rag_latest_label_end"]
MATURITY = "neighbor_label_end_strictly_before_query_session"
RECOMPUTED = "recomputed_verified_executable_open_and_benchmark"


def _validate(scores: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    result = scores[FIELDS].copy()
    result["date"] = pd.to_datetime(result["date"], errors="raise")
    result["rag_latest_label_end"] = pd.to_datetime(result["rag_latest_label_end"], errors="raise")
    values = result["rag_q50"].to_numpy(dtype=float, na_value=np.nan)
    eligible = np.isfinite(values)
    days = pd.DatetimeIndex(result["date"].drop_duplicates().sort_values())
    maturity = result["rag_latest_label_end"]
    if (result[KEYS].isna().any().any() or result.duplicated(KEYS).any() or not days.equals(sessions)
            or np.isinf(values).any() or maturity.ge(result["date"]).any()
            or maturity[eligible].isna().any()
            or not result.loc[eligible].groupby("date").size().gt(0).reindex(sessions, fill_value=False).all()):
        raise ValueError("全量 RAG 历史评分缺少连续交易日、唯一股票日或可核验的成熟近邻。")
    return result


def _source_frames(receipt: dict) -> tuple[dict[str, Path], dict]:
    folder, _, config, scope = panel.source_scope(receipt["source_run_id"])
    files, digests = expert_replay._data_files(folder, config)
    if (scope["source_sha256"] != receipt["source_sha256"] or scope["mode"] != receipt["mode"]
            or expert_replay._sha(expert_replay._file(folder, "config/study.json")) != receipt["source_config_sha256"]
            or digests != receipt["market_sources"]):
        raise ValueError("历史 RAG 评分的行情、模型或费用证据来源与锁定轮次不一致。")
    return files, digests


def _score(files: dict[str, Path], sessions: pd.DatetimeIndex, index: dict) -> tuple[pd.DataFrame, dict]:
    cutoff = sessions[-1]
    frame = pd.read_parquet(files["panel.parquet"], filters=[("date", "<=", cutoff)],
                            columns=[*KEYS, "signal_eligible", "label_end", "target", "board",
                                     "open", "trade_open", "has_trade_price", "volume"])
    benchmark = pd.read_parquet(files["benchmark.parquet"], columns=["date", "open"])
    calendar = pd.DatetimeIndex(pd.to_datetime(benchmark["date"])).sort_values()
    if not sessions.isin(calendar).all():
        raise ValueError("历史 RAG 补评分请求超出应使用的冻结行情。")
    query = frame.loc[frame["date"].isin(sessions) & frame["signal_eligible"].eq(True), KEYS]
    # Do not pass targets that are still unknown at this replay's last close.
    unavailable = frame["label_end"].ge(cutoff)
    frame.loc[unavailable, "label_end"] = pd.NaT
    frame.loc[unavailable, "target"] = np.nan

    def progress(stage: str, done: int, total: int) -> None:
        LOG.info("%s %s/%s", stage, done, total)

    scores, proof = expert_full_rag_evidence.score(frame, calendar, benchmark, query_keys=query, progress=progress)
    joined = query.merge(scores, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if (not joined["_merge"].eq("both").all() or proof.get("index_revision") != index["revision"]
            or proof.get("index_latest_date", "") < cutoff.date().isoformat()
            or proof.get("label_maturity_policy") != MATURITY or proof.get("label_verification") != RECOMPUTED):
        raise ValueError("全量 RAG 补评分的股票日、索引代次或开盘价标签复算无法核验。")
    return _validate(joined, sessions), proof


def _read_cache(folder: Path, identity: dict, sessions: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    saved = latent_api._read(folder / "manifest.json")
    retrieval = saved.get("retrieval", {})
    path = expert_replay._file(folder, "scores.parquet")
    if (saved.get("identity") != identity or expert_replay._sha(path) != saved.get("scores_sha256")
            or retrieval.get("label_maturity_policy") != MATURITY
            or retrieval.get("label_verification") != RECOMPUTED
            or retrieval.get("index_revision") != identity["index_revision"]
            or retrieval.get("index_latest_date", "") < identity["dates"][-1]):
        raise ValueError("缓存的 RAG 历史评分与封存身份不符。")
    return _validate(pd.read_parquet(path), sessions), saved


def _cached_supplement(record: dict, receipt: dict, sessions: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    files, digests = _source_frames(receipt)
    dates = sessions.strftime("%Y-%m-%d").tolist()
    basis = {"round_id": record["run_id"], "selection_sha256": record["selection_sha256"],
             "market_sources": digests, "dates": dates,
             "scoring_sha256": expert_replay._sha(Path(expert_full_rag_evidence.__file__))}
    cache = ARTIFACT_ROOT / TASK
    for manifest in sorted(cache.glob("*/manifest.json")):
        identity = latent_api._read(manifest).get("identity", {})
        if {key: val for key, val in identity.items() if key != "index_revision"} == basis:
            return _read_cache(manifest.parent, identity, sessions)

    index = evidence_store.status()
    if (index.get("status") != "ready" or not index.get("revision")
            or index.get("latest_date", "") < dates[-1]):
        raise ValueError("已核验的结构历史索引未覆盖请求的补评分日期。")
    identity = basis | {"index_revision": index["revision"]}
    key = stable_hash(identity)
    folder = cache / key
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "scores.parquet"
    manifest = folder / "manifest.json"
    with _lock(folder / "replay.lock"):
        if manifest.exists():
            return _read_cache(folder, identity, sessions)

        context = create_run_context(task=TASK, as_of_date=dates[-1], config=identity, data_version=key)
        scores, proof = _score(files, sessions, index)
        _write_table(path, scores)
        saved = {"run_id": context.run_id, "cache_key": key, "identity": identity, "retrieval": proof,
                 "scores_sha256": expert_replay._sha(path), "sessions": len(sessions),
                 "scored_rows": int(scores["rag_q50"].notna().sum()), "rows": len(scores)}
        write_json(context.subdir("reports") / "historical-rag-scores.json", saved)
        write_json(manifest, saved)
        return scores, saved


def load(record: dict, sessions: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    """Use verified archived OOS scores, then reconstruct mature analogs for the gap."""
    if (sessions.empty or sessions.hasnans or not sessions.is_monotonic_increasing or not sessions.is_unique):
        raise ValueError("历史 RAG 评分要求唯一、递增的已验证交易日。")
    receipt = expert_full_rag_round.selected_source(record)
    saved, report = panel.load(receipt["rag_panel_run_id"])
    if (report["scores_sha256"] != receipt["scores_sha256"] or report["source_run_id"] != receipt["source_run_id"]
            or report["source_files"] != receipt["market_sources"] or report["index_revision"] != receipt["rag_index_revision"]
            or report["retrieval"].get("label_maturity_policy") != MATURITY
            or report["retrieval"].get("label_verification") != RECOMPUTED):
        raise ValueError("冻结样本外 RAG 评分与所选模型及标签时点不一致。")
    archived = sessions[sessions <= pd.Timestamp(report["end"])]
    supplemental = sessions[sessions > pd.Timestamp(report["end"])]
    frames, sources = [], []
    if len(archived):
        frames.append(_validate(saved.loc[saved["date"].isin(archived)], archived))
        sources.append({"kind": "archived_oos", "run_id": report["run_id"], "scores_sha256": report["scores_sha256"],
                        "index_revision": report["index_revision"], "start": archived[0].date().isoformat(),
                        "end": archived[-1].date().isoformat(), "sessions": len(archived),
                        "available_stock_days": int(frames[-1]["rag_q50"].notna().sum())})
    if len(supplemental):
        scores, proof = _cached_supplement(record, receipt, supplemental)
        frames.append(scores)
        sources.append({"kind": "historical_reconstruction", "start": supplemental[0].date().isoformat(),
                        "end": supplemental[-1].date().isoformat(), **proof})
    rag = _validate(pd.concat(frames, ignore_index=True), sessions)
    return rag, {"maturity_policy": MATURITY, "sources": sources,
                                      "available_stock_days": int(rag["rag_q50"].notna().sum()),
                                      "missing_stock_days": int(rag["rag_q50"].isna().sum())}

def main() -> None:
    import argparse

    from .data_update import trading_sessions

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    first, last = (pd.Timestamp(expert_replay._day(day)) for day in (args.start, args.end))
    calendar = trading_sessions()
    dates = calendar[(calendar >= first) & (calendar <= last)]
    if not len(dates) or dates[0] != first or dates[-1] != last:
        raise ValueError("全量 RAG 历史评分起止日期须为已核验交易日。")
    record = expert_full_rag_round.load(args.round_id)
    LOG.info("正在核对 %s 个交易日的全量 RAG 历史评分", len(dates))
    scores, proof = load(record, dates)
    LOG.info("评分已核验，记录 %s，具备 RAG 分数 %s，分段 %s",
             len(scores), proof["available_stock_days"], [source["run_id"] for source in proof["sources"]])


if __name__ == "__main__":
    main()
