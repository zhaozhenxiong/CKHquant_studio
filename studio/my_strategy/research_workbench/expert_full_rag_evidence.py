"""Causal analog features for the expert workbench's dynamically eligible universe."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import file_digest
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import evidence_features, evidence_store, evidence_text
from .data import _known_board
from .evidence_api import LARGE_SAMPLE, MIN_OUTCOMES, SHORTLIST
from .rag_training_panel import LABEL_HORIZON
from .rag_training_retrieval import WINDOW, _select, _tag_vector

_KEYS = ["stock", "date"]
_DAY_COLUMNS = ("date", "label_end")
_QUANTILES = ("rag_q10", "rag_q50", "rag_q90")
_WIDTH = evidence_features.VECTOR_DIMENSION + evidence_text.TEXT_DIMENSION


def _date_int(values) -> np.ndarray:
    return np.asarray(values, dtype="datetime64[D]").view(np.int64)


def _fingerprint(path: str) -> str:
    with Path(path).open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def _normalize(rows: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(rows, axis=1)
    if not np.isfinite(rows).all() or (norms == 0).any():
        raise ValueError("RAG 向量包含无效值或零长度。")
    return rows / norms[:, None]


def _query_symbol(job, *, path: Path, revision: str, calendar: tuple[str, ...]):
    stock, requested_days = job
    requested = frozenset(requested_days)
    with evidence_store.open_index(path) as connection:
        if evidence_store.read_manifest(connection)["revision"] != revision:
            raise RuntimeError("RAG 索引在计算时换代，请使用锁定版本重跑。")
        source = connection.execute("SELECT bars FROM symbol_inputs WHERE symbol = ?", (stock,)).fetchone()
        if source is None:
            return stock, (), (), np.empty((0, _WIDTH), dtype=np.float32), 0
        bars = evidence_store._unpack_bars(source[0], stock)
        first, last = requested_days[0], requested_days[-1]
        published = {
            row["end"]: row
            for row in connection.execute(
                '''SELECT "end", "start", vector, tags FROM cases
                   WHERE symbol = ? AND window = ? AND "end" BETWEEN ? AND ?''',
                (stock, WINDOW, first, last),
            )
            if row["end"] in requested
        }
    cases = evidence_features.build_symbol_cases(
        bars.loc[bars["date"].le(last)], calendar, {}, start=first, end=last, stride=1,
    )
    matched = [
        case for case in cases if case["window"] == WINDOW and case["end"] in requested
    ]
    # The published source may have a different byte-level code digest. Require
    # actual agreement on all requested dates with an archived anchor.
    checked = 0
    for case in matched:
        if (reference := published.get(case["end"])) is None:
            continue
        if (
            reference["start"] != case["start"] or json.loads(reference["tags"]) != case["tags"]
            or not np.allclose(
                np.frombuffer(reference["vector"], dtype="<f4"), case["vector"], atol=1e-6, rtol=1e-5
            )
        ):
            raise ValueError(f"RAG 日窗与发布索引不一致：{stock} {case['end']}")
        checked += 1
    if checked != len(published):
        raise ValueError(f"发布索引的 RAG 锚点无法重建：{stock}")
    vectors = np.empty((len(matched), _WIDTH), dtype=np.float32)
    if matched:
        split = evidence_features.VECTOR_DIMENSION
        vectors[:, :split] = _normalize(np.asarray([case["vector"] for case in matched], dtype=np.float32))
        vectors[:, split:] = np.stack([_tag_vector(tuple(sorted(case["tags"]))) for case in matched])
    return stock, tuple(case["end"] for case in matched), tuple(case["start"] for case in matched), vectors, checked


def _query_vectors(keys, path, manifest, calendar, workers, progress):
    vectors = np.zeros((len(keys), _WIDTH), dtype=np.float32)
    starts = np.full(len(keys), np.datetime64("NaT", "D"))
    jobs = [
        (str(stock), tuple(group["date"].dt.strftime("%Y-%m-%d")))
        for stock, group in keys.loc[keys["date"].le(pd.Timestamp(manifest["latest_date"]))].groupby(
            "stock", sort=True, observed=True,
        )
    ]
    if not jobs:
        return vectors, starts.view(np.int64), 0
    offsets = pd.Series(keys.index, index=pd.MultiIndex.from_frame(keys[_KEYS]))
    replay = partial(_query_symbol, path=path, revision=manifest["revision"], calendar=calendar)
    parity_count = 0

    def collect(results):
        nonlocal parity_count
        for count, (stock, dates, first, matrix, checked) in enumerate(results, 1):
            positions = offsets.loc[list(zip((stock,) * len(dates), pd.to_datetime(dates)))].to_numpy()
            vectors[positions] = matrix
            starts[positions] = np.asarray(first, dtype="datetime64[D]")
            parity_count += checked
            if progress is not None and (count == len(jobs) or count % 250 == 0):
                progress("query_windows", count, len(jobs))

    if workers == 1:
        collect(map(replay, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as workers_pool:
            collect(workers_pool.map(replay, jobs, chunksize=8))
    return vectors, starts.view(np.int64), parity_count


def _label_candidates(panel, sessions, benchmark, cutoff):
    eligible = panel["signal_eligible"].eq(True) & np.isfinite(panel["target"])
    labels = panel.loc[eligible, [*_KEYS, "label_end", "target"]].copy()
    maturity = pd.Series(sessions, index=sessions).shift(-(LABEL_HORIZON + 1))
    if labels["label_end"].isna().any() or not labels["label_end"].eq(labels["date"].map(maturity)).all():
        raise ValueError("RAG 历史样本必须使用 T+1 至 T+6 交易日标签。")
    labels = labels.loc[labels["label_end"].lt(cutoff)]
    execution_columns = {"open", "trade_open", "has_trade_price", "volume"}
    if not execution_columns.issubset(panel.columns) or labels.empty:
        return labels, "verified_upstream_expert_panel"
    benchmark_open = benchmark.set_index("date")["open"] if "date" in benchmark else benchmark["open"]
    opens = panel["open"].where(
        panel["has_trade_price"].eq(True) & panel["trade_open"].gt(0) & panel["volume"].gt(0)
    )
    opens.index = pd.MultiIndex.from_frame(panel[_KEYS])
    starts = labels["date"].map(pd.Series(sessions, index=sessions).shift(-1))
    start_px = opens.reindex(pd.MultiIndex.from_arrays([labels["stock"], starts])).to_numpy()
    end_px = opens.reindex(pd.MultiIndex.from_frame(labels[["stock", "label_end"]])).to_numpy()
    expected = end_px / start_px - labels["label_end"].map(benchmark_open).to_numpy() / starts.map(
        benchmark_open
    ).to_numpy()
    if not np.allclose(expected, labels["target"], atol=1e-12, rtol=0):
        raise ValueError("RAG 历史样本标签无法由冻结开盘价和同期基准重算。")
    return labels, "recomputed_verified_executable_open_and_benchmark"


def _candidates(connection, labels, latest_query):
    columns = ["stock", "date", "start", "vector", "text_vector"]
    if labels.empty:
        return pd.DataFrame(columns=[*columns, "label_end", "target"])
    cursor = connection.execute(
        '''SELECT symbol AS stock, "end" AS date, "start", vector, text_vector
           FROM cases WHERE window = ? AND "end" >= ? AND "end" < ?''',
        (WINDOW, labels["date"].min().date().isoformat(), latest_query.date().isoformat()),
    )
    chunks = []
    while rows := cursor.fetchmany(20_000):
        indexed = pd.DataFrame.from_records(rows, columns=columns)
        indexed["date"] = pd.to_datetime(indexed["date"])
        matched = indexed.merge(labels, on=_KEYS, how="inner", validate="one_to_one")
        chunks.append(matched)
    if not chunks:
        return pd.DataFrame(columns=[*columns, "label_end", "target"])
    return pd.concat(chunks, ignore_index=True).sort_values(
        ["label_end", "date", "stock"], kind="stable", ignore_index=True,
    )


def _nearest(
    keys, vectors, starts, candidates, *, device, candidate_batch, query_batch, top_k, min_cases, progress,
):
    import torch

    output = keys.copy()
    output[list(_QUANTILES)] = np.nan
    output["rag_neighbors"] = np.int16(0)
    output["rag_case_ids"] = ""
    output["rag_latest_label_end"] = pd.NaT
    output["rag_mean_similarity"] = np.nan
    valid = starts != np.datetime64("NaT", "D").view(np.int64)
    output["rag_reason"] = np.where(valid, "insufficient_mature_neighbors", "evidence_window_unavailable")
    if not valid.any() or candidates.empty:
        return output

    # Score every matured candidate in bounded blocks, then reuse the evidence
    # shortlisting rules for per-date crowding and overlapping windows.
    split = evidence_features.VECTOR_DIMENSION
    candidate_matrix = np.empty((len(candidates), _WIDTH), dtype=np.float32)
    numeric = np.frombuffer(b"".join(candidates.pop("vector")), dtype="<f4").reshape(-1, split)
    candidate_matrix[:, :split] = .75 * _normalize(numeric)
    lexical = np.frombuffer(b"".join(candidates.pop("text_vector")), dtype="<f4").reshape(
        -1, evidence_text.TEXT_DIMENSION
    )
    if not np.isfinite(lexical).all():
        raise ValueError("RAG 索引包含无效事件向量。")
    candidate_matrix[:, split:] = .25 * lexical
    case_tensor = torch.as_tensor(candidate_matrix, device=device)
    all_codes = pd.Index(pd.unique(pd.concat([keys["stock"], candidates["stock"]], ignore_index=True)))
    symbols = all_codes.get_indexer(candidates["stock"])
    query_symbols = all_codes.get_indexer(keys["stock"])
    ends, case_starts, anchors = (_date_int(candidates[column]) for column in ("label_end", "start", "date"))
    if (case_starts > anchors).any():
        raise ValueError("RAG 索引包含倒序窗口。")
    symbol_tensor, anchor_tensor = (torch.as_tensor(array, device=device) for array in (symbols, anchors))
    case_order = np.lexsort((symbols, anchors))
    tie_order = np.empty(len(case_order), dtype=np.int32)
    tie_order[case_order] = np.arange(len(case_order), dtype=np.int32)
    candidate_ids = (
        candidates["stock"].astype(str) + f":{WINDOW}:" + candidates["date"].dt.strftime("%Y-%m-%d")
    ).to_numpy()
    targets = candidates["target"].to_numpy(dtype=float)
    quantiles = np.full((len(keys), len(_QUANTILES)), np.nan)
    n_selected = np.zeros(len(keys), dtype=np.int16)
    mean_similarity = np.full(len(keys), np.nan)
    ids = np.full(len(keys), "", dtype=object)
    latest_maturity = np.full(len(keys), np.datetime64("NaT", "D"))

    groups = output.loc[valid].groupby("date", sort=True).groups
    with torch.inference_mode():
        for done, (day, indexes) in enumerate(groups.items(), 1):
            maturity_end = int(np.searchsorted(ends, _date_int(day), side="left"))
            take = min(SHORTLIST, maturity_end)
            if take < min_cases:
                continue
            positions = indexes.to_numpy(dtype=np.int64)
            for offset in range(0, len(positions), query_batch):
                rows = positions[offset:offset + query_batch]
                query = torch.as_tensor(vectors[rows], device=device)
                ticker = torch.as_tensor(query_symbols[rows, None], device=device)
                first = torch.as_tensor(starts[rows, None], device=device)
                scores, selected = _shortlist(
                    query, ticker, first, maturity_end, take, case_tensor, symbol_tensor, anchor_tensor, candidate_batch,
                )
                for row, score_row, candidates_row in zip(rows, scores, selected):
                    matches = _select(
                        score_row, symbols[candidates_row], case_starts[candidates_row], anchors[candidates_row],
                        tie_order[candidates_row], top_k,
                    )
                    neighbors = candidates_row[matches]
                    size = len(neighbors)
                    n_selected[row] = size
                    if size:
                        score_scale = 1.0 if vectors[row, split:].any() else 1.0 / .75
                        mean_similarity[row] = float(score_row[matches].mean()) * score_scale
                        ids[row] = "|".join(candidate_ids[neighbors])
                        latest_maturity[row] = ends[neighbors].max().view("datetime64[D]")
                    if size >= min_cases:
                        quantiles[row] = np.quantile(targets[neighbors], (.1, .5, .9))
            if progress is not None and (done == len(groups) or done % 20 == 0):
                progress("retrieval_sessions", done, len(groups))
    usable = np.isfinite(quantiles[:, 1])
    if np.any(latest_maturity.view(np.int64) >= _date_int(keys["date"])):
        raise RuntimeError("RAG 历史样本的标签未在信号日前成熟。")
    output[list(_QUANTILES)] = quantiles
    output["rag_neighbors"] = n_selected
    output["rag_case_ids"] = ids
    output["rag_latest_label_end"] = latest_maturity
    output["rag_mean_similarity"] = mean_similarity
    output.loc[usable, "rag_reason"] = "ok"
    return output


def _shortlist(query, ticker, first, end, take, embeddings, symbols, anchors, batch):
    import torch

    top_values = top_locations = None
    for lower in range(0, end, batch):
        upper = min(lower + batch, end)
        current = query @ embeddings[lower:upper].T
        overlap = (ticker == symbols[lower:upper]) & (first <= anchors[lower:upper])
        current.masked_fill_(overlap, -torch.inf)
        values, loc = current.topk(min(take, upper - lower), dim=1, sorted=False)
        loc += lower
        if top_values is None:
            top_values, top_locations = values, loc
        else:
            union = torch.cat((top_values, values), dim=1)
            all_locations = torch.cat((top_locations, loc), dim=1)
            top_values, in_union = union.topk(min(take, union.shape[1]), dim=1, sorted=False)
            top_locations = all_locations.gather(1, in_union)
    return top_values.cpu().numpy(), top_locations.cpu().numpy()


def score(
    frame: pd.DataFrame, sessions: pd.DatetimeIndex, benchmark: pd.DataFrame, *,
    query_keys: pd.DataFrame, index_path: str | Path | None = None, device: str = "auto",
    workers: int | None = None, query_batch: int = 128, candidate_batch: int = 262_144,
    top_k: int = LARGE_SAMPLE, min_cases: int = MIN_OUTCOMES,
    progress: Callable[[str, int, int], None] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Return one row per verified signal key with mature five-session RAG analogs.

    Rank raw 60-bar shapes and event embeddings from a single published
    evidence generation. The raw builder resets on evidenced corporate actions.
    Candidate returns use the expert panel's executable open-to-open excess
    targets. Missing evidence leaves the key visible with an unavailable score.
    """
    import torch

    required = {*_KEYS, "signal_eligible", "label_end", "target"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"RAG 专家训练面板缺少字段：{sorted(missing)}")
    if device not in {"auto", "cpu", "cuda"} or not 1 <= min_cases <= top_k <= SHORTLIST:
        raise ValueError("RAG 设备或样本数设置无效。")
    if workers is None:
        workers = min(10, os.cpu_count() or 1)
    if min(workers, query_batch, candidate_batch) < 1:
        raise ValueError("RAG 进程数和批量大小必须为正。")
    actual_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if actual_device == "cuda" and not torch.cuda.is_available():
        raise ValueError("当前环境无可用 CUDA。")
    if benchmark is None or "open" not in benchmark:
        raise ValueError("RAG 专家训练需要冻结的基准开盘价。")
    sessions = pd.DatetimeIndex(sessions)
    if sessions.empty or sessions.hasnans or not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("RAG 交易日历必须严格递增。")
    panel = frame.assign(**{column: pd.to_datetime(frame[column]) for column in _DAY_COLUMNS})
    keys = query_keys[_KEYS].assign(date=pd.to_datetime(query_keys["date"])).sort_values(
        ["date", "stock"], kind="stable", ignore_index=True,
    )
    if (
        keys.empty or keys.isna().any().any() or keys.duplicated().any() or panel.duplicated(_KEYS).any()
        or not keys["date"].isin(sessions).all()
    ):
        raise ValueError("RAG 评分键必须唯一，且处于有效交易日历。")
    selected = keys.merge(panel[[*_KEYS, "signal_eligible"]], on=_KEYS, how="left", validate="one_to_one")
    if not selected["signal_eligible"].eq(True).all():
        raise ValueError("RAG 评分键未全部通过当日专家股票池资格校验。")

    path = Path(index_path) if index_path is not None else evidence_store.index_path()
    latest_query = keys["date"].max()
    panel = panel.loc[panel["date"].le(latest_query)]
    labels, label_verification = _label_candidates(panel, sessions, benchmark, latest_query)
    with evidence_store.open_index(path) as connection:
        manifest = evidence_store.read_manifest(connection)
        if manifest["status"] != "ready" or manifest["price_basis"] != evidence_features.PRICE_BASIS:
            raise ValueError("RAG 索引尚未发布或窗口使用不同的价格口径。")
        calendar = tuple(
            row[0] for row in connection.execute(
                "SELECT date FROM sessions WHERE date <= ? ORDER BY date", (latest_query.date().isoformat(),)
            )
        )
        candidates = _candidates(connection, labels, latest_query)
    vectors, vector_starts, parity_count = _query_vectors(keys, path, manifest, calendar, workers, progress)
    output = _nearest(
        keys, vectors, vector_starts, candidates, device=actual_device, candidate_batch=candidate_batch,
        query_batch=query_batch, top_k=top_k, min_cases=min_cases, progress=progress,
    )
    output.loc[output["date"].gt(pd.Timestamp(manifest["latest_date"])), "rag_reason"] = "index_not_current"
    available = output["rag_q50"].notna()
    if "board" in panel:
        boards = keys.merge(panel[[*_KEYS, "board"]], on=_KEYS, how="left", validate="one_to_one")["board"]
    else:
        boards = output["stock"].map(lambda stock: _known_board(stock, stock[-2:])).replace(
            {"sz_002_003": "sz_main"},
        )
    coverage_board = pd.DataFrame({"board": boards, "has_rag": available}).groupby(
        "board", observed=True,
    )["has_rag"].agg(["size", "sum"])
    metadata = {
        "index_run_id": manifest["run_id"],
        "index_revision": manifest["revision"],
        "index_latest_date": manifest["latest_date"],
        "index_price_basis": manifest["price_basis"],
        "historical_data_policy": manifest.get("source", {}).get("historical_data_policy"),
        "index_embedding_algorithms": manifest.get("compatibility", {}).get("algorithms"),
        "replayed_feature_sha256": _fingerprint(evidence_features.__file__),
        "replayed_text_sha256": _fingerprint(evidence_text.__file__),
        "window": WINDOW,
        "text_version": evidence_text.TEXT_VERSION,
        "archived_anchors_checked": parity_count,
        "device": actual_device,
        "query_batch": query_batch,
        "candidate_batch": candidate_batch,
        "top_k": top_k,
        "min_cases": min_cases,
        "ranking": "matured full-pool cosine shortlist; 75% numeric, 25% events",
        "label_source": "verified T+1_to_T+6_adjusted_open_excess_vs_csi300",
        "label_verification": label_verification,
        "label_maturity_policy": "neighbor_label_end_strictly_before_query_session",
        "candidate_rows": len(candidates),
        "query_rows": len(output),
        "query_stocks": int(output["stock"].nunique()),
        "available_rows": int(available.sum()),
        "available_stocks": int(output.loc[available, "stock"].nunique()),
        "missing_rows": int((~available).sum()),
        "reasons": dict(Counter(output["rag_reason"])),
        "coverage_by_board": {
            str(board): {"eligible": int(total), "available": int(usable)}
            for board, total, usable in coverage_board.itertuples()
        },
    }
    return output, metadata
