"""Point-in-time historical analog features for the five-session training target."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from functools import lru_cache

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .evidence_api import LARGE_SAMPLE, MAX_CASES_PER_ANCHOR, MIN_OUTCOMES, SHORTLIST
from .evidence_features import VECTOR_DIMENSION
from .evidence_text import TEXT_DIMENSION, TEXT_VERSION, encode_text

WINDOW = 60
SUFFIXES = ("q10", "q50", "q90", "positive_rate", "mean_distance", "n", "n_dates", "available")
NUMERIC_FEATURES = tuple(f"rag_numeric_{suffix}" for suffix in SUFFIXES)
MIXED_FEATURES = tuple(f"rag_mixed_{suffix}" for suffix in SUFFIXES)
REQUIRED = {"stock", "date", "label_end", "target", "signal_eligible", "rag_vector", "rag_tags", "rag_start"}
_MISSING_DATE = np.datetime64("NaT", "D").view("i8")


def _days(values: Iterable) -> np.ndarray:
    return pd.to_datetime(list(values), errors="raise").to_numpy(dtype="datetime64[D]").view("i8")


def _vectors(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.zeros((len(values), VECTOR_DIMENSION), dtype=np.float32)
    valid = np.zeros(len(values), dtype=bool)
    for number, vector in enumerate(values):
        if isinstance(vector, (tuple, list, np.ndarray)):
            if len(vector) != VECTOR_DIMENSION:
                raise ValueError("RAG 日线向量维数不匹配。")
            converted = np.asarray(vector, dtype=np.float32)
            if np.isfinite(converted).all():
                norm = float(np.linalg.norm(converted))
                if norm > 0:
                    valid[number] = True
                    matrix[number] = converted / norm
    return matrix, valid


@lru_cache(maxsize=4096)
def _tag_vector(tags: tuple[str, ...]) -> np.ndarray:
    return encode_text("", tags)


def _tags(value: object) -> tuple[str, ...]:
    if isinstance(value, (tuple, list, np.ndarray)):
        return tuple(sorted({str(tag) for tag in value}))
    return ()


def _select(
    scores: np.ndarray, stock: np.ndarray, starts: np.ndarray, anchors: np.ndarray,
    tie_rank: np.ndarray, top_k: int,
) -> np.ndarray:
    count = min(len(scores), SHORTLIST)
    if not count:
        return np.empty(0, dtype=np.int32)
    floor = np.partition(scores, len(scores) - count)[-count]
    possible = np.flatnonzero((scores >= floor) & np.isfinite(scores))
    ranking = possible[np.lexsort((-tie_rank[possible], -scores[possible]))][:count]
    accepted = []
    windows: dict[int, list[tuple[int, int]]] = defaultdict(list)
    anchor_counts: dict[int, int] = defaultdict(int)
    for item in ranking:
        ticker, first, last = int(stock[item]), int(starts[item]), int(anchors[item])
        if anchor_counts[last] >= MAX_CASES_PER_ANCHOR:
            continue
        if any(first <= accepted_end and last >= accepted_start for accepted_start, accepted_end in windows[ticker]):
            continue
        accepted.append(item)
        windows[ticker].append((first, last))
        anchor_counts[last] += 1
        if len(accepted) == top_k:
            break
    return np.asarray(accepted, dtype=np.int32)


def _summarize(targets: np.ndarray, scores: np.ndarray, anchors: np.ndarray, min_cases: int) -> tuple:
    size = len(targets)
    n_dates = len(np.unique(anchors))
    if size < min_cases:
        return (np.nan, np.nan, np.nan, np.nan, np.nan, size, n_dates, 0)
    return (
        *np.quantile(targets, [0.10, 0.50, 0.90]), float(np.mean(targets > 0)),
        float(np.mean(1 - scores)), size, n_dates, 1,
    )


def _series(frame: pd.DataFrame, key: str, default=None) -> Iterable:
    return frame[key] if key in frame else (default for _ in range(len(frame)))


def attach_retrieval(
    panel: pd.DataFrame, *, candidate_stride: int = 5, top_k: int = LARGE_SAMPLE,
    min_cases: int = MIN_OUTCOMES, calendar: Iterable | None = None,
    query_dates: Iterable | None = None, blas_threads: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return input rows plus two analog feature families and the selected analogs.

    Required dates are market sessions. Both families use the same candidate pool, ordered
    by the aligned open-to-open label maturity date. At T, only labels ending before T
    qualify. A supplied market calendar determines the deterministic stride phase.
    Optional extra event anchors may be marked on the panel by the causal feature builder.
    """
    if missing := REQUIRED.difference(panel.columns):
        raise ValueError(f"RAG 训练面板缺少字段：{sorted(missing)}")
    if not 1 <= min_cases <= top_k <= SHORTLIST or candidate_stride < 1 or blas_threads < 1:
        raise ValueError("RAG 检索的样本门槛、步长或线程数无效。")
    features = (*NUMERIC_FEATURES, *MIXED_FEATURES)
    if overlap := set(features).intersection(panel.columns):
        raise ValueError(f"RAG 特征已存在：{sorted(overlap)}")

    dates, starts, ends = (_days(panel[column]) for column in ("date", "rag_start", "label_end"))
    stocks, symbols = pd.factorize(panel["stock"], sort=True)
    if np.any(stocks < 0) or np.any(dates == _MISSING_DATE):
        raise ValueError("RAG 训练面板必须有股票代码及有效交易日。")
    if pd.MultiIndex.from_arrays([stocks, dates]).has_duplicates:
        raise ValueError("RAG 训练面板存在重复股票交易日。")

    sessions = _days(calendar) if calendar is not None else np.unique(dates)
    if (np.any(sessions == _MISSING_DATE) or np.any(sessions[1:] <= sessions[:-1])
            or not np.isin(dates, sessions).all()):
        raise ValueError("RAG 窗口需要一份有序并覆盖面板行情的交易日历。")
    phase = np.searchsorted(sessions, dates)
    scheduled = phase % candidate_stride == 0
    if "rag_candidate_anchor" in panel:
        scheduled |= panel["rag_candidate_anchor"].eq(True).fillna(False).to_numpy(dtype=bool)

    vectors, vector_valid = _vectors(panel["rag_vector"])
    signal_valid = panel["signal_eligible"].eq(True).fillna(False).to_numpy(dtype=bool)
    usable = vector_valid & signal_valid & (starts != _MISSING_DATE) & (starts <= dates)
    targets = pd.to_numeric(panel["target"], errors="raise").to_numpy(dtype=float, na_value=np.nan)
    candidate_rows = np.flatnonzero(usable & scheduled & np.isfinite(targets) & (ends > dates))
    maturity_order = np.lexsort((stocks[candidate_rows], dates[candidate_rows], ends[candidate_rows]))
    candidates = candidate_rows[maturity_order]
    candidate_end = ends[candidates]
    candidate_vecs = vectors[candidates]
    candidate_stocks, candidate_starts, candidate_dates = (array[candidates] for array in (stocks, starts, dates))
    candidate_order = np.lexsort((candidate_stocks, candidate_dates))
    tie_rank = np.empty(len(candidates), dtype=np.int32)
    tie_rank[candidate_order] = np.arange(len(candidates), dtype=np.int32)

    tags = [_tags(value) for value in panel["rag_tags"]]
    summaries = list(_series(panel, "rag_summary"))
    documents = np.empty((len(candidates), TEXT_DIMENSION), dtype=np.float32)
    for offset, row in enumerate(candidates):
        summary = summaries[row]
        documents[offset] = encode_text(summary, tags[row]) if isinstance(summary, str) else _tag_vector(tags[row])

    requested = np.isin(dates, _days(query_dates)) if query_dates is not None else np.ones(len(panel), dtype=bool)
    queries = np.flatnonzero(usable & requested)
    queries = queries[np.lexsort((stocks[queries], dates[queries]))]
    anchors, group_starts = np.unique(dates[queries], return_index=True)

    output = np.full((len(panel), 2, len(SUFFIXES)), np.nan)
    output[:, :, -3:] = 0
    max_audit = len(queries) * top_k * 2
    trace_query = np.empty(max_audit, dtype=np.int32)
    trace_neighbor = np.empty(max_audit, dtype=np.int32)
    trace_mode = np.empty(max_audit, dtype=np.int8)
    trace_rank = np.empty(max_audit, dtype=np.int16)
    trace_score = np.empty(max_audit, dtype=np.float32)
    written = 0
    with threadpool_limits(limits=blas_threads, user_api="blas"):
        for group, anchor in enumerate(anchors):
            eligible_count = int(np.searchsorted(candidate_end, anchor, side="left"))
            if eligible_count == 0:
                continue
            group_end = group_starts[group + 1] if group + 1 < len(anchors) else len(queries)
            current = queries[group_starts[group]:group_end]
            past = slice(0, eligible_count)
            numeric = np.clip(vectors[current] @ candidate_vecs[past].T, -1, 1)
            texts = np.stack([_tag_vector(tags[row]) for row in current])
            lexical = np.clip(texts @ documents[past].T, -1, 1)
            mixed = np.where(np.any(texts, axis=1)[:, None], 0.75 * numeric + 0.25 * lexical, numeric)
            for offset, row in enumerate(current):
                exclude = (candidate_stocks[past] == stocks[row]) & (candidate_dates[past] >= starts[row])
                for mode, matrix in enumerate((numeric, mixed)):
                    scores = matrix[offset]
                    scores[exclude] = -np.inf
                    selected = _select(scores, candidate_stocks[past], candidate_starts[past], candidate_dates[past],
                                       tie_rank[past], top_k)
                    neighbors = candidates[selected]
                    output[row, mode] = _summarize(targets[neighbors], scores[selected], dates[neighbors], min_cases)
                    size = len(neighbors)
                    write_to = slice(written, written + size)
                    trace_query[write_to] = row
                    trace_neighbor[write_to] = neighbors
                    trace_mode[write_to] = mode
                    trace_rank[write_to] = np.arange(1, size + 1)
                    trace_score[write_to] = scores[selected]
                    written += size

    if np.any(ends[trace_neighbor[:written]] >= dates[trace_query[:written]]):
        raise RuntimeError("RAG 审计发现未来标签。")
    query, neighbor = trace_query[:written], trace_neighbor[:written]
    audit = pd.DataFrame({
        "stock": pd.Categorical.from_codes(stocks[query], symbols),
        "date": dates[query].view("datetime64[D]"),
        "mode": pd.Categorical.from_codes(trace_mode[:written], ["numeric", "mixed"]),
        "rank": trace_rank[:written],
        "neighbor_stock": pd.Categorical.from_codes(stocks[neighbor], symbols),
        "neighbor_date": dates[neighbor].view("datetime64[D]"),
        "neighbor_start": starts[neighbor].view("datetime64[D]"),
        "neighbor_label_end": ends[neighbor].view("datetime64[D]"),
        "neighbor_target": targets[neighbor],
        "neighbor_window": np.full(written, WINDOW, dtype=np.uint8),
        "similarity": trace_score[:written],
    })
    augmented = pd.concat([panel, pd.DataFrame(output.reshape(len(panel), len(features)), index=panel.index, columns=features)], axis=1)
    metadata = {
        "window": WINDOW, "top_k": top_k, "min_cases": min_cases, "candidate_stride": candidate_stride,
        "maximum_cases_per_history_date": MAX_CASES_PER_ANCHOR,
        "ranking": {"numeric": "cosine", "mixed": "75% numeric cosine + 25% event cosine"},
        "text_version": TEXT_VERSION, "target_source": "frozen_panel_open_to_open_excess_vs_csi300",
        "label_maturity_policy": "neighbor_label_end_strictly_before_query_session",
        "candidate_count": len(candidates), "query_count": len(queries), "audit_rows": written,
        "numeric_available": int(output[:, 0, -1].sum()), "mixed_available": int(output[:, 1, -1].sum()),
        "extra_event_anchors_column": "rag_candidate_anchor" if "rag_candidate_anchor" in panel else None,
    }
    return augmented, audit, metadata
