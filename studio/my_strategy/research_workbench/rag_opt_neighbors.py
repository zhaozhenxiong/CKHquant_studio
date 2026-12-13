"""Predeclared point-in-time ablations of pure numeric RAG retrieval."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .evidence_api import LARGE_SAMPLE, MAX_CASES_PER_ANCHOR, MIN_OUTCOMES, SHORTLIST
from .rag_training_retrieval import (
    NUMERIC_FEATURES, SUFFIXES, WINDOW, _MISSING_DATE, _days, _select, _summarize, _vectors,
)

VARIANT_FEATURES = {
    name: tuple(f"rag_{name}_{suffix}" for suffix in SUFFIXES)
    for name in ("industry_liquidity", "regime_match", "shrinkage")
}
AMOUNT_WINDOW, MIN_AMOUNT_SESSIONS = 20, 10
AMOUNT_RATIO = 2.0
REGIME_WINDOW, REGIME_THRESHOLD = 20, 0.03
PRIOR_DATE_STRENGTH = 10
STRIDE = 5
_FEATURES = tuple(column for family in VARIANT_FEATURES.values() for column in family)
_REQUIRED = {"stock", "date", "label_end", "target", "signal_eligible", "rag_vector", "rag_start", "industry", "amount"}
_MISSING_REGIME = -2


def _conditioning(
    panel: pd.DataFrame, stocks: np.ndarray, symbols: pd.Index, sessions: np.ndarray,
    phase: np.ndarray, benchmark_close: pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = panel["industry"].astype("string").str.strip()
    labels = labels.mask(labels.str.lower().isin({"", "unknown", "none", "nan", "-"}))
    industry, _ = pd.factorize(labels, sort=True)
    session_index = pd.DatetimeIndex(sessions.view("datetime64[D]"))
    amounts = pd.to_numeric(panel["amount"], errors="raise").to_numpy(dtype=float, na_value=np.nan, copy=True)
    amounts[~np.isfinite(amounts) | (amounts <= 0)] = np.nan
    if "has_trade_price" in panel:
        amounts[~panel["has_trade_price"].eq(True).fillna(False).to_numpy(dtype=bool)] = np.nan
    wide = np.full((len(sessions), len(symbols)), np.nan)
    wide[phase, stocks] = amounts
    trailing_amounts = (
        pd.DataFrame(wide, index=session_index)
        .shift(1).rolling(AMOUNT_WINDOW, min_periods=MIN_AMOUNT_SESSIONS).median().to_numpy()
    )
    liquidity = trailing_amounts[phase, stocks]
    benchmark = pd.Series(
        pd.to_numeric(benchmark_close, errors="raise").to_numpy(dtype=float, na_value=np.nan),
        index=pd.to_datetime(benchmark_close.index),
    )
    if not benchmark.index.is_unique:
        raise ValueError("市场状态条件需要唯一日期的基准收盘价。")
    benchmark = benchmark.reindex(session_index).where(lambda series: np.isfinite(series) & series.gt(0))
    prior_returns = benchmark.pct_change(REGIME_WINDOW, fill_method=None).shift(1).to_numpy()
    regime = np.select(
        (prior_returns < -REGIME_THRESHOLD, prior_returns > REGIME_THRESHOLD, np.isfinite(prior_returns)),
        (-1, 1, 0), default=_MISSING_REGIME,
    )
    return industry, liquidity, regime[phase]


def _shrink(moments: tuple, pooled: tuple) -> tuple:
    if not moments[-1]:
        return moments
    n_dates = moments[-2]
    weight = n_dates / (n_dates + PRIOR_DATE_STRENGTH)
    return (*tuple(weight * x + (1 - weight) * y for x, y in zip(moments[:4], pooled, strict=True)), *moments[4:])


def build_variants(
    panel: pd.DataFrame, benchmark_close: pd.Series, *, evaluation_end: str | pd.Timestamp,
    calendar: Iterable | None = None, query_dates: Iterable | None = None, blas_threads: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Add three retrieval variants and a ranked, mature-label audit."""
    if missing := _REQUIRED - set(panel):
        raise ValueError(f"近邻优化面板缺少字段：{sorted(missing)}")
    if overlap := set(_FEATURES) & set(panel):
        raise ValueError(f"近邻优化字段已存在：{sorted(overlap)}")
    if blas_threads < 1:
        raise ValueError("近邻优化需要正的 BLAS 线程数。")

    dates, starts, ends = (_days(panel[column]) for column in ("date", "rag_start", "label_end"))
    stocks, symbols = pd.factorize(panel["stock"], sort=True)
    if np.any(stocks < 0) or np.any(dates == _MISSING_DATE) or pd.MultiIndex.from_arrays([stocks, dates]).has_duplicates:
        raise ValueError("近邻优化面板需要有效且唯一的股票交易日。")
    sessions = _days(calendar) if calendar is not None else np.unique(dates)
    cutoff = _days([evaluation_end])[0]
    if (np.any(sessions == _MISSING_DATE) or np.any(sessions[1:] <= sessions[:-1])
            or not np.isin(dates, sessions).all() or cutoff not in sessions):
        raise ValueError("交易日历必须有序并覆盖面板与复验截止日。")
    phase = np.searchsorted(sessions, dates)
    industry, liquidity, regime = _conditioning(panel, stocks, symbols, sessions, phase, benchmark_close)

    vectors, vector_valid = _vectors(panel["rag_vector"])
    usable = vector_valid & panel["signal_eligible"].eq(True).fillna(False).to_numpy(dtype=bool)
    usable &= (starts != _MISSING_DATE) & (starts <= dates)
    requested = dates <= cutoff
    scheduled = phase % STRIDE == 0
    if "rag_candidate_anchor" in panel:
        scheduled |= panel["rag_candidate_anchor"].eq(True).fillna(False).to_numpy(dtype=bool)
    maturity = requested & (ends > dates) & (ends < cutoff)
    targets = pd.to_numeric(panel["target"].where(maturity), errors="raise").to_numpy(dtype=float, na_value=np.nan)
    rows = np.flatnonzero(usable & scheduled & maturity & np.isfinite(targets))
    candidates = rows[np.lexsort((stocks[rows], dates[rows], ends[rows]))]
    candidate_ends = ends[candidates]
    cs, ca, cz, ci, cl, cr = (values[candidates] for values in (stocks, dates, starts, industry, liquidity, regime))
    candidate_vectors = vectors[candidates]
    tie = np.empty(len(candidates), dtype=np.int32)
    tie[np.lexsort((cs, ca))] = np.arange(len(candidates), dtype=np.int32)

    if query_dates is not None:
        days = _days(query_dates)
        if np.any(days > cutoff) or not np.isin(days, sessions).all():
            raise ValueError("验证查询日期必须是复验截止日内的交易日。")
        requested &= np.isin(dates, days)
    queries = np.flatnonzero(usable & requested)
    queries = queries[np.lexsort((stocks[queries], dates[queries]))]
    anchors, groups = np.unique(dates[queries], return_index=True)
    output = np.full((len(panel), len(VARIANT_FEATURES), len(SUFFIXES)), np.nan)
    output[:, :, -3:] = 0
    archived = panel[list(NUMERIC_FEATURES)].to_numpy(dtype=float, na_value=np.nan) if set(NUMERIC_FEATURES) <= set(panel) else None
    capacity = len(queries) * len(VARIANT_FEATURES) * LARGE_SAMPLE
    trace_query, trace_neighbor = (np.empty(capacity, dtype=np.int32) for _ in range(2))
    trace_mode = np.empty(capacity, dtype=np.int8)
    trace_rank = np.empty(capacity, dtype=np.int16)
    trace_score = np.empty(capacity, dtype=np.float32)
    numeric_parity, written = 0, 0

    with threadpool_limits(limits=blas_threads, user_api="blas"):
        for group, anchor in enumerate(anchors):
            limit = int(np.searchsorted(candidate_ends, anchor, side="left"))
            stop = groups[group + 1] if group + 1 < len(groups) else len(queries)
            current = queries[groups[group]:stop]
            past = slice(limit)
            scores_by_query = np.clip(vectors[current] @ candidate_vectors[past].T, -1, 1)
            pool = targets[candidates[past]]
            pooled = (*np.quantile(pool, [0.10, 0.50, 0.90]), float(np.mean(pool > 0))) if limit else ()
            for row, scores in zip(current, scores_by_query, strict=True):
                scores[(cs[past] == stocks[row]) & (ca[past] >= starts[row])] = -np.inf
                eligible_industry = ((industry[row] >= 0) & (ci[past] == industry[row])
                                     & (cl[past] >= liquidity[row] / AMOUNT_RATIO)
                                     & (cl[past] <= liquidity[row] * AMOUNT_RATIO))
                eligible_regime = (regime[row] != _MISSING_REGIME) & (cr[past] == regime[row])
                score_variants = (np.where(eligible_industry, scores, -np.inf),
                                  np.where(eligible_regime, scores, -np.inf), scores)
                for mode, scoring in enumerate(score_variants):
                    selected = _select(scoring, cs[past], cz[past], ca[past], tie[past], LARGE_SAMPLE)
                    neighbors = candidates[selected]
                    moments = _summarize(targets[neighbors], scoring[selected], dates[neighbors], MIN_OUTCOMES)
                    if mode == 2:
                        if archived is not None:
                            if not np.allclose(moments, archived[row], equal_nan=True, rtol=1e-5, atol=1e-6):
                                raise ValueError(f"纯量价参考与冻结面板不一致：{panel.iloc[row]['stock']} {panel.iloc[row]['date']}")
                            numeric_parity += 1
                        moments = _shrink(moments, pooled)
                    output[row, mode] = moments
                    size = len(neighbors)
                    block = slice(written, written + size)
                    trace_query[block], trace_neighbor[block], trace_mode[block] = row, neighbors, mode
                    trace_rank[block] = np.arange(1, size + 1)
                    trace_score[block] = scoring[selected]
                    written += size

    query, neighbor = trace_query[:written], trace_neighbor[:written]
    if np.any(ends[neighbor] >= dates[query]):
        raise RuntimeError("近邻优化审计发现未成熟标签。")
    audit = pd.DataFrame({
        "stock": pd.Categorical.from_codes(stocks[query], symbols),
        "date": dates[query].view("datetime64[D]"),
        "mode": pd.Categorical.from_codes(trace_mode[:written], list(VARIANT_FEATURES)),
        "rank": trace_rank[:written],
        "neighbor_stock": pd.Categorical.from_codes(stocks[neighbor], symbols),
        "neighbor_date": dates[neighbor].view("datetime64[D]"),
        "neighbor_start": starts[neighbor].view("datetime64[D]"),
        "neighbor_label_end": ends[neighbor].view("datetime64[D]"),
        "neighbor_target": targets[neighbor],
        "neighbor_window": np.full(written, WINDOW, dtype=np.uint8),
        "similarity": trace_score[:written],
    })
    augmented = pd.concat([
        panel, pd.DataFrame(output.reshape(len(panel), len(_FEATURES)), index=panel.index, columns=_FEATURES),
    ], axis=1)
    metadata = {
        "window": WINDOW, "top_k": LARGE_SAMPLE, "minimum_cases": MIN_OUTCOMES,
        "shortlist": SHORTLIST, "candidate_stride": STRIDE, "maximum_cases_per_history_date": MAX_CASES_PER_ANCHOR,
        "evaluation_end": pd.Timestamp(evaluation_end).date().isoformat(), "query_rows": len(queries),
        "mature_candidate_pool": len(candidates), "audit_rows": written, "numeric_reference_parity_rows": numeric_parity,
        "label_maturity": "T_plus_1_to_T_plus_6_open_excess_label_end_strictly_before_query",
        "variants": {
            "industry_liquidity": {
                "exact_industry": True, "amount": "trailing_median", "amount_window_sessions": AMOUNT_WINDOW,
                "amount_minimum_observations": MIN_AMOUNT_SESSIONS, "amount_lag_sessions": 1,
                "amount_ratio_bounds": [1 / AMOUNT_RATIO, AMOUNT_RATIO],
            },
            "regime_match": {
                "matching": "exact", "benchmark": "000300.SH", "return_window_sessions": REGIME_WINDOW,
                "return_lag_sessions": 1, "bins": [-REGIME_THRESHOLD, REGIME_THRESHOLD],
            },
            "shrinkage": {
                "pool": "mature_scheduled_labels_at_query", "prior_date_strength": PRIOR_DATE_STRENGTH,
                "blended_moments": list(SUFFIXES[:4]), "weight": "distinct_neighbor_dates/(distinct_neighbor_dates+10)",
            },
        },
    }
    for mode, config in enumerate(metadata["variants"].values()):
        config["available_rows"] = int(output[queries, mode, -1].sum())
        config["fallback_rows"] = len(queries) - config["available_rows"]
    return augmented, audit, metadata


def verify_variant_cutoffs(
    panel: pd.DataFrame, augmented: pd.DataFrame, audit: pd.DataFrame, benchmark_close: pd.Series,
    calendar: Iterable, cutoffs: Iterable, *, blas_threads: int = 4,
) -> list[dict]:
    """Rebuild real dated features from truncated panels and compare ranked neighbors."""
    calendar = pd.DatetimeIndex(calendar)
    benchmark_close = benchmark_close.copy()
    benchmark_close.index = pd.to_datetime(benchmark_close.index)
    dates = pd.to_datetime(panel["date"])
    checks = []
    keys = ["stock", "date", "mode", "rank", "neighbor_stock", "neighbor_date", "neighbor_start", "neighbor_label_end"]
    for value in cutoffs:
        cutoff = pd.Timestamp(value)
        day = dates.eq(cutoff)
        if not day.any():
            raise ValueError(f"没有复验切点 {cutoff.date()} 的股票日。")
        prefix = panel.loc[dates.le(cutoff)]
        checks_frame, checks_audit, prefix_meta = build_variants(
            prefix, benchmark_close.loc[benchmark_close.index <= cutoff], evaluation_end=cutoff,
            calendar=calendar[calendar <= cutoff], query_dates=[cutoff], blas_threads=blas_threads,
        )
        expected = augmented.loc[day, list(_FEATURES)]
        actual = checks_frame.loc[pd.to_datetime(checks_frame["date"]).eq(cutoff), list(_FEATURES)]
        if not np.allclose(expected.to_numpy(dtype=float), actual.to_numpy(dtype=float), equal_nan=True, rtol=1e-6, atol=1e-7):
            raise ValueError(f"近邻优化 {cutoff.date()} 前缀特征复算不一致。")
        left = audit.loc[audit["date"].eq(cutoff), keys].astype({"stock": "string", "neighbor_stock": "string"})
        right = checks_audit[keys].astype({"stock": "string", "neighbor_stock": "string"})
        pd.testing.assert_frame_equal(left.reset_index(drop=True), right.reset_index(drop=True))
        checks.append({
            "date": cutoff.date().isoformat(), "stock_days": len(actual),
            "query_rows": prefix_meta["query_rows"], "audit_rows": len(right),
            "features_match": True, "neighbor_ranks_match": True,
        })
    return checks
