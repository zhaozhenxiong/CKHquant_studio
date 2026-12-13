"""Causality, sampling, and lexical controls for batched historical analogs."""

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench.evidence_features import VECTOR_DIMENSION
from my_strategy.research_workbench.rag_training_retrieval import MIXED_FEATURES, NUMERIC_FEATURES, attach_retrieval


def _sample(symbol, anchor, first, maturity, target=0.04, tag="wyckoff:spring", **extra):
    return {
        "stock": symbol,
        "date": pd.Timestamp(anchor),
        "label_end": pd.Timestamp(maturity),
        "target": target,
        "signal_eligible": True,
        "rag_vector": [1.0] + [0.0] * (VECTOR_DIMENSION - 1),
        "rag_tags": [tag],
        "rag_start": pd.Timestamp(first),
        "rag_summary": "",
        **extra,
    }


def _fold(frame, cutoff, **kwargs):
    return attach_retrieval(frame, query_dates=[cutoff], candidate_stride=1, top_k=10, min_cases=1, **kwargs)


def test_retrieval_requires_prior_label_and_removes_overlapping_samples():
    cutoff = "2026-01-18"
    frame = pd.DataFrame([
        _sample("000001.SZ", "2026-01-05", "2026-01-01", "2026-01-07"),
        _sample("000002.SZ", "2026-01-08", "2026-01-04", "2026-01-11"),
        _sample("000002.SZ", "2026-01-10", "2026-01-07", "2026-01-13"),
        _sample("000003.SZ", "2026-01-11", "2026-01-07", "2026-01-18", 100),
        _sample("000001.SZ", "2026-01-14", "2026-01-09", "2026-01-15", 200),
        _sample("000001.SZ", cutoff, "2026-01-12", "2026-01-24", 300),
        _sample("000004.SZ", "2026-01-19", "2026-01-14", "2026-01-21", 400),
    ], index=pd.Index(["past", "deduplicated", "selected", "mature_today", "overlapping",
                       "query", "later"], name="provided_index"))
    augmented, audit, metadata = _fold(frame, cutoff)
    assert augmented.index.equals(frame.index)
    assert augmented.loc["query", "rag_numeric_n"] == 2
    assert augmented.loc["query", "rag_mixed_q50"] == pytest.approx(0.04)
    assert metadata["query_count"] == 1
    assert len(audit) == 4
    assert (audit["neighbor_label_end"] < audit["date"]).all()
    assert audit["neighbor_date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-01-10", "2026-01-05"] * 2
    assert set(audit["neighbor_window"]) == {60}


def test_augmented_features_and_neighbor_trace_are_prefix_stable():
    cutoff = "2026-01-18"
    calendar = pd.date_range("2026-01-01", "2026-01-31")
    old = pd.DataFrame([
        _sample("000004.SZ", "2026-01-02", "2026-01-01", "2026-01-03", -0.02),
        _sample("000002.SZ", "2026-01-05", "2026-01-01", "2026-01-07", 0.03),
        _sample("000002.SZ", "2026-01-12", "2026-01-10", "2026-01-20", 20),
        _sample("000003.SZ", cutoff, "2026-01-14", "2026-01-22", 30),
    ])
    future = pd.DataFrame([
        _sample("000001.SZ", "2026-01-19", "2026-01-06", "2026-01-22", 40),
        _sample("000004.SZ", "2026-01-22", "2026-01-09", "2026-01-24", -50),
    ])
    all_rows = pd.concat([old, future], ignore_index=True).sample(frac=1, random_state=9)
    historical = old.copy()
    historical.loc[historical["label_end"].ge(cutoff), "target"] = np.nan
    left, trace_left, _ = _fold(historical, cutoff, calendar=calendar[:18])
    right, trace_right, _ = _fold(all_rows, cutoff, calendar=calendar)
    features = [*NUMERIC_FEATURES, *MIXED_FEATURES]
    pd.testing.assert_frame_equal(left.loc[left.date.eq(cutoff), features],
                                  right.loc[right.date.eq(cutoff), features])
    pd.testing.assert_frame_equal(trace_left, trace_right, check_categorical=False)


def test_mixed_mode_uses_event_evidence_with_equal_numeric_similarity():
    cutoff = "2026-01-18"
    frame = pd.DataFrame([
        _sample("000001.SZ", "2026-01-05", "2026-01-01", "2026-01-07", 0.12),
        _sample("000002.SZ", "2026-01-06", "2026-01-02", "2026-01-08", -0.12, "ict:fvg_bearish"),
        _sample("000003.SZ", cutoff, "2026-01-10", "2026-01-20"),
    ])
    result, audit, _ = attach_retrieval(frame, query_dates=[cutoff], candidate_stride=1, top_k=1, min_cases=1)
    assert result.loc[2, "rag_numeric_q50"] == pytest.approx(-0.12)
    assert result.loc[2, "rag_mixed_q50"] == pytest.approx(0.12)
    assert audit["neighbor_stock"].tolist() == ["000002.SZ", "000001.SZ"]


def test_each_history_date_has_cap_and_low_n_has_missing_target_features():
    cutoff = "2026-01-18"
    frame = pd.DataFrame([
        *[_sample(f"00000{number}.SZ", "2026-01-05", "2026-01-01", "2026-01-07") for number in range(1, 6)],
        _sample("000010.SZ", cutoff, "2026-01-10", "2026-01-20"),
    ])
    result, audit, _ = attach_retrieval(frame, query_dates=[cutoff], candidate_stride=1, top_k=5, min_cases=4)
    assert result.loc[5, "rag_numeric_n"] == 3
    assert result.loc[5, "rag_numeric_n_dates"] == 1
    assert result.loc[5, "rag_numeric_available"] == 0
    assert np.isnan(result.loc[5, "rag_mixed_q50"])
    assert audit.groupby("mode", observed=True).size().tolist() == [3, 3]
    assert set(audit["neighbor_stock"]) == {"000003.SZ", "000004.SZ", "000005.SZ"}


def test_empty_and_unavailable_rows_keep_common_panel():
    empty = pd.DataFrame([_sample("000001.SZ", "2026-01-05", "2026-01-01", "2026-01-07")]).iloc[:0]
    result, audit, metadata = attach_retrieval(empty)
    assert result.empty and audit.empty and metadata["query_count"] == 0
    frame = pd.DataFrame([_sample("000001.SZ", "2026-01-05", "2026-01-01", "2026-01-07")])
    frame["signal_eligible"] = pd.array([pd.NA], dtype="boolean")
    result, audit, _ = attach_retrieval(frame)
    assert len(result) == 1 and audit.empty
    assert result.loc[0, "rag_numeric_n"] == 0
