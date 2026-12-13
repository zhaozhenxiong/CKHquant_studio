from __future__ import annotations

import numpy as np
import pandas as pd

from my_strategy.research_workbench.evidence_features import VECTOR_DIMENSION
from my_strategy.research_workbench.rag_opt_neighbors import (
    AMOUNT_RATIO, REGIME_THRESHOLD, VARIANT_FEATURES, build_variants, verify_variant_cutoffs,
)
from my_strategy.research_workbench.rag_training_retrieval import attach_retrieval


def _panel() -> tuple[pd.DataFrame, pd.Series, pd.DatetimeIndex]:
    rng = np.random.default_rng(8)
    calendar = pd.bdate_range("2025-01-02", periods=82)
    securities = ("000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ", "000005.SZ")
    industries = ("C39", "C39", "C39", "C27", "C27")
    amounts = (100.0, 150.0, 1000.0, 100.0, 90.0)
    records = []
    for position, day in enumerate(calendar):
        for number, (stock, industry, amount) in enumerate(zip(securities, industries, amounts, strict=True)):
            records.append({
                "stock": stock, "date": day, "industry": industry, "amount": amount,
                "has_trade_price": True, "signal_eligible": True,
                "label_end": calendar[position + 2] if position + 2 < len(calendar) else pd.NaT,
                "target": rng.normal((number - 2) * 0.02, 0.03),
                "rag_start": calendar[max(position - 2, 0)], "rag_tags": (),
                "rag_vector": rng.normal(size=VECTOR_DIMENSION).tolist(),
                "rag_candidate_anchor": position % 4 == 0,
            })
    return pd.DataFrame(records), pd.Series(
        np.r_[np.linspace(100, 110, 42), np.linspace(110, 94, 40)], index=calendar,
    ), calendar


def test_variant_filters_and_audit_preserve_original_numeric_and_maturity():
    panel, benchmark, calendar = _panel()
    original, _, _ = attach_retrieval(panel, calendar=calendar, blas_threads=1)
    augmented, audit, metadata = build_variants(original, benchmark, calendar=calendar,
                                                evaluation_end=calendar[-1], blas_threads=1)
    pd.testing.assert_frame_equal(original, augmented[original.columns])
    assert (audit["neighbor_label_end"] < audit["date"]).all()
    assert metadata["numeric_reference_parity_rows"] == len(original)
    assert set(audit["mode"]) == set(VARIANT_FEATURES)
    assert (audit.groupby(["stock", "date", "mode", "neighbor_date"], observed=True).size() <= 3).all()

    factual = original.set_index(["stock", "date"])
    by_industry = audit.loc[audit["mode"].eq("industry_liquidity")]
    assert len(by_industry) > 10
    query = factual.reindex(pd.MultiIndex.from_frame(by_industry[["stock", "date"]]))
    candidate = factual.reindex(pd.MultiIndex.from_frame(by_industry[["neighbor_stock", "neighbor_date"]]))
    np.testing.assert_array_equal(query["industry"], candidate["industry"])
    ratios = candidate["amount"].to_numpy() / query["amount"].to_numpy()
    assert ((ratios >= 1 / AMOUNT_RATIO) & (ratios <= AMOUNT_RATIO)).all()

    conditioned = audit.loc[audit["mode"].eq("regime_match")]
    moves = benchmark.pct_change(20).shift(1)
    bins = pd.cut(moves, bins=[-np.inf, -REGIME_THRESHOLD, REGIME_THRESHOLD, np.inf], labels=[-1, 0, 1])
    np.testing.assert_array_equal(conditioned["date"].map(bins), conditioned["neighbor_date"].map(bins))
    assert metadata["variants"]["regime_match"]["fallback_rows"] > 0

    ready = augmented["rag_shrinkage_available"].astype(bool)
    assert ready.any()
    assert not np.allclose(augmented.loc[ready, "rag_shrinkage_q50"], augmented.loc[ready, "rag_numeric_q50"])


def test_cutoffs_ignore_future_prices_liquidity_and_labels():
    panel, benchmark, calendar = _panel()
    cutoff = calendar[60]
    first, audit, _ = build_variants(panel, benchmark, calendar=calendar, evaluation_end=calendar[-1], blas_threads=1)
    checks = verify_variant_cutoffs(panel, first, audit, benchmark, calendar,
                                    [calendar[32], calendar[44], cutoff], blas_threads=1)
    assert all(c["features_match"] and c["neighbor_ranks_match"] for c in checks)

    altered = panel.copy()
    altered.loc[altered["label_end"].ge(cutoff), "target"] = 9.99
    altered.loc[altered["date"].ge(cutoff), "amount"] = 1e9
    altered_benchmark = benchmark.where(benchmark.index < cutoff, benchmark * 5)
    new, links, _ = build_variants(
        altered, altered_benchmark, calendar=calendar, evaluation_end=cutoff, query_dates=[cutoff], blas_threads=1,
    )
    features = [column for columns in VARIANT_FEATURES.values() for column in columns]
    pd.testing.assert_frame_equal(first.loc[panel["date"].eq(cutoff), features], new.loc[panel["date"].eq(cutoff), features])
    pd.testing.assert_frame_equal(audit.loc[audit["date"].eq(cutoff)].reset_index(drop=True), links)
