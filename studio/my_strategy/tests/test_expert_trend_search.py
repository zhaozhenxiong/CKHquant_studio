import pandas as pd
import pytest

from my_strategy.research_workbench import expert_trend_search as search


def test_atr_search_declares_full_grid_and_samples_deterministically():
    config = search.options({"mode": "compare", "search_atr": True, "variant_budget": 12}, "joint")
    pairs = search._atr_pairs(config, 42)
    assert pairs[0] == (14, 3.0)
    assert len(set(pairs)) == 12
    assert set(pairs) == {(period, multiple) for period in search.ATR_PERIODS for multiple in search.ATR_MULTIPLIERS}
    assert search._atr_pairs(config, 42) == pairs
    with pytest.raises(ValueError, match="仅用于联合优化"):
        search.options({"mode": "conditioned", "search_atr": True}, "portfolio")


def test_weight_and_portfolio_keep_the_other_dimension_fixed():
    base = {"knn_weight_pct": 68, "rebalance_days": 10, "top_n": 5, "max_weight_pct": 15, "max_industry_weight_pct": 15}
    for kind, fixed in (("portfolio", {"knn_weight_pct"}), ("blend_weight", set(base) - {"knn_weight_pct"})):
        space = search._search_space({"search_kind": kind}, base)
        assert all(space[key] == [base[key]] for key in fixed)
    weight = search._search_space({"search_kind": "blend_weight"}, base)
    params = search._proposals({"searchable": ["conditioned-1"], "search_space": weight,
                               "baseline_parameters": base, "trials": 3, "seed": 42})
    assert [row["knn_weight_pct"] for row in params] == [68, 0, 100]


def test_rank_only_recomputes_percentiles_inside_rising_pool():
    data = pd.DataFrame({"date": pd.to_datetime(["2025-01-06"] * 3), "knn_q50": [0.2, 0.4, 0.3],
                         "multimodal_q50": [0.3, 0.2, 0.4], "knn_rank": [1 / 3, 1, 2 / 3],
                         "multimodal_rank": [2 / 3, 1 / 3, 1]})
    ranks = search._rank(data, pd.Series([True, False, True]))
    assert ranks.loc[0, "knn_rank"] == 0.5
    assert ranks.loc[1].isna().all()
    assert ranks.loc[2].eq(1.0).all()


def test_planning_a_single_rerank_starts_with_incumbent_parameters():
    base = {"knn_weight_pct": 68, "rebalance_days": 10, "top_n": 5, "max_weight_pct": 15, "max_industry_weight_pct": 15}
    candidates = search._proposals({"searchable": ["rerank-1"], "search_space": search._search_space({"search_kind": "joint"}, base),
                                    "baseline_parameters": base, "trials": 1, "seed": 42})
    assert candidates == [{"variant": "rerank-1", **base}]
