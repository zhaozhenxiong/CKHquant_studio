import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import v2_cases, v2_fusion, v2_ablation
from my_strategy.research_workbench import expert_full_rag_round as rounds
from my_strategy.model_registry.expert_full_rag_release import candidate_weight_valid
from my_strategy.validation.v2_case_time import mature_only


def test_only_explicit_new_round_can_select_zero():
    item = {"params": {"rag_weight_pct": 0}}
    assert not candidate_weight_valid(item)
    tagged = item | {"weight_policy": rounds.WEIGHT_POLICY}
    assert candidate_weight_valid(tagged)
    assert candidate_weight_valid({"params": {"rag_weight_pct": 5}})
    for value in (False, -1, 31, 4, 100, None):
        assert not candidate_weight_valid(tagged | {"params": {"rag_weight_pct": value}})
    assert set(rounds.AUTO_WEIGHTS) == set(v2_ablation.WEIGHTS)


def test_retention_and_folding_cash_reset():
    frame = pd.DataFrame({"date": ["2026-01-12", "2026-01-13"], "net_return": [-.1, .1],
                          "turnover": [.2, .3], "fees": [3, 4], "fill_count": [1, 2]})
    stats = v2_ablation.curve_stats(frame)
    assert stats["drawdown"] == pytest.approx(-.1)
    assert stats["net_return"] == pytest.approx(-.01)
    assert stats["monthly"][0]["net_return"] == pytest.approx(-.01)
    with pytest.raises(ValueError):
        v2_ablation.curve_stats(pd.concat([frame, frame]))


def test_case_label_must_be_strictly_past_and_unknown_is_not_a_loss():
    ends = np.array([["2026-03-02", "2026-03-03", "NaT"]], dtype="datetime64[D]")
    query = np.array(["2026-03-03"], dtype="datetime64[D]")
    values = np.array([[.1, -.9, 1.]])
    assert np.isnan(mature_only(values, ends, query)[0, 1:]).all()
    with pytest.raises(ValueError, match="成熟"):
        mature_only(values, ends, query, required=True)


def test_outcomes_follow_exchange_sessions_and_never_read_exit_low():
    dates = pd.bdate_range("2025-02-03", periods=25)
    quotes = pd.DataFrame({"date": dates, "stock": "X", "trade_open": 10., "volume": 1,
                           "has_trade_price": True, "signal_eligible": True, "open": np.arange(25)+9.,
                           "low": 9., "target": np.nan, "label_end": pd.NaT})
    quotes.loc[0, ["target", "label_end"]] = [.5, dates[6]]
    quotes.loc[6, "low"] = 1.
    out = v2_cases.outcomes(quotes, pd.DataFrame({"date": dates, "open": 100.})).iloc[0]
    assert out.ret_5 == pytest.approx(.5) and out.mae_5 == pytest.approx(-.1)
    assert out.mae_10 == pytest.approx(-.9) and out.end_20 == dates[21]


def test_no_future_labels_or_missing_rag_in_dynamic_weights():
    dates = pd.bdate_range("2025-05-01", periods=15)
    f = pd.DataFrame({"date": dates.repeat(30), "stock": np.tile(np.arange(30), 15)})
    f["label_end"] = f.date + pd.Timedelta(days=7)
    f["state"] = "up"
    f["target"] = f.stock / 30
    f["knn_v2"] = (f.stock + 1) / 30
    f["multi_v2"] = 1 - f.knn_v2
    f["knn_v1"], f["multi_v1"] = f.knn_v2, f.multi_v2
    f["trend"] = f.knn_v2
    f["knn_confidence"], f["multi_confidence"] = .5, .5
    f["rag_rank"], f["rag_neighbors"] = f.multi_v2, 30
    f["rag_mean_similarity"], f["rag_q90"], f["rag_q10"], f["win_5"] = .9, .1, -.1, .55
    f.loc[f.stock.eq(0), ["rag_rank", "trend"]] = np.nan
    scored = v2_fusion.blend(f)
    assert (scored.loc[f.stock.eq(0), ["regime_rag_weight", "regime_trend_weight"]] == 0).all(axis=None)
    assert np.allclose(scored.filter(regex=r"^regime_.*_weight$").sum(axis=1), 1)
    f.loc[f.label_end >= dates[9], "target"] *= -1
    changed = v2_fusion.blend(f)
    before = f.date <= dates[9]
    assert np.allclose(changed.regime[before], scored.regime[before])
    assert not np.allclose(changed.regime[~before], scored.regime[~before])
