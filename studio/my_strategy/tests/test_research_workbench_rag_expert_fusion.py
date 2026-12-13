from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from my_strategy.latent_quant.domestic_runner import FrozenInputs
from my_strategy.latent_quant.market_evidence import MarketEvidence
from my_strategy.research_workbench import rag_expert_fusion as fusion


def inputs(days=3):
    sessions = pd.bdate_range("2026-04-01", periods=days)
    stocks = [f"60000{idx}.SH" for idx in range(1, 6)]
    frame = pd.MultiIndex.from_product([sessions, stocks], names=["date", "stock"]).to_frame(index=False)
    frame = frame.assign(signal_eligible=True, board="sh_main", industry=frame["stock"],
                         has_trade_price=True, trade_open=10., trade_close=10.,
                         prev_trade_close=10., amount=20_000_000., volume=2_000_000.)
    quotes = frame[["stock", "date"]]
    status = quotes.assign(market_status="tradable", source="fixture")
    roster = pd.DataFrame({"delist_date": pd.NaT}, index=pd.Index(stocks, name="stock"))
    expert = quotes.assign(knn_score=np.tile([1., 2., 3., 4., 5.], days),
                           multimodal_score=np.tile([5., 4., 3., 2., np.nan], days))
    rag = quotes.assign(rag_score=np.tile([1., 2., 3., 4., 5.], days),
                        absolute_q50=.02, rag_available=True)
    return FrozenInputs(frame, sessions, pd.Series(0., index=sessions), status, roster, {}), expert, rag


def test_uses_same_day_ranks_and_original_knn_fallback():
    data, expert, rag = inputs()
    scored = fusion.build_scores(data, expert, rag)
    assert scored["base_score"].iloc[:5].tolist() == pytest.approx([.456, .512, .568, .624, 1.])
    assert scored["rag_rank"].iloc[:5].tolist() == pytest.approx([.2, .4, .6, .8, 1.])
    base, _, _ = fusion.decision_scores(scored, data.sessions, "A")
    blend, _, _ = fusion.decision_scores(scored, data.sessions, "C10")
    assert np.allclose(blend, .9 * base + .1 * scored["rag_rank"])
    expert.loc[expert["date"].eq(data.sessions[-1]), "knn_score"] *= -1
    changed = fusion.build_scores(data, expert, rag)
    assert changed.loc[changed["date"].lt(data.sessions[-1]), "base_score"].equals(
        scored.loc[scored["date"].lt(data.sessions[-1]), "base_score"],
    )


def test_closed_cost_gate_differs_from_missing_evidence():
    data, expert, rag = inputs()
    first, second, third = data.sessions
    rag.loc[rag["date"].isin([first, second]), "absolute_q50"] = -.01
    rag.loc[rag["date"].eq(second) & rag["stock"].eq("600001.SH"), "rag_available"] = False
    rag.loc[rag["date"].eq(third), "absolute_q50"] = -.01
    rag.loc[rag["date"].eq(third) & rag["stock"].eq("600002.SH"), "absolute_q50"] = fusion.DOUBLE_COST_FLOOR
    scored = fusion.build_scores(data, expert, rag)
    scores, exposure, status = fusion.decision_scores(scored, data.sessions, "B")
    assert status["decision"].tolist() == ["defensive_cash", "base", "rag"]
    assert exposure.tolist() == [0., 1., 1.]
    assert scored.loc[scores.notna() & scored["date"].eq(third), "stock"].tolist() == ["600002.SH"]
    blend, _, _ = fusion.decision_scores(scored, data.sessions, "D20")
    assert blend[scores.isna()].isna().all()


def test_cash_rebalance_sells_at_next_open_for_both_costs():
    data, expert, rag = inputs(days=12)
    signal_day, execution_day = data.sessions[-2:]
    rag.loc[rag["date"].eq(signal_day), "absolute_q50"] = -.02
    scored = fusion.build_scores(data, expert, rag)
    for cost in ("normal", "double"):
        loss_gate = fusion.run_policy(data, scored, data.sessions, "B", run_id="rag-fusion-test", cost=cost,
                                      market_evidence=MarketEvidence({}, {}))
        forced = loss_gate["trades"].loc[loss_gate["trades"]["action"].eq("SELL")]
        assert not forced.empty
        assert forced["signal_date"].eq(str(signal_day.date())).all()
        assert forced["date"].eq(str(execution_day.date())).all()
        assert loss_gate["fusion_daily"]["decision"].eq("defensive_cash").sum() == 1


def test_join_rejects_duplicate_forecast_and_wrong_roster():
    data, expert, rag = inputs()
    with pytest.raises(ValueError, match="重复键"):
        fusion.build_scores(data, pd.concat([expert, expert.iloc[:1]]), rag)
    with pytest.raises(ValueError, match="锁定证券"):
        fusion.build_scores(replace(data, roster=data.roster.iloc[1:]), expert, rag)
