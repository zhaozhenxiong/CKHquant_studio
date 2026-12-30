"""Reconstructible synthetic checks for close-only portfolio experiments."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from my_strategy.latent_quant.allocation_policy import Allocation
from my_strategy.latent_quant.execution import Strategy, simulate
from my_strategy.latent_quant.runner import _verify_ledger
from my_strategy.research_workbench.expert_decision_evidence import reconcile

NAMES = [f"6000{i:02d}.SH" for i in range(9)]
BASE = Strategy(top_n=8, rebalance_days=12, max_weight=.13, max_board_weight=1.,
                max_industry_weight=.25, selection_mode="cross_sectional_rank", min_score=None)


def tape(n=7):
    dates = pd.bdate_range("2026-02-02", periods=n)
    frame = pd.MultiIndex.from_product([dates, NAMES], names=["date", "stock"]).to_frame(index=False)
    return frame.assign(
        trade_open=10., trade_close=10., has_trade_price=True,
        amount=1e8, volume=1e7, board="sh_main", industry=(["A"] * 3 + list("BCDEFG")) * n,
        signal_eligible=True, suspended=False, score=np.tile(np.arange(9, 0, -1) / 10, n),
        trend=.6, confidence=.5, volatility=.03, risk=False,
    )


def replay(frame, policy=None, *, strategy=BASE, dates=None, **kw):
    if dates is None:
        dates = pd.DatetimeIndex(frame.date.unique())
    scores = kw.pop("scores", frame.score)
    inputs = kw.pop("inputs", frame if policy else None)
    result = simulate(frame, scores, dates, pd.Series(0., index=dates), run_id="test-allocation",
                      allocation=policy, allocation_inputs=inputs, strategy=strategy, **kw)
    _verify_ledger(result, dates, initial_cash=1e6)
    assert reconcile(result)["verified"]
    return result


def test_micro_position_blocks_a_slot_only_in_original_arm():
    frame = tape()
    original = replay(frame)
    obs = replay(frame, Allocation())
    for name in original:
        if name != "metrics":
            pd.testing.assert_frame_equal(original[name], obs[name])
    rows = original["decision_candidates"].set_index("stock")
    assert rows.loc[NAMES[2], "target_weight"] == pytest.approx(.0125)
    assert rows.target_weight.sum() == pytest.approx(.84375)
    result = replay(frame, Allocation(weighting="W1", min_weight=.03))
    rows = result["decision_candidates"].set_index("stock")
    assert rows.loc[NAMES[2], "exclusion_reason"] == "below_min_weight"
    assert rows.loc[NAMES[8], "target_weight"] == pytest.approx(.11875)
    assert rows.target_weight.sum() == pytest.approx(.95)


@pytest.mark.parametrize("kind", ["W1", "W2", "W3", "W4", "W5"])
def test_weight_water_filling_respects_all_caps_and_minimum(kind):
    frame = tape()
    frame.loc[frame.stock.eq(NAMES[0]), ["confidence", "volatility"]] = [.99, .005]
    frame.loc[frame.stock.eq(NAMES[4]), ["confidence", "volatility"]] = [np.nan, np.nan]
    frame.loc[frame.stock.isin(NAMES[5:]), "board"] = "sz_main"
    r = replay(frame, Allocation(weighting=kind, min_weight=.03),
               strategy=replace(BASE, max_board_weight=.50))
    rows = r["decision_candidates"].query("target_weight > 0")
    assert rows.target_weight.sum() == pytest.approx(.95)
    assert rows.target_weight.between(.03 - 1e-10, .13 + 1e-10).all()
    assert rows.groupby("industry").target_weight.sum().max() <= .25 + 1e-10
    assert rows.groupby("board").target_weight.sum().max() <= .5 + 1e-10
    if kind != "W1":
        assert rows.target_weight.max() > rows.target_weight.min()


def test_staged_rotation_and_cash_defense_are_compatible():
    frame = tape(14)
    days = pd.DatetimeIndex(frame.date.unique())
    exposure = pd.Series(1., index=days)
    exposure.iloc[6] = .5
    res = replay(frame, Allocation(weighting="W1", min_weight=.03), retain_rank=12, rotation_batches=2,
                 target_exposure=exposure, locked_band=.02)
    weights = res["decision_candidates"].groupby("signal_date").target_weight.sum()
    assert weights.tolist() == pytest.approx([.475, .475, .95])
    assert res["positions"].groupby("date").size().max() <= 8


@pytest.mark.parametrize("rule,trigger", [
    ("rank", 2), ("score", 2), ("trend", 2), ("time", 2),
    ("volatility", 1), ("trailing", 2), ("risk", 1),
])
def test_exit_signals_use_only_observed_holding_days_and_sell_at_next_open(rule, trigger):
    frame = tape()
    stock = NAMES[0]
    days = frame.date.unique()
    target = frame.stock.eq(stock)
    frame.loc[target & frame.date.ge(days[1]), ["score", "volatility", "risk"]] = [.08, .06, True]
    frame.loc[target & frame.date.ge(days[2]), ["score", "trend", "trade_close"]] = [.04, .2, 8.9]
    frame.loc[target & frame.date.ge(days[3]), "trade_open"] = 8.9
    r = replay(frame, Allocation(exit_rule=rule, exit_rank=8, exit_days=2))
    row = r["allocation_events"].query("stock == @stock and action == 'SELL'").iloc[0]
    assert row.signal_date == str(days[trigger].date())
    assert row.holding_days == trigger
    assert row.entry_rank == 1 and row.exit_reason == rule and row.filled_shares > 0
    trades = r["trades"].query("symbol == @stock")
    assert trades.iloc[-1].date == str(days[trigger + 1].date())
    assert trades.iloc[-1].position_after == 0


def test_continuous_halving_is_not_repeated_and_blocked_exit_is_retried():
    frame = tape()
    days = frame.date.unique()
    stock = NAMES[0]
    frame.loc[frame.stock.eq(stock) & frame.date.ge(days[1]), "risk"] = True
    frame.loc[frame.stock.eq(stock) & frame.date.eq(days[2]), "suspended"] = True
    r = replay(frame, Allocation(exit_rule="risk", exit_fraction=.5))
    orders = r["orders"].query("stock == @stock and side == 'SELL'")
    assert orders.reason.tolist() == ["suspended", "no_previous_session_liquidity", ""]
    assert orders.iloc[-1].filled_shares == 5900
    assert r["positions"].query("stock == @stock").iloc[-1].shares == 5900


@pytest.mark.parametrize("mode", ["cash", "replace", "redistribute"])
def test_exit_proceeds_are_separate_from_normal_rebalancing(mode):
    frame = tape()
    frame["industry"] = frame.stock
    frame.loc[frame.stock.eq(NAMES[0]) & frame.date.ge(frame.date.unique()[1]), "risk"] = True
    result = replay(frame, Allocation(exit_rule="risk", proceeds=mode))
    ops = result["decision_operations"].query("signal_date == '2026-02-03'")
    assert ops.iloc[0].side == "SELL"
    buys = set(ops.loc[ops.side.eq("BUY"), "stock"])
    if mode == "cash":
        assert not buys
    elif mode == "replace":
        assert buys == {NAMES[8]}
    else:
        assert buys == set(NAMES[1:8])


def test_trend_is_neutral_when_missing_and_can_veto_new_entry_without_forced_sale():
    frame = tape()
    frame.loc[frame.stock.eq(NAMES[0]), "trend"] = np.nan
    frame.loc[frame.stock.eq(NAMES[1]), "trend"] = .3
    frame.loc[frame.date.gt(frame.date.min()) & frame.stock.eq(NAMES[0]), "trend"] = .2
    r = replay(frame, Allocation(trend_action="entry"), strategy=replace(BASE, rebalance_days=2))
    assert set(r["positions"].stock) == set(NAMES) - {NAMES[1]}
    assert r["decision_candidates"].query("score_rank == 2").exclusion_reason.eq("trend_entry_filter").all()


def test_retention_gap_does_not_block_stronger_candidate_and_weak_trend_can_cancel_retention():
    frame = tape(4)
    cfg = replace(BASE, top_n=2, rebalance_days=2)
    frame.loc[frame.date.gt(frame.date.min()) & frame.stock.eq(NAMES[2]), "score"] = .811
    frame.loc[frame.stock.eq(NAMES[1]), "trend"] = .2

    def target(policy, **kwargs):
        return set(replay(frame, policy, strategy=cfg, **kwargs)["decision_candidates"].query(
            "signal_date == '2026-02-04' and target_weight > 0").stock)
    assert target(Allocation(min_gap=.02)) == set(NAMES[:2])
    assert target(Allocation(), retain_rank=3) == set(NAMES[:2])
    assert target(Allocation(trend_action="retain"), retain_rank=3) == {NAMES[0], NAMES[2]}
    frame.loc[frame.stock.eq(NAMES[2]) & frame.date.gt(frame.date.min()), "score"] = .85
    assert target(Allocation(min_gap=.02)) == {NAMES[0], NAMES[2]}


def test_cache_never_carries_scores_marks_or_accounts_across_phases():
    frame = tape()
    dates = pd.DatetimeIndex(frame.date.unique())
    cache = {}
    replay(frame, Allocation(), market_cache=cache, dates=dates[1:])
    args = dict(scores=1 - frame.score, daily_exit=frame.stock.eq(NAMES[5]) & frame.date.eq(dates[1]))
    r = replay(frame, Allocation(weighting="W4"), market_cache=cache, capture_selection=False, **args)
    clean = replay(frame, Allocation(weighting="W4"), **args)
    for key in r:
        if key in ("selection_candidates", "sector_candidate_daily"):
            assert r[key].empty
        elif key != "metrics":
            pd.testing.assert_frame_equal(r[key], clean[key])
    with pytest.raises(ValueError, match="market_cache"):
        replay(frame.copy(), market_cache=cache)


@pytest.mark.parametrize("params", [
    {"exit_rule": "unknown"}, {"weighting": "W6"}, {"proceeds": "reuse"},
    {"exit_days": 0}, {"drawdown_limit": np.nan}, {"min_gap": -1}, {"min_weight": .2},
    {"exit_fraction": 0}, {"volatility_limit": 0}, {"exit_rank": True},
])
def test_invalid_settings_fail_closed(params):
    with pytest.raises(ValueError):
        replay(tape(), Allocation(**params))


def test_misaligned_and_nonfinite_features_are_rejected():
    frame = tape()
    with pytest.raises(ValueError, match="aligned"):
        replay(frame, Allocation(weighting="W4"), inputs=frame.iloc[::-1])
    with pytest.raises(ValueError, match="volatility"):
        replay(frame, Allocation(weighting="W5"), inputs=frame.assign(volatility=np.inf))
    with pytest.raises(ValueError, match="confidence"):
        replay(frame, Allocation(weighting="W3"), inputs=frame.drop(columns="confidence"))
    with pytest.raises(ValueError, match="risk"):
        replay(frame, Allocation(exit_rule="risk"), inputs=frame.assign(risk=1))
