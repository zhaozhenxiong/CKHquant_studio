"""Actual broker/ledger regression for the 2/3-session holding rule."""
from dataclasses import replace

import pandas as pd
import pytest

from my_strategy.latent_quant import execution as ex, flexible_replay as replay
from my_strategy.latent_quant.flexible import Flexible
from my_strategy.latent_quant.runner import _verify_ledger


A, B, C = "600000.SH", "600001.SH", "600002.SH"
DAYS = pd.bdate_range("2026-12-16", periods=9)
DATES = DAYS.strftime("%Y-%m-%d").tolist()
STRATEGY = ex.Strategy(top_n=1, max_weight=.13, rebalance_days=8, selection_mode="cross_sectional_rank",
                       min_score=None)


def inputs():
    frame = pd.MultiIndex.from_product([DAYS, [A, B, C]], names=["date", "stock"]).to_frame(index=False)
    frame = frame.assign(trade_open=10., trade_close=10., has_trade_price=True, volume=5_000_000.,
                         amount=50_000_000., board="sh_main", industry="C01", signal_eligible=True,
                         delist_date=pd.NaT, suspended=False)
    scores = pd.Series([1., .9, .6] + [.3, .89, .7] * 8)
    return frame, scores


def run(policy=Flexible(prior_fraction=.7), frame=None, scores=None, **opts):
    frame, scores = inputs() if frame is None else (frame, scores)
    result = replay.simulate(frame, scores, DAYS, pd.Series(0., index=DAYS), run_id="test", strategy=STRATEGY,
                             flexible=policy, base_cost_model=ex.StudyCostModel(), **opts)
    assert all(_verify_ledger(result, DAYS).values())
    return result


def test_two_bad_days_open_and_no_lookahead():
    result = run()
    trades = result["trades"]
    assert list(zip(trades.date, trades.symbol)) == [(DATES[1], A), (DATES[3], A), (DATES[3], B)]
    assert trades.signal_date.tolist() == [DATES[0], DATES[2], DATES[2]]
    assert result["flexible_events"].iloc[:2].status.tolist() == ["watch", "confirmed"]
    frame, scores = inputs()
    frame.loc[(frame.date == DAYS[3]) & (frame.stock == A), "suspended"] = True
    after = run(frame=frame, scores=scores)
    pd.testing.assert_frame_equal(result["flexible_events"].iloc[:2], after["flexible_events"].iloc[:2])
    assert after["orders"].query("date == @DATES[3]").filled_shares.sum() == 0
    assert "replacement_not_sold" in set(after["orders"].reason)
    assert after["flexible_events"].iloc[2].status == "restricted"


def test_partial_sale_blocks_paired_buy_and_rechecks_exit():
    frame, scores = inputs()
    frame.loc[(frame.date == DAYS[2]) & (frame.stock == A), "amount"] = 100_000.
    result = run(frame=frame, scores=scores)
    assert result["orders"].query("date == @DATES[3]").filled_shares.tolist() == [200, 0]
    assert result["trades"].query("date == @DATES[4]").symbol.tolist() == [A, B]


def test_delisting_does_not_count_as_a_completed_sale():
    frame, scores = inputs()
    frame.loc[(frame.stock == A) & (frame.date >= DAYS[3]), "delist_date"] = DAYS[3]
    result = run(frame=frame, scores=scores)
    orders = result["orders"].query("date == @DATES[3]")
    assert orders.filled_shares.tolist() == [0, 0]
    assert orders.reason.tolist() == ["delisted", "replacement_not_sold"]
    assert set(result["trades"].symbol) == {A}


def test_unknown_status_prevents_buy():
    frame, scores = inputs()
    frame["suspended"] = frame.suspended.astype("boolean")
    frame.loc[(frame.stock == B) & (frame.date >= DAYS[3]), "suspended"] = pd.NA
    result = run(frame=frame, scores=scores)
    assert set(result["trades"].symbol) == {A}
    assert "unverified_market_status" in set(result["orders"].reason)


@pytest.mark.parametrize("third, expected", [(None, "missing"), (.85, "normal"), (.5, "weak")])
def test_mild_streak_missing_and_recovery(third, expected):
    frame, scores = inputs()
    scores.loc[frame.stock.eq(A) & frame.date.gt(DAYS[0])] = .53
    scores.loc[frame.stock.eq(A) & frame.date.eq(DAYS[2])] = third
    result = run(frame=frame, scores=scores)
    events = result["flexible_events"]
    assert events.iloc[1].status == expected
    assert events.query("exit == True").date.tolist() == [DATES[3] if expected == "weak" else DATES[5]]


def test_empty_slot_waits_for_prior_leader_then_reinvests():
    frame, scores = inputs()
    scores.iloc[3:6] = [.3, .6, .9]
    result = run(Flexible(prior_fraction=.34), frame, scores)
    assert result["trades"].date.tolist() == [DATES[1], DATES[3], DATES[4]]
    assert result["daily"].iloc[3].market_value == 0


def test_regular_control_identical_and_cache_has_no_account_leakage():
    frame, scores = inputs()
    args = (frame, scores, DAYS, pd.Series(0., index=DAYS))
    native = ex.simulate(*args, run_id="test", strategy=STRATEGY, base_cost_model=ex.StudyCostModel())
    cache = {}
    first = run(None, frame, scores, market_cache=cache)
    run(Flexible(), frame, scores, market_cache=cache)
    second = run(None, frame, scores, market_cache=cache)
    assert native["daily"].equity.tolist() == first["daily"].equity.tolist() == second["daily"].equity.tolist()
    pd.testing.assert_frame_equal(first["orders"], second["orders"])


def test_restricted_watchlist_keeps_full_ranks_and_exits_to_cash():
    result = run(allowed=frozenset({A}), periodic=False, capture_selection=True)
    event = result["flexible_events"].query("exit == True").iloc[0]
    assert event.stock == A and event["rank"] == 3 and event.replacement is None
    assert result["trades"].symbol.tolist() == [A, A]
    assert result["daily"].iloc[-1].market_value == 0
    assert [p["date"] for p in result["plans"] if p["regular"]] == [DATES[0]]


def test_rotation_report_after_fill_including_immature_and_missing_prices():
    from my_strategy.research_workbench import production_backtest_rotation as report
    cache = {}
    result = run(capture_selection=True, market_cache=cache)
    cache["inputs"][3][DAYS[5]][1].pop(A)
    analysis = report.analyze(result, DAYS, cache, "fold")
    event = analysis["events"][0]
    assert event["stock"] == A and event["replacement"] == B and event["sold"]
    assert event["execution_date"] == DATES[3] and event["fees"] > 0
    assert event["outcomes"]["3"] is None and "10" not in event["outcomes"]
    assert "excess" in event["outcomes"]["5"]


def test_cooldown_and_unchanged_periodic_anchor():
    frame, scores = inputs()
    scores.loc[(frame.stock == A) & (frame.date >= DAYS[3])] = .99
    scores.loc[(frame.stock == B) & (frame.date >= DAYS[3])] = .25
    result = run(Flexible(prior_fraction=1., cooldown=3), frame, scores)
    assert A not in set(result["trades"].query("action == 'BUY' and date > @DATES[2] and date <= @DATES[6]").symbol)
    sim = replay.simulate(frame, scores, DAYS, pd.Series(0., index=DAYS), run_id="test",
                          strategy=replace(STRATEGY, rebalance_days=2), flexible=Flexible(prior_fraction=1.))
    assert not sim["orders"].duplicated(["stock", "date"]).any()
    assert sim["flexible_events"].query("regular == True").date.tolist() == DATES[2:8:2]


def test_exit_priority_and_daily_capacity_with_replacement_limits():
    from types import SimpleNamespace
    policy = Flexible(prior_fraction=1., limit=1)
    ranked = pd.DataFrame({"stock": ["X", "Y", A, B, C], "score": [.95, .9, .4, .38, .2]})
    broker = ex.BrokerSimulator(initial_cash=1_000_000., run_id="x", cost_model=ex.StudyCostModel())
    broker.cash = 700_000.
    broker.positions.update({s: 10_000 for s in (A, B, C)})
    cur = {s: SimpleNamespace(amount=50_000_000.) for s in ranked.stock}
    strategy = replace(STRATEGY, top_n=3, max_industry_weight=.20)
    state = None
    for day in DAYS[:2]:
        marks = {s: ex.Mark(10., day, "sh_main", "C02" if s == "Y" else "C01") for s in ranked.stock}
        state, targets, orders = replay.decide(policy, day, ranked, cur, marks, broker, strategy, 1.,
                                               False, state, set(), set())
    assert state["exits"] == [C]
    assert state["actions"][0]["replacement"] == "Y"
    assert [i.stock for i in orders] == [C, "Y"]
    assert targets == {A: .1, B: .1, "Y": .13}
    assert next(r for r in state["health"] if r["stock"] == B)["status"] == "queued"
    with pytest.raises(ValueError, match="Duplicate"):
        replay.decide(policy, day, ranked, cur, marks, broker, strategy, 1., False, state, set(), set())


def test_zero_exposure_does_not_reinvest_and_bad_exposure_is_rejected():
    levels = pd.Series([1., 1.] + [0.] * 7, index=DAYS)
    assert run(target_exposure=levels)["trades"].action.tolist() == ["BUY", "SELL"]
    levels.iloc[1] = 1.1
    with pytest.raises(ValueError, match="exposure"):
        run(target_exposure=levels)


@pytest.mark.parametrize("bad", [dict(limit=0), dict(weak_days=1), dict(gap=float("nan")), dict(severe_score=.6),
                                dict(weak_rank=.7), dict(cooldown=-1), dict(prior_fraction=0), dict(trend=1)])
def test_invalid_parameters(bad):
    with pytest.raises(ValueError):
        Flexible(**bad)
