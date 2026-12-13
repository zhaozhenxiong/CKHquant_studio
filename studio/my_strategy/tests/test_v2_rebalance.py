import pandas as pd
import pytest

from my_strategy.latent_quant import execution
from my_strategy.latent_quant.runner import _verify_ledger
from my_strategy.research_workbench import expert_decision_evidence


def simulate(*, missing=False, mark=10., initial_amount=1e8, **kw):
    dates = pd.bdate_range("2025-02-03", periods=10)
    stocks = [f"60000{i}.SH" for i in range(8)]
    df = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock"]).to_frame(index=False)
    df = df.assign(trade_open=10., trade_close=10., has_trade_price=True, volume=1e7, amount=1e8,
                   board="sh_main", industry=df.stock, signal_eligible=True)
    df.loc[df.date.ge(dates[2]) & df.stock.eq(stocks[0]), ["trade_close", "trade_open"]] = mark
    df.loc[df.date.eq(dates[0]) & df.stock.eq(stocks[0]), "amount"] = initial_amount
    if missing:
        df.loc[df.date.eq(dates[2]) & df.stock.eq(stocks[0]), "signal_eligible"] = False
    ranks = pd.Series([8 - (i - 2 * (d // 2)) % 8 for d in range(len(dates)) for i in range(8)])
    strategy = execution.Strategy(top_n=4, rebalance_days=4, max_weight=.25, max_board_weight=1.,
                                  max_industry_weight=.25, cash_buffer=0.)
    result = execution.simulate(df, ranks, dates, pd.Series(0., index=dates), strategy=strategy,
                                run_id="schedule-test", **kw)
    _verify_ledger(result, dates, initial_cash=1e6)
    assert expert_decision_evidence.reconcile(result)["verified"]
    selected = result["decision_candidates"].query("target_weight > 0")
    return [dict(zip(r.stock, r.target_weight)) for _, r in selected.groupby("signal_date")], result


def test_rotation_in_one_account_renews_only_the_active_slots():
    targets, result = simulate(rotation_batches=2)
    assert [set(t) for t in targets[:3]] == [
        {"600000.SH", "600001.SH"},
        {"600000.SH", "600001.SH", "600002.SH", "600003.SH"},
        {"600002.SH", "600003.SH", "600004.SH", "600005.SH"}]
    assert result["positions"].groupby("date").stock.nunique().max() <= 4
    assert [sum(t.values()) for t in targets[:3]] == [.5, 1., 1.]


def test_rotation_avoids_buying_back_drift_but_still_exits_on_schedule():
    def orders(mark, band):
        _, result = simulate(mark=mark, rotation_batches=2, locked_band=band)
        return result["orders"].loc[lambda t: t.stock.eq("600000.SH")].set_index("signal_date").side.to_dict()

    for band in (.02, 1.):
        assert orders(9.5, band) == {"2025-02-03": "BUY", "2025-02-07": "SELL", "2025-02-13": "BUY"}
    assert orders(9.5, None)["2025-02-05"] == "BUY"
    assert orders(8., .02)["2025-02-05"] == "BUY"
    assert "2025-02-05" not in orders(8., 1.)


def test_locked_weight_never_blocks_a_required_cut_or_exit():
    for missing in (False, True):
        targets, result = simulate(rotation_batches=2, locked_band=1., mark=10.8, missing=missing)
        assert targets[1].get("600000.SH", 0) == (0 if missing else .25)
        assert sum(targets[1].values()) <= 1.
        orders = result["orders"]
        assert orders.loc[orders.signal_date.eq("2025-02-05") & orders.stock.eq("600000.SH"), "side"].tolist() == ["SELL"]


@pytest.mark.parametrize("kw", [{"locked_band": .02}, *[{"rotation_batches": 2, "locked_band": value}
                          for value in (-.1, 1.1, True, float("nan"), "1")]])
def test_bad_rotation_band_fails_before_execution(kw):
    with pytest.raises(ValueError, match="band"):
        simulate(**kw)


def test_protection_uses_live_quantity_not_the_unfilled_target_and_yields_to_risk():
    targets, result = simulate(rotation_batches=2, locked_band=1., initial_amount=1e6)
    assert targets[0]["600000.SH"] == .25
    assert targets[1]["600000.SH"] == pytest.approx(.02, abs=.0001)
    assert result["orders"].query("stock == '600000.SH' and signal_date == '2025-02-05'").empty
    exposure = pd.Series(1., index=pd.bdate_range("2025-02-03", periods=10))
    exposure.iloc[2] = .5
    targets, _ = simulate(rotation_batches=2, locked_band=1., target_exposure=exposure)
    assert sum(targets[1].values()) == .5
    assert targets[1]["600000.SH"] == .125


def test_protected_names_share_risk_cuts_and_band_boundary_is_inclusive():
    broker = execution.BrokerSimulator(initial_cash=7000., positions={"A": 160, "B": 140})
    marks = {s: execution.Mark(10., pd.Timestamp("2025-01-06"), "board", sector)
             for s, sector in zip("ABC", ("same", "same", "other"))}
    strategy = execution.Strategy(max_industry_weight=.25, max_board_weight=.4, max_weight=.2)
    targets = {"A": .14, "B": .11, "C": .15}
    kept = execution._rotation_targets(targets, {"A", "B"}, marks, broker, strategy, 1.)
    assert kept == pytest.approx({"A": .25 * 16 / 30, "B": .25 * 14 / 30, "C": .15})
    assert execution._rotation_targets(targets, {"A", "B"}, marks, broker, strategy, .02) == pytest.approx(
        {"A": .16, "B": .09, "C": .15})
    assert execution._rotation_targets(targets, {"A", "B"}, marks, broker, strategy, .019) == targets
    assert execution._rotation_targets({"A": .14, "B": .11, "C": .15}, {"A", "B"}, marks, broker,
                                       execution.Strategy(max_weight=.2, max_board_weight=.4), 1.) == pytest.approx(
        {"A": .16, "B": .14, "C": .1})


def test_cost_audit_excludes_mandatory_exits_and_rejects_non_due_buy_intents():
    from my_strategy.research_workbench import v2_rebalance_review as review

    _, result = simulate(rotation_batches=2, mark=9.5, base_cost_model=execution.StudyCostModel())
    days = pd.DatetimeIndex(result["daily"].date)
    locked = review._check_schedule(result, dict(rebalance_days=4, max_board_weight=1., top_n=4),
                                    {"rotation_batches": 2}, days)
    with pytest.raises(ValueError, match="补买"):
        review._rotation_costs(result, locked, {"locked_band": 1.})
    assert review._rotation_costs(result, locked, {})["early_minimum"] > 0
    _, result = simulate(rotation_batches=2, locked_band=1., missing=True, base_cost_model=execution.StudyCostModel())
    costs = review._rotation_costs(result, {("2025-02-05", "600000.SH")}, {"locked_band": 1.})
    assert costs["early_trades"] == 0 and costs["exit_trades"] == 1 and costs["exit_cost"] > 0
    assert costs["total_cost"] == pytest.approx(costs["exit_cost"] + costs["regular_cost"])


def test_cost_comparison_checks_all_pairs_and_rejects_a_cost_gap():
    from my_strategy.research_workbench import v2_rotation_cost as rot, v2_rotation_cost_review as costs

    rows = [dict(method=name, offset=i, weight=w, cost=c, total_cost=5., early_cost=1., exit_cost=0.,
                 regular_cost=4., fees=2., slippage=3., cost_bp=5., trades=10, early_trades=3,
                 net_return=.1, turnover=.1, drawdown=-.1, invested=.8, zero_recovery=.1)
            for name, i, w, c in rot.cases()]
    details, summary = costs.compare(rows[::-1])
    assert len(details) == 240 and len(summary) == 12
    with pytest.raises(ValueError, match="完整配对"):
        costs.compare(rows[1:] + [rows[-1]])
    rows[0]["exit_cost"] = 1.
    with pytest.raises(ValueError, match="对平"):
        costs.compare(rows)


def test_split_orders_do_not_import_new_winners_or_ineligible_names():
    targets, _ = simulate(entry_delay=2, missing=True)
    assert sum(targets[0].values()) == .5
    assert set(targets[1]) == set(targets[0]) - {"600000.SH"}
    assert sum(targets[1].values()) == .75


def test_ranking_buffer_only_protects_actual_holdings():
    baseline, original = simulate()
    held, _ = simulate(retain_rank=6)
    assert set(held[1]) & set(held[0]) == {"600000.SH", "600001.SH"}
    assert not set(baseline[0]) & set(baseline[1])
    _, other = simulate(entry_delay=0, rotation_batches=1, retain_rank=None)
    pd.testing.assert_frame_equal(original["trades"], other["trades"])


@pytest.mark.parametrize("kw", [{"rotation_batches": 3}, {"rotation_batches": 0}, {"entry_delay": 4},
                                {"entry_delay": -1}, {"entry_delay": 2, "rotation_batches": 2}])
def test_bad_schedule_fails_before_execution(kw):
    with pytest.raises(ValueError):
        simulate(**kw)


def test_predeclared_selection_ignores_default_phase_peak_and_secondary_controls():
    from my_strategy.research_workbench import v2_rebalance as rb

    rows = [{"method": m, "offset": i, "weight": w, "cost": c,
             "net_return": 1. if i == 0 and m == "split" else .3 if m == "four" else .1}
            for m, i, w, c in rb.trials()]
    assert rb.select(rows) == "four"
    assert rb.select(rows + [dict(rows[1], weight=0, net_return=2.)]) == "four"
    with pytest.raises(ValueError):
        rb.select(rows[1:])
    assert len(set(rb.trials() + rb.trials("four"))) == 240


def test_pair_by_phase_and_keep_ties_and_negative_returns():
    from my_strategy.research_workbench import v2_rebalance_review as review

    common = dict(weight=5, cost="double", drawdown=-.2, turnover=.08, fees=100, slippage=10,
                  trades=3, invested=.9, oos_1=.05, oos_2=.03, stranded_count=0, zero_recovery=.08)
    rows = [dict(common, method="base", offset=i, net_return=i / 100) for i in range(20)]
    others = [dict(r, method="two", net_return=r["net_return"] + (.1 if r["offset"] else -.02)) for r in rows]
    _, stats = review.compare(rows + others[::-1])
    result = next(r for r in stats if r["method"] == "two")
    assert result["wins"] == 19 and result["losses"] == 1 and result["delta"] == pytest.approx(.1)
    assert next(r for r in stats if r["method"] == "base")["ties"] == 20
    with pytest.raises(ValueError):
        review.compare(rows + others[1:])


def test_schedule_audit_rejects_an_unplanned_rebalance():
    from my_strategy.research_workbench import v2_rebalance_review as review

    _, result = simulate(rotation_batches=2)
    days = pd.DatetimeIndex(result["daily"].date)
    plan = dict(top_n=4, rebalance_days=4, max_board_weight=1.)
    review._check_schedule(result, plan, {"rotation_batches": 2}, days)
    result["decision_sessions"] = result["decision_sessions"].iloc[1:]
    with pytest.raises(ValueError, match="调仓日"):
        review._check_schedule(result, plan, {"rotation_batches": 2}, days)


def test_partial_sale_before_delisting_reconciles_only_actual_remaining_shares():
    from my_strategy.research_workbench import expert_lifecycle_checks as risk

    days = pd.bdate_range("2025-01-06", periods=6)
    market = pd.DataFrame(dict(date=days, stock="600001.SH", trade_open=10., trade_close=10.,
                               amount=1e8, volume=1e7, has_trade_price=True, board="sh_main",
                               signal_eligible=[True, True, True, False, False, False], industry="A"))
    policy = execution.Strategy(top_n=1, rebalance_days=1, max_weight=.3)
    roster = pd.DataFrame({"delist_date": [days[3]]}, index=["600001.SH"])
    result = execution.simulate(market, pd.Series(1., index=market.index), days, pd.Series(0., index=days),
                                roster=roster, strategy=policy, run_id="partial-sale",
                                target_exposure=pd.Series([1., .5, .5, .5, .5, .5], index=days))
    assert result["trades"].action.tolist() == ["BUY", "REDUCE"]
    assert risk.risk_constraints(result, policy)["detached_positions"]["count_at_end"] == 1
    result["trades"].loc[1, "action"] = "unknown"
    with pytest.raises(ValueError, match="退市挂账"):
        risk.risk_constraints(result, policy)
