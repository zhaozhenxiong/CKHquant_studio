"""End-of-day report scenarios using the same simulator as the close-ledger job."""

from dataclasses import asdict
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.latent_quant import execution as ex
from my_strategy.research_workbench import close_portfolio as close
from my_strategy.research_workbench import close_portfolio_plan as plan


DAYS = pd.bdate_range("2026-12-16", periods=5)
DATES = DAYS.strftime("%Y-%m-%d").tolist()
A, B = "600000.SH", "600001.SH"


@pytest.fixture()
def account(monkeypatch):
    """The first name leads until Friday's close, the second leads thereafter."""
    quotes = pd.MultiIndex.from_product([DAYS, [A, B]], names=["date", "stock"]).to_frame(index=False)
    quotes = quotes.assign(trade_open=10., trade_close=10., has_trade_price=True, amount=50_000_000.,
                           volume=5_000_000., board="sh_main", industry="C01", signal_eligible=True,
                           delist_date=pd.NaT, suspended=False)
    scores = pd.Series([1., .5, 1., .5, .5, 1., .5, 1., .5, 1.])
    strategy = ex.Strategy(top_n=1, rebalance_days=2)
    report = {"candidate": {"portfolio": asdict(strategy)},
              "incumbent": {"portfolio": asdict(strategy), "strategy_package_id": "P", "model_id": "primary",
                            "model_version": "v1", "source_run_id": "base"}}
    archive = SimpleNamespace(metadata={"start": DATES[0], "default_cost": "double", "run_id": "arch"},
                              report=report)
    active = {"research_best": dict(model_id="test", package_id="R", label="研究", lifecycle_revision=4),
              "production": dict(model_id="primary", package_id="P", label="现任", model_version="v1",
                                 source_run_id="base")}
    monkeypatch.setattr(close.models, "current_model", lambda selection: active[selection])
    monkeypatch.setattr(close.models, "_pinned", lambda *args: archive)
    monkeypatch.setattr(close.stock_chart_api, "_roster_names", lambda: {})
    monkeypatch.setattr(close.data_update, "trading_sessions", lambda: DAYS)

    def run(count, previous=None, *, next_day="auto", damage=None):
        days = DAYS[:count]
        end = DATES[count - 1]
        settings = dict(start=DATES[0], end=end, cost="double", initial_cash=1_000_000., commission_bps=3.,
                        slippage_bps=5., model_id="test", symbols=[], selection="research_best", package_id="R",
                        lifecycle_revision=4)
        proof = dict(study_run_id="arch", study_report=close.stable_hash(report),
                     execution_evidence=ex.execution_evidence_identity())
        frame = quotes.loc[quotes.date.isin(days)]
        result = ex.simulate(frame, scores, days, pd.Series(0., index=days), strategy=strategy, run_id="test",
                             cost_multiplier=2., base_cost_model=ex.StudyCostModel())
        if damage:
            damage(result)
        source = SimpleNamespace(run_id="test", model_id="test", cost="double",
                                 report={"settings": settings, "source": proof}, accounts=("candidate", "baseline"),
                                 folds=[dict(id="confirmation", start=DATES[0], end=end)], source_type="run",
                                 read=lambda arm, key, **kwargs: result[key], downloads=lambda *a, **kw: {})
        monkeypatch.setattr(close.visuals, "open_run", lambda *args: source)
        monkeypatch.setattr(plan.market_decisions, "read",
                            lambda source, arm, day: result["selection_candidates"].loc[lambda d: d.date.eq(day)])
        monkeypatch.setattr(plan.tape, "base_tape", lambda a: {
            "market": frame, "status": pd.DataFrame(columns=["date", "stock", "market_status", "source"]),
            "roster": frame[["stock", "delist_date"]].drop_duplicates()})
        if next_day == "auto":
            next_day = DATES[count]
        output = close.build_accounts(source.run_id, end, next_day, previous)
        json.dumps(output, allow_nan=False)
        return output

    return run, quotes, scores, active


def test_terminal_signal_matches_actual_next_open_simulation_and_closed_position_pnl(account):
    run, _, _, _ = account
    first = run(2)
    prior = run(3, {"accounts": first})
    today = run(4, {"accounts": prior})
    for role, arm in [("production", "baseline"), ("research_best", "candidate")]:
        assert first[role]["status"] == "ready", first[role]["message"]
        assert first[role]["plan"]["status"] == "hold"
        assert first[role]["plan"]["next_rebalance_date"] == "2026-12-18"
        assert first[role]["positions"][0]["holding_days"] == 1
        assert prior[role]["arm"] == arm
        decision = prior[role]["plan"]
        assert decision["rebalance_due"] and decision["status"] == "ready"
        assert decision["execution_date"] == "2026-12-21"
        assert decision["next_rebalance_date"] == "2026-12-22"
        assert decision["next_execution_date"] is None  # calendar ends on the next signal
        assert [item["stock"] for item in decision["items"]] == [A, B]
        assert all(item["estimated_fee"] > 0 for item in decision["items"])
        signed = {item["stock"]: item["delta_shares"] for item in decision["items"]}
        assert signed[A] < 0 < signed[B]
        assert all("price" not in item and "filled_shares" not in item for item in decision["items"])
        actual = today[role]
        assert actual["reconciliation"]["status"] == "matched"
        assert [t["stock"] for t in actual["trades"]] == [A, B]
        assert actual["positions"][0]["shares"] == signed[B]
        assert actual["fees"] == pytest.approx(sum(t["fee"] for t in actual["trades"]))
        assert {r["stock"] for r in actual["attribution"]} == {A, B}
        assert sum(r["contribution"] for r in actual["attribution"]) == pytest.approx(actual["net_return"])
        assert sum(r["pnl"] for r in actual["attribution"]) == pytest.approx(actual["equity"] - prior[role]["equity"])


def test_next_open_halt_cannot_change_prior_plan_and_reports_rejections(account):
    run, quotes, _, _ = account
    prior = run(3)
    quotes.loc[quotes.date.eq(DAYS[3]) & quotes.stock.eq(A), "suspended"] = True
    assert run(3) == prior
    actual = run(4, {"accounts": prior})["production"]
    assert actual["positions"][0]["status"] == "停牌"
    assert actual["trades"] == []
    assert actual["plan"]["items"][0]["action"] == "暂缓执行"
    assert actual["reconciliation"]["status"] == "difference"
    assert [i["reason_code"] for i in actual["reconciliation"]["items"]] == ["suspended", "position_limit"]


def test_missing_successor_wrong_date_or_absent_scores_never_become_exits(account):
    run, _, scores, _ = account
    for nxt in (None, "2026-12-19", DATES[4]):
        result = run(3, next_day=nxt)["production"]
        assert result["status"] == "ready"
        assert result["plan"]["status"] == "blocked"
        assert result["plan"]["items"] == []
    scores.iloc[4:6] = float("nan")
    result = run(3)["production"]
    assert result["plan"]["status"] == "blocked" and len(result["positions"]) == 1


def test_liquidity_cap_prevents_sale_and_new_position_and_delisted_assets_never_released(account):
    run, quotes, _, _ = account
    quotes.loc[quotes.date.eq(DAYS[2]) & quotes.stock.eq(A), "amount"] = 10.
    result = run(3)["production"]
    assert result["plan"]["status"] == "blocked"
    assert all(i["delta_shares"] == 0 for i in result["plan"]["items"])
    quotes.loc[quotes.stock.eq(A), "delist_date"] = DAYS[2]
    result = run(3)["production"]
    assert result["stranded_value"] > 0
    assert result["zero_recovery_equity"] == pytest.approx(result["equity"] - result["stranded_value"])
    assert next(i for i in result["plan"]["items"] if i["stock"] == A)["target_weight"] is None
    assert any(i["title"] == "退市受限资产" for i in result["risks"])


def test_version_change_and_bad_prior_balances_do_not_splice_ledgers(account):
    run, _, _, active = account
    previous = run(3)
    previous["production"]["cash"] += 10.
    previous["research_best"]["package_id"] = "old"
    today = run(4, {"accounts": previous})
    assert today["production"]["reconciliation"]["status"] == "blocked"
    assert today["production"]["plan"]["status"] == "blocked"
    assert today["research_best"]["reconciliation"]["status"] == "unavailable"
    active["production"]["package_id"] = "another"
    output = run(3)
    assert output["production"]["status"] == "blocked"
    assert output["research_best"]["status"] == "ready"
    active["research_best"]["lifecycle_revision"] += 1
    assert run(3)["research_best"]["status"] == "blocked"


def test_missing_ledger_session_or_fabricated_fills_block_account(account):
    run, _, _, _ = account
    assert run(3, damage=lambda d: d.update(daily=d["daily"].drop(index=1)))["production"]["status"] == "blocked"
    broken = run(4, damage=lambda d: d.update(orders=d["orders"].assign(filled_shares=100)))
    assert broken["production"]["status"] == "blocked"
    leaked = run(4, damage=lambda d: d.update(trades=d["trades"].assign(signal_date=d["trades"].date)))
    assert leaked["production"]["status"] == "blocked"
    mismatched = run(3, damage=lambda d: d.update(selection_candidates=d["selection_candidates"].assign(current_shares=0)))
    assert mismatched["production"]["plan"]["status"] == "blocked"


def test_rotation_preserves_only_filled_positions_outside_the_current_batch(monkeypatch):
    stocks = [A, B, "600002.SH", "600003.SH"]
    quotes = pd.MultiIndex.from_product([DAYS, stocks], names=["date", "stock"]).to_frame(index=False)
    quotes = quotes.assign(trade_open=10., trade_close=10., has_trade_price=True, amount=50_000_000.,
                           volume=5_000_000., board="sh_main", industry="C01", signal_eligible=True)
    scores = pd.Series([4., 3., 2., 1.] * len(DAYS))
    strategy = ex.Strategy(top_n=4, rebalance_days=4, max_weight=.08)
    result = ex.simulate(quotes, scores, DAYS, pd.Series(0., index=DAYS), strategy=strategy,
                         run_id="rotating", rotation_batches=4, locked_band=.02)
    source = SimpleNamespace(read=lambda arm, key: result[key])
    monkeypatch.setattr(plan.market_decisions, "read",
                        lambda src, arm, table: result[table].assign(date=result[table].signal_date))
    assert plan._locked(source, "candidate", DATES, stride=1, batches=4) == set(stocks[1:])
    positions = result["positions"]
    result["positions"] = positions.loc[~(positions.stock.eq(B) & positions.date.eq(DATES[-1]))]
    assert plan._locked(source, "candidate", DATES, stride=1, batches=4) == set(stocks[2:])


def _promote(active):
    active["production"] = dict(active["research_best"], lifecycle_revision=8)


def test_switch_does_not_relabel_old_scores_when_new_evidence_is_missing(account):
    run, _, scores, active = account
    previous = run(3)
    assert previous["production"]["positions"][0]["score"] is not None
    _promote(active)
    scores.iloc[4:6] = float("nan")
    live = run(3, {"accounts": previous})["production"]
    assert live["plan"]["status"] == "blocked"
    assert live["positions"][0]["score"] is None and live["positions"][0]["rank"] is None


def test_same_day_promotion_preserves_settled_close_and_rebalances_from_real_shares(account):
    run, quotes, scores, active = account
    previous = run(3)
    snapshot = json.dumps(previous)
    _promote(active)
    # New model started with B, and keeps B. The account actually owns A.
    scores.iloc[:4] = [.5, 1., .5, 1.]
    quotes.loc[quotes.date.eq(DAYS[2]) & quotes.stock.eq(B), "trade_close"] = 10.4
    promoted = run(3, {"accounts": previous})
    before, live = previous["production"], promoted["production"]
    assert live["status"] == "ready", live["message"]
    for key in ("cash", "equity", "history", "fees", "trades", "attribution"):
        assert live[key] == before[key]
    assert live["model_history"][-1]["equity"] != live["equity"]
    assert live["positions"][0]["stock"] == A
    assert live["positions"][0]["cost_price"] == before["positions"][0]["cost_price"]
    assert live["positions"][0]["entry_package_id"] == "P"
    assert live["continuation"]["execution_package_id"] == "P"
    assert [o["side"] for o in live["plan"]["instructions"]["orders"]] == ["SELL", "BUY"]
    assert json.dumps(previous) == snapshot
    assert run(3, {"accounts": promoted})["production"] == live
    today = run(4, {"accounts": promoted})["production"]
    assert today["status"] == "ready", today["message"]
    assert today["history"][:-1] == before["history"]
    assert today["positions"][0]["stock"] == B
    assert today["positions"][0]["entry_package_id"] == "R"
    assert today["cash"] == pytest.approx(live["cash"] + sum(t["cash_flow"] for t in today["ledger_entries"]))
    assert today["equity"] - live["equity"] == pytest.approx(sum(t["pnl"] for t in today["attribution"]))
    assert [t["stock"] for t in today["trades"]] == [A, B]
    assert all(t["date"] == DATES[3] and t["signal_date"] == DATES[2] for t in today["trades"])
    assert today["fees"] == pytest.approx(sum(t["fee"] for t in today["ledger_entries"]))
    assert today["continuation"]["execution_package_id"] == "R"


def test_promotion_executes_prior_orders_before_new_close_and_rollback_inherits_them(account):
    run, _, scores, active = account
    previous = run(3)
    old = active["production"]
    _promote(active)
    scores.iloc[:] = [1., .5] * 5
    promoted = run(4, {"accounts": previous})
    live = promoted["production"]
    assert live["status"] == "ready", live["message"]
    assert live["continuation"]["execution_package_id"] == "P"
    assert [t["stock"] for t in live["trades"]] == [A, B]
    assert live["positions"][0]["stock"] == B
    assert live["positions"][0]["entry_score"] == 1.
    assert live["positions"][0]["score"] == .5
    assert live["plan"]["execution_date"] == DATES[4]
    assert [o["stock"] for o in live["plan"]["instructions"]["orders"]] == [B, A]
    active["production"] = {**old, "lifecycle_revision": 9}
    restored = run(4, {"accounts": promoted})["production"]
    assert restored["status"] == "ready", restored["message"]
    assert restored["package_id"] == "P"
    assert restored["continuation"]["prior_package_id"] == "R"
    assert restored["ledger_entries"] == live["ledger_entries"]
    assert restored["equity"] == live["equity"] and restored["cash"] == live["cash"]
    assert restored["history"] == live["history"]
    assert restored["positions"][0]["stock"] == B


@pytest.mark.parametrize("condition", ["suspended", "delisted", "limit"])
def test_production_carried_order_rechecks_open_and_does_not_erase_restricted_asset(account, condition):
    run, quotes, scores, active = account
    previous = run(3)
    _promote(active)
    scores.iloc[:4] = [.5, 1., .5, 1.]
    mask = quotes.date.eq(DAYS[3]) & quotes.stock.eq(A)
    if condition == "suspended":
        quotes.loc[mask, "suspended"] = True
    elif condition == "delisted":
        quotes.loc[mask, "delist_date"] = DAYS[3]
    else:
        quotes.loc[mask, "trade_open"] = 9.
    actual = run(4, {"accounts": previous})["production"]
    assert actual["status"] == "ready", actual["message"]
    p = next(x for x in actual["positions"] if x["stock"] == A)
    assert p["shares"] == previous["production"]["positions"][0]["shares"]
    assert actual["reconciliation"]["status"] == "difference"
    if condition == "delisted":
        assert p["stranded_delisted"] and actual["stranded_value"] > 0
        assert actual["zero_recovery_equity"] == pytest.approx(actual["equity"] - p["market_value"])
    else:
        assert not actual["trades"]
        assert p["restricted"] is (condition == "suspended")


@pytest.mark.parametrize("fault", ["cash", "instructions", "date", "commission", "duplicate"])
def test_handover_fails_closed_on_invalid_input(account, fault):
    run, _, _, active = account
    previous = run(3)
    _promote(active)
    old = previous["production"]
    if fault == "cash":
        old["cash"] += 10
    elif fault == "instructions":
        old["plan"]["instructions"]["orders"][0]["requested_shares"] = 1
    elif fault == "date":
        old["as_of"] = DATES[1]
    elif fault == "commission":
        old["commission_bps"] += 10
    else:
        old["positions"].extend(old["positions"])
    assert run(4, {"accounts": previous})["production"]["status"] == "blocked"


def test_switch_recaps_reconcile_the_original_run_and_incremental_settlements(account, monkeypatch):
    from my_strategy.research_workbench import daily_recap, daily_risk

    run, _, scores, active = account
    prior = run(3)
    base = close.visuals.open_run("test")
    _promote(active)
    scores.iloc[:] = [.5, 1.] * 5
    switch = run(3, {"accounts": prior})
    today = run(4, {"accounts": switch})["production"]
    model = close.visuals.open_run("test")
    assert daily_risk._continuity(switch["production"], None, {"date": DATES[2]}) == "handover"
    assert daily_risk._continuity(today, switch["production"], {"date": DATES[3], "prior_day": DATES[2]}) == "matched"
    monkeypatch.setattr(daily_recap.visuals, "open_run", lambda _: base)
    ledger, trades, positions = daily_recap._frames(model, today)
    pnl, sector = daily_recap._attribution(positions, trades, ledger.index, ledger.equity)
    day = daily_recap._periods(ledger, pnl, sector, trades, {})["day"][0]
    assert day["buys"] == day["sells"] == 1
    assert day["pnl"] == pytest.approx(today["equity"] - prior["production"]["equity"])
    assert day["fees"] == pytest.approx(today["fees"])
    assert day["slippage"] == pytest.approx(today["slippage"])
    today["continuation"]["settlements"][0]["date"] = DATES[4]
    with pytest.raises(ValueError, match="日结日期"):
        daily_recap._frames(model, today)


def test_carried_positions_and_costs_survive_another_session_without_orders(account):
    run, _, scores, active = account
    prior = run(2)
    _promote(active)
    scores.iloc[:] = [.5, 1.] * 5
    switch = run(2, {"accounts": prior})
    first = run(3, {"accounts": switch})
    today = run(4, {"accounts": first})["production"]
    assert first["production"]["plan"]["status"] == "hold"
    assert today["status"] == "ready", today["message"]
    assert not today["trades"] and not today["order_records"] and not today["ledger_entries"]
    assert today["fees"] == 0 and today["slippage"] == 0
    assert today["positions"][0]["cost_price"] == first["production"]["positions"][0]["cost_price"]
    assert today["positions"][0]["holding_days"] == 2
    assert today["plan"]["rebalance_due"]
    assert len(today["continuation"]["settlements"]) == 2


def test_handover_day_recovers_only_verified_original_orders_and_trades(account, monkeypatch):
    from my_strategy.research_workbench import market_close

    run, _, scores, active = account
    original = run(2)
    base = close.visuals.open_run("test")
    _promote(active)
    scores.iloc[:] = [.5, 1.] * 5
    live = run(2, {"accounts": original})["production"]
    assert "ledger_entries" not in live
    monkeypatch.setattr(close.visuals, "open_run", lambda _: base)
    for table, symbol in (("orders", "stock"), ("trades", "symbol")):
        rows, state, _ = market_close.detail({}, live, table, DATES[1])
        assert state == "available" and rows[symbol].tolist() == [A]
        assert rows.date.tolist() == [DATES[1]]
        assert market_close.detail({}, live, table, DATES[0])[1] == "unavailable"
    live["trades"][0]["fee"] += 1.
    assert market_close.detail({}, live, "orders", DATES[1])[1] == "unavailable"
    assert market_close.detail({}, live, "trades", DATES[1])[1] == "unavailable"


def test_handover_zero_fills_distinguishes_empty_and_unverified(account, monkeypatch):
    from my_strategy.research_workbench import market_close

    run, _, _, active = account
    original = run(3)
    base = close.visuals.open_run("test")
    _promote(active)
    live = run(3, {"accounts": original})["production"]
    monkeypatch.setattr(close.visuals, "open_run", lambda _: base)
    frame, status, _ = market_close.detail({}, live, "trades", DATES[2])
    assert status == "available" and frame.empty
    live["continuation"]["base"]["ledger"] = "foreign"
    assert market_close.detail({}, live, "trades", DATES[2])[1] == "unavailable"


def test_stock_ledger_uses_settlements_and_preserves_compact_pre_upgrade_day(account, monkeypatch):
    from my_strategy.research_workbench import daily_stock, daily_exports

    run, _, scores, active = account
    original = run(2)
    base = close.visuals.open_run("test")
    _promote(active)
    scores.iloc[:] = [.5, 1.] * 5
    switch = run(2, {"accounts": original})
    first = run(3, {"accounts": switch})
    a = first["production"]
    tail = a["continuation"]["settlements"][-1]
    for key, fields in (("positions", ("stock", "industry", "market_value")),
                        ("trades", ("symbol", "cash_flow", "action"))):
        tail[key] = [{k: row[k] for k in fields} for row in tail[key]]
    before = json.dumps(a)
    today = run(4, {"accounts": first})["production"]
    monkeypatch.setattr(close.visuals, "open_run", lambda _: base)
    for i, state in enumerate((a, today), start=2):
        trades, marks = daily_stock._stock_ledger(state, B)
        assert trades.date.tolist() == [DATES[2]]
        assert trades.iloc[0].holding_cost_after == pytest.approx(state["positions"][0]["cost_price"])
        assert marks.date.tolist() == DATES[2:i+1]
        assert not marks.mark_is_stale.any() and marks.position_state.eq("listed").all()
        sells, closed = daily_stock._stock_ledger(state, A)
        assert sells.action.tolist() == ["BUY", "SELL"] and closed.date.tolist() == [DATES[1]]
    assert json.dumps(a) == before
    report = dict(accounts={"production": today}, run_id="example", market={}, date=DATES[3], next_day=DATES[4])
    doc = daily_exports.generate(report, "production", "html").decode()
    assert all(x in doc for x in ("接续基准账本", "baseline", "连续账户日结", DATES[2], DATES[3]))
    a["positions"][0]["mark_date"] = DATES[3]
    with pytest.raises(ValueError, match="估值日"):
        daily_stock._stock_ledger(a, B)
    today["continuation"]["settlements"][0]["date"] = DATES[4]
    with pytest.raises(ValueError):
        daily_stock._stock_ledger(today, B)
