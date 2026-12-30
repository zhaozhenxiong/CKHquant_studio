"""No live repository inputs. Exercise the broker on a small two-fold and multi-close tape."""
from __future__ import annotations

from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import v3_engine as engine
from my_strategy.research_workbench import v3_engine_close as close


@pytest.fixture
def native(monkeypatch, tmp_path):
    rng = np.random.default_rng(52)
    dates = pd.bdate_range("2025-01-06", periods=85)
    stocks = [f"6000{i:02d}.SH" for i in range(25)]
    keys = pd.MultiIndex.from_product([dates, stocks], names=engine.KEYS).to_frame(index=False)
    prices = rng.normal(10., .075, len(keys))
    frame = keys.assign(trade_open=10., trade_close=prices, close=prices, amount=20e6, volume=2e6,
                        has_trade_price=True, suspended=False, signal_eligible=True,
                        industry=np.tile(["a", "b", "c", "d", "e"], len(keys) // 5),
                        board=np.tile(["sh_main", "sz_main", "star", "sh_main", "sz_main"], len(keys) // 5))
    scores = keys.assign(state="震荡", fold=np.select(
        [keys.date < dates[25], keys.date < dates[50], keys.date < dates[80]],
        ["warmup", engine.DEV, engine.VALID], default="live"))
    for arm in engine.ARMS:
        scores[arm] = rng.uniform(0., 1., len(scores))
    scores = scores.loc[~scores.fold.eq("warmup")]
    paths = {}
    for key, data in dict(market=frame, scores=scores, benchmark=pd.DataFrame({"date": dates, "benchmark": .001}),
                          roster=pd.DataFrame({"stock": stocks, "delist_date": pd.NaT}),
                          status=keys.iloc[:0].assign(market_status="tradable", source="test")).items():
        paths[key] = tmp_path / f"{key}.parquet"
        data.to_parquet(paths[key], index=False)

    def source(run):
        return paths, dict(zip(engine.ARMS, engine.ARMS))

    monkeypatch.setattr(engine, "_source", source)

    def through(i):
        scores.loc[scores.date <= dates[i]].to_parquet(paths["scores"], index=False)

    return SimpleNamespace(paths=paths, dates=dates.strftime("%Y-%m-%d").tolist(),
                           frame=frame, scores=scores, through=through)


def test_broker_matrix_and_archive_tamper(native, monkeypatch, tmp_path):
    monkeypatch.setattr(engine, "ARMS", (engine.CONTROL, "V3-11"))
    root = tmp_path / "test-run"
    ctx = SimpleNamespace(run_dir=lambda: root, run_id=root.name, seed=42, to_dict=lambda: {"run_id": root.name})
    report = engine.run(ctx, "native")
    assert report["scenarios"] == 64 and report["publication_allowed"] is False
    assert report["selected"] == "V3-11" and report["windows"]["oos_1"]["end"] < report["start"]
    assert all(item["offsets"] == 14 and item["risk"]["verified"] for item in report["profiles"])
    assert engine.load(root)["selected"] == report["selected"]
    for cost in engine.COSTS:
        tables = engine.tables(root, "V3-11", cost=cost)
        trades = tables["trades"]
        assert len(trades) and (trades.date > trades.signal_date).all()
        assert tables["daily"].date.iloc[-1] == report["end"]
    path = root / engine.DIRECTORY / "oos_2/V3-11_normal_00/orders.parquet"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        engine.tables(root, "V3-11")
    with pytest.raises(ValueError):
        engine.load(root)


@pytest.mark.parametrize("arm", ["V3-04", "V3-11", "V3-12"])
def test_targets_match_first_broker_decision_and_future_bars_do_not_matter(native, tmp_path, arm):
    dates = engine._periods(native.paths)[engine.VALID]
    target = engine.targets("native", arm, str(dates[0].date()))
    tape = engine._inputs(native.paths, dates, engine.VALID)
    ctx = SimpleNamespace(run_id="trial")
    engine._scenario(tape, ctx, tmp_path, engine.VALID, arm, "double", 0)
    picks = pd.read_parquet(tmp_path / f"oos_2/{arm}_double_00/decision_candidates.parquet")
    picked = picks[picks.signal_date.eq(target["date"]) & picks.target_weight.gt(0)]
    assert picked.set_index("stock").target_weight.to_dict() == pytest.approx(target["weights"])
    native.frame.loc[native.frame.date.gt(dates[0]), "close"] *= 10
    native.frame.to_parquet(native.paths["market"], index=False)
    assert engine.targets("native", arm, target["date"]) == target


def test_protection_holds_without_reset_and_only_executes_old_orders_once(native):
    d = native.dates
    native.through(80)
    empty = close._empty(d[80], "prior", "double")
    sealed = engine.prepare("n80", empty, "V3-10", d[80], d[81], package_id="old")
    assert sealed["plan"]["status"] == "ready" and not sealed["ledger_entries"]
    protected = engine.prepare("n80", sealed, None, d[80], d[81], package_id="safe")
    assert protected["plan"]["instructions"] == sealed["plan"]["instructions"]
    assert not protected["watchlist"] and protected["plan"]["owner_package_id"] == "old"
    native.through(81)
    account = engine.advance("n81", protected, None, d[81], d[82], package_id="safe")
    assert account["execution_package_id"] == "old" and account["ledger_entries"]
    assert all(t["signal_date"] == d[80] and t["date"] == d[81] for t in account["ledger_entries"])
    assert account["plan"]["status"] == "hold" and "instructions" not in account["plan"]
    assert account["cash"] == pytest.approx(empty["cash"] + sum(t["cash_flow"] for t in account["ledger_entries"]))
    with pytest.raises(ValueError):
        engine.advance("n81", account, None, d[81], d[82])
    broken = deepcopy(protected)
    broken["plan"]["instructions"]["orders"][0]["requested_shares"] += 100
    with pytest.raises(ValueError):
        engine.advance("n81", broken, None, d[81], d[82])
    native.through(82)
    after = engine.advance("n82", account, None, d[82], d[83])
    assert after["anchor"] == protected["anchor"] == d[80] and after["cash"] == account["cash"]
    assert not after["order_records"] and not after["ledger_entries"]
    assert {p["stock"]: p["shares"] for p in after["positions"]} == {
        p["stock"]: p["shares"] for p in account["positions"]}


def test_missing_day_and_invalid_cash_do_not_reset_account(native):
    d = native.dates
    native.through(82)
    pending = close._empty(d[80], "safe", "double")
    with pytest.raises(ValueError):
        engine.advance("n82", pending, None, d[82], d[83])
    pending = close._empty(d[82], "safe", "double")
    pending["cash"] += 1.
    with pytest.raises(ValueError):
        engine.prepare("n82", pending, None, d[82], d[83])


def test_migration_keeps_legacy_anchor_and_distinguishes_entry_scores(native):
    d = native.dates
    native.through(80)
    previous = close._empty(d[80], "old", "double")
    previous["history"].insert(0, previous["history"][-1] | {"date": d[79]})
    previous["continuation"] = {"anchor": d[79]}
    previous["plan"].update(next_rebalance_date="2025-12-26", next_execution_date="2025-12-29")
    holding = dict(stock="600000.SH", shares=100, cost_price=9., mark_price=10., mark_date=d[80],
                   market_value=1000., board="sh_main", industry="a", entry_date=d[79], entry_score=.4,
                   rank=1, score=.9, previous_score=.4, weight=.001, restricted=False,
                   stranded_delisted=False, status="正常")
    previous.update(positions=[holding], cash=999000., market_value=1000.)
    protected = engine.prepare("n80", previous, None, d[80], d[81], package_id="safe")
    p = protected["positions"][0]
    assert p["score"] is None and p["previous_score"] is None and p["entry_score"] == .4
    assert p["entry_package_id"] == "old" and p["score_package_id"] is None
    assert protected["plan"]["next_rebalance_date"] == "2025-12-26"
    active = engine.prepare("n80", protected, "V3-12", d[80], d[81], package_id="new")
    assert active["anchor"] == d[79] and active["plan"]["status"] == "hold"
    assert active["positions"][0]["score_package_id"] == "new"
    assert previous["positions"][0] == holding and holding["score"] == .9


def test_forward_uses_frozen_incumbent_and_rejects_changing_it(native):
    d = native.dates
    native.through(80)
    a = engine.observe("n80", None, "V3-10", d[80], d[81], package_id="candidate", run_id="r1",
                       incumbent_arm="V3-12")
    assert a["control"] == "V3-12" and a["accounts"]["normal"]["control"]["arm"] == "V3-12"
    native.through(81)
    with pytest.raises(ValueError):
        engine.observe("n81", a, "V3-10", d[81], d[82], package_id="candidate", run_id="r2")


def test_risk_gate_vetoes_any_affected_path_even_with_high_returns():
    def group(arm, value):
        return [dict(id=arm, valid=True, stale=0, warning_fills=0, net_return=value, turnover=.1,
                     drawdown=-.1, cost=c, offset=o, excess=value, sharpe=1., calmar=1., regime_win=.5,
                     signature=arm) for c, o in engine.GRID]

    candidate, control = group("V3-10", .12), group("V3-04", 0.)
    returns = pd.Series([.001] * 120)
    args = candidate, control, returns, returns * 0, "signal", 42
    assert engine._profile(*args)["passed"]
    candidate[13]["warning_fills"] = 1
    report = engine._profile(*args)
    assert not report["passed"] and report["affected_paths"] == 1
    candidate.pop()
    with pytest.raises(ValueError):
        engine._profile(*args)


def test_forward_chain_survives_json_rejects_tamper_and_never_backfills(native):
    d = native.dates
    native.through(80)
    def day(i, before, package="frozen"):
        return engine.observe(f"n{i}", before, "V3-10", d[i], d[i + 1], package_id=package, run_id=f"r{i}")

    initial = day(80, None)
    assert initial["sessions"] == 0 and not initial["passed"]
    native.through(81)
    with pytest.raises(ValueError):
        day(80, None)
    with pytest.raises(ValueError):
        day(81, initial, "different")
    next_state = day(81, json.loads(json.dumps(initial, allow_nan=False)))
    assert next_state["sessions"] == 1 and next_state["cycles"] == 0 and not next_state["passed"]
    assert set(next_state["metrics"]) == set(engine.COSTS)
    assert next_state["accounts"]["normal"]["candidate"]["fees"] < next_state["accounts"]["stress"]["candidate"]["fees"]
    assert next_state["previous_seal"] == initial["seal"]
    native.through(82)
    with pytest.raises(ValueError):
        day(82, initial)
    day(82, json.loads(json.dumps(next_state, allow_nan=False)))
    next_state["accounts"]["double"]["candidate"]["cash"] = 0
    with pytest.raises(ValueError):
        day(82, next_state)
