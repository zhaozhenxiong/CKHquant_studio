"""Reproduce costed close-state branching and enforce delayed training and parity."""
from dataclasses import asdict
from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.latent_quant import flexible_replay as fr, execution as ex
from my_strategy.latent_quant.flexible import Flexible
from my_strategy.latent_quant.runner import _verify_ledger
from my_strategy.research_workbench import ml_swap as swap
from my_strategy.tests.test_flexible_replay import A, B, DAYS, STRATEGY, inputs


def _simulate(mutate=None, model=None):
    frame, scores = inputs()
    if mutate:
        mutate(frame)
    engine = swap.rotation_lab._private(fr)
    events = [] if model is None else None
    decisions, cache = [], {}
    engine.decide = partial(swap._decide, events, {d: model for d in DAYS}, decisions)
    result = engine.simulate(frame, scores, DAYS, pd.Series(0., index=DAYS), run_id="trial",
                             strategy=STRATEGY, flexible=Flexible(prior_fraction=.7),
                             market_cache=cache, base_cost_model=ex.StudyCostModel(), cost_multiplier=2)
    assert all(_verify_ledger(result, DAYS).values())
    return result, events, cache, decisions


def _pair(change=None):
    result, events, cache, _ = _simulate(change)
    assert events[0].row["date"] == DAYS[2]
    initial = events[0].broker.cash
    ledgers = dict(orders=[], trades=[])
    row = swap._label(events[0], DAYS, cache["inputs"], STRATEGY, ledgers)
    assert events[0].broker.cash == initial
    assert not events[0].broker.ledger.entries
    return row, ledgers, result


def test_costs_and_terminal_mark_are_included_only_after_signal():
    row, ledgers, result = _pair()
    assert row["label_end"] == DAYS[7] and row["label_status"] == "mature"
    assert row["swap_delta"] < row["trim_delta"] < 0
    for key in swap.ACTIONS:
        assert row[key + "_delta"] * row["initial_equity"] == pytest.approx(
            -row[key + "_fees"] - row[key + "_slippage"])
    assert {o["date"] for o in ledgers["orders"]} == {DAYS[3].date().isoformat()}
    assert row["swap_equity"] == pytest.approx(result["daily"].equity.iloc[7])

    def rising(frame):
        frame.loc[frame.date.eq(DAYS[7]) & frame.stock.eq(B), "trade_close"] = 12.
    changed, _, _ = _pair(rising)
    assert changed["swap_delta"] > 0 and changed["trim_delta"] == row["trim_delta"]
    assert all(changed[k] == row[k] for k in swap.FEATURES)


def test_sale_rejected_both_orders_retained_no_synthetic_fill():
    def blocked(frame):
        frame.loc[frame.date.eq(DAYS[3]) & frame.stock.eq(A), "suspended"] = True
    row, ledgers, _ = _pair(blocked)
    assert row["swap_delta"] == row["trim_delta"] == 0
    assert row["swap_rejected"] == 2 and row["trim_rejected"] == 1
    assert not ledgers["trades"]
    assert ledgers["orders"][-1]["reason"] == "replacement_not_sold"


def test_partial_sale_denies_buy_and_does_not_discard_leftover():
    def thin(frame):
        frame.loc[frame.date.eq(DAYS[2]) & frame.stock.eq(A), "amount"] = 100000.
    row, ledgers, _ = _pair(thin)
    assert row["swap_delta"] < 0 and row["swap_rejected"] == 1
    trades = [v for v in ledgers["trades"] if v["branch"] == "swap"]
    assert len(trades) == 1 and trades[0]["position_after"] > 0


def test_stale_terminal_and_fold_boundary_are_not_training_targets():
    def blocked(frame):
        frame.loc[frame.date.eq(DAYS[7]) & frame.stock.eq(B), "suspended"] = True
    row, _, _ = _pair(blocked)
    assert row["label_status"] == "missing_terminal_price"
    assert row["swap_delta"] is None and row["trim_delta"] is None
    _, events, cache, _ = _simulate()
    row = swap._label(events[0], DAYS[:7], cache["inputs"], STRATEGY, {})
    assert row["label_status"] == "immature" and "swap_delta" not in row


def _samples():
    rng = np.random.default_rng(42)
    days = pd.bdate_range("2024-01-01", periods=99)
    rows = []
    for i, d in enumerate(days[:-5]):
        rows.append(dict(date=d, stock=A, replacement=B, label_end=days[i+5], label_status="mature",
                         trim_delta=rng.normal(0, .001), swap_delta=rng.normal(0, .002),
                         **dict(zip(swap.FEATURES, rng.uniform(size=len(swap.FEATURES))))))
    return rows, days


def test_probability_calibration_uses_previous_predictions_and_matured_labels_only():
    samples, dates = _samples()
    early = pd.DataFrame(samples)
    models, history = swap._schedule(early, dates)
    assert not history[0]["calibration"] and history[-1]["calibration"]
    cutoff = dates[80]
    model = models[cutoff]
    assert model["calibration"]["swap"]["through"] < model["as_of"]
    modified = early.copy()
    modified.loc[modified.label_end >= cutoff, ["swap_delta","trim_delta"]] = -.05
    revised, _ = swap._schedule(modified, dates[:81])
    assert revised[cutoff] == model


def test_rolling_model_excludes_unsettled_labels_and_rejects_leakage():
    samples, days = _samples()
    rows = pd.DataFrame(samples)
    assert swap._fit(rows, days[33]) is None
    model = swap._fit(rows, days[40])
    assert model["samples"] == 35 and model["through"] < model["as_of"]
    out = swap._predict(samples[40], model)
    assert 0 < out["swap_prob"] < 1
    rows.loc[rows.label_end >= days[40], ["trim_delta", "swap_delta", "score"]] = 100
    assert swap._fit(rows, days[40]) == model
    with pytest.raises(ValueError, match="成熟"):
        swap._predict(samples[39], model)
    with pytest.raises(ValueError, match="重复"):
        swap._fit(pd.concat((rows, rows.iloc[:1])), days[40])
    rows.loc[0, "swap_delta"] = np.inf
    with pytest.raises(ValueError, match="非有限"):
        swap._fit(rows, days[40])


@pytest.mark.parametrize("choice", ["hold", "trim", "swap"])
def test_actual_policy_replay_consensus_and_timing(choice):
    model = dict(through="2026-01-01", as_of="2026-01-02", scale=[1] * len(swap.FEATURES),
                 mean=[0] * len(swap.FEATURES))
    for action in swap.ACTIONS:
        model[action] = {kind: [1. if action == choice or kind != "huber" else -1.,
                                *model["mean"]] for kind in ("ridge", "huber", "logistic")}
    result, _, _, decisions = _simulate(model=model)
    assert decisions[0]["choice"] == choice
    orders = result["orders"]
    active = orders.loc[orders.date.eq(DAYS[3].date().isoformat())]
    assert active.stock.tolist() == {"hold": [], "trim": [A], "swap": [A, B]}[choice]
    if choice == "trim":
        assert active.filled_shares.iloc[0] < orders.filled_shares.iloc[0]


def test_unknown_source_prevents_replay(tmp_path):
    ctx = SimpleNamespace(run_id="r", run_dir=lambda: tmp_path)
    with pytest.raises(ValueError, match="开发折"):
        swap.run(ctx, {}, worker=(None, {"oos_3": None}, {}, tmp_path))


def test_quick_study_keeps_untrained_control_and_complete_ledgers(tmp_path, monkeypatch):
    def subdir(*parts):
        path = tmp_path.joinpath(*parts)
        path.mkdir(parents=True, exist_ok=True)
        return path

    ctx = SimpleNamespace(run_id="test", run_dir=lambda: tmp_path, subdir=subdir)
    replay = SimpleNamespace(run_id="test", cash=1_000_000., cost=ex.StudyCostModel(), evidence=None)
    record = dict(run_id="frozen", selection_sha256="hash", selected=dict(portfolio=asdict(STRATEGY)))
    tape_inputs = {}
    for fold, start in (("oos_1", "2026-02-02"), ("oos_2", "2026-03-02")):
        days = pd.bdate_range(start, periods=12)
        frame = pd.MultiIndex.from_product([days, [A, B]], names=["date", "stock"]).to_frame(index=False)
        frame = frame.assign(trade_open=10., trade_close=10., has_trade_price=True, volume=5_000_000.,
                             amount=50_000_000., board="sh_main", industry="C01", signal_eligible=True,
                             delist_date=pd.NaT, suspended=False)
        tape = SimpleNamespace(sessions=days, frame=frame, benchmark=pd.Series(0., index=days),
                               status=None, roster=None, regime=pd.Series("flat", index=days))
        tape_inputs[fold] = tape, pd.Series([1., .9] + [.1, .9] * 11), {}
    anchors = []
    monkeypatch.setattr(swap.flexible_study, "_anchor", lambda rec, fold, result: anchors.append(fold))
    result = swap.run(ctx, record, worker=(replay, tape_inputs, record, tmp_path), quick=True)
    assert anchors == ["oos_1", "oos_2"]
    assert result["status"] == "insufficient" and not result["eligible"] and result["research_only"]
    assert result["phases"] == 1 and result["oof"] == 0
    assert result["net_return"] == result["baseline_return"]
    assert result["normal_return"] == result["baseline_normal_return"]
    for fold in anchors:
        folder = tmp_path / "backtests" / fold / "ml_swap_ML_00_double"
        trades, daily = [pd.read_parquet(folder / (k + ".parquet")) for k in ("trades", "daily")]
        assert trades.fee.sum() == pytest.approx(daily.fees.sum())
        assert trades.cash_flow.sum() == pytest.approx(daily.cash.iloc[-1] - replay.cash)
