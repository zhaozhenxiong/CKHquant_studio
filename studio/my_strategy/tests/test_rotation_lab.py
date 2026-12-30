"""Isolated ledger comparisons for the six rotation mechanisms."""
from dataclasses import asdict, replace
from functools import partial
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.latent_quant import flexible_replay, execution
from my_strategy.latent_quant.runner import _verify_ledger
from my_strategy.research_workbench import rotation_lab as lab
from my_strategy.tests.test_flexible_replay import A, B, DAYS, DATES, STRATEGY, inputs, run


def replay(arm, transform=None):
    frame, scores = inputs()
    if transform:
        transform(frame, scores)
    module = lab._private(flexible_replay)
    module.decide = partial(lab._decide, arm)
    result = module.simulate(frame, scores, DAYS, pd.Series(0., index=DAYS), run_id="test",
                             strategy=STRATEGY, flexible=replace(arm.policy, prior_fraction=.7),
                             base_cost_model=execution.StudyCostModel())
    assert all(_verify_ledger(result, DAYS).values())
    return result


@pytest.mark.parametrize("cut", [.3, .5])
def test_partial_exit_defers_buy_until_remaining_shares_sold(cut):
    original = flexible_replay.decide
    result = replay(lab.Arm("test", "trim", cut=cut))
    trades = result["trades"]
    assert list(zip(trades.date, trades.symbol)) == [(DATES[1], A), (DATES[3], A), (DATES[4], A), (DATES[4], B)]
    assert trades.iloc[1].shares == int(trades.iloc[0].shares * cut) // 100 * 100
    assert trades.iloc[2].position_after == 0
    stages = result["flexible_events"].set_index("date")
    assert not stages.at[DATES[2], "exit"] and stages.at[DATES[2], "status"] == "trim"
    assert stages.at[DATES[3], "exit"] and stages.at[DATES[3], "replacement"] == B
    assert original is flexible_replay.decide


def test_trim_liquidity_limit_cannot_open_replacement_or_count_exit():
    def limit(frame, scores):
        frame.loc[(frame.date.isin(DAYS[2:4])) & (frame.stock == A), "amount"] = 100_000.
    result = replay(lab.Arm("test", "trim", cut=.5), limit)
    orders = result["orders"]
    assert orders.loc[orders.date == DATES[3], "stock"].tolist() == [A]
    assert orders.loc[orders.date == DATES[4], "filled_shares"].tolist() == [200, 0]
    assert result["trades"].symbol.tolist() == [A, A, A, A, B]
    assert result["trades"].position_after.iloc[1:3].gt(0).all()
    assert result["trades"].iloc[3].position_after == 0
    assert result["trades"].iloc[-1].date == DATES[5]


def test_a8_matches_original_order_fill_and_health_path():
    candidate = replay(lab.arms()[1])
    original = run()
    for name in ("orders", "trades", "positions", "flexible_events", "daily"):
        pd.testing.assert_frame_equal(candidate[name], original[name])
    assert len(lab.arms()) == 16
    assert sum(len(lab.flexible_study._keys(lab.flexible_study.Trial(arm.id, 14, arm.policy)))
               for arm in lab.arms()) == 240


def test_blocked_trim_retries_before_buy_and_recovery_stops_exit():
    arm = lab.Arm("test", "trim", cut=.5)
    def blocked(frame, scores):
        frame.loc[(frame.date == DAYS[3]) & (frame.stock == A), "trade_open"] = 9.
    before, after = replay(arm), replay(arm, blocked)
    pd.testing.assert_frame_equal(before["flexible_events"].iloc[:2], after["flexible_events"].iloc[:2])
    assert after["trades"].iloc[1].position_after > 0
    def recovery(frame, scores):
        scores.loc[(frame.stock == A) & (frame.date >= DAYS[3])] = .98
    after = replay(arm, recovery)
    assert len(after["trades"]) == 2 and after["trades"].iloc[-1].position_after > 0


def test_no_replacement_or_excess_cost_can_keep_original():
    arm = lab.Arm("test", "hold", paired_only=True, policy=lab.Flexible(gap=.98))
    assert replay(arm)["trades"].symbol.tolist() == [A]
    assert replay(replace(arm, paired_only=False))["trades"].symbol.tolist() == [A, A]
    assert replay(lab.Arm("test", "cost", budget_bps=.01))["trades"].symbol.tolist() == [A]


def test_behavior_fingerprint_matches_both_orders_and_fills():
    first = replay(lab.Arm("test", "original"))
    second = replay(lab.Arm("gap", "gap", policy=lab.Flexible(gap=.15)))
    assert lab._fingerprints(first) == lab._fingerprints(second)
    second["orders"].loc[0, "requested_shares"] += 100
    assert lab._fingerprints(first) != lab._fingerprints(second)


def test_release_requires_matching_package_and_verified_report(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "HOME", tmp_path)
    monkeypatch.setattr(lab.latent_api, "_run_folder", lambda run: tmp_path / run)
    index = lab._index("m", "p")
    summary = tmp_path / "r" / "reports" / "summary.json"
    lab.write_json(summary, {"profiles": [], "unique": 0, "period": 14, "experiments": 0,
                             "model_id": "m", "package_id": "p", "run_id": "r", "research_only": True})
    receipt = {"run_id": "r", "status": "completed", "report_sha256": lab.expert_replay._sha(summary)}
    lab.write_json(index, receipt)
    assert lab.overview("m", "p")["status"] != "ready"
    lab.write_json(tmp_path / "r" / "status.json", receipt)
    assert lab.overview("m", "p")["status"] == "ready"
    assert lab.overview("m", "changed")["status"] != "ready"
    lab.write_json(summary, {"modified": True})
    assert lab.overview("m", "p")["status"] != "ready"


def test_development_pairs_use_both_folds_and_record_true_duplicates(tmp_path):
    study, engine = lab._private(lab.flexible_study), lab._private(flexible_replay)
    study.flexible_replay = engine
    (tmp_path / "reports").mkdir()
    samples = {}
    for i, fold in enumerate(lab.ab.study.DEVELOPMENT):
        frame, scores = inputs()
        shift = pd.Timedelta(days=30 * i)
        frame.date += shift
        sessions = DAYS + shift
        tape = SimpleNamespace(frame=frame, sessions=sessions, benchmark=pd.Series(0., index=sessions),
                               regime=pd.Series("flat", index=sessions), roster=None, status=None)
        samples[fold] = tape, scores, {}
    portfolio = asdict(replace(STRATEGY, rebalance_days=2))
    replay = SimpleNamespace(run_id="test", cost=execution.StudyCostModel(), cash=1_000_000., evidence=None)
    study._worker = replay, samples, {"selected": {"portfolio": portfolio}}, tmp_path
    checked = []
    study._anchor = lambda _, fold, result: checked.append(fold)
    arms = [lab.arms()[0], lab.arms()[1], lab.Arm("duplicate", "control")]
    rows = [lab._evaluate(study, engine, arm, 2, offset, cost) for arm in arms
            for _, offset, cost in study._keys(study.Trial(arm.id, 2, arm.policy))]
    assert checked == list(lab.ab.study.DEVELOPMENT)
    profiles, unique = lab._profiles(rows, arms, 2)
    assert len(rows) == 9 and unique < len(arms)
    assert profiles[-1]["same_as"] is not None
    with pytest.raises(ValueError, match="复验不完整"):
        lab._profiles(rows[:-1], arms, 2)
