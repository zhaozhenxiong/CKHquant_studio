"""Synthetic-only checks for development ML feedback, risk sizing and paired selection."""
import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.latent_quant import execution as ex
from my_strategy.research_workbench import ml_evaluation as ev, ml_policy as policy


def _experts(n=10):
    # Two forecasts mature on the same date. The final date is missing all labels.
    dates = pd.bdate_range("2024-01-02", periods=n)
    frame = pd.MultiIndex.from_product([dates, ["A", "B", "C"]], names=["date", "stock"]).to_frame(index=False)
    frame = frame.assign(knn=[1., .1, .4] * n, multi=[.2, 1., .6] * n, rag=[.1, .5, 1.] * n,
                         y5=np.nan, end5=pd.NaT)
    frame.loc[:5, "y5"] = [.10, -.10, .0] * 2
    frame.loc[:5, "end5"] = dates[5]
    return frame


def test_hedge_consumes_one_feedback_per_signal_day_only_after_all_labels_mature():
    frame = _experts()
    score, trace = policy.hedge(frame, 1)
    assert trace.updates.tolist() == [0] * 6 + [2] * 4
    np.testing.assert_allclose(trace.loc[:5, list(policy.EXPERTS)], 1 / 3)
    assert trace.knn.iloc[6] > trace.rag.iloc[6] > trace.multi.iloc[6]
    assert trace.knn.iloc[6] == trace.knn.iloc[-1]
    changed, _ = policy.hedge(frame.assign(y5=-frame.y5), 1)
    pd.testing.assert_series_equal(score.iloc[:18], changed.iloc[:18])
    assert score.iloc[18] > changed.iloc[18]
    shuffled, _ = policy.hedge(frame.sample(frac=1., random_state=42), 1)
    pd.testing.assert_series_equal(score, shuffled.sort_index())


def test_missing_feedback_never_replaces_top_with_runner_up_or_allocates_missing_expert():
    frame = _experts()
    # RAG's top pick C has no matured return, so its reward must stay neutral.
    frame.loc[frame.stock.eq("C"), "y5"] = np.nan
    frame.loc[18, "rag"] = np.nan
    score, trace = policy.hedge(frame, 1)
    w = trace.iloc[6]
    assert w.rag == pytest.approx(np.sqrt(w.knn * w.multi))
    assert score.iloc[18] == pytest.approx((w.knn + .2 * w.multi) / (w.knn + w.multi))
    _, sparse = policy.hedge(frame, 4)
    np.testing.assert_allclose(sparse[list(policy.EXPERTS)], 1 / 3)


def test_hedge_bounds_repeated_extreme_rewards():
    frame = _experts(60)
    frame["end5"] = frame.date + pd.offsets.BDay(5)
    frame["y5"] = [1e6, -1e6, 0.] * 60
    scores, trace = policy.hedge(frame, 1)
    weights = trace[list(policy.EXPERTS)]
    assert scores.between(0, 1).all()
    np.testing.assert_allclose(weights.sum(axis=1), 1.)
    assert (weights.max(axis=1) / weights.min(axis=1)).max() <= np.exp(1.5) + 1e-12


@pytest.mark.parametrize("index, column, invalid", [(0, "y5", np.inf), (1, "y5", -np.inf),
                                                   (10, "date", pd.NaT), (10, "stock", None)])
def test_missing_keys_or_infinite_label_block_hedge_without_contaminating_other_rows(index, column, invalid):
    frame = _experts()
    frame.loc[index, column] = invalid
    with pytest.raises(ValueError):
        policy.hedge(frame, 1)


@pytest.mark.parametrize("invalid", ["duplicate", "inconsistent", "premature", "infinite", "absent", "range"])
def test_invalid_experts_block_feedback(invalid):
    frame = _experts()
    if invalid == "duplicate":
        frame = pd.concat((frame, frame.iloc[:1]), ignore_index=True)
    elif invalid == "inconsistent":
        frame.loc[0, "end5"] = frame.date.iloc[-1]
    elif invalid == "premature":
        frame.loc[0, "end5"] = frame.date.iloc[0]
    elif invalid == "infinite":
        frame.loc[0, "knn"] = np.inf
    elif invalid == "absent":
        frame.loc[0, list(policy.EXPERTS)] = np.nan
    else:
        frame.loc[0, "rag"] = -1.
    with pytest.raises(ValueError):
        policy.hedge(frame, 1)


def _sizing():
    weights = dict.fromkeys("ABCD", .20)
    marks = {s: ex.Mark(10., pd.Timestamp("2024-01-01"), board, industry)
             for s, board, industry in zip(weights, ["sh_main", "sh_main", "star", "star"], ["X", "Y", "X", "Y"])}
    strategy = ex.Strategy(max_weight=.26, max_board_weight=.43, max_industry_weight=.42)
    rng = np.random.default_rng(42)
    data = rng.normal(size=(80, 4)) * [.001, .002, .01, .06]
    return weights, pd.DataFrame(data, columns=list(weights)), marks, strategy


def test_shrinkage_reduces_concentration_and_obeys_industry_board_and_total_caps():
    base, returns, marks, strategy = _sizing()
    weights, status = policy.resize(base, returns, marks, strategy, set())
    assert status == "resized" and weights["D"] < base["D"]
    assert sum(weights.values()) == pytest.approx(sum(base.values()))
    assert all(0 < w <= strategy.max_weight + 1e-10 for w in weights.values())
    for attr, cap in (("industry", strategy.max_industry_weight), ("board", strategy.max_board_weight)):
        for value in {getattr(m, attr) for m in marks.values()}:
            assert sum(w for s, w in weights.items() if getattr(marks[s], attr) == value) <= cap + 1e-10
    assert base == dict.fromkeys("ABCD", .2)


@pytest.mark.parametrize("bad", [[.3, .2, .2, .1], [.23, .22, .18, .17], [.21, .18, .22, .19],
                                [.2, .2, .2, np.nan], [.1, .1, .1, .1]])
def test_sizing_falls_back_on_history_or_infeasible_solution_even_if_solver_reports_success(monkeypatch, bad):
    base, returns, marks, strategy = _sizing()
    assert policy.resize(base, returns.head(19), marks, strategy, set()) == (base, "short_history")
    assert policy.resize(base, returns * 0, marks, strategy, set()) == (base, "flat")
    monkeypatch.setattr(policy, "minimize", lambda *a, **k: SimpleNamespace(x=np.array(bad), success=True))
    assert policy.resize(base, returns, marks, strategy, set()) == (base, "solver_fallback")


def test_risk_callback_only_sees_last_sixty_observed_sessions_through_signal_and_keeps_engine_intact(monkeypatch):
    base, returns, marks, strategy = _sizing()
    returns.index = pd.bdate_range("2024-01-01", periods=len(returns))
    day = returns.index[64]
    history = returns.loc[:day].tail(60).copy()
    returns.loc[returns.index > day] = 999.
    counts = {}
    monkeypatch.setattr(ex, "_targets", lambda *a, **k: base)
    original = ex._targets
    calls = []

    def inspect(weights, window, marks, strategy, held):
        pd.testing.assert_frame_equal(window, history)
        assert held == {"B"}
        calls.append(weights)
        return {"A": .21}, "resized"

    monkeypatch.setattr(policy, "resize", inspect)
    sim = policy.risk_simulator(returns, counts)
    assert ex._targets is original and ex.simulate.__globals__["_targets"] is original
    audit = [{"stock": "A"}, {"stock": "B"}]
    sim.__globals__["_targets"](None, marks, day, strategy, audit, held={"B"})
    assert calls == [base] and counts == {"resized": 1}
    assert [r["target_weight"] for r in audit] == [.21, 0.]


def test_search_uses_equal_unique_budgets_reuses_cached_results_and_keeps_failures():
    calls = []

    def sample(recipe, index):
        assert index not in calls
        calls.append(index)
        assert recipe["weight"] != 1 or recipe["other"] == "A0"
        return dict(valid=len(calls) != 1, excess=index / 100., drawdown=-.2, turnover=.1, reference_score=index)

    summary, trials = ev.search(sample, seed=7, budget=12)
    assert summary["train"] != summary["validation"]
    assert summary["trials"] == 24 and summary["unique"] == len(calls) <= 24
    assert not trials[0]["metrics"]["valid"] and summary["pareto"] == 1
    for mode in ("single", "multi"):
        group = [t for t in trials if t["mode"] == mode]
        assert len({t["recipe"] for t in group}) == len(group) == 12
        best = max((t for t in group if t["metrics"]["valid"]), key=lambda t: t["score"])
        assert summary["proposals"][mode] == best["params"]
    calls.clear()
    assert ev.search(sample, seed=7, budget=12) == (summary, trials)


def test_bad_budget_or_no_valid_search_cannot_publish():
    with pytest.raises(ValueError, match="预算"):
        ev.search(lambda *_: None, budget=85)
    with pytest.raises(ValueError, match="没有通过"):
        ev.search(lambda *_: dict(valid=False, excess=9., drawdown=0., turnover=0., reference_score=0.), budget=2)


def _results(name, excess):
    return [dict(id=name, cost=cost, offset=offset, valid=True, net_return=.1 + excess,
                 excess=excess, drawdown=-.2, sharpe=1., calmar=1., turnover=.02,
                 regime_win=.5, signature="unused", files={})
            for cost, offset in [*(("double", i) for i in range(14)), ("normal", 0)]]


def test_fixed_anchor_rejects_duplicates_and_requires_nine_paired_wins_and_strict_interval():
    base = _results("A0", 0)
    trial = _results("rank14", .1)
    interval = dict(ci95_low=.001)
    for item in trial[9:-1]:
        item["net_return"] = .09
    result = ev.assess(trial, base, interval, None, period=14)
    assert result["qualified"] and result["wins"] == 9 and result["score"] > 0
    assert "files" not in result and "signature" not in result
    assert not ev.assess(base, base, interval, None, period=14)["qualified"]
    duplicate = ev.assess(trial, base, interval, "ridge5", period=14)
    assert not duplicate["qualified"] and "成交路径相同" in duplicate["reasons"][0]
    trial[8]["net_return"] = .1
    failed = ev.assess(trial, base, {"ci95_low": 0.}, None, period=14)
    assert not failed["qualified"] and failed["wins"] == 8 and len(failed["reasons"]) == 2
    trial[0].update(valid=False, net_return=.09, drawdown=-.21)
    trial[-1]["net_return"] = .08
    assert len(ev.assess(trial, base, interval, None, period=14)["reasons"]) >= 5
    with pytest.raises(ValueError, match="不完整"):
        ev.assess(trial[:-1], base, interval, None, period=14)


def test_path_identity_includes_rejections_but_not_run_identifier():
    one = {"orders": pd.DataFrame(dict(status=["rejected"], run_id=["first"])),
           "trades": pd.DataFrame(dict(shares=[100], run_id=["first"]))}
    two = {k: frame.assign(run_id="different") for k, frame in one.items()}
    assert ev._signature(one) == ev._signature(two)
    two["orders"].loc[0, "status"] = "filled"
    assert ev._signature(one) != ev._signature(two)


@pytest.mark.parametrize("bad", [pd.Series([.2, np.nan], index=[2, 1]), pd.Series([.2, .3]), pd.Series([np.inf, np.nan])])
def test_replay_validates_mask_and_order_before_execution(tmp_path, bad):
    tape = SimpleNamespace(sessions=pd.bdate_range("2024-01-01", periods=4))
    state = {ev.TRAIN: (tape, pd.Series([.2, np.nan]), {})}
    worker = None, state, {"selected": {"portfolio": asdict(ex.Strategy())}}, tmp_path
    with pytest.raises(ValueError, match="错位"):
        ev.replay_one(worker, ev.TRAIN, bad, "rank5", 0, "double")


def test_search_uses_first_fold_only_and_replay_persists_second_fold_with_true_next_open(tmp_path, monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=44)
    frame = _experts(len(dates))
    frame["close"] = 10 + np.sin(np.arange(len(frame))) * .05
    frame["fold"] = np.where(frame.date.lt(dates[22]), ev.TRAIN, ev.VALID)
    params = ex.Strategy(top_n=2, rebalance_days=2, max_weight=.22, selection_mode="cross_sectional_rank",
                         min_score=None)
    sources = {}
    for fold, data in frame.groupby("fold"):
        tape = data.assign(trade_open=10., trade_close=data.close, has_trade_price=True, volume=5_000_000.,
                           amount=50_000_000., board="sh_main", industry="C01", signal_eligible=True,
                           delist_date=pd.NaT, suspended=False)
        sessions = pd.DatetimeIndex(tape.date.unique())
        sources[fold] = (SimpleNamespace(sessions=sessions, frame=tape,
                                         benchmark=pd.Series(0., index=sessions), status=None, roster=None,
                                         regime=pd.Series("flat", index=sessions)), data.knn.copy(), {})
    replay = SimpleNamespace(run_id="test", cash=1_000_000., cost=ex.StudyCostModel(), evidence=None)
    worker = replay, sources, dict(selected=dict(portfolio=asdict(params))), tmp_path
    signals = {key: {k: data[1].copy() for k, data in sources.items()} for key in [*ev.DOMAIN["model"], "tcn14"]}
    anchors = []
    monkeypatch.setattr(ev.flexible_study, "_anchor", lambda rec, fold, result: anchors.append(fold))
    (tmp_path / "signals").mkdir()
    result = ev.evaluate(worker, frame, signals, lambda _: None)
    assert anchors == [ev.TRAIN, ev.VALID]
    assert (result["start"], result["end"]) == (str(dates[22].date()), str(dates[-1].date()))
    assert result["paths"] < len(ev.LABELS)
    profiles = {p["id"]: p for p in result["profiles"]}
    assert profiles["rank14"]["same_as"] == "A0" and not profiles["rank14"]["qualified"]
    search = json.loads((tmp_path / "reports" / "ml_search.json").read_text("utf-8"))
    assert all(row["metrics"]["fold"] == ev.TRAIN for row in search["trials"])
    ledgers = json.loads((tmp_path / "reports" / "ml_ledgers.json").read_text("utf-8"))["runs"]
    assert len(ledgers) == len(ev.LABELS) * 3
    assert all(row["fold"] == ev.VALID for row in ledgers)
    for row in ledgers:
        assert all((tmp_path / file).is_file() for file in row["files"])
    orders = pd.read_parquet(tmp_path / "backtests" / ev.VALID / "evolution_risk_00_double" / "orders.parquet")
    assert len(orders) and (pd.to_datetime(orders.signal_date) + pd.offsets.BDay() == pd.to_datetime(orders.date)).all()
