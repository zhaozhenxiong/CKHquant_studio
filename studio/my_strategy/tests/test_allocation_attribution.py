import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import allocation_attribution as attr


def test_open_returns_use_strict_calendar_with_gaps_and_no_cross_fold_labels():
    dates = pd.date_range("2026-01-05", periods=8, freq="B")
    base = pd.DataFrame({"stock": "X", "date": dates})
    benchmark = pd.DataFrame({"open": 100., "fold": ["a"] * 4 + ["b"] * 4}, index=dates)
    prices = pd.Series([30., 10., 12., np.nan, 17., 30., 45., 90.],
                       index=pd.MultiIndex.from_frame(base[["date", "stock"]]))
    result = attr._horizon(base, benchmark, prices, 1)
    np.testing.assert_allclose(result, [.2, np.nan, np.nan, np.nan, .5, 1, np.nan, np.nan], equal_nan=True)
    with pytest.raises(ValueError):
        attr._horizon(base, benchmark, prices, 0)


def test_check_frozen_target_and_maturity_against_price_window():
    dates = pd.date_range("2025-06-03", periods=7, freq="B")
    benchmark = pd.DataFrame({"open": 100., "fold": "a"}, index=dates)
    benchmark.loc[dates[-1], "open"] = 120.
    base = pd.DataFrame({"date": dates, "stock": "Y", "target": [.3] + [np.nan] * 6,
                         "label_end": [dates[-1]] + [pd.NaT] * 6})
    prices = pd.Series([20., 10., 0., 0., 0., 0., 15.], index=pd.MultiIndex.from_frame(base[["date", "stock"]]))
    assert attr._horizon(base, benchmark, prices, 5).iloc[0] == pytest.approx(.3)
    base.loc[0, "label_end"] = dates[-2]
    with pytest.raises(ValueError, match="5 日"):
        attr._horizon(base, benchmark, prices, 5)


def test_decay_ranks_before_checking_future_quotes():
    dates = pd.date_range("2025-03-03", periods=3, freq="B")
    rows = pd.DataFrame({"date": dates.repeat(6), "stock": list("ABCDEF") * 3,
                         "regime": [1., .9, .8, .7, .6, .5] * 3, "state": "上涨·常态"})
    target = pd.Series([np.nan, 4., 3., 2., 1., 0.] + [np.nan] * 12)
    benchmark = pd.DataFrame({"fold": "a"}, index=dates)
    row, = attr._decay(rows, benchmark, {1: target})
    assert row["rank_ic"] == pytest.approx(1.)
    assert row["rank_stability"] == pytest.approx(1.)
    assert row["ic_days"] == 1 and row["icir"] is None
    winners = row["top"][0]
    assert winners["n"] == 5 and winners["count"] == 4 and winners["missing"] == 11
    assert winners["excess"] == pytest.approx(.5)


def test_reconcile_overhang_blocked_orders_and_costs_once():
    table = pd.DataFrame({"status": ["filled", "partial", "rejected", "filled", None],
                          "start_shares": [2, 0, 0, 0, 1], "start_value": [100., 0., 0., 0., 5.],
                          "target_weight": [0., .1, .2, .2, 0.], "reference_return": [0., .1, .3, np.nan, np.nan],
                          "pnl": [7., 2., 0., -4., 3.], "fee": [1., 1., np.nan, 1., np.nan],
                          "modeled_slippage_paid": [2., 2., np.nan, 2., np.nan]})
    breakdown = attr._execution(table, pd.Series([55., 50., 50., 30., np.nan]), 1000.)
    assert breakdown == pytest.approx({"overnight": .01, "rejected": -.06, "partial": -.005,
                                      "unpriced": .002, "residual": 0.})
    assert sum(breakdown.values()) == pytest.approx((table.pnl.sum() + 9 - 70) / 1000.)


def test_comparison_counts_actual_replacements_and_detects_reweighting():
    def point(end, *weights):
        return {"end_date": end, "targets": [{"stock": s, "weight": w} for s, w in weights]}

    first = {"a": point("b", ("x", .1)), "b": point("c", ("x", .2))}
    second = {"a": point("b", ("x", .15)), "b": point("c", ("y", .2))}
    paired = attr._paired(first, second)
    assert paired["changed_count"] == 2 and paired["replaced_slots"] == 1
    assert paired["periods"][1]["added"] == ["y"] and paired["periods"][1]["removed"] == ["x"]
    second["b"]["end_date"] = "next_fold"
    with pytest.raises(ValueError):
        attr._paired(first, second)


def test_reject_another_window_before_opening_holdout(monkeypatch, tmp_path):
    monkeypatch.setattr(attr.latent_api, "_run_folder", lambda run: tmp_path)
    attr.write_json(tmp_path / "status.json", {"status": "completed"})
    attr.write_json(tmp_path / "metadata.json", {"task": "trend-development",
                                                "config": {"periods": [*attr.study.DEV, "oos_3"]}})
    with pytest.raises(ValueError, match="开发"):
        attr._source("holdout")


def test_tampered_artifact_rejected_before_loading_scores(monkeypatch, tmp_path):
    monkeypatch.setattr(attr.latent_api, "_run_folder", lambda run: tmp_path)
    config = {"periods": list(attr.study.DEV)}
    attr.write_json(tmp_path / "metadata.json", {"task": "trend-development", "config": config,
                                                "config_hash": attr.stable_hash(config)})
    attr.write_json(tmp_path / "status.json", {"status": "completed", "report_sha256": "0" * 64})
    attr.write_json(tmp_path / "reports" / "summary.json", {})
    with pytest.raises(ValueError, match="校验失败"):
        attr._source("tampered")


def test_linked_components_compound_across_accounts_and_reject_non_reconciling_values():
    account = {"daily": pd.DataFrame({"market_value": [95., 90.], "equity": [100., 110.],
                                      "fees": 0., "modeled_slippage_paid": 0., "net_return": [.1, -.1]}),
               "orders": pd.DataFrame({"status": ["filled"]})}
    periods = {i: {"target_exposure": .95, "net_return": net,
                   "layers": dict.fromkeys(attr.LAYERS, 0.) | {"top": net},
                   "execution_breakdown": dict.fromkeys(attr.EXECUTION, 0.)}
               for i, net in enumerate([.1, -.1])}
    totals = attr._summarize([account], periods, [], "multi")
    assert totals["layers"]["top"] == pytest.approx(-.01)
    periods[1]["layers"]["top"] = 0.
    with pytest.raises(ValueError, match="全期净收益"):
        attr._summarize([account], periods, [], "multi")
