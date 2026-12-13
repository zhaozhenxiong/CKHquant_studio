"""Time alignment, attribution and capital conservation of the V2 stability replay."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.latent_quant.execution import Strategy, StudyCostModel
from my_strategy.research_workbench import v2_stability as v2


def test_anchor_is_invariant_to_view_and_rejects_missing_sessions():
    days = pd.bdate_range("2026-03-02", periods=37)
    for i in range(12):
        complete = v2.anchored_signals(days, days, 12, i)
        assert complete.tolist() == days[i:-1:12].tolist()
        clipped = v2.anchored_signals(days, days[4:33], 12, i)
        assert clipped.equals(complete.intersection(days[4:32]))
    assert days[-1] not in v2.anchored_signals(days, days, 12, 0)
    with pytest.raises(ValueError, match="连续"):
        v2.anchored_signals(days, days.delete(12), 12, 0)
    with pytest.raises(ValueError, match="偏移"):
        v2.anchored_signals(days, days, 12, 12)


def test_grid_deduplicates_equivalent_caps_and_respects_budget():
    grid = v2.portfolio_grid()
    assert len({(r["top_n"], r["rebalance_days"], r["cash_buffer"], r["max_industry_weight"])
                for r in grid}) == len(grid)
    for row in grid:
        assert (1 - row["cash_buffer"]) / row["top_n"] <= min(row["max_weight"], row["max_industry_weight"]) + 1e-12
    assert {r["rebalance_days"] for r in grid} == set(v2.GRID["rebalance_days"])


def test_distribution_counts_strict_beats_and_reports_population_sigma():
    data = [{"net_return": r, "excess_return": r - .01} for r in [-.04, .01, .05, .10]]
    stats = v2.distribution(data)
    assert stats == pytest.approx({"worst": -.04, "best": .10, "mean": .03, "median": .03,
                                  "std": np.std([-.04, .01, .05, .10]), "beat_rate": .5})
    with pytest.raises(ValueError):
        v2.distribution(data + [{"net_return": float("nan")}])
    with pytest.raises(ValueError):
        v2.distribution([])


def test_shifted_broker_and_three_sleeves_reconcile_same_cash_and_schedule(tmp_path):
    calendar = pd.bdate_range("2026-03-02", periods=10)
    # Start the visible account one session after phase zero.
    days = calendar[1:]
    stocks = ["600001.SH", "600002.SH"]
    frame = pd.DataFrame([
        {"date": day, "stock": stock, "trade_open": 10., "trade_close": 10., "has_trade_price": True,
         "signal_eligible": True, "amount": 1e8, "board": "sh_main", "industry": "C1", "prev_trade_close": 10.}
        for day in days for stock in stocks])
    scores = pd.Series([score for i in range(len(days)) for score in ([1., 2.] if i % 2 else [2., 1.])])
    data = SimpleNamespace(frame=frame, benchmark_returns=pd.Series(.01, index=days), roster=None, market_status=None)
    archive = SimpleNamespace(report={"expense_model": asdict(StudyCostModel()), "costs": {"normal": 1., "double": 2.}})
    cash = 100_000.
    settings = {"initial_cash": cash, "cost": "normal", "commission_bps": 3., "slippage_bps": 5.}
    strategy = asdict(Strategy(top_n=1, rebalance_days=3, max_board_weight=1., max_industry_weight=1.,
                               selection_mode="cross_sectional_rank", min_score=None))
    report = {"period": 3, "portfolios": {"candidate": strategy, "baseline": strategy},
              "sleeve_offsets": [0, 1, 2], "retain_rank": 2, "costs": {}}

    def subdir(*parts):
        folder = tmp_path.joinpath(*parts)
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    context = SimpleNamespace(run_id="unit", subdir=subdir, run_dir=lambda: tmp_path)
    subdir("reports")
    v2._execute(context, report, {"settings": settings}, archive, calendar, days, data,
                {"baseline": scores, "candidate": scores}, v2.replay.load_market_evidence())
    for cost in ("normal", "double"):
        view = report["costs"][cost]
        assert view["benchmark_return"] == pytest.approx(1.01 ** (len(days) - 1) - 1)
        assert view["offsets"][0]["net_return"] == view["baseline"]["net_return"]
        assert view["offsets"][0]["curve"][:3] == [1., 1., 1.]
        assert view["offsets"][0]["first_signal"] == "2026-03-05"
        assert view["offsets"][1]["first_signal"] == "2026-03-03"
        assert view["buffered"]["turnover"] < view["offsets"][0]["turnover"]
        staggered = view["staggered"]
        assert sum(s["initial_cash"] for s in staggered["sleeves"]) == pytest.approx(cash)
        expected = sum(s["initial_cash"] * np.array(s["curve"]) for s in staggered["sleeves"])
        np.testing.assert_allclose(expected / cash, staggered["curve"])
        assert all(staggered["verification"].values())
        merged = pd.read_parquet(tmp_path / "backtests" / f"{cost}_staggered" / "trades.parquet")
        assert len(merged) == sum(s["trades"] for s in staggered["sleeves"]) > 0
        assert merged.fee.sum() == pytest.approx(staggered["fees"])
        assert merged.sleeve.nunique() == 3
        assert set(merged["date"]) <= set(days[1:].strftime("%Y-%m-%d"))
    assert report["costs"]["double"]["baseline"]["fees"] > report["costs"]["normal"]["baseline"]["fees"]
