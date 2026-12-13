from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.latent_quant.execution import StudyCostModel
from my_strategy.research_workbench import v2_stability_grid as grid


def test_sampling_is_reproducible_stratified_and_does_not_read_any_outcomes():
    rows = grid.sample_grid(8, 42)
    assert rows == grid.sample_grid(8, 42)
    assert rows == grid.sample_grid(64, 42)[:8]
    assert len({tuple(r.values()) for r in grid.sample_grid(64, 42)}) == 64
    for key in ("top_n", "rebalance_days", "cash_buffer", "max_industry_weight"):
        assert {r[key] for r in rows} == set(grid.stability.GRID[key])
    assert rows[0]["cash_buffer"] == 0
    assert all(r["rag_weight_pct"] == 5 and r["knn_weight_pct"] == 68 for r in rows)
    for invalid in (True, 0, 65):
        with pytest.raises(ValueError, match="预算"):
            grid.sample_grid(invalid, 42)


def test_grid_rejects_holdout_and_normal_cost_before_reading_tapes():
    source = grid.DevelopmentGrid(None)
    for periods, cost in [(("oos_3",), "double"), (grid.study.DEVELOPMENT, "normal")]:
        with pytest.raises(ValueError, match="开发窗"):
            source.summary(periods, {}, cost, archive=None)


def test_requested_cash_weight_and_interval_actually_reach_broker(tmp_path):
    days = pd.bdate_range("2026-03-02", periods=7)
    frame = pd.DataFrame([{
        "date": day, "stock": "600001.SH", "trade_open": 10., "trade_close": 10.,
        "has_trade_price": True, "signal_eligible": True, "amount": 1e8, "board": "sh_main",
        "industry": "C1", "prev_trade_close": 10.,
    } for day in days])
    tape = SimpleNamespace(frame=frame, sessions=days, benchmark=pd.Series(.0, index=days),
                           roster=None, status=None)
    seen = []

    def scores(fold, knn, rag):
        seen.append((knn, rag))
        return pd.Series(1., index=frame.index)

    source = SimpleNamespace(run_id="unit-grid", tapes=lambda _: tape, scores=scores,
                             cash=100_000., cost=StudyCostModel(), evidence=None)
    runner = grid.DevelopmentGrid(source)
    params = dict(top_n=1, max_weight=1., max_industry_weight=1., knn_weight_pct=68)
    for buffer, interval, rag in [(0., 3, 0), (.70, 2, 5)]:
        result = runner.summary(grid.study.DEVELOPMENT, params | {
            "cash_buffer": buffer, "rebalance_days": interval, "rag_weight_pct": rag},
            "double", archive=(tmp_path, f"grid_{rag}"))
        assert result["portfolio"]["cash_buffer"] == buffer
        fold = result["folds"]["oos_1"]
        assert fold["max_target_exposure"] == pytest.approx(min(result["portfolio"]["max_board_weight"], 1 - buffer))
        assert fold["planned"] == len(days[:-1:interval])
        assert all(fold["verification"].values())
        assert len(result["artifacts"]) >= 8
    assert seen == [(68, 0), (68, 0), (68, 5), (68, 5)]
