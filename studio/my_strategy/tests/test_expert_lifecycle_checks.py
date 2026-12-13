from dataclasses import asdict

import pandas as pd
import pytest

from my_strategy.latent_quant.execution import Strategy
from my_strategy.research_workbench import expert_lifecycle_checks as checks
from my_strategy.tests.test_research_workbench_expert_decision_evidence import _run


def test_signal_constraints_allow_later_marked_weight_drift():
    result = _run((.02, .03))
    policy = Strategy(top_n=2, max_weight=.4, cash_buffer=.1)
    assert checks.risk_constraints(result, policy)["verified"]
    result["positions"]["mark_price"] *= 10
    result["positions"]["market_value"] *= 10
    assert checks.risk_constraints(result, policy)["verified"]


def test_actual_industry_targets_and_fill_cash_are_checked():
    result = _run((.02, .03))
    policy = Strategy(top_n=2, max_weight=.4, cash_buffer=.1)
    result["decision_candidates"]["industry"] = "same-industry"
    with pytest.raises(ValueError, match="行业权重"):
        checks.risk_constraints(result, policy)
    result = _run((.02, .03))
    result["trades"]["cash_after"] = 0.
    with pytest.raises(ValueError, match="现金缓冲"):
        checks.risk_constraints(result, policy)


def test_missing_development_files_never_become_verified(tmp_path):
    candidate = {"entrypoint": "single", "development_artifacts": []}
    assert checks.development_checks(tmp_path, candidate, {"comparison_cost": "double"}) == {
        "risk_constraints": False, "decision_reconciled": False,
    }


def test_development_checks_read_all_archived_entrypoint_ledgers(tmp_path):
    from my_strategy.research_workbench import expert_full_rag_study as study
    from my_strategy.latent_quant.domestic_runner import _sha

    policy = asdict(Strategy(top_n=2, max_weight=.4, cash_buffer=.1))
    candidate = {"entrypoint": "single", "portfolio": policy, "development_artifacts": []}
    for period in study.DEVELOPMENT:
        result = _run((.02, .03))
        folder = tmp_path / "backtests" / period / "candidate-single" / "double"
        folder.mkdir(parents=True)
        for table in ("daily", "orders", "trades", "positions", *checks.decisions.TABLES):
            path = folder / f"{table}.parquet"
            result[table].to_parquet(path, index=False)
            candidate["development_artifacts"].append({"path": path.relative_to(tmp_path).as_posix(), "sha256": _sha(path)})
    assert all(checks.development_checks(tmp_path, candidate, {"comparison_cost": "double"}).values())
    first = tmp_path / candidate["development_artifacts"][0]["path"]
    first.write_bytes(b"modified")
    with pytest.raises(ValueError, match="摘要"):
        checks.development_checks(tmp_path, candidate, {"comparison_cost": "double"})


def _stranded_run():
    from my_strategy.latent_quant.execution import simulate
    from my_strategy.latent_quant.market_evidence import MarketEvidence

    dates = pd.bdate_range("2025-01-06", periods=6)
    codes = ("600001.SH", "600002.SH")
    market = pd.DataFrame({
        "date": dates.repeat(2), "stock": list(codes) * len(dates),
        "trade_open": 10.0, "trade_close": 10.0, "has_trade_price": True,
        "volume": 1_000_000, "amount": 10_000_000, "board": "sh_main",
        "industry": ["bank", "software"] * len(dates),
    })
    active = market["stock"].eq(codes[0]) & market["date"].lt(dates[2])
    market["signal_eligible"] = active | market["stock"].eq(codes[1])
    scores = active.astype(float).add(0.5)
    roster = pd.DataFrame({"delist_date": [dates[2], pd.NaT]}, index=codes)
    policy = Strategy(top_n=1, rebalance_days=1, max_weight=.3, max_industry_weight=.4, cash_buffer=.1)
    result = simulate(market, scores, dates, pd.Series(0.0, index=dates), run_id="stranded-risk-check",
                      strategy=policy, initial_cash=100_000, roster=roster, market_evidence=MarketEvidence({}, {}))
    return result, policy


def test_real_detachment_releases_a_slot_without_removing_the_asset():
    result, policy = _stranded_run()
    proof = checks.risk_constraints(result, policy)["detached_positions"]
    assert result["positions"].groupby("date")["stock"].nunique().max() == 2
    assert proof["max_active_listed"] == 1
    assert proof["count_at_end"] == 1
    assert proof["marked_value_at_end"] == result["daily"]["stranded_delisted_value"].iloc[-1] > 0
    assert proof["transitions"] == [{"stock": "600001.SH", "detached_on": "2025-01-08", "source": "listing_history"}]


@pytest.mark.parametrize(("column", "spoof"), [
    ("detached_on", "2025-01-09"),
    ("market_status", "suspended"),
    ("market_status_source", ""),
    ("mark_date", "2025-01-08"),
    ("listed_market_value", 500.),
    ("shares", 1),
])
def test_fake_detachment_still_fails_risk(column, spoof):
    result, policy = _stranded_run()
    positions = result["positions"]
    positions.loc[positions["position_state"].eq("stranded_delisted"), column] = spoof
    with pytest.raises(ValueError, match="退市挂账"):
        checks.risk_constraints(result, policy)


def test_actual_active_excess_still_fails_with_stranded_assets():
    result, policy = _stranded_run()
    positions = result["positions"]
    active = positions.loc[positions["position_state"].eq("listed")].iloc[[-1]].assign(stock="600003.SH")
    result["positions"] = pd.concat([positions, active], ignore_index=True)
    with pytest.raises(ValueError, match="在市持股数量超过"):
        checks.risk_constraints(result, policy)


def test_missing_stranded_positions_do_not_silently_remove_equity():
    result, policy = _stranded_run()
    result["positions"] = result["positions"].loc[lambda rows: rows["position_state"].eq("listed")]
    with pytest.raises(ValueError, match="退市挂账日数量"):
        checks.risk_constraints(result, policy)
