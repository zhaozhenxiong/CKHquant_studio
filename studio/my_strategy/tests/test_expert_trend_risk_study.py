import pandas as pd
import pytest

from my_strategy.latent_quant.execution import Strategy, simulate
from my_strategy.latent_quant.runner import _verify_ledger
from my_strategy.research_workbench import expert_decision_evidence, expert_trend_risk_study as risk


def test_attribution_reconciles_stock_industry_value_and_exit_cash():
    days = ["2026-10-09", "2026-10-12", "2026-10-13"]
    daily = pd.DataFrame({"date": days, "cash": [900.0, 900.0, 987.0], "equity": [1000.0, 990.0, 987.0],
                          "market_value": [100.0, 90.0, 0.0], "benchmark": [1000.0, 980.0, 970.0],
                          "fees": [0.0, 0.0, 2.0], "modeled_slippage_paid": [0.0, 0.0, 1.0]})
    stock = "600000.SH"
    positions = pd.DataFrame({"date": days[:2], "stock": [stock, stock], "industry": ["J66", "J66"], "market_value": [100.0, 90.0]})
    orders = pd.DataFrame({"date": [days[2]], "stock": [stock], "filled_shares": [10], "status": ["filled"], "industry": ["J66"]})
    trades = pd.DataFrame({"date": [days[2]], "symbol": [stock], "shares": [10], "cash_flow": [87.0],
                           "fee": [2.0], "modeled_slippage_paid": [1.0]})
    result, rows, reconciled = risk._attribution({"daily": daily, "positions": positions, "orders": orders,
                                                   "trades": trades}, days[0], days[-1])
    assert rows["net_pnl"].tolist() == [-10.0, -3.0]
    assert reconciled["unexplained"].eq(0).all()
    assert result["net_pnl"] == -13.0 and result["gross_pnl_before_cost"] == -10.0
    assert result["fees"] == 2.0 and result["modeled_slippage"] == 1.0
    assert result["industries"][0]["industry_name"] == "货币金融服务"
    orders.loc[0, "filled_shares"] = 9
    with pytest.raises(ValueError, match="成交股数"):
        risk._attribution({"daily": daily, "positions": positions, "orders": orders, "trades": trades}, days[0], days[-1])


def test_close_known_exit_sells_only_held_stock_before_next_scheduled_entry():
    days = pd.bdate_range("2026-10-09", periods=5)
    stock_a, stock_b = "600000.SH", "600001.SH"
    frame = pd.MultiIndex.from_product([days, [stock_a, stock_b]], names=["date", "stock"]).to_frame(index=False)
    frame = frame.assign(trade_open=10.0, trade_close=10.0, has_trade_price=True, amount=20_000_000.0, volume=2_000_000.0,
                         board="sh_main", industry="technology", signal_eligible=True)
    scores = pd.Series([1.0, 0.0, 0.9, 1.0, 1.0, 0.9, 0.7, 1.0, 0.9, 1.0])
    directions = pd.Series(pd.NA, dtype="boolean", index=frame.index)
    directions.loc[frame["date"].eq(days[1]) & frame["stock"].eq(stock_a)] = True
    result = simulate(frame, scores, days, pd.Series(0.0, index=days), run_id="risk-test",
                      strategy=Strategy(rebalance_days=3, top_n=1), daily_exit=directions)
    orders = result["orders"]
    assert orders[["stock", "side", "signal_date", "date"]].values.tolist() == [
        [stock_a, "BUY", days[0].date().isoformat(), days[1].date().isoformat()],
        [stock_a, "SELL", days[1].date().isoformat(), days[2].date().isoformat()],
        [stock_b, "BUY", days[3].date().isoformat(), days[4].date().isoformat()],
    ]
    assert result["metrics"]["confirmed_daily_exit_fills"] == 1
    assert _verify_ledger(result, days)["next_session_verified"]
    assert expert_decision_evidence.reconcile(result)["verified"]
    with pytest.raises(ValueError, match="aligned"):
        simulate(frame, scores, days, pd.Series(0.0, index=days), run_id="risk-test",
                 daily_exit=directions.iloc[::-1])
