"""Audit the V3 workbench joins, clock boundaries and native receipt binding."""

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import v3_http as http
from my_strategy.research_workbench import v3_stock as stock

SYMBOL = "000001.SZ"
DAY = "2026-12-28"
ARM = "V3-14"
REPORT = {"date": DAY, "production": {"arm": ARM}, "run_id": "current"}


def test_defaults_follow_production():
    assert stock.window(REPORT, {"stock": SYMBOL}) == (
        SYMBOL,
        stock.native.data.DEV_START,
        DAY,
        ARM,
        "double",
        0,
    )


@pytest.mark.parametrize(
    "change",
    [
        {"end": "2026-12-29"},
        {"start": "2026-02-30"},
        {"start": "2020-06-01"},
        {"start": "2026-12-25", "end": "2026-12-01"},
        {"arm": "v2"},
        {"cost": "free"},
        {"offset": "500"},
    ],
)
def test_invalid_window(change):
    with pytest.raises(ValueError):
        stock.window(REPORT, {"stock": SYMBOL, **change})


def test_receipt_binding(monkeypatch):
    monkeypatch.setattr(http, "_current", lambda: (REPORT, None))
    with pytest.raises(ValueError, match="日结版本"):
        http._post("/api/v3/stock-replay", {"run": "previous"})
    with pytest.raises(ValueError, match="个股研究参数"):
        http._get("/api/v3/stock", {"stock": SYMBOL, "path": "x"})
    with pytest.raises(ValueError, match="最多"):
        stock.search(REPORT, " ")


def test_roster_excludes_non_native_names(tmp_path, monkeypatch):
    snapshot = {"run_id": "r", "policy": "p", "files": {"roster": "expected"}}
    monkeypatch.setattr(stock.rt, "folder", lambda _: tmp_path)
    monkeypatch.setattr(stock.latent_api, "_read", lambda _: snapshot)
    monkeypatch.setattr(stock.rt, "checksum", lambda _: "expected")
    monkeypatch.setattr(
        stock.stock_chart_api,
        "_securities",
        lambda: [{"symbol": SYMBOL, "name": "银行一"}, {"symbol": "000002.SZ", "name": "银行二"}],
    )
    path = tmp_path / stock.native.FILES["roster"]
    path.parent.mkdir(exist_ok=True, parents=True)
    pd.DataFrame({"stock": [SYMBOL]}).to_parquet(path, index=False)
    report = {"native_run": "r", "native_policy": "p"}
    assert stock.search(report, "银行") == {"symbols": [{"symbol": SYMBOL, "name": "银行一"}]}
    snapshot["files"]["roster"] = "different"
    with pytest.raises(ValueError, match="名单"):
        stock.search(report, "银行")


def test_entries_filter_and_t_plus_one():
    row = {"symbol": SYMBOL, "date": DAY, "signal_date": "2026-12-25"}
    account = {
        "ledger_entries": [row, {**row, "symbol": "000002.SZ"}, {**row, "date": "2026-12-29"}],
        "order_records": [{"stock": SYMBOL, "date": DAY, "signal_date": "2026-12-25"}],
    }
    trades, orders = [], []
    stock._entries(account, trades, orders, SYMBOL, DAY, DAY, "模拟", "account")
    assert len(trades) == len(orders) == 1
    assert trades[0]["date"] == DAY and orders[0]["source"] == "account"
    row["signal_date"] = DAY
    with pytest.raises(ValueError, match="信号日"):
        stock._entries(account, [], [], SYMBOL, DAY, DAY, "模拟", "account")


def test_calibration_is_strictly_prior_same_fold_and_independent_of_zoom(tmp_path):
    days = pd.bdate_range("2025-10-08", periods=10)
    paths = {key: tmp_path / (key + ".parquet") for key in ("market", "scores", "benchmark")}
    panel = pd.DataFrame({"date": days, "stock": SYMBOL})
    panel.assign(
        open=np.arange(10) + 100,
        adjusted_verified=True,
        has_trade_price=True,
        fold=[stock.engine.DEV] * 2 + [stock.engine.VALID] * 8,
    ).to_parquet(paths["market"])
    panel.assign(open=100).to_parquet(paths["benchmark"])
    panel.assign(**{ARM: [0.25] * 3 + [0.5] + [0.25] * 6}).to_parquet(paths["scores"])
    history = [{"date": str(d.date()), "score": 0.25} for d in days]
    end = history[-1]["date"]
    stock._calibration(history, paths, SYMBOL, end, ARM)
    assert history[4]["calibration"][0]["n"] == 0
    assert history[5]["calibration"][0]["n"] == 1
    assert history[-1]["calibration"][0]["n"] == 4
    assert history[-1]["calibration"][1]["n"] == 1
    assert history[-1]["calibration"][2]["mean"] is None
    single = [{"date": end, "score": 0.25}]
    stock._calibration(single, paths, SYMBOL, end, ARM)
    assert single[0] == history[-1]
    with pytest.raises(ValueError, match="重复"):
        stock._calibration(single * 2, paths, SYMBOL, end, ARM)


def test_case_verification_matches_order_and_rejects_immature_outcomes():
    days = pd.bdate_range("2025-01-02", periods=24)
    n = stock.native.experts.RETRIEVED
    sample = pd.DataFrame({col: np.zeros(n) for col in stock.native.experts.CASES})
    sample = sample.assign(
        stock=SYMBOL, date=days[:n], end5=days[5 : n + 5], industry="bank", f_trend=np.arange(n) / n, y5=0.01
    )
    row = {
        "date": str(days[-1].date()),
        "industry": "bank",
        "components": {"trend": 0, "breakout": 0, "industry": 0, "liquidity": 0},
        "market": {"p_up": 0, "p_down": 0},
        "risk": 0,
        "rag_case_ids": [d.strftime("%Y%m%d") + "/" + SYMBOL for d in days[:3]],
        "rag_neighbors": n,
        "rag_latest_label_end": str(days[n + 4].date()),
        "rag_mean_similarity": np.exp(-np.arange(n) / n).mean(),
        "win_5": 1,
        "rag_q10": 0.01,
        "rag_q90": 0.01,
    }
    benchmark = pd.Series(100.0, index=days)
    stock._cases([row], sample, benchmark)
    assert len(row["cases"]) == 12 and row["cases"][0]["absolute"] == pytest.approx(0.01)
    with pytest.raises(ValueError, match="检索证据"):
        stock._cases([{**row, "rag_case_ids": row["rag_case_ids"][::-1]}], sample, benchmark)
    sample.loc[n - 1, "end5"] = days[-1]
    with pytest.raises(ValueError, match="尚未成熟"):
        stock._cases([row], sample, benchmark)
