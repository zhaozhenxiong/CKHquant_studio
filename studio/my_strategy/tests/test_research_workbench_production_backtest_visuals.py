import json
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest

from my_strategy.research_workbench import expert_replay, production_backtest
from my_strategy.research_workbench import production_backtest_run as configured
from my_strategy.research_workbench import production_backtest_visuals as visuals


RUN = "rag-visual-fixture"
MODEL = "1234567890abcdef"
START = "2026-01-05"
END = "2026-03-02"
STOCK = "000001.SZ"
FOLDS = (
    {"id": "oos_1", "start": START, "end": START, "sessions": 1},
    {"id": "oos_2", "start": END, "end": END, "sessions": 1},
)


def _tables(day, account):
    buy = {"date": day, "signal_date": "2026-01-04", "stock": STOCK, "side": "BUY", "status": "filled",
           "reason": None, "market_status": "tradable", "requested_shares": 100, "filled_shares": 100,
           "execution_price": 10.}
    reject = {**buy, "stock": "000002.SZ", "status": "rejected", "filled_shares": 0,
              "reason": "suspended", "execution_price": float("nan")}
    fill = {"date": day, "signal_date": buy["signal_date"], "symbol": STOCK, "action": "BUY", "price": 10.,
            "shares": 100, "fee": 1.3, "cash_flow": -1001.3, "cash_after": 8988.7}
    return {
        "daily": pd.DataFrame([{"date": day, "equity": 9988.7, "cash": 8988.7, "fees": 1.3,
                                "market_value": 1000., "net_return": -.00113, "stale_positions": 0}]),
        "orders": pd.DataFrame([buy, reject] if account != "watchlist" else [reject]),
        "trades": pd.DataFrame([fill]) if account != "watchlist" else pd.DataFrame([fill]).iloc[:0],
        "positions": pd.DataFrame({"date": [day] * 60, "stock": [STOCK] * 60, "shares": [100] * 60,
                                   "mark_price": [10.] * 60, "mark_date": [day] * 60,
                                   "market_value": [1000.] * 60, "position_state": ["listed"] * 60}),
    }


def _write(root, relative, frame):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.assign(run_id=RUN).to_parquet(path, index=False)
    return expert_replay._sha(path)


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(configured.latent_api, "RUNS", tmp_path)
    root = tmp_path / RUN
    metrics = {account: {} for account in ("candidate", "baseline", "watchlist")}
    artifacts = []
    for fold in FOLDS:
        name = fold["id"]
        for account in metrics:
            for table, frame in _tables(fold["start"], account).items():
                digest = _write(root, f"backtests/{name}/{account}/{table}.parquet", frame)
                artifacts.append({"fold": name, "arm": account, "table": table, "sha256": digest})
    report = root / configured.REPORT
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"kind": "configured_rag", "run_id": RUN, "model_id": MODEL, "cost": "double",
                                  "folds": FOLDS, "metrics": metrics, "downloads": artifacts}), encoding="utf-8")
    (root / "status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    return visuals.open_run(RUN)


def test_configured_ledger_paginates_and_combines_account_date_month_symbol_filters(run):
    positions = visuals.ledger(run, f"account=baseline&table=positions&date={END}&month=2026-03&symbol=000001&page=2")
    assert positions["context"] == {"run_id": RUN, "model_id": MODEL, "cost": "double", "source_type": "run"}
    assert [account["id"] for account in positions["accounts"]] == ["candidate", "baseline", "watchlist"]
    assert positions["months"] == ["2026-01", "2026-02", "2026-03"]
    assert positions["filtered"] == {"page": 2, "pages": 2, "total": 60, "page_size": 50}
    assert len(positions["rows"]) == 10
    assert all(row["date"] == END and row["stock"] == STOCK and row["fold"] == "oos_2" for row in positions["rows"])
    downloads = {fold: parse_qs(urlsplit(href).query) for fold, href in positions["downloads"].items()}
    assert downloads == {fold["id"]: {"fold": [fold["id"]], "arm": ["baseline"], "table": ["positions"]} for fold in FOLDS}
    empty = visuals.ledger(run, "table=orders&symbol=000001.SH&page=999999")
    assert empty["rows"] == [] and empty["filtered"]["page"] == 1


def test_activity_and_order_data_come_from_saved_tables_without_synthesized_fees(run):
    candidate = visuals.activity(run, "symbol=000001&status=filled&month=2026-03")
    assert candidate["summary"]["sessions"] == candidate["summary"]["trades"] == 2
    assert candidate["summary"]["orders"] == 4
    assert candidate["months"][1]["sessions"] == 0
    assert candidate["months"][2]["fees"] == 1.3
    entry, = candidate["entries"]
    assert (entry["symbol"], entry["action"], entry["fee"]) == (STOCK, "BUY", 1.3)
    assert candidate["evidence"] == {"basis": "saved_ledger"}

    unfilled = visuals.activity(run, "account=watchlist&status=rejected&after_last=1")
    assert unfilled["summary"]["trades"] == 0 and unfilled["summary"]["last_trade_date"] is None
    assert unfilled["filtered"]["total"] == 2
    assert all(entry["fee"] is None and entry["action"] is None and entry["price"] is None for entry in unfilled["entries"])
    orders = visuals.ledger(run, "account=watchlist&table=orders")
    assert all(row["execution_price"] is None for row in orders["rows"])
    json.dumps(orders, allow_nan=False)


@pytest.mark.parametrize("query", [
    "account=all", "account=&account=candidate", "table=report", "page=0", "date=20260302",
    "month=2026-00", "symbol=000001.SZ&table=daily", "symbol=000001.HK&table=trades", "path=../../../",
])
def test_bad_ledger_queries_fail_closed(run, query):
    with pytest.raises(visuals.RouteError) as error:
        visuals.ledger(run, query)
    assert error.value.status == 400


def test_only_reads_required_folds_and_refuses_mismatched_hash(run):
    path = run.folder / "backtests/oos_1/candidate/daily.parquet"
    path.write_bytes(b"modified")
    assert run.read("candidate", "daily", final_fold=True)["date"].tolist() == [END]
    with pytest.raises(ValueError, match="摘要"):
        run.read("candidate", "daily")


def test_pinned_archive_keeps_exact_cost_and_rejects_absent_account(tmp_path, monkeypatch):
    report = {"run_id": RUN, "model_id": MODEL, "folds": FOLDS, "policy_id": "D10"}
    archive = production_backtest.Archive(tmp_path, report, {"artifacts": []}, full=False)
    for cost in ("normal", "double"):
        for fold in FOLDS:
            relative = archive.ledger_path(cost, fold["id"], "candidate", "daily")
            data = _tables(fold["start"], "candidate")["daily"].assign(fees=4. if cost == "double" else 2.)
            digest = _write(tmp_path, relative, data)
            archive.report["artifacts"].append({"path": relative, "sha256": digest})
    monkeypatch.setattr(production_backtest, "_pinned", lambda model_id, registry: archive)
    source = visuals.open_archive(MODEL, "double")
    result = visuals.ledger(source)
    assert result["context"] == {"run_id": RUN, "model_id": MODEL, "cost": "double", "source_type": "archive"}
    assert [row["fees"] for row in result["rows"]] == [4., 4.]
    href = result["downloads"]["oos_1"]
    assert urlsplit(href).path == "/api/expert/backtest-archive/download"
    assert parse_qs(urlsplit(href).query)["cost"] == ["double"]
    assert parse_qs(urlsplit(href).query)["model_id"] == [MODEL]
    with pytest.raises(visuals.RouteError) as absent:
        visuals.ledger(source, "account=watchlist")
    assert absent.value.status == 404
    with pytest.raises(visuals.RouteError) as missing:
        visuals.ledger(source, "table=positions")
    assert missing.value.status == 409
