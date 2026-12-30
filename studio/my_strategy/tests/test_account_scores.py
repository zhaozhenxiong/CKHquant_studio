"""The account view is bound to a single daily ledger, independently of V2 research."""

from urllib.parse import urlencode

import pandas as pd
import pytest

from my_strategy.research_workbench import daily_report, score_context, score_snapshot, stock_score_sources


DAY, PREVIOUS, STOCK = "2026-12-24", "2026-12-23", "000679.SZ"
BASE = dict(symbol=STOCK, start=PREVIOUS, date=DAY)
PIN = dict(report_run="old", report_date=DAY, report_account="production")


@pytest.fixture
def ledger(monkeypatch):
    row = dict(stock=STOCK, score=.9754, rank=2)
    account = dict(status="ready", cost="double", as_of=DAY, arm="candidate", label="winning",
                   ledger_run_id="ledger", package_id="package", model_id="model",
                   watchlist=[row.copy()], positions=[], plan={"rebalance_due": False, "items": []},
                   history=[{"date": PREVIOUS}, {"date": DAY}])
    report = dict(date=DAY, run_id="old", source={"ledger_run_id":"ledger"}, accounts={"production": account})
    monkeypatch.setattr(daily_report, "payload", lambda run=None: {"report": report})
    monkeypatch.setattr(daily_report, "_catalog", lambda: [dict(date=DAY, run_id="old")])
    monkeypatch.setattr(daily_report.data_update, "latest_complete_session", lambda: DAY)
    monkeypatch.setattr(daily_report.data_update, "trading_sessions", lambda: pd.bdate_range("2026-12-18", DAY))
    def configured(symbol, start, end, run, arm, cost, fold):
        assert (symbol, run, arm, cost) == (STOCK, "ledger", "candidate", "double")
        frame = pd.DataFrame([dict(date=pd.Timestamp(DAY), **row, eligible=3767)])
        return frame, dict(run_id=run, account=arm, source_end=DAY, package_id="package", cost=cost, model_id="model")
    monkeypatch.setattr(stock_score_sources, "_configured", configured)
    snapshot = dict(pool_size=3767, date=DAY, model_id="model", ledger_run_id="ledger",
                    package_id="package", arm="candidate", rows={STOCK:dict(row, previous_rank=241, rank_change=239)})
    monkeypatch.setattr(score_snapshot, "for_account", lambda *args: snapshot)
    return account, snapshot


@pytest.mark.parametrize("pin", [{}, PIN])
def test_same_account_history_and_market_close(ledger, pin):
    view = score_context.account_scores(urlencode({**BASE, **pin}))
    assert view["status"] == "ready" and view["report_run"] == "old"
    assert view["model_id"] == "model" and view["package_id"] == "package"
    gap, today = view["history"]
    assert gap["score"] is None and gap["date"] == PREVIOUS
    assert today["score"] == .9754 and today["rank"] == 2 and today["eligible"] == 3767
    assert today["rank_change"] == 239 and today["holding_shares"] == 0
    assert today["rebalance_target"] is False


@pytest.mark.parametrize("changes", [dict(report_run="unrelated"), dict(report_account="research_best"),
                                       dict(report_date="2026-12-25")])
def test_no_alias_or_date_fallback(ledger, changes):
    out = score_context.account_scores(urlencode({**BASE, **PIN, **changes}))
    assert out["status"] == "unavailable" and not out["history"]


@pytest.mark.parametrize("bad", ["&report_run=old", "&source=v2", "&symbol=002436.SZ", "&date=2026-12-25"])
def test_invalid_query_has_no_effect(ledger, bad):
    with pytest.raises(ValueError):
        score_context.account_scores(urlencode(BASE)+bad)


@pytest.mark.parametrize("field", ["score", "rank", "model_id", "pool_size", "watch", "package_id", "arm",
                                   "ledger_run_id", "date"])
def test_mismatch_blocks_account_only(ledger, field):
    account, snapshot = ledger
    if field == "watch":
        account["watchlist"][0]["score"] = .5852
    elif field in ("rank","score"):
        snapshot["rows"][STOCK][field] = 1100 if field == "rank" else .5852
    else:
        snapshot[field] = 92
    out = score_context.account_scores(urlencode({**BASE, **PIN}))
    assert out["status"] == "unavailable" and not out["history"]


@pytest.mark.parametrize("fields", [dict(start="2026-12-25"), dict(date="2026-12-32"), dict(symbol="000679"),
                                    dict(report_date="bad"), dict(report_run="../old")])
def test_reject_invalid_account_input(ledger, fields):
    with pytest.raises(ValueError):
        score_context.account_scores(urlencode({**BASE, **PIN, **fields}))


def test_exact_historical_report_required(ledger, monkeypatch):
    monkeypatch.setattr(daily_report.data_update, "latest_complete_session", lambda: "2026-12-25")
    assert score_context.account_scores(urlencode(BASE))["report_run"] == "old"
    monkeypatch.setattr(daily_report, "_catalog", lambda: [dict(date=PREVIOUS, run_id="old")])
    assert score_context.account_scores(urlencode(BASE))["status"] == "unavailable"


@pytest.mark.parametrize("aggregate", ["ready", "partial"])
def test_pending_close_retains_verified_prefix_only(ledger, monkeypatch, aggregate):
    today = "2026-12-25"
    frozen = daily_report.payload()
    history = [{"date": DAY, "run_id": "old", "status": aggregate}]
    pending = dict(status="unavailable", target_date=today, report=None, history=history)
    monkeypatch.setattr(daily_report, "payload", lambda run=None: frozen if run == "old" else pending)
    monkeypatch.setattr(daily_report.data_update, "latest_complete_session", lambda: today)
    monkeypatch.setattr(daily_report.data_update, "trading_sessions", lambda: pd.bdate_range(PREVIOUS, today))
    query = urlencode({**BASE, "date": today})
    view = score_context.account_scores(query)
    assert view["history"][-1]["date"] == view["report_date"] == DAY
    assert view["requested_end"] == today and view["pending_dates"] == [today]
    account = frozen["report"]["accounts"]["production"]
    account["status"] = "blocked"
    assert score_context.account_scores(query)["history"] == []
    account["status"] = "ready"
    assert score_context.account_scores(urlencode({**BASE, "date": today, "start": today}))["history"] == []
    pending["status"] = "blocked"
    assert score_context.account_scores(query)["status"] == "unavailable"
    pending["status"] = "unavailable"
    history.insert(0, dict(date=today, run_id="broken", status="failed"))
    assert score_context.account_scores(query)["history"] == []


def test_handover_compares_exact_prior_report_without_mutating_replay(ledger, monkeypatch):
    account, snapshot = ledger
    account["continuation"] = {"anchor": DAY}
    report = daily_report.payload()["report"]
    report["source"].update(prior_day=PREVIOUS, prior_run_id="previous")
    prior = dict(report, date=PREVIOUS, run_id="previous",
                 accounts={"production": dict(account, as_of=PREVIOUS, model_id="original")})
    monkeypatch.setattr(daily_report, "payload", lambda run: {"report": prior if run == "previous" else report})
    monkeypatch.setattr(score_snapshot, "for_account", lambda acc, day, symbols: snapshot if day == DAY else
                        dict(snapshot, date=PREVIOUS, model_id="original", rows={STOCK: dict(score=.99, rank=1)}))
    row = score_context.account_scores(urlencode(BASE))["history"][-1]
    assert row["rank_change"] == 239 and row["published_comparison"]["rank_change"] == -1
    prior["run_id"] = "wrong"
    assert score_context.account_scores(urlencode(BASE))["history"][-1]["published_comparison"] is None


@pytest.mark.parametrize("first_day,adjacent", [("2026-12-21", True), ("2026-12-18", False)])
def test_earlier_days_never_inherit_close_or_cross_folds(ledger, monkeypatch, first_day, adjacent):
    account, _ = ledger
    days = [first_day, "2026-12-22", PREVIOUS]
    account["continuation"] = dict(anchor="2026-12-22")
    account["history"] = [dict(date=d) for d in days + [DAY]]
    original = stock_score_sources._configured

    def earlier(*args):
        _, meta = original(*args)
        return pd.DataFrame([dict(date=pd.Timestamp(day), stock=STOCK, score=i/10, rank=10-i,
                                  eligible=50, fold="a" if i < 2 else "b") for i, day in enumerate(days)]), meta

    monkeypatch.setattr(stock_score_sources, "_configured", earlier)
    result = score_context.account_scores(urlencode({**BASE, **PIN, "start": days[0], "date": PREVIOUS}))
    first, second, third = result["history"]
    assert "rank_change" not in first and "rank_change" not in third
    assert result["handover_date"] == "2026-12-22"
    if adjacent:
        assert second["rank_change"] == 1 and second["score_change"] == .1
    else:
        assert "rank_change" not in second and second["comparison_reason"] == "前日账本缺失"
    assert all("holding_shares" not in r and "rebalance_target" not in r for r in result["history"])
