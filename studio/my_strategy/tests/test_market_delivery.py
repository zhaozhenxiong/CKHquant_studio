"""Production and research have separate, bounded publication checks."""
from __future__ import annotations

from copy import deepcopy
from email.message import Message
from hashlib import sha256
from io import BytesIO
import json
import time
from types import SimpleNamespace
from urllib.parse import parse_qsl

import pandas as pd
import pytest

from my_strategy.research_workbench import daily_report as daily, data_api, market_context, market_delivery, score_snapshot
from my_strategy.research_workbench import intent_store, score_health


@pytest.fixture
def close(tmp_path, monkeypatch):
    day, tomorrow = "2026-12-21", "2026-12-22"
    runs = dict(production="prod-run", research_best="research-run")
    source = dict(ledger_run_id=runs["research_best"], ledger_run_ids=runs, revision="quotes")
    report = dict(date=day, next_day=tomorrow, run_id="report-1", source=source, accounts={}, review={})
    entry = dict(date=day, run_id="report-1", status="ready")
    views, pages, calls = {}, {}, []
    stock = dict(stock="003012.SZ", score=.7, rank=1)
    folder = tmp_path / "reports" / "review"
    folder.mkdir(parents=True)
    for role, run in runs.items():
        due = role == "production"
        plan = dict(status="ready" if due else "hold", signal_date=day, execution_date=tomorrow,
                    rebalance_due=due)
        account = dict(status="ready", as_of=day, arm="candidate", cost="double", ledger_run_id=run,
                       model_id="model-"+role, package_id="pkg-"+role, lifecycle_revision=2,
                       equity=1200., cash=100., positions=[dict(stock)], watchlist=[dict(stock)], plan=plan)
        plan["items"] = [dict(stock)]
        path = folder / f"{role}.parquet"
        pd.DataFrame([dict(stock, date=pd.Timestamp(day), eligible=1)]).to_parquet(path)
        report["review"][role] = dict(evidence=dict(run_id=report["run_id"], ledger_run_id=run, date=day,
                                                   sha256=sha256(path.read_bytes()).hexdigest(), rows=1))
        report["accounts"][role] = account
        meta = dict(status="available", selection=role, account=account["arm"], run_id=run,
                    date=day, ledger_end=day, signal_date=day, score_count=1, synced=True,
                    close_run=report["run_id"], summary=dict(equity=1200., cash=100., positions=1),
                    plan=deepcopy(plan), **{k:account[k] for k in (
                        "model_id", "cost", "package_id", "lifecycle_revision")})
        views[role] = dict(date=day, market=dict(status="available", date=day, industry_date=day,
                                                revision="quotes"), strategy=meta)
        pages[role] = dict(date=day, status="available", context=deepcopy(meta), pagination=dict(total=1),
                           rows=[dict(stock, date=day, rank_from=1, rank_to=1)])

    def snapshot(account, day, symbols):
        assert symbols == [stock["stock"]]
        return dict(date=day, pool_size=1, rows={stock["stock"]: dict(stock, rank_from=1, rank_to=1)},
                    **{k: account[k] for k in ("model_id", "package_id", "ledger_run_id", "arm")})

    def context(query):
        params = dict(parse_qsl(query))
        role = params["selection"]
        pin = {"close_run": report["run_id"]} if role == "research_best" and report.get("direct") else {}
        assert params == dict(mode="latest", selection=role, **pin)
        calls.append(role)
        return views[role]

    def strategy(query, *, all_rows=False):
        params = dict(parse_qsl(query))
        role = params["selection"]
        assert params == dict(mode="latest", selection=role, close_run=report["run_id"],
                              date=day, table="candidates")
        return pages[role]

    monkeypatch.setattr(daily, "ROOT", tmp_path)
    monkeypatch.setattr(daily, "artifact_run_dir", lambda run, create: tmp_path)
    monkeypatch.setattr(score_snapshot, "for_account", snapshot)
    monkeypatch.setattr(daily, "_catalog", lambda: [entry])
    monkeypatch.setattr(daily, "_load_core", lambda value: report)
    monkeypatch.setattr(daily, "_execute", lambda retry: daily._summary(entry))
    monkeypatch.setattr(daily, "stage", lambda target: daily._summary(entry))
    monkeypatch.setattr(daily.data_update, "latest_complete_session", lambda: day)
    monkeypatch.setattr(data_api, "_target", lambda: day)
    monkeypatch.setattr(market_context, "context", context)
    monkeypatch.setattr(market_context, "strategy", strategy)
    return SimpleNamespace(report=report, views=views, pages=pages, calls=calls, entry=entry)


def _shared(close):
    accounts = close.report["accounts"]
    current = accounts["production"]
    close.report["direct"] = {"enabled": True, "state": "active"}
    source = close.report["source"]
    source.pop("ledger_run_ids")
    source["ledger_run_id"] = current["ledger_run_id"]
    accounts["research_best"].update(package_id=current["package_id"], model_id=current["model_id"],
                                     lifecycle_revision=9, ledger_run_id=current["ledger_run_id"], cash=555.)
    close.report["review"]["research_best"]["evidence"]["ledger_run_id"] = current["ledger_run_id"]
    source["versions"] = {role: {"package_id": account["package_id"], "revision": account["lifecycle_revision"]}
                          for role, account in accounts.items()}


@pytest.mark.parametrize("change", ["as_of", "ledger_run_id", "lifecycle_revision", "package_id", "model_id",
                                    "arm", "equity", "position", "trade", "plan", "rank", "score", "paused"])
def test_shared_account_is_checked_before_the_preview(close, change):
    from my_strategy.research_workbench import score_consistency
    _shared(close)
    report = close.report
    source, accounts = report["source"], report["accounts"]
    source.update(date=report["date"], next_day=report["next_day"], prior_day="2026-12-18",
                  model_id=accounts["production"]["model_id"])
    for account in accounts.values():
        account["market_value"] = account["equity"] - account["cash"]
        account["positions"][0]["market_value"] = account["market_value"]
        account["trades"] = [dict(date=source["date"], signal_date=source["prior_day"])]
    score_consistency.verify_close(source, accounts)
    live = accounts["production"]
    if change == "position":
        live["positions"][0]["market_value"] += 1
    elif change == "trade":
        live["trades"][0]["signal_date"] = source["date"]
    elif change == "plan":
        live["plan"]["execution_date"] = source["date"]
    elif change in {"score", "rank"}:
        live["watchlist"][0][change] = 2
    elif change == "paused":
        live["plan"]["status"] = "blocked"
        live["positions"][0]["rank"] = 4
    else:
        live[change] = 0 if change in {"lifecycle_revision", "equity"} else "wrong"
    with pytest.raises(score_consistency.ScoreMismatch):
        score_consistency.verify_close(source, accounts)


def test_handover_waits_for_current_production_delivery_only(close, monkeypatch):
    from my_strategy.research_workbench import direct_release
    monkeypatch.setattr(direct_release, "_latest", lambda: {"status": "pending"})
    monkeypatch.setattr(direct_release, "_switches", lambda: {"enabled": True})
    monkeypatch.setattr(direct_release, "_before_open", lambda _: True)
    assert direct_release.process()["state"] == "pending"
    close.views["research_best"]["strategy"]["signal_date"] = "2026-12-11"
    result = daily.run_once()["delivery"]
    assert result["status"] == "partial" and result["production_ready"]
    assert direct_release._verified_close(close.report["date"]) == close.report["run_id"]
    close.entry["run_id"] = "other"
    assert not direct_release._verified_close(close.report["date"])


def test_handover_rechecks_edition_after_preflight(close, monkeypatch):
    from contextlib import nullcontext
    from my_strategy.model_registry import direct_policy
    from my_strategy.research_workbench import direct_release, expert_lifecycle, latent_api, market_update

    row = dict(status="pending", expected_package_id="base", expected_revision=1, package_id="next")
    monkeypatch.setattr(direct_release, "_latest", lambda: row)
    monkeypatch.setattr(direct_release, "_switches", lambda: {"enabled": True})
    monkeypatch.setattr(direct_release, "_before_open", lambda _: True)
    monkeypatch.setattr(direct_policy, "due", lambda *a: True)
    monkeypatch.setattr(direct_release, "default_registry", object)
    monkeypatch.setattr(direct_release.lifecycle, "resolve", lambda **kw: dict(package_id="base", revision=1))
    monkeypatch.setattr(direct_policy, "publish", lambda *a: pytest.fail("published an obsolete close"))
    monkeypatch.setattr(market_update, "pipeline_lock", nullcontext)
    monkeypatch.setattr(latent_api, "_submission", nullcontext)

    def preflight(*args, **kwargs):
        close.entry["run_id"] = "new"
        return {"previous_run_id": "report-1"}

    monkeypatch.setattr(expert_lifecycle, "_preflight", preflight)
    assert daily.run_once()["delivery"]["production_ready"]
    with monkeypatch.context() as blocked:
        def busy():
            raise market_update.UpdateInProgress("收盘任务忙")
        blocked.setattr(market_update, "pipeline_lock", busy)
        blocked.setattr(direct_policy, "block", lambda *a: pytest.fail("charged a lock collision"))
        blocked.setattr(expert_lifecycle, "_preflight", lambda *a, **kw: {"previous_run_id": "report-1"})
        assert direct_release.process()["state"] == "pending"
    assert direct_release.process()["state"] == "pending"
    assert close.entry["run_id"] == "new"


def test_direct_shared_ledger_tracks_production_despite_separate_alias_revisions(close):
    _shared(close)
    result = daily.run_once()["delivery"]
    assert result["status"] == "completed" and close.calls == ["production"]
    assert result["channels"]["research_best"]["alias_of"] == "production"
    assert result["channels"]["research_best"]["attempts"] == 0
    assert result["channels"]["research_best"]["plan_status"] == "ready"


def test_direct_shared_ledger_recovery_follows_real_production_retry(close, monkeypatch):
    _shared(close)
    close.views["production"]["strategy"]["signal_date"] = "2026-12-11"
    result = daily.run_once()["delivery"]
    assert result["status"] == result["channels"]["research_best"]["status"] == "retrying"
    close.views["production"]["strategy"]["signal_date"] = close.report["date"]
    monkeypatch.setattr(time, "time", lambda: result["channels"]["production"]["retry_after"] + 1)
    result = daily.run_once()["delivery"]
    assert result["status"] == "completed" and close.calls == ["production", "production"]


@pytest.mark.parametrize("field", ["revision", "cost", "model_id", "as_of"])
def test_direct_mismatched_research_account_is_not_hidden_by_shared_ledger(close, field):
    _shared(close)
    if field == "revision":
        close.report["source"]["versions"]["research_best"]["revision"] += 1
    else:
        close.report["accounts"]["research_best"][field] = "other"
    result = daily.run_once()["delivery"]
    assert result["status"] == "partial" and result["channels"]["research_best"]["status"] == "retrying"


def test_direct_pending_different_packages_are_still_checked_separately(close):
    close.report["direct"] = {"enabled": True, "state": "pending"}
    result = daily.run_once()["delivery"]
    assert result["status"] == "completed" and close.calls == ["production", "research_best"]


def test_ready_report_must_not_mask_stale_market_signal(close):
    close.views["production"]["strategy"]["signal_date"] = "2026-12-11"
    result = daily.run_once()
    assert result["status"] == "completed"
    assert result["delivery"]["status"] == "retrying"
    assert "2026-12-11" in result["delivery"]["channels"]["production"]["message"]
    assert result["delivery"]["channels"]["research_best"]["status"] == "completed"


@pytest.mark.parametrize("section, change", [
    ("market", dict(revision="old")),
    ("market", dict(status="stale")),
    ("market", dict(industry_date="2026-12-11")),
    ("strategy", dict(run_id="research-run")),
    ("strategy", dict(close_run="other")),
    ("strategy", dict(model_id="old")),
    ("strategy", dict(lifecycle_revision=3)),
    ("strategy", dict(package_id="other")),
    ("strategy", dict(cost="normal")),
    ("strategy", dict(ledger_end="2026-12-11")),
    ("strategy", dict(account="baseline")),
    ("strategy", dict(score_count=0)),
    ("strategy", dict(score_count=2)),
    ("strategy", dict(synced=False)),
    ("summary", dict(cash=0)),
    ("summary", dict(equity=1100.)),
    ("summary", dict(positions=0)),
    ("plan", dict(execution_date="2026-12-21")),
    ("page", dict(rows=[])),
    ("page", dict(rows=[dict(date="2026-12-11", score=1)])),
    ("page", dict(rows=[dict(date="2026-12-21", score=float("nan"))])),
])
def test_mismatches_are_not_accepted(close, section, change):
    view = close.views["production"]
    sections = dict(view, page=close.pages["production"], **view["strategy"])
    sections[section].update(change)
    result = daily.run_once()["delivery"]
    assert not result["production_ready"] and result["status"] == "retrying"


@pytest.mark.parametrize("source", ["market", "watchlist", "positions", "plan"])
@pytest.mark.parametrize("change", [dict(score=.6), dict(rank=2), dict(rank=None)])
def test_score_mismatch_cannot_pass_on_matching_totals(close, source, change):
    account = close.report["accounts"]["production"]
    rows = {"market": close.pages["production"]["rows"], "plan": account["plan"]["items"],
            "watchlist": account["watchlist"], "positions": account["positions"]}
    rows[source][0].update(change)
    result = daily.run_once()["delivery"]
    assert result["status"] == "retrying" and not result["production_ready"]
    assert "003012.SZ" in result["channels"]["production"]["message"]


def test_old_success_does_not_certify_the_new_score_check(close):
    old = daily.ROOT / "market_delivery.json"
    daily.write_json(old, dict(run_id="report-1", date=close.report["date"],
                               channels={role: dict(status="completed", attempts=1) for role in daily.ACCOUNTS}))
    saved = old.read_bytes()
    assert market_delivery.stage(daily._summary(close.entry))["status"] == "pending"
    assert daily.run_once()["delivery"]["status"] == "completed"
    assert close.calls == list(daily.ACCOUNTS) and old.read_bytes() == saved


def test_missing_watchlist_does_not_count_as_verified(close):
    close.report["accounts"]["production"]["watchlist"].clear()
    result = daily.run_once()["delivery"]
    assert result["status"] == "retrying" and "观察名单" in result["channels"]["production"]["message"]


def test_sealed_review_with_wrong_score_and_shared_alias_is_not_accepted(close):
    _shared(close)
    role = "research_best"
    path = daily.ROOT / "reports" / "review" / f"{role}.parquet"
    pd.read_parquet(path).assign(score=.25).to_parquet(path)
    close.report["review"][role]["evidence"]["sha256"] = sha256(path.read_bytes()).hexdigest()
    result = daily.run_once()["delivery"]
    assert result["status"] == "partial" and result["production_ready"]
    assert "003012.SZ" in result["channels"][role]["message"]


@pytest.fixture
def personal(close, monkeypatch):
    day = close.report["date"]
    account = close.report["accounts"]["production"]
    identity = "a" * 32
    model = {k: account[k] for k in ("ledger_run_id", "model_id", "arm", "package_id")}
    source = dict(model, report_run=close.report["run_id"], report_date=day, account="production")
    row = dict(account["positions"][0], rank_from=1, rank_to=1)
    snap = dict(source, date=day, pool_size=1, rows={row["stock"]: dict(row)})
    report = dict(date=day, id=identity, revision=1, positions=[dict(row)],
                  plan=dict(items=[dict(row)]), score_snapshot=snap, source=source, score_state="ready")
    monkeypatch.setattr(intent_store, "ROOT", daily.ROOT / "intent")
    db = intent_store._db(True)
    with db:
        for mode in ("track", "backtest"):
            config = dict(mode=mode, model="production", events=[dict(date=day)], name=mode)
            db.execute("INSERT INTO instructions(id,revision,saved,config,digest,request_id) VALUES(?,?,?,?,?,?)",
                       (identity if mode == "track" else "b"*32, 1, day, json.dumps(config), "hash", mode))
        db.execute("INSERT INTO editions(run,id,revision,day,signature,digest,created) VALUES(?,?,?,?,?,?,?)",
                   ("edition", identity, 1, day, "signature", "hash", day))
    db.close()
    monkeypatch.setattr(intent_store, "_read_report", lambda _: report)
    return report


@pytest.mark.parametrize("change", ["snapshot", "model_id", "package_id", "ledger_run_id", "arm",
                                    "holding", "plan", "stock", "null", "pool_size", "tie"])
def test_personal_check_rejects_drift_without_replaying_from_get(personal, monkeypatch, change):
    assert daily.run_once()["delivery"]["status"] == "completed"
    monkeypatch.setattr(score_snapshot, "for_account", lambda *a: pytest.fail("GET probed the ledger"))
    def check():
        return score_health.portfolio_stage(personal["date"], "report-1")

    assert check()["status"] == "completed" and len(check()["portfolios"]) == 1
    snap = personal["score_snapshot"]
    row = snap["rows"]["003012.SZ"]
    if change == "snapshot":
        row["score"] = .3
    elif change == "holding":
        personal["positions"][0]["rank"] = 3
    elif change == "plan":
        personal["plan"]["items"][0]["score"] = .6
    elif change == "stock":
        row["stock"] = "000001.SZ"
    elif change == "null":
        row.update(score=None, rank=None, score_status="unscored")
    elif change == "tie":
        row["rank_to"] = 2
    else:
        snap[change] = "other"
    assert check()["status"] == "blocked"


def test_personal_check_distinguishes_older_instruction_and_explicit_unscored(personal):
    assert daily.run_once()["delivery"]["status"] == "completed"
    day = personal["date"]
    personal["source"]["signals"] = {day: {"report_run": "older", "model_id": "prior"}}
    personal["plan"].update(report_run="older", model_id="prior")
    personal["plan"]["items"][0]["score"] = .25
    assert score_health.portfolio_stage(day, "report-1")["status"] == "completed"
    missing = dict(stock="000001.SZ", rank=None, score=None)
    personal["score_state"] = "partial"
    personal["positions"].append(missing)
    personal["score_snapshot"]["rows"][missing["stock"]] = dict(missing, score_status="unscored")
    assert score_health.portfolio_stage(day, "report-1")["status"] == "partial"
    missing["score"] = 0
    assert score_health.portfolio_stage(day, "report-1")["status"] == "blocked"


def test_personal_check_is_read_only_and_detects_replaced_evidence(personal, monkeypatch):
    day = personal["date"]
    assert score_health.portfolio_stage(day, "report-1")["status"] == "pending"
    assert daily.run_once()["delivery"]["status"] == "completed"
    monkeypatch.setattr(daily, "write_json", lambda *a: pytest.fail("GET must never publish"))
    assert score_health.portfolio_stage(day, "report-1")["status"] == "completed"
    path = daily.ROOT / "reports" / "review" / "production.parquet"
    original = path.read_bytes()
    path.write_bytes(original + b"changed")
    result = score_health.portfolio_stage(day, "report-1")
    assert result["status"] == "blocked" and "校验码" in result["message"]
    assert "。。" not in result["message"]
    path.write_bytes(original)
    assert score_health.portfolio_stage(day, "report-1")["status"] == "completed"


def test_retry_resolves_only_failing_role_and_get_never_probes(close, monkeypatch):
    now = 1800000000
    monkeypatch.setattr(time, "time", lambda: now)
    monkeypatch.setattr(data_api, "_jobs", lambda: [])
    monkeypatch.setattr(data_api, "current_readiness", lambda target: {})
    monkeypatch.setattr(data_api.market_update, "benchmark_quality", lambda: {})
    day = close.report["date"]
    close.views["research_best"]["strategy"]["signal_date"] = "2026-12-11"
    first = daily.run_once()["delivery"]
    assert first["production_ready"] and first["status"] == "partial"
    assert first["channels"]["research_best"]["status"] == "retrying"
    assert first["channels"]["research_best"]["next_retry_at"]
    with monkeypatch.context() as patch:
        patch.setattr(daily, "write_json", lambda *a: pytest.fail("GET or early poll tried to write"))
        now += 59
        assert daily.run_once()["delivery"] == first
        assert data_api._status()["current_readiness"]["delivery"] == first
        assert market_delivery.stage(dict(status="pending", date=day)) == {}
        assert market_delivery.stage(dict(status="completed", date=day, run_id="new"))["status"] == "pending"
    assert close.calls == ["production", "research_best"]
    close.views["research_best"]["strategy"]["signal_date"] = day
    now += 1
    second = daily.run_once()["delivery"]
    assert second["status"] == "completed" and second["channels"]["research_best"]["attempts"] == 2
    assert daily.run_once()["delivery"] == second
    assert close.calls == ["production", "research_best", "research_best"]
    # A replacement on the same day must not inherit the prior edition's check.
    close.report["run_id"] = close.entry["run_id"] = "report-2"
    assert daily.run_once()["delivery"]["status"] == "retrying"
    assert close.calls[-2:] == ["production", "research_best"]


def _post(body: dict):
    payload = json.dumps(body).encode()
    headers = Message()
    headers["Content-Type"] = "application/json"
    headers["Content-Length"] = str(len(payload))
    responses = []
    request = SimpleNamespace(headers=headers, rfile=BytesIO(payload),
                              _json=lambda status, value: responses.append((status, value)))
    assert data_api.handle_post(request, "/api/data/updates")
    return responses[0]


def test_exhaustion_and_manual_recovery_never_create_a_market_job(close, monkeypatch):
    now = 1800000000
    monkeypatch.setattr(time, "time", lambda: now)
    monkeypatch.setattr(data_api, "_submit", lambda **kwargs: pytest.fail("unrelated data update"))
    close.views["production"]["strategy"]["synced"] = False
    for i in range(5):
        result = daily.run_once()["delivery"]
        now += 300
    assert result["status"] == "blocked" and result["can_retry"]
    assert close.calls.count("production") == daily.MAX_ATTEMPTS
    assert close.calls.count("research_best") == 1
    body = dict(resume=True, delivery="report-1")
    assert _post(dict(delivery="report-1"))[0] == 400
    assert _post(dict(body, delivery="../bad"))[0] == 400
    assert _post(dict(body, delivery="old"))[0] == 409
    status, reply = _post(body)
    assert status == 202 and reply["delivery_retry_requested"]
    assert _post(body)[0] == 409
    close.views["production"]["strategy"]["synced"] = True
    assert daily.run_once()["delivery"]["status"] == "completed"
    assert close.calls.count("production") == daily.MAX_ATTEMPTS + 1
    assert close.calls.count("research_best") == 1


def test_missing_research_or_blocked_plan_degrades_without_fabricating_a_trade(close):
    close.entry["status"] = "partial"
    close.report["accounts"]["research_best"] = dict(status="blocked", message="研究账本待恢复。")
    close.report["next_day"] = None
    plan = dict(status="blocked", message="交易日历不足")
    close.views["production"]["strategy"]["plan"] = close.report["accounts"]["production"]["plan"] = plan
    result = daily.run_once()["delivery"]
    assert result["production_ready"] and result["status"] == "partial"
    assert result["channels"]["research_best"]["status"] == "skipped"
    assert result["channels"]["production"]["plan_status"] == "blocked"
    assert not result["channels"]["production"]["execution_date"]
    assert not result["can_retry"] and close.calls == ["production"]


def test_crash_spends_one_attempt_and_cannot_loop(close, monkeypatch):
    now = 1800000000
    monkeypatch.setattr(time, "time", lambda: now)
    context = market_context.context

    def interrupted(query):
        if "production" in query:
            raise KeyboardInterrupt()
        return context(query)

    monkeypatch.setattr(market_context, "context", interrupted)
    for i in range(daily.MAX_ATTEMPTS):
        with pytest.raises(KeyboardInterrupt):
            daily.run_once()
        now += 300
    result = daily.run_once()["delivery"]
    assert result["status"] == "blocked"
    assert result["channels"]["research_best"]["status"] == "completed"
    assert daily.run_once()["delivery"] == result
