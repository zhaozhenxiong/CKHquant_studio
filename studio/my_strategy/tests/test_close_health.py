"""The close reliability window is computed from dated receipts, never from dashboard uptime."""
from my_strategy.research_workbench import close_health as health


DAYS = [f"2026-12-{i:02d}" for i in range(1, 22)]


def edition(day, clock="16:15:00", **extra):
    return dict(date=day, run_id=clock, status="ready", published_at=day+"T"+clock+"+08:00",
                tail_verified_at=day+"T16:00:00+08:00", **extra)


def job(day, origin="scheduled", **extra):
    return dict(target_date=day, origin=origin, status="completed", created_at=day+"T15:00:00+08:00",
                updated_at=day+"T16:10:00+08:00", result={"monitor_version":1, **extra})


def test_rolling_window_missed_day_duplicate_edition_manual_and_first_publication():
    jobs = [job(day) for day in DAYS]
    entries = [edition(d) for d in DAYS if d != DAYS[8]]
    entries.insert(0, edition(DAYS[-1], "18:00:00"))
    jobs.append(job(DAYS[3], "workbench"))
    results = health.summary(DAYS, jobs, entries, {})
    short, long = results["windows"]
    assert short["automatic"] == 5 and short["passed"] and short["timely"] == 5
    assert long["ready"] == 19 and long["automatic"] == 18 and long["manual"] == 1 and not long["passed"]
    assert long["observed"] == 20 and len(results["days"]) == 20
    row = results["days"][0]
    assert row["latency"] == 900 and row["editions"] == 2
    assert results["days"][12]["state"] == "missing"


def test_legacy_unknown_time_and_running_today_do_not_satisfy_monitor():
    day = DAYS[-2]
    first = dict(edition(day), published_at=None)
    result = health.summary(DAYS[-2:], [job(day,monitor_version=None)], [first], {})
    assert result["days"][0]["state"] == "pending"
    assert result["days"][1]["latency"] is None
    assert result["windows"][0]["observed"] == 0 and result["windows"][0]["passed"] is None


def test_failed_attempts_and_mismatched_delivery_cannot_pass_as_synchronized():
    day = DAYS[-1]
    bad = dict(job(day), status="failed", message="失败")
    states = {name: dict(status="completed", date=day) for name in
              ("daily","market","ledger","stock_score","personal","delivery")}
    states["daily"]["run_id"] = "16:15:00"
    states["delivery"]["run_id"] = "wrong"
    states["stock_score"]["date"] = DAYS[-2]
    result = health.summary(DAYS, [bad,job(day)], [edition(day)], states)
    assert result["days"][0]["retries"] == 1 and result["days"][0]["failures"] == 1
    assert set(result["unaligned"]) == {"delivery","stock_score"}
    assert not result["synchronized"]
    states["delivery"]["run_id"] = "16:15:00"
    states["stock_score"]["date"] = day
    assert health.summary(DAYS, [job(day)], [edition(day)], states)["synchronized"]


def test_blocked_latest_edition_and_unknown_origins():
    day = DAYS[-1]
    entries = [dict(edition(day,"18:00:00"),status="blocked"),edition(day)]
    assert not health.summary(DAYS, [job(day)], entries, {})["windows"][0]["ready"]
    assert not health.summary(DAYS, [job(day,"other")], [edition(day)], {})["windows"][0]["automatic"]
    assert health.summary(DAYS, [job(day)], [dict(edition(day),published_at="invalid")], {})["days"][0]["latency"] is None


def test_missing_receipt_after_monitor_started_is_a_failure_not_a_smaller_window():
    jobs = [job(d) for d in DAYS if d != DAYS[-3]]
    days = [edition(d) for d in DAYS if d != DAYS[-3]]
    short, long = health.summary(DAYS, jobs, days, {})["windows"]
    assert short["observed"] == 5 and short["passed"] is False
    assert long["observed"] == 20 and long["automatic"] == 19 and long["passed"]


def test_diagnostics_never_substitute_an_unpinned_package(monkeypatch):
    from my_strategy.research_workbench import risk_warning_pair, rotation_lab, rotation_control
    account = {"model_id": "model", "as_of": DAYS[-1]}
    monkeypatch.setattr(rotation_control, "_latest", lambda: account)
    calls = []
    for module in (risk_warning_pair, rotation_lab):
        monkeypatch.setattr(module, "overview", lambda *pin: calls.append(pin) or {"status":"pending"})
    assert health.diagnostics()["status"] == "pending" and not calls
    account["package_id"] = "pkg"
    assert health.diagnostics()["status"] == "ready" and calls == [("model", "pkg")] * 2


def test_downgrade_and_workbench_only_receipts_never_pass_as_monitored_success():
    dates = DAYS[-5:]
    entries = [edition(d) for d in dates]
    jobs = [job(d, monitor_version=int(i == 0)) for i, d in enumerate(dates)]
    window = health.summary(dates, jobs, entries, {})["windows"][0]
    assert window["observed"] == 1 and window["passed"] is None
    jobs = [job(d) for d in dates]
    jobs[-1]["missing_receipt"] = True
    window = health.summary(dates, jobs, entries, {})["windows"][0]
    assert window["automatic"] == 4 and window["passed"] is False
    assert not health.summary(dates, jobs[-1:], entries, {})["windows"][0]["observed"]


def test_first_publication_matches_warehouse_receipt_and_manual_reissue_is_separate():
    day = DAYS[-1]
    receipt = dict(job(day), job_id="abc")
    manual = dict(job(day, "workbench"), created_at=day+"T17:00:00+08:00")
    entry = edition(day, market_job_id="other")
    assert not health.summary([day], [receipt], [entry], {})["days"][0]["automatic"]
    entry["market_job_id"] = "abc"
    row = health.summary([day], [manual, receipt], [entry], {})["days"][0]
    assert row["automatic"] and row["manual"] == 1 and row["manual_after"] == 1


def test_same_day_new_ledger_or_package_does_not_reuse_delivery():
    day = DAYS[-1]
    current = {key: dict(status="completed", date=day, run_id="16:15:00") for key in
               ("daily", "market", "ledger", "stock_score", "delivery")}
    current["ledger"]["result"] = {"run_id": "research", "ledger_run_ids": {"production": "sim"}}
    current["publication"] = {"active_package_id": "v1"}
    channel = dict(status="completed", signal_date=day, ledger_run_id="sim", package_id="v1")
    current["delivery"]["channels"] = {"production": channel}
    assert health.summary([day], [job(day)], [edition(day)], current)["synchronized"]
    for key in ("package_id", "ledger_run_id", "signal_date", "status"):
        prior, channel[key] = channel[key], "changed"
        assert not health.summary([day], [job(day)], [edition(day)], current)["synchronized"]
        channel[key] = prior
