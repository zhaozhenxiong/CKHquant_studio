"""Check version controls, late closes, independent trial settlement and forward attribution."""
from copy import deepcopy
import json
from io import BytesIO
from email.message import Message
from types import SimpleNamespace

import pytest

from my_strategy.model_registry import strategy_lifecycle
from my_strategy.research_workbench import daily_report as dr, flexible_evolution as ev
from my_strategy.research_workbench import rotation_control as ctrl, rotation_observation as cohort
from my_strategy.tests.test_close_flexible import sequence, DATES, A, B


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(ev, "HOME", tmp_path)
    monkeypatch.setattr(ev, "QUEUE", tmp_path / "queue.json")


def save(**values):
    state = ctrl.settings()
    return ctrl.change({"revision": state["revision"], "values": state["values"] | values})


def test_intent_follows_publication_even_when_exports_finish_before_open():
    from my_strategy.research_workbench import intent_prices
    day = "2026-12-23"
    record = dict(stages={"exports":{"finished_at":day + "T09:29:59+08:00"}})
    assert not intent_prices._late({"report_created_at":intent_prices._published_at(record,{})}, day, None)
    record["published_at"] = day + "T09:30:01+08:00"
    assert intent_prices._late({"report_created_at":intent_prices._published_at(record,{})}, day, None)


def test_control_post_checks_release_and_revision():
    replies = []
    args = dict(revision=0, values=ctrl.DEFAULT | {"research": False, "mode": "observe"})
    content = json.dumps(args).encode()
    headers = Message()
    headers["Content-Type"] = "application/json"
    headers["Content-Length"] = str(len(content))
    handler = SimpleNamespace(headers=headers, server=SimpleNamespace(release={"release_id": "abcdef"}),
                              _json=lambda code, data: replies.append(code))
    ctrl.handle_post(handler)
    headers["X-KHQuant-Release"] = "abcdef"
    for _ in range(2):
        handler.rfile = BytesIO(content)
        ctrl.handle_post(handler)
    assert replies == [409, 200, 409]
    assert ctrl.settings()["revision"] == 1
    assert save(mode="observe")["revision"] == 1
    assert save(mode="fixed")["log"][-1]["before"]["mode"] == "observe"


@pytest.mark.parametrize("field,bad", [("mode", "execute"), ("promotion", "1"), ("research", 1), ("extra", True)])
def test_invalid_controls_cannot_change_saved_state(field, bad):
    with pytest.raises(ValueError):
        save(**{field: bad})
    assert ctrl.settings()["revision"] == 0


def test_summary_and_latest_report_show_completed_result_without_mutating_original(monkeypatch):
    from my_strategy.research_workbench import flexible_analysis
    package = dict(model_id="m", package_id="p", status="ready", as_of="2026-12-28",
                   ledger_run_id="ledger", flexible=dict(mode="shadow", as_of="2026-12-28",
                   message="等待同版历史实验。", period=14, progress=dict(days=1, events=0)))
    source = dict(run_id="r", date=package["as_of"], accounts=dict(production=package),
                  source={"ledger_run_id": "ledger"})
    original = deepcopy(source)
    study = dict(status="ready", eligible=False, selected=None, focus="A8", period=14,
                 model_id="m", package_id="p", run_id="new", gates=dict(comparable=35, qualified=0))
    monkeypatch.setattr(flexible_analysis, "overview", lambda *_, **kwargs: dict(study))
    monkeypatch.setattr(ctrl, "_latest", lambda: package)
    monkeypatch.setattr(ctrl.ev.evolution, "_state", lambda: {})
    monkeypatch.setattr(dr, "payload", lambda run: dict(report=source, target_date=source["date"]))
    monkeypatch.setattr(dr, "_catalog", lambda: [dict(run_id="r", date=source["date"], status="ready")])
    monkeypatch.setattr(dr, "plan_reviews", lambda *args: {})
    monkeypatch.setattr(dr, "role_ledger", lambda *args: "ledger")
    result = []
    handler = SimpleNamespace(_json=lambda code, d: result.append(d))
    dr.handle_get(handler, "/api/daily", "")
    summary = ctrl.overview(summary=True)
    assert summary["message"] == result[-1]["rotation_status"]["message"]
    assert summary["message"] == ctrl.overview()["message"]
    assert "未入选" in summary["message"] and "等待" not in summary["message"]
    assert summary["observation"] == "diagnostic" and summary["execution"] == "fixed"
    assert summary["study"]["selected"] is None
    dr.handle_get(handler, "/api/daily", "run=r")
    assert "rotation_status" not in result[-1]
    assert source == original
    study.update(eligible=True, selected="J01")
    assert ctrl.overview()["observation"] == "diagnostic"
    package["flexible"].update(study_run_id="new")
    assert ctrl.overview()["observation"] == "candidate"
    study.update(period=15)
    assert ctrl.overview()["study"]["status"] == "blocked"
    study.update(period=14, package_id="other")
    assert ctrl.overview()["study"]["status"] == "blocked"
    monkeypatch.setattr(dr, "_catalog", lambda: [dict(run_id="newer", date=source["date"], status="ready")])
    dr.handle_get(handler, "/api/daily", "")
    assert "rotation_status" not in result[-1]


def test_fixed_health_keeps_days_not_validation_credit(sequence):
    run, _, scores, _ = sequence
    scores.iloc[[3, 6, 9, 12, 15]] = .52
    save(mode="fixed")
    previous = None
    for n in range(2, 7):
        previous = run(n, previous)
        assert previous["flexible"]["health"][0]["weak_days"] == n - 1
        assert "stats" not in previous["_flexible"] and not previous["flexible"]["actions"]
        assert previous["positions"][0]["stock"] == A
    save(mode="auto")
    trial = run(7, previous)["flexible"]
    assert trial["mode"] == "shadow" and trial["progress"]["days"] == 0
    assert trial["health"][0]["weak_days"] == 6


def _ready(run):
    previous = run(2)
    old = previous["_flexible"]
    old["stats"].update(days=20, exits=10)
    for key in ("cash", "equity", "zero_recovery_equity"):
        old["book"][key] += 1000
    old["book"]["history"][-1]["equity"] += 1000
    previous["flexible"]["progress"].update(days=20, events=10, eligible=True)
    return previous


def test_pause_preserves_opening_fills_and_prevents_new_orders(sequence):
    run = sequence[0]
    previous = _ready(run)
    save(promotion=False)
    assert run(3, previous)["flexible"]["mode"] == "shadow"
    save(promotion=True)
    active = run(3, previous)
    assert active["flexible"]["mode"] == "active"
    save(mode="observe")
    result = run(4, active)
    assert result["positions"][0]["stock"] == B
    assert result["flexible"]["mode"] == "shadow" and result["flexible"]["progress"]["days"] == 0
    previous["_flexible"]["code"] = "other"
    save(mode="auto")
    assert run(3, previous)["flexible"]["progress"]["days"] == 0


def test_policy_follows_only_matching_verified_package(sequence, monkeypatch):
    run = sequence[0]
    active = run(3, _ready(run))
    monkeypatch.setattr(ctrl, "_latest", lambda: active)
    monkeypatch.setattr(ev, "comparison", lambda a: dict(eligible=True, run_id="study"))
    alias = {"package_id": "p", "revision": 1}
    monkeypatch.setattr(strategy_lifecycle, "resolve", lambda role: alias)
    assert ctrl.effective_policy("m", "p")["period"] == 8
    assert not ctrl.effective_policy("m", "other")
    alias["revision"] += 1
    assert not ctrl.effective_policy("m", "p")
    alias["revision"] -= 1
    save(mode="observe")
    assert not ctrl.effective_policy("m")


def test_late_preview_and_optional_repair_cannot_restore_orders(sequence, monkeypatch):
    run = sequence[0]
    active = run(3, _ready(run))
    pending = dict(date=DATES[2], next_day=DATES[3], accounts={"production":active})
    late = DATES[3] + "T09:30:00+08:00"
    timely = DATES[3] + "T09:29:59+08:00"
    original = deepcopy(pending)
    dr._rotation_deadline(pending, timely)
    assert pending == original
    with pytest.raises(ValueError):
        dr._rotation_deadline(pending, late, check_only=True)
    catalog = []
    monkeypatch.setattr(dr, "_catalog", lambda:catalog)
    monkeypatch.setattr(dr, "_now", lambda:late)
    assert not dr._protect_rotation(pending, "core")
    assert "_flexible" not in active and active["plan"]["status"] == "hold"
    assert run(4, active)["positions"][0]["stock"] == A
    catalog.append(dict(date=DATES[2],stages={"core":{"run_id":"core"}}))
    monkeypatch.setattr(dr, "_load_core", lambda _:pending)
    repaired = deepcopy(original)
    assert dr._protect_rotation(repaired, "core") and repaired == pending
    monkeypatch.setattr(dr, "_load_core", lambda _:original)
    assert dr._protect_rotation(repaired, "core") and repaired == original


def test_forward_observations_keep_exit_prices_and_unfilled_rows(sequence):
    run, frame, _, _ = sequence
    previous = run(3, run(2))
    result = run(4, previous)
    p = result["flexible"]["performance"]
    assert p["requests"] == 1 and p["recent"][0]["completed"]
    assert set(p["recent"][0]["outcomes"]) == {"1"}
    assert [h["days"] for h in p["horizons"]] == [1,3,5,10,20]
    assert p["horizons"][-1]["immature"] == 1
    frame.loc[(frame.stock == A) & (frame.date.astype(str) == DATES[3]), "suspended"] = True
    p = run(4, previous)["flexible"]["performance"]
    assert p["requests"] == 1 and not p["recent"][0]["completed"]
    assert p["unfilled"] == 2 and p["exits"] == 0


def test_frozen_trial_rejects_version_and_gap(sequence,monkeypatch):
    run = sequence[0]
    old = run(3,run(2))
    new = dict(old,model_id="new",package_id="next")
    report = dict(accounts={"production": new}, source={"prior_run_id":"parent"})
    monkeypatch.setattr(dr, "_load_core", lambda _:dict(accounts={"production":old}))
    index = {}
    entries = [{"run_id":"parent"}]
    cohort._seed(index,report,entries)
    cohort._seed(index,report,entries)
    assert len(index) == 1
    item = next(iter(index.values()))
    with pytest.raises(ValueError, match="日期或规则"):
        cohort._advance(item, DATES[5], DATES, entries)
    with pytest.raises(ValueError, match="日期或规则"):
        cohort._advance(dict(item, model_id="other"), DATES[3], DATES, entries)
    with pytest.raises(ValueError, match="原版"):
        cohort._advance(dict(item,code="unknown"),DATES[3],DATES,entries)
    assert not cohort.public()


def test_frozen_pair_advances_without_following_winner_or_lifting_gate(sequence, monkeypatch, tmp_path):
    from my_strategy.core import paths

    run = sequence[0]
    old = run(3, run(2))
    initial = deepcopy(old)
    captured = {}
    account = cohort.cp._account

    def capture(source, archive, *args, **kwargs):
        captured["source"] = source
        captured["archive"] = archive
        return account(source, archive, *args, **kwargs)

    monkeypatch.setattr(cohort.cp, "_account", capture)
    run(4, old)
    monkeypatch.setattr(cohort.cp, "_account", account)
    monkeypatch.setattr(paths, "ARTIFACT_RUNS_ROOT", tmp_path)
    monkeypatch.setattr(cohort.cp, "_open_ledger", lambda *args: (captured["source"], captured["archive"]))
    monkeypatch.setattr(cohort.cp.stock_chart_api, "_roster_names", lambda: {})
    scheduled = []
    def observe(day, model):
        scheduled.append((model["model_id"], day))
        if len(scheduled) == 1:
            raise cohort.latent_api.RouteError(422, "rag_backtest_coverage", "尚未续接")
        return {"run_id":"test"}
    monkeypatch.setattr(cohort.market_update, "_model_ledger", observe)
    monkeypatch.setattr(cohort, "_extend_observation", lambda model, prior, day:
                        scheduled.append((model["package_id"], prior, day)))
    monkeypatch.setattr(dr, "_load_core", lambda _:dict(accounts={"production":old}))
    entries = [{"run_id":"parent"}]
    index = {}
    cohort._seed(index, dict(source={"prior_run_id":"parent"},
        accounts={"production":dict(old,model_id="new",package_id="new")}), entries)
    item = cohort._advance(next(iter(index.values())), DATES[3], DATES, entries)
    assert scheduled == [("m", DATES[3]), (old["package_id"], old["as_of"], DATES[3]), ("m", DATES[3])]
    assert item["state"] == "observing" and item["progress"]["events"] == 1
    assert not item["progress"]["eligible"] and item["model_id"] == "m"
    assert initial == old
    path = paths.artifact_run_dir(item["run_id"],create=False)/"reports"/"pair.json"
    archived = json.loads(path.read_text(encoding="utf8"))
    assert archived["_flexible"]["book"]["positions"][0]["stock"] == B
    assert archived["positions"][0]["stock"] == A
    with pytest.raises(ValueError,match="校验失败"):
        cohort._advance(dict(item,digest="bad"), DATES[4], DATES, entries)


def test_extend_only_unbroken_retired_replay(monkeypatch):
    from my_strategy.research_workbench import production_backtest as pb, production_backtest_run as runner
    from my_strategy.research_workbench import production_preflight as preflight, full_rag_replay_tail as tail
    calls = []
    model = {"model_id": "retired", "package_id": "frozen"}
    archive = object()
    monkeypatch.setattr(runner, "validate_package", lambda p, m: calls.append((p, m)))
    monkeypatch.setattr(pb, "_pinned", lambda m, reg: archive if (m, reg) == ("retired", None) else None)
    coverage = dict(end=DATES[2], next_session=DATES[3])
    monkeypatch.setattr(tail, "coverage", lambda a: coverage)
    monkeypatch.setattr(preflight, "ensure_coverage", lambda a, day: calls.append((a, day)))
    cohort._extend_observation(model, DATES[2], DATES[3])
    assert calls == [("frozen", "retired"), (archive, DATES[3])]
    for bad in (dict(end=DATES[1]), dict(end=DATES[3]), dict(end=DATES[2], next_session=DATES[4])):
        coverage.update(bad)
        with pytest.raises(ValueError, match="连续"):
            cohort._extend_observation(model, DATES[2], DATES[3])
    assert calls.count((archive, DATES[3])) == 1
