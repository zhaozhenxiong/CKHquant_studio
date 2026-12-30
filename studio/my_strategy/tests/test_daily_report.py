from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.research_workbench import daily_insights as insights, daily_report as daily

GENERATE = daily._generate
ANALYTICS = daily._analytics
VERSIONS = daily._versions


@pytest.fixture
def store(tmp_path, monkeypatch):
    days = pd.bdate_range("2026-12-17", periods=3)
    day = "2026-12-18"
    update = dict(target_date=day, local_tail_inputs={"version": 1}, pipeline={
        k: dict(status="completed", result=v) for k, v in {
            "raw": {}, "tail": {}, "ledger": {"run_id": "verified"},
            "market": {"date": day, "revision": "market"}, "evidence": {"latest_date": day, "revision": "e"},
            "replay": {"end": day, "model_id": "current"},
        }.items()
    })
    monkeypatch.setattr(daily, "ROOT", tmp_path)
    monkeypatch.setattr(daily, "_versions", lambda: {"production": {"revision": 1}})
    monkeypatch.setattr(daily.expert_joint_evolution, "_latest_update", lambda: update)
    monkeypatch.setattr(daily.market_update, "input_revision", lambda: {"version": 1})
    monkeypatch.setattr(daily.data_update, "latest_complete_session", lambda: day)
    monkeypatch.setattr(daily.data_update, "trading_sessions", lambda: days)
    monkeypatch.setattr(daily, "artifact_run_dir", lambda run_id, create: tmp_path / run_id)
    calls = []

    def create(**kwargs):
        run_id = f"verified-{len(calls)}"
        calls.append(kwargs)
        (tmp_path / run_id / "reports").mkdir(parents=True)
        return SimpleNamespace(run_id=run_id, created_at=daily._now())

    def publish(context, report):
        contents = json.dumps(report).encode()
        folder = tmp_path / context.run_id / "reports"
        files = {"daily_report.json": contents, "production.pdf": b"verified"}
        for name, value in files.items():
            (folder / name).write_bytes(value)
        return {k: daily.sha256(v).hexdigest() for k, v in files.items()}

    monkeypatch.setattr(daily, "create_run_context", create)
    monkeypatch.setattr(daily, "_generate", lambda c, src, _: dict(date=src["date"], status="ready", run_id=c.run_id))
    monkeypatch.setattr(daily, "_analytics", lambda *args: None)
    monkeypatch.setattr(daily, "_publish_files", publish)
    return SimpleNamespace(update=update, calls=calls, root=tmp_path, day=day)


def test_independent_production_is_part_of_checkpoint_identity(store):
    shared = daily._source(store.day)
    assert daily.role_ledger(shared, "production") == "verified"
    runs = {"production": "separate", "research_best": "verified"}
    store.update["pipeline"]["ledger"]["result"]["ledger_run_ids"] = runs
    source = daily._source(store.day)
    assert daily.stable_hash(shared) != daily.stable_hash(source)
    assert daily.role_ledger(source, "production") == "separate"
    assert daily.role_ledger(source, "research_best") == "verified"
    for invalid in (None, {}, {"production": "separate"}, dict(runs, research_best="other"),
                    dict(runs, production="verified"), dict(runs, production="../wrong")):
        with pytest.raises(daily.ReviewEvidenceError):
            daily.role_ledger(dict(source, ledger_run_ids=invalid), "production")


@pytest.mark.parametrize("legacy", [False, True])
def test_optional_training_does_not_invalidate_a_published_close(store, monkeypatch, legacy):
    from my_strategy.model_registry import strategy_lifecycle
    from my_strategy.research_workbench import expert_retraining

    aliases = {role: dict(package_id="current", revision=1) for role in daily.ACCOUNTS}
    running = {"rag_round": {"status": "collecting", "observed_sessions": 2}}
    training = {"completed_through": "2026-12-11"}
    monkeypatch.setattr(strategy_lifecycle, "resolve", aliases.get)
    monkeypatch.setattr(daily.expert_joint_evolution, "_state", lambda: running)
    monkeypatch.setattr(expert_retraining, "_read", lambda: training)
    monkeypatch.setattr(daily, "_versions", (lambda: dict(VERSIONS(), training=dict(training),
                        round=running["rag_round"], candidate={})) if legacy else VERSIONS)
    generate = daily._generate
    monkeypatch.setattr(daily, "_generate", lambda c, src, prior: dict(generate(c, src, prior), source=src,
                        accounts={"production": dict(status="ready", package_id="current", lifecycle_revision=1)}))
    monkeypatch.setattr(daily, "FORMATS", {"pdf": "application/pdf"})
    assert daily.run_once()["status"] == "completed"
    monkeypatch.setattr(daily, "_versions", VERSIONS)
    training["completed_through"] = store.day
    running["rag_round"]["observed_sessions"] += 1
    running["candidate_replay"] = {"model_id": "other", "status": "completed"}
    assert daily.stage(store.day)["status"] == "completed"
    assert daily.run_once()["run_id"] == "verified-0"
    assert len(store.calls) == 1
    aliases["production"]["revision"] = 2
    assert daily.stage(store.day)["status"] == "pending"


@pytest.mark.parametrize("step", ["raw", "tail", "ledger", "market", "evidence", "replay"])
def test_wrong_stage_day_must_not_publish_even_with_completed_status(store, step):
    store.update["pipeline"][step]["date"] = "2026-12-17"
    assert daily.run_once()["status"] == "pending"
    assert not store.calls


def test_stale_production_replay_cannot_hide_behind_current_research(store):
    pipeline = store.update["pipeline"]
    channels = {role: dict(status="completed", model_id=role, end=store.day) for role in daily.ACCOUNTS}
    pipeline["replay"]["result"]["channels"] = channels
    pipeline["ledger"]["result"]["ledger_run_ids"] = dict(production="live", research_best="verified")
    channels["production"]["end"] = "2026-12-17"
    assert daily.run_once()["status"] == "pending"
    channels["production"]["end"] = store.day
    selection = dict(status="completed", model_id="wrong")
    pipeline["market"]["result"]["frozen_strategies"] = {"selections": {"production": selection}}
    assert daily.run_once()["status"] == "pending"
    selection["model_id"] = "production"
    assert daily._source(store.day)["production_model_id"] == "production"


def test_shared_package_requires_identical_replay_for_both_roles(store, monkeypatch):
    versions = {k: dict(package_id="shared", revision=n) for n, k in enumerate(daily.ACCOUNTS, start=1)}
    monkeypatch.setattr(daily, "_versions", lambda: versions)
    channels = {role: dict(status="completed", model_id="new", end=store.day) for role in daily.ACCOUNTS}
    store.update["pipeline"]["replay"]["result"]["channels"] = channels
    assert daily._source(store.day)["model_id"] == "new"
    channels["production"]["model_id"] = "old"
    with pytest.raises(ValueError, match="共享"):
        daily._source(store.day)
    channels["production"]["status"] = "failed"
    with pytest.raises(ValueError, match="共享"):
        daily._source(store.day)


def test_split_reports_validate_both_account_versions_and_evidence(monkeypatch):
    versions = {role: dict(package_id=role+"-id", revision=4) for role in daily.ACCOUNTS}
    source = dict(ledger_run_id="dev", ledger_run_ids=dict(production="prod", research_best="dev"),
                  versions=versions)
    accounts = {role: dict(status="ready", ledger_run_id=daily.role_ledger(source, role), arm="candidate",
                           package_id=version["package_id"], lifecycle_revision=4) for role, version in versions.items()}
    entry = dict(date="2026-12-18", status="ready", run_id="split")
    def load(*_):
        return json.dumps(dict(entry, schema=2, accounts=accounts, source=source))
    monkeypatch.setattr(daily, "_file", load)
    assert daily._load(entry)["accounts"] == accounts
    for key, wrong in (("package_id", "research_best-id"), ("ledger_run_id", "dev"),
                       ("arm", "baseline"), ("lifecycle_revision", 3)):
        original = accounts["production"][key]
        accounts["production"][key] = wrong
        with pytest.raises(daily.ReviewEvidenceError):
            daily._load(entry)
        accounts["production"][key] = original
    proof = dict(run_id="split", date=entry["date"], ledger_run_id="dev")
    with pytest.raises(daily.ReviewEvidenceError):
        daily._verify_review({"production": {"evidence": proof}}, "split", entry["date"], source["ledger_run_ids"])


def test_read_only_get_idempotent_publication_stale_hidden(store):
    assert daily.payload()["report"] is None
    assert not list(store.root.iterdir())
    assert daily.run_once()["status"] == "completed"
    assert daily.run_once()["run_id"] == daily.run_once(retry=True)["run_id"] == "verified-0"
    assert len(store.calls) == 1 and len(daily.payload()["history"]) == 1
    assert store.calls[0]["config"]["next_day"] == "2026-12-21"
    store.update["pipeline"]["ledger"]["status"] = "failed"
    assert daily.run_once()["status"] == "pending"
    assert daily.payload()["report"] is None
    assert daily.payload("verified-0")["report"]["date"] == store.day
    store.update["pipeline"]["ledger"].update(status="completed", result={"run_id": "new"})
    assert daily.run_once()["status"] == "completed"
    assert daily.payload()["report"]["run_id"] == "verified-1"
    assert len(daily.payload()["history"]) == 2


def test_publication_timing_uses_matching_tail_receipt_not_worker_start(store):
    verified = "2026-12-18T17:29:59+08:00"
    store.update["pipeline"]["tail"]["finished_at"] = verified
    daily.run_once()
    entry = daily._catalog()[0]
    assert entry["tail_verified_at"] == verified and entry["published_at"]


def test_input_change_while_generating_is_not_published(store, monkeypatch):
    generate = daily._generate

    def invalidate(*args):
        store.update["local_tail_inputs"] = {"version": 2}
        return generate(*args)

    monkeypatch.setattr(daily, "_generate", invalidate)
    assert daily.run_once()["status"] == "blocked"
    assert not daily._catalog() and not daily.payload()["report"]
    assert daily.run_once()["status"] == "pending"


def test_crash_recovery_and_retry_budget(store, monkeypatch):
    key = daily.stable_hash(daily._source(store.day))
    daily.write_json(store.root / "state.json", dict(fingerprint=key, status="running", attempts=1))
    good = daily._generate

    def fail(*args):
        raise ValueError("invalid cash")

    monkeypatch.setattr(daily, "_generate", fail)
    state = daily.run_once()
    assert state["status"] == "blocked" and state["attempts"] == 2
    assert daily.run_once()["attempts"] == 2
    daily.write_json(store.root / "state.json", dict(state, retry_after=0))
    assert daily.run_once()["attempts"] == 3
    assert daily.run_once()["attempts"] == 3 and len(store.calls) == 2
    monkeypatch.setattr(daily, "_generate", good)
    assert daily.run_once(retry=True)["status"] == "completed"


def test_partial_account_retries_automatically_and_keeps_history(store, monkeypatch):
    generate = daily._generate
    monkeypatch.setattr(daily, "_generate", lambda *a: dict(generate(*a), status="partial", accounts={
        "production": {"status": "unavailable", "message": "账本暂不可读"}}))
    assert daily.run_once()["status"] == "partial"
    monkeypatch.setattr(daily, "_generate", generate)
    assert daily.run_once()["status"] == "partial" and len(store.calls) == 1
    later = daily.time.time() + 600
    monkeypatch.setattr(daily.time, "time", lambda: later)
    assert daily.run_once()["status"] == "completed"
    assert daily.payload("verified-0")["status"] == "partial"


@pytest.fixture
def workflow(store, monkeypatch):
    from my_strategy.research_workbench import (
        close_portfolio, daily_recap, daily_risk, daily_shadow, evolution_review, score_consistency,
    )

    monkeypatch.setattr(daily, "_generate", GENERATE)
    monkeypatch.setattr(daily, "_analytics", ANALYTICS)
    monkeypatch.setattr(daily, "FORMATS", {"pdf": "application/pdf"})
    publish = daily._publish_files
    store.trace, store.failures, store.snapshots = [], set(), []
    store.clock = daily.time.time()
    monkeypatch.setattr(daily.time, "time", lambda: store.clock)

    def stage(name):
        store.trace.append(name)
        if name in store.failures:
            raise ValueError(f"{name} unavailable")
        return {"status": "ready"}

    def market(*args):
        return stage("market"), [1], [2]

    def accounts(*args):
        stage("accounts")
        return {role: dict(status="ready", model_id="current", plan={"status": "hold"}) for role in daily.ACCOUNTS}

    def review(*args, context):
        assert context.run_id
        store.snapshots.append(daily.payload())
        with pytest.raises(RuntimeError):
            daily.run_once()
        return stage("review")

    def export(context, report):
        stage("exports")
        files = publish(context, report)
        (store.root / context.run_id / "reports/research_best.pdf").write_bytes(b"verified")
        files["research_best.pdf"] = files["production.pdf"]
        return files

    monkeypatch.setattr(insights, "market", market)
    monkeypatch.setattr(insights, "add_limits", lambda *a: None)
    monkeypatch.setattr(insights, "review", review)
    monkeypatch.setattr(close_portfolio, "build_accounts", accounts)
    monkeypatch.setattr(score_consistency, "verify_close", lambda source, rows: None)
    monkeypatch.setattr(daily_risk, "enrich", lambda *a: stage("risk"))
    monkeypatch.setattr(daily_shadow, "compare", lambda *a, previous: stage("shadow"))
    monkeypatch.setattr(daily_shadow, "challenger", lambda *a: stage("challenger"))
    monkeypatch.setattr(evolution_review, "build", lambda *a, review, accounts: stage("evolution"))
    monkeypatch.setattr(daily_recap, "build", lambda *a: stage("recap"))
    monkeypatch.setattr(daily, "_publish_files", export)
    return store


def test_checked_account_with_transient_plan_failure_is_recovered(workflow, monkeypatch):
    from my_strategy.research_workbench import close_portfolio
    old = close_portfolio.build_accounts

    def failed(*args):
        result = old(*args)
        result["production"]["label"] = "生产模拟"
        result["production"]["plan"] = dict(status="blocked", message="文件暂不可读", recoverable=True)
        return result

    monkeypatch.setattr(close_portfolio, "build_accounts", failed)
    first = daily.run_once()
    assert first["status"] == "partial" and first["stages"]["core"]["status"] == "retrying"
    monkeypatch.setattr(close_portfolio, "build_accounts", old)
    workflow.clock += 180
    assert daily.run_once()["status"] == "completed"
    assert workflow.trace.count("accounts") == 2 and workflow.trace.count("review") == 2


def test_retry_keeps_immutable_history_when_state_is_lost(workflow):
    workflow.failures.add("shadow")
    assert daily.run_once()["status"] == "partial"
    prior = daily._catalog()[0]
    (workflow.root / "state.json").unlink()
    workflow.clock += 180
    workflow.failures.clear()
    assert daily.run_once()["status"] == "completed"
    assert daily._catalog()[1] == prior


def test_missing_account_evidence_is_retryable(workflow, monkeypatch):
    from my_strategy.research_workbench import close_portfolio
    old = close_portfolio.build_accounts

    def ready(*args):
        accounts = old(*args)
        accounts["production"]["arm"] = "baseline"
        return accounts

    monkeypatch.setattr(close_portfolio, "build_accounts", ready)
    monkeypatch.setattr(insights, "review", lambda *a, **kw: {})
    first = daily.run_once()
    assert first["status"] == "partial" and first["stages"]["review"]["status"] == "retrying"
    assert daily.payload()["report"]["accounts"]["production"]["status"] == "ready"


def test_core_visible_during_review_and_failed_exports_retry_alone(workflow):
    workflow.failures.add("exports")
    assert daily.run_once()["status"] == "partial"
    preview = workflow.snapshots[0]
    assert preview["status"] == "partial" and not preview["exports_ready"]
    assert preview["stages"]["review"]["status"] == "running"
    assert set(preview["report"]["accounts"]) == set(daily.ACCOUNTS)
    assert preview["report"]["risk_center"] and preview["report"]["market"]
    current = daily.payload()
    assert current["report"]["schema"] == 2 and not current["exports_ready"]
    assert daily.stage(workflow.day)["core_status"] == "partial"
    assert current["stages"]["exports"]["next_retry_at"]
    assert "exports unavailable" in current["stages"]["exports"]["message"]
    workflow.failures.clear()
    workflow.trace.clear()
    assert daily.run_once()["status"] == "partial" and not workflow.trace
    workflow.clock += 61
    assert daily.run_once()["status"] == "completed" and workflow.trace == ["exports"]
    assert daily.payload()["exports_ready"]
    assert not daily.payload("verified-0")["exports_ready"]
    assert len(daily.payload()["history"]) == 2


def test_prepublication_account_error_blocks_even_the_preview(workflow, monkeypatch):
    from my_strategy.research_workbench import score_consistency

    def mismatch(source, accounts):
        raise score_consistency.ScoreMismatch("持仓评分不一致")

    monkeypatch.setattr(score_consistency, "verify_close", mismatch)
    assert daily.run_once()["status"] == "blocked"
    assert not workflow.snapshots and not daily._catalog() and not daily.payload()["report"]


def test_optional_observation_failure_retries_without_reopening_the_account(workflow, monkeypatch):
    from my_strategy.research_workbench import direct_release

    def unavailable(**_):
        raise ValueError("观察记录暂时不可读")

    monkeypatch.setattr(direct_release, "enabled", lambda: True)
    monkeypatch.setattr(direct_release, "context", unavailable)
    failed = daily.run_once()
    assert failed["status"] == "partial" and failed["core_status"] == "completed"
    assert failed["secondary_pending"] and failed["stages"]["evolution"]["status"] == "retrying"
    assert daily.payload()["report"]["direct"]["enabled"]
    monkeypatch.setattr(direct_release, "context", lambda **_: dict(enabled=True, state="active"))
    workflow.clock += 61
    assert daily.run_once()["status"] == "completed"
    assert workflow.trace.count("accounts") == 1 and daily.payload()["report"]["direct"]["state"] == "active"


def test_shadow_budget_exhaustion_preserves_verified_evidence(workflow):
    workflow.failures.add("shadow")
    for n in range(1, 4):
        state = daily.run_once()
        assert state["status"] == "partial"
        assert state["stages"]["shadow"]["attempts"] == n and state["exports_ready"]
        assert daily.stage(workflow.day)["core_status"] == "completed" and state["secondary_pending"]
        workflow.clock += 180
    assert daily.run_once()["stages"]["shadow"]["status"] == "blocked"
    assert len(workflow.calls) == 3 and workflow.trace.count("review") == workflow.trace.count("market") == 1
    workflow.failures.clear()
    workflow.trace.clear()
    assert daily.request_retry(workflow.day)
    assert daily.run_once()["status"] == "completed"
    assert workflow.trace == ["shadow", "recap", "exports"]


def test_challenger_wakes_once_only_for_new_verified_same_round_evidence(workflow, monkeypatch):
    from my_strategy.research_workbench import daily_shadow, evolution_review

    evolution = dict(status="ready", round_id="prior", models=[dict(role="candidate", model_id="v2")])
    monkeypatch.setattr(evolution_review, "build", lambda *a, **kw: evolution)
    archive = SimpleNamespace(metadata=dict(model_id="v2", round_id="prior", end="2026-12-11"),
                              report=dict(round_id="prior"))
    monkeypatch.setattr(daily_shadow.bt.production_backtest, "_pinned", lambda model, _: archive if model == "v2" else None)
    chunks = []
    def pin(bound, day):
        assert bound is archive and day == workflow.day
        if not chunks:
            raise ValueError("结束日期缺少已核验的全量 RAG 续接输入。")
        return chunks
    monkeypatch.setattr(daily_shadow.bt.full_tail, "pin", pin)
    def simulate(*args):
        workflow.trace.append("challenger")
        pin(archive, workflow.day)
        return dict(status="ready")
    monkeypatch.setattr(daily_shadow, "challenger", simulate)
    for _ in range(daily.MAX_ATTEMPTS):
        result = daily.run_once()
        workflow.clock += 180
    assert result["stages"]["challenger"]["status"] == "blocked"
    assert daily.payload()["core_status"] == "completed" and daily.payload()["secondary_pending"]
    prior = daily._catalog()[0]
    workflow.trace.clear()
    assert daily.run_once()["status"] == "partial"
    chunks.append(dict(dates=[workflow.day], run_id="pinned", sha256="digest"))
    archive.report["round_id"] = "other"
    assert daily.run_once()["status"] == "partial"
    assert not workflow.trace
    archive.report["round_id"] = "prior"
    assert daily.run_once()["status"] == "completed"
    assert daily._catalog()[1] == prior
    assert daily.payload(prior["run_id"])["secondary_pending"] and not daily.payload()["secondary_pending"]
    assert daily.run_once()["status"] == "completed"
    assert workflow.trace == ["challenger", "recap", "exports"]


def test_repeated_challenger_failure_does_not_refresh_the_same_evidence_budget(workflow, monkeypatch):
    from my_strategy.research_workbench import daily_shadow
    def missing(*args):
        raise ValueError("结束日期缺少已核验的全量 RAG 续接输入。")
    monkeypatch.setattr(daily_shadow, "challenger", missing)
    monkeypatch.setattr(daily_shadow, "challenger_evidence", lambda *a: "same")
    assert daily.run_once()["status"] == "partial"
    for _ in range(daily.MAX_ATTEMPTS):
        current = daily.run_once()
        workflow.clock += 180
    assert current["stages"]["challenger"]["status"] == "blocked"
    assert daily.run_once()["run_id"] == current["run_id"]
    assert len(workflow.calls) == daily.MAX_ATTEMPTS + 1


def test_resume_interrupted_analysis_uses_verified_core(workflow, monkeypatch):
    from my_strategy.research_workbench import daily_shadow
    compare = daily_shadow.compare

    def interrupt(*a, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(daily_shadow, "compare", interrupt)
    with pytest.raises(KeyboardInterrupt):
        daily.run_once()
    assert daily.payload()["status"] == "partial"
    monkeypatch.setattr(daily_shadow, "compare", compare)
    workflow.trace.clear()
    assert daily.run_once()["status"] == "completed"
    assert workflow.trace == ["shadow", "challenger", "recap", "exports"]
    assert daily.payload()["stages"]["shadow"]["attempts"] == 2


def test_review_proof_reuses_original_run_and_detects_drift(workflow, monkeypatch):
    def review(ledger, *args, context):
        workflow.trace.append("review")
        path = workflow.root / context.run_id / "reports/review/production.parquet"
        path.parent.mkdir()
        pd.DataFrame({"stock": ["000001.SZ"]}).to_parquet(path, index=False)
        proof = dict(run_id=context.run_id, ledger_run_id=ledger, date=workflow.day,
                     sha256=daily.sha256(path.read_bytes()).hexdigest(), rows=1)
        return {"production": {"evidence": proof}}

    monkeypatch.setattr(insights, "review", review)
    workflow.failures.update({"shadow", "exports"})
    assert daily.run_once()["status"] == "partial"
    workflow.failures.clear()
    workflow.clock += 180
    assert daily.run_once()["status"] == "completed"
    assert workflow.trace.count("review") == 1
    proof = daily.payload()["report"]["review"]["production"]["evidence"]
    assert proof["run_id"] == "verified-0"
    before = daily._review_digest.cache_info()
    assert daily.payload()["status"] == "ready"
    assert daily._review_digest.cache_info().hits > before.hits
    (workflow.root / proof["run_id"] / "reports/review/production.parquet").write_bytes(b"drift")
    assert daily._load_core(daily._catalog()[0])["date"] == workflow.day
    assert daily.payload()["status"] == "blocked"
    with pytest.raises(daily.ReviewEvidenceError, match="校验码"):
        daily.payload("verified-1")
    workflow.trace.clear()
    assert daily.run_once()["status"] == "completed"
    assert "review" in workflow.trace and "accounts" not in workflow.trace and "shadow" not in workflow.trace
    assert daily.payload()["report"]["review"]["production"]["evidence"]["run_id"] == "verified-2"


def test_current_preview_survives_pinned_links_without_exposing_history_or_exports(workflow, monkeypatch):
    from my_strategy.research_workbench import daily_shadow
    seen = []

    def check(*args, **kwargs):
        preview = daily.payload()
        run = preview["report"]["run_id"]
        seen.append(run)
        assert daily.payload(run) == preview
        assert not preview["history"] and not preview["exports_ready"]
        with pytest.raises(FileNotFoundError):
            daily.payload("unrelated")
        with pytest.raises(FileNotFoundError):
            daily.handle_get(None, "/api/daily/export", f"run={run}&format=pdf")
        return {"status": "ready"}

    monkeypatch.setattr(daily_shadow, "compare", check)
    assert daily.run_once()["status"] == "completed"
    assert daily.payload(seen[0])["exports_ready"]


def test_after_core_inputs_change_withdraws_preview_and_rejects_final(workflow, monkeypatch):
    from my_strategy.research_workbench import daily_shadow

    def change(*args, **kwargs):
        assert daily.payload()["status"] == "partial"
        preview_id = daily.payload()["report"]["run_id"]
        workflow.update["pipeline"]["ledger"]["result"]["run_id"] = "changed"
        assert daily.payload()["report"] is None
        with pytest.raises(FileNotFoundError):
            daily.payload(preview_id)
        return {"status": "ready"}

    monkeypatch.setattr(daily_shadow, "compare", change)
    assert daily.run_once()["status"] == "blocked"
    assert not daily._catalog() and not daily.payload()["report"]


def test_history_gap_and_calendar_end_do_not_invent_sessions(store, monkeypatch):
    catalog = [{"date": "2026-12-16", "run_id": "old"}]
    monkeypatch.setattr(daily, "_catalog", lambda: catalog)
    monkeypatch.setattr(daily.data_update, "trading_sessions",
                        lambda: pd.DatetimeIndex(["2026-12-17", "2026-12-18"]))
    source = daily._source(store.day)
    assert not source["next_day"] and source["previous_missing"] and source["prior_run_id"] is None
    catalog.insert(0, {"date": store.day, "run_id": "new"})
    assert daily._source(store.day) == source
    catalog.append({"date": "2026-12-17", "run_id": "prior"})
    assert daily._source(store.day)["previous_missing"]
    monkeypatch.setattr(daily, "_load_core", lambda entry: entry)
    source = daily._source(store.day)
    assert source["prior_run_id"] == "prior" and not source["previous_missing"]


def test_hash_mismatch_and_export_allowlist(store):
    daily.run_once()
    downloads = []
    handler = SimpleNamespace(_send=lambda *args, **kw: downloads.append((args, kw)))
    api = "/api/daily/export"
    daily.handle_get(handler, api, "run=verified-0&format=pdf")
    assert downloads[0][0][1] == b"verified"
    for query in ("run=../secret&format=pdf", "run=verified-0&account=all&format=pdf",
                  "run=verified-0&format=xls", "run=verified-0&run=second", "account=production"):
        with pytest.raises(ValueError):
            daily.handle_get(handler, api, query)
    with pytest.raises(FileNotFoundError):
        daily.handle_get(handler, api, "run=unknown&format=pdf")
    (store.root / "verified-0/reports/daily_report.json").write_bytes(b"{}")
    assert daily.payload()["status"] == "blocked" and not daily.payload()["report"]
    with pytest.raises(ValueError, match="校验码"):
        daily.payload("verified-0")
    assert daily.run_once()["run_id"] == "verified-1"


def test_missing_download_prevents_reuse(store, monkeypatch):
    generate = daily._generate
    monkeypatch.setattr(daily, "_generate", lambda *a: dict(generate(*a), accounts={"production": {"status": "ready"}}))
    monkeypatch.setattr(daily, "FORMATS", {"pdf": "application/pdf"})
    daily.run_once()
    (store.root / "verified-0/reports/production.pdf").write_bytes(b"broken")
    assert daily.stage(store.day)["status"] == "blocked"
    assert daily.run_once()["run_id"] == "verified-1"
    assert daily.stage(store.day)["status"] == "completed"


def test_separate_replays_and_changed_production_alias(store, monkeypatch):
    channels = {k: dict(model_id=k, status="completed", end=store.day) for k in daily.ACCOUNTS}
    store.update["pipeline"]["replay"]["result"] = {"channels": channels, "end": store.day}
    assert daily.run_once()["status"] == "completed"
    assert store.calls[0]["config"]["model_id"] == "research_best"
    monkeypatch.setattr(daily, "_versions", lambda: {"production": {"revision": 2}})
    assert daily.payload()["report"] is None
    assert daily.run_once()["run_id"] == "verified-1"
    channels["research_best"].pop("model_id")
    assert daily.run_once()["status"] == "pending"


def test_regime_is_causal_and_missing_values_never_create_a_signal():
    frame = pd.DataFrame(dict(date=pd.bdate_range("2026-01-01", periods=24), benchmark_return=.002,
                              amount=50, breadth_above_ma20=.7))
    first = insights.regimes(frame)
    assert first.exposure.iloc[:19].isna().all()
    assert first.regime.iloc[19] == "强势上涨"
    frame.loc[23, ["benchmark_return", "breadth_above_ma20"]] = [-.04, .1]
    second = insights.regimes(frame)
    pd.testing.assert_frame_equal(first.iloc[:23], second.iloc[:23])
    assert second.regime.iloc[-1] == "恐慌下跌"
    frame.loc[23, "breadth_above_ma20"] = float("nan")
    assert pd.isna(insights.regimes(frame).regime.iloc[-1])
    with pytest.raises(ValueError):
        insights.regimes(pd.concat([frame, frame]))


def test_pick_returns_use_next_open_and_only_matured_labels():
    days = pd.bdate_range("2026-01-01", periods=3)
    prices = pd.DataFrame({"A": [9., 20., 30.]}, index=days)
    opening = pd.DataFrame({"A": [5., 10., 20.]}, index=days)
    trades = pd.DataFrame({"date": days[1:], "symbol": "A", "action": ["BUY", "SELL"]})
    picks = pd.DataFrame({"date": days, "stock": "A", "rank": 1})
    result = insights._outcomes(trades, prices, opening, picks, 2)
    assert result["pick_return"] == 2.0 and result["buy_return"] == 2.0
    assert result["observations"] == 1 and result["missing"] == 2
    assert result["sell_count"] == 0 and result["sell_missing"] == 1 and result["sell_return"] is None
    trades.loc[0, "action"] = "REDUCE"
    result = insights._outcomes(trades, prices, opening, picks, 2)
    assert result["sell_count"] == 1 and result["sell_return"] == 2.0
