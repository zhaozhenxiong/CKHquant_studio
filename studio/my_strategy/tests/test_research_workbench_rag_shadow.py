from contextlib import nullcontext
from datetime import datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.core.run_context import stable_hash
from my_strategy.model_registry.registry import ModelRegistry
from my_strategy.research_workbench import market_update, rag_shadow as store, rag_shadow_jobs as jobs
from my_strategy.research_workbench.runner import write_json


def _candidate(root, scope=("600001.SH",), version="test-model"):
    identity = {"scope": list(scope), "model_version": version}
    key = stable_hash(identity)[:16]
    candidate = {"schema": store.SCHEMA, "candidate_id": key, "mode": "shadow", "identity": identity,
                 "first_session": "2026-12-08", "formal_release_eligible": False}
    candidate["manifest_sha256"] = stable_hash(candidate)
    write_json(store._path(root, key), candidate)
    return candidate


def _row():
    return {"symbol": "600001.SH", "status": "ready", "eligible": True,
            "relative": {"q10": -.02, "q50": .02, "q90": .05},
            "absolute": {"q10": -.01, "q50": .025, "q90": .065}}


class Handler:
    def _json(self, status, payload):
        self.response = status, payload

    def _send(self, status, payload, content_type):
        self.response = status, payload.decode("utf-8-sig"), content_type


def test_routing_snapshots_ledger_and_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("KHQUANT_RAG_SHADOW_ROOT", str(tmp_path))
    one = _candidate(tmp_path)
    other = _candidate(tmp_path, version="other")
    key = one["candidate_id"]
    assert store.activate(key)["previous"] is None
    assert store.activate(other["candidate_id"])["previous"] == key
    assert store.rollback()["selected"] == key
    assert store.activate(key)["previous"] == other["candidate_id"]
    day = "2026-04-16"
    args = dict(rows=[_row()], metadata={"index_revision": "test"}, ledger=[{"stock": "600001.SH", "action": "BUY"}])
    first = store.publish_day(tmp_path, one, "replay", day, **args)
    assert store.publish_day(tmp_path, one, "replay", day, **args) == first
    with pytest.raises(ValueError, match="已封存"):
        store.publish_day(tmp_path, one, "replay", day, **{**args, "ledger": []})
    with pytest.raises(ValueError, match="全部锁定证券"):
        store.publish_day(tmp_path, one, "replay", "2026-04-17", **{**args, "rows": []})

    handler = Handler()
    assert store.handle_get(handler, "/api/rag-shadow/stock", "symbol=600001.SH&mode=replay")
    assert handler.response[0] == 200 and handler.response[1]["status"] == "ready"
    ledger = handler.response[1]["ledger_url"].split("?", 1)[1]
    store.handle_get(handler, "/api/rag-shadow/ledger", ledger)
    assert handler.response == (200, "stock,action\r\n600001.SH,BUY\r\n", "text/csv; charset=utf-8")
    for query in ("as_of=../../a", "as_of=2026-02-30", "mode=replay&mode=shadow", "candidate_id=bad"):
        store.handle_get(handler, "/api/rag-shadow/ledger", query)
        assert handler.response[0] == 400
    write_json(store._snapshot_path(tmp_path, key, "replay", day), {**first, "ledger": []})
    store.handle_get(handler, "/api/rag-shadow/ledger", ledger)
    assert handler.response[0] == 503


def test_stale_snapshot_and_abstention_are_not_used_as_current(tmp_path, monkeypatch):
    candidate = _candidate(tmp_path)
    store.activate(candidate["candidate_id"], root=tmp_path)
    store.publish_day(tmp_path, candidate, "shadow", "2026-12-08", rows=[_row()], ledger=[],
                      metadata={"index_revision": "old"})
    jobs._abstain(tmp_path, candidate, "2026-12-08", "旧失败")
    monkeypatch.setattr(store, "_data_dates", lambda: {"data_date": "2026-12-09", "index_date": "2026-12-09",
                                                       "index_revision": "current"})
    status = store.status(root=tmp_path)
    assert status["status"] == "waiting" and status["attempt"] is None and "旧失败" not in status["message"]
    assert store.stock_result("600001.SH", root=tmp_path)["status"] == "waiting"
    assert store.stock_result("600001.SH", as_of="2026-12-08", root=tmp_path)["status"] == "ready"
    monkeypatch.setattr(store, "_data_dates", lambda: {"data_date": "2026-12-08", "index_date": "2026-12-08",
                                                       "index_revision": "corrected"})
    assert store.stock_result("600001.SH", as_of="2026-12-08", root=tmp_path)["status"] == "waiting"


def test_gap_diagnostic_does_not_credit_missed_sessions(tmp_path, monkeypatch):
    from my_strategy.research_workbench import data_api

    c = _candidate(tmp_path)
    store.activate(c["candidate_id"], root=tmp_path)
    store.publish_day(tmp_path, c, "shadow", "2026-12-08", rows=[_row()], ledger=[], metadata={"index_revision": "old"})
    jobs._abstain(tmp_path, c, "2026-12-11", "交易日缺口")
    monkeypatch.setattr(store, "root_path", lambda: tmp_path)
    monkeypatch.setattr(store, "_data_dates", lambda: {"data_date": "2026-12-11"})
    monkeypatch.setattr(jobs, "trading_sessions", lambda: pd.bdate_range("2026-12-08", "2026-12-11"))
    assert not store.gap_evidence("2026-12-09")
    record = store.status()
    assert (record["status"], record["prospective_sessions"]) == ("abstain", 0)
    assert record["first_missing"] == "2026-12-09" and record["last_verified"] == "2026-12-08"
    text = data_api._interruption("shadow", "2026-12-11", "交易日缺口")
    assert "2026-12-09" in text and "不补记" in text
    write_json(store._snapshot_path(tmp_path, c["candidate_id"], "shadow", "2026-12-08"), {})
    assert "无法核验" in data_api._interruption("shadow", "2026-12-11", "交易日缺口")


def test_interrupted_release_has_read_only_diagnostics(tmp_path, monkeypatch):
    from my_strategy.research_workbench import rag_expert_fusion_cli as cli

    def reject(*args):
        raise ValueError("unverified")

    monkeypatch.setattr(cli.release, "status", reject)
    monkeypatch.setattr(cli.release, "signal", reject)
    monkeypatch.setattr(cli.live, "root_path", lambda: tmp_path)
    monkeypatch.setattr(cli.live, "status", lambda: dict(status="blocked", reason="冻结版本不同"))
    monkeypatch.setattr(cli.live, "_policy_sha", lambda: {"execution.py": "new"})
    lock = dict(schema=cli.live.LOCK_SCHEMA, first_session="2026-12-09", policy_sha256={"execution.py": "old"})
    write_json(tmp_path / "forward-lock.json", dict(lock, sha256=stable_hash(lock)))
    write_json(tmp_path / "forward-attempt.json", dict(as_of="2026-12-23"))
    handler = Handler()
    cli.handle_get(handler, cli.PREFIX + "status", "")
    code, result = handler.response
    assert code == 200 and result["status"] == "blocked" and result["official"] is False
    assert result["changed_methods"] == ["execution.py"]
    assert result["scheduled_first_session"] == "2026-12-09" and result["attempt_day"] == "2026-12-23"
    assert "禁止跨版本" in result["recovery"]
    for action, query in (("signal", ""), ("status", "x=1")):
        cli.handle_get(handler, cli.PREFIX + action, query)
        assert handler.response[0] == 400
    monkeypatch.setattr(cli.live, "status", lambda: dict(status="collecting"))
    with pytest.raises(ValueError):
        cli.observation_status()
    monkeypatch.setattr(cli.release, "status", lambda: {"official": True, "forward": {"status": "collecting"}})
    assert cli.observation_status() == cli.release.status()


def test_registry_prevents_generic_champion_transition(tmp_path):
    registry = ModelRegistry(tmp_path / "registry.sqlite", snapshot_path=tmp_path / "registry.json")
    registered = registry.register(name="shadow", kind=store.KIND, run_id="test-shadow")
    with pytest.raises(ValueError, match="research lifecycle"):
        registry.promote(registered.model_id)
    with pytest.raises(ValueError, match="research lifecycle"):
        registry.register(name="other shadow", kind=store.KIND, stage="champion", run_id="test-shadow")
    assert registry.champion(store.KIND) is None


def test_freeze_resumes_same_registry_entry_after_interruption(tmp_path, monkeypatch):
    from my_strategy.core import paths

    monkeypatch.setattr(paths, "ARTIFACT_ROOT", tmp_path / "archive")
    root = tmp_path / "routing"
    reference = tmp_path / "optimize"
    write_json(reference / "reports" / "rag-optimization.json", {"decision": {"state": "research_only"}})
    monkeypatch.setattr(jobs, "_sources", lambda: (tmp_path / "relative", reference))
    monkeypatch.setattr(jobs, "load_scorer", lambda *args: SimpleNamespace(manifest={"model": "archive"}))
    monkeypatch.setattr(jobs, "_roster", lambda: pd.DataFrame(index=["600001.SH"]))
    monkeypatch.setattr(store, "SCOPE_COUNT", 1)
    monkeypatch.setattr(store, "_now", lambda: datetime.fromisoformat("2026-12-07T16:00:00+08:00"))
    monkeypatch.setattr(jobs, "trading_sessions", lambda: pd.bdate_range("2026-12-07", periods=3))
    registry = ModelRegistry(tmp_path / "registry.sqlite", snapshot_path=None)

    def fail_final(path, payload):
        if path.name == "candidate.json":
            raise OSError("simulated interruption after SQLite registration")
        write_json(path, payload)

    monkeypatch.setattr(jobs, "write_json", fail_final)
    with pytest.raises(OSError, match="simulated interruption"):
        jobs.freeze_candidate(root=root, registry=registry)
    original, = registry.entries(kind=store.KIND)
    monkeypatch.setattr(jobs, "write_json", write_json)
    result = jobs.freeze_candidate(root=root, registry=registry)
    assert result["registry_model_id"] == original.model_id and result["first_session"] == "2026-12-08"
    assert len(registry.entries(kind=store.KIND)) == 1


def test_capture_idempotence_settlement_and_missing_session(tmp_path, monkeypatch):
    from my_strategy.core import paths

    candidate = _candidate(tmp_path / "routing")
    root = tmp_path / "routing"
    store.activate(candidate["candidate_id"], root=root)
    calendar = pd.bdate_range("2026-12-08", periods=5)
    trading_day = "2026-12-08"
    revision = "a" * 64
    monkeypatch.setattr(paths, "ARTIFACT_ROOT", tmp_path / "archive")
    monkeypatch.setattr(store, "_now", lambda: datetime.fromisoformat(trading_day + "T16:00:00+08:00"))
    monkeypatch.setattr(store, "input_root", lambda: tmp_path / "inputs")
    monkeypatch.setattr(jobs, "source_readiness", lambda **_: {"status": "blocked"})
    monkeypatch.setattr(jobs, "trading_sessions", lambda: calendar)
    monkeypatch.setattr(jobs, "_scorer", lambda _: None)
    monkeypatch.setattr(jobs, "_roster", lambda: pd.DataFrame({"delist_date": pd.NaT}, index=["600001.SH"]))
    monkeypatch.setattr(store, "_data_dates", lambda: {"data_date": trading_day, "index_date": trading_day,
                                                       "index_revision": revision})
    monkeypatch.setattr(jobs, "raw_db_path", lambda: tmp_path / "raw.sqlite")
    record = {"schema": market_update.SCHEMA, "status": "completed", "target_date": trading_day,
              "coverage": {"passed": True}, "raw_db_path": str(tmp_path / "raw.sqlite")}

    def trusted_inputs(_, *, day, **kwargs):
        frame = pd.DataFrame([{**_row(), "stock": "600001.SH", "date": pd.Timestamp(day),
                              "signal_eligible": True, "ineligible_reason": "", "trade_open": 10.5,
                              "trade_close": 10., "volume": 2_000_000., "amount": 20_000_000.,
                              "prev_trade_close": 10., "has_trade_price": True, "industry": "test",
                              "board": "sh_main", "market_status": "tradable", "source": "fixture"}])
        following = calendar[calendar > pd.Timestamp(day)][0].date().isoformat()
        return frame.drop(columns=["symbol", "status", "eligible", "relative", "absolute"]), {
            "benchmark_close": 4500., "calendar": calendar.strftime("%Y-%m-%d").tolist(), "next_session": following,
        }

    monkeypatch.setattr(jobs, "load_daily_bundle", trusted_inputs)
    monkeypatch.setattr(jobs, "score_day", lambda _, raw, __: raw[["stock", "date"]].assign(
        q10=-.02, q50=.02, q90=.05, absolute_q10=-.01, absolute_q50=.025, absolute_q90=.065, rag_available=True,
    ))
    assert jobs.capture(trading_day, root=root, update=record)["status"] == "abstain"
    write_json(store.input_root() / trading_day / "manifest.json", {})
    first = jobs.capture(trading_day, root=root, update=record)
    assert first["status"] == "completed", first
    assert jobs.capture(trading_day, root=root, update=record) == first
    planned = store.stock_result("600001.SH", root=root)
    assert planned["intents"]["normal"][0]["side"] == "BUY"
    assert planned["execute_date"] == "2026-12-09" and "ledger_url" not in planned
    trading_day = "2026-12-09"
    record["target_date"] = trading_day
    write_json(store.input_root() / trading_day / "manifest.json", {})
    second = jobs.capture(trading_day, root=root, update=record)
    assert second["status"] == "completed", second
    settled = store._snapshot(root, candidate["candidate_id"], "shadow", trading_day)
    assert {row["cost_scenario"] for row in settled["ledger"]} == {"normal", "double"}
    assert {(row["signal_date"], row["date"], row["open"]) for row in settled["ledger"]} == {
        ("2026-12-08", "2026-12-09", 10.5),
    }
    assert settled["metadata"]["settlement"]["accounting"]["status"] == "blocked"
    trading_day = "2026-12-11"
    record["target_date"] = trading_day
    write_json(store.input_root() / trading_day / "manifest.json", {})
    third = jobs.capture(trading_day, root=root, update=record)
    assert third["status"] == "abstain" and "交易日缺口" in third["message"]
    assert store.status(root=root)["engineering_shadow_days"] == 2


def test_sealed_holdout_cannot_enter_engineering_replay(tmp_path):
    with pytest.raises(ValueError, match="2026-07-28"):
        jobs.replay("2026-04-01", "2026-07-29", root=tmp_path)


def test_verified_market_refresh_routes_shadow_after_index(tmp_path, monkeypatch):
    from my_strategy.research_workbench import evidence_store, expert_joint_evolution

    trace = []
    monkeypatch.setenv("KHQUANT_RAG_SHADOW_ROOT", str(tmp_path))
    write_json(tmp_path / "routing.json", {})
    write_json(tmp_path / "index", {})
    result = {"job_id": "market-shadow-test", "target_date": "2026-12-08", "status": "completed",
              "coverage": {"passed": True}}
    monkeypatch.setattr(market_update, "_run_locked", lambda *args, **kwargs: result)
    monkeypatch.setattr(market_update, "pipeline_lock", nullcontext)
    monkeypatch.setattr(market_update, "update_lock", nullcontext)
    monkeypatch.setattr(market_update, "result_directory", lambda config=None: tmp_path / "receipts")
    monkeypatch.setattr(market_update, "input_revision", lambda: {})
    monkeypatch.setattr(market_update, "_notify_fusion", lambda result: {})
    monkeypatch.setattr(expert_joint_evolution, "refresh_replay", lambda day: {"status": "skipped"})
    monkeypatch.setattr(expert_joint_evolution, "_state", lambda: {"enabled": True})
    monkeypatch.setattr(expert_joint_evolution, "notify_update", lambda _: trace.append("existing"))
    monkeypatch.setattr(evidence_store, "index_path", lambda: tmp_path / "index")
    monkeypatch.setattr(evidence_store, "refresh", lambda day:
                        trace.append("index") or {"status": "ready", "latest_date": day})
    monkeypatch.setattr(jobs, "notify_update", lambda _: trace.append("shadow"))
    market_update.run_market_update("market-shadow-test", result["target_date"])
    assert trace == ["index", "existing", "shadow"]
    trace.clear()
    result["coverage"]["passed"] = False
    market_update.run_market_update("market-shadow-test", result["target_date"])
    assert trace == []


def test_source_refresh_catches_up_without_overwriting_prior_evidence(tmp_path, monkeypatch):
    from my_strategy.core import paths
    from my_strategy.research_workbench import rag_shadow_inputs as inputs

    monkeypatch.setattr(paths, "ARTIFACT_ROOT", tmp_path / "archive")
    monkeypatch.setattr(market_update, "update_lock", nullcontext)
    monkeypatch.setattr(inputs, "trading_sessions", lambda: pd.bdate_range("2026-12-04", "2026-12-09"))
    monkeypatch.setattr(store, "_data_dates", lambda: {"data_date": "2026-12-08"})
    calls = []

    def acquire(start, end, stage):
        calls.append((start, end))
        write_json(stage / "manifest.json", {"start": start, "end": end})
        return {"status": "completed"}

    def publish(stage, root, version):
        out = tmp_path / version
        write_json(out / "manifest.json", store._read(stage / "manifest.json"))
        calls.append("published")
        return out

    monkeypatch.setattr(inputs, "update_tail", acquire)
    monkeypatch.setattr(inputs, "_publish_tail_evidence", publish)
    evidence = {"hfq": "2026-12-04", "execution_reference": "2026-12-07", "benchmark": "2026-12-08"}
    inputs.refresh_sources("2026-12-08", evidence)
    assert calls == [("2026-12-07", "2026-12-08"), "published"]
    calls.clear()
    monkeypatch.setattr(store, "_data_dates", lambda: {"data_date": "2026-12-09"})
    with pytest.raises(ValueError, match="原价日线仓已切换"):
        inputs.refresh_sources("2026-12-08", evidence)
    assert calls == [("2026-12-07", "2026-12-08")]
