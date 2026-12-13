from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.latent_quant.domestic_runner import _sha
from my_strategy.research_workbench import rag_expert_fusion as fusion
from my_strategy.research_workbench import rag_expert_fusion_live as live
from my_strategy.research_workbench.runner import write_json


@pytest.fixture
def shadow(tmp_path, monkeypatch):
    stocks = [f"60000{n}.SH" for n in range(6)]
    roster = pd.DataFrame({"delist_date": pd.NaT}, index=pd.Index(stocks, name="stock"))
    days = pd.bdate_range("2026-12-08", periods=65)
    flag = {"stamp": datetime.fromisoformat("2026-12-07T18:00:00+08:00"), "raw_date": "2026-12-07",
            "index_revision": "a" * 64, "index_date": None, "missing_rag": False}
    registry = tmp_path / "runs"

    def new_context(*, as_of_date, **kwargs):
        run_id = "live-fixture-" + as_of_date
        run = registry / run_id
        run.mkdir(parents=True, exist_ok=True)

        def subdir(name):
            path = run / name
            path.mkdir(exist_ok=True)
            return path

        return SimpleNamespace(run_id=run_id, subdir=subdir, write_metadata=lambda metadata: None)

    def dated(stamp):
        day = pd.Timestamp(stamp)
        rows = pd.DataFrame({"date": day, "stock": stocks, "signal_eligible": True,
                             "has_trade_price": True, "trade_open": 10., "trade_close": 10., "volume": 5_000_000.,
                             "amount": 50_000_000., "industry": [f"group{i}" for i in range(6)], "board": "main",
                             "market_status": "tradable", "source": "raw", "suspended": False,
                             "provider_preclose": 10.})
        expert = rows[["date", "stock"]].assign(knn_score=range(6), multimodal_score=range(6))
        rag = rows[["date", "stock"]].assign(rag_score=range(6), absolute_q50=.02,
                                              rag_available=not flag["missing_rag"])
        return rows, expert, rag

    def read_rag(locked, day, dates, now):
        raw, _, rag = dated(day)
        return raw, rag, {"benchmark_close": 4000., "snapshot_sha256": "b" * 64, "observed_at": now.isoformat()}

    def read_expert(locked, day, market, benchmark_close):
        return dated(day)[1], {"release_id": fusion.BASE_EXPERT_RELEASE, "model_fold": "historical_replay"}

    def fresh_expert(locked, day):
        raw, expert, _ = dated(day)
        return raw, raw[["date", "stock", "market_status", "source"]].iloc[:0], expert, {"benchmark_close": 4000.}

    def market_proof(day):
        return {"schema": "khquant_market_update_v1", "target_date": day, "status": "completed",
                "coverage": {"passed": True}, "raw_db_path": str(tmp_path / "raw.db"), "job_id": "fixture",
                "finished_at": day + "T16:02:00+08:00"}

    def move(day, hour="17:00:00"):
        flag["stamp"] = datetime.fromisoformat(f"{day}T{hour}+08:00")
        flag["raw_date"] = day

    monkeypatch.setattr(live, "trading_sessions", lambda: days)
    monkeypatch.setattr(live, "_now", lambda: flag["stamp"])
    monkeypatch.setattr(live, "artifact_run_dir", lambda path, create=False: registry / path)
    monkeypatch.setattr(live, "create_run_context", new_context)
    monkeypatch.setattr(live, "raw_db_path", lambda: tmp_path / "raw.db")
    monkeypatch.setattr(live, "_rag_for_day", read_rag)
    monkeypatch.setattr(live, "_expert_for_day", read_expert)
    monkeypatch.setattr(live, "_fresh_expert", fresh_expert)
    monkeypatch.setattr(live.rag_shadow_jobs, "_roster", lambda: roster)
    monkeypatch.setattr(live.rag_shadow, "SCOPE_COUNT", len(stocks))
    monkeypatch.setattr(live.rag_shadow, "_data_dates", lambda: {"data_date": flag["raw_date"], "index_date": flag["index_date"] or flag["raw_date"],
                                                               "index_revision": flag["index_revision"]})
    report = registry / "study-fixture" / "reports" / "rag-expert-fusion-development.json"
    record = {"schema": live.DEVELOPMENT_SCHEMA, "run_id": "study-fixture", "base_expert_release": fusion.BASE_EXPERT_RELEASE,
              "base_expert_version": fusion.BASE_EXPERT_VERSION, "rag_candidate_id": fusion.RAG_VERSION,
              "development_cutoff": fusion.DEVELOPMENT_CUTOFF, "scope": stocks, "capture_gate_eligible": True,
              "spec": {"method_sha256": live._policy_sha()},
              "sessions": 343, "baseline": {"double": {"sessions": 343, "net_return": -0.203}},
              "development": {"B": {"costs": {"double": {"sessions": 343, "net_return": -0.026}}}},
              "decision": {"state": "development_gate_passed", "winner": "B"}}
    write_json(report, record)
    return SimpleNamespace(root=tmp_path / "forward", report=report, record=record, flag=flag, move=move,
                           market_proof=market_proof, days=days)


def test_no_forward_lock_without_net_return_improvement(shadow):
    write_json(shadow.report, {**shadow.record,
                              "development": {"B": {"costs": {"double": {"sessions": 343, "net_return": -0.25}}}}})
    with pytest.raises(ValueError, match="未超过基线"):
        live.lock(shadow.report, root=shadow.root)
    assert live.status(root=shadow.root)["status"] == "not_locked"
    assert live.accept(root=shadow.root)["status"] == "blocked"


def test_capture_binds_same_day_native_plans_quotes_and_recovery(shadow):
    locked = live.lock(shadow.report, root=shadow.root)
    assert live.lock(shadow.report, root=shadow.root) == locked
    assert locked["first_session"] == "2026-12-08"
    first = "2026-12-08"
    shadow.move(first, "14:30:00")
    assert live.capture(first, root=shadow.root, update=shadow.market_proof(first))["status"] == "abstain"
    shadow.move(first)
    snap = live.capture(first, root=shadow.root, update=shadow.market_proof(first))
    assert snap["status"] == "captured", snap
    assert snap["sequence"] == 1 and snap["next_session"] == "2026-12-09"
    result = live.signal(root=shadow.root)
    assert result["status"] == "ready" and len(result["rows"]) == 6
    assert result["plans"]["arms"]["B"]["normal"]["intents"]
    assert not result["plans"]["arms"]["B"]["normal"]["settled_fills"]
    shadow.flag["index_revision"] = "d" * 64
    assert live.signal(root=shadow.root)["status"] == "abstain"
    shadow.flag["index_revision"] = "a" * 64
    second = "2026-12-09"
    shadow.move(second)
    assert live.capture(first, root=shadow.root) == snap
    assert live.signal(root=shadow.root)["status"] == "abstain"
    second_snap = live.capture(second, root=shadow.root, update=shadow.market_proof(second))
    assert second_snap["status"] == "captured", second_snap
    assert second_snap["previous_sha256"] == snap["sha256"]
    filled = live.signal(root=shadow.root)["plans"]["arms"]["B"]["normal"]["settled_fills"]
    assert filled and {item["signal_date"] for item in filled} == {first}
    assert live.status(root=shadow.root)["prospective_sessions"] == 2
    assert live.accept(root=shadow.root)["status"] == "blocked"


def test_missing_or_stale_source_cannot_create_cash_signal_or_fill_gap(shadow):
    live.lock(shadow.report, root=shadow.root)
    first = "2026-12-08"
    shadow.move(first)
    shadow.flag["missing_rag"] = True
    assert live.capture(first, root=shadow.root, update=shadow.market_proof(first))["status"] == "abstain"
    shadow.flag["missing_rag"] = False
    assert live.status(root=shadow.root)["prospective_sessions"] == 0
    shadow.move("2026-12-09")
    assert live.status(root=shadow.root)["status"] == "missing_session"
    assert live.capture("2026-12-09", root=shadow.root, update=shadow.market_proof("2026-12-09"))["status"] == "abstain"
    assert live.capture(first, root=shadow.root, update=shadow.market_proof(first))["status"] == "abstain"
    assert not (shadow.root / "forward-captures").is_dir()


def test_journal_mutation_blocks_read_and_release(shadow):
    live.lock(shadow.report, root=shadow.root)
    day = "2026-12-08"
    shadow.move(day)
    assert live.capture(day, root=shadow.root, update=shadow.market_proof(day))["status"] == "captured"
    evidence = shadow.root / "forward-captures" / day / "market.parquet"
    evidence.write_bytes(b"corrupt")
    assert live.status(root=shadow.root)["status"] == "blocked"
    assert live.signal(root=shadow.root)["status"] == "abstain"
    with pytest.raises(ValueError, match="摘要不符"):
        live.verify_acceptance(root=shadow.root)


def test_policy_change_cannot_open_or_continue_an_evidence_window(shadow, monkeypatch):
    digest = live._policy_sha()
    write_json(shadow.report, {**shadow.record, "spec": {"method_sha256": {}}})
    with pytest.raises(ValueError, match="与已验收的开发方法不同"):
        live.lock(shadow.report, root=shadow.root)
    write_json(shadow.report, shadow.record)
    record = live.lock(shadow.report, root=shadow.root)
    assert record["policy_sha256"] == digest
    assert live.status(root=shadow.root)["development_run_id"] == shadow.record["run_id"]
    monkeypatch.setattr(live, "_policy_sha", lambda: {**digest, "rag_expert_fusion.py": "f" * 64})
    assert live.status(root=shadow.root)["status"] == "blocked"


def test_action_coverage_accepts_only_authoritative_exact_bound_files(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "DATA_ROOT", tmp_path)
    trusted = tmp_path / "metadata" / "exchange_corporate_actions"
    trusted.mkdir(parents=True)
    file = trusted / "exchange-notices.csv"
    file.write_text("notice_id\nexchange-fixture\n", encoding="utf-8")
    manifest = trusted / "coverage.json"
    fields = {"schema": live.ACTION_SCHEMA, "scope": ["600001.SH"], "complete": True, "from_date": "2026-12-08",
              "through": "2026-12-09", "events": [], "files": {file.name: _sha(file)}}
    write_json(manifest, fields)
    assert live._actions(manifest, {"scope": ["600001.SH"]})["sha256"] == _sha(manifest)
    file.write_bytes(b"unverified")
    with pytest.raises(ValueError, match="摘要不符"):
        live._actions(manifest, {"scope": ["600001.SH"]})
    external = Path(tmp_path / "copy.json")
    write_json(external, fields)
    with pytest.raises(ValueError, match="交易所公司行动目录"):
        live._actions(external, {"scope": ["600001.SH"]})


def test_approved_outage_preserves_account_and_produces_explicit_fallback(shadow, monkeypatch):
    monkeypatch.setattr(live, "REQUIRED_SESSIONS", 2)
    live.lock(shadow.report, root=shadow.root)
    first = "2026-12-08"
    shadow.move(first)
    assert live.capture(first, root=shadow.root, update=shadow.market_proof(first))["status"] == "captured"
    next_date = "2026-12-09"
    shadow.move(next_date)
    shadow.flag["index_date"] = first
    assert live.capture(next_date, root=shadow.root, update=shadow.market_proof(next_date))["status"] == "abstain"
    monkeypatch.setattr(live, "_approved_fallback", lambda root, locked: True)
    snap = live.capture(next_date, root=shadow.root, update=shadow.market_proof(next_date))
    assert snap["status"] == "captured", snap
    assert snap["mode"] == "degraded_68_32" and snap["coverage"]["paired_rows"] == 0
    ready = live.signal(root=shadow.root)
    filled = ready["plans"]["arms"]["B"]["double"]["settled_fills"]
    assert filled and {row["signal_date"] for row in filled} == {first}
    assert ready["mode"] == "degraded_68_32" and ready["status"] == "ready"
    progress = live.status(root=shadow.root)
    assert progress["prospective_sessions"] == 1 and progress["shadow_sessions"] == 2
    assert progress["degraded_sessions"] == 1
    assert "降级日" in live.accept(root=shadow.root)["reason"]


def test_full_journal_requires_separate_corporate_action_verification(shadow, monkeypatch):
    from my_strategy.research_workbench import rag_expert_fusion_risk as risk

    monkeypatch.setattr(live, "REQUIRED_SESSIONS", 2)
    monkeypatch.setattr(risk, "FORWARD_SESSIONS", 2)
    monkeypatch.setattr(risk, "BLOCK_SESSIONS", 1)
    locked = live.lock(shadow.report, root=shadow.root)
    for day in ("2026-12-08", "2026-12-09"):
        shadow.move(day)
        assert live.capture(day, root=shadow.root, update=shadow.market_proof(day))["status"] == "captured"
    report = live.accept(root=shadow.root)
    assert report["status"] == "blocked" and report["lock_sha256"] == locked["sha256"]
    assert report["accounting"]["reason"] == "unverified_corporate_action_coverage"
    assert report["gate"]["checks"]["cash_equity_and_next_open_verified"]
    assert not report["gate"]["checks"]["corporate_action_and_recovery_reconciled"]
    assert report["pending_execution_date"] == "2026-12-10"
    assert report == live.accept(root=shadow.root)
    with pytest.raises(ValueError, match="尚未取得独立前瞻"):
        live.verify_acceptance(root=shadow.root)


def test_fallback_accepts_dated_exchange_delisting_but_rejects_unexplained_gap(shadow, monkeypatch):
    day = "2026-12-08"
    symbols = shadow.record["scope"]
    raw, known, _, _ = live._fresh_expert({}, day)
    missing = symbols[-1]
    raw = raw.loc[~raw["stock"].eq(missing)]
    with pytest.raises(ValueError, match="停牌状态"):
        live._fallback_market(raw, known, symbols, day)
    roster = live.rag_shadow_jobs._roster().assign(source="sse_delisting", source_url="https://www.sse.com.cn/")
    roster.loc[missing, "delist_date"] = pd.Timestamp("2025-12-05")
    monkeypatch.setattr(live.rag_shadow_jobs, "_roster", lambda: roster)
    fallback = live._fallback_market(raw, known, symbols, day).set_index("stock")
    assert fallback.loc[missing, "market_status"] == "delisted"
    assert not fallback.loc[missing, "signal_eligible"]
