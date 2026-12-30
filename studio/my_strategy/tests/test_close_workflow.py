"""Stock-day coverage and recovery regressions for the close worker."""

from contextlib import nullcontext
from datetime import datetime

import pandas as pd
import pytest

from my_strategy.research_workbench import data_api, expert_joint_evolution as evolution


def test_incomplete_days_are_not_skipped_and_nontrading_is_not_a_quote():
    from my_strategy.research_workbench.close_tail import summarize

    days = pd.to_datetime(["2026-12-14", "2026-12-15"])
    rows = pd.DataFrame({
        "date": days.repeat(3), "stock": ["a", "b", "c"] * 2,
        "raw_trade_verified": [True, True, False] * 2,
        "reference_verified": [True, False, False, False, True, False],
        "hfq_verified": [True, True, False, True, False, False],
    })
    first, last = summarize(rows, days)
    assert first["missing_reference"] == ["b"] and first["traded"] == 2
    assert last["missing_reference"] == ["a"] and last["missing_hfq"] == ["b"]
    assert last["reference"] == last["hfq"] == 1


def test_same_failed_replay_does_not_relaunch_each_heartbeat(monkeypatch, tmp_path):
    from my_strategy.research_workbench import direct_release, expert_full_rag_auto as auto

    monkeypatch.setattr(direct_release, "enabled", lambda: False)

    day = "2026-12-15"
    raw = tmp_path / "raw.db"
    monkeypatch.setattr(evolution, "_STATE", tmp_path / "state.json")
    monkeypatch.setattr(evolution, "raw_db_path", lambda: raw)
    monkeypatch.setattr(evolution.latent_api, "_submission", nullcontext)
    monkeypatch.setattr(auto, "evidence_key", lambda _: "proof")
    monkeypatch.setattr(evolution.expert_tail_replay, "input_revision", lambda: {"ref": "incomplete"})
    launched = []
    monkeypatch.setattr(evolution, "_launch", lambda value: launched.append(value))
    evolution._save({"enabled": True, "rag_round_enabled": True, "rag_day": day, "rag_fingerprint": "proof",
                     "rag_replay_pending": day, "failed_inputs": evolution.stable_hash({"ref": "incomplete"})})
    receipt = {"status": "partial", "target_date": day, "raw_db_path": str(raw), "coverage": {"passed": True}}
    evolution.notify_update(receipt)
    assert not launched
    monkeypatch.setattr(evolution.expert_tail_replay, "input_revision", lambda: {"ref": "repaired"})
    evolution.notify_update(receipt)
    assert len(launched) == 1


def test_late_source_gets_its_own_bounded_retry_window():
    day = "2026-12-15"
    jobs = [{"target_date": day, "origin": "scheduled", "status": "partial",
             "updated_at": f"{day}T15:{minute:02}:00+08:00",
             "result": {"coverage": {"passed": True}, "pipeline": {"tail": {"status": "failed"}}}}
            for minute in [0, 10, 30]]
    assert not data_api._scheduled_due(jobs, day, datetime.fromisoformat(day + "T15:31:00+08:00"))
    assert data_api._scheduled_due(jobs, day, datetime.fromisoformat(day + "T17:00:00+08:00"))
    assert not data_api._scheduled_due(jobs * 4, day, datetime.fromisoformat(day + "T23:00:00+08:00"))


def test_interrupted_ledger_gets_its_own_attempts_after_late_tail():
    day = "2026-12-18"
    common = dict(target_date=day, origin="scheduled", status="partial")
    jobs = [dict(common, updated_at=f"{day}T{stamp}:00+08:00",
                 result={"pipeline": {"tail": {"status": "failed"}}})
            for stamp in ("15:00", "15:39", "15:58", "16:33")]
    for stamp in ("17:45", "18:00", "18:15"):
        jobs.append(dict(common, updated_at=f"{day}T{stamp}:00+08:00",
                         result={"interrupted": True, "pipeline": {
                             "tail": {"status": "completed"}, "ledger": {"status": "running"}}}))
        now = datetime.fromisoformat(day + "T19:00:00+08:00")
        assert data_api._scheduled_due(jobs, day, now) == (stamp != "18:15")


def test_interrupted_validation_preserves_only_unresolved_tail_retry(monkeypatch):
    day = "2026-12-17"
    common = {"target_date": day, "origin": "scheduled"}
    prior = [{**common, "status": "partial", "updated_at": f"{day}T{stamp}+08:00",
              "result": {"pipeline": {"tail": {"status": "failed", "message": "成交参考待补"}}}}
             for stamp in ("15:28:52", "15:47:42")]
    monkeypatch.setattr(data_api, "_result", lambda job: None)
    lost = data_api._derive({**common, "status": "running", "updated_at": day + "T16:04:04+08:00",
                             "result": {"phase": "validation", "status": "running"}})
    jobs = [*prior, lost]
    retry = data_api._tail_retry(jobs, day)
    assert retry["attempts"] == 3 and retry["max_attempts"] == 6
    assert retry["last_error"] == "成交参考待补"
    assert not data_api._scheduled_due(jobs, day, datetime.fromisoformat(day + "T16:34:03+08:00"))
    due = datetime.fromisoformat(day + "T16:34:04+08:00")
    assert data_api._scheduled_due(jobs, day, due)
    assert not data_api._scheduled_due(jobs + [lost] * 3, day, datetime.fromisoformat(day + "T23:00:00+08:00"))
    resolved = {**prior[-1], "result": {"pipeline": {"tail": {"status": "completed"}}}}
    assert not data_api._scheduled_due([lost, resolved, prior[0]], day, due)
    ordinary = {**lost, "result": {"status": "failed", "error": "最新行情不可用"}}
    assert not data_api._scheduled_due([*prior, ordinary], day, due)
    recovered = {**resolved, "updated_at": day + "T17:45:00+08:00", "status": "completed",
                 "result": {**resolved["result"], "coverage": {"passed": True}}}
    finished = data_api._tail_retry([*jobs, lost, recovered], day)
    assert finished == {"attempts": 5, "max_attempts": 6, "next_retry_at": None, "last_error": None}


def test_joint_failure_waits_for_changed_inputs_and_keeps_paths_private(tmp_path, monkeypatch):
    day = "2026-12-15"
    monkeypatch.setattr(evolution, "_STATE", tmp_path / "state.json")
    monkeypatch.setattr(evolution, "raw_db_path", lambda: tmp_path / "raw.db")
    monkeypatch.setattr(evolution.latent_api, "_submission", nullcontext)
    monkeypatch.setattr(evolution, "active_hybrid_fallback", lambda: None)
    monkeypatch.setattr(evolution.expert_tail_replay, "input_revision", lambda: {"path": "private"})
    monkeypatch.setattr(evolution, "_prepare", lambda _: (_ for _ in ()).throw(ValueError("bad data")))
    monkeypatch.setattr(evolution, "_launch", lambda _: pytest.fail("unchanged failed input"))
    evolution._save({"enabled": True, "pending_date": day})
    evolution._run()
    assert evolution._state()["state"] == "failed"
    assert "failed_inputs" not in evolution.status()
    evolution.notify_update({"target_date": day, "status": "completed", "raw_db_path": str(tmp_path / "raw.db"),
                             "coverage": {"passed": True}})


@pytest.mark.parametrize("invalid", ["missing", "wrong_price"])
def test_incomplete_reference_is_not_published_and_retry_only_fetches_gap(tmp_path, monkeypatch, invalid):
    from my_strategy.research_workbench import close_tail, market_update, tail_adjustment

    target = "2026-12-15"
    days = pd.to_datetime([target])
    stocks = ["000001.SZ", "000002.SZ"]
    roster = pd.DataFrame({"stock": stocks, "list_date": pd.Timestamp("2010-01-01"), "delist_date": pd.NaT,
                           "exchange": "SZ", "board": "sz_main"}).set_index("stock")
    raw = pd.DataFrame({"stock": stocks, "date": days[0], "volume": 100, "amount": 1000,
                        "turnover": 1., "source": "mock", "has_trade_price": 1,
                        **{f"trade_{k}": 10. for k in ("open", "high", "low", "close")}})
    archive = tmp_path / "roster.csv"
    roster.to_csv(archive)
    root = tmp_path / "tail"
    root.mkdir()
    raw_db = tmp_path / "warehouse.db"
    raw_db.touch()
    replay = close_tail.replay
    hfq, klc = (root / name for name in tail_adjustment.EVIDENCE_FILES)
    historical = dict(stock=stocks[0], date="2026-12-14", open=10., high=10., low=10., close=10.)
    pd.DataFrame([dict(historical, hfq_factor=1., factor_effective_date="2010-01-01",
                       raw_price_source="mock")]).to_parquet(hfq)
    pd.DataFrame([dict(historical, volume=100, amount=1000, preclose=10., source="mock")]).to_parquet(klc)
    monkeypatch.setattr(replay, "TAIL_HFQ", hfq)
    monkeypatch.setattr(replay, "TAIL_REFERENCE", klc)
    monkeypatch.setattr(replay, "_tail_status", lambda *a, **kw: pd.DataFrame(columns=["date", "stock"]))
    monkeypatch.setattr(replay, "_preflight_prices", lambda *a, **kw: None)
    monkeypatch.setattr(close_tail, "_inputs", lambda *a: (raw, roster, days))
    monkeypatch.setattr(close_tail, "ARTIFACT_RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(market_update, "raw_db_path", lambda: raw_db)
    monkeypatch.setattr(tail_adjustment, "raw_db_path", lambda: raw_db)
    monkeypatch.setitem(tail_adjustment._ARCHIVE, "roster", archive)
    monkeypatch.setattr(tail_adjustment, "_read_bars",
                        lambda db, codes, *a: raw.loc[raw.stock.isin(codes)].copy())
    fetched = []

    def fetch(stock, start, end, *, hfq, reference):
        fetched.append(stock)
        assert reference and hfq == (fetched.count(stock) == 1)
        ref = [dict(historical, stock=stock, date=target, volume=100, amount=1000, preclose=10., source="mock")]
        if stock == stocks[1] and fetched.count(stock) == 1:
            if invalid == "missing":
                ref = []  # valid HTTP response, source has not posted the close yet
            else:
                ref[0].update(high=11., close=11.)
        factors = [{"stock": stock, "effective_date": "2010-01-01", "hfq_factor": 1.}] if hfq else []
        return factors, ref, {"status": "ok"}

    monkeypatch.setattr(tail_adjustment, "_fetch", fetch)
    with pytest.raises(close_tail.PendingCoverage, match="仍缺 1 条") as pending:
        close_tail.ensure(target, target)
    staged = pending.value.staged
    assert staged["date"] == target and staged["days"][0]["missing_reference"] == [stocks[1]]
    assert staged["days"][0]["reference"] == 1 and "1/2" in staged["message"]
    assert not (root / "current.json").exists()
    result = close_tail.ensure(target, target)
    assert result["status"] == "completed" and result["days"][0]["reference"] == 2
    assert fetched.count(stocks[0]) == 1 and fetched.count(stocks[1]) == 2
    pointer = (root / "current.json").read_bytes()
    assert close_tail.ensure(target, target)["status"] == "completed"
    assert (root / "current.json").read_bytes() == pointer and len(fetched) == 3
