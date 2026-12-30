"""Independent read-only corporate action review for immutable RAG shadow snapshots."""

import hashlib

import pandas as pd
import pytest

from my_strategy.core.run_context import stable_hash
from my_strategy.research_workbench import (
    rag_expert_fusion_live as live, rag_shadow as store, rag_shadow_accounting, rag_shadow_jobs as jobs,
)
from my_strategy.research_workbench.runner import write_json


DAYS = ["2026-12-24", "2026-12-25", "2026-12-28"]
STOCK = "688310.SH"


@pytest.fixture
def shadow(tmp_path, monkeypatch):
    root = tmp_path / "shadow"
    monkeypatch.setattr(live, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(jobs, "trading_sessions", lambda: pd.DatetimeIndex(DAYS))
    monkeypatch.setattr(store, "_data_dates", lambda: {
        "data_date": DAYS[-1], "index_date": DAYS[-1], "index_revision": "same",
    })
    identity = {"scope": [STOCK], "model_version": "test"}
    key = stable_hash(identity)[:16]
    candidate = {"schema": store.SCHEMA, "candidate_id": key, "mode": "shadow", "identity": identity,
                 "first_session": DAYS[0], "formal_release_eligible": False}
    candidate["manifest_sha256"] = stable_hash(candidate)
    write_json(store._path(root, key), candidate)
    store.activate(key, root=root)
    for i, day in enumerate(DAYS):
        checks = {"cash_verified": True, "equity_verified": True, "next_session_verified": True,
                  "decisions": {"verified": True, "fills": i}}
        settlement = {"first_session": DAYS[0], "observed_through": day, "sessions": i + 1,
                      "verification": {"normal": checks, "double": checks},
                      "accounting": {"status": "blocked", "reason": "unverified_corporate_action_coverage"}}
        ledger = [{"cost_scenario": cost, "date": day, "symbol": STOCK, "signal_date": DAYS[i - 1],
                   "action": "BUY" if i == 1 else "SELL", "shares": shares,
                   "position_before": 0 if i == 1 else shares, "position_after": shares if i == 1 else 0}
                  for cost, shares in (("normal", 200), ("double", 100))] if i else []
        store.publish_day(root, candidate, "shadow", day, ledger=ledger,
                          rows=[{"symbol": STOCK, "status": "abstain", "reason": "test"}],
                          metadata={"index_revision": "same", "settlement": settlement if i else None})
    return root


def _certificate(**changes):
    source = live.DATA_ROOT / "metadata" / "exchange_corporate_actions" / "notices.csv"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"test evidence")
    write_json(source.with_name("coverage.json"), {
        "schema": live.ACTION_SCHEMA, "scope": [STOCK], "complete": True,
        "from_date": DAYS[0], "through": DAYS[-1], "events": [],
        "files": {source.name: hashlib.sha256(source.read_bytes()).hexdigest()}, **changes,
    })
    return source


def test_late_evidence_rechecked_without_touching_sealed_records(shadow):
    def sealed_records():
        return {path: path.read_bytes() for path in shadow.rglob("*.json")}

    before = sealed_records()
    summary = store.status(root=shadow)
    review = summary["accounting_review"]
    assert summary["status"] == "ready" and review["status"] == "blocked"
    assert review["reason"] == "unverified_corporate_action_coverage"
    assert DAYS[0] in review["message"] and DAYS[-1] in review["message"]
    assert store.stock_result(STOCK, root=shadow, as_of=DAYS[0])["accounting_review"]["status"] == "waiting"
    source = _certificate()
    row = store.stock_result(STOCK, root=shadow, as_of=DAYS[-1])
    assert row["accounting"]["status"] == "blocked" and row["accounting_review"]["status"] == "verified"
    assert row["accounting_review"] == store.status(root=shadow)["accounting_review"]
    source.write_bytes(b"tampered")
    assert store.status(root=shadow)["accounting_review"]["status"] == "blocked"
    assert before == sealed_records()


def test_dividends_use_record_date_holdings_even_after_sale(shadow):
    _certificate(events=[{"event_id": "div", "stock": STOCK, "kind": "cash_dividend", "cash_per_share": .5,
                          "record_date": DAYS[1], "effective_date": DAYS[2]}])
    review = store.status(root=shadow)["accounting_review"]
    assert review["status"] == "blocked" and review["reason"] == "unbooked_verified_corporate_actions"
    assert {x["cost"]: x["cash_entitlement"] for x in review["unresolved"]} == {"normal": 100, "double": 50}
    assert store.stock_result(STOCK, root=shadow, as_of=DAYS[1])["accounting_review"]["status"] == "verified"


@pytest.mark.parametrize("invalid", [
    {"scope": []}, {"through": DAYS[1]}, {"complete": False}, {"events": None},
    {"events": [{"event_id": "split", "stock": STOCK, "kind": "share_split", "share_ratio": 2,
                 "record_date": "2026-12-26", "effective_date": DAYS[2]}]},
])
def test_invalid_evidence_never_releases_accounting(shadow, invalid):
    _certificate(**invalid)
    assert store.status(root=shadow)["accounting_review"]["status"] == "blocked"


def test_broken_position_chain_blocks_review_even_if_no_events(shadow):
    _certificate()
    key = store._active(shadow)["candidate_id"]
    store._snapshot_path(shadow, key, "shadow", DAYS[1]).write_text("{}", encoding="utf-8")
    assert store.status(root=shadow)["accounting_review"]["reason"] == "invalid_shadow_ledger"


@pytest.mark.parametrize("wrong", [{"position_before": 0}, {"signal_date": DAYS[2]}, {"cost_scenario": "unknown"}])
def test_bad_fills_cannot_clear_ledger(shadow, wrong):
    _certificate()
    candidate = store._active(shadow)
    doc = store._snapshot(shadow, candidate["candidate_id"], "shadow", DAYS[2])
    doc["ledger"][0].update(wrong)
    review = rag_shadow_accounting.review(shadow, candidate, doc)
    assert review["status"] == "blocked" and review["reason"] == "invalid_shadow_ledger"


def test_split_entitlement_does_not_clear_ledger(shadow):
    _certificate(events=[{"event_id": "split", "stock": STOCK, "kind": "share_split", "share_ratio": 2,
                          "record_date": DAYS[1], "effective_date": DAYS[2]}])
    review = store.status(root=shadow)["accounting_review"]
    assert review["status"] == "blocked"
    assert {x["cost"]: x["post_split_share_equivalent"] for x in review["unresolved"]} == {"normal": 400, "double": 200}
