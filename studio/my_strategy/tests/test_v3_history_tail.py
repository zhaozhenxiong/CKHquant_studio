"""Isolated KLC staging tests. No production reads, networks or publication."""

from __future__ import annotations

import pandas as pd
import pytest

from my_strategy.research_workbench import v3_history_tail as v

DAY = "2026-12-29"
SESSION = "20261229-001200-aabbccdd"
A, B = "000001.SZ", "600000.SH"
NOW = DAY + "T19:45:42+08:00"


def _reference(code):
    return {
        "stock": code,
        "date": DAY,
        "open": 10.0,
        "high": 11.0,
        "low": 9.0,
        "close": 10.12,
        "volume": 12300,
        "amount": 125460,
        "preclose": None,
        "source": "sina_klc_reported",
    }


@pytest.fixture
def staged(tmp_path, monkeypatch):
    raw = pd.DataFrame(
        [
            {
                "stock": s,
                "date": pd.Timestamp(DAY),
                "trade_open": 10.0,
                "trade_high": 11.0,
                "trade_low": 9.0,
                "trade_close": 10.12,
                "has_trade_price": True,
                "volume": 123.0,
                "amount": 125460.0,
            }
            for s in (A, B)
        ]
    )
    calls, responses = [], {s: [_reference(s)] for s in (A, B)}
    identity = {"target": DAY, "requested": 2, "input_sha256": "identity"}

    def fetch(code, start, end, *, hfq, reference):
        assert start == end == DAY and not hfq and reference
        calls.append(code)
        return [], responses[code], {"errors": {}, "invalid_dates": []}

    monkeypatch.setattr(v, "BASE", tmp_path)
    monkeypatch.setattr(v, "_inputs", lambda day: (raw, identity))
    monkeypatch.setattr(v.tail, "_timestamp", lambda: NOW)
    monkeypatch.setattr(v.tail, "_fetch", fetch)
    monkeypatch.setattr(v._Limit, "wait", lambda self: None)
    return v._folder(SESSION), calls, responses, identity


def test_resume_preserves_source_time_verified_hash_and_close_scope(staged, monkeypatch):
    folder, calls, responses, _ = staged
    responses[B] = []
    partial = v.collect(SESSION, DAY, workers=1)
    assert partial["status"] == "partial" and partial["unresolved"] == {B: "not_published"}
    assert calls == [A, B]
    first = (folder / "batch-00001.json").read_bytes()
    responses[B] = [_reference(B) | {"preclose": 10.09}]
    report = v.collect(SESSION, DAY)
    assert report["status"] == "completed" and report["verified"] == 2
    assert report["research_only"] and not report["publication_allowed"]
    assert calls == [A, B, B] and (folder / "batch-00001.json").read_bytes() == first
    for name, digest in (report["files"] | report["batches"]).items():
        assert v.tail._digest(folder / name) == digest
    evidence = pd.read_parquet(folder / "tail_execution_reference.parquet")
    assert list(evidence.columns) == v.FIELDS and evidence.stock.tolist() == [A, B]
    assert evidence.available_at.eq(NOW).all() and evidence.preclose.iat[1] == 10.09
    monkeypatch.setattr(v.tail, "_timestamp", lambda: DAY + "T20:00:00+08:00")
    assert v.collect(SESSION, DAY, verify_only=True) == report
    assert v.collect(SESSION, DAY) == report
    assert calls == [A, B, B]


@pytest.mark.parametrize(
    ("invalid", "reason"),
    [
        ({"close": 10.99}, "ohlcv_mismatch"),
        ({"volume": 777}, "ohlcv_mismatch"),
        ({"date": "2026-12-28"}, "identity_mismatch"),
        ({"stock": B}, "identity_mismatch"),
        ({"source": "untrusted"}, "identity_mismatch"),
    ],
)
def test_invalid_entries_cannot_enter_evidence(staged, invalid, reason):
    folder, calls, responses, _ = staged
    responses[A][0].update(invalid)
    partial = v.collect(SESSION, DAY, workers=1)
    assert partial["unresolved"] == {A: reason}
    assert pd.read_parquet(folder / "tail_execution_reference.parquet").stock.tolist() == [B]
    responses[A] = [_reference(A)]
    assert v.collect(SESSION, DAY)["verified"] == 2
    assert calls == [A, B, A]


def test_late_receipt_never_backdated(staged, monkeypatch):
    folder, _, _, _ = staged
    monkeypatch.setattr(v.tail, "_timestamp", lambda: "2026-12-30T00:00:01+08:00")
    report = v.collect(SESSION, DAY)
    assert set(report["unresolved"].values()) == {"received_after_day"}
    assert report["verified"] == 0 and len(pd.read_parquet(folder / "reported.parquet")) == 2


def test_changed_source_or_tampered_checkpoint_requires_new_session(staged):
    folder, calls, _, identity = staged
    v.collect(SESSION, DAY, workers=1)
    identity["input_sha256"] = "different"
    with pytest.raises(ValueError, match="断点"):
        v.collect(SESSION, DAY)
    identity["input_sha256"] = "identity"
    path = folder / "batch-00001.json"
    batch = v._read(path)
    batch["records"][0]["row"]["volume"] = 1
    v.write_json(path, batch)
    with pytest.raises(ValueError, match="断点"):
        v.collect(SESSION, DAY)
    assert calls == [A, B]


def test_offline_missing_and_unsafe_writes(staged):
    _, calls, _, _ = staged
    with pytest.raises(ValueError, match="会话"):
        v.collect("../" + SESSION, DAY)
    with pytest.raises(ValueError, match="速率"):
        v.collect(SESSION, DAY, rate=11)
    assert v.collect(SESSION, DAY, verify_only=True)["unresolved"] == {A: "not_attempted", B: "not_attempted"}
    assert not calls


def test_truncated_batch_set_is_not_silently_resumed(staged):
    folder, calls, _, _ = staged
    v.collect(SESSION, DAY, workers=1, batch_size=1)
    (folder / "batch-00002.json").rename(folder / "moved.json")
    with pytest.raises(ValueError, match="已登记"):
        v.collect(SESSION, DAY)
    assert calls == [A, B]


def test_fetch_errors_are_preserved(staged, monkeypatch):
    def unavailable(code, *args, **kwargs):
        if code == A:
            return [], [], {"errors": {"reference": "error"}, "error": "reference ReadTimeout"}
        return [], [], {"errors": {}, "invalid_dates": [DAY]}

    monkeypatch.setattr(v.tail, "_fetch", unavailable)
    result = v.collect(SESSION, DAY)
    assert result["unresolved"] == {A: "reference ReadTimeout", B: "invalid_klc"}
    assert result["reported"] == result["verified"] == 0


def test_pending_input_requires_pinned_manifest(tmp_path, monkeypatch):
    candidate = tmp_path / "pending.json"
    run = tmp_path / "frozen"
    run.mkdir()
    manifest = run / "manifest.json"
    v.write_json(manifest, {})
    v.write_json(candidate, {"run_id": run.name, "target": DAY, "manifest_sha256": "unexpected"})
    pending = candidate.read_bytes()
    monkeypatch.setattr(v, "ARTIFACT_RUNS_ROOT", tmp_path)
    monkeypatch.setattr(v, "PENDING", candidate)
    with pytest.raises(ValueError, match="摘要"):
        v._inputs(DAY)
    assert candidate.read_bytes() == pending
