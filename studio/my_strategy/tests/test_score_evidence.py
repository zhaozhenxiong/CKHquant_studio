"""Daily annotations must come from the locked tail and its exact evidence generation."""
from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.research_workbench import evidence_store as store, expert_replay, full_rag_replay_tail as tail
from my_strategy.research_workbench import latent_api, score_evidence as ev
from my_strategy.tests.test_research_workbench_evidence_store import market

DAY = "2026-12-22"


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(latent_api, "RUNS", tmp_path)
    path = tmp_path / "evidence.db"
    monkeypatch.setattr(store, "index_path", lambda: path)
    with closing(sqlite3.connect(path)) as db:
        db.executescript(f"""
            PRAGMA application_id={store.APPLICATION_ID};
            PRAGMA user_version={store.SCHEMA_VERSION};
            CREATE TABLE manifest(id INTEGER, payload TEXT);
            CREATE TABLE symbol_inputs(symbol TEXT PRIMARY KEY,bars BLOB);
        """)
        db.execute("INSERT INTO manifest VALUES(1, ?)", (json.dumps(dict(revision="a", run_id="idx")),))
        bars = pd.DataFrame([
            [f"2026-12-{d}", 1., 1., 1., 1., 100., int(d != 21), d in (18, 23)]
            for d in range(16, 24)], columns=store.BAR_COLUMNS)
        db.execute("INSERT INTO symbol_inputs VALUES(?,?)", ("600681.SH", store._pack_bars(bars)))
        db.commit()
    root = tmp_path / "tail"
    rag = root / "data_snapshots" / "rag.parquet"
    rag.parent.mkdir(parents=True)
    pd.DataFrame(dict(stock=["600681.SH","000017.SZ"], date=pd.Timestamp(DAY),
                      rag_q50=[None,.1], rag_reason=["evidence_window_unavailable","ok"])).to_parquet(rag)
    manifest = root / tail.REPORT
    manifest.parent.mkdir()
    manifest.write_text(json.dumps(dict(schema=tail.SCHEMA, dates=[DAY], model_id="m", run_id="tail",
                                        base="ref", files={"rag":expert_replay._sha(rag)},
                                        sources={"rag":dict(index_revision="a", index_run_id="idx", window=60)})))
    source = dict(study_report="ref", full_tail=[dict(run_id="tail", dates=[DAY], sha256=expert_replay._sha(manifest))])
    return SimpleNamespace(model_id="m", report={"source":source}), manifest, rag, path


def test_reason_and_days_are_pinned_to_close(ledger):
    source, _, _, index = ledger
    assert ev.details(source, "2026-12-21") == {}
    row = ev.details(source, DAY)["600681.SH"]
    assert row["window_reset_date"] == "2026-12-18"
    assert row["window_bars"] == 4 and row["window_required"] == 60
    row.clear()
    assert ev.details(source, DAY)["600681.SH"]["window_bars"] == 4
    with closing(sqlite3.connect(index)) as db:
        db.execute("UPDATE manifest SET payload=?", (json.dumps(dict(revision="new", run_id="idx")),))
        db.commit()
    row = ev.details(source, DAY)["600681.SH"]
    assert row["rag_reason"] == "evidence_window_unavailable" and "window_bars" not in row


@pytest.mark.parametrize("what", ["manifest", "rag", "model", "base", "duplicate"])
def test_unverifiable_evidence_never_supplies_an_explanation(ledger, what):
    source, manifest, rag, _ = ledger
    assert ev.details(source, DAY)
    if what in ("manifest", "rag"):
        path = manifest if what == "manifest" else rag
        path.write_bytes(path.read_bytes() + b" ")
    elif what == "base":
        source.report["source"]["study_report"] = "wrong"
    elif what == "duplicate":
        source.report["source"]["full_tail"] *= 2
    else:
        source.model_id = "other"
    assert ev.details(source, DAY) == {}


def test_verified_factor_input_is_scoped_and_idempotent(tmp_path, monkeypatch):
    from my_strategy.core import paths
    from my_strategy.research_workbench import evidence_build

    monkeypatch.setattr(paths, "ARTIFACT_RUNS_ROOT", tmp_path / "runs")
    fixed, tail = tmp_path / "fixed.parquet", tmp_path / "tail.parquet"
    pd.DataFrame([["a", "2026-12-18", 1., "2026-11-02"]], columns=ev._FACTOR_COLUMNS).to_parquet(fixed)
    pd.DataFrame([["a", "2026-12-21", 2., "2026-12-19"], ["a", DAY, 2., "2026-12-19"],
                  ["a", "2026-12-23", 3., "2026-12-23"]], columns=ev._FACTOR_COLUMNS).to_parquet(tail)
    merged = ev._factor_input(fixed, tail, DAY)
    digest = expert_replay._sha(merged)
    assert ev._factor_input(fixed, tail, DAY) == merged
    assert expert_replay._sha(merged) == digest
    events, info = evidence_build._corporate_actions(merged, DAY)
    assert info["last_date"] == DAY and events == {"a":{"2026-12-21"}}
    monkeypatch.setattr(ev, "_active_factors", lambda: tail)
    current = dict(latest_date=DAY, coverage={"corporate_actions":{"last_date":"2026-12-18"}})
    monkeypatch.setattr(store, "status", lambda: current)
    assert ev.coverage(DAY)["unindexed_actions"] == 1
    current["coverage"]["corporate_actions"] = info
    assert ev.coverage(DAY)["status"] == "ready"
    merged.write_bytes(b"changed")
    with pytest.raises(ValueError, match="摘要"):
        ev._factor_input(fixed, tail, DAY)
    pd.DataFrame([["a", DAY, 3., "2026-12-23"]], columns=ev._FACTOR_COLUMNS).to_parquet(tail)
    with pytest.raises(ValueError, match="生效日"):
        ev._factor_input(fixed, tail, DAY)


def test_published_scores_keep_window_warnings_separate_from_fallback(ledger, tmp_path, monkeypatch):
    from my_strategy.core import paths

    monkeypatch.setattr(paths, "DATA_ROOT", tmp_path)
    source, manifest, rag, index = ledger
    fixed, extra = tmp_path / "base.parquet", tmp_path / "recent.parquet"
    def receipt(path):
        return dict(path=str(path), sha256=expert_replay._sha(path))
    days = ["2026-12-16", "2026-12-17", "2026-12-18", "2026-12-21", DAY]
    pd.DataFrame([[s, d, 1., days[0]] for d in days[:3] for s in ("a", "b")],
                 columns=ev._FACTOR_COLUMNS).to_parquet(fixed)
    pd.DataFrame([[s, d, 2. if s == "a" else 1., days[3] if s == "a" else days[0]]
                  for d in days[3:] for s in ("a", "b", "c")] + [["c", "2026-12-23", 2., "2026-12-23"]],
                 columns=ev._FACTOR_COLUMNS).to_parquet(extra)
    with closing(sqlite3.connect(index)) as db:
        meta = dict(revision="a", run_id="idx", source=dict(files=dict(corporate_actions_path=receipt(fixed))),
                    coverage=dict(corporate_actions=dict(last_date=days[2])))
        db.execute("UPDATE manifest SET payload=?", (json.dumps(meta),))
        db.execute("CREATE TABLE sessions(date TEXT PRIMARY KEY)")
        db.executemany("INSERT INTO sessions VALUES(?)", [(day,) for day in days])
        db.commit()
    pd.DataFrame(dict(stock=list("abc"), date=pd.Timestamp(DAY), rag_q50=.1, rag_reason="ok")).to_parquet(rag)
    info = json.loads(manifest.read_text())
    info["sources"]["rag"]["window"] = 4
    info["sources"]["input_revision"] = {"hfq":receipt(extra)}
    info["files"]["rag"] = expert_replay._sha(rag)
    manifest.write_text(json.dumps(info))
    source.report["source"]["full_tail"][0]["sha256"] = expert_replay._sha(manifest)
    rows = ev.details(source, DAY)
    assert "2026-12-21" in rows["a"]["window_warning"] and "rag_reason" not in rows["a"]
    assert "2/4" in rows["c"]["window_warning"] and "b" not in rows
    extra.write_bytes(b"changed")
    assert ev.details(source, DAY) == {}


def test_managed_close_uses_new_tail_without_rewriting_published_close(market, tmp_path, monkeypatch):
    from my_strategy.research_workbench import evidence_build

    _, dates, settings = market
    target = tmp_path / "index.sqlite"
    monkeypatch.setattr(store, "index_path", lambda: target)
    base = evidence_build.SOURCE_ROOT / "hfq-market" / "verified_market_hfq.parquet"
    base.parent.mkdir(parents=True)
    extra = tmp_path / "tail.parquet"
    monkeypatch.setattr(ev, "_active_factors", lambda: extra)
    pd.DataFrame([["000001.SZ", dates[63], 1., dates[0]]], columns=ev._FACTOR_COLUMNS).to_parquet(base)
    pd.DataFrame([["000001.SZ", d, 2., dates[64]] for d in dates[64:]],
                 columns=ev._FACTOR_COLUMNS).to_parquet(extra)
    initial = evidence_build.build(output=target, end=dates[70], **settings)
    assert ev.refresh(dates[70])["revision"] == initial["revision"]
    assert store.load_query_case("000001.SZ", dates[70], 60) is not None
    fresh = ev.refresh(dates[71])
    assert fresh["coverage"]["corporate_actions"]["identified_changes"] == 1
    assert store.load_query_case("000001.SZ", dates[71], 60) is None
    assert ev.refresh(dates[71])["revision"] == fresh["revision"]
    assert ev.refresh(dates[72])["coverage"]["corporate_actions"]["last_date"] == dates[72]
