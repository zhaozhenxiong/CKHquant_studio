"""A Friday close may be both the last OOF prediction and the date of the new seal."""
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.research_workbench import full_rag_replay_tail as tail


def test_friday_then_monday_preserves_causal_sources(monkeypatch, tmp_path):
    from my_strategy.research_workbench import expert_full_rag_panel as panel

    friday, monday = "2026-12-25", "2026-12-28"
    archive = SimpleNamespace(folder=tmp_path, metadata={"end": "2026-12-24",
        "replay_basis": "historical_training_replay"}, report={"round_id": "round"})
    monkeypatch.setattr(tail, "trading_sessions", lambda: pd.to_datetime([friday, monday]))
    monkeypatch.setattr(tail, "market_end", lambda: monday)
    monkeypatch.setattr(tail.confirmation, "_round", lambda _: {"selected": {"source_run_id": "model"}})
    monkeypatch.setattr(panel, "source_scope", lambda _: (None, None, None, {"end": friday}))
    calls = []

    def publish(archive, items, existing, dates, *, archived=False):
        calls.append((dates, archived, list(existing)))
        return {"run_id": str(len(calls)), "dates": dates}

    monkeypatch.setattr(tail, "_publish", publish)
    assert tail.extend(archive, monday)["added"] == 2
    assert calls == [([friday], True, []), ([monday], False, [friday])]


def test_archived_coverage_must_account_for_nontrading_stocks():
    day = pd.Timestamp("2026-12-25")
    roster = pd.DataFrame({"stock": ["a", "b", "c"], "list_date": pd.to_datetime(["2020-01-01"] * 3),
                           "delist_date": pd.to_datetime([None, None, "2026-12-20"])})
    market = pd.DataFrame({"stock": ["a"], "date": [day], "has_trade_price": [True]})
    status = pd.DataFrame({"stock": ["b"], "date": [day], "market_status": ["suspended"]})
    tables = {"market": market, "roster": roster, "status": status}
    assert tail._archive_coverage(tables, day)["missing_raw_or_status"] == []
    status.loc[0, "market_status"] = "unknown"
    assert tail._archive_coverage(tables, day)["missing_raw_or_status"] == ["b"]
    status.loc[0, ["stock", "market_status"]] = ["a", "delisted"]
    with pytest.raises(ValueError):
        tail._archive_coverage(tables, day)


@pytest.mark.parametrize("defect", ["version", "missing", "future", "duplicate", "wrong_fold"])
def test_archive_never_substitutes_live_or_incomplete_predictions(monkeypatch, defect):
    from my_strategy.research_workbench import expert_full_rag_historical_inputs as history
    from my_strategy.research_workbench import expert_full_rag_historical_scores as scores
    from my_strategy.research_workbench import expert_full_rag_panel as panel, expert_full_rag_round as rounds

    day = pd.Timestamp("2026-12-25")
    receipt = dict(rag_panel_run_id="p", source_run_id="r", scores_sha256="sealed",
                   market_sources={}, rag_index_revision="index")
    report = dict(source_run_id="r", scores_sha256="changed" if defect == "version" else "sealed",
                  source_files={}, index_revision="index", retrieval=dict(index_revision="index",
                  index_latest_date="2026-12-25", label_maturity_policy=scores.MATURITY,
                  label_verification=scores.RECOMPUTED))
    frame = pd.DataFrame([dict(date=day, stock="a", rag_q50=0.1,
                              rag_latest_label_end=day if defect == "future" else pd.Timestamp("2026-12-24"))])
    if defect == "missing":
        frame = frame.iloc[:0]
    if defect == "duplicate":
        frame = pd.concat([frame, frame])
    monkeypatch.setattr(rounds, "selected_source", lambda _: receipt)
    monkeypatch.setattr(panel, "load", lambda _: (frame, report))
    monkeypatch.setattr(history, "load", lambda *_: ({}, {"experts": {"selected": [{"continued_dates": ["25"]}]}})
                        if defect == "wrong_fold" else pytest.fail("invalid panel reached fold reader"))
    with pytest.raises(ValueError):
        tail._archived_tape({}, pd.DatetimeIndex([day]))
