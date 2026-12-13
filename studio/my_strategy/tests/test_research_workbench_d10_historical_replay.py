from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import d10_historical_replay as history
from my_strategy.research_workbench.evidence_features import VECTOR_DIMENSION


def test_historical_queries_use_only_frozen_mature_labels(monkeypatch):
    calendar = pd.bdate_range("2026-05-01", "2026-07-30")
    first, query_day = pd.Timestamp("2026-06-01"), calendar[-1]
    targets = pd.DataFrame({"date": [first], "stock": ["600000.SH"],
                            "label_end": [first + pd.Timedelta(days=7)], "target": [0.05]})
    queries = pd.DataFrame({"date": [query_day], "stock": ["600001.SH"],
                            "label_end": [query_day], "target": [10_000.]})
    for table in (targets, queries):
        table["signal_eligible"] = True
        table["rag_vector"] = [np.repeat(1 / np.sqrt(VECTOR_DIMENSION), VECTOR_DIMENSION)]
        table["rag_start"] = table["date"] - pd.Timedelta(days=30)
        table["rag_tags"] = [[]]
        table["rag_candidate_anchor"] = True

    def score_day(scorer, rows, day):
        assert rows["label_end"].isna().all()
        assert rows["target"].isna().all()
        assert rows["rag_numeric_n"].tolist() == [1]
        return rows[["date", "stock"]].assign(q50=0.02)

    monkeypatch.setattr(history.rag_shadow_scoring, "score_day", score_day)
    scored, evidence, metadata = history._retrieve(None, queries, targets, calendar)
    assert scored["rag_score"].tolist() == [0.02]
    assert evidence["neighbor_label_end"].tolist() == [first + pd.Timedelta(days=7)]
    assert metadata["passed"] is True

    targets["label_end"] = pd.Timestamp("2026-07-29")
    with pytest.raises(ValueError, match="开发截止日"):
        history._retrieve(None, queries, targets, calendar)


def test_history_rejects_a_window_crossing_the_first_forward_capture(monkeypatch):
    archive = SimpleNamespace(full=False, metadata={"end": "2026-07-28", "policy_id": "D10",
                                                     "run_id": "frozen"}, report={"scope": ["600000.SH"]})
    monkeypatch.setattr(history.production_backtest, "_pinned", lambda *_: archive)
    monkeypatch.setattr(history.live, "_lock_record", lambda *_: {
        "winner": "D10", "development_run_id": "frozen", "development_cutoff": "2026-07-28",
        "scope": ["600000.SH"], "first_session": "2026-12-09",
    })
    with pytest.raises(ValueError, match="前瞻首日"):
        history.build("model", "2026-12-09")


def test_first_tail_breadth_uses_the_verified_preceding_adjusted_close(tmp_path, monkeypatch):
    prior = pd.Timestamp("2026-11-20")
    following = pd.Timestamp("2026-11-23")
    dates = pd.DatetimeIndex([prior, following])
    roster = pd.DataFrame({"list_date": [pd.Timestamp("2000-01-01")] * 2, "delist_date": [pd.NaT] * 2,
                            "exchange": ["SH"] * 2}, index=["600000.SH", "600001.SH"])

    def prices(day, closes):
        result = pd.DataFrame({"date": [day.date()] * 2, "stock": roster.index,
                               "factor_effective_date": [prior.date()] * 2})
        for name in ("open", "high", "low", "close"):
            result[name] = closes
        return result

    archive, tail = tmp_path / "archive.parquet", tmp_path / "tail.parquet"
    prices(prior, [10., 20.]).to_parquet(archive, index=False)
    prices(following, [11., 19.]).to_parquet(tail, index=False)
    monkeypatch.setitem(history.rag_shadow_inputs._ARCHIVE, "adjusted", archive)

    breadth, source = history._tail_breadth(dates[1:], dates, roster, tail)
    assert breadth.at[following] == 0.5
    assert source == {"seed": "2026-11-20", "seed_hfq_sha256": history._sha(archive)}
