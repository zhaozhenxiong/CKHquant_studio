"""Full-pool scores are pinned to one account, ledger, fold and trading session."""
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.research_workbench import score_snapshot as ss

NOW, LAST = "2026-12-22", "2026-12-21"


def test_unscored_carry_is_disclosed_outside_rankings_without_hiding_invalid_rows():
    today = pd.DataFrame(dict(stock=list("abcde"), date=NOW, current_shares=[0, 100, 200, 0, 100],
                              score=[.9, None, None, None, None], global_rank=[1, None, 2, None, None],
                              qualified=[True, False, False, False, True], signal_eligible=[True, None, None, None, True]))
    frame, summary = ss.enrich(today, SimpleNamespace(report={}), "candidate", [NOW], NOW)
    assert summary["unscored_holdings"] == ["b"]
    assert list(frame.stock) == list("acde") and summary["pool_size"] == 1
    assert today.stock.tolist() == list("abcde")
    with pytest.raises(ValueError, match="重复"):
        ss.enrich(pd.concat([today, today.iloc[[1]]]), None, "candidate", [NOW], NOW)


def test_replay_comparison_stays_within_model_and_fold(monkeypatch):
    source = SimpleNamespace(report={})
    today = pd.DataFrame(dict(stock=list("bacd"), qualified=True, global_rank=None,
                              score=[.8, .8, .6, .5], fold="new", date=NOW,
                              fallback_reason=["", "rag_unavailable", "", "rag_disabled"],
                              rag_weight_pct=[5, 5, 5, 0], effective_rag_weight_pct=[5, 0, 5, 0]))
    def read(src, arm, table, day):
        assert (src, arm, table, day) == (source, "candidate", "selection_candidates", LAST)
        return pd.DataFrame(dict(stock=list("abc"), fold=["new", "new", "other"],
                                 global_rank=[2,1,3], score=[.7,.8,.4], date=LAST))
    monkeypatch.setattr(ss, "_details", lambda *_: {"a": dict(window_bars=48, window_required=60,
                                                        rag_reason="evidence_window_unavailable")})
    frame, meta = ss.enrich(today, source, "candidate", [LAST, NOW], NOW, handover=True, decision=read)
    assert meta["comparison_basis"] == "same_model_replay" and meta["comparable"] == 2
    assert meta["counts"] == {"fallback":1, "normal":2, "disabled":1, "unknown":0}
    assert list(frame["rank"]) == [2,1,3,4]
    assert frame.iloc[1].rank_from == 1 and frame.iloc[1].rank_to == 2
    assert frame.iloc[1].rank_change == 1 and frame.iloc[1].score_change == pytest.approx(.1)
    assert "48/60" in frame.iloc[1].score_label
    assert frame.iloc[0].rank_change == -1 and frame.iloc[0].score_change == 0
    assert pd.isna(frame.iloc[2].score_change) and "分段" in frame.iloc[2].comparison_reason
    assert "前日" in frame.iloc[3].comparison_reason


def test_first_day_and_missing_evidence_are_distinct():
    rows = pd.DataFrame([dict(stock="s", score=0., signal_eligible=True)])
    result, meta = ss.enrich(rows, None, "candidate", [NOW], NOW)
    assert meta["comparison_date"] is None and meta["comparable"] == 0
    assert result.iloc[0].score_status == "unknown" and result.iloc[0]["rank"] == 1
    assert "首日" in result.iloc[0].comparison_reason
    with pytest.raises(ValueError):
        ss.enrich(pd.concat([rows,rows]), None, "candidate", [NOW], NOW)


def test_ledger_gap_is_not_a_previous_session(monkeypatch):
    monkeypatch.setattr(ss.data_update, "trading_sessions", lambda: pd.DatetimeIndex([LAST,NOW]))
    frame = pd.DataFrame([dict(stock="s", score=.2, signal_eligible=True)])
    rows, meta = ss.enrich(frame, SimpleNamespace(verify_account=True), "candidate",
                           ["2026-12-18", NOW], NOW, decision=lambda *a: pytest.fail("non-adjacent day"))
    assert not meta["comparable"] and "缺失" in rows.iloc[0].comparison_reason


def test_stock_subset_is_ranked_after_full_pool_and_never_borrows_newer_run(monkeypatch):
    account = dict(arm="candidate", model_id="m", package_id="p", cost="double", ledger_run_id="run", as_of=NOW)
    source = SimpleNamespace(run_id="run", cost="double", model_id="m", accounts=["candidate"],
                             report=dict(settings=dict(end=NOW,package_id="p")),
                             read=lambda *args: pd.DataFrame(dict(date=[LAST,NOW])))
    monkeypatch.setattr(ss.production_backtest_visuals, "open_run", lambda run: source)
    def read(src, arm, table, *, day):
        assert day == LAST
        if table == "score_components":
            return pd.DataFrame(dict(date=LAST,stock=["s","a"],score=[.2,.9],signal_eligible=True))
    monkeypatch.setattr(ss.market_decisions,"read",read)
    snap = ss.for_account(account,LAST,["s","z"])
    assert snap["pool_size"] == 2 and snap["rows"]["s"]["rank"] == 2
    assert snap["rows"]["z"]["score_status"] == "unscored"
    with pytest.raises(ValueError):
        ss.for_account(dict(account, package_id="changed"),LAST,["s"])


def test_legacy_trial_with_moved_package_never_gets_current_scores(monkeypatch):
    from my_strategy.research_workbench import daily_report

    monkeypatch.setattr(daily_report,"_catalog",lambda:[dict(run_id="new")])
    assert ss.archived_trial(dict(source=dict(report_run="old"))) == {}
