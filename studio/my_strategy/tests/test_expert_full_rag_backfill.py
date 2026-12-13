import pandas as pd
import pytest
from types import SimpleNamespace

from my_strategy.research_workbench import expert_full_rag_backfill as backfill
from my_strategy.tests.test_expert_full_rag_confirmation import fixture


def tape(day: str, close: float, daily_return: float) -> dict:
    date = pd.Timestamp(day)
    keys = pd.DataFrame({"date": [date], "stock": ["600000.SH"]})
    scores = keys.assign(knn_rank=.8, multimodal_rank=.6)
    return {
        "market": keys.assign(has_trade_price=True),
        "status": keys.iloc[:0].assign(market_status="tradable", source="test"),
        "roster": keys[["stock"]].assign(board="main"),
        "benchmark": pd.DataFrame({"date": [date], "open": [close], "close": [close], "daily_return": [daily_return]}),
        "rag": keys.assign(rag_q50=.01, rag_latest_label_end=pd.Timestamp("2026-11-18")),
        "baseline": scores,
        "selected": scores,
    }


def test_backfill_stitches_same_pool_and_closes_across_the_archive_seam():
    dates = pd.DatetimeIndex(["2026-11-20", "2026-11-23"])
    early, recent = tape("2026-11-20", 100, .005), tape("2026-11-23", 110, .10)
    result = backfill._combine(early, recent, dates)
    assert result["benchmark"]["daily_return"].tolist() == [.005, .10]
    assert result["selected"]["date"].tolist() == list(dates)
    outline = [backfill._segment(dates[:1], "reconstructed_history"), backfill._segment(dates[1:], "frozen_rehearsal")]
    backfill.confirmation._verify_segments(dates.strftime("%Y-%m-%d").tolist(), outline)
    outline[1]["sessions"] = 2
    with pytest.raises(ValueError, match="分段"):
        backfill.confirmation._verify_segments(dates.strftime("%Y-%m-%d").tolist(), outline)


def test_backfill_rejects_benchmark_mismatch_and_unmatured_labels():
    dates = pd.DatetimeIndex(["2026-11-20", "2026-11-23"])
    early, recent = tape("2026-11-20", 100, .005), tape("2026-11-23", 110, .08)
    with pytest.raises(ValueError, match="沪深 300"):
        backfill._combine(early, recent, dates)
    recent["benchmark"]["daily_return"] = .10
    recent["rag"]["rag_latest_label_end"] = dates[1]
    with pytest.raises(ValueError, match="成熟标签"):
        backfill._combine(early, recent, dates)

def test_new_round_backfills_prior_complete_range_before_default_selection(monkeypatch, tmp_path):
    from my_strategy.research_workbench import expert_full_rag_auto as auto
    record={"run_id":"new-round","selection_sha256":"new-hash","frozen_at":"2026-12-12T15:00:00+08:00",
            "scope":"main_star","scope_count":3902,"selected":{"source_run_id":"source"}}
    prior={"run_id":"old-full","round_id":"old","scope":"main_star","scope_count":3902,
           "start":"2025-03-03","segments":[{}]}
    anchor={"run_id":"new-anchor","round_id":"new-round","start":"2026-11-26"}
    monkeypatch.setattr(backfill.confirmation, "rehearsal_ids",lambda:["old-full"])
    monkeypatch.setattr(auto.latent_api,"_run_folder",lambda run:tmp_path/run)
    monkeypatch.setattr(auto.latent_api,"_read",lambda path:prior)
    monkeypatch.setattr(auto,"trading_sessions",lambda:pd.bdate_range("2026-11-01","2026-12-11"))
    calls=[]
    monkeypatch.setattr(backfill.confirmation,"rehearse",lambda *args:anchor)
    monkeypatch.setattr(backfill,"build",lambda *args:calls.append(args))
    monkeypatch.setattr(auto.panel,"source_scope",lambda _: (None,None,None,{"start":"2025-03-03","end":"2026-07-28"}))
    auto._prepare_rehearsal(record,"2026-12-11")
    assert calls==[("new-round","new-anchor","2025-03-03")]


def test_newly_trained_source_uses_oof_without_post_fit_anchor(monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_auto as auto
    record={"run_id":"new-round","selection_sha256":"new-hash","frozen_at":"2026-12-12T15:00:00+08:00",
            "scope":"main_star","scope_count":3902,"selected":{"source_run_id":"source"}}
    monkeypatch.setattr(backfill.confirmation,"rehearsal_ids",lambda:[])
    monkeypatch.setattr(auto,"trading_sessions",lambda:pd.bdate_range("2026-11-01","2026-12-11"))
    monkeypatch.setattr(auto.panel,"source_scope",lambda _: (None,None,None,{"start":"2025-03-03","end":"2026-12-11"}))
    monkeypatch.setattr(backfill.confirmation,"rehearse",lambda *_:pytest.fail("new source has no post-fit anchor"))
    calls=[]
    monkeypatch.setattr(backfill,"build_from_oof",lambda *args:calls.append(args))
    auto._prepare_rehearsal(record,"2026-12-11")
    assert calls==[("new-round","2025-03-03","2026-12-11")]


def test_oof_builder_freezes_real_tape_and_replays_both_accounts(fixture, monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_historical_inputs as inputs
    from my_strategy.research_workbench import expert_full_rag_historical_scores as scores
    from my_strategy.research_workbench.runner import write_json

    round_root, _ = fixture
    replay_root=round_root.parent/"oof-replay"
    replay_root.mkdir()
    record=backfill.confirmation._round(round_root.name)
    original=backfill.confirmation._read_tape

    def frames(record,sessions):
        batches=[original(record,pd.DatetimeIndex([day])) for day in sessions]
        tables={name:batches[0][0][name] if name=="roster" else pd.concat([pair[0][name] for pair in batches],ignore_index=True)
                for name in backfill.confirmation.TAPE_FILES}
        return tables,batches[0][1]

    def load(record,sessions):
        tables,proof=frames(record,sessions)
        tables.pop("rag")
        return tables,proof

    def context(**values):
        payload={**values,"run_id":replay_root.name,"config_hash":backfill.confirmation.stable_hash(values["config"])}
        def metadata(extra):
            write_json(replay_root/"metadata.json",payload|extra)
        def subdir(name):
            folder=replay_root/name
            folder.mkdir(exist_ok=True)
            return folder
        metadata({})
        return SimpleNamespace(run_id=replay_root.name,run_dir=lambda:replay_root,subdir=subdir,write_metadata=metadata)

    monkeypatch.setattr(backfill,"create_run_context",context)
    monkeypatch.setattr(backfill.latent_api,"_run_folder",lambda run:round_root.parent/run)
    monkeypatch.setattr(backfill.confirmation,"rehearsal_ids",lambda:[])
    monkeypatch.setattr(backfill,"trading_sessions",lambda:pd.bdate_range("2026-12-07","2026-12-08"))
    monkeypatch.setattr(backfill.expert_full_rag_panel,"source_scope",lambda _: (None,None,None,{"start":"2026-12-07","end":"2026-12-08"}))
    monkeypatch.setattr(backfill.expert_full_rag_round,"selected_source",lambda record:record["selected"])
    monkeypatch.setattr(inputs,"load",load)
    monkeypatch.setattr(scores,"load",lambda record,sessions:(frames(record,sessions)[0]["rag"],{"maturity":"verified"}))
    report=backfill.build_from_oof(round_root.name,"2026-12-07","2026-12-08")
    tables,saved=backfill.confirmation.load_historical_tape(report["run_id"])
    assert saved["observations"][0]["replay_origin"]=="archived_oof_without_post_fit_anchor"
    assert saved["segments"]==[{"kind":"archived_oof","start":"2026-12-07","end":"2026-12-08","sessions":2}]
    assert len(tables["market"])==12 and saved["selected"]["double"]["verification"]["cash_verified"]
    assert saved["baseline"]["normal"]["risk_verification"]["verified"]
    assert len(saved["artifacts"])==28
