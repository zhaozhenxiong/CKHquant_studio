import pandas as pd
import pytest

from my_strategy.model_registry import expert_tuned_fallback
from my_strategy.research_workbench import expert_personal_replay, expert_replay, expert_tail_replay
from my_strategy.research_workbench.expert_blend_policy import BlendPolicy
from my_strategy.tests.test_research_workbench_expert_replay import archive


def test_tuned_policy_replays_frozen_and_new_dates_with_registered_parameters(archive, monkeypatch):
    runs, request = archive
    folder, report, config = expert_replay._source(request["source_run_id"])
    arm = "knn60_multimodal40"
    base = {
        "status": "production_fallback", "production_source": "hybrid",
        "source_run_id": folder.name, "release_id": "verified-base", "arm": arm,
        "fallback_manifest_sha256": "f" * 64,
        "research_report_sha256": expert_replay._sha(expert_replay._report_path(folder)),
        "portfolio": config["portfolio"],
    }
    version = "a" * 64
    release = {
        **base, "production_source": "tuned_hybrid", "release_id": "tuned-test", "model_id": "tuned-test",
        "model_version": version, "portfolio": {**base["portfolio"], "rebalance_days": 2, "top_n": 2},
        "blend_policy": BlendPolicy(82).identity(),
    }
    config["_fallback_release"] = base
    monkeypatch.setattr(expert_replay, "_source", lambda run_id: (folder, report, config))
    monkeypatch.setattr(expert_tuned_fallback, "resolve_version", lambda proof, key: (
        release if proof == base and key == version else None
    ))

    def archived_mix(frame):
        knn = frame["stock"].eq("600000.SH").map({True: 1.0, False: 0.5})
        multi = knn.map({1.0: 0.5, 0.5: float("nan")})
        score = BlendPolicy().score(knn, multi)
        return frame[["date", "stock"]].assign(
            score=score, hybrid_score=score, knn_rank=knn, multimodal_rank=multi,
            effective_knn_weight=multi.notna().map({True: 0.6, False: 1.0}),
            effective_multimodal_weight=multi.notna().map({True: 0.4, False: 0.0}),
            fallback_reason=multi.notna().map({True: "", False: "multimodal_missing_or_invalid"}),
        )

    for fold in report["folds"]:
        directory = runs / "expert" / "backtests" / fold["period"]
        native = pd.read_parquet(directory / "fusion_predictions.parquet")
        archived_mix(native).to_parquet(directory / (arm + "_predictions.parquet"), index=False)
        fold["arms"][arm] = fold["arms"]["fusion"]

    tail_day = pd.Timestamp("2025-03-10")
    monkeypatch.setattr(expert_tail_replay, "input_revision", lambda: {})
    monkeypatch.setattr(expert_tail_replay, "extend_benchmark", lambda inputs, end, benchmark: pd.concat([
        benchmark, pd.DataFrame({"open": 4000.0, "close": 4000.0}, index=pd.DatetimeIndex([tail_day], name="date")),
    ]))
    monkeypatch.setattr(expert_personal_replay, "_next_session", lambda day, benchmark: "2025-03-11")

    def generate_tail(inputs, timeline, frame, market):
        assert inputs.config["portfolio"] == base["portfolio"]
        last = frame.loc[frame["date"].eq(pd.Timestamp("2025-03-07"))].assign(date=tail_day)
        return pd.concat([frame, last], ignore_index=True), market, archived_mix(last), {}

    monkeypatch.setattr(expert_tail_replay, "generate_tail", generate_tail)
    spec = {
        **request, "scope": "watchlist", "symbols": [], "arm": arm, "release_id": release["release_id"],
        "release": release, "end": str(tail_day.date()), "model_version": version,
    }
    replay = expert_personal_replay._sources(spec)
    assert replay.strategy.rebalance_days == replay.strategy.top_n == 2
    assert replay.signature["model_version"] == version
    frame, _, sessions, _, scores = expert_personal_replay._common_tape(replay)
    assert frame.attrs["generated_tail"]["effective_blend_policy"] == release["blend_policy"]
    blended = scores.loc[scores["stock"].eq("600000.SH")]
    knn_only = scores.loc[scores["stock"].eq("000001.SZ")]
    assert pd.Timestamp("2025-03-03") in sessions and tail_day in sessions
    assert blended["score"].tolist() == pytest.approx([0.91] * len(sessions))
    assert blended["effective_knn_weight"].eq(0.82).all()
    assert blended["effective_multimodal_weight"].eq(0.18).all()
    assert knn_only["score"].eq(0.5).all() and knn_only["effective_knn_weight"].eq(1.0).all()
    with pytest.raises(ValueError, match="冻结 KNN 清单"):
        expert_personal_replay._sources({**spec, "release": {**release, "blend_policy": BlendPolicy(83).identity()}})
