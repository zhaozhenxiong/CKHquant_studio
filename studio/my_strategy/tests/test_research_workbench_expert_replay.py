from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.core import paths
from my_strategy.latent_quant.execution import Strategy, StudyCostModel, scaled_study_cost
from my_strategy.research_workbench import (
    expert_replay, expert_research, expert_seq_lstm, expert_stock_inference, expert_tail_replay, latent_api, runner,
    stock_chart_api,
)
from my_strategy.storage.expert_artifacts import ExpertArtifactStore


def _json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_progress_survives_transient_windows_replace_error(tmp_path, monkeypatch):
    status = tmp_path / "status.json"
    _json(status, {"status": "starting"})
    original_replace = Path.replace
    retries = []

    def replace_after_reader_closes(path, destination):
        if not retries:
            assert json.loads(status.read_text(encoding="utf-8")) == {"status": "starting"}
            error = PermissionError("status is open for reading")
            error.winerror = 5
            raise error
        return original_replace(path, destination)

    monkeypatch.setattr(Path, "replace", replace_after_reader_closes)
    monkeypatch.setattr(runner, "sleep", retries.append)
    expert_replay.write_progress(tmp_path, "portfolio", "回放中")

    assert retries == [0.025]
    assert json.loads(status.read_text(encoding="utf-8"))["phase"] == "portfolio"
    assert list(tmp_path.iterdir()) == [status]


@pytest.fixture
def archive(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    monkeypatch.setattr(latent_api, "RUNS", runs)
    monkeypatch.setattr(paths, "ARTIFACT_RUNS_ROOT", runs)
    monkeypatch.setattr(stock_chart_api, "_security", lambda symbol: {
        "symbol": symbol, "name": "样例股票", "first_date": "2025-02-28", "last_date": "2025-03-07",
    })
    baseline = runs / "base"
    expert = runs / "expert"
    _json(baseline / "status.json", {"status": "completed"})
    _json(baseline / "reports/latent_quant.json", {"run": {"run_id": "base"}})
    data = baseline / "data_snapshots"
    data.mkdir()
    stocks = ["600000.SH", "000001.SZ"]
    days = pd.bdate_range("2025-02-28", "2025-03-07")
    tape = pd.MultiIndex.from_product([days, stocks], names=["date", "stock"]).to_frame(index=False)
    tape = tape.assign(trade_open=10.0, trade_high=10.5, trade_low=9.5, trade_close=10.0,
                       amount=20_000_000, volume=2_000_000, source="raw", has_trade_price=True,
                       board="sh_main", industry="bank", signal_eligible=True)
    tape.to_parquet(data / "panel.parquet", index=False)
    monkeypatch.setattr(stock_chart_api, "_warehouse_series", lambda identity, *_args, **_kwargs: (
        tape.loc[tape["stock"].eq(stocks[0])], pd.DataFrame(columns=["date", "stock", "market_status", "source"]),
        None, None, identity,
    ))
    pd.DataFrame({"stock": stocks, "delist_date": [pd.NaT, pd.NaT]}).to_parquet(data / "roster.parquet", index=False)
    pd.DataFrame({"date": days, "open": 4000.0, "close": 4000.0}).to_parquet(data / "benchmark.parquet", index=False)
    pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "stock": pd.Series(dtype=str),
                  "source": pd.Series(dtype=str), "market_status": pd.Series(dtype=str)}).to_parquet(
        data / "market_status.parquet", index=False,
    )
    _json(expert / "status.json", {"status": "completed"})
    _json(expert / "config/study.json", {
        "source_run_id": "base", "stock_cap": 2, "seed": 42,
        "portfolio": asdict(Strategy(top_n=1, rebalance_days=1)), "initial_cash": 1_000_000,
        "expense_model": asdict(StudyCostModel()),
        "cost_multipliers": {"normal": 1, "double": 2},
    })
    _json(expert / "data_snapshots/coverage.json", {"source_run_id": "base", "frozen_input_sha256": {
        file.name: expert_replay._sha(file) for file in data.glob("*.parquet")
    }})
    folds = []
    for fold, start, end, label, positive in (
        ("oos_1", "2025-03-03", "2025-03-04", "2025-02-28", stocks[0]),
        ("oos_2", "2025-03-05", "2025-03-07", "2025-03-04", stocks[1]),
    ):
        folds.append({
            "period": fold, "evaluation_start": start, "evaluation_end": end,
            "models": {part: {"last_label_end": label} for part in ("train", "validation", "calibration")},
            "arms": {"fusion": {"execution": {"normal": {}, "double": {}}}},
        })
        positions = tape.loc[tape["date"].between(start, end), ["date", "stock"]].copy()
        positions["score"] = positions["stock"].eq(positive).map({True: 1, False: -1})
        out = expert / "backtests" / fold
        out.mkdir(parents=True)
        positions.assign(q10=-0.1, q50=0.1, q90=0.3).to_parquet(out / "fusion_predictions.parquet", index=False)
    _json(expert / "reports/expert_research.json", {"run": {"run_id": "expert"}, "folds": folds})
    release = {"status": "candidate", "release_id": "candidate-test", "source_run_id": "expert", "arm": "fusion"}
    return runs, {
        **{key: release[key] for key in ("release_id", "source_run_id", "arm")},
        "release": release, "diagnostic": True, "symbol": stocks[0],
        "start": "2025-03-03", "end": "2025-03-07", "cost": "normal",
    }


def test_custom_portfolio_replay_keeps_positions_across_folds(archive):
    runs, spec = archive
    identity = expert_replay.replay_identity(spec)
    assert [row["fold"] for row in identity["model_versions"]] == ["oos_1", "oos_2"]
    output = expert_replay.run(run_id="interval-result", spec=spec)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["window"]["stock_count"] == 2 and report["window"]["sessions"] == 5
    trades = pd.read_parquet(runs / "interval-result/backtests/custom/fusion_normal_trades.parquet")
    assert trades["symbol"].nunique() == 2
    position = pd.read_parquet(runs / "interval-result/backtests/custom/fusion_normal_positions.parquet")
    assert position.loc[position["date"].eq("2025-03-05") & position["stock"].eq(spec["symbol"]), "shares"].gt(0).all()
    exit_event = next(event for event in report["chart"]["strategies"][0]["events"] if event["action"] == "SELL")
    assert exit_event["time"] == "2025-03-05" or exit_event["signal_date"] == "2025-03-05"
    assert all(event["side"] in {"BUY", "SELL"} for event in report["chart"]["strategies"][0]["events"])
    assert len(report["chart"]["bars"]) == 5
    assert report["ledger_metrics"]["trade_count"] == len(trades)
    assert report["source"] == identity
    shortened = expert_replay.run(run_id="short-result", spec={**spec, "start": "2025-03-05", "end": "2025-03-06"})
    sliced = json.loads(shortened.read_text(encoding="utf-8"))
    assert sliced["window"]["portfolio_anchor"] == "2025-03-03"
    assert sliced["window"]["opening_cash"] < 1_000_000
    assert [bar["time"] for bar in sliced["chart"]["bars"]] == ["2025-03-05", "2025-03-06"]
    for kind in ("daily", "positions"):
        full = pd.read_parquet(runs / f"interval-result/backtests/custom/fusion_normal_{kind}.parquet")
        narrow = pd.read_parquet(runs / f"short-result/backtests/custom/fusion_normal_{kind}.parquet")
        same = full.loc[full["date"].isin(narrow["date"])].reset_index(drop=True)
        pd.testing.assert_frame_equal(same.drop(columns="run_id"), narrow.drop(columns="run_id"))


def test_missing_dates_and_future_publication_cannot_pass(archive):
    _, spec = archive
    with pytest.raises(ValueError, match="缺少当时可用的冻结模型分数"):
        expert_replay.run(run_id="partial", spec={**spec, "start": "2025-02-28", "end": "2025-03-10"})
    with pytest.raises(ValueError, match="缺少当时可用的冻结模型分数"):
        expert_replay.run(run_id="market-only", spec={**spec, "start": "2025-02-28", "end": "2025-03-02"})
    with pytest.raises(ValueError, match="候选研究"):
        expert_replay.replay_identity({**spec, "diagnostic": False})
    release = {
        **spec["release"], "status": "approved", "manifest_sha256": "b" * 64,
        "model_versions": [{"run_id": "expert", "fold": "oos_1", "valid_from": "2025-03-03",
                            "valid_through": "2025-03-04", "training_max_label_date": "2025-02-28",
                            "available_at": "2025-03-05T09:00:00+08:00"}],
    }
    with pytest.raises(ValueError, match="尚未发布"):
        expert_replay.replay_identity({**spec, "release": release})
    release["model_versions"][0]["available_at"] = "2025-03-01T09:00:00+08:00"
    with pytest.raises(ValueError, match="超出已有验证"):
        expert_replay.replay_identity({**spec, "release": release, "end": "2025-03-10"})


def test_external_rank_honors_positive_threshold_and_symbol_tie_break():
    days = pd.date_range("2025-03-03", periods=4)
    external = pd.DataFrame({"date": days, "stock": "000002.SZ", "score": [0.2, 0.2, -0.1, 0.3]})
    original = pd.DataFrame({
        "date": [days[0], days[1], days[2], days[3]],
        "stock": ["000001.SZ", "000003.SZ", "000003.SZ", "000003.SZ"], "score": [0.2, 0.2, -0.2, 0.4],
    })
    result = expert_stock_inference.original_pool_rank(external, original, top_n=1, min_score=0)
    assert result["pool_rank"].tolist() == [2, 1, 1, 2]
    assert result["execution_score"].tolist() == [0, 0.2, 0, 0]


def test_hybrid_replay_uses_decision_scores_without_fake_quantiles(archive):
    runs, original = archive
    expert = runs / "expert"
    report_path = expert / "reports/expert_research.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    arm = "knn60_multimodal40"
    for fold in report["folds"]:
        period = fold["period"]
        fusion = pd.read_parquet(expert / f"backtests/{period}/fusion_predictions.parquet")
        mixed = fusion[["date", "stock", "score"]].copy()
        knn_rank = fusion["score"].map({-1: 0.5, 1: 1.0})
        multi_rank = 1.5 - knn_rank
        mixed["knn_q50"] = fusion["score"]
        mixed["multimodal_q50"] = -fusion["score"]
        for prefix in ("knn", "multimodal"):
            mixed[f"{prefix}_q10"] = mixed[f"{prefix}_q50"] - 1
            mixed[f"{prefix}_q90"] = mixed[f"{prefix}_q50"] + 1
            for quantile in ("q10", "q50", "q90"):
                mixed[f"{prefix}_raw_{quantile}"] = mixed[f"{prefix}_{quantile}"]
        mixed["knn_rank"], mixed["multimodal_rank"] = knn_rank, multi_rank
        mixed["hybrid_score"] = 0.6 * knn_rank + 0.4 * multi_rank
        mixed["score"] = mixed["hybrid_score"]
        mixed["effective_knn_weight"], mixed["effective_multimodal_weight"] = 0.6, 0.4
        mixed["fallback_reason"] = ""
        for component in ("knn", "multimodal"):
            mixed[[f"{component}_q10", f"{component}_q50", f"{component}_q90"]] = [-.1, .01, .2]
        mixed.to_parquet(expert / f"backtests/{period}/{arm}_predictions.parquet", index=False)
        fold["arms"][arm] = {"execution": {"normal": {}, "double": {}}}
    _json(report_path, report)
    release = {"status": "candidate", "release_id": "hybrid-candidate", "source_run_id": "expert", "arm": arm}
    spec = original | {"release": release, "release_id": release["release_id"], "arm": arm}
    identity = expert_replay.replay_identity(spec)
    assert "expert_hybrid_study.py" not in identity["code_sha256"]
    output = expert_replay.run(run_id="hybrid-replay", spec=spec | {"input_identity": identity})
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["ledger_metrics"]["trade_count"] > 0
    assert all(result["verification"].values())
    assert "KNN 60% + 多模态 40%" in result["chart"]["strategies"][0]["label"]
    saved = pd.read_parquet(runs / f"hybrid-replay/backtests/custom/{arm}_predictions.parquet")
    assert not {"q10", "q50", "q90"}.intersection(saved.columns)
    prediction = result["chart"]["strategies"][0]["predictions"][0]
    assert prediction["q50"] is None and prediction["score_semantics"] == "knn60_multimodal40_decision_rank"
    assert prediction["effective_knn_weight"] == 0.6


def test_hybrid_replay_generates_the_requested_tail(archive, monkeypatch):
    runs, original = archive
    expert = runs / "expert"
    report_path = expert / "reports/expert_research.json"
    research = json.loads(report_path.read_text(encoding="utf-8"))
    arm = "knn60_multimodal40"
    for fold in research["folds"]:
        period = fold["period"]
        fusion = pd.read_parquet(expert / f"backtests/{period}/fusion_predictions.parquet")
        mixed = fusion[["date", "stock", "score"]].copy()
        mixed["knn_rank"] = fusion["score"].map({-1: 0.5, 1: 1.0})
        mixed["multimodal_rank"] = 1.5 - mixed["knn_rank"]
        mixed["hybrid_score"] = 0.6 * mixed["knn_rank"] + 0.4 * mixed["multimodal_rank"]
        mixed["score"] = mixed["hybrid_score"]
        mixed["effective_knn_weight"], mixed["effective_multimodal_weight"] = 0.6, 0.4
        mixed["fallback_reason"] = ""
        mixed.to_parquet(expert / f"backtests/{period}/{arm}_predictions.parquet", index=False)
        fold["arms"][arm] = {"execution": {"normal": {}, "double": {}}}
    _json(report_path, research)
    release = {"status": "candidate", "release_id": "hybrid-tail", "source_run_id": "expert", "arm": arm}
    spec = original | {"release": release, "release_id": release["release_id"], "arm": arm, "end": "2025-03-10"}

    def extend_benchmark(inputs, end, benchmark):
        base = benchmark.reset_index()
        extra = pd.DataFrame({"date": pd.bdate_range(base["date"].max() + pd.Timedelta(days=1), end)})
        extra["open"] = extra["close"] = 4000.0
        return pd.concat([base, extra], ignore_index=True).set_index("date")

    def generate_tail(inputs, timeline, frame, market):
        source = frame if len(frame) else pd.read_parquet(inputs.files["panel.parquet"])
        archived_end = pd.Timestamp("2025-03-07")
        generated_days = timeline.sessions[timeline.sessions > archived_end]
        tails = []
        for day in generated_days:
            tail = source.loc[source["date"].eq(archived_end)].copy()
            tail["date"] = day
            tails.append(tail)
        scores = pd.concat(tails)[["date", "stock"]].copy()
        scores["knn_rank"] = scores["stock"].map({"600000.SH": 1.0, "000001.SZ": 0.5})
        scores["multimodal_rank"] = 1.5 - scores["knn_rank"]
        scores["hybrid_score"] = 0.6 * scores["knn_rank"] + 0.4 * scores["multimodal_rank"]
        scores["score"] = scores["hybrid_score"]
        scores["effective_knn_weight"], scores["effective_multimodal_weight"] = 0.6, 0.4
        scores["fallback_reason"] = ""
        for component in ("knn", "multimodal"):
            scores[[f"{component}_q10", f"{component}_q50", f"{component}_q90"]] = [-.1, .01, .2]
        active = pd.concat([frame, *tails], ignore_index=True)
        active = active.loc[active["date"].isin(timeline.sessions)]
        evidence = {"generated_dates": [str(day.date()) for day in generated_days]}
        return active, market, scores, evidence

    monkeypatch.setattr("my_strategy.research_workbench.expert_tail_replay.extend_benchmark", extend_benchmark)
    monkeypatch.setattr("my_strategy.research_workbench.expert_tail_replay.generate_tail", generate_tail)
    # This fixture supplies its own synthetic benchmark and tape without local market files.
    monkeypatch.setattr("my_strategy.research_workbench.expert_tail_replay.scoped_revision", lambda inputs, pinned: None)
    calendar = runs.parent / "calendar.csv"
    calendar.write_text("date,is_trading_day\n2025-03-10,1\n2025-03-11,1\n2025-03-12,1\n2025-03-13,1\n", encoding="utf-8")
    monkeypatch.setattr(latent_api, "_calendar_path", lambda: calendar)
    output = expert_replay.run(run_id="hybrid-tail-replay", spec=spec)
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["coverage"]["requested_end"] == result["coverage"]["model_end"] == "2025-03-10"
    assert result["coverage"]["generated_tail"]["generated_dates"] == ["2025-03-10"]
    assert result["ledger_scope"]["end"] == "2025-03-10"
    for kind in ("daily", "positions", "selection_candidates"):
        table = pd.read_parquet(runs / f"hybrid-tail-replay/backtests/custom/{arm}_normal_{kind}.parquet")
        assert pd.to_datetime(table["date"]).max() == pd.Timestamp("2025-03-10")
    for kind in ("orders", "trades"):
        assert (runs / f"hybrid-tail-replay/backtests/custom/{arm}_normal_{kind}.parquet").is_file()
    assert result["ledger_metrics"]["trade_count"] > 0
    pending = result["pending_orders"]
    assert pending["status"] == "pending"
    assert pending["signal_date"] == "2025-03-10"
    assert pending["execution_date"] == "2025-03-11"
    assert pending["orders"] and all(order["status"] == "pending" and order["filled_shares"] is None
                                    for order in pending["orders"])
    saved_pending = pd.read_parquet(runs / f"hybrid-tail-replay/backtests/custom/{arm}_normal_pending.parquet")
    assert saved_pending.loc[saved_pending["status"].eq("pending"), "filled_shares"].isna().all()
    original_orders = pd.read_parquet(runs / f"hybrid-tail-replay/backtests/custom/{arm}_normal_orders.parquet")
    assert pd.to_datetime(original_orders["date"]).max() <= pd.Timestamp("2025-03-10")
    with pytest.raises(ValueError, match="早于首个可用模型日"):
        expert_replay.replay_identity(spec | {"start": "2025-02-28"})

    later = expert_replay.run(run_id="hybrid-tail-only", spec=spec | {"start": "2025-03-10", "end": "2025-03-11"})
    result = json.loads(later.read_text(encoding="utf-8"))
    assert result["coverage"]["model_start"] == "2025-03-10"
    assert result["coverage"]["model_end"] == "2025-03-11"
    assert result["coverage"]["generated_tail"]["generated_dates"] == ["2025-03-10", "2025-03-11"]
    assert result["window"]["start"] == "2025-03-10" and result["window"]["end"] == "2025-03-11"
    assert result["ledger_metrics"]["trade_count"] > 0
    for kind in ("daily", "positions", "selection_candidates"):
        table = pd.read_parquet(runs / f"hybrid-tail-only/backtests/custom/{arm}_normal_{kind}.parquet")
        dates = set(pd.to_datetime(table["date"]).dt.strftime("%Y-%m-%d"))
        assert {"2025-03-10", "2025-03-11"}.issubset(dates)

    requested = spec | {"start": "2025-03-11", "end": "2025-03-12"}
    cli_path = expert_replay.run(run_id="hybrid-narrow-cli", spec=requested)
    cli = json.loads(cli_path.read_text(encoding="utf-8"))
    assert cli["ledger_scope"]["start"] == "2025-03-03"
    assert cli["coverage"]["generated_tail"]["generated_dates"] == ["2025-03-10", "2025-03-11", "2025-03-12"]
    production = {**release, "status": "production_fallback", "production_source": "research_candidate"}
    ui_spec = {**requested, "release": production, "scope": "watchlist", "symbols": ["600000.SH"]}
    ui_path = expert_replay.run(run_id="hybrid-narrow-ui", spec=ui_spec)
    ui = json.loads(ui_path.read_text(encoding="utf-8"))
    assert ui["source"]["full_pool_continuous"] is True
    assert ui["ledger_scope"] == cli["ledger_scope"]
    assert (ui["window"]["start"], ui["window"]["end"], ui["window"]["sessions"]) == ("2025-03-11", "2025-03-12", 2)
    assert ui["window"]["opening_date"] == "2025-03-10"
    assert ui["window"]["opening_equity"] == pytest.approx(cli["window"]["opening_equity"])
    assert ui["window"]["window_return"] == pytest.approx(cli["window"]["window_return"])
    series = {entry["id"]: entry["points"] for entry in ui["performance"]["series"]}
    assert all([point["date"] for point in points] == ["2025-03-11", "2025-03-12"] for points in series.values())
    assert series["full_pool"][-1]["cumulative_return"] == pytest.approx(cli["window"]["window_return"])
    watch_daily = pd.read_parquet(runs / "hybrid-narrow-ui/backtests/custom/watchlist_normal_daily.parquet")
    assert watch_daily["date"].tolist() == ["2025-03-11", "2025-03-12"]
    assert watch_daily["equity"].iloc[0] == pytest.approx(1_000_000)

    from my_strategy.research_workbench import expert_candidates

    binding = expert_candidates.bind_parent(ui_path.parent.parent)
    child_path = expert_replay.run(run_id="hybrid-narrow-observation", spec={
        **ui_spec, "plan_next": True, "candidate_of": "hybrid-narrow-ui", "parent_binding": binding,
    })
    child = json.loads(child_path.read_text(encoding="utf-8"))
    observation = expert_candidates.read_replay(child_path.parent.parent)
    assert child["ledger_scope"] == ui["ledger_scope"] and child["window"] == ui["window"]
    assert observation["signal_date"] == "2025-03-12" and observation["trade_date"] == "2025-03-13"
    score = stock_chart_api._predictions(
        ui_path.parent.parent, "baseline", "full_pool", "custom", "600000.SH", "2025-03-12", "2025-03-12", replay=True,
    )[0]
    assert score["q50"] is None and score["knn_q10"] == -.1 and score["multimodal_q90"] == .2
    assert score["score_semantics"] == "knn60_multimodal40_decision_rank"

    single_path = expert_replay.run(run_id="hybrid-narrow-stock", spec={**ui_spec, "scope": "single_stock"})
    single = json.loads(single_path.read_text(encoding="utf-8"))
    action = single["latest_action"]
    assert action["score_semantics"] == "rank_blend" and action["q50"] is None
    assert action["knn_q50"] == .01 and action["effective_multimodal_weight"] == .4
    assert (action["original_pool"]["rank"], action["original_pool"]["total"]) == (1, 2)

    personal = expert_replay.run(run_id="hybrid-tail-watchlist", spec=spec | {
        "scope": "watchlist", "symbols": ["600000.SH"],
    })
    result = json.loads(personal.read_text(encoding="utf-8"))
    assert result["coverage"]["requested_end"] == result["coverage"]["model_end"] == "2025-03-10"
    assert result["coverage"]["generated_tail"]["generated_dates"] == ["2025-03-10"]
    for account in ("full_pool", "watchlist"):
        table = pd.read_parquet(runs / f"hybrid-tail-watchlist/backtests/custom/{account}_normal_daily.parquet")
        assert pd.to_datetime(table["date"]).max() == pd.Timestamp("2025-03-10")
        assert result["accounts"][account]["metrics"]["trade_count"] > 0


def test_tail_continuation_cache_hits_only_on_identical_fingerprints(archive, monkeypatch):
    runs, _ = archive
    monkeypatch.setattr(expert_tail_replay, "_cache_root", lambda: runs.parent / "tail-cache")
    scores = pd.DataFrame({
        "date": pd.to_datetime(["2025-03-10"]), "stock": ["600000.SH"],
        "score": [0.5], "knn_rank": [1.0], "multimodal_rank": [0.0], "hybrid_score": [0.6],
    })
    identity = {
        "model": "expert/historical_replay", "predictions_sha256": "a" * 64,
        "sessions": ["2025-03-10"], "code": {"models.py": "b" * 64}, "orchestrator": "d" * 64,
        "inputs": {"khquant_raw.db": {"size": 1, "mtime_ns": 1}}, "datasets": {"panel.parquet": "c" * 64},
    }
    key = expert_tail_replay.cache_key(identity)
    expert_tail_replay._cache_write(key, identity, scores, {"eligible_tail_rows": 1})
    hit = expert_tail_replay._cache_read(key, identity)
    assert hit is not None and hit[0].equals(scores) and hit[1]["eligible_tail_rows"] == 1
    for field, value in (
        ("model", "other/fold"), ("sessions", ["2025-03-11"]),
        ("inputs", {"khquant_raw.db": {"size": 2, "mtime_ns": 1}}),
        ("code", {"models.py": "d" * 64}), ("datasets", {"panel.parquet": "e" * 64}),
    ):
        assert expert_tail_replay._cache_read(key, {**identity, field: value}) is None, field
    (runs.parent / "tail-cache" / key / "scores.parquet").write_bytes(b"corrupted")
    assert expert_tail_replay._cache_read(key, identity) is None


def test_tail_cache_key_requires_every_identity_field(archive):
    identity = {
        "model": "expert/historical_replay", "predictions_sha256": "a" * 64, "sessions": ["2026-11-23"],
        "code": {"models.py": "a" * 64}, "orchestrator": "d" * 64,
        "inputs": {"khquant_raw.db": {"size": 1, "mtime_ns": 1}},
        "datasets": {"panel.parquet": "b" * 64},
    }
    assert expert_tail_replay.cache_key(identity) == expert_tail_replay.cache_key(json.loads(json.dumps(identity)))
    with pytest.raises(ValueError, match="缓存身份"):
        expert_tail_replay.cache_key({**identity, "sessions": []})
    for missing in ("code", "orchestrator"):
        with pytest.raises(ValueError, match="缓存身份"):
            expert_tail_replay.cache_key({key: value for key, value in identity.items() if key != missing})
    assert expert_tail_replay.cache_key(identity) != expert_tail_replay.cache_key(
        {**identity, "orchestrator": "e" * 64})


def _tail_inputs(inputs, timeline, generated_days, stocks=("600000.SH", "000001.SZ")):
    scores = pd.DataFrame([
        {"date": day, "stock": stock}
        for day in generated_days for stock in stocks
    ])
    scores["knn_rank"] = scores["stock"].map({stocks[0]: 1.0, stocks[1]: 0.5})
    scores["multimodal_rank"] = 1.5 - scores["knn_rank"]
    scores["hybrid_score"] = 0.6 * scores["knn_rank"] + 0.4 * scores["multimodal_rank"]
    scores["score"] = scores["hybrid_score"]
    scores["effective_knn_weight"], scores["effective_multimodal_weight"] = 0.6, 0.4
    scores["fallback_reason"] = ""
    return scores


def _tail_timeline(inputs):
    timeline = expert_replay._timeline(inputs)
    latest = inputs.versions[-1]
    return timeline, timeline.requested[timeline.requested > pd.Timestamp(latest.end)]


def test_tail_continuation_cache_roundtrips_a_scores_frame_and_evidence(archive, monkeypatch):
    runs, _ = archive
    monkeypatch.setattr(expert_tail_replay, "_cache_root", lambda: runs.parent / "tail-cache")
    identity = {
        "model": "expert/historical_replay", "predictions_sha256": "a" * 64,
        "sessions": ["2025-03-10"], "code": {"models.py": "b" * 64}, "orchestrator": "d" * 64,
        "inputs": {"khquant_raw.db": {"size": 1, "mtime_ns": 1}}, "datasets": {"panel.parquet": "c" * 64},
    }
    key = expert_tail_replay.cache_key(identity)
    scores = pd.DataFrame({
        "date": pd.to_datetime(["2025-03-10", "2025-03-10"]), "stock": ["000001.SZ", "600000.SH"],
        "trade_date": pd.NaT, "label_end": pd.NaT, "target": float("nan"), "score": [0.4, 0.8],
    })
    evidence = {"eligible_tail_rows": 2, "knn_backend": {"actual_device": "cpu"}}
    expert_tail_replay._cache_write(key, identity, scores, evidence)
    cached = expert_tail_replay._cache_read(key, identity)
    assert cached is not None
    stored, stored_evidence = cached
    pd.testing.assert_frame_equal(stored, scores)
    assert stored_evidence == evidence


def test_configurable_replay_uses_verified_content_and_original_costs(archive, monkeypatch):
    runs, spec = archive
    store = ExpertArtifactStore(runs.parent / "content")
    monkeypatch.setattr(expert_replay, "ExpertArtifactStore", lambda: store)
    snapshots = runs / "base/data_snapshots"
    refs = {file.stem: store.put_file(file) for file in snapshots.glob("*.parquet")}
    store.write_manifest("expert", {f"frozen_inputs/{name}/{name}.parquet": ref for name, ref in refs.items()},
                         metadata={"task": "latent-expert-research", "source_run_id": "base"})

    config_path = runs / "expert/config/study.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    rates = StudyCostModel(commission=0.0012)
    config.update(
        model_spec={"preset": "custom"}, sources={name: asdict(ref) for name, ref in refs.items()},
        expense_model=asdict(rates), execution_costs={cost: asdict(scaled_study_cost(value, rates))
                                                      for cost, value in config["cost_multipliers"].items()},
    )
    _json(config_path, config)
    output = expert_replay.run(run_id="custom-cost", spec={**spec, "cost": "double"})
    replay = json.loads(output.read_text(encoding="utf-8"))
    assert replay["source"]["execution_costs"]["commission"] == 0.0024
    trades = pd.read_parquet(runs / "custom-cost/backtests/custom/fusion_double_trades.parquet")
    assert len(trades) > 0
    for trade in trades.itertuples(index=False):
        side = "BUY" if trade.action == "BUY" else "SELL"
        assert trade.fee == pytest.approx(scaled_study_cost(2, rates).fees(side, trade.price * trade.shares))
    store.write_manifest("knn-expert", {f"frozen_inputs/{name}/{name}.parquet": ref for name, ref in refs.items()},
                         metadata={"task": "expert-knn-calibration-replay", "source_run_id": "model-parent"})
    config["model_source_run_id"] = "model-parent"
    files, digests = expert_replay._content_files(runs / "knn-expert", config, expert_replay.PANEL_FILES)
    assert set(files) == set(expert_replay.PANEL_FILES)
    assert digests == {f"{name}.parquet": ref.sha256 for name, ref in refs.items()}
    config["sources"]["panel"]["sha256"] = "f" * 64
    _json(config_path, config)
    with pytest.raises(ValueError, match="工件清单与配置"):
        expert_replay.replay_identity(spec)


def test_cached_forecast_skips_refitting_on_a_value_identical_second_call(archive, monkeypatch):
    runs, _ = archive
    monkeypatch.setattr(expert_tail_replay, "_cache_root", lambda: runs.parent / "tail-cache")
    tail = pd.DataFrame({"date": pd.to_datetime(["2025-03-10", "2025-03-10"]),
                         "stock": ["000001.SZ", "600000.SH"]})
    identity = {
        "model": "expert/historical_replay", "predictions_sha256": "a" * 64,
        "sessions": ["2025-03-10"], "code": {"models.py": "a" * 64}, "orchestrator": "d" * 64,
        "inputs": {"khquant_raw.db": {"size": 1, "mtime_ns": 1}}, "datasets": {"panel.parquet": "b" * 64},
    }
    calls = []

    def fake_forecast(*, tail, **kwargs):
        calls.append(len(tail))
        return tail.assign(score=0.5, hybrid_score=0.5), {"eligible_tail_rows": len(tail)}

    monkeypatch.setattr(expert_tail_replay, "_forecast_tail", fake_forecast)

    def data_for(rows):
        return expert_tail_replay.ForecastData(
            latest=None, report={}, config={}, hybrid={}, fold={}, offsets=None, code=identity["code"],
            combined=pd.DataFrame(), training_eligible=pd.Series(dtype=bool), train=pd.DataFrame(), cal=pd.DataFrame(),
            evaluation=pd.DataFrame(), tail=rows,
        )

    first, first_evidence = expert_tail_replay._cached_forecast(data_for(tail), identity)
    second, second_evidence = expert_tail_replay._cached_forecast(data_for(tail), identity)
    assert calls == [2]  # the second call never reached the forecaster
    assert first_evidence["cache"]["status"] == "miss"
    assert second_evidence["cache"]["status"] == "hit"
    assert first_evidence["cache"]["key"] == second_evidence["cache"]["key"]
    pd.testing.assert_frame_equal(second, first)

    narrowed, narrowed_evidence = expert_tail_replay._cached_forecast(data_for(tail.iloc[:1]), identity)
    assert calls == [2, 1]  # a mismatched row set is rebuilt, never partially reused
    assert narrowed_evidence["cache"]["status"] == "miss"
    assert len(narrowed) == 1

@pytest.mark.parametrize(("name", "archived_hash", "verify_native"), [
    ("expert_research.py", "326e56692cfd5818d842b9333deb8dcc22171c38aa5c0f229a7f31bd2834903b", True),
    ("signal_experts.py", "692283c43267435dd008436a40d557c1472ed8ac4cec556aa17bb00f5952e14b", False),
])
def test_tail_prepares_reviewed_supertrend_source_pairs(tmp_path, name, archived_hash, verify_native):
    latest = SimpleNamespace(path=tmp_path, fold="historical_replay")
    report = {"folds": [], "historical_review": {"period": latest.fold}}
    hybrid = {
        "engine": "knn60_multimodal40", "knn_weight": 0.6, "multimodal_weight": 0.4,
        "knn": {"calibration": {"method": "additive_residual_quantiles", "offsets": [0, 0, 0]}},
    }

    _, _, evidence = expert_tail_replay._prepared(None, latest, report, {"code_sha256": {name: archived_hash}}, hybrid)
    assert evidence[name]["match"] is False
    assert evidence[name]["requires_native_reconciliation"] is verify_native

    with pytest.raises(ValueError, match=name):
        expert_tail_replay._prepared(None, latest, report, {"code_sha256": {name: "a" * 64}}, hybrid)


def test_tail_blend_reconciliation_rejects_archived_scores_that_do_not_replay(tmp_path):
    from my_strategy.research_workbench.expert_hybrid_study import _blend_predictions

    columns = list(expert_tail_replay.models.QUANTILE_COLUMNS)
    dates = pd.to_datetime(["2025-03-03"] * 4 + ["2025-03-04"] * 4)
    index = pd.RangeIndex(8)
    knn = pd.DataFrame({"date": dates, **{name: [1.0, 2.0, 3.0, 4.0, 0.5, 1.5, 2.5, 3.5] for name in columns}}, index=index)
    multimodal = pd.DataFrame({"date": dates, **{name: [3.0, 1.0, 4.0, 2.0, 2.0, 3.0, 1.0, 4.0] for name in columns}}, index=index)
    blend = _blend_predictions(knn, multimodal)
    frame = pd.DataFrame({"date": dates, "stock": [f"{position:06d}.SZ" for position in range(8)]}).join(blend)
    folder = tmp_path / "expert" / "fold"
    folder.mkdir(parents=True)
    path = folder / "predictions.parquet"
    frame.to_parquet(path, index=False)
    latest = SimpleNamespace(path=folder, predictions=path)

    assert expert_tail_replay._reconcile_blend(latest) == len(frame)

    frame.assign(hybrid_score=frame["hybrid_score"] + 0.01).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="混合规则"):
        expert_tail_replay._reconcile_blend(latest)

    frame.assign(fallback_reason="knn_missing_or_invalid").to_parquet(path, index=False)
    with pytest.raises(ValueError, match="降级原因"):
        expert_tail_replay._reconcile_blend(latest)


def test_tail_source_identity_reads_the_frozen_prediction_fingerprint():
    latest = SimpleNamespace(path=Path("expert"), fold="oos_1")
    inputs = SimpleNamespace(identity={"source_files": {"expert/oos_1": {
        "predictions_sha256": "c" * 64,
    }}})
    identity = expert_tail_replay._source_identity(inputs, latest, {"models.py": "a" * 64}, ["2025-03-10"])
    assert identity["predictions_sha256"] == "c" * 64
    assert identity["model"] == "expert/oos_1" and identity["sessions"] == ["2025-03-10"]

    with pytest.raises(ValueError, match="冻结预测指纹"):
        expert_tail_replay._source_identity(SimpleNamespace(identity={}), latest, {}, ["2025-03-10"])


def _seq_replay_archive(archive, monkeypatch):
    runs, spec = archive
    monkeypatch.setattr(expert_seq_lstm, "SEQ_GRID", ({"lookback": 2},))
    panel_path = runs / "base/data_snapshots/panel.parquet"
    panel = pd.read_parquet(panel_path)
    other_stock = next(stock for stock in panel["stock"].unique() if stock != spec["symbol"])
    panel = panel.loc[~panel["stock"].eq(other_stock) | panel["date"].ge(pd.Timestamp("2025-03-05"))]
    panel.to_parquet(panel_path, index=False)
    coverage_path = runs / "expert/data_snapshots/coverage.json"
    coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    coverage["frozen_input_sha256"]["panel.parquet"] = expert_replay._sha(panel_path)
    _json(coverage_path, coverage)
    config_path = runs / "expert/config/study.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["features"] = {"seq_lstm": ["return_1d"]}
    _json(config_path, config)
    eligible, evidence = expert_research._sequence_eligibility(panel, config["features"])
    assert evidence["excluded_signal_rows"] == 2
    ready = set(pd.MultiIndex.from_frame(panel.loc[eligible, ["date", "stock"]]))
    for fold in ("oos_1", "oos_2"):
        path = runs / f"expert/backtests/{fold}/fusion_predictions.parquet"
        predictions = pd.read_parquet(path)
        keep = [key in ready for key in pd.MultiIndex.from_frame(predictions[["date", "stock"]])]
        predictions.loc[keep].to_parquet(path, index=False)
    return spec


def test_seq_replay_reconstructs_common_score_pool_from_full_frozen_history(archive, monkeypatch):
    spec = _seq_replay_archive(archive, monkeypatch)
    inputs = expert_replay._inputs(spec)
    timeline = expert_replay._timeline(inputs)
    frame, _, _, _, _, scores = expert_replay._tape(inputs, timeline)

    assert len(frame) == 8
    assert scores["score"].notna().sum() == 7
    assert scores.loc[scores["score"].notna(), "date"].min() == pd.Timestamp("2025-03-03")
    excluded = scores.loc[frame["signal_eligible"].eq(True) & scores["score"].isna()]
    assert excluded[["date", "stock"]].to_dict("records") == [
        {"date": pd.Timestamp("2025-03-05"), "stock": "000001.SZ"},
    ]


def test_seq_replay_still_rejects_missing_extra_duplicate_and_nonfinite_scores(archive, monkeypatch):
    spec = _seq_replay_archive(archive, monkeypatch)
    inputs = expert_replay._inputs(spec)
    timeline = expert_replay._timeline(inputs)
    path = inputs.versions[0].predictions
    original = pd.read_parquet(path)
    assert len(original) == 2
    extra = pd.concat([original, original.assign(stock="000001.SZ")], ignore_index=True)
    nonfinite = original.copy()
    nonfinite.loc[:, "q50"] = float("inf")
    for changed in (
        original.iloc[:0],
        extra,
        pd.concat([original, original], ignore_index=True),
        nonfinite,
    ):
        changed.to_parquet(path, index=False)
        with pytest.raises(ValueError, match="冻结分数不覆盖"):
            expert_replay._tape(inputs, timeline)
    original.to_parquet(path, index=False)


def test_legacy_replay_still_requires_every_signal_eligible_stock_day(archive):
    _, spec = archive
    inputs = expert_replay._inputs(spec)
    path = inputs.versions[0].predictions
    predictions = pd.read_parquet(path)
    predictions.iloc[1:].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="冻结分数不覆盖"):
        expert_replay._tape(inputs, expert_replay._timeline(inputs))
