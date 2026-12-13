from dataclasses import replace
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.latent_quant import models
from my_strategy.latent_quant.data import BASE_FEATURES, EXTRA_FEATURES, _stock_features
from my_strategy.latent_quant.signal_experts import forecast_experts
from my_strategy.research_workbench import expert_tail_replay
from my_strategy.research_workbench.data import _attach_labels
from my_strategy.research_workbench.expert_hybrid_study import _blend_predictions
from my_strategy.research_workbench.expert_replay import Timeline, Version


def _inputs(tmp_path: Path):
    stocks = ["600000.SH", "000001.SZ"]
    days = pd.bdate_range("2025-01-02", periods=200)
    rows = pd.MultiIndex.from_product([days, stocks], names=["date", "stock"]).to_frame(index=False)
    rows["exchange"] = rows["stock"].str[-2:]
    for column in ("trade_open", "trade_high", "trade_low", "trade_close"):
        rows[column] = 10.0
    sequence = rows.groupby("stock").cumcount().to_numpy(dtype=float)
    rows["trade_close"] += 0.2 * np.sin(sequence / 3)
    rows["trade_open"] = rows["trade_close"] - 0.01
    rows["trade_high"] = rows["trade_close"] + 0.05
    rows["trade_low"] = rows["trade_close"] - 0.05
    rows["open"] = 2 * rows["trade_open"]
    rows["high"] = 2 * rows["trade_high"]
    rows["low"] = 2 * rows["trade_low"]
    rows["close"] = 2 * rows["trade_close"]
    rows["volume"] = rows["feature_volume"] = 2_000_000.0
    rows["amount"] = 20_000_000.0
    rows["turnover"] = 1.0
    rows["source"] = "raw"
    rows["has_trade_price"] = True
    rows["board"] = "sh_main"
    rows["industry"] = "bank"
    rows["suspended"] = False
    rows["breadth"] = 0.5
    featured = pd.concat([_stock_features(part, days) for _, part in rows.groupby("stock")], ignore_index=True)
    benchmark = pd.DataFrame({"date": days, "open": 4000.0, "close": 4000.0}).set_index("date")
    _attach_labels(featured, days, None, benchmark, horizon=5)
    featured["signal_eligible"] &= np.isfinite(featured[[*BASE_FEATURES, *EXTRA_FEATURES]]).all(axis=1)
    archived = featured.loc[featured["date"].le(days[179])].copy().reset_index(drop=True)
    roster = pd.DataFrame({"stock": stocks, "exchange": ["SH", "SZ"], "board": ["sh_main", "sz_main"],
                           "list_date": pd.Timestamp("2020-01-01"), "delist_date": pd.NaT}).set_index("stock")
    files = tmp_path / "frozen"
    files.mkdir()
    archived.to_parquet(files / "panel.parquet", index=False)
    roster.reset_index().to_parquet(files / "roster.parquet", index=False)
    pd.DataFrame(columns=["date", "stock", "market_status", "source"]).to_parquet(files / "market_status.parquet", index=False)
    version = Version(tmp_path, "historical_replay", str(days[0].date()), str(days[179].date()), "2025-01-01", None,
                      files / "missing.parquet")
    timeline = Timeline(benchmark, days, days, {day: version for day in days})
    inputs = SimpleNamespace(files={"panel.parquet": files / "panel.parquet", "roster.parquet": files / "roster.parquet"},
                             config={"stock_cap": 2}, versions=(version,),
                             identity={"arm": "knn60_multimodal40", "source_files": {
                                 f"{version.path.name}/{version.fold}": {"predictions_sha256": "0" * 64}}})
    raw_tail = rows.loc[rows["date"].gt(days[179]), ["stock", "date", "exchange", "volume", "amount", "turnover", "source",
                                                       "has_trade_price", "trade_open", "trade_high", "trade_low", "trade_close"]]
    return inputs, timeline, archived, featured, raw_tail, roster


def test_extend_benchmark_must_cover_every_new_warehouse_session(tmp_path, monkeypatch):
    from my_strategy.research_workbench import latent_api

    frozen = pd.DataFrame({
        "date": pd.bdate_range("2025-03-03", "2025-03-07"), "open": 4000.0, "close": 4000.0,
    }).set_index("date")
    external = pd.DataFrame({
        "date": [pd.Timestamp("2025-03-10")], "open": 4001.0, "high": 4002.0, "low": 3999.0, "close": 4001.0,
        "available_at": "2025-03-10T15:00:00+08:00", "updated_at": "2025-03-10T15:10:00+08:00",
    })
    external.to_parquet(tmp_path / "csi300.parquet", index=False)
    old, raw = tmp_path / "khquant_raw.db", tmp_path / "khquant_rebuilt.db"
    for path in (old, raw):
        with sqlite3.connect(path) as connection:
            connection.execute(
                "CREATE TABLE stock_daily_normalized (stock TEXT, date TEXT, has_trade_price INT, open REAL, volume REAL)",
            )
            if path == raw:
                connection.execute("INSERT INTO stock_daily_normalized VALUES ('600000.SH', '2025-03-10', 1, 10, 100)")
    calendar = tmp_path / "calendar.csv"
    pd.DataFrame({"date": pd.bdate_range("2025-03-03", "2025-03-11"), "is_trading_day": 1}).to_csv(calendar, index=False)
    monkeypatch.setattr(latent_api, "_calendar_path", lambda: calendar)
    monkeypatch.setattr(expert_tail_replay, "BENCHMARK", tmp_path / "csi300.parquet")
    monkeypatch.setenv("KHQUANT_RAW_DB", str(raw))
    assert expert_tail_replay.input_revision()["raw_db"]["path"] == str(raw)
    with pytest.raises(ValueError, match="2025-03-11 缺少股票原价量.*2025-03-11 缺少沪深300基准"):
        expert_tail_replay.extend_benchmark(None, "2025-03-11", frozen)
    extended = expert_tail_replay.extend_benchmark(None, "2025-03-10", frozen)
    assert str(extended.index[-1].date()) == "2025-03-10"
    external.assign(updated_at="2025-03-10T14:59:00+08:00").to_parquet(tmp_path / "csi300.parquet", index=False)
    with pytest.raises(ValueError, match="2025-03-10.*收盘后抓取证据无效"):
        expert_tail_replay.extend_benchmark(None, "2025-03-10", frozen)


def _write_tail_evidence(tmp_path, monkeypatch, raw_tail, *, factor=2.0, missing_stock=None):
    price_columns = ["open", "high", "low", "close"]
    reference = raw_tail[["stock", "date", *[f"trade_{name}" for name in price_columns], "volume", "amount"]].rename(
        columns={f"trade_{name}": name for name in price_columns},
    )
    reference_path = tmp_path / "tail_execution_reference.parquet"
    reference.assign(preclose=np.nan, source="sina_klc_reported").to_parquet(reference_path, index=False)
    adjusted = reference.loc[reference["stock"].ne(missing_stock), ["stock", "date", *price_columns]].copy()
    adjusted[price_columns] *= factor
    adjusted_path = tmp_path / "verified_tail_hfq.parquet"
    adjusted.assign(
        hfq_factor=factor, factor_effective_date=raw_tail["date"].min().strftime("%Y-%m-%d"),
    ).to_parquet(adjusted_path, index=False)
    monkeypatch.setattr(expert_tail_replay, "TAIL_HFQ", adjusted_path)
    monkeypatch.setattr(expert_tail_replay, "TAIL_REFERENCE", reference_path)
    return adjusted_path, reference_path


def _classify_test_frame(frame, history, *, board_reference):
    return frame.assign(industry="bank", board=frame["stock"].map(board_reference))


def test_multimodal_forecast_accepts_fit_with_extra_target_statistics(tmp_path):
    from my_strategy.research_workbench import expert_stock_inference

    inputs, timeline, archived, original, raw_tail, roster = _inputs(tmp_path)
    combined = original.sort_values(["date", "stock"]).reset_index(drop=True)
    days = timeline.sessions
    eligible = combined["signal_eligible"].eq(True) & np.isfinite(combined["target"])
    train = combined.loc[eligible & combined["date"].between(days[20], days[119])]
    rows = combined.loc[combined["signal_eligible"].eq(True) & combined["date"].between(days[180], days[185])]
    archive = {
        "fit": models._sample_evidence(train) | {"target": {"rows": len(train), "mean": 0.0}},
        "weights": {"historical_quantiles": 1.0}, "offsets": np.zeros(3), "experts": {}, "macro": None,
    }
    predictions, devices = expert_stock_inference.forecast(archive, combined, rows)
    assert len(predictions) == len(rows) and np.isfinite(predictions.to_numpy()).all()
    assert devices == {}


def test_generate_tail_rebuilds_features_without_rewriting_archived_rows(tmp_path, monkeypatch):
    inputs, timeline, archived, original, raw_tail, roster = _inputs(tmp_path)
    market = pd.DataFrame(columns=["date", "stock", "market_status", "source"])
    _write_tail_evidence(tmp_path, monkeypatch, raw_tail, missing_stock="000001.SZ")
    monkeypatch.setattr(expert_tail_replay, "_read_tail_bars", lambda *args: raw_tail.copy())
    monkeypatch.setattr(expert_tail_replay, "attach_point_in_time_classifications", _classify_test_frame)
    monkeypatch.setattr(expert_tail_replay, "_status_evidence", lambda *args: market.copy())
    captured = {}

    def continue_scores(inputs, timeline, combined):
        captured["combined"] = combined.copy()
        tail = combined.loc[
            combined["date"].gt(pd.Timestamp(inputs.versions[-1].end)) & combined["signal_eligible"], ["date", "stock"],
        ].copy()
        return tail.assign(score=0.5, hybrid_score=0.5), {"backend": "test"}

    monkeypatch.setattr(expert_tail_replay, "_continue_scores", continue_scores)
    frame, _, scores, evidence = expert_tail_replay.generate_tail(
        inputs, timeline, archived.copy(), market,
    )
    old = frame.loc[frame["date"].isin(archived["date"]), archived.columns].reset_index(drop=True)
    labels = ["trade_date", "label_end", "target", "absolute_label_end", "absolute_target"]
    pd.testing.assert_frame_equal(
        old.drop(columns=labels),
        archived.drop(columns=labels).sort_values(["date", "stock"]).reset_index(drop=True),
        check_dtype=False,
    )
    tail = frame.loc[frame["date"].gt(pd.Timestamp(inputs.versions[-1].end))]
    assert tail["date"].nunique() == 20
    excluded = tail["stock"].eq("000001.SZ")
    assert tail.loc[excluded, "close"].isna().all()
    assert tail.loc[excluded, "trade_close"].notna().all()
    assert ~tail.loc[excluded, "signal_eligible"].any()
    assert np.allclose(tail.loc[~excluded, "close"], 2 * tail.loc[~excluded, "trade_close"])
    assert evidence["generated_dates"] == [str(day.date()) for day in tail["date"].drop_duplicates()]
    assert evidence["unverified_trade_rows"] == int(excluded.sum())
    assert all(row["missing_hfq"] == ["000001.SZ"] for row in evidence["daily_input_coverage"].values())
    assert set(scores["stock"]) == {"600000.SH"}
    assert len(captured["combined"]) == len(original)


def test_generate_tail_uses_verified_effective_factors_and_execution_reference(tmp_path, monkeypatch):
    inputs, timeline, archived, original, raw_tail, roster = _inputs(tmp_path)
    _write_tail_evidence(tmp_path, monkeypatch, raw_tail, factor=4.0)
    monkeypatch.setattr(expert_tail_replay, "_read_tail_bars", lambda *args: raw_tail.copy())
    monkeypatch.setattr(expert_tail_replay, "attach_point_in_time_classifications", _classify_test_frame)
    empty = pd.DataFrame(columns=["date", "stock", "market_status", "source"])
    monkeypatch.setattr(expert_tail_replay, "_status_evidence", lambda *args: empty.copy())

    def continue_scores(inputs, timeline, combined):
        tail = combined.loc[combined["date"].gt(pd.Timestamp(inputs.versions[-1].end)), ["date", "stock"]].copy()
        return tail.assign(score=0.5, hybrid_score=0.5), {"backend": "test"}

    monkeypatch.setattr(expert_tail_replay, "_continue_scores", continue_scores)
    frame, _, _, evidence = expert_tail_replay.generate_tail(inputs, timeline, archived.copy(), empty)
    tail = frame.loc[frame["date"].gt(pd.Timestamp(inputs.versions[-1].end))]
    assert np.allclose(tail["close"], 4 * tail["trade_close"])
    assert tail["reference_verified"].all()
    assert np.isfinite(tail["pct_chg"]).all()
    assert evidence["adjustment_basis"] == "sina_hfq_effective_factor_and_klc_reference"
    assert evidence["corporate_actions_verified_after_archive"] is True
    assert evidence["reference_verified"] is True
    assert evidence["unverified_trade_rows"] == 0
    assert evidence["corporate_action_rows"] == len(tail)


def test_tail_evidence_append_is_keyed_idempotent_and_preserves_old_rows(tmp_path):
    from my_strategy.research_workbench import tail_adjustment

    path = tmp_path / "evidence.parquet"
    old = pd.DataFrame({"stock": ["600000.SH"], "date": ["2026-11-23"], "close": [10.0], "source": ["sina"]})
    combined, added = tail_adjustment._append(path, old)
    assert added == 1
    same, added = tail_adjustment._append(path, old)
    assert added == 0 and same["close"].tolist() == [10.0]
    with pytest.raises(ValueError, match="改写"):
        tail_adjustment._append(path, old.assign(close=99.0))
    missing_stock = pd.concat([old, old.assign(stock="000001.SZ")], ignore_index=True)
    combined, added = tail_adjustment._append(path, missing_stock)
    assert added == 1 and len(combined) == 2


def test_tail_evidence_version_keeps_previous_files_and_rejects_tampering(tmp_path, monkeypatch):
    from my_strategy.research_workbench import tail_adjustment

    root = tmp_path / "hfq-tail"
    staging = tmp_path / "staging"
    root.mkdir()
    staging.mkdir()
    raw_db = tmp_path / "raw.db"
    monkeypatch.setenv("KHQUANT_RAW_DB", str(raw_db))
    monkeypatch.setitem(tail_adjustment._ARCHIVE, "status_updates", tmp_path / "verified_nontrading.csv")
    frame = pd.DataFrame({"stock": ["600000.SH"], "date": ["2026-11-26"], "close": [10.0]})
    for name in tail_adjustment.EVIDENCE_FILES:
        frame.to_parquet(root / name, index=False)
        frame.assign(date="2026-11-27").to_parquet(staging / name, index=False)
    previous = {name: (root / name).read_bytes() for name in tail_adjustment.EVIDENCE_FILES}
    tail_adjustment._write_manifest(staging / "manifest.json", {
        "status": "completed", "raw_db_path": str(raw_db),
        "files": {name: tail_adjustment._digest(staging / name) for name in tail_adjustment.EVIDENCE_FILES},
    })
    monkeypatch.setattr(sys, "argv", ["tail_adjustment", "--output", str(staging), "--publish-version", "v2"])
    assert tail_adjustment.main() == 0
    active = root / "versions" / "v2"
    assert tail_adjustment.active_tail_evidence(root) == active
    for name, payload in previous.items():
        assert (root / name).read_bytes() == payload
        assert pd.read_parquet(active / name)["date"].tolist() == ["2026-11-26", "2026-11-27"]
    monkeypatch.setattr(sys, "argv", ["tail_adjustment", "--start", "2026-11-28", "--end", "2026-11-28"])
    with pytest.raises(SystemExit) as blocked:
        tail_adjustment.main()
    assert blocked.value.code == 2
    (active / tail_adjustment.EVIDENCE_FILES[0]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="哈希不符"):
        tail_adjustment.active_tail_evidence(root)


def test_archived_knn_source_is_content_addressed_and_actually_loaded(tmp_path):
    from my_strategy.research_workbench import inference_source

    root = tmp_path / "run"
    paths = {name: Path(models.__file__).with_name(name) for name in ("signal_experts.py", "knn_backend.py")}
    hashes = {name: inference_source._sha(path) for name, path in paths.items()}
    files = inference_source.archive_sources(root, hashes)
    config = {"code_sha256": hashes, "source_files": files}
    forecast, archived = inference_source.load_knn_forecaster(root, config)
    assert archived is True
    module = __import__(forecast.__module__, fromlist=["forecast_experts"])
    assert Path(module.__file__) == root / files["signal_experts.py"]
    backend = __import__(module.KNNBackend.__module__, fromlist=["KNNBackend"])
    assert Path(backend.__file__) == root / files["knn_backend.py"]


def test_archive_sources_preserves_research_workbench_and_legacy_model_keys(tmp_path, monkeypatch):
    from my_strategy.research_workbench import expert_research, inference_source

    monkeypatch.setattr(expert_research, "_sources", lambda: {})
    hashes = expert_research.research_inputs()["code_sha256"]
    files = inference_source.archive_sources(tmp_path, hashes)
    config = {"code_sha256": hashes, "source_files": files}
    workbench = Path(expert_research.__file__).parent
    namespaced = {name for name in hashes if name.startswith("research_workbench/")}

    assert set(files) == set(hashes)
    assert namespaced >= {"research_workbench/models.py", "research_workbench/expert_seq_lstm.py"}
    assert files["models.py"] == f"source/{hashes['models.py']}/models.py"
    assert inference_source.archived_source(tmp_path, config, "models.py").read_bytes() == Path(models.__file__).read_bytes()
    for name in namespaced:
        assert files[name] == f"source/{hashes[name]}/{name}"
        assert inference_source.archived_source(tmp_path, config, name).read_bytes() == (workbench / Path(name).name).read_bytes()
    assert inference_source.archive_sources(tmp_path, hashes) == files


@pytest.mark.parametrize("name", ["../models.py", "research_workbench/../models.py", "latent_quant/models.py",
                                  "research_workbench\\models.py", "C:models.py"])
def test_archive_sources_rejects_unsupported_paths(tmp_path, name):
    from my_strategy.research_workbench import inference_source

    with pytest.raises(ValueError, match="归档键"):
        inference_source.archive_sources(tmp_path, {name: inference_source._sha(Path(models.__file__))})
    assert not (tmp_path / "source").exists()


def test_archive_sources_rejects_other_package_for_namespaced_key(tmp_path):
    from my_strategy.research_workbench import inference_source

    with pytest.raises(ValueError, match="找不到与训练哈希一致"):
        inference_source.archive_sources(tmp_path, {"research_workbench/models.py": inference_source._sha(Path(models.__file__))})


def test_generate_tail_reuses_frozen_knn_calibration_and_native_multimodal(tmp_path, monkeypatch):
    inputs, timeline, archived, original, raw_tail, roster = _inputs(tmp_path)
    from my_strategy.research_workbench import expert_replay, expert_stock_inference
    from my_strategy.research_workbench.runner import write_json

    monkeypatch.setattr(expert_tail_replay, "_cache_root", lambda: tmp_path / "tail-cache")
    _write_tail_evidence(tmp_path, monkeypatch, raw_tail)

    combined = original.sort_values(["date", "stock"]).reset_index(drop=True)
    days = timeline.sessions
    eligible = combined["signal_eligible"].eq(True) & np.isfinite(combined["target"])
    train = combined.loc[eligible & combined["date"].between(days[20], days[119])]
    calibration = combined.loc[eligible & combined["date"].between(days[126], days[134])]
    evaluation = combined.loc[combined["signal_eligible"].eq(True) & combined["date"].between(days[135], days[179])]
    rows = pd.concat([calibration, evaluation])
    raw = forecast_experts(train, rows, names=("online_knn_volume_trend",), knn_device="cpu")[
        "online_knn_volume_trend"
    ].quantiles[len(calibration):]
    archived_scores = evaluation[["date", "stock"]].copy()
    for position, quantile in enumerate(models.QUANTILE_COLUMNS):
        archived_scores[f"knn_raw_{quantile}"] = raw[:, position]
    knn_table = archived_scores[
        ["date", *[f"knn_raw_{quantile}" for quantile in models.QUANTILE_COLUMNS]]
    ].rename(columns={f"knn_raw_{quantile}": quantile for quantile in models.QUANTILE_COLUMNS})
    archived_scores = archived_scores.join(_blend_predictions(knn_table, knn_table.copy()))
    archived_scores.to_parquet(inputs.versions[-1].predictions, index=False)
    fold = {
        "period": "historical_replay", "evaluation_start": str(days[135].date()), "evaluation_end": str(days[179].date()),
        "models": {
            "train": models._sample_evidence(train),
            "calibration": models._sample_evidence(calibration),
        },
    }
    report = {"historical_review": fold, "folds": []}
    monkeypatch.setattr(expert_replay, "_source", lambda run_id: (
        inputs.versions[-1].path, report, {"code_sha256": {"knn_backend.py": "0" * 64}},
    ))
    monkeypatch.setattr(expert_stock_inference, "archive_files", lambda *args, **kwargs: ({"fit": fold["models"]["train"]}, {}))

    def native_forecast(archive, training, rows):
        table = models._prediction_table(np.tile([0.1, 0.2, 0.3], (len(rows), 1)), rows.index)
        return table, {"domestic_gpu": {"calls": {"cpu": len(rows)}}}

    monkeypatch.setattr(expert_stock_inference, "forecast", native_forecast)
    monkeypatch.setattr(expert_tail_replay, "_read_tail_bars", lambda *args: raw_tail.copy())
    monkeypatch.setattr(expert_tail_replay, "attach_point_in_time_classifications", _classify_test_frame)
    empty = pd.DataFrame(columns=["date", "stock", "market_status", "source"])
    monkeypatch.setattr(expert_tail_replay, "_status_evidence", lambda *args: empty.copy())
    write_json(inputs.versions[-1].path / "models/historical_replay/hybrid.json", {
        "engine": "knn60_multimodal40", "knn_weight": 0.6, "multimodal_weight": 0.4,
        "knn": {"calibration": {"method": "additive_residual_quantiles", "offsets": [0.0, 0.0, 0.0]},
                "signal": {"backend": {"requested_device": "cpu", "query_chunk": 256}}},
    })
    _, _, scores, evidence = expert_tail_replay.generate_tail(inputs, timeline, archived.copy(), empty)
    assert scores["date"].min() == days[180] and scores["date"].max() == days[199]
    assert scores["effective_knn_weight"].eq(0.6).all()
    assert scores["effective_multimodal_weight"].eq(0.4).all()
    assert np.allclose(scores["hybrid_score"], 0.6 * scores["knn_rank"] + 0.4 * scores["multimodal_rank"])
    assert evidence["knn_backend"]["actual_device"] == "cpu"
    assert evidence["archived_raw_knn_verified_rows"] == len(evaluation)
    assert evidence["inference_code_sha256"]["knn_backend.py"]["match"] is False
    assert evidence["knn_backend_reconciliation"] == "full_archived_evaluation_raw_quantiles_atol_1e-12"
def test_single_stock_tail_pins_consumed_bars_and_ignores_newer_benchmark_rows(tmp_path, monkeypatch):
    frozen = tmp_path / "frozen.parquet"
    panel = tmp_path / "panel.parquet"
    calendar = tmp_path / "calendar.csv"
    external = tmp_path / "external.parquet"
    raw_path = tmp_path / "market.sqlite"
    raw_path.touch()
    for path in (frozen, panel):
        pd.DataFrame({"date": [pd.Timestamp("2025-03-07")]}).to_parquet(path, index=False)
    calendar.write_text("date,is_trading_day\n2025-03-10,1\n2025-03-11,1\n", encoding="utf-8")
    outside = {"date": pd.Timestamp("2025-03-11"), "close": 4002.0}
    first = {"date": pd.Timestamp("2025-03-10"), "close": 4001.0}
    pd.DataFrame([first]).to_parquet(external, index=False)
    from my_strategy.research_workbench.expert_replay import Inputs

    inputs = Inputs({"end": "2025-03-10"}, {"benchmark.parquet": frozen, "panel.parquet": panel},
                    (SimpleNamespace(end="2025-03-07"),), {}, None, None, 1.0)
    dates = pd.DatetimeIndex(["2025-03-10"])
    timeline = SimpleNamespace(sessions=dates, benchmark=pd.DataFrame(index=dates))
    revision = {"raw_db": {"path": str(raw_path)}, "benchmark": {"path": str(external)}, "calendar": {"path": str(calendar)}}
    monkeypatch.setattr(expert_tail_replay, "input_revision", lambda *, physical_revision: dict(revision))
    monkeypatch.setattr(expert_tail_replay, "_pinned_market_paths", lambda proof: {"raw_db": raw_path})
    raw = pd.DataFrame({"date": dates, "stock": ["600000.SH"], "volume": [1000.]})
    monkeypatch.setattr(expert_tail_replay, "_read_tail_bars", lambda *args, **kwargs: raw.copy())
    first_revision = expert_tail_replay.scoped_revision(inputs, None)
    submitted = expert_tail_replay.bind_scoped_bars(inputs, timeline, pd.DataFrame(), first_revision, {"raw_db": raw_path})
    pd.DataFrame([first, outside]).to_parquet(external, index=False)
    raw_path.write_bytes(b"unrelated SQLite or WAL file change")
    assert expert_tail_replay.scoped_revision(inputs, None) == first_revision
    assert "db" not in submitted.identity["local_tail_inputs"]["raw_db"]
    pinned = submitted.identity["local_tail_inputs"]
    ready = expert_tail_replay.bind_scoped_bars(inputs, timeline, pd.DataFrame(), pinned, {"raw_db": raw_path})
    assert ready.identity == submitted.identity
    pd.testing.assert_frame_equal(ready.tail_bars, raw)
    raw.loc[0, "volume"] += 100
    with pytest.raises(ValueError, match="回放区间内.*原价量已更新"):
        expert_tail_replay.bind_scoped_bars(inputs, timeline, pd.DataFrame(), pinned, {"raw_db": raw_path})
    pd.DataFrame([{**first, "close": 4003.0}, outside]).to_parquet(external, index=False)
    assert expert_tail_replay.scoped_revision(inputs, None)["benchmark"] != first_revision["benchmark"]
