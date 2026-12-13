from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import pandas as pd
import numpy as np
import pytest

from my_strategy.core.run_context import stable_hash
from my_strategy.research_workbench import expert_full_rag_historical_inputs as history, expert_replay
from my_strategy.research_workbench.runner import write_json


def test_each_expert_fold_checks_its_own_archive_and_fit_boundary(tmp_path):
    folder = tmp_path / "native"
    folder.mkdir()
    scores = folder / "predictions.parquet"
    scores.write_bytes(b"fixed-fold-scores")
    dates = pd.DatetimeIndex(["2025-03-03", "2025-03-04"])
    version = expert_replay.Version(folder, "oos_1", "2025-03-03", "2025-03-04", "2025-02-28", None, scores)
    digest = expert_replay._sha(scores)
    files = {scores.name: {"sha256": digest, "size_bytes": scores.stat().st_size}}
    write_json(folder / "prediction_evidence.json", {"prediction_key": "frozen", "files": files})
    report = {"prediction_key": "frozen", "prediction_evidence_sha256": stable_hash(files)}
    config = {"prediction_key": "frozen"}
    inputs = SimpleNamespace(identity={"source_files": {"native/oos_1": {"predictions_sha256": digest}}})
    timeline = SimpleNamespace(sessions=dates, assignment=dict.fromkeys(dates, version))

    proof = history._prediction_evidence(folder, report, config, inputs, timeline)
    assert proof == [{"fold": "oos_1", "start": "2025-03-03", "end": "2025-03-04", "sessions": 2,
                      "fit_label_end": "2025-02-28", "predictions_sha256": digest}]
    timeline.assignment = dict.fromkeys(dates, replace(version, last_fit_label="2025-03-03"))
    with pytest.raises(ValueError, match="拟合时点"):
        history._prediction_evidence(folder, report, config, inputs, timeline)
    timeline.assignment = dict.fromkeys(dates, version)
    scores.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="摘要"):
        history._prediction_evidence(folder, report, config, inputs, timeline)


def test_history_rejects_duplicate_or_unordered_trading_days():
    dates = pd.DatetimeIndex(["2025-03-04", "2025-03-03"])
    with pytest.raises(ValueError, match="唯一且递增"):
        history.load({}, dates)


def test_archived_receipt_allows_only_last_model_continuation_without_claiming_archived_tail(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    scores = root / "scores.parquet"
    scores.write_bytes(b"sealed-native")
    sha = expert_replay._sha(scores)
    refs = {scores.name: {"sha256": sha, "size_bytes": scores.stat().st_size}}
    write_json(root / "prediction_evidence.json", {"prediction_key": "frozen", "files": refs})
    version = expert_replay.Version(root, "oos_3", "2026-07-29", "2026-11-20", "2026-07-28", None, scores)
    dates = pd.DatetimeIndex(["2026-11-20", "2026-11-23"])
    inputs = SimpleNamespace(identity={"source_files": {"source/oos_3": {"predictions_sha256": sha}}}, versions=(version,))
    timeline = SimpleNamespace(sessions=dates, assignment=dict.fromkeys(dates, version))
    proof = history._prediction_evidence(root, {"prediction_key": "frozen", "prediction_evidence_sha256": stable_hash(refs)},
                                         {"prediction_key": "frozen"}, inputs, timeline)
    assert proof[0]["continued_dates"] == ["2026-11-23"]
    assert proof[0]["archived_model_through"] == "2026-11-20"
    inputs.versions = (version, replace(version, fold="historical_replay"))
    with pytest.raises(ValueError, match="摘要或拟合时点"):
        history._prediction_evidence(root, {"prediction_key": "frozen", "prediction_evidence_sha256": stable_hash(refs)},
                                     {"prediction_key": "frozen"}, inputs, timeline)


@pytest.fixture
def paired_snapshots(tmp_path):
    from my_strategy.latent_quant import execution

    dates = pd.DatetimeIndex(["2026-11-19", "2026-11-20", "2026-11-23"])
    quotes = pd.DataFrame({"date": dates, "stock": ["000001.SZ"] * 3, "open": [10., 11., 12.],
                           "high": [11., 12., 13.], "low": [9., 10., 11.], "close": [10.5, 11.5, 12.5],
                           "trade_open": [10., 11., 12.], "trade_close": [10.5, 11.5, 12.5],
                           "volume": [1000.] * 3, "has_trade_price": [True] * 3, "signal_eligible": [True] * 3})
    benchmark = pd.DataFrame({"date": dates, "open": [100., 101., 102.], "close": [101., 102., 103.]})
    roster = pd.DataFrame({"stock": ["000001.SZ"], "list_date": pd.to_datetime(["2000-01-01"]),
                           "delist_date": pd.to_datetime([None]), "board": ["main"]})
    status = pd.DataFrame(columns=["date", "stock", "market_status", "source"])
    status["date"] = pd.to_datetime(status["date"])
    inputs = []
    for label, count in (("selected", 3), ("baseline", 2)):
        root = tmp_path / label
        root.mkdir()
        files = {"panel.parquet": root / "panel.parquet", "benchmark.parquet": root / "benchmark.parquet",
                 "roster.parquet": root / "roster.parquet", "market_status.parquet": root / "market_status.parquet"}
        for name, frame in (("panel.parquet", quotes.iloc[:count]), ("benchmark.parquet", benchmark.iloc[:count]),
                            ("roster.parquet", roster), ("market_status.parquet", status)):
            frame.to_parquet(files[name], index=False)
        version = expert_replay.Version(root, "historical_replay", str(dates[0].date()), str(dates[count-1].date()),
                                         "2026-07-28", None, root / "scores.parquet")
        inputs.append(expert_replay.Inputs({"source_run_id": label, "datasets": {"data": label}}, files, (version,),
                      {"stock_cap": 1, "initial_cash": 1000000}, execution.Strategy(), execution.StudyCostModel(), 1))
    selected, baseline = inputs
    timeline = expert_replay.Timeline(benchmark.set_index("date"), dates, dates, dict.fromkeys(dates, baseline.versions[0]))
    tape = {"market": quotes[[name for name in execution._EXECUTION_COLUMNS if name in quotes]],
            "status": status, "roster": roster, "benchmark": benchmark}
    return selected, baseline, timeline, tape


def test_append_only_snapshot_reconciles_values_and_retains_both_versions(paired_snapshots):
    selected, baseline, timeline, _ = paired_snapshots
    proof = history._reconcile_datasets(selected, baseline, timeline.sessions)
    assert proof["shared_quotes"] == 2 and proof["shared_sessions"] == 2
    assert proof["selected_datasets"] != proof["incumbent_datasets"]
    assert proof["market_owner"] == "selected"


@pytest.mark.parametrize("table,column", [("panel.parquet", "trade_close"), ("benchmark.parquet", "open")])
def test_snapshot_reconciliation_rejects_revised_shared_prices(paired_snapshots, table, column):
    selected, baseline, timeline, _ = paired_snapshots
    frame = pd.read_parquet(selected.files[table])
    frame.loc[0, column] += .01
    frame.to_parquet(selected.files[table], index=False)
    with pytest.raises(ValueError, match="逐列无法对账|有效执行价格"):
        history._reconcile_datasets(selected, baseline, timeline.sessions)


def test_baseline_tail_runs_old_model_on_only_the_selected_frozen_market(paired_snapshots, monkeypatch):
    from my_strategy.research_workbench import expert_tail_replay

    selected, baseline, timeline, tape = paired_snapshots
    archived = timeline.sessions[:2]
    ranks = pd.DataFrame({"date": archived, "stock": ["000001.SZ"] * 2, "knn_rank": [.7, .6], "multimodal_rank": [.8, .5]})

    def old_tape(inputs, clock, **kwargs):
        assert inputs is baseline and clock.sessions.equals(archived)
        return {**{name: (frame.loc[frame["date"].isin(archived)].copy() if "date" in frame else frame.copy())
                   for name, frame in tape.items()}, "scores": ranks}

    monkeypatch.setattr(history, "_market_tape", old_tape)

    def infer(inputs, clock, frame, statuses, **kwargs):
        assert inputs.files == selected.files
        assert inputs.identity["datasets"] == {"canonical_market": selected.identity["datasets"], "original_model": baseline.identity["datasets"]}
        assert clock.sessions.equals(timeline.sessions[-1:])
        market = tape["market"].iloc[-1:].copy()
        scores = market[["date", "stock"]].assign(knn_rank=.9, multimodal_rank=.4)
        return market, statuses, scores, {"generated_dates": ["2026-11-23"],
                "online_update_rule": "label_end_strictly_before_signal_date", "archived_raw_knn_verified_rows": 2,
                "knn_backend_reconciliation": "full_archived_evaluation_raw_quantiles_atol_1e-12"}

    monkeypatch.setattr(expert_tail_replay, "generate_tail", infer)
    output, proof = history._baseline_on_selected_market(selected, baseline, timeline, tape, {"verified": True})
    assert output["date"].tolist() == timeline.sessions.tolist()
    assert output.iloc[-1]["knn_rank"] == .9
    assert proof["frozen_model_continuation"]["generated_dates"] == ["2026-11-23"]


def test_missing_new_stock_prediction_is_an_explicit_failure_not_an_inner_join(paired_snapshots, monkeypatch):
    from my_strategy.research_workbench import expert_tail_replay

    selected, baseline, timeline, tape = paired_snapshots
    tape["market"] = pd.concat([tape["market"], tape["market"].iloc[-1:].assign(stock="000002.SZ")], ignore_index=True)
    archived = timeline.sessions[:2]
    monkeypatch.setattr(history, "_market_tape", lambda *_args, **_kwargs: {
        **{name: (frame.loc[frame["date"].isin(archived)].copy() if "date" in frame else frame.copy())
           for name, frame in tape.items()},
        "scores": pd.DataFrame({"date": archived, "stock": ["000001.SZ"] * 2, "knn_rank": [.7, .6], "multimodal_rank": [.8, .5]})})
    monkeypatch.setattr(expert_tail_replay, "generate_tail", lambda _inputs, _clock, _frame, statuses, **_kwargs: (
        tape["market"].loc[tape["market"]["date"].eq(timeline.sessions[-1])], statuses,
        pd.DataFrame({"date": timeline.sessions[-1:], "stock": ["000001.SZ"], "knn_rank": [.9], "multimodal_rank": [.4]}),
        {"generated_dates": ["2026-11-23"], "online_update_rule": "label_end_strictly_before_signal_date",
         "archived_raw_knn_verified_rows": 2, "knn_backend_reconciliation": "full_archived_evaluation_raw_quantiles_atol_1e-12"}))
    with pytest.raises(ValueError, match="缺少旧模型合法评分，不能删除"):
        history._baseline_on_selected_market(selected, baseline, timeline, tape, {})


@pytest.fixture
def reference_repair(tmp_path, monkeypatch):
    from my_strategy.research_workbench import training_snapshot

    dates = pd.bdate_range("2026-07-01", periods=13)
    newer = pd.DataFrame({"date": dates, "stock": ["000001.SZ"] * len(dates),
                          "open": 20., "high": 21., "low": 19., "close": 20.,
                          "trade_open": 10., "trade_high": 11., "trade_low": 9., "trade_close": np.arange(len(dates)) + 10.,
                          "has_trade_price": True, "reference_verified": True, "volume": 100.,
                          "feature_volume": 100., "amount": 1000., "amount_from_reference": False,
                          "signal_eligible": False, "suspended": False})
    newer["trade_high"] = newer[["trade_open", "trade_close"]].max(axis=1) + 1
    repair = dates[6]
    newer.loc[newer["date"].eq(repair), "amount_from_reference"] = True
    older = newer.copy()
    older.loc[older["date"].eq(repair), ["trade_open", "trade_high", "trade_low", "trade_close", "amount", "feature_volume"]] = np.nan
    older.loc[older["date"].eq(repair), ["has_trade_price", "reference_verified", "amount_from_reference"]] = False
    older["suspended"] = older["suspended"].astype("boolean")
    older.loc[older["date"].eq(repair), "suspended"] = pd.NA
    for frame in (older, newer):
        frame["prev_trade_close"] = frame["trade_close"].ffill().shift()
        frame["log_amount"] = np.log(frame["amount"])
        frame["volume_change_5d"] = frame["feature_volume"].div(frame["feature_volume"].shift().rolling(5).median()).sub(1)
    staging = tmp_path / "staging"
    staging.mkdir()
    raw = newer.loc[newer["date"].eq(repair), ["date", "stock", "trade_open", "trade_high", "trade_low", "trade_close", "volume", "has_trade_price"]]
    reference = newer.loc[newer["date"].eq(repair), ["date", "stock", "trade_open", "trade_high", "trade_low", "trade_close", "volume", "amount"]].rename(columns={f"trade_{name}": name for name in ("open", "high", "low", "close")})
    raw.to_parquet(staging / "raw.parquet", index=False)
    reference.to_parquet(staging / "reference.parquet", index=False)
    files = {name: {"name": f"{name}.parquet", "sha256": sha256((staging / f"{name}.parquet").read_bytes()).hexdigest()} for name in ("raw", "reference")}
    identity = {"files": files}
    snapshot_id = stable_hash(identity)[:32]
    destination = tmp_path / snapshot_id
    staging.rename(destination)
    write_json(destination / "snapshot.json", {"schema": training_snapshot.SCHEMA, "snapshot_id": snapshot_id, "identity": identity})
    monkeypatch.setattr(training_snapshot, "ROOT", tmp_path)
    selected = SimpleNamespace(config={"model_spec": {"snapshot_id": snapshot_id}})
    return selected, newer, older, repair, destination


def test_only_verified_missing_execution_reference_is_accepted_and_feature_revision_is_disclosed(reference_repair):
    selected, newer, older, repair, _ = reference_repair
    proof = history._execution_alignment(selected, newer, older)
    assert proof["repaired_rows"] == 1
    assert proof["canonical_rows"][0]["date"] == repair.date().isoformat()
    assert proof["original_rows"][0]["values"]["trade_open"] is None
    assert proof["native_feature_revision_changes"]["log_amount"]["rows"] == 1
    assert proof["native_feature_revision_changes"]["volume_change_5d"]["rows"] == 6
    assert proof["independent_forward_evidence"] is False
    assert older.loc[older["date"].eq(repair), "trade_open"].isna().all()


def test_valid_price_or_feature_ohlc_conflicts_remain_blocked_with_a_reference_repair(reference_repair):
    selected, newer, older, _, _ = reference_repair
    conflicting = newer.copy()
    conflicting.loc[0, "trade_open"] += .01
    with pytest.raises(ValueError, match="有效执行价格"):
        history._execution_alignment(selected, conflicting, older)
    conflicting = newer.copy()
    conflicting.loc[0, "open"] += .01
    with pytest.raises(ValueError, match="逐列无法对账"):
        history._execution_alignment(selected, conflicting, older)


def test_reference_repair_without_immutable_evidence_is_rejected(reference_repair):
    selected, newer, older, _, folder = reference_repair
    (folder / "reference.parquet").write_bytes(b"changed evidence")
    with pytest.raises(ValueError, match="快照文件校验失败"):
        history._execution_alignment(selected, newer, older)


def test_mature_known_targets_cannot_change_between_snapshots(paired_snapshots):
    selected, baseline, timeline, _ = paired_snapshots
    for inputs, value in ((selected, .1), (baseline, .2)):
        frame = pd.read_parquet(inputs.files["panel.parquet"])
        frame["target"] = value
        frame["label_end"] = pd.Timestamp("2026-11-20")
        frame.to_parquet(inputs.files["panel.parquet"], index=False)
    with pytest.raises(ValueError, match="已成熟标签"):
        history._reconcile_datasets(selected, baseline, timeline.sessions)


def test_continuation_keeps_old_features_and_only_matures_terminal_labels(paired_snapshots, monkeypatch):
    from my_strategy.research_workbench import expert_tail_replay

    selected, baseline, timeline, tape = paired_snapshots
    days = timeline.sessions
    original = pd.read_parquet(baseline.files["panel.parquet"])
    original["log_amount"] = [np.nan, 1.]
    original["target"] = [.01, np.nan]
    original["label_end"] = pd.to_datetime([days[1], None])
    original["trade_date"] = pd.to_datetime([days[1], None])
    original.to_parquet(baseline.files["panel.parquet"], index=False)
    canonical = pd.read_parquet(selected.files["panel.parquet"])
    canonical["log_amount"] = [2., 1., 3.]
    canonical["target"] = [.01, .02, np.nan]
    canonical["label_end"] = pd.to_datetime([days[1], days[2], None])
    canonical["trade_date"] = pd.to_datetime([days[1], days[2], None])
    canonical.to_parquet(selected.files["panel.parquet"], index=False)
    digest = expert_replay._sha(baseline.files["panel.parquet"])

    def infer(inputs, clock, combined):
        assert inputs.files == baseline.files
        assert pd.isna(combined.iloc[0]["log_amount"])
        assert combined.iloc[0]["target"] == .01
        assert combined.iloc[1]["target"] == .02
        assert combined.iloc[1]["label_end"] == days[2]
        assert combined.iloc[2]["log_amount"] == 3.
        return combined.loc[combined["date"].isin(clock.sessions), ["date", "stock"]].assign(knn_rank=.8, multimodal_rank=.7), {"online_update_rule": "label_end_strictly_before_signal_date"}

    monkeypatch.setattr(expert_tail_replay, "_continue_scores", infer)
    continued = replace(timeline, sessions=days[-1:], requested=days[-1:], assignment={days[-1]: baseline.versions[-1]})
    _, _, scores, proof = history._continue_original_features(selected, baseline, continued, tape["status"], {})
    assert len(scores) == 1 and proof["terminal_labels_matured"]["target"] == 1
    assert expert_replay._sha(baseline.files["panel.parquet"]) == digest
