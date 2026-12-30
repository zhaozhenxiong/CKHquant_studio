"""Separate V2 reconstruction must respect first-day fitting and day-by-day label maturity."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import stock_score_v2 as ext
from my_strategy.research_workbench.runner import write_json


def test_fit_masks_every_label_at_or_after_first_session():
    days = pd.bdate_range("2026-05-14", periods=4)
    past = pd.to_datetime(["2026-05-01", "2026-05-02", "2026-05-03", "2026-05-14", "2026-05-20"])
    panel = pd.DataFrame({"date": past, "target": np.arange(5),
                          "label_end": pd.to_datetime(["2026-05-13", "2026-05-14", "2026-05-15", None, None])})
    block = ext._frozen(panel, days)
    assert len(block) == 4 and block.target.notna().tolist() == [True, False, False, False]
    assert panel.target.notna().all()


def test_daily_ic_waits_for_prior_maturity_and_reproduces_development():
    dates = pd.bdate_range("2026-05-08", periods=16)
    f = pd.DataFrame({"date": dates.repeat(24), "stock": np.tile(np.arange(24), len(dates))})
    rank = (f.stock + 1) / 24
    f = f.assign(target=rank, label_end=f.date + pd.Timedelta(days=7), state="up",
                 knn_v1=rank, knn_v2=rank, multi_v1=1-rank, multi_v2=1-rank,
                 knn_confidence=.4, multi_confidence=.6, trend=rank, rag_rank=rank,
                 rag_mean_similarity=.8, rag_neighbors=30, rag_q10=-.1, rag_q90=.1, win_5=.6,
                 knn_neighbors=24, knn_distance=.3, fold="oos_3", rag_q50=.01, rag_case_ids=None)
    dev = ext.v2_fusion.blend(f.loc[f.date < dates[3]])
    future = f.loc[f.date >= dates[3]].copy()
    result = ext._fuse(dev, future)
    assert result.target_weight.isna().all() and {"target", "label_end"}.isdisjoint(result)
    assert np.allclose(result.regime, ext.v2_fusion.blend(f).regime.tail(len(result)), atol=1e-12)
    future.loc[future.label_end.ge(dates[9]), "target"] *= -1
    changed = ext._fuse(dev, future)
    before = result.date <= dates[9]
    assert np.allclose(result.regime[before], changed.regime[before])
    assert not np.allclose(result.regime[~before], changed.regime[~before])
    with pytest.raises(ValueError, match="复现"):
        ext._fuse(dev.assign(regime=0), future)


@pytest.mark.parametrize("request_day", ["2026-12-11", "2026-12-15"])
def test_extension_bound_to_development_and_immutable_outputs(tmp_path, monkeypatch, request_day):
    monkeypatch.setattr(ext.latent_api, "RUNS", tmp_path)
    monkeypatch.setattr(ext.v2_center, "CURRENT", tmp_path / "current.json")
    monkeypatch.setattr(ext, "CURRENT", tmp_path / "stock_extension.json")
    base = {"schema": ext.v2_center.SCHEMA, "run_id": "base", "round_id": "round", "end": "2026-05-13"}
    data = {**base, "status": "ready", "source_run_id": "source", "model_id": "model", "as_of": request_day,
            "stability": {"end": "2026-12-11"},
            "sources": {"experts": "verified"}}
    for name in ("base", "reconstruction"):
        for file in ("stocks.parquet", "labels.parquet"):
            path = tmp_path / name / "signals" / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("sealed")
    files = {name: ext.expert_replay._sha(tmp_path / "base/signals" / name)
             for name in ("stocks.parquet", "labels.parquet")}
    summary = tmp_path / "base" / ext.v2_center.REPORT
    write_json(summary, data)
    receipt = {**base, "files": files, "status": "completed", "report_sha256": ext.expert_replay._sha(summary)}
    write_json(tmp_path / "base/status.json", receipt)
    write_json(ext.v2_center.CURRENT, receipt)
    pointer = {**ext._base(data, receipt), "run_id": "reconstruction", "start": "2026-05-14", "end": "2026-12-11",
               "files": files, "status": "completed", "frozen_files": {"example": "sha"}}
    write_json(tmp_path / "reconstruction/status.json", pointer)
    write_json(ext.CURRENT, pointer)
    assert ext.load(data)[2] == pointer == ext.run()
    with pytest.raises(ValueError):
        ext.load(data | {"model_id": "changed"})
    for name in ("base", "reconstruction"):
        path = tmp_path / name / "signals/stocks.parquet"
        path.write_text("corrupt")
        with pytest.raises(ValueError):
            ext.load(data)
        path.write_text("sealed")


def test_replay_requires_same_proof_archive_and_both_expert_windows(monkeypatch):
    end = "2026-12-11"
    data = {"round_id": "round", "source_run_id": "standard", "model_id": "model", "as_of": "2026-12-15",
            "end": "2026-05-13", "stability": {"end": end}, "sources": {"experts": "e", "stability": "s"}}
    record = {"request": {"as_of_date": data["as_of"]}, "selection_sha256": "selected",
              "development": {"windows": {"oos_2": {"end": data["end"]}}}}
    windows = {}
    for mode in ("standard", "trend"):
        record[mode] = {"mode": mode, "source_run_id": mode, "rag_panel_run_id": mode}
        windows[mode] = {"fit_end": data["end"], "start": "2026-05-14", "end": end,
                         "sessions": 2, "path": mode, "sha256": mode}
    proof = {"selection": "selected", "round_id": "round", "model_id": "model", "start": "2025-03-03", "end": end}
    code = {"v2_experts.py": ext.expert_replay._sha(Path(ext.v2_experts.__file__)),
            "v2_experts.py:checks": ext.expert_replay._sha(Path(ext.v2_experts.checks.__file__))}
    reports = {"stability": proof, "experts": {"config": {"code": code, "source": record["standard"]}}}
    monkeypatch.setattr(ext.v2_center, "_completed", lambda task, *_: (reports[task], "sha"))
    archive = SimpleNamespace(metadata={"round_id": "round", "end": end},
                              report={"round_id": "round", "end": end, "frozen_selection_sha256": "selected"})
    monkeypatch.setattr(ext.production_backtest, "_pinned", lambda *_: archive)
    monkeypatch.setattr(ext.rounds, "_source", lambda mode, *_: (
        {"windows": {ext.FOLD: windows[mode]}}, None, record[mode], None))
    monkeypatch.setattr(ext.rounds, "_source_receipt", lambda _, folder, report: report)
    monkeypatch.setattr(ext.rounds, "_bounds", lambda *_: None)
    monkeypatch.setattr(ext.v2_center, "_verified", lambda _, path, sha: path)
    frame = pd.DataFrame({"stock": ["a", "a"], "date": pd.to_datetime(["2026-05-14", end])})
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **kw: frame)
    assert ext._inputs(data, record)[0]["end"] == end
    for item, key in ((proof, "selection"), (proof, "model_id"), (proof, "end"), (archive.metadata, "end"),
                      (archive.report, "round_id"), (windows["standard"], "end"), (windows["trend"], "end")):
        with monkeypatch.context() as patch:
            patch.setitem(item, key, "2026-12-15")
            with pytest.raises(ValueError):
                ext._inputs(data, record)
    for bad in ("2026-05-13", "2026-12-16"):
        with pytest.raises(ValueError, match="冻结回放截止日"):
            ext._frozen_end(data | {"stability": {"end": bad}})

    # The historical rehearsal stops before the seal day, but the source has a genuine final OOF.
    from my_strategy.research_workbench import full_rag_replay_tail as tape
    day = data["as_of"]
    archive.metadata["model_id"] = data["model_id"]
    for window in windows.values():
        window["end"] = day
        window["sessions"] = 3
    frame = pd.DataFrame({"stock": ["a"] * 3, "date": pd.to_datetime(["2026-05-14", end, day])})
    chunks = [dict(dates=[day], run_id="signed", sha256="hash")]
    receipt = {"source_run_id": "standard"}
    sources = dict(replay_origin="archived_oof", source_receipt=receipt)
    monkeypatch.setattr(tape, "pin", lambda bound, target: chunks)
    monkeypatch.setattr(tape, "_manifest", lambda *_: (None, {"sources": sources}))
    monkeypatch.setattr(ext.rounds, "selected_source", lambda record: receipt)
    data.update(frozen_end=day, frozen_replay=chunks)
    assert ext._inputs(data, record)[0]["end"] == day
    assert ext._frozen_end(data) == day
    for obj, field, bad in ((data, "frozen_replay", []), (sources, "replay_origin", "forecast"),
                            (sources, "source_receipt", {}), (data, "frozen_end", "2026-12-16")):
        with monkeypatch.context() as patch:
            patch.setitem(obj, field, bad)
            with pytest.raises(ValueError):
                ext._inputs(data, record)
