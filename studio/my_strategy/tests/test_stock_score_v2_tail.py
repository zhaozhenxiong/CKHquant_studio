"""The post-close research suffix cannot create a score without verified input evidence."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import stock_score_v2_tail as tail


@pytest.fixture
def schedule(monkeypatch, tmp_path):
    days = ["2026-12-14", "2026-12-15"]
    data = {"run_id": "center", "model_id": "model", "round_id": "round"}
    manifest = {"run_id": "frozen", "base_run_id": "center", "end": "2026-12-11"}
    monkeypatch.setattr(tail, "CURRENT", tmp_path / "stock_extension_tail.json")
    monkeypatch.setattr(tail.latent_api, "RUNS", tmp_path)
    monkeypatch.setattr(tail.frozen, "load", lambda view: (None, None, manifest))
    monkeypatch.setattr(tail.tape, "market_end", lambda: days[-1])
    monkeypatch.setattr(tail.tape, "_sessions", lambda start, end: [d for d in days if start < d <= end])
    monkeypatch.setattr(tail.expert_tail_replay, "input_revision", lambda: {"revision": 1})
    monkeypatch.setattr(tail, "_archive_inputs", lambda *args: (pd.DataFrame(), []))
    def context(**opts):
        run = "tail-" + opts["as_of_date"]
        (tmp_path / run / "signals").mkdir(parents=True)
        return SimpleNamespace(run_id=run, run_dir=lambda: tmp_path / run)
    def compute(view, base, path, previous, dates, rag):
        rows = pd.DataFrame({"date": pd.to_datetime(dates), "stock": "002436.SZ",
                             "regime": .4, "target_weight": np.nan})
        if previous:
            rows = pd.concat([pd.read_parquet(previous[0]), rows], ignore_index=True)
        return rows, pd.DataFrame({"case_id": ["case"]}), "checked"
    monkeypatch.setattr(tail, "create_run_context", context)
    monkeypatch.setattr(tail, "_compute", compute)
    return data, manifest, days


def test_no_stale_or_duplicate_append_and_wrong_source_rejected(schedule):
    data, manifest, days = schedule
    assert tail.load(data, manifest) is None
    assert tail.extend(data, manifest["end"]) == {"end": manifest["end"], "added": 0, "run_id": "frozen"}
    with pytest.raises(ValueError, match="入库"):
        tail.extend(data, "2026-12-16")
    assert not tail.CURRENT.exists()
    first = tail.extend(data, days[0])
    old = tail.load(data, manifest)
    assert first["rows"] == first["added"] == 1
    assert tail.extend(data, days[0]) == {"added": 0, "end": days[0], "run_id": first["run_id"]}
    latest = tail.extend(data, days[1])
    assert latest["previous"] == old[2]["run_id"]
    assert latest["start"] == days[0] and latest["end"] == days[-1]
    assert latest["rows"] == 2 and latest["added"] == 1
    assert len(pd.read_parquet(old[0])) == 1
    assert tail.load(data, manifest | {"run_id": "other"}) is None
    with pytest.raises(ValueError, match="绑定"):
        tail.load(data, manifest | {"extra": True})
    path, _, _ = tail.load(data, manifest)
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="校验"):
        tail.extend(data, days[1])


def test_revision_changed_never_replaces_previous(schedule, monkeypatch):
    data, manifest, days = schedule
    first = tail.extend(data, days[0])
    changes = iter([{"revision": 1}, {"revision": 2}])
    monkeypatch.setattr(tail.expert_tail_replay, "input_revision", lambda: next(changes))
    with pytest.raises(ValueError, match="更新"):
        tail.extend(data, days[1])
    assert tail.load(data, manifest)[2]["run_id"] == first["run_id"]


def test_rejects_incomplete_or_invented_targets(schedule, monkeypatch):
    data, _, days = schedule
    original = tail._compute
    def corrupted(*args):
        rows, labels, proof = original(*args)
        return rows.assign(target_weight=.1), labels, proof
    monkeypatch.setattr(tail, "_compute", corrupted)
    with pytest.raises(ValueError, match="推测目标"):
        tail.extend(data, days[0])
    assert not tail.CURRENT.exists()


def test_replay_must_be_the_exact_round(monkeypatch):
    data = {"model_id": "model", "round_id": "round"}
    fake = SimpleNamespace(metadata={"replay_basis": "historical_training_replay", "round_id": "other"}, full=True)
    monkeypatch.setattr(tail.production_backtest, "_pinned", lambda *_: fake)
    with pytest.raises(ValueError, match="版本"):
        tail._archive_inputs(data, {"end": "2026-12-11"}, ["2026-12-14"])


def test_daily_tail_requires_the_same_signed_oof_segment_for_a_later_frozen_end(monkeypatch):
    chunks = [dict(run_id="sealed", dates=["2026-12-25"], sha256="hash")]
    data = dict(model_id="model", round_id="round", stability={"end": "2026-12-24"},
                frozen_end="2026-12-25", frozen_replay=chunks)
    archive = SimpleNamespace(metadata=dict(replay_basis="historical_training_replay", round_id="round",
                                            model_id="model", end="2026-12-24"),
                              report={"round_id": "round"}, full=True)
    monkeypatch.setattr(tail.production_backtest, "_pinned", lambda *_: archive)
    monkeypatch.setattr(tail.tape, "pin", lambda *_: chunks)
    monkeypatch.setattr(tail.tape, "_head", lambda *_: chunks)
    monkeypatch.setattr(tail.tape, "extend", lambda *_: {"end": "2026-12-25"})
    with pytest.raises(tail.ReplayPending):
        tail._archive_inputs(data, {"end": "2026-12-25"}, ["2026-12-28"])
    with pytest.raises(ValueError, match="版本"):
        tail._archive_inputs(data | {"frozen_replay": []}, {"end": "2026-12-25"}, ["2026-12-28"])


def test_missing_close_is_retryable_but_bad_digest_is_not(monkeypatch):
    data = {"model_id": "model", "round_id": "round"}
    archive = SimpleNamespace(metadata={"replay_basis": "historical_training_replay", "round_id": "round", "model_id": "model",
                                        "end": "2026-12-11"}, report={"round_id": "round"}, full=True)
    monkeypatch.setattr(tail.production_backtest, "_pinned", lambda *_: archive)
    items = []
    monkeypatch.setattr(tail.tape, "_head", lambda _: items)
    args = data, {"end": "2026-12-11"}, ["2026-12-14"]
    calls = []
    def extend(bound, end):
        assert bound is archive
        calls.append(end)
        return {"end": "2026-12-11"}
    monkeypatch.setattr(tail.tape, "extend", extend)
    with pytest.raises(ValueError, match="版本"):
        tail._archive_inputs(data | {"model_id": "other"}, *args[1:])
    assert not calls
    with pytest.raises(tail.ReplayPending):
        tail._archive_inputs(*args)
    assert calls == ["2026-12-14"]
    with monkeypatch.context() as patch:
        def busy(*args):
            raise RuntimeError("已占用") from PermissionError()
        patch.setattr(tail.tape, "extend", busy)
        with pytest.raises(tail.ReplayPending):
            tail._archive_inputs(*args)
    items.append({"dates": ["2026-12-14"]})
    def corrupt(*args):
        raise ValueError("摘要不一致")
    monkeypatch.setattr(tail.tape, "_manifest", corrupt)
    with pytest.raises(ValueError, match="摘要") as error:
        tail._archive_inputs(*args)
    assert not isinstance(error.value, tail.ReplayPending)
    assert calls == ["2026-12-14"]
