"""Historical lanes may share dates, never identities, weights or account targets."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.research_workbench import stock_score_sources as src


SYMBOL = "002436.SZ"
DAY = "2026-05-13"
NEXT = "2026-05-14"


def _tape(root, day):
    data = root / "data_snapshots"
    data.mkdir(parents=True)
    keys = pd.DataFrame({"stock": ["000001.SZ", SYMBOL], "date": pd.Timestamp(day)})
    keys.assign(signal_eligible=True).to_parquet(data / "market.parquet")
    keys.assign(knn_rank=[.8, .2], multimodal_rank=[.6, .4]).to_parquet(data / "baseline.parquet")
    keys.assign(knn_rank=[.2, .8], multimodal_rank=[.4, .6]).to_parquet(data / "selected.parquet")
    keys.assign(rag_q50=[.03, -.02], rag_latest_label_end=pd.Timestamp("2026-05-12")).to_parquet(data / "rag.parquet")


@pytest.fixture
def research(tmp_path, monkeypatch):
    root, more = tmp_path / "primary", tmp_path / "later"
    _tape(root, DAY)
    _tape(more, NEXT)
    active = {"kind": "expert", "package_id": "current", "model_id": "baseline", "label": "基线",
              "model_version": "one", "source_run_id": "original"}
    params = {"knn_weight_pct": 68, "rag_weight_pct": 0, "top_n": 5}
    report = {"run_id": root.name, "round_id": "round", "candidate": {
        "source_run_id": "other", "params": dict(params, rag_weight_pct=5), "rag_panel_run_id": "panel"},
        "incumbent": dict(active, strategy_package_id="current", params=params)}
    path = root / src.production.confirmation.REPORT
    path.parent.mkdir()
    path.write_text(json.dumps(report), encoding="utf-8")
    binding = {"kind": "archived_rag", "run_id": root.name, "package_id": "candidate", "label": "备选",
               "replay_basis": "historical_training_replay", "model_id": src.production._rehearsal_id(report),
               "start": DAY, "end": DAY, "folds": [{"id": "confirmation"}]}
    monkeypatch.setattr(src.latent_api, "RUNS", tmp_path)
    monkeypatch.setattr(src.production, "current_model", lambda selection: active if selection == "production" else binding)
    targets = tmp_path / "targets.parquet"
    pd.DataFrame(columns=["signal_date", "score", "target_weight", "stock"]).to_parquet(targets)
    monkeypatch.setattr(src.production, "_checked_file", lambda *args: targets)
    monkeypatch.setattr(src.tail, "coverage", lambda arc: {"dates": [NEXT], "reason": "", "end": NEXT})
    monkeypatch.setattr(src.tail, "pin", lambda arc, day: [
        {"run_id": more.name, "dates": [day], "sha256": "digest"}])
    return active, binding, path


def test_tape_scope_and_verified_increment(research):
    actual, current = src.load(SYMBOL, DAY, NEXT, source="production")
    alternative, other = src.load(SYMBOL, NEXT, NEXT, source="candidate")
    assert actual.date.dt.strftime("%Y-%m-%d").tolist() == [DAY, NEXT]
    assert actual.score.to_list() == pytest.approx([.264, .264])
    assert actual["rank"].tolist() == [2, 2]
    assert actual.rag_weight.eq(0).all()
    assert "target" not in actual or actual.target.isna().all()
    assert current["source_end"] == NEXT and current["tail_runs"] == ["later"]
    assert current["model_id"] != other["model_id"] and other["rag_panel_run_id"] == "panel"
    assert len(alternative) == 1 and alternative.iloc[0]["rank"] == 1
    assert alternative.score.item() == pytest.approx(.736 * .95 + .5 * .05)
    assert not src.load(SYMBOL, "2026-05-15", "2026-05-16", source="production")[0].shape[0]


def test_recheck_identity_before_cached_observation(research):
    active, binding, path = research
    src.load(SYMBOL, DAY, DAY, source="production")
    active["model_version"] = "two"
    with pytest.raises(ValueError, match="基线与现任"):
        src.load(SYMBOL, DAY, DAY, source="production")
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="发生变化"):
        src.load(SYMBOL, DAY, DAY, source="candidate")


def test_rank_eligibility_tie_order_and_unknown_targets():
    rows = pd.DataFrame({"date": pd.Timestamp(DAY), "stock": [SYMBOL, "000001.SZ", "000002.SZ"],
                         "score": [.6, .6, .9], "signal_eligible": [True, True, False]})
    selected = src._ranked(rows, SYMBOL)
    assert selected["rank"].item() == 2
    assert "rank" not in src._ranked(rows, SYMBOL, full_pool=False)
    candidate = pd.DataFrame([{"signal_date": DAY, "stock": SYMBOL, "score": .6, "target_weight": 0}])
    assert not src._targets(selected, candidate, SYMBOL).target.item()
    with pytest.raises(ValueError, match="调仓候选分"):
        src._targets(selected, candidate.assign(score=-.5), SYMBOL)
    with pytest.raises(ValueError, match="重复"):
        src._ranked(pd.concat([rows, rows]), SYMBOL)


def test_no_lookahead_or_contribution_drift():
    rows = pd.DataFrame([dict(date=pd.Timestamp(DAY), stock=SYMBOL, score=.5, knn_rank=.5,
                              multimodal_rank=.5, rag_rank=.5, rag_q50=.2,
                              rag_latest_label_end=DAY, effective_rag_weight_pct=5)])
    with pytest.raises(ValueError, match="标签"):
        src._ranked(rows, SYMBOL)
    with pytest.raises(ValueError, match="复算"):
        src._ranked(rows.assign(rag_latest_label_end="2026-05-12", score=.6), SYMBOL)


def test_legacy_target_is_never_a_decision(monkeypatch):
    monkeypatch.setattr(src.chart, "_context", lambda *args: (None, None, None, {
        "start": DAY, "end": NEXT, "arms": [{"id": "arm"}]}))
    monkeypatch.setattr(src.chart, "view", lambda *args, **kwargs: {"strategies": [{
        "id": "arm", "label": "研究", "predictions": [{"time": DAY, "score": .1, "target": 9}],
        "decision_evidence": {"candidates": []}}]})
    result, _ = src._archive(SYMBOL, DAY, NEXT, "selected", "a", "normal", "arm")
    assert result.score.item() == .1 and "target" not in result
    with pytest.raises(ValueError):
        src._archive(SYMBOL, DAY, NEXT, "selected", "a", "normal", "other")


def test_pinned_replay_verifies_account_and_hash(monkeypatch, tmp_path):
    root = tmp_path / "pinned"
    relative = "market_decisions/test/candidate/score_components.parquet"
    path = root / relative
    path.parent.mkdir(parents=True)
    pd.DataFrame([dict(run_id=root.name, stock=SYMBOL, date=pd.Timestamp(DAY), score=.7)]).to_parquet(path)
    item = dict(account="candidate", fold="test", table="score_components", path=relative,
                sha256=src.expert_replay._sha(path))
    report = {"source": {"study_run_id": "study"}, "market_decisions": {
        "schema": src.decisions.SCHEMA, "files": [item]}}
    stub = SimpleNamespace(cost="double", model_id="custom", report=report, folder=root,
                           folds=[{"id": "test", "start": DAY, "end": NEXT}], verify_account=lambda _: None)
    monkeypatch.setattr(src.visuals, "open_run", lambda run: stub)
    args = (SYMBOL, DAY, NEXT, root.name)
    result, _ = src._configured(*args, "candidate", "double", "test")
    assert result.score.item() == .7
    assert result.fold.item() == "test"
    with pytest.raises(ValueError, match="费用"):
        src._configured(*args, "candidate", "normal", "test")
    with pytest.raises(ValueError, match="账户"):
        src._configured(*args, "baseline", "double", "test")
    pd.read_parquet(path).assign(fold="wrong").to_parquet(path)
    item["sha256"] = src.expert_replay._sha(path)
    with pytest.raises(ValueError, match="分段"):
        src._configured(*args, "candidate", "double", "test")
    path.write_bytes(path.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="校验|摘要|哈希|变更|损坏"):
        src._configured(*args, "candidate", "double", "test")


@pytest.mark.parametrize("bad", [dict(source="production", replay="other"), dict(source="candidate", arm="other"),
                                 dict(source="replay"), dict(source="replay", replay="../file"),
                                 dict(source="production", cost="irrelevant")])
def test_invalid_binding_is_rejected(bad):
    with pytest.raises(ValueError):
        src.load(SYMBOL, DAY, NEXT, **bad)
