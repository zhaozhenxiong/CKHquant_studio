"""Explain trend inputs only where the dated expert evidence proves them."""
import json

import pandas as pd
import pytest

from my_strategy.core.run_context import stable_hash
from my_strategy.research_workbench import expert_replay as replay, expert_tail_replay as tail, latent_api
from my_strategy.research_workbench.trend_components import details

DAY, NEXT = "2026-12-11", "2026-12-14"
SYMBOL, SCORE = "002436.SZ", .68 * .5 + .32 * .8
REVISION = {"hfq": {"sha256": "factor-version"}}


def write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return replay._sha(path)


def rows(day):
    return pd.DataFrame(dict(date=pd.Timestamp(day), stock=[SYMBOL, "002156.SZ", "002579.SZ"],
                             knn_rank=[.5, .5, 1.], multimodal_rank=[.8, .3, .7]))


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.setattr(latent_api, "RUNS", tmp_path / "runs")
    root = latent_api.RUNS / "trend"
    name = "backtests/oos_3/knn60_multimodal40_predictions.parquet"
    path = root / name
    path.parent.mkdir(parents=True)
    frame = rows(DAY).assign(supertrend_eligible=True, knn_method="conditional_fallback", knn_neighbor_count=0)
    frame.loc[3] = [pd.Timestamp(DAY), "000001.SZ", None, None, False, "supertrend_excluded", 0]
    frame.to_parquet(path)
    files = {name: dict(sha256=replay._sha(path), size_bytes=path.stat().st_size)}
    write(root / "prediction_evidence.json", dict(files=files, prediction_key="key"))
    config = dict(trend_training={"atr_period": 14}, prediction_key="key")
    cfg = write(root / "config/study.json", config)
    fold = dict(period="oos_3", evaluation_start="2026-05-14 00:00:00", evaluation_end=DAY)
    report = dict(run={"run_id": "trend"}, prediction_evidence_sha256=stable_hash(files), folds=[fold], **config)
    sha = write(root / "reports/expert_research.json", report)
    return dict(mode="supertrend", source_run_id="trend", source_sha256=sha, source_config_sha256=cfg,
                predictions_sha256=files[name]["sha256"], market_sources={"panel.parquet": "panel"}), path


def cached(source, code="one"):
    fp = dict(model="trend/oos_3", inputs=REVISION, datasets=source["market_sources"], sessions=[NEXT],
              predictions_sha256=source["predictions_sha256"], code={"engine": code}, orchestrator="pinned")
    key = tail.cache_key(fp)
    root = tail._cache_root() / key
    root.mkdir(parents=True)
    scores = root / "scores.parquet"
    rows(NEXT).to_parquet(scores)
    proof = dict(model_run_id="trend", model_fold="oos_3", eligible_tail_rows=3, inference_code_sha256=fp["code"],
                 online_update_rule="label_end_strictly_before_signal_date")
    manifest = dict(key=key, fingerprint=fp, scores_sha256=replay._sha(scores), rows=3, evidence=proof)
    write(root / "manifest.json", manifest)
    return scores


def test_archive_counts_only_valid_same_day_inputs_and_checks_digest(archive):
    source, path = archive
    row = details(source, SYMBOL, DAY, SCORE)
    assert dict(knn_rank=.5, multimodal_rank=.8, tied=2, pool=3, knn_method="conditional_fallback",
                knn_weight=.68, multimodal_weight=.32, knn_neighbor_count=0, knn_tie_share=2/3).items() <= row.items()
    assert details(source, "000001.SZ", DAY, SCORE) == {}
    assert details(source, SYMBOL, DAY, .6 * .5 + .4 * .8) == {}
    assert details(source | {"predictions_sha256": "other"}, SYMBOL, DAY, SCORE) == {}
    assert details(source | {"source_run_id": "../trend"}, SYMBOL, DAY, SCORE) == {}
    assert details(source | {"source_sha256": "other"}, SYMBOL, DAY, SCORE) == {}
    path.write_bytes(b"changed")
    assert details(source, SYMBOL, DAY, SCORE) == {}


def test_cache_never_infers_fallback_from_a_tie(archive):
    source, _ = archive
    cached(source)
    row = details(source, SYMBOL, NEXT, SCORE, REVISION)
    assert dict(knn_rank=.5, multimodal_rank=.8, tied=2, pool=3, knn_method=None, mode="legacy",
                knn_neighbor_count=None, knn_tie_share=2/3).items() <= row.items()
    assert details(source, SYMBOL, NEXT, SCORE, {"hfq": "later"}) == {}
    assert details(source, SYMBOL, NEXT, SCORE) == {}
    cached(source, "two")
    assert details(source, SYMBOL, NEXT, SCORE, REVISION) == {}


@pytest.mark.parametrize("bad", ["key", "file", "model", "duplicate", "rule", "code"])
def test_broken_cache_is_never_published(archive, bad):
    source, _ = archive
    scores = cached(source)
    manifest = scores.with_name("manifest.json")
    data = latent_api._read(manifest)
    if bad == "key":
        data["fingerprint"]["code"] = {"engine": "changed"}
    elif bad == "code":
        data["evidence"]["inference_code_sha256"] = {"engine": "changed"}
    elif bad == "rule":
        data["evidence"]["online_update_rule"] = "invalid"
    elif bad == "model":
        data["evidence"]["model_run_id"] = "other"
    elif bad == "duplicate":
        rows(NEXT).assign(stock=SYMBOL).to_parquet(scores)
        data["scores_sha256"] = replay._sha(scores)
    else:
        scores.write_bytes(b"invalid")
    write(manifest, data)
    assert details(source, SYMBOL, NEXT, SCORE, REVISION) == {}
