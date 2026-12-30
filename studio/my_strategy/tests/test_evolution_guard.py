"""Check the shadow-only contract on synthetic development, execution and close evidence."""

from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import evolution_guard as guard, evolution_review as review


def _paired(tmp_path, monkeypatch):
    monkeypatch.setattr(guard.latent_api, "_run_folder", lambda key: tmp_path / key)
    source = tmp_path / "source"
    report = source / "report.json"
    monkeypatch.setattr(guard.expert_replay, "_report_path", lambda root: root / "report.json")

    def save(rel, value):
        path = source / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return guard.expert_replay._sha(path)

    files = {path: {"sha256": save(path, fold)} for fold in ("oos_1", "oos_2") for path in (
        f"backtests/{fold}/{guard.rounds.study.ARM}_predictions.parquet", f"models/{fold}/hybrid.json")}
    save(guard.rounds.study.expert_research.PREDICTION_EVIDENCE, {"files": files})
    save("report.json", {"prediction_evidence_sha256": guard.stable_hash(files)})
    for run in ("current", "prior"):
        scores = tmp_path / run / guard.rounds.panel.SCORES
        scores.parent.mkdir(parents=True)
        scores.write_bytes(b"sealed scores")
    common = {"source_run_id": "source", "source_sha256": guard.expert_replay._sha(report),
              "scores_sha256": guard.expert_replay._sha(scores)}
    monkeypatch.setattr(guard.rounds.panel, "metadata", lambda key: common | {
        "index_revision": key, "source_files": {"panel": "data"}})
    dates = pd.date_range("2025-01-01", periods=140, freq="B")
    daily = pd.DataFrame(dict(net_return=.001, turnover=.2, benchmark=1.), index=dates)
    records = []
    for run in ("current", "prior"):
        identity = common | {"mode": "standard", "rag_panel_run_id": run,
                             "max_fit_end": "2024-12-01", "source_config_sha256": save("config/study.json", {})}
        artifacts = []
        for fold in guard._FOLDS:
            for table in guard._TABLES:
                rel = f"backtests/{fold}/candidate-joint/double/{table}.parquet"
                path = tmp_path / run / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"run_id": [run], "score": [.4]}).to_parquet(path)
                artifacts.append({"path": rel, "sha256": guard.expert_replay._sha(path)})
        candidate = identity | {"entrypoint": "joint", "params": {"top_n": 5}, "development_artifacts": artifacts}
        record = {"run_id": run, "selected": candidate, "expert_mix": "fixed_68_32", "standard": identity | {
            "market_sources": {"panel": "data"}, "rag_index_revision": run}}
        records.append(record)
    return records[0], records[1], daily


def test_equal_returns_alone_never_establish_equivalence(tmp_path, monkeypatch):
    current, old, daily = _paired(tmp_path, monkeypatch)
    other = old["selected"]
    result = guard.compare(current, old, other, daily, daily.copy())
    assert result["status"] == "equivalent" and result["sessions"] == 140
    assert result["lineage_changes"] == ["评分批次", "RAG 索引版本"]
    assert all(r["matched"] for r in result["checks"])
    assert guard.compare(old, old, other, daily, daily)["status"] == "same"
    changed = other | {"params": {"top_n": 8}}
    assert guard.compare(current, old, changed, daily, daily)["status"] == "distinct"
    with pytest.raises(ValueError, match="基准"):
        guard.compare(current, old, other, daily, daily.shift(1))
    trade = next(r for r in other["development_artifacts"] if r["path"].endswith("/trades.parquet"))
    path = tmp_path / "prior" / trade["path"]
    pd.DataFrame({"run_id": ["prior"], "score": [.6]}).to_parquet(path)
    with pytest.raises(ValueError, match="执行证据"):
        guard.compare(current, old, other, daily, daily)
    trade["sha256"] = guard.expert_replay._sha(path)
    result = guard.compare(current, old, other, daily, daily)
    assert result["status"] == "distinct" and result["different_tables"] == ["oos_1/trades"]
    model = tmp_path / "source/models/oos_1/hybrid.json"
    model.write_text("changed")
    with pytest.raises(ValueError, match="开发期预测"):
        guard.compare(current, old, other, daily, daily)
    (tmp_path / "current" / guard.rounds.panel.SCORES).write_bytes(b"changed")
    with pytest.raises(ValueError, match="RAG"):
        guard.compare(current, old, other, daily, daily)


def test_shadow_gate_requires_relative_risk_sample_neighbors_and_broad_improvement():
    index = pd.bdate_range("2025-01-02", periods=140)
    prior = pd.DataFrame({"turnover": .1, "net_return": 0.}, index=index)
    windows = {key: {"start": block[0], "end": block[-1], "sessions": len(block)}
               for key, block in zip(guard._FOLDS, (index[:70], index[70:]))}
    record = {"development": {"windows": windows}}

    def hurdle(data, count=5):
        return guard.hurdle(record, data, prior, "distinct", .8, count)

    good = prior.assign(net_return=.0005)
    assert hurdle(good)["status"] == "passed"
    assert hurdle(good, count=4)["status"] == "insufficient"
    assert hurdle(good.assign(turnover=.16))["status"] == "failed"
    assert hurdle(good.assign(net_return=.00001))["status"] == "failed"
    risky = good.copy()
    risky.iloc[10, 1] = -.025
    assert hurdle(risky)["status"] == "failed"
    one_day = prior.copy()
    one_day.iloc[9, 1] = .15
    single = hurdle(one_day)
    assert single["status"] == "failed" and single["excluded_day"] == str(index[9].date())
    assert not next(r for r in single["checks"] if "剔除" in r["label"])["passed"]
    windows["oos_1"]["sessions"] = 50
    assert hurdle(good)["status"] == "insufficient"


def test_mature_close_windows_and_advice_do_not_touch_training_or_promotion(monkeypatch):
    dates = pd.bdate_range("2025-01-02", periods=61).strftime("%Y-%m-%d").tolist()
    history = [dict(date=d, equity=100+i/10, benchmark=1., drawdown=0., fees=.01) for i, d in enumerate(dates)]
    account = {"status": "ready", "history": history}
    signal = [{"date": d, "hit_rate": .5, "turnover": .15, "mean_score": .55} for d in dates]
    trend = [{"date": d, "rank_ic": .04} for d in dates]
    info = {"experts": [{"label": "组合评分", "trend": trend}], "signals": signal}

    def result():
        data = guard.monitor(dates[-1], account, info)
        json.dumps(data, allow_nan=False)
        return data

    assert result()["status"] == "stable"
    # Even erroneous labels on the latest five dates cannot affect the mature sample.
    for row in trend[-5:]:
        row.update(rank_ic=-1.)
    assert result()["status"] == "stable" and result()["mature_through"] == dates[-6]
    trend[-6]["rank_ic"] = None
    assert result()["status"] == "insufficient"
    for row in trend[-25:]:
        row.update(rank_ic=-.08)
    history[-1]["equity"] = 97.
    assert result()["status"] == "review_retrain"
    history[-1]["drawdown"] = -.15
    assert result()["status"] == "review_rollback"
    clone = deepcopy(account)
    monkeypatch.setattr(review.expert_joint_evolution, "_state", lambda: {})
    summary = review.build(dates[-1], accounts={"production": account}, review={"production": info})
    assert summary["monitoring"]["production"]["status"] == "review_rollback"
    assert account == clone and summary["shadow_only"] and summary["status"] == "unavailable"
    assert guard.monitor(dates[-2], account, info)["status"] == "insufficient"
    account["history"][-1]["equity"] = np.inf
    assert result()["status"] == "insufficient"


def test_unique_source_and_parameter_winners_do_not_inflate_ranking():
    def row(name, value):
        return {"name": name, "params": {"top_n": value}, "mode": "standard",
                **{key: (1/value if key == "turnover" else value) for key in review._WEIGHTS}}

    rows = [row("甲", 2), row("乙", 2), row("丙", 1), row("丁", 3)]
    review._scores(rows, [{"source_run_id": "s"}] * 4)
    assert [r["score"] for r in rows] == [100., 50., 50., 0.]
    assert rows[2]["duplicate_of"] == "甲"
