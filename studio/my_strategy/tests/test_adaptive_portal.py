"""Isolated checks for current versus archived V3 evidence and its read-only API."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.core.run_context import stable_hash
from my_strategy.research_workbench import adaptive_portal as portal
from my_strategy.research_workbench import adaptive_settings

DAY = "2026-01-13"
RUN = "fixture-adaptive-evolution-001"
PARAMS = {"knn_weight_pct": 25, "rag_weight_pct": 40}


def test_stock_rows_match_date_preserve_missing_and_reject_ambiguity(monkeypatch):
    data = {"run_id": RUN, "as_of": DAY}
    row = {"stock": "600000.SH", "date": DAY}
    evidence = {"run_id": RUN, "stocks": [row]}
    monkeypatch.setattr(portal, "_evidence", lambda *_: None)
    monkeypatch.setattr(portal.latent_api, "_read", lambda *_: evidence)
    assert portal.stock_rows(data, ["000001.SZ", "600000.SH"]) == {"000001.SZ": None, "600000.SH": row}
    for invalid in ([], ["600000"], ["000001.SZ"] * 2, [f"{i:06}.SZ" for i in range(101)]):
        with pytest.raises(ValueError):
            portal.stock_rows(data, invalid)
    for invalid in ([row, row], [dict(row, date="2025-12-31")]):
        evidence["stocks"] = invalid
        with pytest.raises(ValueError):
            portal.stock_rows(data, ["600000.SH"])


def test_allocation_converts_nested_percentages_and_missing_rag():
    result = portal.allocation(PARAMS, 0.5)
    assert result["nominal"] == pytest.approx({"knn": 0.15, "multi": 0.45, "rag": 0.4, "factors": 0, "base": 0})
    assert result["effective"] == pytest.approx({"knn": 0.2, "multi": 0.6, "rag": 0.2, "factors": 0, "base": 0})
    zero = portal.allocation(PARAMS | {"knn_weight_pct": 0}, 0)
    assert zero["effective"]["multi"] == 1 and zero["nominal"]["knn"] == 0


@pytest.mark.parametrize("k,r,coverage", [(-1, 20, 0.5), (25, 101, 0.4), (25, 40, -1), (0, 0, np.nan)])
def test_allocation_rejects_invalid_percentages(k, r, coverage):
    with pytest.raises(ValueError):
        portal.allocation({"knn_weight_pct": k, "rag_weight_pct": r}, coverage)


@pytest.fixture
def close():
    return pd.DataFrame(
        {
            "date": pd.Timestamp(DAY),
            "stock": ["600000.SH", "000001.SZ"],
            "knn": 0.2,
            "multi": 0.6,
            "rag": [1.0, np.nan],
            "base": [0.7, 0.5],
            "knn_v2": [0.1, 0.85],
            "knn_confidence": [0.6, 0.8],
            "multi_confidence": np.nan,
            "rag_mean_similarity": [0.9, np.nan],
        }
    )


def test_weights_reconciles_each_stock_and_uses_only_nonmissing_confidence(tmp_path, close):
    path = tmp_path / "close.parquet"
    close.to_parquet(path)
    result = portal._weights(path, portal.inputs.sha(path), DAY, 25, 40)
    assert result["pool"] == 2 and result["with_rag"] == 1
    assert result["old_knn_ties"] == 2 and result["knn_unique"] == 2
    assert result["confidence"] == {"knn": 0.7, "multi": None, "rag": 0.9}
    # Same aggregate score, incorrect per-stock contributions. A new digest must invalidate the cache.
    close.assign(base=[0.6, 0.6]).to_parquet(path)
    with pytest.raises(ValueError, match="逐股"):
        portal._weights(path, portal.inputs.sha(path), DAY, 25, 40)


@pytest.mark.parametrize("case", ["duplicate", "date", "empty"])
def test_weights_rejects_bad_close_pool(tmp_path, close, case):
    if case == "duplicate":
        close.loc[1, "stock"] = close.loc[0, "stock"]
    elif case == "date":
        close.loc[1, "date"] -= pd.Timedelta(days=1)
    else:
        close = close.iloc[:0]
    path = tmp_path / "close.parquet"
    close.to_parquet(path)
    with pytest.raises(ValueError, match="股票池"):
        portal._weights(path, portal.inputs.sha(path), DAY, 25, 40)


def test_rating_total_penalizes_unreliable_paths_and_invalid_execution():
    base = {
        "excess": 0.1,
        "drawdown": -0.1,
        "sharpe": 1.0,
        "calmar": 1.0,
        "regime_win": 0.5,
        "turnover": 0.1,
        "normal_return": 0.12,
        "stress_return": 0.08,
        "differences": [-0.1, 0, 0.1],
        "offsets": 3,
        "affected_paths": 0,
        "valid": True,
    }
    neutral = portal.rating(base, base, 0.0, 1.0)
    assert sum(portal.SCORE_WEIGHTS.values()) == 100 and neutral["total"] == 52.5
    assert neutral["points"]["stability"] == 5
    partial = portal.rating(base | {"affected_paths": 1}, base, 0.0, 0.75)
    assert partial["points"]["reliability"] == 3 and partial["total"] == 50.5
    invalid = portal.rating(base | {"valid": False}, base, 0.0, 1.0)
    assert invalid["points"]["reliability"] == 0 and invalid["total"] == 47.5
    improved = portal.rating(base | {"excess": 0.15, "turnover": 0.05}, base, 0.03, 1.0)
    assert improved["total"] == round(sum(improved["points"].values()), 2) > neutral["total"]
    with pytest.raises(ValueError):
        portal.rating(base | {"affected_paths": 6}, base, 0.0, 1.0)


def _write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return portal.inputs.sha(path)


def _archive(monkeypatch, root, fault=None):
    """Build three real receipt chains. Even a well-hashed artifact can reference the wrong study."""
    monkeypatch.setattr(portal.latent_api, "RUNS", root)
    monkeypatch.setattr(portal.evolution, "INDEX", root / "latest.json")
    source = {"as_of": DAY, "model_id": "model", "package_id": "pkg", "end": "2025-12-31", "revision": 3}
    request = {"policy": "policy", "source": source}
    monkeypatch.setattr(portal.inputs, "binding", lambda: source)
    monkeypatch.setattr(portal.evolution, "request_for", lambda s: {"policy": "policy", "source": s})

    def register(run_id, task, config, **fields):
        config = config | {"research_only": True}
        meta = {
            "run_id": run_id,
            "task": task,
            "config": config,
            "config_hash": stable_hash(config),
            "as_of_date": DAY,
            "data_version": stable_hash(request),
        }
        status = dict(run_id=run_id, status="completed", config_hash=meta["config_hash"], **fields)
        _write(root / run_id / "metadata.json", meta)
        _write(root / run_id / "status.json", status)
        return status

    common = {
        "policy": "policy",
        "profiles": [],
        "start": "2025-10-01",
        "end": source["end"],
        "period": 14,
        "top_n": 20,
        "winner": "A18",
        "research_only": True,
        "development_only": True,
    }
    study = dict(common, run_id="study", winner="A17" if fault == "winner" else "A18")
    digest = _write(root / "study/reports/summary.json", study)
    register(
        "study",
        "adaptive-study",
        {"policy": "policy", "portfolio_source": "bad" if fault == "pkg" else "pkg"},
        report_sha256=digest,
    )
    config = {"source": dict(source, params=PARAMS, revision=2 if fault == "revision" else 3)}
    scores = register("scores", "adaptive-scores", config, policy="policy", as_of=DAY)
    report = dict(
        common,
        run_id=RUN,
        score_run="scores",
        score_receipt=stable_hash(scores),
        study_run="study",
        study_digest=digest,
        request=request,
        params=PARAMS,
        as_of=DAY,
        model_id="model",
        package_id="pkg",
        history=[{"fold": "oos_2" if fault == "fold" else "live", "date": DAY}],
    )
    files = {
        k: _write(root / RUN / "reports" / k, report if k == "summary.json" else {})
        for k in portal.evolution.FILES
    }
    current = register(RUN, "adaptive-evolution", {"request": request}, key=stable_hash(request), files=files)
    _write(portal.evolution.INDEX, current)
    return report


def test_historical_report_does_not_follow_current_source(monkeypatch, tmp_path):
    expected = _archive(monkeypatch, tmp_path)
    assert portal.report() == expected
    monkeypatch.setattr(portal.inputs, "binding", lambda: {"revision": 4})
    with pytest.raises(ValueError):
        portal.report()
    assert portal.report(RUN) == expected
    _write(tmp_path / "study/reports/summary.json", {"changed": True})
    with pytest.raises(ValueError):
        portal.report(RUN)


@pytest.mark.parametrize("fault", ["pkg", "winner", "revision", "fold"])
def test_historical_report_rejects_cross_version_binding(monkeypatch, tmp_path, fault):
    _archive(monkeypatch, tmp_path, fault)
    with pytest.raises(ValueError):
        portal.report(RUN)


@pytest.fixture
def get(monkeypatch, tmp_path):
    monkeypatch.setattr(portal.evolution, "QUEUE", tmp_path / "queue.json")
    monkeypatch.setattr(portal.latent_api, "RUNS", tmp_path)
    monkeypatch.setattr(adaptive_settings, "public", lambda read_only: {"can_configure": not read_only})
    monkeypatch.setattr(portal, "report", lambda run: {"request": {"revision": 1}, "run_id": run})
    monkeypatch.setattr(portal, "summary", lambda data: {"status": "ready", "run_id": data["run_id"]})

    def call(query="", view="summary", *, read_only=False):
        responses = []
        server = SimpleNamespace(release={"read_only": read_only})
        handler = SimpleNamespace(server=server, _json=lambda code, body: responses.append((code, body)))
        portal.handle_get(handler, query, view)
        assert len(responses) == 1
        return responses[0]

    return call


@pytest.mark.parametrize(
    "view,query",
    [
        ("summary", "run="),
        ("summary", "run=a&run=b"),
        ("summary", "publish=true"),
        ("summary", "stock=invalid"),
        ("history", "run=x"),
        ("diagnostics", "stock=600000.SH"),
        ("extensions", "unknown=1"),
    ],
)
def test_get_rejects_ambiguous_or_unsupported_queries(get, view, query):
    code, body = get(query, view)
    assert code == 409 and body["status"] == "stale"


def test_get_routes_pinned_extensions_and_diagnostics_without_current_data(get, monkeypatch):
    from my_strategy.research_workbench import adaptive_extensions

    monkeypatch.setattr(adaptive_extensions, "extensions", lambda data: {"source": data["run_id"]})
    monkeypatch.setattr(portal, "quality", lambda data: {"feedback": data["run_id"]})
    monkeypatch.setattr(portal, "ratings", lambda data: {"A18": {"total": 50}})
    assert get("run=" + RUN, "extensions") == (200, {"source": RUN})
    code, body = get("run=" + RUN, "diagnostics")
    assert code == 200 and body["feedback"] == RUN and body["ratings"]["A18"]["total"] == 50
    assert body["rating_weights"] == portal.SCORE_WEIGHTS and not body["settings"]["can_configure"]


@pytest.mark.parametrize("state", ["running", "starting", "stalled", "failed", "retrying", "interrupted"])
def test_get_queue_state_never_serves_old_result_as_current(get, monkeypatch, state):
    _write(portal.evolution.QUEUE, {"request": {"revision": 1}, "key": "k", "attempts": {"k": {"stage": "step"}}})
    monkeypatch.setattr(portal.research_queue, "status", lambda *_: {"state": state})
    code, body = get()
    assert code == 200 and body["settings"]["can_configure"] and "run_id" not in body
    if state in ("starting", "running", "stalled"):
        assert body["status"] == "running" and body["message"] == "step"
    else:
        assert body["status"] == "failed"
        _write(portal.evolution.QUEUE, {"request": {"revision": 0}})
        assert get()[1]["status"] == "ready"
    _, pinned = get("run=" + RUN)
    assert pinned["status"] == "ready" and pinned["pinned"] and not pinned["settings"]["can_configure"]


def test_get_stale_keeps_settings_and_preview_is_read_only(get, monkeypatch):
    assert not get(read_only=True)[1]["settings"]["can_configure"]

    def unavailable(run):
        raise ValueError("private evidence path")

    monkeypatch.setattr(portal, "report", unavailable)
    code, result = get()
    assert code == 200 and result["status"] == "stale" and result["settings"]["can_configure"]
    assert "private" not in result["message"]
