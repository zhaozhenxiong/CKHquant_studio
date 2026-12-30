"""Standalone chart requests, immutable restore and chronological sample weighting."""

from __future__ import annotations

from email.message import Message
from io import BytesIO
import json
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from my_strategy.core import paths
from my_strategy.research_workbench import cli, latent_api
from my_strategy.research_workbench import stock_forecast_jobs as jobs
from my_strategy.research_workbench import stock_forecast_fusion as fusion
from my_strategy.research_workbench import stock_chart_api as api

BODY = {"symbol": "002558.SZ", "as_of": "2026-12-11", "close": 19.25}


@pytest.mark.parametrize("change", [{"samples": True}, {"lookback": 30}, {"horizon": 6}, {"seed": -1},
                                     {"temperature": np.nan}, {"top_p": 0}, {"close": None}, {"symbol": "../abc"},
                                     {"mode": "other"}, {"as_of": "2026-13-04"}, {"device": "cpu"}])
def test_bad_request(change):
    with pytest.raises((ValueError, latent_api.RouteError)):
        jobs._settings(BODY | change)


def test_explicit_post_is_allowed_only_in_production(monkeypatch):
    received = []
    headers = Message()
    headers["Content-Type"] = "application/json"
    data = json.dumps(BODY).encode()
    headers["Content-Length"] = str(len(data))
    handler = SimpleNamespace(path="/api/stock-chart/forecast", headers=headers, rfile=BytesIO(data),
                              server=SimpleNamespace(release={"read_only": True}), _local_request=lambda: True,
                              _json=lambda code, payload: received.append((code, payload)))
    monkeypatch.setattr(jobs, "submit", lambda body: body)
    cli.WorkbenchHandler.do_POST(handler)
    assert received[-1][0] == 403
    handler.server.release["read_only"] = False
    cli.WorkbenchHandler.do_POST(handler)
    assert received[-1] == (202, BODY)
    handler.path = "/api/stock-chart/replay"
    cli.WorkbenchHandler.do_POST(handler)
    assert received[-1][0] == 410
    api.handle_get(handler, "/api/stock-chart/forecast", "run_id=../secret")
    assert received[-1][0] == 404


def test_dedup_restore_and_corruption(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "ARTIFACT_RUNS_ROOT", tmp_path)
    monkeypatch.setattr(jobs, "ARTIFACT_RUNS_ROOT", tmp_path)
    bar = dict(time=BODY["as_of"], open=19, high=20, low=18, close=BODY["close"])
    monkeypatch.setattr(api, "_security", lambda s: {})
    monkeypatch.setattr(api, "_warehouse_series", lambda *a: (None,) * 5)
    monkeypatch.setattr(api, "_bars", lambda *a: ([bar], []))
    monkeypatch.setattr(jobs.model, "_input", lambda *a, **kw: ({}, []))
    gate, done = Event(), Event()
    def infer(request):
        assert gate.wait(5)
        return {"resource": {"actual_device": "cuda:0"}}
    monkeypatch.setattr(jobs.model, "_infer", infer)
    monkeypatch.setattr(jobs.model, "_validate_result", lambda req, val: val)
    monkeypatch.setattr(jobs.model.stock_chart_research, "_prediction",
                        lambda *a: {"status": "pass", "reason": "ok", "validation": {}})
    execute = jobs._execute
    def run(*args):
        execute(*args)
        done.set()
    monkeypatch.setattr(jobs, "_execute", run)
    body = dict(BODY, mode="kronos")
    first = jobs.submit(body)
    key = first["run_id"]
    try:
        assert jobs.submit(body)["run_id"] == key
        with pytest.raises(latent_api.RouteError) as exc:
            jobs.submit(dict(body, seed=100))
        assert exc.value.status == 409
    finally:
        gate.set()
    assert done.wait(5)
    assert jobs.history(body["symbol"], body["as_of"])["runs"][0]["status"] == "completed"
    assert not jobs.history("000001.SZ", body["as_of"])["runs"]
    monkeypatch.setattr(jobs.model, "_infer", lambda req: pytest.fail("no new inference on restore"))
    assert jobs.read(key)["prediction"]["fusion"]["status"] == "disabled"
    (tmp_path / key / "reports/forecast.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="哈希"):
        jobs.read(key)


def test_expert_cutoffs_and_walk_forward():
    day = "2026-12-11"
    experts = {"rag": {"rank": .7, "as_of": day, "latest_label_end": day},
               "knn": {"rank": .9, "as_of": day, "fit_label_end": "2026-05-13"},
               "multimodal": {"rank": .9, "as_of": "2026-12-10"}}
    current = fusion.ranks(experts, day)
    assert current == {"knn": .9}
    training = [{"ranks": current, "day": f"2026-10-0{i}", "end": f"2026-11-0{i}", "position": .8}
                for i in range(1, 8)]
    closes = np.arange(1, 11)
    prediction = {"samples": [[[0, 0, 0, x, 0, 0]] * 5 for x in closes], "dates": list("abcde"), "status": "pass"}
    before = fusion.reweight(prediction, current, training, day)
    training.append({"ranks": current, "day": "2026-12-04", "end": day, "position": -.9})
    assert before == fusion.reweight(prediction, current, training, day)
    assert before["forecast"][0]["close"] > np.median(closes)
    neutral = fusion.reweight(prediction, {"knn": .5}, training, day)["forecast"][0]
    assert np.allclose([neutral[k] for k in ("close_p10", "close", "close_p90")], np.quantile(closes, [.1, .5, .9]))
    with pytest.raises(ValueError):
        fusion.reweight(dict(prediction, status="fail"), current, training, day)
    with pytest.raises(ValueError):
        fusion.reweight(prediction, current, training, "2026-10-31")
