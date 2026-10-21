"""Current reference task lifecycle, coverage and HTTP contract checks."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest
import pandas as pd

from my_strategy.storage.czsc_results import ResultStore
from my_strategy.web_dashboard.app import create_app
from my_strategy.web_dashboard.tasks import TaskManager, aggregate_compute


@pytest.fixture
def manager(tmp_path):
    store = ResultStore(tmp_path / "runs.db", tmp_path / "runs")
    manager = TaskManager(tmp_path / "jobs.db", store, workers=1)
    yield manager
    manager.close()


def wait_terminal(manager, job_id):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = manager.get(job_id)
        if job["status"] not in {"queued", "running", "cancelling"}:
            return job
        time.sleep(.01)
    raise AssertionError("task did not terminate")


def test_cancel_and_idempotency(manager, monkeypatch):
    entered = threading.Event()
    def work(job_id, kind, spec):
        entered.set()
        while True:
            manager._check(job_id)
            time.sleep(.01)
    monkeypatch.setattr(manager, "_run", work)
    first = manager.submit("scan", {"symbols": ["600519.SH"]})
    assert entered.wait(2)
    second = manager.submit("scan", {"symbols": ["600519.SH"]})
    assert first["job_id"] == second["job_id"]
    manager.cancel(first["job_id"])
    assert wait_terminal(manager, first["job_id"])["status"] == "cancelled"


def test_failure_is_visible_and_result_survives_restart(manager, monkeypatch):
    def broken(*args):
        raise RuntimeError("bad source")
    monkeypatch.setattr(manager, "_run", broken)
    job = manager.submit("scan", {})
    assert "bad source" in wait_terminal(manager, job["job_id"])["error"]
    result = {"run_id": "czsc-test", "rows": [], "analysis_mode": "reference"}
    manager.results.save("scan", result)
    another = ResultStore(manager.results.db_path, manager.results.runs_root)
    assert another.get("czsc-test") == result
    with pytest.raises(ValueError):
        another.save("scan", {"run_id": "../escape"})


def test_new_http_contract_and_old_routes_reject(manager):
    with TestClient(create_app(manager)) as client:
        assert client.get("/api/health").json()["method"] == "CZSC"
        assert client.get("/api/tasks/no-such-job").status_code == 404
        assert client.get("/models").status_code == 404
        assert client.get("/api/v1/jobs").status_code == 404
        assert client.post("/api/tasks", json={"kind": "retrain"}).status_code == 422
        assert client.post("/api/tasks", json={"kind": "backtest", "spec": {"start": "2026-09-28", "end": "2026-09-01"}}).status_code == 422
        assert client.post("/api/tasks", json={"kind": "scan", "spec": {"symbols": ["bad"]}}).status_code == 422
        assert client.post("/api/tasks", json={"kind": "scan"}, headers={"Origin": "https://other.example"}).status_code == 403


def test_optional_token_does_not_expose_secret(manager, monkeypatch):
    monkeypatch.setenv("KHQUANT_API_TOKEN", "test-secret")
    with TestClient(create_app(manager)) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/tasks").status_code == 401
        response = client.get("/api/tasks", headers={"Authorization": "Bearer test-secret"})
        assert response.status_code == 200
        assert "test-secret" not in response.text


def test_reference_http_rejects_retired_account_and_execution_fields(manager):
    with TestClient(create_app(manager)) as client:
        for field,value in (("account_initial_cash",100000),("initial_cash",100000),("entry_policy","risk")):
            assert client.post("/api/analysis",json={"symbol":"000001.SZ",field:value}).status_code==422
        for field,value in (("initial_cash",100000),("entry_policy","risk")):
            assert client.post("/api/tasks",json={"kind":"scan","spec":{field:value}}).status_code==422


def test_structure_reference_scan_preserves_failures(manager, monkeypatch):
    from my_strategy.web_dashboard import trend_strategy
    def scan(**kwargs):
        assert kwargs["structure_only"] is True and kwargs["end"] == "2026-09-28"
        assert kwargs["device"] == "cpu"
        kwargs["check_cancel"](); kwargs["progress"]("reference",2,2,1)
        return {"run_id":"reference-scan-fixture", "analysis_mode":"reference", "account_scope":"none",
                "coverage":{"requested":2,"success":1,"failed":1},
                "rows":[{"symbol":"000001.SZ"}],
                "failures":[{"symbol":"600519.SH","error":"行情缺少扫描日 2026-09-28，标的最后日期为 2026-09-25"}]}
    monkeypatch.setattr(trend_strategy,"scan_trend_consensus",scan)
    job=manager.submit("scan",{"research":False,"symbols":["000001.SZ","600519.SH"],"end":"2026-09-28","device":"cpu"})
    finished=wait_terminal(manager,job["job_id"])
    assert finished["status"]=="succeeded",finished["error"]
    assert finished["result"]["account_scope"]=="none"
    assert finished["result"]["coverage"]=={"requested":2,"success":1,"failed":1}
    assert "行情缺少扫描日" in finished["result"]["failures"][0]["error"]


def test_reference_scan_worker_never_substitutes_stale_or_future_quote(monkeypatch):
    from my_strategy.web_dashboard import trend_strategy
    from my_strategy.services import czsc_trend_runtime
    frame=pd.DataFrame({"date":["2026-09-25","2026-09-29"]})
    monkeypatch.setattr(trend_strategy,"_source_vintage",lambda *a,**k:({"features":frame},"source", "2026-09-29"))
    monkeypatch.setattr(czsc_trend_runtime,"reference_overlay",lambda *a,**k:pytest.fail("missing target session must fail before scoring"))
    with pytest.raises(ValueError,match="行情缺少扫描日 2026-09-28.*2026-09-25"):
        trend_strategy._stock_worker(("000001.SZ","2026-09-28",["2026-09-25","2026-09-28","2026-09-29"],{"analysis_mode":"reference"},"2026-09-29"))


def test_explicitly_saved_analysis_retains_a_reproducible_run(manager, monkeypatch):
    from my_strategy.core import paths
    from my_strategy.services import czsc_analysis
    monkeypatch.setattr(paths, "ARTIFACT_RUNS_ROOT", manager.results.runs_root)
    def calculate(**kwargs):
        assert kwargs["config"]["czsc_version"] == "1.0.1"
        assert kwargs["structure_only"] is True
        return {"symbol": kwargs["symbol"], "data_end": "2025-09-30", "data_version": "test-input",
                "as_of": kwargs["as_of"], "frequencies": {}, "events": []}
    from my_strategy.web_dashboard import trend_strategy
    monkeypatch.setattr(trend_strategy, "analyze_trend_consensus", calculate)
    with TestClient(create_app(manager)) as client:
        response = client.post("/api/analysis", json={"research": False, "save": True, "symbol": "000001.SZ", "start": "2025-01-01", "as_of": "2025-09-30"})
        assert response.status_code == 200
        result = response.json()
        assert result["request"]["as_of"] == "2025-09-30"
        assert result["run_context"]["data_version"] == "test-input"
        assert client.get("/api/runs/" + result["run_id"]).json() == result
        assert client.get("/api/runs").json()["runs"][0]["kind"] == "analysis"


def test_default_interactive_analysis_reuses_preview_without_permanent_run(manager, monkeypatch):
    from my_strategy.web_dashboard import api, trend_strategy
    calls=[]
    monkeypatch.setattr(api,'_structure_preview_identity',lambda spec,settings:
        {'fixture':str(manager.results.db_path),'as_of':spec.as_of,'input_sha':'fixed-input'})
    def calculate(**kwargs):
        calls.append(kwargs)
        return {'symbol':kwargs['symbol'],'data_end':'2025-09-30','data_version':'fixed-input',
                'as_of':kwargs['as_of'],'frequencies':{},'events':[]}
    monkeypatch.setattr(trend_strategy,'analyze_trend_consensus',calculate)
    with TestClient(create_app(manager)) as client:
        body={'research':False,'symbol':'000001.SZ','start':'2025-01-01','as_of':'2025-09-30'}
        first=client.post('/api/analysis',json=body)
        assert first.status_code==200,first.text
        first=first.json();second=client.post('/api/analysis',json=body).json()
        assert first['preview'] is True and first['saved'] is False and first['reused'] is False
        assert first['preview_id']==second['preview_id'] and second['reused'] is True
        assert 'run_id' not in first and 'run_context' not in first
        assert len(calls)==1
        assert client.get('/api/runs').json()['runs']==[]


def test_default_dates_device_and_batch_http_contract(manager, monkeypatch):
    monkeypatch.setattr(manager, "submit", lambda kind, spec: {"kind": kind, "spec": spec})
    with TestClient(create_app(manager)) as client:
        response = client.post("/api/tasks", json={"kind": "scan", "spec": {"device": "cuda:1", "cpu_workers": 4, "batch_size": 32}})
        assert response.status_code == 202
        assert response.json()["spec"]["start"] == "2026-01-01"
        assert response.json()["spec"]["device"] == "cuda:1"
        assert client.post("/api/tasks", json={"kind":"backtest"}).status_code == 422
        historical = client.post("/api/tasks", json={"kind": "scan", "spec": {"start": "2024-01-01", "end": "2024-09-30", "device": "cpu"}})
        assert historical.status_code == 202
        assert historical.json()["spec"]["start"] == "2024-01-01"
        assert "start" not in client.post("/api/tasks", json={"kind": "update"}).json()["spec"]
        for field, value in (("device", "gpu:1"), ("cpu_workers", True), ("cpu_workers", 25), ("batch_size", 0), ("batch_size", 129)):
            assert client.post("/api/tasks", json={"kind": "scan", "spec": {field: value}}).status_code == 422


def test_compute_capability_endpoint_does_not_claim_execution(manager, monkeypatch):
    from my_strategy.services import czsc_compute
    def capability(device=None):
        return {"available": True, "requested_device": device or "cuda:1", "selected_device": device or "cuda:1", "devices": [{"index": 1, "name": "test GPU"}]}
    monkeypatch.setattr(czsc_compute, "compute_status", capability)
    with TestClient(create_app(manager)) as client:
        result = client.get("/api/compute/status?device=cpu").json()
        assert result["selected_device"] == "cpu"
        assert "cuda_work" not in result


def test_compute_aggregation_keeps_cpu_and_cuda_provenance():
    cpu = {"selected_device": "cpu", "backend": "numpy", "cuda_work": False, "cuda_batches": 0, "batch_size": 2,
           "bars": 200, "tensor_operations": ["compare", "warmup"], "cuda_elapsed_ms": None, "tensor_seconds": .01,
           "stages": [{"stage": "batched_signals", "device": "cpu"}]}
    only_cpu = aggregate_compute([cpu, cpu])
    assert not only_cpu["cuda_work"] and only_cpu["cuda_elapsed_ms"] is None
    assert only_cpu["bars"] == 400 and only_cpu["tensor_operations"] == ["compare", "warmup"]
    gpu = {**cpu, "selected_device": "cuda:1", "backend": "pytorch", "cuda_work": True, "cuda_batches": 1,
           "cuda_elapsed_ms": 4.5, "stages": [{"stage": "batched_signals", "device": "cuda:1"}]}
    only_gpu = aggregate_compute([gpu, gpu])
    assert only_gpu["selected_device"] == "cuda:1" and only_gpu["cuda_elapsed_ms"] == 9
    assert only_gpu["cuda_batches"] == 2 and only_gpu["tensor_seconds"] == pytest.approx(.02)
    fallback = {**cpu, "fallback_reason": "auto CUDA failure, CPU fallback"}
    mixed = aggregate_compute([gpu, fallback])
    assert mixed["selected_device"] == "mixed" and mixed["selected_devices"] == ["cuda:1", "cpu"]
    assert mixed["cuda_work"] and mixed["cuda_elapsed_ms"] == 4.5 and mixed["cuda_batches"] == 1
    assert mixed["fallback_reason"] == fallback["fallback_reason"]
    assert mixed["stages"][0]["device"] == "mixed"
    assert gpu["stages"][0]["device"] == "cuda:1"


def test_research_analysis_reuses_compute_cache_without_permanent_run(manager, monkeypatch):
    """Reference (research) previews are keyed by request config + causal inputs,
    so an identical request returns the cached result without recomputing."""
    from my_strategy.web_dashboard import api, trend_strategy
    calls = []
    monkeypatch.setattr(api, '_research_preview_identity', lambda spec, settings:
        {'fixture': str(manager.results.db_path), 'request': spec.model_dump(mode='json', exclude_none=True),
         'input_sha': 'fixed-input'})
    def calculate(**kwargs):
        calls.append(kwargs)
        return {'symbol': kwargs['symbol'], 'data_end': '2025-09-30', 'data_version': 'fixed-input',
                'as_of': kwargs['as_of'], 'frequencies': {}, 'events': [], 'research': {'model_run_id': 'm1'}}
    monkeypatch.setattr(trend_strategy, 'analyze_trend_consensus', calculate)
    with TestClient(create_app(manager)) as client:
        body = {'research': True, 'symbol': '000001.SZ', 'start': '2025-01-01', 'as_of': '2025-09-30',
                'analysis_method': 'legacy_reference', 'analysis_mode': 'reference',
                'consensus_version': 'reference_position_v1', 'usage_mode': 'historical',
                'model_policy': 'auto', 'device': 'auto', 'current_position_fraction': 0}
        first = client.post('/api/analysis', json=body)
        assert first.status_code == 200, first.text
        first = first.json()
        second = client.post('/api/analysis', json=body).json()
        assert first['preview'] is True and first['saved'] is False and first['reused'] is False
        assert first['preview_id'] == second['preview_id'] and second['reused'] is True
        assert 'run_id' not in first and 'run_context' not in first
        assert len(calls) == 1, '第二次相同请求必须命中计算缓存'
        assert client.get('/api/runs').json()['runs'] == []
        changed = client.post('/api/analysis', json={**body, 'current_position_fraction': 0.5}).json()
        assert changed['reused'] is False and len(calls) == 2, '请求配置变化必须重新计算'


def test_research_preview_identity_covers_model_data_calendar_and_code(manager, monkeypatch):
    """The real research identity reacts to every causal input class."""
    from my_strategy.web_dashboard import api
    spec = SimpleNamespace(symbol='000001.SZ', start='2025-01-01', end=None, as_of='2025-09-30',
                           calendar_run_id='cal-1', model_run_id=None,
                           model_dump=lambda mode, exclude_none: {'symbol': '000001.SZ'})
    def fake_bars(symbol, end=None, as_of=None):
        frame = pd.DataFrame()
        frame.attrs['data_version'] = 'v1'
        return frame
    monkeypatch.setattr('my_strategy.adapters.czsc_adapter.load_bars', fake_bars)
    monkeypatch.setattr('my_strategy.services.czsc_trend_support._calendar', lambda run_id: (['2025-09-30'], run_id))
    monkeypatch.setattr('my_strategy.services.light_research.structure_identity', lambda: {'engine': 'e1'})
    monkeypatch.setattr('my_strategy.services.reference_training.active_reference_run_id', lambda: 'active-model-1')
    first = api._research_preview_identity(spec, {})
    assert first['kind'] == 'reference_analysis_preview_v1'
    assert first['model_run_id'] == 'active-model-1'
    assert first['raw_prefix_sha256'] == 'v1' and first['calendar']['run_id'] == 'cal-1'
    assert 'reference_runtime.py' in first['adapter_code'] and 'api.py' in first['adapter_code']
    monkeypatch.setattr('my_strategy.services.reference_training.active_reference_run_id', lambda: 'active-model-2')
    assert api._research_preview_identity(spec, {}) != first, '生效模型替换必须使缓存身份失效'
