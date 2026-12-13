from hashlib import sha256
import json
import sqlite3

import pandas as pd
import pytest

from my_strategy.core.run_context import stable_hash
from my_strategy.model_registry import strategy_lifecycle as lifecycle
from my_strategy.model_registry.registry import ModelRegistry
from my_strategy.research_workbench import expert_replay, expert_result_package as package, latent_api


ARM = "knn60_multimodal40"
WINDOW = {"start": "2025-03-03", "end": "2025-03-04"}
VERIFIED = dict.fromkeys(("cash_verified", "equity_verified", "next_session_verified"), True)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def receipt(path):
    return {"sha256": sha256(path.read_bytes()).hexdigest(), "size_bytes": path.stat().st_size}


def ledgers(paths, value=0):
    days = pd.to_datetime(["2025-03-03", "2025-03-04"])
    traded = value != 0
    tables = {
        "daily": pd.DataFrame({"date": days, "cash": [1000000, 900000 if traded else 1000000],
                                "equity": [1000000, 1000000 * (1 + value)]}),
        "orders": pd.DataFrame({"date": [days[1]] if traded else [], "signal_date": [days[0]] if traded else []}),
        "trades": pd.DataFrame({"date": [days[1]] if traded else [], "cash_flow": [-100000] if traded else []}),
        "positions": pd.DataFrame({"date": [days[1]] if traded else [], "shares": [10000] if traded else [],
                                    "mark_price": [10 + 100 * value] if traded else [],
                                    "market_value": [100000 + 1000000 * value] if traded else []}),
    }
    for name, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        tables[name].to_parquet(path, index=False)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(latent_api, "RUNS", tmp_path)
    registry = ModelRegistry(tmp_path / "models.sqlite", snapshot_path=None)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    pd.DataFrame({"stock": ["000001.SZ"]}).to_parquet(inputs / "roster.parquet", index=False)
    pd.DataFrame({"date": pd.to_datetime([WINDOW["start"], WINDOW["end"]])}).to_parquet(inputs / "benchmark.parquet", index=False)
    data_files = {path.name: path for path in inputs.glob("*.parquet")}
    hashes = {name: receipt(path)["sha256"] for name, path in data_files.items()}
    monkeypatch.setattr(expert_replay, "_data_files", lambda *_: (data_files, hashes))

    def source(name="source", trend=False, verified=True):
        root = tmp_path / name
        report_path = root / "reports/expert_research.json"
        models = root / "models/oos_1"
        models.mkdir(parents=True)
        write(models / "weights.json", {"weight": name})
        write(models / "preprocess.json", {"features": ["return_5d"], "center": .5})
        prediction = root / f"backtests/oos_1/{ARM}_predictions.parquet"
        prediction.parent.mkdir(parents=True)
        pd.DataFrame({"date": pd.to_datetime([WINDOW["start"], WINDOW["end"]]), "stock": ["000001.SZ"] * 2, "score": [.5, .6]}).to_parquet(prediction, index=False)
        files = {path.relative_to(root).as_posix(): receipt(path) for path in [*models.glob("*.json"), prediction]}
        config = {"prediction_key": name, "features": {"domestic_gpu": ["return_5d"]}, "hybrid": {"knn_weight": .6},
                  "portfolio": {"top_n": 5, "rebalance_days": 10, "max_weight": .15, "max_industry_weight": .4},
                  "initial_cash": 1000000, "expense_model": {"commission": .0003}, "end": WINDOW["end"]}
        if trend:
            config["trend_training"] = {"knn_weight_pct": 68, "atr_period": 14}
        row = {"total_return": 0, "verification": VERIFIED, "decision_verification": {"verified": verified}}
        report = {"run": {"run_id": name}, "prediction_key": name, "prediction_evidence_sha256": stable_hash(files), "decision": {"state": "research_only"},
                  "training_engine": ARM, "final_portfolio": {"arm": ARM}, "validation": {
                      "label_calendar_verified": verified, "feature_timing": {"ok": verified}, "feature_names": {"ok": verified}},
                  "folds": [{"period": "oos_1", "evaluation_start": WINDOW["start"], "evaluation_end": WINDOW["end"],
                             "models": {"train": {"last_label_end": "2025-02-27"}, "calibration": {"last_label_end": "2025-02-28"}},
                             "arms": {ARM: {"execution": {"double": row, "normal": row}}}}]}
        if trend:
            report["trend_training"] = config["trend_training"]
        write(report_path, report)
        write(root / "config/study.json", config)
        write(root / "prediction_evidence.json", {"prediction_key": name, "files": files})
        write(root / "status.json", {"status": "completed"})
        ledgers({field: root / f"backtests/oos_1/{ARM}_double_{field}.parquet" for field in ("daily", "orders", "trades", "positions")})
        return root

    def search(name="search", source_id="source", search_kind="joint", *, full_rag=False, conditioned=None):
        root = tmp_path / name
        params = {"knn_weight_pct": 68, "top_n": 5, "rebalance_days": 10, "max_weight": .15, "max_industry_weight": .4}
        if full_rag:
            params["rag_weight_pct"] = 5
        if conditioned:
            params["variant"] = "conditioned"
        results = {}
        artifacts = []
        for label, value in (("selected", .01), ("baseline", 0)):
            folder = root / f"backtests/oos_1/{label}/double" if full_rag else root / f"backtests/{'incumbent' if label == 'baseline' else label}/oos_1/double"
            paths = {field: folder / f"{field}.parquet" for field in ("daily", "orders", "trades", "positions")}
            ledgers(paths, value)
            row = {"total_return": value, "verification": VERIFIED, "decision_verification": {"verified": True}}
            if full_rag:
                artifacts.extend({"path": path.relative_to(root).as_posix(), "sha256": receipt(path)["sha256"]} for path in paths.values())
            else:
                row["ledger_path"] = folder.relative_to(root).as_posix()
                row["ledgers_sha256"] = {path.name: receipt(path)["sha256"] for path in paths.values()}
            results[label] = {"params": params, "development": {"double": {"folds": {"oos_1": row}}}}
        report = {"run": {"run_id": name}, "source_run_id": source_id, "search_kind": search_kind,
                  "search_identity": {"windows": {"oos_1": WINDOW}, "source_report_sha256": receipt(tmp_path / source_id / "reports/expert_research.json")["sha256"]}, **results}
        if full_rag:
            from my_strategy.research_workbench import expert_full_rag_panel as panel

            panel_root = tmp_path / "rag-panel"
            (panel_root / "signals").mkdir(parents=True)
            scores = pd.DataFrame({"date": pd.to_datetime([WINDOW["start"]]), "stock": ["000001.SZ"],
                                   "rag_q10": [0], "rag_q50": [.1], "rag_q90": [.2], "rag_neighbors": [5], "rag_case_ids": ["a,b"]})
            scores.to_parquet(panel_root / panel.SCORES, index=False)
            sha = receipt(panel_root / panel.SCORES)["sha256"]
            write(panel_root / panel.REPORT, {"schema": panel.SCHEMA, "run_id": panel_root.name, "source_run_id": source_id,
                                             "scores_sha256": sha, "index_revision": "rag-index-v1", "scope": "main_star"})
            write(panel_root / "status.json", {"status": "completed"})
            report.update(schema="khquant_expert_full_rag_study_v1", rag_panel_run_id=panel_root.name, artifacts=artifacts)
            report["search_identity"].update(scores_sha256=sha, scope="main_star", expert_mix="fixed_68_32")
        if conditioned:
            report["model_versions"] = {"conditioned": {"source_run_id": conditioned}}
            report["trend"] = {"mode": "conditioned"}
        write(root / "reports/expert_bayesian_study.json", report)
        write(root / "status.json", {"status": "completed"})
        return root

    return registry, source, search


@pytest.mark.parametrize("trend", [False, True])
def test_completed_research_binds_native_preprocessing_inputs_and_never_publishes(workspace, trend):
    registry, source, _ = workspace
    root = source(trend=trend)
    result = package.register_result(root.name, "research", registry)
    manifest = lifecycle.package(result["package_id"], registry)["manifest"]
    assert result["status"] == "registered" and result["checks"]["independent_oos"] is False
    assert manifest["blend"]["knn_weight_pct"] == (68 if trend else 60)
    paths = [item["path"] for item in manifest["source_expert"]["artifacts"]]
    assert any(path.endswith("weights.json") for path in paths)
    assert any(path.endswith("preprocess.json") for path in paths)
    assert any(path.endswith("roster.parquet") for path in paths)
    assert lifecycle.resolve("production", registry) is None
    assert package.register_result(root.name, "research", registry)["package_id"] == result["package_id"]


def test_research_result_adds_verified_package_view_without_rewriting_report(workspace, monkeypatch):
    from my_strategy.research_workbench import expert_api, expert_score_health

    registry, source, _ = workspace
    root = source()
    registered = package.register_result(root.name, "research", registry)
    report_path = root / "reports/expert_research.json"
    report_before = report_path.read_bytes()
    db_before = registry.path.read_bytes()
    monkeypatch.setattr(expert_api, "RUNS", root.parent)
    monkeypatch.setattr(expert_api, "DEFAULT_REGISTRY_PATH", registry.path)
    monkeypatch.setattr(expert_api, "_pinned_strategy", lambda *args: {"source_run_id": root.name, "model_version": "a" * 64})
    monkeypatch.setattr(expert_score_health, "inspect_archive", lambda *args: {"status": "ready"})
    replies = []

    class Handler:
        def _json(self, code, data):
            replies.append((code, data))

    assert expert_api.handle_get(Handler(), f"/api/expert/runs/{root.name}")
    code, data = replies[0]
    assert code == 200
    assert data["package_receipt"]["package_id"] == registered["package_id"]
    assert data["package_receipt"]["verified"] is True
    assert data["package_receipt"]["checks"] == registered["checks"]
    assert data["package_receipt"]["production_eligible"] is False
    assert data["package_receipt"]["checks"]["independent_oos"] is False
    assert "package_receipt" not in json.loads(report_before)
    assert report_path.read_bytes() == report_before and registry.path.read_bytes() == db_before


@pytest.mark.parametrize("tamper", ["receipt", "report"])
def test_package_view_exposes_mismatched_receipt_or_report_as_unverified(workspace, monkeypatch, tamper):
    from my_strategy.research_workbench import expert_api

    registry, source, _ = workspace
    root = source()
    package.register_result(root.name, "research", registry)
    monkeypatch.setattr(expert_api, "DEFAULT_REGISTRY_PATH", registry.path)
    path = root / (package.RECEIPT if tamper == "receipt" else "reports/expert_research.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if tamper == "receipt":
        payload["checks"]["independent_oos"] = True
    else:
        payload["training_engine"] = "tampered"
    write(path, payload)
    view = expert_api._package_receipt(root, root.name)
    assert view["status"] == "unverified"
    assert view["production_eligible"] is False and view["error"]


@pytest.mark.parametrize("search_kind,rag,trend", [
    ("joint", False, False), ("portfolio", False, False), ("blend_weight", False, False),
    ("joint", True, False), ("joint", False, True),
])
def test_bayesian_package_view_uses_registered_evidence_and_skips_legacy_publication(
        workspace, monkeypatch, search_kind, rag, trend):
    from my_strategy.research_workbench import expert_api
    from my_strategy.model_registry import expert_bayesian_promotion

    registry, source, search = workspace
    source()
    root = search(search_kind=search_kind, full_rag=rag)
    registered = package.register_result(root.name, "bayesian", registry)
    sealed = (root / "reports/expert_bayesian_study.json").read_bytes()
    monkeypatch.setattr(expert_api, "RUNS", root.parent)
    monkeypatch.setattr(expert_api, "DEFAULT_REGISTRY_PATH", registry.path)
    spec = {"search_kind": search_kind, **({"trend": {"mode": "rerank"}} if trend else {}),
            **({"rag_panel_run_id": "panel"} if rag else {})}
    monkeypatch.setattr(expert_api, "_bayesian_job", lambda run: {"spec": spec})
    monkeypatch.setattr(expert_bayesian_promotion, "readiness", lambda root: pytest.fail("新包不能套用旧60日发布规则"))
    replies = []

    class Handler:
        def _json(self, code, data):
            replies.append((code, data))

    assert expert_api.handle_get(Handler(), f"/api/expert/bayesian/{root.name}")
    code, data = replies[0]
    assert code == 200 and data["package_receipt"]["verified"] is True
    assert data["package_receipt"]["package_id"] == registered["package_id"]
    assert data["publication"] == data["automatic_fallback"] == {}
    assert data["package_receipt"]["production_eligible"] is False
    assert (root / "reports/expert_bayesian_study.json").read_bytes() == sealed
    assert expert_api._package_receipt(root, root.name)["status"] == "unverified"


@pytest.mark.parametrize("search_kind", ["joint", "portfolio", "blend_weight"])
@pytest.mark.parametrize("rag", [True, False])
def test_all_bayesian_formats_register_their_actual_parameters_and_rag(workspace, search_kind, rag):
    registry, source, search = workspace
    source()
    root = search(search_kind=search_kind, full_rag=rag)
    result = package.register_result(root.name, "bayesian", registry)
    manifest = lifecycle.package(result["package_id"], registry)["manifest"]
    assert result["status"] == "registered" and result["checks"]["cash"]
    assert result["research_selection"]["state"] == "candidate_only"
    assert "risk_constraints" in result["research_blockers"]
    assert manifest["rag"]["weight_pct"] == (5 if rag else 0)
    if rag:
        assert manifest["scope"] == {"policy": "main_star", "symbols": [], "stock_count": 1,
                                     "universe_sha256": stable_hash(["000001.SZ"])}
        assert manifest["search_identity"]["scope"] == "main_star"
    assert lifecycle.resolve("production", registry) is None


@pytest.mark.parametrize("scope", ["shsz", "invalid", 42, {"symbols": "000001.SZ"},
                                   {"symbols": ["000001.SZ", "000001.SZ"]}, {"symbols": ["999999.SZ"]},
                                   {"pool": "manual", "symbols": []}, {"pool": "full", "symbols": ["000001.SZ"]}])
def test_registration_rejects_corrupt_scope(workspace, scope):
    registry, source, search = workspace
    source()
    root = search(full_rag=isinstance(scope, str))
    path = root / "reports/expert_bayesian_study.json"
    report = json.loads(path.read_bytes())
    report["search_identity"]["scope"] = scope
    write(path, report)
    with pytest.raises(ValueError, match="股票池"):
        package.register_result(root.name, "bayesian", registry)


@pytest.mark.parametrize("kind", ["research", "bayesian"])
def test_retry_only_registers_sealed_result_once(workspace, kind, monkeypatch):
    from contextlib import nullcontext
    from my_strategy.research_workbench import expert_api

    registry, source, search = workspace
    root = source()
    spec = {"lifecycle_required": True}
    if kind == "bayesian":
        root = search(full_rag=True, search_kind="portfolio")
        spec.update(rag_panel_run_id="rag-panel", source_run_id="source", search_kind="portfolio")
    monkeypatch.setattr(expert_api, "RUNS", root.parent)
    monkeypatch.setattr(expert_api, "JOBS", root.parent / "jobs")
    monkeypatch.setattr(expert_api, "DEFAULT_REGISTRY_PATH", registry.path)
    monkeypatch.setattr(latent_api, "_submission", nullcontext)
    monkeypatch.setattr(expert_api, "_launch", lambda *a, **kw: pytest.fail("不能重启训练或优化"))
    calls = []
    register = package.register_result

    def save(run_id, kind):
        calls.append(run_id)
        return register(run_id, kind, registry)

    monkeypatch.setattr(package, "register_result", save)
    report = root / expert_api._JOB_REPORTS[kind][1]
    sealed = report.read_bytes()
    job = {"status": "failed", "kind": kind, "spec": spec, "message": "registration interrupted",
           "job_id": root.name, "run_id": root.name, "created_at": "2026-12-12"}
    write(expert_api._job_file(root.name), job)
    write(root / "status.json", {"run_id": root.name, "status": "running", "phase": "register_package",
                                "report_sha256": receipt(report)["sha256"]})
    assert expert_api._status(job)["registration_retryable"]
    report.write_bytes(sealed + b" ")
    with pytest.raises(expert_api.RouteError, match="摘要"):
        expert_api._retry_registration(root.name, {})
    report.write_bytes(sealed)
    assert not calls
    if kind == "bayesian":
        assert expert_api._control_bayesian(root.name, "resume", {})["status"] == "completed"
    else:
        from email.message import Message
        from io import BytesIO
        from types import SimpleNamespace

        replies = []
        headers = Message()
        headers["Content-Length"], headers["Content-Type"] = "2", "application/json"
        handler = SimpleNamespace(headers=headers, rfile=BytesIO(b"{}"),
                                  _json=lambda status, result: replies.append((status, result)))
        assert expert_api.handle_post(handler, f"/api/expert/jobs/{root.name}/retry-registration")
        assert replies[0][0] == 200 and replies[0][1]["registration_status"] == "registered"
    assert expert_api._retry_registration(root.name, {})["status"] == "completed"
    assert calls == [root.name]
    assert report.read_bytes() == sealed and lifecycle.resolve("production", registry) is None


def test_legacy_rag_resume_recovers_interrupt_after_evaluation_without_duplicate_writes(workspace, monkeypatch):
    from contextlib import closing, nullcontext
    from my_strategy.research_workbench import expert_api, expert_full_rag_study as study

    registry, source, search = workspace
    source()
    root = search(search_kind="blend_weight", full_rag=True)
    report = root / expert_api.BAYESIAN_REPORT
    saved = json.loads(report.read_bytes())
    identity = saved["search_identity"]
    selection = root / study.SELECTION
    write(selection, {"run_id": root.name, "source_run_id": "source", "rag_panel_run_id": "rag-panel",
                      "identity_sha256": stable_hash(identity), "scores_sha256": identity["scores_sha256"],
                      "selected": saved["selected"], "search_kind": "blend_weight"})
    write(report, saved | {"selection_sha256": receipt(selection)["sha256"]})
    sealed = report.read_bytes()
    monkeypatch.setattr(expert_api, "RUNS", root.parent)
    monkeypatch.setattr(expert_api, "JOBS", root.parent / "jobs")
    monkeypatch.setattr(expert_api, "DEFAULT_REGISTRY_PATH", registry.path)
    monkeypatch.setattr(latent_api, "_submission", nullcontext)
    monkeypatch.setattr(expert_api, "_launch", lambda *a, **kw: pytest.fail("重试不得启动优化"))
    job = {"status": "failed", "kind": "bayesian", "message": "registration interrupted",
           "job_id": root.name, "run_id": root.name, "created_at": "2026-12-12",
           "spec": {"search_kind": "blend_weight", "rag_panel_run_id": "rag-panel",
                    "source_run_id": "source", "input_identity": identity, "lifecycle_required": True}}
    write(expert_api._job_file(root.name), job)
    write(root / "status.json", {"run_id": root.name, "status": "running", "phase": "register_package"})
    register = package.register_result
    monkeypatch.setattr(package, "register_result", lambda run, kind: register(run, kind, registry))
    record = lifecycle.record_evaluation

    def interrupt(*args):
        record(*args)
        raise AttributeError("synthetic receipt failure")

    monkeypatch.setattr(lifecycle, "record_evaluation", interrupt)
    with pytest.raises(AttributeError, match="synthetic"):
        expert_api._control_bayesian(root.name, "resume", {})
    assert expert_api._status(job)["phase"] == "lifecycle_registration"
    monkeypatch.setattr(lifecycle, "record_evaluation", record)
    assert expert_api._retry_registration(root.name, {})["status"] == "completed"
    with closing(sqlite3.connect(registry.path)) as connection:
        assert connection.execute("SELECT count(*) FROM strategy_packages").fetchone() == (1,)
        assert connection.execute("SELECT count(*) FROM strategy_evaluations").fetchone() == (1,)
    assert report.read_bytes() == sealed
    assert lifecycle.resolve("research_best", registry) is None


def test_conditioned_optimization_uses_the_actual_trained_source(workspace):
    registry, source, search = workspace
    source()
    source("conditioned-source", trend=True)
    root = search(conditioned="conditioned-source")
    result = package.register_result(root.name, "bayesian", registry)
    manifest = lifecycle.package(result["package_id"], registry)["manifest"]
    assert manifest["source_expert"]["source_run_id"] == "conditioned-source"
    assert manifest["base_source_run_id"] == "source"


def test_unverified_or_legacy_evidence_cannot_select_research_or_publish(workspace):
    registry, source, _ = workspace
    root = source(verified=False)
    result = package.register_result(root.name, "research", registry)
    assert result["research_selection"]["state"] == "candidate_only"
    assert lifecycle.resolve("research_best", registry) is None
    (root / "prediction_evidence.json").unlink()
    assert package.register_result(root.name, "research", registry)["status"] == "legacy_unmanaged"
    assert lifecycle.resolve("production", registry) is None


def test_old_joint_metrics_without_development_ledgers_remain_registered_unverified_candidates(workspace):
    registry, source, search = workspace
    source()
    root = search()
    path = root / "reports/expert_bayesian_study.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    for label in ("baseline", "selected"):
        row = report[label]["development"]["double"]["folds"]["oos_1"]
        row.pop("ledger_path")
        row.pop("ledgers_sha256")
    write(path, report)
    result = package.register_result(root.name, "bayesian", registry)
    assert result["status"] == "registered"
    assert "cash" in result["research_blockers"]
    assert result["research_selection"]["state"] == "candidate_only"


def test_mutated_model_fails_complete_task_and_persists_reason_without_modifying_report(workspace):
    registry, source, _ = workspace
    root = source()
    original = (root / "reports/expert_research.json").read_bytes()
    (root / "models/oos_1/weights.json").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="摘要不符"):
        package.register_result(root.name, "research", registry)
    failed = json.loads((root / package.RECEIPT).read_text(encoding="utf-8"))
    assert failed["status"] == "failed" and failed["error_type"] == "ValueError"
    assert (root / "reports/expert_research.json").read_bytes() == original


def test_rag_panel_is_an_input_not_a_strategy(workspace):
    registry, source, _ = workspace
    root = source()
    assert package.register_result(root.name, "rag-panel", registry)["status"] == "skipped"
    assert lifecycle.resolve("research_best", registry) is None


def test_worker_can_register_its_own_sealed_fit_during_register_package(workspace):
    registry, source, _ = workspace
    root = source("trend-registering", trend=True)
    write(root / "status.json", {"run_id": root.name, "status": "running", "phase": "register_package"})
    result = package.register_result(root.name, "research", registry)
    assert result["status"] == "registered" and result["research_selection"]["state"] == "candidate_only"
    assert lifecycle.resolve("production", registry) is None


@pytest.mark.parametrize("phase", ["training", "final_fit", "register_package"])
def test_optimization_cannot_read_an_unfinished_dependency_even_during_registration(workspace, phase):
    registry, source, search = workspace
    root = source()
    job = search()
    write(root / "status.json", {"run_id": root.name, "status": "running", "phase": phase})
    with pytest.raises(ValueError, match="尚未完成"):
        package.register_result(job.name, "bayesian", registry)


def test_self_registration_does_not_allow_an_incomplete_fit_phase(workspace):
    registry, source, _ = workspace
    root = source()
    write(root / "status.json", {"run_id": root.name, "status": "running", "phase": "training"})
    with pytest.raises(ValueError, match="尚未完成"):
        package.register_result(root.name, "research", registry)
