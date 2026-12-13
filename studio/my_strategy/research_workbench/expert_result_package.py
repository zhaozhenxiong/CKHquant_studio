"""Register completed manual training/search results as immutable candidates."""

from __future__ import annotations

from math import isfinite, prod
from pathlib import Path

import pandas as pd

from my_strategy.core.run_context import stable_hash
from my_strategy.model_registry import strategy_lifecycle as lifecycle
from my_strategy.model_registry.registry import ModelRegistry
from . import expert_replay, expert_research, latent_api
from .runner import write_json

RECEIPT = "reports/report.package.json"


class _Unmanaged(ValueError):
    """An older result lacks a complete, verifiable version inventory."""


def _artifact(path: Path) -> dict:
    return {"path": str(path.resolve(strict=True)), "sha256": expert_replay._sha(path)}


def _pinned(root: Path, relative: str, sha: str, size: int | None = None) -> dict:
    path = expert_replay._file(root, relative)
    receipt = _artifact(path)
    if receipt["sha256"] != sha or (size is not None and path.stat().st_size != size):
        raise ValueError(f"声明的训练或评分产物摘要不符：{relative}")
    return receipt


def _bundle(run_id: str, *, registering_run_id: str | None = None) -> dict:
    """Verify native/preprocessing/prediction closure and its actual data source."""
    root = latent_api._run_folder(run_id)
    report_path = expert_replay._report_path(root)
    report = latent_api._read(report_path)
    config_path = expert_replay._file(root, "config/study.json")
    config = latent_api._read(config_path)
    status = latent_api._read(root / "status.json")
    registering_self = (registering_run_id == run_id and status.get("run_id") == run_id
                        and status.get("status") == "running" and status.get("phase") == "register_package")
    if status.get("status") != "completed" and not registering_self:
        raise ValueError("模型来源尚未完成，不能登记冻结版本。")
    if report.get("run", {}).get("run_id") != run_id:
        raise ValueError("模型来源报告与运行编号不符。")
    path = root / expert_research.PREDICTION_EVIDENCE
    if not path.is_file():
        raise _Unmanaged("旧来源缺少原生模型、预处理器及预测文件的冻结版本清单。")
    proof = latent_api._read(path)
    files = proof.get("files")
    if not files:
        raise _Unmanaged("旧来源的预测清单没有可核验文件。")
    if (not report.get("prediction_key") or proof.get("prediction_key") != report["prediction_key"]
            or config.get("prediction_key") != report["prediction_key"]
            or stable_hash(files) != report.get("prediction_evidence_sha256")):
        raise ValueError("源训练、配置和预测版本清单未闭合。")
    if not any(name.startswith("models/") for name in files) or not any(name.endswith("_predictions.parquet") for name in files):
        raise _Unmanaged("旧来源仅保留评分，缺少完整模型版本。")
    artifacts = [_artifact(report_path), _artifact(config_path), _artifact(path)]
    for relative, receipt in files.items():
        artifacts.append(_pinned(root, relative, receipt["sha256"], receipt.get("size_bytes")))
    data_files, hashes = expert_replay._data_files(root, config)
    for name, input_path in data_files.items():
        receipt = _artifact(input_path)
        if receipt["sha256"] != hashes[name]:
            raise ValueError(f"冻结输入修订不符：{name}")
        artifacts.append(receipt)
    roster = pd.read_parquet(data_files["roster.parquet"], columns=["stock"])["stock"]
    if (roster.empty or roster.isna().any() or roster.duplicated().any()
            or not roster.astype(str).str.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)").all()):
        raise ValueError("训练股票池缺少唯一证券身份。")
    features = config.get("features")
    if not isinstance(features, dict) or not features or not all(isinstance(cols, list) and cols for cols in features.values()):
        raise _Unmanaged("旧来源没有明确的特征清单。")
    folds = expert_replay._reported_folds(report)
    windows, previous = {}, ""
    for fold in folds:
        start, end = (expert_replay._day(str(fold[key])[:10]) for key in ("evaluation_start", "evaluation_end"))
        fit = expert_replay._fit_end(fold)
        if not fit < start <= end or previous >= start:
            raise ValueError("训练、标签成熟及样本外评分区间无法核验。")
        windows[fold["period"]] = {"start": start, "end": end, "fit_end": fit}
        previous = end
    if not windows:
        raise _Unmanaged("旧来源没有样本外评分区间。")
    content_version = stable_hash({"report": artifacts[0]["sha256"], "config": artifacts[1]["sha256"],
                                  "prediction_manifest": artifacts[2]["sha256"], "inputs": hashes})
    if report.get("training_engine") == "knn60_multimodal40":
        from . import expert_historical_manifest as historical

        content_version = historical.read_manifest(root, report)["model_version"]
        if (root / historical.MANIFEST).is_file():
            artifacts.append(_artifact(root / historical.MANIFEST))
    return {"root": root, "report": report, "config": config, "windows": windows, "data_files": data_files,
            "hashes": hashes, "artifacts": artifacts, "features": features,
            "symbols": sorted(roster.tolist()),
            "universe": {"fingerprint": stable_hash(sorted(roster.tolist())), "count": len(roster)},
            "version": content_version}


def _folds(report: dict, *, research: bool) -> tuple[dict, dict, list[str]]:
    if research:
        arm = report.get("final_portfolio", {}).get("arm")
        chosen = {fold["period"]: fold["arms"][arm]["execution"]["double"] for fold in report["folds"]}
        windows = {fold["period"]: {"start": str(fold["evaluation_start"])[:10],
                                    "end": str(fold["evaluation_end"])[:10]} for fold in report["folds"]}
        return chosen, {}, list(windows)
    selected = report.get("selected", {}).get("development", {}).get("double", {})
    baseline = report.get("baseline", {}).get("development", {}).get("double", {})
    if not isinstance(selected.get("folds"), dict) or not selected["folds"]:
        raise _Unmanaged("旧优化没有逐折开发成本账本，不能比较研究最优。")
    return selected["folds"], baseline.get("folds", {}), list(selected["folds"])


def _metrics(row: dict) -> dict:
    return row.get("metrics", row)


def _compound(folds: dict) -> float:
    values = [_metrics(row).get("total_return") for row in folds.values()]
    if not values or any(type(value) not in (int, float) or not isfinite(value) for value in values):
        raise ValueError("开发区间缺少有限的扣费净收益。")
    return prod(1 + value for value in values) - 1


def _ledger_artifacts(root: Path, selected: dict, baseline: dict, report: dict, research: bool,
                      source: dict, windows: dict, portfolio: dict) -> list[dict]:
    """Pin persisted ledgers, including format-specific report receipts."""
    from my_strategy.latent_quant.runner import _verify_ledger
    from my_strategy.latent_quant.execution import Strategy
    from . import expert_decision_evidence as decisions, expert_lifecycle_checks

    output, groups = [], []
    for label, folds in (("selected", selected), ("baseline", baseline)):
        policy = dict(portfolio if label == "selected" else source["config"]["portfolio"])
        if label == "baseline":
            params = report.get("baseline", {}).get("params", {})
            for name in ("top_n", "rebalance_days", "max_weight", "max_industry_weight"):
                if name in params:
                    policy[name] = params[name]
                if f"{name}_pct" in params:
                    policy[name] = params[f"{name}_pct"] / 100
        for period, row in folds.items():
            row["_package_portfolio"] = policy
            metrics = _metrics(row)
            declared = row.get("ledgers") or metrics.get("ledgers")
            if declared:
                receipts = {name: _pinned(root, info.get("file") or info["path"], info["sha256"]) for name, info in declared.items()}
                output.extend(receipts.values())
                groups.append((period, row, {name: Path(info["path"]) for name, info in receipts.items()}))
            elif metrics.get("ledgers_sha256"):
                hashes = metrics["ledgers_sha256"]
                folder = metrics.get("ledger_path") or f"joint_ledgers/{label}/development/double/{period}"
                receipts = {}
                for name, sha in hashes.items():
                    receipts[name.removesuffix(".parquet")] = _pinned(root, f"{folder}/{name}", sha)
                output.extend(receipts.values())
                groups.append((period, row, {name: Path(info["path"]) for name, info in receipts.items()}))
            elif research:
                arm = report["final_portfolio"]["arm"]
                files = {}
                for name in ("daily", "orders", "positions", "trades"):
                    files[name] = expert_replay._file(root, f"backtests/{period}/{arm}_double_{name}.parquet")
                    output.append(_artifact(files[name]))
                groups.append((period, row, files))
            elif report.get("artifacts"):
                folder = f"backtests/{period}/{label}/double"
                groups.append((period, row, {name: expert_replay._file(root, f"{folder}/{name}.parquet")
                                             for name in ("daily", "orders", "positions", "trades")}))
            else:
                # The complete model package remains useful as a candidate;
                # missing development ledgers never become verified evidence.
                row["_package_verification"] = {}
    for info in report.get("artifacts", []):
        output.append(_pinned(root, info.get("path") or info["file"], info["sha256"]))
    calendar = pd.DatetimeIndex(pd.read_parquet(source["data_files"]["benchmark.parquet"], columns=["date"])["date"])
    for period, row, files in groups:
        if not {"daily", "orders", "positions", "trades"}.issubset(files):
            raise ValueError("成交账本没有完整的现金、持仓、订单及成交四表。")
        simulation = {name: pd.read_parquet(files[name]) for name in ("daily", "orders", "positions", "trades")}
        window = windows[period]
        sessions = calendar[(calendar >= window["start"]) & (calendar <= window["end"])]
        verified = _verify_ledger(simulation, sessions, initial_cash=source["config"]["initial_cash"])
        total = float(simulation["daily"]["equity"].iloc[-1] / source["config"]["initial_cash"] - 1)
        if abs(total - _metrics(row)["total_return"]) > 1e-10:
            raise ValueError("开发收益不能从封存日账本复算。")
        row["_package_verification"] = verified
        for table in decisions.TABLES:
            if table not in files:
                path = files["daily"].with_name(files["daily"].name.replace("daily.parquet", f"{table}.parquet"))
                if path.is_file():
                    files[table] = path
                    output.append(_artifact(path))
        row["_package_risk_verification"] = {"verified": False, "reason": "缺少可对账的实际目标、行业、现金及成交决策表。"}
        if set(decisions.TABLES).issubset(files):
            simulation.update({table: pd.read_parquet(files[table]) for table in decisions.TABLES})
            try:
                row["_package_risk_verification"] = expert_lifecycle_checks.risk_constraints(simulation, Strategy(**row["_package_portfolio"]))
            except (ValueError, TypeError, KeyError) as error:
                row["_package_risk_verification"] = {"verified": False, "reason": str(error)}
    return output


def _verified_scope(source: dict, report: dict, metadata: dict | None) -> tuple[dict, dict]:
    """Keep the archived identity intact; resolve a policy or a manual roster against its source."""
    from .expert_config import DEFAULT_UNIVERSE_POLICY, UNIVERSE_SCOPE_LABELS

    identity = report.get("search_identity", {})
    scope = identity.get("scope", report.get("scope", {}))
    if "scope" in report and report["scope"] != scope:
        raise ValueError("优化报告和冻结输入的股票池不一致。")
    policy = ((source["report"].get("input_coverage") or {}).get("universe_policy")
              or (source["config"].get("model_spec") or {}).get("universe_policy") or DEFAULT_UNIVERSE_POLICY)
    if isinstance(scope, str):
        scope = {"policy": scope}
    if (not isinstance(scope, dict) or scope.get("policy", policy) != policy
            or not isinstance(policy, str) or policy not in UNIVERSE_SCOPE_LABELS):
        raise ValueError("股票池策略与冻结训练来源不一致。")
    symbols = scope.get("symbols", [])
    pool = scope.get("pool", "manual" if symbols else "full")
    if (not isinstance(symbols, list) or not all(isinstance(code, str) for code in symbols)
            or pool not in ("manual", "full") or bool(symbols) != (pool == "manual")
            or len(set(symbols)) != len(symbols) or not set(symbols).issubset(source["symbols"])):
        raise ValueError("股票池名单为空、重复或超出冻结来源。")
    if metadata is not None and (symbols or metadata.get("scope", policy) != policy
                                 or metadata.get("source_files", source["hashes"]) != source["hashes"]
                                 or identity.get("source_files", source["hashes"]) != source["hashes"]):
        raise ValueError("全量 RAG 股票池与冻结评分或训练输入不一致。")
    universe = ({"fingerprint": stable_hash(sorted(symbols)), "count": len(symbols)}
                if symbols else source["universe"])
    normalized = {"policy": policy, "symbols": sorted(symbols), "stock_count": universe["count"],
                  "universe_sha256": universe["fingerprint"]}
    if any(scope.get(key, normalized[key]) != normalized[key] for key in ("stock_count", "universe_sha256")):
        raise ValueError("股票池数量或名单摘要与冻结来源不一致。")
    return normalized, universe


def _register(root: Path, run_id: str, kind: str, registry: ModelRegistry | None) -> dict:
    research = kind == "research"
    relative = "reports/expert_research.json" if research else "reports/expert_bayesian_study.json"
    report_path = expert_replay._file(root, relative)
    report = latent_api._read(report_path)
    if report.get("run", {}).get("run_id") != run_id:
        raise ValueError("任务结果与运行编号不符。")
    identity = report.get("search_identity", {})
    params = report.get("selected", {}).get("params", {})
    base_source_id = run_id if research else report.get("source_run_id")
    if not base_source_id:
        raise _Unmanaged("旧优化没有冻结专家来源。")
    claim = report.get("model_versions", {}).get(params.get("variant"), {})
    source_id = claim.get("source_run_id", base_source_id)
    source = _bundle(source_id, registering_run_id=run_id if research else None)
    config = source["config"]
    if claim.get("report_sha256") and claim["report_sha256"] != source["artifacts"][0]["sha256"]:
        raise ValueError("趋势入选版本与实际训练报告不同。")
    if claim.get("model_version"):
        from . import expert_historical_manifest as historical

        version = historical.read_manifest(source["root"], source["report"])["model_version"]
        if claim["model_version"] != version:
            raise ValueError("趋势入选版本与实际封存评分版本不同。")
    if research and report != source["report"]:
        raise ValueError("训练报告在版本登记期间发生变化。")
    artifacts = [_artifact(report_path)]
    marker = latent_api._read(root / "status.json")
    if marker.get("report_sha256") and marker["report_sha256"] != artifacts[0]["sha256"]:
        raise ValueError("任务报告与封存摘要不符。")
    if not research and source_id != base_source_id:
        baseline_bundle = _bundle(base_source_id)
        if baseline_bundle["hashes"] != source["hashes"]:
            raise ValueError("趋势新模型与基线的数据修订不同。")
        artifacts.extend(baseline_bundle["artifacts"])
    declared_source = identity.get("source_sha256") or identity.get("source_report_sha256")
    if declared_source and source_id == base_source_id and declared_source != source["artifacts"][0]["sha256"]:
        raise ValueError("优化报告绑定的专家来源摘要不同。")
    if (identity.get("source_config_sha256") and source_id == base_source_id
            and identity["source_config_sha256"] != source["artifacts"][1]["sha256"]):
        raise ValueError("优化报告绑定的专家配置摘要不同。")
    selected, baseline, periods = _folds(report, research=research)
    windows = identity.get("windows") or report.get("windows") or source["windows"]
    if not set(periods).issubset(windows):
        raise ValueError("开发账本与冻结评价区间不一致。")
    windows = {name: {key: windows[name][key] for key in ("start", "end")} for name in periods}
    portfolio = dict(config["portfolio"])
    for name in ("top_n", "rebalance_days", "max_weight", "max_industry_weight"):
        if name in params:
            portfolio[name] = params[name]
        if f"{name}_pct" in params:
            portfolio[name] = params[f"{name}_pct"] / 100
    artifacts.extend(_ledger_artifacts(root, selected, baseline, report, research, source, windows, portfolio))
    if not research:
        for receipt in report.get("score_tapes", {}).values():
            artifacts.append(_pinned(root, receipt["path"], receipt["sha256"]))
    trend = report.get("trend_training") or config.get("trend_training") or report.get("trend")
    knn = params.get("knn_weight_pct")
    if knn is None:
        if config.get("trend_training"):
            knn = config["trend_training"]["knn_weight_pct"]
        elif config.get("hybrid"):
            knn = int(round(config["hybrid"]["knn_weight"] * 100))
        else:
            knn = 0
    rag_weight = params.get("rag_weight_pct", 0)
    rag = {"weight_pct": rag_weight, "index_revision": None}
    panel_id = report.get("rag_panel_run_id") or identity.get("rag_panel_run_id")
    metadata = None
    if panel_id:
        from . import expert_full_rag_panel as panel

        scores, metadata = panel.load(panel_id)
        if not scores["stock"].isin(source["symbols"]).all():
            raise ValueError("RAG 评分包含冻结股票池外的证券。")
        if (metadata["source_run_id"] != source_id or identity.get("rag_panel_run_id", panel_id) != panel_id
                or identity.get("rag_index_revision", metadata["index_revision"]) != metadata["index_revision"]
                or (identity.get("scores_sha256") and metadata["scores_sha256"] != identity["scores_sha256"])):
            raise ValueError("RAG 面板与选定专家或冻结评分不同。")
        panel_root = latent_api._run_folder(panel_id)
        artifacts.extend([_artifact(panel_root / panel.REPORT), _pinned(panel_root, panel.SCORES, metadata["scores_sha256"])])
        if report.get("selection_sha256"):
            from .expert_full_rag_study import SELECTION

            artifacts.append(_pinned(root, SELECTION, report["selection_sha256"]))
            selection = latent_api._read(root / SELECTION)
            if (selection.get("run_id") != run_id or selection.get("source_run_id") != source_id
                    or selection.get("rag_panel_run_id") != panel_id or selection.get("scores_sha256") != metadata["scores_sha256"]
                    or selection.get("identity_sha256") != stable_hash(identity)
                    or selection.get("selected", {}).get("params") != params
                    or selection.get("search_kind") != report.get("search_kind")):
                raise ValueError("RAG 优化结果与开发期封存参数或来源不一致。")
        rag.update(index_revision=metadata["index_revision"], panel_run_id=panel_id, scores_sha256=metadata["scores_sha256"])
        rag["fusion_semantics"] = identity.get("expert_mix", "legacy_total_weights")
    elif rag_weight:
        raise ValueError("RAG 权重已开启但没有冻结评分面板。")
    scope, universe = _verified_scope(source, report, metadata)
    manifest = {
        "schema": lifecycle.SCHEMA, "run_id": run_id, "kind": "expert_result", "model_ref": run_id,
        "variant": report.get("search_kind", "supertrend" if trend else "standard"),
        "label": f"{'SuperTrend' if trend else '普通'} · {'训练' if research else report.get('search_kind', '组合优化')}候选",
        "source_expert": {"source_run_id": source_id, "model_version": source["version"], "artifacts": source["artifacts"]},
        "base_source_run_id": base_source_id, "data_revision": stable_hash(source["hashes"]),
        "universe": universe, "features": {"version": stable_hash(source["features"]), "columns": source["features"]},
        "rag": rag, "blend": {"knn_weight_pct": knn, "multimodal_weight_pct": 100 - knn},
        "portfolio": portfolio, "execution": {"signal_timing": "after_close", "fill_timing": "next_open",
            "price_basis": "adjusted", "initial_cash": config["initial_cash"], "costs": config["expense_model"]},
        "artifacts": list({item["path"]: item for item in artifacts}.values()),
        "policy_version": lifecycle.POLICY, "evidence_level": "development",
        "coverage": {"start": min(row["start"] for row in windows.values()), "end": max(row["end"] for row in windows.values())},
        "trend": trend, "search_identity": identity, "selected_params": params,
    }
    # Only the formerly unregistrable policy-string records gain a new field.
    # Existing packages must keep their original content-addressed identifiers.
    if isinstance(identity.get("scope"), str):
        manifest["scope"] = scope
    registered = lifecycle.register_package(manifest, registry)
    rows = [*selected.values(), *baseline.values()]
    checks = {short: all(row.get("_package_verification", {}).get(long) is True for row in rows)
              for short, long in (("cash", "cash_verified"), ("equity", "equity_verified"), ("next_session", "next_session_verified"))}
    validation = source["report"].get("validation", {})
    decisions = all((row.get("decision_verification") or _metrics(row).get("decision_verification", {})).get("verified") is True for row in rows)
    checks.update(independent_oos=False,
                  no_leakage=decisions and validation.get("label_calendar_verified") is True
                  and validation.get("feature_timing", {}).get("ok") is True
                  and validation.get("feature_names", {}).get("ok") is True,
                  risk_constraints=all(row.get("_package_risk_verification", {}).get("verified") is True for row in rows))
    comparison = {"data_revision": manifest["data_revision"], "universe": manifest["universe"], "windows": windows,
                  "execution": manifest["execution"], "cost": "double"}
    evidence = lifecycle.record_evaluation(registered["package_id"], {
        "schema": lifecycle.EVALUATION_SCHEMA, "package_id": registered["package_id"], "policy_version": lifecycle.POLICY,
        "comparison_id": stable_hash(comparison), "compared_incumbent_id": None,
        "candidate_net_return": _compound(selected), "incumbent_net_return": _compound(baseline) if baseline else 0,
        "checks": checks, "report": _artifact(report_path), "comparison": comparison,
        "basis": "historical_development_only", "production_blocker": "尚无冻结候选后的独立同窗证据。",
    }, registry)
    # Only the common round orchestrator owns the global research alias: a
    # source expert or standalone optimizer does not necessarily have a replay
    # adapter, even when its accounting evidence is complete.
    decision = {"state": "candidate_only", "reason": "已登记候选库存，等待共同策略轮次的可回放同口径比较。"}
    return {"status": "registered", "package_id": registered["package_id"], "evaluation_id": evidence["evaluation_id"],
            "research_selection": decision, "production_eligible": False, "checks": checks, "source_run_id": source_id,
            "research_blockers": [key for key, passed in checks.items() if not passed and key != "independent_oos"]}


def register_result(run_id: str, kind: str, registry: ModelRegistry | None = None) -> dict:
    """Register a completed result; write failures and re-raise for task failure."""
    root = latent_api._run_folder(run_id)
    if kind == "rag-panel":
        return {"status": "skipped", "reason": "RAG 评分面板由策略包引用，不单独作为策略发布。"}
    if kind not in {"research", "bayesian"}:
        raise ValueError("不支持的专家结果类型。")
    try:
        result = _register(root, run_id, kind, registry)
    except _Unmanaged as error:
        result = {"status": "legacy_unmanaged", "reason": str(error), "production_eligible": False}
    except Exception as error:
        write_json(root / RECEIPT, {"status": "failed", "run_id": run_id, "kind": kind,
                                    "error": str(error), "error_type": type(error).__name__})
        raise
    result = {**result, "run_id": run_id, "kind": kind, "receipt": RECEIPT}
    write_json(root / RECEIPT, result)
    return result
