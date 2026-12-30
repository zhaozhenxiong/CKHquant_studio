"""Connect immutable Expert evidence to the shared strategy lifecycle."""

from __future__ import annotations

from dataclasses import asdict, replace
import logging
from math import isfinite
from pathlib import Path
import sqlite3
from typing import TYPE_CHECKING

from my_strategy.core.run_context import stable_hash
from my_strategy.model_registry import strategy_lifecycle as lifecycle
from my_strategy.model_registry.registry import ModelRegistry
from . import expert_replay, latent_api

if TYPE_CHECKING:
    from .production_backtest import Archive


LOG = logging.getLogger(__name__)
_PREFLIGHT_ERRORS = (OSError, ValueError, KeyError, TypeError, RuntimeError, AssertionError,
                     sqlite3.Error, latent_api.RouteError)


def _refresh_market_views(selection: str) -> dict:
    """Publish auxiliary views after an alias commit, without undoing that commit on failure."""
    from my_strategy.core.paths import ARTIFACT_ROOT
    from . import market_context
    from .runner import write_json

    try:
        result = market_context.refresh_selected_frozen(selection)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error, latent_api.RouteError) as error:
        LOG.exception("Market projection pending after %s alias update", selection)
        result = {"status": "failed", "selection": selection, "reason": str(error)}
    try:
        write_json(ARTIFACT_ROOT / "market_view_status" / f"lifecycle-{selection}.json", result)
    except OSError:
        LOG.exception("Could not save %s market projection status", selection)
    return result


def _artifact(path: Path) -> dict:
    return {"path": str(path.resolve(strict=True)), "sha256": expert_replay._sha(path)}


def _bound_artifact(root: Path, receipt: dict) -> dict:
    artifact = _artifact(expert_replay._file(root, receipt["path"]))
    if artifact["sha256"] != receipt["sha256"]:
        raise ValueError("候选执行账本与封存摘要不一致。")
    return artifact


def _source_bundle(source: dict) -> tuple[list[dict], bool, str]:
    from . import expert_full_rag_panel as panel, expert_research
    from .expert_historical_manifest import read_manifest, MANIFEST

    root, source_report, source_config, _ = panel.source_scope(source["source_run_id"])
    artifacts = [_artifact(expert_replay._report_path(root)), _artifact(root / "config/study.json")]
    if [row["sha256"] for row in artifacts] != [source["source_sha256"], source["source_config_sha256"]]:
        raise ValueError("冻结专家来源与候选清单摘要不一致。")
    proof = latent_api._read(root / expert_research.PREDICTION_EVIDENCE)
    key = source_config.get("prediction_key")
    if (not key or proof.get("prediction_key") != key or source_report.get("prediction_key") != key
            or stable_hash(proof.get("files") or {}) != source_report.get("prediction_evidence_sha256")):
        raise ValueError("原生模型和预测清单没有闭合到已封存训练报告。")
    version = read_manifest(root, source_report)["model_version"]
    if (root / MANIFEST).is_file():
        artifacts.append(_artifact(root / MANIFEST))
    artifacts.append(_artifact(root / expert_research.PREDICTION_EVIDENCE))
    for relative, receipt in proof["files"].items():
        if relative.startswith("models/") or relative.endswith("_predictions.parquet"):
            artifact = _artifact(expert_replay._file(root, relative))
            if artifact["sha256"] != receipt["sha256"]:
                raise ValueError(f"专家模型或预处理产物已变化：{relative}")
            artifacts.append(artifact)
    rag, metadata = panel.load(source["rag_panel_run_id"])
    panel_root = latent_api._run_folder(source["rag_panel_run_id"])
    if metadata["scores_sha256"] != source["scores_sha256"] or metadata["index_revision"] != source["rag_index_revision"]:
        raise ValueError("RAG 评分与候选冻结索引不一致。")
    artifacts.extend([_artifact(panel_root / panel.REPORT), _artifact(panel_root / panel.SCORES)])
    # load() checks every available case's maturity when the audit column exists;
    # older panels without that evidence are never represented as leakage-checked.
    return artifacts, "rag_latest_label_end" in rag, version


def development_basis(record: dict) -> dict:
    """Identify development results that may be compared without a fresh paired replay."""
    return {
        "universe": record["universe_sha256"], "windows": record["development"]["windows"],
        "cost": record["comparison_cost"], "cash": record["initial_cash"],
        "expense_model": record["expense_model"], "execution": record["execution_evidence"],
        "market": record["standard"]["market_sources"],
    }


def register_round(round_id: str, registry: ModelRegistry | None = None, *, select_research: bool = True) -> dict:
    """Register frozen development choices without promoting production."""
    from . import expert_full_rag_round as rounds
    from . import expert_full_rag_study as study
    from .expert_lifecycle_checks import development_checks

    record = rounds.load(round_id)
    root = latent_api._run_folder(round_id)
    evidence = _artifact(root / rounds.REPORT)
    comparison = development_basis(record)
    comparison_id = stable_hash(comparison)
    packages = []
    previous = lifecycle.resolve("research_best", registry)
    sources = {}
    for candidate in record["development"]["candidates"]:
        source = record["standard" if candidate["mode"] == "standard" else "trend"]
        params = candidate["params"]
        if source["source_run_id"] not in sources:
            sources[source["source_run_id"]] = _source_bundle(source)
        source_artifacts, causal_sources, source_version = sources[source["source_run_id"]]
        manifest = {
            "schema": "khquant_strategy_package_v1", "run_id": round_id,
            "model_ref": f"{round_id}:{candidate['entrypoint']}",
            "label": f"RAG · {candidate['entrypoint']}（{params['rag_weight_pct']}%）",
            "kind": "expert_full_rag", "variant": candidate["entrypoint"],
            "frozen_at": record["frozen_at"],
            "candidate_receipt": candidate, "source_receipt": source,
            "source_expert": {
                "source_run_id": source["source_run_id"], "model_version": source_version,
                "fit_end": source["max_fit_end"],
                "artifacts": source_artifacts,
            },
            "data_revision": stable_hash(source["market_sources"]),
            "universe": {"fingerprint": record["universe_sha256"], "count": record["scope_count"]},
            "features": {"version": "expert_cross_sectional_rank_v1",
                         "columns": ["knn_rank", "multimodal_rank", "rag_q50"]},
            "rag": {"index_revision": source["rag_index_revision"], "weight_pct": params["rag_weight_pct"],
                    "panel_run_id": source["rag_panel_run_id"], "scores_sha256": source["scores_sha256"]},
            "blend": {"knn_weight_pct": params["knn_weight_pct"],
                      "multimodal_weight_pct": 100 - params["knn_weight_pct"]},
            "portfolio": candidate.get("portfolio") or asdict(replace(study.BASE_PORTFOLIO, **{key: params[key] for key in study.PARAMS})),
            "execution": {"signal_timing": "after_close", "fill_timing": "next_open",
                          "price_basis": "adjusted", "costs": record["expense_model"],
                          "initial_cash": record["initial_cash"], "cost_multipliers": {"normal": 1, "double": 2}},
            "artifacts": [evidence, _artifact(root / rounds.SELECTION),
                          *[_bound_artifact(root, item) for item in candidate.get("development_artifacts", [])]],
            "policy_version": "comparable_net_return_v1", "evidence_level": "development",
            "coverage": {"start": min(row["start"] for row in record["development"]["windows"].values()),
                         "end": max(row["end"] for row in record["development"]["windows"].values())},
        }
        if "selection_policy" in record:
            manifest["selection_policy"] = record["selection_policy"]
        if rounds.rotation_options(candidate):
            from .v2_rotation_candidate import LABEL
            manifest["label"] = LABEL
            manifest["execution"]["rotation"] = candidate["rotation"]
            manifest["features"]["version"] = "knn_v1_multi_250d_rotation_v1"
            manifest["artifacts"].extend(_bound_artifact(root, item) for item in record["priority_rotation"]["files"])
        package = lifecycle.register_package(manifest, registry=registry)
        folds = list(candidate["development_folds"].values())
        checks = {
            short: bool(folds) and all(row.get("verification", {}).get(long) is True for row in folds)
            for short, long in (("cash", "cash_verified"), ("equity", "equity_verified"),
                                ("next_session", "next_session_verified"))
        }
        # Unarchived legacy development summaries remain inventory only.
        actual = development_checks(root, candidate, record)
        decisions = actual["decision_reconciled"] and bool(folds) and all(row.get("decision_verification", {}).get("verified") is True for row in folds)
        checks.update(no_leakage=decisions and causal_sources, independent_oos=False,
                      risk_constraints=actual["risk_constraints"])
        if "priority_rotation" in record and not all(checks[key] for key in lifecycle.CHECKS if key != "independent_oos"):
            raise ValueError("重点候选开发账本、风险或时间证据不完整。")
        evaluation = lifecycle.record_evaluation(package["package_id"], {
            "schema": lifecycle.EVALUATION_SCHEMA, "package_id": package["package_id"],
            "policy_version": "comparable_net_return_v1", "comparison_id": comparison_id,
            "compared_incumbent_id": None,
            "candidate_net_return": candidate["development_net_return"],
            "incumbent_net_return": record["development"]["baseline"]["development_net_return"],
            "checks": checks,
            "report": evidence, "basis": "frozen_development_selection", "comparison": comparison,
        }, registry=registry)
        packages.append({"package_id": package["package_id"], "evaluation_id": evaluation["evaluation_id"],
                         "entrypoint": candidate["entrypoint"]})
    winner = packages[0]
    decision = {"state": "registered"}
    backtest_model_id = None
    if select_research and "priority_rotation" not in record:
        try:
            backtest = resolve_package_backtest(winner["package_id"], registry)
            backtest_model_id = backtest["model_id"]
        except latent_api.RouteError as error:
            if error.code != "lifecycle_replay_pending":
                raise
            decision = {"state": "replay_pending", "reason": str(error)}
        else:
            expected_revision = record.get("research_base_revision", previous["revision"] if previous else 0)
            if (previous["revision"] if previous else 0) != expected_revision:
                decision = {"state": "research_changed"}
            elif previous and previous["package_id"] != winner["package_id"]:
                from . import expert_research_comparison

                try:
                    paired = expert_research_comparison.compare(record, winner["package_id"], previous, backtest, registry)
                except (OSError, ValueError, KeyError, TypeError, RuntimeError, AssertionError, latent_api.RouteError) as error:
                    decision = {"state": "comparison_pending", "reason": str(error)}
                else:
                    decision = lifecycle.consider_research(winner["package_id"], paired["evaluation_id"], registry=registry,
                        expected_revision=expected_revision)
                    decision["comparison"] = {**paired, "compared_incumbent_id": previous["package_id"],
                                              "windows": comparison["windows"], "cost": comparison["cost"]}
            else:
                decision = lifecycle.consider_research(winner["package_id"], winner["evaluation_id"], registry=registry,
                    expected_revision=expected_revision)
    if registry is None and decision.get("state") == "selected":
        _refresh_market_views("research_best")
    return {"round_id": round_id, "comparison_id": comparison_id, "candidates": packages,
            "backtest_model_id": backtest_model_id, "decision": decision}


def resolve_backtest(selection: str, registry: ModelRegistry | None = None) -> dict | None:
    """Bind an alias to its verified replay, without changing its strategy version."""
    from . import production_backtest as backtest

    chosen = lifecycle.resolve(selection, registry)
    if chosen is None:
        return None
    return _backtest(chosen, registry)


def resolve_package_backtest(package_id: str, registry: ModelRegistry | None = None) -> dict:
    """Resolve the immutable submission identity even after an alias has moved."""
    return _backtest(lifecycle.package(package_id, registry), registry)


def _backtest(chosen: dict, registry: ModelRegistry | None) -> dict:
    from my_strategy.model_registry.registry import default_registry

    registry = registry or default_registry()
    selection = chosen.get("channel", "pinned")
    manifest = chosen["manifest"]
    if manifest.get("legacy_release") and manifest["kind"] not in {"expert_full_rag", "rag_expert_fusion_120", "archived_rag"}:
        return {**manifest["legacy_release"], "kind": "expert", "package_id": chosen["package_id"],
                "lifecycle_revision": chosen.get("revision"), "selection": selection}
    archive = _verified_archive(manifest, registry)
    # Pinned evidence must remain accessible when a damaged current release needs recovery.
    production = lifecycle.resolve("production", registry) if selection != "pinned" else None
    is_production = production is not None and production["package_id"] == chosen["package_id"]
    return {**archive.metadata, "package_id": chosen["package_id"], "lifecycle_revision": chosen.get("revision"),
            "status": "approved" if is_production else "candidate",
            "selection": selection, "evidence_level": manifest.get("evidence_level"),
            "publication_evidence_level": production.get("evidence_level") if is_production else None,
            "production_model": ({"model_id": production["package_id"], "label": production["label"]}
                                 if production else None)}


def _verified_archive(manifest: dict, registry: ModelRegistry | None = None) -> Archive:
    """Verify a registry manifest's replay once, keeping the archive local to this request."""
    from . import production_backtest as backtest
    from my_strategy.model_registry.registry import default_registry

    registry = registry or default_registry()
    ref = manifest["model_ref"]
    try:
        archive = backtest._pinned(ref, registry)
    except (ValueError, latent_api.RouteError) as error:
        if manifest.get("evidence_level") == "legacy_research":
            raise latent_api.RouteError(503, "lifecycle_archive_unverified", "封存研究回放的版本或账本无法核验。") from error
        archive = None
    if archive is None:
        from .expert_full_rag_study import PARAMS

        params = {**{key: manifest["portfolio"][key] for key in PARAMS}, "knn_weight_pct": manifest["blend"]["knn_weight_pct"],
                  "rag_weight_pct": manifest["rag"]["weight_pct"]}
        matching = [row for row in backtest._rehearsals() if row.get("round_id") == manifest["run_id"]
                    and row.get("candidate", {}).get("source_run_id") == manifest["source_expert"]["source_run_id"]
                    and row.get("candidate", {}).get("params") == params
                    and row["candidate"].get("rotation") == manifest.get("execution", {}).get("rotation")]
        for row in sorted(matching, key=lambda item: (item["start"], -item["sessions"])):
            try:
                archive = backtest._rehearsal_archive(row, registry)
                break
            except backtest._VERIFY_ERRORS:
                continue
    if archive is None:
        entry = registry.find_by_name("expert_full_rag", f"expert-full-rag-round:{manifest['run_id']}")
        if (entry is not None
                and lifecycle.candidate_identity(entry.params.get("candidate") or {}) == lifecycle.candidate_identity(manifest.get("candidate_receipt") or {})):
            try:
                archive = backtest._archive(entry)
            except backtest._VERIFY_ERRORS as error:
                raise latent_api.RouteError(503, "lifecycle_confirmation_unverified", "确认回放的封存证据无法核验。") from error
    if archive is None:
        raise latent_api.RouteError(409, "lifecycle_replay_pending", "此策略版本的历史回放尚未准备完成。")
    return archive


def _preflight(package_id: str, current: dict, *, minimum_day: str | None = None,
               rollback_origin: dict | None = None) -> dict:
    """Prepare at the latest verified close, including a delayed resume after a pause."""
    from . import production_preflight

    prepared = production_preflight.prepare(package_id, expected_package_id=current["package_id"],
                                            expected_revision=current["revision"],
                                            **({"rollback_origin": rollback_origin} if rollback_origin else {}))
    cost = prepared["switch_cost"]
    outgoing = (prepared["previous_package_id"], prepared["previous_revision"])
    if outgoing != (current["package_id"], current["revision"]) and (
            not rollback_origin or any(prepared[k] != v for k, v in rollback_origin.items())):
        raise ValueError("交接起点与当前生产版本不一致。")
    if (prepared["package_id"] != package_id or not prepared["model_id"] or not prepared["ledger_run_id"]
            or not prepared["previous_run_id"] or not prepared["day"]
            or (minimum_day and prepared["day"] < minimum_day)
            or type(cost) not in (float, int) or not isfinite(cost) or cost < 0):
        raise ValueError("交接预检版本、账本、交易日或切换成本无效。")
    return prepared


def rollback_preflight(package_id: str, current: dict) -> dict:
    """Keep the outgoing release in place until the predecessor can operate at this close."""
    from . import production_preflight, direct_release

    try:
        prepared = _preflight(package_id, current, rollback_origin=lifecycle.rollback_origin(current, package_id))
        production_preflight.validate(prepared)
        if direct_release.enabled() and not direct_release._before_open(prepared["day"]):
            raise ValueError("已到下一交易日开盘时间，须在本次日结完成后回滚。")
        return prepared
    except _PREFLIGHT_ERRORS as error:
        raise ValueError(f"回滚预检未通过，保留当前版本。{error}") from error


def publish_confirmation(round_id: str, *, enabled=True, registry: ModelRegistry | None = None) -> dict:
    """Publish paired forward evidence against the exact incumbent it observed."""
    from my_strategy.model_registry import expert_full_rag_release as release
    from my_strategy.model_registry.registry import default_registry
    from . import expert_full_rag_confirmation as confirmation

    production_registry = registry is None
    registry = registry or default_registry()
    if committed := lifecycle.committed_publication(round_id, registry):
        return committed
    registered = register_round(round_id, registry, select_research=False)
    winner = registered["candidates"][0]
    report = confirmation.verified_report(round_id)
    comparison = release._prospective_returns(report)
    current = lifecycle.resolve("production", registry)
    if not current or release.current_incumbent(registry) != report["incumbent"]:
        return {"state": "incumbent_changed"}
    package_id = winner["package_id"]
    path = latent_api._run_folder(round_id) / release.CONFIRMATION_REPORT
    from .expert_lifecycle_checks import prospective_checks
    from .expert_full_rag_round import load

    record = load(round_id)
    checks = prospective_checks(report, record)
    if "selection_policy" in record:
        from .expert_promotion_policy import assess

        # The published estimate assumes a full rotation. Check the non-cost
        # gates first and use the actual overlapping positions before activation.
        comparison["promotion_gate"] = assess(report, 0.)
    prepared = None
    if (all(checks.get(key) is True for key in lifecycle.CHECKS)
            and ("selection_policy" not in record or comparison.get("promotion_gate", {}).get("passed") is True)
            and comparison["candidate_net_return"] > comparison["baseline_net_return"]):
        if not (enabled() if callable(enabled) else enabled):
            return {"state": "promotion_disabled", "reason": "独立确认已完成，恢复自动晋升后重新核验生产交接。"}
        try:
            prepared = _preflight(package_id, current, minimum_day=report["dates"][-1])
            if "selection_policy" in record:
                comparison["promotion_gate"] = assess(report, prepared["switch_cost"])
        except _PREFLIGHT_ERRORS as error:
            LOG.warning("Production preflight pending for %s: %s", round_id, error)
            return {"state": "preflight_pending", "reason": f"生产交接暂未通过，保留现任。{error}"}
    evaluation = lifecycle.record_evaluation(package_id, {
        "schema": lifecycle.EVALUATION_SCHEMA, "package_id": package_id,
        "policy_version": lifecycle.POLICY, "compared_incumbent_id": current["package_id"],
        "comparison_id": stable_hash({"universe": report["roster_sha256"], "dates": report["dates"],
                                      "cash": report["initial_cash"], "costs": report["expense_model"],
                                      "incumbent": report["incumbent"], "cost": release.COMPARISON_COST}),
        "candidate_net_return": comparison["candidate_net_return"],
        "incumbent_net_return": comparison["baseline_net_return"], "checks": checks,
        "report": _artifact(path), "comparison": comparison, "incumbent_revision": current["revision"],
        **({"preflight": prepared} if prepared else {}),
    }, registry)
    # Preserve a compatible, immutable archive record; production selection is
    # owned exclusively by the package alias transaction below.
    release._register_prospective(registry, round_id, path, report, comparison, expert_replay._sha(path))
    with latent_api._submission():
        if prepared:
            from . import production_preflight

            try:
                production_preflight.validate(prepared)
            except _PREFLIGHT_ERRORS as error:
                return {"state": "preflight_pending", "reason": f"交接前输入变化，等待重新预检。{error}"}
        decision = lifecycle.activate(package_id, expected_package_id=current["package_id"],
            expected_revision=current["revision"], evaluation_id=evaluation["evaluation_id"],
            enabled=enabled() if callable(enabled) else enabled, registry=registry)
    if production_registry and decision.get("state") == "activated":
        decision["market_refresh"] = _refresh_market_views("production")
    if decision["state"] in {"activated", "not_replaced", "evidence_incomplete"}:
        decision["comparison"] = {
            "compared_incumbent_id": current["package_id"], "start": report["dates"][0], "end": report["dates"][-1],
            "cost": release.COMPARISON_COST, "candidate_net_return": comparison["candidate_net_return"],
            "incumbent_net_return": comparison["baseline_net_return"],
            **({"promotion_gate": comparison["promotion_gate"]} if "promotion_gate" in comparison else {}),
        }
        if prepared:
            decision["preflight"] = prepared
    return decision


def migrate(*, apply: bool = False, registry: ModelRegistry | None = None) -> dict:
    """Import the operational expert and full RAG research replay with a DB backup."""
    from my_strategy.model_registry.expert_release import source_strategy
    from my_strategy.model_registry.registry import default_registry
    from my_strategy.core.paths import ARTIFACT_ROOT
    from . import production_backtest

    registry = registry or default_registry()
    if lifecycle.resolve("production", registry):
        return {"state": "already_migrated"}
    source = source_strategy(registry)
    if source.get("status") not in {"approved", "production_fallback"}:
        raise ValueError("没有可核验的现有运行版本，不能推断生产别名。")
    source_root = latent_api._run_folder(source["source_run_id"])
    artifacts = [_artifact(expert_replay._report_path(source_root)), _artifact(source_root / "config/study.json")]
    production = {
        "schema": lifecycle.SCHEMA, "run_id": source.get("study_run_id") or source["run_id"],
        "label": source["label"], "kind": "expert_hybrid_tuned_fallback" if source.get("production_source") == "tuned_hybrid" else "expert",
        "model_ref": source["model_id"], "policy_version": lifecycle.POLICY,
        "evidence_level": "legacy_operational", "legacy_release": source,
        "source_expert": {"source_run_id": source["source_run_id"], "model_version": source.get("model_version"), "artifacts": artifacts},
        "coverage": {"start": source.get("analysis_start"), "end": source.get("as_of")},
        "artifacts": artifacts,
    }
    research = None
    saved = production_backtest._current_rehearsal(registry)
    if saved:
        archive = production_backtest._pinned(saved["model_id"], registry)
        report = archive.report
        research = {
            "schema": lifecycle.SCHEMA, "run_id": saved["round_id"], "label": saved["label"], "kind": "expert_full_rag",
            "model_ref": saved["model_id"], "policy_version": lifecycle.POLICY, "evidence_level": "legacy_research",
            "coverage": {key: saved[key] for key in ("start", "end")},
            "source_expert": {"source_run_id": report["candidate"]["source_run_id"], "model_version": report["frozen_selection_sha256"]},
            "artifacts": [_artifact(archive.folder / "reports/expert_full_rag_confirmation.json")],
        }
    return lifecycle.migrate(production, research_best=research, backup_dir=ARTIFACT_ROOT / "lifecycle_backups",
                             apply=apply, registry=registry)


def main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "migrate", "register-round"))
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--round-id")
    args = parser.parse_args()
    result = (migrate(apply=args.apply) if args.command == "migrate"
              else register_round(args.round_id) if args.command == "register-round" else context())
    print(json.dumps(result, ensure_ascii=False, default=str))


def _version_clocks(package_id: str, manifest: dict) -> dict:
    """Bind all dates to the selected package. Do not substitute another channel or today's market."""
    from . import expert_joint_evolution, production_backtest_run

    source = manifest.get("source_expert") or {}
    legacy = manifest.get("legacy_release") or {}
    versions = legacy.get("model_versions") or []
    fits = [row["training_max_label_date"] for row in versions if row.get("training_max_label_date")]
    clocks = {"model_fit_end": source.get("fit_end") or max(fits, default=legacy.get("fit_end")),
              "archive_end": legacy.get("as_of"), "score_end": legacy.get("as_of")}
    if tree := (manifest.get("candidate_receipt") or {}).get("rotation_expert"):
        clocks.update(rotation=manifest["execution"]["rotation"], multimodal_fit_end=tree["max_label_end"])
    try:
        if legacy:
            if legacy.get("status") == "production_fallback" and legacy.get("as_of"):
                clocks["replay_end"] = expert_joint_evolution.latest_evidence_day(legacy)
        elif manifest.get("kind") == "expert_full_rag":
            verified = _verified_archive(manifest)
            archive = verified.metadata
            if not archive or archive.get("round_id") != manifest.get("run_id"):
                raise ValueError("策略包未关联到同一轮次的回放。")
            config = production_backtest_run.archive_configuration(verified)
            clocks.update(backtest_model_id=archive["model_id"], score_end=config["end"],
                          replay_end=config["end"], archive_end=archive["end"], label=archive["label"])
            coverage = config.get("coverage") or {}
            if reason := coverage.get("reason") or coverage.get("message"):
                clocks["coverage_reason"] = (f"{coverage['next_session']} 起待续接。"
                                             if coverage.get("next_session") else "") + reason
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error, latent_api.RouteError) as error:
        LOG.warning("Replay coverage unavailable for %s: %s", package_id, error)
        clocks["coverage_reason"] = f"可回测日期待核验。{error}"
    return clocks


def _account_clocks(model: dict) -> dict:
    """Use only this exact edition's verified daily account and score receipt for live dates."""
    from . import daily_report

    result = {"account_end": None}
    try:
        latest = next((entry for entry in daily_report._catalog() if not entry.get("preview")), None)
        if not latest:
            return result
        report = daily_report._load(latest)
        account = report["accounts"]["production"]
        if (account["status"] != "ready" or account["as_of"] != report["date"]
                or (account["package_id"], account["lifecycle_revision"], account["model_id"]) != (
                    model["package_id"], model["revision"], model["backtest_model_id"])):
            return result
        result["account_end"] = account["as_of"]
        proof = report.get("review", {}).get("production", {}).get("evidence") or {}
        if (model["manifest"].get("legacy_release") and proof.get("date") == account["as_of"]
                and proof.get("ledger_run_id") == account["ledger_run_id"] and proof.get("sha256")
                and (model.get("replay_end") or "") >= account["as_of"] > (model.get("score_end") or "")):
            result["score_end"] = account["as_of"]
    except _PREFLIGHT_ERRORS as error:
        LOG.warning("Cannot verify published close clocks for %s: %s", model["package_id"], error)
        result["account_warning"] = "生产账户或评分日期待核验。"
    return result


def _search_status(development: dict, manual_ids: list[str]) -> dict:
    """Project frozen development trial identities, not their historical performance."""
    queue = {key: {"package_id": key, "state": "pending"} for key in manual_ids}
    for item in development.get("manual_candidates", []):
        if item.get("reason"):
            key = item["package_id"]
            queue[key] = {"package_id": key, "state": "rejected", "reason": item["reason"]}
    rows = [(row.get("manual_package_id"), (row.get("mode", entry["mode"]), stable_hash(row["params"])))
            for entry in development.get("candidates", []) for row in entry.get("trials", [])]
    seen = {identity for key, identity in rows if not key}
    for key, identity in rows:
        if key:
            queue[key] = {"package_id": key, "state": "duplicate" if identity in seen else "replayed"}
            seen.add(identity)
    summary = development.get("search_summary")
    if not summary and rows:
        summary = {"total_trials": len(rows), "unique_trials": len(seen)}
    return {"manual_queue": list(queue.values()), "search_summary": summary}


def _confirmation(round_state: dict, training: dict, production: dict | None = None, *,
                  manual_ids: list[str] | None = None) -> dict:
    """Describe the frozen pair and pending training separately, without touching forward results."""
    from . import expert_full_rag_confirmation, expert_full_rag_round

    result = {key: round_state.get(key) for key in (
        "round_id", "status", "first_session", "through", "next_session", "confirmation_sessions",
        "observed_sessions", "selected", "search_summary", "calendar_warning", "missed_session", "reason",
    )}
    release = round_state.get("release") or {}
    if release:
        result["release"] = {key: release.get(key) for key in (
            "reason", "blockers", "comparison", "publication_id", "revision", "preflight",
            "recovered", "superseded", "duplicate_of")}
        result["release"]["state"] = release.get("state") or release.get("decision")
    if result["first_session"] and result["confirmation_sessions"] and result["status"] not in {"completed", "invalidated"}:
        result["calendar_warning"] = expert_full_rag_confirmation.calendar_warning(round_state)
    development = {}
    if result["round_id"]:
        try:
            record = expert_full_rag_round.load(result["round_id"])
            development = record.get("development", {})
            result["selection_policy"] = record.get("selection_policy")
            result["quality"] = development.get("quality")
            incumbent = record["incumbent"]
            result["incumbent_id"] = incumbent.get("strategy_package_id") or incumbent["model_id"]
            result["incumbent_revision"] = incumbent.get("strategy_revision")
            if production and incumbent.get("strategy_package_id") and (
                    result["status"] != "completed" or release.get("state") in {"preflight_pending", "promotion_disabled"}):
                result["incumbent_changed"] = (result["incumbent_id"], result["incumbent_revision"]) != (
                    production["package_id"], production["revision"])
            pair = {f"{key}_run_id": record[key]["source_run_id"] for key in ("standard", "trend")}
            result["source_pair"] = pair
            if (training.get("state") == "completed" and training.get("source_pair")
                    and training["source_pair"] != pair and (result["status"] in {"waiting", "collecting", "blocked"}
                    or release.get("state") in {"preflight_pending", "promotion_disabled"})):
                result["queued_source_pair"] = training["source_pair"]
        except (OSError, ValueError, KeyError, TypeError, latent_api.RouteError) as error:
            result["source_warning"] = f"本轮冻结来源待核验。{error}"
    try:
        trial_status = _search_status(development, manual_ids or [])
    except (KeyError, ValueError, TypeError) as error:
        result["source_warning"] = f"本轮手动参数与搜索明细待核验。{error}"
        trial_status = {"manual_queue": [], "search_summary": None}
    result["manual_queue"] = trial_status["manual_queue"]
    result["search_summary"] = trial_status["search_summary"] or result["search_summary"]
    return result


def context() -> dict:
    """Read one model identity and distinct data clocks for all workbench pages."""
    from . import expert_joint_evolution, training_snapshot, expert_retraining, direct_release, daily_report
    from .cli import _market

    result = lifecycle.context()
    production = result.get("production")
    state = expert_joint_evolution._state()
    direct_enabled = direct_release.enabled()
    round_state = state.get("rag_round") or {}
    result["automation"] = {key: state.get(key) is True for key in
                            ("enabled", "training_enabled", "rag_round_enabled", "promotion_enabled")}
    building = state.get("rag_build") or {}
    build_status = (latent_api._read(latent_api._run_folder(building["round_id"]) / "status.json")
                    if building.get("round_id") else {})
    result["optimization"] = {
        "state": state.get("state"), "message": build_status.get("message") or state.get("message"),
        "round_id": building.get("round_id") or round_state.get("round_id"),
        "progress": build_status.get("progress"),
    }
    if state.get("attempts"):
        result["optimization"].update(attempts=state["attempts"], max_attempts=expert_joint_evolution.MAX_ATTEMPTS,
                                      retry_at=state.get("retry_at"))
    if state.get("queue"):
        result["optimization"]["queue"] = list(state["queue"])
    training = expert_retraining.status()
    snapshot = None
    if training.get("snapshot_id"):
        try:
            snapshot = training_snapshot.load(training["snapshot_id"], verify=False)
        except (OSError, ValueError, KeyError, TypeError) as error:
            training["snapshot_warning"] = f"本轮训练快照待核验。{error}"
    result["training"] = {
        **training, "market_date": _market()["latest_date"],
        "snapshot_date": snapshot.get("identity", {}).get("end") if snapshot else None,
        "label_maturity_date": snapshot.get("identity", {}).get("mature_label_signal_end") if snapshot else None,
        "enabled": state.get("training_enabled", False),
    }
    confirmation = _confirmation(round_state, training, production, manual_ids=result.pop("manual_package_ids", []))
    result["confirmation"] = confirmation
    if direct_enabled:
        # Confirmation metadata still describes an archived experiment, never a live scheduling gate.
        confirmation.pop("queued_source_pair", None)
        confirmation["observation_only"] = True
    if queued := confirmation.get("queued_source_pair"):
        result["optimization"].setdefault("queue", []).insert(0, {
            "round_id": queued.get("standard_run_id"), "source_pair": queued, "status": "queued",
            "through": training.get("completed_through"), "reason": "等待封存候选结束后使用最新完整训练对。"})
    result["policy"] = {
        **result.get("policy", {}), **expert_joint_evolution.promotion_policy(state),
        "id": lifecycle.POLICY, "minimum_gain": 0, "cost": "double",
        "confirmation_sessions": round_state.get("confirmation_sessions"),
        "calendar_warning": confirmation.get("calendar_warning"),
        "status": round_state.get("status"), "reason": round_state.get("reason") or "同口径独立证据核验后，净收益严格提高才替换。",
    }
    if policy := confirmation.get("selection_policy"):
        result["policy"].update(id=policy["version"], version=policy["version"],
                                minimum_gain=policy["gates"]["min_edge"], min_gain=policy["gates"]["min_edge"],
                                gates=policy["gates"], weights=policy["weights"],
                                reason=round_state.get("reason") or "完整核验独立确认、压力成本、相对风险及生产交接优势。")
    result["candidate_replay"] = state.get("candidate_replay")
    pending = result["candidate_replay"] or {}
    clocks = {}
    for model in (production, result.get("research_best")):
        if model:
            package_id = model["package_id"]
            if package_id not in clocks:
                clocks[package_id] = _version_clocks(package_id, model["manifest"])
            model.update(clocks[package_id])
    if production and production.get("revision"):
        production.update(_account_clocks(production))
    if pending.get("package_id") and round_state.get("round_id", pending["round_id"]) != pending["round_id"]:
        result["policy"]["reason"] += " 候选回放与当前确认轮不一致，等待重新核验。"
    elif pending.get("package_id"):
        candidate = lifecycle.package(pending["package_id"])
        if candidate["manifest"]["run_id"] != pending["round_id"]:
            raise ValueError("本轮候选与冻结策略包不一致。")
        if candidate["package_id"] not in clocks:
            clocks[candidate["package_id"]] = _version_clocks(candidate["package_id"], candidate["manifest"])
        receipt = candidate["manifest"].get("candidate_receipt") or {}
        result["latest_candidate"] = {"package_id": candidate["package_id"], "model_id": pending.get("model_id"),
            "mode": receipt.get("mode"), "params": receipt.get("params"), "source_run_id": receipt.get("source_run_id"),
            "round_id": pending["round_id"], "label": candidate["manifest"]["label"],
            **clocks[candidate["package_id"]],
            "status": "production" if production and production["package_id"] == candidate["package_id"] else "candidate",
            "selection": "pinned", "reason": (pending.get("decision") or {}).get("reason") or pending.get("reason")}
    if pending.get("status") in {"pending", "blocked"}:
        result["policy"]["reason"] += f" 新候选回放等待恢复：{pending.get('reason', '')}"
    if direct_enabled:
        catalog = daily_report._catalog()
        latest_report = daily_report._load_core(catalog[0]) if catalog else {}
        direct = direct_release.context(history=True, report=latest_report)
        result["direct"] = direct
        if not building and state.get("state") in {"confirming", "waiting_confirmation", "waiting_publication", "decided", "idle"}:
            result["optimization"].update(round_id=direct["round_id"], message=direct["reason"],
                                          state={"active": "decided", "blocked": "rag_blocked"}.get(
                                              direct["state"], "waiting_publication"))
        result["policy"] = {
            **expert_joint_evolution.promotion_policy(state), "id": direct["policy"], "version": direct["policy"],
            "status": direct["state"], "reason": direct["reason"], "cost": "double",
            "required_checks": [k for k in lifecycle.CHECKS if k != "independent_oos"],
            "confirmation_sessions": 0,
        }
    return result


if __name__ == "__main__":
    main()
