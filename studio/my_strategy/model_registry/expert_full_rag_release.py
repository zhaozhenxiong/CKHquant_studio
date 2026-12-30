"""Register the full-pool Expert RAG comparison and enforce its return decision."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from math import isfinite
from pathlib import Path

from my_strategy.core.run_context import stable_hash

from .registry import ModelRegistry, default_registry
from .schema import ModelEntry


KIND = "expert_full_rag"
COMPARISON_COST = "double"
CONFIRMATION_REPORT = "reports/expert_full_rag_confirmation.json"
CONFIRMATION_FOLD = "confirmation"
CONFIRMATION_SCHEMA = "khquant_expert_full_rag_confirmation_v1"
_POLICY_FIELDS = ("top_n", "rebalance_days", "max_weight", "max_industry_weight")
_SOURCE_FIELDS = ("source_sha256", "source_config_sha256", "scores_sha256", "max_fit_end")
_CHECKS = ("cash_verified", "equity_verified", "next_session_verified")
WEIGHT_POLICY = "fixed_68_32_zero_control_v2"


def paired_weight_valid(candidate: dict, policy: dict | None) -> bool:
    """Old seals retain fixed 68/32. New seals require an explicit policy and allowed ratio."""
    from my_strategy.research_workbench import expert_promotion_policy as risk

    knn = candidate["params"]["knn_weight_pct"]
    if type(knn) is not int or not candidate_weight_valid(candidate):
        return False
    if policy is None:
        return knn == 68 and candidate.get("weight_policy") != risk.VERSION
    return (policy.get("version") == risk.VERSION and policy.get("knn_weights") == list(risk.KNN_CHOICES)
            and candidate.get("weight_policy") == risk.VERSION and knn in risk.KNN_CHOICES)


def candidate_weight_valid(candidate: dict) -> bool:
    """Zero is eligible only under the policy sealed by the new paired round."""
    weight = candidate["params"]["rag_weight_pct"]
    if type(weight) is not int:
        return False
    from my_strategy.research_workbench import expert_promotion_policy as risk
    if candidate.get("weight_policy") in (WEIGHT_POLICY, risk.VERSION):
        return weight == 0 or 5 <= weight <= 30
    return "weight_policy" not in candidate and 0 < weight < 100


def compare_returns(report: dict) -> dict:
    from my_strategy.research_workbench import expert_full_rag_study as study

    identity = report["search_identity"]
    holdout = identity["windows"][study.HOLDOUT]
    if (report.get("schema") != study.SCHEMA or report.get("search_kind") != "joint"
            or identity.get("mode") != "standard" or identity.get("search_kind") != "joint"
            or report.get("evaluation_window") != {key: holdout[key] for key in ("start", "end", "sessions")}
            or report["baseline"]["params"] != study.BASELINE or report["selected"]["params"]["rag_weight_pct"] <= 0):
        raise ValueError("全池策略晋升仅接受预选的普通版 RAG 联合优化及同池留出基线。")
    sessions = holdout["sessions"]
    returns = []
    for name in ("baseline", "selected"):
        fold = report[name]["historical_confirmation"][COMPARISON_COST]["folds"][study.HOLDOUT]
        value = fold["total_return"]
        if (type(sessions) is not int or sessions <= 0 or fold["sessions"] != sessions or not isfinite(value)
                or not all(fold["verification"].get(key) is True
                           for key in ("cash_verified", "equity_verified", "next_session_verified"))):
            raise ValueError("留出期净收益缺少同口径成交与对账证据。")
        returns.append(float(value))
    baseline, candidate = returns
    comparison = {"baseline_net_return": baseline, "candidate_net_return": candidate,
                  "net_return_improvement": candidate - baseline, "better_comparable_net_return": candidate > baseline}
    if report["holdout"][COMPARISON_COST] != comparison:
        raise ValueError("报告中的双倍成本收益比较无法复算。")
    return comparison | {"basis": "higher_comparable_net_return", "cost": COMPARISON_COST,
                         "start": holdout["start"], "end": holdout["end"], "sessions": sessions}



def _prospective_returns(report: dict) -> dict:
    dates = report["dates"]
    parsed = [date.fromisoformat(day) for day in dates]
    if (report["schema"] != CONFIRMATION_SCHEMA or report["mode"] != "prospective"
            or len(parsed) < 2 or dates != [d.isoformat() for d in sorted(set(parsed))]
            or dates[0] <= report["locked_at"][:10]):
        raise ValueError("生产升级需要冻结版本后独立记录的连续确认窗口。")
    if not paired_weight_valid(report["candidate"], report.get("selection_policy")):
        raise ValueError("候选专家及 RAG 权重不符合已封存的选择规则。")
    returns = {}
    upgraded = "selection_policy" in report
    for lane in ("baseline", "selected"):
        for cost in (("normal", COMPARISON_COST, "stress") if upgraded else ("normal", COMPARISON_COST)):
            fold = report[lane][cost]
            value = fold["total_return"]
            if (not isfinite(value) or fold["sessions"] != len(dates)
                    or not all(fold["verification"].get(key) is True for key in _CHECKS)):
                raise ValueError("确认期净收益缺少同口径成交与对账证据。")
            returns[(lane, cost)] = float(value)
    baseline = returns[("baseline", COMPARISON_COST)]
    candidate = returns[("selected", COMPARISON_COST)]
    from my_strategy.research_workbench import expert_promotion_policy as risk
    return {
        **({"promotion_gate": risk.assess(report)} if upgraded else {}),
        "baseline_net_return": baseline, "candidate_net_return": candidate,
        "net_return_improvement": candidate - baseline, "better_comparable_net_return": candidate > baseline,
        "basis": "higher_comparable_net_return", "cost": COMPARISON_COST, "start": dates[0],
        "end": dates[-1], "sessions": len(dates), "independent_forward_evidence": True,
    }


def _prospective_checked(run_id: str) -> tuple[Path, dict, dict, str]:
    from my_strategy.research_workbench import expert_full_rag_confirmation as confirmation, expert_replay, latent_api

    path = expert_replay._file(latent_api._run_folder(run_id), CONFIRMATION_REPORT)
    verified = confirmation.verified_report(run_id)
    if verified["run_id"] != run_id or verified != latent_api._read(path):
        raise ValueError("已对账的前瞻报告与归档运行不一致。")
    return path, verified, _prospective_returns(verified), expert_replay._sha(path)

def _checked(run_id: str) -> tuple[Path, dict, dict, str]:
    from my_strategy.research_workbench import expert_full_rag_study as study, expert_replay, latent_api

    root = latent_api._run_folder(run_id)
    report_path = expert_replay._file(root, study.REPORT)
    report = latent_api._read(report_path)
    status = latent_api._read(root / "status.json")
    selection_path = expert_replay._file(root, study.SELECTION)
    selection = latent_api._read(selection_path)
    if (report["run"]["run_id"] != run_id or status.get("status") != "completed" or selection.get("run_id") != run_id
            or selection.get("identity_sha256") != stable_hash(report["search_identity"])
            or selection["selected"]["params"] != report["selected"]["params"]
            or report["selection_sha256"] != expert_replay._sha(selection_path)):
        raise ValueError("全池 RAG 优化结果与留出比较前封存的参数不一致。")
    study._verify_artifacts(root, report["artifacts"])
    return report_path, report, compare_returns(report), expert_replay._sha(report_path)


def register(run_id: str, registry: ModelRegistry | None = None) -> ModelEntry:
    registry = registry or default_registry()
    path, report, comparison, digest = _checked(run_id)
    name = f"expert-full-rag:{run_id}"
    if previous := registry.find_by_name(KIND, name):
        if previous.params.get("comparison_sha256") != digest:
            raise ValueError("登记后的全池 RAG 比较报告已发生变化。")
        return previous
    identity = report["search_identity"]
    return registry.register(
        name=name, kind=KIND, stage="candidate", run_id=run_id, model_path=path.parent.parent / "config",
        report_path=path, metrics=comparison,
        data_range={"scope": identity["scope"], "start": comparison["start"], "end": comparison["end"]},
        feature_columns=["knn_rank", "multimodal_rank", "rag_q50"],
        params={"comparison_sha256": digest, "source_run_id": report["source_run_id"],
                "rag_panel_run_id": report["rag_panel_run_id"], "selection": report["selected"]["params"]},
    )


def is_prospective(entry: ModelEntry) -> bool:
    return entry.params.get("confirmation_schema") == CONFIRMATION_SCHEMA


def verify_release(entry: ModelEntry) -> dict:
    path, report, comparison, digest = (_prospective_checked(entry.run_id) if is_prospective(entry)
                                        else _checked(entry.run_id))
    selector = report["candidate"] if is_prospective(entry) else report["selected"]
    if (entry.kind != KIND or Path(entry.report_path).resolve() != path.resolve()
            or entry.params.get("comparison_sha256") != digest
            or entry.params.get("selection") != selector["params"]
            or not comparison["better_comparable_net_return"]):
        raise ValueError("全池 RAG 候选的同池双倍成本净收益未超过基线，或登记证据不一致。")
    if is_prospective(entry):
        version = _version(report)
        if (entry.params.get("model_version") != version
                or entry.params.get("previous_incumbent") != report["incumbent"]
                or entry.params.get("candidate") != selector):
            raise ValueError("前瞻赢家与生产登记版本、前任或候选参数不一致。")
    return comparison


def _version(report: dict) -> str:
    return stable_hash({
        "selection": report["frozen_selection_sha256"],
        "candidate": report["candidate"],
    })


def _full_rag_incumbent(entry: ModelEntry) -> dict:
    if not is_prospective(entry):
        raise ValueError("现任全池 RAG 缺少可复用的前瞻评分版本。")
    candidate = entry.params["candidate"]
    if any(field not in candidate for field in _SOURCE_FIELDS):
        # Initial rounds stored the same source hashes in the sealed mode receipt.
        from my_strategy.research_workbench import expert_full_rag_round

        record = expert_full_rag_round.load(entry.run_id)
        if record["selected"] != candidate:
            raise ValueError("线上候选的专家来源与封存原件不同。")
        source = expert_full_rag_round.selected_source(record)
    else:
        source = candidate
    rag = candidate["params"]["rag_weight_pct"]
    return {
        "kind": KIND, "model_id": entry.model_id, "model_version": entry.params["model_version"],
        "release_id": f"full-rag-{entry.model_id}", "run_id": entry.run_id,
        "source_run_id": candidate["source_run_id"], "rag_panel_run_id": candidate["rag_panel_run_id"],
        "mode": candidate["mode"], "params": candidate["params"],
        **{field: source[field] for field in _SOURCE_FIELDS},
        **{k: candidate[k] for k in ("rotation", "rotation_expert", "rotation_history", "portfolio") if k in candidate},
        "label": f"P7 四批容差 2 点 · RAG {rag}%" if "rotation" in candidate else f"RAG · 全量融合（{rag}%）",
    }


def _native_incumbent(registry: ModelRegistry) -> dict:
    from . import expert_fallback, expert_release, expert_tuned_fallback

    if expert_release.chart_release(registry)["status"] == "approved":
        raise ValueError("当前使用正式专家版，自动进化只比较专家生产回退。")
    base = expert_fallback.active_hybrid_fallback()
    if base is None:
        raise ValueError("当前混合生产回退缺少可比较的冻结评分。")
    tuned = expert_tuned_fallback.current(base, registry)
    active = tuned or base
    portfolio = active["portfolio"]
    knn = active["blend_policy"]["knn_weight_pct"] if tuned else 60
    return {
        "kind": expert_tuned_fallback.KIND if tuned else "expert_hybrid_fallback",
        "model_id": active["model_id"],
        "model_version": active.get("model_version") or active["fallback_manifest_sha256"],
        "release_id": active["release_id"], "source_run_id": active["source_run_id"],
        "mode": "standard", "portfolio": portfolio, "params": {"knn_weight_pct": knn, "rag_weight_pct": 0,
                                      **{key: portfolio[key] for key in _POLICY_FIELDS}},
        "label": active["label"],
    }


def current_incumbent(registry: ModelRegistry | None = None) -> dict:
    """Resolve the actual full-pool production policy for the next paired comparison."""
    registry = registry or default_registry()
    from .strategy_lifecycle import resolve

    if current := resolve("production", registry):
        return _unified_incumbent(current)
    if entry := registry.champion(KIND):
        verify_release(entry)
        return _full_rag_incumbent(entry)
    return _native_incumbent(registry)


def _unified_incumbent(current: dict) -> dict:
    """Bind a new comparison to the frozen package, never a moving legacy pointer."""
    from . import expert_tuned_fallback

    manifest = current["manifest"]
    identity = {"strategy_package_id": current["package_id"], "strategy_revision": current["revision"]}
    if manifest.get("candidate_receipt"):
        candidate = manifest["candidate_receipt"]
        source = manifest.get("source_receipt", candidate)
        if any(not candidate.get(field, source.get(field)) for field in _SOURCE_FIELDS):
            raise ValueError("统一生产 RAG 缺少冻结评分来源摘要或拟合截止日。")
        return {"kind": KIND, "model_id": current["package_id"], "model_version": current["package_id"],
                "release_id": f"strategy-{current['package_id']}", "run_id": manifest["run_id"],
                "source_run_id": candidate["source_run_id"], "rag_panel_run_id": candidate["rag_panel_run_id"],
                "mode": candidate["mode"], "params": candidate["params"], "portfolio": manifest["portfolio"],
                **{k: candidate[k] for k in ("rotation", "rotation_expert", "rotation_history") if k in candidate},
                **{field: candidate.get(field, source.get(field)) for field in _SOURCE_FIELDS},
                "label": current["label"], **identity}
    active = manifest.get("legacy_release", {})
    if active.get("status") != "production_fallback" or not active.get("portfolio"):
        raise ValueError("统一生产策略包缺少可比较的冻结专家或 RAG 评分版本。")
    tuned = active.get("production_source") == "tuned_hybrid"
    portfolio = active["portfolio"]
    knn = active["blend_policy"]["knn_weight_pct"] if tuned else 60
    return {"kind": expert_tuned_fallback.KIND if tuned else "expert_hybrid_fallback",
            "model_id": active["model_id"], "model_version": active.get("model_version") or active["fallback_manifest_sha256"],
            "release_id": active["release_id"], "source_run_id": active["source_run_id"],
            "mode": "standard", "portfolio": portfolio, "params": {"knn_weight_pct": knn, "rag_weight_pct": 0,
            **{key: portfolio[key] for key in _POLICY_FIELDS}}, "label": active["label"], **identity}


def _register_prospective(
    registry: ModelRegistry, run_id: str, path: Path, report: dict, comparison: dict, digest: str,
) -> ModelEntry:
    name = f"expert-full-rag-round:{run_id}"
    selected = report["candidate"]
    params = {
        "confirmation_schema": CONFIRMATION_SCHEMA, "comparison_sha256": digest,
        "model_version": _version(report), "candidate": selected, "selection": selected["params"],
        "previous_incumbent": report["incumbent"],
    }
    if existing := registry.find_by_name(KIND, name):
        if existing.params != params or Path(existing.report_path).resolve() != path.resolve():
            raise ValueError("该轮全池 RAG 已登记，已封存的晋升证据不能替换。")
        return existing
    return registry.register(
        name=name, kind=KIND, run_id=run_id, model_path=path.parent.parent / "config", report_path=path,
        metrics=comparison, feature_columns=["knn_rank", "multimodal_rank", "rag_q50"],
        data_range={"scope": report["scope"], "start": comparison["start"], "end": comparison["end"]},
        params=params,
    )


def _expected(registry: ModelRegistry) -> dict[str, str | None]:
    from . import expert_release, expert_tuned_fallback

    kinds = (KIND, expert_release.KIND, expert_tuned_fallback.KIND)
    return {kind: entry.model_id if (entry := registry.champion(kind)) else None for kind in kinds}


def consider(
    run_id: str, registry: ModelRegistry | None = None, *, enabled: bool | Callable[[], bool] = True,
) -> dict:
    """Register one prospective result and activate it only against the exact frozen incumbent."""
    from my_strategy.research_workbench.latent_api import _submission

    registry = registry or default_registry()
    from .strategy_lifecycle import resolve

    required = {"state": "unified_lifecycle_required", "decision": "unified_lifecycle_required",
                "run_id": run_id, "reason": "完整前瞻比较须绑定统一生产策略包后晋升。"}
    if resolve("production", registry) is not None:
        return required
    path, report, comparison, digest = _prospective_checked(run_id)
    if "selection_policy" in report:
        # Only the unified lifecycle can verify current holdings, actual handover costs and alias revision.
        return required
    with _submission():
        expected = _expected(registry)
        entry = _register_prospective(registry, run_id, path, report, comparison, digest)
        result = {**comparison, "model_id": entry.model_id, "run_id": run_id}
        if expected[KIND] == entry.model_id:
            return result | {"state": "already_active", "decision": "already_active"}
        if current_incumbent(registry) != report["incumbent"]:
            return result | {"state": "incumbent_changed", "decision": "incumbent_changed"}
        if not comparison["better_comparable_net_return"]:
            return result | {"state": "not_replaced", "decision": "not_replaced"}
        if not (enabled() if callable(enabled) else enabled):
            return result | {"state": "promotion_disabled", "decision": "promotion_disabled"}
        if entry.stage == "retired":
            # A completed old round must never undo an operator rollback.
            return result | {"state": "retired", "decision": "retired"}
        if not registry.replace_full_rag_champion(expected, entry.model_id):
            return result | {"state": "incumbent_changed", "decision": "incumbent_changed"}
        return result | {"state": "activated", "decision": "activated"}


def restore_previous(expected_model_id: str, registry: ModelRegistry | None = None) -> dict:
    """Rollback to the verified predecessor linked by the current version."""
    from my_strategy.research_workbench.latent_api import _submission

    registry = registry or default_registry()
    with _submission():
        expected = _expected(registry)
        active = registry.champion(KIND)
        if active is None or active.model_id != expected_model_id or expected[KIND] != expected_model_id:
            raise ValueError("当前生产版本已变化。")
        verify_release(active)
        previous = active.params["previous_incumbent"]
        replacement_id = None
        if previous["kind"] == KIND:
            replacement = next((entry for entry in registry.entries(kind=KIND, stage="retired")
                                if entry.model_id == previous["model_id"]), None)
            if replacement is None or _full_rag_incumbent(replacement) != previous:
                raise ValueError("上一版全池 RAG 已缺少可核验的回退证据。")
            replacement_id = replacement.model_id
        elif _native_incumbent(registry) != previous:
            raise ValueError("已冻结的上一版专家回退与现有可恢复版本不同。")
        if not registry.replace_full_rag_champion(expected, replacement_id):
            raise ValueError("回滚期间生产版本已变化。")
        return {**previous, "state": "restored", "decision": "restored", "retired_model_id": expected_model_id}


def status(registry: ModelRegistry | None = None) -> dict:
    entry = (registry or default_registry()).champion(KIND)
    if entry is None:
        return {"status": "unconfigured"}
    acceptance = verify_release(entry)
    details = _full_rag_incumbent(entry) if is_prospective(entry) else {}
    return {**details, "status": "approved", "kind": KIND, "model_id": entry.model_id, "run_id": entry.run_id,
            "acceptance": acceptance, "parameters": entry.params["selection"]}
