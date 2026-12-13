"""Install better Bayesian policies as operational hybrid replay fallbacks."""

from __future__ import annotations

from datetime import datetime
from math import isfinite
from pathlib import Path
import sqlite3

from my_strategy.core.run_context import stable_hash
from my_strategy.model_registry import expert_fallback, expert_release
from my_strategy.model_registry.registry import ModelRegistry, default_registry


KIND = "expert_hybrid_tuned_fallback"
REPORT = "reports/expert_bayesian_study.json"
COMPARISON = "reports/expert_fallback_comparison.json"
RULE = "higher_compound_double_cost_return_on_matched_historical_windows"
_JOINT_VERSION_FIELDS = ("study_sha256", "trial_id", "search_kind", "blend_policy", "portfolio")


def _base_binding(base: dict) -> dict:
    return {key: base[key] for key in ("release_id", "source_run_id", "fallback_manifest_sha256")}


def _study_path(root: Path) -> tuple[Path, Path]:
    root = expert_release._within(expert_release.ARTIFACT_RUNS_ROOT, root)
    return root, expert_release._within(root, root / REPORT)


def _release(entry, base: dict) -> dict:
    proof = entry.params
    identity = proof["identity"]
    version = stable_hash(identity)
    if identity["base"] != _base_binding(base) or entry.name != version or identity["study_run_id"] != entry.run_id:
        raise ValueError("贝叶斯回退与当前冻结评分来源或登记身份不符。")
    _, report = _study_path(expert_release.ARTIFACT_RUNS_ROOT / entry.run_id)
    if expert_release._sha(report) != identity["evidence"]["study_sha256"]:
        raise ValueError("贝叶斯回退的研究报告摘要已经变化。")
    evidence = identity["evidence"]
    selection = proof["selection"]
    if selection["rule"] != RULE or any(selection.get(key) != value for key, value in evidence.items()):
        raise ValueError("贝叶斯回退的比较记录与策略版本不一致。")
    weights = evidence["blend_policy"]
    label = f"KNN {weights['knn_weight_pct']}% + 多模态 {weights['multimodal_weight_pct']}% · 自动升级生产回退"
    return base | {
        "production_source": "tuned_hybrid", "model_id": entry.model_id,
        "model_version": version, "release_id": f"tuned-hybrid-{entry.model_id}", "label": label,
        "base_release_id": base["release_id"], "portfolio": evidence["portfolio"],
        "blend_policy": weights, "study_run_id": entry.run_id, "selection_evidence": selection,
        "approval_note": "按同口径双倍成本历史收益选用的运行回退。正式前瞻验收独立记录。",
    }


def current(base: dict, registry: ModelRegistry | None = None) -> dict | None:
    """Use the active tuned policy only with the source it was compared against."""
    entry = (registry or default_registry()).champion(KIND)
    if entry and entry.params["identity"]["base"] == _base_binding(base):
        return _release(entry, base)
    return None


def resolve_version(base: dict, version: str, registry: ModelRegistry | None = None) -> dict | None:
    """Resolve a frozen activated policy, including a previously active version."""
    entry = (registry or default_registry()).find_by_name(KIND, version)
    if (entry and entry.stage in {"champion", "retired"}
            and entry.params["identity"]["base"] == _base_binding(base)):
        return _release(entry, base)
    return None


def clear_current(registry: ModelRegistry | None = None) -> None:
    """Retire the automatic policy when an explicit fallback is chosen."""
    registry = registry or default_registry()
    entry = registry.champion(KIND)
    if entry:
        registry.promote(entry.model_id, stage="retired", retire_existing=False)


def restore_previous(expected_release_id: str, registry: ModelRegistry | None = None) -> dict:
    """Restore the linked predecessor only when the expected release is still online."""
    from my_strategy.research_workbench.latent_api import _submission

    registry = registry or default_registry()
    with _submission():
        base = expert_fallback.active_hybrid_fallback()
        if base is None or expert_release.chart_release(registry)["status"] == "approved":
            raise ValueError("当前没有可恢复的混合生产回退。")
        active = current(base, registry)
        if not active or active["release_id"] != expected_release_id:
            raise ValueError("线上版本已改变，请重新读取当前版本。")
        previous_id = active["selection_evidence"]["previous_release_id"]
        if previous_id == base["release_id"]:
            registry.promote(active["model_id"], stage="retired", retire_existing=False)
            previous = base
        else:
            previous_entry = next((
                entry for entry in registry.entries(kind=KIND, stage="retired")
                if f"tuned-hybrid-{entry.model_id}" == previous_id
            ), None)
            if previous_entry is None:
                raise ValueError("上一版本缺少已登记的回放证据。")
            previous = _release(previous_entry, base)
            registry.promote(previous_entry.model_id)
        return {
            "state": "restored", "previous_release_id": expected_release_id,
            "release_id": previous["release_id"], "model_version": previous.get("model_version"),
            "label": previous["label"], "study_run_id": previous.get("study_run_id"),
        }


def _matching_base(base: dict, registry: ModelRegistry) -> dict | None:
    latest = expert_fallback.active_hybrid_fallback()
    if (latest is not None and _base_binding(latest) == _base_binding(base)
            and expert_release.chart_release(registry)["status"] != "approved"):
        return latest
    return None


def _decide(
    root: Path, report: Path, base: dict, active: dict | None, result: dict,
    incumbent: float, registry: ModelRegistry,
) -> dict:
    """Publish one comparison against the incumbent just read under the lock."""
    from my_strategy.research_workbench.expert_joint_evolution import promotion_enabled

    candidate = result["candidate_return"]
    if not isfinite(candidate) or not isfinite(incumbent):
        raise ValueError("候选和线上组合须有有限的同窗扣费收益。")
    evidence = result
    if result.get("search_kind") == "joint":
        # The policy identifier survives later comparisons against a different incumbent.
        evidence = {key: result[key] for key in _JOINT_VERSION_FIELDS}
    identity = {"base": _base_binding(base), "study_run_id": root.name, "evidence": evidence}
    version = stable_hash(identity)
    previous = active or base
    selection = result | {
        "rule": RULE, "study_run_id": root.name, "previous_release_id": previous["release_id"],
        "previous_return": incumbent, "independent_forward_evidence": False,
    }
    if active and active["model_version"] == version:
        return active["selection_evidence"] | {"state": "already_active", "model_version": version}
    if candidate <= incumbent:
        return selection | {"state": "not_replaced", "reason": "同口径双倍成本净收益未严格高于现行回退。"}
    if expert_release._sha(report) != result["study_sha256"]:
        raise ValueError("比较后贝叶斯研究报告已变化。")
    if not promotion_enabled():
        return selection | {"state": "promotion_disabled", "reason": "自动生产升级已关闭。"}

    decision = selection | {"state": "activated", "selected_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    metrics = {"candidate_return": candidate, "previous_return": incumbent}
    entry = registry.find_by_name(KIND, version, stage="retired")
    if entry is not None:
        _release(entry, base)
        return selection | {"state": "retired", "reason": "已回滚版本不能由旧比较再次自动发布。"}
    else:
        entry = registry.register(
            name=version, kind=KIND, run_id=root.name, report_path=report,
            model_path=expert_release.ARTIFACT_RUNS_ROOT / base["source_run_id"] / "models",
            metrics=metrics,
            params={"identity": identity, "selection": decision},
        )
    registry.promote(entry.model_id)
    return decision | {"model_version": version}


def _consider_joint(root: Path, report: Path, base: dict, registry: ModelRegistry) -> dict:
    from my_strategy.research_workbench.expert_bayesian_joint_study import compare
    from my_strategy.research_workbench.latent_api import _submission

    while True:
        incumbent = current(base, registry) or base
        result = compare(root, base, incumbent)
        if (result["search_kind"] != "joint"
                or result["compared_release_id"] != incumbent["release_id"]
                or result["compared_model_version"] != incumbent.get("model_version")):
            raise ValueError("联合比较须绑定刚重算的线上版本。")
        with _submission():
            latest = _matching_base(base, registry)
            if latest is None:
                return {"state": "not_compared", "reason": "比较期间线上评分来源已变化。"}
            active = current(latest, registry)
            # A concurrent upgrade invalidates only the incumbent side of this comparison.
            if (active or latest)["release_id"] != incumbent["release_id"]:
                continue
            return _decide(root, report, latest, active, result, result["baseline_return"], registry)


def consider(study_root: Path, registry: ModelRegistry | None = None) -> dict:
    """Compare the sealed search winner against the current executable fallback."""
    from my_strategy.model_registry.expert_tuned_evidence import evaluate
    from my_strategy.research_workbench.latent_api import _submission

    registry = registry or default_registry()
    from .strategy_lifecycle import resolve

    if resolve("production", registry) is not None:
        return {"state": "queued_for_evaluation", "reason": "统一策略通道已启用，优化结果须经同一比较与晋升入口。"}
    if expert_release.chart_release(registry)["status"] == "approved":
        return {"state": "not_compared", "reason": "当前使用已正式发布的策略。"}
    base = expert_fallback.active_hybrid_fallback()
    if base is None:
        return {"state": "not_compared", "reason": "当前缺少可核验的冻结混合生产回退。"}
    root, report = _study_path(study_root)
    study = expert_release._json(report)
    if study.get("search_kind") == "joint":
        if study.get("production_eligible") is False:
            return {"state": "research_scope", "reason": "自选日期或股票池的结果仅用于本次研究。"}
        return _consider_joint(root, report, base, registry)
    result = evaluate(root, base)

    with _submission():
        latest_base = _matching_base(base, registry)
        if latest_base is None:
            return {"state": "not_compared", "reason": "比较期间线上评分来源已变化。"}
        active = current(latest_base, registry)
        incumbent = result["baseline_return"]
        if active:
            prior = active["selection_evidence"]
            if prior["windows"] != result["windows"] or prior["baseline_return"] != incumbent:
                return {"state": "not_compared", "reason": "候选与现行策略的比较区间或成本基线不同。"}
            incumbent = prior["candidate_return"]
        return _decide(root, report, latest_base, active, result, incumbent, registry)


def record_comparison(study_root: Path) -> dict:
    """Retain the completed optimization even if it cannot be compared."""
    from my_strategy.research_workbench.runner import write_json

    try:
        result = consider(study_root)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        result = {"state": "not_compared", "reason": str(error)}
    write_json(study_root / COMPARISON, result)
    return result
