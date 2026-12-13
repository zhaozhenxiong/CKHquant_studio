"""Guard the separate 120-stock fusion release through the SQLite lifecycle."""

from __future__ import annotations

from math import isfinite
from pathlib import Path

from my_strategy.core.paths import artifact_run_dir
from my_strategy.latent_quant.domestic_runner import _sha
from my_strategy.model_registry.registry import ModelRegistry, default_registry
from .schema import ModelEntry


KIND = "rag_expert_fusion_120"
COMPARISON_COST = "double"


def compare_returns(report: dict) -> dict:
    """Select the highest comparable net return above the incumbent."""
    from my_strategy.research_workbench.rag_expert_fusion import POLICIES

    sessions = report["sessions"]
    if type(sessions) is not int or sessions <= 0:
        raise ValueError("融合报告缺少共同回测交易日。")
    baseline = report["baseline"][COMPARISON_COST]
    if baseline["sessions"] != sessions or not isfinite(baseline["net_return"]):
        raise ValueError("基线净收益缺少同口径账本。")
    candidates = report["development"]
    if not candidates or not set(candidates).issubset(set(POLICIES) - {"A"}):
        raise ValueError("融合报告缺少有效的策略对照。")
    returns = {}
    for name, metrics in candidates.items():
        candidate = metrics["costs"][COMPARISON_COST]
        if candidate["sessions"] != sessions or not isfinite(candidate["net_return"]):
            raise ValueError("候选净收益缺少同口径账本。")
        returns[name] = candidate["net_return"]
    best = min(returns, key=lambda name: (-returns[name], name))
    difference = returns[best] - baseline["net_return"]
    return {"basis": "higher_comparable_net_return", "cost": COMPARISON_COST, "sessions": sessions,
            "winner": best if difference > 0 else None, "baseline_net_return": baseline["net_return"],
            "candidate_net_return": returns[best], "net_return_improvement": difference}


def register_development(run_id: str, registry: ModelRegistry | None = None) -> ModelEntry:
    from my_strategy.research_workbench import rag_expert_fusion_study as study

    registry = registry or default_registry()
    report = study.load_development_report(run_id)
    report_path = artifact_run_dir(run_id, create=False) / "reports" / study.REPORT
    digest = _sha(report_path)
    name = f"rag-expert-fusion:{run_id}"
    entry = registry.find_by_name(KIND, name)
    if entry is not None:
        if entry.params.get("development_report_sha256") != digest:
            raise ValueError("融合模型已登记的开发报告摘要发生变化。")
        return entry
    return registry.register(
        name=name, kind=KIND, stage="candidate", run_id=run_id, model_path=report_path.parent.parent / "config",
        report_path=report_path, metrics=report["decision"],
        data_range={"scope_count": len(report["scope"]), "development_cutoff": report["development_cutoff"]},
        params={"development_report_sha256": digest, "base_expert_release": report["base_expert_release"],
                "base_expert_version": report["base_expert_version"], "rag_candidate_id": report["rag_candidate_id"]},
    )


def verify_release(entry: ModelEntry, *, root: Path | None = None) -> dict:
    """Verify the bound comparison and the exact model configured for daily signals."""
    from my_strategy.research_workbench import rag_expert_fusion_live as live, rag_expert_fusion_study as study

    folder = study.study_folder(entry.run_id)
    path = folder / "reports" / study.REPORT
    digest = _sha(path)
    report = study.load_development_report(entry.run_id, verify_artifacts=False)
    if entry.params.get("development_report_sha256") != digest or len(set(report["scope"])) != 120:
        raise ValueError("融合候选与登记的 120 股比较证据不符。")
    comparison = compare_returns(report)
    if comparison["winner"] is None:
        raise ValueError("融合候选的同口径净收益未超过基线。")
    locked = live._lock_record(root or live.root_path())
    if (locked["development_run_id"] != entry.run_id or locked["development_sha256"] != digest
            or sorted(locked["scope"]) != sorted(report["scope"]) or locked["winner"] != comparison["winner"]):
        raise ValueError("融合交易日计划与净收益领先的候选不一致。")
    return {**comparison, "development_run_id": entry.run_id, "sha256": digest,
            "first_session": locked["first_session"], "lock_sha256": locked["sha256"]}


def publish(run_id: str, registry: ModelRegistry | None = None) -> dict:
    from my_strategy.research_workbench import rag_expert_fusion_live as live

    registry = registry or default_registry()
    from .strategy_lifecycle import resolve

    if resolve("production", registry) is not None:
        raise ValueError("统一策略通道已启用；旧 120 股入口只保留封存研究，不再另行发布。")
    entry = register_development(run_id, registry)
    live.lock(Path(entry.report_path))
    proof = verify_release(entry)
    promoted = registry.promote(entry.model_id)
    return {"status": "approved", "model_id": promoted.model_id, "run_id": promoted.run_id,
            "scope_count": 120, "acceptance": proof}


def rollback(registry: ModelRegistry | None = None) -> dict:
    from .expert_release import current_strategy

    registry = registry or default_registry()
    previous = registry.champion(KIND)
    if previous is not None:
        registry.promote(previous.model_id, stage="retired")
    return {"status": "fallback", "retired": previous.model_id if previous else None,
            "fallback_release": current_strategy(registry).get("release_id")}


def signal(day: str | None = None, registry: ModelRegistry | None = None) -> dict:
    """Serve the approved 120-stock entry independently of the full-pool model."""
    from my_strategy.research_workbench import rag_expert_fusion_live as live

    champion = (registry or default_registry()).champion(KIND)
    if champion is None:
        return {"status": "unavailable", "official": False, "reason": "当前没有正式融合策略。"}
    approval = verify_release(champion)
    day_record = live.signal(day)
    ready = day_record.get("status") == "ready"
    if ready and (day_record.get("winner") != approval["winner"]
                  or day_record.get("lock_sha256") != approval["lock_sha256"]):
        raise ValueError("融合信号与正式发布的锁定版本不一致。")
    if not ready and day is None and (day_record.get("as_of") or "") < approval["first_session"]:
        day_record = {**day_record, "status": "waiting", "reason": "等待首个融合交易日的已核验盘后信号。"}
    return {**day_record, "official": ready, "strategy_approved": True, "model_id": champion.model_id,
            "first_session": approval["first_session"]}


def status(registry: ModelRegistry | None = None) -> dict:
    from my_strategy.research_workbench import rag_expert_fusion as fusion, rag_expert_fusion_live as live
    from my_strategy.research_workbench import rag_expert_fusion_study as study

    registry = registry or default_registry()
    report = {"status": "unconfigured", "scope_count": 120, "official": False,
              "base_expert_release": fusion.BASE_EXPERT_RELEASE, "rag_candidate_id": fusion.RAG_VERSION,
              "required_sessions": 60, "qualified_forward_sessions": 0, "active_fusion": None}
    entries = registry.entries(kind=KIND)
    champion = registry.champion(KIND)
    current = champion or (entries[0] if entries else None)
    if current:
        comparison = (verify_release(champion) if champion else
                      compare_returns(study.load_development_report(current.run_id, verify_artifacts=False)))
        if champion:
            report.update(status="approved", official=True, active_fusion=champion.model_id, acceptance=comparison)
        else:
            state = "ready_for_promotion" if comparison["winner"] else "research_only"
            report["status"] = "fallback" if current.stage == "retired" else state
        report.update(decision=current.metrics, promotion=comparison,
                      development_run_id=current.run_id, model_id=current.model_id)
    report["forward"] = live.status()
    if current and report["forward"].get("development_run_id") == current.run_id:
        report["qualified_forward_sessions"] = report["forward"].get("prospective_sessions", 0)
    return report
