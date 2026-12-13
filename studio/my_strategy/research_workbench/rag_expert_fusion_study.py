"""Preregister and run historical development for the 120-stock RAG expert fusion."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import re

import pandas as pd

from my_strategy.core.paths import artifact_run_dir
from my_strategy.core.run_context import RunContext, create_run_context, stable_hash
from my_strategy.latent_quant.domestic_runner import _sha
from my_strategy.latent_quant.execution import StudyCostModel
from my_strategy.latent_quant.market_evidence import execution_evidence_identity, load_market_evidence
from my_strategy.latent_quant.runner import COSTS, INITIAL_CASH, _verify_ledger
from . import expert_decision_evidence, rag_expert_fusion as fusion, rag_shadow
from .evidence_build import _lock
from .runner import _write_table, write_json

SCHEMA = "khquant_rag_expert_fusion_development_v1"
REPORT = "rag-expert-fusion-development.json"
SPEC = "rag-expert-fusion-study.json"
STUDY_FILES = ("rag_expert_fusion.py", "rag_expert_fusion_inputs.py", "rag_expert_fusion_risk.py",
               "rag_expert_fusion_study.py", "expert_blend_policy.py", "expert_decision_evidence.py",
               "rag_opt_execution.py", str(Path("..") / "latent_quant" / "execution.py"))


def _spec() -> dict:
    folder = Path(__file__).parent
    return {
        "schema": SCHEMA, "base_expert_release": fusion.BASE_EXPERT_RELEASE,
        "base_expert_version": fusion.BASE_EXPERT_VERSION, "rag_candidate_id": fusion.RAG_VERSION,
        "portfolio": asdict(fusion.PORTFOLIO), "expert_weights": fusion.BLEND.identity(),
        "policies": {name: asdict(policy) for name, policy in fusion.POLICIES.items()},
        "absolute_cost_floor": fusion.DOUBLE_COST_FLOOR, "minimum_rag_coverage": fusion.MIN_RAG_COVERAGE,
        "costs": COSTS, "initial_cash": INITIAL_CASH, "cost_model": asdict(StudyCostModel()),
        "development_cutoff": fusion.DEVELOPMENT_CUTOFF,
        "prior_holdout": {"from": "2026-07-29", "through": "2026-11-20", "state": "sealed"},
        "required_prospective_sessions": 60,
        "historical_weight_timing": "68/32 is the current frozen comparator, selected later; development diagnostic only",
        "method_sha256": {Path(name).name: _sha(folder / name) for name in STUDY_FILES},
    }


def prepare() -> dict:
    """Record the fixed arms and economic gates before opening any replay results."""
    spec = _spec()
    context = create_run_context(task="rag-expert-fusion-development", as_of_date=fusion.DEVELOPMENT_CUTOFF,
                                 config=spec, data_version=stable_hash(spec))
    result = {"state": "registered", "run": context.to_dict(), "spec": spec}
    write_json(context.subdir("config") / SPEC, result)
    return result


def study_folder(run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", run_id):
        raise ValueError("融合运行编号无效。")
    return artifact_run_dir(run_id, create=False)


def _verify_record(folder: Path, run_id: str) -> tuple[RunContext, dict]:
    doc = rag_shadow._read(folder / "config" / SPEC)
    context = RunContext(**doc["run"])
    spec = doc["spec"]
    if (context.run_id != run_id or spec != _spec() or context.config_hash != stable_hash(spec)
            or Path(context.artifact_root).resolve() != folder.resolve()):
        raise ValueError("预登记与当前融合规则、配置或归档路径不相符。请新建研究运行。")
    return context, spec


def _folds(folds: list[dict], sessions: pd.DatetimeIndex) -> list[tuple[str, pd.DatetimeIndex]]:
    if [entry["fold"] for entry in folds] != ["oos_1", "oos_2", "oos_3"]:
        raise ValueError("融合开发验证必须使用三段按时间排序的共同折。")
    windows = []
    for entry in folds:
        start, end = pd.Timestamp(entry["start"]), pd.Timestamp(entry["end"])
        dates = sessions[(sessions >= start) & (sessions <= end)]
        if len(dates) < 2 or dates[0] != start or dates[-1] != end or end > pd.Timestamp(fusion.DEVELOPMENT_CUTOFF):
            raise ValueError("融合开发折越界或缺少经核验的起止交易日。")
        if windows and start <= windows[-1][1][-1]:
            raise ValueError("融合开发折日期重叠。")
        windows.append((entry["fold"], dates))
    if len(sessions) != sum(len(dates) for _, dates in windows):
        raise ValueError("共同开发会话中出现未绑定到预登记折的日期。")
    return windows


def _file(folder: Path, path: Path) -> dict:
    return {"path": path.relative_to(folder).as_posix(), "sha256": _sha(path)}


def _replay(context: RunContext, data, expert, rag, provenance: dict) -> tuple[list[dict], list[dict], dict]:
    scored = fusion.build_scores(data, expert, rag)
    windows = _folds(provenance["folds"], data.sessions)
    evidence = load_market_evidence()
    all_outcomes, files, verification = [], [], {}
    for name, sessions in windows:
        folder = context.subdir("backtests", name)
        audit = scored.loc[scored["date"].isin(sessions)].copy()
        native = {cost: {} for cost in COSTS}
        verification[name] = {}
        for arm in fusion.POLICIES:
            score, exposure, regime = fusion.decision_scores(scored, sessions, arm)
            audit[f"{arm}_score"] = score
            audit[f"{arm}_exposure"] = audit["date"].map(exposure)
            audit[f"{arm}_decision"] = audit["date"].map(regime["decision"])
            verification[name][arm] = {}
            for cost in COSTS:
                outcome = fusion.run_policy(data, scored, sessions, arm, run_id=context.run_id,
                                            cost=cost, market_evidence=evidence)
                verification[name][arm][cost] = {
                    **_verify_ledger(outcome, sessions), "decisions": expert_decision_evidence.reconcile(outcome),
                }
                for table in ("daily", "orders", "trades", "positions", "fusion_daily", "selection_daily",
                              *expert_decision_evidence.TABLES):
                    target = folder / f"{arm}-{cost}-{table}.parquet"
                    _write_table(target, outcome[table])
                    files.append(_file(context.run_dir(), target))
                native[cost][arm] = {key: outcome[key] for key in ("daily", "orders", "trades", "positions", "metrics",
                                                                   "selection_daily", "fusion_daily")}
        path = context.subdir("data_snapshots") / f"{name}-fusion-scores.parquet"
        _write_table(path, audit)
        files.append(_file(context.run_dir(), path))
        all_outcomes.append({"fold": name, "scenarios": native})
    return all_outcomes, files, verification


def run(run_id: str) -> dict:
    from .rag_expert_fusion_inputs import load_development
    from .rag_expert_fusion_risk import accounting_status, compare

    folder = study_folder(run_id)
    path = folder / "reports" / REPORT
    with _lock(folder / "development.lock"):
        context, spec = _verify_record(folder, run_id)
        if path.is_file():
            return load_development_report(run_id)
        data, expert, rag, provenance = load_development()
        if len(data.roster) != 120 or not data.roster.index.is_unique:
            raise ValueError("融合研究需要完整且唯一的锁定 120 股。")
        outcomes, files, execution_proof = _replay(context, data, expert, rag, provenance)
        result = compare(outcomes, seed=context.seed)
        accounting = {
            fold["fold"]: accounting_status(fold, sessions=list(fold["scenarios"]["normal"]["A"]["daily"]["date"]))
            for fold in outcomes
        }
        decision = result["decision"]
        report = {
            **result, "schema": SCHEMA, "run_id": run_id, "run": context.to_dict(), "spec": spec,
            "base_expert_release": fusion.BASE_EXPERT_RELEASE, "base_expert_version": fusion.BASE_EXPERT_VERSION,
            "rag_candidate_id": fusion.RAG_VERSION, "scope": sorted(data.roster.index),
            "development_cutoff": fusion.DEVELOPMENT_CUTOFF, "portfolio": spec["portfolio"],
            "sessions": len(data.sessions), "input_evidence": provenance, "artifacts": files,
            "execution": execution_proof, "market_evidence": execution_evidence_identity(), "accounting": accounting,
            "capture_gate_eligible": decision["state"] == "development_gate_passed",
            "independent_historical_acceptance": False, "prior_holdout_opened": False,
            "historical_weight_timing": spec["historical_weight_timing"], "qualified_forward_sessions": 0,
        }
        context.write_metadata({"config": spec, "decision": decision, "development_report": str(path)})
        write_json(path, report)
        return report


def load_development_report(run_id: str, *, verify_artifacts: bool = True) -> dict:
    folder = study_folder(run_id)
    report = rag_shadow._read(folder / "reports" / REPORT)
    context, spec = _verify_record(folder, run_id)
    if (report.get("schema") != SCHEMA or report.get("run_id") != context.run_id or report.get("spec") != spec
            or report.get("base_expert_release") != fusion.BASE_EXPERT_RELEASE or not report.get("artifacts")):
        raise ValueError("融合开发报告与预登记不符。")
    if verify_artifacts:
        for entry in report["artifacts"]:
            path = (folder / entry["path"]).resolve(strict=True)
            if not path.is_relative_to(folder.resolve()) or _sha(path) != entry["sha256"]:
                raise ValueError("融合开发归档证据摘要不符。")
    return report
