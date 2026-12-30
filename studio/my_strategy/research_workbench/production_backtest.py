"""Resolve the default strategy and display verified frozen RAG ledgers."""

from dataclasses import dataclass
from pathlib import Path
import re
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from my_strategy.core.run_context import stable_hash
from my_strategy.model_registry import expert_full_rag_release as full_release, rag_expert_fusion_release as fusion_release
from my_strategy.model_registry.expert_release import current_strategy
from my_strategy.model_registry.registry import ModelRegistry, default_registry
from my_strategy.model_registry.schema import ModelEntry

from . import expert_full_rag_confirmation as confirmation, expert_full_rag_study as full_study
from . import expert_joint_evolution, expert_replay, latent_api, rag_expert_fusion_study as fusion_study
from .rag_expert_fusion_risk import _ledger, _summary


_KINDS = (full_release.KIND, fusion_release.KIND)
_COSTS = ("normal", "double")
_TABLES = {"daily": "日账本", "orders": "委托", "trades": "成交", "positions": "持仓"}
_LABELS = {"baseline": "68/32 专家基线", "benchmark": "沪深 300"}
_ARCHIVE_URL = "/api/expert/backtest-archive"
_VERIFY_ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError, latent_api.RouteError)


@dataclass(frozen=True)
class Archive:
    folder: Path
    metadata: dict
    report: dict
    full: bool

    def ledger_path(self, cost: str, fold: str, arm: str, table: str) -> str:
        if self.full:
            lane = "baseline" if arm == "baseline" else "selected"
            return f"backtests/{fold}/{lane}/{cost}/{table}.parquet"
        lane = "A" if arm == "baseline" else self.metadata["policy_id"]
        return f"backtests/{fold}/{lane}-{cost}-{table}.parquet"

    def expected_metrics(self, arm: str, cost: str) -> dict:
        if self.full:
            lane = "baseline" if arm == "baseline" else "selected"
            fold = (self.report[lane][cost] if self.report.get("schema") == full_release.CONFIRMATION_SCHEMA
                    else self.report[lane]["historical_confirmation"][cost]["folds"][full_study.HOLDOUT])
            return {**fold, "net_return": fold["total_return"]}
        if arm == "baseline":
            return self.report["baseline"][cost]
        return self.report["development"][self.metadata["policy_id"]]["costs"][cost]


def _full_policy(candidate: dict, weight: int) -> dict:
    from .expert_full_rag_round import rotation_options

    if rotation := rotation_options(candidate):
        return {"label": f"P7 四批容差 2 点 · RAG {weight}%", "rotation": rotation}
    internal = candidate.get("params", {}).get("knn_weight_pct", 68)
    if internal != 68:
        return {"label": f"KNN {internal}% + 多模态 {100-internal}% · RAG {weight}%"}
    return {"label": f"RAG · 全量融合（{weight}%）"}


def _archive(entry: ModelEntry) -> Archive:
    is_full = entry.kind == full_release.KIND
    prospective = is_full and full_release.is_prospective(entry)
    extra = {}
    if is_full:
        comparison = full_release.verify_release(entry)
        folder = latent_api._run_folder(entry.run_id)
        path = expert_replay._file(folder, full_release.CONFIRMATION_REPORT if prospective else full_study.REPORT)
        digest = entry.params.get("comparison_sha256")
        report = latent_api._read(path)
        policy = "full_rag"
        label, scope_label = "RAG · 全量融合", "全量合格股"
        if prospective:
            folds = [{"id": full_release.CONFIRMATION_FOLD, **{
                key: comparison[key] for key in ("start", "end", "sessions")
            }}]
            scope_count = report["scope_count"]
            report_url = f"/api/expert/rag-rounds/{entry.run_id}/confirmation.json"
            weight = entry.params["selection"]["rag_weight_pct"]
            extra = {**_full_policy(report.get("candidate", {}), weight),
                     "default_cost": full_release.COMPARISON_COST,
                     "baseline_label": report["incumbent"]["label"],
                     "model_version": entry.params["model_version"]}
        else:
            folds = [{"id": full_study.HOLDOUT, **report["evaluation_window"]}]
            scope_count = report["coverage"][full_study.HOLDOUT]["roster_stocks"]
            report_url = f"/api/expert/bayesian/{entry.run_id}/report.json"
    else:
        folder = fusion_study.study_folder(entry.run_id)
        path = expert_replay._file(folder, f"reports/{fusion_study.REPORT}")
        digest = entry.params.get("development_report_sha256")
        report = fusion_study.load_development_report(entry.run_id, verify_artifacts=False)
        comparison = (fusion_release.verify_release(entry) if entry.stage == "champion"
                      else fusion_release.compare_returns(report))
        folds = [{"id": row["fold"], **{key: row[key] for key in ("start", "end", "sessions")}}
                 for row in report["input_evidence"]["folds"]]
        scope_count = len(set(report["scope"]))
        policy = comparison["winner"]
        label, scope_label = f"RAG · {policy}", f"冻结 {scope_count} 股"
        report_url = f"/api/rag-expert-fusion/report?{urlencode({'run_id': entry.run_id})}"
    if (not policy or not folds or Path(entry.report_path).resolve() != path
            or digest != expert_replay._sha(path) or comparison["sessions"] != sum(row["sessions"] for row in folds)):
        raise ValueError("登记版本与封存回测证据不一致。")
    return Archive(folder, {
        "kind": "archived_rag", "status": "approved" if entry.stage == "champion" else "archived",
        "label": label, "model_id": entry.model_id, "run_id": entry.run_id, "policy_id": policy,
        "scope_label": scope_label, "scope_count": scope_count, "start": folds[0]["start"], "end": folds[-1]["end"],
        "sessions": comparison["sessions"], "folds": folds, "report_url": report_url,
        "replay_basis": "prospective_frozen_ledgers" if prospective else "folded_frozen_ledgers", **extra,
    }, report, is_full)


def _rehearsal_id(report: dict) -> str:
    return stable_hash({"historical_training_replay": report})[:16]


def _rehearsals():
    for run_id in confirmation.rehearsal_ids():
        try:
            path = expert_replay._file(latent_api._run_folder(run_id), confirmation.REPORT)
            report = latent_api._read(path)
        except _VERIFY_ERRORS:
            continue
        if report.get("mode") == "historical_rehearsal" and report.get("run_id") == run_id:
            yield report


def _production_link(registry: ModelRegistry) -> dict:
    from my_strategy.model_registry.strategy_lifecycle import resolve

    try:
        production = resolve("production", registry)
    except _VERIFY_ERRORS:
        # A verified pinned archive can still repair an unreadable current publication.
        return {"production_warning": "当前生产凭证不可用，仅展示已核验的固定回放。"}
    if production:
        return {"production_model": {"model_id": production["package_id"], "label": production["label"]}}
    for kind in _KINDS:
        if entry := registry.champion(kind):
            try:
                metadata = _archive(entry).metadata
            except _VERIFY_ERRORS:
                return {}
            return {"production_model": {key: metadata[key] for key in ("model_id", "label")}}
    return {}


def _rehearsal_archive(saved: dict, registry: ModelRegistry) -> Archive:
    run_id = saved["run_id"]
    report = confirmation.verified_rehearsal(run_id)
    model_id = _rehearsal_id(report)
    if model_id != _rehearsal_id(saved):
        raise ValueError("历史复验报告在核验时发生变化。")
    weight = report["candidate"]["params"]["rag_weight_pct"]
    bounds = {key: report[key] for key in ("start", "end", "sessions")}
    return Archive(latent_api._run_folder(run_id), {
        "kind": "archived_rag", "status": "candidate", **_full_policy(report["candidate"], weight),
        "model_id": model_id, "run_id": run_id, "round_id": report["round_id"], "policy_id": "full_rag",
        "model_version": report["frozen_selection_sha256"], "rag_weight_pct": weight,
        "scope_label": f"全量合格股 · {report['scope_count']:,} 股", "scope_count": report["scope_count"],
        **bounds, "folds": [{"id": confirmation.FOLD, **bounds}],
        "report_url": f"/api/expert/rag-rounds/{run_id}/rehearsal.json",
        "replay_basis": "historical_training_replay", "baseline_label": report["incumbent"]["label"],
        "default_cost": "double", **({"segments": report["segments"]} if "segments" in report else {}),
        **_production_link(registry),
    }, report, True)


def _current_rehearsal(registry: ModelRegistry) -> dict | None:
    evolution = expert_joint_evolution._state()
    round_state = evolution.get("rag_round") or {}
    round_id = round_state.get("round_id")
    eligible_rounds = {round_id, evolution.get("replay_round_id")} - {None}
    reports = [saved for saved in _rehearsals()
               if saved.get("round_id") in eligible_rounds
               and type(saved.get("sessions")) is int and saved["sessions"] >= 2
               and isinstance(saved.get("end"), str) and isinstance(saved.get("start"), str)]
    # A short rehearsal in a new round must not replace a complete historical replay.
    # The frozen model remains readable even while training is switched off.
    reports.sort(key=lambda row: (row["end"], row["run_id"]), reverse=True)
    reports.sort(key=lambda row: (row["start"], -row["sessions"], row.get("round_id") != round_id))
    for saved in reports:
        try:
            archive = _rehearsal_archive(saved, registry)
        except _VERIFY_ERRORS:
            continue
        current = saved.get("round_id") == round_id
        return {**archive.metadata,
                "confirmation_status": round_state.get("status") if current else "archived",
                "promotion_enabled": evolution["promotion_enabled"],
                "automatic_optimization": bool(evolution["enabled"] and evolution["rag_round_enabled"]),
                "active_round_id": round_id}
    return None


def _released(entry: ModelEntry) -> dict:
    try:
        return _archive(entry).metadata
    except _VERIFY_ERRORS as error:
        raise latent_api.RouteError(503, "backtest_production_unverified",
                                    "当前生产 RAG 版本的回测证据无法核验。") from error


def _require_legacy(registry: ModelRegistry | None) -> None:
    """Never resolve a V3 channel via a historical champion or fixed-weight fallback."""
    from my_strategy.model_registry import v3_lifecycle
    from my_strategy.model_registry.registry import DEFAULT_REGISTRY_PATH

    from . import v3_runtime

    if registry is None or getattr(registry, "path", None) == DEFAULT_REGISTRY_PATH:
        enabled = v3_runtime.enabled()
    else:
        enabled = isinstance(registry, ModelRegistry) and v3_lifecycle.enabled(registry)
    if enabled:
        raise latent_api.RouteError(409, "legacy_disabled", "V3 已接管，旧策略和旧版回放入口已停用。")


def current_model(
    registry: ModelRegistry | None = None, *, selection: str = "research_best", model_id: str | None = None,
) -> dict:
    """Resolve one explicit lane, or pin an immutable historical replay by identity.

    Legacy resolution is retained until the controlled lifecycle migration creates
    the SQLite aliases. A running replay always submits its resolved model ID.
    """
    _require_legacy(registry)
    if selection not in {"research_best", "production"}:
        raise latent_api.RouteError(400, "invalid_model_selection", "请选择当前生产或研究最优策略。")
    registry = registry or default_registry()
    if model_id is not None:
        return {**_pinned(model_id, registry).metadata, "selection": "pinned"}
    from . import expert_lifecycle

    if resolved := expert_lifecycle.resolve_backtest(selection, registry=registry):
        return {**resolved, "selection": selection}
    if selection == "production":
        if entry := registry.champion(full_release.KIND):
            return {**_released(entry), "selection": selection}
        return {**current_strategy(registry), "kind": "expert", "selection": selection}
    if entry := registry.champion(full_release.KIND):
        return _released(entry)
    if rehearsal := _current_rehearsal(registry):
        return rehearsal
    if entry := registry.champion(fusion_release.KIND):
        return _released(entry)
    return {**current_strategy(registry), "kind": "expert"}


def _pinned(model_id: str, registry: ModelRegistry | None) -> Archive:
    from my_strategy.model_registry import strategy_lifecycle
    _require_legacy(registry)
    if not re.fullmatch(r"[0-9a-f]{16}", model_id):
        raise latent_api.RouteError(400, "invalid_backtest_model", "回测模型编号无效。")
    registry = registry or default_registry()
    entry = next((row for kind in _KINDS for row in registry.entries(kind=kind)
                  if row.model_id == model_id and (row.stage in {"champion", "retired"}
                      or row.kind == full_release.KIND and row.stage == "candidate"
                      and full_release.is_prospective(row) and strategy_lifecycle.published_archive(row, registry))), None)
    if entry is not None:
        return _archive(entry)
    for saved in _rehearsals():
        if _rehearsal_id(saved) == model_id:
            return _rehearsal_archive(saved, registry)
    raise latent_api.RouteError(404, "unknown_backtest_model", "没有此已发布或封存的 RAG 回测归档。")


def _checked_file(archive: Archive, cost: str, fold: str, arm: str, table: str) -> Path:
    relative = archive.ledger_path(cost, fold, arm, table)
    record = next((row for row in archive.report["artifacts"] if row["path"] == relative), None)
    if record is None:
        raise latent_api.RouteError(404, "unknown_backtest_download", "没有此项归档账本。")
    path = expert_replay._file(archive.folder, relative)
    if expert_replay._sha(path) != record["sha256"]:
        raise ValueError("回测账本摘要与封存记录不一致。")
    return path


def _series(series_id: str, label: str, returns: pd.Series) -> tuple[dict, dict]:
    nav = (1. + returns).cumprod()
    drawdown = nav.div(nav.cummax().clip(lower=1.)).sub(1.)
    points = [{"date": date.strftime("%Y-%m-%d"), "nav": float(value), "cumulative_return": float(value - 1.),
               "drawdown": float(loss)} for date, value, loss in zip(nav.index, nav, drawdown, strict=True)]
    return {"id": series_id, "label": label, "points": points}, {
        "net_return": float(nav.iloc[-1] - 1.), "max_drawdown": float(drawdown.min()),
    }


def view(model_id: str, cost: str, registry: ModelRegistry | None = None) -> dict:
    if cost not in _COSTS:
        raise latent_api.RouteError(400, "invalid_backtest_cost", "请选择常规或双倍成本。")
    archive = _pinned(model_id, registry)
    metadata = archive.metadata
    by_arm = {"candidate": [], "baseline": []}
    downloads = []
    incumbent = metadata.get("baseline_label", _LABELS["baseline"])
    for fold in metadata["folds"]:
        fold_id = fold["id"]
        for arm, ledgers in by_arm.items():
            label = metadata["label"] if arm == "candidate" else incumbent
            daily = pd.read_parquet(_checked_file(archive, cost, fold_id, arm, "daily"))
            ledger = _ledger({"daily": daily})
            if (len(ledger) != fold["sessions"] or not daily["run_id"].eq(metadata["run_id"]).all()
                    or ledger.index[0].strftime("%Y-%m-%d") != fold["start"]
                    or ledger.index[-1].strftime("%Y-%m-%d") != fold["end"]):
                raise ValueError("归档账本与封存交易日或运行编号不一致。")
            ledgers.append(ledger)
            for table, name in _TABLES.items():
                params = urlencode({"model_id": model_id, "cost": cost, "fold": fold_id, "arm": arm, "table": table})
                downloads.append({"label": f"{label} {fold_id} {name}", "url": f"{_ARCHIVE_URL}/download?{params}",
                                  "fold": fold_id, "arm": arm, "table": table})
    candidate, baseline = [pd.concat(by_arm[arm], verify_integrity=True) for arm in ("candidate", "baseline")]
    if (not candidate.index.equals(baseline.index) or not baseline.index.is_monotonic_increasing
            or not np.allclose(candidate["benchmark_return"], baseline["benchmark_return"], rtol=0, atol=1e-12)):
        raise ValueError("RAG 与基线账本的日期或基准不一致。")
    chart = []
    metrics = {}
    for arm, label, returns in (
        ("candidate", metadata["label"], candidate["net_return"]),
        ("baseline", incumbent, baseline["net_return"]),
        ("benchmark", _LABELS["benchmark"], baseline["benchmark_return"]),
    ):
        series, actual = _series(arm, label, returns)
        chart.append(series)
        if arm != "benchmark":
            expected = archive.expected_metrics(arm, cost)
            if any(not np.isclose(value, expected[key], rtol=0, atol=1e-10) for key, value in actual.items()):
                raise ValueError("日账本收益与封存报告不一致。")
            actual = {**_summary(by_arm[arm]), **actual}
            if "verification" in expected:
                actual["verification"] = expected["verification"]
        metrics[arm] = actual
    return {**metadata, "cost": cost, "performance": {"series": chart}, "metrics": metrics, "downloads": downloads}


def download(model_id: str, cost: str, fold: str, arm: str, table: str) -> Path:
    archive = _pinned(model_id, None)
    if (cost not in _COSTS or arm not in {"baseline", "candidate"} or table not in _TABLES
            or fold not in {row["id"] for row in archive.metadata["folds"]}):
        raise latent_api.RouteError(404, "unknown_backtest_download", "没有此项归档账本。")
    return _checked_file(archive, cost, fold, arm, table)
