"""Persist actual simulator decisions and read hash-bound market evidence."""

from __future__ import annotations

from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.types as arrow_types

from my_strategy.core.paths import ARTIFACT_ROOT
from my_strategy.core.run_context import stable_hash
from . import expert_full_rag_panel as panel, expert_replay, production_backtest
from .runner import _write_table, write_json


TABLES = ("selection_daily", "selection_candidates", "sector_candidate_daily",
          "decision_sessions", "decision_candidates", "decision_operations", "score_components")
SCHEMA = "khquant_market_decisions_v1"
KEYS = ["date", "stock"]


def components(frame: pd.DataFrame, tables: dict, arm: str, model: dict) -> pd.DataFrame:
    """Explain the frozen full-RAG score using only its same-session input ranks."""
    forecasts = tables["baseline" if arm == "baseline" else "selected"]
    identity_fields = [*KEYS, *[key for key in ("industry", "board") if key in frame]]
    rows = frame[identity_fields].join(forecasts.set_index(KEYS)[["knn_rank", "multimodal_rank"]],
                            on=KEYS, validate="one_to_one")
    extra = [name for name in ("rag_q50", "rag_neighbors", "rag_case_ids", "rag_latest_label_end")
             if name in tables["rag"]]
    rows = rows.join(tables["rag"].set_index(KEYS)[extra], on=KEYS, validate="one_to_one")
    knn, multi = rows["knn_rank"], rows["multimodal_rank"]
    internal = model["params"]["knn_weight_pct"]
    rows["knn_weight_pct"] = internal
    rows["base_score"] = panel.base_scores(knn, multi, internal)
    valid = rows["base_score"].notna()
    rag = rows["rag_q50"].where(valid & np.isfinite(rows["rag_q50"]))
    if "rag_latest_label_end" in rows:
        paired = rag.notna()
        if not pd.to_datetime(rows.loc[paired, "rag_latest_label_end"]).lt(rows.loc[paired, "date"]).all():
            raise ValueError("RAG 案例标签必须严格早于信号日。")
    rows["rag_rank"] = rag.groupby(rows["date"]).rank(pct=True)
    weight = model["params"]["rag_weight_pct"]
    rows["score"] = panel.blend(rows, tables["rag"], knn_weight_pct=model["params"]["knn_weight_pct"],
                                rag_weight_pct=weight, fixed_expert_mix=True)
    rows["effective_rag_weight_pct"] = np.where(rows["rag_rank"].notna(), weight, 0)
    fraction = rows["effective_rag_weight_pct"] / 100
    both = multi.between(0, 1, inclusive="right") & np.isfinite(multi)
    knn_fraction = internal / 100
    rows["knn_contribution"] = (knn.fillna(0.) * np.where(both, knn_fraction, 1.) * (1 - fraction)).where(valid)
    rows["multimodal_contribution"] = (multi * (1 - knn_fraction) * (1 - fraction)).where(valid & both, 0.)
    rows["rag_contribution"] = (rows["rag_rank"] * fraction).fillna(0.)
    rows["rag_weight_pct"] = weight
    rows["fallback_reason"] = np.select(
        [~valid, rows["rag_rank"].isna() & (weight > 0), ~both],
        ["expert_unavailable", "rag_unavailable", "multimodal_unavailable"],
        default="rag_disabled" if not weight else "")
    if "signal_eligible" in frame:
        rows["signal_eligible"] = frame["signal_eligible"].to_numpy()
    return rows


def write(folder: Path, fold: str, account: str, outcome: dict, scores: pd.DataFrame) -> list[dict]:
    """Save the simulator outputs separately from the four authoritative cash ledgers."""
    root = folder / "market_decisions" / fold / account
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for name in TABLES:
        value = scores if name == "score_components" else outcome.get(name)
        if value is None:
            continue
        value = value.copy()
        value["run_id"] = outcome["daily"]["run_id"].iloc[0]
        target = root / f"{name}.parquet"
        _write_table(target, value)
        records.append({"fold": fold, "account": account, "table": name,
                        "path": target.relative_to(folder).as_posix(), "sha256": expert_replay._sha(target)})
    return records


def _parent(source) -> tuple[dict, dict]:
    if source.source_type == "archive":
        archive = production_backtest._pinned(source.model_id, None)
        report = archive.report
    else:
        report = source.report
    binding = {"run_id": source.run_id, "model_id": source.model_id, "source_type": source.source_type,
               "cost": source.cost, "report_sha256": stable_hash(report),
               "projection_implementation": expert_replay._sha(Path(__file__))}
    return report, binding


def _derived_folder(binding: dict) -> Path:
    return ARTIFACT_ROOT / "market_decisions" / stable_hash(binding)


def catalog(source, account: str) -> dict:
    """Inspect bound metadata without loading a full-universe candidate panel."""
    source.verify_account(account)
    report, binding = _parent(source)
    files = report.get("market_decisions", {}).get("files", [])
    metadata = _derived_folder(binding) / "manifest.json"
    if metadata.is_file():
        import json

        derived = json.loads(metadata.read_text(encoding="utf-8"))
        if derived.get("schema") != SCHEMA or derived.get("binding") != binding:
            raise ValueError("派生市场证据与原回测身份不一致。")
        files = [*files, *derived["files"]]
    archive = production_backtest._pinned(source.model_id, None) if source.source_type == "archive" else None
    native = {item["path"] for item in report.get("artifacts", [])}
    available = []
    for table in TABLES:
        if all(any((item["fold"], item["account"], item["table"]) == (fold["id"], account, table)
                   for item in files) or (archive is not None
                   and archive.ledger_path(source.cost, fold["id"], account, table) in native)
               for fold in source.folds):
            available.append(table)
    return {"tables": available, "revision": stable_hash({"binding": binding, "files": files})}


def read(source, account: str, table: str = "selection_candidates", *, day: str | None = None) -> pd.DataFrame | None:
    """Read verified evidence; None means it was never archived, not zero candidates."""
    source.verify_account(account)
    if table not in TABLES:
        raise ValueError("没有此市场决策证据表。")
    if day is not None:
        expert_replay._day(day)
    report, binding = _parent(source)
    records = report.get("market_decisions", {}).get("files", [])
    derived = _derived_folder(binding)
    manifest = None
    frames = []
    for fold in source.folds:
        matched = [item for item in records if (item["fold"], item["account"], item["table"])
                   == (fold["id"], account, table)]
        if len(matched) > 1:
            raise ValueError("市场决策证据索引重复。")
        root = source.folder
        if not matched and source.source_type == "archive":
            archive = production_backtest._pinned(source.model_id, None)
            relative = archive.ledger_path(source.cost, fold["id"], account, table)
            matched = [item for item in report.get("artifacts", []) if item["path"] == relative]
        if not matched and (derived / "manifest.json").is_file():
            if manifest is None:
                import json

                manifest = json.loads((derived / "manifest.json").read_text(encoding="utf-8"))
                if manifest.get("schema") != SCHEMA or manifest.get("binding") != binding:
                    raise ValueError("派生市场证据与原回测身份不一致。")
            matched = [item for item in manifest["files"] if (item["fold"], item["account"], item["table"])
                       == (fold["id"], account, table)]
            root = derived
        if not matched:
            return None
        if len(matched) != 1:
            raise ValueError("市场证据索引重复。")
        item = matched[0]
        if not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
            raise ValueError("市场决策证据摘要无效。")
        path = expert_replay._file(root, item["path"])
        if expert_replay._sha(path) != item["sha256"]:
            raise ValueError("市场决策证据摘要与封存记录不一致。")
        filters = None
        if day is not None:
            schema = pq.ParquetFile(path).schema_arrow
            date_key = "signal_date" if "signal_date" in schema.names else "date"
            value = pd.Timestamp(day) if arrow_types.is_timestamp(schema.field(date_key).type) else day
            filters = [(date_key, "==", value)]
        frame = pd.read_parquet(path, filters=filters)
        date_field = "signal_date" if "signal_date" in frame else "date"
        days = pd.to_datetime(frame[date_field], errors="raise").dt.strftime("%Y-%m-%d")
        if (not days.between(fold["start"], fold["end"]).all()
                or ("run_id" in frame and not frame["run_id"].eq(source.run_id).all())):
            raise ValueError("市场决策证据的运行或信号日期越界。")
        if "stock" in frame and frame.assign(_day=days).duplicated(["_day", "stock"]).any():
            raise ValueError("市场决策证据包含重复证券日。")
        frame = frame.assign(date=days, fold=fold["id"])
        frames.append(frame)
    nonempty = [frame for frame in frames if not frame.empty]
    return pd.concat(nonempty or frames, ignore_index=True)


def materialize_components(source) -> Path:
    """Explicitly derive score explanations from a full archive without touching its ledgers."""
    from . import full_rag_replay_tail, production_backtest_run

    if source.source_type != "archive":
        raise ValueError("此派生入口仅支持已封存的全量模型回测。")
    archive = production_backtest._pinned(source.model_id, None)
    if not full_rag_replay_tail.supported(archive):
        raise ValueError("此模型缺少可核验的全量逐日评分面板。")
    _, binding = _parent(source)
    target = _derived_folder(binding)
    if (target / "manifest.json").is_file():
        for account in source.accounts:
            read(source, account, "score_components")
        return target
    tables = full_rag_replay_tail.base_tape(archive)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temporary:
        stage = Path(temporary) / "capture"
        stage.mkdir()
        files = []
        for fold in source.folds:
            mask = tables["market"]["date"].between(pd.Timestamp(fold["start"]), pd.Timestamp(fold["end"]))
            frame = tables["market"].loc[mask].reset_index(drop=True)
            for account in source.accounts:
                model = production_backtest_run._historical_model(archive, account)
                explained = components(frame, tables, account, model)
                explained["run_id"] = source.run_id
                expected = read(source, account, "decision_candidates")
                if expected is not None and not expected.empty:
                    expected = expected.loc[expected["fold"].eq(fold["id"])].copy()
                    expected["date"] = pd.to_datetime(expected["date"])
                    check = expected.merge(explained[KEYS + ["score"]], on=KEYS, how="left",
                                           validate="one_to_one", suffixes=("_actual", "_derived"))
                    if not np.allclose(check["score_actual"], check["score_derived"], rtol=0, atol=1e-12):
                        raise ValueError("派生评分与原始调仓候选分数不一致。")
                path = stage / fold["id"] / account / "score_components.parquet"
                path.parent.mkdir(parents=True, exist_ok=True)
                _write_table(path, explained)
                files.append({"fold": fold["id"], "account": account, "table": "score_components",
                              "path": path.relative_to(stage).as_posix(), "sha256": expert_replay._sha(path)})
        if _parent(source)[1] != binding:
            raise ValueError("生成期间原回测发生变化。")
        write_json(stage / "manifest.json", {"schema": SCHEMA, "binding": binding,
                   "derivation": "frozen_scores_reconciled_to_original_decisions", "files": files})
        stage.rename(target)
    return target
