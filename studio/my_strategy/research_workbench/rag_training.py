"""Run the frozen KHQuant OHLCV, structure and RAG model ablation."""

from __future__ import annotations

import argparse
from datetime import date
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from . import evidence_store
from .inference_source import archive_sources
from .runner import _write_table, write_json

LOG = logging.getLogger(__name__)
TASK = "rag-training-study"
SCHEMA = "khquant_rag_training_study_v1"
FORWARD_SESSIONS = 60
LINK_FIELDS = ("stock", "date", "mode", "rank", "neighbor_stock", "neighbor_date", "neighbor_label_end")


def _day(value: str) -> str:
    day = date.fromisoformat(value).isoformat()
    if day != value:
        raise ValueError("数据截点应使用 YYYY-MM-DD。")
    return day


def verify_links(panel: pd.DataFrame, links: pd.DataFrame) -> dict:
    """Verify emitted links against the original open-to-open labels."""
    if links.empty:
        raise ValueError("没有生成可复核的历史近邻。")
    if panel.duplicated(["stock", "date"]).any():
        raise ValueError("训练面板包含重复股票日。")
    if links.duplicated(list(LINK_FIELDS[:4])).any():
        raise ValueError("近邻证据包含重复排名。")
    if not (links["neighbor_date"].lt(links["date"]) & links["neighbor_label_end"].lt(links["date"])).all():
        raise ValueError("近邻日期或结果到期日越过信号日。")
    labels = panel.set_index(["stock", "date"])[["label_end", "target", "signal_eligible"]]
    for offset in range(0, len(links), 200_000):
        batch = links.iloc[offset:offset + 200_000]
        keys = pd.MultiIndex.from_arrays([batch["neighbor_stock"], batch["neighbor_date"]])
        found = labels.reindex(keys)
        valid = (
            found["label_end"].to_numpy() == batch["neighbor_label_end"].to_numpy()
        ).all()
        targets = np.array_equal(found["target"].to_numpy(), batch["neighbor_target"].to_numpy())
        if not valid or not targets or not found["signal_eligible"].eq(True).all():
            raise ValueError("近邻结果与冻结面板的开盘超额收益不一致。")
    return {
        "passed": True, "links_verified": len(links), "query_rows": len(panel),
        "rule": "neighbor_anchor_and_label_end_strictly_before_signal_date",
    }


def verify_prefixes(
    panel: pd.DataFrame, features: pd.DataFrame, links: pd.DataFrame, sessions: pd.DatetimeIndex,
) -> list[dict]:
    """Rebuild the same queries after withholding all later records and outcomes."""
    from .rag_training_retrieval import MIXED_FEATURES, NUMERIC_FEATURES, attach_retrieval

    dates = pd.DatetimeIndex(links["date"].unique()).sort_values()
    if len(dates) < 9:
        raise ValueError("真实截点不足，无法进行历史截断复算。")
    columns = [*NUMERIC_FEATURES, *MIXED_FEATURES]
    checks = []
    for position in (len(dates) // 4, len(dates) // 2, 3 * len(dates) // 4):
        day = dates[position]
        prefix = panel.loc[panel["date"].le(day)].copy()
        prefix["target"] = prefix["target"].where(prefix["label_end"].lt(day))
        actual, replay_links, _ = attach_retrieval(prefix, calendar=sessions[sessions <= day], query_dates=[day])
        expected = features.loc[features["date"].eq(day), columns]
        compared = actual.loc[actual["date"].eq(day), columns]
        if not expected.index.equals(compared.index) or not np.allclose(
            expected.to_numpy(float), compared.to_numpy(float), equal_nan=True, rtol=1e-6, atol=1e-8,
        ):
            raise ValueError(f"{day:%Y-%m-%d} 的 RAG 特征在时间截断复算后变化。")
        subset = links.loc[links["date"].eq(day), list(LINK_FIELDS)].sort_values(list(LINK_FIELDS))
        replay = replay_links[list(LINK_FIELDS)].sort_values(list(LINK_FIELDS))
        if not subset.reset_index(drop=True).equals(replay.reset_index(drop=True)):
            raise ValueError(f"{day:%Y-%m-%d} 的历史近邻集合在时间截断复算后变化。")
        checks.append({"date": day.date().isoformat(), "rows": len(expected), "links": len(replay), "passed": True})
    return checks


def research_gate(study: dict, point_in_time: dict) -> dict:
    """Apply the recorded historical gate and require a separate forward study."""
    folds = study["folds"]
    pooled = study["pooled"]
    contrasts = pooled["contrasts"]
    reference = contrasts.get("mixed_vs_online_knn", {}).get("double")
    mixed = pooled["arms"]["mixed"]["prediction"]["pinball"]
    structure = pooled["arms"]["structure"]["prediction"]["pinball"]
    wins = sum(
        fold["arms"]["mixed"]["prediction"]["pinball"] < fold["arms"]["structure"]["prediction"]["pinball"]
        for fold in folds
    )
    drawdown = all(
        fold["arms"]["mixed"]["execution"][cost]["max_drawdown"] + 1e-12
        >= fold["arms"]["structure"]["execution"][cost]["max_drawdown"]
        for fold in folds for cost in ("normal", "double")
    )
    paired = contrasts["mixed_vs_structure"]["double"]
    checks = {
        "point_in_time": point_in_time["passed"],
        "three_rolling_folds": len(folds) == 3,
        "pinball_improves_in_majority": wins >= 2,
        "pooled_pinball_improves": mixed < structure,
        "double_cost_ci_above_zero": paired["ci95_low"] > 0,
        "drawdown_no_worse_in_folds": drawdown,
        "online_knn_compared": reference is not None,
        "double_cost_exceeds_online_knn": reference is not None and reference["net_return_difference"] > 0,
    }
    return {
        "state": "needs_forward_validation" if all(checks.values()) else "research_only",
        "historical_passed": all(checks.values()), "checks": checks, "pinball_fold_wins": wins,
        "forward_required_sessions": FORWARD_SESSIONS, "forward_completed_sessions": 0,
        "qualification": "reconstructed_history_and_separate_frozen_prospective_validation",
    }


def _pin_evidence(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        copyfile(source, destination)


def run(
    *, as_of: str, index: Path | None = None, device: str = "CPU",
    iterations: int = 120, threads: int = 6, seed: int = 42,
) -> Path:
    """Build an immutable research dataset, train, replay and record acceptance."""
    from . import rag_training_models, rag_training_panel, rag_training_retrieval

    as_of = _day(as_of)
    source = (index or evidence_store.index_path()).resolve(strict=True)
    manifest = evidence_store.status(source)
    if manifest["status"] != "ready" or manifest["latest_date"] < as_of:
        raise ValueError("冻结日期超出了结构证据索引的已发布范围。")
    data = rag_training_panel.load_data(requested_end=as_of)
    cutoff = data.sessions[-1].date().isoformat()
    config = {
        "requested_as_of": as_of, "effective_as_of": cutoff,
        "index_revision": manifest["revision"], "index_run_id": manifest["run_id"],
        "price_freeze": data.coverage.get("frozen_input_sha256", {}),
        "device": device, "max_iterations": iterations, "threads": threads, "seed": seed,
        "horizon": 5, "retrieval_window": 60, "retrieval_top_k": 30, "no_automatic_promotion": True,
    }
    context = create_run_context(task=TASK, as_of_date=cutoff, config=config,
                                 data_version=stable_hash([config["price_freeze"], manifest["revision"]]), seed=seed)
    root = context.run_dir()
    state_file = root / "status.json"
    phase = "pin_inputs"
    LOG.info("研究运行 %s，计划截止 %s，共同面板截止 %s", context.run_id, as_of, cutoff)
    try:
        write_json(state_file, {"status": "running", "phase": phase, "run_id": context.run_id})
        snapshot = context.subdir("data_snapshots") / "research-evidence.sqlite"
        _pin_evidence(source, snapshot)
        pinned = evidence_store.status(snapshot)
        if pinned.get("revision") != manifest["revision"]:
            raise RuntimeError("锁定索引期间发生了发布切换。")
        code = {f"research_workbench/{name}": sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in ("rag_training.py", "rag_training_panel.py", "rag_training_models.py",
                             "rag_training_retrieval.py", "evidence_features.py", "evidence_text.py")}
        sources = archive_sources(root, code)
        write_json(context.subdir("config") / "study.json", {**config, "code_sha256": code, "source_files": sources})

        phase = "feature_panel"
        write_json(state_file, {"status": "running", "phase": phase, "run_id": context.run_id})
        LOG.info("构建真实行情特征和精确日期检索向量")
        panel, panel_meta = rag_training_panel.feature_panel(data, snapshot)

        phase = "retrieval"
        write_json(state_file, {"status": "running", "phase": phase, "run_id": context.run_id})
        LOG.info("开始批量截点检索，共 %s 个股票日", len(panel))
        augmented, links, retrieval_meta = rag_training_retrieval.attach_retrieval(panel, calendar=data.sessions)
        point_in_time = verify_links(panel, links)
        point_in_time["recomputed_cutoffs"] = verify_prefixes(panel, augmented, links, data.sessions)
        snapshot_dir = context.subdir("data_snapshots")
        _write_table(snapshot_dir / "feature-panel.parquet", augmented)
        _write_table(snapshot_dir / "neighbor-evidence.parquet", links)
        write_json(context.subdir("validation") / "point-in-time.json", point_in_time)
        LOG.info("近邻已验证，保留 %s 条匹配证据", len(links))

        phase = "fit_and_replay"
        write_json(state_file, {"status": "running", "phase": phase, "run_id": context.run_id})
        training = rag_training_models.run_training(data, augmented, context, device=device, iterations=iterations, threads=threads)
        gate = research_gate(training, point_in_time)
        summary = {
            "schema": SCHEMA, "run": context.to_dict(), "config": config, "source_files": sources, "code_sha256": code,
            "data": panel_meta, "retrieval": retrieval_meta, "point_in_time": point_in_time,
            "training": training, "decision": gate,
        }
        result = context.subdir("reports") / "rag-training-study.json"
        write_json(result, summary)
        context.write_metadata({"report": str(result), "evidence_source": str(snapshot), "decision": gate})
        write_json(state_file, {"status": "completed", "report": str(result), "run_id": context.run_id,
                               "decision": gate["state"]})
        return result
    except Exception as error:
        write_json(state_file, {"status": "failed", "run_id": context.run_id, "phase": phase, "error": str(error)})
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", required=True, type=_day)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--device", default="CPU", choices=("CPU", "GPU"))
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    from my_strategy.cli import require_legacy_command

    require_legacy_command()
    if args.iterations < 1 or args.threads < 1:
        parser.error("训练预算及线程数必须为正整数。")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    path = run(as_of=args.as_of, index=args.index, device=args.device, iterations=args.iterations, threads=args.threads)
    print(json.dumps({"report": str(path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
