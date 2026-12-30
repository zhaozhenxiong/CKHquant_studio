"""Freeze an explicitly nominated P7 account for the ordinary forward publication process."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.model_registry import expert_full_rag_release as release
from . import expert_full_rag_round as rounds, expert_replay, latent_api
from . import v2_center as center, v2_joint as joint, v2_rotation_cost as costs, v2_rotation_expert as expert
from .runner import _write_table, write_json


LABEL = "P7 四批容差 2 点 · RAG 5%"
MODE = "reb_band_00_05"
KEYS = ["date", "stock"]


def _history(source, score_path, folder):
    """Keep the two exact development folds. Extend forward with the same fixed 29-day block rule."""
    frame, sessions = expert.load_panel(source)
    saved = pd.read_parquet(score_path, columns=[*KEYS, "multi_v2"])
    parts, blocks = [saved], []
    remaining = sessions[sessions > saved.date.max()]
    for start in range(0, len(remaining), expert.v2.STEP):
        days = remaining[start:start + expert.v2.STEP]
        tree, fit = expert.fit_tree(frame, sessions, days[0])
        future = frame.loc[frame.date.isin(days)]
        parts.append(future[KEYS].assign(multi_v2=expert.rank(tree, future)))
        blocks.append({**fit, "start": str(days[0].date()), "end": str(days[-1].date())})
    scores = pd.concat(parts, ignore_index=True)
    if (scores.duplicated(KEYS).any() or not scores.multi_v2.between(0, 1, inclusive="right").all()
            or not pd.DatetimeIndex(sorted(scores.date.unique())).equals(sessions[sessions >= saved.date.min()])):
        raise ValueError("P7 历史专家排名缺失或股票日冲突。")
    path = folder / "signals/rotation-history.parquet"
    _write_table(path, scores)
    return {"path": str(path.resolve()), "sha256": expert_replay._sha(path), "blocks": blocks,
            "through": str(sessions[-1].date()), "source_run_id": source["source_run_id"]}


def historical_ranks(model, predictions):
    """Use only point-in-time historical scores, never the tree fitted at the release cutoff."""
    receipt = model["rotation_history"]
    path = Path(receipt["path"])
    if receipt["source_run_id"] != model["source_run_id"] or expert_replay._sha(path) != receipt["sha256"]:
        raise ValueError("四批历史评分版本已变更。")
    ranks = pd.read_parquet(path).set_index(KEYS).multi_v2
    upgraded = predictions[KEYS].join(ranks, on=KEYS, validate="one_to_one").multi_v2
    active = predictions.knn_rank.notna()
    if not upgraded[active].between(0, 1, inclusive="right").all():
        raise ValueError("四批历史评分缺少对应股票日，禁止沿用旧多模态。")
    return predictions.assign(multimodal_rank=upgraded.where(active).astype(float))


def _rotation_quality(replay, path: Path) -> dict:
    """Measure the two actual rolling-expert development folds, never the parent's old multimodal ranks."""
    def upgraded(fold, original):
        scores = pd.read_parquet(path, columns=[*KEYS, "knn_v1", "multi_v2"], filters=[("fold", "=", fold)])
        return joint.align(original, scores)

    return rounds._quality(replay, transform=upgraded)


def _verify_quality(record: dict) -> None:
    policy = record.get("selection_policy")
    if policy is None and "selection_policy" not in record["priority_rotation"]:
        return  # Read-only compatibility with prior immutable nominations.
    quality = record["development"].get("quality", {}).get("standard")
    if (not policy or policy != record["priority_rotation"].get("selection_policy")
            or policy.get("gates") != rounds.promotion.GATES or policy.get("weights") != rounds.promotion.WEIGHTS
            or not quality or quality.get("knn_weights") != rounds.promotion.choices(quality)
            or 68 not in quality["knn_weights"] or not release.paired_weight_valid(record["selected"], policy)):
        raise ValueError("重点候选缺少通过核验的开发评分质量或新版晋升规则，只能保留为研究结果。")


def verify(record):
    """A nomination is a single fixed policy. It cannot masquerade as an automatic search winner."""
    candidate = record["selected"]
    origin = record["priority_rotation"]
    _verify_quality(record)
    tree = candidate["rotation_expert"]
    history = candidate["rotation_history"]
    if (origin["mode"] != MODE or candidate["mode"] != "standard" or not rounds.rotation_options(candidate)
            or candidate["params"] != {"knn_weight_pct": 68, "rag_weight_pct": 5, "top_n": 8,
                                       "rebalance_days": 20, "max_weight": .15, "max_industry_weight": .15}
            or any(candidate["portfolio"][k] != candidate["params"][k] for k in rounds.study.PARAMS)
            or candidate["portfolio"]["cash_buffer"] != 0 or candidate["portfolio"]["max_board_weight"] != .5
            or record["confirmation_sessions"] != rounds.CONFIRMATION_SESSIONS
            or record["comparison_cost"] != rounds.COMPARISON_COST
            or tree["source_run_id"] != candidate["source_run_id"] or history["source_run_id"] != tree["source_run_id"]
            or history["through"] != tree["through"] or tree["through"] != record["request"]["as_of_date"]
            or not tree["max_label_end"] <= tree["through"] < record["first_session"]
            or any(block["max_label_end"] >= block["start"] for block in history["blocks"])):
        raise ValueError("重点候选的模型、时点或 P7 调仓参数与封存口径不符。")
    folder = latent_api._run_folder(record["run_id"])
    for item, key in zip(origin["files"], (tree, history), strict=True):
        path = expert_replay._file(folder, item["path"])
        if (path.resolve() != Path(key["path"]) or key["sha256"] != item["sha256"]
                or expert_replay._sha(path) != key["sha256"]):
            raise ValueError("重点候选模型或历史评分文件与封存不符。")


def prepare(center_id: str) -> str:
    """Validate the published cost experiment and rebuild its first-start ledger in a fresh RunContext."""
    view, parent, _, _, _ = costs.reference(center_id)
    source = view["rotation_cost"]
    report, digest = center._completed("rotation-cost", source["run_id"], parent)
    review = latent_api._run_folder(source["review"])
    status = latent_api._read(expert_replay._file(review, "status.json"))
    audit = latent_api._read(center._verified(review, center.REPORT, status["report_sha256"]))
    spec = report["settings"]
    arm = next(r for r in report["experiments"] if r["mode"] == MODE and r["cost"] == "double")
    published = next(r for r in view["experiments"] if r["mode"] == MODE and r["cost"] == "double")
    current = release.current_incumbent()
    if (current != parent["incumbent"] or not current.get("strategy_package_id")
            or status["status"] != "completed" or status["published"] != center_id
            or audit["inputs"]["report_sha256"] != digest or audit["anchors"] != 4
            or len(audit["results"]) != len(costs.cases()) or spec["methods"]["band"] != rounds.ROTATION
            or published["schedule"] != rounds.ROTATION or published["run_id"] != report["run_id"]
            or published["curve"] != arm["curve"] or spec["plan"] != joint.portfolios(view)[7]
            or spec["experts"] != view["sources"]["experts"]):
        raise ValueError("重点候选与已发布复验或生产对照不一致。")
    policy = rounds.promotion.freeze()
    origin = {"mode": MODE, "center_id": center_id, "parent": parent["run_id"], "selection_policy": policy,
              "parent_sha256": parent["selection_sha256"], "cost_run": report["run_id"],
              "cost_sha256": digest, "review": source["review"], "review_sha256": status["report_sha256"],
              "policy": arm["params"], "rotation": rounds.ROTATION, "incumbent": current,
              "code": {Path(p).name: expert_replay._sha(Path(p)) for p in
                       (__file__, expert.__file__, joint.grid.execution.__file__)}}
    ctx = create_run_context(task=rounds.TASK, as_of_date=parent["request"]["as_of_date"],
                             config=origin, data_version=stable_hash(origin), seed=42)
    print(ctx.run_id, flush=True)
    root = ctx.run_dir()
    try:
        write_json(root / "status.json", {"status": "running", "phase": "development"})
        joint._worker(ctx, parent, spec["experts"], spec["score_sha256"])
        engine = joint._engine
        score_path, _, score_sha = joint.fusion._source(spec["experts"], "scores")
        if score_sha != spec["score_sha256"]:
            raise ValueError("滚动评分已变化。")
        quality = _rotation_quality(engine.source, score_path)
        write_json(root / "reports" / "development_quality.json",
                   {"run_id": ctx.run_id, "quality": {"standard": quality}, "policy": policy})
        if 68 not in quality["knn_weights"]:
            raise ValueError("P7 使用的 KNN 或滚动多模态开发评分质量未通过，保留为研究结果，禁止进入生产确认。")
        engine.source.scores = lambda fold, knn, rag: engine.score_panel(fold, rag, False)
        result = joint.JointGrid(engine.source, **rounds.ROTATION).summary(
            rounds.study.DEVELOPMENT, arm["params"], "double", archive=(root, "candidate-rotation"))
        if any(result[key] != arm["report"][key] for key in ("folds", "portfolio", "aggregate")):
            raise ValueError("P7 开发评分、交易或风险指标无法复现。")
        standard = parent["standard"]
        tree = expert.freeze(standard, root / "models")
        history = _history(standard, score_path, root)
        artifacts = [{"path": Path(item["path"]).relative_to(root.resolve()).as_posix(),
                      "sha256": item["sha256"]} for item in (tree, history)]
        selected = {**standard, "entrypoint": "rotation", "rotation": rounds.ROTATION,
                    "weight_policy": policy["version"],
                    "rotation_expert": tree, "rotation_history": history, "portfolio": result["portfolio"],
                    "params": {k: arm["params"][k] for k in (*rounds.study.PARAMS, "knn_weight_pct", "rag_weight_pct")},
                    "development_net_return": rounds.study._objective(result),
                    "development_folds": result["folds"], "development_artifacts": result["artifacts"]}
        now = rounds._now()
        calendar = rounds.trading_sessions()
        dates = calendar[calendar > pd.Timestamp(now.date())]
        if dates.empty or release.current_incumbent() != current:
            raise ValueError("没有确认首日或现任已经变化。")
        record = {k: parent[k] for k in ("schema", "scope", "scope_count", "universe_sha256", "incumbent",
                  "standard", "trend", "expert_mix", "comparison_cost", "expense_model", "initial_cash", "execution_evidence")}
        record.update(run_id=ctx.run_id, mode="standard", priority_rotation={**origin, "files": artifacts},
                      selection_policy=policy, expert_mix=policy["version"],
                      request={**{k: v for k, v in parent["request"].items() if k != "ranking_policy"},
                               "trials": 0, "seed": 42}, selected=selected,
                      frozen_at=now.isoformat(timespec="seconds"), first_session=str(dates[0].date()),
                      confirmation_sessions=rounds.CONFIRMATION_SESSIONS,
                      calendar_sessions_at_freeze=min(len(dates), rounds.CONFIRMATION_SESSIONS),
                      development={"windows": parent["development"]["windows"], "candidates": [selected],
                                   "weight_policy": policy["version"], "quality": {"standard": quality},
                                   "baseline": parent["development"]["baseline"],
                                   "search_summary": {"total_trials": 1, "unique_trials": 1}})
        if policy != rounds.promotion.freeze() or expert_replay._sha(score_path) != score_sha:
            raise ValueError("重点候选的计算规则或滚动评分在复验期间变化，禁止封存。")
        verify(record)
        write_json(root / rounds.SELECTION, record)
        write_json(root / rounds.REPORT, {**record, "run": ctx.to_dict(),
                   "selection_sha256": expert_replay._sha(root / rounds.SELECTION)})
        rounds.load(ctx.run_id)
        write_json(root / "status.json", {"status": "completed", "phase": "selected", "run_id": ctx.run_id})
    except Exception as error:
        write_json(root / "status.json", {"status": "failed", "message": str(error)})
        raise
    return ctx.run_id
