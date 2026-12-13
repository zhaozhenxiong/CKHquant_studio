"""Verify the paired trial, offset diagnostics and original accounts before research-only publication."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from . import expert_replay, latent_api, v2_ablation as ab, v2_center as center
from . import v2_joint as joint, v2_joint_phase as phase
from .runner import write_json


def verified_modes(runs: dict, report: dict) -> list[str]:
    """Bind every cell to the source view and reject changed costs, plans or experts."""
    settings = report["settings"]
    path = latent_api._run_folder(settings["center_id"])
    origin = latent_api._read(center._verified(path, center.REPORT, settings["center_sha256"]))
    source = {k: v for k, v in runs.items() if k != "joint"}
    plans = joint.portfolios(origin)
    if (source != {k: v for k, v in origin["sources"].items() if k != "joint"} or report["round_id"] != origin["round_id"]
            or settings["experts"] != source["experts"] or reports_digest(source["experts"]) != settings["score_sha256"]
            or settings["plans"] != plans or settings["knn_pct"] != 68
            or settings["weights"] != list(ab.WEIGHTS) or settings["default_pair"] != ["knn_v1", "multi_v2"]):
        raise ValueError("联合实验和原研究版本不匹配。")
    rows = report["experiments"]
    winner = joint.best(rows)
    if winner["mode"] != report["winner"]:
        raise ValueError("开发排序和记录不一致。")
    controls = {1, winner["plan"]}
    modes = {f"{family}_{i:02}_{w:02}": (family, i, w) for family in ("joint", "original")
             for i in (range(len(plans)) if family == "joint" else sorted(controls)) for w in ab.WEIGHTS}
    if len(rows) != len(modes) * len(ab.COSTS):
        raise ValueError("联合实验数量不完整。")
    score_hashes = {}
    for r in rows:
        family, i, w = modes[r["mode"]]
        if (r["params"] != plans[i] | {"knn_weight_pct": 68, "rag_weight_pct": w}
                or (r["family"], r["plan"], r["rag_pct"]) != (family, i, w)
                or any(r["report"]["portfolio"][k] != v for k, v in plans[i].items())):
            raise ValueError("联合实验的实际权重或组合参数不一致。")
        for fold in ab.study.DEVELOPMENT:
            key = family, w, fold
            sha = r["report"]["folds"][fold]["score_hash"]
            if score_hashes.setdefault(key, sha) != sha:
                raise ValueError("同专家、同权重的分数在组合或成本间发生变化。")
    return list(modes)


def reports_digest(expert_id: str) -> str:
    return joint.fusion._source(expert_id, "scores")[2]


def _paired_controls(base: dict, root: Path, rows: list[dict]) -> int:
    original = {(r["mode"], r["cost"]): r for r in base["experiments"]}
    controls = {"joint_00_00": "replace_multi", "original_01_00": "control_0"}
    for i in range(1, 9):
        controls[f"original_{i:02}_05"] = f"grid_{i:02}"
    count = 0
    for r in rows:
        prior = original.get((controls.get(r["mode"]), r["cost"]))
        if prior is None:
            continue
        if any(r[key] != prior[key] for key in ("net_return", "curve", "trades", "fees", "drawdown")):
            raise ValueError("与上次对照的净值、成交或费用不一致。")
        for fold in ab.study.DEVELOPMENT:
            def target(folder, mode):
                path = f"backtests/{fold}/{mode}/{r['cost']}/decision_candidates.parquet"
                table = pd.read_parquet(expert_replay._file(folder, path), columns=["signal_date", "stock", "target_weight"])
                return table[table.target_weight.gt(0)].reset_index(drop=True)
            if not target(root, r["mode"]).equals(target(latent_api._run_folder(prior["run_id"]), prior["mode"])):
                raise ValueError("新旧配对目标股票或权重不一致。")
        count += 1
    if count < 4:
        raise ValueError("旧版回放对照不完整。")
    return count


def _audit(root: Path, row: dict) -> dict:
    """Check fills against each fold's actual next open and reconcile paid charges."""
    cost = row.get("cost", "double")
    stats = row["report"]
    files = {item["path"]: item["sha256"] for item in stats["artifacts"]}
    trades = 0
    fee = slip = 0.
    rejected = partial = boundary = unknown = 0
    for path, sha in files.items():
        center._verified(root, path, sha)
    for fold in ab.study.DEVELOPMENT:
        fields = stats["folds"][fold]
        if (not all(fields["verification"].values()) or not fields["decision_verification"]["verified"]):
            raise ValueError("缺少执行与决策验证。")
        prefix = f"backtests/{fold}/{row['mode']}/{cost}/"
        def table(name):
            key = prefix + name + ".parquet"
            return pd.read_parquet(center._verified(root, key, files[key]))
        daily = table("daily")
        fills = table("trades")
        days = daily.date.astype(str).tolist()
        following = dict(zip(days, days[1:]))
        if (not fills.signal_date.map(following).eq(fills.date).all() or (fills.price <= 0).any()
                or not fills.run_id.eq(root.name).all() or len(fills) != fields["trade_count"]
                or len(fills) != daily.fill_count.sum() or (daily.cash < -1e-6).any()
                or not np.isclose(fills.fee.sum(), daily.fees.sum(), atol=1e-6, rtol=0)
                or not np.isclose(fills.modeled_slippage_paid.sum(), daily.modeled_slippage_paid.sum(), atol=1e-6, rtol=0)):
            raise ValueError(f"逐笔复验失败 {prefix}")
        trades += len(fills)
        fee += float(fills.fee.sum())
        slip += float(fills.modeled_slippage_paid.sum())
        rejected += fields["rejected_order_count"]
        partial += fields["partial_order_count"]
        boundary += fields["fills_at_possible_risk_warning_boundary"]
        unknown += fields["fills_with_unknown_market_status"]
    if trades != row["trades"] or abs(fee - row["fees"]) > 1e-6:
        raise ValueError("汇总成交或费用不一致。")
    return {"trades": trades, "fees": fee, "slippage": slip, "rejected": rejected,
            "partial": partial, "boundary": boundary, "unknown": unknown, "files": len(files)}


def _summary(row, root):
    return {"mode": row["mode"], "cost": row.get("cost", "double"),
            **{k: row[k] for k in ("net_return", "drawdown", "turnover")},
            **{k: v["total_return"] for k, v in row["report"]["folds"].items()}, **_audit(root, row)}


def review(joint_id: str, phase_id: str, publish: bool, control_id: str | None = None) -> str:
    metadata = latent_api._read(expert_replay._file(latent_api._run_folder(joint_id), "metadata.json"))
    base, digest0 = joint.snapshot(metadata["config"]["center_id"])
    record = ab.rounds.load(base["round_id"])
    result, digest = center._completed("joint", joint_id, record)
    check, digest2 = center._completed("joint-phase", phase_id, record)
    runs = {**base["sources"], "joint": joint_id}
    modes = verified_modes(runs, result)
    rows = result["experiments"]
    settings = result["settings"]
    root = latent_api._run_folder(joint_id)
    current = latent_api._read(center.CURRENT)
    existing = center.read_view().get("sources", {}).get("joint") == joint_id
    if (settings["center_id"] != base["run_id"] or settings["center_sha256"] != digest0 or check["settings"]["joint_id"] != joint_id or
            {(r["mode"], r["cost"]) for r in rows} != {(m, c) for m in modes for c in ab.COSTS}):
        raise ValueError("来源切换或未完成两档成本对照。")
    double = [r for r in rows if r["family"] == "joint" and r["cost"] == "double"]
    pair = phase.pair(double, settings["plans"])
    weights = [r["rag_pct"] for r in pair]
    period = pair[0]["params"]["rebalance_days"]
    offsets = []
    control_sha = None
    for family, run in [("joint", phase_id), ("original", control_id)]:
        if not run:
            continue
        if family == "original":
            check, control_sha = center._completed("joint-phase", run, record)
        phases = check["experiments"]
        spec = check["settings"]
        if (spec.get("family", "joint") != family or spec["joint_id"] != joint_id
                or len(phases) != period * 2 or spec["plan"] != pair[0]["plan"]
                or {(r["offset"], r["weight"]) for r in phases} != {(i, w) for i in range(period) for w in weights}):
            raise ValueError("错峰验证缺少预设起点或对照组。")
        reference = {r["rag_pct"]: r for r in rows if r["family"] == family and r["cost"] == "double"
                     and r["plan"] == spec["plan"] and r["rag_pct"] in weights}
        for item in phases:
            source = reference[item["weight"]]
            if (item["report"]["portfolio"] != source["report"]["portfolio"]
                    or any(item["report"]["folds"][fold]["score_hash"] != source["report"]["folds"][fold]["score_hash"]
                           for fold in ab.study.DEVELOPMENT)
                    or (item["offset"] == 0 and item["curve"] != source["curve"])):
                raise ValueError("错峰验证的组合、分数或零偏移净值已变化。")
        for row in [*double, *reference.values()]:
            path = f"reports/double/{row['mode']}.json"
            if latent_api._read(center._verified(root, path, spec["input_sha256"][row["mode"]])) != row:
                raise ValueError("错峰输入与最终成绩不同。")
        other = latent_api._run_folder(run)
        offsets.extend({**_summary(r, other), "offset": r["offset"], "weight": r["weight"], "family": family}
                       for r in phases)
    matched = _paired_controls(base, root, rows)
    results = [{**_summary(r, root), "plan": r["plan"], "weight": r["rag_pct"], "family": r["family"]} for r in rows]
    first = min(double, key=lambda r: (-r["report"]["folds"]["oos_1"]["total_return"], r["plan"], r["rag_pct"]))
    config = {"joint": joint_id, "joint_sha256": digest, "phase": phase_id, "phase_sha256": digest2,
              "control": control_id, "control_sha256": control_sha,
              "round_id": record["run_id"], "center_id": base["run_id"], "research_only": True,
              "implementation": expert_replay._sha(Path(__file__))}
    ctx = create_run_context(task="v2-joint-review", as_of_date=base["end"], config=config, data_version=stable_hash(config))
    print(ctx.run_id, flush=True)
    payload = {"run_id": ctx.run_id, "inputs": config, "start": base["start"], "end": base["end"],
               "plans": settings["plans"], "weights": settings["weights"], "controls_matched": matched,
               "winner": result["winner"], "first_fold_pick": first["mode"], "paired_weights": weights,
               "results": results, "offsets": offsets}
    folder = ctx.subdir("reports")
    write_json(folder / "summary.json", payload)
    for name, entries in (("results", results), ("offsets", offsets)):
        frame = pd.DataFrame(entries)
        if name == "results":
            frame = frame.join(pd.DataFrame(settings["plans"]), on="plan")
        temp = folder / (name + ".tmp")
        frame.to_csv(temp, encoding="utf-8-sig", index=False)
        temp.replace(folder / (name + ".csv"))
    published = current["run_id"] if existing else (center.publish(base["round_id"], **runs) if publish else None)
    write_json(ctx.run_dir() / "status.json", {"status": "completed", "published": published,
               "report_sha256": expert_replay._sha(folder / "summary.json")})
    return ctx.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-id", required=True)
    parser.add_argument("--phase-id", required=True)
    parser.add_argument("--control-id")
    parser.add_argument("--publish", action="store_true")
    review(**vars(parser.parse_args()))
