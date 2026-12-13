"""Audit the paired four-batch cost attribution before appending any research curves."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from . import expert_replay, latent_api, v2_center as center, v2_rebalance as rb
from . import v2_rebalance_review as review, v2_rotation_cost as rot
from .runner import write_json


def compare(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Pair on RAG, cost and offset. Ratio of medians and median of differences are distinct."""
    keys = ["weight", "cost", "offset"]
    table = pd.DataFrame(rows)
    if sorted(map(tuple, table[["method", "offset", "weight", "cost"]].values)) != sorted(rot.cases()):
        raise ValueError("必须完整配对 20 个起点、两档成本和两档 RAG。")
    if not np.allclose(table.total_cost, table.early_cost + table.exit_cost + table.regular_cost,
                       atol=1e-6, rtol=0) or not np.allclose(table.total_cost, table.fees + table.slippage,
                                                           atol=1e-6, rtol=0):
        raise ValueError("成本归因未对平。")
    base = table.loc[table.method.eq("four")].set_index(keys)
    fields = ["trades", "total_cost", "early_trades", "early_cost", "net_return", "cost_bp",
              "turnover", "drawdown", "invested", "zero_recovery"]
    table = table.join(base[fields].add_suffix("_old"), on=keys, validate="many_to_one")
    for field in fields:
        table[field + "_change"] = table[field] - table[field + "_old"]
    summary = []
    for (method, weight, cost), group in table.groupby(["method", *keys[:2]]):
        medians = group.drop(columns="offset").median(numeric_only=True).to_dict()
        summary.append({**medians, "method": method, "label": rot.LABELS[method], "weight": int(weight),
                        "cost": cost, "worst": float(group.net_return.min()),
                        "zero_worst": float(group.zero_recovery.min()),
                        "worst_drawdown": float(group.drawdown.min()),
                        "cheaper": int(group.total_cost_change.lt(-1e-6).sum()),
                        "lower_bp": int(group.cost_bp_change.lt(-1e-8).sum()),
                        "wins": int(group.net_return_change.gt(1e-12).sum()),
                        "losses": int(group.net_return.lt(0).sum())})
    return table.to_dict("records"), summary


def _audit(row: dict, **kwargs) -> dict:
    options = rb.METHODS["four"] if row["method"] == "four" else rot.METHODS[row["method"]]
    return review._audit_row(row, options=options, **kwargs)


def run(run_id: str, workers: int, publish: bool = False) -> str:
    root = latent_api._run_folder(run_id)
    config = latent_api._read(expert_replay._file(root, "metadata.json"))["config"]
    view, record, original, controls, policy = rot.reference(config["center_id"])
    report, digest = center._completed("rotation-cost", run_id, record)
    if (any(config[k] != v for k, v in policy.items()) or
            any(config[k] != v for k, v in report["settings"].items())):
        raise ValueError("成本实验与冻结来源或配置不符。")
    calendars, plan = review.inputs(original, view, record)
    rows = []
    anchors = []
    for row in report["experiments"]:
        key = row["offset"], row["weight"], row["cost"]
        old = controls[key]
        rot.check_scores(row, old["report"]["folds"])
        if row["method"] == "four":
            if row["offset"] != policy["anchor_offset"] or any(
                    row[k] != old[k] for k in ("curve", "trades", "fees", "slippage", "turnover")):
                raise ValueError("复跑基线与封存账户不一致。")
            anchors.append(row | {"run_id": run_id})
        else:
            rows.append(row | {"run_id": run_id})
    if sorted((r["weight"], r["cost"]) for r in anchors) != sorted(
            (w, c) for w in (0, 5) for c in rb.ab.COSTS):
        raise ValueError("四个复跑基线未完整核对。")
    worker = partial(_audit, plan=plan, calendars=calendars, capital0=record["initial_cash"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        entries = list(pool.map(worker, [*controls.values(), *rows, *anchors], chunksize=2))
    details, summary = compare(entries[:-len(anchors)])
    by_mode = {(row["mode"], row["cost"]): row for row in details}
    for duplicate in entries[-len(anchors):]:
        old = by_mode[duplicate["mode"], duplicate["cost"]]
        if any(v != old[k] for k, v in duplicate.items() if k != "run_id"):
            raise ValueError("复跑基线的逐笔归因与历史记录不一致。")
    provenance = {"run_id": run_id, "report_sha256": digest, "research_only": True,
                  "review_code": {Path(p).name: expert_replay._sha(Path(p)) for p in
                                  (__file__, review.__file__, review.risk.__file__, rot.__file__)}}
    ctx = create_run_context(task="v2-rotation-cost-review", as_of_date=view["end"],
                             config=provenance, data_version=stable_hash(provenance))
    print(ctx.run_id, flush=True)
    folder = ctx.subdir("reports")
    payload = {"run_id": ctx.run_id, "inputs": provenance, "start": view["start"], "end": view["end"],
               "plan": plan, "initial_cash": record["initial_cash"], "labels": rot.LABELS,
               "anchors": len(anchors), "comparison": summary, "results": details}
    write_json(folder / "summary.json", payload)
    for name in ("results", "comparison"):
        path = folder / (name + ".tmp")
        pd.DataFrame(payload[name]).to_csv(path, encoding="utf-8-sig", index=False)
        path.replace(folder / (name + ".csv"))
    published = None
    if publish:
        focus = {r["method"]: r for r in summary if (r["weight"], r["cost"]) == rb.PRIMARY}
        note = ("四批轮动每 5 日轮换 2 个名额。未到期持仓可仅按风控减仓，或在权重偏差超过 2 个百分点时调整。"
                "RAG 5% 双倍成本下，20 个起点的未到期调整成交中位数为 " +
                "，".join(f"{label} {focus[m]['early_trades']:g} 笔" for m, label in rot.LABELS.items()) +
                "。图表和账本仅展示首日起算的账户。")
        published = review._publish(view, report | {"experiments": rows}, ctx.run_id, summary,
                                    labels=rot.LABELS, cost_note=note)
    write_json(ctx.run_dir() / "status.json", {"status": "completed", "published": published,
               "report_sha256": expert_replay._sha(folder / "summary.json")})
    print(published, flush=True)
    return ctx.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--publish", action="store_true")
    run(**vars(parser.parse_args()))
