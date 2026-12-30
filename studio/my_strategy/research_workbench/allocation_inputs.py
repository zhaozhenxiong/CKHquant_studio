"""Freeze the existing development scores and point-in-time sizing inputs, without retraining."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.validation.leakage import validate_feature_columns_no_lookahead
from . import expert_replay, latent_api, trend_release, v2_ablation as ab, v2_center, v2_fusion
from .runner import _write_table, write_json

KEYS = ["date", "stock"]
DEV = ab.study.DEVELOPMENT
sha = expert_replay._sha


def completed(run_id: str, task: str) -> tuple[Path, dict, str]:
    root = latent_api._run_folder(run_id)
    receipt = latent_api._read(expert_replay._file(root, "status.json"))
    meta = latent_api._read(expert_replay._file(root, "metadata.json"))
    if (receipt.get("status") != "completed" or receipt.get("run_id") != run_id
            or meta["task"] != task or meta["run_id"] != run_id
            or ab.stable_hash(meta["config"]) != meta["config_hash"]):
        raise ValueError("需要已封存的同轮研究记录。")
    digest = receipt["report_sha256"]
    result = latent_api._read(v2_center._verified(root, "reports/summary.json", digest))
    if result["run_id"] != run_id or result.get("development_only") is not True:
        raise ValueError("组合实验仅允许同一运行的开发窗口。")
    return root, result, digest


def derived(table: pd.DataFrame) -> pd.DataFrame:
    """Rerank ONLY the leading 30, preserving the exact scores outside and the original score set."""
    out = table.copy()
    order = out.sort_values(["date", "off", "stock"], ascending=[True, False, True])
    head = order.groupby("date", sort=False).head(30).copy()
    head["priority"] = .85 * head.off + .15 * head.trend.fillna(head.off)
    reranked = head.sort_values(["date", "priority", "stock"], ascending=[True, False, True])
    out["rerank"] = out.off
    out.loc[reranked.index, "rerank"] = head.off.to_numpy()
    # Under a drawdown regime, fall back to the same experts without the trend leg.
    out["adaptive"] = out.multi.where(~out.state.str.startswith("下跌"), out.off)
    out["confidence"] = (.68 * out.knn_confidence + .32 * out.multi_confidence).clip(0, 1)
    out["risk"] = out.state.str.contains("高波动") & out.state.str.endswith("普跌")
    return out.drop(columns=["state", "knn_confidence", "multi_confidence"])


def prepare(development_id: str) -> str:
    root, r, digest = completed(development_id, "trend-development")
    record = ab.rounds.load(r["round_id"])
    receipt = latent_api._read(root / "status.json")
    receipt.pop("status")
    trend_release.verified({"trend_policy": receipt, "sources": {
        "experts": r["expert_id"], "cases": r["case_id"]}}, record)
    config = {"development_id": development_id, "development_sha256": digest,
              "code": sha(Path(__file__)), "score_version": r["code"]["research_workbench/v2_fusion.py"]}
    ctx = ab.begin(record, "allocation-inputs", config)
    print(ctx.run_id, flush=True)
    try:
        replay = ab.inputs(record, ctx)
        frame = pd.read_parquet(v2_center._verified(root, "signals/base.parquet", r["base_sha256"]))
        dates = pd.DatetimeIndex([day for p in DEV for day in replay.tapes(p).sessions])
        if (not pd.DatetimeIndex(sorted(frame.date.unique())).equals(dates)
                or set(frame.fold) != set(DEV) or frame.duplicated(KEYS).any()
                or frame.loc[frame.target.notna(), "label_end"].max() > dates[-1]):
            raise ValueError("评分或成熟标签越过开发期。")
        out = frame[[*KEYS, "state", "knn_confidence", "multi_confidence"]].copy()
        for mode in ("multi", "continuous", "off"):
            path = v2_center._verified(root, f"signals/{mode}.parquet", r["experiments"][mode]["sha256"])
            parts = pd.read_parquet(path, columns=[*KEYS, "trend"])
            f = frame.merge(parts, on=KEYS, how="left", validate="one_to_one")
            if f.trend.count() != parts.trend.count() or not f[KEYS].equals(frame[KEYS].reset_index(drop=True)):
                raise ValueError("趋势和全池股票日不一致。")
            out[mode] = v2_fusion.blend(f).regime.to_numpy()
            if mode == "multi":
                out["trend"] = f.trend.to_numpy()
        out = derived(out)
        vol = pd.read_parquet(replay.files["panel.parquet"], columns=[*KEYS, "volatility_20d"],
                              filters=[("date", ">=", dates[0]), ("date", "<=", dates[-1])])
        out = out.merge(vol, on=KEYS, how="left", validate="one_to_one").rename(columns={"volatility_20d": "volatility"})
        if (not np.isfinite(out[["multi", "continuous", "off", "rerank", "adaptive"]]).all().all()
                or not validate_feature_columns_no_lookahead(list(out), label_columns=["target","label_end"])["ok"]):
            raise ValueError("组合输入含标签或无效评分。")
        files = {}
        for fold in DEV:
            tape = replay.tapes(fold)
            panel = tape.frame[KEYS].merge(out, on=KEYS, how="left", validate="one_to_one")
            path = ctx.subdir("signals") / f"{fold}.parquet"
            _write_table(path, panel)
            files[fold] = sha(path)
        report = ctx.subdir("reports") / "summary.json"
        write_json(report, {**config, "run_id": ctx.run_id, "round_id": record["run_id"], "files": files,
                            "start": str(dates[0].date()), "end": str(dates[-1].date()),
                            "development_only": True, "params": r["params"], "rows": len(out)})
        write_json(ctx.run_dir() / "status.json", {"status": "completed", "run_id": ctx.run_id,
                                                   "report_sha256": sha(report)})
        return ctx.run_id
    except Exception as error:
        write_json(ctx.run_dir() / "status.json", {"status": "failed", "message": str(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-id", required=True)
    prepare(**vars(parser.parse_args()))
