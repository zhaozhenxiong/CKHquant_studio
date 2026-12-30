"""Audited ML comparisons on a frozen production recipe's two development folds only."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from my_strategy.core.paths import ARTIFACT_ROOT
from my_strategy.core.run_context import RunContext, stable_hash
from my_strategy.latent_quant import execution
from my_strategy.model_registry.registry import read_only_registry
from . import (expert_replay, flexible_study, latent_api, ml_evaluation, ml_policy,
               ml_rank, ml_regime, ml_swap, ml_tcn, rotation_lab, v2_ablation)
from .evidence_build import _lock
from .runner import write_json

HOME = ARTIFACT_ROOT / "ml_evolution"


def implementation():
    return flexible_study._implementation() | {p.name:expert_replay._sha(p) for p in (
        Path(__file__), *(Path(m.__file__) for m in (ml_evaluation, ml_policy, ml_rank, ml_swap,
                                                    ml_regime, ml_tcn, rotation_lab)))}


def address(model_id, package_id):
    return HOME / f"{stable_hash([model_id, package_id])}.json"


def _context(record, config, resume):
    if not resume:
        return v2_ablation.begin(record, "ml-evolution", config)
    folder = latent_api._run_folder(resume)
    meta = latent_api._read(folder / "metadata.json")
    old = meta["config"]
    if (meta["run_id"] != resume or meta["task"] != "ml-evolution"
            or stable_hash(old) != meta["config_hash"] or old["frozen_selection"] != record["selection_sha256"]
            or any(old[k] != v for k,v in config.items()) or old["periods"] != list(ml_rank.DEVELOPMENT)
            or latent_api._read(folder / "status.json").get("status") == "completed"):
        raise ValueError("只能续跑同版、同来源且未完成的研究。")
    return RunContext(**{k:meta[k] for k in RunContext.__dataclass_fields__})


def _rank(worker, panel, checkpoint, save):
    root = worker[-1]
    path = root / "reports" / "ml_ranking.json"
    if checkpoint.get("ranking"):
        if expert_replay._sha(path) != checkpoint["ranking"]:
            raise ValueError("已登记的排名摘要发生变化，不得覆盖。")
        report = latent_api._read(path)
        table = root / "signals" / "ml_rank.parquet"
        manifest = root / "models" / "ml_rank" / "manifest.json"
        if (expert_replay._sha(table) != report["score_sha256"] or
                expert_replay._sha(manifest) != report["manifest_sha256"]):
            raise ValueError("续跑排名快照校验失败。")
        for entry in latent_api._read(manifest)["models"]:
            if expert_replay._sha(expert_replay._file(root, entry["path"])) != entry["sha256"]:
                raise ValueError("已训练的模型文件发生变化。")
        data = pd.read_parquet(table)
        if not data[["date","stock","fold","base"]].equals(panel[["date","stock","fold","base"]]):
            raise ValueError("续跑评分面板错位。")
        cols = [f"{m}{h}" for m in ("rank","lgb","ridge") for h in ml_rank.PRIMARY]
        return report, ml_rank._signals(worker[1], panel, data[cols])
    report, scores = ml_rank.run(worker, seed=42, frame=panel)
    write_json(path, report)
    checkpoint["ranking"] = expert_replay._sha(path)
    save()
    return report, scores


def _comparison(worker, panel, signals, progress, checkpoint, save):
    """Resume after a completed replay only after verifying all of its signed outputs."""
    root = worker[-1]
    path = root / "reports" / "ml_comparison.json"
    if checkpoint.get("comparison"):
        if expert_replay._sha(path) != checkpoint["comparison"]:
            raise ValueError("已登记的回测摘要发生变化。")
        old = latent_api._read(path)
        for relative, digest in old["files"].items():
            if expert_replay._sha(expert_replay._file(root, relative)) != digest:
                raise ValueError("已登记的回测文件发生变化。")
        return old["result"]
    result = ml_evaluation.evaluate(worker, panel, signals, progress)
    paths = [root / "reports" / "ml_search.json", root / "reports" / "ml_ledgers.json",
             root / "signals" / "hedge.parquet", *sorted((root / "backtests").glob("*/evolution_*/*.parquet"))]
    write_json(path, dict(result=result, files={p.relative_to(root).as_posix():expert_replay._sha(p) for p in paths}))
    checkpoint["comparison"] = expert_replay._sha(path)
    save()
    return result


def _recent_decisions(root, stocks):
    """Store the most recent model-backed observation, with its own development date."""
    for fold in ml_rank.DEVELOPMENT:
        path = root / "backtests" / fold / "ml_swap_ML_00_double" / "decisions.parquet"
        if not path.exists():
            continue
        decisions = pd.read_parquet(path)
        recent = decisions.dropna(subset=["model_date"]).sort_values("date").drop_duplicates("stock", keep="last")
        for row in recent.itertuples():
            if row.stock in stocks:
                stocks[row.stock]["swap"] = dict(date=row.date.date().isoformat(), choice=row.choice,
                    replacement=row.replacement if pd.notna(row.replacement) else None, best_bps=float(row.best_bps))


def run(*, expected=None, checkpoint=None, save=lambda: None, notify=print):
    """Run one pinned study. Failed runs are recoverable and cannot publish results."""
    with read_only_registry():
        record, model = flexible_study._model(None)
    if expected and any(model[k] != expected[k] for k in ("model_id", "package_id")):
        raise ValueError("正式策略版本已变化，请重新发起研究。")
    checkpoint = {} if checkpoint is None else checkpoint
    code = implementation()
    evidence = execution.execution_evidence_identity()
    config = dict(model, implementation=code, execution_evidence=evidence,
                  portfolio=record["selected"]["portfolio"], expense_model=record["expense_model"],
                  initial_cash=record["initial_cash"], seed=42, budget=ml_evaluation.BUDGET,
                  horizons=list(ml_rank.HORIZONS), search=ml_evaluation.DOMAIN)
    ctx = _context(record, config, checkpoint.get("run_id"))
    root = ctx.run_dir()
    status = root / "status.json"
    checkpoint["run_id"] = ctx.run_id
    def progress(stage):
        checkpoint["stage"] = stage
        write_json(status, dict(run_id=ctx.run_id, status="running", stage=stage))
        save()
        notify(ctx.run_id + " · " + stage)
    try:
        progress("核对冻结策略、开发日历及成交证据")
        study = rotation_lab._private(flexible_study)
        study._init(ctx.run_id, record, flexible_study._implementation())
        worker = study._worker
        progress("训练多周期排序和回归对照")
        panel = ml_rank.panel(worker)
        rank, signals = _rank(worker, panel, checkpoint, save)
        progress("按时间顺序识别市场状态并检查异常")
        regime = ml_regime.run(panel, root, seed=42)
        progress("时序卷积模型 · 14 日对照")
        tcn, signals["tcn14"] = ml_tcn.run(panel, worker, seed=42)
        rank["rank"].append(tcn)
        progress("在线专家权重与协方差估计")
        perf = _comparison(worker, panel, signals, progress, checkpoint, save)
        del panel, signals
        progress("核验持有、减仓及换仓的账户净差")
        swap = ml_swap.run(ctx, record, worker=worker)
        progress("复核证据并归档研究结果")
        if code != implementation() or evidence != execution.execution_evidence_identity():
            raise ValueError("研究代码或成交证据变化，本次结果不发布。")
        with read_only_registry():
            if flexible_study._model(None)[1] != model:
                raise ValueError("期间正式版本已变更，研究只保留原始记录。")
        stocks = root / "reports" / "ml_stocks.json"
        _recent_decisions(root, rank["stocks"])
        write_json(stocks, rank.pop("stocks"))
        files = [root / "reports" / ("ml_" + key + ".json")
                 for key in ("ranking","ledgers","search","swap","stocks","comparison")] + [root / "signals" / "hedge.parquet"]
        rank["rank_top_n"] = rank.pop("top_n")
        report = dict(model, run_id=ctx.run_id, research_only=True, **rank, **perf, swap=swap, regime=regime,
                      code=code, evidence={p.relative_to(root).as_posix():expert_replay._sha(p) for p in files})
        summary = root / "reports" / "summary.json"
        write_json(summary, report)
        receipt = dict(status="completed", run_id=ctx.run_id, report_sha256=expert_replay._sha(summary))
        HOME.mkdir(exist_ok=True, parents=True)
        with _lock(HOME / "receipt.lock"):
            index = address(model["model_id"], model["package_id"])
            write_json(status, receipt)
            if latent_api._read(index).get("run_id", "") < ctx.run_id:
                write_json(index, receipt)
        return report
    except Exception as error:
        write_json(status, dict(status="failed", run_id=ctx.run_id, reason=str(error)))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    result = run()
    print("研究通过筛选的首名", result["winner"] or "暂无", "正式账户保持原策略")
