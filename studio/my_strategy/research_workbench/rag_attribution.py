"""Reconcile RAG and portfolio changes on development folds or a pinned historical replay."""

from __future__ import annotations

import argparse
from pathlib import Path

from my_strategy.core.run_context import create_run_context, stable_hash
from . import expert_full_rag_round as rounds, expert_full_rag_study as study, expert_replay
from . import production_backtest_run as replay
from .runner import write_json, _write_table


def contrasts(old: dict, chosen: dict) -> dict:
    """Generate the two-by-two comparison without changing the selected expert mix."""
    return {f"{label}_{weight}": params | {"knn_weight_pct": chosen["knn_weight_pct"], "rag_weight_pct": weight}
            for label, params in (("old", old), ("new", chosen))
            for weight in (0, chosen["rag_weight_pct"])}


def _development(record, context, arms):
    for field in ("standard", "trend"):
        source = record[field]
        identity, path, report, config = rounds._source(
            source["source_run_id"], source["rag_panel_run_id"], source["mode"])
        if (rounds._windows(identity) != record["development"]["windows"]
                or rounds._source_receipt(identity, path, report) != source):
            raise ValueError("开发窗口或专家文件与封存不符。")
        scores, _ = study.panel.load(identity["rag_panel_run_id"])
        engine = study.Replay(identity, path, report, config, scores, context.run_id)
        if stable_hash(sorted(engine.roster.index)) != record["universe_sha256"]:
            raise ValueError("名录发生变化。")
        for name, params in arms.items():
            for cost in study.COSTS:
                label = f"{field}_{name}"
                row = engine.summary(study.DEVELOPMENT, params, cost, archive=(context.run_dir(), label))
                yield f"{label}_{cost}", row | {"net_return": study._objective(row)}


def _history(record, context, arms, original):
    archive, settings = replay._inputs(original["settings"])
    if (not replay._historical(archive) or archive.metadata["round_id"] != record["run_id"]
            or archive.report["candidate"]["params"] != record["selected"]["params"]
            or archive.report["candidate"]["source_run_id"] != record["selected"]["source_run_id"]
            or archive.report["incumbent"] != record["incumbent"]):
        raise ValueError("回放和冻结轮次不匹配。")
    days = replay._full_window(archive, settings["start"], settings["end"], [])
    data, tape = replay._historical_inputs(archive, days, [])
    if stable_hash(sorted(data.roster.index)) != record["universe_sha256"]:
        raise ValueError("历史名录发生变化。")
    evidence = replay.load_market_evidence()
    scores = {}
    for name, params in dict(arms, incumbent=record["incumbent"]["params"]).items():
        origin = "baseline" if name == "incumbent" else "candidate"
        key = origin, params["rag_weight_pct"]
        if key not in scores:
            scores[key] = replay._historical_scores(data.frame, tape, origin, {"params": params})
        model = archive.report["candidate" if name.startswith("new_") else "incumbent"]
        spec = {"portfolio": replay._historical_portfolio(model), "cost_model": archive.report["expense_model"],
                "costs": archive.report["costs"]}
        for cost, skip in (("normal", 0), ("double", 0), ("normal", 1)):
            window = days[skip:]
            frame = data.frame.loc[data.frame["date"].isin(window)]
            result = replay._simulate_fold(data, frame, scores[key].loc[frame.index], window,
                context=context, settings=settings | {"cost": cost}, spec=spec, exposure=None, evidence=evidence, symbols=[])
            verified = replay._verify_ledger(result, window, initial_cash=settings["initial_cash"])
            label = f"{name}_{cost}_offset{skip}"
            folder = context.subdir("backtests") / label
            folder.mkdir(exist_ok=True)
            files = {}
            for table in ("daily", "orders", "trades", "positions", "decision_candidates", "decision_sessions"):
                path = folder / f"{table}.parquet"
                _write_table(path, result[table])
                files[table] = expert_replay._sha(path)
            metrics = result["metrics"]
            if not skip and cost == original["cost"] and (name == "incumbent" or params == record["selected"]["params"]):
                if abs(original["metrics"][origin]["net_return"] - metrics["total_return"]) > 1e-10:
                    raise ValueError("原始账户净值无法复现。")
            yield label, {"net_return": metrics["total_return"], "metrics": metrics, "files": files,
                          "verification": verified, "start": str(window[0].date()), "end": str(window[-1].date())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--replay-id", help="提供已完成的历史回放编号时仅做诊断，不进入选优。")
    args = parser.parse_args()
    record = rounds.load(args.round_id)
    original = replay.result(args.replay_id)[1] if args.replay_id else None
    old = record["incumbent"]["params"] if original else study.BASELINE
    arms = contrasts(old, record["selected"]["params"])
    config = {**vars(args), "contrasts": arms, "selection": record["selection_sha256"],
              "script_sha256": expert_replay._sha(Path(__file__)), "diagnostic_only": True}
    context = create_run_context(task="rag-attribution", as_of_date=record["request"]["as_of_date"],
                                 config=config, data_version=stable_hash(config))
    print(context.run_id, flush=True)
    results = {}
    try:
        rows = _history(record, context, arms, original) if original else _development(record, context, arms)
        for label, row in rows:
            results[label] = row
            print(label, row["net_return"], flush=True)
            write_json(context.subdir("reports") / "comparison.json", {"config": config, "results": results})
    except Exception as exc:
        write_json(context.run_dir() / "status.json", {"status": "failed", "error": str(exc)})
        raise
    write_json(context.run_dir() / "status.json", {"status": "completed", "run_id": context.run_id})


if __name__ == "__main__":
    main()
