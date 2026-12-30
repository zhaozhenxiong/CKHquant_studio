"""Development-only warning, liquidity and flexible-rotation comparisons on a frozen recipe."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import pandas as pd

from my_strategy.core.paths import ARTIFACT_ROOT
from my_strategy.core.run_context import stable_hash
from my_strategy.latent_quant import execution, flexible_replay
from my_strategy.latent_quant.flexible import Flexible
from my_strategy.latent_quant.runner import _verify_ledger
from . import expert_replay, flexible_study as study, latent_api, risk_warning_audit, risk_warning_evidence, v2_ablation as ab
from .evidence_build import _lock
from .risk_warning_evidence import lookup as _lookup
from .runner import _write_table, write_json

ARMS = ("baseline", "exclude_st", "liquidity", "flexible")
HOME = ARTIFACT_ROOT / "risk_warning_pair"
PARTICIPATION_FACTOR = .5
POLICY = Flexible()
COUNTS = ("required", "warning", "ordinary", "unknown")


def _totals(batches):
    return {name: sum(batch[name] for batch in batches) for name in COUNTS}


def _screen(ctx, fold, tape, signal, strategy, book):
    """Reconcile all possible entrants. Non-periodic days belong only to the flexible variant."""
    ranked, _ = flexible_replay._rankings(tape.frame, signal, strategy, None)
    batches, extra, removed, missing, secondary = [], [], [], [], []
    for index, day in enumerate(tape.sessions[:-1]):
        candidates = ranked.get(day)
        if candidates is None or candidates.empty:
            continue
        date = day.date().isoformat()
        regular = index % strategy.rebalance_days == 0
        groups = {}
        for stock in candidates.stock:
            state = book.status(date, stock)
            groups.setdefault(stock[-2:], []).append((date, stock, state))
            if state == "unknown":
                (missing if regular else secondary).append((date, stock))
            elif state != "normal":
                removed.append((date, stock, regular))
        counts = []
        for exchange, entries in sorted(groups.items()):
            unknown = sum(state == "unknown" for _, _, state in entries)
            ordinary = sum(state == "normal" for _, _, state in entries)
            counts.append(dict(fold=fold, date=date, exchange=exchange, required=len(entries),
                               ordinary=ordinary, unknown=unknown, warning=len(entries)-unknown-ordinary))
            if regular:
                path = ctx.subdir("validation", "batches") / f"{fold}_{date}_{exchange}.csv"
                _write_table(path, pd.DataFrame([book.proof(date, stock) for _, stock, _ in entries]))
                counts[-1].update(file=f"validation/batches/{path.name}", sha256=expert_replay._sha(path))
        if not any(row["ordinary"] or row["unknown"] for row in counts):
            raise ValueError(f"{date} 所有候选均被排除，暂停复验，避免误作沿用原持仓。")
        (batches if regular else extra).extend(counts)
    if not batches:
        raise ValueError("未找到可核验的调仓候选。")
    excluded = [(date, stock) for date, stock, regular in removed if regular]
    for name, records in (("missing.csv", missing), ("excluded.csv", excluded),
                          ("flexible_missing.parquet", secondary)):
        if records:
            _write_table(ctx.subdir("validation") / f"{fold}_{name}",
                         pd.DataFrame(records, columns=["date", "stock"]))
    stats = dict(required=_totals(batches)["required"], excluded=len(excluded), missing=len(missing))
    filtered = None
    if not missing and not secondary:
        mask = pd.MultiIndex.from_frame(tape.frame[["date", "stock"]]).isin(
            [(pd.Timestamp(date), stock) for date, stock, _ in removed])
        filtered = signal.reindex(tape.frame.index).mask(mask)
    return stats, batches, extra, filtered


def _metrics(result):
    daily, positions = result["daily"], result["positions"]
    metrics = result["metrics"]
    groups = positions.groupby(["date", "industry"], dropna=False).market_value.sum()
    peak = 0. if groups.empty else (groups / daily.set_index("date").equity).max()
    rejects = metrics["rejected_order_count"] + metrics["pretrade_rejected_count"]
    return dict(metrics, rejection_rate=rejects / metrics["order_count"] if metrics["order_count"] else None,
                max_industry_weight=float(peak), worst_daily_return=float(daily.net_return.iloc[1:].min()))


def _simulation(ctx, tape, replay, scores, strategy, cost, evidence, cache, policy=None):
    result = flexible_replay.simulate(
        tape.frame, scores, tape.sessions, tape.benchmark.loc[tape.sessions], run_id=ctx.run_id,
        strategy=strategy, initial_cash=replay.cash, cost_multiplier=ab.study.COSTS[cost],
        base_cost_model=replay.cost, market_status=tape.status, roster=tape.roster,
        market_evidence=evidence, market_cache=cache, flexible=policy)
    return result, _verify_ledger(result, tape.sessions, initial_cash=replay.cash)


def _pair(ctx, record, replay, inputs, lookup):
    strategy = execution.Strategy(**record["selected"]["portfolio"])
    lookup.catalog = replay.evidence
    coverage, scores, batches, extra = {}, {}, [], []
    for fold in ab.study.DEVELOPMENT:
        tape, signal, _ = inputs[fold]
        stats, rows, daily, scores[fold] = _screen(ctx, fold, tape, signal, strategy, lookup)
        coverage[fold] = stats
        batches.extend(rows)
        extra.extend(daily)
    summary = dict(run_id=ctx.run_id, research_only=True, coverage=coverage, experiments=[], batches=batches,
                   totals=dict(_totals(batches), batches=len(batches)), flexible_coverage=_totals(extra),
                   execution_coverage=dict(status="waiting_signals"), unverified_hints=lookup.hints)
    if extra:
        _write_table(ctx.subdir("validation") / "flexible_batches.csv", pd.DataFrame(extra))
    if summary["totals"]["unknown"] or summary["flexible_coverage"]["unknown"]:
        return dict(summary, status="blocked", reason="缺少调仓日或灵活调仓候选的时点证明，见 validation。未运行回测。")

    # First verify the original immutable ledger. Every experimental arm then sees the
    # same augmented opening evidence. No opening observation can change a prior rank.
    pending, openings, diagnostics = [], set(), {}
    for fold in ab.study.DEVELOPMENT:
        tape, baseline, _ = inputs[fold]
        anchor, _ = _simulation(ctx, tape, replay, baseline, strategy, "double", replay.evidence, None)
        study._anchor(record, fold, anchor)
        cache = {}
        for cost in ab.COSTS:
            for arm in ARMS:
                params = (replace(strategy, participation=strategy.participation * PARTICIPATION_FACTOR)
                          if arm == "liquidity" else strategy)
                signal = baseline if arm == "baseline" else scores[fold]
                result, checks = _simulation(ctx, tape, replay, signal, params, cost, lookup, cache,
                                             POLICY if arm == "flexible" else None)
                checks["frozen_ledger"] = True
                if arm == "baseline" and cost == "double":
                    diagnostics[fold] = dict(
                        frozen_net_return=anchor["metrics"]["total_return"],
                        augmented_net_return=result["metrics"]["total_return"],
                        same_trades=anchor["trades"].equals(result["trades"]))
                orders = result["orders"]
                states = []
                for order in orders.itertuples():
                    state = lookup.status(order.date, order.stock, opening=True)
                    openings.add((order.date, order.stock))
                    states.append(state)
                orders["opening_warning_state"] = states
                pending.append((fold, cost, arm, result, checks))
    table = (pd.DataFrame([lookup.proof(day, stock, opening=True) for day, stock in sorted(openings)])
             if openings else pd.DataFrame(columns=["date", "stock", "status"]))
    _write_table(ctx.subdir("validation") / "execution_status.csv", table)
    missing = int(table.status.eq("unknown").sum())
    ordinary = int(table.status.eq("normal").sum())
    summary["execution_coverage"] = dict(status="blocked" if missing else "completed", required=len(table),
                                         ordinary=ordinary, warning=len(table)-ordinary-missing, unknown=missing)
    if missing:
        return dict(summary, status="blocked", reason="次日开盘委托存在未知警示状态，仅输出核验清单，未发布实验指标。")
    summary["evidence_effect"] = diagnostics
    for fold, cost, arm, result, checks in pending:
        files = {}
        for key in ("daily", "orders", "trades", "positions", "flexible_events"):
            path = ctx.subdir("backtests", fold, cost, arm) / f"{key}.parquet"
            _write_table(path, result[key])
            files[key] = expert_replay._sha(path)
        orders = result["orders"]
        limits = risk_warning_audit.summarize(orders)
        limits["ordinary_status_fills"] = int((orders.filled_shares.gt(0) &
                                                orders.opening_warning_state.eq("normal")).sum())
        limits["unknown_status_fills"] -= limits["ordinary_status_fills"]
        summary["experiments"].append(dict(fold=fold, cost=cost, arm=arm, metrics=_metrics(result),
                                           verification=checks, files=files, execution_limits=limits))
    return dict(summary, status="completed")


def _index(model_id: str, package_id: str) -> Path:
    return HOME / (stable_hash([model_id, package_id]) + ".json")


def _publish(root: Path, report: dict) -> None:
    """Store a diagnostic receipt only, without touching strategy selections."""
    path = root / "reports" / "summary.json"
    write_json(path, report)
    receipt = dict(run_id=report["run_id"], status=report["status"], report_sha256=expert_replay._sha(path))
    write_json(root / "status.json", receipt)
    index = _index(report["model_id"], report["package_id"])
    HOME.mkdir(parents=True, exist_ok=True)
    with _lock(HOME / "receipt.lock"):
        if latent_api._read(index).get("run_id", "") < report["run_id"]:
            write_json(index, receipt)


def overview(model_id: str, package_id: str) -> dict:
    """Return the exact account's audited summary only. Never initiate work on page reads."""
    try:
        receipt = latent_api._read(_index(model_id, package_id))
        if not receipt:
            return {"status": "pending"}
        root = latent_api._run_folder(receipt["run_id"])
        path = root / "reports" / "summary.json"
        if (receipt["status"] not in {"blocked", "completed"} or receipt != latent_api._read(root / "status.json")
                or receipt["report_sha256"] != expert_replay._sha(path)):
            return {"status": "unverified"}
        report = latent_api._read(path)
        if (report["model_id"] != model_id or report["package_id"] != package_id or report["research_only"] is not True
                or report["run_id"] != receipt["run_id"] or report["status"] != receipt["status"]):
            return {"status": "unverified"}
        return {"reason": report.get("reason", ""), **{k: report[k] for k in (
            "status", "run_id", "totals", "batches", "flexible_coverage", "execution_coverage")}}
    except (OSError, ValueError, KeyError, TypeError, latent_api.RouteError):
        return {"status": "unverified"}


def run(model_id: str | None = None, status_csv: Path | None = None, evidence_manifest: Path | None = None) -> dict:
    """Run in a standalone process on frozen development folds only. No publication or promotion."""
    record, model = study._model(model_id)
    raw = status_csv.read_bytes() if status_csv is not None else None
    code = study._implementation()
    config = dict(model, code=code, comparison_code=expert_replay._sha(Path(__file__)),
                  evidence_code=expert_replay._sha(Path(risk_warning_evidence.__file__)),
                  arms=list(ARMS), liquidity_participation_factor=PARTICIPATION_FACTOR, flexible=asdict(POLICY),
                  selection=ab.rounds.selected_source(record), portfolio=record["selected"]["portfolio"],
                  initial_cash=record["initial_cash"], expense_model=record["expense_model"],
                  execution_evidence=execution.execution_evidence_identity(),
                  status_sha256=sha256(raw).hexdigest() if raw is not None else None,
                  evidence_manifest_sha256=expert_replay._sha(evidence_manifest) if evidence_manifest else None)
    ctx = ab.begin(record, "risk-warning-pair", config)
    status = ctx.run_dir() / "status.json"
    write_json(status, dict(status="running", run_id=ctx.run_id))
    try:
        lookup = _lookup(raw, evidence_manifest)
        if lookup.manifest_sha256 != config["evidence_manifest_sha256"]:
            raise ValueError("核验期间原件清单发生变化。")
        study._init(ctx.run_id, record, code)
        replay, inputs, _, _ = study._worker
        result = _pair(ctx, record, replay, inputs, lookup)
        _publish(ctx.run_dir(), {**config, **result})
        return result
    except Exception as exc:
        write_json(status, dict(status="failed", run_id=ctx.run_id, reason=type(exc).__name__))
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model-id", help="已冻结的全量 RAG 模型，默认读取当前执行版本。")
    cli.add_argument("--status-csv", type=Path, help="逐日 date,stock,risk_warning,available_at,source_url,source_sha256,effective_from,effective_through")
    cli.add_argument("--evidence-manifest", type=Path, help="本地原件清单 JSON，sources 数组含 file、url、sha256。")
    args = cli.parse_args()
    summary = run(args.model_id, args.status_csv, args.evidence_manifest)
    print(summary["run_id"], summary["status"], summary["totals"], summary.get("reason", ""))
    raise SystemExit(0 if summary["status"] == "completed" else 2)
