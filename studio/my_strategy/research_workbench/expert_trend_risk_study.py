"""Audit sealed drawdowns and replay predeclared SuperTrend risk rules."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant import execution
from my_strategy.latent_quant.runner import _verify_ledger

from . import expert_personal_replay as personal, expert_replay, expert_trend_comparison as comparison, latent_api
from .capco_industry_names import CAPCO_INDUSTRY_NAMES
from .runner import _write_table, write_json


KEYS = ["date", "stock"]
ARMS = ("incumbent", "same_pool", "conditioned")
DEVELOPMENT = ("oos_1", "oos_2", "oos_3")
VARIANTS = {
    "base_10d_industry15": (10, 0.15, False),
    "rebalance_5d": (5, 0.15, False),
    "rebalance_15d": (15, 0.15, False),
    "industry_12": (10, 0.12, False),
    "industry_10": (10, 0.10, False),
    "confirmed_daily_exit": (10, 0.15, True),
}
TOL = 1e-6
ATTRIBUTION_REPORT = "reports/expert_trend_drawdown_attribution.json"
RISK_REPORT = "reports/expert_trend_risk_study.json"


def _report(run_id: str) -> tuple[Path, dict, str]:
    root = latent_api._run_folder(run_id)
    status = latent_api._worker_status(run_id)
    if status.get("status") != "completed" or status.get("run_id") != run_id:
        raise ValueError("需要已完成的三组同口径对照。")
    path = expert_replay._file(root, comparison.REPORT)
    digest = expert_replay._sha(path)
    report = latent_api._read(path)
    if (report.get("run", {}).get("run_id") != run_id or report["run"].get("task") != comparison.TASK
            or report.get("cutoff_policy") != "historical_research" or expert_replay._sha(path) != digest):
        raise ValueError("同口径对照报告的运行身份或完整性无法校验。")
    return root, report, digest


def _ledgers(root: Path, account: dict) -> dict:
    tables = {}
    for name in ("daily", "positions", "orders", "trades"):
        meta = account["ledgers"][name]
        path = expert_replay._file(root, meta["file"])
        if expert_replay._sha(path) != meta["sha256"]:
            raise ValueError(f"归因账本哈希不符：{name}。")
        tables[name] = pd.read_parquet(path)
    return tables


def _attribution(tables: dict, start: str, end: str) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    daily = tables["daily"].set_index("date").sort_index()
    if not daily.index.is_unique:
        raise ValueError("归因账本含重复交易日。")
    daily = daily.loc[start:end].copy()
    if len(daily) < 2 or daily.index[0] != start or daily.index[-1] != end:
        raise ValueError("归因起止日必须是同一账本的实际收盘交易日。")
    positions = tables["positions"].loc[lambda x: x["date"].between(start, end)]
    positions = positions.set_index(KEYS)
    if not positions.index.is_unique:
        raise ValueError("归因持仓含重复股票日。")
    orders = tables["orders"].loc[lambda x: x["date"].gt(start) & x["date"].le(end)]
    trades = tables["trades"].loc[lambda x: x["date"].gt(start) & x["date"].le(end)].rename(columns={"symbol": "stock"})
    order_fills = orders.groupby(KEYS)["filled_shares"].sum()
    trade_fills = trades.groupby(KEYS)["shares"].sum()
    if not order_fills.subtract(trade_fills, fill_value=0).eq(0).all():
        raise ValueError("归因区间的订单成交股数与成交账本不一致。")

    stocks = positions.index.get_level_values("stock").union(trade_fills.index.get_level_values("stock")).unique()
    index = pd.MultiIndex.from_product([daily.index, stocks], names=KEYS)
    rows = positions[["market_value", "industry"]].reindex(index)
    rows["market_value"] = rows["market_value"].fillna(0.0)
    rows["industry"] = (rows["industry"].groupby(level="stock").ffill()
                        .fillna(orders.groupby(KEYS)["industry"].first()).fillna("unknown"))
    fields = ["cash_flow", "fee", "modeled_slippage_paid"]
    flows = trades.groupby(KEYS)[fields].sum().reindex(index, fill_value=0.0)
    rows = rows.join(flows)
    rows["marked_value_change"] = rows["market_value"].groupby(level="stock").diff()
    rows["net_pnl"] = rows["marked_value_change"] + rows["cash_flow"]
    rows["gross_pnl_before_cost"] = rows["net_pnl"] + rows["fee"] + rows["modeled_slippage_paid"]
    if not np.allclose(rows["market_value"].groupby(level="date").sum().reindex(daily.index, fill_value=0.0),
                       daily["market_value"], rtol=0, atol=TOL):
        raise ValueError("持仓估值无法重建账户市值。")
    rows = rows.loc[rows.index.get_level_values("date") > start].copy()
    for field, actual in (("cash_flow", daily["cash"].diff()), ("fee", daily["fees"]),
                          ("modeled_slippage_paid", daily["modeled_slippage_paid"])):
        attributed = rows[field].groupby(level="date").sum().reindex(daily.index[1:], fill_value=0.0)
        if not np.allclose(attributed, actual.iloc[1:], rtol=0, atol=TOL):
            raise ValueError(f"归因明细无法重建账户 {field}。")

    daily["attributed_pnl"] = rows["net_pnl"].groupby(level="date").sum().reindex(daily.index, fill_value=0.0)
    daily["equity_change"] = daily["equity"].diff().fillna(0.0)
    daily["unexplained"] = daily["equity_change"] - daily["attributed_pnl"]
    if not np.allclose(daily["unexplained"], 0.0, rtol=0, atol=TOL):
        raise ValueError("持仓与成交无法重建归因期的逐日净值变化。")
    beginning = float(daily["equity"].iloc[0])
    end_equity = float(daily["equity"].iloc[-1])
    fields = ["net_pnl", "gross_pnl_before_cost", "fee", "modeled_slippage_paid"]
    by_stock = rows.reset_index().groupby(["stock", "industry"], as_index=False)[fields].sum().sort_values("net_pnl")
    by_industry = rows.reset_index().groupby("industry", as_index=False)[fields].sum().sort_values("net_pnl")
    by_stock["industry_name"] = by_stock["industry"].map(CAPCO_INDUSTRY_NAMES).fillna(by_stock["industry"])
    by_industry["industry_name"] = by_industry["industry"].map(CAPCO_INDUSTRY_NAMES).fillna(by_industry["industry"])
    return {"start_equity": beginning, "end_equity": end_equity, "net_pnl": end_equity - beginning,
            "interval_return": end_equity / beginning - 1,
            "benchmark_return": float(daily["benchmark"].iloc[-1] / daily["benchmark"].iloc[0] - 1),
            "gross_pnl_before_cost": float(rows["gross_pnl_before_cost"].sum()),
            "fees": float(rows["fee"].sum()), "modeled_slippage": float(rows["modeled_slippage_paid"].sum()),
            "unexplained": float(daily["unexplained"].sum()), "max_daily_unexplained": float(daily["unexplained"].abs().max()),
            "filled_trades": len(trades), "order_statuses": orders["status"].value_counts().to_dict(),
            "stocks": by_stock.to_dict(orient="records"), "industries": by_industry.to_dict(orient="records")}, rows, daily


def _chart(path: Path, daily: dict[str, pd.DataFrame], conditioned: dict) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11.5, 7), layout="constrained")
    canvas = FigureCanvasAgg(figure)
    top, lower = figure.subplots(2, 1, height_ratios=(1.4, 1))
    for label, frame in daily.items():
        top.plot(pd.to_datetime(frame.index), (frame["equity"] / frame["equity"].iloc[0] - 1) * 100, label=label)
    top.axhline(0, color="#94a3b8", linewidth=0.7)
    top.set_ylabel("Net return from start (%)")
    top.legend(frameon=False, ncol=3)
    top.grid(axis="y", alpha=0.25)
    stocks = conditioned["stocks"][:8]
    lower.barh([f"{stock['stock']} ({stock['industry']})" for stock in stocks],
               [stock["net_pnl"] / 1000 for stock in stocks], color="#be4f5b")
    lower.invert_yaxis()
    lower.set_xlabel("Stock contribution (CNY thousands, net of costs)")
    lower.grid(axis="x", alpha=0.25)
    canvas.print_png(path)


def attribute(*, comparison_run: str, start: str, end: str, cost: str = "double") -> Path:
    origin, source, digest = _report(comparison_run)
    accounts = source["costs"][cost]["folds"][comparison.CONFIRMATION]["strategies"]
    identity = {"source_run_id": comparison_run, "source_report_sha256": digest, "start": start, "end": end,
                "cost": cost, "ledger_sources": {arm: accounts[arm]["ledgers"] for arm in ARMS},
                "attribution_code_sha256": expert_replay._sha(Path(__file__)),
                "scope": "sealed_historical_attribution_only"}
    context = create_run_context(task="expert-trend-drawdown-attribution", as_of_date=end, config=identity, data_version=digest)
    results, day_ledgers = {}, {}
    for arm in ARMS:
        metrics, stocks, daily = _attribution(_ledgers(origin, accounts[arm]), start, end)
        root = context.subdir("validation", arm)
        _write_table(root / "stock_date_attribution.parquet", stocks.reset_index())
        _write_table(root / "daily_reconciliation.parquet", daily.reset_index())
        results[arm], day_ledgers[arm] = metrics, daily
    chart = context.subdir("reports") / "drawdown_attribution.png"
    _chart(chart, day_ledgers, results["conditioned"])
    path = context.run_dir() / ATTRIBUTION_REPORT
    write_json(path, {"run": context.to_dict(), **identity, "accounts": results,
                      "chart": chart.relative_to(context.run_dir()).as_posix()})
    write_json(context.run_dir() / "status.json", {"run_id": context.run_id, "status": "completed", "report": ATTRIBUTION_REPORT})
    return path


def _verified_development(source: dict) -> tuple:
    requested = source["development"]
    accounts = source["sources"]
    incumbent, candidate = (comparison._source(row["source_run_id"], row["model_version"], requested["start"],
                       requested["end"], row["initial_cash"]) for row in (accounts["incumbent"], accounts["conditioned"]))
    for name, replay in (("incumbent", incumbent), ("conditioned", candidate)):
        expected = accounts[name]
        if (replay.signature["datasets"] != expected["datasets"]
                or replay.signature["source_report_sha256"] != expected["source_report_sha256"]
                or asdict(replay.strategy) != source["strategy"]):
            raise ValueError("因果风险对照必须沿用归档的模型、数据和完整组合参数。")
    if execution.execution_evidence_identity() != source["execution_evidence"]:
        raise ValueError("风险对照的撮合证据与归档比较不一致。")
    frame, market, sessions, bench, _, score, _ = comparison._matched_tapes(incumbent, candidate)
    trained_frame, _, _, _, _ = personal._common_tape(candidate)
    direction = trained_frame.set_index(KEYS)["conditioned_st_direction"].reindex(pd.MultiIndex.from_frame(frame[KEYS]))
    decline = direction.eq(-1).set_axis(frame.index)
    windows = comparison._windows(sessions, candidate.timeline)
    if comparison._period(sessions) != requested or tuple(windows) != DEVELOPMENT or not comparison._matches_training_folds(windows, candidate.timeline):
        raise ValueError("风险回放需要三个完全匹配的开发折。")
    if any(comparison._period(windows[name]) != source["costs"]["double"]["folds"][name]["window"] for name in DEVELOPMENT):
        raise ValueError("风险回放的开发折区间与封存报告不一致。")
    return incumbent, candidate, frame, market, sessions, bench, score, decline, windows


def _risk_metrics(daily: pd.DataFrame, positions: pd.DataFrame) -> dict:
    account = daily.set_index("date")["equity"]
    if positions.empty:
        maximum = 0.0
    else:
        exposure = positions.groupby(["date", "industry"], dropna=False)["market_value"].sum()
        maximum = float(exposure.div(exposure.index.get_level_values("date").map(account)).max())
    return {"mean_cash_share": float((daily["cash"] / daily["equity"]).mean()),
            "mean_realized_exposure": float((daily["market_value"] / daily["equity"]).mean()),
            "max_realized_industry_weight": maximum}


def _match_baseline(proof: dict, actual: dict) -> None:
    for key in ("total_return", "benchmark_return", "max_drawdown", "trade_count", "fees", "mean_daily_turnover"):
        if not np.isclose(actual[key], proof[key], rtol=0, atol=TOL):
            raise ValueError(f"风险基线未复现封存账本：{key}。")


def replay(*, comparison_run: str) -> Path:
    _, source, digest = _report(comparison_run)
    incumbent, candidate, frame, market, sessions, benchmark, scores, declines, folds = _verified_development(source)
    costs = {cost: asdict(execution.scaled_study_cost(incumbent.config["cost_multipliers"][cost], incumbent.cost)) for cost in comparison.COSTS}
    if costs != source["execution_costs"]:
        raise ValueError("风险回放的常规和双倍成本与归档比较不一致。")
    evidence = execution.load_market_evidence()
    identity = {"source_comparison_run": comparison_run, "source_comparison_sha256": digest,
                "incumbent": incumbent.signature, "conditioned": candidate.signature,
                "requested": source["development"], "execution_costs": costs, "variants": VARIANTS,
                "scope": "development_only_risk_diagnostics", "execution_evidence": source["execution_evidence"],
                "code_sha256": {"risk_study": expert_replay._sha(Path(__file__)),
                                "simulation": expert_replay._sha(Path(execution.__file__))}}
    context = create_run_context(task="expert-trend-risk-study", as_of_date=sessions[-1].date(), config=identity, data_version=digest)
    cash = incumbent.signature["initial_cash"]
    root = context.run_dir()
    status = root / "status.json"
    results = {}
    try:
        for name, (frequency, cap, daily) in VARIANTS.items():
            strategy = replace(incumbent.strategy, rebalance_days=frequency, max_industry_weight=cap)
            results[name] = {}
            for cost in comparison.COSTS:
                write_json(status, {"run_id": context.run_id, "status": "running", "variant": name, "cost": cost})
                output = {}
                for window, days in {"development_combined": sessions, **folds}.items():
                    result = execution.simulate(frame, scores, days, benchmark,
                        run_id=f"{context.run_id}-{name}-{cost}-{window}", initial_cash=cash, strategy=strategy,
                        market_status=market, roster=incumbent.roster, base_cost_model=incumbent.cost,
                        cost_multiplier=incumbent.config["cost_multipliers"][cost], market_evidence=evidence,
                        daily_exit=declines if daily else None)
                    verification = _verify_ledger(result, days, initial_cash=cash)
                    metrics = result["metrics"] | _risk_metrics(result["daily"], result["positions"])
                    if name == "base_10d_industry15":
                        proof = source["costs"][cost]
                        reference = proof["combined"] if window == "development_combined" else proof["folds"][window]["strategies"]
                        _match_baseline(reference["conditioned"]["metrics"], metrics)
                    ledger_root = context.subdir("backtests", name, cost, window)
                    ledgers = {}
                    for table in ("daily", "orders", "positions", "trades"):
                        path = ledger_root / f"{table}.parquet"
                        _write_table(path, result[table])
                        ledgers[table] = {"file": path.relative_to(root).as_posix(), "sha256": expert_replay._sha(path)}
                    output[window] = {"metrics": metrics, "verification": verification, "ledgers": ledgers}
                output["median_development_excess"] = float(median(output[fold]["metrics"]["excess_return"] for fold in DEVELOPMENT))
                results[name][cost] = output
                write_json(context.subdir("reports") / "partial_metrics.json", {"variants": results})
        if execution.execution_evidence_identity() != identity["execution_evidence"]:
            raise ValueError("运行期间撮合证据发生变化。")
        path = root / RISK_REPORT
        write_json(path, {"run": context.to_dict(), **identity, "results": results})
    except Exception as error:
        write_json(status, {"run_id": context.run_id, "status": "failed", "error": str(error)})
        raise
    write_json(status, {"run_id": context.run_id, "status": "completed", "report": RISK_REPORT})
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("attribute", help="reconcile accounts on a fixed historical interval")
    audit.add_argument("--comparison-run", required=True)
    audit.add_argument("--start", required=True)
    audit.add_argument("--end", required=True)
    audit.add_argument("--cost", choices=comparison.COSTS, default="double")
    research = commands.add_parser("replay", help="replay fixed risk alternatives on the archived development folds")
    research.add_argument("--comparison-run", required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    print((attribute if command == "attribute" else replay)(**args))


if __name__ == "__main__":
    main()
