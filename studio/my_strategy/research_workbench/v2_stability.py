"""Same-calendar historical diagnostics. No strategy registration or model selection."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant import execution
from my_strategy.latent_quant.runner import _verify_ledger
from . import expert_full_rag_round as rounds, expert_replay, production_backtest_run as replay
from .runner import _write_table, write_json


REPORT = "reports/v2_stability.json"
# The calibration grid is for separate development studies. No historical result enters it.
GRID = {"top_n": [5, 8, 10, 15, 20], "rebalance_days": [5, 10, 12, 15, 20],
        "max_weight": [.05, .10, .11, .15, .20], "max_industry_weight": [.15, .20, .25, .30, .35, .40],
        "cash_buffer": [0., .05, .1, .2, .3]}


def portfolio_grid() -> list[dict]:
    """Enumerate full-budget equal-weight plans, removing equivalent and impossible caps."""
    unique = {}
    for n, interval, cap, sector, cash in product(*GRID.values()):
        weight = (1 - cash) / n
        if weight > min(cap, sector) + 1e-12:
            continue
        unique.setdefault((n, interval, sector, cash), {
            "top_n": n, "rebalance_days": interval, "max_weight": cap,
            "max_industry_weight": sector, "cash_buffer": cash})
    return list(unique.values())


def anchored_signals(calendar: pd.DatetimeIndex, window: pd.DatetimeIndex, period: int,
                     offset: int) -> pd.DatetimeIndex:
    """Use the original replay's first session as phase zero, even if the view starts later."""
    if (not calendar.is_unique or not calendar.is_monotonic_increasing or len(window) < 2
            or period < 1 or not 0 <= offset < period):
        raise ValueError("无效的交易日历、调仓周期或偏移。")
    selected = calendar[(calendar >= window[0]) & (calendar <= window[-1])]
    if not selected.equals(window):
        raise ValueError("回放窗口必须是封存交易日历中的连续区间。")
    return calendar[offset::period].intersection(window[:-1])


def _align_daily(frame: pd.DataFrame, dates: pd.DatetimeIndex, capital: float, benchmark: pd.Series) -> pd.DataFrame:
    """Keep all sleeves on the same benchmark and in cash until the first scheduled close."""
    labels = dates.strftime("%Y-%m-%d")
    daily = frame.set_index("date")
    if daily.empty or not daily.index.equals(labels[-len(daily):]):
        raise ValueError("账户未覆盖至统一回放末日。")
    missing = len(labels) - len(daily)
    daily = daily.reindex(labels)
    if missing:
        leading = labels[:missing]
        daily.loc[leading, ["cash", "equity", "zero_recovery_equity"]] = capital
        daily.loc[leading, ["fees", "modeled_slippage_paid", "net_return", "market_value", "cash_flow",
                           "traded_notional", "turnover", "order_records", "fill_count", "target_exposure",
                           "listed_market_value", "stranded_delisted_value"]] = 0
        daily.loc[leading, "run_id"] = daily["run_id"].iloc[-1]
    daily["before_first_signal"] = np.arange(len(daily)) < missing
    returns = benchmark.loc[dates].to_numpy(copy=True)
    returns[0] = 0.
    daily["benchmark"] = capital * np.cumprod(1 + returns)
    return daily.rename_axis("date").reset_index()


def _combine(sleeves: list[dict], capital: float) -> dict:
    """Add independent cash and actual fills. Do not average returns or net trades across sleeves."""
    joined = {name: pd.concat([s[name].assign(sleeve=i) for i, s in enumerate(sleeves)], ignore_index=True)
              for name in ("trades", "orders", "positions")}
    fields = ["cash", "market_value", "equity", "benchmark", "fees", "modeled_slippage_paid",
              "cash_flow", "traded_notional", "order_records", "fill_count"]
    rows = pd.concat([s["daily"] for s in sleeves], ignore_index=True)
    daily = rows.groupby(["run_id", "date"], as_index=False)[fields].sum()
    previous = daily["equity"].shift(fill_value=capital)
    daily["net_return"] = daily["equity"] / previous - 1
    daily["turnover"] = daily["traded_notional"] / previous
    return joined | {"daily": daily}


def _summarize(account: dict, cash: float, baseline: float) -> dict:
    daily = account["daily"]
    curve = daily["equity"] / cash
    net = float(curve.iloc[-1] - 1)
    return {"net_return": net, "max_drawdown": float((curve / curve.cummax() - 1).min()),
            "excess_return": net - baseline, "fees": float(daily["fees"].sum()),
            "turnover": float(daily["turnover"].sum()), "slippage": float(daily["modeled_slippage_paid"].sum()),
            "trades": len(account["trades"]), "rejected": int(account["orders"]["status"].eq("rejected").sum()),
            "curve": curve.to_list()}


def distribution(rows: list[dict]) -> dict:
    values = np.array([r["net_return"] for r in rows], dtype=float)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("没有有效的完整偏移收益序列。")
    return {"mean": float(values.mean()), "std": float(values.std()), "median": float(np.median(values)),
            "best": float(values.max()), "worst": float(values.min()),
            "beat_rate": sum(r["excess_return"] > 0 for r in rows) / len(rows)}


def _save(context, name, account, days, cash, baseline, *, offset=None, first=None) -> dict:
    checks = _verify_ledger(account, days, initial_cash=cash)
    folder = context.subdir("backtests", name)
    hashes = {}
    for table in ("daily", "orders", "trades", "positions", "decision_sessions", "decision_candidates"):
        if table in account:
            path = folder / f"{table}.parquet"
            _write_table(path, account[table])
            hashes[table] = expert_replay._sha(path)
    return _summarize(account, cash, baseline) | {
        "account": name, "initial_cash": cash, "offset": offset, "first_signal": first,
        "verification": checks, "files": hashes}


def _execute(context, report, original, archive, calendar, days, data, scores, evidence):
    settings = original["settings"]
    capital = float(settings["initial_cash"])
    portfolio = report["portfolios"]
    period = report["period"]
    full = days.equals(calendar)
    base = replace(execution.StudyCostModel(**archive.report["expense_model"]),
                   commission=settings["commission_bps"] / 10_000, slippage=settings["slippage_bps"] / 10_000)
    for cost in ("normal", "double"):
        baseline = 0.

        def run(arm, name, phase, *, cash=capital, retain=None, sleeve=False):
            strategy = execution.Strategy(**portfolio[arm])
            signal_days = anchored_signals(calendar, days, strategy.rebalance_days, phase)
            sessions = days[days >= signal_days[0]]
            account = execution.simulate(
                data.frame, scores[arm], sessions, data.benchmark_returns, run_id=context.run_id,
                strategy=strategy, initial_cash=cash, retain_rank=retain, cost_multiplier=archive.report["costs"][cost],
                base_cost_model=base, market_status=data.market_status, roster=data.roster, market_evidence=evidence)
            if not pd.DatetimeIndex(account["decision_sessions"]["signal_date"]).equals(signal_days):
                raise ValueError("模拟调仓日期偏离冻结锚点。")
            account["daily"] = _align_daily(account["daily"], days, cash, data.benchmark_returns)
            result = _save(context, f"{cost}_{name}", account, days, cash, baseline, offset=phase,
                           first=signal_days[0].date().isoformat())
            if full and phase == 0 and not sleeve and retain is None and cost == settings["cost"]:
                if abs(original["metrics"][arm]["net_return"] - result["net_return"]) > 1e-10:
                    raise ValueError("零偏移账户不能重现原回放。")
            print(result["account"], result["net_return"], flush=True)
            if sleeve:
                return result, {k: account[k] for k in ("daily", "orders", "positions", "trades")}
            return result

        reference = run("baseline", "baseline", 0)
        baseline = reference["net_return"]
        reference["excess_return"] = 0.
        offsets = [run("candidate", f"offset_{i:02}", i) for i in range(period)]
        buffered = run("candidate", "buffered", 0, retain=report["retain_rank"])
        phases = report["sleeve_offsets"]
        allocations = [round(capital / len(phases), 2)] * (len(phases) - 1)
        allocations.append(capital - sum(allocations))
        results, sleeves = zip(*(run("candidate", f"sleeve_{p}", p, cash=cash, sleeve=True)
                                 for p, cash in zip(phases, allocations, strict=True)))
        combined = _combine(sleeves, capital)
        staggered = _save(context, f"{cost}_staggered", combined, days, capital, baseline,
                          first=results[0]["first_signal"]) | {"sleeves": list(results)}
        report["costs"][cost] = {
            "baseline": reference, "offsets": offsets, "distribution": distribution(offsets),
            "staggered": staggered, "buffered": buffered,
            "benchmark_return": float(combined["daily"]["benchmark"].iloc[-1] / capital - 1)}
        write_json(context.run_dir() / REPORT, report)


def _reference(round_id: str, model_id: str):
    """Bind the sealed default account without generating a user backtest or moving an alias."""
    from .expert_full_rag_confirmation import REPORT as rehearsal_report

    archive = replay.production_backtest._pinned(model_id, None)
    if not replay._historical(archive) or archive.metadata.get("round_id") != round_id:
        raise ValueError("封存历史回放与研究轮次不一致。")
    settings = replay._defaults(archive) | {"model_id": model_id}
    metrics = {arm: {"net_return": archive.report[lane][settings["cost"]]["total_return"]}
               for arm, lane in (("candidate", "selected"), ("baseline", "baseline"))}
    return expert_replay._file(archive.folder, rehearsal_report), {
        "settings": settings, "source": replay._identity(archive), "metrics": metrics,
        "run_id": archive.report["run_id"]}


def run_stability(round_id: str, replay_id: str | None = None, *, model_id=None, start=None, end=None) -> dict:
    """Compare all phases within an existing full-pool replay. Dates restrict the view only."""
    record = rounds.load(round_id)
    if bool(replay_id) == bool(model_id):
        raise ValueError("需要且只允许提供一个回放或封存模型。")
    path, original = replay.result(replay_id) if replay_id else _reference(round_id, model_id)
    replay_id = original["run_id"]
    archive, settings = replay._inputs(original["settings"])
    if (not replay._historical(archive) or archive.metadata["round_id"] != round_id
            or archive.report["candidate"]["params"] != record["selected"]["params"]
            or archive.report["candidate"]["source_run_id"] != record["selected"]["source_run_id"]
            or archive.report["incumbent"] != record["incumbent"]
            or original["source"]["execution_evidence"] != replay.execution_evidence_identity()):
        raise ValueError("账户来源、执行证据或专家参数与冻结轮次不一致。")
    calendar = replay._full_window(archive, settings["start"], settings["end"], [])
    if settings["end"] > archive.metadata["end"] or start and start < settings["start"] or end and end > settings["end"]:
        raise ValueError("只支持原封存回放范围内的窗口。")
    days = replay._full_window(archive, start or settings["start"], end or settings["end"], [])
    portfolios = {key: replay._historical_portfolio(archive.report[arm])
                  for key, arm in (("candidate", "candidate"), ("baseline", "incumbent"))}
    period = portfolios["candidate"]["rebalance_days"]
    if period < 3 or len(days) <= max(period, portfolios["baseline"]["rebalance_days"]):
        raise ValueError("窗口不足以覆盖各相位的首个成交日，或调仓周期短于三个交易日。")
    config = {"round_id": round_id, "source_run_id": replay_id, "model_id": settings["model_id"],
              "anchor": calendar[0].date().isoformat(), "period": period, "portfolios": portfolios,
              "sleeve_offsets": [0, period // 3, 2 * period // 3],
              "retain_rank": int(np.ceil(1.5 * portfolios["candidate"]["top_n"])),
              "start": days[0].date().isoformat(), "end": days[-1].date().isoformat(), "sessions": len(days),
              "settings": settings, "expense_model": archive.report["expense_model"], "cost_multipliers": archive.report["costs"],
              "replay_sha256": expert_replay._sha(path), "selection": record["selection_sha256"],
              "script_sha256": expert_replay._sha(Path(__file__)), "diagnostic_only": True,
              "execution_sha256": expert_replay._sha(Path(execution.__file__))}
    context = create_run_context(task="v2-stability", as_of_date=config["end"], config=config,
                                 data_version=stable_hash(config))
    print(context.run_id, flush=True)
    status = context.run_dir() / "status.json"
    write_json(status, {"run_id": context.run_id, "status": "running"})
    try:
        report = config | {"run_id": context.run_id, "dates": days.strftime("%Y-%m-%d").tolist(), "costs": {}}
        data, tape = replay._historical_inputs(archive, days, [])
        if stable_hash(sorted(data.roster.index)) != record["universe_sha256"]:
            raise ValueError("冻结股票池已变化。")
        scores = {name: replay._historical_scores(data.frame, tape, name, archive.report[model])
                  for name, model in (("candidate", "candidate"), ("baseline", "incumbent"))}
        del tape
        _execute(context, report, original, archive, calendar, days, data, scores, replay.load_market_evidence())
        write_json(status, {"run_id": context.run_id, "status": "completed",
                            "report_sha256": expert_replay._sha(context.run_dir() / REPORT)})
        return report
    except Exception as exc:
        write_json(status, {"run_id": context.run_id, "status": "failed", "error": str(exc)})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--replay-id", required=True)
    parser.add_argument("--start")
    parser.add_argument("--end")
    run_stability(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
