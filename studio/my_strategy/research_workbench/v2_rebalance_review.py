"""Audit P7 timing, holdings, decision records and published development-only comparisons."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pyarrow as pa

from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant.runner import _verify_ledger
from . import expert_lifecycle_checks as risk, expert_replay, latent_api
from . import v2_ablation as ab, v2_center as center, v2_joint as joint, v2_rebalance as rb
from . import v2_rebalance_control as control
from .runner import write_json


def _check_schedule(account: dict, plan: dict, options: dict, days: pd.DatetimeIndex) -> set[tuple[str, str]]:
    """Verify target sets using actual holdings at the close, without assuming every order fills."""
    period = plan["rebalance_days"]
    count = options.get("rotation_batches", 1)
    step = period // count
    delay = options.get("entry_delay")
    expected = days[:-1:step]
    if delay:
        expected = expected.union(days[delay:-1:period])
    if not pd.DatetimeIndex(account["decision_sessions"].signal_date).equals(expected):
        raise ValueError("真实信号日期与预设调仓日不符。")
    candidates = account["decision_candidates"]
    selected = candidates.loc[candidates.target_weight.gt(0)]
    board = selected.groupby(["signal_date", "board"], dropna=False).target_weight.sum()
    if board.gt(plan["max_board_weight"] + 1e-12).any():
        raise ValueError("目标板块超出限额。")
    holdings = account["positions"].loc[lambda t: t.position_state.eq("listed")].groupby("date").stock.agg(set)
    groups = {k: dict(zip(group.stock, group.target_weight)) for k, group in selected.groupby("signal_date")}
    slots, original = {}, set()
    non_due = set()
    for day in expected:
        date = day.date().isoformat()
        index = days.get_loc(day)
        positions = holdings.get(date, set())
        current = groups.get(date, {})
        names = set(current)
        if count > 1:
            due = (index // step) % count
            locked = {name for name in positions if name in slots and slots[name] != due}
            non_due.update((date, stock) for stock in locked)
            if len(names - locked) > plan["top_n"] // count:
                raise ValueError("单批新增目标数量超出限额。")
            slots = {s: slots[s] if s in locked else due for s in names}
        if delay:
            if index % period == 0:
                original = names
                limit = min(plan["max_weight"], (1 - plan["cash_buffer"]) / plan["top_n"]) / 2
                if any(current[s] > limit + 1e-12 for s in names - positions):
                    raise ValueError("首批开仓超过新目标的一半。")
            elif not names.issubset(original):
                raise ValueError("补仓日引入了首批以外的新股票。")
    return non_due


def _rotation_costs(account: dict, non_due: set[tuple[str, str]], schedule: dict) -> dict:
    """Separate resizing, mandatory exits and regular batches, using fills rather than submitted orders."""
    trades, orders, daily = (account[key] for key in ("trades", "orders", "daily"))
    if schedule.get("locked_band") == 1 and any(
            row.side == "BUY" and (row.signal_date, row.stock) in non_due for row in orders.itertuples()):
        raise ValueError("仅风控方案意外补买未到期持仓。")
    locked = pd.Series([(d, s) in non_due for d, s in zip(trades.signal_date, trades.symbol)],
                       index=trades.index, dtype=bool)
    resized = locked & trades.target_weight.gt(0)
    paid = trades.fee + trades.modeled_slippage_paid
    capital = trades.signal_date.map(daily.set_index("date").equity)
    if not capital.gt(0).all():
        raise ValueError("无法重建成交前一日权益。")
    return {"early_trades": int(resized.sum()), "early_buys": int((resized & trades.action.eq("BUY")).sum()),
            "early_minimum": int((resized & trades.commission_paid.sub(trades.minimum_commission).abs().lt(1e-6)).sum()),
            "early_fees": float(trades.fee[resized].sum()), "early_slippage": float(trades.modeled_slippage_paid[resized].sum()),
            "early_cost": float(paid[resized].sum()), "exit_trades": int((locked & ~resized).sum()),
            "exit_cost": float(paid[locked & ~resized].sum()), "regular_cost": float(paid[~locked].sum()),
            "total_cost": float(paid.sum()), "cost_bp": float(1e4 * (paid / capital).sum())}


def audit(row: dict, *, folder: Path, calendars: dict, plan: dict, capital0: float,
          options: dict | None = None) -> dict:
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    name, shift, weight, cost = (row[key] for key in ("method", "offset", "weight", "cost"))
    mode = f"reb_{name}_{shift:02}_{weight:02}"
    checks = row["report"]
    if (mode != row["mode"] or checks["portfolio"] != plan
            or row["params"] != {k: plan[k] for k in joint.grid.stability.GRID} |
            {"knn_weight_pct": 68, "rag_weight_pct": weight}):
        raise ValueError("实验与 P7 参数不一致。")
    tables = ("daily", "trades", "orders", "positions", "selection_daily", *joint.grid.decisions.TABLES)
    files = {a["path"]: a["sha256"] for a in checks["artifacts"]}
    if len(files) != len(tables) * len(ab.study.DEVELOPMENT):
        raise ValueError("账本文件不完整。")
    full, fold_stats = [], {}
    metrics = dict(slippage=0., partial=0, rejected=0, boundary=0, unknown=0, max_positions=0,
                   stranded_count=0, stranded_value=0.)
    zero_nav = 1.
    for fold, sessions in calendars.items():
        prefix = f"backtests/{fold}/{mode}/{cost}/"
        account = {}
        for table in tables:
            key = prefix + table + ".parquet"
            account[table] = pd.read_parquet(center._verified(folder, key, files[key]))
        daily, trades, orders = (account[k] for k in ("daily", "trades", "orders"))
        active = sessions[shift:]
        capital = float(daily.equity.iloc[0])
        if (not np.isclose(capital, capital0, atol=1e-7, rtol=0)
                or not daily.run_id.eq(folder.name).all() or not trades.run_id.eq(folder.name).all()):
            raise ValueError("初始现金或运行编号不一致。")
        _verify_ledger(account, active, initial_cash=capital)
        risk.risk_constraints(account, plan)
        if not np.allclose(daily.zero_recovery_equity, daily.equity - daily.stranded_delisted_value,
                           rtol=0, atol=1e-6):
            raise ValueError("退市零回收估值与实际挂账金额不符。")
        metrics["stranded_count"] += int(daily.delisted_positions.iloc[-1])
        metrics["stranded_value"] += float(daily.stranded_delisted_value.iloc[-1])
        zero_nav *= float(daily.zero_recovery_equity.iloc[-1] / capital)
        schedule = rb.METHODS[name] if options is None else options
        non_due = _check_schedule(account, plan, schedule, active)
        if options is not None:
            for key, value in _rotation_costs(account, non_due, schedule).items():
                metrics[key] = metrics.get(key, 0) + value
        following = dict(zip(daily.date, daily.date.iloc[1:]))
        if (not trades.signal_date.map(following).eq(trades.date).all() or len(trades) != daily.fill_count.sum()
                or not np.isclose(trades.fee.sum(), daily.fees.sum(), rtol=0, atol=1e-6)
                or not np.isclose(trades.modeled_slippage_paid.sum(), daily.modeled_slippage_paid.sum(), rtol=0, atol=1e-6)):
            raise ValueError("成交、费用或滑点与逐日账本不符。")
        metrics["slippage"] += float(trades.modeled_slippage_paid.sum())
        metrics["partial"] += int(orders.status.eq("partial").sum())
        metrics["rejected"] += int(orders.status.isin(["rejected", "pretrade_rejected"]).sum())
        listed = account["positions"].loc[lambda t: t.position_state.eq("listed")]
        metrics["max_positions"] = max(metrics["max_positions"], int(listed.groupby("date").size().max()) if len(listed) else 0)
        metrics["boundary"] += int(trades.possible_risk_warning_boundary.eq(True).sum())
        metrics["unknown"] += checks["folds"][fold]["fills_with_unknown_market_status"]
        fold_stats[fold] = float(daily.equity.iloc[-1] / capital - 1)
        frame = daily.set_index("date")[["net_return", "turnover", "fees", "fill_count"]].copy()
        frame["invested"] = (daily.market_value / daily.equity).to_numpy()
        full.append(frame.reindex(sessions.strftime("%Y-%m-%d"), fill_value=0).rename_axis("date").reset_index())
    full = pd.concat(full, ignore_index=True)
    totals = ab.curve_stats(full)
    if (any(row[k] != v for k, v in totals.items()) or abs(metrics["slippage"] - row["slippage"]) > 1e-6
            or abs(full.invested.mean() - row["invested"]) > 1e-10):
        raise ValueError("统一日历复算未通过。")
    return {"run_id": folder.name, **{key: row[key] for key in ("mode", "method", "offset", "weight", "cost", "net_return",
                                         "drawdown", "turnover", "fees", "trades", "invested")},
            **fold_stats, **metrics, "zero_recovery": zero_nav - 1}


def compare(entries: list[dict]) -> tuple[list[dict], list[dict]]:
    table = pd.DataFrame(entries)
    keys = ["weight", "cost", "offset"]
    control = table.loc[table.method.eq("base"), keys + ["net_return", "drawdown", "turnover"]]
    table = table.merge(control, on=keys, how="left", suffixes=("", "_base"), validate="many_to_one")
    table["delta"] = table.net_return - table.net_return_base
    table["dd_change"] = table.drawdown - table.drawdown_base
    table["turnover_change"] = table.turnover - table.turnover_base
    summary = []
    for (name, weight, cost), rows in table.groupby(["method", "weight", "cost"]):
        if sorted(rows.offset) != list(range(rb.PERIOD)) or rows.delta.isna().any():
            raise ValueError("未完成全部配对起点。")
        returns = rows.net_return
        summary.append({"method": name, "label": rb.LABELS[name], "weight": int(weight), "cost": cost,
                        "median": float(returns.median()), "mean": float(returns.mean()),
                        "worst": float(returns.min()), "best": float(returns.max()),
                        "spread": float(returns.std(ddof=0)), "losses": int(returns.lt(0).sum()),
                        "wins": int(rows.delta.gt(1e-12).sum()), "ties": int(rows.delta.abs().le(1e-12).sum()),
                        "worst_drawdown": float(rows.drawdown.min()),
                        "stranded_accounts": int(rows.stranded_count.gt(0).sum()),
                        "zero_recovery": float(rows.zero_recovery.median()),
                        "zero_worst": float(rows.zero_recovery.min()),
                        "offset0": float(rows.loc[rows.offset.eq(0), "net_return"].iloc[0]),
                        **{key: float(rows[key].median()) for key in
                           ("drawdown", "turnover", "fees", "slippage", "trades", "invested",
                            "delta", "dd_change", "turnover_change", "oos_1", "oos_2")}})
    return table.to_dict("records"), summary


def _publish(view: dict, report: dict, review_id: str, summary: list[dict], *,
             labels: dict | None = None, cost_note: str | None = None) -> str:
    """Append verified phase-zero comparisons only to the matching read-only research snapshot."""
    settings = report["settings"]
    labels = rb.LABELS if labels is None else labels
    base_id = settings["center_id"]
    if latent_api._read(center.CURRENT).get("run_id") != base_id:
        raise ValueError("研究中心已更新，保留新版本。")
    source = latent_api._run_folder(base_id)
    receipt = latent_api._read(expert_replay._file(source, "status.json"))
    config = {"base": base_id, "base_sha256": settings["center_sha256"], "control": report.get("control"),
              "run_id": report["run_id"], "review": review_id, "research_only": True}
    ctx = create_run_context(task="v2-rebalance-view", as_of_date=view["end"],
                             config=config, data_version=stable_hash(config))
    folder = ctx.run_dir()
    try:
        for name in ("stocks.parquet", "labels.parquet"):
            path = "signals/" + name
            digest = receipt["files"][name]
            shutil.copyfile(center._verified(source, path, digest), folder / path)
            center._verified(folder, path, digest)
        modes = []
        for row in report["experiments"]:
            if row["offset"] or row["method"] == "base":
                continue
            data = {k: row[k] for k in ("mode", "params", "cost", "curve", "monthly", "net_return",
                                        "start", "end", "drawdown", "fees", "turnover", "trades")}
            modes.append({**data, "name": f"P7 {labels[row['method']]} · {row['weight']}%",
                          "rag_pct": row["weight"], "run_id": row["run_id"],
                          "portfolio": row["report"]["portfolio"], "schedule": settings["methods"][row["method"]],
                          "ledgers": {x["path"]: x["sha256"] for x in row["report"]["artifacts"]
                                      if x["path"].endswith("/trades.parquet")}})
        joined = view["experiments"] + modes
        if len({(r["mode"], r["cost"]) for r in joined}) != len(joined):
            raise ValueError("研究中心已有该成本与调仓方案。")
        primary = {r["method"]: r for r in summary if (r["weight"], r["cost"]) == rb.PRIMARY}
        note = cost_note or "P7 方案为原 KNN 与滚动多模态，图表采用两折首日起算。20 个起点、RAG 5% 双倍成本的收益中位数为 " + "，".join(
            f"{rb.LABELS[m]} {primary[m]['median']:.2%}" for m in rb.METHODS) + "。下方封存候选起点图沿用原历史账户。"
        data = {**view, "run_id": ctx.run_id, "experiments": joined, "notes": [note, *view["notes"]],
                ("rotation_cost" if cost_note else "rebalance"): {**config, "comparison": summary}}
        write_json(folder / center.REPORT, data)
        pointer = {**receipt, "run_id": ctx.run_id, "report_sha256": expert_replay._sha(folder / center.REPORT)}
        with center._lock(center.CURRENT.with_suffix(".lock")):
            if latent_api._read(center.CURRENT) != receipt:
                raise ValueError("研究指针已变化，停止切换。")
            write_json(folder / "status.json", pointer)
            write_json(center.CURRENT, pointer)
        return ctx.run_id
    except Exception as exc:
        write_json(folder / "status.json", {"status": "failed", "message": str(exc)})
        raise


def inputs(report: dict, view: dict, record: dict):
    """Use the same initial cash, P7 risk limits and both original fold calendars for all offsets."""
    reference = next(r for r in view["experiments"] if r["mode"] == "joint_07_05" and r["cost"] == "double")
    full = pd.DatetimeIndex([r["date"] for r in reference["curve"]])
    windows = record["development"]["windows"]
    calendars = {fold: full[(full >= window["start"]) & (full <= window["end"])] for fold, window in windows.items()}
    if not full.is_unique or not full.is_monotonic_increasing or tuple(calendars) != ab.study.DEVELOPMENT or any(
            len(dates) != windows[name]["sessions"] for name, dates in calendars.items()):
        raise ValueError("无法重建同窗原始交易日历。")
    spec = report["settings"]
    plan = asdict(replace(ab.study.BASE_PORTFOLIO, **spec["plan"]))
    if plan != reference["portfolio"] or spec["methods"] != rb.METHODS:
        raise ValueError("P7 目标参数或调仓机制与封存记录不符。")
    return calendars, plan


def run(run_id: str, workers: int, publish: bool = False, control_id: str | None = None) -> str:
    root = latent_api._run_folder(run_id)
    meta = latent_api._read(expert_replay._file(root, "metadata.json"))
    config = meta["config"]
    view, sha = joint.snapshot(config["center_id"])
    record, prior, source = rb._reference(view, config["phase_id"])
    report, digest = center._completed("rebalance", run_id, record)
    settings = report["settings"]
    if (sha != config["center_sha256"] or any(settings[k] != v for k, v in source.items())
            or any(config[k] != v for k, v in settings.items())):
        raise ValueError("调仓来源与任务配置不匹配。")
    calendars, plan = inputs(report, view, record)
    rows = [r | {"run_id": run_id} for r in report["experiments"]]
    pick = rb.select(rows)
    expected = rb.trials() + rb.trials(pick)
    control_sha = None
    if control_id:
        extra, control_sha = center._completed("rebalance-control", control_id, record)
        folder = latent_api._run_folder(control_id)
        ref = latent_api._read(expert_replay._file(folder, "metadata.json"))["config"]
        if (extra["parent_id"] != run_id or ref["parent_config_sha256"] != meta["config_hash"]
                or ref["primary_pick"] != pick or ref["method"] != rb.METHODS["four"] or pick == "four"
                or any(ref[k] != v for k, v in source.items())):
            raise ValueError("附加复验与主要实验参数、版本或对照组不符。")
        expected += control.tasks()
        rows.extend(r | {"run_id": control_id} for r in extra["experiments"])
        report["control"] = control_id
    report["experiments"] = rows
    actual = [(r["method"], r["offset"], r["weight"], r["cost"]) for r in rows]
    if report["candidate"] != pick or sorted(expected) != sorted(actual):
        raise ValueError("试验数量、主排序或控制组不匹配。")
    base = {(r["offset"], r["weight"]): r for r in prior["experiments"]}
    for row in rows:
        ref = base[row["offset"], row["weight"]]
        if any(row["report"]["folds"][fold]["score_hash"] != ref["report"]["folds"][fold]["score_hash"]
               for fold in calendars):
            raise ValueError("调仓对照改变了专家评分。")
        if row["method"] == "base" and row["cost"] == "double" and row["curve"] != ref["curve"]:
            raise ValueError("原账户无法复现。")
    worker = partial(_audit_row, calendars=calendars, plan=plan, capital0=record["initial_cash"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        entries = list(pool.map(worker, rows, chunksize=2))
    details, summary = compare(entries)
    review = {"run_id": run_id, "report_sha256": digest, "center_id": view["run_id"],
              "control_id": control_id, "control_sha256": control_sha,
              "review_sha256": expert_replay._sha(Path(__file__)),
              "risk_sha256": expert_replay._sha(Path(risk.__file__)), "research_only": True}
    ctx = create_run_context(task="v2-rebalance-review", as_of_date=view["end"],
                             config=review, data_version=stable_hash(review))
    print(ctx.run_id, flush=True)
    folder = ctx.subdir("reports")
    payload = {"run_id": ctx.run_id, "inputs": review, "candidate": pick, "labels": rb.LABELS,
               "start": view["start"], "end": view["end"], "plan": plan, "initial_cash": record["initial_cash"],
               "comparison": summary, "results": details}
    write_json(folder / "summary.json", payload)
    for name in ("comparison", "results"):
        path = folder / (name + ".tmp")
        pd.DataFrame(payload[name]).to_csv(path, encoding="utf-8-sig", index=False)
        path.replace(folder / (name + ".csv"))
    published = _publish(view, report, ctx.run_id, summary) if publish else None
    write_json(ctx.run_dir() / "status.json", {"status": "completed", "published": published,
               "report_sha256": expert_replay._sha(folder / "summary.json")})
    print(published, flush=True)
    return ctx.run_id


def _audit_row(row, **options):
    return audit(row, folder=latent_api._run_folder(row["run_id"]), **options)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--control-id")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--publish", action="store_true")
    run(**vars(parser.parse_args()))
