"""Attribute archived trend account returns. This module never generates orders or trains models."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.run_context import stable_hash
from . import expert_decision_evidence as decisions, expert_rag_attribution as rag, expert_replay
from . import expert_full_rag_study as portfolio, latent_api, trend_study as study, v2_center, v2_fusion
from .runner import _write_table, write_json

HORIZONS = (1, 3, 5, 10, 12, 20)
LIMITS = (5, 8, 16, 30, 50)
ARMS = ("multi", "continuous")
LEDGERS = ("daily", "positions", "orders", "trades", "selection_daily", *decisions.TABLES)
KEYS = ["date", "stock"]
LAYERS = ("top", "selection", "weight", "execution", "fees_return", "slippage_return")
EXECUTION = ("overnight", "rejected", "partial", "unpriced", "residual")


def _source(development_id: str):
    root = latent_api._run_folder(development_id)
    status = latent_api._read(expert_replay._file(root, "status.json"))
    meta = latent_api._read(expert_replay._file(root, "metadata.json"))
    config = meta["config"]
    if (meta["task"] != "trend-development" or config["periods"] != list(study.DEV)
            or status["status"] != "completed" or stable_hash(config) != meta["config_hash"]):
        raise ValueError("归因只允许已封存的趋势开发窗口。")
    digest = status["report_sha256"]
    report = latent_api._read(v2_center._verified(root, "reports/summary.json", digest))
    record = study.rounds.load(config["round_id"])
    if (any(doc["run_id"] != development_id for doc in (status, report, meta))
            or report["development_only"] is not True or report["params"] != record["selected"]["params"]
            or config["frozen_selection"] != record["selection_sha256"] or record["standard"] != config["source"]
            or report["round_id"] != config["round_id"] or set(report["experiments"]) != set(study.MODES)
            or report["code"]["research_workbench/v2_fusion.py"] != expert_replay._sha(Path(v2_fusion.__file__))):
        raise ValueError("归因的轮次、评分或冻结配置不一致。")
    return root, digest, report, record


def _market(record):
    source = record["standard"]
    folder, _, config = expert_replay._source(source["source_run_id"])
    files, hashes = expert_replay._data_files(folder, config)
    if source["market_sources"] != hashes:
        raise ValueError("行情与原回测指纹不一致。")
    windows = record["development"]["windows"]
    if tuple(windows) != study.DEV:
        raise ValueError("仅允许两段开发行情。")
    benchmarks, data = [], []
    for fold, window in windows.items():
        first, last = (pd.Timestamp(window[k]) for k in ("start", "end"))
        filters = [("date", ">=", first), ("date", "<=", last)]
        b = pd.read_parquet(files["benchmark.parquet"], filters=filters, columns=["date", "open"])
        if len(b) != window["sessions"] or b.date.iloc[0] != first or b.date.iloc[-1] != last:
            raise ValueError("交易日历与开发边界不符。")
        benchmarks.append(b.assign(fold=fold))
        cols = [*KEYS, "trade_open", "trade_close", "open", "volume", "has_trade_price"]
        data.append(pd.read_parquet(files["panel.parquet"], filters=filters, columns=cols))
    market = pd.concat(data, ignore_index=True).set_index(KEYS)
    bench = pd.concat(benchmarks, ignore_index=True).set_index("date")
    if (not market.index.is_unique or not bench.index.is_unique or not bench.index.is_monotonic_increasing
            or not bench.open.gt(0).all() or not np.isfinite(bench.open).all()):
        raise ValueError("重复行情或基准开盘价无效。")
    valid = market.has_trade_price.eq(True) & market.trade_open.gt(0) & market.volume.gt(0)
    market["open"] = market.open.where(valid & market.open.gt(0))
    market["trade_open"] = market.trade_open.where(valid)
    market["trade_close"] = market.trade_close.where(valid & market.trade_close.gt(0))
    return bench, market


def _horizon(base, bench, prices, horizon):
    # Look up calendar endpoints within ONE fold. A suspension cannot move the exit to a later bar.
    if type(horizon) is not int or horizon not in HORIZONS:
        raise ValueError("归因预测周期超出预定范围。")
    calendar = bench.index.to_series().groupby(bench.fold)
    entry = base.date.map(calendar.shift(-1))
    exit_day = base.date.map(calendar.shift(-1 - horizon))

    def price(day):
        key = pd.MultiIndex.from_arrays([day, base.stock])
        return prices.reindex(key).to_numpy()

    excess = price(exit_day) / price(entry) - exit_day.map(bench.open) / entry.map(bench.open)
    if horizon == 5:
        valid = base.target.notna()
        if (not base.label_end[valid].eq(exit_day[valid]).all()
                or not np.allclose(excess, base.target, equal_nan=True, rtol=0, atol=1e-11)):
            raise ValueError("5 日标签与同折复权开盘收益不符。")
    return excess


def _corr(x, y, date):
    values = pd.DataFrame({"x": x, "y": y}).dropna()
    ranks = values.groupby(date).rank()
    centered = ranks - ranks.groupby(date).transform("mean")
    denom = centered.pow(2).groupby(date).sum().prod(axis=1).pow(.5)
    return (centered.x * centered.y).groupby(date).sum().div(denom.where(denom.gt(0))).dropna()


def _decay(frame, bench, labels):
    dates = frame.date
    rank = frame.groupby("date").regime.rank(method="first", ascending=False)
    ranks = frame.set_index(KEYS).regime
    result = []
    for h, target in labels.items():
        future = dates.map(bench.index.to_series().groupby(bench.fold).shift(-h))
        next_scores = ranks.reindex(pd.MultiIndex.from_arrays([future, frame.stock]))
        stability = _corr(frame.regime, next_scores.reset_index(drop=True), dates)
        ic = _corr(frame.regime, target, dates)
        pool = target.groupby(dates).transform("mean")
        diff = target - pool

        def top(n):
            chosen = rank.le(n)
            picked = diff[chosen]
            valid = picked.dropna()
            return {"n": n, "count": len(valid), "missing": int(picked.isna().sum()),
                    "excess": rag._number(valid.groupby(dates).mean().mean()),
                    "vs_index": rag._number(target[chosen].groupby(dates).mean().mean()),
                    "win_rate": rag._number(valid.gt(0).mean())}

        states = frame.groupby("date").state.first().str.split("·").str[0]
        daily = diff.where(rank.le(8)).groupby(dates).mean()
        by_state = {label: {"days": int(rows.count()), "top8": rag._number(rows.mean()),
                            "ic": rag._number(ic.reindex(rows.index).mean())}
                    for label, rows in daily.groupby(states)}
        result.append({"horizon": h, "rank_ic": rag._number(ic.mean()), "ic_days": len(ic),
                       "icir": rag._number(ic.mean() / ic.std()) if ic.std() > 0 else None,
                       "rank_stability": rag._number(stability.mean()), "by_state": by_state,
                       "top": [top(n) for n in LIMITS]})
    return result


def _account(root, report, mode, cost, fold, sessions, cash):
    case = report["experiments"][mode]
    evidence = case[cost]["report"]
    files = {item["path"]: item["sha256"] for item in evidence["artifacts"]}
    prefix = f"backtests/{fold}/{mode}/{cost}"
    if (case["folds"] != list(study.DEV) or len(files) != len(LEDGERS) * len(study.DEV)
            or len(files) != len(evidence["artifacts"])):
        raise ValueError("开发回测分组或账本数量异常。")
    account = {}
    for name in LEDGERS:
        path = f"{prefix}/{name}.parquet"
        frame = pd.read_parquet(v2_center._verified(root, path, files[path]))
        if "run_id" in frame and not frame.run_id.eq(report["run_id"]).all():
            raise ValueError("账本记录跨运行版本。")
        account[name] = frame
    metrics = evidence["folds"][fold]
    ledger = portfolio._verify_ledger(account, sessions, initial_cash=cash)
    if ledger != metrics["verification"] or decisions.reconcile(account) != metrics["decision_verification"]:
        raise ValueError("订单、持仓和成交与归档不一致。")
    _, _, totals = rag._arm(account["daily"], account["orders"], account["trades"])
    if not np.isclose(totals["net_return"], metrics["total_return"], rtol=0, atol=1e-10):
        raise ValueError("日账本收益与报告不符。")
    return account


def _execution(table, prices, equity):
    """Partition the execution bridge without charging bid/ask slippage a second time."""
    # No open quote means no overnight estimate. Subsequent marks stay in the unpriced component.
    mark_change = (table.start_shares * prices - table.start_value).fillna(0.)
    table["overnight"] = mark_change
    ideal = table.target_weight.fillna(0.) * equity * table.reference_return.fillna(0.)
    table["execution_gap"] = (table.pnl + table.fee.fillna(0.) + table.modeled_slippage_paid.fillna(0.)
                              - mark_change - ideal)
    table["gap_source"] = np.select(
        [table.status.eq("rejected"), table.status.eq("partial"),
         (prices.isna() & table.start_shares.gt(0)) | (table.target_weight.gt(0) & table.reference_return.isna())],
        EXECUTION[1:-1], default="residual",
    )
    groups = table.execution_gap.groupby(table.gap_source).sum() / equity
    return {"overnight": mark_change.sum() / equity, **{k: groups.get(k, 0.) for k in EXECUTION[1:]}}


def _periods(account, market, scores, params):
    """Reconcile marked P&L by symbol, then bridge raw-price target baskets to the actual ledger."""
    daily = account["daily"].set_index("date")
    trades, positions = account["trades"], account["positions"]
    candidates = account["decision_candidates"]
    rankings = scores.reindex(pd.MultiIndex.from_arrays([pd.to_datetime(candidates.signal_date), candidates.stock]))
    if not np.allclose(rankings, candidates.score, rtol=0, atol=1e-11):
        raise ValueError("调仓日综合分无法复现。")
    amount = positions.pivot(index="date", columns="stock", values="market_value").reindex(daily.index).fillna(0.)
    flows = trades.groupby(["date", "symbol"]).cash_flow.sum().unstack().reindex_like(amount).fillna(0.)
    pnl = amount.diff().fillna(0.) + flows
    if not np.allclose(pnl.sum(axis=1), daily.equity.diff().fillna(0.), rtol=0, atol=1e-6):
        raise ValueError("逐股损益无法还原当日权益变化。")
    dates = account["decision_sessions"].signal_date.tolist()
    if not dates or dates != sorted(set(dates)) or dates[0] != daily.index[0] or dates[-1] >= daily.index[-1]:
        raise ValueError("调仓区间未覆盖完整账本。")
    n = params["top_n"]
    budget = 1 - portfolio.BASE_PORTFOLIO.cash_buffer
    decisions_out, details = {}, []
    for start, end in zip(dates, [*dates[1:], daily.index[-1]], strict=True):
        first = daily.index[daily.index.get_loc(start) + 1]
        equity = daily.loc[start, "equity"]
        c = candidates.loc[candidates.signal_date.eq(start)].set_index("stock").sort_values("score_rank")
        targets = c.loc[c.target_weight.gt(0)]
        orders = account["orders"].loc[lambda x: x.signal_date.eq(start)].set_index("stock")
        realized = trades.loc[trades.signal_date.eq(start)].set_index("symbol")
        prior = positions.loc[positions.date.eq(start)].set_index("stock")
        by_stock = pnl.loc[first:end].sum()
        symbols = c.index[:n].union(targets.index).union(orders.index).union(prior.index)
        table = c.reindex(symbols)[["score", "score_rank", "industry", "board", "target_weight", "exclusion_reason"]]
        table.index.name = "stock"
        table = table.join(orders[["side", "status", "reason", "requested_shares", "filled_shares"]])
        table = table.join(realized[["price", "fee", "modeled_slippage_paid", "possible_risk_warning_boundary"]])
        table["signal_date"], table["execution_date"], table["end_date"] = start, first, end
        table["pnl"] = by_stock.reindex(symbols, fill_value=0.)
        table["start_shares"] = prior.shares.reindex(symbols, fill_value=0.)
        table["start_value"] = amount.loc[start].reindex(symbols, fill_value=0.)
        table["end_value"] = amount.loc[end].reindex(symbols, fill_value=0.)
        table["cash_flow"] = realized.cash_flow.reindex(symbols, fill_value=0.)
        if not np.allclose(table.end_value - table.start_value + table.cash_flow, table.pnl,
                           atol=1e-6, rtol=0):
            raise ValueError("调仓区间的持仓变化、成交与损益不一致。")
        # Hold unpriced legs as cash in the descriptive basket only. No substitution or re-ranking.
        opens = market.loc[pd.Timestamp(first), "trade_open"].reindex(symbols)
        closes = market.loc[pd.Timestamp(end), "trade_close"].reindex(symbols)
        table["reference_return"] = closes / opens - 1
        execution = _execution(table, opens, equity)
        price_return = table.reference_return.fillna(0.)
        top = float(price_return.reindex(c.index[:n]).sum() * budget / n)
        picked = float(price_return.reindex(targets.index).sum() * budget / n)
        weighted = float((price_return * table.target_weight).sum())
        fees, slippage = float(realized.fee.sum()), float(realized.modeled_slippage_paid.sum())
        gross = (float(table.pnl.sum()) + fees + slippage) / equity
        layers = {"top": top, "selection": picked - top, "weight": weighted - picked,
                  "execution": gross - weighted, "fees_return": -fees / equity, "slippage_return": -slippage / equity}
        net = daily.loc[end, "equity"] / equity - 1
        if not np.isclose(sum(execution.values()), layers["execution"], atol=1e-10, rtol=0):
            raise ValueError("成交与隔夜差异分解不完整。")
        if not np.isclose(sum(layers.values()), net, atol=1e-10, rtol=0):
            raise ValueError("归因分项无法还原区间净收益。")
        targets_out = [{"stock": s, "rank": int(x.score_rank), "weight": x.target_weight, "score": x.score,
                        "pnl": table.loc[s, "pnl"]} for s, x in targets.iterrows()]
        decisions_out[start] = {"end_date": end, "net_return": net, "target_exposure": targets.target_weight.sum(),
                                "fees": fees, "slippage": slippage, "targets": targets_out,
                                "unpriced": sorted(symbols[table.reference_return.isna() &
                                                          (table.score_rank.le(n) | table.target_weight.gt(0))]),
                                "layers": layers, "execution_breakdown": execution}
        details.append(table.reset_index())
    return decisions_out, pd.concat(details, ignore_index=True)


def _risks(account, mode, cost, fold):
    p, t = account["positions"], account["trades"]
    stale = p.loc[p.mark_is_stale & p.date.eq(account["daily"].date.iloc[-1])]
    boundary = t.loc[t.possible_risk_warning_boundary]
    rows = [{"kind": "boundary", "date": row.date, "stock": row.symbol, "action": row.action,
             "shares": row.shares, "price": row.price} for row in boundary.itertuples()]
    rows += [{"kind": "stale_end", "date": row.date, "stock": row.stock, "mark_date": row.mark_date,
              "shares": row.shares, "price": row.mark_price} for row in stale.itertuples()]
    return [dict(row, mode=mode, cost=cost, fold=fold) for row in rows]


def _summarize(ledger, periods, risk, mode):
    daily = pd.concat([a["daily"] for a in ledger], ignore_index=True)
    orders = pd.concat([a["orders"] for a in ledger], ignore_index=True)
    exposure = pd.Series([row["target_exposure"] for row in periods.values()])
    cases = [r["kind"] for r in risk if r["cost"] == "double" and r["mode"] == mode]
    # Multiply each return component by beginning wealth. The linked sum equals the final net return.
    layers, nav = dict.fromkeys(LAYERS, 0.), 1.
    breakdown = dict.fromkeys(EXECUTION, 0.)
    for row in periods.values():
        for k in LAYERS:
            layers[k] += nav * row["layers"][k]
        for k in EXECUTION:
            breakdown[k] += nav * row["execution_breakdown"][k]
        nav *= 1 + row["net_return"]
    net = float((1 + daily.net_return).prod() - 1)
    if not np.isclose(sum(layers.values()), net, atol=1e-10, rtol=0):
        raise ValueError("调仓期间的归因无法还原全期净收益。")
    return {"net_return": net, "target_exposure": exposure.mean(),
            "actual_exposure": (daily.market_value / daily.equity).mean(),
            "underinvested": int(exposure.lt(1 - portfolio.BASE_PORTFOLIO.cash_buffer - 1e-9).sum()),
            "fees": daily.fees.sum(), "slippage": daily.modeled_slippage_paid.sum(),
            "rejected": int(orders.status.eq("rejected").sum()), "partial": int(orders.status.eq("partial").sum()),
            "stale_end": cases.count("stale_end"), "boundary_fills": cases.count("boundary"),
            "layers": layers, "execution_breakdown": breakdown}


def _paired(a, b):
    if list(a) != list(b):
        raise ValueError("两组调仓日不同。")
    rows = []
    for day in a:
        left, right = a[day], b[day]
        if left["end_date"] != right["end_date"]:
            raise ValueError("两组调仓区间不匹配。")
        x, y = [{t["stock"]: t["weight"] for t in group["targets"]} for group in (left, right)]
        rows.append({"signal_date": day, "end_date": left["end_date"], "added": sorted(y.keys() - x.keys()),
                     "removed": sorted(x.keys() - y.keys()), "changed": x != y,
                     "multi": left, "continuous": right})
    return {"periods": rows, "rebalance_count": len(rows), "changed_count": sum(p["changed"] for p in rows),
            "total_slots": sum(len(p["multi"]["targets"]) for p in rows),
            "replaced_slots": sum(min(len(p["added"]), len(p["removed"])) for p in rows)}


def _evaluate(root, report, record, ctx):
    bench, market = _market(record)
    base = pd.read_parquet(v2_center._verified(root, "signals/base.parquet", report["base_sha256"]))
    if (base.duplicated(KEYS).any() or not base.date.map(bench.fold).eq(base.fold).all()
            or not pd.Index(base.date.unique()).equals(bench.index)
            or not pd.MultiIndex.from_frame(base[KEYS]).is_monotonic_increasing):
        raise ValueError("开发评分日期与基准日历不一致。")
    labels = {h: _horizon(base, bench, market.open, h) for h in HORIZONS}
    arms, decay, periods, risks, items, fills = {}, {}, {}, [], [], 0
    for mode in study.MODES:
        print("attribution", mode, flush=True)
        entry = report["experiments"][mode]
        parts = pd.read_parquet(v2_center._verified(root, f"signals/{mode}.parquet", entry["sha256"]),
                                columns=[*KEYS, "trend"])
        frame = base.merge(parts, on=KEYS, how="left", validate="one_to_one")
        if len(parts) != frame.trend.count() and mode != "off":
            raise ValueError("趋势专家超出开发评分范围。")
        projected = v2_fusion.blend(frame)[[*KEYS, "regime", "state"]]
        decay[mode] = _decay(projected, bench, labels)
        ic5 = next(row for row in decay[mode] if row["horizon"] == 5)
        if (ic5["ic_days"] != entry["fused"]["ic_days"] or not np.isclose(
                ic5["rank_ic"], entry["fused"]["rank_ic"], rtol=0, atol=1e-10)):
            raise ValueError("五日综合分 Rank IC 与封存结果不一致。")
        accounts, arm_periods = [], {}
        for fold in study.DEV:
            for cost in study.ablation.COSTS:
                a = _account(root, report, mode, cost, fold, bench.index[bench.fold.eq(fold)], record["initial_cash"])
                fills += len(a["trades"])
                risks.extend(_risks(a, mode, cost, fold))
                if mode in ARMS and cost == "double":
                    current, detail = _periods(a, market, projected.set_index(KEYS).regime, report["params"])
                    arm_periods.update(current)
                    accounts.append(a)
                    items.append(detail.assign(fold=fold, mode=mode))
        if mode in ARMS:
            periods[mode] = arm_periods
            arms[mode] = _summarize(accounts, arm_periods, risks, mode)
    detail_path = ctx.subdir("reports") / "stock_pnl.parquet"
    _write_table(detail_path, pd.concat(items, ignore_index=True))
    risk = {"boundary_fills": sum(r["kind"] == "boundary" for r in risks),
            "stale_end": sum(r["kind"] == "stale_end" for r in risks),
            "events": len({(r["stock"], r["date"], r["kind"]) for r in risks}), "records": risks}
    return {"arms": arms, "decay": decay, "risks": risk, "sessions": len(bench), "fills_checked": fills,
            "start": str(bench.index[0].date()), "end": str(bench.index[-1].date()),
            "stock_pnl_sha256": expert_replay._sha(detail_path), **_paired(*(periods[k] for k in ARMS))}


def run(development_id: str) -> str:
    """Reproduce the archived scores and attribute only the two independent development ledgers."""
    root, digest, report, record = _source(development_id)
    config = {"development_id": development_id, "development_sha256": digest, "development_only": True,
              "horizons": list(HORIZONS), "limits": list(LIMITS), "modes": list(study.MODES),
              "paired_arms": list(ARMS), "comparison_cost": "double", "params": report["params"],
              "code": {p.name: expert_replay._sha(p) for p in map(Path, (
                  __file__, v2_fusion.__file__, decisions.__file__, rag.__file__, portfolio.__file__))}}
    ctx = study.ablation.begin(record, "allocation-attribution", config)
    print(ctx.run_id, flush=True)
    status = ctx.run_dir() / "status.json"
    try:
        write_json(status, {"run_id": ctx.run_id, "status": "running"})
        results = _evaluate(root, report, record, ctx)
        output = ctx.subdir("reports") / "summary.json"
        write_json(output, {"run_id": ctx.run_id, "round_id": record["run_id"], "research_only": True,
                            **config, **results})
        write_json(status, {"run_id": ctx.run_id, "status": "completed", "report_sha256": expert_replay._sha(output)})
        return ctx.run_id
    except Exception as exc:
        write_json(status, {"run_id": ctx.run_id, "status": "failed", "message": str(exc)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-id", required=True)
    run(**vars(parser.parse_args()))
