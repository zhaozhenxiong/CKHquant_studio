"""Causal market diagnostics for the after-close report. No production sizing changes."""
from __future__ import annotations

from hashlib import sha256

import numpy as np
import pandas as pd

from . import market_decisions, market_quotes, production_backtest_visuals

# The midpoint is used only in the comparison account. No signal reads that day's return in advance.
BANDS = {"强势上涨": (.8, 1.), "弱势上涨": (.6, .8), "横盘震荡": (.4, .7),
         "弱势下跌": (.2, .4), "恐慌下跌": (0., .2)}
ADVICE = {
    "强势上涨": "趋势与市场广度同时偏强。核对持仓与领涨行业是否过度集中，按既定调仓节奏执行。",
    "弱势上涨": "指数上行但市场参与度有限。比较行业强度与持仓表现，留意追涨和流动性风险。",
    "横盘震荡": "趋势信号尚未形成一致方向。优先核对换手成本，保留未触发调仓的持仓。",
    "弱势下跌": "指数走弱。检查弱势行业暴露、现金缓冲和减仓计划，避免扩大单一行业风险。",
    "恐慌下跌": "市场广度或波动触发压力情景。优先核验可卖数量与跌停风险，不假设所有卖出都能成交。",
}


def _number(value):
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def add_limits(summary: dict, run_id: str, day: str) -> None:
    """Count close-limit estimates on the pinned strategy universe, never as execution flags."""
    from my_strategy.latent_quant import execution
    from . import close_portfolio_plan, production_backtest

    source = production_backtest_visuals.open_run(run_id)
    stamp = pd.Timestamp(day)
    current, marks = close_portfolio_plan._market(production_backtest._pinned(source.model_id, None), source, stamp)
    evidence = execution.load_market_evidence()
    up = down = count = 0
    for stock, mark in marks.items():
        row = current[stock]
        ref = row.provider_preclose if execution._positive(row.provider_preclose) else row.prev_trade_close
        if not execution._positive(ref):
            continue
        ratio = .2 if mark.board == "star" or (mark.board == "chinext" and stamp >= pd.Timestamp("2020-08-24")) else .1
        if mark.board == "bse":
            ratio = .3
        rule = evidence.rule(mark.board, stamp.date())
        if rule and evidence.event(stock, "risk_warning", stamp.date()):
            ratio = rule.ratio
        low, high = execution._limit_bounds(float(ref), ratio)
        up += int(abs(mark.price - high) < 1e-6)
        down += int(abs(mark.price - low) < 1e-6)
        count += 1
    summary["summary"].update(limit_up_estimate=up, limit_down_estimate=down, limit_sample=count)
    summary["signals"].append(dict(label="估算涨停 / 跌停", value=f"{up} / {down}",
                                   detail=f"策略池 {count:,} 只 · 按板块和已知风险警示估算"))


def regimes(summary: pd.DataFrame) -> pd.DataFrame:
    """Use trailing benchmark returns and MA20 breadth. Incomplete windows stay unclassified."""
    x = summary.set_index("date").sort_index()
    if not x.index.is_unique:
        raise ValueError("市场日历重复。")
    daily = x.benchmark_return
    trend = (1 + daily).rolling(20).apply(np.prod, raw=True) - 1
    vol = daily.rolling(20).std() * np.sqrt(252)
    breadth = x.breadth_above_ma20
    state = pd.Series(np.select([
        (daily.le(-.03) & breadth.lt(.25)) | (trend.lt(-.06) & vol.gt(.3) & breadth.lt(.3)),
        trend.gt(.03) & breadth.ge(.6), trend.gt(.01), trend.lt(-.01)],
        ["恐慌下跌", "强势上涨", "弱势上涨", "弱势下跌"], default="横盘震荡"), index=x.index)
    state = state.where(trend.notna() & vol.notna() & breadth.between(0, 1))
    return pd.DataFrame({"benchmark_return": daily, "breadth": breadth, "amount": x.amount,
                         "trend": trend, "volatility": vol, "regime": state,
                         "exposure": state.map({k: sum(v) / 2 for k, v in BANDS.items()})})


def market(day: str, revision: str) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Read the verified PIT series, bound to a single edition of the adjusted price files."""
    snap = market_quotes.snapshot(day)
    manifest, summary, industry_history = market_quotes._published()
    if (snap["status"] != "available" or snap["revision"] != revision or manifest["revision"] != revision
            or manifest["identity"]["end"] != day):
        raise ValueError("市场视图与本次收盘回执不一致。")
    frame, _, _, proofs = market_quotes._inputs(day)
    if manifest["identity"]["proofs"] != proofs:
        raise ValueError("市场快照的复权或基准来源发生变化。")
    frame = frame.loc[frame.has_trade_price.eq(1)]
    matrix = frame.pivot(index="date", columns="stock", values="close").sort_index()
    opens = frame.pivot(index="date", columns="stock", values="open").reindex_like(matrix)
    if matrix.index.max() != pd.Timestamp(day) or len(matrix) < 60:
        raise ValueError("市场均线观察窗不足。")
    recent = matrix.tail(60).dropna(axis=1)
    hist = regimes(summary.loc[summary.date.le(pd.Timestamp(day))])
    row = hist.iloc[-1]
    label = row.regime
    if label not in BANDS:
        raise ValueError("当日基准或市场广度缺失。")
    stats = snap["summary"]
    amount = hist.amount.shift().rolling(20).mean().iloc[-1]
    sectors = [s for s in snap["industries"] if s.get("price_participant_count") and s["industry"] != "unknown"]
    sectors.sort(key=lambda s: s.get("relative_strength_20d") if s.get("relative_strength_20d") is not None else -10,
                 reverse=True)
    stats.update(breadth_above_ma60=_number((recent.iloc[-1] > recent.mean()).mean()),
                 breadth_count_60=len(recent.columns), benchmark_20d=float(row.trend),
                 volatility_20d=float(row.volatility), amount_ratio=_number(row.amount / amount) if amount > 0 else None,
                 new_high_20d_count=sum(int(s.get("new_high_20d_count") or 0) for s in snap["industries"]),
                 new_low_20d_count=sum(int(s.get("new_low_20d_count") or 0) for s in snap["industries"]))
    def pct(value):
        return f"{value:.1%}" if value is not None else "无数据"
    signals = [
        ("沪深300", pct(stats["benchmark_return"]), f"近 20 日 {pct(row.trend)}"),
        ("市场广度", pct(row.breadth), f"高于 60 日线 {pct(stats['breadth_above_ma60'])}"),
        ("上涨 / 下跌", f"{stats['advance_count']:,.0f} / {stats['decline_count']:,.0f}", f"可比样本 {stats['comparable_count']} 只"),
        ("20 日新高 / 新低", f"{stats['new_high_20d_count']} / {stats['new_low_20d_count']}", "点时行业成分合计"),
        ("成交额", f"{row.amount/1e8:,.0f} 亿", f"为前 20 日均值的 {pct(stats['amount_ratio'])}"),
        ("年化波动", pct(row.volatility), "沪深300 近 20 个交易日"),
    ]
    rotation = _rotation(industry_history, hist.index)
    if rotation:
        signals.append(("行业轮动", pct(rotation[-1]["turnover"]), "强度前十较五日前更替占比"))
    return ({"regime": label, "summary": stats, "industries": sectors, "revision": revision, "rotation": rotation,
             "exposure_band": list(BANDS[label]), "advice": ADVICE[label],
             "signals": [dict(label=k, value=v, detail=d) for k, v, d in signals],
             "history": market_quotes._records(hist.reset_index())}, matrix, opens)


def _rotation(sectors, days):
    """Rank only active, classified sectors at each close. Compare with the five-session lag."""
    recent = sectors.loc[sectors.date.isin(days[-26:]) & sectors.industry.ne("unknown")
                         & sectors.price_participant_count.gt(0)].dropna(subset=["relative_strength_20d"])
    grouped = {d: g.sort_values(["relative_strength_20d", "industry"], ascending=[False, True])
               for d, g in recent.groupby("date")}
    result = []
    for i in range(max(5, len(days)-21), len(days)):
        if days[i] not in grouped or days[i-5] not in grouped:
            continue
        top = grouped[days[i]].head(10)
        old = grouped[days[i-5]].industry.tolist()
        changes = [{"code": r.industry, "label": r.label if pd.notna(r.label) else r.industry,
                    "strength": float(r.relative_strength_20d), "rank": rank,
                    "previous_rank": old.index(r.industry)+1 if r.industry in old else None}
                   for rank, r in enumerate(top.itertuples(), 1)]
        result.append(dict(date=days[i].date().isoformat(), leaders=changes,
                           turnover=1 - len(set(top.industry) & set(old[:10]))/len(top)))
    return result


def _outcomes(trades: pd.DataFrame, prices: pd.DataFrame, opening: pd.DataFrame,
              ranked: pd.DataFrame, n: int) -> dict:
    # Score on T, first possible execution T+1. Trade attribution starts on actual fill date.
    held = prices.shift(1 - n).div(opening.where(opening.gt(0))) - 1
    filled = trades.loc[trades.date.isin(prices.index)]
    returns = {(d, s): held.at[d, s] for d, s in zip(filled.date, filled.symbol) if s in held.columns}
    info = {"days": n, "mature_through": prices.index[-n-1].date().isoformat() if len(prices) > n else None}
    for side in ("buy", "sell"):
        actions = {"BUY"} if side == "buy" else {"SELL", "REDUCE"}
        subset = filled.loc[filled.action.str.upper().isin(actions)]
        sample = [returns.get((d, s)) for d, s in zip(subset.date, subset.symbol)]
        values = pd.Series(sample, dtype=float).dropna()
        immature = int((prices.index.get_indexer(subset.date) + n > len(prices)).sum())
        info.update({side + "_return": _number(values.mean()), side + "_count": len(values),
                     side + "_immature": immature, side + "_price_missing": len(sample) - len(values) - immature,
                     side + "_missing": len(sample) - len(values)})
    forward = held.shift(-1)
    picks = ranked.loc[ranked["rank"].le(10)]
    values = pd.Series([forward.at[d, s] if s in forward else None for d, s in zip(picks.date, picks.stock)],
                       dtype=float).dropna()
    immature = int((prices.index.get_indexer(picks.date) + n >= len(prices)).sum())
    return dict(info, pick_return=_number(values.mean()), observations=len(values), missing=len(picks) - len(values),
                immature=immature, price_missing=len(picks) - len(values) - immature)


EXPERTS = {"score": "组合评分", "knn_rank": "KNN", "multimodal_rank": "多模态", "rag_rank": "RAG"}


def _realized(x, prices, opening):
    """Realized labels for post-close evaluation only. Never feed this output to a strategy."""
    if (not prices.index.equals(opening.index) or not prices.columns.equals(opening.columns)
            or not prices.index.is_monotonic_increasing or not prices.index.is_unique
            or not prices.columns.is_unique or x.duplicated(["date", "stock"]).any()):
        raise ValueError("复盘价格或信号索引无法对齐。")
    i, j = prices.index.get_indexer(x.date), prices.columns.get_indexer(x.stock)
    if (i < 0).any():
        raise ValueError("复盘信号超出行情范围。")
    for n in (1, 5, 10, 20):
        valid = (i + n < len(prices)) & (j >= 0)
        result = np.full(len(x), np.nan)
        entry = opening.to_numpy()[i[valid]+1, j[valid]]
        exit_price = prices.to_numpy()[i[valid]+n, j[valid]]
        result[valid] = np.divide(exit_price, entry, where=(entry > 0) & (exit_price > 0),
                                  out=np.full(len(entry), np.nan)) - 1
        x[f"forward_{n}"] = result


def _interval(values, block=5):
    """Deterministic five-session moving block bootstrap for a descriptive mean IC interval."""
    x = values.dropna().to_numpy()
    if len(x) < block * 4:
        return None
    n = len(x)
    offsets = np.random.default_rng(42).integers(0, n-block+1, (500, (n+block-1)//block))
    samples = x[offsets[..., None] + np.arange(block)].reshape(len(offsets), -1)[:, :n]
    return np.quantile(samples.mean(axis=1), [.025, .975]).tolist()


def _experts(frame):
    columns = list(EXPERTS)
    common = frame[["date", *columns, "forward_5"]].dropna()
    if common.empty:
        matrix, shared = [], {}
    else:
        ranks = common.groupby("date")[[*columns, "forward_5"]].rank()
        paired = ranks.groupby(common.date).corr()
        shared = {col: paired.xs(col, level=1)["forward_5"].dropna() for col in columns}
        means = paired.groupby(level=1).mean()
        matrix = [{"label": name, "values": [_number(means.at[col, other]) for other in columns]}
                  for col, name in EXPERTS.items()]
    experts = []
    for col, label in EXPERTS.items():
        pairs = frame[["date", col, "forward_5"]].dropna()
        if pairs.empty:
            continue
        ranks = pairs.groupby("date")[[col, "forward_5"]].rank()
        ic = ranks.groupby(pairs.date).corr().xs(col, level=1)["forward_5"].dropna()
        both = shared.get(col, pd.Series(dtype=float))
        trend = [dict(date=d.date().isoformat(), rank_ic=_number(ic.get(d)), common_rank_ic=_number(both.get(d)))
                 for d in ic.index.union(both.index)]
        experts.append(dict(label=label, rank_ic=_number(ic.mean()), count=len(ic), observations=len(pairs),
                            common_rank_ic=_number(both.mean()), common_count=len(both), common_observations=len(common),
                            interval=_interval(both), trend=trend))
    return experts, matrix


def _signals(x):
    previous, result = set(), []
    for day, frame in x.groupby("date"):
        top = frame.loc[frame["rank"].le(10)]
        picks = set(top.stock)
        outcomes = top.forward_5.dropna()
        result.append(dict(date=day.date().isoformat(), pick_count=len(top), eligible=len(frame),
                           observations=len(outcomes), mean_score=_number(frame.score.mean()),
                           hit_rate=_number(outcomes.gt(0).mean()), top_return=_number(outcomes.mean()),
                           rag_coverage=_number(frame.rag_rank.notna().mean()),
                           turnover=1-len(previous & picks)/len(picks) if previous and picks else None))
        previous = picks
    return result


def _buckets(x):
    rows = []
    for decile, frame in x.groupby("decile"):
        result = {"decile": int(decile)}
        for horizon in (1, 5, 10, 20):
            values = frame[f"forward_{horizon}"].dropna()
            result[str(horizon)] = dict(count=len(values), mean=_number(values.mean()),
                                        hit=_number(values.gt(0).mean()))
        rows.append(result)
    return rows


def _calibration(x, days):
    """Walk-forward realized-frequency baseline, separate from production and price forecasts.

    For a signal on session i, only labels starting on or before i-n can inform its estimate.
    Leave missing historical sessions in place so absent rows cannot shrink that lag.
    """
    output = []
    for n in (1, 5, 10, 20):
        labels = x[f"forward_{n}"].dropna()
        summary = labels.gt(0).groupby([x.date, x.decile]).agg(["sum", "count"])
        estimates = []
        for bucket in sorted(x.decile.unique()):
            observed = summary.loc[summary.index.get_level_values(1) == bucket].droplevel(1)
            aligned = observed.reindex(days, fill_value=0)
            history = aligned.shift(n).rolling(60, min_periods=20).sum()
            probability = (history["sum"] / history["count"].where(history["count"].gt(0)))
            probability = probability.where(aligned["count"].gt(0).shift(n).rolling(60, min_periods=20).sum().ge(20))
            eligible = aligned.loc[probability.notna() & aligned["count"].gt(0)]
            p = probability.loc[eligible.index]
            total = int(eligible["count"].sum())
            hits = eligible["sum"]
            errors = hits*(1-p)**2 + (eligible["count"]-hits)*p**2
            estimates.append(dict(decile=int(bucket), latest=_number(probability.iloc[-1]),
                                  fitted=int(history["count"].iloc[-1]) if pd.notna(probability.iloc[-1]) else 0,
                                  samples=total, sessions=len(p), observed=_number(hits.sum()/total) if total else None,
                                  estimated=_number((p*eligible["count"]).sum()/total) if total else None,
                                  brier=_number(errors.sum()/total) if total else None))
        output.append(dict(days=n, groups=estimates))
    return output


def _seal(context, role, x, ledger):
    from .runner import _write_table
    path = context.subdir("reports", "review") / f"{role}.parquet"
    _write_table(path, x.sort_values(["stock", "date"]))
    return {"run_id": context.run_id, "ledger_run_id": ledger, "date": context.as_of_date,
            "sha256": sha256(path.read_bytes()).hexdigest(), "rows": len(x)}


def _account_ledger(ledger_id: str, account: dict, day: str, *, split: bool):
    """Open the role's sealed run. Only a shared run may use the baseline arm."""
    if not ledger_id or account.get("ledger_run_id") != ledger_id or account.get("as_of") != day:
        raise ValueError("复盘账户与账本编号或日期不一致。")
    run = production_backtest_visuals.open_run(ledger_id)
    if run.run_id != ledger_id or run.cost != account.get("cost"):
        raise ValueError("模拟账本编号或成本与报告不符。")
    if split and (account.get("arm") != "candidate" or run.model_id != account.get("model_id")
                  or not account.get("package_id")
                  or run.report["settings"].get("package_id") != account["package_id"]):
        raise ValueError("独立账本与账户模型或策略包不一致。")
    return run


def review(run_id: str | dict[str, str], accounts: dict, prices: pd.DataFrame, opening: pd.DataFrame,
           *, context=None) -> dict:
    """Compute trailing diagnostics with missing and immature labels excluded and counted."""
    from . import daily_report

    split = isinstance(run_id, dict)
    if split:
        daily_report._account_ledgers(dict(ledger_run_ids=run_id, ledger_run_id=run_id.get("research_best")))
    day = prices.index[-1].date().isoformat()
    if context and context.as_of_date != day:
        raise ValueError("复盘行情截止日与报告日期不一致。")
    result = {}
    for role, account in accounts.items():
        if account.get("status") != "ready":
            continue
        ledger_id = run_id.get(role) if split else run_id
        source = _account_ledger(ledger_id, account, day, split=split)
        arm = account["arm"] if "arm" in account else ("candidate" if role == "research_best" else "baseline")
        ledger = source.read(arm, "daily")
        if (ledger.empty or not ledger.date.is_unique or not ledger.date.is_monotonic_increasing
                or ledger.date.iloc[-1] != day):
            raise ValueError("复盘账本日期与账户不一致。")
        components = market_decisions.read(source, arm, "score_components")
        if components is None:
            continue
        cols = ["date", "stock", "industry", *EXPERTS, "knn_contribution", "multimodal_contribution",
                "rag_contribution", "effective_rag_weight_pct"]
        x = components.loc[components.signal_eligible.eq(True) & components.score.notna(), cols].copy()
        del components
        x["date"] = pd.to_datetime(x.date)
        x = x.loc[x.date.isin(prices.index[-120:])].copy()
        x = x.sort_values(["date", "stock"]).reset_index(drop=True)
        x["rank"] = x.groupby("date").score.rank(ascending=False, method="first")
        x["industry_rank"] = x.groupby(["date", "industry"]).score.rank(ascending=False, method="first")
        x["industry_count"] = x.groupby(["date", "industry"]).score.transform("size")
        x["eligible"] = x.groupby("date").score.transform("size")
        x["decile"] = (10 * (x["rank"] - 1) / x.eligible).astype(int) + 1
        today = x.loc[x.date.eq(prices.index[-1])]
        bins = np.histogram(today.score, bins=10, range=(0., 1.))[0].tolist()
        if account.get("continuation"):
            # Use the model replay only for cross-sectional score diagnostics.
            # Portfolio and fill attribution must include pre-handover holdings.
            from . import daily_recap
            ledger, trades, _ = daily_recap._frames(source, account)
            ledger = ledger.reset_index()
        else:
            trades = source.read(arm, "trades")
        trades["date"] = pd.to_datetime(trades.date)
        trades = trades.loc[trades.date.isin(prices.index[-120:])]
        horizons = [_outcomes(trades, prices, opening, x, n) for n in (1, 5, 10, 20)]
        # Equal-day average cross-sectional rank correlation on matured five-session returns.
        _realized(x, prices, opening)
        experts, factor_matrix = _experts(x)
        signals = _signals(x)
        buckets = _buckets(x)
        calibration = _calibration(x, prices.index[-120:])
        evidence = _seal(context, role, x, ledger_id) if context else None
        rolling = []
        for n in (5, 20, 60):
            if len(ledger) <= n:
                continue
            window = ledger.tail(n)
            pnl = window.equity.iloc[-1] / ledger.equity.iloc[-n-1] - 1
            relative = pnl - (window.benchmark.iloc[-1] / ledger.benchmark.iloc[-n-1] - 1)
            rolling.append(dict(days=n, net_return=float(pnl), excess_return=float(relative),
                                turnover=float(window.turnover.sum()), fees=float(window.fees.sum())))
        if account.get("continuation"):
            positions = account["positions"]
            listed = pd.DataFrame([p for p in positions if not p["stranded_delisted"]],
                                  columns=["stock", "market_value"])
            illiquid = sum(p["restricted"] for p in positions)
        else:
            holdings = source.read(arm, "positions")
            holdings = holdings.loc[holdings.date.eq(ledger.date.iloc[-1])]
            listed = holdings.loc[holdings.position_state.eq("listed")]
            illiquid = int(holdings.market_status.ne("tradable").sum())
        matrix = prices.tail(61).reindex(columns=listed.stock).pct_change(fill_method=None).corr(min_periods=20)
        correlations = pd.Series(matrix.values[np.triu_indices(len(matrix), k=1)], dtype=float)
        risk = dict(volatility=_number(ledger.net_return.tail(20).std() * np.sqrt(252)),
                    correlation=_number(correlations.mean()), stress_loss=float(listed.market_value.sum() * .1),
                    drawdown=account["drawdown"], illiquid=illiquid)
        result[role] = dict(risk=risk, rolling=rolling, score_bins=bins, experts=experts, horizons=horizons,
                            signals=signals, factor_matrix=factor_matrix, buckets=buckets, evidence=evidence,
                            calibration=calibration,
                            note="最近120个交易日。前十评分按信号次日开盘至第N日收盘，买卖按成交日开盘起算。"
                                 "复权变动仅作归因，含未成熟及缺价计数。卖出后正收益表示卖出后价格上涨。"
                                 "压力情景为在市持仓下跌10%。")
    return result
