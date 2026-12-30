"""Read-only stock research tied to a V3 account receipt and its frozen native inputs."""

from __future__ import annotations

from datetime import date
from itertools import chain

import numpy as np
import pandas as pd

from . import latent_api, stock_chart_api
from . import v3_engine as engine
from . import v3_native as native
from . import v3_runtime as rt
from . import v3_stock_scores as scores


def _day(value: str) -> str:
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError("需要有效的交易日期。")
    return value


def window(report, query):
    """Reject look-ahead and invalid path options before loading large artifacts."""
    symbol = stock_chart_api._symbol(query.get("stock", ""))
    arm = query.get("arm", report["production"]["arm"] or engine.CONTROL)
    start = _day(query.get("start", native.data.DEV_START))
    end = _day(query.get("end", report["date"]))
    cost = query.get("cost", "double")
    offset = int(query.get("offset", "0"))
    if not native.data.WARM_START <= start <= end <= report["date"]:
        raise ValueError("请将区间设在原生行情起点和所选日结之间。")
    if arm not in engine.ARMS or (cost, offset) not in engine.GRID:
        raise ValueError("没有对应的 V3 回放策略、成本或起点。")
    return symbol, start, end, arm, cost, offset


def _load(report):
    n, paths = native._verify(report["native_run"])
    if (
        n["as_of"] != report["date"]
        or n["policy"] != report["native_policy"]
        or n["run_id"] != report["native_run"]
    ):
        raise ValueError("个股分析的原生收盘版本不符。")
    return n, paths


def search(report, query: str) -> dict:
    """Limit security-name suggestions to the pinned roster. Names are display metadata."""
    key = query.strip().casefold()
    if not key or len(query) > 40:
        raise ValueError("请输入最多 40 个字符的证券名称或代码。")
    root = rt.folder(report["native_run"])
    snapshot = latent_api._read(root / "status.json")
    path = latent_api._safe(root, root / native.FILES["roster"])
    if (
        snapshot["run_id"] != report["native_run"]
        or snapshot["policy"] != report["native_policy"]
        or rt.checksum(path) != snapshot["files"]["roster"]
    ):
        raise ValueError("证券名单与原生评分不一致。")
    names = {row["symbol"]: row["name"] for row in stock_chart_api._securities()}
    matches = [
        {"symbol": s, "name": names.get(s) or s}
        for s in pd.read_parquet(path, columns=["stock"]).stock
        if key in s.casefold() or key in (names.get(s) or "").casefold()
    ]
    matches.sort(
        key=lambda row: (
            row["name"].casefold() != key,
            not row["symbol"].casefold().startswith(key),
            row["symbol"],
        )
    )
    return {"symbols": matches[:24]}


def _previous_reports(report, start):
    """Follow previous *days*, never same-date revisions or old production packages."""
    lower = max(start, report["start"]["date"])
    while report["date"] > lower:
        run = report["previous_run"]
        rt.folder(run)
        receipt = latent_api._read(rt.HOME / "history" / (run + ".json"))
        if receipt.get("run_id") != run or receipt.get("sha256") != report["previous_sha256"]:
            raise ValueError("前序日结摘要不一致。")
        previous = rt.read_report(receipt)
        if previous["next_day"] != report["date"] or previous["date"] >= report["date"]:
            raise ValueError("前序交易日不连续。")
        yield previous
        report = previous


def _entries(account, trades, orders, stock, start, end, label, source):
    for key, target, fields in [
        ("ledger_entries", trades, "signal_date date action price shares fee position_after cash_flow"),
        (
            "order_records",
            orders,
            "signal_date date side requested_shares filled_shares status reason execution_price",
        ),
    ]:
        for row in account[key]:
            if row.get("symbol", row.get("stock")) != stock:
                continue
            day = str(row["date"])[:10]
            signal = str(row["signal_date"])[:10]
            if not start <= day <= end:
                continue
            if _day(signal) >= _day(day):
                raise ValueError("交易时点早于或等于信号日。")
            data = {k: row.get(k) for k in fields.split()}
            data.update(date=day, signal_date=signal, label=label, source=source)
            target.append(data)


def _replay(report, study, symbol, start, end, arm, cost, offset, trades, orders):
    decisions = []
    for fold, label in [(engine.DEV, "开发"), (engine.VALID, "验证")]:
        bounds = study["windows"][fold]
        if bounds["start"] > end or bounds["end"] < start:
            continue
        frames = engine.tables(rt.folder(report["engine_run"]), arm, fold=fold, cost=cost, offset=offset)
        evidence = {}
        for key, field, column in [
            ("ledger_entries", "trades", "symbol"),
            ("order_records", "orders", "stock"),
            ("decisions", "decision_candidates", "stock"),
        ]:
            df = frames[field]
            evidence[key] = df.loc[df[column].eq(symbol)].to_dict("records")
        origin = arm + " · " + label + "回测"
        _entries(evidence, trades, orders, symbol, start, end, origin, "replay")
        for row in evidence["decisions"]:
            day = str(row["signal_date"])[:10]
            if start <= day <= end:
                decisions.append(
                    {
                        "date": day,
                        "label": origin,
                        "rank": row["score_rank"],
                        "score": row["score"],
                        "weight": row["target_weight"],
                        "reason": row["exclusion_reason"] or "进入目标组合",
                    }
                )
    return decisions


def _cases(history, memory, benchmark):
    """Retrieve the same 12 within-industry neighbors. Prove order, clock and similarity against the seal."""
    experts = native.experts
    keys = experts.CASES
    if memory.empty or memory.duplicated(experts.KEYS).any() or not memory.date.lt(memory.end5).all():
        raise ValueError("冻结案例库含重复证券日或无效标签。")
    buckets = memory.groupby("industry", sort=False).indices
    by_sector = {}
    for row in history:
        if row["rag_case_ids"]:
            by_sector.setdefault(row["industry"], []).append(row)
    entry = benchmark.shift(-1)
    for industry, rows in by_sector.items():
        if industry in ("unknown", "") or len(buckets.get(industry, [])) < experts.RETRIEVED:
            raise ValueError("对应行业缺少冻结检索库。")
        pool = memory.iloc[buckets[industry]]
        if not pool.end5.lt(pd.Timestamp(min(x["date"] for x in rows))).all():
            raise ValueError("相似案例含尚未成熟的结果。")
        fields = [
            {**{"f_" + k: v for k, v in r["components"].items()}, **r["market"], "risk": r["risk"]}
            for r in rows
        ]
        distance, indices = experts._search(pool, pd.DataFrame(fields), keys, experts.RETRIEVED)
        for row, values, neighbors in zip(rows, np.exp(-distance), indices, strict=True):
            selected = pool.iloc[neighbors]
            ids = (selected.date.dt.strftime("%Y%m%d") + "/" + selected.stock).tolist()
            excess = selected.y5.to_numpy()
            if (
                ids[:3] != row["rag_case_ids"]
                or row["rag_neighbors"] != len(ids)
                or str(selected.end5.max().date()) != row["rag_latest_label_end"]
                or not np.allclose(
                    [values.mean(), (excess > 0).mean(), *np.quantile(excess, [0.1, 0.9])],
                    [row["rag_mean_similarity"], row["win_5"], row["rag_q10"], row["rag_q90"]],
                    rtol=0,
                    atol=1e-9,
                )
            ):
                raise ValueError("历史案例无法还原封存的检索证据。")
            row["cases"] = []
            for item, similarity in zip(selected.itertuples(), values, strict=True):
                begin = entry.get(item.date)
                finish = benchmark.get(item.end5)
                absolute = (
                    item.y5 + finish / begin - 1
                    if begin and finish and np.isfinite([begin, finish]).all()
                    else None
                )
                row["cases"].append(
                    {
                        "stock": item.stock,
                        "date": str(item.date.date()),
                        "end": str(item.end5.date()),
                        "similarity": float(similarity),
                        "excess": float(item.y5),
                        "absolute": absolute,
                    }
                )


def _attach_cases(history, n, paths):
    if not any(row["rag_case_ids"] for row in history):
        return
    receipt, frozen = native.training.read(n["training_run"])
    if receipt["model_id"] != n["model_id"]:
        raise ValueError("个股评分与案例训练版本不一致。")
    benchmark = (
        pd.read_parquet(paths["benchmark"], columns=["date", "open"])
        .set_index("date", verify_integrity=True)
        .open.sort_index()
    )
    for fold in native.experts.CUTOFF:
        selected = [r for r in history if (engine.VALID if r["fold"] == "live" else r["fold"]) == fold]
        if selected:
            _cases(selected, pd.read_parquet(frozen[fold + "_cases"]), benchmark)


def _calibration(history, paths, symbol, end, arm):
    """Prior same-stock score band only. Outcomes are chart diagnostics, never model labels."""
    if not history:
        return
    bars = pd.read_parquet(
        paths["market"],
        columns=["date", "open", "adjusted_verified", "has_trade_price", "fold"],
        filters=[("stock", "=", symbol), ("date", "<=", pd.Timestamp(end))],
    ).set_index("date", verify_integrity=True)
    bench = (
        pd.read_parquet(paths["benchmark"], columns=["date", "open"])
        .set_index("date", verify_integrity=True)
        .open.sort_index()
        .loc[:end]
    )
    closes = bars.open.where(bars.adjusted_verified & bars.has_trade_price).reindex(bench.index)
    folds = bars.fold.reindex(bench.index)
    days = pd.DatetimeIndex([r["date"] for r in history])
    if not days.is_monotonic_increasing or not days.is_unique:
        raise ValueError("个股评分日期重复或乱序。")
    # Use the full archived development and validation history regardless of chart zoom.
    archived = (
        pd.read_parquet(
            paths["scores"],
            columns=["date", arm],
            filters=[("stock", "=", symbol), ("date", "<=", pd.Timestamp(end))],
        )
        .set_index("date", verify_integrity=True)[arm]
        .reindex(bench.index)
    )
    bands = np.floor(archived.to_numpy(dtype=float) * 10).clip(max=9)
    for row in history:
        row["calibration"] = []
    for horizon in (1, 5, 10, 20):
        shift = -(horizon + 1)
        ret = closes.shift(shift) / closes.shift(-1) - 1
        extra = ret - (bench.shift(shift) / bench.shift(-1) - 1)
        valid = (
            folds.isin([engine.DEV, engine.VALID]) & folds.eq(folds.shift(shift)) & folds.eq(folds.shift(-1))
        )
        data = extra.where(valid).to_numpy()
        matured = bench.index.to_series().shift(shift).to_numpy()
        for i, row in enumerate(history):
            if row["score"] is None:
                continue
            band = min(9, int(row["score"] * 10))
            sample = data[(bands == band) & (matured < days[i].to_datetime64()) & np.isfinite(data)]
            row["calibration"].append(
                {
                    "horizon": horizon,
                    "n": len(sample),
                    "win": float((sample > 0).mean()) if len(sample) else None,
                    "mean": float(sample.mean()) if len(sample) else None,
                }
            )


def build(report, study, query):
    """Return one symbol's observations, overlays and account facts at or before the requested close."""
    from . import v3_history, v3_history_view, v3_stock_structure

    symbol, start, end, arm, cost, offset = window(report, query)
    n, paths = _load(report)
    roster = pd.read_parquet(paths["roster"], columns=["stock"])
    if symbol not in set(roster.stock):
        raise ValueError("该股票不在本次 V3 原生证券名单中。")
    result = scores.build(paths, symbol, start, end, arm)
    history = result["history"]
    overlay = v3_history.active(n)
    for row in history:
        if row["fold"] == "live":
            row["on_time"] = n["on_time"]
    trades, orders = [], []
    daily_files = {}
    walk_from = start
    if overlay:
        walk_from = min(start, overlay[0]["as_of"])
        live_dates = pd.read_parquet(
            paths["benchmark"], columns=["date"], filters=[("date", ">=", pd.Timestamp(walk_from))]
        )
        covered = set(live_dates.date.dt.strftime("%Y-%m-%d"))
    for item in chain([report], _previous_reports(report, walk_from)):
        prior_paths = None
        if (
            overlay
            and item["date"] >= overlay[0]["as_of"]
            and item["date"] <= end
            and item["date"] not in covered
        ):
            earlier, prior_paths = _load(item)
            daily_files[item["date"]] = prior_paths
        if not start <= item["date"] <= end:
            continue
        account = item["production"]
        label = "连续账户 · 交接前" if item["date"] <= report["start"]["date"] else "连续账户 · 模拟"
        _entries(account, trades, orders, symbol, start, end, label, "account")
        if item is report or item["native_policy"] != n["policy"]:
            continue
        # The current native file contains development, validation and the latest
        # snapshot only. Recover preceding live days from their own sealed receipts.
        if prior_paths is None:
            earlier, prior_paths = _load(item)
        prior = scores.build(prior_paths, symbol, item["date"], item["date"], arm)
        for row in prior["history"]:
            row["on_time"] = earlier["on_time"]
        history.extend(prior["history"])
    _attach_cases(history, n, paths)
    chart_paths = paths
    if overlay:
        doc, files = overlay
        extra, source = v3_history_view.stock_rows(overlay, symbol, start, end, arm)
        if extra:
            _attach_cases(extra, source, files)
            existing = {row["date"] for row in history}
            for row in extra:
                if row["date"] not in existing:
                    row["fold"] = "backfill"
                    history.append(row)
        from . import v3_evidence_view

        v3_evidence_view.annotate(doc, history, symbol=symbol)
        chart_paths = {**paths, "archive": files, "cutover": doc["as_of"], "daily_files": daily_files}
    history.sort(key=lambda row: row["date"])
    previous = None
    sessions = v3_stock_structure._calendar(n["market"]["files"]["calendar"]).strftime("%Y-%m-%d").tolist()
    prior_days = dict(zip(sessions[1:], sessions))
    for row in history:
        if row["fold"] == "live":
            neighbor = (
                previous and previous["fold"] == "live" and prior_days.get(row["date"]) == previous["date"]
            )
            scores.annotate_changes(row, previous if neighbor else None)
        previous = row
    _calibration(history, paths, symbol, end, arm)
    decisions = _replay(report, study, symbol, start, end, arm, cost, offset, trades, orders)
    if (
        rt.checksum(rt.folder(report["engine_run"]) / engine.DIRECTORY / "summary.json")
        != report["engine_sha256"]
    ):
        raise ValueError("调仓记录读取期间研究版本发生变化。")
    structure = v3_stock_structure.build(chart_paths, symbol, start, end)
    if overlay:
        structure["source"].update(
            archive_run=doc["run_id"],
            cutover=doc["as_of"],
            archive_files={k: doc["files"][k] for k in ("market", "status", "benchmark")},
            earlier_closes=sorted(daily_files),
        )
        structure["notices"].append(f"{doc['as_of']} 前的图线采用事后核验行情，开发与验证评分保留原版。")
    names = {x["symbol"]: x["name"] for x in stock_chart_api._securities()}
    for row in history:
        for case in row.get("cases", []):
            case["name"] = names.get(case["stock"])
    current = report["production"]

    def holding(rows):
        return next((x for x in rows if x["stock"] == symbol), None) if end == report["date"] else None

    return {
        "run": report["run_id"],
        "native_run": n["run_id"],
        "training_run": n["training_run"],
        "engine_run": report["engine_run"],
        "stock": symbol,
        "name": names.get(symbol) or symbol,
        "start": start,
        "end": end,
        "as_of": report["date"],
        "arm": arm,
        "production_arm": current["arm"],
        "cost": cost,
        "offset": offset,
        "history": history,
        "retrospective": v3_history_view.summary(overlay[0]) if overlay else None,
        "trades": trades,
        "orders": orders,
        "decisions": decisions,
        "structure": structure,
        "position": holding(current["positions"]),
        "plan": holding(current["plan"]["items"]),
        "sessions": [day for day in sessions if start <= day <= end],
    }
