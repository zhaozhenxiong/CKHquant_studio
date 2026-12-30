"""Read-only per-stock diagnostics tied to a published report and its verified simulation ledger."""
from __future__ import annotations

from hashlib import sha256
import json
import re
from urllib.parse import parse_qs

import numpy as np
import pandas as pd

from my_strategy.core.paths import artifact_run_dir
from . import daily_report, production_backtest_visuals, score_snapshot, stock_chart_api


def _records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso", force_ascii=False))


def _evidence(report, role, symbols):
    account = report["accounts"][role]
    proof = report.get("review", {}).get(role, {}).get("evidence")
    if not proof or account.get("status") != "ready":
        raise ValueError("所选日报未发布该账户的个股复盘证据。")
    if (proof["date"] != report["date"] or proof["ledger_run_id"] != account["ledger_run_id"]
            or daily_report.role_ledger(report["source"], role) != account["ledger_run_id"]
            or account["as_of"] != report["date"] or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", proof["run_id"])):
        raise ValueError("个股复盘版本与模拟账户不一致。")
    path = artifact_run_dir(proof["run_id"], create=False) / "reports" / "review" / f"{role}.parquet"
    with path.open("rb") as handle:
        digest = sha256()
        for chunk in iter(lambda: handle.read(1024**2), b""):
            digest.update(chunk)
        if digest.hexdigest() != proof["sha256"]:
            raise ValueError("个股复盘文件未通过校验。")
        handle.seek(0)
        rows = pd.read_parquet(handle, filters=[("stock", "in", symbols)])
        if not rows.empty:
            handle.seek(0)
            pool = pd.read_parquet(handle, columns=["date", "score", "rank"],
                                   filters=[("date", "==", pd.Timestamp(report["date"]))])
            ties = pool.groupby("score")["rank"].agg(rank_from="min", rank_to="max")
            current = rows.date.eq(pd.Timestamp(report["date"]))
            for key in ties:
                rows.loc[current, key] = rows.loc[current, "score"].map(ties[key])
    if rows.duplicated(["stock", "date"]).any() or rows.date.gt(pd.Timestamp(report["date"])).any():
        raise ValueError("个股复盘日期重复或超出报告范围。")
    return rows


def _history(rows, day):
    """Compare the current score mix with earlier signals using only realized paths through the close."""
    signals = rows.sort_values("date").copy()
    signals["date"] = signals.date.dt.strftime("%Y-%m-%d")
    keys = ["date", "industry", "score", "rank", "eligible", "industry_rank", "industry_count",
            "knn_rank", "multimodal_rank", "rag_rank", "knn_contribution", "multimodal_contribution",
            "rag_contribution", "effective_rag_weight_pct", "decile"]
    records = _records(signals[keys + [k for k in ("rank_from", "rank_to") if k in signals]])
    current = records[-1] if records and records[-1]["date"] == day else None
    response = dict(current=current, history=records, similar=[], calibration=[])
    if not current:
        return response
    # Selection is independent of realized returns. Avoid mixing RAG fallback with active RAG inputs.
    fields = ["knn_rank", "multimodal_rank"]
    if current["effective_rag_weight_pct"]:
        fields.append("rag_rank")
    query = signals.iloc[-1][fields].astype(float)
    if query.isna().any():
        return response
    older = signals.iloc[:-1].loc[lambda x: x.effective_rag_weight_pct.eq(current["effective_rag_weight_pct"])]
    older = older.dropna(subset=fields).copy()
    older["distance"] = np.sqrt((older[fields]-query).pow(2).mean(axis=1))
    nearby = older.sort_values(["distance", "date"]).head(20)
    response["similar"] = _records(nearby[["date", "distance", "score", "rank", "forward_1",
                                            "forward_5", "forward_10", "forward_20"]].head(5))
    for n in (1, 5, 10, 20):
        points = nearby[f"forward_{n}"].dropna()
        response["calibration"].append(dict(days=n, count=len(points), total=len(nearby),
                                             mean=float(points.mean()) if len(points) else None,
                                             hit=float(points.gt(0).mean()) if len(points) else None))
    return response


def _stock_ledger(account: dict, symbol: str):
    """Use original fills up to the anchor and only actual close settlements thereafter."""
    from . import close_portfolio_carry, daily_recap

    carry = account.get("continuation")
    if carry:
        source, _, _ = daily_recap.verified_anchor(account)
        arm, through = carry["base"]["arm"], carry["base"]["through"]
        tail = close_portfolio_carry.settlements(account)
    else:
        source = production_backtest_visuals.open_run(account["ledger_run_id"])
        arm, through, tail = account["arm"], account["as_of"], []

    def select(table, key, columns):
        frame = source.read(arm, table)
        initial = frame.loc[frame[key].eq(symbol) & frame.date.le(through), ["date", *columns]]
        rows = [dict(date=s["date"], **{col: row[col] for col in columns})
                for s in tail for row in s[table] if row[key] == symbol]
        if not rows:
            return initial
        extra = pd.DataFrame(rows)
        return extra if initial.empty else pd.concat([initial, extra], ignore_index=True)

    return (select("trades", "symbol", ["signal_date", "action", "shares", "price", "fee",
                                       "position_after", "holding_cost_after"]),
            select("positions", "stock", ["mark_price", "mark_is_stale", "position_state"]))


def snapshot(report, role, symbols):
    account = report["accounts"][role]
    rows = _evidence(report, role, symbols)
    comparison = {}
    if account.get("cost") and account.get("ledger_run_id"):
        comparison = score_snapshot.for_account(account, report["date"], symbols)
    names = stock_chart_api._roster_names()
    result = {}
    for stock in symbols:
        series = rows.loc[rows.stock.eq(stock)]
        info = _history(series, report["date"])
        reference = comparison.get("rows", {}).get(stock)
        if reference and (current := info["current"]):
            if (reference["rank"] != current["rank"] or reference["score"] is None
                    or abs(reference["score"] - current["score"]) > 1e-9):
                raise ValueError(f"{stock} 日报与评分账本不一致。")
            current.update(reference)
        elif reference and reference.get("rank") is not None:
            raise ValueError(f"{stock} 日报缺少账本已有的收盘评分。")
        position = next((r for r in account["positions"] if r["stock"] == stock), None)
        plan = next((r for r in account["plan"]["items"] if r["stock"] == stock), None)
        result[stock] = dict(name=names.get(stock) or stock, stock=stock, position=position, action=plan,
                             **(info if len(symbols) == 1 else {"current": info["current"]}))
    if len(symbols) == 1:
        try:
            fills, marks = _stock_ledger(account, symbols[0])
        except (KeyError, TypeError, production_backtest_visuals.RouteError) as exc:
            raise ValueError("日报缺少可核验的原账户账本或历史日结明细。") from exc
        data = result[symbols[0]]
        sessions = [r["date"] for r in account["history"] if r["date"] <= report["date"]][-120:]
        valid = {r["date"]: r for r in data["history"]}
        data["history"] = [valid.get(d, {"date": d, "score": None}) for d in sessions]
        data["coverage"] = dict(start=sessions[0] if sessions else None, end=report["date"],
                                expected=len(sessions), available=len(valid))
        bucket = (data["current"] or {}).get("decile")
        data["walk_forward"] = [dict(group, days=row["days"])
                                for row in report["review"][role].get("calibration", [])
                                for group in row["groups"] if group["decile"] == bucket]
        data["trades"] = _records(fills)
        data["marks"] = _records(marks)
    upcoming = account["plan"].get("next_rebalance_date")
    return dict(date=report["date"], run_id=report["run_id"], account=role, model_id=account["model_id"],
                comparison_date=comparison.get("comparison_date"), comparison_basis=comparison.get("comparison_basis"),
                package_id=account["package_id"], ledger_run_id=account["ledger_run_id"],
                label=account["label"], stocks=result,
                next_rebalance_date=upcoming if upcoming and upcoming > report["date"] else None)


def handle_get(handler, query: str):
    args = parse_qs(query, strict_parsing=True, keep_blank_values=True, max_num_fields=3)
    if set(args)-{"run", "account", "symbols"} or any(len(v) != 1 or not v[0] for v in args.values()):
        raise ValueError("个股复盘参数无效。")
    role = args.get("account", ["production"])[0]
    ids = args.get("symbols", [""])[0].split(",")
    if role not in daily_report.ACCOUNTS or not 1 <= len(ids) <= 30 or len(set(ids)) != len(ids) or not all(
            re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", s, re.ASCII) for s in ids):
        raise ValueError("请指定模拟账户和至多 30 个不同的证券代码。")
    report = daily_report.payload(args.get("run", [None])[0])["report"]
    if not report or args.get("run") and report["run_id"] != args["run"][0]:
        return handler._json(200, {"status": "waiting", "message": "当前没有可用的收盘日报。"})
    if not (report.get("review") or {}).get(role, {}).get("evidence"):
        return handler._json(200, {"status": "waiting", "message": "该快照尚无对应账户的个股复盘。"})
    handler._json(200, dict(status="ready", **snapshot(report, role, ids)))
