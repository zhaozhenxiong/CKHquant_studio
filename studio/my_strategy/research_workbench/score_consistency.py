"""Compare the displayed close with the sealed account, without creating another score store."""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path

import pandas as pd

from . import daily_report as daily, score_snapshot

IDENTITY = ("model_id", "package_id", "ledger_run_id", "arm")


class ScoreMismatch(ValueError):
    """A specific discrepancy suitable for a close check receipt."""


def match_score(row: dict, expected: dict | None, label: str) -> None:
    """Raise ScoreMismatch for different rank, score, tie range or explicit absence at one close."""
    stock = row["stock"]
    score, rank = row.get("score"), row.get("rank")
    if expected and expected.get("stock", stock) != stock:
        raise ScoreMismatch(f"{label} {stock} 与当日评分代码不一致。")
    if not expected or expected.get("rank") is None:
        if ("score" not in row or "rank" not in row or score is not None or rank is not None
                or (expected and expected.get("score") is not None)):
            raise ScoreMismatch(f"{label} {stock} 与当日账本的评分缺失状态不一致。")
        return
    if (type(rank) not in (float, int) or type(expected["rank"]) not in (float, int)
            or rank != expected["rank"] or rank < 1 or not math.isfinite(rank) or int(rank) != rank):
        raise ScoreMismatch(f"{label} {stock} 全池排名不一致。")
    if (type(score) not in (float, int) or type(expected.get("score")) not in (float, int)
            or not math.isfinite(score)
            or not math.isclose(score, expected["score"], rel_tol=0, abs_tol=1e-9)):
        raise ScoreMismatch(f"{label} {stock} 评分不一致。")
    for key in ("rank_from", "rank_to"):
        if key in row and row[key] != expected.get(key):
            raise ScoreMismatch(f"{label} {stock} 同分序位不一致。")


@lru_cache(maxsize=6)
def _review_slice(path: Path, digest: str, day: str) -> dict:
    # _verify_review checks the current file identity and digest before each cache lookup.
    frame = pd.read_parquet(path, columns=["stock", "score", "rank", "eligible"],
                            filters=[("date", "==", pd.Timestamp(day))])
    if (frame.empty or frame.stock.isna().any() or frame.stock.duplicated().any()
            or not frame.eligible.eq(len(frame)).all()
            or set(frame["rank"]) != set(range(1, len(frame) + 1))):
        raise ScoreMismatch("个股复盘缺少当日全池评分，或股票、序位重复。")
    groups = frame.groupby("score")["rank"]
    frame["rank_from"] = groups.transform("min")
    frame["rank_to"] = groups.transform("max")
    return frame.set_index("stock").to_dict("index")


def _review(report: dict, role: str, review_run: str) -> dict:
    """Read the same dated, signed evidence as daily_stock, including split-ledger reports."""
    section = report.get("review", {}).get(role) or {}
    ledger = daily.role_ledger(report["source"], role)
    try:
        daily._verify_review({role: section}, review_run, report["date"], ledger)
    except daily.ReviewEvidenceError as exc:
        raise ScoreMismatch(str(exc)) from exc
    path = daily.artifact_run_dir(review_run, create=False) / "reports" / "review" / f"{role}.parquet"
    return _review_slice(path, section["evidence"]["sha256"], report["date"])


def _account_rows(account: dict, scores: dict) -> None:
    if account["plan"]["status"] in {"ready", "hold"} and not account.get("watchlist"):
        raise ScoreMismatch("日报缺少当日观察名单。")
    for label, rows in (("日报持仓", account["positions"]), ("观察名单", account["watchlist"]),
                        ("次日预案", account["plan"].get("items", []))):
        if len({row["stock"] for row in rows}) != len(rows):
            raise ScoreMismatch(f"{label}有重复股票。")
        for row in rows:
            match_score(row, scores.get(row["stock"]), label)
    if [r["rank"] for r in account["watchlist"]] != list(range(1, len(account["watchlist"]) + 1)):
        raise ScoreMismatch("观察名单与当日前列排名不一致。")


def verify_close(source: dict, accounts: dict) -> None:
    """Check each ready account before preview, even if both aliases share one replay."""
    day = source["date"]
    for role, account in accounts.items():
        if account.get("status") != "ready":
            continue
        registered = source["versions"][role]
        model = source.get("production_model_id", source["model_id"]) if role == "production" else source["model_id"]
        if (account.get("as_of") != day or account.get("ledger_run_id") != daily.role_ledger(source, role)
                or not registered.get("package_id") or registered["package_id"] != account.get("package_id")
                or not registered.get("revision") or registered["revision"] != account.get("lifecycle_revision")
                or account.get("arm") not in {"candidate", "baseline"} or not account.get("model_id")
                or (account["arm"] == "candidate" and account["model_id"] != model)
                or (account["arm"] == "baseline" and role != "production")):
            raise ScoreMismatch("收盘账户日期、评分模型或登记版本与账本不一致。")
        marked = math.fsum(p["market_value"] for p in account["positions"])
        if (not math.isclose(marked, account["market_value"], rel_tol=0, abs_tol=.01)
                or not math.isclose(marked + account["cash"], account["equity"], rel_tol=0, abs_tol=.01)):
            raise ScoreMismatch("收盘账户权益、持仓市值与现金不一致。")
        if any(t["date"] != day or t["signal_date"] != source["prior_day"] or t["signal_date"] >= day
               for t in account["trades"]):
            raise ScoreMismatch("当日成交未使用上一交易日信号。")
        plan = account["plan"]
        rows = account["positions"] + account["watchlist"] + plan.get("items", [])
        if plan["status"] == "blocked":
            # A missing next session may leave only balances, with no scores to compare.
            if not any(r.get("score") is not None or r.get("rank") is not None for r in rows):
                continue
        elif (plan["status"] not in {"ready", "hold"} or plan.get("signal_date") != day
              or not source["next_day"] or plan.get("execution_date") != source["next_day"]
              or source["next_day"] <= day):
            raise ScoreMismatch("次日预案的信号或执行日与收盘日历不一致。")
        symbols = sorted({row["stock"] for row in rows})
        snapshot = score_snapshot.for_account(account, day, symbols)
        if (snapshot["date"] != day or set(snapshot["rows"]) != set(symbols)
                or any(snapshot.get(k) != account[k] for k in IDENTITY)):
            raise ScoreMismatch("日报与当日个股评分日期、股票名单或版本不一致。")
        _account_rows(account, snapshot["rows"])


def verify_market(report: dict, role: str, rows: list[dict], review_run: str) -> None:
    """Check all candidates, including names outside page one, using the individual-stock reader."""
    account, day = report["accounts"][role], report["date"]
    stocks = {r["stock"] for r in rows}
    if len(rows) != len(stocks):
        raise ScoreMismatch("市场当日评分有重复股票。")
    shown = account["positions"] + account["watchlist"] + account["plan"].get("items", [])
    symbols = sorted(stocks | {r["stock"] for r in shown})
    snapshot = score_snapshot.for_account(account, day, symbols)
    if (snapshot["date"] != day or snapshot["pool_size"] != len(stocks)
            or any(snapshot.get(k) != account[k] for k in IDENTITY)):
        raise ScoreMismatch("个股评分与市场的日期、全池规模或模型不一致。")
    scores = snapshot["rows"]
    if (set(scores) != set(symbols) or {k for k, v in scores.items() if v.get("rank") is not None} != stocks
            or any(row.get("stock") != stock for stock, row in scores.items())):
        raise ScoreMismatch("市场评分与个股的合格股票名单不一致。")
    review = _review(report, role, review_run)
    if set(review) != stocks:
        raise ScoreMismatch("个股复盘与当日市场的合格股票名单不一致。")
    for row in rows:
        stock = row["stock"]
        reference = scores[stock]
        if row.get("score_status") != reference.get("score_status"):
            raise ScoreMismatch(f"市场 {stock} 代码或评分状态不一致。")
        match_score(row, reference, "市场")
        match_score(dict(review[stock], stock=stock), reference, "个股复盘")
    _account_rows(account, scores)


def verify_alias(report: dict, review_run: str) -> None:
    """A shared ledger may have different positions. Check both sets without rerunning the market."""
    scores = _review(report, "production", review_run)
    other = _review(report, "research_best", review_run)
    if set(other) != set(scores):
        raise ScoreMismatch("共享账户的个股复盘股票名单不一致。")
    for stock, row in other.items():
        match_score(dict(row, stock=stock), scores[stock], "共享账户复盘")
    _account_rows(report["accounts"]["research_best"], scores)


def personal_reference(day: str, run: str, role: str) -> tuple[dict, dict] | None:
    """Use only a close that has passed the full-pool check. A GET never probes the ledger."""
    from . import market_delivery

    receipt = market_delivery.stage(dict(status="completed", date=day, run_id=run))
    checked = receipt.get("channels", {}).get(role, {})
    if checked.get("status") != "completed":
        return None
    entry = next(iter(daily._catalog()), {})
    if entry.get("run_id") != run or entry.get("date") != day:
        return None
    report = daily._load_core(entry)
    account = report["accounts"][role]
    if (account["status"] != "ready" or account["as_of"] != day or checked.get("signal_date") != day
            or daily.role_ledger(report["source"], role) != account["ledger_run_id"]
            or any(checked.get(k) != account[k] for k in IDENTITY)):
        raise ScoreMismatch("市场核对结果与日报账户来源不一致。")
    review_run = entry.get("stages", {}).get("review", {}).get("run_id", run)
    scores = _review(report, role, review_run)
    if len(scores) != checked["score_count"]:
        raise ScoreMismatch("个股复盘与市场核对结果的全池规模不一致。")
    identity = dict(report_run=run, report_date=day, account=role, **{k: account[k] for k in IDENTITY})
    return identity, scores


def verify_personal(report: dict, identity: dict, scores: dict) -> int:
    """Check displayed scores and preserve prior, frozen order instructions."""
    snap, source, plan = report["score_snapshot"], report["source"], report["plan"]
    if (any(snap.get(k) != v or source.get(k) != v for k, v in identity.items())
            or snap.get("pool_size") != len(scores)):
        raise ScoreMismatch("组合评分与收盘账户、账本版本或全池规模不一致。")
    symbols = {row["stock"] for row in report["positions"] + plan["items"]}
    if set(snap["rows"]) != symbols:
        raise ScoreMismatch("组合快照的股票名单与持仓或预案不一致。")
    for stock, row in snap["rows"].items():
        if row.get("stock") != stock or (row.get("score_status") == "unscored") != (stock not in scores):
            raise ScoreMismatch(f"组合 {stock} 代码或评分缺失状态不一致。")
        match_score(row, scores.get(stock), "组合评分")
    for row in report["positions"]:
        match_score(row, scores.get(row["stock"]), "组合持仓")
    if plan.get("report_run") and plan["report_run"] != identity["report_run"]:
        pin = source.get("signals", {}).get(identity["report_date"], {})
        if any(not pin.get(k) or pin[k] != plan.get(k) for k in ("report_run", "model_id")):
            raise ScoreMismatch("组合历史预案与原信号版本不一致。")
    else:
        for row in plan["items"]:
            match_score(row, scores.get(row["stock"]), "组合预案")
    return len(symbols - scores.keys())
