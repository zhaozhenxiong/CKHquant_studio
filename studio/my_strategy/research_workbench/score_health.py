"""Read-only cross-sectional diagnostics from the exact published review tape."""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from contextlib import closing
import logging
import sqlite3

import numpy as np
import pandas as pd

from my_strategy.core.paths import artifact_run_dir
from . import daily_report, intent_store, price_repair, score_consistency, score_evidence, stock_chart_api

LOG = logging.getLogger(__name__)


def _portfolio_scores(report: dict, day: str, run_id: str | None, role: str, references: dict) -> tuple[str, str]:
    state = report.get("score_state", "pending")
    message = report.get("score_message") or "等待收盘评分"
    if state not in {"ready", "partial", "unavailable"}:
        return state, message
    if report["positions"] or report["plan"]["items"]:
        snap = report.get("score_snapshot") or {}
        if not run_id or snap.get("report_run") != run_id or snap.get("date") != day:
            return "pending", "等待与最新日报同步"
        try:
            if role not in references:
                references[role] = score_consistency.personal_reference(day, run_id, role)
            if references[role] is None:
                return "pending", "等待当日市场与个股评分核对"
            if missing := score_consistency.verify_personal(report, *references[role]):
                return "partial", f"{missing} 只股票当日未进入合格评分池"
        except score_consistency.ScoreMismatch as exc:
            return "blocked", str(exc)
        except (KeyError, TypeError) as exc:
            LOG.warning("Incomplete score fields for %s on %s", role, day, exc_info=exc)
            return "blocked", "组合或日报缺少核对评分所需的字段"
    return state, "收盘核对完成" if state == "ready" else message


def portfolio_stage(day: str, run_id: str | None) -> dict:
    """Verify live personal editions against the published close, independent of server uptime."""
    try:
        db = intent_store._db()
        if db is None:
            return {}
        items = []
        references = {}
        with closing(db):
            for portfolio in intent_store.portfolios(db):
                if portfolio["mode"] == "backtest":
                    continue
                identity = portfolio["id"]
                revision, cfg = intent_store._lookup(db, identity)
                if cfg["events"][0]["date"] > day:
                    continue
                entry = db.execute("SELECT run,day,digest FROM editions WHERE id=? AND revision=? "
                                   "ORDER BY rowid DESC LIMIT 1", (identity, revision)).fetchone()
                failure = db.execute("SELECT message FROM attempts WHERE id=? AND revision=? AND day=?",
                                     (identity, revision, day)).fetchone()
                state, message = "pending", "等待当日估值"
                if failure:
                    state, message = "blocked", failure["message"]
                elif entry and entry["day"] == day:
                    report = intent_store._read_report(entry)
                    if report["id"] != identity or report["revision"] != revision:
                        raise ValueError("组合报告与指令不一致。")
                    state, message = _portfolio_scores(report, day, run_id, cfg["model"], references)
                items.append(dict(id=identity, name=portfolio["name"], status=state, message=message))
        if not items:
            return {}
        ready = sum(x["status"] == "ready" for x in items)
        status = ("completed" if ready == len(items) else "blocked" if any(x["status"] == "blocked" for x in items)
                  else "pending" if any(x["status"] == "pending" for x in items) else "partial")
        return dict(date=day, status=status, ready=ready, portfolios=items,
                    message=f"已核对 {ready}/{len(items)} 个组合。" + "".join(
                        f"{x['name']} · {x['message'].rstrip('。')}。" for x in items if x["status"] != "ready"))
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, RuntimeError) as exc:
        LOG.warning("Personal score reconciliation unavailable on %s", day, exc_info=True)
        return dict(status="blocked", date=day, message=f"无法核验个人组合（{type(exc).__name__}）。")

COLUMNS = {"score": "组合评分", "knn_rank": "KNN", "multimodal_rank": "多模态", "rag_rank": "RAG"}


def dispersion(frame: pd.DataFrame, end: str) -> dict:
    """Count exact ties on observed sessions, excluding missing scores from denominators."""
    if (frame.empty or frame.duplicated(["date", "stock"]).any() or frame.date.isna().any()
            or frame.date.max() != pd.Timestamp(end) or frame.stock.isna().any()):
        raise ValueError("复盘样本重复或日期不一致。")
    sizes = frame.groupby("date").size()
    rows = []
    trend = pd.DataFrame(index=sizes.index)
    for key, label in COLUMNS.items():
        values = frame[key].dropna()
        if not values.empty and (not pd.api.types.is_numeric_dtype(values) or not np.isfinite(values).all()):
            raise ValueError("评分明细出现无效值。")
        counts = frame.groupby(["date", key], observed=True).size()
        metrics = counts.groupby(level=0).agg(["size", "max", "sum"]).reindex(sizes.index, fill_value=0)
        shares = metrics["max"] / metrics["sum"].replace(0, np.nan)
        trend[key] = shares
        last = metrics.iloc[-1]
        count = int(last["sum"])
        rows.append(dict(key=key, label=label, valid=count, unique=int(last["size"]), largest=int(last["max"]),
                         missing=int(sizes.iloc[-1])-count, concentration=float(shares.iloc[-1]) if count else None,
                         mean=float(shares.mean()) if shares.notna().any() else None,
                         high_streak=int(shares.ge(.8).iloc[::-1].cumprod().sum())))
    trend.index = trend.index.strftime("%Y-%m-%d")
    return dict(date=end, start=trend.index[0], sessions=len(sizes), stocks=int(sizes.iloc[-1]),
                metrics=rows, history=trend.reset_index().astype(object).where(lambda d: d.notna(), None).to_dict("records"))


@lru_cache(maxsize=6)
def _measure(run: str, role: str, digest: str, rows: int, end: str) -> dict:
    path = artifact_run_dir(run, create=False) / "reports" / "review" / f"{role}.parquet"
    with path.open("rb") as source:
        if sha256(source.read()).hexdigest() != digest:
            raise ValueError("评分样本核验失败。")
        source.seek(0)
        data = pd.read_parquet(source, columns=["stock", "date", *COLUMNS])
    if len(data) != rows:
        raise ValueError("样本量与日报不一致。")
    return dispersion(data, end)


def payload(args: dict) -> dict:
    """Keep the independent study and the frozen account on distinct clocks."""
    role = args.get("account", "production")
    if set(args) - {"account", "symbol"} or role not in ("production", "research_best"):
        raise ValueError("请选择生产模拟或研究优选。")
    symbol = args.get("symbol", "").upper()
    if "symbol" in args and not stock_chart_api.SYMBOL.fullmatch(symbol):
        raise ValueError("请输入完整代码，如 003012.SZ。")
    study = price_repair.summary()
    result = dict(account=role, study=study, status="unavailable", message="尚无已核验的账户复盘样本。")
    if symbol and study.get("status") == "ready":
        item = price_repair.symbol(symbol, study["start"], study["end"])
        if item["status"] == "ready" and item["run_id"] != study["run_id"]:
            raise ValueError("研究版已切换，请刷新后重试。")
        result["stock"] = item
    entries = daily_report._catalog()
    from . import trend_health
    target = intent_store.data_update.latest_complete_session() if entries else None
    result["trend"] = trend_health.snapshot(target)
    if not entries:
        return result
    report = daily_report._load(entries[0])
    result["portfolio_stage"] = portfolio_stage(target, daily_report.stage(target).get("run_id"))
    result["rag_coverage"] = score_evidence.coverage(target)
    review = report.get("review", {}).get(role, {})
    proof = review.get("evidence")
    account = report.get("accounts", {}).get(role, {})
    if not proof or account.get("status") != "ready":
        return result
    if (proof["ledger_run_id"] != account["ledger_run_id"] or proof["date"] != report["date"]
            or account["as_of"] != report["date"] or daily_report.role_ledger(report["source"], role) != proof["ledger_run_id"]):
        raise ValueError("评分证据与账户版本不匹配。")
    metrics = _measure(proof["run_id"], role, proof["sha256"], proof["rows"], report["date"])
    experts = {row["label"]: row for row in review.get("experts", [])}
    result.update(metrics, status="ready", run_id=report["run_id"], model_id=account["model_id"],
                  message="", metrics=[{**m, **{k: experts.get(m["label"], {}).get(k)
                                                for k in ("common_rank_ic", "common_count", "common_observations")}}
                                      for m in metrics["metrics"]])
    return result
