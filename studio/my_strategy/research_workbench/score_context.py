"""Report-bound score sources and independent diagnostics for missing trading sessions."""
from __future__ import annotations

import json
import logging
from urllib.parse import parse_qs

import pandas as pd

from . import daily_report

LOG = logging.getLogger(__name__)


def report_scores(symbol: str, start: str, end: str, run: str, role: str):
    """Read a frozen account's original ledger, never resolve a moving model alias."""
    report = daily_report.payload(run)["report"]
    return _bound_scores(symbol, start, end, run, role, report)


def _bound_scores(symbol: str, start: str, end: str, run: str, role: str, report: dict):
    from . import stock_score_sources

    if not report or report.get("run_id") != run or role not in daily_report.ACCOUNTS:
        raise ValueError("未找到指定的报告和账户。")
    a = report["accounts"].get(role) or {}
    if (a.get("status") != "ready" or a.get("as_of") != report["date"]
            or a.get("arm") not in {"candidate", "baseline"}
            or a.get("ledger_run_id") != daily_report.role_ledger(report["source"], role)
            or not a.get("model_id") or not a.get("package_id")):
        raise ValueError("日报与模拟账户无法对齐，未切换到其他评分来源。")
    if end > report["date"]:
        raise ValueError(f"该日报截至 {report['date']}，请缩短查询范围或切换报告。")
    rows, meta = stock_score_sources._configured(symbol, start, end, a["ledger_run_id"], a["arm"], a["cost"], "")
    if (meta["run_id"] != a["ledger_run_id"] or meta["account"] != a["arm"]
            or meta.get("package_id") != a["package_id"] or meta["model_id"] != a["model_id"]
            or meta["source_end"] != report["date"] or meta["cost"] != a["cost"]):
        raise ValueError("冻结评分的模型、策略包、账户或日期不符。")
    meta.update(report_run=run, report_date=report["date"], report_account=role,
                source_label=f"{a['label']} · 日报冻结账本")
    return rows, meta


def _published_change(report: dict, role: str, symbol: str, current: dict) -> dict | None:
    """Compare two actually published ranks on handover, for display only."""
    from . import latent_api, score_snapshot

    source = report["source"]
    prior_id, prior_day = source.get("prior_run_id"), source.get("prior_day")
    if not prior_id or not prior_day or current.get("rank") is None:
        return None
    try:
        calendar = daily_report.data_update.trading_sessions().strftime("%Y-%m-%d").tolist()
        index = calendar.index(report["date"])
        if not index or calendar[index - 1] != prior_day:
            return None
        prior = daily_report.payload(prior_id)["report"]
        account = prior["accounts"][role]
        if (prior["date"] != prior_day or prior["run_id"] != prior_id or account["status"] != "ready"
                or account["as_of"] != prior_day or account["cost"] != report["accounts"][role]["cost"]
                or account["ledger_run_id"] != daily_report.role_ledger(prior["source"], role)):
            return None
        snapshot = score_snapshot.for_account(account, prior_day, [symbol])
        row = snapshot["rows"][symbol]
        if (snapshot["date"] != prior_day or row.get("rank") is None
                or any(snapshot[k] != account[k] for k in ("ledger_run_id", "arm", "model_id", "package_id"))):
            return None
        return dict(date=prior_day, run_id=prior_id, model_id=account["model_id"], rank=row["rank"],
                    score=row["score"], rank_change=row["rank"] - current["rank"],
                    score_change=current["score"] - row["score"])
    except (KeyError, OSError, TypeError, ValueError, RuntimeError, latent_api.RouteError):
        LOG.warning("Previous published rank unavailable for %s on %s (%s)", symbol, prior_day, prior_id, exc_info=True)
        return None


def _account_history(symbol: str, start: str, end: str, run: str, role: str, report: dict) -> dict:
    from . import score_consistency, score_snapshot

    frame, meta = _bound_scores(symbol, start, end, run, role, report)
    account = report["accounts"][role]
    sessions = [point["date"] for point in account["history"] if start <= point["date"] <= end]
    if not sessions or sessions != sorted(set(sessions)):
        raise ValueError("必须使用所选账户实际核验过的交易日。")
    if not frame.empty and (frame.date.duplicated().any() or not frame.stock.eq(symbol).all()
                            or not frame.date.dt.strftime("%Y-%m-%d").isin(sessions).all()):
        raise ValueError("账户评分的交易日或股票不匹配。")
    fields = ["date", "fold", "score", "rank", "eligible", "rank_from", "rank_to", "knn_rank", "multimodal_rank",
              "rag_rank", "knn_weight", "multi_weight", "rag_weight", "knn_contribution",
              "multimodal_contribution", "rag_contribution"]
    scores = frame[[k for k in fields if k in frame]].copy()
    scores["date"] = pd.to_datetime(scores.date).dt.strftime("%Y-%m-%d")
    records = json.loads(scores.to_json(orient="records", double_precision=15))
    by_day = {r["date"]: r for r in records}
    history = [by_day.get(day, dict(date=day, score=None, rank=None, eligible=None)) for day in sessions]
    calendar = daily_report.data_update.trading_sessions() if len(history) > 1 else None
    for prev, item in zip(history, history[1:]):
        if (pd.Timestamp(item["date"]) - pd.Timestamp(prev["date"])).days > 1 and (
                (calendar > prev["date"]) & (calendar < item["date"])).any():
            item["comparison_reason"] = "前日账本缺失"
            continue
        if (item["date"] != report["date"] and item.get("fold") and item["fold"] == prev.get("fold")
                and prev.get("rank") is not None and item.get("rank") is not None):
            item.update(previous_rank=prev["rank"], previous_score=prev["score"],
                        rank_change=prev["rank"] - item["rank"], score_change=item["score"] - prev["score"])
    # Only the observed close may inherit portfolio facts. Earlier rows stay in this ledger's version.
    if sessions[-1] == report["date"]:
        day = report["date"]
        snap = score_snapshot.for_account(account, day, [symbol])
        if snap["date"] != day or any(snap[k] != account[k] for k in score_consistency.IDENTITY):
            raise ValueError("评分来源与冻结账户不一致。")
        current = history[-1]
        reference = snap["rows"][symbol]
        score_consistency.match_score(dict(current, stock=symbol), reference, "个股正式评分")
        if reference["rank"] is not None and current["eligible"] != snap["pool_size"]:
            raise ValueError("全池规模与日报不符。")
        positions = [r for r in account["positions"] if r["stock"] == symbol]
        plan = account["plan"]
        for rows in (positions, account.get("watchlist", []), plan.get("items", [])):
            for row in rows:
                if row["stock"] == symbol:
                    score_consistency.match_score(row, reference, "日报")
        due = plan.get("rebalance_due")
        target = next((r.get("target_weight") for r in plan.get("items", []) if r["stock"] == symbol), None)
        current.update(reference)
        if (account.get("continuation") or {}).get("anchor") == day:
            current["published_comparison"] = _published_change(report, role, symbol, current)
        current.update(eligible=snap["pool_size"], holding_shares=sum(r["shares"] for r in positions),
                       rebalance_target=False if due is False else
                       (target > 0 if due is True and target is not None else None))
    return dict(status="ready", message="", symbol=symbol, history=history, report_run=run, report_account=role,
                handover_date=(account.get("continuation") or {}).get("anchor"),
                report_date=report["date"], label=account["label"], model_id=meta["model_id"],
                package_id=meta["package_id"], ledger_run_id=meta["run_id"], cost=meta["cost"])


def account_scores(query: str) -> dict:
    """Keep a verified prefix while today's report is pending. Pinned and historical queries stay exact."""
    from . import expert_replay, latent_api, stock_score_history

    params = parse_qs(query, strict_parsing=True, keep_blank_values=True, max_num_fields=6)
    keys = {"symbol", "start", "date"}
    pin = {"report_run", "report_account", "report_date"}
    if set(params) not in (keys, keys | pin) or any(len(v) != 1 or not v[0] for v in params.values()):
        raise ValueError("必须指定证券和起止日。指定日报时须同时提供运行编号、日期和账户。")
    request = stock_score_history.parse({k: params[k][0] for k in keys})
    end = request["end"]
    role = params.get("report_account", ["production"])[0]
    run = params.get("report_run", [None])[0]
    day = expert_replay._day(params["report_date"][0]) if run else end
    if role not in daily_report.ACCOUNTS or (run and (not latent_api.ID.fullmatch(run) or day < end)):
        raise ValueError("日报账户、编号或截止日无效。")
    try:
        latest = daily_report.data_update.latest_complete_session()
        if not run and end != latest:
            run = next((r["run_id"] for r in daily_report._catalog() if r["date"] == end), None)
            if not run:
                raise FileNotFoundError(day)
        payload = daily_report.payload(run)
        report = payload["report"]
        if (not run and end == latest and not report and payload.get("target_date") == end
                and payload.get("status") in {"unavailable", "running", "pending"}):
            # Resolve one archived edition. Never fall back on a damaged or replaced same-day report.
            entry = next(iter(payload.get("history") or []), None)
            # A secondary export can fail while this account still passes _bound_scores.
            if entry and entry["status"] in {"ready", "partial"} and request["start"] <= entry["date"] < end:
                run, day = entry["run_id"], entry["date"]
                report = daily_report.payload(run)["report"]
        if not report or report.get("date") != day:
            raise FileNotFoundError(day)
        view = _account_history(request["symbol"], request["start"], min(end, day), run or report["run_id"], role, report)
        if day < end:
            calendar = daily_report.data_update.trading_sessions().strftime("%Y-%m-%d")
            pending = [date for date in calendar if day < date <= end]
            if not pending or pending[-1] != end:
                raise ValueError("等待发布的交易日不在已核验日历内。")
            view.update(requested_end=end, pending_dates=pending)
        return view
    except FileNotFoundError:
        message = "该日暂无匹配的账户日报，保留评分缺口。"
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, latent_api.RouteError):
        LOG.warning("无法核验 %s 的账户评分 %s %s %s", request["symbol"], day, role, run, exc_info=True)
        message = "原账户日期、版本或评分核验未通过，未替换为研究分。"
    return dict(status="unavailable", message=message, history=[])


def research_scores(symbol: str, start: str, end: str):
    """Read the separate momentum/volatility study without touching original model scores."""
    from . import price_repair

    result = price_repair.symbol(symbol, start, end)
    if (result.get("status") != "ready" or not result.get("research_only") or result.get("stock") != symbol
            or not result.get("snapshot_id") or not result.get("run_id") or not result.get("rows")):
        raise ValueError("该区间没有可核验的独立价格研究。")
    rows = pd.DataFrame(result["rows"])
    if (not rows.stock.eq(symbol).all() or rows.date.duplicated().any()
            or not rows.date.between(max(start,result["start"]), min(end,result["end"])).all()
            or not rows.eligible_after.eq(rows.score.notna()).all()):
        raise ValueError("独立价格研究的日期、证券或合格记录不一致。")
    selected = rows.loc[rows.eligible_after].rename(columns={"pool_size":"eligible"}).copy()
    selected["date"] = pd.to_datetime(selected.date)
    selected["reason"] = selected.restored.map({True:"该日恢复研究资格，原模型分数保持不变。",
                                                False:"使用独立动量与低波动规则。"})
    return selected, dict(source_start=result["start"], source_end=result["end"], run_id=result["run_id"],
                          model_id=price_repair.LABEL, snapshot_id=result["snapshot_id"], research_only=True,
                          source_label="价格复核 · 独立规则", notes=[price_repair.DETAIL, *price_repair.LIMITS])


def diagnostics(symbol: str, missing: list[str]) -> tuple[dict, dict]:
    """Use the independent price audit for explanation only, never as substitute scores."""
    if not missing:
        return {}, {}
    try:
        from . import price_repair

        audit = price_repair.symbol(symbol, missing[0], missing[-1])
        if (audit.get("status") != "ready" or audit.get("stock") != symbol
                or not audit.get("snapshot_id") or not audit.get("run_id")):
            return {}, {}
        reasons = {row["date"]: row["reason"] for row in audit["rows"]}
        if len(reasons) != len(audit["rows"]):
            raise ValueError("价格核验包含重复交易日。")
        return reasons, {"run_id": audit["run_id"], "snapshot_id": audit["snapshot_id"]}
    except (ImportError, KeyError, ValueError, TypeError, OSError) as error:
        LOG.warning("Price diagnostic unavailable for %s: %s", symbol, error)
        return {}, {}


def missing_reason(day: str, meta: dict, closes: dict, reasons: dict) -> tuple[str, str]:
    """Keep audit gaps distinct from sessions outside the score archive."""
    if day > meta["source_end"] or day < (meta.get("source_start") or ""):
        return "outside", "超出评分覆盖"
    code = reasons.get(day)
    if code in {"price_mismatch", "volume_mismatch", "missing_reference", "missing_factor", "missing_adjusted"}:
        return "verification", {
            "price_mismatch": "成交价与参考不一致", "volume_mismatch": "成交量或参考未核验",
            "missing_reference": "缺成交参考", "missing_factor": "缺复权因子",
            "missing_adjusted": "缺复权价格",
        }[code]
    if code == "warmup":
        return "warmup", "特征预热期"
    if day not in closes or code in {"not_traded", "missing_raw"}:
        return "no_close", "无真实收盘"
    return "other", "特征无效" if code == "invalid_features" else "当日无合格评分"
