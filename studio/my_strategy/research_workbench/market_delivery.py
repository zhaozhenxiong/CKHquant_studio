"""Check the market page against a published close without updating market inputs."""
from __future__ import annotations

import logging
import math
import time
from urllib.parse import urlencode

from . import daily_report as daily, score_consistency

LOG = logging.getLogger(__name__)
# Keep the old first-page checks untouched. Only the writer can attest the current edition.
RECEIPT = "market_delivery_v2.json"


class Mismatch(ValueError):
    """A user-facing discrepancy between the close and the actual market response."""


def _shared(report: dict) -> bool:
    """A shared model can have distinct alias revisions and simulated cash balances."""
    if not report.get("direct", {}).get("enabled"):
        return False
    source, accounts = report["source"], report["accounts"]
    live, research = accounts["production"], accounts["research_best"]
    if (live.get("status") != "ready" or not live.get("package_id")
            or live["package_id"] != research.get("package_id")):
        return False
    for role in daily.ACCOUNTS:
        account = accounts[role]
        version = source.get("versions", {}).get(role, {})
        if (not version.get("revision") or version["revision"] != account.get("lifecycle_revision")
                or version.get("package_id") != account["package_id"] or account.get("as_of") != report["date"]
                or account.get("ledger_run_id") != daily.role_ledger(source, role)):
            raise Mismatch("共享账本的账户日期、登记修订或策略包不一致。")
    if (live.get("arm") != "candidate" or any(not live.get(key) or live[key] != research.get(key)
            for key in ("model_id", "ledger_run_id", "cost", "arm"))):
        raise Mismatch("共享策略的模型、账本或费用口径不一致。")
    return True


def _check(report: dict, role: str, account: dict, review_run: str) -> dict:
    from . import market_context

    day, run = report["date"], report["run_id"]
    ledger = daily.role_ledger(report["source"], role)
    if account["as_of"] != day or ledger != account["ledger_run_id"]:
        raise Mismatch("日报账户与日结账本不一致。")
    # The live account must follow the UI. A distinct, pending research package is report-bound.
    query = urlencode(dict(mode="latest", selection=role))
    pinned = query + "&" + urlencode(dict(close_run=run))
    view = market_context.context(pinned if role == "research_best" and report.get("direct", {}).get("enabled") else query)
    market, meta = view["market"], view["strategy"]
    if (view.get("date") != day or market.get("date") != day or market.get("industry_date") != day
            or market.get("status") != "available" or market.get("revision") != report["source"]["revision"]):
        raise Mismatch("市场行情、行业日期或版本与日报不一致。")
    if meta.get("status") != "available":
        raise Mismatch(meta.get("reason") or "市场暂时无法解析日结账户。")
    for key, name in (("signal_date", "信号"), ("date", "估值"), ("ledger_end", "账本")):
        if meta.get(key) != day:
            raise Mismatch(f"市场{name}截至 {meta.get(key) or '未知'}，日报为 {day}。")
    expected = dict(close_run=run, run_id=ledger, selection=role, account=account["arm"],
                    package_id=account["package_id"], model_id=account["model_id"],
                    lifecycle_revision=account["lifecycle_revision"], cost=account["cost"])
    if any(not value or meta.get(key) != value for key, value in expected.items()):
        raise Mismatch("市场与日报的策略版本、账本、账户或成本不一致。")
    balances = meta["summary"]
    if (balances.get("positions") != len(account["positions"]) or any(
            not math.isclose(balances[key], account[key], rel_tol=0, abs_tol=0.01)
            for key in ("equity", "cash"))):
        raise Mismatch("市场账户权益、现金或持仓数与日报不一致。")
    plan, actual = account["plan"], meta.get("plan") or {}
    if (plan.get("status") not in {"ready", "hold", "blocked"} or any(
            plan.get(key) != actual.get(key) for key in ("status", "signal_date", "execution_date", "rebalance_due"))):
        raise Mismatch("市场的次日预案与日报不一致。")
    if plan["status"] != "blocked" and (
            plan.get("signal_date") != day or not report.get("next_day")
            or plan.get("execution_date") != report["next_day"] or report["next_day"] <= day):
        raise Mismatch("预案未使用当日信号或下一交易日。")
    count = meta.get("score_count")
    if not meta.get("synced") or type(count) is not int or count < 1:
        raise Mismatch("市场未读取到当日有效评分。")
    # A latest summary alone cannot establish that the drill-down returns those scores.
    page = market_context.strategy(pinned + "&" + urlencode(dict(date=day, table="candidates")), all_rows=True)
    if (page.get("status") != "available" or page.get("date") != day
            or any(page["context"].get(key) != value for key, value in expected.items())
            or len(page.get("rows") or []) != count or page["pagination"]["total"] != count
            or any(row.get("date") != day or row.get("score") is None or not math.isfinite(row["score"])
                   for row in page["rows"])):
        raise Mismatch("当日候选明细缺失或与市场评分来源不符。")
    score_consistency.verify_market(report, role, page["rows"], review_run)
    label = {"ready": "调仓", "hold": "维持持仓", "blocked": "暂停"}[plan["status"]]
    detail = f"{plan['execution_date']} {label}" if plan["status"] != "blocked" else "次日预案已暂停"
    return dict(signal_date=day, ledger_run_id=ledger, model_id=account["model_id"],
                package_id=account["package_id"], arm=account["arm"],
                score_count=count, plan_status=plan["status"], execution_date=plan.get("execution_date"),
                message=f"已核对 {count:,} 只市场与个股评分、排名、日报持仓及观察名单。{detail}。")


def _summary(state: dict) -> dict:
    channels = state["channels"]
    if channels["research_best"].get("alias_of") == "production":
        # Mirror later retries without consuming a second budget or replaying the research balance.
        alias = dict(channels["production"], alias_of="production", attempts=0)
        channels = dict(channels, research_best=alias)
    status = channels["production"]["status"]
    if status == "completed" and channels["research_best"]["status"] != "completed":
        status = "partial"
    return dict(state, channels=channels, status=status, production_ready=channels["production"]["status"] == "completed",
                can_retry=any(item["status"] == "blocked" and item["attempts"] for item in channels.values()))


def stage(result: dict) -> dict:
    """Read only a receipt for the displayed edition. Never run probes from a GET."""
    day, run = result.get("date"), result.get("run_id")
    if result.get("status") not in {"completed", "partial"} or not run:
        return {}
    try:
        saved = daily._read(RECEIPT, {})
        if saved.get("version") == 2 and saved.get("run_id") == run and saved.get("date") == day:
            return _summary(saved)
    except (ValueError, OSError, AttributeError, TypeError, KeyError):
        LOG.warning("Cannot read market delivery receipt for %s", run, exc_info=True)
    return dict(date=day, run_id=run, status="pending", message="等待日报发布后核对市场信号和账户。")


def _pending() -> dict:
    return dict(status="queued", attempts=0, max_attempts=daily.MAX_ATTEMPTS)


def request_retry(day: str, run: str) -> bool:
    """Queue exhausted checks only, never resubmit a quote update for a stale UI request."""
    if not daily.ROOT.is_dir() or day != daily.data_update.latest_complete_session():
        return False
    with daily._lock(daily.ROOT / "publish.lock"):
        current = stage(daily.stage(day))
        if current.get("run_id") != run or not current.get("can_retry"):
            return False
        for role, item in current["channels"].items():
            if item["status"] == "blocked" and item["attempts"]:
                current["channels"][role] = _pending()
        daily.write_json(daily.ROOT / RECEIPT, _summary(current))
        return True


def reconcile(result: dict) -> dict:
    """Called only by the daily writer under the publication lock, after publishing the index."""
    state = stage(result)
    if not state:
        return {}
    if "channels" not in state:
        state = dict(version=2, date=result["date"], run_id=result["run_id"],
                     channels={key: _pending() for key in daily.ACCOUNTS})
    report = None
    for role, item in state["channels"].items():
        if item.get("alias_of") == "production" and role == "research_best":
            continue
        if item["status"] not in {"retrying", "running", "queued"} or item.get("retry_after", 0) > time.time():
            continue
        if item["attempts"] >= daily.MAX_ATTEMPTS:
            daily._failure(item, "市场核对中断，已达重试上限。")
        else:
            # Spend the attempt before inspecting the ledger. A crash cannot reset its allowance.
            item.update(status="running", attempts=item["attempts"]+1, next_retry_at=None,
                        message="正在核对市场信号和账户。", retry_after=time.time()+60)
            daily.write_json(daily.ROOT / RECEIPT, _summary(state))
            try:
                if report is None:
                    entry = daily._catalog()[0]
                    report = daily._load_core(entry)
                    review_run = entry.get("stages", {}).get("review", {}).get("run_id", report["run_id"])
                if (report["run_id"], report["date"]) != (result["run_id"], result["date"]):
                    raise Mismatch("最新日报已变化，等待核验新版本。")
                account = report["accounts"][role]
                if account.get("status") != "ready":
                    # Only the report workflow can restore an absent account.
                    item.update(status="skipped" if role == "research_best" else "blocked", attempts=0,
                                message=account.get("message") or "等待日报恢复该账户。")
                elif role == "research_best" and _shared(report):
                    score_consistency.verify_alias(report, review_run)
                    item.update(alias_of="production")
                else:
                    item.update(status="completed", **_check(report, role, account, review_run))
            except (Mismatch, score_consistency.ScoreMismatch) as exc:
                daily._failure(item, str(exc))
            except Exception as exc:
                LOG.exception("Market delivery check failed for %s %s", result["run_id"], role)
                daily._failure(item, f"市场核对暂不可用（{type(exc).__name__}）。")
        item["checked_at"] = daily._now()
        daily.write_json(daily.ROOT / RECEIPT, _summary(state))
    return _summary(state)
