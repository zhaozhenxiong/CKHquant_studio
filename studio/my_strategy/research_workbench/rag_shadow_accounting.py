"""Read-only corporate action review, separate from sealed shadow results and release gates."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from . import rag_shadow as store, rag_shadow_paper as paper


LOG = logging.getLogger(__name__)
_INVALID = (OSError, ValueError, KeyError, TypeError, OverflowError, store.ShadowIntegrityError)


def _positions(root: Path, candidate: dict, doc: dict) -> tuple[dict, pd.DatetimeIndex]:
    """Rebuild record-date holdings from consecutive sealed, next-open broker fills."""
    from .rag_shadow_jobs import trading_sessions

    settlement = doc["metadata"]["settlement"]
    calendar = paper._calendar(trading_sessions())
    first, last = settlement["first_session"], doc["as_of"]
    sessions = calendar[(calendar >= first) & (calendar <= last)]
    days = sessions.strftime("%Y-%m-%d").tolist()
    sealed = [day for day in store._days(root, candidate["candidate_id"], "shadow") if day <= last]
    if (len(days) < 2 or days[0] != first or days[-1] != last or len(days) != settlement["sessions"]
            or settlement["observed_through"] != last or days != sealed):
        raise ValueError("影子结算区间与交易日历不一致。")
    holdings = {cost: {} for cost in paper.COSTS}
    rows = {cost: [] for cost in paper.COSTS}
    fills = {cost: 0 for cost in paper.COSTS}
    for i, day in enumerate(days):
        snapshot = doc if day == last else store._snapshot(root, candidate["candidate_id"], "shadow", day)
        for trade in snapshot["ledger"]:
            cost, stock, shares = trade["cost_scenario"], trade["symbol"], trade["shares"]
            before = holdings[cost].get(stock, 0)
            sign = {"BUY": 1, "REDUCE": -1, "SELL": -1}[trade["action"]]
            if (not i or trade["date"] != day or trade["signal_date"] != days[i - 1]
                    or stock not in candidate["identity"]["scope"] or type(shares) is not int or shares <= 0
                    or before != trade["position_before"] or before + sign * shares != trade["position_after"]
                    or trade["position_after"] < 0):
                raise ValueError("影子账本的成交日或持仓变化不连续。")
            holdings[cost][stock] = before + sign * shares
            fills[cost] += 1
        for cost, positions in holdings.items():
            rows[cost].extend((day, symbol, shares) for symbol, shares in positions.items() if shares)
    for cost in paper.COSTS:
        if fills[cost] != settlement["verification"][cost]["decisions"]["fills"]:
            raise ValueError("影子账本与结算成交笔数不一致。")
    return {cost: {"positions": pd.DataFrame(values, columns=["date", "stock", "shares"])}
            for cost, values in rows.items()}, sessions


def review(root: Path, candidate: dict, doc: dict) -> dict:
    """Recheck late exchange evidence on each read. Never change the sealed accounting status."""
    from . import rag_expert_fusion_live as live

    settlement = doc["metadata"].get("settlement")
    if settlement is None:
        return {"status": "waiting", "message": "尚无次日开盘结算记录。"}
    blocked = {"status": "blocked", "reason": "invalid_shadow_ledger", "message": "影子结算与成交记录待核验。"}
    try:
        first, last = store._day(settlement["first_session"]), doc["as_of"]
        blocked.update(from_date=first, through=last, sealed_status=settlement["accounting"]["status"])
        for cost in paper.COSTS:
            checks = settlement["verification"][cost]
            if (any(checks[k] is not True for k in ("cash_verified", "equity_verified", "next_session_verified"))
                    or checks["decisions"]["verified"] is not True):
                return blocked
        certificate = live.DATA_ROOT / "metadata" / "exchange_corporate_actions" / "coverage.json"
        if not certificate.is_file():
            return {**blocked, "reason": "unverified_corporate_action_coverage",
                    "message": f"现金、权益及成交时点已核验。缺少 {first} 至 {last} 的交易所公司行动凭证，补齐后刷新复核。"}
        scenarios, sessions = _positions(root, candidate, doc)
    except _INVALID as exc:
        LOG.warning("影子账本无法复核 %s: %s", doc["as_of"], exc)
        return blocked

    try:
        if not certificate.resolve(strict=True).is_relative_to(certificate.parent.resolve(strict=True)):
            raise ValueError("公司行动清单路径超出核验目录。")
        digest = live._sha(certificate)
        evidence = live._actions(certificate, candidate["identity"])
        if evidence["sha256"] != digest or not isinstance(evidence["events"], list):
            raise ValueError("公司行动清单无效。")
        for event in evidence["events"]:
            if event["stock"] not in candidate["identity"]["scope"]:
                raise ValueError("公司行动证券不属于锁定股票池。")
            quantity = event["cash_per_share"] if event["kind"] == "cash_dividend" else event["share_ratio"]
            if isinstance(quantity, bool):
                raise ValueError("公司行动数量无效。")
            for field in ("record_date", "effective_date"):
                day = store._day(event[field])
                if first <= day <= last and pd.Timestamp(day) not in sessions:
                    raise ValueError("登记日或生效日不在交易日历中。")
        result = paper._accounting(scenarios, sessions, evidence)
    except _INVALID as exc:
        LOG.warning("影子公司行动凭证无法复核 %s: %s", last, exc)
        return {**blocked, "reason": "invalid_corporate_action_coverage",
                "message": f"请核对 {first} 至 {last} 的交易所凭证范围、来源文件及事件明细。"}
    message = (f"两档成本合计 {len(result['unresolved'])} 项权益尚未入账，仍待核对。"
               if result["unresolved"] else "公司行动独立复核通过，原封存结果与验收资格不变。")
    return {**blocked, **result, "message": message}
