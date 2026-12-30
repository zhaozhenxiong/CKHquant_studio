"""Point-in-time score display shared by the market, daily review and personal accounts.

A comparison is calculated within one verified ledger and arm. It has no role
in order generation, including when a different account traded yesterday.
"""
from __future__ import annotations

import json
import logging
import sqlite3

import numpy as np
import pandas as pd

from . import data_update, latent_api, market_decisions, production_backtest_visuals

LOG = logging.getLogger(__name__)


class ScoreUnavailable(ValueError):
    """A recoverable gap in the scoring record, distinct from a provenance mismatch."""


def global_ranks(frame: pd.DataFrame) -> pd.Series:
    """Keep sealed ranks, or apply the documented stock-code tie break over the entire eligible pool."""
    scores = pd.to_numeric(frame["score"], errors="raise")
    eligible = np.isfinite(scores)
    for key in ("qualified", "signal_eligible"):
        if key in frame:
            eligible &= frame[key].eq(True)
    if "global_rank" in frame:
        ranks = pd.to_numeric(frame["global_rank"], errors="raise")
        if ranks.notna().any():
            return ranks.where(eligible)
    elif "signal_eligible" not in frame and "qualified" not in frame:
        # A legacy short list does not establish a full-pool ranking.
        return pd.Series(np.nan, index=frame.index)
    pool = frame.loc[eligible].assign(score=scores[eligible]).sort_values(["score","stock"], ascending=[False,True])
    return pd.Series(range(1, len(pool)+1), index=pool.index).reindex(frame.index)


def _details(source, day):
    if not getattr(source, "report", None):
        return {}
    from . import score_evidence
    try:
        return score_evidence.details(source, day)
    except (KeyError, TypeError, ValueError, OSError, sqlite3.Error, RuntimeError):
        LOG.warning("No verifiable RAG window details for %s on %s", getattr(source, "run_id", ""), day,
                    exc_info=True)
        return {}


def _status(frame, source, day):
    out = frame.assign(score_status="unknown", score_label="证据不可用")
    if "fallback_reason" not in out:
        return out
    reasons = out["fallback_reason"]
    weight = out.get("rag_weight_pct", pd.Series(np.nan,index=out.index))
    actual = out.get("effective_rag_weight_pct", pd.Series(np.nan,index=out.index))
    active = reasons.eq("") & weight.gt(0) & actual.gt(0)
    out.loc[active, "score_status"] = "normal"
    out.loc[active, "score_label"] = "正常融合"
    disabled = reasons.eq("rag_disabled") | (weight.eq(0) & reasons.isin(["", "rag_unavailable"]))
    out.loc[disabled, ["score_status","score_label"]] = ["disabled", "未启用 RAG"]
    multi = reasons.eq("multimodal_unavailable")
    out.loc[multi, ["score_status","score_label"]] = ["fallback", "多模态缺失，沿用 KNN"]
    out.loc[reasons.eq("expert_unavailable"), "score_label"] = "专家评分缺失"
    fallback = reasons.eq("rag_unavailable") & ~disabled
    out.loc[fallback, ["score_status","score_label"]] = ["fallback", "RAG 证据缺失，沿用专家评分"]
    if fallback.any() or active.any():
        details = _details(source, day)

        def label(info):
            reason = info.get("rag_reason")
            if reason == "evidence_window_unavailable":
                bars, required = info.get("window_bars"), info.get("window_required")
                span = f"{bars}/{required} 日" if bars is not None and required else "不足"
                return f"RAG 窗口{span}，沿用专家评分"
            if reason == "insufficient_mature_neighbors":
                return "成熟案例不足，沿用专家评分"
            if reason == "index_not_current":
                return "索引未更新，沿用专家评分"
            return "RAG 证据缺失，沿用专家评分"

        if details:
            warnings = {s: item["window_warning"] for s, item in details.items() if item.get("window_warning")}
            out["window_warning"] = out.stock.map(warnings).where(active)
            subset = out.loc[fallback, "stock"].map(lambda s: details.get(s, {}))
            for key in ("window_bars", "window_required", "window_reset_date", "rag_reason"):
                out[key] = subset.map(lambda item: item.get(key))
            out.loc[fallback, "score_label"] = subset.map(label)
    return out


def _read(source, account, table, day):
    return market_decisions.read(source, account, table, day=day)


def _validate(frame, day):
    if frame.stock.isna().any() or frame.stock.duplicated().any():
        raise ValueError("评分账本缺少股票代码或同日代码重复。")
    if "date" in frame and not pd.to_datetime(frame.date).eq(pd.Timestamp(day)).all():
        raise ValueError("评分证据超出所选交易日。")


def enrich(frame: pd.DataFrame, source, account: str, dates: list[str], day: str, *,
           handover: bool = False, decision=_read) -> tuple[pd.DataFrame, dict]:
    """Compare adjacent sealed sessions before filtering or paging, never across folds."""
    meta = dict(pool_size=0, comparison_date=None, comparison_basis="unavailable", comparable=0,
                counts=dict(normal=0, fallback=0, disabled=0, unknown=0))
    if frame.empty or not {"stock", "score"}.issubset(frame):
        return frame, meta
    if dates != sorted(set(dates)) or day not in dates:
        raise ValueError("账本交易日不唯一或缺少评分日。")
    _validate(frame, day)
    # The sealed decision ledger also keeps existing positions outside the score pool.
    # Preserve malformed or contradictory rows so delivery checks can still reject them.
    if {"current_shares", "qualified", "global_rank"}.issubset(frame):
        carry = (frame["qualified"].eq(False) & frame["current_shares"].gt(0)
                 & frame["global_rank"].isna() & frame["score"].isna())
        if "signal_eligible" in frame:
            carry &= ~frame["signal_eligible"].eq(True).fillna(False)
        carry = carry.fillna(False)
        if carry.any():
            meta["unscored_holdings"] = sorted(frame.loc[carry, "stock"].tolist())
            frame = frame.loc[~carry]
    frame = frame.reset_index(drop=True)
    result = _status(frame, source, day)
    result["rank"] = global_ranks(frame)
    groups = result.groupby("score")["rank"]
    result["rank_from"] = groups.transform("min").where(result["rank"].notna())
    result["rank_to"] = groups.transform("max").where(result["rank"].notna())
    meta["pool_size"] = int(result["rank"].count())
    meta["counts"].update({k:int(n) for k,n in result.score_status.value_counts().items()})
    pos = dates.index(day)
    result["comparison_reason"] = "前日无有效评分" if pos else "账本首日"
    if not pos:
        return result, meta
    prev_day = dates[pos-1]
    # A broken or shortened ledger must not relabel a multi-day comparison as daily.
    if (pd.Timestamp(day) - pd.Timestamp(prev_day)).days > 1 and hasattr(source, "verify_account"):
        calendar = data_update.trading_sessions()
        if ((calendar > prev_day) & (calendar < day)).any():
            result["comparison_reason"] = "前日账本缺失"
            return result, meta
    meta["comparison_date"] = prev_day
    previous = decision(source, account, "selection_candidates", prev_day)
    if previous is None or previous.empty:
        previous = decision(source, account, "score_components", prev_day)
    if previous is None or previous.empty or not {"stock","score"}.issubset(previous):
        result["comparison_reason"] = "前日账本缺失"
        return result, meta
    _validate(previous, prev_day)
    if ("fold" in previous) != ("fold" in frame):
        result["comparison_reason"] = "分段不可核验"
        return result, meta
    keys = ["stock"]
    if "fold" in frame:
        keys.append("fold")
        if frame.fold.isna().any() or previous.fold.isna().any():
            result["comparison_reason"] = "分段不可核验"
            return result, meta
        prior_fold = frame.stock.map(previous.set_index("stock").fold)
        cross = prior_fold.notna() & frame.fold.ne(prior_fold)
        result.loc[cross, "comparison_reason"] = "跨分段不可比"
    previous = previous.assign(previous_rank=global_ranks(previous), previous_score=previous.score)
    result = result.join(previous.set_index(keys)[["previous_rank","previous_score"]], on=keys, validate="one_to_one")
    valid = result["rank"].notna() & result.previous_rank.notna()
    result["rank_change"] = (result.previous_rank - result["rank"]).where(valid)
    result["score_change"] = (result.score - result.previous_score).where(valid)
    result.loc[valid, "comparison_reason"] = ""
    result.loc[result["rank"].isna(), "comparison_reason"] = "当日无有效排名"
    if valid.any():
        meta.update(comparison_basis="same_model_replay" if handover else "same_model",
                    comparable=int(valid.sum()))
    return result, meta


def for_account(account: dict, day: str, symbols: list[str]) -> dict:
    """Read only the requested stocks after ranking the verified model pool through day."""
    source = production_backtest_visuals.open_run(account["ledger_run_id"])
    arm = account["arm"]
    settings = source.report["settings"]
    if (source.run_id != account["ledger_run_id"] or source.cost != account["cost"]
            or arm not in source.accounts or not day <= account["as_of"] == settings["end"]
            or settings.get("symbols") or (arm == "candidate" and (
                source.model_id != account["model_id"] or settings.get("package_id") != account["package_id"]))):
        raise ValueError("评分来源、日期或账户版本不符。")
    sessions = pd.to_datetime(source.read(arm, "daily").date).dt.strftime("%Y-%m-%d").tolist()
    parts = _read(source, arm, "score_components", day)
    candidates = _read(source, arm, "selection_candidates", day)
    if candidates is None or candidates.empty:
        if parts is None or parts.empty or "signal_eligible" not in parts:
            raise ScoreUnavailable("当日没有可核验的全池评分记录。")
        candidates = parts.loc[parts.signal_eligible.eq(True) & np.isfinite(parts.score)]
    elif parts is not None:
        keys = ["date", "stock", "fold"]
        extra = [k for k in parts if k not in candidates]
        candidates = candidates.join(parts.set_index(keys)[extra], on=keys, validate="one_to_one")
    carried = (account.get("continuation") or {}).get("anchor") == day
    frame, meta = enrich(candidates, source, arm, sessions, day, handover=carried)
    if not meta["pool_size"]:
        raise ScoreUnavailable("无法核验当日全池排名。")
    wanted = frame.loc[frame.stock.isin(symbols)].copy()
    if "purchase_candidate" in wanted:
        wanted["selected"] = wanted["purchase_candidate"].where(wanted.planned_rebalance.eq(True)) if (
            "planned_rebalance" in wanted) else wanted.purchase_candidate
    keys = ["stock", "score", "rank", "rank_from", "rank_to", "previous_rank", "previous_score",
            "rank_change", "score_change", "comparison_reason", "score_status", "score_label", "selected",
            "knn_contribution", "multimodal_contribution", "rag_contribution", "effective_rag_weight_pct",
            "rag_reason", "window_bars", "window_required", "window_reset_date", "window_warning", "fold"]
    records = json.loads(wanted[[k for k in keys if k in wanted]].to_json(orient="records", double_precision=15))
    rows = {r["stock"]:r for r in records}
    for symbol in symbols:
        if symbol not in rows or rows[symbol].get("rank") is None:
            rows[symbol] = dict(stock=symbol, score=None, rank=None, score_status="unscored",
                                score_label="当日未进入合格评分池", comparison_reason="当日无有效评分")
    return dict(**meta, date=day, model_id=account["model_id"], package_id=account["package_id"],
                ledger_run_id=source.run_id, label=account.get("label"), arm=arm, rows=rows)


def archived_trial(report: dict) -> dict:
    """Add read-only detail to old trials only when their original source still verifies."""
    from . import daily_report

    origin = report["source"]
    try:
        entry = next((e for e in daily_report._catalog() if e["run_id"] == origin.get("report_run")), None)
        if entry is None:
            return {}
        bound = daily_report._load_core(entry)
        role = origin["account"]
        account = bound["accounts"][role]
        if (account["status"] != "ready" or account["as_of"] != bound["date"]
                or bound["date"] != origin["report_date"]
                or daily_report.role_ledger(bound["source"], role) != origin["ledger_run_id"]
                or any(account[k] != origin[k] for k in ("arm","ledger_run_id","package_id","model_id"))):
            raise ValueError("历史试算与原日报不一致。")
        items = report["positions"] + report["plan"]["items"]
        snapshot = for_account(account, report["date"], sorted({i["stock"] for i in items}))
        for item in items:
            row = snapshot["rows"][item["stock"]]
            if item.get("rank") != row["rank"] or (item.get("score") is None) != (row["score"] is None) or (
                    row["score"] is not None and abs(item["score"] - row["score"]) > 1e-9):
                raise ValueError("历史试算评分与原账本不一致。")
        return dict(snapshot, account=role, report_date=bound["date"], report_run=bound["run_id"])
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, latent_api.RouteError):
        LOG.warning("Trial detail unavailable for %s, retaining original values", report["run_id"], exc_info=True)
        return {}
