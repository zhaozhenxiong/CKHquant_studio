"""Read-only date availability for the selected replay version."""

from __future__ import annotations

import pandas as pd

from . import data_update, expert_replay
from .expert_historical_manifest import MODE


def _range(days: pd.DatetimeIndex) -> dict | None:
    if days.empty:
        return None
    return {"start": str(days[0].date()), "end": str(days[-1].date()), "sessions": len(days)}


def describe(spec: dict) -> dict:
    """Describe the submitted period without constructing an account or queuing work."""
    release = spec["release"]
    calendar = data_update.trading_sessions().unique().sort_values()
    start, end = (pd.Timestamp(spec[field]) for field in ("start", "end"))
    versions = release.get("model_versions") or []
    if release.get("replay_mode") == MODE:
        scores = pd.DatetimeIndex(pd.to_datetime(release["historical_sessions"]))
    else:
        if not versions:
            _, report, _ = expert_replay._source(spec["source_run_id"])
            versions = [{"valid_from": fold["evaluation_start"], "valid_through": fold["evaluation_end"]}
                        for fold in expert_replay._reported_folds(report)]
        periods = [(pd.Timestamp(row["valid_from"]), pd.Timestamp(row["valid_through"])) for row in versions]
        if (release["status"] == "production_fallback" and release["arm"] == "knn60_multimodal40"
                and release.get("as_of") and periods):
            from .expert_joint_evolution import latest_evidence_day

            latest = latest_evidence_day(release)
            if latest:
                periods[-1] = (periods[-1][0], max(periods[-1][1], pd.Timestamp(latest)))
        scores = calendar[:0]
        for first, last in periods:
            scores = scores.union(calendar[(calendar >= first) & (calendar <= last)])
    if calendar.empty or scores.empty:
        raise ValueError("该模型没有可核验的回放交易日。")
    scores = scores.sort_values()
    requested = calendar[(calendar >= start) & (calendar <= end)]
    covered = requested.intersection(scores)
    missing = requested.difference(scores)
    suggestion = _range(covered) if len(covered) and not len(calendar[
        (calendar >= covered[0]) & (calendar <= covered[-1])
    ].difference(scores)) else None
    if end > calendar[-1] or start < calendar[0]:
        code, message = "calendar_unverified", "请求超出已核验交易日历。"
    elif requested.empty:
        code, message = "no_trading_sessions", "所选开始日至结束日没有交易日。"
    elif len(missing):
        if requested[0] < scores[0]:
            code, message = "before_model_coverage", f"最早可回测日为 {scores[0].date()}，请求含更早交易日。"
        elif requested[-1] > scores[-1]:
            code, message = "after_model_coverage", f"评分和行情已核验至 {scores[-1].date()}，请求含更晚交易日。"
        else:
            code, message = "model_coverage_gap", f"请求区间内有 {len(missing)} 个交易日缺少可核验评分。"
    else:
        code, message = "ready", "回测日期已核验。"
    return {
        "status": "ready" if code == "ready" else "blocked", "code": code, "message": message,
        "source_run_id": spec["source_run_id"], "model_version": spec.get("model_version"),
        "requested": {"start": spec["start"], "end": spec["end"]},
        "requested_trading_range": _range(requested), "supported": _range(scores),
        "effective": _range(covered) if code == "ready" else None,
        "uncovered": _range(missing), "suggestion": suggestion if code != "ready" else None,
    }
