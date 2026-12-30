"""Read-only development comparisons and operational drift monitors. No alias or training writes."""

from __future__ import annotations

from math import isfinite
from statistics import fmean, pstdev

import numpy as np
import pandas as pd

from my_strategy.core.run_context import stable_hash

from . import expert_full_rag_round as rounds, expert_replay, latent_api

_FOLDS = rounds.study.DEVELOPMENT
_TABLES = ("daily", "orders", "trades", "positions", "selection_daily",
           "decision_sessions", "decision_candidates", "decision_operations")


def _source(record: dict, candidate: dict) -> tuple[dict, list[str]]:
    """Bind the frozen training and RAG receipts. Open predictions only for the two development folds."""
    source = rounds.selected_source(record | {"selected": candidate})
    root = latent_api._run_folder(source["source_run_id"])
    report = expert_replay._report_path(root)
    files = latent_api._read(expert_replay._file(root, rounds.study.expert_research.PREDICTION_EVIDENCE))["files"]
    rag = rounds.panel.metadata(source["rag_panel_run_id"])
    # Verify the complete frozen panel as bytes, without loading any withheld observations.
    panel_path = expert_replay._file(latent_api._run_folder(source["rag_panel_run_id"]), rounds.panel.SCORES)
    if (source["source_sha256"] != expert_replay._sha(report)
            or source["source_config_sha256"] != expert_replay._sha(expert_replay._file(root, "config/study.json"))
            or stable_hash(files) != latent_api._read(report)["prediction_evidence_sha256"]
            or rag["source_run_id"] != source["source_run_id"] or rag["source_sha256"] != source["source_sha256"]
            or rag["scores_sha256"] != source["scores_sha256"] or rag["index_revision"] != source["rag_index_revision"]
            or rag["source_files"] != source["market_sources"] or expert_replay._sha(panel_path) != rag["scores_sha256"]):
        raise ValueError("训练、预测清单或 RAG 评分来源不符。")
    digests = []
    for fold in _FOLDS:
        for name in (f"backtests/{fold}/{rounds.study.ARM}_predictions.parquet", f"models/{fold}/hybrid.json"):
            digest = expert_replay._sha(expert_replay._file(root, name))
            if digest != files[name]["sha256"]:
                raise ValueError("开发期预测或融合配置摘要不符。")
            digests.append(digest)
    return source, digests


def _artifacts(record: dict, candidate: dict) -> dict:
    root = latent_api._run_folder(record["run_id"])
    receipts = candidate["development_artifacts"]
    hashes = {r["path"]: r["sha256"] for r in receipts}
    if len(hashes) != len(receipts):
        raise ValueError("同一路径存在多份开发凭证。")
    paths = {}
    for fold in _FOLDS:
        for table in _TABLES:
            rel = f"backtests/{fold}/candidate-{candidate['entrypoint']}/double/{table}.parquet"
            path = expert_replay._file(root, rel)
            if expert_replay._sha(path) != hashes[rel]:
                raise ValueError("开发期执行证据与封存摘要不符。")
            paths[fold, table] = path
    return paths


def compare(record: dict, other: dict, receipt: dict, current: pd.DataFrame, prior: pd.DataFrame) -> dict:
    """Compare two already verified same-basis development runs, ignoring only ledger run identifiers."""
    if not current.benchmark.equals(prior.benchmark):
        raise ValueError("开发交易日或基准序列不一致。")
    selected = record["selected"]
    a, prediction = _source(record, selected)
    b, other_prediction = _source(other, receipt)
    left, right = _artifacts(record, selected), _artifacts(other, receipt)
    different = []
    for key, path in left.items():
        # Preserve every score, position, fee, execution price and row order.
        if not pd.read_parquet(path).drop(columns="run_id", errors="ignore").equals(
                pd.read_parquet(right[key]).drop(columns="run_id", errors="ignore")):
            different.append("/".join(key))
    checks = [
        ("股票池、交易日与基准", True),
        ("本金、双倍费用与执行规则", True),
        ("训练来源与配置", all(a[k] == b[k] for k in (
            "mode", "source_run_id", "source_config_sha256", "source_sha256", "max_fit_end"))),
        ("两段开发期预测与融合配置", prediction == other_prediction),
        ("RAG 评分摘要", a["scores_sha256"] == b["scores_sha256"]),
        ("组合参数与调仓规则", all(selected.get(k) == receipt.get(k) for k in (
            "params", "portfolio", "rotation", "rotation_expert")) and record["expert_mix"] == other["expert_mix"]),
        ("调仓决策、净值、委托、成交与持仓", not different),
    ]
    equivalent = all(value for _, value in checks)
    changes = [label for key, label in (("rag_panel_run_id", "评分批次"), ("rag_index_revision", "RAG 索引版本"))
               if a[key] != b[key]]
    if record["run_id"] == other["run_id"] and selected == receipt:
        status, message = "same", "本轮候选已是该版本，不构成独立对照。"
    elif equivalent:
        status, message = "equivalent", "开发期结果等价，未发现新的收益或执行差异。"
    else:
        status, message = "distinct", "两版存在差异，须逐项核对证据。"
    return {"status": status, "message": message, "sessions": len(current), "compared_round": other["run_id"],
            "checks": [{"label": name, "matched": matched} for name, matched in checks],
            "different_tables": different, "lineage_changes": changes,
            "source_run_id": a["source_run_id"], "rag_panel_run_id": a["rag_panel_run_id"],
            "rag_index_revision": a["rag_index_revision"], "scores_sha256": a["scores_sha256"]}


def _net(values: pd.Series) -> float:
    return float((1 + values).prod() - 1)


def _drawdown(values: pd.Series) -> float:
    nav = (1 + values).cumprod()
    return float((nav / nav.cummax().clip(lower=1) - 1).min())


def hurdle(record: dict, current: pd.DataFrame, prior: pd.DataFrame, status: str,
           stability: float | None, neighbors: int) -> dict:
    """Apply predeclared research-only checks. No confirmation returns are read or reused for selection."""
    now, before = current.net_return, prior.net_return
    gain = _net(now) - _net(before)
    peak = (np.log1p(now) - np.log1p(before)).idxmax()
    residual = _net(now.drop(peak)) - _net(before.drop(peak))
    windows = list(record["development"]["windows"].values())
    worst = min(_net(now.loc[w["start"]:w["end"]]) - _net(before.loc[w["start"]:w["end"]]) for w in windows)
    drawdown_change = _drawdown(now) - _drawdown(before)
    turnover_change = float(current.turnover.mean() - prior.turnover.mean())
    sufficient = min(w["sessions"] for w in windows) >= 60
    tests = [
        ("候选与参照有实质差异", status == "distinct", None, ""),
        ("每段至少 60 个交易日", sufficient, min(w["sessions"] for w in windows), "days"),
        ("双倍成本净收益至少提高 1 个百分点", gain >= .01, gain, "return"),
        ("两段开发期均有改善", worst > 0, worst, "return"),
        ("最大回撤加深不超过 2 个百分点", drawdown_change >= -.02, drawdown_change, "return"),
        ("日均换手增加不超过 5 个百分点", turnover_change <= .05, turnover_change, "return"),
        ("剔除相对贡献最大的一天后仍有改善", residual > 0, residual, "return"),
        ("至少 5 组邻近参数，六成跑赢该参照版本", stability >= .6 if neighbors >= 5 else None,
         stability, "ratio"),
    ]
    state = ("insufficient" if not sufficient or neighbors < 5 else
             "passed" if all(row[1] for row in tests) else "failed")
    return {"status": state, "excluded_day": peak.date().isoformat(), "neighbors": neighbors,
            "checks": [dict(label=label, passed=passed, value=value, unit=unit)
                       for label, passed, value, unit in tests]}


def _value(row: dict, key: str) -> float | None:
    value = row.get(key)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if isfinite(value) else None


def monitor(day: str, account: dict, review: dict) -> dict:
    """Compare non-overlapping windows of this account. T+5 metrics use matured signal sessions only."""
    history = account.get("history") or []
    empty = {"status": "insufficient", "checks": [], "message": "账本或有效观察日不足，继续收集样本。"}
    if account.get("status") != "ready" or len(history) < 41:
        return empty
    dates = [str(r["date"])[:10] for r in history]
    if sorted(set(dates)) != dates or dates[-1] != day:
        return empty | {"message": "模拟账本日期与收盘日不符，暂停漂移判断。"}
    # A carried ledger includes pandas scalars. Normalize before arithmetic and JSON serialization.
    history = [{key: _value(row, key) for key in ("equity", "benchmark", "drawdown", "fees")}
               for row in history[-61:]]
    if any((row["equity"] or 0) <= 0 or (row["benchmark"] or 0) <= 0
           or row["drawdown"] is None for row in history):
        return empty | {"message": "模拟账本净值、基准或回撤缺失，暂停漂移判断。"}
    checks = []

    def add(key, label, recent, previous, alert, rule):
        checks.append(dict(key=key, label=label, recent=recent, previous=previous, alert=alert, rule=rule))

    def excess(start, end):
        a, b = history[start], history[end]
        return b["equity"] / a["equity"] - b["benchmark"] / a["benchmark"]

    recent, previous = excess(-21, -1), excess(-41, -21)
    long = excess(-61, -1) if len(history) >= 61 else None
    add("excess", "20 日超额", recent, previous, recent < 0 and recent < previous, "为负且较前窗下降")
    dd = history[-1]["drawdown"]
    earlier = history[-21]["drawdown"]
    add("drawdown", "期末回撤", dd, earlier, dd <= -.10 and dd - earlier <= -.03, "达到 10% 且加深至少 3 个百分点")
    fees = [r["fees"] for r in history[-40:]]
    cost_rule = "增加至少 0.1 个百分点且升至 1.5 倍以上"
    if None not in fees and min(fees) >= 0:
        cost, old_cost = sum(fees[-20:]) / history[-21]["equity"], sum(fees[:20]) / history[-41]["equity"]
        add("fees", "累计费用 / 期初净值", cost, old_cost, cost - old_cost >= .001 and cost >= 1.5 * old_cost,
            cost_rule)
    else:
        add("fees", "累计费用 / 期初净值", None, None, None, cost_rule)
    signals = review.get("signals") or []
    expert = next((r for r in review.get("experts", []) if r.get("label") == "组合评分"), {})
    for rows, key, label, mature, rule in (
            (expert.get("trend") or [], "rank_ic", "组合 Rank IC", True, "为负且下降至少 0.02"),
            (signals, "hit_rate", "前十正收益比例", True, "低于一半且下降至少 10 个百分点"),
            (signals, "turnover", "前十换手", False, "增加至少 15 个百分点"),
            (signals, "mean_score", "截面平均分", False, "偏移至少 0.02 且超过前窗 2 倍标准差")):
        series = {str(row["date"])[:10]: _value(row, key) for row in rows}
        sessions = dates[-45:-5] if mature else dates[-40:]
        samples = [series.get(d) for d in sessions]
        if len(series) != len(rows) or len(samples) != 40 or None in samples:
            add(key, label, None, None, None, rule)
            continue
        latest, old = fmean(samples[-20:]), fmean(samples[:20])
        delta = latest - old
        alert = {"rank_ic": latest < 0 and delta <= -.02, "hit_rate": latest < .5 and delta <= -.10,
                 "turnover": delta >= .15,
                 "mean_score": abs(delta) >= .02 and abs(delta) > 2 * pstdev(samples[:20])}[key]
        add(key, label, latest, old, alert, rule)
    alerts = {row["key"] for row in checks if row["alert"]}
    persistent = long is not None and long < 0 and recent < 0
    if persistent and "drawdown" in alerts:
        state, message = "review_rollback", "中期超额为负且回撤扩大，建议暂停升级并核对上一版回放与回退资格。"
    elif (persistent or "excess" in alerts) and alerts.intersection(("rank_ic", "hit_rate")):
        state, message = "review_retrain", "模拟表现与排序质量同步走弱，建议复核输入并评估提前重训。"
    elif alerts or persistent:
        state, message = "watch", "部分指标走弱，建议检查数据覆盖和近期调仓。"
    elif long is None or any(row["alert"] is None for row in checks):
        state, message = "insufficient", empty["message"]
    else:
        state, message = "stable", "当前观察窗未触发预警。"
    return {"status": state, "message": message, "checks": checks, "excess_60": long, "excess_5": excess(-6, -1),
            "through": day, "mature_through": dates[-6], "model_id": account.get("model_id")}
