"""Project frozen replay predictions and next-open pending orders without changing them."""

from __future__ import annotations

from datetime import datetime, time
import json
from math import isclose, isfinite
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from my_strategy.model_registry import expert_fallback

from . import expert_replay as replay, expert_replay_archive as archive, latent_api
from .runner import _write_table, write_json

SCHEMA = "khquant_expert_candidates_v1"
REPORT = "reports/expert_candidates.json"
TABLES = {
    "pending": "backtests/custom/full_pool_pending.parquet",
    "predictions": "backtests/custom/full_pool_predictions.parquet",
    "candidates": "backtests/custom/candidates.parquet",
    "candidates_csv": "backtests/custom/candidates.csv",
}
HYBRID_FIELDS = (
    *(f"{model}_q{quantile}" for model in ("knn", "multimodal") for quantile in (10, 50, 90)),
    "effective_knn_weight", "effective_multimodal_weight", "fallback_reason",
)
_SOURCE_FIELDS = (
    "arm", "approval", "source_run_id", "source_report_sha256", "model_id", "model_version",
    "requested_model_sessions", "initial_cash", "cost", "execution_costs", "execution_evidence",
    "selection_policy", "datasets", "source_files", "local_tail_inputs", "manifest_sha256", "fallback_manifest_sha256",
    "selection_evidence", "model_versions", "native_experts", "code_sha256", "personal_code_sha256",
    "full_pool_continuous", "portfolio_anchor", "supertrend_filter", "trend_training",
)


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("候选证据必须为 JSON 对象。")
    return value


def _scalar(value):
    if value is None or value is pd.NaT or np.isscalar(value) and pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return str(value.date())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _records(frame: pd.DataFrame) -> list[dict]:
    return [{key: _scalar(value) for key, value in row.items()} for row in frame.to_dict(orient="records")]


def _research(root: Path, source: dict) -> tuple[Path, dict]:
    run_id = source["source_run_id"]
    if latent_api.ID.fullmatch(run_id) is None:
        raise ValueError("候选来源研究编号无效。")
    folder = latent_api._safe(root.parent, root.parent / run_id)
    if not folder.is_dir():
        raise ValueError("缺少候选来源研究目录。")
    path = replay._report_path(folder)
    if replay._sha(path) != source["source_report_sha256"]:
        raise ValueError("来源研究报告在候选生成后发生变化。")
    return path, _json(path)


def _verify_files(root: Path, payload: dict) -> None:
    for name, digest in payload["source_hashes"].items():
        if name == "research_report":
            continue
        relative = TABLES.get(name, f"reports/{name}.json")
        path = replay._file(root, relative)
        if replay._sha(path) != digest:
            raise ValueError(f"候选来源文件哈希不一致：{name}")
    research, _ = _research(root, payload["source"])
    if replay._sha(research) != payload["source_hashes"]["research_report"]:
        raise ValueError("候选绑定的来源研究报告哈希不一致。")
    if payload.get("parent_binding"):
        parent = latent_api._safe(root.parent, root.parent / payload["candidate_of"])
        if bind_parent(parent) != payload["parent_binding"]:
            raise ValueError("已封存的父回测期末证据发生变化。")


def _terminal_files(root: Path, report: dict) -> dict:
    return {
        "predictions": replay._file(root, TABLES["predictions"]),
        **{kind: archive.ledger_file(root, report, "full_pool", kind) for kind in ("daily", "positions")},
    }


def _account_state(root: Path, report: dict, signal_date: str) -> dict:
    daily = archive.read_ledger(root, report, "full_pool", "daily")
    positions = archive.read_ledger(root, report, "full_pool", "positions")
    account = report["accounts"]["full_pool"]
    for frame in (daily, positions):
        if frame["run_id"].isna().any() or not frame["run_id"].eq(account["ledger_run_id"]).all():
            raise ValueError("全池账户账本身份不一致。")
    close = daily.loc[daily["date"].eq(signal_date)]
    held = positions.loc[positions["date"].eq(signal_date)]
    if len(close) != 1 or held["stock"].duplicated().any():
        raise ValueError("期末现金或仓位缺少可核验账本。")
    close = close.iloc[0]
    cash, equity = float(close["cash"]), float(close["equity"])
    funds = pd.to_numeric(held["market_value"], errors="raise")
    if (not isfinite(cash) or not isfinite(equity) or cash < 0 or equity <= 0
            or not funds.map(isfinite).all() or not isclose(cash + float(funds.sum()), equity, abs_tol=.01, rel_tol=0)):
        raise ValueError("全池期末现金、仓位和权益无法对账。")
    fields = ("stock", "shares", "market_value", "mark_price", "mark_date", "position_state")
    return {"cash": cash, "equity": equity, "positions": _records(held[list(fields)].sort_values("stock"))}


def seal_terminal(root: Path, report: dict) -> dict:
    """Record immutable score/account input hashes after the regular parent replay."""
    return {name: replay._sha(path) for name, path in _terminal_files(root, report).items()}


def bind_parent(root: Path) -> dict:
    """Bind a completed UI parent to its sealed final session and account state."""
    from .expert_replay_window import resolve

    report_path = replay._file(root, f"reports/{replay.REPORT}")
    report = _json(report_path)
    source = report["source"]
    if (report.get("mode") != "expert_watchlist" or source.get("plan_next") or source.get("static_name_filter")
            or not archive.completed(root, report)):
        raise ValueError("次日观察名单需要已完成的正常全池回测。")
    window = resolve(root, report, "full_pool")
    signal_date = window.end
    next_date = source.get("next_trade_date")
    if not signal_date or not next_date or replay._day(next_date) <= signal_date:
        raise ValueError("父归档缺少已核验的期末信号日或下一交易日。")
    if not isinstance(report.get("terminal_evidence"), dict) or seal_terminal(root, report) != report["terminal_evidence"]:
        raise ValueError("父回测未封存可核验的期末评分及账户证据。")
    return {
        "run_id": root.name, "report_sha256": replay._sha(report_path), "hashes": report["terminal_evidence"],
        "signal_date": signal_date, "trade_date": next_date, "start_date": window.start,
        "account": "full_pool", "state_sha256": replay.stable_hash(_account_state(root, report, signal_date)),
    }


def verify_parent_inputs(root: Path, source: dict) -> dict:
    binding = source.get("parent_binding")
    parent_id = source.get("candidate_of")
    if not isinstance(parent_id, str) or not latent_api.ID.fullmatch(parent_id) or not isinstance(binding, dict):
        raise ValueError("缺少显式次日观察名单的父归档绑定。")
    parent = latent_api._safe(root.parent, root.parent / parent_id)
    if bind_parent(parent) != binding:
        raise ValueError("父回测期末账本或封存哈希发生变化。")
    original = _json(replay._file(parent, f"reports/{replay.REPORT}"))["source"]
    if replay.stable_hash({key: source.get(key) for key in _SOURCE_FIELDS}) != replay.stable_hash(
        {key: original.get(key) for key in _SOURCE_FIELDS}
    ):
        raise ValueError("子回放的模型、实际交易日、输入或资金与父回测不一致。")
    if source.get("next_trade_date") != binding["trade_date"]:
        raise ValueError("下一交易日与父回测封存日历不一致。")
    return binding


def portfolio_context(root: Path, report: dict) -> dict:
    """Identify the portfolio archive behind a completed next-session task."""
    try:
        if not archive.completed(root, report):
            raise ValueError("次日候选任务尚未完成。")
        binding = verify_parent_inputs(root, report["source"])
    except (OSError, ValueError, KeyError, TypeError, latent_api.RouteError):
        return {"status": "unavailable", "reason": "次日候选与父回测账本的绑定未通过核验。"}
    return {"status": "verified", "parent_run_id": binding["run_id"],
            "signal_date": binding["signal_date"], "trade_date": binding["trade_date"]}


def _orders(pending: pd.DataFrame, predictions: pd.DataFrame, signal_date: str, trade_date: str, hybrid: bool):
    required_orders = {"signal_date", "date", "stock", "filled_shares", "execution_price", "requested_shares", "status"}
    if not required_orders.issubset(pending.columns):
        raise ValueError("下一交易日预申报表缺少订单架构。")
    if (replay._day(trade_date) <= replay._day(signal_date)
            or not pd.to_datetime(pending["signal_date"]).eq(pd.Timestamp(signal_date)).all()
            or not pd.to_datetime(pending["date"]).eq(pd.Timestamp(trade_date)).all()):
        raise ValueError("候选信号日和目标交易日顺序无效。")
    if "reference_date" in pending and pd.to_datetime(pending["reference_date"]).gt(pd.Timestamp(signal_date)).any():
        raise ValueError("预申报使用了信号日之后的参考价格。")
    if (pending["filled_shares"].fillna(0).ne(0).any() or pending["execution_price"].notna().any()
            or ("fee" in pending and pending["fee"].notna().any())
            or not pending["status"].isin(("pending", "pretrade_rejected")).all()):
        raise ValueError("次日预申报不能包含成交、成交价格或费用。")
    if (not pd.to_datetime(predictions["date"]).eq(pd.Timestamp(signal_date)).all()
            or predictions["stock"].duplicated().any() or predictions["stock"].isna().any()):
        raise ValueError("候选分数必须覆盖唯一信号日且每股票最多一行。")
    ranked = predictions.loc[predictions["score"].notna()].sort_values(["score", "stock"], ascending=[False, True]).copy()
    if not np.isfinite(ranked["score"].to_numpy(dtype=float)).all():
        raise ValueError("候选分数含非有限数值。")
    fields = list(HYBRID_FIELDS if hybrid else ("q10", "q50", "q90"))
    if hybrid:
        weights = ranked[["effective_knn_weight", "effective_multimodal_weight"]]
        if (not np.isfinite(weights.to_numpy(dtype=float)).all() or not weights.ge(0).all(axis=None)
                or not np.allclose(weights.sum(axis=1), 1., rtol=0, atol=1e-12)
                or not ranked["score"].between(0, 1).all()):
            raise ValueError("封存混合排名或成分权重无效。")
        for label in ("knn", "multimodal"):
            q = [f"{label}_q{percentile}" for percentile in (10, 50, 90)]
            used = ranked.loc[ranked[f"effective_{label}_weight"].gt(0), q]
            if (not np.isfinite(used.to_numpy(dtype=float)).all() or used[q[0]].gt(used[q[1]]).any()
                    or used[q[1]].gt(used[q[2]]).any()):
                raise ValueError("封存分模型分位数无效。")
    elif (not np.isfinite(ranked[fields].to_numpy(dtype=float)).all() or ranked["q10"].gt(ranked["q50"]).any()
          or ranked["q50"].gt(ranked["q90"]).any() or not np.allclose(ranked["q50"], ranked["score"], rtol=0, atol=1e-12)):
        raise ValueError("候选分位数无效或中位数与策略分数不一致。")
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    orders = pending.merge(ranked[["stock", "score", "rank", *fields]], on="stock", how="left", validate="one_to_one")
    selected = orders["side"].isin(["BUY", "ADD"]) & orders["status"].eq("pending") & orders["requested_shares"].gt(0)
    if orders.loc[selected, "score"].isna().any():
        raise ValueError("买入预申报缺少同一期末的封存分数。")
    orders["selected"] = selected
    orders = orders.sort_values(["selected", "score", "stock"], ascending=[False, False, True])
    orders = orders.reindex(columns=["stock", "board", "industry", "signal_date", "date", "side", "status", "reason",
                                    "target_weight", "desired_shares", "requested_shares", "filled_shares", "execution_price",
                                    "fee", "reference_close", "reference_date", "market_status", "market_status_source",
                                    "limit_basis", "limit_rule_source", "risk_warning_status", "risk_warning_source",
                                    "q10", "q50", "q90", *HYBRID_FIELDS, "score", "rank", "selected"])
    orders["filled_shares"] = orders["execution_price"] = orders["fee"] = None
    return orders, orders.loc[orders["selected"]].reset_index(drop=True)


def _freshness(payload: dict) -> dict:
    tz = ZoneInfo("Asia/Shanghai")
    trade = datetime.fromisoformat(payload["trade_date"]).date()
    stale = datetime.now(tz) >= datetime.combine(trade, time(9, 30), tz)
    message = f"目标交易日 {trade} 的开盘时点已过，数据仅供历史研究。"
    blockers = [text for text in payload["blockers"] if not text.startswith(f"目标交易日 {trade}")]
    return payload | {"freshness": "stale" if stale else "current_for_trade_date",
                      "blockers": [*blockers, message] if stale else blockers}


def write_replay(root: Path) -> Path:
    replay_path = replay._file(root, f"reports/{replay.REPORT}")
    replay_report = _json(replay_path)
    source = replay_report["source"]
    if source.get("plan_next") is not True:
        raise ValueError("只有显式全池次日预申报回放可以生成研究候选。")
    binding = verify_parent_inputs(root, source)
    signal_date, trade_date = binding["signal_date"], binding["trade_date"]
    if replay.stable_hash(_account_state(root, replay_report, signal_date)) != binding["state_sha256"]:
        raise ValueError("子回放的期末现金、权益或仓位与父回测不一致。")
    research_path, research = _research(root, source)
    pending_path, predictions_path = (replay._file(root, TABLES[name]) for name in ("pending", "predictions"))
    if replay._sha(predictions_path) != binding["hashes"]["predictions"]:
        raise ValueError("子回放的期末评分与父回测封存哈希不一致。")
    hybrid = source.get("arm") == expert_fallback.HYBRID_ARM
    pending = pd.read_parquet(pending_path)
    if pending["run_id"].isna().any() or not pending["run_id"].eq(replay_report["accounts"]["full_pool"]["ledger_run_id"]).all():
        raise ValueError("子回放预申报与全池账户的账本身份不一致。")
    orders, candidates = _orders(pending, pd.read_parquet(predictions_path), signal_date, trade_date, hybrid)
    payload = {
        "schema": SCHEMA, "run_id": root.name, "status": "research_only", "evidence_mode": "research_observation",
        "score_basis": "walk_forward_replay", "approval": source.get("approval", "research_only"),
        "source": source, "candidate_of": source["candidate_of"], "source_run_id": source["source_run_id"],
        "model_id": source["model_id"], "model_version": source.get("model_version"),
        "signal_date": signal_date, "trade_date": trade_date, "parent_binding": binding, "can_generate": False,
        "score_semantics": "rank_blend" if hybrid else "return_quantiles",
        "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "research_decision": research.get("decision", {}),
        "blockers": ["研究观察名单使用封存回放证据，仅供历史研究。"],
        "empty_reason": None if len(candidates) else "本次调仓、排名、账户和交易约束未形成有效买入预申报。",
        "candidates": _records(candidates), "orders": _records(orders),
        "source_hashes": {
            "research_report": replay._sha(research_path), "expert_stock_replay": replay._sha(replay_path),
            "pending": replay._sha(pending_path), "predictions": replay._sha(predictions_path),
        },
        "downloads": {
            "candidates": f"/api/expert/replays/{root.name}/downloads/custom--candidates.csv",
            "candidates_parquet": f"/api/expert/replays/{root.name}/downloads/custom--candidates.parquet",
            "report": f"/api/expert/replays/{root.name}/downloads/expert_candidates.json",
            "pending": f"/api/expert/replays/{root.name}/downloads/custom--full_pool_pending.parquet",
            "predictions": f"/api/expert/replays/{root.name}/downloads/custom--full_pool_predictions.parquet",
        },
    }
    payload = _freshness(payload)
    table_path = latent_api._safe(root, root / TABLES["candidates"])
    _write_table(table_path, candidates)
    payload["source_hashes"]["candidates"] = replay._sha(table_path)
    csv_path = latent_api._safe(root, root / TABLES["candidates_csv"])
    candidates.to_csv(csv_path, index=False, encoding="utf-8-sig")
    payload["source_hashes"]["candidates_csv"] = replay._sha(csv_path)
    path = root / REPORT
    write_json(path, payload)
    return path


def read_replay(root: Path) -> dict:
    path = replay._file(root, REPORT)
    payload = _json(path)
    if payload.get("schema") != SCHEMA or payload.get("run_id") != root.name \
            or payload.get("status") != "research_only" or payload.get("score_basis") != "walk_forward_replay":
        raise ValueError("研究候选报告身份无效。")
    _verify_files(root, payload)
    return _freshness({"score_semantics": "return_quantiles", "can_generate": False, **payload})


def _cli_pending(root: Path, report: dict, signal_date: str) -> dict:
    proof = report.get("pending_orders") or {}
    if proof.get("status") not in ("pending", "no_pending_orders") or proof.get("signal_date") != signal_date:
        raise ValueError(proof.get("notice") or "本次回放没有可核验的期末预申报。")
    source = report["source"]
    arm, cost = source["arm"], source["cost"]
    prefix = archive.ledger_file(root, report, "full_pool", "daily").name.removesuffix("_daily.parquet")
    pending_path = replay._file(root, f"backtests/custom/{prefix}_pending.parquet")
    pending = pd.read_parquet(pending_path)
    if pending["run_id"].isna().any() or not pending["run_id"].eq(root.name).all():
        raise ValueError("预申报归档运行身份不一致。")
    daily = archive.read_ledger(root, report, "full_pool", "daily")
    equity = float(daily.loc[daily["date"].eq(signal_date), "equity"].item())
    if not isfinite(equity) or not np.allclose(pending["signal_equity"], equity, rtol=0, atol=.01):
        raise ValueError("预申报信号权益与期末账本不一致。")
    cols = ["stock", "side", "target_weight", "requested_shares", "desired_shares", "reference_close"]
    effective = pending.loc[pending["requested_shares"].gt(0), cols]
    if (bool(len(effective)) != (proof["status"] == "pending")
            or _records(effective) != [{key: row.get(key) for key in cols} for row in proof["orders"]]):
        raise ValueError("预申报账本与已封存的回放摘要不一致。")
    predictions_path = replay._file(root, f"backtests/custom/{arm}_predictions.parquet")
    predictions = pd.read_parquet(predictions_path, filters=[("date", "==", pd.Timestamp(signal_date))])
    hybrid = arm == expert_fallback.HYBRID_ARM
    trade_date = proof["execution_date"]
    orders, candidates = _orders(pending, predictions, signal_date, trade_date, hybrid)
    base = f"/api/expert/replays/{root.name}/downloads"
    return _freshness({
        "schema": SCHEMA, "status": "research_only", "evidence_mode": "sealed_pending_archive",
        "score_basis": "walk_forward_replay", "score_semantics": "rank_blend" if hybrid else "return_quantiles",
        "run_id": root.name, "candidate_of": root.name, "source_run_id": source.get("source_run_id"),
        "model_id": source.get("model_id"), "model_version": source.get("model_version"),
        "signal_date": signal_date, "trade_date": trade_date, "can_generate": False,
        "blockers": ["回放期末预申报来自封存账本，仅供历史研究。"], "orders": _records(orders),
        "candidates": _records(candidates), "empty_reason": None if len(candidates) else "本次期末未形成有效买入预申报。",
        "downloads": {"pending": f"{base}/custom--{pending_path.name}", "predictions": f"{base}/custom--{predictions_path.name}"},
        "source_hashes": {"pending": replay._sha(pending_path), "predictions": replay._sha(predictions_path)},
    })


def read_view(root: Path, report: dict) -> dict:
    """Return candidates or an explicit final-session state without changing archives."""
    from .expert_replay_window import resolve

    coverage = report.get("coverage") or {}
    source = report.get("source") or {}
    signal_date = coverage.get("model_end")
    trade_date = source.get("next_trade_date")
    try:
        if not archive.completed(root, report):
            raise ValueError("尚无已完成的组合归档。")
        if report.get("mode") not in (archive.CLI_MODE, "expert_watchlist"):
            raise ValueError("此归档不是全池观察名单的来源。")
        if source.get("static_name_filter"):
            raise ValueError("静态名称筛选情景仅用于历史研究。")
        signal_date = resolve(root, report, "full_pool").end
        if source.get("plan_next"):
            payload = read_replay(root)
            if payload["signal_date"] != signal_date or payload["trade_date"] != trade_date:
                raise ValueError("观察名单信号日或计划日与所属回放不一致。")
            return payload
        if report.get("mode") == archive.CLI_MODE:
            trade_date = (report.get("pending_orders") or {}).get("execution_date")
            return _cli_pending(root, report, signal_date)
        binding = bind_parent(root)
        return {"run_id": root.name, "status": "unavailable", "can_generate": True, "signal_date": signal_date,
                "trade_date": binding["trade_date"], "orders": [], "candidates": [], "downloads": {},
                "reason": "已核验期末评分和账户证据，可显式生成独立观察名单。"}
    except (KeyError, OSError, TypeError, ValueError, latent_api.RouteError) as error:
        return {"run_id": root.name, "status": "unavailable", "can_generate": False, "signal_date": signal_date,
                "trade_date": trade_date if signal_date and trade_date and trade_date > signal_date else None,
                "orders": [], "candidates": [], "downloads": {}, "reason": str(error)}
