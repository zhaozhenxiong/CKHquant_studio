"""Read-only shadow review of frozen development ledgers. No fitting or alias changes."""

from __future__ import annotations

import logging
import math
import sqlite3

import numpy as np
import pandas as pd

from my_strategy.model_registry import strategy_lifecycle
from my_strategy.model_registry.registry import read_only_registry

from . import evolution_guard, expert_full_rag_round as rounds, expert_joint_evolution, expert_lifecycle
from . import expert_replay, expert_retraining, latent_api

LOG = logging.getLogger(__name__)
_NAMES = {"portfolio": "组合参数", "joint": "联合优化", "blend_weight": "融合权重",
          "single": "普通专家", "trend": "趋势专家", "rotation": "分批调仓"}
_WEIGHTS = rounds.promotion.WEIGHTS
_FOLDS = ("oos_1", "oos_2")
_ERRORS = (OSError, sqlite3.Error, ValueError, RuntimeError, KeyError, IndexError, TypeError,
           ArithmeticError, latent_api.RouteError)


def _total(returns: pd.Series) -> float:
    return float((1 + returns).prod() - 1)


def _ledger(record: dict, candidate: dict) -> pd.DataFrame:
    """Read just the two development folds. Each fold starts with fresh cash."""
    root = latent_api._run_folder(record["run_id"])
    paths = {row["path"]: row["sha256"] for row in candidate["development_artifacts"]}
    frames = []
    for fold in _FOLDS:
        window = record["development"]["windows"][fold]
        relative = f"backtests/{fold}/candidate-{candidate['entrypoint']}/double/daily.parquet"
        path = expert_replay._file(root, relative)
        if expert_replay._sha(path) != paths[relative]:
            raise ValueError("开发期日账本哈希校验失败。")
        frame = pd.read_parquet(path, columns=["date", "net_return", "benchmark", "turnover"])
        dates = pd.DatetimeIndex(frame.pop("date"))
        if (not len(dates) or len(dates) != window["sessions"] or not dates.is_unique
                or not dates.is_monotonic_increasing or dates[0].date().isoformat() != window["start"]
                or dates[-1].date().isoformat() != window["end"] or not np.isfinite(frame.to_numpy()).all()
                or (frame.benchmark <= 0).any() or (frame.net_return <= -1).any() or (frame.turnover < 0).any()):
            raise ValueError("开发期账本日期或数值不完整。")
        frame.index = dates
        frame["baseline"] = frame.benchmark.pct_change(fill_method=None).fillna(0)
        # Classify a day's market using only the preceding 20 returns, never future prices.
        frame["regime"] = np.sign(frame.benchmark.pct_change(20, fill_method=None).shift())
        proof = candidate["development_folds"][fold]
        if (not math.isclose(_total(frame.net_return), proof["total_return"], abs_tol=1e-9)
                or not math.isclose(_total(frame.baseline), proof["benchmark_return"], abs_tol=1e-9)):
            raise ValueError("开发期账本与封存分段收益不符。")
        frames.append(frame)
    combined = pd.concat(frames)
    if not math.isclose(_total(combined.net_return), candidate["development_net_return"], abs_tol=1e-9):
        raise ValueError("开发期账本与封存复合收益不符。")
    return combined


def _stability(candidate: dict, trials: list[dict], benchmark: float) -> tuple[float | None, int]:
    """Share of up to five nearest distinct same-mode settings that beat the benchmark."""
    params = candidate["params"]
    nearby = {tuple(item["params"][key] for key in params): item["development_net_return"]
              for item in trials if item["mode"] == candidate["mode"] and item["params"] != params}
    if not nearby:
        return None, 0
    origin = tuple(params.values())
    spans = [max(axis) - min(axis) or 1 for axis in zip(origin, *nearby)]

    def distance(point: tuple) -> float:
        return sum(abs(x - y) / width for x, y, width in zip(origin, point, spans))

    nearest = sorted(nearby, key=distance)[:5]
    return sum(nearby[point] > benchmark for point in nearest) / len(nearest), len(nearest)


def _metrics(candidate: dict, data: pd.DataFrame, trials: list[dict]) -> dict:
    returns = data.net_return
    value = (1 + returns).cumprod()
    drawdown = float((value / value.cummax().clip(lower=1) - 1).min())
    volatility = float(returns.std())
    net, benchmark = _total(returns), _total(data.baseline)
    by_regime = (returns > data.baseline).groupby(data.regime).mean()
    stability, count = _stability(candidate, trials, benchmark)
    return {"name": _NAMES[candidate["entrypoint"]], "entrypoint": candidate["entrypoint"],
            "params": candidate["params"], "mode": candidate["mode"],
            "net_return": net, "excess_return": net - benchmark, "drawdown": drawdown,
            "sharpe": float(returns.mean() / volatility * math.sqrt(252)) if volatility > 0 else None,
            "calmar": ((1 + net) ** (252 / len(returns)) - 1) / -drawdown if drawdown < 0 else None,
            "turnover": float(data.turnover.mean()), "stability": stability, "neighbors": count,
            "regime_win_rate": float(by_regime.mean()) if len(by_regime) else None}


def _scores(rows: list[dict], candidates: list[dict]) -> None:
    # Score a distinct policy once, even if it won multiple search arms.
    unique = {}
    for row, candidate in zip(rows, candidates, strict=True):
        key = (row["mode"], candidate.get("source_run_id") or row["entrypoint"],
               candidate.get("scores_sha256"), tuple(sorted(row["params"].items())))
        first = unique.setdefault(key, row)
        if first is not row:
            if any(row[k] != first[k] for k in _WEIGHTS):
                raise ValueError("同模式同参数候选的开发指标不一致。")
            row["duplicate_of"] = first["name"]
    for row in unique.values():
        score = 0.0
        for key, weight in _WEIGHTS.items():
            if row[key] is None:
                continue
            others = [other[key] for other in unique.values() if other is not row and other[key] is not None]
            won = sum((x > row[key] if key == "turnover" else x < row[key]) for x in others)
            tied = others.count(row[key])
            score += weight * ((won + tied / 2) / len(others) if others else 0.5)
        row["score"] = round(score, 2)
    scores = {row["name"]: row["score"] for row in unique.values()}
    for row in rows:
        if row.get("duplicate_of"):
            row["score"] = scores[row["duplicate_of"]]
    rows.sort(key=lambda row: -row["score"])


def _window(frame: pd.DataFrame, sessions: int) -> dict:
    candidate, baseline = _total(frame.net_return.tail(sessions)), _total(frame.baseline.tail(sessions))
    return {"sessions": sessions, "candidate": candidate, "baseline": baseline, "excess": candidate - baseline}


def _review(record: dict, day: str) -> dict:
    dev = record["development"]
    windows = dev["windows"]
    first, last = (windows[fold] for fold in _FOLDS)
    if (set(windows) != set(_FOLDS) or record["comparison_cost"] != "double"
            or not first["start"] <= first["end"] < last["start"] <= last["end"] <= record["request"]["as_of_date"] <= day):
        raise ValueError("比较仅接受截至日报日的两段开发样本外双倍成本证据。")
    rows, warnings = [], []
    trials = [item for c in dev["candidates"] for item in c.get("trials", [])]
    if any(not math.isfinite(t["development_net_return"]) for t in trials):
        raise ValueError("开发试验收益无效。")
    for i, candidate in enumerate(dev["candidates"]):
        data = _ledger(record, candidate)
        if i == 0:
            selected = data
        elif not data.benchmark.equals(selected.benchmark):
            raise ValueError("各候选基准或交易日期不一致。")
        rows.append(_metrics(candidate, data, trials) | {"selected": i == 0})
    _scores(rows, dev["candidates"])
    explanation = "影子评价不参与选参或发布。"
    if "priority_rotation" in record:
        # A single nomination is not a competition between search arms.
        rows[0]["score"] = None
        explanation = "重点轮为单一指定配方，只复核开发账本，不计算候选间排名。"
    elif record.get("selection_policy"):
        # Use the sealed ranks against all unique trials. Re-ranking only the finalists changes the score.
        by_entry = {r["entrypoint"]: r for r in rows}
        rows = []
        for candidate in dev["candidates"]:
            row = by_entry[candidate["entrypoint"]]
            row.update(score=candidate["selection_score"], matches_incumbent=candidate["matches_incumbent"],
                       stability=candidate["selection_metrics"]["stability"],
                       neighbors=candidate["selection_metrics"]["neighbors"])
            rows.append(row)
        if record.get("ranking_policy") == rounds.DIRECT_RANKING:
            explanation = "按全部去重试验的七项开发指标排名，同分依次比较净收益、回撤和换手。上线后表现单独跟踪。"
        else:
            explanation = "显示全部去重试验中的封存得分，优先选择与现任配置不同的候选。开发排名不替代独立确认。"
    tail = selected.tail(last["sessions"])
    rolling = [_window(tail, n) for n in (5, 20, 60) if len(tail) >= n]
    drift = None
    if len(tail) >= 40:
        previous = _window(tail.iloc[:-20], 20)["excess"]
        recent = _window(tail, 20)["excess"]
        drift = {"previous_excess": previous, "recent_excess": recent, "change": recent - previous}
        if recent < 0 and recent < previous:
            warnings.append("开发期末 20 日跑输沪深300，超额收益低于此前 20 日。")
    if not rows[0]["selected"] and rows[0]["score"] > next(r["score"] for r in rows if r["selected"]):
        warnings.append("多目标评分首位与封存候选不同，保留原独立确认顺序。")
    search = dict(dev.get("search_summary") or {})
    unique = {(r["mode"], tuple(sorted(r["params"].items()))) for r in trials}
    if trials:
        search.update(total_trials=len(trials), unique_trials=len(unique), duplicates=len(trials) - len(unique))
    search.update(winners=len(rows), unique_winners=sum("duplicate_of" not in row for row in rows))
    return {"round_id": record["run_id"], "start": first["start"], "end": last["end"],
            "search": search, "search_space": dev.get("search_space") or {},
            "ranking": rows, "rolling": rolling, "drift": drift, "weights": dict(_WEIGHTS), "warnings": warnings,
            "method": "双倍成本下按名次加权，同模式同参数只计一次，同分取平均名次。稳定性为同模式最近五组不同参数跑赢沪深300的占比。"
                      "市场胜率按前20日指数涨跌分组，取各组日超额胜率均值。" + explanation}


def _comparable(record: dict, model: dict, day: str) -> dict:
    """Do not attribute the generic study baseline to the current production alias."""
    manifest = model["manifest"]
    receipt = manifest.get("candidate_receipt")
    if receipt:
        other = rounds.load(manifest["run_id"])
        if other["request"]["as_of_date"] > day or receipt not in other["development"]["candidates"]:
            raise ValueError("对照版本晚于日报日或不在封存轮次内。")
        if expert_lifecycle.development_basis(record) != expert_lifecycle.development_basis(other):
            return {"status": "incomparable", "message": "交易窗口、市场、股票池或成本口径不同，须做同窗复验。"}
        current, prior = _ledger(record, record["selected"]), _ledger(other, receipt)
        comparison = evolution_guard.compare(record, other, receipt, current, prior)
    else:
        receipt = record["development"].get("production") or {}
        if receipt.get("status") != "verified":
            return {"status": "unavailable", "message": "缺少同一开发窗口的比较凭证，净收益与改善幅度留空。"}
        native = record["incumbent"]
        if (record["request"]["as_of_date"] > day or receipt["entrypoint"] != "native"
                or not (receipt["package_id"] == native["strategy_package_id"] == model["package_id"])
                or not (receipt["revision"] == native["strategy_revision"] == model["revision"])
                or not (receipt["model_id"] == native["model_id"] == manifest["legacy_release"]["model_id"])
                or any(receipt[key] != native[key] for key in ("portfolio", "params"))):
            return {"status": "incomparable", "message": "同窗复验凭证与当前策略版本不一致。"}
        left, right = (evolution_guard._artifacts(record, candidate) for candidate in (record["selected"], receipt))
        current, prior = _ledger(record, record["selected"]), _ledger(record, receipt)
        if not current.benchmark.equals(prior.benchmark):
            raise ValueError("现任与候选的开发交易日或基准序列不一致。")
        comparison = {"status": "distinct", "message": "按封存的原生生产配方在两段开发窗口同池、同成本复验。",
                      "sessions": len(current), "compared_round": record["run_id"]}
        if record["selected"].get("matches_incumbent"):
            if any(not pd.read_parquet(path).equals(pd.read_parquet(right[key])) for key, path in left.items()):
                raise ValueError("同一原生生产配方在同一开发窗口的执行账本不一致。")
            comparison.update(status="equivalent", message="候选与现任原生生产配方相同，开发账本一致。")
    incumbent = _total(prior.net_return)
    trials = [r for item in record["development"]["candidates"] for r in item.get("trials", [])]
    stability, count = _stability(record["selected"], trials, incumbent)
    return comparison | {"net_return": incumbent, "hurdle": evolution_guard.hurdle(
        record, current, prior, comparison["status"], stability, count)}


def _event_time(event: dict) -> pd.Timestamp:
    from .data_update import SHANGHAI

    stamp = pd.Timestamp(event["created_at"])
    if stamp.tzinfo is None:
        raise ValueError("发布事件缺少时区。")
    return stamp.tz_convert(SHANGHAI)


def _verify_late_events(context: dict, day: str, account: dict) -> None:
    """Allow only the signed close's own alias transaction before the next Shanghai open."""
    from my_strategy.model_registry.direct_policy import POLICY
    from . import direct_release

    late = [e for e in context["events"] if _event_time(e).date().isoformat() > day]
    if not late:
        return
    # strategy_lifecycle.context verified the signed production receipt and its
    # event in this same SQLite snapshot. Never allow a newer alias on an old account.
    event = late[0]
    production = context.get("production") or {}
    details = event["details"]
    proof = details.get("preflight") or {}
    package = production.get("package_id")
    if (len(late) > 2 or event["channel"] != "production" or event["action"] != "activated"
            or production.get("evidence_level") != "development" or details.get("policy_version") != POLICY
            or not package or not production.get("evaluation_id")
            or any(event[key] != production[key] for key in ("package_id", "revision", "evaluation_id"))
            or details.get("round_id") != production["run_id"] or proof.get("day") != day
            or proof.get("package_id") != package or not proof.get("model_id")
            or account.get("status") != "ready" or account.get("as_of") != day
            or account.get("model_id") != proof["model_id"] or account.get("package_id") != package
            or account.get("lifecycle_revision") != event["revision"]):
        raise ValueError("历史日报不可倒用后续版本。")
    stamp = _event_time(event)
    if not direct_release._before_open(day, stamp.to_pydatetime()):
        raise ValueError("交接已超过下一交易日开盘。")
    if len(late) == 2:
        prior = late[1]
        research = context.get("research_best") or {}
        if (prior["channel"] != "research_best" or prior["action"] != "selected"
                or prior["event_id"] + 1 != event["event_id"] or prior["package_id"] != package
                or prior["details"].get("policy_version") != POLICY or _event_time(prior) > stamp
                or any(prior[k] != research.get(k) for k in ("package_id", "revision", "evaluation_id"))):
            raise ValueError("后续研究版本与本次收盘交接不一致。")


def _models(day: str, state: dict, record: dict, result: dict, account: dict) -> None:
    context = strategy_lifecycle.context()
    _verify_late_events(context, day, account)
    actions = {"selected": "更新研究最优", "activated": "升级生产策略", "promoted": "升级生产策略",
               "rolled_back": "回滚生产策略", "imported": "导入", "import_corrected": "修正导入"}
    for event in context["events"]:
        date = _event_time(event).date().isoformat()
        action = event["action"]
        lane = "生产" if event["channel"] == "production" else "研究"
        suffix = f" · 对应 {day} 收盘，下一交易日开盘前交接" if date > day else ""
        result["history"].append({"date": date, "action": action,
                                  "label": f"{actions.get(action, action)} · {lane} v{event['revision']}{suffix}"})
    result["comparisons"] = {}
    for role, label in (("production", "现任策略"), ("research_best", "研究最优")):
        model = context.get(role)
        if not model:
            continue
        identity = model["backtest_model_id"]
        try:
            if model["manifest"].get("candidate_receipt"):
                identity = expert_lifecycle.resolve_package_backtest(model["package_id"])["model_id"]
            comparison = _comparable(record, model, day)
        except _ERRORS:
            LOG.warning("无法核验 %s 封存回放或同窗比较", role, exc_info=True)
            comparison = {"status": "unavailable", "message": f"{label}封存回放或同窗比较待核验。"}
            result["warnings"].append(comparison["message"])
        result["comparisons"][role] = comparison
        result["models"].append({"role": role, "label": label, "model_id": identity,
                                 "revision": model["revision"], "net_return": comparison.get("net_return")})
    replay = state.get("candidate_replay") or {}
    if replay.get("round_id") != record["run_id"]:
        replay = {}
    result["models"].append({"role": "candidate", "label": "封存候选", "model_id": replay.get("model_id"),
                             "revision": None, "net_return": record["selected"]["development_net_return"]})
    result["decision"] = replay.get("reason")
    message = "已封存本轮研究第一名。" if replay.get("direct") else "已封存候选，等待独立确认。"
    result["history"].insert(0, {"date": record["request"]["as_of_date"], "action": "frozen",
                                 "label": replay.get("reason") or message})


def for_execution(evaluation: dict, direct: dict | None) -> dict:
    """Bind the effective release without treating a queued round as the live winner."""
    if not direct or not direct.get("enabled") or not evaluation:
        return evaluation
    observed = direct.get("observation") or {}
    live = observed.get("round_id")
    if not live and direct.get("state") == "active" and (
            not direct.get("active_package_id") or direct["active_package_id"] == direct.get("package_id")):
        live = direct.get("round_id")
    same = bool(live and live == evaluation.get("round_id"))
    result = dict(evaluation, execution_round_id=live, evaluation_scope="same_round" if same else "historical",
                  historical_confirmation=evaluation.get("confirmation", {}),
                  historical_warnings=evaluation.get("warnings", []), confirmation={}, warnings=[])
    if evaluation.get("status") != "unavailable":
        result["message"] = "执行策略按研究第一名接管规则核验。开发期复评仅供对照，接管后表现单独观察。"
    if gate := evaluation.get("shadow_gate"):
        result["shadow_gate"] = {**gate, "message": "原研究轮次的开发期对照，不参与当前接管判定。"}
    return result


def build(day: str, *, review: dict | None = None, accounts: dict | None = None) -> dict:
    """Summarize double-cost development evidence available for the given close, without writes.

    Dates must be ISO trading dates. Missing or unverified evidence returns an unavailable
    summary. No test fold, forward confirmation return or live alias enters scoring.
    """
    expert_replay._day(day)
    empty = {"day": day, "shadow_only": True, "cost": "double", "status": "unavailable",
             "training": {}, "confirmation": {}, "models": [], "search": {}, "ranking": [],
             "rolling": [], "warnings": [], "history": [], "comparisons": {}, "monitoring": {}}
    for role, account in (accounts or {}).items():
        try:
            empty["monitoring"][role] = evolution_guard.monitor(day, account, (review or {}).get(role) or {})
        except _ERRORS:
            LOG.warning("无法核验 %s 收盘漂移证据", role, exc_info=True)
            empty["monitoring"][role] = {"status": "unavailable", "message": "账本或信号数据无效，暂停漂移判断。"}
    try:
        state = expert_joint_evolution._state()
        active = state.get("rag_round") or {}
        if not active.get("round_id"):
            return empty | {"message": "尚无已封存的自动优化轮次。"}
        training = expert_retraining.status()
        if any(value and value > day for value in (
            state.get("rag_day"), active.get("through"), training.get("completed_through"), training.get("target_day")
        )):
            return empty | {"message": "当前训练或确认已跨过该日，请查看当日封存日报。"}
        with read_only_registry():
            record = rounds.load(active["round_id"])
            result = _review(record, day)
            result.update(models=[], history=[])
            _models(day, state, record, result, (accounts or {}).get("production") or {})
        queued = bool(training.get("state") == "completed" and training.get("source_pair")
                      and any(record["request"].get(key) != value for key, value in training["source_pair"].items()))
        if queued:
            result["warnings"].append("新训练对已排队，当前封存候选继续独立确认。")
        if state.get("state") == "waiting_training":
            result["warnings"].append(state["message"])
        progress = {key: training.get(key) for key in ("state", "completed_through", "interval_sessions", "next_run")}
        confirm = {key: active.get(key) for key in ("status", "observed_sessions", "confirmation_sessions",
                                                   "next_session", "calendar_warning")}
        confirm["observed_sessions"] = confirm["observed_sessions"] or 0
        production = result["comparisons"].get("production") or {}
        status = production.get("hurdle", {}).get("status", "unavailable")
        gate = {"status": status, "shadow_only": True,
                "message": {"unavailable": "缺少同一开发窗口的比较凭证，暂不判断升级价值。",
                            "insufficient": "开发期或邻近参数样本不足，继续观察。",
                            "failed": "未达到与现任生产策略比较的影子门槛。",
                            "passed": "达到开发期影子门槛，仍须按现行政策完成独立确认。"}[status]}
        return empty | result | {"status": "ready", "training": progress | {"queued": queued},
                                 "confirmation": confirm, "shadow_gate": gate,
                                 "message": "开发期影子评价。生产升级仍须通过独立确认及双倍成本核验。"}
    except _ERRORS:
        LOG.warning("无法核验 %s 的自动进化记录", day, exc_info=True)
        return empty | {"message": "候选、版本或开发账本无法核验，暂停展示影子评价。"}
