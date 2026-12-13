"""Read-only release readiness for a sealed Bayesian strategy selection."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path
import re
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from my_strategy.research_workbench.expert_blend_policy import BLEND_WEIGHT

from . import expert_fallback, expert_release


STUDY_REPORT = "reports/expert_bayesian_study.json"
WINNER_REPORT = "reports/expert_bayesian_winner.json"
PARAMETERS = {"rebalance_days", "top_n", "max_weight", "max_industry_weight"}
COSTS = ("normal", "double")
LEDGERS = {"daily", "orders", "trades", "positions"}
REQUIRED_SESSIONS = 60
SHANGHAI = ZoneInfo("Asia/Shanghai")
RUN_ID = re.compile(r"[a-z0-9][a-z0-9_.-]{0,127}", re.IGNORECASE)
SHA256 = re.compile(r"[0-9a-f]{64}")


def _file(root: Path, evidence: dict) -> Path:
    path = expert_release._within(root, root / evidence["file"])
    if expert_release._sha(path) != evidence["sha256"]:
        raise ValueError("封存证据哈希已变化。")
    return path


def _day(value: str) -> date:
    parsed = date.fromisoformat(value)
    if str(parsed) != value:
        raise ValueError("日期须使用 ISO 交易日格式。")
    return parsed


def _stamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError("封存时间缺少时区。")
    return parsed.astimezone(SHANGHAI)


def _inner(root: Path, report: dict, arm: str) -> date:
    windows = report["outer_windows"]
    starts = {row["period"]: _day(row["start"]) for row in windows}
    ranges = sorted((starts[row["period"]], _day(row["end"])) for row in windows)
    if (len(starts) < 2 or len(starts) != len(windows) or any(first > last for first, last in ranges)
            or any(prior[1] >= following[0] for prior, following in zip(ranges, ranges[1:]))):
        raise ValueError("因果内层证据缺少至少两个独立外层窗口。")
    evidence = expert_release._json(_file(root, report["causal_inner"]))
    folds = evidence["folds"]
    if (evidence.get("schema_version") != 1 or evidence.get("study_run_id") != root.name
            or evidence.get("arm") != arm or {fold["period"] for fold in folds} != set(starts)
            or len(folds) != len(starts)):
        raise ValueError("因果内层评分与本次研究或外层窗口不一致。")
    columns = ["date", "stock", "training_max_label_date", "label_end", "input_available_at", "score"]
    for fold in folds:
        cutoff = starts[fold["period"]]
        if _day(fold["outer_start"]) != cutoff:
            raise ValueError("内外层窗口的起始日不一致。")
        rows = pd.read_parquet(_file(root, fold["tape"]), columns=columns)
        day = pd.to_datetime(rows["date"], errors="raise")
        fitted = pd.to_datetime(rows["training_max_label_date"], errors="raise")
        label = pd.to_datetime(rows["label_end"], errors="raise")
        availability = rows["input_available_at"].astype("string")
        known = pd.to_datetime(availability, utc=True, errors="raise")
        if (rows.empty or rows[["date", "stock"]].isna().any(axis=None)
                or rows.duplicated(["date", "stock"]).any()
                or any(series.dt.tz is not None or not series.eq(series.dt.normalize()).all()
                       for series in (day, fitted, label))
                or not availability.str.contains(r"(?:Z|[+-]\d{2}:\d{2})$", regex=True, na=False).all()
                or not np.isfinite(rows["score"].to_numpy(dtype=float)).all()
                or not (fitted.lt(day) & label.gt(day) & label.lt(pd.Timestamp(cutoff))).all()
                or not known.le(day.dt.tz_localize(SHANGHAI) + timedelta(hours=18)).all()):
            raise ValueError("发现未成熟标签、跨越外层窗口或晚到输入。")
    return ranges[-1][1]


def _winner(root: Path, report: dict, report_hash: str, arm: str, viewed_through: date) -> dict:
    status = expert_release._json(expert_release._within(root, root / "status.json"))
    path = expert_release._within(root, root / WINNER_REPORT)
    winner = expert_release._json(path)
    trial_id = winner["trial_id"]
    matches = [entry for entry in report["trials"] if entry["trial_id"] == trial_id]
    if (status.get("status") != "completed"
            or winner.get("schema_version") != 1 or winner.get("study_run_id") != root.name
            or winner.get("study_sha256") != report_hash or winner.get("arm") != arm
            or not isinstance(trial_id, str) or not trial_id
            or report.get("release_candidates") != [trial_id] or len(matches) != 1
            or report.get("selected", {}).get("trial_id") != trial_id):
        raise ValueError("研究未封存唯一发布候选，或研究报告与候选不符。")
    trial = matches[0]
    parameters = winner["parameters"]
    if (set(parameters) != PARAMETERS or parameters != trial["parameters"] or trial["historical_gate"] is not True
            or any(type(parameters[key]) is not int or parameters[key] <= 0 for key in ("rebalance_days", "top_n"))
            or any(type(parameters[key]) not in (int, float) or not 0 < parameters[key] <= 1
                   for key in ("max_weight", "max_industry_weight"))
            or winner["ledgers"] != trial["ledgers"] or set(winner["ledgers"]) != set(COSTS)):
        raise ValueError("候选参数或双成本执行账本与入选试验不一致。")
    for ledgers in winner["ledgers"].values():
        if set(ledgers) != LEDGERS:
            raise ValueError("候选缺少完整的双成本执行账本。")
        for evidence in ledgers.values():
            _file(root, evidence)
        daily = pd.read_parquet(_file(root, ledgers["daily"]), columns=["date"])
        stamp = pd.to_datetime(daily["date"], errors="raise")
        if daily.empty or stamp.isna().any() or stamp.duplicated().any():
            raise ValueError("封存日账本缺少唯一有效日期。")
        viewed_through = max(viewed_through, stamp.max().date())
    sealed = _stamp(winner["sealed_at"])
    if (_day(winner["last_viewed_session"]) != viewed_through
            or sealed < datetime.combine(viewed_through, time(15), tzinfo=SHANGHAI)
            or sealed > datetime.now(SHANGHAI)):
        raise ValueError("候选封存时间或已使用日期与研究账本不一致。")
    return winner


def _formal_evidence(root: Path, binding: dict) -> tuple[Path, dict, dict, dict]:
    from my_strategy.research_workbench import expert_final_fit, expert_forward

    run_id = binding["run_id"]
    if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id) or binding["arm"] not in expert_release.RELEASE_ARMS:
        raise ValueError("缺少正式前瞻支持的模型版本。")
    folder = expert_release._within(root.parent, root.parent / run_id)
    if folder != expert_release._within(expert_release.ARTIFACT_RUNS_ROOT, expert_release.ARTIFACT_RUNS_ROOT / run_id):
        raise ValueError("前瞻模型不在受信任的注册归档中。")
    entry = SimpleNamespace(run_id=run_id, params={
        "arm": binding["arm"], "research_report_sha256": binding["research_report_sha256"],
    })
    manifest, _ = expert_release._verify_manifest(entry)
    config_path = _file(folder, {"file": "config/study.json", "sha256": binding["config_sha256"]})
    fitted = expert_final_fit.verify_final_fit(folder)
    if binding["model_version"] != fitted["model_version"]:
        raise ValueError("前瞻模型版本与试验封存记录不一致。")
    assessment = expert_release._json(_file(folder, {
        "file": expert_forward.ACCEPTANCE, "sha256": manifest["forward"]["sha256"],
    }))
    return folder, manifest, assessment, expert_release._json(config_path)


def _paired_forward(root: Path, report: dict, winner: dict) -> dict:
    from my_strategy.latent_quant.evaluation import equity_returns, paired_block_interval
    from my_strategy.research_workbench import expert_forward, expert_research

    candidate = winner["candidate"]
    incumbent = report["incumbent"]
    if candidate["arm"] != winner["arm"] or candidate["run_id"] == incumbent["run_id"]:
        raise ValueError("挑战者与生产对照须是两个独立封存版本。")
    selected, reference = (_formal_evidence(root, binding) for binding in (candidate, incumbent))
    days = [_day(day) for day in selected[2]["sessions"]]
    config_keys = ("initial_cash", "expense_model", "cost_multipliers")
    if (len(days) != REQUIRED_SESSIONS or sorted(set(days)) != days
            or reference[2]["sessions"] != selected[2]["sessions"]
            or days[0] <= _day(winner["last_viewed_session"])
            or any(selected[3]["portfolio"].get(key) != value for key, value in winner["parameters"].items())
            or {key: value for key, value in selected[3]["portfolio"].items() if key not in PARAMETERS}
               != {key: value for key, value in reference[3]["portfolio"].items() if key not in PARAMETERS}
            or any(selected[3][key] != reference[3][key] for key in config_keys)):
        raise ValueError("前瞻窗口、组合参数或资金成本口径与研究封存不符。")
    version, = selected[1]["model_versions"]
    if _stamp(version["available_at"]) < _stamp(winner["sealed_at"]):
        raise ValueError("候选前瞻锁须在唯一候选封存后建立。")
    for day in days:
        captures = []
        for folder, _, assessment, _ in (selected, reference):
            relative = f"{expert_forward.ROOT}/captures/{day}/manifest.json"
            capture = expert_release._json(_file(folder, {"file": relative, "sha256": assessment["capture_manifests"][str(day)]}))
            captures.append({role: capture["files"][role]["sha256"] for role in expert_forward.MARKET_ROLES})
        if captures[0] != captures[1]:
            raise ValueError("前瞻两组未使用同一行情与交易日证据。")
    results = {}
    for cost in COSTS:
        returns = []
        for (folder, _, assessment, config), binding in zip((selected, reference), (candidate, incumbent), strict=True):
            leaf = f"{binding['arm']}_{cost}_daily.parquet"
            path = _file(folder, {"file": f"{expert_forward.ROOT}/acceptance/{leaf}", "sha256": assessment["artifacts"][leaf]})
            daily = pd.read_parquet(path, columns=["date", "equity"])
            if pd.to_datetime(daily["date"], errors="raise").dt.date.tolist() != days:
                raise ValueError("双成本日账本未覆盖所有封存交易日。")
            returns.append(equity_returns(daily, config["initial_cash"]))
        results[cost] = paired_block_interval(
            [tuple(returns)], seed=selected[3]["seed"], block_size=expert_research.BOOTSTRAP_MAIN,
        )
    if results["double"]["ci95_low"] <= 0 or any(result["net_return_difference"] <= 0 for result in results.values()):
        raise ValueError("双成本下的配对前瞻优势未达到发布要求。")
    return {"valid_captures": len(days), "sessions": [str(day) for day in days], "comparison": results}


def _blend_weight(row: dict, grid: list[int]) -> int:
    parameters = row["params"]
    weight = parameters["knn_weight_pct"]
    if set(parameters) != {"knn_weight_pct"} or type(weight) is not int or weight not in grid:
        raise ValueError("混合权重试验的比例超出已封存范围。")
    return weight


def _verify_blend_history(report: dict) -> None:
    from my_strategy.research_workbench import expert_bayesian_blend_study, expert_decision_evidence
    from my_strategy.research_workbench.expert_bayesian_study import CONFIRMATION
    from my_strategy.research_workbench.expert_blend_policy import BASELINE_KNN_WEIGHT_PCT, BlendPolicy

    identity = report["search_identity"]
    space = report["search_space"]
    grid = space["knn_weight_pct"]
    source = report["source_run_id"]
    if (report["arm"] != expert_fallback.HYBRID_ARM
            or report.get("study_status") != "historical_research_only"
            or identity["source_run_id"] != source or not RUN_ID.fullmatch(source)
            or not SHA256.fullmatch(identity["source_report_sha256"])
            or identity["search_space"] != space
            or identity["blend_policy"] != BlendPolicy().identity()
            or space != {name: list(values) for name, values in expert_bayesian_blend_study.SEARCH_SPACE.items()}
            or report["confirmation_folds"] != list(CONFIRMATION)):
        raise ValueError("混合权重归档与冻结来源、权重空间或历史确认窗口不符。")
    trials = report["trials"]
    weights = [_blend_weight(row, grid) for row in trials]
    baseline, selected = report["baseline"], report["selected"]
    selected_weight = _blend_weight(selected, grid)
    if (_blend_weight(baseline, grid) != BASELINE_KNN_WEIGHT_PCT or weights[:1] != [BASELINE_KNN_WEIGHT_PCT]
            or len(set(weights)) != len(weights)
            or not len(weights) == identity["trials"] == report["completed_trials"] == report["total_trials"]
            or [row["number"] for row in trials] != list(range(1, len(trials) + 1))
            or baseline["number"] != trials[0]["number"]
            or selected_weight not in weights
            or selected["number"] != trials[weights.index(selected_weight)]["number"]):
        raise ValueError("混合权重基线或入选比例与已完成试验不符。")
    ledger_names = {f"{name}.parquet" for name in (*expert_bayesian_blend_study.LEDGERS, *expert_decision_evidence.TABLES)}
    for row in (baseline, selected):
        confirmation = row["historical_confirmation"]
        if set(confirmation) != set(COSTS):
            raise ValueError("混合权重试验缺少双成本历史确认。")
        for settlement in confirmation.values():
            folds = settlement["folds"]
            if set(folds) != set(CONFIRMATION):
                raise ValueError("混合权重历史确认窗口不完整。")
            for metrics in folds.values():
                verification = metrics["verification"]
                hashes = metrics["ledgers_sha256"]
                if (type(metrics["sessions"]) is not int or metrics["sessions"] <= 0
                        or not all(verification.get(key) is True for key in
                                   ("cash_verified", "equity_verified", "next_session_verified"))
                        or metrics["decision_verification"].get("verified") is not True
                        or set(hashes) != ledger_names
                        or not all(SHA256.fullmatch(digest) for digest in hashes.values())):
                    raise ValueError("混合权重历史确认缺少有效账本或成交核对。")


def readiness(study_root: Path) -> dict:
    """Inspect study and release evidence without registering or activating a model."""
    outcome = {"state": "blocked", "production_eligible": False, "winner": None, "blockers": [],
               "prospective": {"valid_captures": 0, "required_captures": REQUIRED_SESSIONS}}
    blockers = outcome["blockers"]
    try:
        root = Path(study_root).resolve(strict=True)
        path = expert_release._within(root, root / STUDY_REPORT)
        report_hash = expert_release._sha(path)
        report = expert_release._json(path)
        if (report.get("schema_version") != 1 or report.get("run", {}).get("run_id") != root.name
                or expert_release._sha(path) != report_hash):
            raise ValueError("研究报告不属于此归档，或读取期间发生变化。")
        arm = report["arm"]
        if not isinstance(arm, str) or not arm:
            raise ValueError("研究报告缺少明确策略版本。")
        kind = report.get("search_kind", "portfolio")
        identity_kind = (report.get("search_identity") or {}).get("search_kind", "portfolio")
        if kind not in ("portfolio", BLEND_WEIGHT) or kind != identity_kind:
            raise ValueError("研究报告与搜索身份的试验类型不一致。")
        if kind == BLEND_WEIGHT:
            _verify_blend_history(report)
    except (AttributeError, OSError, KeyError, TypeError, ValueError) as error:
        blockers.append({"code": "study_unavailable", "message": f"无法核验贝叶斯研究归档。{error}"})
        return outcome
    if kind == BLEND_WEIGHT:
        outcome["state"] = "development_only"
        blockers.extend((
            {"code": "blend_point_in_time_scores_missing",
             "message": "正式验收需要可核验的两路点时评分、输入可用时间及标签成熟时间。"},
            {"code": "blend_forward_unsupported",
             "message": f"混合权重的正式推理与发布尚未接通，需完成基线与候选的 {REQUIRED_SESSIONS} 个同窗前瞻交易日。"},
        ))
        return outcome
    if arm not in expert_release.RELEASE_ARMS:
        blockers.append({
            "code": "hybrid_forward_unsupported" if arm == expert_fallback.HYBRID_ARM else "forward_arm_unsupported",
            "message": "当前正式发布未支持该策略的最终拟合与 60 个独立交易日前瞻证据。",
        })
    if report.get("causal_inner") is None:
        outcome["state"] = "development_only"
        blockers.insert(0, {"code": "causal_inner_missing", "message": "缺少经核验的因果内层评分带，仅可进行历史开发研究。"})
        return outcome
    try:
        viewed_through = _inner(root, report, arm)
        winner = _winner(root, report, report_hash, arm, viewed_through)
        outcome["winner"] = {
            "trial_id": winner["trial_id"], "parameters": winner["parameters"],
            "sealed_at": winner["sealed_at"], "last_viewed_session": winner["last_viewed_session"],
        }
    except (AttributeError, OSError, KeyError, TypeError, ValueError) as error:
        blockers.append({"code": "winner_unverified", "message": f"因果内层或唯一候选的封存证据不完整。{error}"})
        return outcome
    if blockers:
        return outcome
    try:
        evidence = _paired_forward(root, report, winner)
    except (AttributeError, OSError, KeyError, TypeError, ValueError) as error:
        blockers.append({"code": "forward_unverified", "message": f"无法核验完整的同窗独立前瞻。{error}"})
        return outcome
    outcome["prospective"].update(evidence)
    return outcome | {"state": "eligible", "production_eligible": True}
