"""Optimize portfolio policy on verified historical hybrid scores, without model release."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from itertools import product
from math import isclose, isfinite, prod
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
from pyarrow.parquet import read_schema

from my_strategy.core.paths import artifact_run_dir
from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant import execution
from my_strategy.latent_quant.market_evidence import load_market_evidence
from my_strategy.latent_quant.runner import COSTS, _verify_ledger

from . import expert_decision_evidence, expert_hybrid_study, expert_replay, expert_research, latent_api
from .runner import _write_table, write_json

TASK = "expert-bayesian-study"
REPORT = "reports/expert_bayesian_study.json"
SEARCH_SPACE = {
    "rebalance_days": tuple(range(2, 16)),
    "top_n": (5, 8, 10, 12, 15, 20, 25),
    "max_weight": tuple(point / 100 for point in range(3, 16)),
    "max_industry_weight": tuple(point / 100 for point in range(15, 41, 5)),
}
DEVELOPMENT = ("oos_1", "oos_2")
CONFIRMATION = ("oos_3", "historical_replay")
STARTUP_TRIALS = 6
ARM = expert_hybrid_study.ARM
JOURNAL = "bayesian_journal.json"
PAUSE = "bayesian_pause.json"
KEYS = ["date", "stock"]
SCORE_COLUMNS = [*KEYS, "score", "hybrid_score", "knn_rank", "multimodal_rank",
                 "effective_knn_weight", "effective_multimodal_weight"]
METRICS = ("total_return", "benchmark_return", "max_drawdown", "mean_daily_turnover", "fees",
           "trade_count", "order_count", "rejected_order_count", "partial_order_count", "reject_rate",
           "fills_with_unknown_market_status", "fills_at_possible_risk_warning_boundary", "stale_positions_at_end")
BLOCK_REASONS = [
    "冻结混合研究缺少可核验的完整内层因果 KNN＋多模态分数带。",
    "本次使用的各段历史结果已经公开，尚无单独封存的前瞻验证。",
]


@dataclass(frozen=True)
class Archive:
    files: dict[str, Path]
    predictions: dict[str, Path]
    folds: dict[str, dict]
    config: dict
    strategy: execution.Strategy
    cost: execution.StudyCostModel
    identity: dict


@dataclass(frozen=True)
class Tape:
    frame: pd.DataFrame
    scores: pd.Series
    sessions: pd.DatetimeIndex
    benchmark: pd.Series
    market_status: pd.DataFrame
    roster: pd.DataFrame


def _source(spec: dict, *, evidence_verifier=None) -> Archive:
    source_id = spec.get("source_run_id")
    if not isinstance(source_id, str) or not latent_api.ID.fullmatch(source_id):
        raise ValueError("贝叶斯优化需要有效的冻结混合研究运行号。")
    trials, seed, pilot = spec.get("trials", 48), spec.get("seed", 42), spec.get("pilot_trials", 0)
    if (type(trials) is not int or not 1 <= trials <= 120 or type(seed) is not int or not 0 <= seed < 2**32
            or type(pilot) is not int or not 0 <= pilot < trials):
        raise ValueError("试验次数须为 1 至 120，随机种子须为非负 32 位整数，阶段验收次数须小于总试验次数。")
    root, report, config = expert_replay._source(source_id)
    if report.get("training_engine") != ARM or config.get("training_engine") != ARM:
        raise ValueError("来源必须是已完成的 KNN 60%＋多模态 40% 冻结混合研究。")
    strategy = execution.Strategy(**config["portfolio"])
    if (strategy.selection_mode != "cross_sectional_rank" or report.get("portfolio") != config["portfolio"]
            or config.get("cost_multipliers") != COSTS
            or not isfinite(float(config["initial_cash"])) or config["initial_cash"] <= 0):
        raise ValueError("冻结研究的组合规则、账户资金或费用档无法核验。")
    expense = config["expense_model"]
    if (set(expense) != set(asdict(execution.StudyCostModel()))
            or any(type(value) not in (int, float) or not isfinite(value) or value < 0 for value in expense.values())):
        raise ValueError("冻结研究缺少有效的成交费用配置。")
    cost = execution.StudyCostModel(**expense)
    if any(report["execution_costs"][name] != asdict(execution.scaled_study_cost(multiplier, cost))
           for name, multiplier in COSTS.items()):
        raise ValueError("原研究披露的常规和双倍费用无法复算。")
    market_evidence = execution.execution_evidence_identity()
    if report.get("execution_evidence") != market_evidence:
        if evidence_verifier is None:
            raise ValueError("当前执行时点证据与原归档不一致，无法与生产基线做同口径比较。")
        market_evidence = evidence_verifier(report.get("execution_evidence"), market_evidence)
    files, data_hashes = expert_replay._data_files(root, config)
    evidence_path = expert_replay._file(root, expert_research.PREDICTION_EVIDENCE)
    evidence = latent_api._read(evidence_path)
    pins = evidence.get("files", {})
    if (not report.get("prediction_key") or config.get("prediction_key") != report["prediction_key"]
            or evidence.get("prediction_key") != report["prediction_key"]
            or stable_hash(pins) != report.get("prediction_evidence_sha256")):
        raise ValueError("冻结预测清单与归档研究不一致。")
    archived = expert_replay._reported_folds(report)
    if tuple(fold.get("period") for fold in archived) != (*DEVELOPMENT, *CONFIRMATION):
        raise ValueError("研究须封存两个开发窗口、第三历史窗口和历史回放。")
    folds, predictions, bindings = {}, {}, {}
    previous_end = ""
    for fold in archived:
        period = fold["period"]
        start, end = (expert_replay._day(str(fold[key])[:10]) for key in ("evaluation_start", "evaluation_end"))
        fit = expert_replay._fit_end(fold)
        if not previous_end < start <= end or not fit < start or end > str(config["end"])[:10]:
            raise ValueError(f"{period} 的评估日期、模型标签截止或归档边界不合法。")
        name = f"backtests/{period}/{ARM}_predictions.parquet"
        path = expert_replay._file(root, name)
        digest = expert_replay._sha(path)
        if (pins.get(name) != {"sha256": digest, "size_bytes": path.stat().st_size}
                or not set(SCORE_COLUMNS).issubset(read_schema(path).names)):
            raise ValueError(f"{period} 的冻结混合决策分、排名或权重无法核验。")
        bindings[period] = {"start": start, "end": end, "last_fit_label": fit, "sha256": digest}
        folds[period], predictions[period], previous_end = fold, path, end
    identity = {
        "schema_version": 1, "source_run_id": source_id, "arm": ARM, "seed": seed, "trials": trials,
        "pilot_trials": pilot, "development_folds": list(DEVELOPMENT), "confirmation_folds": list(CONFIRMATION),
        "search_space": {key: list(values) for key, values in SEARCH_SPACE.items()},
        "source_report_sha256": expert_replay._sha(expert_replay._report_path(root)),
        "prediction_evidence_sha256": expert_replay._sha(evidence_path),
        "source_inputs": data_hashes, "score_tapes": bindings, "execution_evidence": market_evidence,
        "selection_portfolio": asdict(strategy), "initial_cash": config["initial_cash"],
        "expense_model": expense, "cost_multipliers": COSTS, "seeded_sampler": "Optuna TPESampler",
        "optuna_version": version("optuna"), "startup_trials": STARTUP_TRIALS,
        "code_sha256": {path.name: expert_replay._sha(path) for path in (
            Path(__file__), Path(execution.__file__), Path(expert_research.__file__), Path(expert_replay.__file__),
            Path(execution.__file__).parents[1] / "execution" / "broker.py",
            Path(execution.__file__).parents[1] / "execution" / "ledger.py",
            Path(execution.__file__).parents[1] / "execution" / "cost_model.py",
        )},
    }
    return Archive(files, predictions, folds, config, strategy, cost, identity)


def search_identity(spec: dict) -> dict:
    """Fingerprint an available source without loading the execution panels."""
    return _source(spec).identity


def _check_scores(frame: pd.DataFrame, eligible: pd.Series, scores: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.Series:
    provided = pd.MultiIndex.from_frame(scores[KEYS])
    expected = pd.MultiIndex.from_frame(frame.loc[eligible, KEYS])
    if (not provided.is_unique or not expected.is_unique or len(provided) != len(expected)
            or not provided.isin(expected).all() or scores["date"].nunique() != len(sessions)):
        raise ValueError("冻结混合分数未覆盖原研究的合格股票日，或含重复记录。")
    knn, multi = [scores[name].to_numpy(dtype=float) for name in ("effective_knn_weight", "effective_multimodal_weight")]
    score, hybrid = [scores[name].to_numpy(dtype=float) for name in ("score", "hybrid_score")]
    both, fallback, empty = (knn == 0.6) & (multi == 0.4), (knn == 1.0) & (multi == 0.0), (knn == 0) & (multi == 0)
    combined = np.where(both, 0.6 * scores["knn_rank"] + 0.4 * scores["multimodal_rank"], scores["knn_rank"])
    present = both | fallback
    if (not (present | empty).all() or not np.isfinite(score[present]).all() or not np.isnan(score[empty]).all()
            or not np.allclose(score, hybrid, atol=1e-12, rtol=0, equal_nan=True)
            or not np.allclose(score[present], combined[present], atol=1e-12, rtol=0)):
        raise ValueError("冻结混合分数的权重、KNN 兜底或实际排序分不一致。")
    return frame[KEYS].join(scores.set_index(KEYS)[["score"]], on=KEYS, validate="one_to_one")["score"]


def _tapes(archive: Archive, periods: tuple[str, ...]) -> dict[str, Tape]:
    last = pd.Timestamp(archive.identity["score_tapes"][periods[-1]]["end"])
    path = archive.files["panel.parquet"]
    columns = [name for name in execution._EXECUTION_COLUMNS if name in read_schema(path).names]
    frame = pd.read_parquet(path, columns=columns, filters=[("date", "<=", last)])
    frame["date"] = pd.to_datetime(frame["date"])
    if frame.duplicated(KEYS).any():
        raise ValueError("冻结面板的股票日期有重复。")
    eligible, _ = expert_research._sequence_eligibility(frame, archive.config.get("features") or {})
    benchmark = pd.read_parquet(archive.files["benchmark.parquet"]).set_index("date")
    benchmark.index = pd.DatetimeIndex(benchmark.index)
    roster = pd.read_parquet(archive.files["roster.parquet"]).set_index("stock")
    if (not roster.index.is_unique or len(roster) != archive.config["stock_cap"]
            or not frame["stock"].isin(roster.index).all()):
        raise ValueError("优化须使用同一份完整冻结股票名录。")
    market = pd.read_parquet(archive.files["market_status.parquet"])
    market["date"] = pd.to_datetime(market["date"])
    if (not benchmark.index.is_unique or not benchmark.index.is_monotonic_increasing
            or not market["date"].isin(benchmark.index).all() or market.duplicated(KEYS).any()):
        raise ValueError("冻结基准日历或市场状态无法核验。")
    output = {}
    for period in periods:
        span = archive.identity["score_tapes"][period]
        reference = benchmark.loc[span["start"]:span["end"]]
        sessions = reference.index
        if (len(sessions) != archive.folds[period]["evaluation_sessions"] or len(sessions) < 2
                or not np.isfinite(reference["daily_return"]).all()):
            raise ValueError(f"{period} 的交易日数或基准收益与归档不一致。")
        scores = pd.read_parquet(archive.predictions[period], columns=SCORE_COLUMNS)
        scores["date"] = pd.to_datetime(scores["date"])
        selected = frame.loc[frame["date"].isin(sessions)]
        score = _check_scores(selected, eligible.loc[selected.index], scores, sessions)
        output[period] = Tape(selected, score, sessions, reference["daily_return"],
                              market.loc[market["date"].isin(sessions)], roster)
    return output


def _params(strategy: execution.Strategy) -> dict:
    return {key: getattr(strategy, key) for key in SEARCH_SPACE}


def _key(params: dict) -> tuple:
    return tuple(params[key] for key in SEARCH_SPACE)


def _next_trial(study, observed: set[tuple]):
    from optuna.trial import TrialState

    for _ in range(128):
        completed = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE, TrialState.PRUNED))
        method = "tpe" if len(completed) >= STARTUP_TRIALS else "startup"
        trial = study.ask()
        params = {name: trial.suggest_categorical(name, values) for name, values in SEARCH_SPACE.items()}
        if _key(params) not in observed:
            return trial, params, method
        study.tell(trial, state=TrialState.PRUNED)
    remaining = next(values for values in product(*SEARCH_SPACE.values()) if values not in observed)
    params = dict(zip(SEARCH_SPACE, remaining, strict=True))
    study.enqueue_trial(params)
    trial = study.ask()
    for name, values in SEARCH_SPACE.items():
        trial.suggest_categorical(name, values)
    return trial, params, "unused_grid_point"


def _aggregate(windows: dict[str, dict]) -> dict:
    folds = list(windows.values())
    return {
        "median_excess_return": median(row["total_return"] - row["benchmark_return"] for row in folds),
        "compounded_return": prod(1 + row["total_return"] for row in folds) - 1,
        "compounded_benchmark_return": prod(1 + row["benchmark_return"] for row in folds) - 1,
        "worst_drawdown": min(row["max_drawdown"] for row in folds),
        "mean_daily_turnover": sum(row["mean_daily_turnover"] * row["sessions"] for row in folds) / sum(row["sessions"] for row in folds),
        "trade_count": sum(row["trade_count"] for row in folds),
    }


def _rank(result: dict) -> tuple[float, float, float, int]:
    summary = result["development"]["double"]["aggregate"]
    return (round(summary["median_excess_return"], 8), summary["worst_drawdown"],
            -summary["mean_daily_turnover"], -result["number"])


def _baseline_matches(archive: Archive, period: str, cost: str, metrics: dict) -> None:
    old = archive.folds[period]["arms"][ARM]["execution"][cost]
    for name in METRICS:
        reference, actual = old[name], metrics[name]
        if actual != reference and (actual is None or reference is None or not isclose(actual, reference, rel_tol=1e-10, abs_tol=1e-9)):
            raise ValueError(f"生产基线 {period} {cost} 的 {name} 与冻结回测不一致。")


def _simulate(archive: Archive, tape: Tape, period: str, params: dict, cost: str, run_id: str,
              market_evidence, ledger: Path | None = None) -> dict:
    cash = archive.config["initial_cash"]
    result = execution.simulate(
        tape.frame, tape.scores, tape.sessions, tape.benchmark, run_id=run_id,
        cost_multiplier=COSTS[cost], initial_cash=cash, strategy=replace(archive.strategy, **params),
        market_status=tape.market_status, roster=tape.roster, market_evidence=market_evidence,
        base_cost_model=archive.cost,
    )
    verification = _verify_ledger(result, tape.sessions, initial_cash=cash)
    decision = expert_decision_evidence.reconcile(result)
    metrics = {name: result["metrics"][name] for name in METRICS}
    if any(not isfinite(metrics[name]) for name in ("total_return", "benchmark_return", "max_drawdown", "mean_daily_turnover")):
        raise ValueError(f"{period} 的组合收益、基准或风险指标无法核验。")
    if params == _params(archive.strategy):
        _baseline_matches(archive, period, cost, metrics)
    metrics.update(sessions=len(tape.sessions), verification=verification, decision_verification=decision)
    if ledger is not None:
        ledger.mkdir(parents=True, exist_ok=True)
        for name in ("daily", "orders", "trades", "positions"):
            _write_table(ledger / f"{name}.parquet", result[name])
        metrics["ledgers_sha256"] = {path.name: expert_replay._sha(path) for path in sorted(ledger.glob("*.parquet"))}
    return metrics


def _development(archive: Archive, tapes: dict[str, Tape], params: dict, run_id: str, market_evidence) -> dict:
    folds = {period: _simulate(archive, tapes[period], period, params, "double", run_id, market_evidence)
             for period in DEVELOPMENT}
    return {"double": {"folds": folds, "aggregate": _aggregate(folds)}}


def _objective(development: dict) -> float:
    return development["double"]["aggregate"]["median_excess_return"]


def _settlement(records: dict, label: str, periods: tuple[str, ...]) -> dict:
    response = {}
    for cost in COSTS:
        folds = {period: records[f"{label}/{period}/{cost}"] for period in periods}
        response[cost] = {"folds": folds, "aggregate": _aggregate(folds)}
    return response


def run(*, run_id: str, spec: dict) -> Path | None:
    """Run or resume a chronological development study against an immutable source and trial budget."""
    import optuna

    if not isinstance(run_id, str) or not latent_api.ID.fullmatch(run_id):
        raise ValueError("无效的贝叶斯任务运行号。")
    root = artifact_run_dir(run_id)
    journal_path = root / JOURNAL
    status_path = root / "status.json"
    completed, total = 0, 1
    state = {}

    def status(phase: str, message: str, value: str = "running", **extra) -> None:
        leader = state.get("selected")
        if leader is None and state.get("trials"):
            leader = max(state["trials"], key=_rank)
        write_json(status_path, {
            "run_id": run_id, "status": value, "phase": phase, "message": message,
            "progress": {"completed": completed, "total": total},
            "leader": {key: leader[key] for key in ("number", "params")} if leader else None,
            **extra,
        })

    def paused(*, pilot: bool = False) -> bool:
        if pilot or (root / PAUSE).is_file():
            message = "第一阶段试验已封存，等待阶段核验后继续。" if pilot else "已保存试验结果，可从当前进度继续。"
            status("paused", message, "paused")
            return True
        return False

    try:
        status("verify_inputs", "正在核验冻结行情、混合分数、费用和评估窗口。")
        archive = _source(spec)
        identity = archive.identity
        total = identity["trials"]
        pinned = spec.get("input_identity")
        if pinned is not None and pinned != identity:
            raise ValueError("贝叶斯试验提交后，冻结输入或本地执行口径已发生变化。")
        baseline = _params(archive.strategy)
        baseline_in_grid = all(baseline[name] in values for name, values in SEARCH_SPACE.items())
        if journal_path.exists():
            state = latent_api._read(journal_path)
            if state.get("search_identity") != identity or state.get("run", {}).get("run_id") != run_id:
                raise ValueError("暂存试验与当前运行身份、源数据或搜索范围不一致。")
        else:
            context = create_run_context(task=TASK, as_of_date=identity["score_tapes"][CONFIRMATION[-1]]["end"],
                                         config=identity, data_version=stable_hash(identity["source_inputs"]),
                                         seed=identity["seed"], run_id=run_id)
            state = {"run": context.to_dict(), "search_identity": identity, "trials": [], "settled": {},
                     "incumbent": None, "selected": None, "pilot_paused": False}
            write_json(journal_path, state)
        completed = len(state["trials"])
        if paused():
            return None
        report_path = root / REPORT
        if report_path.is_file():
            saved = latent_api._read(report_path)
            if completed != total or saved.get("search_identity") != identity:
                raise ValueError("已封存的贝叶斯报告与试验日志不一致。")
            status("complete", "历史开发试验与诊断结果已封存。", "completed")
            return report_path

        market_evidence = load_market_evidence()
        if completed < total:
            status("baseline" if state["incumbent"] is None else "bayesian_trials", "正在准备开发窗口的冻结数据。")
            tapes = _tapes(archive, DEVELOPMENT)
            if state["incumbent"] is None:
                dev = _development(archive, tapes, baseline, run_id, market_evidence)
                state["incumbent"] = {"number": 1 if baseline_in_grid else 0, "params": baseline,
                                      "method": "incumbent", "objective": _objective(dev), "development": dev}
                write_json(journal_path, state)
            if paused():
                return None

            sampler = optuna.samplers.TPESampler(seed=identity["seed"], n_startup_trials=STARTUP_TRIALS)
            study = optuna.create_study(direction="maximize", sampler=sampler)
            if baseline_in_grid:
                study.enqueue_trial(baseline)
            observed: set[tuple] = set()
            for saved in state["trials"]:
                trial, params, _ = _next_trial(study, observed)
                if params != saved["params"] or _objective(saved["development"]) != saved["objective"]:
                    raise ValueError("暂存试验的参数顺序或目标值与固定种子不一致。")
                study.tell(trial, saved["objective"])
                observed.add(_key(params))

            for number in range(completed + 1, total + 1):
                if paused():
                    return None
                trial, params, method = _next_trial(study, observed)
                status("bayesian_trials", f"正在运行第 {number} / {total} 组的两个历史开发窗口。")
                if params == baseline:
                    row = state["incumbent"]
                else:
                    dev = _development(archive, tapes, params, run_id, market_evidence)
                    row = {"number": number, "params": params, "method": method,
                           "objective": _objective(dev), "development": dev}
                study.tell(trial, row["objective"])
                observed.add(_key(params))
                state["trials"].append(row)
                completed = number
                pilot = number == identity["pilot_trials"] and not state["pilot_paused"]
                if pilot:
                    state["pilot_paused"] = True
                write_json(journal_path, state)
                if paused(pilot=pilot):
                    return None
            del tapes

        selected = max([state["incumbent"], *state["trials"]], key=_rank)
        if state["selected"] is None:
            state["selected"] = selected
            write_json(journal_path, state)
        elif state["selected"] != selected:
            raise ValueError("已锁定的开发最优参数与试验日志不一致。")
        if paused():
            return None
        status("historical_confirmation", "开发最优参数已锁定，正在复核基线和历史诊断窗口。")
        policies = {"incumbent": state["incumbent"]}
        if selected["params"] != baseline:
            policies["selected"] = selected
        records = state["settled"]
        for periods in (DEVELOPMENT, CONFIRMATION):
            tapes = _tapes(archive, periods)
            for label, row in policies.items():
                for period in periods:
                    for cost in COSTS:
                        if paused():
                            return None
                        name = f"{label}/{period}/{cost}"
                        ledger = root / "backtests" / name
                        if name in records:
                            if any(expert_replay._sha(ledger / file) != digest
                                   for file, digest in records[name]["ledgers_sha256"].items()):
                                raise ValueError("暂存的已验证账本与封存指纹不一致。")
                            continue
                        status("historical_confirmation", f"正在核对 {period} 的{('生产基线' if label == 'incumbent' else '开发最优')}及{('常规成本' if cost == 'normal' else '双倍成本')}账本。")
                        metrics = _simulate(archive, tapes[period], period, row["params"], cost, run_id, market_evidence, ledger)
                        if period in DEVELOPMENT and cost == "double":
                            expected = row["development"][cost]["folds"][period]
                            if any(metrics[key] != value for key, value in expected.items()):
                                raise ValueError("最终开发窗口复核与已封存试验不一致。")
                        records[name] = metrics | {"ledger_path": ledger.relative_to(root).as_posix()}
                        write_json(journal_path, state)
            del tapes

        def summary(label: str, row: dict) -> dict:
            return row | {"development": _settlement(records, label, DEVELOPMENT),
                          "historical_confirmation": _settlement(records, label, CONFIRMATION)}

        baseline_report = summary("incumbent", state["incumbent"])
        selected_report = summary("selected", selected) if "selected" in policies else baseline_report
        report = {
            "schema_version": 1, "run": state["run"], "source_run_id": identity["source_run_id"], "arm": ARM,
            "search_identity": identity, "search_space": identity["search_space"], "study_status": "historical_research_only",
            "development_folds": list(DEVELOPMENT), "confirmation_folds": list(CONFIRMATION),
            "baseline": baseline_report, "selected": selected_report, "trials": state["trials"],
            "completed_trials": completed, "total_trials": total,
            "tpe_guided_trials": sum(row["method"] == "tpe" for row in state["trials"]),
            "production_eligible": False, "production_block_reasons": BLOCK_REASONS, "causal_inner": None,
            "metrics_basis": {
                "objective": "median_development_double_cost_excess_return",
                "tie_breaks": ["worst_drawdown", "mean_daily_turnover", "trial_number"],
                "excess_precision": 8, "historical_confirmation_disclosed": True,
                "accounting": "independent_fold_accounts_close_signal_next_open_verified_ledger",
                "fixed_parameters": {key: value for key, value in asdict(archive.strategy).items() if key not in SEARCH_SPACE},
            },
        }
        write_json(report_path, report)
        status("complete", "历史开发试验与诊断结果已封存。", "completed")
        return report_path
    except Exception as error:
        status("failed", str(error), "failed", error=str(error))
        raise
