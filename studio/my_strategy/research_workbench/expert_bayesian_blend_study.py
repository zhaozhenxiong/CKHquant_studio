"""Search fixed hybrid rank weights on the incumbent portfolio's frozen history."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.paths import artifact_run_dir
from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant import market_evidence

from . import expert_bayesian_study as portfolio
from . import expert_blend_policy, expert_decision_evidence
from .expert_blend_policy import BASELINE_KNN_WEIGHT_PCT, BLEND_WEIGHT, BLEND_WEIGHT_DEFAULT_TRIALS, BLEND_WEIGHT_RANGE, BlendPolicy


REPORT = portfolio.REPORT
JOURNAL = portfolio.JOURNAL
PAUSE = portfolio.PAUSE
SEARCH_SPACE = {"knn_weight_pct": BLEND_WEIGHT_RANGE}
BASELINE = {"knn_weight_pct": BASELINE_KNN_WEIGHT_PCT}
CONTROLS = (BASELINE_KNN_WEIGHT_PCT, 50, 70, 45, 80, 55)
LEDGERS = ("daily", "orders", "trades", "positions", "selection_candidates")
METRICS = (*portfolio.METRICS, "eligible_stock_days", "finite_score_stock_days")
BLOCK_REASONS = [*portfolio.BLOCK_REASONS, "混合权重候选需要单独核验正式盘后推理和 60 个独立前瞻交易日。"]


@dataclass(frozen=True)
class RankedTape:
    tape: portfolio.Tape
    ranks: pd.DataFrame
    coverage: dict[str, int]


def _source(spec: dict) -> portfolio.Archive:
    if spec.get("search_kind") != BLEND_WEIGHT:
        raise ValueError("混合权重试验需要 blend_weight 口径。")
    trials = spec.get("trials", BLEND_WEIGHT_DEFAULT_TRIALS)
    if type(trials) is not int or not 1 <= trials <= len(BLEND_WEIGHT_RANGE):
        raise ValueError(f"混合权重试验次数须为 1 至 {len(BLEND_WEIGHT_RANGE)}。")
    native_evidence = portfolio.execution.execution_evidence_identity()
    archive = portfolio._source({**spec, "trials": trials}, evidence_verifier=_equivalent_evidence)
    reference = {}
    for period, path in archive.predictions.items():
        period_root = path.parent
        for cost in portfolio.COSTS:
            reference[f"{period}/{cost}"] = {
                name: portfolio.expert_replay._sha(_baseline_file(period_root, cost, name)) for name in LEDGERS
            }
    production = spec.get("production_baseline")
    if production is not None and (not isinstance(production, dict)
            or set(production) != {"model_id", "status", "manifest_sha256"}
            or any(not isinstance(value, str) or not value for value in production.values())):
        raise ValueError("混合权重试验的现行生产版本证据不完整。")
    identity = {
        **archive.identity, "search_kind": BLEND_WEIGHT, "optimizer_schema": "hybrid_weight_search_v1",
        "search_space": {name: list(values) for name, values in SEARCH_SPACE.items()},
        "blend_policy": BlendPolicy().identity(), "seed_controls": list(CONTROLS[:trials]), "sensitivity_step": 5,
        "baseline_ledger_sha256": reference,
        "execution_evidence_native": native_evidence,
        "execution_evidence_resolution": ("exact" if archive.identity["execution_evidence"] == native_evidence
                                          else "lossless_lf_crlf_projection"),
        "code_sha256": {**archive.identity["code_sha256"],
                        Path(__file__).name: portfolio.expert_replay._sha(Path(__file__)),
                        Path(expert_blend_policy.__file__).name: portfolio.expert_replay._sha(Path(expert_blend_policy.__file__))},
    }
    if production is not None:
        identity["production_baseline"] = production
    return replace(archive, identity=identity)


def _equivalent_evidence(archived: dict | None, live: dict) -> dict:
    paths = (Path(market_evidence.__file__), market_evidence.CATALOG)
    names = {path.name for path in paths}
    if set(archived or {}) != names or set(live) != names:
        raise ValueError("冻结执行证据的文件清单不一致。")
    for path in paths:
        content = path.read_bytes()
        lf = content.replace(b"\r\n", b"\n")
        candidates = {sha256(value).hexdigest() for value in (lf, lf.replace(b"\n", b"\r\n"))}
        if (b"\r" in lf or sha256(content).hexdigest() != live[path.name]
                or archived[path.name] not in candidates):
            raise ValueError(f"冻结执行证据 {path.name} 与当前内容不一致。")
    return archived


def search_identity(spec: dict) -> dict:
    """Fingerprint the accessible frozen scores, strategy, and baseline ledgers."""
    return _source(spec).identity


def _baseline_file(root: Path, cost: str, name: str) -> Path:
    return portfolio.expert_replay._file(root, f"{portfolio.ARM}_{cost}_{name}.parquet")


def _rank_tape(tape: portfolio.Tape, frozen: pd.DataFrame) -> RankedTape:
    frozen["date"] = pd.to_datetime(frozen["date"])
    ranks = tape.frame[portfolio.KEYS].join(frozen.set_index(portfolio.KEYS), on=portfolio.KEYS, validate="one_to_one")
    knn, multi = ranks["knn_rank"], ranks["multimodal_rank"]
    baseline = BlendPolicy().score(knn, multi)
    if not np.array_equal(baseline.to_numpy(), tape.scores.to_numpy(), equal_nan=True):
        raise ValueError("60/40 基线无法逐值复现归档股票日评分。")
    valid = baseline.notna()
    both = valid & multi.between(0, 1, inclusive="right")
    return RankedTape(tape, ranks, {"sessions": len(tape.sessions), "eligible_stock_days": len(frozen),
                                    "both_valid": int(both.sum()), "knn_fallback": int((valid & ~both).sum()),
                                    "abstained": len(frozen) - int(valid.sum())})


def _tapes(archive: portfolio.Archive, periods: tuple[str, ...]) -> dict[str, RankedTape]:
    columns = [*portfolio.KEYS, "knn_rank", "multimodal_rank"]
    return {period: _rank_tape(tape, pd.read_parquet(archive.predictions[period], columns=columns))
            for period, tape in portfolio._tapes(archive, periods).items()}


def _compare_archived_ledger(archive: portfolio.Archive, period: str, cost: str, result: dict) -> dict:
    summary = {}
    for name in LEDGERS:
        path = _baseline_file(archive.predictions[period].parent, cost, name)
        if portfolio.expert_replay._sha(path) != archive.identity["baseline_ledger_sha256"][f"{period}/{cost}"][name]:
            raise ValueError(f"60/40 归档账本 {period}/{cost}/{name} 在运行期间变化。")
        expected = pd.read_parquet(path).drop(columns="run_id")
        actual = result[name].drop(columns="run_id").loc[:, expected.columns].reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False, atol=1e-10, rtol=1e-12)
        except AssertionError as error:
            raise ValueError(f"60/40 基线账本 {period}/{cost}/{name} 与冻结回测不一致。") from error
        summary[name] = len(expected)
    return summary


def _closing_exposure(positions: pd.DataFrame, equity: pd.Series, by: str) -> float:
    amounts = positions.groupby(["date", by], dropna=False)["market_value"].sum()
    weights = amounts.div(equity, level="date")
    if not np.isfinite(weights).all():
        raise ValueError("收盘持仓暴露缺少相同交易日的权益。")
    return float(weights.max()) if len(weights) else 0.0


def _evaluate(archive, ranked, period, params, cost, run_id, market_evidence, ledger: Path | None = None) -> dict:
    tape = ranked.tape
    weight = params["knn_weight_pct"]
    scores = tape.scores if params == BASELINE else BlendPolicy(weight).score(ranked.ranks["knn_rank"], ranked.ranks["multimodal_rank"])
    cash = archive.config["initial_cash"]
    result = portfolio.execution.simulate(
        tape.frame, scores, tape.sessions, tape.benchmark, run_id=run_id,
        cost_multiplier=portfolio.COSTS[cost], initial_cash=cash, strategy=archive.strategy,
        market_status=tape.market_status, roster=tape.roster, market_evidence=market_evidence,
        base_cost_model=archive.cost,
    )
    verification = portfolio._verify_ledger(result, tape.sessions, initial_cash=cash)
    decision = expert_decision_evidence.reconcile(result)
    metrics = {name: result["metrics"][name] for name in METRICS}
    if any(not isfinite(metrics[key]) for key in ("total_return", "benchmark_return", "max_drawdown", "mean_daily_turnover")):
        raise ValueError(f"{period} 的组合收益、基准或风险指标无法核验。")
    equity = result["daily"].set_index("date")["equity"]
    metrics.update(sessions=len(tape.sessions), verification=verification, decision_verification=decision,
                   max_single_closing_exposure=_closing_exposure(result["positions"], equity, "stock"),
                   max_industry_closing_exposure=_closing_exposure(result["positions"], equity, "industry"))
    if params == BASELINE:
        portfolio._baseline_matches(archive, period, cost, metrics)
        metrics["baseline_parity"] = _compare_archived_ledger(archive, period, cost, result)
    if ledger is not None:
        ledger.mkdir(parents=True, exist_ok=True)
        for name in (*LEDGERS, *expert_decision_evidence.TABLES):
            portfolio._write_table(ledger / f"{name}.parquet", result[name])
        metrics["ledgers_sha256"] = {path.name: portfolio.expert_replay._sha(path) for path in sorted(ledger.glob("*.parquet"))}
    return metrics


def _trial_row(archive, tapes, number, weight, method, run_id, market_evidence) -> dict:
    params = {"knn_weight_pct": weight}
    folds = {period: _evaluate(archive, tapes[period], period, params, "double", run_id, market_evidence)
             for period in portfolio.DEVELOPMENT}
    development = {"double": {"folds": folds, "aggregate": portfolio._aggregate(folds)}}
    return {"number": number, "params": params, "method": method, "objective": portfolio._objective(development),
            "development": development}


def _next_trial(study, observed: set[int], control_count: int):
    from optuna.trial import TrialState

    method = "incumbent" if not observed else "control" if len(observed) < control_count else "tpe"
    low, high = BLEND_WEIGHT_RANGE[0], BLEND_WEIGHT_RANGE[-1]
    for _ in range(128):
        trial = study.ask()
        weight = trial.suggest_int("knn_weight_pct", low, high)
        if weight not in observed:
            return trial, weight, method
        study.tell(trial, state=TrialState.PRUNED)
    weight = next(value for value in BLEND_WEIGHT_RANGE if value not in observed)
    study.enqueue_trial({"knn_weight_pct": weight})
    trial = study.ask()
    trial.suggest_int("knn_weight_pct", low, high)
    return trial, weight, "unused_grid_point"


def _summary(records, label, row):
    return {**row, "development": portfolio._settlement(records, label, portfolio.DEVELOPMENT),
            "historical_confirmation": portfolio._settlement(records, label, portfolio.CONFIRMATION)}


def run(*, run_id: str, spec: dict) -> Path | None:
    """Run or resume historical rank-weight research under the incumbent execution policy."""
    import optuna

    if not isinstance(run_id, str) or not portfolio.latent_api.ID.fullmatch(run_id):
        raise ValueError("无效的贝叶斯任务运行号。")
    root = artifact_run_dir(run_id)
    journal = root / JOURNAL
    path = root / REPORT
    completed, total, state = 0, 1, {}

    def status(phase, message, value="running"):
        lead = state.get("selected") or max(state.get("trials", ()), key=portfolio._rank, default=None)
        portfolio.write_json(root / "status.json", {
            "run_id": run_id, "status": value, "phase": phase, "message": message,
            "progress": {"completed": completed, "total": total},
            "leader": {key: lead[key] for key in ("number", "params")} if lead else None,
        })

    def paused(pilot=False):
        if pilot or (root / PAUSE).is_file():
            status("paused", "第一阶段试验已封存。" if pilot else "已保存试验结果，可继续原任务。", "paused")
            return True
        return False

    try:
        status("verify_inputs", "正在核验冻结的日截面排名、组合规则和原始账本。")
        archive = _source(spec)
        identity = archive.identity
        total = identity["trials"]
        if spec.get("input_identity", identity) != identity:
            raise ValueError("贝叶斯试验提交后，冻结输入或本地执行口径已发生变化。")
        if journal.is_file():
            state = portfolio.latent_api._read(journal)
            if state.get("search_identity") != identity or state.get("run", {}).get("run_id") != run_id:
                raise ValueError("暂存试验与当前运行身份、源数据或搜索范围不一致。")
        else:
            context = create_run_context(task=portfolio.TASK, as_of_date=identity["score_tapes"][portfolio.CONFIRMATION[-1]]["end"],
                                         config=identity, data_version=stable_hash(identity["source_inputs"]), seed=identity["seed"], run_id=run_id)
            state = {"run": context.to_dict(), "search_identity": identity, "trials": [], "settled": {},
                     "selected": None, "pilot_paused": False, "sensitivity": [], "coverage": {}}
            portfolio.write_json(journal, state)
        completed = len(state["trials"])
        if paused():
            return None
        if path.is_file():
            if completed != total or portfolio.latent_api._read(path).get("search_identity") != identity:
                raise ValueError("已封存的贝叶斯报告与试验日志不一致。")
            status("complete", "历史权重试验已封存。", "completed")
            return path

        market_evidence = portfolio.load_market_evidence()
        if completed < total:
            status("baseline", "正在加载开发窗口并复算 60/40 生产对照。")
            tapes = _tapes(archive, portfolio.DEVELOPMENT)
            controls = identity["seed_controls"]
            sampler = optuna.samplers.TPESampler(seed=identity["seed"], n_startup_trials=len(controls))
            study = optuna.create_study(direction="maximize", sampler=sampler)
            for weight in controls:
                study.enqueue_trial({"knn_weight_pct": weight})
            observed = set()
            for saved in state["trials"]:
                trial, weight, _ = _next_trial(study, observed, len(controls))
                if weight != saved["params"]["knn_weight_pct"] or portfolio._objective(saved["development"]) != saved["objective"]:
                    raise ValueError("暂存试验的参数顺序或目标值无法复现。")
                study.tell(trial, saved["objective"])
                observed.add(weight)
            for number in range(completed + 1, total + 1):
                if paused():
                    return None
                trial, weight, method = _next_trial(study, observed, len(controls))
                status("baseline" if number == 1 else "bayesian_trials",
                       f"正在运行第 {number}／{total} 组，KNN {weight}%＋多模态 {100 - weight}%。")
                row = _trial_row(archive, tapes, number, weight, method, run_id, market_evidence)
                study.tell(trial, row["objective"])
                observed.add(weight)
                state["trials"].append(row)
                completed = number
                pilot = number == identity["pilot_trials"] and not state["pilot_paused"]
                if pilot:
                    state["pilot_paused"] = True
                portfolio.write_json(journal, state)
                if paused(pilot):
                    return None
            del tapes

        baseline = state["trials"][0]
        selected = max(state["trials"], key=portfolio._rank)
        if baseline["params"] != BASELINE or len(state["trials"]) != total:
            raise ValueError("60/40 基线或试验预算记录不完整。")
        if state["selected"] is None:
            state["selected"] = selected
            portfolio.write_json(journal, state)
        elif state["selected"] != selected:
            raise ValueError("已锁定的开发最优配比与试验日志不一致。")

        policies = {"incumbent": baseline}
        if selected != baseline:
            policies["selected"] = selected
        records = state["settled"]
        for periods in (portfolio.DEVELOPMENT, portfolio.CONFIRMATION):
            if paused():
                return None
            status("historical_confirmation", "开发最优配比已锁定，正在核对常规与双倍成本账本。")
            tapes = _tapes(archive, periods)
            state["coverage"].update({period: tape.coverage for period, tape in tapes.items()})
            if periods == portfolio.DEVELOPMENT and not state["sensitivity"]:
                center = selected["params"]["knn_weight_pct"]
                previous = {row["params"]["knn_weight_pct"]: row for row in state["trials"]}
                for weight in (center - 5, center + 5):
                    if weight in BLEND_WEIGHT_RANGE:
                        if paused():
                            return None
                        state["sensitivity"].append(previous.get(weight) or _trial_row(
                            archive, tapes, None, weight, "disclosed_sensitivity", run_id, market_evidence))
                portfolio.write_json(journal, state)
            for label, row in policies.items():
                for period in periods:
                    for cost in portfolio.COSTS:
                        if paused():
                            return None
                        name = f"{label}/{period}/{cost}"
                        ledger = root / "backtests" / name
                        if name in records:
                            if any(portfolio.expert_replay._sha(ledger / file) != digest
                                   for file, digest in records[name]["ledgers_sha256"].items()):
                                raise ValueError("暂存的已验证账本与封存指纹不一致。")
                            continue
                        metrics = _evaluate(archive, tapes[period], period, row["params"], cost, run_id, market_evidence, ledger)
                        if period in portfolio.DEVELOPMENT and cost == "double":
                            expected = row["development"][cost]["folds"][period]
                            if any(metrics[key] != value for key, value in expected.items()):
                                raise ValueError("双倍成本开发窗口的最终账本与已封存试验不一致。")
                        records[name] = {**metrics, "ledger_path": ledger.relative_to(root).as_posix()}
                        portfolio.write_json(journal, state)
            del tapes

        baseline_report = _summary(records, "incumbent", baseline)
        chosen = _summary(records, "selected", selected) if "selected" in policies else baseline_report
        report = {
            "schema_version": 1, "search_kind": BLEND_WEIGHT, "run": state["run"], "source_run_id": identity["source_run_id"],
            "arm": portfolio.ARM, "search_identity": identity, "search_space": identity["search_space"],
            "study_status": "historical_research_only", "development_folds": list(portfolio.DEVELOPMENT),
            "confirmation_folds": list(portfolio.CONFIRMATION), "baseline": baseline_report, "selected": chosen,
            "trials": state["trials"], "completed_trials": completed, "total_trials": total,
            "tpe_guided_trials": sum(row["method"] == "tpe" for row in state["trials"]),
            "coverage": state["coverage"], "sensitivity": state["sensitivity"],
            "production_eligible": False, "production_block_reasons": BLOCK_REASONS, "causal_inner": None,
            "metrics_basis": {"objective": "median_development_double_cost_excess_return",
                              "tie_breaks": ["worst_drawdown", "mean_daily_turnover", "trial_number"],
                              "excess_precision": 8, "historical_confirmation_disclosed": True,
                              "accounting": "independent_fold_accounts_close_signal_next_open_verified_ledger",
                              "fixed_parameters": asdict(archive.strategy)},
        }
        portfolio.write_json(path, report)
        status("complete", "历史权重试验及双成本诊断结果已封存。", "completed")
        return path
    except Exception as error:
        status("failed", str(error), "failed")
        raise
