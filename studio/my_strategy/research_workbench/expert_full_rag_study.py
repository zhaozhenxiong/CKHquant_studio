"""Tune three-leg full-pool Expert policies on dated, sealed score archives."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from importlib.metadata import version
from itertools import product
from math import isfinite, prod
from pathlib import Path

import numpy as np
import pandas as pd
from pyarrow.parquet import read_schema

from my_strategy.core.paths import artifact_run_dir
from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant import execution
from my_strategy.latent_quant.market_evidence import load_market_evidence
from my_strategy.latent_quant.runner import COSTS, _verify_ledger

from . import expert_bayesian_study as portfolio, expert_decision_evidence, expert_full_rag_panel as panel
from . import expert_replay, expert_research, latent_api
from .evidence_build import _lock
from .rag_expert_fusion import PORTFOLIO as BASE_PORTFOLIO
from .runner import _write_table, write_json

SCHEMA = "khquant_expert_full_rag_study_v1"
TASK = "expert-full-rag-study"
REPORT = portfolio.REPORT
JOURNAL = portfolio.JOURNAL
PAUSE = portfolio.PAUSE
SELECTION = "config/rag_holdout_selection.json"
ARM = portfolio.ARM
DEVELOPMENT = ("oos_1", "oos_2")
HOLDOUT = "oos_3"
MODES = {"portfolio", "blend_weight", "joint"}
KEYS = portfolio.KEYS
PARAMS = tuple(portfolio.SEARCH_SPACE)
BASE_BLEND = {"knn_weight_pct": 68, "rag_weight_pct": 0}
DEFAULT_BLEND = {"knn_weight_pct": 68, "rag_weight_pct": 10}
LEGACY_DEFAULT_BLEND = {"knn_weight_pct": 61, "rag_weight_pct": 10}
EXPERT_MIX = "fixed_68_32"
PORTFOLIO_BASELINE = {name: getattr(BASE_PORTFOLIO, name) for name in PARAMS}
BASELINE = BASE_BLEND | PORTFOLIO_BASELINE
RAG_WEIGHTS = (5, 10, 15, 20, 25, 30)
BLENDS = tuple(f"68:{rag}" for rag in range(5, 31))
LEGACY_BLENDS = tuple(f"{knn}:{rag}" for rag in RAG_WEIGHTS
               for knn in range(40, 86) if knn + rag <= 100)


def _source(spec: dict) -> tuple[dict, Path, dict, dict]:
    source_id, panel_id = spec.get("source_run_id"), spec.get("rag_panel_run_id")
    kind, trials, seed = spec.get("search_kind"), spec.get("trials", 8), spec.get("seed", 42)
    if (any(not isinstance(value, str) or not latent_api.ID.fullmatch(value) for value in (source_id, panel_id))
            or kind not in MODES or type(trials) is not int or not 1 <= trials <= 120
            or type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError("全量 RAG 优化需要训练与评分归档、搜索方式和有效的试验数、种子。")
    root, report, config, scope = panel.source_scope(source_id)
    snapshot = panel.metadata(panel_id)
    if any(snapshot.get(key) != value for key, value in scope.items()):
        raise ValueError("RAG 分数与指定训练版本或样本外区间不一致。")
    pins = latent_api._read(expert_replay._file(root, expert_research.PREDICTION_EVIDENCE))
    files = pins.get("files", {})
    key = config.get("prediction_key")
    if (not key or key != report.get("prediction_key") or key != pins.get("prediction_key")
            or stable_hash(files) != report.get("prediction_evidence_sha256")):
        raise ValueError("训练预测清单与冻结报告不一致。")
    windows = {}
    for fold in report["folds"]:
        name = fold["period"]
        if name not in (*DEVELOPMENT, HOLDOUT):
            continue
        relative = f"backtests/{name}/{ARM}_predictions.parquet"
        ref = files.get(relative) or {}
        if not ref.get("sha256") or not ref.get("size_bytes"):
            raise ValueError(f"{name} 缺少冻结预测文件的校验记录。")
        if not set(COSTS).issubset(fold["arms"][ARM]["execution"]):
            raise ValueError(f"{name} 缺少可核验的训练执行费用记录。")
        windows[name] = {**scope["windows"][name], "sessions": fold["evaluation_sessions"],
                         "fit_end": expert_replay._fit_end(fold), "path": relative, **ref}
    expense = config["expense_model"]
    if (report.get("portfolio") != config["portfolio"] or config["cost_multipliers"] != COSTS
            or config["portfolio"]["selection_mode"] != "cross_sectional_rank"
            or not isfinite(config["initial_cash"]) or config["initial_cash"] <= 0
            or set(expense) != set(asdict(execution.StudyCostModel()))
            or any(type(value) not in (int, float) or not isfinite(value) or value < 0 for value in expense.values())):
        raise ValueError("冻结训练组合、资金或费用参数无效。")
    cost = execution.StudyCostModel(**expense)
    if any(report["execution_costs"][name] != asdict(execution.scaled_study_cost(multiplier, cost))
           for name, multiplier in COSTS.items()):
        raise ValueError("冻结归档的常规与双倍费用无法复算。")
    pinned = spec.get("input_identity") or {}
    legacy = bool(pinned) and "expert_mix" not in pinned
    fixed, fixed_run_id = _fixed_blend(spec, snapshot, legacy=legacy)
    space = {"blend": LEGACY_BLENDS if legacy else BLENDS} if kind in {"blend_weight", "joint"} else {}
    if kind != "blend_weight":
        from .expert_bayesian_joint_study import position_cap_space

        limits, grid = position_cap_space(spec.get("position_caps"))
        space.update({key: grid[key] for key in PARAMS})
    else:
        limits = None
    if trials > prod(map(len, space.values())):
        raise ValueError("试验数量超过所选参数范围中的独立组合数。")
    workbench = Path(__file__).parent
    broker = workbench.parent / "execution"
    codes = (Path(__file__), Path(execution.__file__), Path(panel.__file__), broker / "broker.py",
             broker / "ledger.py", broker / "cost_model.py")
    identity = {
        "schema": SCHEMA, "source_run_id": source_id, "source_sha256": scope["source_sha256"],
        "source_config_sha256": expert_replay._sha(expert_replay._file(root, "config/study.json")),
        "rag_panel_run_id": panel_id, "scores_sha256": snapshot["scores_sha256"],
        "rag_index_revision": snapshot["index_revision"], "source_files": snapshot["source_files"],
        "scope": scope["scope"], "mode": scope["mode"], "windows": windows,
        "search_kind": kind, "trials": trials, "seed": seed,
        "search_space": {name: list(values) for name, values in space.items()},
        "position_caps": limits, "fixed_blend": fixed, "blend_study_run_id": fixed_run_id,
        "initial_cash": config["initial_cash"], "expense_model": expense, "cost_multipliers": COSTS,
        "comparison_portfolio": asdict(BASE_PORTFOLIO), "comparison_blend": BASE_BLEND,
        "execution_evidence": execution.execution_evidence_identity(),
        "code_sha256": {path.name: expert_replay._sha(path) for path in codes},
        "sampler": {"name": "optuna_tpe", "version": version("optuna"),
                    "startup_trials": portfolio.STARTUP_TRIALS},
    }
    if not legacy:
        identity["expert_mix"] = EXPERT_MIX
    return identity, root, report, config


def _fixed_blend(spec: dict, snapshot: dict, *, legacy: bool = False) -> tuple[dict, str | None]:
    source = spec.get("blend_study_run_id")
    fixed = spec.get("fixed_blend")
    if source or fixed is not None:
        if spec["search_kind"] != "portfolio" or (source and fixed is not None):
            raise ValueError("组合优化只接受一组固定权重或一个权重优化归档。")
    if source:
        study = latent_api._run_folder(source)
        selection = latent_api._read(expert_replay._file(study, SELECTION))
        if (selection.get("schema") != SCHEMA or selection.get("run_id") != source
                or selection.get("search_kind") != "blend_weight"
                or selection.get("rag_panel_run_id") != snapshot["run_id"]
                or selection.get("scores_sha256") != snapshot["scores_sha256"]
                or selection.get("source_run_id") != snapshot["source_run_id"]):
            raise ValueError("固定混合权重需要选择同一训练与 RAG 分数的权重优化归档。")
        params = selection["selected"]["params"]
        fixed = {name: params[name] for name in BASE_BLEND}
        if not legacy:
            fixed["knn_weight_pct"] = DEFAULT_BLEND["knn_weight_pct"]
    if fixed is None:
        fixed = LEGACY_DEFAULT_BLEND if legacy else DEFAULT_BLEND
    if (not isinstance(fixed, dict) or fixed.keys() != BASE_BLEND.keys()
            or any(type(value) is not int or value <= 0 for value in fixed.values())
            or (legacy and sum(fixed.values()) > 100)
            or (not legacy and (fixed["knn_weight_pct"] != 68 or fixed["rag_weight_pct"] > 100))):
        raise ValueError("固定权重需要正的 KNN、RAG 整数百分比，且合计不得超过 100。")
    return fixed, source


def search_identity(spec: dict) -> dict:
    """Fingerprint inputs without reading any holdout trading outcome."""
    return _source(spec)[0]


def resume_identity(run_id: str, spec: dict) -> dict:
    return search_identity(spec)


@dataclass(frozen=True)
class Tape:
    frame: pd.DataFrame
    scores: pd.DataFrame
    rag: pd.DataFrame
    sessions: pd.DatetimeIndex
    benchmark: pd.Series
    regime: pd.Series
    status: pd.DataFrame
    roster: pd.DataFrame


class Replay:
    def __init__(self, identity: dict, root: Path, report: dict, config: dict, rag: pd.DataFrame, run_id: str):
        self.identity, self.root, self.rag, self.run_id = identity, root, rag, run_id
        self.files, hashes = expert_replay._data_files(root, config)
        if hashes != identity["source_files"]:
            raise ValueError("行情、名录、市场状态或基准与 RAG 的封存来源不同。")
        self.benchmark = pd.read_parquet(self.files["benchmark.parquet"]).set_index("date")
        self.benchmark.index = pd.DatetimeIndex(self.benchmark.index)
        if not self.benchmark.index.is_unique or not self.benchmark.index.is_monotonic_increasing:
            raise ValueError("研究交易日历必须有序且唯一。")
        self.cost = execution.StudyCostModel(**identity["expense_model"])
        self.cash = identity["initial_cash"]
        self.evidence = load_market_evidence()
        if identity["execution_evidence"] != execution.execution_evidence_identity():
            raise ValueError("交易时点证据在验证期间发生变化。")
        full_scope = {"frozen_roster_window": {
            "start": report["input_coverage"]["first_session"][:10],
            "end": report["input_coverage"]["frozen_window"]["end"][:10],
            "stocks_sha256": stable_hash(sorted(report["input_coverage"]["stocks"])),
        }} if report.get("input_coverage", {}).get("frozen_window") else {}
        inputs = expert_replay.Inputs(full_scope, self.files, (), config, BASE_PORTFOLIO, self.cost, COSTS["double"])
        self.roster = expert_replay._roster(inputs)
        self.features = config.get("features") or {}
        self.mode = identity["mode"]
        self.tapes = lru_cache(maxsize=3)(self._tape)
        self.scores = lru_cache(maxsize=6)(self._scores)

    def _tape(self, period: str) -> Tape:
        window = self.identity["windows"][period]
        first, last = (pd.Timestamp(window[key]) for key in ("start", "end"))
        bench = self.benchmark.loc[first:last]
        dates = bench.index
        if (len(dates) != window["sessions"] or len(dates) < 2 or dates[0] != first or dates[-1] != last
                or not np.isfinite(bench["daily_return"]).all()):
            raise ValueError(f"{period} 的交易日历或基准收益与归档不一致。")
        filters = [("date", ">=", first), ("date", "<=", last)]
        path = self.files["panel.parquet"]
        columns = [name for name in execution._EXECUTION_COLUMNS if name in read_schema(path).names]
        frame = pd.read_parquet(path, columns=columns, filters=filters)
        frame["date"] = pd.to_datetime(frame["date"], errors="raise")
        eligible, _ = expert_research._sequence_eligibility(frame, self.features)
        if not frame["stock"].isin(self.roster.index).all() or frame.duplicated(KEYS).any():
            raise ValueError("报价面板超出冻结名录或存在重复股票日。")
        score_path = expert_replay._file(self.root, window["path"])
        if score_path.stat().st_size != window["size_bytes"] or expert_replay._sha(score_path) != window["sha256"]:
            raise ValueError(f"{period} 的训练分数指纹异常。")
        extra = ["supertrend_eligible", "fallback_reason"] if self.mode == "supertrend" else []
        raw_scores = pd.read_parquet(score_path, columns=[*portfolio.SCORE_COLUMNS, *extra])
        raw_scores["date"] = pd.to_datetime(raw_scores["date"], errors="raise")
        portfolio._check_scores(frame, eligible, raw_scores, dates)
        if extra:
            excluded = raw_scores["fallback_reason"].eq("supertrend_excluded")
            if (not excluded.eq(~raw_scores["supertrend_eligible"].eq(True)).all()
                    or raw_scores.loc[excluded, ["knn_rank", "multimodal_rank", "score"]].notna().any(axis=None)):
                raise ValueError("SuperTrend 封存分数为非上行股票日提供了决策分。")
        scores = frame[KEYS].join(raw_scores.set_index(KEYS)[["knn_rank", "multimodal_rank"]],
                                  on=KEYS, validate="one_to_one")
        rag = self.rag.loc[self.rag["date"].isin(dates), [*KEYS, "rag_q50"]]
        signal_keys = pd.MultiIndex.from_frame(frame.loc[frame["signal_eligible"].eq(True), KEYS])
        provided = pd.MultiIndex.from_frame(rag[KEYS])
        if len(provided) != len(signal_keys) or not provided.isin(signal_keys).all():
            raise ValueError("RAG 面板与冻结交易候选股票日不一致。")
        status = pd.read_parquet(self.files["market_status.parquet"], filters=filters)
        if status.duplicated(KEYS).any():
            raise ValueError("冻结市场状态中存在重复股票日。")
        movement = self.benchmark["close"].astype(float).pct_change(20, fill_method=None).shift()
        regime = pd.Series(np.select([movement > .05, movement < -.05], ["up", "down"], default="sideways"),
                           index=movement.index).where(movement.notna(), "unclassified")
        return Tape(frame, scores, rag, dates, bench["daily_return"], regime.reindex(dates), status, self.roster)

    def _scores(self, period: str, knn: int, rag: int) -> pd.Series:
        tape = self.tapes(period)
        return panel.blend(tape.scores, tape.rag, knn_weight_pct=knn, rag_weight_pct=rag,
                           fixed_expert_mix=self.identity.get("expert_mix") == EXPERT_MIX)

    def coverage(self, period: str) -> dict:
        tape = self.tapes(period)
        available = tape.scores["knn_rank"].between(0, 1, inclusive="right")
        candidates = tape.scores.loc[available, KEYS]
        rag_count = candidates.join(tape.rag.set_index(KEYS), on=KEYS)["rag_q50"].notna().sum()
        return {"candidate_stock_days": len(candidates), "rag_stock_days": int(rag_count),
                "fallback_stock_days": len(candidates) - int(rag_count),
                "eligible_stocks": candidates["stock"].nunique(), "roster_stocks": len(tape.roster)}

    @staticmethod
    def _native_ranks(tape: Tape, record: dict) -> tuple[pd.Series, dict]:
        """Bind the native incumbent to the exact development tape used for the finalist."""
        from . import expert_full_rag_historical_inputs as historical

        tables, proof = historical.load(record, tape.sessions)
        for left, right, label in ((tape.frame, "market", "行情"), (tape.status, "status", "交易状态"),
                                   (tape.scores, "selected", "候选评分")):
            historical._equal(left, tables[right], label, KEYS)
        historical._equal(tape.benchmark.rename_axis("date").reset_index(),
                          tables["benchmark"][["date", "daily_return"]], "基准", ["date"])
        ranks = tape.frame[KEYS].join(tables["baseline"].set_index(KEYS)[["knn_rank", "multimodal_rank"]],
                                     on=KEYS, validate="one_to_one")
        knn = record["incumbent"]["params"]["knn_weight_pct"]
        return panel.blend(ranks, tape.rag, knn_weight_pct=knn, rag_weight_pct=0, fixed_expert_mix=True), proof

    def summary(self, periods: tuple[str, ...], params: dict, cost: str,
                *, archive: tuple[Path, str] | None = None, development_daily: list | None = None,
                native_record: dict | None = None) -> dict:
        if (development_daily is not None or native_record is not None) and periods != DEVELOPMENT:
            raise ValueError("多目标选优和现任同窗比较只能使用两段开发窗口。")
        if native_record is not None:
            prior = native_record["incumbent"]
            if params != prior["params"] or params["rag_weight_pct"] != 0 or cost != "double":
                raise ValueError("原生现任配方或比较成本不符。")
            choice = execution.Strategy(**prior["portfolio"])
        else:
            choice = replace(BASE_PORTFOLIO, **{name: params[name] for name in PARAMS})
        metrics, files = {}, []
        for name in periods:
            tape = self.tapes(name)
            if native_record is not None:
                scores, proof = self._native_ranks(tape, native_record)
            else:
                scores = self.scores(name, params["knn_weight_pct"], params["rag_weight_pct"])
            result = execution.simulate(
                tape.frame, scores, tape.sessions, tape.benchmark, run_id=self.run_id, strategy=choice,
                cost_multiplier=COSTS[cost], initial_cash=self.cash, base_cost_model=self.cost,
                market_status=tape.status, roster=tape.roster, market_evidence=self.evidence,
            )
            row = {key: result["metrics"][key] for key in portfolio.METRICS}
            if any(not isfinite(row[key]) for key in ("total_return", "benchmark_return", "max_drawdown", "mean_daily_turnover")):
                raise ValueError(f"{name} 的收益、基准或风险指标无法核验。")
            row["sessions"] = len(tape.sessions)
            if native_record is not None:
                row["input_evidence"] = proof
            if development_daily is not None:
                daily = result["daily"][["net_return", "benchmark", "turnover"]].copy()
                daily["baseline"] = daily.benchmark.pct_change(fill_method=None).fillna(0)
                daily["regime"] = np.sign(daily.benchmark.pct_change(20, fill_method=None).shift())
                development_daily.append(daily)
            if archive:
                root, arm = archive
                row["verification"] = _verify_ledger(result, tape.sessions, initial_cash=self.cash)
                row["decision_verification"] = expert_decision_evidence.reconcile(result)
                daily = result["daily"].set_index(pd.to_datetime(result["daily"]["date"]))
                row["market_regimes"] = {
                    label: {"sessions": len(group), "net_return": float((1 + group["net_return"]).prod() - 1)}
                    for label, group in daily.groupby(tape.regime)
                }
                folder = root / "backtests" / name / arm / cost
                folder.mkdir(parents=True, exist_ok=True)
                for table in ("daily", "orders", "trades", "positions", "selection_daily", *expert_decision_evidence.TABLES):
                    target = folder / f"{table}.parquet"
                    _write_table(target, result[table])
                    files.append({"path": target.relative_to(root).as_posix(), "sha256": expert_replay._sha(target)})
            metrics[name] = row
        return {"folds": metrics, "aggregate": portfolio._aggregate(metrics), "artifacts": files}


def _params(identity: dict, sampled: dict) -> dict:
    blend = identity["fixed_blend"]
    if "blend" in sampled:
        knn, rag = map(int, sampled["blend"].split(":"))
        blend = {"knn_weight_pct": knn, "rag_weight_pct": rag}
    return PORTFOLIO_BASELINE | {name: sampled[name] for name in PARAMS if name in sampled} | blend


def _next(study, grid: dict, seen: set):
    import optuna

    for _ in range(80):
        trial = study.ask()
        sampled = {name: trial.suggest_categorical(name, values) for name, values in grid.items()}
        if tuple(sampled.values()) not in seen:
            return trial, sampled
        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
    point = next(values for values in product(*grid.values()) if values not in seen)
    study.enqueue_trial(dict(zip(grid, point, strict=True)))
    trial = study.ask()
    return trial, {name: trial.suggest_categorical(name, values) for name, values in grid.items()}


def _objective(summary: dict) -> float:
    return summary["aggregate"]["compounded_return"]


def _comparison(baseline: dict, candidate: dict) -> dict:
    comparisons = {}
    for cost in COSTS:
        before, after = (row["historical_confirmation"][cost]["folds"][HOLDOUT]["total_return"]
                         for row in (baseline, candidate))
        comparisons[cost] = {"baseline_net_return": before, "candidate_net_return": after,
                             "net_return_improvement": after - before,
                             "better_comparable_net_return": after > before}
    return comparisons


def run(*, run_id: str, spec: dict) -> Path | None:
    """Optimize on two dated folds, then replay one frozen winner on the third."""
    if not isinstance(run_id, str) or not latent_api.ID.fullmatch(run_id):
        raise ValueError("全量 RAG 优化运行编号无效。")
    root = artifact_run_dir(run_id)
    with _lock(root / "rag-study.lock"):
        return _run(root, run_id, spec)


def _run(root: Path, run_id: str, spec: dict) -> Path | None:
    import optuna

    journal, report_path = root / JOURNAL, root / REPORT
    state = {}
    total = 1

    def status(phase: str, message: str, value: str = "running") -> None:
        write_json(root / "status.json", {"run_id": run_id, "status": value, "phase": phase,
                                          "message": message, "progress": {"completed": len(state.get("trials", [])),
                                                                             "total": total}})

    def paused() -> bool:
        if not (root / PAUSE).is_file():
            return False
        status("paused", "已保存全量 RAG 试验进度。", "paused")
        return True

    try:
        status("verify_inputs", "正在核对全量 RAG 面板和三段冻结分数。")
        identity, source, source_report, config = _source(spec)
        total = identity["trials"]
        if spec.get("input_identity", identity) != identity:
            raise ValueError("任务提交后的全量 RAG 评分、回测或搜索范围已变化。")
        state = latent_api._read(journal)
        if state and (state.get("identity") != identity or state["run"]["run_id"] != run_id):
            raise ValueError("全量 RAG 暂存结果与当前任务输入不一致。")
        if report_path.is_file():
            saved = latent_api._read(report_path)
            if saved.get("search_identity") != identity or len(state.get("trials", [])) != total:
                raise ValueError("封存的全量研究结果与试验记录不一致。")
            _verify_artifacts(root, saved["artifacts"])
            status("complete", "全量 RAG 开发和留出比较已完成。", "completed")
            return report_path
        if not state:
            ctx = create_run_context(task=TASK, as_of_date=identity["windows"][HOLDOUT]["end"],
                                     config=identity, data_version=stable_hash(identity["source_files"] | {
                                         "rag": identity["scores_sha256"]}), seed=identity["seed"], run_id=run_id)
            state = {"identity": identity, "run": ctx.to_dict(), "trials": [], "settled": {}}
            write_json(journal, state)
        if paused():
            return None
        rag, _ = panel.load(identity["rag_panel_run_id"])
        replay = Replay(identity, source, source_report, config, rag, run_id)
        grid = identity["search_space"]
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(
            seed=identity["seed"], n_startup_trials=portfolio.STARTUP_TRIALS))
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        control = PORTFOLIO_BASELINE | {"blend": "68:10" if identity.get("expert_mix") else "61:10"}
        study.enqueue_trial({name: control[name] if control[name] in values else values[0] for name, values in grid.items()})
        seen = set()
        for row in state["trials"]:
            trial, sampled = _next(study, grid, seen)
            if sampled != row["sampled"] or _objective(row["development"]["double"]) != row["objective"]:
                raise ValueError("全量 RAG 暂存试验的种子或目标分数无法复现。")
            study.tell(trial, row["objective"])
            seen.add(tuple(sampled.values()))
        for number in range(len(state["trials"]) + 1, total + 1):
            if paused():
                return None
            status("bayesian_trials", f"正在开发期回测全量 RAG 第 {number}/{total} 组参数。")
            trial, sampled = _next(study, grid, seen)
            params = _params(identity, sampled)
            dev = replay.summary(DEVELOPMENT, params, "double")
            score = _objective(dev)
            study.tell(trial, score)
            seen.add(tuple(sampled.values()))
            state["trials"].append({"number": number, "sampled": sampled, "params": params, "objective": score,
                                    "development": {"double": dev}})
            write_json(journal, state)
        selected = max(state["trials"], key=lambda row: (row["objective"], -row["number"]))
        sealed = {"schema": SCHEMA, "run_id": run_id, "source_run_id": identity["source_run_id"],
                  "rag_panel_run_id": identity["rag_panel_run_id"], "scores_sha256": identity["scores_sha256"],
                  "search_kind": identity["search_kind"], "identity_sha256": stable_hash(identity),
                  "development_folds": list(DEVELOPMENT), "holdout_fold": HOLDOUT, "selected": selected}
        if (root / SELECTION).is_file():
            if sealed != latent_api._read(root / SELECTION):
                raise ValueError("留出比较开始后不得改变已封存的参数。")
        else:
            write_json(root / SELECTION, sealed)
        results, artifacts = {}, []
        for label, row in (("baseline", {"params": BASELINE}), ("selected", selected)):
            outcomes = dict(row)
            for stage, periods in (("development", DEVELOPMENT), ("historical_confirmation", (HOLDOUT,))):
                outcomes[stage] = {}
                for cost in COSTS:
                    if paused():
                        return None
                    key = f"{label}/{stage}/{cost}"
                    status("historical_confirmation" if stage != "development" else "baseline",
                           f"正在核对同池双策略的{cost}费用收益和成交账本。")
                    if key not in state["settled"]:
                        state["settled"][key] = replay.summary(periods, row["params"], cost, archive=(root, label))
                        write_json(journal, state)
                    settlement = state["settled"][key]
                    _verify_artifacts(root, settlement["artifacts"])
                    artifacts.extend(settlement["artifacts"])
                    outcomes[stage][cost] = settlement
            results[label] = outcomes
        coverage = {name: replay.coverage(name) for name in (*DEVELOPMENT, HOLDOUT)}
        holdout = _comparison(results["baseline"], results["selected"])
        write_json(report_path, {
            "schema": SCHEMA, "run": state["run"], "source_run_id": identity["source_run_id"],
            "rag_panel_run_id": identity["rag_panel_run_id"], "search_kind": identity["search_kind"], "arm": ARM,
            "search_identity": identity, "search_space": grid, "study_status": "full_rag_holdout_ready",
            "trials": state["trials"], "total_trials": total, "completed_trials": total,
            "development_folds": list(DEVELOPMENT), "confirmation_folds": [HOLDOUT],
            "evaluation_window": {key: identity["windows"][HOLDOUT][key] for key in ("start", "end", "sessions")},
            **results, "holdout": holdout, "coverage": coverage, "artifacts": artifacts,
            "selection_sha256": expert_replay._sha(root / SELECTION),
            "metrics_basis": {"objective": "compound_development_double_cost_net_return",
                              "comparison_cost": "double", "holdout_basis": "untuned_for_this_search_oos_3",
                              "historical_replay_opened": False, "independent_forward_evidence": False,
                              "market_regime": "prior_20_session_benchmark_return_with_5pct_boundaries",
                              "execution": "independent_fold_accounts_close_signal_next_open"},
        })
        status("complete", "全量 RAG 开发和留出比较已完成。", "completed")
        return report_path
    except Exception as exc:
        status("failed", str(exc), "failed")
        raise


def _verify_artifacts(root: Path, files: list[dict]) -> None:
    if not files or any(expert_replay._sha(expert_replay._file(root, item["path"])) != item["sha256"] for item in files):
        raise ValueError("全量 RAG 比较账本或成交归档的指纹已改变。")
