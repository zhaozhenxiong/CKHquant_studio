"""Joint Bayesian search of the hybrid decision ranks and portfolio rule."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from importlib.metadata import version
from math import isfinite
from pathlib import Path
import re

import pandas as pd

from my_strategy.core.paths import artifact_run_dir
from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant import execution
from my_strategy.latent_quant.market_evidence import MarketEvidence, load_market_evidence
from my_strategy.latent_quant.runner import COSTS, _verify_ledger
from my_strategy.model_registry import expert_fallback

from . import expert_bayesian_study as portfolio_study
from . import expert_decision_evidence, expert_replay, expert_tail_replay, latent_api
from .expert_blend_policy import BASELINE_KNN_WEIGHT_PCT, BLEND_WEIGHT_RANGE, BlendPolicy
from .runner import _write_table, write_json

JOINT = "joint"
REPORT = portfolio_study.REPORT
JOURNAL = portfolio_study.JOURNAL
PAUSE = portfolio_study.PAUSE
TASK = portfolio_study.TASK
ARM = portfolio_study.ARM
SEARCH_SPACE = {"knn_weight_pct": BLEND_WEIGHT_RANGE, **portfolio_study.SEARCH_SPACE}
DEFAULT_POSITION_CAPS = {
    "max_weight": {"min_pct": 3, "max_pct": 15, "step_pct": 1},
    "max_industry_weight": {"min_pct": 15, "max_pct": 40, "step_pct": 5},
}
DEVELOPMENT = ("oos_1", "oos_2", "oos_3")
CUSTOM_DEVELOPMENT = "custom_development"
RESERVE = "historical_replay"
OBJECTIVE = "compounded_development_double_cost_net_return"
COMPARISON_COST = "double"
_RANKS = ["knn_rank", "multimodal_rank"]
_INPUT_FILES = ("frame", "roster", "status", "benchmark")
_LEDGER_FILES = ("daily", "orders", "trades", "positions")
_STOCK = re.compile(r"[0-9]{6}\.(?:SH|SZ|BJ)")


@dataclass(frozen=True)
class Tape:
    frame: pd.DataFrame
    roster: pd.DataFrame
    status: pd.DataFrame
    sessions: pd.DatetimeIndex
    benchmark: pd.Series


def position_cap_space(value: dict | None) -> tuple[dict, dict]:
    """Normalize percent bounds and build the joint search grid in portfolio weight units."""
    limits = {} if value is None else value
    if not isinstance(limits, dict) or set(limits) - DEFAULT_POSITION_CAPS.keys():
        raise ValueError("仓位搜索只接受单股上限与行业上限。")
    normalized = {}
    space = dict(SEARCH_SPACE)
    for name, default in DEFAULT_POSITION_CAPS.items():
        bounds = limits.get(name, default)
        if (not isinstance(bounds, dict) or bounds.keys() != default.keys()
                or any(type(point) is not int or not 1 <= point <= 100 for point in bounds.values())
                or bounds["min_pct"] > bounds["max_pct"]):
            label = "单股上限" if name == "max_weight" else "行业上限"
            raise ValueError(f"{label}的起点、终点和步长须为 1 至 100 的整数百分点，起点不能大于终点。")
        first, last, step = bounds["min_pct"], bounds["max_pct"], bounds["step_pct"]
        normalized[name] = {"min_pct": first, "max_pct": last, "step_pct": step}
        space[name] = tuple(point / 100 for point in range(first, last + 1, step))
    return normalized, space


def _sealed_search_space(identity: dict) -> dict:
    caps = identity.get("position_caps")
    normalized, grid = position_cap_space(caps)
    if (("position_caps" in identity and caps != normalized)
            or identity.get("search_space") != {name: list(values) for name, values in grid.items()}):
        raise ValueError("封存联合优化的仓位约束与搜索范围不一致。")
    return grid


def _binding(release: dict) -> dict:
    return {name: release[name] for name in ("source_run_id", "release_id", "fallback_manifest_sha256")}


def _policy(release: dict, source: execution.Strategy) -> tuple[dict, dict]:
    portfolio = release.get("portfolio")
    if not isinstance(portfolio, dict) or set(portfolio) != set(asdict(source)):
        raise ValueError("线上版本缺少完整的组合参数。")
    strategy = execution.Strategy(**portfolio)
    fixed = asdict(source)
    changes = {key for key in portfolio if portfolio[key] != fixed[key]}
    if changes - portfolio_study.SEARCH_SPACE.keys():
        raise ValueError("线上版本与冻结来源的固定执行参数不一致。")
    if (type(strategy.top_n) is not int or strategy.top_n < 1
            or type(strategy.rebalance_days) is not int or strategy.rebalance_days < 1
            or any(type(value) not in (int, float) or not 0 < value <= 1
                   for value in (strategy.max_weight, strategy.max_industry_weight))):
        raise ValueError("线上版本的调仓、候选数量或仓位约束无效。")
    blend = release.get("blend_policy")
    weight = blend.get("knn_weight_pct") if isinstance(blend, dict) else BASELINE_KNN_WEIGHT_PCT
    policy = BlendPolicy(weight).identity()
    if blend is not None and blend != policy:
        raise ValueError("线上版本的混合权重策略无法校验。")
    return portfolio, policy


def _params(portfolio: dict, blend: dict) -> dict:
    return {"knn_weight_pct": blend["knn_weight_pct"], **{key: portfolio[key] for key in portfolio_study.SEARCH_SPACE}}


def _window(period: str, sessions: pd.DatetimeIndex) -> dict:
    if len(sessions) < 2:
        raise ValueError(f"{period} 缺少至少两个可核验的交易日。")
    return {"period": period, "start": str(sessions[0].date()), "end": str(sessions[-1].date()),
            "sessions": len(sessions)}


def _requested_scope(spec: dict, base: dict) -> dict:
    start = expert_replay._day(spec.get("start", base["analysis_start"]))
    end = expert_replay._day(spec.get("end"))
    if start < base["analysis_start"] or start > end:
        raise ValueError(f"联合优化开始日期必须位于 {base['analysis_start']} 至结束日期之间。")
    pool = spec.get("pool", "full")
    symbols = spec.get("symbols", [])
    research = spec.get("research_only", False)
    if (pool not in ("full", "manual") or not isinstance(symbols, list) or type(research) is not bool
            or any(not isinstance(stock, str) or not _STOCK.fullmatch(stock) for stock in symbols)):
        raise ValueError("联合优化股票池或研究口径无效。")
    if bool(symbols) != (pool == "manual"):
        raise ValueError("手选股票池需要股票代码，全池无需提交代码。")
    eligible = not research and pool == "full" and start == base["analysis_start"] and end >= base["as_of"]
    return {"request_start": start, "request_end": end, "pool": pool, "symbols": sorted(set(symbols)),
            "production_eligible": eligible}


def _custom_windows(sessions: pd.DatetimeIndex) -> dict:
    if len(sessions) < 4:
        raise ValueError("自选区间至少需要 4 个有评分的交易日，开发和保留区间各至少 2 日。")
    split = min(len(sessions) - 2, len(sessions) * 7 // 10)
    return {CUSTOM_DEVELOPMENT: _window(CUSTOM_DEVELOPMENT, sessions[:split]),
            RESERVE: _window(RESERVE, sessions[split:])}


def _source(spec: dict) -> tuple[dict, expert_replay.Inputs, expert_replay.Timeline]:
    source = spec.get("source_run_id")
    trials, seed = spec.get("trials", 48), spec.get("seed", 42)
    if (spec.get("search_kind") != JOINT or not isinstance(source, str) or not latent_api.ID.fullmatch(source)
            or type(trials) is not int or not 1 <= trials <= 120
            or type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError("联合贝叶斯优化需要有效的冻结研究运行号、试验次数和随机种子。")
    caps, grid = position_cap_space(spec.get("position_caps"))
    base = expert_fallback.load(artifact_run_dir(source, create=False))
    if base.get("arm") != ARM:
        raise ValueError("联合优化需要有原生 KNN 和多模态排名的冻结混合评分来源。")
    scope = _requested_scope(spec, base)
    start, end = scope["request_start"], scope["request_end"]
    inputs = expert_replay._inputs({
        "symbol": "000001.SZ", "start": start, "end": end, "cost": COMPARISON_COST,
        "release": base, "release_id": base["release_id"], "source_run_id": source, "arm": ARM,
    })
    # Avoid binding physical database changes beyond this study's end. The
    # read transaction binds consumed stock bars before generating the tape.
    tail = expert_tail_replay.scoped_revision(inputs, None)
    inputs = replace(inputs, identity={**inputs.identity, "local_tail_inputs": tail})
    paths = expert_tail_replay._pinned_market_paths(tail) if tail else None
    timeline = expert_replay._timeline(inputs, tail_paths=paths)
    requested = timeline.requested
    actual_scope = _window("所选区间", requested)
    if scope["production_eligible"] and actual_scope["end"] != end:
        raise ValueError("实际评分覆盖未到达联合优化请求的末日。")
    scope.update(actual_start=actual_scope["start"], actual_end=actual_scope["end"], sessions=len(requested))
    if scope["pool"] == "manual" or tail:
        roster = expert_replay._roster(inputs)
        if missing := sorted(set(scope["symbols"]) - set(roster.index)):
            raise ValueError(f"股票不在封存评分来源的完整股票池内：{'、'.join(missing)}。")
    if tail:
        inputs = expert_tail_replay.bind_scoped_bars(inputs, timeline, roster, tail, paths)
    if scope["production_eligible"]:
        if tuple(item.fold for item in inputs.versions) != (*DEVELOPMENT, RESERVE):
            raise ValueError("冻结评分需要三个顺序开发窗口和单独的历史比较窗口。")
        windows = {}
        for model in inputs.versions:
            sessions = pd.DatetimeIndex([day for day in requested if timeline.assignment[day] == model])
            windows[model.fold] = _window(model.fold, sessions)
        if windows[DEVELOPMENT[-1]]["end"] >= windows[RESERVE]["start"]:
            raise ValueError("调参区间和保留比较区间重叠。")
    else:
        windows = _custom_windows(requested)
    active = spec.get("production_baseline")
    if not isinstance(active, dict) or active.get("source_run_id", source) != source:
        raise ValueError("缺少与冻结评分来源一致的起始生产策略。")
    portfolio, blend = _policy(active, inputs.strategy)
    identity = {
        "schema_version": 1, "search_kind": JOINT, "source_run_id": source, "end": scope["actual_end"], "seed": seed,
        "trials": trials, "base": _binding(base), "inputs": inputs.identity, "windows": windows,
        "scope": scope,
        "position_caps": caps, "search_space": {key: list(values) for key, values in grid.items()},
        "objective": OBJECTIVE, "comparison_cost": COMPARISON_COST,
        "sampler": {"name": "optuna_tpe", "version": version("optuna"), "multivariate": True,
                    "startup_trials": portfolio_study.STARTUP_TRIALS},
        "engine_sha256": expert_replay._sha(Path(__file__)),
        "blend_policy_sha256": expert_replay._sha(Path(__file__).with_name("expert_blend_policy.py")),
        "execution_contract": {"portfolio": asdict(inputs.strategy), "initial_cash": inputs.config["initial_cash"],
                               "expense_model": asdict(inputs.cost_model), "cost_multipliers": COSTS},
        "production_baseline": {"release_id": active.get("release_id"), "model_version": active.get("model_version"),
                                "portfolio": portfolio, "blend_policy": blend},
    }
    return identity, inputs, timeline


def search_identity(spec: dict) -> dict:
    """Verify the selection inputs without generating scores or running trades."""
    return _source(spec)[0]


def _checkpoint_identity(state: dict, run_id: str, spec: dict) -> dict:
    identity = state["search_identity"]
    if (state.get("run", {}).get("run_id") != run_id or identity["search_kind"] != JOINT
            or identity != spec.get("input_identity", identity)
            or spec.get("trials", 48) != identity["trials"] or spec.get("seed", 42) != identity["seed"]
            or identity["engine_sha256"] != expert_replay._sha(Path(__file__))
            or identity["sampler"]["version"] != version("optuna")):
        raise ValueError("暂存联合试验与当前运行身份或执行版本不一致。")
    if "position_caps" in spec and position_cap_space(spec["position_caps"])[0] != identity.get("position_caps"):
        raise ValueError("暂存联合试验的仓位约束已变化。")
    _sealed_search_space(identity)
    return identity


def resume_identity(run_id: str, spec: dict) -> dict:
    """Use a sealed input snapshot even if subsequent days updated the market source."""
    root = artifact_run_dir(run_id, create=False)
    state = latent_api._read(root / JOURNAL)
    return _checkpoint_identity(state, run_id, spec) if state.get("tape") else search_identity(spec)


def _root_file(root: Path, relative: str) -> Path:
    return expert_replay._file(root, relative)


def _files(root: Path, prefix: str, names: tuple[str, ...]) -> dict[str, str]:
    return {f"{name}.parquet": expert_replay._sha(_root_file(root, f"{prefix}/{name}.parquet")) for name in names}


def _seal_tape(root: Path, inputs: expert_replay.Inputs, timeline: expert_replay.Timeline,
               scope: dict | None = None) -> dict:
    directory = root / "joint_inputs"
    directory.mkdir(parents=True, exist_ok=True)
    frame, roster, status, _, benchmark, scores = expert_replay._tape(inputs, timeline)
    if not scores[portfolio_study.KEYS].equals(frame[portfolio_study.KEYS].reset_index(drop=True)):
        raise ValueError("评分工件与回测股票日顺序未对齐。")
    native = BlendPolicy().score(scores["knn_rank"], scores["multimodal_rank"])
    both = native.notna() & scores["multimodal_rank"].between(0, 1, inclusive="right")
    if (not native.notna().equals(scores["score"].notna())
            or not both.equals(scores["effective_multimodal_weight"].eq(0.4))):
        raise ValueError("冻结原生排名与可核验的 KNN 兜底或混合评分证据不一致。")
    columns = [name for name in execution._EXECUTION_COLUMNS if name in frame]
    combined = pd.concat([frame[columns].reset_index(drop=True), scores[_RANKS]], axis=1)
    if scope and not scope["production_eligible"]:
        # Native same-day ranks are finalized across the original model pool
        # before removing execution rows outside the requested research scope.
        dates = timeline.requested
        combined = combined.loc[combined["date"].isin(dates)]
        status = status.loc[pd.to_datetime(status["date"]).isin(dates)]
        benchmark = benchmark.reindex(dates)
        if scope["pool"] == "manual":
            stocks = scope["symbols"]
            combined = combined.loc[combined["stock"].isin(stocks)]
            scored = combined.loc[combined["knn_rank"].between(0, 1, inclusive="right"), "stock"]
            if missing := sorted(set(stocks) - set(scored)):
                raise ValueError(f"手选股票在本区间没有可用冻结评分：{'、'.join(missing)}。")
            status = status.loc[status["stock"].isin(stocks)]
            roster = roster.loc[stocks]
    for name, table in (("frame", combined), ("roster", roster[["delist_date"]].reset_index()),
                        ("status", status[["date", "stock", "market_status", "source"]]),
                        ("benchmark", benchmark.rename("daily_return").rename_axis("date").reset_index())):
        _write_table(directory / f"{name}.parquet", table)
    return {"tables": _files(root, "joint_inputs", _INPUT_FILES),
            "local_tail_inputs": inputs.identity["local_tail_inputs"],
            "generated_tail": frame.attrs.get("generated_tail")}


def _verified_tapes(root: Path, evidence: dict, windows: dict, periods: tuple[str, ...]) -> dict[str, Tape]:
    if _files(root, "joint_inputs", _INPUT_FILES) != evidence.get("tables"):
        raise ValueError("联合优化封存的评分、行情或交易日历指纹已变化。")
    frame_path = _root_file(root, "joint_inputs/frame.parquet")
    status_path = _root_file(root, "joint_inputs/status.parquet")
    roster = pd.read_parquet(_root_file(root, "joint_inputs/roster.parquet")).set_index("stock")
    benchmark = pd.read_parquet(_root_file(root, "joint_inputs/benchmark.parquet")).set_index("date")["daily_return"]
    result = {}
    for period in periods:
        window = windows[period]
        first, last = (pd.Timestamp(window[key]) for key in ("start", "end"))
        sessions = pd.DatetimeIndex(benchmark.loc[first:last].index)
        if _window(period, sessions) != window or not sessions.is_unique or not sessions.is_monotonic_increasing:
            raise ValueError("封存的评估交易日与比较范围不一致。")
        filters = [("date", ">=", first), ("date", "<=", last)]
        frame = pd.read_parquet(frame_path, filters=filters)
        status = pd.read_parquet(status_path, filters=filters)
        result[period] = Tape(frame, roster, status, sessions, benchmark.reindex(sessions))
    return result


class Evaluator:
    """Reuse the frozen score ranks and production simulator across trials."""

    def __init__(self, tapes: dict[str, Tape], contract: dict, run_id: str, market_evidence: MarketEvidence):
        self.tapes = tapes
        self.strategy = execution.Strategy(**contract["portfolio"])
        self.cost = execution.StudyCostModel(**contract["expense_model"])
        self.cash = contract["initial_cash"]
        self.run_id = run_id
        self.market_evidence = market_evidence
        self.scores = lru_cache(maxsize=9)(self._scores)

    def _scores(self, period: str, weight: int) -> pd.Series:
        frame = self.tapes[period].frame
        return BlendPolicy(weight).score(frame["knn_rank"], frame["multimodal_rank"])

    def simulation(self, period: str, params: dict, cost: str) -> dict:
        tape = self.tapes[period]
        strategy = replace(self.strategy, **{name: params[name] for name in portfolio_study.SEARCH_SPACE})
        return execution.simulate(
            tape.frame, self.scores(period, params["knn_weight_pct"]), tape.sessions, tape.benchmark,
            run_id=self.run_id, cost_multiplier=COSTS[cost], initial_cash=self.cash, strategy=strategy,
            market_status=tape.status, roster=tape.roster, market_evidence=self.market_evidence,
            base_cost_model=self.cost,
        )

    def metrics(self, period: str, params: dict, cost: str, ledger: Path | None = None) -> dict:
        result = self.simulation(period, params, cost)
        metrics = {name: result["metrics"][name] for name in portfolio_study.METRICS}
        if any(not isfinite(metrics[name]) for name in
               ("total_return", "benchmark_return", "max_drawdown", "mean_daily_turnover")):
            raise ValueError(f"{period} 的成本后收益、基准或风险数据无法核验。")
        metrics["sessions"] = len(self.tapes[period].sessions)
        if ledger is not None or period == RESERVE:
            metrics["verification"] = _verify_ledger(result, self.tapes[period].sessions, initial_cash=self.cash)
            metrics["decision_verification"] = expert_decision_evidence.reconcile(result)
        if ledger is not None:
            ledger.mkdir(parents=True, exist_ok=True)
            declared = {}
            root = artifact_run_dir(self.run_id, create=False)
            for name in (*_LEDGER_FILES, *expert_decision_evidence.TABLES):
                _write_table(ledger / f"{name}.parquet", result[name])
                path = ledger / f"{name}.parquet"
                declared[name] = {"file": path.relative_to(root).as_posix(), "sha256": expert_replay._sha(path)}
            metrics["ledgers_sha256"] = _files(ledger, ".", _LEDGER_FILES)
            metrics["ledgers"] = declared
        return metrics

    def summary(self, periods: tuple[str, ...], params: dict, cost: str,
                ledger_prefix: Path | None = None) -> dict:
        folds = {period: self.metrics(period, params, cost, ledger_prefix / period if ledger_prefix else None)
                 for period in periods}
        return {"folds": folds, "aggregate": portfolio_study._aggregate(folds)}


def _next_trial(study, observed: set[tuple], search_space: dict):
    import optuna

    for _ in range(128):
        trial = study.ask()
        params = {name: trial.suggest_categorical(name, values) for name, values in search_space.items()}
        if tuple(params.values()) not in observed:
            return trial, params
        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
    raise ValueError("贝叶斯采样重复，请检查搜索空间。")


def _objective(summary: dict) -> float:
    return summary["aggregate"]["compounded_return"]


def _rank(row: dict) -> tuple[float, int]:
    return row["objective"], -row["number"]


def _check_execution(identity: dict) -> MarketEvidence:
    if (identity["inputs"]["execution_evidence"] != execution.execution_evidence_identity()
            or identity["inputs"]["code_sha256"]["execution.py"] != expert_replay._sha(Path(execution.__file__))
            or identity["blend_policy_sha256"] != expert_replay._sha(Path(__file__).with_name("expert_blend_policy.py"))
            or identity["execution_contract"]["cost_multipliers"] != COSTS):
        raise ValueError("联合优化完成后执行器、排名规则或市场状态证据已变化。")
    return load_market_evidence()


def run(*, run_id: str, spec: dict) -> Path | None:
    """Search chronological development data and seal one reserved comparison."""
    import optuna

    if not isinstance(run_id, str) or not latent_api.ID.fullmatch(run_id):
        raise ValueError("无效的联合贝叶斯任务运行号。")
    root = artifact_run_dir(run_id)
    journal, report_path = root / JOURNAL, root / REPORT
    state: dict = {}
    completed, total = 0, 1

    def status(phase: str, message: str, value: str = "running", **extra) -> None:
        leader = max(state["trials"], key=_rank) if state.get("trials") else None
        write_json(root / "status.json", {
            "run_id": run_id, "status": value, "phase": phase, "message": message,
            "progress": {"completed": completed, "total": total},
            "leader": {key: leader[key] for key in ("number", "params")} if leader else None, **extra,
        })

    def paused() -> bool:
        if not (root / PAUSE).is_file():
            return False
        status("paused", "已保存联合试验，可从当前进度继续。", "paused")
        return True

    try:
        status("verify_inputs", "正在核验评分末日、冻结股票池和同口径费用。")
        state = latent_api._read(journal)
        if state.get("tape"):
            identity = _checkpoint_identity(state, run_id, spec)
        else:
            identity, inputs, timeline = _source(spec)
        search_space = _sealed_search_space(identity)
        total = identity["trials"]
        scope = identity.get("scope")
        production_eligible = scope is None or scope["production_eligible"]
        development = DEVELOPMENT if production_eligible else (CUSTOM_DEVELOPMENT,)
        if spec.get("input_identity", identity) != identity:
            raise ValueError("联合试验提交后，冻结来源、日期或运行口径已变化。")
        if state:
            if state.get("search_identity") != identity or state.get("run", {}).get("run_id") != run_id:
                raise ValueError("暂存联合试验与当前运行身份或搜索输入不一致。")
        else:
            context = create_run_context(task=TASK, as_of_date=identity["end"], config=identity,
                                         data_version=stable_hash(identity["inputs"]),
                                         seed=identity["seed"], run_id=run_id)
            state = {"run": context.to_dict(), "search_identity": identity, "trials": [], "settled": {}}
            write_json(journal, state)
        completed = len(state["trials"])
        if paused():
            return None
        if report_path.is_file():
            saved = latent_api._read(report_path)
            if completed != total or saved.get("search_identity") != identity:
                raise ValueError("已封存的联合优化报告与暂存试验不一致。")
            status("complete", "联合参数优化和历史比较已完成。", "completed")
            return report_path
        if "tape" not in state:
            status("verify_inputs", "正在生成冻结来源原生排名及已核验行情尾段的评分带。")
            state["tape"] = _seal_tape(root, inputs, timeline, scope)
            write_json(journal, state)
        market_evidence = _check_execution(identity)
        tapes = _verified_tapes(root, state["tape"], identity["windows"], (*development, RESERVE))
        if not production_eligible:
            for period, tape in tapes.items():
                if not tape.frame["knn_rank"].between(0, 1, inclusive="right").any():
                    raise ValueError(f"{period} 缺少所选股票的有效 KNN 冻结评分。")
        evaluator = Evaluator(tapes, identity["execution_contract"], run_id, market_evidence)
        baseline = identity["production_baseline"]
        baseline_params = _params(baseline["portfolio"], baseline["blend_policy"])
        if "baseline" not in state:
            status("baseline", "正在按冻结评分和相同成本重算起始生产策略。")
            dev = evaluator.summary(development, baseline_params, COMPARISON_COST)
            state["baseline"] = {"number": 0, "params": baseline_params, "method": "incumbent",
                                 "objective": _objective(dev), "development": {COMPARISON_COST: dev}}
            write_json(journal, state)

        in_space = all(baseline_params[name] in values for name, values in search_space.items())
        sampler = optuna.samplers.TPESampler(seed=identity["seed"], n_startup_trials=portfolio_study.STARTUP_TRIALS,
                                            multivariate=True)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        if in_space:
            study.enqueue_trial(baseline_params)
        observed: set[tuple] = set()
        for row in state["trials"]:
            trial, params = _next_trial(study, observed, search_space)
            if params != row["params"] or _objective(row["development"][COMPARISON_COST]) != row["objective"]:
                raise ValueError("暂存联合试验的参数或目标分数无法复现。")
            study.tell(trial, row["objective"])
            observed.add(tuple(params.values()))
        for number in range(completed + 1, total + 1):
            if paused():
                return None
            status("bayesian_trials", f"正在回测第 {number}/{total} 组权重和组合参数。")
            trial, params = _next_trial(study, observed, search_space)
            if params == baseline_params:
                row = state["baseline"] | {"number": number}
            else:
                dev = evaluator.summary(development, params, COMPARISON_COST)
                method = "tpe" if completed >= portfolio_study.STARTUP_TRIALS else "startup"
                row = {"number": number, "params": params, "method": method,
                       "objective": _objective(dev), "development": {COMPARISON_COST: dev}}
            study.tell(trial, row["objective"])
            observed.add(tuple(params.values()))
            state["trials"].append(row)
            completed = number
            write_json(journal, state)

        selected = max(state["trials"], key=_rank)
        results = {}
        for label, row in (("baseline", state["baseline"]), ("selected", selected)):
            outcomes = {"development": dict(row["development"]), "historical_confirmation": {}}
            for name, periods, cost in (("development", development, COMPARISON_COST),
                                        ("development", development, "normal"),
                                        ("historical_confirmation", (RESERVE,), "normal"),
                                        ("historical_confirmation", (RESERVE,), COMPARISON_COST)):
                if paused():
                    return None
                key = f"{label}/{name}/{cost}"
                ledger = root / "joint_ledgers" / key if name == "historical_confirmation" or cost == COMPARISON_COST else None
                if key not in state["settled"]:
                    status("development_ledger" if name == "development" else "historical_confirmation",
                           "正在封存开发期双倍成本账本。" if name == "development" else "正在核对保留区间账本和常规、双倍成本表现。")
                    state["settled"][key] = evaluator.summary(periods, row["params"], cost, ledger)
                    write_json(journal, state)
                settlement = state["settled"][key]
                if ledger:
                    for period in periods:
                        fold = settlement["folds"][period]
                        if (_files(ledger, period, _LEDGER_FILES) != fold["ledgers_sha256"]
                                or any(expert_replay._sha(_root_file(root, item["file"])) != item["sha256"]
                                       for item in fold.get("ledgers", {}).values())):
                            raise ValueError("封存决策、订单或成交账本已变化。")
                outcomes[name][cost] = settlement
            results[label] = row | outcomes

        window = identity["windows"][RESERVE]
        write_json(report_path, {
            "schema_version": 1, "run": state["run"], "source_run_id": identity["source_run_id"], "arm": ARM,
            "ledger_evidence_schema": "expert_decision_ledger_v1",
            "search_kind": JOINT, "search_identity": identity, "search_space": identity["search_space"],
            **({"position_caps": identity["position_caps"]} if "position_caps" in identity else {}),
            "study_status": "joint_comparison_ready" if production_eligible else "joint_research_only",
            "development_folds": list(development), "confirmation_folds": [RESERVE],
            "evaluation_window": window, "production_eligible": production_eligible,
            **({"scope": scope} if scope else {}),
            "trials": state["trials"], "completed_trials": completed, "total_trials": total,
            "tpe_guided_trials": sum(row["method"] == "tpe" for row in state["trials"]),
            "input_tape": state["tape"], **results,
            "metrics_basis": {"objective": OBJECTIVE, "comparison_cost": COMPARISON_COST,
                              "accounting": "independent_fold_accounts_close_signal_next_open_verified_ledger",
                              "independent_forward_evidence": False},
        })
        status("complete", "联合参数优化和历史比较已完成。", "completed")
        return report_path
    except Exception as error:
        status("failed", str(error), "failed", error=str(error))
        raise


def compare(study_root: Path, base: dict, active: dict) -> dict:
    """Replay the actual incumbent on the winner's sealed holdout without changing production."""
    report_path = _root_file(study_root, REPORT)
    report_hash = expert_replay._sha(report_path)
    report = latent_api._read(report_path)
    identity = report["search_identity"]
    scope = identity.get("scope")
    if (report.get("production_eligible") is False or
            (scope is not None and
             (scope != report.get("scope") or scope.get("production_eligible") is not True
              or scope.get("pool") != "full" or scope.get("symbols")
              or scope.get("request_start") != base["analysis_start"]
              or scope.get("request_end") != scope.get("actual_end")
              or set(identity["windows"]) != {*DEVELOPMENT, RESERVE}))):
        raise ValueError("自选日期或股票池的联合优化仅用于研究。")
    if (identity["search_kind"] != JOINT or identity["base"] != _binding(base)
            or report["run"]["run_id"] != study_root.name
            or active.get("source_run_id") != identity["source_run_id"]
            or report["completed_trials"] != report["total_trials"]
            or report["study_status"] != "joint_comparison_ready"):
        raise ValueError("联合优化报告的运行身份、冻结来源或试验进度无法核验。")
    search_space = _sealed_search_space(identity)
    if (report.get("position_caps") != identity.get("position_caps")
            or report.get("search_space") != identity["search_space"]):
        raise ValueError("报告仓位约束与封存搜索范围不一致。")
    row = report["selected"]
    winner = max(report["trials"], key=_rank)
    if any(row[key] != winner[key] for key in ("number", "params", "objective")):
        raise ValueError("保留区间候选与已封存的开发最优参数不一致。")
    selected = row["params"]
    if set(selected) != set(search_space) or any(selected[name] not in values for name, values in search_space.items()):
        raise ValueError("联合优化候选参数超出封存搜索空间。")
    contract = identity["execution_contract"]
    source = execution.Strategy(**contract["portfolio"])
    if asdict(source) != base["portfolio"]:
        raise ValueError("封存比较的组合固定参数与原生版本不一致。")
    incumbent_portfolio, incumbent_blend = _policy(active, source)
    incumbent = _params(incumbent_portfolio, incumbent_blend)
    window = identity["windows"][RESERVE]
    market_evidence = _check_execution(identity)
    tapes = _verified_tapes(study_root, report["input_tape"], identity["windows"], (RESERVE,))
    evaluator = Evaluator(tapes, contract, study_root.name, market_evidence)
    expected = row["historical_confirmation"][COMPARISON_COST]["folds"][RESERVE]
    ledger_hashes = _files(study_root, f"joint_ledgers/selected/historical_confirmation/{COMPARISON_COST}/{RESERVE}",
                           _LEDGER_FILES)
    if ledger_hashes != expected["ledgers_sha256"]:
        raise ValueError("候选策略的保留区间账本与封存摘要不一致。")
    if any(expert_replay._sha(_root_file(study_root, item["file"])) != item["sha256"]
           for item in expected.get("ledgers", {}).values()):
        raise ValueError("候选策略的封存决策证据与摘要不一致。")
    try:
        candidate = evaluator.metrics(RESERVE, selected, COMPARISON_COST)
        baseline = candidate if incumbent == selected else evaluator.metrics(RESERVE, incumbent, COMPARISON_COST)
    except AssertionError as error:
        raise ValueError("联合优化的保留区间账本复核失败。") from error
    if any(candidate[key] != value for key, value in expected.items() if key not in {"ledgers_sha256", "ledgers"}):
        raise ValueError("候选复跑结果与封存账本口径不一致。")
    if expert_replay._sha(report_path) != report_hash:
        raise ValueError("比较期间联合优化报告已变化。")
    return {
        "study_sha256": report_hash, "trial_id": row["number"], "search_kind": JOINT,
        "blend_policy": BlendPolicy(selected["knn_weight_pct"]).identity(),
        "portfolio": contract["portfolio"] | {name: selected[name] for name in portfolio_study.SEARCH_SPACE},
        "compared_model_version": active.get("model_version"), "compared_release_id": active.get("release_id"),
        "comparison_cost": COMPARISON_COST, "windows": [window], "candidate_return": candidate["total_return"],
        "baseline_return": baseline["total_return"],
        "fold_returns": {RESERVE: {"candidate": candidate["total_return"], "baseline": baseline["total_return"]}},
        "ledgers_sha256": ledger_hashes,
    }
