"""Independent V3 close-to-next-open evaluation. No legacy signals or mutable model aliases."""
from __future__ import annotations

from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.run_context import RunContext, stable_hash
from my_strategy.latent_quant import execution as ex
from my_strategy.latent_quant.evaluation import paired_block_interval
from my_strategy.latent_quant.runner import _verify_ledger
from . import adaptive_lab_sizing as sizing
from . import allocation_study, expert_lifecycle_checks, latent_api, ml_evaluation, v2_center, v2_stability
from .runner import _write_table, write_json

ARMS = tuple(f"V3-{i:02d}" for i in range(1, 15))
CONTROL = "V3-04"
DEV, VALID = "oos_1", "oos_2"
PERIOD = 14
COSTS = {"normal": 1., "double": 2., "stress": 3.}
GRID = tuple(("double", i) for i in range(PERIOD)) + (("normal", 0), ("stress", 0))
TABLES = ("daily", "positions", "orders", "trades", "selection_daily", "decision_sessions",
          "decision_candidates", "decision_operations")
KEYS = ["date", "stock"]
STRATEGY = ex.Strategy(top_n=20, rebalance_days=PERIOD, max_weight=.13, max_industry_weight=.40,
                       max_board_weight=.50, cash_buffer=.05, min_score=None, selection_mode="cross_sectional_rank")
CASH = 1_000_000.
METHODS = {"V3-11": "risk_parity", "V3-12": "min_variance"}
DIRECTORY = "v3_engine"


def _sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _source(native_run):
    from . import v3_native

    paths = v3_native.load(native_run)
    return paths, v3_native.LABELS


def _manifest(paths):
    return {k: _sha(paths[k]) for k in ("scores", "market", "benchmark", "status", "roster")}


def _periods(paths):
    dates = pd.read_parquet(paths["scores"], columns=["date", "fold"])
    labels = dates.drop_duplicates().sort_values("date")
    if (labels.isna().any(axis=None) or labels.date.duplicated().any()
            or not {DEV, VALID} <= set(labels.fold)):
        raise ValueError("开发和验证窗口缺失或日期交叉。")
    windows = {key: pd.DatetimeIndex(labels.loc[labels.fold == key, "date"]) for key in (DEV, VALID)}
    if windows[DEV][-1] >= windows[VALID][0] or min(map(len, windows.values())) <= PERIOD:
        raise ValueError("开发和验证时间先后或长度不合要求。")
    return windows


def _series(paths, sessions):
    frame = pd.read_parquet(paths["benchmark"], filters=[("date", ">=", sessions[0]), ("date", "<=", sessions[-1])])
    base = frame.set_index("date").benchmark.sort_index().astype(float)
    if not base.index.equals(sessions) or not np.isfinite(base).all() or (base <= -1).any():
        raise ValueError("执行行情与基准交易日不匹配。")
    return base


def _returns(paths, end, start=None):
    # All portfolio estimators also slice to <= the individual decision close before fitting.
    filters = [("date", "<=", end)]
    if start is not None:
        filters.append(("date", ">=", start))
    prices = pd.read_parquet(paths["market"], filters=filters, columns=KEYS + ["close"])
    levels = prices.pivot(index="date", columns="stock", values="close").sort_index()
    return levels.where(levels > 0).pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)


def _inputs(paths, sessions, fold):
    filters = [("date", ">=", sessions[0]), ("date", "<=", sessions[-1])]
    market = pd.read_parquet(paths["market"], filters=filters).sort_values(KEYS, ignore_index=True)
    scores = pd.read_parquet(paths["scores"], columns=KEYS + ["state", "fold", *ARMS], filters=filters)
    status = pd.read_parquet(paths["status"], filters=filters)
    roster = pd.read_parquet(paths["roster"]).set_index("stock")
    if (not pd.DatetimeIndex(market.date.unique()).equals(sessions)
            or not pd.DatetimeIndex(scores.date.unique()).sort_values().equals(sessions)
            or not scores.fold.eq(fold).all() or scores.duplicated(KEYS).any()
            or status.duplicated(KEYS).any() or market.duplicated(KEYS).any() or not roster.index.is_unique
            or scores[KEYS + ["state"]].isna().any(axis=None) or market[KEYS].isna().any(axis=None)
            or scores.groupby("date").state.nunique().ne(1).any()):
        raise ValueError("行情、状态或评分日期存在重复、冲突或遗漏。")
    values = scores[list(ARMS)].to_numpy(dtype=float, na_value=np.nan)
    if (values < 0).any() or (values > 1).any():
        raise ValueError("V3 评分不在 0–1 区间。")
    names = pd.MultiIndex.from_frame(market[KEYS])
    keys = pd.MultiIndex.from_frame(scores[KEYS])
    if not keys.isin(names).all():
        raise ValueError("V3 评分存在无行情的证券。")
    aligned = scores.set_index(KEYS)[list(ARMS)].reindex(names).set_axis(market.index)
    state = scores.drop_duplicates("date").set_index("date").state.reindex(sessions)
    return dict(frame=market, scores=aligned, sessions=sessions, benchmark=_series(paths, sessions),
                status=status, roster=roster, returns=_returns(paths, sessions[-1]), state=state,
                cache={}, evidence=ex.load_market_evidence())


def _prefix(fold, arm, cost, offset):
    if (fold not in (DEV, VALID) or arm not in ARMS
            or type(offset) is not int or (cost, offset) not in GRID):
        raise ValueError("无效的 V3 候选、成本、折或起点。")
    return f"{fold}/{arm}_{cost}_{offset:02d}"


def _scenario(tape, ctx, folder, fold, arm, cost, offset):
    dates = tape["sessions"]
    counts = {}
    method = METHODS.get(arm, "equal")
    simulate = sizing.simulator(method, pd.DataFrame(), tape["returns"], counts)
    result = simulate(tape["frame"], tape["scores"][arm], dates[offset:], tape["benchmark"].iloc[offset:],
                      run_id=ctx.run_id, strategy=STRATEGY, initial_cash=CASH, cost_multiplier=COSTS[cost],
                      base_cost_model=ex.StudyCostModel(), market_cache=tape["cache"],
                      market_evidence=tape["evidence"], market_status=tape["status"], roster=tape["roster"],
                      capture_selection=False)
    checks = _verify_ledger(result, dates[offset:], initial_cash=CASH)
    risk = expert_lifecycle_checks.risk_constraints(result, STRATEGY)
    picks = result["decision_candidates"]
    by_board = picks.groupby(["signal_date", "board"], dropna=False).target_weight.sum()
    if by_board.gt(STRATEGY.max_board_weight + 1e-10).any():
        raise ValueError("板块目标权重越限。")
    days = v2_stability._align_daily(result["daily"], dates, CASH, tape["benchmark"])
    days["regime"] = tape["state"].to_numpy()
    days["baseline"] = days.benchmark.pct_change(fill_method=None).fillna(0)
    m = result["metrics"]
    stats = allocation_study.measures(days, result["orders"], m["fills_with_unknown_market_status"])
    if method != "equal" and not counts.get(method):
        stats["valid"] = False
    directory = folder / _prefix(fold, arm, cost, offset)
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in TABLES:
        file = directory / (name + ".parquet")
        _write_table(file, result[name])
        files[file.relative_to(folder).as_posix()] = _sha(file)
    return dict(id=arm, fold=fold, cost=cost, offset=offset, **stats, sizing=method, sizing_counts=counts,
                checks=checks, risk=risk, fees_model=m["effective_cost"], signature=ml_evaluation._signature(result),
                stale=m["stale_positions_at_end"], warning_fills=m["fills_at_possible_risk_warning_boundary"],
                unknown_warning=m["fills_with_unknown_risk_warning_status"]), days.set_index("date").net_return, files


def _profile(rows, base, curve, control, label, seed):
    if any([(r["cost"], r["offset"]) for r in group] != list(GRID) for group in (rows, base)):
        raise ValueError("缺少完整的三档成本和十四起点对照。")
    item, ref = rows[0], base[0]
    gaps = np.array([a["net_return"] - b["net_return"] for a, b in zip(rows, base, strict=True)])
    median, wins = float(np.median(gaps[:PERIOD])), int((gaps[:PERIOD] > 1e-10).sum())
    ci = paired_block_interval([(curve, control)], seed=seed, block_size=PERIOD)
    valid = all(row["valid"] for row in rows + base)
    affected = sum(bool(r["stale"] or r["warning_fills"]) for r in rows)
    reasons = [reason for issue, reason in (
        (item["id"] == CONTROL, "原生对照不参与晋级"),
        (not valid, "异常成交、交易状态未知、无成交或仓位方法未实际生效"),
        (affected or any(r["stale"] or r["warning_fills"] for r in base), "期末陈旧估值或风险警示边界成交"),
        (gaps[-2] < 0, "常规成本落后"), (gaps[0] <= 1e-10, "双倍成本未改善"),
        (gaps[-1] < 0, "三倍成本落后"), (item["drawdown"] < ref["drawdown"], "最大回撤扩大"),
        (wins < 9, "胜出起点不足九个"), (median <= 0, "配对中位数非正"),
        (ci["ci95_low"] <= 0, "配对区间下限非正"),
        (item["signature"] == ref["signature"], "默认成交路径与对照重复"),
    ) if issue]
    return item | dict(label=label, valid=valid, passed=not reasons, reasons=reasons,
                       score=ml_evaluation._relative_score(item, ref, median), affected_paths=affected,
                       normal_return=rows[-2]["net_return"], stress_return=rows[-1]["net_return"],
                       delta=float(gaps[0]), normal_delta=float(gaps[-2]), stress_delta=float(gaps[-1]),
                       median_delta=median, differences=gaps[:PERIOD].tolist(), wins=wins, offsets=PERIOD, interval=ci)


def _bucket(ctx, paths, dates, fold, folder, arms):
    """One process-local immutable tape. Do not pass mutable account or market cache across arms."""
    tape = _inputs(paths, dates, fold)
    files, output = {}, {}
    for arm in arms:
        rows = []
        for cost, offset in GRID:
            row, curve, ledgers = _scenario(tape, ctx, folder, fold, arm, cost, offset)
            files.update(ledgers)
            if cost == "double" and offset == 0:
                primary = curve
            rows.append(row)
        output[arm] = rows, primary
    return output, files


def _evaluate(ctx, paths, labels, dates, fold, folder, progress, workers):
    files, profiles, scenarios, matrix = {}, [], [], {}
    progress(f"{'开发' if fold == DEV else '验证'}折 · 三档成本与十四个调仓起点")
    if workers == 1:
        matrix, files = _bucket(ctx, paths, dates, fold, folder, ARMS)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(_bucket, ctx, paths, dates, fold, folder, ARMS[i::workers]) for i in range(workers)]
            for job in jobs:
                part, outputs = job.result()
                matrix.update(part)
                files.update(outputs)
                progress(f"{fold} · 完成 {len(matrix)}/{len(ARMS)} 个候选")
    control, returns = matrix[CONTROL]
    for arm in ARMS:
        rows, primary = matrix[arm]
        profiles.append(_profile(rows, control, primary, returns, labels[arm], ctx.seed))
        scenarios.extend(rows)
    path = folder / fold / "scenarios.json"
    write_json(path, {"rows": scenarios})
    files[path.relative_to(folder).as_posix()] = _sha(path)
    return sorted(profiles, key=lambda r: r["id"]), files


def strategy_id():
    """Stable implementation/limits identity, independent of trading date or portfolio balances."""
    from inspect import getfile
    from my_strategy.latent_quant import market_evidence, flexible_replay
    from . import close_portfolio, close_portfolio_carry, close_portfolio_plan

    modules = [Path(getfile(x)) for x in (sizing, ex, ex.BrokerSimulator, ex.LedgerEntry, ex.CostModel,
               sizing.allocation_policy, market_evidence, flexible_replay, close_portfolio,
               close_portfolio_carry, close_portfolio_plan)]
    modules.extend([Path(__file__), Path(__file__).with_name("v3_engine_close.py")])
    code = {p.name: stable_hash(p.read_text(encoding="utf-8-sig")) for p in modules}
    return stable_hash(dict(code=code, limits=asdict(STRATEGY),
                            methods=METHODS, fees=asdict(ex.StudyCostModel()), costs=COSTS,
                            evidence=stable_hash(market_evidence.CATALOG.read_text(encoding="utf-8-sig"))))


def run(ctx: RunContext, native_run: str, *, progress=None, workers=1) -> dict:
    """Evaluate all V3 arms on disjoint chronological windows. Freeze development choice before validation."""
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("V3 复验仅支持 1 至 4 个独立回放进程。")
    paths, labels = _source(native_run)
    dates = _periods(paths)
    evidence = ex.execution_evidence_identity()
    identity = _manifest(paths)
    folder = ctx.run_dir() / DIRECTORY
    folder.mkdir(parents=True, exist_ok=False)
    progress = progress or (lambda _message: None)
    development, files = _evaluate(ctx, paths, labels, dates[DEV], DEV, folder, progress, workers)
    pool = [row for row in development if row["valid"] and row["id"] != CONTROL]
    selected = max(pool, key=lambda r: r["score"])["id"] if pool else None
    lock = dict(run_id=ctx.run_id, native_run=native_run, selected=selected, development=development,
                source=identity, evidence=evidence, control=CONTROL, strategy_id=strategy_id())
    write_json(folder / "selection.json", lock)
    files["selection.json"] = _sha(folder / "selection.json")
    profiles, validation = _evaluate(ctx, paths, labels, dates[VALID], VALID, folder, progress, workers)
    files.update(validation)
    winner = None
    for item in profiles:
        if item["id"] != selected:
            item["reasons"].append("未在开发折预先选中")
            item["passed"] = False
        if item["passed"]:
            winner = item["id"]
    if _manifest(_source(native_run)[0]) != identity or evidence != ex.execution_evidence_identity():
        raise ValueError("V3 回放期间输入或执行制度发生变化。")
    windows = {k: dict(start=str(t[0].date()), end=str(t[-1].date()), sessions=len(t)) for k, t in dates.items()}
    result = dict(**lock, run=ctx.to_dict(), profiles=profiles, winning_candidate=winner,
                  windows=windows, **windows[VALID], period=PERIOD, initial_cash=CASH, portfolio=asdict(STRATEGY),
                  costs=COSTS, files=files, research_only=True, publication_allowed=False,
                  scenarios=len(ARMS) * len(GRID) * 2)
    write_json(folder / "summary.json", result)
    write_json(folder / "receipt.json", dict(run_id=ctx.run_id, native_run=native_run, status="completed",
               summary_sha256=_sha(folder / "summary.json")))
    return result


def _read(root):
    folder = Path(root) / DIRECTORY
    receipt = latent_api._read(folder / "receipt.json")
    data = latent_api._read(v2_center._verified(folder, "summary.json", receipt["summary_sha256"]))
    if (receipt["status"] != "completed" or data["run_id"] != receipt["run_id"]
            or data["native_run"] != receipt["native_run"] or data["run_id"] != Path(root).name
            or data["control"] != CONTROL or data["publication_allowed"] is not False):
        raise ValueError("V3 复验身份或回执不一致。")
    return folder, data


def load(root: Path) -> dict:
    """Verify all evidence under a RunContext directory before trusting the selection or ranking."""
    folder, data = _read(root)
    expected = {f"{_prefix(f, a, c, i)}/{k}.parquet"
                for f in (DEV, VALID) for a in ARMS for c, i in GRID for k in TABLES}
    expected.update({"selection.json", f"{DEV}/scenarios.json", f"{VALID}/scenarios.json"})
    if set(data["files"]) != expected:
        raise ValueError("V3 交易账本清单不完整。")
    for name, digest in data["files"].items():
        v2_center._verified(folder, name, digest)
    choice = latent_api._read(folder / "selection.json")
    if any(data[k] != v for k, v in choice.items()):
        raise ValueError("V3 选择与事前封存结果不符。")
    return data


def tables(root: Path, arm: str, *, fold=VALID, cost="normal", offset=0) -> dict[str, pd.DataFrame]:
    """Read verified daily, position, decision, order and fill evidence for one exact replay."""
    prefix = _prefix(fold, arm, cost, offset)
    folder, data = _read(root)
    result = {}
    for key in TABLES:
        name = f"{prefix}/{key}.parquet"
        result[key] = pd.read_parquet(v2_center._verified(folder, name, data["files"][name]))
    _verify_ledger(result, pd.DatetimeIndex(result["daily"].date), initial_cash=data["initial_cash"])
    return result


# Lazy imports allow batch replays to load without opening a production account.
def targets(native_run, arm, day=None):
    """Return V3 ranks and ideal next-open targets at one verified close."""
    from .v3_engine_close import targets as operation
    return operation(native_run, arm, day)


def prepare(native_run, previous, arm, day, next_day, **options):
    """Initialize a V3 plan on an already settled close. Preserve sealed prior orders."""
    from .v3_engine_close import prepare as operation
    return operation(native_run, previous, arm, day, next_day, **options)


def advance(native_run, previous, arm, day, next_day, **options):
    """Settle the prior close once and project the first eligible next-open order."""
    from .v3_engine_close import advance as operation
    return operation(native_run, previous, arm, day, next_day, **options)


def observe(native_run, previous, arm, day, next_day, *, package_id, run_id, incumbent_arm=None):
    """Advance two independent prospective accounts under each of three cost assumptions."""
    from .v3_engine_close import observe as operation
    return operation(native_run, previous, arm, day, next_day, package_id=package_id, run_id=run_id,
                     incumbent_arm=incumbent_arm)
