"""Verify comparable sealed Bayesian and incumbent returns for operational fallback."""

from __future__ import annotations

from dataclasses import asdict, replace
from math import isclose, isfinite, prod
from pathlib import Path

from . import expert_fallback


LEDGERS = ("daily", "orders", "trades", "positions")
COMPARABLE_DAILY = (
    "benchmark", "commission_rate", "minimum_commission", "slippage_rate", "sell_stamp_tax_rate", "transfer_fee_rate",
)
INPUT_FIELDS = (
    "source_report_sha256", "prediction_evidence_sha256", "source_inputs", "score_tapes",
    "execution_evidence", "selection_portfolio", "initial_cash", "expense_model", "cost_multipliers",
)


def _verify_trials(report: dict, identity: dict, search_space: dict, baseline_params: dict) -> dict:
    from my_strategy.research_workbench import expert_bayesian_study as study

    trials = report["trials"]
    total = report["total_trials"]
    if (report["search_space"] != search_space or identity["search_space"] != search_space
            or not 1 <= len(trials) == total == report["completed_trials"] == identity["trials"]
            or trials[0]["params"] != baseline_params):
        raise ValueError("优化试验记录或参数空间与冻结基线不一致。")
    seen = set()
    for number, trial in enumerate(trials, 1):
        params = trial["params"]
        if (trial["number"] != number or set(params) != set(search_space)
                or any(type(params[key]) not in {int, float} or params[key] not in search_space[key] for key in params)):
            raise ValueError("优化试验包含无效编号或参数。")
        parameter_key = tuple(sorted(params.items()))
        development = trial["development"]["double"]
        aggregate = study._aggregate(development["folds"])
        if (parameter_key in seen or set(development["folds"]) != set(study.DEVELOPMENT)
                or aggregate != development["aggregate"] or not isfinite(trial["objective"])
                or trial["objective"] != aggregate["median_excess_return"]):
            raise ValueError("优化开发期排序证据无法复算。")
        seen.add(parameter_key)
    winner = max(trials, key=study._rank)
    for label, trial in (("baseline", trials[0]), ("selected", winner)):
        settled = report[label]
        if (any(settled[key] != trial[key] for key in ("number", "params", "objective", "method"))
                or settled["development"]["double"]["aggregate"] != trial["development"]["double"]["aggregate"]):
            raise ValueError("封存的入选试验与开发期结果不一致。")
    return winner


def _verify_settlement(root, label, period, row, dates, cash, names):
    import pandas as pd

    from my_strategy.latent_quant.runner import _verify_ledger

    metrics = row["historical_confirmation"]["double"]["folds"][period]
    relative = f"backtests/{label}/{period}/double"
    directory = expert_fallback._within(root, root / relative)
    hashes = metrics["ledgers_sha256"]
    if (metrics["ledger_path"] != relative or metrics["sessions"] != len(dates)
            or set(hashes) != {f"{name}.parquet" for name in names}
            or metrics["decision_verification"].get("verified") is not True):
        raise ValueError(f"{period} 的双倍成本账本不完整。")
    frames = {}
    for name, digest in hashes.items():
        file = expert_fallback._within(directory, directory / name)
        if expert_fallback._sha(file) != digest:
            raise ValueError(f"{period} 的已封存账本指纹改变。")
        if file.stem in LEDGERS:
            frames[file.stem] = pd.read_parquet(file)
    try:
        verified = _verify_ledger(frames, dates, initial_cash=cash)
    except AssertionError as error:
        raise ValueError(f"{period} 的现金、净值或持仓账本无法对账。") from error
    daily = frames["daily"]
    value = float(daily["equity"].iloc[-1]) / cash - 1
    if (verified != metrics["verification"] or not isfinite(value)
            or not isclose(value, metrics["total_return"], rel_tol=1e-10, abs_tol=1e-10)
            or not isclose(float(daily["fees"].sum()), metrics["fees"], rel_tol=1e-10, abs_tol=1e-8)
            or daily["fill_count"].sum() != metrics["trade_count"]
            or len(frames["trades"]) != metrics["trade_count"]):
        raise ValueError(f"{period} 的扣费收益或交易时点无法复算。")
    return value, frames, hashes


def evaluate(study_root: Path, base: dict) -> dict:
    """Compare the development-selected trial with the original live policy on equal historical windows."""
    import pandas as pd

    from my_strategy.research_workbench import expert_bayesian_blend_study as blend
    from my_strategy.research_workbench import expert_bayesian_study as study
    from my_strategy.research_workbench import expert_decision_evidence
    from my_strategy.research_workbench.expert_blend_policy import BLEND_WEIGHT, BlendPolicy

    root = expert_fallback._within(expert_fallback.ARTIFACT_RUNS_ROOT, study_root)
    report_file = expert_fallback._within(root, root / study.REPORT)
    study_sha256 = expert_fallback._sha(report_file)
    report = expert_fallback._json(report_file)
    status = expert_fallback._json(expert_fallback._within(root, root / "status.json"))
    source = base["source_run_id"]
    identity = report["search_identity"]
    kind = report.get("search_kind", "portfolio")
    if (status.get("status") != "completed" or status.get("run_id") != root.name
            or report["run"]["run_id"] != root.name or report["run"].get("task") != study.TASK
            or report.get("schema_version") != 1 or report["study_status"] != "historical_research_only"
            or kind not in {"portfolio", BLEND_WEIGHT} or kind != identity.get("search_kind", "portfolio")
            or report["source_run_id"] != source or identity["source_run_id"] != source
            or base["arm"] != study.ARM or report["arm"] != study.ARM or identity["arm"] != study.ARM
            or report["development_folds"] != list(study.DEVELOPMENT)
            or report["confirmation_folds"] != list(study.CONFIRMATION)):
        raise ValueError("优化研究状态、来源或历史比较窗口不符。")
    archive = study._source({"source_run_id": source, "trials": identity["trials"], "seed": identity["seed"],
                             "pilot_trials": identity["pilot_trials"]}, evidence_verifier=blend._equivalent_evidence)
    if (any(identity[key] != archive.identity[key] for key in INPUT_FIELDS)
            or identity["selection_portfolio"] != base["portfolio"]
            or identity["source_report_sha256"] != base["research_report_sha256"]):
        raise ValueError("优化与当前冻结底座的数据、分数、资金或双倍费用口径不同。")
    if kind == BLEND_WEIGHT:
        bound_model = {"model_id": base["model_id"], "status": base["status"],
                       "manifest_sha256": base["fallback_manifest_sha256"]}
        if identity["production_baseline"] != bound_model or identity["blend_policy"] != BlendPolicy().identity():
            raise ValueError("优化权重未绑定已验证的生产底座。")
        space = {key: list(values) for key, values in blend.SEARCH_SPACE.items()}
        winner = _verify_trials(report, identity, space, blend.BASELINE)
        policy = BlendPolicy(winner["params"]["knn_weight_pct"])
        portfolio = archive.strategy
        names = (*blend.LEDGERS, *expert_decision_evidence.TABLES)
    else:
        space = {key: list(values) for key, values in study.SEARCH_SPACE.items()}
        winner = _verify_trials(report, identity, space, study._params(archive.strategy))
        policy = BlendPolicy()
        portfolio = replace(archive.strategy, **winner["params"])
        names = LEDGERS

    baseline = report["baseline"]
    selected = report["selected"]
    selected_label = "incumbent" if winner["number"] == baseline["number"] else "selected"
    benchmark = pd.read_parquet(archive.files["benchmark.parquet"], columns=["date", "close"])
    benchmark = benchmark.set_index(pd.to_datetime(benchmark["date"]))["close"]
    windows, returns, hashes = [], {}, {}
    cash = float(archive.config["initial_cash"])
    for period in study.CONFIRMATION:
        scope = archive.identity["score_tapes"][period]
        dates = pd.DatetimeIndex(benchmark.loc[scope["start"]:scope["end"]].index)
        if len(dates) < 2 or not dates.is_unique or not dates.is_monotonic_increasing:
            raise ValueError("冻结比较区间缺少完整交易日。")
        control_value, control, control_hashes = _verify_settlement(root, "incumbent", period, baseline, dates, cash, names)
        candidate_value, candidate, candidate_hashes = _verify_settlement(root, selected_label, period, selected, dates, cash, names)
        try:
            pd.testing.assert_frame_equal(control["daily"][list(COMPARABLE_DAILY)], candidate["daily"][list(COMPARABLE_DAILY)],
                                          check_dtype=False, check_exact=True)
        except AssertionError as error:
            raise ValueError(f"{period} 的候选与生产对照的逐日基准或交易费用不同。") from error
        original = {}
        for name in LEDGERS:
            path = expert_fallback._within(archive.predictions[period].parent,
                                          archive.predictions[period].parent / f"{study.ARM}_double_{name}.parquet")
            original[name] = expert_fallback._sha(path)
            pinned_baseline = identity.get("baseline_ledger_sha256")
            if pinned_baseline is not None and original[name] != pinned_baseline[f"{period}/double"][name]:
                raise ValueError(f"{period} 生产对照的原始账本指纹改变。")
            try:
                pd.testing.assert_frame_equal(control[name].drop(columns="run_id"), pd.read_parquet(path).drop(columns="run_id"),
                                              check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-10)
            except AssertionError as error:
                raise ValueError(f"{period} 的生产对照账本与原始冻结回测不一致。") from error
        old = archive.folds[period]["arms"][study.ARM]["execution"]["double"]["total_return"]
        if not isclose(old, control_value, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"{period} 的生产对照收益与归档不一致。")
        windows.append({"period": period, "start": scope["start"], "end": scope["end"], "sessions": len(dates)})
        returns[period] = {"baseline": control_value, "candidate": candidate_value}
        hashes[period] = {"baseline": control_hashes, "candidate": candidate_hashes, "original": original}
    if expert_fallback._sha(report_file) != study_sha256:
        raise ValueError("优化报告在比较期间发生变化。")
    return {
        "study_sha256": study_sha256, "trial_id": winner["number"], "search_kind": kind,
        "blend_policy": policy.identity(), "portfolio": asdict(portfolio), "windows": windows, "fold_returns": returns,
        "baseline_return": prod(1 + row["baseline"] for row in returns.values()) - 1,
        "candidate_return": prod(1 + row["candidate"] for row in returns.values()) - 1, "ledgers_sha256": hashes,
    }
