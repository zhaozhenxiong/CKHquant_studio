"""Shared historical SuperTrend search for the three expert optimization entries."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import version
from itertools import product
from math import prod
from pathlib import Path
from random import Random

import numpy as np
import pandas as pd

from my_strategy.core.paths import artifact_run_dir
from my_strategy.core.run_context import RunContext, create_run_context, make_run_id, stable_hash
from my_strategy.latent_quant import execution

from . import (expert_bayesian_joint_study as bayesian, expert_historical_manifest as historical, expert_personal_replay as personal, expert_replay,
               expert_trend_comparison as comparison, expert_trend_joint_study as joint,
               expert_trend_training as trend_training, latent_api)
from .runner import _write_table, write_json

TASK = "expert-trend-search"
REPORT = "reports/expert_bayesian_study.json"
JOURNAL = "trend_search_checkpoint.json"
PAUSE = "bayesian_pause.json"
MODES = {"rerank", "conditioned", "compare"}
ATR_PERIODS = (10, 14, 21)
ATR_MULTIPLIERS = (2.0, 2.5, 3.0, 3.5)
CAPS = {"max_weight": "max_weight_pct", "max_industry_weight": "max_industry_weight_pct"}
PROOF = ("knn_method", "knn_neighbor_count", "knn_nearest_distance", "knn_mean_distance")
RANKS = ("knn_rank", "multimodal_rank")


def options(raw: dict, kind: str) -> dict:
    """Normalize the public trend settings without changing legacy requests."""
    fields = {"mode", "search_atr", "variant_budget", "conditioned_run_id",
              "conditioned_model_version", "confidence_mode", *trend_training.PARAMETERS}
    if not isinstance(raw, dict) or set(raw) - fields or not isinstance(raw.get("mode"), str) or raw["mode"] not in MODES:
        raise ValueError("请选择有效的 SuperTrend 优化模式。")
    mode = raw["mode"]
    policy = trend_training.policy({"trend_training": True, **trend_training.study_parameters(raw)})
    search = raw.get("search_atr", False)
    budget = raw.get("variant_budget", 4)
    confidence = raw.get("confidence_mode", "fixed")
    if (type(search) is not bool or type(budget) is not int or not 1 <= budget <= 12
            or confidence not in ("fixed", "distance")
            or (kind != "joint" and (search or mode == "compare"))
            or (mode == "rerank" and confidence != "fixed")):
        raise ValueError("ATR 搜索仅用于联合优化，距离权重需要上行样本模型的近邻证据。")
    run_id, version = raw.get("conditioned_run_id") or None, raw.get("conditioned_model_version") or None
    if (version and not run_id) or (run_id and (mode == "rerank" or not isinstance(run_id, str)
                                                or latent_api.ID.fullmatch(run_id) is None)):
        raise ValueError("上行模型来源编号无效。")
    if version and (not isinstance(version, str) or len(version) != 64 or any(c not in "0123456789abcdef" for c in version)):
        raise ValueError("上行模型版本无效。")
    return {"mode": mode, **{key: policy[key] for key in trend_training.PARAMETERS if key in policy},
            "search_atr": search, "variant_budget": budget, "confidence_mode": confidence,
            "conditioned_run_id": run_id, "conditioned_model_version": version}


def _baseline(spec: dict) -> personal.Source:
    release = spec["production_baseline"]
    if release.get("status") != "production_fallback" or release.get("source_run_id") != spec["source_run_id"]:
        raise ValueError("SuperTrend 优化缺少可核验的混合基线版本。")
    versions = [item for item in release.get("model_versions", ()) if item.get("fold") in joint.DEVELOPMENT]
    if not versions:
        raise ValueError("当前基线缺少独立封存的开发窗。")
    start = expert_replay._day(spec.get("start") or versions[0]["valid_from"])
    end = expert_replay._day(spec.get("end") or versions[-1]["valid_through"])
    if not versions[0]["valid_from"] <= start <= end <= versions[-1]["valid_through"]:
        raise ValueError(f"SuperTrend 优化使用开发窗 {versions[0]['valid_from']} 至 {versions[-1]['valid_through']}。")
    source = comparison._source(spec["source_run_id"], release["model_version"], start, end, 1_000_000)
    if source.signature.get("model_version") != release["model_version"]:
        raise ValueError("基线评分版本在运行前发生变化。")
    return replace(source, signature={**source.signature, "full_pool_continuous": False})


def _data_contract(source: personal.Source) -> dict:
    return {name: source.signature["datasets"][name] for name in expert_replay.PANEL_FILES}


def _archive(run_id: str, version: str | None, settings: dict,
             source: personal.Source, confidence: bool) -> dict:
    root, report, config = expert_replay._source(run_id)
    proof = historical.read_manifest(root, report)
    mode = proof.get("trend_training", {})
    if (not mode or (version and proof["model_version"] != version)
            or trend_training.parameters(mode) != trend_training.parameters(settings)):
        raise ValueError("上行归档与请求的模型版本、ATR 或 EMA 参数不一致。")
    _, datasets = expert_replay._data_files(root, config)
    if datasets != _data_contract(source):
        raise ValueError("上行模型和基线的冻结价格、交易状态或名录不同。")
    dates = source.signature["requested_model_sessions"]
    if not set(dates).issubset(proof["historical_sessions"]):
        raise ValueError("上行模型评分未完整覆盖当前请求交易日。")
    if confidence:
        from pyarrow.parquet import read_schema

        for relative in proof["predictions_sha256"]:
            if not set(PROOF).issubset(read_schema(root / relative).names):
                raise ValueError("上行模型缺少逐股日近邻证据，请选择带评分来源的新版本。")
    counts = report.get("input_coverage", {}).get("trend_training", {}).get("folds", {})
    return {"source_run_id": run_id, "model_version": proof["model_version"],
            "report_sha256": proof["research_report_sha256"],
            "sample_windows": {period: stats for period, stats in counts.items() if period in joint.DEVELOPMENT}}


def _available() -> list[tuple[str, dict]]:
    candidates = (path for path in latent_api.RUNS.iterdir() if path.is_dir() and
                  ("expert-research" in path.name or "expert-trend-fit" in path.name))
    archives = []
    for folder in sorted(candidates, reverse=True):
        try:
            config = latent_api._read(folder / "config/study.json")
            if config.get("trend_training") and latent_api._worker_status(folder.name).get("status") == "completed":
                archives.append((folder.name, config))
        except (OSError, ValueError, latent_api.RouteError):
            continue
    return archives


def _find(settings: dict, available: list[tuple[str, dict]], source: personal.Source,
          confidence: bool, prediction_key: str | None = None) -> dict | None:
    parameters = trend_training.parameters(settings)
    for run_id, config in available:
        if (trend_training.parameters(config["trend_training"]) != parameters
                or (prediction_key and config.get("prediction_key") != prediction_key)):
            continue
        try:
            return _archive(run_id, None, settings, source, confidence)
        except (OSError, KeyError, ValueError, latent_api.RouteError):
            continue
    return None


def _fit_spec(source: personal.Source, settings: dict) -> dict:
    first = source.candidate.versions[0].start
    end = source.config["end"]
    args = {key: asdict(source.strategy)[key] for key in ("rebalance_days", "top_n", *CAPS)}
    return {"pool": "full", "start": first, "end": end, "sector_provider": "capco", "knn_device": "cuda",
            "commission_bps": source.config.get("commission_bps", "3"), "seed": 42, **args,
            "trend_training": True, **trend_training.study_parameters(settings),
            "trend_development_only": True}


def _atr_pairs(trend: dict, seed: int) -> list[tuple[int, float]]:
    first = (trend["atr_period"], trend["multiplier"])
    if not trend["search_atr"]:
        return [first]
    other = [pair for pair in product(ATR_PERIODS, ATR_MULTIPLIERS) if pair != first]
    Random(seed).shuffle(other)
    return [first, *other[:trend["variant_budget"] - 1]]


def _variants(spec: dict, source: personal.Source, trend: dict) -> tuple[dict, list, dict]:
    pairs = _atr_pairs(trend, spec["seed"])
    mode = trend["mode"]
    wanted = ("rerank", "conditioned") if mode == "compare" else (mode,)
    available = _available() if "conditioned" in wanted else []
    plans, searchable, reference = {"off": {"mode": "off"}}, [], {"incumbent": "off"}
    if mode == "compare":
        searchable.append("off")
    indicators = {key: trend[key] for key in trend_training.INDICATORS if key in trend}
    for number, (period, multiple) in enumerate(pairs, 1):
        settings = {"atr_period": period, "multiplier": multiple, **indicators}
        if "rerank" in wanted or number == 1:
            key = f"rerank-{number}"
            plans[key] = {"mode": "rerank", **settings}
            if number == 1:
                reference["same_pool"] = key
            if "rerank" in wanted:
                searchable.append(key)
        if "conditioned" in wanted:
            key = f"conditioned-{number}"
            plan = {"mode": "conditioned", **settings, "confidence_mode": trend["confidence_mode"]}
            need_proof = trend["confidence_mode"] == "distance"
            if number == 1 and trend["conditioned_run_id"]:
                saved = _archive(trend["conditioned_run_id"], trend["conditioned_model_version"], settings, source, need_proof)
            else:
                saved = _find(settings, available, source, need_proof)
            if saved is None:
                if spec["search_kind"] != "joint":
                    raise ValueError("请先封存覆盖所选日期的上行样本模型，或从联合优化生成该评分版本。")
                from .expert_hybrid_study import prediction_identity

                args = _fit_spec(source, settings)
                plan["fit"] = {"spec": args, "prediction_key": stable_hash(prediction_identity(args))}
            else:
                plan["archive"] = saved
            plans[key] = plan
            searchable.append(key)
            if number == 1:
                reference["conditioned"] = key
                if need_proof:
                    fixed = "conditioned-fixed"
                    plans[fixed] = dict(plan, confidence_mode="fixed", reuse=key)
                    reference["conditioned_fixed"] = fixed
    return plans, searchable, reference


def _base_parameters(source: personal.Source) -> dict:
    result = joint._base_parameters(source, "off")
    result.pop("variant")
    return result


def _search_space(spec: dict, base: dict) -> dict:
    grid = dict(joint.SEARCH_SPACE)
    for name, bounds in spec.get("position_caps", {}).items():
        grid[CAPS[name]] = tuple(range(bounds["min_pct"], bounds["max_pct"] + 1, bounds["step_pct"]))
    for name, value in base.items():
        if ((spec["search_kind"] == "portfolio" and name == "knn_weight_pct") or
                (spec["search_kind"] == "blend_weight" and name != "knn_weight_pct")):
            grid[name] = (value,)
    return {name: list(items) for name, items in grid.items()}


def _windows(source: personal.Source) -> dict:
    windows = comparison._windows(source.timeline.requested, source.timeline)
    if any(len(days) < 2 for days in windows.values()):
        raise ValueError("选定日期在某个开发折内不足两个交易日，请调整边界。")
    return windows


def _dependencies() -> dict:
    paths = [Path(__file__), Path(expert_replay.__file__), Path(execution.__file__), Path(joint.__file__),
             Path(trend_training.__file__), Path(__file__).with_name("expert_trend_knn_confidence.py"), Path(bayesian.__file__)]
    return {path.name: expert_replay._sha(path) for path in paths} | {
        "latent_quant/data.py": expert_replay._sha(Path(execution.__file__).with_name("data.py")),
    }


def search_identity(spec: dict) -> dict:
    trend = options(spec["trend"], spec["search_kind"])
    base = _baseline(spec)
    manual = spec.get("symbols", [])
    if manual and (missing := sorted(set(manual) - set(base.roster.index))):
        raise ValueError(f"没有共同冻结评分的股票包括 {'、'.join(missing[:12])}。")
    window = comparison._period(base.timeline.requested)
    plans, searchable, references = _variants(spec, base, trend)
    if trend["search_atr"] and len(searchable) > spec["trials"]:
        raise ValueError(f"本次有 {len(searchable)} 个趋势候选，需要至少相同数量的试验。")
    baseline = _base_parameters(base)
    scope = {"request_start": base.signature["start"], "request_end": base.signature["end"],
             "actual_start": window["start"], "actual_end": window["end"], "sessions": window["sessions"],
             "pool": spec.get("pool", "full"), "symbols": manual, "production_eligible": False}
    return {"schema_version": 1, "source_run_id": spec["source_run_id"], "baseline_version": base.signature["model_version"],
            "search_kind": spec["search_kind"], "scope": scope, "trend": trend, "variants": plans,
            "searchable": searchable, "references": references, "baseline_parameters": baseline,
            "search_space": _search_space(spec, baseline), "position_caps": spec.get("position_caps", {}),
            "atr_search_space": {"period": list(ATR_PERIODS), "multiplier": list(ATR_MULTIPLIERS)} if trend["search_atr"] else None,
            "windows": {name: comparison._period(days) for name, days in _windows(base).items()},
            "datasets": _data_contract(base), "baseline_files": base.signature["source_files"],
            "execution_evidence": execution.execution_evidence_identity(), "dependencies_sha256": _dependencies(),
            "sampler": {"name": "seeded_tpe", "version": version("optuna"), "startup_trials": 6},
            "objective": "median_development_double_cost_excess_return", "trials": spec["trials"], "seed": spec["seed"]}


def preview(spec: dict, identity: dict | None = None) -> dict:
    identity = search_identity(spec) if identity is None else identity
    scope = identity["scope"]
    fields = ("search_kind", "start", "end", "pool", "symbols", "position_caps", "trials", "seed", "trend")
    return {"settings": {key: spec[key] for key in fields if key in spec} | {"research_only": True}, "scope": scope, "windows": identity["windows"],
            "search_space": identity["search_space"], "position_caps": identity["position_caps"],
            "development_folds": list(identity["windows"]), "confirmation_folds": [], "trend": identity["trend"],
            "trend_variants": identity["variants"],
            "estimated_retrains": sum("fit" in item and "reuse" not in item for item in identity["variants"].values()),
            "atr_search_space": identity["atr_search_space"], "samples": _sample_preview(spec, identity)}


def _sample_preview(spec: dict, identity: dict) -> dict:
    from .expert_config import START
    from .expert_research import plan_expert_calendar

    base = _baseline(spec)
    plans = identity["variants"]
    panel = pd.read_parquet(base.candidate.files["panel.parquet"], columns=[
        "date", "stock", "high", "low", "close", "st_direction", "signal_eligible", "target", "label_end",
    ])
    sessions = base.timeline.benchmark.index
    selected = panel["stock"].isin(identity["scope"]["symbols"]) if identity["scope"]["symbols"] else True
    eligible = panel["signal_eligible"].eq(True) & selected
    samples, flags = {}, {}
    for key, plan in plans.items():
        if plan["mode"] == "off" or "reuse" in plan:
            continue
        if "archive" in plan:
            samples[key] = plan["archive"]["sample_windows"]
            continue
        parameters = trend_training.parameters(plan)
        key_tuple = tuple(parameters.values())
        if key_tuple not in flags:
            flags[key_tuple] = trend_training.direction(panel, sessions, **parameters).eq(1)
        rising = flags[key_tuple]
        if "fit" in plan:
            args = plan["fit"]["spec"]
            calendar = sessions[sessions >= pd.Timestamp(START)]
            windows = plan_expert_calendar(calendar, args)
            records = {window.period: trend_training.fold_counts(panel, window, rising)
                       for window in windows if window.period in joint.DEVELOPMENT}
            for period, counts in records.items():
                trend_training.validate_fold(period, counts)
            samples[key] = records
        else:
            samples[key] = {}
            for name, days in _windows(base).items():
                before = eligible & panel["date"].isin(days)
                after = before & rising
                samples[key][name] = {"evaluation": {"before_rows": int(before.sum()), "after_rows": int(after.sum()),
                                                      "before_dates": panel.loc[before, "date"].nunique(),
                                                      "after_dates": panel.loc[after, "date"].nunique()}}
    return samples


def resume_identity(run_id: str, spec: dict) -> dict:
    state = latent_api._read(latent_api._run_folder(run_id) / JOURNAL)
    identity = state.get("identity") or spec.get("input_identity") or search_identity(spec)
    if (identity != spec.get("input_identity", identity) or identity.get("dependencies_sha256") != _dependencies()
            or identity.get("sampler", {}).get("version") != version("optuna")
            or identity.get("execution_evidence") != execution.execution_evidence_identity()):
        raise ValueError("优化程序或撮合证据已变更，无法恢复该任务。")
    return identity


def _anchors(identity: dict) -> list[dict]:
    choices = identity["searchable"]
    grid = identity["search_space"]
    base = identity["baseline_parameters"]
    anchors = {name: value if value in grid[name] else grid[name][0] for name, value in base.items()}
    result = [{"variant": key, **anchors} for key in choices]
    if len(grid["knn_weight_pct"]) > 1:
        result.extend({"variant": key, **anchors, "knn_weight_pct": weight}
                      for weight in (0, 100) for key in choices)
    return list({tuple(item.values()): item for item in result}.values())


def _proposals(identity: dict) -> list[dict]:
    choices = identity["searchable"]
    grid = identity["search_space"]
    result = _anchors(identity)
    dimensions = (choices, *grid.values())
    cardinality = prod(map(len, dimensions))
    sampled = Random(identity["seed"]).sample(range(cardinality), min(cardinality, identity["trials"] + len(result)))

    def decode(index: int) -> dict:
        values = []
        for dimension in reversed(dimensions):
            index, offset = divmod(index, len(dimension))
            values.append(dimension[offset])
        return dict(zip(("variant", *grid), reversed(values), strict=True))

    observed = set()
    trials = []
    vectors = (*result, *(decode(index) for index in sampled))
    for trial in vectors:
        key = (trial["variant"], *(trial[name] for name in grid))
        if key not in observed:
            observed.add(key)
            trials.append(trial)
        if len(trials) >= identity["trials"]:
            break
    return trials


def _resolve_fit(plan: dict, source: personal.Source, saved: dict | None) -> dict:
    confident = plan.get("confidence_mode") == "distance"
    if saved or plan.get("archive"):
        claim = saved or plan["archive"]
        archive = _archive(claim["source_run_id"], claim["model_version"], plan, source, confident)
        if archive != claim:
            raise ValueError("恢复任务时历史评分来源发生变化。")
        return archive
    from . import expert_hybrid_study

    fit = plan["fit"]
    if (found := _find(plan, _available(), source, confident, fit["prediction_key"])) is not None:
        return found
    fit_spec = fit["spec"]
    if stable_hash(expert_hybrid_study.prediction_identity(fit_spec)) != fit["prediction_key"]:
        raise ValueError("上行训练代码或冻结行情在提交后发生变化。")
    child = make_run_id("expert-trend-fit", fit_spec["end"])
    expert_hybrid_study.run(run_id=child, spec=fit_spec)
    return _archive(child, None, plan, source, confident)


def _conditioned(source: personal.Source, archive: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = comparison._source(archive["source_run_id"], archive["model_version"], source.signature["start"],
                               source.signature["end"], source.signature["initial_cash"])
    frame, _, dates, _, scores = personal._common_tape(train)
    if not dates.equals(source.timeline.requested):
        raise ValueError("上行评分交易日与已封存优化区间不同。")
    return frame, scores


def _rank(scores: pd.DataFrame, active: pd.Series) -> pd.DataFrame:
    ranks = {}
    for expert in ("knn", "multimodal"):
        values = scores[f"{expert}_q50"]
        valid = scores[f"{expert}_rank"].between(0, 1, inclusive="right") & np.isfinite(values)
        ranks[f"{expert}_rank"] = values.where(active & valid).groupby(scores["date"]).rank(method="average", pct=True)
    return pd.DataFrame(ranks, index=scores.index)


def _rising(source: personal.Source, frame: pd.DataFrame, settings: dict) -> pd.Series:
    parameters = trend_training.parameters(settings)
    if parameters == trend_training.parameters({}):
        return frame["st_direction"].eq(1)
    panel = pd.read_parquet(source.candidate.files["panel.parquet"], columns=["date", "stock", "high", "low", "close", "st_direction"])
    flags = trend_training.direction(panel, source.timeline.benchmark.index, **parameters).eq(1)
    key = pd.MultiIndex.from_frame(panel[comparison.KEYS])
    return pd.Series(flags.to_numpy(), index=key).reindex(pd.MultiIndex.from_frame(frame[comparison.KEYS])).set_axis(frame.index)


def _build_rank_tape(plan: dict, archive: dict | None, base: personal.Source, frame: pd.DataFrame,
                     original: pd.DataFrame, selected: pd.Series) -> pd.DataFrame:
    mode = plan["mode"]
    if mode == "off":
        return original.loc[selected, list(RANKS)].reset_index(drop=True)
    if mode == "rerank":
        active = _rising(base, frame, plan) & selected
        return _rank(original, active).loc[selected].reset_index(drop=True)
    trained_frame, scores = _conditioned(base, archive)
    if not frame[comparison.KEYS].equals(trained_frame[comparison.KEYS]) or not scores[comparison.KEYS].equals(frame[comparison.KEYS]):
        raise ValueError("上行模型评分与基线的共同股票日不能逐行对齐。")
    ranks = (_rank(scores, trained_frame["conditioned_st_direction"].eq(1) & selected)
             if not selected.all() else scores[list(RANKS)].copy())
    for column in PROOF:
        if column in scores:
            ranks[column] = scores[column]
    return ranks.loc[selected].reset_index(drop=True)


def _score(tape: pd.DataFrame, weight: int, plan: dict) -> tuple[pd.Series, dict]:
    if plan.get("confidence_mode") == "distance":
        from .expert_trend_knn_confidence import confidence_score

        score, fraction = confidence_score(tape["knn_rank"], tape["multimodal_rank"], tape, knn_weight_pct=weight)
        mode = "distance"
    else:
        score = joint._score(tape, weight)
        fraction = pd.Series(float(weight) / 100, index=tape.index)
        if weight not in (0, 100):
            fraction = fraction.where(tape["multimodal_rank"].notna(), 1.0)
        mode = "fixed"
    qualified = score.notna()
    proof = {"mode": mode, "scored_stock_days": int(qualified.sum()),
             "mean_effective_knn_weight": float(fraction.loc[qualified].mean()) if qualified.any() else None}
    if "knn_method" in tape:
        proof["score_origins"] = tape.loc[qualified, "knn_method"].value_counts().astype(int).to_dict()
    return score, proof


def run(*, run_id: str, spec: dict) -> Path | None:
    """Hold a deterministic trial journal and keep model fitting separate from account replay."""
    import optuna

    root = artifact_run_dir(run_id)
    identity = resume_identity(run_id, spec)
    state = latent_api._read(root / JOURNAL)
    source = _baseline(spec)
    if (source.signature["model_version"] != identity["baseline_version"] or _data_contract(source) != identity["datasets"]
            or source.signature["source_files"] != identity["baseline_files"]):
        raise ValueError("优化使用的冻结基线与提交时不同。")
    trials = _proposals(identity)
    if state:
        ctx = RunContext(**state["run"])
    else:
        ctx = create_run_context(task=TASK, as_of_date=identity["scope"]["actual_end"], config=identity,
                                 data_version=stable_hash(identity["datasets"]), seed=identity["seed"], run_id=run_id)
        state = {"identity": identity, "run": ctx.to_dict(), "fits": {}, "tapes": {}, "trials": [], "settled": {}}
        write_json(root / JOURNAL, state)

    def status(phase: str, message: str, value: str = "running") -> None:
        write_json(root / "status.json", {"run_id": run_id, "status": value, "phase": phase, "message": message,
                  "progress": {"completed": len(state["trials"]), "total": len(trials)}})

    def paused() -> bool:
        if (root / PAUSE).is_file():
            status("paused", "已保存上行评分版本和试验，可从同一份数据恢复。", "paused")
            return True
        return False

    status("verify_inputs", "正在核验开发窗、点时股票池和冻结评分。")
    if paused():
        return None
    frame, market, days, benchmark, original = personal._common_tape(source)
    windows = _windows(source)
    selected = frame["stock"].isin(identity["scope"]["symbols"]) if identity["scope"]["symbols"] else pd.Series(True, index=frame.index)
    execution_frame = frame.loc[selected, [key for key in execution._EXECUTION_COLUMNS if key in frame]].reset_index(drop=True)
    if execution_frame.empty:
        raise ValueError("所选日期内没有选定股票的冻结交易记录。")
    keys = pd.util.hash_pandas_object(execution_frame[comparison.KEYS], index=False).to_numpy()
    fingerprint = sha256(keys.tobytes()).hexdigest()
    if state.setdefault("row_order_sha256", fingerprint) != fingerprint:
        raise ValueError("续跑时交易面板的股票日顺序发生变化。")
    write_json(root / JOURNAL, state)
    tape = joint.Tape(execution_frame, market, benchmark, windows)
    ranks = {}
    for key, entry in identity["variants"].items():
        if paused():
            return None
        if shared := entry.get("reuse"):
            ranks[key] = ranks[shared]
            continue
        if locked := state["tapes"].get(key):
            path = expert_replay._file(root, locked["path"])
            if expert_replay._sha(path) != locked["sha256"]:
                raise ValueError("续跑使用的原生评分文件发生变化。")
            ranks[key] = pd.read_parquet(path)
            if not execution_frame[comparison.KEYS].equals(ranks[key][comparison.KEYS]):
                raise ValueError("封存评分的股票日顺序与回放行情不一致。")
            continue
        archive = None
        if entry["mode"] == "conditioned":
            status("training_variant", f"正在核验或训练 ATR({entry['atr_period']}) × {entry['multiplier']} 上行评分。")
            archive = _resolve_fit(entry, source, state["fits"].get(key))
            state["fits"][key] = archive
            write_json(root / JOURNAL, state)
        ranks[key] = execution_frame[comparison.KEYS].join(_build_rank_tape(entry, archive, source, frame, original, selected))
        path = ctx.subdir("features") / f"trend-{key}.parquet"
        _write_table(path, ranks[key])
        state["tapes"][key] = {"path": path.relative_to(root).as_posix(), "sha256": expert_replay._sha(path)}
        write_json(root / JOURNAL, state)

    market_evidence = execution.load_market_evidence()

    def evaluate(params: dict, cost: str, label: str, *, ledger: bool = False) -> dict:
        variant = params["variant"]
        rank = ranks[variant]
        score, proof = _score(rank, params["knn_weight_pct"], identity["variants"][variant])
        result = joint._evaluate(ctx, tape, source, rank, params, cost, label, market_evidence,
                                 persist_ledgers=ledger, scores=score)
        result["scoring"] = proof
        if ledger:
            whole = replace(tape, windows={"continuous": days})
            result["aggregate"] = joint._evaluate(ctx, whole, source, rank, params, cost, f"{label}-continuous", market_evidence,
                                                  persist_ledgers=True, scores=score)["folds"]["continuous"]["metrics"]
        return result

    if "anchor" not in state:
        anchor = {"variant": "off", **identity["baseline_parameters"]}
        state["anchor"] = evaluate(anchor, "double", "baseline-eligibility")
        write_json(root / JOURNAL, state)
    anchors = _anchors(identity)
    grid = {"variant": identity["searchable"], **identity["search_space"]}
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(
        seed=identity["seed"], n_startup_trials=identity["sampler"]["startup_trials"],
    ))
    observed = set()
    for index in range(1, len(trials) + 1):
        if paused():
            return None
        method = "anchor" if index <= len(anchors) else "tpe"
        if method == "anchor":
            study.enqueue_trial(anchors[index - 1])
        try:
            suggestion, params = bayesian._next_trial(study, observed, grid)
        except ValueError:
            unused = next(item for item in trials if tuple(item.values()) not in observed)
            study.enqueue_trial(unused)
            suggestion, params = bayesian._next_trial(study, observed, grid)
            method = "seeded_fallback"
        observed.add(tuple(params.values()))
        if index <= len(state["trials"]):
            saved = state["trials"][index - 1]
            if saved["params"] != params or saved["objective"] != saved["development"]["double"]["median_excess_return"]:
                raise ValueError("已封存的调优参数或总分与续跑请求不一致。")
            study.tell(suggestion, saved["objective"])
            continue
        status("bayesian_trials", f"正在回测第 {index}/{len(trials)} 组趋势、权重和组合参数。")
        dev = evaluate(params, "double", f"trial-{index}")
        risk = joint._eligible_drawdown(dev["worst_max_drawdown"], state["anchor"]["worst_max_drawdown"])
        state["trials"].append({"number": index, "params": params, "objective": dev["median_excess_return"],
                                "method": method,
                                "drawdown_eligible": risk, "development": {"double": dev}})
        study.tell(suggestion, dev["median_excess_return"])
        write_json(root / JOURNAL, state)
    qualified = [row for row in state["trials"] if row["drawdown_eligible"]]
    leader = max(qualified or state["trials"], key=lambda row: (row["objective"], -row["number"]))
    refs = {label: {"variant": key, **identity["baseline_parameters"]} for label, key in identity["references"].items()}
    for label, params in (refs | {"selected": leader["params"]}).items():
        for cost in comparison.COSTS:
            if paused():
                return None
            entry = state["settled"].setdefault(label, {"params": params, "development": {}})
            if cost not in entry["development"]:
                status("development_ledger", "正在封存同口径的连续净值和逐折双成本账本。")
                entry["development"][cost] = evaluate(params, cost, label, ledger=True)
                write_json(root / JOURNAL, state)
    if execution.execution_evidence_identity() != identity["execution_evidence"]:
        raise ValueError("调优期间撮合证据发生变化。")
    path = root / REPORT
    write_json(path, {"run": state["run"], "trend": identity["trend"], "study_status": "trend_research_only",
                      "search_kind": identity["search_kind"], "source_run_id": identity["source_run_id"],
                      "scope": identity["scope"], "windows": identity["windows"], "search_space": identity["search_space"],
                      "search_identity": identity, "production_eligible": False, "drawdown_qualified": bool(qualified),
                      "baseline": state["settled"]["incumbent"], "selected": leader | state["settled"]["selected"],
                      "comparisons": {name: state["settled"][name] for name in refs}, "trials": state["trials"],
                      "model_versions": state["fits"], "score_tapes": state["tapes"]})
    status("complete", "SuperTrend 历史研究和同口径对照已封存。", "completed")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True, help="使用专家优化预检的请求 JSON")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    from .expert_api import _bayesian_request
    import json

    spec, identity, cutoff = _bayesian_request(latent_api._read(args.spec))
    if not spec.get("trend"):
        parser.error("请提供启用 SuperTrend 的优化请求。")
    if args.preview:
        print(json.dumps(preview(spec, identity), ensure_ascii=False, indent=2))
    else:
        print(run(run_id=args.run_id or make_run_id(TASK, cutoff), spec=spec | {"input_identity": identity}))


if __name__ == "__main__":
    main()
