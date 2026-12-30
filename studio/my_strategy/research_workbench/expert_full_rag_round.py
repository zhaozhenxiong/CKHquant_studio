"""Run five full-pool studies on common development evidence and freeze one candidate."""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from pathlib import Path
from dataclasses import asdict, replace
from datetime import date

import pandas as pd

from my_strategy.core.paths import artifact_run_dir
from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.model_registry import expert_full_rag_release

from . import expert_full_rag_panel as panel, expert_full_rag_study as study, expert_replay, latent_api
from . import expert_promotion_policy as promotion
from .data_update import trading_sessions
from .evidence_build import _lock
from .rag_shadow import _now
from .runner import write_json


SCHEMA = "khquant_expert_full_rag_round_v1"
DIRECT_RANKING = "development_winner_v1"
TASK = "expert-full-rag-round"
REPORT = "reports/expert_full_rag_round.json"
SELECTION = "config/expert_full_rag_round.json"
CONFIRMATION_SESSIONS = 20
DEFAULT_TRIALS = 8
WEIGHT_POLICY = expert_full_rag_release.WEIGHT_POLICY
AUTO_WEIGHTS = (0, 5, 10, 15, 16, 20, 25, 30)
COMPARISON_COST = "double"
ENTRYPOINTS = ("single", "trend", "blend_weight", "portfolio", "joint")
ROTATION = {"rotation_batches": 4, "locked_band": .02}


def rotation_options(model: dict) -> dict:
    """Read only the verified schedule. Never silently downshift a P7 receipt to equal weights."""
    if "rotation" not in model and "rotation_expert" not in model:
        return {}
    if model.get("rotation") != ROTATION or not model.get("rotation_expert"):
        raise ValueError("四批轮动的调仓机制与升级专家必须一同封存。")
    return ROTATION.copy()


def _paired_panels(arguments: dict) -> dict[str, str]:
    modes = ("standard", "trend")
    available = {}
    catalog = None
    for mode in modes:
        source = arguments[f"{mode}_run_id"]
        pinned = arguments[f"{mode}_panel_id"]
        if pinned:
            available[mode] = [panel.metadata(pinned)]
        else:
            if catalog is None:
                catalog = panel.catalog()
            available[mode] = [panel.metadata(item["run_id"]) for item in catalog
                               if item["source_run_id"] == source]
    bindings = ("scope", "windows", "source_files", "scores_sha256", "index_revision")
    revision = panel.index_revision() if not any(arguments[f"{mode}_panel_id"] for mode in modes) else None
    for standard in available["standard"]:
        for trend in available["trend"]:
            if (all(standard[key] == trend[key] for key in bindings)
                    and (revision is None or standard["index_revision"] == revision)):
                return {"standard": standard["run_id"], "trend": trend["run_id"]}
    revision = panel.index_revision()
    rebuilt = {}
    for mode in modes:
        pinned = arguments[f"{mode}_panel_id"]
        if pinned and available[mode][0]["index_revision"] != revision:
            raise ValueError("指定的历史 RAG 分数归档没有同索引的另一份训练绑定。")
        rebuilt[mode] = pinned or panel.build(source_run_id=arguments[f"{mode}_run_id"],
                                              expected_revision=revision)["run_id"]
    return rebuilt

def _source(source: str, panel_id: str, mode: str) -> tuple[dict, Path, dict, dict]:
    spec = {"source_run_id": source, "rag_panel_run_id": panel_id, "search_kind": "joint", "trials": 1}
    resolved = study._source(spec)
    identity = resolved[0]
    if identity["mode"] != mode or identity.get("expert_mix") != study.EXPERT_MIX:
        raise ValueError("全量轮次需要普通版与 SuperTrend 版两个固定 68/32 的完整训练来源。")
    return resolved


def _windows(identity: dict) -> dict:
    return {name: {key: identity["windows"][name][key] for key in ("start", "end", "sessions")}
            for name in study.DEVELOPMENT}


def _bounds(standard: dict, trend: dict) -> None:
    evidence = ("scope", "source_files", "scores_sha256", "rag_index_revision", "initial_cash",
                "expense_model", "cost_multipliers", "execution_evidence")
    if any(standard[key] != trend[key] for key in evidence) or _windows(standard) != _windows(trend):
        raise ValueError("普通与趋势模型的开发交易日、RAG 分数、冻结市场或执行费用不一致。")


def _source_receipt(identity: dict, root: Path, report: dict) -> dict:
    folds = expert_replay._reported_folds(report)
    latest = max(folds, key=lambda fold: fold["evaluation_end"])["period"]
    forecast = f"backtests/{latest}/{study.ARM}_predictions.parquet"
    forecast_file = expert_replay._file(root, forecast)
    manifest = latent_api._read(expert_replay._file(root, study.expert_research.PREDICTION_EVIDENCE))
    expected = manifest["files"][forecast]
    forecast_sha = expert_replay._sha(forecast_file)
    if forecast_sha != expected["sha256"] or forecast_file.stat().st_size != expected["size_bytes"]:
        raise ValueError("末折专家预测与冻结训练清单不一致。")
    hybrid = expert_replay._file(root, f"models/{latest}/hybrid.json")
    return {key: identity[key] for key in ("mode", "source_run_id", "source_config_sha256", "source_sha256",
                                           "rag_panel_run_id", "scores_sha256", "rag_index_revision")} | {
        "max_fit_end": max(expert_replay._fit_end(fold) for fold in folds),
        "market_sources": identity["source_files"], "predictions_sha256": forecast_sha,
        "hybrid_sha256": expert_replay._sha(hybrid),
    }


def _trial_grid(standard: dict, *, joint: bool) -> dict:
    return {name: values for name, values in standard["search_space"].items() if name != "blend" or joint}


def _search(*, replay, standard: dict, trials: int, seed: int, point: dict, joint: bool, score,
            previous: list[dict]) -> list[dict]:
    import optuna

    grid = _trial_grid(standard, joint=joint)
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=study.portfolio.STARTUP_TRIALS)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler_study = optuna.create_study(direction="maximize", sampler=sampler)
    control = point | {"blend": f"{point['knn_weight_pct']}:{point['rag_weight_pct']}"}
    queued = {name: control[name] if control[name] in values else values[0] for name, values in grid.items()}
    sampler_study.enqueue_trial(queued)
    seen, outcomes = set(), []
    variant = standard | {"fixed_blend": {name: point[name] for name in study.BASE_BLEND}}
    # Retain the inherited control once per search. Reserve all other draws for
    # settings this mode has not tested in a preceding arm of the same round.
    for params in previous:
        values = params | {"blend": f"{params['knn_weight_pct']}:{params['rag_weight_pct']}"}
        if (all(values[key] in domain for key, domain in grid.items())
                and study._params(variant, {key: values[key] for key in grid}) == params):
            seen.add(tuple(values[key] for key in grid))
    seen.discard(tuple(queued.values()))
    capacity = math.prod(len(set(domain)) for domain in grid.values())
    for index in range(min(trials, capacity - len(seen))):
        trial, sampled = study._next(sampler_study, grid, seen)
        evaluated = score(replay, study._params(variant, sampled))
        sampler_study.tell(trial, evaluated.get("search_objective", evaluated["development_net_return"]))
        seen.add(tuple(sampled.values()))
        phase = "inherited" if not index else "startup" if index < study.portfolio.STARTUP_TRIALS else "adaptive"
        skipped = trial.number - (outcomes[-1]["trial_number"] + 1 if outcomes else 0)
        outcomes.append(evaluated | {"sampling": phase, "trial_number": trial.number, "pruned_duplicates": skipped})
    return outcomes


def _known_development(windows: dict, current: dict) -> bool:
    if not isinstance(windows, dict):
        return False
    for period in study.DEVELOPMENT:
        record = windows.get(period)
        if not isinstance(record, dict) or not isinstance(record.get("end"), str):
            return False
        try:
            end = date.fromisoformat(record["end"])
        except ValueError:
            return False
        if end.isoformat() != record["end"] or record["end"] > current[period]["end"]:
            return False
    return True


def _manual_inputs(rows: list[dict], identity: dict, roster_sha: str) -> list[dict]:
    """Carry parameters only. Reject future development windows or incompatible universes."""
    proposals = []
    for row in rows:
        result = {key: value for key, value in row.items() if key != "manifest"}
        proposals.append(result)
        if result.get("reason"):
            continue
        manifest = row.get("manifest")
        if (not isinstance(manifest, dict)
                or not all(isinstance(manifest.get(key), dict) for key in
                           ("search_identity", "selected_params", "universe", "source_expert"))
                or manifest.get("variant") not in ("blend_weight", "portfolio", "joint")
                or not isinstance(manifest["source_expert"].get("source_run_id"), str)
                or not manifest["source_expert"]["source_run_id"]):
            result["reason"] = "手动策略包的参数或来源记录不完整。"
            continue
        source = manifest["search_identity"]
        params = manifest["selected_params"]
        grid = identity["search_space"]
        if (source.get("expert_mix") != study.EXPERT_MIX or source.get("mode") not in ("standard", "supertrend")
                or source.get("scope") != identity["scope"] or manifest["universe"].get("fingerprint") != roster_sha):
            result["reason"] = "股票池或专家融合口径不兼容。"
        elif not _known_development(source.get("windows"), identity["windows"]):
            result["reason"] = "手动参数使用了更晚或未知的开发窗口。"
        elif (set(params) != set(study.BASELINE) or any(type(p) not in (int, float) for p in params.values())
              or params["knn_weight_pct"] != 68
              or f"68:{params['rag_weight_pct']}" not in grid["blend"]
              or any(params[k] not in grid[k] for k in study.PARAMS)):
            result["reason"] = "手工赢家超出本轮参数范围。"
        else:
            result.update(entrypoint=manifest["variant"], mode=source["mode"], params=params,
                          source_run_id=manifest["source_expert"]["source_run_id"])
    return proposals


def search_summary(ranked: list[dict], trials: int, manual: list[dict]) -> dict:
    rows = [r for winner in ranked for r in winner["trials"]]
    unique = {(r["mode"], stable_hash(r["params"])) for r in rows}
    replayed = sum("manual_package_id" in r for r in rows)
    return {"trials_per_search": trials, "startup_trials": study.portfolio.STARTUP_TRIALS,
            "adaptive_trials": sum(r.get("sampling") == "adaptive" for r in rows),
            "inherited_trials": sum(r.get("sampling") == "inherited" for r in rows),
            "unique_trials": len(unique), "total_trials": len(rows), "duplicates": len(rows) - len(unique),
            "pruned_duplicates": sum(r.get("pruned_duplicates", 0) for r in rows),
            "manual_replayed": replayed, "manual_skipped": len(manual) - replayed}


def _quality(replay, *, transform=None) -> dict:
    frames, sessions = [], []
    for name in study.DEVELOPMENT:
        tape = replay.tapes(name)
        scores = transform(name, tape.scores) if transform else tape.scores
        frames.append(scores[["date", "stock", "knn_rank", "multimodal_rank"]])
        sessions.extend(tape.sessions)
    measured = promotion.quality(pd.concat(frames, ignore_index=True), pd.DatetimeIndex(sessions))
    return measured | {"knn_weights": promotion.choices(measured)}


def _rank_trials(groups: dict, daily: dict, incumbent: dict, sources: dict) -> None:
    """Rank distinct policies using only development ledgers, never confirmation performance."""
    from . import evolution_review as review

    unique = {}
    trials = [item for group in groups.values() for item in group]
    for trial in trials:
        key = (trial["mode"], *sorted(trial["params"].items()))
        unique.setdefault(key, trial)
    metrics = []
    for i, (key, trial) in enumerate(unique.items()):
        frame = daily[key]
        row = review._metrics(trial | {"entrypoint": "joint"}, frame, list(unique.values()))
        source = sources[trial["mode"]]
        portfolio = asdict(replace(study.BASE_PORTFOLIO, **{key: trial["params"][key] for key in study.PARAMS}))
        same = (incumbent.get("source_run_id") == source["source_run_id"]
                and incumbent.get("params") == trial["params"] and not incumbent.get("rotation")
                and (not incumbent.get("portfolio") or incumbent["portfolio"] == portfolio)
                and (not trial["params"]["rag_weight_pct"] or incumbent.get("scores_sha256") == source["scores_sha256"]))
        row.update(name=str(i), matches_incumbent=same)
        metrics.append(row)
    by_key = dict(zip(unique, metrics, strict=True))
    review._scores(metrics, list(unique.values()))
    for trial in trials:
        row = by_key[(trial["mode"], *sorted(trial["params"].items()))]
        trial["selection_score"] = row["score"]
        trial["selection_metrics"] = {key: row[key] for key in (*promotion.WEIGHTS, "neighbors")}
        trial["matches_incumbent"] = row["matches_incumbent"]


def _legacy_selection_order(row: dict) -> tuple:
    # Old rounds nominated a challenger even when the incumbent scored higher.
    return (row["matches_incumbent"], -row["selection_score"], -row["development_net_return"])


def _selection_order(row: dict) -> tuple:
    """Use incumbent identity only to resolve an exact tie on all four criteria."""
    metrics = row["selection_metrics"]
    return (-row["selection_score"], -row["development_net_return"], -metrics["drawdown"],
            metrics["turnover"], not row["matches_incumbent"])


def _select(standard, trend, sources: dict, *, trials: int, seed: int, status, manual=(),
            weights=study.RAG_WEIGHTS, quality: dict | None = None, incumbent: dict | None = None,
            direct: bool = False) -> tuple[list[dict], dict]:
    order = _selection_order if direct else _legacy_selection_order
    cached = {}
    groups = {name: [] for name in ENTRYPOINTS}
    daily = {}
    mixes = {mode: quality[mode]["knn_weights"] if quality else [68] for mode in sources}
    total = sum(len(mix) * (len(weights) + 1) + 2 * trials for mix in mixes.values()) + 1 + len(manual) + int(direct)

    def score(replay, params: dict) -> dict:
        key = (replay.mode, *sorted(params.items()))
        if key not in cached:
            count = len(cached) + 1
            status("development", f"正在复验全量合格股参数，第 {count} 组，最多 {total} 组。", count, total)
            frames = []
            result = replay.summary(study.DEVELOPMENT, params, COMPARISON_COST,
                                    **({"development_daily": frames} if quality else {}))
            cached[key] = {"mode": replay.mode, "params": params, "development_net_return": study._objective(result),
                           "development_folds": result["folds"]}
            if quality:
                daily[key] = pd.concat(frames, ignore_index=True)
                metrics = result["aggregate"]
                # The TPE proposal uses a fixed risk-adjusted objective. Final ranks use all seven axes.
                cached[key]["search_objective"] = (metrics["median_excess_return"] + metrics["worst_drawdown"]
                                                   - metrics["mean_daily_turnover"])
        return cached[key]

    def winner(rows):
        if "selection_score" in rows[0]:
            return min(rows, key=order)
        return max(rows, key=lambda item: item.get("search_objective", item["development_net_return"]))

    default = study.PORTFOLIO_BASELINE | study.DEFAULT_BLEND
    for replay, entry in ((standard, "single"), (trend, "trend")):
        mix = mixes[replay.mode]
        if not mix:
            del groups[entry]
            continue
        groups[entry].extend(score(replay, default | {"knn_weight_pct": k}) for k in mix)
        grid = sources[replay.mode]
        points = [score(replay, default | {"knn_weight_pct": k, "rag_weight_pct": weight})
                  for k in mix for weight in weights]
        for name in ("blend_weight", "portfolio", "joint"):
            for item in manual:
                if not item.get("reason") and item["entrypoint"] == name and item["mode"] == replay.mode:
                    points.append(score(replay, item["params"]) | {"manual_package_id": item["package_id"]})
            groups[name].extend(points)
            if name != "joint":
                joint = name == "portfolio"
                points = _search(replay=replay, standard=grid, trials=trials, seed=seed + int(joint),
                                 point=winner(points)["params"], joint=joint, score=score,
                                 previous=[r["params"] for r in cached.values() if r["mode"] == replay.mode])

        # A sampled grid need not contain the incumbent. Include it once when
        # its frozen source, development inputs and parameters are comparable.
        if (direct and incumbent and not incumbent.get("rotation")
                and incumbent.get("source_run_id") == grid["source_run_id"]):
            params = incumbent["params"]
            if (params["knn_weight_pct"] in mix and set(params) == set(study.BASELINE)
                    and (not params["rag_weight_pct"] or (params["rag_weight_pct"] in weights
                         and incumbent.get("scores_sha256") == grid["scores_sha256"]))
                    and all(params[k] in grid["search_space"][k] for k in study.PARAMS)
                    and (replay.mode, *sorted(params.items())) not in cached):
                groups["joint"].append(score(replay, params) | {"sampling": "incumbent"})

    if quality:
        _rank_trials(groups, daily, incumbent or {}, sources)
    candidates = []
    for entrypoint, rows in groups.items():
        chosen = winner(rows)
        source = sources[chosen["mode"]]
        policy = {"weight_policy": promotion.VERSION if quality else WEIGHT_POLICY} if weights == AUTO_WEIGHTS else {}
        candidates.append({"entrypoint": entrypoint, **policy, **{key: source[key] for key in
            ("mode", "source_run_id", "rag_panel_run_id", "max_fit_end", "source_sha256", "source_config_sha256",
             "scores_sha256", "predictions_sha256", "hybrid_sha256")}, **chosen, "trials": rows})
    ranked = sorted(candidates, key=order if quality else lambda item: -item["development_net_return"])
    return ranked, score(standard, study.BASELINE)


def selected_source(record: dict) -> dict:
    """Bind the selection to the frozen prediction and score files for its model."""
    selected = record["selected"]
    mode = selected["mode"]
    if mode not in {"standard", "supertrend"}:
        raise ValueError("选中的全量 RAG 模型模式无效。")
    receipt = record["standard" if mode == "standard" else "trend"]
    if any(selected[key] != receipt[key] for key in ("mode", "source_run_id", "rag_panel_run_id", "max_fit_end")):
        raise ValueError("选中的全量 RAG 模型与封存训练来源不一致。")
    required = ("source_sha256", "source_config_sha256", "scores_sha256")
    optional = ("predictions_sha256", "hybrid_sha256")
    for key in (*required, *(name for name in optional if name in receipt or name in selected)):
        value = receipt.get(key)
        if (not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value)
                or (key in selected and selected[key] != value)):
            raise ValueError("选中的全量 RAG 模型缺少一致的来源摘要。")
    return receipt | selected


def _archive_candidates(root: Path, ranked: list[dict], replays: dict, status) -> None:
    """Recompute each entrypoint winner with persisted execution checks."""
    for number, candidate in enumerate(ranked, start=1):
        status("verify_candidates", "正在核验各入口赢家的真实成交账本。", number, len(ranked))
        checked = replays[candidate["mode"]].summary(
            study.DEVELOPMENT, candidate["params"], COMPARISON_COST,
            archive=(root, f"candidate-{candidate['entrypoint']}"),
        )
        if study._objective(checked) != candidate["development_net_return"]:
            raise ValueError("候选真实账本复验与开发排序收益不一致。")
        candidate.update(development_folds=checked["folds"], development_artifacts=checked["artifacts"],
                         portfolio=asdict(replace(study.BASE_PORTFOLIO, **{key: candidate["params"][key] for key in study.PARAMS})))


def _archive_native(root: Path, record: dict, replay: study.Replay) -> dict:
    """Archive a same-window comparison only after candidate rankings have been decided."""
    from . import expert_lifecycle_checks

    prior = record["incumbent"]
    try:
        checked = replay.summary(study.DEVELOPMENT, prior["params"], COMPARISON_COST,
                                 archive=(root, "candidate-native"), native_record=record)
        receipt = {"entrypoint": "native", "package_id": prior["strategy_package_id"],
                   "revision": prior["strategy_revision"], "portfolio": prior["portfolio"],
                   "params": prior["params"], "model_id": prior["model_id"],
                   "development_net_return": study._objective(checked), "development_folds": checked["folds"],
                   "development_artifacts": checked["artifacts"]}
        if not all(expert_lifecycle_checks.development_checks(root, receipt, record).values()):
            raise ValueError("现任同窗复验的风险或决策账本未通过复核。")
        return {"status": "verified", **receipt}
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, AssertionError, latent_api.RouteError) as error:
        logging.getLogger(__name__).warning("无法生成现任同窗比较凭证", exc_info=True)
        return {"status": "unavailable", "reason": str(error)[:300]}


def _verify_direct_ranking(ranked: list[dict], quality: dict) -> None:
    """Recompute seven-axis scores over the sealed trials, then verify every finalist."""
    from . import evolution_review as review

    trials = [trial for winner in ranked for trial in winner["trials"]]
    rows = []
    for index, trial in enumerate(trials):
        metrics = trial["selection_metrics"]
        if (set(metrics) != {*promotion.WEIGHTS, "neighbors"}
                or any(not math.isfinite(value) for value in metrics.values() if value is not None)
                or metrics["drawdown"] is None or metrics["turnover"] is None
                or not math.isfinite(trial["development_net_return"])
                or trial["params"]["knn_weight_pct"] not in promotion.choices(quality[trial["mode"]])):
            raise ValueError("直接轮开发试验质量或指标无效。")
        rows.append(dict(metrics, name=str(index), mode=trial["mode"], entrypoint="joint", params=trial["params"]))
    review._scores(rows, trials)
    if any(row["score"] != trials[int(row["name"])]["selection_score"] for row in rows):
        raise ValueError("直接轮多目标评分与封存试验不一致。")
    for finalist in ranked:
        best = min(finalist["trials"], key=_selection_order)
        # Archiving adds execution proofs and regime ledgers to the folds.
        # Compare the original metrics as a subset, preserving those receipts.
        if (any(finalist.get(key) != value for key, value in best.items() if key != "development_folds")
                or any(finalist["development_folds"][fold].get(key) != value
                       for fold, metrics in best["development_folds"].items() for key, value in metrics.items())):
            raise ValueError("直接轮入围参数并非组内第一名。")


def _verify_selection(record: dict, frozen: dict) -> None:
    selected = record["selected"]
    ranked = record["development"]["candidates"]
    ranking = record.get("ranking_policy")
    if (ranking not in (None, DIRECT_RANKING) or ranking != record.get("request", {}).get("ranking_policy")
            or ranking and ("priority_rotation" in record or not record.get("selection_policy"))):
        raise ValueError("全量轮次的开发排名版本与封存请求不一致。")
    if "priority_rotation" in record:
        from .v2_rotation_candidate import verify
        verify(record)
        entries = ("rotation",)
    else:
        if any(rotation_options(item) for item in ranked):
            raise ValueError("普通搜索轮次不能附带未核验的四批调仓配置。")
        entries = ENTRYPOINTS
    policy = record.get("selection_policy")
    if policy and "priority_rotation" not in record:
        quality = record["development"]["quality"]
        order = _legacy_selection_order
        if ranking == DIRECT_RANKING:
            _verify_direct_ranking(ranked, quality)
            order = _selection_order
        entries = ["blend_weight", "portfolio", "joint"]
        for mode, entry in (("standard", "single"), ("supertrend", "trend")):
            if promotion.choices(quality[mode]):
                entries.append(entry)
        if (policy.get("weights") != promotion.WEIGHTS or policy.get("gates") != promotion.GATES
                or not ranked
                or any(item["params"]["knn_weight_pct"] not in promotion.choices(quality[item["mode"]])
                       or not math.isfinite(item["selection_score"]) for item in ranked)
                or ranked != sorted(ranked, key=order)):
            raise ValueError("候选质量、权重或开发多目标排名与封存规则不符。")
    matching = {key: value for key, value in ranked[0].items() if key != "trials"} if ranked else None
    if (not ranked or {entry["entrypoint"] for entry in ranked} != set(entries)
            or len(ranked) != len(entries) or selected != matching
            or any(not expert_full_rag_release.paired_weight_valid(item, policy)
                   or item.get("weight_policy") != record["development"].get("weight_policy") for item in ranked)
            or (not policy and any(current["development_net_return"] < following["development_net_return"]
                                   for current, following in zip(ranked, ranked[1:])))):
        raise ValueError("全量轮次的开发排序或专家配方不一致。")
    if frozen != {key: value for key, value in record.items() if key not in ("run", "selection_sha256")}:
        raise ValueError("全量轮次报告与确认前封存的选择不一致。")
    selected_source(record)


def load(run_id: str) -> dict:
    """Verify and read the frozen selection and all its development evidence."""
    root = latent_api._run_folder(run_id)
    selection = expert_replay._file(root, SELECTION)
    record = latent_api._read(expert_replay._file(root, REPORT))
    if (record.get("schema") != SCHEMA or record.get("run_id") != run_id
            or record.get("selection_sha256") != expert_replay._sha(selection)):
        raise ValueError("全量 RAG 轮次报告或封存指纹无效。")
    _verify_selection(record, latent_api._read(selection))
    return record


def prepare(*, run_id: str, standard_run_id: str, trend_run_id: str, as_of_date: str, trials: int = DEFAULT_TRIALS,
            seed: int = 42, standard_panel_id: str | None = None, trend_panel_id: str | None = None,
            direct: bool = False) -> dict:
    """Evaluate on frozen development dates and reserve unseen sessions for the sole winner."""
    if (not isinstance(run_id, str) or not latent_api.ID.fullmatch(run_id) or type(trials) is not int or not 1 <= trials <= 120
            or type(seed) is not int or not 0 <= seed < 2**32 - 1):
        raise ValueError("全量自动轮次需要有效的运行编号、试验数与随机种子。")
    as_of_date = expert_replay._day(as_of_date)
    root = artifact_run_dir(run_id)
    with _lock(root / "rag-round.lock"):
        arguments = {"standard_run_id": standard_run_id, "trend_run_id": trend_run_id,
                     "standard_panel_id": standard_panel_id, "trend_panel_id": trend_panel_id,
                     "as_of_date": as_of_date, "trials": trials, "seed": seed}
        if direct:
            arguments["ranking_policy"] = DIRECT_RANKING
        if (root / REPORT).is_file():
            record = load(run_id)
            if record["request"] != arguments:
                raise ValueError("已封存的轮次与本次参数不同。")
            return record
        return _prepare(root, run_id, arguments)


def _prepare(root: Path, run_id: str, arguments: dict) -> dict:
    def status(phase: str, message: str, done: int = 0, total: int = 1, *, state: str = "running") -> None:
        write_json(root / "status.json", {"status": state, "phase": phase, "run_id": run_id,
                                         "message": message, "progress": {"completed": done, "total": total}})

    try:
        status("sources", "正在核对普通、趋势训练与共用的全量 RAG 评分。")
        from my_strategy.model_registry import strategy_lifecycle

        research_base = strategy_lifecycle.resolve("research_best")
        chosen = _paired_panels(arguments)
        inputs = {mode: _source(arguments[f"{prefix}_run_id"], chosen[prefix], mode)
                  for mode, prefix in (("standard", "standard"), ("supertrend", "trend"))}
        standard, trend = (inputs[mode][0] for mode in ("standard", "supertrend"))
        _bounds(standard, trend)
        sources = {mode: _source_receipt(value[0], value[1], value[2]) for mode, value in inputs.items()}
        as_of = arguments["as_of_date"]
        if any(receipt["max_fit_end"] >= as_of for receipt in sources.values()):
            raise ValueError("全量轮次训练标签截止须早于准备所用交易日。")
        incumbent = expert_full_rag_release.current_incumbent()
        policy = promotion.freeze()
        identity = {"request": arguments, "selection_policy": policy, "sources": sources, "development": _windows(standard),
                    "incumbent": incumbent, "comparison_cost": COMPARISON_COST,
                    "expert_mix": promotion.VERSION, "source_expert_mix": study.EXPERT_MIX,
                    "implementation_sha256": expert_replay._sha(Path(__file__))}
        context = create_run_context(task=TASK, as_of_date=as_of, config=identity, seed=arguments["seed"],
                                     data_version=stable_hash(identity), run_id=run_id)
        replays = {}
        for mode, (identity, source, report, config) in inputs.items():
            rag, _ = panel.load(identity["rag_panel_run_id"])
            replays[mode] = study.Replay(identity, source, report, config, rag, run_id)
        roster = replays["standard"].roster
        if not roster.equals(replays["supertrend"].roster):
            raise ValueError("普通与趋势专家的完整名录不一致。")
        manual = _manual_inputs(strategy_lifecycle.manual_rag_candidates(), standard, stable_hash(sorted(roster.index)))
        quality = {mode: _quality(replay) for mode, replay in replays.items()}
        write_json(root / "reports" / "development_quality.json", {"run_id": run_id, "quality": quality, "policy": policy})
        if not any(item["knn_weights"] for item in quality.values()):
            raise ValueError("两路专家均缺少可区分的连续开发评分，暂停生成候选。")
        for item in manual:
            if not item.get("reason") and item["params"]["knn_weight_pct"] not in quality[item["mode"]]["knn_weights"]:
                item["reason"] = "原专家权重未通过本轮开发评分质量检查。"
        grids = {mode: standard["search_space"] | {
            "blend": [f"{k}:{rag}" for k in item["knn_weights"] for rag in (0, *range(5, 31))]}
                 for mode, item in quality.items()}
        evidence = {mode: receipt | {"search_space": grids[mode]} for mode, receipt in sources.items()}
        ranked, baseline = _select(replays["standard"], replays["supertrend"], evidence,
                                   trials=arguments["trials"], seed=arguments["seed"], status=status, manual=manual,
                                   weights=AUTO_WEIGHTS, quality=quality, incumbent=incumbent,
                                   direct=arguments.get("ranking_policy") == DIRECT_RANKING)
        _archive_candidates(root, ranked, replays, status)
        now = _now()
        calendar = trading_sessions()
        next_dates = calendar[calendar > pd.Timestamp(now.date())]
        if next_dates.empty:
            raise ValueError("已核验交易日历缺少确认首日。")
        selected = {key: value for key, value in ranked[0].items() if key != "trials"}
        record = {
            "schema": SCHEMA, "run_id": run_id, "request": arguments,
            "research_base_revision": research_base["revision"] if research_base else 0,
            "mode": selected["mode"], "scope": standard["scope"], "scope_count": len(roster),
            "universe_sha256": stable_hash(sorted(roster.index)), "incumbent": incumbent,
            "standard": sources["standard"], "trend": sources["supertrend"], "selected": selected,
            "expert_mix": promotion.VERSION, "selection_policy": policy, "comparison_cost": COMPARISON_COST,
            "expense_model": standard["expense_model"], "initial_cash": standard["initial_cash"],
            "execution_evidence": standard["execution_evidence"],
            "frozen_at": now.isoformat(timespec="seconds"), "first_session": next_dates[0].date().isoformat(),
            "confirmation_sessions": CONFIRMATION_SESSIONS,
            "calendar_sessions_at_freeze": min(len(next_dates), CONFIRMATION_SESSIONS),
            "development": {"windows": _windows(standard), "baseline": baseline, "candidates": ranked,
                            "weight_policy": promotion.VERSION, "quality": quality,
                            "manual_candidates": manual, "search_summary": search_summary(ranked, arguments["trials"], manual),
                            "coverage": {mode: {name: replay.coverage(name) for name in study.DEVELOPMENT}
                                         for mode, replay in replays.items()},
                            "search_space": {"rag_weight_pct": list(AUTO_WEIGHTS), "joint": grids["standard"],
                                             "by_mode": grids}},
        }
        if "ranking_policy" in arguments:
            record["ranking_policy"] = arguments["ranking_policy"]
        if incumbent.get("strategy_package_id") and incumbent["kind"] in (
                "expert_hybrid_fallback", "expert_hybrid_tuned_fallback"):
            status("verify_production", "按两段开发窗口复验现任原生生产策略。")
            record["development"]["production"] = _archive_native(root, record, replays[selected["mode"]])
        if policy != promotion.freeze():
            raise ValueError("开发期间专家推理、融合或执行策略发生变化，禁止封存。")
        if expert_full_rag_release.current_incumbent() != incumbent:
            raise ValueError("开发轮次期间生产版本发生变化，须对新现任重新冻结。")
        sealed = _now()
        if sealed.date() != now.date():
            raise ValueError("同窗复验期间日期发生变化，须重新核对确认首日。")
        record["frozen_at"] = sealed.isoformat(timespec="seconds")
        if (root / SELECTION).is_file():
            raise ValueError("已冻结的选择文件缺少完整报告，禁止覆盖。")
        write_json(root / SELECTION, record)
        result = {**record, "run": context.to_dict(), "selection_sha256": expert_replay._sha(root / SELECTION)}
        write_json(root / REPORT, result)
        message = ("本轮开发第一名已封存，等待回放核验与交接。" if "ranking_policy" in record
                   else "最优开发候选及现任版本已封存，等待新交易日复验。")
        status("selected", message, 1, 1, state="completed")
        return load(run_id)
    except Exception as error:
        status("failed", str(error), state="failed")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--standard-run-id", required=True)
    parser.add_argument("--trend-run-id", required=True)
    parser.add_argument("--as-of-date", required=True)
    parser.add_argument("--standard-panel-id")
    parser.add_argument("--trend-panel-id")
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument("--seed", type=int, default=42)
    result = prepare(**vars(parser.parse_args()))
    print(json.dumps({"run_id": result["run_id"], "selected": result["selected"],
                      "first_session": result["first_session"], "selection_sha256": result["selection_sha256"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
