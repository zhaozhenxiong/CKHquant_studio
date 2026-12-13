"""Run a matched four-arm SuperTrend research replay from frozen scores."""

from __future__ import annotations

from dataclasses import asdict
from math import isfinite
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant import execution
from my_strategy.latent_quant.runner import COSTS, _verify_ledger

from . import expert_bayesian_study, expert_decision_evidence, expert_full_rag_panel as panel
from . import expert_full_rag_study as study, expert_replay, expert_research, expert_trend_training, latent_api
from .rag_expert_fusion_risk import _ledger, _summary
from .runner import _write_table, write_json


SCHEMA = "khquant_expert_trend_ablation_v1"
TASK = "expert-trend-ablation"
REPORT = "reports/expert_trend_ablation.json"
URL = "/api/expert/trend-comparison"
ARMS = {
    "baseline": "原 68/32",
    "filter_only": "只用 SuperTrend 筛选",
    "conditioned": "上行样本重训",
    "conditioned_rag": "上行重训 + RAG",
}
TABLES = ("daily", "orders", "trades", "positions", "selection_daily")
SOURCE_FIELDS = ("standard_run_id", "trend_run_id", "rag_panel_run_id")
MATCHED_SETTINGS = ("features", "model_grid", "iterations", "quantiles", "hybrid",
                    "seed", "catboost_version", "forward_isolation", "initial_cash",
                    "expense_model", "cost_multipliers")
KNN_EXTRAS = {"query_chunk", "provenance_schema"}


def _market_hashes(config: dict) -> dict:
    return {name: config["sources"][Path(name).stem]["sha256"] for name in expert_replay.PANEL_FILES}


def _fit_windows(report: dict, config: dict, scope: dict, root: Path) -> dict:
    pins = latent_api._read(expert_replay._file(root, expert_research.PREDICTION_EVIDENCE))
    files = pins.get("files", {})
    key = config.get("prediction_key")
    if (not key or report.get("prediction_key") != key or pins.get("prediction_key") != key
            or stable_hash(files) != report.get("prediction_evidence_sha256")):
        raise ValueError("训练预测清单与冻结报告不一致。")
    folds = {fold["period"]: fold for fold in report["folds"]}
    windows = {}
    for name in panel.FOLDS:
        path = f"backtests/{name}/{study.ARM}_predictions.parquet"
        record = files.get(path, {})
        if not record.get("sha256") or not record.get("size_bytes"):
            raise ValueError("对照训练缺少冻结预测文件指纹。")
        fold = folds[name]
        windows[name] = {**scope["windows"][name], "fit_end": expert_replay._fit_end(fold),
                         "sessions": fold["evaluation_sessions"], "path": path,
                         "sha256": record["sha256"], "size_bytes": record["size_bytes"]}
    return windows


def _match(standard, trend, rag: dict) -> dict:
    _, sr, sc, ss = standard
    _, tr, tc, ts = trend
    if ss["mode"] != "standard" or ts["mode"] != "supertrend":
        raise ValueError("四组对照需要原始训练和独立的上行样本重训。")
    if (ss["scope"] != ts["scope"] or ss["scope"] != rag["scope"]
            or ss["windows"] != ts["windows"] or ss["windows"] != rag["windows"]
            or _market_hashes(sc) != _market_hashes(tc) or _market_hashes(sc) != rag["source_files"]):
        raise ValueError("两份评分与 RAG 面板须共享冻结行情、市场状态、名录与样本外区间。")
    if any(sc.get(key) != tc.get(key) for key in MATCHED_SETTINGS) or {
        key: value for key, value in sc["knn"].items() if key not in KNN_EXTRAS
    } != {
        key: value for key, value in tc["knn"].items() if key not in KNN_EXTRAS
    }:
        raise ValueError("训练归档的模型参数、费用设置或随机种子不一致。")
    if sr["input_coverage"].get("multimodal_features_used") != tr["input_coverage"].get("multimodal_features_used"):
        raise ValueError("训练归档实际使用的多模态特征不同。")
    trend_report = tr.get("trend_training") or {}
    settings = expert_trend_training.parameters(trend_report)
    verified = expert_trend_training.policy({"trend_training": True, **expert_trend_training.study_parameters(settings)})
    if (trend_report.get("knn_weight_pct") != study.BASE_BLEND["knn_weight_pct"]
            or expert_trend_training.parameters(verified) != settings):
        raise ValueError("上行训练的冻结趋势和融合参数无效。")
    sessions = sum(fold["evaluation_sessions"] for fold in sr["folds"] if fold["period"] in panel.FOLDS)
    return dict(zip(SOURCE_FIELDS, (ss["source_run_id"], ts["source_run_id"], rag["run_id"]), strict=True)) | {
        "scope": ss["scope"], "start": ss["start"], "end": ss["end"], "sessions": sessions, "trend": settings,
    }


def catalog() -> dict:
    """Return matched source pairs with an exact frozen date and trend configuration."""
    sources = {"standard": [], "supertrend": []}
    for path in sorted(latent_api.RUNS.glob("*/config/study.json"), reverse=True):
        try:
            item = panel.source_scope(path.parents[1].name)
            sources[item[3]["mode"]].append(item)
        except (KeyError, OSError, TypeError, ValueError, latent_api.RouteError):
            continue
    items = []
    archives = sorted(panel.catalog(), key=lambda item: item["mode"] != "standard")
    for trend in sources["supertrend"]:
        for record in archives:
            if record["windows"] != trend[3]["windows"] or record["scope"] != trend[3]["scope"]:
                continue
            rag = panel.metadata(record["run_id"])
            for standard in sources["standard"]:
                try:
                    if standard[3]["source_run_id"] != rag["source_run_id"] and rag["mode"] == "standard":
                        continue
                    item = _match(standard, trend, rag)
                    _fit_windows(standard[1], standard[2], standard[3], standard[0])
                    _fit_windows(trend[1], trend[2], trend[3], trend[0])
                except (KeyError, OSError, TypeError, ValueError, latent_api.RouteError):
                    continue
                items.append(item)
                break
            else:
                continue
            break
    items.sort(key=lambda row: (row["trend"] == expert_trend_training.WEB_DEFAULTS, row["sessions"], row["end"]),
               reverse=True)
    return {"items": items, "default": items[0] if items else None}


def _prepare(body: dict) -> tuple[dict, tuple, tuple]:
    if set(body) - {*SOURCE_FIELDS, "start", "end", "rag_weight_pct"}:
        raise ValueError("四组对照参数不合法。")
    weight = body.get("rag_weight_pct", 5)
    if type(weight) is not int or not 1 <= weight <= 100:
        raise ValueError("RAG 权重须为 1 至 100 的整数百分比。")
    if not any(field in body for field in SOURCE_FIELDS):
        default = catalog()["default"]
        if default is None:
            raise ValueError("尚无可比的全量原始训练、上行重训及 RAG 归档。")
        body = {**{field: default[field] for field in SOURCE_FIELDS}, **body}
    if any(not isinstance(body.get(field), str) or not latent_api.ID.fullmatch(body[field]) for field in SOURCE_FIELDS):
        raise ValueError("请选择可核验的两份训练和 RAG 归档。")
    standard = panel.source_scope(body["standard_run_id"])
    trend = panel.source_scope(body["trend_run_id"])
    rag = panel.metadata(body["rag_panel_run_id"])
    pair = _match(standard, trend, rag)
    start, end = (expert_replay._day(body.get(key, pair[key])) for key in ("start", "end"))
    if not pair["start"] <= start < end <= pair["end"]:
        raise ValueError("对照日期须位于共同冻结样本外区间内，且开始早于结束。")
    standard_windows, trend_windows = (_fit_windows(report, config, scope, root)
                                       for root, report, config, scope in (standard, trend))
    match_fields = ("start", "end", "sessions", "fit_end")
    if any(any(window[key] != trend_windows[fold][key] for key in match_fields)
           for fold, window in standard_windows.items()):
        raise ValueError("冻结训练标签成熟时点或样本外交易日不一致。")
    config = standard[2]
    expense = config["expense_model"]
    if (set(expense) != set(asdict(execution.StudyCostModel())) or config["cost_multipliers"] != COSTS
            or any(type(value) not in (int, float) or not isfinite(value) or value < 0 for value in expense.values())
            or not isfinite(config["initial_cash"]) or config["initial_cash"] <= 0):
        raise ValueError("冻结资金或交易费用无效。")
    spec = {field: pair[field] for field in SOURCE_FIELDS} | {"start": start, "end": end, "rag_weight_pct": weight}
    modules = (Path(__file__), Path(execution.__file__), Path(panel.__file__), Path(study.__file__))
    identity = {
        "schema": SCHEMA, **spec, "scope": pair["scope"], "trend": pair["trend"],
        "mode": "standard", "windows": standard_windows, "trend_windows": trend_windows,
        "standard_sha256": standard[3]["source_sha256"], "conditioned_sha256": trend[3]["source_sha256"],
        "rag_sha256": rag["scores_sha256"], "rag_index_revision": rag["index_revision"],
        "source_files": rag["source_files"], "initial_cash": config["initial_cash"], "expense_model": expense,
        "cost_multipliers": COSTS, "execution_evidence": execution.execution_evidence_identity(),
        "portfolio": asdict(study.BASE_PORTFOLIO),
        "code_sha256": {module.name: expert_replay._sha(module) for module in modules},
    }
    return {"spec": spec, "identity": identity}, standard, trend


def prepare(body: dict) -> dict:
    """Pin the requested archives and settings before launching a separate worker."""
    return _prepare(body)[0]


def _scores(tape: study.Tape, trend_root: Path, window: dict, features: dict, weight: int) -> tuple[dict, pd.DataFrame]:
    path = expert_replay._file(trend_root, window["path"])
    if path.stat().st_size != window["size_bytes"] or expert_replay._sha(path) != window["sha256"]:
        raise ValueError("上行训练预测文件的指纹已改变。")
    columns = [*expert_bayesian_study.SCORE_COLUMNS, "supertrend_eligible", "fallback_reason"]
    raw = pd.read_parquet(path, columns=columns)
    raw["date"] = pd.to_datetime(raw["date"], errors="raise")
    eligible, _ = expert_research._sequence_eligibility(tape.frame, features)
    expert_bayesian_study._check_scores(tape.frame, eligible, raw, tape.sessions)
    rising = raw["supertrend_eligible"].eq(True)
    if (raw["supertrend_eligible"].isna().any() or not raw["fallback_reason"].eq("supertrend_excluded").eq(~rising).all()
            or raw.loc[~rising, ["knn_rank", "multimodal_rank", "score"]].notna().any(axis=None)):
        raise ValueError("冻结上行样本归档的准入标记与决策分不一致。")
    indexed = raw.set_index(study.KEYS)
    trend = tape.frame[study.KEYS].join(indexed[["knn_rank", "multimodal_rank", "supertrend_eligible"]],
                                        on=study.KEYS, validate="one_to_one")
    mask = trend["supertrend_eligible"].eq(True)

    def combine(ranks, rag_weight):
        return panel.blend(ranks, tape.rag, knn_weight_pct=68, rag_weight_pct=rag_weight, fixed_expert_mix=True)

    baseline = combine(tape.scores, 0)
    return {
        "baseline": baseline, "filter_only": baseline.where(mask),
        "conditioned": combine(trend, 0).where(mask),
        "conditioned_rag": combine(trend, weight).where(mask),
    }, trend


def run(*, run_id: str, spec: dict) -> Path:
    """Persist all four BrokerSimulator arms at both costs and retain the originals."""
    submitted = spec.get("input_identity")
    request, standard, trend = _prepare({key: value for key, value in spec.items() if key != "input_identity"})
    identity = request["identity"]
    if submitted is not None and stable_hash(submitted) != stable_hash(identity):
        raise ValueError("训练对照的来源、模式或逻辑在提交后已更新。")
    context = create_run_context(task=TASK, as_of_date=identity["end"], config=identity,
                                 data_version=stable_hash(identity), run_id=run_id)
    root = context.run_dir()
    status = root / "status.json"

    def progress(phase, message, completed=0, total=1, state="running"):
        write_json(status, {"run_id": run_id, "status": state, "phase": phase, "message": message,
                            "progress": {"completed": completed, "total": total},
                            **({"error": message} if state == "failed" else {})})

    progress("verify_inputs", "正在核验冻结行情、训练预测与 RAG 档案。")
    try:
        return _run(root, context, identity, standard, trend, progress)
    except Exception as error:
        progress("failed", str(error), state="failed")
        raise


def _run(root: Path, context, identity: dict, standard, trend, progress) -> Path:
    standard_root, standard_report, standard_config, _ = standard
    trend_root, _, trend_config, _ = trend
    _, hashes = expert_replay._data_files(trend_root, trend_config)
    if hashes != identity["source_files"]:
        raise ValueError("上行样本档案与冻结市场来源不一致。")
    rag, metadata = panel.load(identity["rag_panel_run_id"])
    if metadata["scores_sha256"] != identity["rag_sha256"] or metadata["source_files"] != hashes:
        raise ValueError("RAG 评分档案在核验时发生变化。")
    replay = study.Replay(identity, standard_root, standard_report, standard_config, rag, run_id=context.run_id)
    windows = {}
    for fold, bounds in identity["windows"].items():
        selected = replay.benchmark.loc[max(bounds["start"], identity["start"]):min(bounds["end"], identity["end"])].index
        if len(selected) == 1:
            raise ValueError("所选区间在某个独立样本外折仅含一个交易日，请调整回测日期。")
        if len(selected):
            windows[fold] = selected
    if not windows:
        raise ValueError("所选区间内没有可回测的样本外交易日。")
    assessments = {cost: {arm: [] for arm in ARMS} for cost in COSTS}
    trade_counts = {cost: dict.fromkeys(ARMS, 0) for cost in COSTS}
    artifacts, downloads, folds = [], [], []
    completed, total = 0, len(windows) * len(ARMS) * len(COSTS)
    for fold, dates in windows.items():
        tape = replay.tapes(fold)
        if not dates.isin(tape.sessions).all():
            raise ValueError("选择区间超出封存样本外交易日。")
        score_sets, trend_rows = _scores(tape, trend_root, identity["trend_windows"][fold], trend_config["features"],
                                         identity["rag_weight_pct"])
        coverage = trend_rows.loc[trend_rows["date"].isin(dates) & score_sets["conditioned"].notna(), study.KEYS]
        coverage = coverage.join(tape.rag.set_index(study.KEYS), on=study.KEYS, validate="one_to_one")
        folds.append({"id": fold, "start": dates[0].date().isoformat(), "end": dates[-1].date().isoformat(),
                      "sessions": len(dates), "rag_candidate_stock_days": len(coverage),
                      "rag_scored_stock_days": int(coverage["rag_q50"].notna().sum()), "metrics": {}})
        selected_frame = tape.frame.loc[tape.frame["date"].isin(dates)]
        selected_status = tape.status.loc[pd.to_datetime(tape.status["date"]).isin(dates)]
        for cost, multiplier in COSTS.items():
            fold_metrics = folds[-1]["metrics"][cost] = {}
            for arm, score in score_sets.items():
                progress("replay", f"{fold} · {ARMS[arm]} · {cost}", completed, total)
                simulated = execution.simulate(
                    selected_frame, score, dates, tape.benchmark, run_id=context.run_id,
                    cost_multiplier=multiplier, initial_cash=replay.cash, strategy=study.BASE_PORTFOLIO,
                    market_status=selected_status, roster=tape.roster, base_cost_model=replay.cost,
                    market_evidence=replay.evidence,
                )
                proof = _verify_ledger(simulated, dates, initial_cash=replay.cash)
                expert_decision_evidence.reconcile(simulated)
                daily = _ledger(simulated)
                assessments[cost][arm].append(daily)
                trades = len(simulated["trades"])
                trade_counts[cost][arm] += trades
                fold_metrics[arm] = {**_summary([daily]), "trade_count": trades, "verification": proof}
                for table in TABLES:
                    relative = f"backtests/{fold}/{arm}/{cost}/{table}.parquet"
                    target = root / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    _write_table(target, simulated[table])
                    params = {"fold": fold, "arm": arm, "cost": cost, "table": table}
                    digest = expert_replay._sha(target)
                    artifacts.append({"path": relative, "sha256": digest})
                    downloads.append({**params, "url": f"{URL}/{context.run_id}/download?{urlencode(params)}"})
                completed += 1
    aggregates = {cost: {arm: {**_summary(rows), "trade_count": trade_counts[cost][arm]}
                         for arm, rows in by_arm.items()} for cost, by_arm in assessments.items()}
    comparisons = {cost: [{"from": previous, "to": arm,
                           "net_return_delta": rows[arm]["net_return"] - rows[previous]["net_return"]}
                          for previous, arm in zip(tuple(ARMS)[:-1], tuple(ARMS)[1:])]
                   for cost, rows in aggregates.items()}
    report = {
        "schema": SCHEMA, "run_id": context.run_id, "run": context.to_dict(),
        "kind": "archived_oos_trend_ablation", "start": folds[0]["start"], "end": folds[-1]["end"],
        "sessions": sum(fold["sessions"] for fold in folds), "scope": identity["scope"],
        "scope_count": len(replay.roster), "trend": identity["trend"], "rag_weight_pct": identity["rag_weight_pct"],
        "folds": folds, "arms": [{"id": arm, "label": label, "metrics": {cost: rows[arm]
                                for cost, rows in aggregates.items()}} for arm, label in ARMS.items()],
        "contrasts": comparisons, "source": identity, "artifacts": artifacts, "downloads": downloads,
        "report_url": f"{URL}/{context.run_id}/report.json",
    }
    path = root / REPORT
    write_json(path, report)
    progress("completed", "四组对照和逐笔账本已归档。", total, total, "completed")
    return path


def result(run_id: str) -> tuple[Path, dict]:
    root = latent_api._run_folder(run_id)
    if latent_api._read(root / "status.json").get("status") != "completed":
        raise latent_api.RouteError(404, "unknown_trend_comparison", "未找到已完成的趋势对照。")
    path = expert_replay._file(root, REPORT)
    report = latent_api._read(path)
    if report.get("schema") != SCHEMA or report.get("run_id") != run_id:
        raise ValueError("趋势对照报告的运行标识不一致。")
    return path, report


def download(run_id: str, fold: str, arm: str, cost: str, table: str) -> Path:
    path, report = result(run_id)
    if (fold not in {item["id"] for item in report["folds"]} or arm not in ARMS or cost not in COSTS
            or table not in TABLES):
        raise latent_api.RouteError(404, "unknown_trend_comparison_download", "没有此项趋势对照账本。")
    relative = f"backtests/{fold}/{arm}/{cost}/{table}.parquet"
    digest = next((item["sha256"] for item in report["artifacts"] if item["path"] == relative), None)
    file = expert_replay._file(path.parent.parent, relative)
    if expert_replay._sha(file) != digest:
        raise ValueError("趋势对照账本与封存摘要不一致。")
    return file
