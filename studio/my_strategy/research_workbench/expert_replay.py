"""Continuous, time-gated portfolio replay using frozen multimodal score versions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, time
from hashlib import file_digest
from pathlib import Path
import re
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pyarrow.parquet import read_schema

from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant.execution import Strategy, StudyCostModel, execution_evidence_identity, scaled_study_cost, simulate
from my_strategy.latent_quant.runner import INITIAL_CASH, _verify_ledger
from my_strategy.model_registry import expert_fallback
from my_strategy.storage.expert_artifacts import ExpertArtifactStore

from . import expert_decision_evidence, expert_stock_inference, latent_api, stock_chart_api, stock_replay_data
from .universe import members
from .expert_blend_policy import BASELINE_KNN_WEIGHT_PCT, BlendPolicy
from .runner import _write_table, write_json

TASK = "expert-stock-portfolio-replay"
REPORT = "expert_stock_replay.json"
SOURCE_REPORT = "expert_research.json"
SHANGHAI = ZoneInfo("Asia/Shanghai")
PANEL_FILES = ("panel.parquet", "benchmark.parquet", "roster.parquet", "market_status.parquet")
REQUIRED_COLUMNS = {
    "panel.parquet": {"date", "stock", "signal_eligible", "trade_open", "trade_high", "trade_low", "trade_close", "volume", "source"},
    "benchmark.parquet": {"date", "open", "close"},
    "roster.parquet": {"stock", "delist_date"},
    "market_status.parquet": {"date", "stock", "market_status", "source"},
}
QUANTILES = ["q10", "q50", "q90", "score"]
REPLAY_LEDGERS = (*latent_api.LEDGERS, "selection_candidates", "sector_candidate_daily", *expert_decision_evidence.TABLES)
HYBRID_SCORE_COLUMNS = [
    "hybrid_score", "score", "knn_q10", "knn_q50", "knn_q90",
    "knn_raw_q10", "knn_raw_q50", "knn_raw_q90",
    "multimodal_q10", "multimodal_q50", "multimodal_q90",
    "multimodal_raw_q10", "multimodal_raw_q50", "multimodal_raw_q90",
    "knn_rank", "multimodal_rank", "effective_knn_weight", "effective_multimodal_weight",
    "fallback_reason", "supertrend_eligible", "execution_score", "knn_method", "knn_neighbor_count",
    "knn_nearest_distance", "knn_mean_distance",
]


@dataclass(frozen=True)
class Version:
    path: Path
    fold: str
    start: str
    end: str
    last_fit_label: str
    available_at: str | None
    predictions: Path


@dataclass(frozen=True)
class Inputs:
    identity: dict
    files: dict[str, Path]
    versions: tuple[Version, ...]
    config: dict
    strategy: Strategy
    cost_model: StudyCostModel
    cost_multiplier: float
    tail_bars: pd.DataFrame | None = None


@dataclass(frozen=True)
class Timeline:
    benchmark: pd.DataFrame
    sessions: pd.DatetimeIndex
    requested: pd.DatetimeIndex
    assignment: dict[pd.Timestamp, Version]

    @property
    def anchor(self) -> str | None:
        return str(self.sessions[0].date()) if len(self.sessions) else None


def _file(folder: Path, relative: str) -> Path:
    expected = folder / relative
    found = latent_api._safe(folder, expected)
    if found != expected or not found.is_file():
        raise ValueError(f"缺少可信冻结工件 {relative}。")
    return found


def _sha(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _day(value: str) -> str:
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError("回放日期必须使用 YYYY-MM-DD。")
    return value


def _report_path(folder: Path) -> Path:
    standard = folder / f"reports/{SOURCE_REPORT}"
    if standard.is_file() or not (folder / expert_fallback.MANIFEST).is_file():
        return _file(folder, f"reports/{SOURCE_REPORT}")
    return _file(folder, expert_fallback.REPORT)


def _source(run_id: str) -> tuple[Path, dict, dict]:
    folder = latent_api._run_folder(run_id)
    status = latent_api._read(_file(folder, "status.json"))
    report = latent_api._read(_report_path(folder))
    if (folder / expert_fallback.MANIFEST).is_file():
        config, _ = expert_fallback.replay_config(folder)
    else:
        config = latent_api._read(_file(folder, "config/study.json"))
    if folder.name != run_id or status.get("status") != "completed" or report.get("run", {}).get("run_id") != run_id:
        raise ValueError("选中来源没有完成并带运行记录的多模态研究。")
    return folder, report, config


def _fit_end(window: dict) -> str:
    models = window.get("models", {})
    parts = ("train", "calibration") if "validation" not in window and "validation" not in models else (
        "train", "validation", "calibration",
    )
    stamps = [models.get(part, {}).get("last_label_end") or window.get(part, {}).get("last_label_end")
              for part in parts]
    if not all(stamps):
        raise ValueError(f"{window.get('period')} 缺少训练、验证或校准标签截止证据。")
    return max(_day(stamp) for stamp in stamps)


def _reported_folds(report: dict) -> list[dict]:
    review = report.get("historical_review")
    return [*report["folds"], review] if review else report["folds"]


def _content_files(folder: Path, config: dict, filenames: tuple) -> tuple[dict[str, Path], dict[str, str]]:
    store = ExpertArtifactStore()
    manifest = store.read_manifest(folder.name)
    metadata = manifest["metadata"]
    task = metadata.get("task")
    expected_source = {
        "latent-expert-research": config.get("source_run_id"),
        "expert-online-knn": config.get("source_run_id"),
        "expert-knn60-multimodal40": config.get("source_run_id"),
        "expert-knn-calibration-replay": config.get("model_source_run_id"),
    }.get(task)
    if expected_source is None or metadata.get("source_run_id") != expected_source:
        raise ValueError("研究工件清单与冻结研究的运行身份不一致。")
    files, digests = {}, {}
    for filename in filenames:
        kind = Path(filename).stem
        ref = manifest["files"].get(f"frozen_inputs/{kind}/{filename}")
        if ref is None or ref != config["sources"].get(kind):
            raise ValueError(f"研究工件清单与配置的冻结输入不一致：{filename}。")
        files[filename], digests[filename] = store.verify(ref), ref["sha256"]
    return files, digests


def _data_files(folder: Path, config: dict) -> tuple[dict[str, Path], dict[str, str]]:
    if config.get("data_source_run_id"):
        source, _, source_config = _source(config["data_source_run_id"])
        return _data_files(source, source_config)
    if config.get("model_spec") is not None:
        files, digests = _content_files(folder, config, PANEL_FILES)
        for name, path in files.items():
            if not REQUIRED_COLUMNS[name].issubset(read_schema(path).names):
                raise ValueError(f"冻结输入缺少回放字段：{name}。")
        return files, digests
    coverage = latent_api._read(_file(folder, "data_snapshots/coverage.json"))
    source = coverage.get("source_run_id")
    if not source or config.get("source_run_id") != source:
        raise ValueError("研究报告未明确绑定同一冻结面板。")
    root = latent_api._run_folder(source)
    if (root.name != source or latent_api._profile(root) != "baseline"
            or latent_api._worker_status(source).get("status") != "completed"):
        raise ValueError("指定的基线快照不存在或没有完成。")
    files = {name: _file(root, f"data_snapshots/{name}") for name in PANEL_FILES}
    digests = {name: _sha(file) for name, file in files.items()}
    pins = coverage.get("frozen_input_sha256", {})
    if any(pins.get(name) != digest for name, digest in digests.items()):
        raise ValueError("行情、交易日、状态或股票池与冻结版本不一致。")
    return files, digests


def _cutoff(stamp: str) -> datetime:
    value = datetime.fromisoformat(stamp)
    if value.tzinfo is None:
        raise ValueError("模型发布时间需要时区。")
    return value.astimezone(SHANGHAI)


def _sector_snapshot(spec: dict) -> dict | None:
    if spec.get("sector_provider") != "ths_fuyao":
        return None
    from .fuyao_sector import SnapshotNotPrepared, snapshot_identity

    pinned = (spec.get("input_identity") or {}).get("sector_snapshot")
    if pinned is not None:
        return pinned
    try:
        return snapshot_identity()
    except SnapshotNotPrepared:
        # Older frozen panels may be eligible for replay without an industry chart.
        return None


def _inputs(spec: dict) -> Inputs:
    if spec.get("sector_provider", "capco") not in {"capco", "ths_fuyao"}:
        raise ValueError("板块数据提供方无效。")
    symbol = spec["symbol"]
    if not stock_chart_api.SYMBOL.fullmatch(symbol):
        raise ValueError("请输入标准股票代码。")
    start, end = _day(spec["start"]), _day(spec["end"])
    if start > end:
        raise ValueError("开始日期晚于结束日期。")
    release, arm, cost = spec["release"], spec["arm"], spec["cost"]
    approved = release.get("status") == "approved"
    fallback = release.get("status") == "production_fallback"
    pinned_fallback = fallback and release.get("production_source") != "research_candidate"
    if not approved and not fallback and not (release.get("status") == "candidate" and spec.get("diagnostic") is True):
        raise ValueError("暂无已批准发布版本。候选研究仅在明确的诊断模式下可复核。")
    if (str(release.get("release_id")) != spec["release_id"] or release.get("source_run_id") != spec["source_run_id"]
            or release.get("arm") != arm or not re.fullmatch(r"[a-z][a-z0-9_]*", arm) or cost not in {"normal", "double"}):
        raise ValueError("回放请求与批准版本或费用档不一致。")
    if approved and not re.fullmatch(r"[a-f0-9]{64}", release.get("manifest_sha256", "")):
        raise ValueError("正式版本缺少冻结发布清单的哈希。")
    source, report, config = _source(spec["source_run_id"])
    historical = None
    if release.get("replay_mode") == "frozen_historical_scores":
        from .expert_historical_manifest import MODE, read_manifest

        historical = read_manifest(source, report)
        if (release["status"] != "candidate" or arm != historical["arm"]
                or spec.get("model_version") != historical["model_version"]
                or any(release.get(key) != historical[key] for key in
                       ("model_version", "model_versions", "historical_sessions", "research_report_sha256"))
                or historical["replay_mode"] != MODE):
            raise ValueError("历史回放请求与已核验的模型版本不一致。")
    tuned = None
    if pinned_fallback:
        proof = config.get("_fallback_release")
        fields = (
            "status", "release_id", "source_run_id", "arm", "research_report_sha256", "fallback_manifest_sha256",
        )
        if proof and release.get("production_source") == "tuned_hybrid":
            from my_strategy.model_registry.expert_tuned_fallback import resolve_version

            version = release.get("model_version")
            tuned = resolve_version(proof, version) if isinstance(version, str) else None
            proof = tuned
            fields += ("production_source", "model_id", "model_version", "portfolio", "blend_policy",
                       "model_versions", "selection_evidence")
            model_id = release.get("model_id")
            if spec.get("model_version", version) != version or spec.get("model_id", model_id) != model_id:
                raise ValueError("回放请求与已登记的调优版本不一致。")
        if not proof or any(proof.get(key) != release.get(key) for key in fields):
            raise ValueError("生产回退请求与冻结 KNN 清单不一致。")
    files, dataset = _data_files(source, config)
    defaults = asdict(StudyCostModel())
    expense = config["expense_model"]
    if (config["initial_cash"] != INITIAL_CASH or set(expense) != set(defaults)
            or any(type(value) not in (int, float) or not np.isfinite(value) or value < 0 for value in expense.values())
            or (approved and expense != defaults)):
        raise ValueError("归档与当前已校验的模拟账户初始资金或费用口径不一致。")
    cost_model = StudyCostModel(**expense)
    strategy = Strategy(**(tuned or config)["portfolio"])
    multiplier = float(config["cost_multipliers"][cost])
    if multiplier != {"normal": 1.0, "double": 2.0}[cost]:
        raise ValueError("来源版本的费用压力档与本地执行器不一致。")
    cost_rates = asdict(scaled_study_cost(multiplier, cost_model))
    if config.get("execution_costs", {}).get(cost, cost_rates) != cost_rates:
        raise ValueError("归档公布的费用档无法从冻结费用配置复算。")
    manifests = release.get("model_versions", [])
    if not manifests and not approved:
        manifests = [{
            "run_id": source.name, "fold": fold["period"], "valid_from": fold["evaluation_start"][:10],
            "valid_through": fold["evaluation_end"][:10], "training_max_label_date": _fit_end(fold),
        } for fold in _reported_folds(report)]
    if not manifests:
        raise ValueError("正式版本未提供历史模型的逐版本可用时间和适用区间。")

    versions = []
    fingerprints = {}
    for entry in manifests:
        first, last = _day(entry["valid_from"]), _day(entry["valid_through"])
        if first > last:
            raise ValueError("历史模型版本的适用区间无效。")
        if first > end:
            continue
        fold = entry["fold"]
        if fold not in latent_api.FOLDS:
            raise ValueError("未知历史模型折。")
        folder, model_report, model_config = _source(entry["run_id"])
        _, model_dataset = _data_files(folder, model_config)
        if model_dataset != dataset or any(model_config[key] != config[key] for key in (
            "portfolio", "initial_cash", "expense_model", "cost_multipliers",
        )):
            raise ValueError("区间内的模型没有共同冻结股票池、日历或统一仓位口径。")
        model_fold = next((item for item in _reported_folds(model_report) if item["period"] == fold), None)
        if not model_fold or arm not in model_fold["arms"] or cost not in model_fold["arms"][arm]["execution"]:
            raise ValueError(f"{folder.name}/{fold} 缺少发布策略的冻结分数或成本证据。")
        fit_end = _fit_end(model_fold)
        if (_day(entry["training_max_label_date"]) != fit_end
                or first < model_fold["evaluation_start"][:10] or last > model_fold["evaluation_end"][:10]
                or fit_end >= first):
            raise ValueError(f"{folder.name}/{fold} 的拟合标签或日期越过可用于回放的边界。")
        timestamp = entry.get("available_at")
        if approved and not timestamp:
            raise ValueError(f"{folder.name}/{fold} 缺少实际发布时间。")
        if timestamp and _cutoff(timestamp) > datetime.combine(date.fromisoformat(first), time(18), tzinfo=SHANGHAI):
            raise ValueError(f"{folder.name}/{fold} 在首个适用信号日尚未发布。")
        predictions = _file(folder, f"backtests/{fold}/{arm}_predictions.parquet")
        versions.append(Version(folder, fold, first, last, fit_end, timestamp, predictions))
        key = f"{folder.name}/{fold}"
        fingerprints[key] = {
            "config_sha256": _sha(_file(folder, "config/study.json")),
            "report_sha256": _sha(_report_path(folder)),
            "predictions_sha256": _sha(predictions),
        }
    tail_revision = None
    if arm == expert_fallback.HYBRID_ARM and not approved and historical is None and spec.get("scope") != "single_stock":
        from . import expert_tail_replay

        tail_revision = expert_tail_replay.input_revision()
    identity = {
        "version": 4, "sector_provider": spec.get("sector_provider", "capco"), "code_sha256": {path.name: _sha(path) for path in (
            Path(__file__), Path(expert_stock_inference.__file__), Path(stock_replay_data.__file__),
            Path(expert_stock_inference.expert_research.__file__), Path(expert_stock_inference.models.__file__),
            Path(expert_stock_inference.models.__file__).with_name("execution.py"),
        )} | ({
            "expert_fallback.py": _sha(Path(expert_fallback.__file__)),
            "signal_experts.py": _sha(Path(expert_fallback.__file__).parents[1] / "latent_quant" / "signal_experts.py"),
            "knn_backend.py": _sha(Path(expert_fallback.__file__).parents[1] / "latent_quant" / "knn_backend.py"),
        } | ({
            "expert_hybrid_study.py": _sha(Path(__file__).with_name("expert_hybrid_study.py")),
        } if arm == expert_fallback.HYBRID_ARM else {}) if pinned_fallback else {}) | ({
            "expert_tail_replay.py": _sha(Path(__file__).with_name("expert_tail_replay.py")),
        } if arm == expert_fallback.HYBRID_ARM and not approved else {}), "symbol": symbol, "execution_costs": cost_rates,
        "start": start, "end": end, "cost": cost, "arm": arm, "local_tail_inputs": tail_revision,
        "source_run_id": source.name, "release_id": spec["release_id"], "approval": release["status"],
        "manifest_sha256": release.get("manifest_sha256"), "fallback_manifest_sha256": release.get("fallback_manifest_sha256"),
        "selection_policy": asdict(strategy), "selection_evidence": release.get("selection_evidence"),
        "datasets": dataset,
        "execution_evidence": execution_evidence_identity(),
        "model_versions": [
            {"run_id": model.path.name, "fold": model.fold, "valid_from": model.start, "valid_through": model.end,
             "training_max_label_date": model.last_fit_label, "available_at": model.available_at}
            for model in versions
        ], "source_files": fingerprints,
    }
    if (snapshot := _sector_snapshot(spec)) is not None:
        identity["sector_snapshot"] = snapshot
    if tuned:
        identity.update(model_id=tuned["model_id"], model_version=tuned["model_version"],
                        blend_policy=tuned["blend_policy"])
    if historical is not None:
        identity.update(model_id=source.name, model_version=historical["model_version"],
                        replay_mode=historical["replay_mode"], historical_sessions=historical["historical_sessions"])
        if trend := historical.get("trend_training"):
            identity.update(trend_training=trend, blend_policy=BlendPolicy(trend["knn_weight_pct"]).identity())
            identity["code_sha256"]["expert_trend_training.py"] = _sha(Path(__file__).with_name("expert_trend_training.py"))
            identity["code_sha256"]["latent_quant/data.py"] = _sha(Path(__file__).parents[1] / "latent_quant" / "data.py")
        coverage = report["input_coverage"]
        if window := coverage.get("frozen_window"):
            identity["frozen_roster_window"] = {
                "start": _day(coverage["first_session"]), "end": _day(window["end"]),
                "stocks_sha256": stable_hash(sorted(coverage["stocks"])),
            }
    return Inputs(identity, files, tuple(versions), config, strategy, cost_model, multiplier)


def replay_identity(spec: dict) -> dict:
    """Fingerprint release, model scores, selection dates and the full frozen tape."""
    if spec.get("scope") in {"watchlist", "single_stock"}:
        from .expert_personal_replay import replay_identity as personal_identity

        return personal_identity(spec)
    if _is_forward_release(spec):
        from .expert_approved_replay import identity

        return identity(spec)
    inputs = _inputs(spec)
    timeline = _timeline(inputs)
    roster = _roster(inputs)
    market = _extra_market(inputs, timeline, roster)
    identity, _ = _identity(inputs, timeline, roster, market)
    return identity


def _is_forward_release(spec: dict) -> bool:
    release = spec.get("release", {})
    return release.get("status") == "approved" and any(
        version.get("fold") == "expert_forward" for version in release.get("model_versions", [])
    )


def _timeline(inputs: Inputs, *, tail_paths: dict[str, Path] | None = None) -> Timeline:
    start, end = (inputs.identity[key] for key in ("start", "end"))
    bench = pd.read_parquet(inputs.files["benchmark.parquet"]).set_index("date")
    bench.index = pd.DatetimeIndex(bench.index)
    if not bench.index.is_unique or not bench.index.is_monotonic_increasing:
        raise ValueError("冻结交易日历不唯一或未排序。")
    approved = inputs.identity["approval"] == "approved"
    historical = inputs.identity.get("replay_mode") == "frozen_historical_scores"
    continuation = (not approved and not historical and inputs.identity["arm"] == expert_fallback.HYBRID_ARM
                    and inputs.identity["approval"] in {"candidate", "production_fallback"})
    if continuation and end > str(bench.index[-1].date()):
        from . import expert_tail_replay

        kwargs = {"source_paths": tail_paths} if tail_paths is not None else {}
        bench = expert_tail_replay.extend_benchmark(inputs, end, bench, **kwargs)
    if approved and (start < str(bench.index[0].date()) or end > str(bench.index[-1].date())):
        raise ValueError("自选区间超出已有验证的行情日期。")
    requested = bench.loc[start:end].index
    if approved and requested.empty:
        raise ValueError("自选区间没有真实交易日。")
    history = bench.loc[:end].index
    assignment: dict[pd.Timestamp, Version] = {}
    for model in inputs.versions:
        for session in history[history.to_series().between(model.start, model.end).to_numpy()]:
            if session in assignment:
                raise ValueError("同一历史日期存在两个相互重叠的模型版本。")
            assignment[session] = model
    if historical:
        sealed = set(pd.to_datetime(inputs.identity["historical_sessions"]))
        assignment = {day: version for day, version in assignment.items() if day in sealed}
    covered = requested[requested.isin(assignment)]
    if continuation:
        if not len(requested):
            return Timeline(bench, requested, requested, {})
        latest = inputs.versions[-1]
        last_frozen = pd.Timestamp(latest.end)
        if not len(covered) and requested[0] > last_frozen and last_frozen in assignment:
            assignment.update({day: latest for day in history[history > last_frozen]})
            covered = requested
        if not len(covered):
            raise ValueError("请求区间早于可用模型，或位于没有冻结模型覆盖的历史缺口，不能静默改变实际回测区间。")
        if requested[0] < covered[0]:
            raise ValueError(f"请求开始日 {requested[0].date()} 早于首个可用模型日 {covered[0].date()}，不能静默缩短实际回测区间。")
        if requested[-1] > covered[-1]:
            if str(covered[-1].date()) != latest.end:
                raise ValueError("新增交易日只能接续最后一个冻结模型版本，不能跨过尚未覆盖的历史缺口。")
            assignment.update({day: latest for day in requested[requested > covered[-1]]})
            covered = requested
        required = requested
    elif approved:
        required = requested
    else:
        if requested.empty:
            raise ValueError("请求区间没有真实交易日，不能生成新的回测。")
        required = covered = requested
    if missing := [str(day.date()) for day in required if day not in assignment]:
        raise ValueError(f"{missing[0]} 至 {missing[-1]} 有 {len(missing)} 个交易日缺少当时可用的冻结模型分数。")
    anchor_index = history.get_loc(covered[0])
    while anchor_index and history[anchor_index - 1] in assignment:
        anchor_index -= 1
    sessions = history[anchor_index:history.get_loc(covered[-1]) + 1]
    if approved and len(sessions) < 2:
        raise ValueError("选中日是组合回放起点，至少需要包含该起点及后续一个交易日的范围。")
    if not bench.loc[sessions, ["open", "close"]].gt(0).all(axis=None):
        raise ValueError("自选区间及组合起点需要完整开盘和收盘基准。")
    return Timeline(bench, sessions, covered, {date: assignment[date] for date in sessions})


def _roster(inputs: Inputs) -> pd.DataFrame:
    roster = pd.read_parquet(inputs.files["roster.parquet"])
    if "stock" in roster:
        roster = roster.set_index("stock")
    if not roster.index.is_unique:
        raise ValueError("回放必须使用共同冻结名录中的完整股票池。")
    if window := inputs.identity.get("frozen_roster_window"):
        roster = members(roster, pd.Timestamp(window["start"]), pd.Timestamp(window["end"]))
        if stable_hash(sorted(roster.index)) != window["stocks_sha256"]:
            raise ValueError("回放股票池与研究封存的区间名录不一致。")
    if len(roster) != int(inputs.config.get("stock_cap", 120)):
        raise ValueError("回放必须使用共同冻结名录中的完整股票池。")
    return roster


def _extra_market(inputs: Inputs, timeline: Timeline, roster: pd.DataFrame) -> tuple[list, list]:
    symbol, start, end = (inputs.identity[key] for key in ("symbol", "start", "end"))
    outside = symbol not in roster.index
    if (not outside and inputs.identity["approval"] == "approved") or (
        not outside and len(timeline.requested)
        and timeline.requested[0] == pd.Timestamp(start) and timeline.requested[-1] == pd.Timestamp(end)
    ):
        return [], []
    identity = stock_chart_api._security(symbol)
    frame, market, *_ = stock_chart_api._warehouse_series(identity, start, end, fallback=True)
    return stock_chart_api._bars(frame, market, start, end)


def _identity(inputs: Inputs, timeline: Timeline, roster: pd.DataFrame, market: tuple[list, list]) -> tuple[dict, dict]:
    outside = inputs.identity["symbol"] not in roster.index
    native = outside and inputs.identity["approval"] == "candidate"
    archives, hashes = {}, {}
    if native:
        for version in set(timeline.assignment.values()):
            _, report, config = _source(version.path.name)
            fold_report = next(row for row in _reported_folds(report) if row["period"] == version.fold)
            key = f"{version.path.name}/{version.fold}"
            try:
                archives[version], hashes[key] = expert_stock_inference.archive_files(
                    version.path, version.fold, fold_report, config, _file, _sha,
                    selected_arm=inputs.identity["arm"],
                    macro_resolver=_content_files if config.get("model_spec") is not None else None,
                )
            except (KeyError, OSError, ValueError) as error:
                hashes[key] = {"unavailable": str(error)}
    return {**inputs.identity, "portfolio_anchor": timeline.anchor, "outside_original_pool": outside,
            "market_sha256": stable_hash(market), "native_experts": hashes,
            "local_stock_input_revision": expert_stock_inference.stock_input_revision() if native and hashes else None}, archives


def _tape(
    inputs: Inputs, timeline: Timeline | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DatetimeIndex, pd.Series, pd.DataFrame]:
    timeline = timeline or _timeline(inputs)
    sessions = timeline.sessions
    tail_days = [day for day, model in timeline.assignment.items() if day > pd.Timestamp(model.end)]
    frame = pd.read_parquet(inputs.files["panel.parquet"])
    frame["date"] = pd.to_datetime(frame["date"])
    trend = inputs.identity.get("trend_training")
    if trend:
        from .expert_trend_training import direction, parameters

        frame["conditioned_st_direction"] = direction(
            frame, timeline.benchmark.index, **parameters(trend),
        )
    eligible, _ = expert_stock_inference.expert_research._sequence_eligibility(
        frame, inputs.config.get("features") or {},
    )
    frame = frame.loc[frame["date"].isin(sessions)]
    if frame.duplicated(["date", "stock"]).any():
        raise ValueError("冻结面板的股票日期键重复。")
    keys = ["date", "stock"]
    archived_eligible = eligible.loc[frame.index] & ~frame["date"].isin(tail_days)
    expected = set(pd.MultiIndex.from_frame(frame.loc[archived_eligible, keys]))
    frame = frame.reset_index(drop=True)
    roster = _roster(inputs)
    if not frame["stock"].isin(roster.index).all():
        raise ValueError("回放必须使用共同冻结名录中的完整股票池。")
    status = pd.read_parquet(inputs.files["market_status.parquet"])
    status = status.loc[pd.to_datetime(status["date"]).isin(sessions)].copy()
    if tail_days:
        from . import expert_tail_replay

        frame, status, generated, evidence = expert_tail_replay.generate_tail(inputs, timeline, frame, status)
        tail_eligible = frame["date"].isin(tail_days) & frame["signal_eligible"].eq(True)
        expected.update(pd.MultiIndex.from_frame(frame.loc[tail_eligible, keys]))
        latest = inputs.versions[-1]
        generated = generated.assign(model_run_id=latest.path.name, model_fold=latest.fold)
        if (policy := inputs.identity.get("blend_policy")) is not None:
            evidence = {**evidence, "effective_blend_policy": policy}
        frame.attrs["generated_tail"] = evidence
    else:
        generated = pd.DataFrame()
    if frame.duplicated(["date", "stock"]).any():
        raise ValueError("扩展面板的股票日期键重复。")
    settled = [] if generated.empty else [generated]
    for model in inputs.versions:
        dates = {session for session, active in timeline.assignment.items()
                 if active == model and session <= pd.Timestamp(model.end)}
        if not dates:
            continue
        hybrid = inputs.identity["arm"] == expert_fallback.HYBRID_ARM
        if hybrid:
            available = read_schema(model.predictions).names
            required = {"date", "stock", "score", "hybrid_score", "knn_rank", "multimodal_rank",
                        "effective_knn_weight", "effective_multimodal_weight", "fallback_reason"}
            if trend:
                required.update({"supertrend_eligible", "execution_score"})
            if not required.issubset(available):
                raise ValueError("混合回放缺少原生排名、实际权重或混合决策分。")
            columns = ["date", "stock", *(name for name in HYBRID_SCORE_COLUMNS if name in available)]
        else:
            columns = ["date", "stock", *QUANTILES]
        selected = pd.read_parquet(model.predictions, columns=columns)
        selected["date"] = pd.to_datetime(selected["date"])
        selected = selected.loc[selected["date"].isin(dates)].assign(
            model_run_id=model.path.name, model_fold=model.fold,
        )
        settled.append(selected)
    scores = pd.concat(settled, ignore_index=True)
    provided = pd.MultiIndex.from_frame(scores[keys])
    covered = (not provided.is_unique or expected != set(provided)
               or not scores["date"].nunique() == len(sessions))
    if covered:
        raise ValueError("冻结分数不覆盖区间内的同一股票池与合格股票日。")
    if inputs.identity["arm"] == expert_fallback.HYBRID_ARM:
        if trend:
            rising = frame.set_index(keys)["conditioned_st_direction"].reindex(provided).eq(1).to_numpy()
            excluded = scores["fallback_reason"].eq("supertrend_excluded").to_numpy()
            if (not np.array_equal(rising, scores["supertrend_eligible"].eq(True).to_numpy())
                    or not np.array_equal(~rising, excluded) or scores.loc[excluded, "score"].notna().any()):
                raise ValueError("历史评分的 SuperTrend 入选标记与封存价格及趋势规则不一致。")
            scores["supertrend_excluded"] = excluded
        knn_weight = scores["effective_knn_weight"].to_numpy(dtype=float)
        multi_weight = scores["effective_multimodal_weight"].to_numpy(dtype=float)
        score = scores["score"].to_numpy(dtype=float)
        hybrid_score = scores["hybrid_score"].to_numpy(dtype=float)
        valid = knn_weight > 0
        complete = (knn_weight == 0.6) & (multi_weight == 0.4)
        fallback = (knn_weight == 1.0) & (multi_weight == 0.0)
        invalid = (knn_weight == 0.0) & (multi_weight == 0.0)
        expected_score = np.where(
            complete,
            0.6 * scores["knn_rank"].to_numpy(dtype=float) + 0.4 * scores["multimodal_rank"].to_numpy(dtype=float),
            scores["knn_rank"].to_numpy(dtype=float),
        )
        if not ((complete | fallback | invalid).all()
                and np.isfinite(score[valid]).all() and np.isfinite(hybrid_score[valid]).all()
                and np.isnan(score[~valid]).all() and np.isnan(hybrid_score[~valid]).all()
                and np.allclose(score[valid], hybrid_score[valid], rtol=0, atol=1e-12)
                and np.allclose(score[valid], expected_score[valid], rtol=0, atol=1e-12)):
            raise ValueError("混合回放的决策分、60/40 权重或 KNN 兜底证据无效。")
        if (policy := inputs.identity.get("blend_policy")) is not None:
            _project_tuned_hybrid(scores, policy, complete)
        if trend and not np.allclose(scores["score"], scores["execution_score"], rtol=0, atol=1e-12, equal_nan=True):
            raise ValueError("SuperTrend 历史回放分数与封存撮合分数不一致。")
    elif not np.isfinite(scores[QUANTILES]).all(axis=None):
        raise ValueError("冻结分数不覆盖区间内的同一股票池与合格股票日。")
    index = pd.MultiIndex.from_frame(frame[keys])
    benchmark = timeline.benchmark["close"].pct_change(fill_method=None).reindex(sessions)
    return frame, roster, status, sessions, benchmark, scores.set_index(keys).reindex(index).reset_index()


def _project_tuned_hybrid(scores: pd.DataFrame, policy: dict, complete: np.ndarray) -> None:
    """Apply a registered blend over the verified native ranks of the entire replay."""
    blend = BlendPolicy(policy["knn_weight_pct"])
    if blend.identity() != policy:
        raise ValueError("已登记的混合决策政策无法复算。")
    if blend.knn_weight_pct == BASELINE_KNN_WEIGHT_PCT:
        return
    knn_rank, multimodal_rank = scores["knn_rank"], scores["multimodal_rank"]
    projected = blend.score(knn_rank, multimodal_rank)
    both = projected.notna() & multimodal_rank.between(0, 1, inclusive="right")
    if not np.array_equal(both.to_numpy(), complete):
        raise ValueError("混合回放的原生排名与冻结有效权重不一致。")
    scores["score"] = scores["hybrid_score"] = projected
    scores.loc[complete, "effective_knn_weight"] = blend.knn_weight_pct / 100
    scores.loc[complete, "effective_multimodal_weight"] = blend.weights["multimodal_weight_pct"] / 100


def _single_stock(inputs: Inputs, timeline: Timeline, archives: dict, pool: pd.DataFrame) -> tuple:
    if inputs.identity["arm"] == expert_fallback.HYBRID_ARM:
        raise ValueError("池外股票缺少同口径的冻结混合排名分，全池排名不可用。")
    symbol = inputs.identity["symbol"]
    end = str(timeline.sessions[-1].date())
    data = stock_replay_data.load_stock_replay_data(symbol, timeline.anchor, end)
    if not data.sessions.equals(timeline.sessions) or not np.array_equal(
        data.benchmark_close.reindex(timeline.sessions).to_numpy(dtype=float),
        timeline.benchmark.loc[timeline.sessions, "close"].to_numpy(dtype=float),
    ):
        raise ValueError("独立回放的核验日历或收盘基准与归档不一致。")
    training = pd.read_parquet(inputs.files["panel.parquet"])
    forecasts, devices = [], {}
    for version, archive in archives.items():
        dates = [day for day, active in timeline.assignment.items() if active == version]
        rows = data.frame.loc[data.frame["date"].isin(dates) & data.frame["signal_eligible"].eq(True)]
        if rows.empty:
            continue
        history = data.frame.loc[data.frame["date"].le(max(dates)) & data.frame["signal_eligible"].eq(True)]
        predicted, audit = expert_stock_inference.forecast(archive, training, rows, history=history)
        forecasts.append(rows[["date", "stock"]].join(predicted).assign(model_run_id=version.path.name, model_fold=version.fold))
        devices[version.fold] = audit
    if not forecasts:
        raise ValueError("该股票在模型覆盖期内没有通过预热的可核验特征。")
    ready = pd.concat(forecasts).sort_index()
    ranked = expert_stock_inference.original_pool_rank(
        ready, pool, top_n=inputs.strategy.top_n, min_score=inputs.strategy.min_score,
    )
    visible = ranked.loc[ranked["date"].isin(timeline.requested)]
    qualified = visible["execution_score"].gt(inputs.strategy.min_score)
    coverage = {
        "input_version": data.coverage["input_version"], "inputs": data.coverage["inputs"],
        "eligible_first_session": str(visible["date"].min().date()) if len(visible) else None,
        "eligible_last_session": str(visible["date"].max().date()) if len(visible) else None,
        "eligible_rows": len(visible), "rank_qualified_rows": int(qualified.sum()), "anchor_eligible_rows": len(ranked),
        "ranking": "same-day original pool calibrated scores, ascending symbol on ties, before industry and board limits",
        "top_n": inputs.strategy.top_n,
    }
    return data.frame, data.roster, data.market_status, data.benchmark_returns, ranked.reindex(data.frame.index), coverage, devices


def _price_research(
    source: Path, report: dict, versions: tuple[Version, ...], symbol: str, start: str, end: str,
) -> dict:
    if not report.get("folds"):
        return {"status": "unavailable", "predictions": []}
    folds = {fold["period"]: fold for fold in _reported_folds(report)}
    records = []
    available = None
    used_folds = []
    for version in sorted(versions, key=lambda item: (item.start, item.fold)):
        fold_start, fold_end = max(start, version.start), min(end, version.end)
        if fold_start > fold_end:
            continue
        evidence = folds.get(version.fold, {}).get("price_research")
        part = stock_chart_api._price_predictions(version.path, version.fold, symbol, fold_start, fold_end, evidence)
        if part["status"] != "available":
            continue
        if available is not None:
            for key in ("target_kind", "price_basis", "chart_price_basis", "raw_chart_overlay_allowed", "path_interpolation", "execution_input"):
                if part.get(key) != available.get(key):
                    raise ValueError("跨折绝对收益价位研究口径不一致。")
        available = part
        used_folds.append(version.fold)
        records.extend(part["predictions"])
    if available is None:
        return {"status": "unavailable", "predictions": []}
    records.sort(key=lambda row: (row["time"], row.get("label_end") or ""))
    return {**available, "predictions": records, "source_run_id": source.name, "folds": used_folds}


def _chart(root: Path, inputs: Inputs, frame: pd.DataFrame, market: pd.DataFrame, extra: tuple[list, list],
           replay: dict, *, has_ledger: bool, has_predictions: bool, warnings: list[str]) -> dict:
    from . import stock_chart_research, stock_chart_volume

    symbol, start, end, cost, arm = (inputs.identity[key] for key in ("symbol", "start", "end", "cost", "arm"))
    identity = stock_chart_api._security(symbol)
    chosen = frame.loc[frame["stock"].eq(symbol)] if "stock" in frame else frame
    market = market.loc[market["stock"].eq(symbol)] if "stock" in market else market
    volume_panel = stock_chart_volume.resolve(chosen, symbol, warehouse=False)
    frozen_bars, frozen_status = stock_chart_api._bars(volume_panel, market, start, end)
    history_start = stock_chart_api._history_start(start)
    history, _ = stock_chart_api._bars(volume_panel, market, history_start, start)
    local_evidence = []
    if chosen.empty and extra[0]:
        local, local_market, *_ = stock_chart_api._warehouse_series(identity, start, end, fallback=True, chart_history=True)
        local = stock_chart_volume.resolve(local, symbol, warehouse=True)
        local_evidence, _ = stock_chart_api._bars(local, local_market, history_start, end)
        history = local_evidence
    elif "panel.parquet" in inputs.files and (not history or history[0]["time"] > history_start):
        source = stock_chart_api._stock_rows(inputs.files["panel.parquet"], symbol)
        source = stock_chart_volume.resolve(source, symbol, warehouse=False)
        source_bars, _ = stock_chart_api._bars(source, market, history_start, start)
        history = sorted({row["time"]: row for row in (*source_bars, *history)}.values(), key=lambda row: row["time"])
    local_by_day = {row["time"]: row for row in local_evidence}
    extra_bars = []
    for row in extra[0]:
        base = local_by_day.get(row["time"], {})
        volume = {"volume_shares": None, "volume_status": "unit_unverified"}
        if all(row.get(key) == base.get(key) for key in (*stock_chart_research.PRICES, "volume")):
            volume.update({key: base[key] for key in volume if key in base})
        extra_bars.append(volume | row)
    bars = sorted({row["time"]: row for row in (*extra_bars, *frozen_bars)}.values(), key=lambda row: row["time"])
    observed = [bar["time"] for bar in bars if bar["close"] is not None]
    observed_dates = set(observed)
    nontrading = sorted({row["time"]: row for row in (*extra[1], *frozen_status)
                         if row["time"] not in observed_dates}.values(), key=lambda row: row["time"])
    replay["coverage"].update(market_start=observed[0] if observed else None, market_end=observed[-1] if observed else None)
    prefix = f"/api/expert/replays/{root.name}"
    events = stock_chart_api._event_rows(
        root, arm, "custom", cost, symbol, start, end, download_prefix=f"{prefix}/downloads/",
    ) if has_ledger else []
    standalone = replay["mode"] == "expert_single_stock"
    unavailable = replay["mode"] == "expert_market_only" or chosen.empty
    if has_predictions:
        source, source_report, _ = _source(inputs.identity["source_run_id"])
        price_research = _price_research(source, source_report, inputs.versions, symbol, start, end)
    else:
        price_research = {"status": "unavailable", "predictions": []}

    blend = inputs.identity.get("blend_policy", BlendPolicy().identity())
    return stock_chart_research.attach({
        **identity,
        "context": {"run_id": root.name, "profile": "expert", "fold": None, "cost": cost, "start": start, "end": end,
                    "price_basis": "raw", "price_source": "frozen_and_local_raw" if extra[0] else "frozen_raw",
                    "coverage_start": replay["coverage"]["model_start"], "coverage_end": replay["coverage"]["model_end"],
                    "replay": replay},
        "bars": bars, "nontrading": nontrading,
        "strategies": [{"id": arm, "label": ({
                            "online_knn_volume_trend": "纯在线 KNN",
                            expert_fallback.HYBRID_ARM: (
                                f'KNN {blend["knn_weight_pct"]}% + 多模态 {blend["multimodal_weight_pct"]}%（混合决策分）'
                            ),
                        }.get(arm, "多模态专家")) + (" · 池外单股诊断" if standalone else "组合"),
                        "status": "not_covered" if unavailable else "replayed", "events": events,
                        "positions": stock_chart_api._positions(root, arm, "custom", cost, symbol, start, end) if has_ledger else [],
                        "predictions": stock_chart_api._predictions(
                            root, "baseline", arm, "custom", symbol, start, end, replay=True,
                        ) if has_predictions else [],
                        "decision_evidence": stock_chart_api._decision_evidence(
                            root, arm, "custom", cost, symbol, start, end,
                        ) if has_ledger else {"status": "unavailable", "sessions": [], "candidates": [], "operations": []}}],
        "price_research": price_research,
        "warnings": warnings,
        "sources": [{"kind": replay["mode"], "label": "独立单股模拟" if standalone else "区间复核",
                     "run_id": root.name, "report_url": prefix}],
    }, history_bars=[row for row in history if row["time"] < start], trading_sessions=stock_chart_api._calendar())


def write_progress(root: Path, phase: str, message: str, *, completed: int | None = None,
                   total: int | None = None, percent: float | None = None) -> None:
    progress = None
    if percent is not None:
        progress = {"completed": completed, "total": total, "percent": round(percent, 2)}
    write_json(root / "status.json", {"status": "running", "phase": phase, "message": message, "progress": progress})


def _next_session(day: pd.Timestamp) -> str | None:
    """Read the next confirmed session from the published calendar."""
    from my_strategy.latent_quant import forward

    calendar_path = latent_api._calendar_path()
    if calendar_path.is_file():
        calendar = forward._calendar(calendar_path)
        sessions = forward._ordered_sessions(calendar, (day + pd.Timedelta(days=1)).date())
        return str(sessions[0]) if sessions else None
    return None


def _pending_preview(inputs, timeline, frame, market, roster, predictions, sessions, benchmark,
                     score: str, run_id: str, arm: str, cost: str, fold: Path) -> dict:
    from .expert_sector import _records

    later = timeline.benchmark.index[timeline.benchmark.index > sessions[-1]]
    next_day = str(later[0].date()) if len(later) else _next_session(sessions[-1])
    if next_day is None:
        return {"status": "unavailable", "signal_date": str(sessions[-1].date()), "execution_date": None,
                "notice": "未核验下一交易日，不能生成待执行委托预览。", "orders": []}
    execution_day = pd.Timestamp(next_day)
    planned = simulate(
        frame, predictions[score], sessions.append(pd.DatetimeIndex([execution_day])), benchmark,
        run_id=run_id, strategy=inputs.strategy, initial_cash=inputs.config["initial_cash"],
        cost_multiplier=inputs.cost_multiplier, market_status=market, roster=roster,
        base_cost_model=inputs.cost_model, progress=None,
    )
    execution_label = execution_day.date().isoformat()
    if planned["trades"]["date"].astype(str).eq(execution_label).any():
        raise ValueError("下一交易日预览不得产生成交。")
    pending = planned["orders"].loc[planned["orders"]["date"].astype(str).eq(execution_label)].copy()
    requested = pending["requested_shares"].gt(0)
    pending["status"] = np.where(requested, "pending", "pretrade_rejected")
    pending.loc[requested, "reason"] = None
    pending["filled_shares"] = pd.Series(pd.NA, index=pending.index, dtype="Int64")
    for column in ("execution_price", "fee"):
        if column in pending:
            pending[column] = np.nan
    filename = f"{arm}_{cost}_pending.parquet"
    _write_table(fold / filename, pending)
    fields = ["stock", "board", "industry", "signal_date", "date", "side", "status", "target_weight",
              "requested_shares", "desired_shares", "reference_close"]
    orders = _records(pending.loc[requested].reindex(columns=fields))
    for order in orders:
        order.update(filled_shares=None, execution_price=None)
    return {
        "status": "pending" if orders else "no_pending_orders",
        "signal_date": str(sessions[-1].date()), "execution_date": next_day,
        "notice": ("待执行、未成交。目标交易日仅为下一开盘预申报，不计入本次订单、成交或收益账本。"
                   if orders else "最新信号未形成有效待执行委托；没有新增成交。"),
        "orders": orders,
        "download": f"/api/expert/replays/{run_id}/downloads/custom--{filename}",
    }


def run(*, run_id: str, spec: dict) -> Path:
    """Replay an approved account or preserve candidate price and model coverage separately."""
    if spec.get("scope") in {"watchlist", "single_stock"}:
        from .expert_personal_replay import run as run_personal

        return run_personal(run_id=run_id, spec=spec)
    if _is_forward_release(spec):
        from .expert_approved_replay import run as run_approved

        return run_approved(run_id=run_id, spec=spec)
    root = latent_api._run_folder(run_id)
    if root.name != run_id:
        raise ValueError("回放目录身份不一致。")
    root.mkdir(parents=True, exist_ok=True)
    if any(path.name != "expert.log" for path in root.iterdir()):
        raise ValueError("回放运行目录已有工件。")
    try:
        write_progress(root, "verify_inputs", "正在核验冻结模型、行情、股票池和费用输入。")
        inputs = _inputs(spec)
        timeline = _timeline(inputs)
        roster = _roster(inputs)
        extra = _extra_market(inputs, timeline, roster)
        identity, archives = _identity(inputs, timeline, roster, extra)
        if spec.get("input_identity") is not None and spec["input_identity"] != identity:
            raise ValueError("冻结输入在任务提交后发生变化。")
        sessions = timeline.sessions
        requested = timeline.requested
        start, end, arm, cost = (identity[key] for key in ("start", "end", "arm", "cost"))
        coverage = {"requested_start": start, "requested_end": end,
                    "model_start": str(requested[0].date()) if len(requested) else None,
                    "model_end": str(requested[-1].date()) if len(requested) else None}
        replay = {
            "mode": "expert_portfolio", "run_id": run_id, "approval": identity["approval"],
            "portfolio_anchor": timeline.anchor, "source_run_id": identity["source_run_id"], "coverage": coverage,
        }
        warnings = []
        if not len(sessions):
            replay["mode"] = "expert_market_only"
            warnings.append("所选日期暂无可用的冻结专家模型。")
        elif coverage["model_start"] > start or coverage["model_end"] < end:
            warnings.append(f"可回放的冻结模型覆盖 {coverage['model_start']} 至 {coverage['model_end']}；其余日期按本地日线覆盖显示。")
        frame = market = predictions = pd.DataFrame()
        outside = identity["outside_original_pool"]
        if len(sessions):
            frame, roster, market, sessions, benchmark, predictions = _tape(inputs, timeline)
            if "generated_tail" in frame.attrs:
                coverage["generated_tail"] = frame.attrs["generated_tail"]
                generated_days = coverage["generated_tail"].get("generated_dates", [])
                if generated_days:
                    from .expert_tail_replay import adjustment_disclosure
                    warnings.append(
                        f"{generated_days[0]} 至 {generated_days[-1]} 使用同一冻结混合模型补算候选和账本；"
                        + adjustment_disclosure(coverage["generated_tail"])
                    )
                    mismatched = [name for name, proof in coverage["generated_tail"].get(
                        "inference_code_sha256", {},
                    ).items() if not proof["match"]]
                    if mismatched:
                        warnings.append(
                            f"{', '.join(mismatched)} 与训练归档的字节哈希不同；已通过全部 "
                            f"{coverage['generated_tail']['archived_raw_knn_verified_rows']} 行旧 KNN 原始分位数逐值对账后才续算。"
                        )
            predictions.index = frame.index
        if len(sessions) and outside and identity["approval"] == "candidate":
            frame = market = pd.DataFrame()
            try:
                missing = [record["unavailable"] for record in identity["native_experts"].values() if "unavailable" in record]
                if missing:
                    raise ValueError(missing[0])
                frame, roster, market, benchmark, predictions, details, audit = _single_stock(
                    inputs, timeline, archives, predictions,
                )
                coverage.update(details)
                effective = {}
                for fold, experts in audit.items():
                    for expert, statistics in experts.items():
                        used = [device for device, calls in statistics["calls"].items() if calls]
                        if used:
                            effective[f"{fold}/{expert}"] = " + ".join(used)
                replay.update(mode="expert_single_stock", devices={"requested_device": "GPU", "effective_devices": effective, "audit": audit})
                warnings.append("该股未进入原组合。独立账户按同日冻结池分数的排名门槛模拟，仓位、现金和成交独立计算。")
                warnings.append("池外特征根据可核验的本地历史行情重建；供应商当时版本和发布时间仍未核验。")
            except (OSError, ValueError) as error:
                replay["mode"] = "expert_market_only"
                predictions = pd.DataFrame()
                warnings.append(f"池外单股诊断缺少可核验输入。{error}")
        elif outside and len(sessions):
            warnings.append("该股票未进入发布组合，行情仍可查阅。")
        if replay_identity(spec) != identity:
            raise ValueError("冻结输入在读取时发生变化。")
        context = create_run_context(
            task=TASK, run_id=run_id, as_of_date=coverage["model_end"] or end, config=identity,
            data_version=stable_hash({"frozen": identity["datasets"], "market": identity["market_sha256"],
                                      "independent": coverage.get("input_version")}), seed=inputs.config.get("seed", 42),
        )
        has_predictions = not predictions.empty
        has_ledger = has_predictions and len(sessions) > 1
        validation = ledger_metrics = ledger_scope = opening_cash = opening_equity = window_return = None
        pending_preview, generated_days = None, []
        decision_validation = None
        if has_predictions:
            fold = context.subdir("backtests", "custom")
            active = predictions.loc[predictions["score"].notna()].copy()
            active["label_end"] = pd.NaT
            active["target"] = float("nan")
            _write_table(fold / f"{arm}_predictions.parquet", active)
            generated_days = coverage.get("generated_tail", {}).get("generated_dates", [])
            if generated_days:
                generated_panel = frame.loc[frame["date"].isin(pd.to_datetime(generated_days))].copy()
                generated_panel[["label_end", "target"]] = pd.DataFrame(
                    {"label_end": pd.NaT, "target": np.nan}, index=generated_panel.index,
                )
                _write_table(fold / f"{arm}_generated_tail_panel.parquet", generated_panel)
        if has_ledger:
            write_progress(root, "portfolio", f"正在逐日回放：0/{len(sessions)} 个交易日。",
                           completed=0, total=len(sessions), percent=5)
            score = "execution_score" if replay["mode"] == "expert_single_stock" else "score"

            def report_session(completed: int, total: int) -> None:
                write_progress(root, "portfolio", f"正在逐日回放：{completed}/{total} 个交易日。",
                               completed=completed, total=total, percent=5 + 85 * completed / total)

            outcome = simulate(
                frame, predictions[score], sessions, benchmark, run_id=run_id, strategy=inputs.strategy,
                initial_cash=inputs.config["initial_cash"], cost_multiplier=inputs.cost_multiplier,
                market_status=market, roster=roster, base_cost_model=inputs.cost_model, progress=report_session,
            )
            validation = _verify_ledger(outcome, sessions)
            decision_validation = expert_decision_evidence.reconcile(outcome)
            prior_day = outcome["daily"].loc[outcome["daily"]["date"].lt(coverage["model_start"])]
            opening_cash = float(prior_day["cash"].iloc[-1]) if len(prior_day) else inputs.config["initial_cash"]
            opening_equity = float(prior_day["equity"].iloc[-1]) if len(prior_day) else inputs.config["initial_cash"]
            window_return = float(outcome["daily"]["equity"].iloc[-1]) / opening_equity - 1
            for name in REPLAY_LEDGERS:
                _write_table(fold / f"{arm}_{cost}_{name}.parquet", outcome[name])
            ledger_metrics = outcome["metrics"]
            ledger_scope = {"start": timeline.anchor, "end": coverage["model_end"], "sessions": len(sessions)}
            if generated_days:
                pending_preview = _pending_preview(
                    inputs, timeline, frame, market, roster, predictions, sessions, benchmark,
                    score, run_id, arm, cost, fold,
                )
            metrics = pd.DataFrame([ledger_metrics]).drop(columns=["reasons"]).assign(
                ledger_start=timeline.anchor, ledger_end=coverage["model_end"], window_start=start, window_return=window_return,
                opening_cash=opening_cash, opening_equity=opening_equity,
            )
            _write_table(context.subdir("reports") / "metrics.csv", metrics)
        elif has_predictions:
            warnings.append("当前仅一个可用交易日，保留预测，等待下一有证据的交易日才有模拟成交。")
        sector_report = None
        if has_ledger:
            write_progress(root, "sector_artifacts", "正在生成市场概要、行业账本和图件。", percent=94)
            from .expert_sector import write_sector_artifacts

            market_panel = frame.copy()
            sector_report = write_sector_artifacts(
                root, market_panel, timeline.benchmark["close"],
                outcome["selection_candidates"], outcome["sector_candidate_daily"],
                provider=inputs.identity.get("sector_provider", "capco"),
                snapshot_identity=inputs.identity.get("sector_snapshot"),
            )
        stores_content = inputs.config.get("model_spec") is not None
        write_json(context.subdir("data_snapshots") / "source_references.json", {
            name: {
                "source_run_id": identity["source_run_id"] if stores_content else inputs.config["source_run_id"],
                "path": f"frozen_inputs/{Path(name).stem}/{name}" if stores_content else f"data_snapshots/{name}",
                "sha256": identity["datasets"][name],
                "storage": "expert_content" if stores_content else "run_snapshot",
            }
            for name in inputs.files
        })
        if "generated_tail" in coverage:
            write_json(context.subdir("data_snapshots") / "generated_tail.json", {
                **coverage["generated_tail"], "local_input_revision": identity.get("local_tail_inputs"),
            })
        report = {
            "mode": replay["mode"], "run": context.to_dict(), "source": identity, "coverage": coverage,
            "window": {"start": start, "end": end,
                       "sessions": len(requested), "stock_count": len(roster) if has_predictions else 0, "portfolio_anchor": timeline.anchor,
                       "opening_cash": opening_cash, "opening_equity": opening_equity, "window_return": window_return},
            "ledger_metrics": ledger_metrics, "verification": validation, "decision_verification": decision_validation,
            "ledger_scope": ledger_scope, "pending_orders": pending_preview, "sector_resonance": sector_report,
            "qualification": {
                "expert_single_stock": "冻结专家版本和同日原组合排名门槛下的独立单股研究模拟。",
                "expert_portfolio": "同一冻结股票池与仓位规则下的连续组合模拟，视图按所选股票筛选。",
                "expert_market_only": "本地原始日线及已核验交易状态。",
            }[replay["mode"]],
            "chart": _chart(root, inputs, frame, market, extra, replay, has_ledger=has_ledger,
                            has_predictions=has_predictions, warnings=warnings),
        }
        path = context.subdir("reports") / REPORT
        write_progress(root, "finalizing", "正在封存回测报告并核验结果。", percent=98)
        write_json(path, report)
        write_json(root / "status.json", {"status": "completed", "phase": "complete"})
        return path
    except Exception as error:
        write_json(root / "status.json", {"status": "failed", "phase": "evidence", "message": str(error)})
        raise


def download(handler: Any, run_id: str, file_id: str) -> None:
    if file_id.startswith("sector-view--"):
        from .expert_sector import view_download

        latent_api._download(handler, view_download(run_id, file_id))
        return
    root = latent_api._run_folder(run_id)
    try:
        status = latent_api._read(_file(root, "status.json"))
        report = latent_api._read(_file(root, f"reports/{REPORT}"))
        if report.get("mode") in {"expert_watchlist", "expert_independent_stock"}:
            if (root.name != run_id or status.get("status") != "completed"
                    or report["run"]["run_id"] != run_id or report["run"]["task"] != TASK):
                raise ValueError("回放未完成")
            from .expert_personal_replay import authorized_download

            latent_api._download(handler, _file(root, authorized_download(report, file_id)))
            return
        source = report["source"]
        if (root.name != run_id or status.get("status") != "completed" or report["mode"] not in ("expert_portfolio", "expert_single_stock")
                or report["run"]["run_id"] != run_id or report["run"]["task"] != TASK):
            raise ValueError("回放未完成")
        arm, cost = source["arm"], source["cost"]
        if not re.fullmatch(r"[a-z][a-z0-9_]*", arm) or cost not in {"normal", "double"}:
            raise ValueError("不支持的工件上下文")
        allowed = {"metrics.csv": "reports/metrics.csv"}
        names = [f"{arm}_predictions.parquet", *(f"{arm}_{cost}_{name}.parquet" for name in (
            *REPLAY_LEDGERS, "pending",
        ))]
        allowed.update({f"custom--{item}": f"backtests/custom/{item}" for item in names})
        if file_id not in allowed:
            from .expert_sector import authorized_download

            relative = authorized_download(root, report, file_id)
            if relative is not None:
                allowed[file_id] = relative
        file = _file(root, allowed[file_id])
    except (KeyError, OSError, ValueError) as error:
        raise latent_api.RouteError(404, "unknown_expert_replay_artifact", "没有此项组合回放工件。") from error
    latent_api._download(handler, file)
