"""Verified inference from the frozen 120-stock numeric RAG candidate."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from hashlib import file_digest
import json
from pathlib import Path
import re
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from my_strategy.core.run_context import stable_hash
from my_strategy.latent_quant.models import QUANTILE_COLUMNS, _matrix
from .evidence_api import LARGE_SAMPLE, MAX_CASES_PER_ANCHOR, MIN_OUTCOMES, PREFIX as EVIDENCE_PREFIX
from .rag_opt_models import ABSOLUTE_TARGET_KIND
from .rag_training_panel import BASE_FEATURES, STRUCTURE_FEATURES
from .rag_training_retrieval import NUMERIC_FEATURES, WINDOW, _summarize

_Q = tuple(QUANTILE_COLUMNS)
_STRUCTURED = (*BASE_FEATURES, *STRUCTURE_FEATURES)
_NUMERIC = (*_STRUCTURED, *NUMERIC_FEATURES)
_SHA = re.compile(r"[0-9a-f]{64}")
_STOCK = re.compile(r"[0-9]{6}\.(SH|SZ)")
_SHANGHAI = ZoneInfo("Asia/Shanghai")
SCORER_SCHEMA = "khquant_numeric_shadow_model_v1"
BUNDLE_SCHEMA = "khquant_numeric_shadow_daily_v1"
SOURCE_ROLES = ("raw", "hfq", "execution_reference", "benchmark", "calendar", "feature_panel", "retrieval")
FORECAST_COLUMNS = ("stock", "date", *_Q, "score", "absolute_q10", "absolute_q50", "absolute_q90", "rag_available")
_OHLC = ("open", "high", "low", "close")
_OPTIONAL_EXECUTION = ("provider_preclose", "prev_trade_close", "limit_up", "limit_down", "limit_pct")


def _read(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"无效的候选 JSON 清单。{path.name}")
    return value


def _sha(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _day(value: str) -> date:
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError("候选日期应为 YYYY-MM-DD。")
    return parsed


def _artifact(root: Path, relative: str, expected_sha: str) -> Path:
    if not _SHA.fullmatch(expected_sha) or Path(relative).is_absolute():
        raise ValueError("候选制品路径或哈希无效。")
    root = root.resolve(strict=True)
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file() or _sha(path) != expected_sha:
        raise ValueError(f"候选制品路径或摘要不符。{relative}")
    return path


@dataclass(frozen=True)
class _QuantileModel:
    features: tuple[str, ...]
    offsets: np.ndarray
    models: tuple
    identity: dict

    def apply(self, rows: pd.DataFrame) -> np.ndarray:
        if rows.empty:
            return np.empty((0, len(_Q)))
        raw = np.column_stack([model.predict(_matrix(rows, self.features), thread_count=1) for model in self.models])
        calibrated = np.sort(np.sort(raw, axis=1) + self.offsets, axis=1)
        if not np.isfinite(calibrated).all():
            raise ValueError("候选模型产生非有限分位数。")
        return calibrated


@dataclass(frozen=True)
class ShadowScorer:
    relative: _QuantileModel
    structure: _QuantileModel
    absolute: _QuantileModel
    last_label_end: str
    evaluation_start: str
    evaluation_end: str
    manifest: dict


def _load_model(root: Path, fold: str, arm: str, name: str, expected: tuple[str, ...]) -> tuple[_QuantileModel, dict]:
    from catboost import CatBoostRegressor

    relative = f"models/{fold}/{arm}/{name}"
    metadata_path = root / relative
    entry = _read(metadata_path)
    if entry.get("schema") != "khquant_rag_training_models_v1" or entry.get("run_id") != root.name:
        raise ValueError("候选模型清单与研究运行不一致。")
    if (entry.get("fold") != fold or entry.get("arm") != arm or tuple(entry.get("features", [])) != expected
            or set(entry.get("files", {})) != set(_Q) or entry.get("quantile_levels") != [0.1, 0.5, 0.9]):
        raise ValueError("候选模型的分位数或特征顺序不一致。")
    identity = {key: entry[key] for key in ("schema", "run_id", "data_version", "fold", "arm", "features", "files")}
    if entry.get("model_version") != stable_hash(identity):
        raise ValueError("候选模型标识摘要不匹配。")
    calibration = entry.get("calibration", {})
    if calibration.get("method") != "additive_residual_quantiles":
        raise ValueError("候选模型缺少可重放的分位数校准。")
    offsets = np.asarray(calibration.get("offsets", []), dtype=float)
    if offsets.shape != (len(_Q),) or not np.isfinite(offsets).all():
        raise ValueError("候选校准偏移无效。")
    models = []
    for quantile in _Q:
        record = entry["files"][quantile]
        if record["path"] != f"models/{fold}/{arm}/{quantile}.cbm":
            raise ValueError("候选模型制品路径与分位数不匹配。")
        path = _artifact(root, record["path"], record["sha256"])
        model = CatBoostRegressor()
        model.load_model(str(path))
        if tuple(model.feature_names_) != expected:
            raise ValueError("CatBoost 内置特征顺序与清单不匹配。")
        models.append(model)
    identity |= {"model_version": entry["model_version"], "calibration": calibration,
                 "metadata": relative, "metadata_sha256": _sha(metadata_path)}
    return _QuantileModel(expected, offsets, tuple(models), identity), entry


def _latest_label(stages: dict, before: str) -> str:
    ends = [_day(stages[part]["last_label_end"]) for part in ("train", "validation", "calibration")]
    if not ends[0] < ends[1] < ends[2] < _day(before):
        raise ValueError("候选模型的训练、校准或评估时点顺序无效。")
    return ends[-1].isoformat()


def load_scorer(relative_run: Path, absolute_run: Path, *, fold: str = "oos_3") -> ShadowScorer:
    """Load a pinned relative, structure fallback and absolute model bundle."""
    if fold not in {"oos_1", "oos_2", "oos_3"}:
        raise ValueError("影子推理要求明确的开发折模型。")
    relative_run, absolute_run = relative_run.resolve(strict=True), absolute_run.resolve(strict=True)
    if any(_read(root / "status.json").get("status") != "completed" for root in (relative_run, absolute_run)):
        raise ValueError("候选模型来源研究尚未完成。")
    report_path = relative_run / f"reports/{fold}_training.json"
    report = _read(report_path)
    if report.get("period") != fold:
        raise ValueError("候选模型与折报告不一致。")
    start, end = report["evaluation_start"], report["evaluation_end"]
    if _day(end) < _day(start):
        raise ValueError("候选模型评估区间无效。")
    relative, rel_record = _load_model(relative_run, fold, "numeric", "model.json", _NUMERIC)
    structure, struct_record = _load_model(relative_run, fold, "structure", "model.json", _STRUCTURED)
    for name, record in (("numeric", rel_record), ("structure", struct_record)):
        if report["arms"][name]["model"] != record:
            raise ValueError("分位模型与冻结折报告不符。")
    absolute, abs_record = _load_model(absolute_run, fold, "absolute", "optimization_model.json", _NUMERIC)
    if abs_record.get("target_kind") != ABSOLUTE_TARGET_KIND:
        raise ValueError("绝对收益模型的标签口径不符。")
    opt_path = absolute_run / "reports/rag-optimization.json"
    optimization = _read(opt_path)
    lineage = optimization["development"]["model_lineage"]["windows"][fold]
    if (lineage["models"]["absolute"] != abs_record
            or lineage["first_session"] != start or lineage["last_session"] != end):
        raise ValueError("绝对收益模型与冻结优化报告不符。")
    end_label = max(_latest_label(report["stages"], start), _latest_label(abs_record["training_stages"], start))
    manifest = {
        "schema": SCORER_SCHEMA, "fold": fold, "last_label_end": end_label,
        "evaluation_start": start, "evaluation_end": end, "score_threshold": 0.00372,
        "absolute_target": ABSOLUTE_TARGET_KIND, "relative_target": "excess_return_5d_vs_csi300_next_open",
        "relative_report_sha256": _sha(report_path), "absolute_report_sha256": _sha(opt_path),
        "models": {"numeric": relative.identity, "structure": structure.identity, "absolute": absolute.identity},
    }
    manifest["scorer_id"] = stable_hash(manifest)
    return ShadowScorer(relative, structure, absolute, end_label, start, end, manifest)


def score_day(scorer: ShadowScorer, rows: pd.DataFrame, day: str) -> pd.DataFrame:
    """Apply the exact archived model math to eligible, close-known rows."""
    requested = _day(day)
    if requested <= _day(scorer.last_label_end):
        raise ValueError("信号日期须晚于模型的最后校准标签日期。")
    columns = {"stock", "date", "signal_eligible", *_NUMERIC}
    if not rows.columns.is_unique or not rows.index.is_unique or not columns.issubset(rows.columns):
        raise ValueError("当日候选特征缺列或行列键重复。")
    dates = pd.to_datetime(rows["date"], errors="raise")
    if not dates.eq(pd.Timestamp(requested)).all() or rows["stock"].duplicated().any():
        raise ValueError("候选特征必须只包含请求日和唯一股票。")
    if not rows["stock"].astype("string").str.fullmatch(_STOCK).fillna(False).all():
        raise ValueError("候选特征包含无效股票代码。")
    if not rows["signal_eligible"].isin([False, True]).all():
        raise ValueError("候选特征须显式区分可评分股票。")
    scored = rows.loc[rows["signal_eligible"].eq(True)]
    if scored.empty:
        return pd.DataFrame(columns=FORECAST_COLUMNS, index=scored.index)
    if not scored["rag_numeric_available"].isin([0, 1]).all():
        raise ValueError("候选特征缺少明确的近邻可用状态。")
    available = scored["rag_numeric_available"].eq(1)
    relative = scorer.structure.apply(scored)
    relative[available] = scorer.relative.apply(scored.loc[available])
    absolute = scorer.absolute.apply(scored)
    result = scored[["stock"]].assign(date=dates.loc[scored.index])
    for i, column in enumerate(_Q):
        result[column] = relative[:, i]
        result[f"absolute_{column}"] = absolute[:, i]
    result["score"] = result["q50"]
    result["rag_available"] = available.astype(bool)
    return result[list(FORECAST_COLUMNS)]


def _dated(path: Path, day: str, columns: Sequence[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(path, columns=columns, filters=[("date", "=", pd.Timestamp(_day(day)))])


def archived_day(scorer: ShadowScorer, day: str, relative_run: Path, absolute_run: Path) -> tuple[pd.DataFrame, dict]:
    """Replay a dated archived fold and reconcile both actual forecast ledgers."""
    if not _day(scorer.evaluation_start) <= _day(day) <= _day(scorer.evaluation_end):
        raise ValueError("归档复算请求不在候选开发折范围内。")
    if (scorer.relative.identity["run_id"] != relative_run.name
            or scorer.absolute.identity["run_id"] != absolute_run.name):
        raise ValueError("归档复算来源与候选模型不一致。")
    feature_path = relative_run / "data_snapshots/feature-panel.parquet"
    fold = scorer.manifest["fold"]
    rel_path = relative_run / f"backtests/{fold}/numeric_predictions.parquet"
    abs_path = absolute_run / f"models/{fold}/absolute/optimization_forecasts.parquet"
    rows = _dated(feature_path, day)
    scores = score_day(scorer, rows, day).sort_values("stock").reset_index(drop=True)
    if scores.empty:
        raise ValueError("归档缺少该交易日真实可评分股票。")
    differences = {}
    for name, path, cols in (("relative", rel_path, list(_Q)), ("absolute", abs_path, [f"absolute_{q}" for q in _Q])):
        expected = _dated(path, day, ["stock", "date", *_Q]).sort_values("stock").reset_index(drop=True)
        if not expected[["stock", "date"]].equals(scores[["stock", "date"]]):
            raise ValueError("当日归档股票集合与精确评分输入不一致。")
        maximum = float(np.max(np.abs(expected[list(_Q)].to_numpy() - scores[cols].to_numpy())))
        if not np.isfinite(maximum) or maximum > 1e-8:
            raise ValueError(f"{name} 候选复算超过数值容差。{maximum}")
        differences[name] = maximum
    return scores, {"mode": "historical_staging", "day": day, "rows": len(scores), "scorer_id": scorer.manifest["scorer_id"],
                    "max_prediction_differences": differences,
                    "sources_sha256": {name: _sha(path) for name, path in
                                        (("features", feature_path), ("relative", rel_path), ("absolute", abs_path))}}

def _timestamp(value: str) -> datetime:
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("日包时间须带时区。")
    return stamp.astimezone(_SHANGHAI)


def _table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        result = pd.read_parquet(path)
    elif path.suffix == ".csv":
        result = pd.read_csv(path, dtype={"stock": "string", "neighbor_stock": "string"})
    else:
        raise ValueError("日包输入只接受 Parquet 或 CSV。")
    if not result.columns.is_unique:
        raise ValueError("日包输入有重复列。")
    return result


def _daily_table(path: Path, required: set[str], day: date, *, one_per_stock: bool = False) -> pd.DataFrame:
    frame = _table(path)
    if not {"date", *required}.issubset(frame.columns):
        raise ValueError(f"日包文件缺少必要列。{path.name}")
    dates = pd.to_datetime(frame["date"], errors="raise")
    if not dates.eq(pd.Timestamp(day)).all() or (one_per_stock and frame["stock"].duplicated().any()):
        raise ValueError(f"日包文件包含其他交易日或重复股票。{path.name}")
    frame["date"] = dates
    return frame


def _verified_prices(roster: Sequence[str], eligible: pd.Index, paths: dict[str, Path], day: date) -> pd.DataFrame:
    raw = _daily_table(paths["raw"], {"stock", "has_trade_price", "market_status", "source", *_OHLC}, day,
                       one_per_stock=True).set_index("stock")
    execution = _daily_table(paths["execution_reference"], {"stock", "volume", "amount", *_OHLC}, day,
                             one_per_stock=True).set_index("stock")
    hfq = _daily_table(paths["hfq"], {"stock", "hfq_factor", "factor_effective_date", *_OHLC}, day,
                       one_per_stock=True).set_index("stock")
    if (sorted(raw.index.tolist()) != list(roster)
            or not execution.index.isin(roster).all() or not hfq.index.isin(roster).all()
            or not raw["has_trade_price"].isin([0, 1]).all()
            or not raw["market_status"].isin(["tradable", "suspended", "delisted", "unknown"]).all()
            or not raw["source"].astype("string").fillna("").str.strip().ne("").all()):
        raise ValueError("原价行情缺少冻结股票的逐股成交状态或来源。")
    traded = raw.index[raw["has_trade_price"].eq(True)]
    if (not eligible.isin(traded).all() or not eligible.isin(hfq.index).all()
            or not traded.isin(execution.index).all()
            or not raw["market_status"].eq("tradable").eq(raw["has_trade_price"].eq(True)).all()
            or raw.loc[raw.index.difference(traded), list(_OHLC)].notna().any(axis=None)):
        raise ValueError("候选股票的原价、成交状态、复权或成交参考缺失或冲突。")
    raw_prices = raw.loc[traded, list(_OHLC)].to_numpy(dtype=float)
    matched = execution.loc[traded, list(_OHLC)].to_numpy(dtype=float)
    size = execution.loc[traded, ["volume", "amount"]].to_numpy(dtype=float)
    opening, high, low, close = raw_prices.T
    if (not np.isfinite(raw_prices).all() or not (raw_prices > 0).all()
            or not np.isfinite(size).all() or not (size > 0).all()
            or not (high >= np.maximum(opening, close)).all() or not (low <= np.minimum(opening, close)).all()
            or not np.allclose(raw_prices, matched, atol=1e-8, rtol=1e-9)):
        raise ValueError("原价与成交参考的同日量价不能逐股对账。")
    hfq = hfq.loc[eligible]
    factors = hfq["hfq_factor"].to_numpy(dtype=float)
    effective = pd.to_datetime(hfq["factor_effective_date"], errors="raise")
    scaled = hfq[list(_OHLC)].to_numpy(dtype=float)
    expected = raw.loc[eligible, list(_OHLC)].to_numpy(dtype=float) * factors[:, None]
    if (not np.isfinite(factors).all() or not (factors > 0).all() or not effective.le(pd.Timestamp(day)).all()
            or not np.allclose(expected, scaled, atol=1e-8, rtol=1e-9)):
        raise ValueError("原价、有效日期复权因子和成交参考不能逐股对账。")
    market = raw[["has_trade_price", "market_status", "source", *_OHLC]].rename(
        columns={name: f"trade_{name}" for name in _OHLC}
    )
    execution_columns = ["amount", "volume", *[name for name in _OPTIONAL_EXECUTION if name in execution]]
    return market.join(execution.loc[traded, execution_columns]).reset_index()


def _verify_retrieval(path: Path, eligible: pd.DataFrame, roster: Sequence[str], day: date,
                      index_revision: str, *, cutoff: str | None = None) -> dict[str, list[dict]]:
    required = {"stock", "mode", "rank", "neighbor_stock", "neighbor_date", "neighbor_start",
                "neighbor_label_end", "neighbor_target", "neighbor_window", "similarity"}
    audit = _daily_table(path, required, day)
    anchors = pd.to_datetime(audit["neighbor_date"], errors="raise")
    starts = pd.to_datetime(audit["neighbor_start"], errors="raise")
    known = pd.to_datetime(audit["neighbor_label_end"], errors="raise")
    if cutoff and not known.le(pd.Timestamp(cutoff)).all():
        raise ValueError("数字近邻标签晚于冻结的开发期截止日。")
    query_start = pd.to_datetime(eligible["rag_start"], errors="raise")
    similarities = audit["similarity"].to_numpy(dtype=np.float32)
    targets = audit["neighbor_target"].to_numpy(dtype=float)
    if (not audit["mode"].eq("numeric").all() or not audit["neighbor_window"].eq(WINDOW).all()
            or not (starts.le(anchors) & anchors.lt(known) & known.lt(pd.Timestamp(day))).all()
            or not audit["stock"].isin(eligible.index).all() or not audit["neighbor_stock"].isin(roster).all()
            or not query_start.dropna().le(pd.Timestamp(day)).all()
            or not np.isfinite(targets).all() or not (np.abs(similarities) <= 1).all()):
        raise ValueError("数字近邻存在未成熟结果、池外证券或无效证据。")
    overlaps_query = audit["stock"].eq(audit["neighbor_stock"]) & anchors.ge(audit["stock"].map(query_start))
    if overlaps_query.any() or audit["stock"].map(query_start).isna().any():
        raise ValueError("数字近邻与查询窗口重叠或缺少窗口起点。")
    audit = audit.assign(neighbor_date=anchors, neighbor_start=starts, neighbor_target=targets, similarity=similarities)
    for _, group in audit.groupby(["stock", "neighbor_stock"], sort=False, observed=True):
        ordered = group.sort_values("neighbor_start")
        if ordered["neighbor_start"].le(ordered["neighbor_date"].shift()).any():
            raise ValueError("数字近邻包含重叠或重复案例。")
    summaries = {}
    for symbol, group in audit.groupby("stock", sort=False, observed=True):
        if (len(group) > LARGE_SAMPLE or not np.array_equal(np.sort(group["rank"]), np.arange(1, len(group) + 1))
                or group.groupby("neighbor_date").size().gt(MAX_CASES_PER_ANCHOR).any()):
            raise ValueError("数字近邻违反锁定的排名或日期样本上限。")
        summaries[symbol] = _summarize(group["neighbor_target"].to_numpy(), group["similarity"].to_numpy(),
                                       group["neighbor_date"].to_numpy(), MIN_OUTCOMES)
    empty = (np.nan, np.nan, np.nan, np.nan, np.nan, 0, 0, 0)
    expected = np.asarray([summaries.get(symbol, empty) for symbol in eligible.index])
    actual = eligible[list(NUMERIC_FEATURES)].to_numpy(dtype=float)
    if not np.allclose(actual, expected, atol=1e-8, rtol=0, equal_nan=True):
        raise ValueError("数字近邻摘要、数量或可用状态不能与成熟案例对账。")
    neighbors = {symbol: [] for symbol in eligible.index}
    top = audit.loc[audit["rank"].le(5)].sort_values(["stock", "rank"])
    for row in top.itertuples(index=False):
        start, end = row.neighbor_start.date().isoformat(), row.neighbor_date.date().isoformat()
        query = urlencode({"symbol": row.neighbor_stock, "window": WINDOW, "end": end,
                           "as_of": day.isoformat(), "revision": index_revision})
        neighbors[row.stock].append({
            "symbol": row.neighbor_stock, "start": start, "date": end, "window": WINDOW,
            "score": round(float(row.similarity), 6), "evidence_url": EVIDENCE_PREFIX + "case?" + query,
        })
    return neighbors


def load_daily_bundle(
    bundle: Path, *, day: str, roster: Sequence[str], index_revision: str, index_day: str,
    frozen_sources: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Read an immutable trusted-producer bundle and refuse stale or partial inputs."""
    requested = _day(day)
    bundle = bundle.resolve(strict=True)
    record = _read(bundle / "manifest.json")
    if record.get("schema") != BUNDLE_SCHEMA or record.get("date") != day:
        raise ValueError("候选当日日包架构或交易日不符。")
    if (index_day != day or record.get("index_day") != day or not _SHA.fullmatch(index_revision)
            or record.get("index_revision") != index_revision):
        raise ValueError("候选日包与当日 RAG 索引修订不一致。")
    roster_list = sorted(roster)
    if (not roster_list or len(roster_list) != len(set(roster_list)) or record.get("roster") != roster_list
            or not all(_STOCK.fullmatch(symbol) for symbol in roster_list)):
        raise ValueError("候选当日股票池与锁定名单不一致。")
    available = _timestamp(record["available_at"])
    # The verified next date is checked against the separately frozen calendar below.
    next_day = _day(record["next_session"])
    if (available.date() != requested or available.hour < 15 or available > datetime.now(_SHANGHAI)
            or requested >= next_day):
        raise ValueError("候选日包须在已收盘的当日封存，成交日必须在其后。")
    files = record.get("files", {})
    if set(files) != set(SOURCE_ROLES):
        raise ValueError("候选日包缺少绑定的行情、日历或特征证据。")
    versions = record.get("source_versions", {})
    cutoff = None
    if frozen_sources is not None:
        from .rag_shadow import DEVELOPMENT_END
        cutoff = DEVELOPMENT_END
        if (record.get("retrieval_development_end") != cutoff or set(frozen_sources) != {"feature_panel", "retrieval"}
                or any(versions.get(k) != v for k, v in frozen_sources.items())):
            raise ValueError("独立观察日包的特征、检索来源或标签截止日与开发版本不符。")
    if set(versions) != set(SOURCE_ROLES) or not all(isinstance(value, str) and value.strip() for value in versions.values()):
        raise ValueError("候选日包缺少输入版本。")
    paths = {role: _artifact(bundle, item["path"], item["sha256"]) for role, item in files.items()}

    calendar = _table(paths["calendar"])
    flags = calendar["is_trading_day"]
    dates = pd.to_datetime(calendar["date"], errors="raise")
    if dates.hasnans or dates.duplicated().any() or not dates.eq(dates.dt.normalize()).all() or not flags.isin([0, 1]).all():
        raise ValueError("候选交易日历有缺失、重复或无效标识。")
    sessions = sorted(dates[flags.eq(1)].dt.date)
    following = next((date for date in sessions if date > requested), None)
    if (requested not in sessions or following != next_day
            or not pd.date_range(requested, next_day).isin(dates).all()):
        raise ValueError("候选次日与交易日历无法对账。")

    benchmark = _daily_table(paths["benchmark"], {"stock", "open", "close"}, requested)
    index_prices = benchmark[["open", "close"]].to_numpy(dtype=float)
    if (len(benchmark) != 1 or not benchmark["stock"].eq("000300.SH").all()
            or not np.isfinite(index_prices).all() or not (index_prices > 0).all()):
        raise ValueError("候选日包缺少沪深 300 当日开收盘。")
    rows = _daily_table(paths["feature_panel"], {"stock", "signal_eligible", "ineligible_reason", "industry", "board",
                                                 "rag_start", *_NUMERIC},
                        requested, one_per_stock=True)
    if sorted(rows["stock"].tolist()) != roster_list or not rows["signal_eligible"].isin([False, True]).all():
        raise ValueError("特征面板没有完整覆盖锁定股票池。")
    inactive = rows.loc[rows["signal_eligible"].ne(True), "ineligible_reason"]
    if not inactive.astype("string").fillna("").str.strip().ne("").all():
        raise ValueError("日包须逐股记录不能评分的原因。")
    eligible = rows.loc[rows["signal_eligible"].eq(True)].set_index("stock")
    if eligible.empty:
        raise ValueError("日包没有通过来源和覆盖校验的可评分证券。")
    if {"target", "label_end", "trade_date", "absolute_target"}.intersection(rows.columns):
        raise ValueError("盘后影子特征包不能含有收益标签或未来成交日期。")
    if eligible[["industry", "board"]].astype("string").fillna("").apply(
        lambda values: values.str.strip().str.lower().isin(["", "unknown"])
    ).any(axis=None):
        raise ValueError("可评分股票缺少时点行业或板块证据。")
    features = eligible[list(_STRUCTURED)].to_numpy(dtype=float)
    if np.isinf(features).any() or not np.isfinite(features).any(axis=1).all():
        raise ValueError("可评分股票缺少可验证数值特征。")
    market = _verified_prices(roster_list, eligible.index, paths, requested)
    if set(rows.columns).intersection(market.columns) != {"stock"}:
        raise ValueError("特征表不能覆盖核验后的行情字段。")
    neighbors = _verify_retrieval(paths["retrieval"], eligible, roster_list, requested, index_revision, cutoff=cutoff)
    rows = rows.merge(market, on="stock", how="left", validate="one_to_one")
    return rows, {
        "mode": "trusted_postclose", "day": day, "next_session": next_day.isoformat(),
        "available_at": available.isoformat(), "index_revision": index_revision, "roster_count": len(roster_list),
        "eligible_rows": len(eligible), "bundle_sha256": _sha(bundle / "manifest.json"),
        "sources_sha256": {name: item["sha256"] for name, item in files.items()},
        "source_versions": versions, "benchmark_open": float(index_prices[0, 0]),
        "benchmark_close": float(index_prices[0, 1]), "calendar": [value.isoformat() for value in sessions],
        "neighbors": neighbors,
    }


def source_readiness(*, day: str, data_root: Path) -> dict:
    """Report authoritative local daily source coverage without downloading or scoring."""
    from .tail_adjustment import active_tail_evidence

    requested = _day(day)
    root = Path(data_root) / "raw"
    versions = root / "workbench_updates/20261120/hfq-tail"
    benchmark = root / "external_market/csi300.parquet"
    dates = {}
    source_version = None
    issues = []
    try:
        active = active_tail_evidence(versions)
        if active is None:
            issues.append("缺少已核验的尾段复权与成交参考版本。")
        else:
            source_version = active.name
            for role, filename in (("hfq", "verified_tail_hfq.parquet"),
                                   ("execution_reference", "tail_execution_reference.parquet")):
                seen = pd.to_datetime(pd.read_parquet(active / filename, columns=["date"])["date"]).max()
                dates[role] = None if pd.isna(seen) else seen.date().isoformat()
        if benchmark.is_file():
            seen = pd.to_datetime(pd.read_parquet(benchmark, columns=["date"])["date"]).max()
            dates["benchmark"] = None if pd.isna(seen) else seen.date().isoformat()
    except (OSError, KeyError, TypeError, ValueError) as error:
        issues.append(f"行情来源核验失败。{error}")
    labels = {"hfq": "复权证据", "execution_reference": "成交参考", "benchmark": "沪深 300"}
    for role, title in labels.items():
        if not dates.get(role) or _day(dates[role]) < requested:
            issues.append(f"{title}缺少截至 {day} 的已核验数据，现有截止 {dates.get(role) or '无'}。")
    return {"status": "blocked" if issues else "sources_covered", "requested_day": day,
            "tail_version": source_version, "verified_through": dates, "reasons": issues}
