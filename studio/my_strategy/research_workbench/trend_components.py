"""Read-only component evidence for published and legacy V2 trend scores."""
from __future__ import annotations

import logging
import math
from pathlib import Path
import re

import pandas as pd
from pyarrow.parquet import read_schema

from my_strategy.core.run_context import stable_hash
from . import expert_replay as replay, expert_tail_replay as tail, latent_api, stock_chart_api as chart

LOG = logging.getLogger(__name__)
MEASURES = ("knn_neighbor_count", "knn_nearest_distance", "knn_mean_distance", "knn_confidence",
            "knn_sample_count", "knn_raw_q50", "knn_q50")
ERRORS = (KeyError, ValueError, OSError, TypeError, OverflowError, latent_api.RouteError)
MODES = {"legacy", "guarded", "multi", "continuous", "off"}


def _frozen(root: Path, source: dict, day: str) -> tuple[Path, str]:
    report_path = replay._report_path(root)
    config_path = replay._file(root, "config/study.json")
    if (replay._sha(report_path) != source["source_sha256"]
            or replay._sha(config_path) != source["source_config_sha256"]):
        raise ValueError("趋势报告或训练配置摘要不符。")
    report, config = latent_api._read(report_path), latent_api._read(config_path)
    evidence = latent_api._read(replay._file(root, "prediction_evidence.json"))
    if (report["run"]["run_id"] != source["source_run_id"] or not config["trend_training"]
            or config["prediction_key"] != report["prediction_key"]
            or evidence["prediction_key"] != report["prediction_key"]
            or stable_hash(evidence["files"]) != report["prediction_evidence_sha256"]):
        raise ValueError("趋势模型与冻结预测清单不符。")
    folds = replay._reported_folds(report)
    matching = [f for f in folds if f["evaluation_start"][:10] <= day <= f["evaluation_end"][:10]]
    if len(matching) != 1 or matching[0]["period"] not in ("oos_1", "oos_2", "oos_3"):
        raise ValueError("趋势评分日未对应唯一冻结折。")
    name = f"backtests/{matching[0]['period']}/knn60_multimodal40_predictions.parquet"
    pin = evidence["files"][name]
    if matching[0]["period"] == "oos_3" and pin["sha256"] != source["predictions_sha256"]:
        raise ValueError("趋势末折预测版本不符。")
    return replay._file(root, name), pin["sha256"]


def _cached(source: dict, day: str, revision: dict) -> tuple[Path, str, int]:
    """Only a unique verified cache for this model, input revision and session qualifies."""
    root = tail._cache_root()
    if not revision or not source["market_sources"] or root.resolve() != root:
        raise ValueError("趋势缓存目录或输入版本无效。")
    matches = []
    for folder in root.iterdir():
        if not re.fullmatch("[a-f0-9]{64}", folder.name) or folder.resolve() != folder:
            continue
        try:
            meta = latent_api._read(replay._file(folder, "manifest.json"))
            fp = meta["fingerprint"]
            if (fp["model"] == source["source_run_id"] + "/oos_3" and day in fp["sessions"]
                    and fp["inputs"] == revision and fp["datasets"] == source["market_sources"]
                    and fp["predictions_sha256"] == source["predictions_sha256"]):
                matches.append((folder, meta))
        except (OSError, ValueError, KeyError, TypeError, latent_api.RouteError) as exc:
            LOG.warning("趋势缓存清单无法核验 %s %s", folder.name, exc)
    if len(matches) != 1:
        raise ValueError(f"趋势缓存匹配到 {len(matches)} 个批次。")
    folder, meta = matches[0]
    proof, fp = meta["evidence"], meta["fingerprint"]
    if (meta["key"] != folder.name or tail.cache_key(fp) != folder.name
            or fp["sessions"] != sorted(set(fp["sessions"]))
            or proof["inference_code_sha256"] != fp["code"]
            or proof["online_update_rule"] != "label_end_strictly_before_signal_date"
            or proof["model_run_id"] != source["source_run_id"] or proof["model_fold"] != "oos_3"
            or proof["eligible_tail_rows"] != meta["rows"]):
        raise ValueError("趋势缓存身份不符。")
    return replay._file(folder, "scores.parquet"), meta["scores_sha256"], meta["rows"]


def archive(path: Path, digest: str, size: int | None, dates: list[str]) -> pd.DataFrame:
    """Read a checked vintage. A cache may lack method evidence, even for large tie groups."""
    if replay._sha(path) != digest:
        raise ValueError("趋势预测文件摘要不符。")
    columns = ["date", "stock", "knn_rank", "multimodal_rank"]
    if size is None:
        columns.append("supertrend_eligible")
    optional = ("knn_method", "knn_reason", *MEASURES)
    schema = read_schema(path).names
    columns.extend(k for k in optional if k in schema)
    filters = [("date", "in", list(pd.to_datetime(dates)))] if size is None else None
    rows = pd.read_parquet(path, columns=columns, filters=filters)
    if size is not None and len(rows) != size:
        raise ValueError("趋势缓存记录数不符。")
    rows = rows.loc[rows.date.isin(pd.to_datetime(dates))]
    if rows.stock.isna().any() or rows.duplicated(["stock", "date"]).any():
        raise ValueError("趋势股票日重复或缺失。")
    if size is None:
        rows = rows.loc[rows.supertrend_eligible.eq(True)]
    if not all(rows[k].between(0, 1, inclusive="right").fillna(False).all() for k in ("knn_rank", "multimodal_rank")):
        raise ValueError("趋势子分超出排名范围。")
    return rows


def legacy_groups(source: dict, historical: set[str], revisions: list[tuple[list[str], dict]]):
    """Resolve each verified fold and input vintage once, preserving gaps on unresolved dates."""
    if source.get("mode") != "supertrend":
        raise ValueError("缺少趋势专家。")
    if historical:
        root = latent_api._run_folder(source["source_run_id"])
        report = latent_api._read(replay._report_path(root))
        for fold in replay._reported_folds(report):
            days = sorted(d for d in historical if fold["evaluation_start"][:10] <= d <= fold["evaluation_end"][:10])
            if days:
                yield archive(*_frozen(root, source, days[0]), None, days)
    for days, revision in revisions:
        if days:
            try:
                yield archive(*_cached(source, days[0], revision), days)
            except ERRORS as exc:
                LOG.warning("增量趋势证据不可核验 %s %s", days[0], exc)


def _method(row: dict) -> str | None:
    method = chart._text(row.get("knn_method"))
    count = chart._number(row.get("knn_neighbor_count"))
    if ((method == "conditional_fallback" and count == 0)
            or (method == "neighbor" and count and count > 0 and count.is_integer())):
        return method
    return None


def published(row: dict, score: float) -> dict:
    """Validate per-row V2 component weights against the immutable composite, including single-expert fallback."""
    try:
        x = {k[6:]: v for k, v in row.items() if k.startswith("trend_")}
        mode = chart._text(x.get("mode"))
        if mode not in MODES or mode == "off" or not math.isfinite(score):
            return {}
        result = dict(mode=mode, reason=chart._text(x.get("reason")), knn_method=_method(x),
                      knn_reason=chart._text(x.get("knn_reason")), tied=chart._whole(x.get("knn_tie_count")),
                      pool=chart._whole(x.get("pool_size")), knn_tie_share=chart._number(x.get("knn_tie_share")))
        result.update({key: chart._number(x.get(key)) for key in MEASURES})
        if pd.notna(x.get("max_label_end")):
            label = chart._iso(x["max_label_end"])
            if not label or label >= chart._iso(row["date"]):
                return {}
            result["max_label_end"] = label
        total = combined = 0.
        for expert in ("knn", "multimodal"):
            rank = chart._number(x.get(expert + "_rank"))
            weight = chart._number(x.get(expert + "_weight"))
            if (weight is None or not 0 <= weight <= 1 or (rank is None and weight)
                    or (rank is not None and not 0 <= rank <= 1)):
                return {}
            result[expert + "_weight"], result[expert + "_rank"] = weight, rank
            total += weight
            combined += (rank or 0.) * weight
        if not (math.isclose(total, 1., abs_tol=1e-9) and math.isclose(combined, score, abs_tol=1e-9)):
            return {}
        # Preserve the signed rank and weight for reproduction, including archived fallback values.
        if result["knn_method"] == "neighbor" and result["knn_rank"] is not None:
            result.update(knn_status="neighbor", knn_status_reason=None)
        elif result["knn_method"] == "conditional_fallback":
            result.update(knn_status="fallback", knn_status_reason="没有有效事件近邻，归档值来自条件回退。")
        else:
            result.update(knn_status="unavailable", knn_status_reason="无法核验有效的事件近邻评分。")
        return result
    except ERRORS as exc:
        LOG.warning("趋势分项数值无法核验 %s", exc)
        return {}


def legacy_symbol(source, historical, revisions, symbol, scores):
    """Resolve archived stock inputs, verifying every displayed pair against that day's recorded score."""
    result = {}
    for rows in legacy_groups(source, historical, revisions):
        relevant = rows.loc[rows.stock.eq(symbol)]
        for row in relevant.to_dict("records"):
            day = chart._iso(row["date"])
            if day in result or day not in scores:
                raise ValueError("趋势分项日期不一致。")
            ties = rows.loc[rows.date.eq(row["date"]), "knn_rank"].value_counts()
            row.update(knn_weight=.68, multimodal_weight=.32, knn_tie_count=ties[row["knn_rank"]],
                       pool_size=ties.sum(), knn_tie_share=ties.max()/ties.sum(), mode="legacy")
            result[day] = published({"trend_" + k: v for k, v in row.items()}, scores[day])
    return result


def details(source: dict, symbol: str, day: str, score: float, revision: dict | None = None) -> dict:
    """Read a legacy forecast, verifying its internal weights against the published score."""
    try:
        replay._day(day)
        if source["mode"] != "supertrend" or not math.isfinite(score):
            raise ValueError("需要趋势专家及其有效评分。")
        dates, batches = ({day}, []) if revision is None else (set(), [([day], revision)])
        return legacy_symbol(source, dates, batches, symbol, {day: score}).get(day, {})
    except ERRORS as exc:
        LOG.warning("趋势子分不可核验 %s %s %s", symbol, day, exc)
        return {}
