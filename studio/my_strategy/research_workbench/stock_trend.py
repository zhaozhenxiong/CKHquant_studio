"""Explain V2 trend participation from the selected research round, without rescoring."""
from __future__ import annotations

from functools import lru_cache
import logging
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from my_strategy.core.paths import DATA_ROOT
from my_strategy.core.run_context import stable_hash
from my_strategy.latent_quant.data import stock_supertrend
from my_strategy.storage.expert_artifacts import ArtifactRef, ExpertArtifactStore
from . import expert_full_rag_round as rounds, expert_replay, expert_trend_training, full_rag_replay_tail
from . import latent_api, stock_chart_api as chart, trend_components, v2_center
from . import stock_trend_monitor as monitor
from . import stock_trend_strength as strength

LOG = logging.getLogger(__name__)
PRICES = ["high", "low", "close"]
ERRORS = (ValueError, KeyError, TypeError, OSError, latent_api.RouteError)


def states(prices: pd.DataFrame, policy: dict) -> dict:
    """Reproduce the training gate, retaining missing exchange days and the full warm-up."""
    return _observe(prices, policy, None)[0]


def _observe(prices: pd.DataFrame, policy: dict, closes: dict | None, *, focus: str | None = None) -> tuple[dict, dict]:
    """Compute the expert gate and independent technical reading from the same causal bands."""
    direction, band, atr = stock_supertrend(prices, atr_period=policy["atr_period"],
                                           multiplier=policy["multiplier"], atr_method=policy["atr_method"])
    conflict = np.zeros(len(prices), dtype=bool)
    if ("st_direction" in prices and policy["atr_method"] == "sma"
            and policy["atr_period"] == expert_trend_training.DEFAULT_ATR_PERIOD
            and policy["multiplier"] == expert_trend_training.DEFAULT_MULTIPLIER):
        archived = prices.st_direction.to_numpy(dtype=float, na_value=np.nan)
        conflict = np.isfinite(archived) & (archived != direction)
        direction[conflict] = np.nan
    close = prices.close
    technical = {}
    if closes is not None:
        for day, i in zip(closes, prices.index.get_indexer(pd.to_datetime(list(closes)))):
            if i >= 0:
                technical[day] = strength.measure(close.iat[i], prices.factor.iat[i], closes[day],
                                                  direction[i], band[i], atr.iat[i], conflict=conflict[i])
        if focus is not None:
            monitor.attach(prices, atr, policy, technical, focus)
    if period := policy["ema_period"]:
        ema = close.groupby(close.isna().cumsum()).ewm(span=period, adjust=False, min_periods=period).mean()
        direction[(direction == 1) & ~close.gt(ema.droplevel(0).reindex(close.index)).to_numpy()] = 0
    result = {}
    for i, value in enumerate(direction):
        if not np.isfinite(value):
            continue
        crossed = None
        if i and value < 0 and direction[i-1] == 1 and close.iat[i] < band[i-1]:
            # Convert yesterday's adjusted band to today's raw-price basis only.
            factor = prices.factor.iat[i]
            if np.isfinite(factor) and factor > 0:
                crossed = float(band[i-1] / factor)
        result[prices.index[i].date().isoformat()] = (int(value), crossed)
    return result, technical


def _panel_file(config, source, key):
    store = ExpertArtifactStore()
    ref = ArtifactRef(**config["sources"][key])
    if ref.sha256 != source["market_sources"][key + ".parquet"]:
        raise ValueError("趋势面板版本与研究轮次不符。")
    return v2_center._verified(store.root, str(store._blob(ref).relative_to(store.root)), ref.sha256)


@lru_cache(maxsize=32)
def _panel(panel: Path, benchmark: Path, symbol: str) -> pd.DataFrame:
    """Cache only a single symbol per content-addressed, verified price/calendar pair."""
    calendar = pd.DatetimeIndex(pd.read_parquet(benchmark, columns=["date"]).date)
    if calendar.empty or not calendar.is_unique or not calendar.is_monotonic_increasing:
        raise ValueError("趋势交易日历无效。")
    frame = pd.read_parquet(panel, filters=[("stock", "=", symbol)],
                            columns=["date", *PRICES, "trade_close", "st_direction"])
    frame = frame.set_index("date").reindex(calendar)
    frame["factor"] = frame.close.div(frame.trade_close.where(frame.trade_close.gt(0)))
    return frame


def tail_prices(path: Path, symbol: str, calendar: pd.DatetimeIndex, *, verify_raw: bool = False) -> pd.DataFrame:
    """Only admit adjusted bars whose factors were effective by that session."""
    fields = ["open", *PRICES] if verify_raw else PRICES
    frame = pd.read_parquet(path, filters=[("stock", "=", symbol)],
                            columns=["date", *fields, "hfq_factor", "factor_effective_date"])
    frame["date"] = pd.to_datetime(frame.date)
    frame = frame[frame.date.isin(calendar)]
    effective = pd.to_datetime(frame.factor_effective_date)
    if (frame.date.duplicated().any() or effective.isna().any() or effective.gt(frame.date).any()
            or not np.isfinite(frame.hfq_factor).all() or frame.hfq_factor.le(0).any()):
        raise ValueError("趋势复权输入重复或生效日异常。")
    frame = frame.rename(columns={"hfq_factor": "factor"}).set_index("date").reindex(calendar)
    return strength.match_raw(frame, symbol) if verify_raw else frame


def _unscored(base, policy, symbol, closes, focus):
    """Use only the verified active HFQ publication beyond the last scored session."""
    from .expert_tail_replay import TAIL_HFQ, active_tail_evidence

    folder = active_tail_evidence(TAIL_HFQ.parent)
    if folder is None:
        return {}
    path = (folder / TAIL_HFQ.name).resolve(strict=True)
    path.relative_to(DATA_ROOT.resolve())
    first, last = str(base.index[-1].date()), max(closes)
    calendar = pd.to_datetime([d for d in chart._calendar() or () if first < d <= last])
    if calendar.empty or str(calendar[-1].date()) != last:
        raise ValueError("技术趋势交易日历未覆盖目标日。")
    extra = tail_prices(path, symbol, calendar, verify_raw=True)
    return _observe(pd.concat([base, extra]), policy, closes, focus=focus)[1]


def _inputs(folder: Path, batch: dict, data: dict, end: str):
    receipt = latent_api._read(expert_replay._file(folder, "metadata.json"))
    config = receipt["config"]
    if (receipt["run_id"] != folder.name or stable_hash(config) != receipt["config_hash"]
            or any(config[key] != batch[key] for key in
                   ("dates", "rag_chunks", "previous", "base_run_id", "extension_run_id"))):
        raise ValueError("趋势增量清单与评分任务不符。")
    # RAG pins start at the replay boundary. A later V2 freeze already includes
    # the pinned prefix in its price panel, so only append the verified suffix.
    chunks = config["rag_chunks"]
    prefix = data.get("frozen_replay") or []
    if prefix and (chunks[:len(prefix)] != prefix or not prefix[-1]["dates"]
                   or prefix[-1]["dates"][-1] != data.get("frozen_end")):
        raise ValueError("趋势增量与冻结回放批次不一致。")
    full = [d for part in chunks for d in part["dates"]]
    if full != sorted(set(full)) or any(not part["dates"] for part in chunks):
        raise ValueError("趋势回放日期重复、倒序或为空。")
    calendar = [d for part in chunks[len(prefix):] for d in part["dates"]]
    if (not calendar or calendar[0] != batch["start"]
            or calendar[-1] != batch["end"] or batch["days"] != len(calendar)
            or (prefix and calendar != full_rag_replay_tail._sessions(data["frozen_end"], batch["end"]))
            or calendar[-len(batch["dates"]):] != batch["dates"]):
        raise ValueError("增量趋势日历与评分日期不符。")
    chunk = config["rag_chunks"][-1]
    report = latent_api._read(v2_center._verified(latent_api._run_folder(chunk["run_id"]),
                                                  full_rag_replay_tail.REPORT, chunk["sha256"]))
    revision = report["sources"]["input_revision"]
    if (report["schema"] != full_rag_replay_tail.SCHEMA or report["run_id"] != chunk["run_id"]
            or report["dates"] != chunk["dates"] or report["model_id"] != data["model_id"]
            or stable_hash(revision) != receipt["data_version"]):
        raise ValueError("增量趋势与评分的行情批次不同。")
    pin = revision["hfq"]
    path = Path(pin["path"]).resolve(strict=True)
    path.relative_to(DATA_ROOT.resolve())
    verified = v2_center._verified(path.parent, path.name, pin["sha256"])
    return pd.to_datetime([d for d in calendar if d <= end]), revision, verified


def _batches(meta, data, start: str, end: str):
    """Each appended batch must use its own price vintage, even after a later correction."""
    run = meta.get("tail_run_id")
    seen = set()
    while run:
        folder = latent_api._run_folder(run)
        batch = latent_api._read(expert_replay._file(folder, "status.json"))
        if (run in seen or batch["run_id"] != run or batch["status"] != "completed"
                or batch["extension_run_id"] != meta["extension_run_id"]
                or batch["base_run_id"] != data["run_id"] or not batch["dates"]):
            raise ValueError("增量趋势来源不一致。")
        seen.add(run)
        if batch["end"] < start:
            break
        if batch["dates"][0] <= end:
            try:
                yield batch["dates"], *_inputs(folder, batch, data, end)
            except ERRORS as exc:
                LOG.warning("Trend input unavailable for %s: %s", run, exc)
        run = batch["previous"]


def _evidence(data, meta, symbol, closes, focus):
    start, end = min(closes), max(closes)
    gates, source, revisions, technical = {}, {}, [], {}
    try:
        record = rounds.load(data["round_id"])
        source = record["trend"]
        config = latent_api._read(v2_center._verified(latent_api._run_folder(source["source_run_id"]),
                                                     "config/study.json", source["source_config_sha256"]))
        if source["mode"] != "supertrend" or not config["trend_training"]:
            raise ValueError("当前趋势来源没有上行筛选规则。")
        policy = expert_trend_training.parameters(config["trend_training"])
        base = _panel(_panel_file(config, source, "panel"), _panel_file(config, source, "benchmark"), symbol)
        historical = base.loc[:end]
        if not historical.empty and pd.Timestamp(start) <= historical.index[-1]:
            gates, technical = _observe(historical, policy, closes, focus=focus)
        for dates, calendar, inputs, path in _batches(meta, data, start, end):
            if calendar.empty or calendar[0] <= base.index[-1]:
                raise ValueError("增量行情与冻结面板重叠。")
            try:
                extra = tail_prices(path, symbol, calendar)
            except ERRORS as exc:
                LOG.warning("Trend bars unavailable for %s %s: %s", symbol, dates[-1], exc)
                continue
            selected = {d: closes[d] for d in dates if d in closes}
            observed, readings = _observe(pd.concat([base, extra]), policy, selected, focus=focus)
            gates.update({d: observed[d] for d in dates if d in observed})
            technical.update(readings)
            revisions.append((dates, inputs))
        pending = {d: c for d, c in closes.items() if d > meta["source_end"] and d > str(base.index[-1].date())}
        if pending:
            try:
                technical.update(_unscored(base, policy, symbol, pending, focus))
            except (*ERRORS, sqlite3.Error, pd.errors.DatabaseError) as exc:
                LOG.warning("Unscored trend prices unavailable for %s: %s", symbol, exc)
    except ERRORS as exc:
        LOG.warning("V2 trend evidence unavailable for %s %s: %s", symbol, meta.get("run_id"), exc)
    return gates, source, revisions, technical


def participation(row: dict, weight: float | None, gate: tuple | None, policy_reason: str | None = None) -> dict:
    """Distinguish a genuine zero score, a verified exclusion and unavailable evidence."""
    value = row.get("trend")
    status, reason = "unknown", "趋势参与条件未核验，保留原始评分记录。"
    contribution = None
    if row["score"] is None:
        status, reason = "missing", "当日缺少综合分。"
    elif value is not None and weight is not None and 0 < weight <= 1:
        contribution = value * weight
        if gate is None or gate[0] == 1:
            status = "active"
            reason = "SuperTrend 上行，趋势专家参与融合。" if gate else "趋势专家已参与，上行条件未独立核验。"
        else:
            reason = "趋势分与上行条件不一致，请核对归档。"
    elif value is None and weight == 0:
        contribution = 0.
        if gate and gate[0] in (-1, 0):
            status = "excluded"
            reason = "SuperTrend 下行，趋势专家未参与。" if gate[0] == -1 else "未通过 EMA 筛选，趋势专家未参与。"
            if gate[1] is not None and row.get("close") is not None and row["close"] < gate[1]:
                reason = f"收盘 {row['close']:.2f} 元跌破上日 SuperTrend 支撑线约 {gate[1]:.2f} 元，趋势专家未参与。"
        elif policy_reason in {"off", "both_unavailable"}:
            status = "disabled"
            reason = "该版本停用趋势专家。" if policy_reason == "off" else "趋势子模型均不可用，已暂停参与融合。"
        elif gate:
            reason = "已满足上行条件，但趋势分缺失。"
    return dict(trend_status=status, trend_reason=reason, trend_contribution=contribution, trend_weight=weight)


def explain(data, meta, symbol, history, days, focus):
    """Attach participation to the API projection only. Leave all underlying scores untouched."""
    gates, source, revisions, technical = {}, {}, [], {}
    if data:
        closes = {p["date"]: p.get("close") for p in history}
        gates, source, revisions, technical = _evidence(data, meta, symbol, closes, focus)
    detail, active, components, legacy = {}, [], {}, {}
    for point in history:
        day = point["date"]
        row = days.get(day, {})
        fields = participation(point, chart._number(row.get("trend_weight")), gates.get(day),
                               chart._text(row.get("trend_reason")))
        fields.update(technical.get(day) or strength.missing("当日缺少已核验的趋势行情或参数。"))
        if data and day not in technical:
            fields.update(monitor.missing(fields["trend_strength_reason"]))
        point.update({k: v for k, v in fields.items() if not k.endswith("_detail")})
        if fields["trend_status"] == "active":
            active.append(day)
            if chart._text(row.get("trend_mode")):
                components[day] = trend_components.published(row, point["trend"])
            elif source:
                legacy[day] = point["trend"]
        if focus == day:
            detail = fields
    if legacy:
        older = {d for d in legacy if days[d].get("segment") != "tail"}
        chunks = [([d for d in batch if d in legacy and d not in older], rev) for batch, rev in revisions]
        try:
            components.update(trend_components.legacy_symbol(source, older, chunks, symbol, legacy))
        except trend_components.ERRORS as exc:
            LOG.warning("趋势历史分项不可核验 %s %s", symbol, exc)
    for point in history:
        if inputs := components.get(point["date"]):
            point.update(trend_knn_rank=inputs["knn_rank"], trend_multimodal_rank=inputs["multimodal_rank"],
                         trend_knn_status=inputs["knn_status"])
    if focus in components:
        detail["trend_components"] = components[focus]
    coverage = dict(available=len(active), expected=len(history), last=active[-1] if active else None,
                    excluded=sum(p["trend_status"] == "excluded" for p in history),
                    unknown=sum(p["trend_status"] == "unknown" for p in history))
    if disabled := sum(p["trend_status"] == "disabled" for p in history):
        coverage["disabled"] = disabled
    if data:
        measured = [p["date"] for p in history if p["trend_strength"] is not None]
        coverage.update(strength_available=len(measured), strength_last=measured[-1] if measured else None,
                        monitor_available=sum(p.get("trend_knn_monitor") is not None for p in history))
    return detail, coverage
