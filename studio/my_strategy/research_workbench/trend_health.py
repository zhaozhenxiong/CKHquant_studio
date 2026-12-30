"""Read-only monitoring for the V2 trend sleeve, independent of the simulated account."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from pyarrow.parquet import read_schema

from . import expert_promotion_policy as policy, latent_api, stock_chart_api as chart
from . import stock_score_history as history, stock_score_v2, stock_trend, trend_components as inputs

LOG = logging.getLogger(__name__)
KEYS = ["date", "stock"]
MEASURES = ["knn_rank", "knn_weight", "knn_method", "knn_neighbor_count", "knn_mean_distance",
            "knn_reason", "reason", "mode"]


def _scores(segments, meta, data, sessions):
    """Join old inputs against published V2 composites. New archives carry their own input evidence."""
    older, tail, batches = set(), set(), []
    for path, start, end, key in segments:
        schema = read_schema(path).names
        columns = [*KEYS, "trend", "regime_trend_weight"]
        extra = ["trend_" + k for k in MEASURES if "trend_" + k in schema]
        frame = pd.read_parquet(path, columns=columns+extra, filters=[
            ("date", ">=", pd.Timestamp(start)), ("date", "<=", pd.Timestamp(end))])
        decision = data.get("trend_policy")
        if decision and ("trend_mode" not in frame or not frame.trend_mode.eq(decision["mode"]).all()):
            raise ValueError("趋势评分证据与已发布方案不符。")
        selected = frame.loc[frame.trend_reason.ne("excluded") if "trend_mode" in frame else frame.trend.notna()]
        batches.append(selected.rename(columns={k: k[6:] for k in extra}))
        (tail if key == "tail" else older).update(d for d in sessions if start <= d <= end)
    if not batches:
        raise ValueError("本期没有已核验的趋势评分归档。")
    published = pd.concat(batches, ignore_index=True)
    if "mode" in published:
        return published
    source = stock_trend.rounds.load(data["round_id"])["trend"]
    revisions = [([d for d in batch if d in tail], rev)
                 for batch, _, rev, _ in stock_trend._batches(meta, data, sessions[0], sessions[-1])] if tail else []
    parts = list(inputs.legacy_groups(source, older, revisions))
    if not parts:
        raise ValueError("无可核验的历史趋势子分。")
    tape = pd.concat(parts, ignore_index=True)
    rows = published.merge(tape, on=KEYS, how="left", validate="one_to_one")
    actual = .68 * rows.knn_rank + .32 * rows.multimodal_rank
    ok = actual.sub(rows.trend).abs().le(1e-12)
    complete = ok.groupby(rows.date).transform("all")
    return rows[complete].assign(mode="legacy", knn_weight=.68)


def _outcomes(rows, path, sessions):
    """Use the selected release's cumulative, verified D5 labels, keyed by signal and stock."""
    if len(sessions) <= 6:
        return rows
    calendar = pd.DatetimeIndex(sessions)
    labels = pd.read_parquet(path, columns=["case_id", "end_5", "excess_5"],
                             filters=[("end_5", ">=", calendar[6]), ("end_5", "<=", calendar[-1])])
    labels = labels.rename(columns={"end_5": "label_end", "excess_5": "target"})
    signal = calendar.to_series().shift(6)
    if labels.case_id.duplicated().any() or labels.case_id.isna().any():
        raise ValueError("趋势标签股票日不唯一。")
    # V2 uses next open to the sixth open. A mismatched case id may not be linked by row order.
    keyed = rows.assign(case_id=rows.stock + ":60:" + rows.date.dt.strftime("%Y-%m-%d"))
    out = keyed.merge(labels, on="case_id", how="left", validate="one_to_one")
    if not (out.label_end.isna() | out.label_end.map(signal).eq(out.date)).all():
        raise ValueError("趋势标签的信号日与成熟日不匹配。")
    return out


def _rank_ic(rows, end):
    """Timestamp IC by label maturity. Omit missing targets, constant or insufficient samples."""
    if not {"target", "label_end"}.issubset(rows):
        return pd.Series(dtype=float)
    subset = rows.dropna(subset=["knn_rank", "target"])
    values = {}
    for day, block in subset.groupby("date"):
        ends = block.label_end
        if (len(block) >= 3 and ends.gt(day).all() and ends.le(end).all() and ends.nunique() == 1
                and block.knn_rank.nunique() > 1 and block.target.nunique() > 1):
            values[ends.max()] = block.knn_rank.rank().corr(block.target.rank())
    return pd.Series(values, dtype=float).sort_index()


def measure(rows: pd.DataFrame, sessions: list[str]) -> dict:
    """Keep unrecorded method coverage, missing days and real zero coverage distinct."""
    if (rows[KEYS].isna().any(axis=None) or rows.duplicated(KEYS).any()
            or not rows.knn_rank.dropna().between(0, 1).all() or not rows["mode"].isin(inputs.MODES).all()
            or not rows.knn_weight.between(0, 1).all() or not rows.regime_trend_weight.between(0, 1).all()):
        raise ValueError("趋势专家证据含重复键或非法值。")
    calendar = pd.DatetimeIndex(sessions, name="date")
    result = pd.DataFrame(index=calendar)
    frame = rows.reindex(columns=[*KEYS, *MEASURES, "regime_trend_weight", "trend"])
    groups = frame.groupby("date")
    result["pool"] = groups.size()
    result["active"] = groups.trend.count()
    result["largest"] = frame.groupby(["date", "knn_rank"]).size().groupby(level=0).max()
    result["valid"] = groups.knn_rank.count()
    result["tie"] = result.largest / result.valid
    neighbors = frame.knn_method.eq("neighbor") & frame.knn_neighbor_count.gt(0) & frame.knn_rank.notna()
    fallback = frame.knn_method.eq("conditional_fallback") & frame.knn_neighbor_count.eq(0)
    recorded = neighbors | fallback | frame.knn_method.eq("unavailable")
    result["known"] = recorded.groupby(frame.date).sum()
    result["coverage"] = (neighbors.groupby(frame.date).sum() / result.pool).where(result.known.eq(result.pool))
    result["fallback"] = fallback.groupby(frame.date).sum().where(result.known.eq(result.pool))
    result["distance"] = frame.knn_mean_distance.where(neighbors).groupby(frame.date).median()
    result["weight"] = groups.knn_weight.mean()
    result["outer"] = groups.regime_trend_weight.mean()
    ic = _rank_ic(rows, calendar[-1])
    result["ic"] = ic
    result["rolling_ic"] = ic.rolling(20, min_periods=20).mean()
    result["mode"] = groups["mode"].first()
    result.index = sessions
    result.index.name = "date"
    recent = frame[frame.date.eq(calendar[-1])]
    reasons = recent.knn_reason.astype("string").replace("", pd.NA).fillna(recent.knn_method.astype("string")).fillna("unknown")
    return dict(status="ready", history=result.reset_index().astype(object).where(lambda x: x.notna(), None).to_dict("records"),
                high_streak=int(result.tie.ge(policy.TIE_LIMIT).iloc[::-1].cumprod().sum()),
                threshold=policy.TIE_LIMIT, limit=policy.TIE_SESSIONS,
                distribution=np.histogram(recent.knn_rank.dropna(), bins=10, range=(0, 1))[0].tolist(),
                reasons={str(name): int(n) for name, n in reasons.value_counts().items()},
                ic_days=len(ic), ic_end=chart._iso(ic.index.max()) if len(ic) else None)


def snapshot(target: str | None) -> dict:
    """Follow the signed V2 model through the last 60 completed sessions, without filling gaps."""
    try:
        data, receipt = stock_score_v2._published()
        if target is None:
            from . import data_update
            target = data_update.latest_complete_session()
        sessions = [d for d in chart._calendar() if d <= target][-60:]
        if not sessions or sessions[-1] != target:
            raise ValueError("缺少最近收盘日历。")
        view = latent_api._run_folder(data["run_id"]), data, receipt["files"]
        segments, meta, labels = history._segments(sessions[0], sessions[-1], view)
        rows = _scores(segments, meta, data, sessions)
        rows = _outcomes(rows, labels[segments[-1][3]], sessions)
        return dict(measure(rows, sessions), model_id=data["model_id"], source_end=meta["source_end"],
                    trend_run=(data.get("trend_policy") or {}).get("run_id"))
    except (*inputs.ERRORS, RuntimeError) as exc:
        LOG.warning("V2 trend diagnostics unavailable for %s: %s", target, exc)
        return dict(status="unavailable", message="当前 V2 趋势归档未通过核验或尚未生成。")
