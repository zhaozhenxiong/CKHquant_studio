"""As-of cross sections of the verified V2 scores shared with the stock chart."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import expert_config, stock_chart_api as chart, stock_score_history as history
from .capco_industry_names import CAPCO_INDUSTRY_NAMES
from .data import attach_point_in_time_classifications, load_classification_history

LOG = logging.getLogger(__name__)
WEIGHTS = [f"regime_{key}_weight" for key in ("knn", "multi", "rag", "trend")]


def _section(segments: list, day: str) -> tuple[pd.DataFrame, str]:
    matching = [(path, key) for path, first, last, key in segments if first <= day <= last]
    if not matching:
        return pd.DataFrame(), ""
    if len(matching) != 1:
        raise ValueError("多个评分来源覆盖同一交易日。")
    path, key = matching[0]
    frame = pd.read_parquet(path, filters=[("date", "=", pd.Timestamp(day))],
                            columns=["stock", "date", "regime", "rank", "state", "rag_rank", *WEIGHTS])
    frame = frame.loc[frame.regime.notna()].copy()
    if frame.empty:
        return frame, key
    if (frame.stock.duplicated().any() or frame.stock.isna().any()
            or not frame.date.eq(pd.Timestamp(day)).all() or frame.state.isna().any() or frame.state.nunique() != 1
            or not np.isfinite(frame[["regime", *WEIGHTS]].to_numpy(dtype=float)).all()
            or not np.allclose(frame[WEIGHTS].sum(axis=1), 1)
            or not frame["rank"].eq(frame.regime.rank(method="min", ascending=False)).all()):
        raise ValueError("研究截面股票、权重、市场状态或排名有误。")
    return frame, key


def _industry(frame: pd.DataFrame, industry: str) -> pd.DataFrame:
    records = load_classification_history(expert_config._ARCHIVE["classification"])
    if industry != "unknown":
        # Restrict to possible members, retaining all historical reclassifications.
        symbols = records.loc[records.industry.eq(industry), "stock"]
        records = records.loc[records.stock.isin(symbols)]
        frame = frame.loc[frame.stock.isin(symbols)]
    frame = frame.assign(exchange=frame.stock.str.rsplit(".", n=1).str[-1])
    classified = attach_point_in_time_classifications(frame, records)
    subset = classified.loc[classified.industry.eq(industry)].copy()
    subset["industry_rank"] = subset.regime.rank(method="min", ascending=False)
    return subset


def read(day: str, industry: str | None, view: tuple) -> dict:
    """Resolve one exchange session. Missing sessions never borrow a prior ranking."""
    calendar = chart._calendar()
    if not calendar or day not in calendar:
        return {"status": "unavailable", "message": f"{day} 不在已核验交易日历中。"}
    index = calendar.index(day)
    previous = calendar[index - 1] if index else None
    segments, meta, _ = history._segments(previous or day, day, view)
    current, segment = _section(segments, day)
    if current.empty:
        return {**meta, "status": "unavailable",
                "message": f"{day} 暂无已核验的 V2 评分，来源截至 {meta['source_end']}。"}
    prior, _ = _section(segments, previous) if previous else (pd.DataFrame(), "")
    if not prior.empty:
        prior = prior.set_index("stock")
        current["score_change"] = current.regime - current.stock.map(prior.regime)
        current["rank_change"] = current.stock.map(prior["rank"]) - current["rank"]
    names = chart._roster_names()

    def leaders(frame: pd.DataFrame) -> list[dict]:
        return [{"stock": row["stock"], "name": names.get(row["stock"]), "score": float(row["regime"]),
                 "rank": int(row["rank"]), "industry_rank": chart._number(row.get("industry_rank")),
                 "score_change": chart._number(row.get("score_change")),
                 "rank_change": chart._number(row.get("rank_change"))}
                for row in frame.sort_values(["rank", "stock"]).head(20).to_dict("records")]

    market = {"date": day, "segment": segment, "regime": current.state.iloc[0],
              "eligible": len(current), "coverage": float(current.rag_rank.notna().mean()),
              "previous_date": previous if not prior.empty else None,
              **{key.removeprefix("regime_"): float(current[key].mean()) for key in WEIGHTS},
              "top": leaders(current), "industry": industry}
    if industry:
        market["industry_name"] = CAPCO_INDUSTRY_NAMES.get(industry, "未分类")
        try:
            subset = _industry(current, industry)
        except (OSError, KeyError, ValueError) as exc:
            LOG.warning("PIT classification unavailable for %s: %s", day, exc)
            market["industry_error"] = "当日行业分类暂不可核验，仍可查看全池排名。"
        else:
            market.update(industry_top=leaders(subset), industry_count=len(subset))
    return {**meta, "status": "ready", "market": market}
