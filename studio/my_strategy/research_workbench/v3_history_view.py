"""Read-only overlays. Historical research never participates in a daily settlement."""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from . import v3_history as history
from . import v3_native as native
from . import v3_stock_scores as stock_scores


def summary(doc):
    from . import v3_evidence_view

    score = doc["scoring"]
    return {
        "evidence": v3_evidence_view.load(doc),
        "run_id": doc["run_id"],
        "origin": doc["origin"],
        "as_of": doc["as_of"],
        "calculated_at": doc["calculated_at"],
        "native_run": doc["native_run"],
        "training_model": doc["model"],
        "parity": doc["parity"],
        "totals": doc["data"]["totals"],
        "recent": doc["data"]["after_validation"],
        "resolution": doc["data"]["resolution"],
        "source_days": doc["data"]["capture"]["sessions"],
        **{
            k: score[k]
            for k in (
                "start",
                "end",
                "sessions",
                "rows",
                "scored",
                "feedback_through",
                "simulated",
                "simulated_releases",
                "fit_through",
                "warmup",
            )
        },
        **history.FLAGS,
    }


def _anchor(doc):
    source, files = native._verify(doc["native_run"])
    if (
        source["policy"] != doc["policy"]
        or source["model_id"] != doc["model"]
        or source["as_of"] != doc["as_of"]
        or source["coverage"]["prior"] != 0
        or source["market"]["files"]["roster"] != doc["roster"]
    ):
        raise ValueError("回填记录与原始模型不匹配。")
    return source, files


def stock_rows(pair, symbol, start, end, arm):
    """Return research explanations and the exact original model receipt to retrieve its cases."""
    doc, files = pair
    if start > doc["scoring"]["end"] or end < doc["scoring"]["start"]:
        return [], None
    source, base = _anchor(doc)
    rows = stock_scores.build({**base, **files, "ic_scores": base["scores"]}, symbol, start, end, arm)[
        "history"
    ]
    first = max(start, doc["scoring"]["start"])
    last = min(end, doc["scoring"]["end"])
    panel = pd.read_parquet(
        files["market"],
        filters=[
            ("stock", "=", symbol),
            ("date", ">=", pd.Timestamp(first)),
            ("date", "<=", pd.Timestamp(last)),
        ],
        columns=[
            "date",
            "industry",
            "adjusted_verified",
            "signal_eligible",
            "history_repaired",
            "market_status",
            "has_trade_price",
            "list_date",
            "amount",
        ],
    ).set_index("date")
    for row in rows:
        stamp = pd.Timestamp(row["date"])
        if not first <= row["date"] <= last or row["fold"] != "live":
            raise ValueError("独立复算日期越界。")
        if stamp not in panel.index:
            row.update(
                on_time=False,
                origin=history.SOURCE,
                repaired=False,
                history_reason="当日无已核验成交，请查看日线状态",
            )
            continue
        point = panel.loc[stamp]
        row.update(on_time=False, origin=history.SOURCE, repaired=bool(point.history_repaired))
        if row["score"] is None:
            if pd.notna(point.market_status) and point.market_status in ("suspended", "delisted"):
                reason = "停牌" if point.market_status == "suspended" else "已退市"
            elif not point.has_trade_price:
                reason = "当日无已核验成交"
            elif not point.adjusted_verified:
                reason = "缺少可核验的后复权因子"
            elif pd.isna(point.industry) or point.industry == "unknown":
                reason = "当时没有可用行业分类"
            elif (point.name - point.list_date).days < 60:
                reason = "上市不足 60 天"
            elif not point.amount > 0:
                reason = "缺少有效成交额"
            elif row["status"] == "missing":
                row.update(eligible=False, status="ineligible")
                reason = "连续行情或特征窗口不完整"
            elif row["eligible"]:
                reason = "该专家当日无可用分数"
            else:
                reason = "连续行情或特征窗口不完整"
            row["history_reason"] = reason
    return rows, source


@lru_cache(maxsize=3)
def _days(run, coverage, states, scores):
    coverage = pd.read_parquet(coverage)
    state = pd.read_parquet(states)
    counts = pd.read_parquet(scores, columns=["date", "V3-14"]).groupby("date")["V3-14"].count()
    state = state.set_index("date").join(counts.rename("scored")).reset_index()
    if not state.scored.gt(0).all():
        raise ValueError("历史日期缺少完整评分结果。")
    result = coverage.merge(
        state[["date", "scored", "state", "risk", "p_up", "p_down"]],
        on="date",
        how="inner",
        validate="one_to_one",
    )
    result["date"] = result.date.dt.strftime("%Y-%m-%d")
    return result.to_dict("records")


def read(report, params, *, replay=False):
    from . import stock_chart_api
    from .v3_http import _rows

    current, _ = native._verify(report["native_run"])
    pair = history.active(current)
    if not pair:
        return {"available": False}
    doc, files = pair
    result = {"available": True, **summary(doc), "replay": None}
    if params.get("history", doc["run_id"]) != doc["run_id"]:
        raise ValueError("历史评分版本已更换，请刷新工作台。")
    if doc.get("replay_run"):
        from . import v3_history_replay

        if replay:
            return v3_history_replay.detail(doc["replay_run"], doc["run_id"], params["arm"], compact=True)
        result["replay"] = v3_history_replay.summary(doc["replay_run"], doc["run_id"])
    elif replay:
        raise ValueError("当前版本尚未完成独立回放。")
    days = _days(doc["run_id"], files["coverage"], files["states"], files["scores"])
    if len(days) != result["sessions"]:
        raise ValueError("历史评分与行情覆盖日期不符。")
    result["days"] = days
    if "day" in params:
        date = params["day"]
        if date not in {v["date"] for v in days}:
            raise ValueError("请选择有历史复算的交易日。")
        filt = [("date", "=", pd.Timestamp(date))]
        _, base = _anchor(doc)
        listed = pd.read_parquet(base["roster"], columns=["stock", "list_date", "delist_date"])
        listed = listed.loc[
            listed.list_date.le(date) & (listed.delist_date.isna() | listed.delist_date.gt(date)), ["stock"]
        ]
        market = pd.read_parquet(
            files["market"],
            filters=filt,
            columns=[
                "stock",
                "industry",
                "trade_close",
                "has_trade_price",
                "adjusted_verified",
                "history_repaired",
                "market_status",
                "signal_eligible",
                "list_date",
            ],
        )
        columns = ["stock", "knn", "multi", "rag", *stock_scores.fusion.LABELS]
        scored = pd.read_parquet(files["scores"], filters=filt, columns=columns)
        frame = listed.merge(market, on="stock", how="left", validate="one_to_one").merge(
            scored, on="stock", how="left", validate="one_to_one"
        )
        frame["trade_close"] = frame.trade_close.where(frame.has_trade_price.eq(True))
        frame["feature_ready"] = frame.stock.isin(scored.stock)
        frame["new_listing"] = (pd.Timestamp(date) - frame.pop("list_date")).dt.days.lt(60)
        frame["name"] = frame.stock.map({r["symbol"]: r["name"] for r in stock_chart_api._securities()})
        frame = frame.sort_values("stock", ignore_index=True)
        ranks = frame[list(stock_scores.fusion.LABELS)].rank(method="first", ascending=False)
        rows = _rows(frame)
        from . import v3_evidence_view

        v3_evidence_view.annotate(doc, rows, day=date)
        for item, rank in zip(rows, _rows(ranks), strict=True):
            item["ranks"] = rank
        result.update(stocks=rows, day=date)
    return result
