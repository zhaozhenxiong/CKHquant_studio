"""Bound stock-score history to the chosen interval and a single verified source."""

from __future__ import annotations

from contextlib import closing
import logging
from pathlib import Path

import pandas as pd

from . import expert_replay, latent_api, score_context, stock_chart_api as chart, v2_center as center

LOG = logging.getLogger(__name__)
REPLAY = {"replay", "account", "arm", "fold", "cost"}
VALUES = ("score", "rank", "knn_rank", "multimodal_rank", "rag_rank", "trend")
DETAILS = ("knn_weight", "multi_weight", "rag_weight", "trend_weight", "knn_neighbors", "knn_distance",
           "knn_confidence", "multi_confidence", "rag_neighbors", "rag_q50", "mean_similarity",
           "knn_contribution", "multimodal_contribution", "rag_contribution")
V2_COLUMNS = {"regime": "score", "knn_v2": "knn_rank", "multi_v2": "multimodal_rank",
              "rag_mean_similarity": "mean_similarity", "state": "regime",
              **{f"regime_{key}_weight": f"{key}_weight" for key in ("knn", "multi", "rag", "trend")}}


def parse(query: dict[str, str]) -> dict:
    """Validate the range independently of the detail cursor. Keep legacy as-of links."""
    legacy = set(query) <= {"symbol", "date"}
    if not chart.SYMBOL.fullmatch(query.get("symbol", "")):
        raise ValueError("请使用带交易所后缀的股票代码。")
    source = query.get("source", "v2")
    if source not in {"production", "candidate", "v2", "replay", "report", "repair"}:
        raise ValueError("评分来源无效。")
    allowed = {"symbol", "source", "start", "date", "end", "focus"}
    if source == "report":
        allowed |= {"run", "account"}
        if not latent_api.ID.fullmatch(query.get("run", "")) or query.get("account") not in {"production", "research_best"}:
            raise ValueError("日报评分需要准确的报告编号和账户。")
    if source == "replay":
        allowed |= REPLAY
        if not latent_api.ID.fullmatch(query.get("replay", "")):
            raise ValueError("选定回测需要有效的运行标识。")
        if any(not latent_api.ID.fullmatch(query[k]) for k in REPLAY.intersection(query)):
            raise ValueError("回测账户或策略参数无效。")
    if set(query) - allowed or ("end" in query and "date" in query):
        raise ValueError("评分查询字段不匹配。")
    result = {"source": source, "legacy": legacy, "symbol": query["symbol"],
              "options": {key: query[key] for key in (REPLAY | {"run"}).intersection(query)}}
    if legacy:
        result["end"] = expert_replay._day(query["date"]) if "date" in query else None
        return result
    first = expert_replay._day(query.get("start", ""))
    last = expert_replay._day(query.get("date", query.get("end", "")))
    focus = expert_replay._day(query["focus"]) if "focus" in query else None
    if first > last or (focus and not first <= focus <= last):
        raise ValueError("请核对评分区间，所选日期须在起止日内。")
    return {**result, "start": first, "end": last, "focus": focus}


def _market(symbol: str, start: str, end: str) -> tuple[list[str], dict, str]:
    calendar = chart._calendar()
    if not calendar:
        raise ValueError("缺少已核验的交易日历。")
    with closing(chart._connection()) as db:
        latest = db.execute("SELECT MAX(date) FROM stock_daily_normalized").fetchone()[0]
        prices = chart._read_bars(db, [symbol], start, end)
    if not latest:
        raise ValueError("原价仓暂无行情。")
    sessions = [d for d in calendar if start <= d <= min(end, latest)]
    closes = {chart._iso(r.date): float(r.trade_close) for r in prices.itertuples()
              if r.has_trade_price == 1 and pd.notna(r.trade_close) and r.trade_close > 0}
    return sessions, closes, latest


def _segments(start: str, end: str, view: tuple) -> tuple[list[tuple[Path, str, str, str]], dict, dict]:
    """Resolve the same verified daily shards for market and individual stock reads."""
    root, data, files = view
    boundary = data["end"]
    meta = {key: data[key] for key in ("run_id", "source_run_id", "model_id", "top_n")}
    meta.update(source_label="V2 市场状态融合", source_start=data.get("start"), source_end=boundary,
                development_end=boundary, notes=[])
    labels, segments = {}, []

    def segment(path: Path, first: str, last: str, key: str) -> None:
        if first <= last:
            segments.append((path, first, last, key))

    if start <= boundary:
        labels["development"] = center._verified(root, "signals/labels.parquet", files["labels.parquet"])
        segment(center._verified(root, "signals/stocks.parquet", files["stocks.parquet"]),
                start, min(end, boundary), "development")
    if data.get("as_of", boundary) > boundary:
        from . import stock_score_v2, stock_score_v2_tail

        try:
            path, label_path, manifest = stock_score_v2.load(data)
        except (OSError, ValueError, KeyError, latent_api.RouteError) as error:
            LOG.warning("V2 extension unavailable for %s: %s", meta["run_id"], error)
            meta["notes"].append("冻结推理尚未就绪或未通过校验，仅展示区间内已核验的开发记录。")
        else:
            if manifest["start"] <= boundary or manifest["base_run_id"] != data["run_id"]:
                raise ValueError("冻结推理与开发归档版本或日期不匹配。")
            labels["frozen"] = label_path
            meta.update(source_end=manifest["end"], extension_run_id=manifest["run_id"])
            meta["notes"].append(f"开发评分截至 {boundary}。自 {manifest['start']} 起为冻结规则推理，无调仓账本。")
            segment(path, max(start, manifest["start"]), min(end, manifest["end"]), "frozen")
            try:
                suffix = stock_score_v2_tail.load(data, manifest)
            except ValueError as error:
                LOG.warning("V2 daily scores unavailable: %s", error)
                meta["notes"].append("盘后增量校验未通过，保留独立核验的历史段。")
            else:
                if suffix:
                    path, labels["tail"], tail = suffix
                    meta.update(source_end=tail["end"], tail_run_id=tail["run_id"])
                    segment(path, max(start, tail["start"]), min(end, tail["end"]), "tail")
    return segments, meta, labels


def _v2(symbol: str, start: str, end: str, view: tuple) -> tuple[pd.DataFrame, dict, dict]:
    segments, meta, labels = _segments(start, end, view)
    frames = []
    for path, first, last, key in segments:
        frame = pd.read_parquet(path, filters=[("stock", "=", symbol), ("date", ">=", pd.Timestamp(first)),
                                               ("date", "<=", pd.Timestamp(last))])
        if frame.empty:
            continue
        frame = frame.rename(columns=V2_COLUMNS)
        if "rank" in frame and "score" in frame:
            pool = pd.read_parquet(path, columns=["date", "regime"], filters=[
                ("date", ">=", pd.Timestamp(first)), ("date", "<=", pd.Timestamp(last))])
            pool = pool.loc[pool.regime.notna()]
            value = pool.date.map(frame.set_index("date").score)
            frame["eligible"] = frame.date.map(pool.groupby("date").size())
            frame["rank_from"] = frame.date.map(pool.regime.gt(value).groupby(pool.date).sum()) + 1
            frame["rank_to"] = frame.date.map(pool.regime.ge(value).groupby(pool.date).sum())
        frame["segment"] = key
        frame["target"] = (frame.target_weight.gt(0).where(frame.target_weight.notna(), None)
                           if key == "development" else None)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(), meta, labels


def _detail(row: dict, day: str, meta: dict) -> dict:
    detail = {key: chart._number(row.get(key)) for key in (*VALUES, *DETAILS)}
    detail.update({key: chart._whole(row.get(key)) for key in ("rank_from", "rank_to", "eligible")})
    top = chart._whole(meta.get("top_n"))
    rank = chart._whole(row.get("rank"))
    target = row.get("target")
    reason = chart._text(row.get("reason")) or ""
    if detail["score"] is None:
        reason = "该交易日缺少有效评分，未用其他日期替代。"
    elif row.get("segment") in {"frozen", "tail"}:
        reason = "冻结规则推理，未生成调仓目标。"
    elif row.get("segment") == "development":
        reason = "双倍成本下有调仓目标记录。" if pd.notna(target) else "当日无该股的调仓目标记录。"
    return {**detail, "date": day, "regime": chart._text(row.get("regime")) or meta["source_label"],
            "rank": rank, "top_n": top, "selected": rank <= top if rank and top else None,
            "target": bool(target) if pd.notna(target) else None, "reason": reason}


def _context_cases(symbol: str, day: str, row: dict, meta: dict) -> list:
    """Only use case identifiers bound to the exact same round, stock, day and RAG value."""
    if not meta.get("round_id") or chart._number(row.get("rag_q50")) is None:
        return []
    try:
        pointer = latent_api._read(center.CURRENT)
        if pointer.get("round_id") != meta["round_id"]:
            return []
        root = latent_api._run_folder(pointer["run_id"])
        if pointer != latent_api._read(expert_replay._file(root, "status.json")):
            raise ValueError("研究来源已更新。")
        data = latent_api._read(center._verified(root, center.REPORT, pointer["report_sha256"]))
        if data["round_id"] != meta["round_id"] or data["run_id"] != pointer["run_id"]:
            raise ValueError("冻结轮次与研究归档不匹配。")
        frame, _, labels = _v2(symbol, day, day, (root, data, pointer["files"]))
        if len(frame) != 1 or abs(float(frame.iloc[0].rag_q50) - row["rag_q50"]) > 1e-10:
            raise ValueError("当日 RAG 案例无法与归档评分对齐。")
        match = frame.iloc[0]
        if pd.isna(match.rag_q50):
            return []
        ids = chart._text(row.get("rag_case_ids"))
        if ids and ids != chart._text(match.rag_case_ids):
            raise ValueError("当日 RAG 案例编号与归档不一致。")
        cases = center._examples(labels[match.segment], match.rag_case_ids, day)
        row.update(mean_similarity=match.mean_similarity, rag_neighbors=match.rag_neighbors)
        return cases
    except (OSError, ValueError, KeyError, TypeError, latent_api.RouteError) as error:
        LOG.warning("No matched case explanation for %s %s: %s", symbol, day, error)
        meta.setdefault("notes", []).append("该日未核验到匹配的案例明细，仅展示原归档评分。")
        return []


def _examples(row: dict, day: str, labels: dict) -> list:
    ids = chart._text(row.get("rag_case_ids"))
    if not ids:
        return []
    if row.get("segment") in labels:
        return center._examples(labels[row["segment"]], ids, day)
    # An archive may have a different RAG index. Never replace its cases with a current search.
    return []


def read(request: dict, *, view: tuple | None = None) -> dict:
    """Return chart-aligned daily points plus one same-day explanation. No training or writes."""
    symbol, source, legacy = request["symbol"], request["source"], request["legacy"]
    if legacy:
        start = view[1].get("start", "1900-01-01")
        end = request["end"] or view[1]["end"]
        sessions, closes, latest = [], {}, end
    else:
        start, end = request["start"], request["end"]
        sessions, closes, latest = _market(symbol, start, end)
        if not sessions:
            return {"status": "unavailable", "message": "所选区间没有已入库的交易日。"}
    labels = {}
    if source == "v2":
        frame, meta, labels = _v2(symbol, start, end, view)
    else:
        from . import stock_score_sources

        try:
            frame, meta = stock_score_sources.load(symbol, start, end, source=source, **request["options"])
        except (ValueError, latent_api.RouteError) as exc:
            return {"status": "unavailable", "source": source, "message": str(exc)}
    days = {}
    for row in frame.to_dict("records"):
        day = chart._iso(row["date"])
        if not day or row.get("stock", symbol) != symbol or day in days or not start <= day <= end:
            raise ValueError("评分股票、日期或唯一性校验未通过。")
        days[day] = row
    if legacy:
        sessions = sorted(days)
    history, available, missing = [], [], []
    for day in sessions:
        row = days.get(day, {})
        score = chart._number(row.get("score"))
        (available if score is not None else missing).append(day)
        item = {"date": day, "score": score}
        if not legacy:
            item.update({key: chart._number(row.get(key)) for key in VALUES[1:]})
            item.update(close=closes.get(day), target=bool(row["target"]) if pd.notna(row.get("target")) else None)
        history.append(item)
    missing_rows = []
    if not legacy:
        reasons, audit = score_context.diagnostics(symbol, [
            d for d in missing if (meta.get("source_start") or "") <= d <= meta["source_end"]])
        if audit:
            meta["price_audit"] = audit
        for item in history:
            if item["score"] is None:
                kind, label = score_context.missing_reason(item["date"], meta, closes, reasons)
                item.update(missing_kind=kind, missing_reason=label)
                missing_rows.append({"date": item["date"], "kind": kind, "label": label})
    last = available[-1] if available else None
    reason = ""
    if not last:
        reason = f"所选区间没有该股的有效综合评分，来源截至 {meta['source_end']}。"
    elif missing:
        reason = f"区间缺少 {len(missing)} 个交易日的评分，曲线保留缺口。"
    if latest < end:
        reason += f" 行情仅更新至 {latest}。"
    if sessions and sessions[-1] > meta["source_end"]:
        if last:
            reason += f" 评分来源仅覆盖至 {meta['source_end']}，未补造后续评分。"
        if source == "v2":
            from .stock_score_refresh import QUEUE

            status = latent_api._read(QUEUE)
            job = status.get("request") or {}
            if (job.get("base") == meta["run_id"] and job.get("target") == sessions[-1]
                    and status.get("state") == "failed"):
                reason += " 盘后评分失败，请检查增量核验记录。"
            elif end > meta["source_end"]:
                reason += " 等待同版本盘后评分及来源核验。"
    coverage = {"start": start, "end": end, "market_end": latest, "source_end": meta["source_end"],
                "source_start": meta.get("source_start"), "gaps": missing_rows, "sessions": sessions,
                "expected": len(sessions), "available": len(available), "missing": missing, "reason": reason.strip(),
                "first": available[0] if available else None, "last": last}
    response = {**meta, "source": source, "coverage": coverage}
    # A verified SuperTrend observation can precede publication of the V2 score.
    show_trend = source == "v2" and not legacy
    if not last and not show_trend:
        return {**response, "status": "unavailable", "message": reason.strip()}
    day = request.get("focus") or (sessions[-1] if source in {"report", "repair", "v2"} else last)
    if day not in sessions:
        return {**response, "status": "unavailable", "message": "所选日期不在已核验交易日内。"}
    row = days.get(day, {})
    cases = ([] if source == "report" else _examples(row, day, labels) if source == "v2"
             else _context_cases(symbol, day, row, meta))
    if not cases and meta.get("notes"):
        response["notes"] = meta["notes"]
    detail = _detail(row, day, meta)
    if show_trend:
        from . import stock_trend

        trend, coverage["trend"] = stock_trend.explain(view[1] if view else None, meta, symbol, history, days, day)
        if not last and not coverage["trend"].get("strength_available"):
            missing_trend = trend.get("trend_strength_reason") or ""
            return {**response, "status": "unavailable", "message": (reason + " " + missing_trend).strip()}
        detail.update(trend)
    detail.update(stock=symbol, history=history, cases=cases,
                  structure=center._structure(symbol, day) if detail["score"] is not None and source not in {"report", "repair"} else [])
    return {**response, "status": "ready", "stock": detail}
