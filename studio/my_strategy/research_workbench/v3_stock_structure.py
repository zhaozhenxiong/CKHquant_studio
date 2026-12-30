"""Read-only stock chart adapter for already verified V3 native artifacts."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.latent_quant.data import stock_supertrend

from . import data_update, latent_api, stock_chart_api, stock_chart_volume
from . import stock_chart_research as chart
from . import stock_trend_monitor as monitor
from . import stock_trend_strength as strength

PARAMS = {"atr_period": 14, "multiplier": 3.0, "atr_method": "sma"}


def _calendar(digest):
    """Use only the calendar sealed by this native run, including announced period boundaries."""
    current = latent_api._calendar_path()
    for path in (current, *current.parent.glob("calendar_*.csv")):
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == digest:
            return data_update.trading_sessions(path)
    raise ValueError("未找到与 V3 收盘证据匹配的交易日历。")


def _series(paths, key, filters, columns=None):
    if "archive" not in paths:
        return pd.read_parquet(paths[key], filters=filters, columns=columns)
    split = pd.Timestamp(paths["cutover"])
    old = pd.read_parquet(paths["archive"][key], filters=filters + [("date", "<", split)], columns=columns)
    current = pd.read_parquet(paths[key], filters=filters + [("date", ">=", split)], columns=columns)
    sealed = [
        pd.read_parquet(src[key], filters=filters + [("date", "=", pd.Timestamp(day))], columns=columns)
        for day, src in sorted(paths.get("daily_files", {}).items())
    ]
    if sealed:
        current = pd.concat([*sealed, current], ignore_index=True)
    if key == "market":
        current["history_repaired"] = False
    return pd.concat([old, current], ignore_index=True)


def _tape(paths, symbol, start, end, sessions):
    upper = pd.Timestamp(end)
    dates = _series(paths, "benchmark", [("date", "<=", upper)], ["date"]).date
    if dates.duplicated().any() or not dates.isin(sessions).all():
        raise ValueError("V3 原生交易日与冻结日历冲突。")
    lower = min(pd.Timestamp(start), dates.min()) if len(dates) else pd.Timestamp(start)
    calendar = sessions[(sessions >= lower) & (sessions <= upper)]
    ids = [("stock", "==", symbol)]
    roster = pd.read_parquet(paths["roster"], filters=ids)
    if len(roster) != 1 or pd.isna(roster.list_date.iloc[0]):
        raise ValueError("V3 原生证券名册中缺少唯一的证券身份。")
    listed, delisted = (pd.Timestamp(roster[key].iloc[0]) for key in ("list_date", "delist_date"))
    filters = [*ids, ("date", "<=", upper)]
    frame = _series(paths, "market", filters)
    states = _series(paths, "status", filters)
    for rows in (frame, states):
        if rows.date.duplicated().any() or not rows.date.isin(dates).all():
            raise ValueError("个股日行情或停复牌证据存在重复或日期冲突。")
    if not states.market_status.isin({"suspended", "delisted"}).all():
        raise ValueError("未知停复牌状态。")
    traded = frame.has_trade_price.eq(True) & frame.reference_verified.eq(True)
    conflict = (
        frame.date.isin(states.date)
        | frame.market_status.notna()
        | frame.suspended.eq(True)
        | frame.date.lt(listed)
        | frame.date.ge(delisted)
    )
    if (traded & conflict).any():
        raise ValueError("核验成交与证券存续期或停复牌状态冲突。")
    if frame.empty:
        frame["volume_shares"] = np.nan
        frame["volume_status"] = "missing"
    else:
        frame = stock_chart_volume.resolve(frame, symbol, warehouse=False)
    frame["has_trade_price"] = traded
    frame["source"] = "v3_native.market"
    rows, _ = stock_chart_api._bars(frame, states, str(lower.date()), end)
    by_day = {row["time"]: row for row in rows}
    sources = dict(zip(states.date, states.source, strict=True))
    panel = frame.set_index("date").reindex(calendar)
    adj = panel[list(chart.PRICES)].astype(float)
    raw = panel[["trade_" + k for k in chart.PRICES]].astype(float)
    factor = adj.close / raw.trade_close.where(raw.trade_close > 0)
    verified = (
        panel.has_trade_price.eq(True)
        & panel.adjusted_verified.eq(True)
        & np.isfinite(factor)
        & factor.gt(0)
        & np.isfinite(adj).all(axis=1)
        & np.isclose(adj, raw.mul(factor, axis=0), rtol=1e-9, atol=1e-8).all(axis=1)
    )
    prices = adj.assign(factor=factor).where(verified)
    slots, details = [], {}
    for row in panel.itertuples():
        day, stamp = str(row.Index.date()), row.Index
        bar = by_day.get(day, {"time": day, "status": "missing"})
        status = bar["status"]
        if stamp < listed:
            status = "not_listed"
        elif stamp >= delisted:
            status = "delisted"
        elif status not in {"tradable", "suspended", "delisted"}:
            status = "missing"
        if status != "tradable":
            bar = {"time": day, "status": status}
        amount = None
        provenance = sources.get(stamp)
        if status == "tradable":
            provenance = "v3_native.market"
            if "archive" in paths and day < paths["cutover"]:
                provenance = (
                    str(getattr(row, "history_source", "BaoStock")) + " + Sina KLC"
                    if row.history_repaired
                    else "v3_history.market"
                )
            if pd.notna(row.amount) and isfinite(row.amount) and row.amount > 0:
                amount = float(row.amount)
        elif pd.isna(provenance) or not provenance:
            provenance = "v3_native.roster" if status in {"not_listed", "delisted"} else None
        details[day] = {
            "amount": amount,
            "adjusted_verified": bool(verified.at[stamp]),
            "source": provenance,
            "volume_normalized": bool(
                status == "tradable" and pd.notna(row.normalized_volume_units) and row.normalized_volume_units
            ),
        }
        slots.append(bar)
    return slots, details, prices


def _technical(prices, bars):
    direction, band, atr = stock_supertrend(prices, **PARAMS)
    readings = {}
    for row in bars:
        day = row["time"]
        i = prices.index.get_loc(pd.Timestamp(day))
        close = prices.close.iat[i]
        value = strength.measure(
            close, prices.factor.iat[i], row["close"], direction[i], band[i], atr.iat[i], conflict=False
        )
        raw = value["trend_strength"]
        value.update(
            time=day,
            raw_score=raw,
            score=raw * 100 if raw is not None else None,
            direction=value["trend_direction"],
            supertrend=value["trend_band"],
            atr_pct=float(atr.iat[i] / close) if raw is not None else None,
        )
        readings[day] = value
    if bars:
        monitor.attach(prices, atr, PARAMS, readings, bars[-1]["time"], all_neighbors=True)
    rows = list(readings.values())
    return {
        "method": "stock_trend_strength",
        "params": PARAMS.copy(),
        "model_input": False,
        "price_basis": "hfq",
        "band_basis": "unadjusted",
        "rows": rows,
        "latest": rows[-1] if rows else None,
        "formula": "50 + 50 × (收盘价 − 趋势线) / (|收盘价 − 趋势线| + ATR)",
        "neighbors": {
            "method": "same_stock_5d_v1",
            "window": monitor.WINDOW,
            "horizon": monitor.HORIZON,
            "count": monitor.NEIGHBORS,
            "weighted": True,
        },
    }


def _segments(rows, gaps):
    """Break analytical continuity on unknown sessions. Known non-trading days never become candles."""
    part = []
    last = None
    for row in rows:
        if part and (
            row["status"] in {"missing", "incomplete"}
            or (last and any(last < d <= row["time"] for d in gaps))
        ):
            yield part
            part = []
        if row["is_closed"] or row["status"] == "forming":
            part.append(row)
        last = row["time"]
    if part:
        yield part


def _separate(result, history, sessions, through):
    """Do not draw pens across an unverified interval or confirm structures on unfinished weeks/months."""
    layers = result["layers"]
    if not layers["frequencies"]:
        return
    all_slots = history + result["bars"]
    gaps = [r["time"] for r in all_slots if r["status"] == "missing"]
    for name, layer in layers["frequencies"].items():
        daily = name == "日线"
        if not layer["bars"] or (not gaps and (daily or all(r["is_closed"] for r in layer["bars"]))):
            continue
        series = all_slots if daily else chart._aggregate(all_slots, name, sessions, through)
        start = layer["bars"][0]["time"]
        for key in ("pens", "zones", "fractals", "divergences"):
            layer[key] = []
        indicators = layer["indicators"]
        indicators.update(rows=[], chip_profiles={})
        if daily:
            layers.update(source_events=[], volume_rows=[])
            result["ict"] = chart._ict([], [])
        for part in _segments(series, gaps):
            first = next((i for i, r in enumerate(part) if r["time"] >= start), len(part))
            if first == len(part):
                continue
            analytic = chart._indicators(part, chips=daily, first_visible=first)
            indicators["rows"].extend(analytic["rows"])
            indicators["chip_profiles"].update(analytic["chip_profiles"])
            closed = [r for r in part[first:] if r["is_closed"]]
            p, z, f, d = chart._structure(closed)
            for key, records in zip(("pens", "zones", "fractals", "divergences"), (p, z, f, d), strict=True):
                layer[key].extend(records)
            if daily:
                events, volume = chart._sources(part, analytic, f, first)
                layers["source_events"].extend(events)
                layers["volume_rows"].extend(volume)
                if closed:
                    # Keep both segments' confirmed history, but never extend a live zone over a gap.
                    segment = chart._ict(closed, f)
                    ict = result["ict"]
                    ict["status"] = segment["status"]
                    ict["candidates"].extend(segment["candidates"])
                    ict["recent_fvgs"].extend(segment["recent_fvgs"])
                    if closed[-1]["time"] > gaps[-1]:
                        ict.update(
                            latest_fvg=segment["latest_fvg"], latest_candidate=segment["latest_candidate"]
                        )


def build(paths: dict[str, Path], symbol: str, start: str, end: str) -> dict:
    """Derive chart-only evidence from v3_native.load paths. Never read future bars, scores or labels."""
    if start > end:
        raise ValueError("起始日期不得晚于结束日期。")
    summary = latent_api._read(paths["summary"])
    receipt = latent_api._read(paths["summary"].parent.parent / "status.json")
    if (
        receipt["run_id"] != summary["run_id"]
        or receipt["status"] != "completed"
        or summary["status"] != "completed"
    ):
        raise ValueError("V3 收盘证据未完成或身份不一致。")
    through = min(end, summary["as_of"])
    digest = summary["market"]["files"]["calendar"]
    calendar = _calendar(digest)
    slots, details, prices = _tape(paths, symbol, start, through, calendar)
    history = [row for row in slots if row["time"] < start]
    visible = [row for row in slots if row["time"] >= start]
    sessions = calendar.strftime("%Y-%m-%d").tolist()
    result = chart.build_research(
        {"symbol": symbol, "bars": visible, "context": {"end": through}},
        history_bars=history,
        trading_sessions=sessions,
    )
    _separate(result, chart._validate_bars(history)[0], sessions, through)
    # Retain each day's weighted histogram. Empty bins carry no mass and are skipped by the chart.
    daily = result["layers"]["frequencies"].get("日线")
    if daily:
        for profile in daily["indicators"]["chip_profiles"].values():
            profile["bins"] = [b for b in profile["bins"] if b["mass_fraction"] > 0]
    for event in result["layers"]["source_events"]:
        event.update(model_input=False, input_eligible=False, candidate_eligible=False)
    for bar in result["bars"]:
        bar.update(details[bar["time"]])
    result["technical"] = _technical(prices, result["bars"])
    meta = result["meta"]
    meta.pop("months", None)
    meta.update(
        start=start,
        end=through,
        volume_unit="shares",
        amount_unit="CNY",
        price_basis="unadjusted",
        timezone="Asia/Shanghai",
        calendar_slots=len(visible),
        closed_bars=sum(r["is_closed"] for r in result["bars"]),
    )
    counts = dict(Counter(r["status"] for r in result["bars"]))
    result["source"] = {
        "kind": "v3_native",
        "native_run": summary["run_id"],
        "as_of": summary["as_of"],
        "cutoff": through,
        "calendar_sha256": digest,
        "status_counts": counts,
        "model_input": False,
        "files": {k: receipt["files"][k] for k in ("market", "benchmark", "roster", "status")},
        "volume_normalized": sum(r["volume_normalized"] for r in result["bars"]),
    }
    result.setdefault("ict", chart._ict([], []))
    notices = result.setdefault("notices", [])
    if counts.get("missing"):
        notices.append(f"有 {counts['missing']} 个交易日缺少核验行情，保留空档，分段计算技术指标。")
    notices.append(
        "原价绘图，趋势线用已核验后复权价计算并按当日因子还原。同股近邻为历史加权上涨占比，仅作技术解释。"
    )
    return result
