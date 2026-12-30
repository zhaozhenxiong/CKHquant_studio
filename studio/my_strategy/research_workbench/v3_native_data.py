"""V3 market reader. No account, strategy registry, model, score or replay inputs."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import date
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.paths import DATA_ROOT
from my_strategy.latent_quant import data as market
from my_strategy.storage.db_paths import raw_db_path

from . import data, data_update, latent_api, tail_adjustment, universe

ROOT = DATA_ROOT / "raw"
ARCHIVE = ROOT / "workbench_universe" / "20261120"
UPDATE = ROOT / "workbench_updates" / "20261120"
DEV_START, VALID_START, DEV_END = "2025-03-03", "2025-10-13", "2026-05-22"
WARM_START, TRAIN_START, LIVE_START = "2024-06-03", "2024-10-08", "2026-12-28"
KEYS = ["date", "stock"]
PRICES = ["open", "high", "low", "close"]
HORIZONS = (5, 14)
WARM = 136


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _paths(day):
    hfq = ARCHIVE / "hfq-market"
    active = tail_adjustment.active_tail_evidence(UPDATE / "hfq-tail")
    if active is None or _json(active / "manifest.json")["checked_through"] < day:
        raise ValueError("指定收盘日尚未通过复权和成交参考核验。")
    paths = {
        "roster": ARCHIVE / "roster.csv",
        "calendar": latent_api._calendar_path(),
        "benchmark": ARCHIVE / "csi300.csv",
        "benchmark_tail": ROOT / "external_market" / "csi300.parquet",
        "classification": ARCHIVE / "industries" / "capco-industries.csv",
        "status_roster": ARCHIVE / "verified_nontrading_evidence.csv",
        "status_updates": UPDATE / "verified_nontrading.csv",
        "status_star": UPDATE / "star_suspensions.csv",
        "hfq": hfq / "verified_market_hfq.parquet",
        "reference": hfq / "sina_klc_market_reference.parquet",
        "hfq_tail": active / "verified_tail_hfq.parquet",
        "reference_tail": active / "tail_execution_reference.parquet",
        "manifest": active / "manifest.json",
    }
    if (active / tail_adjustment.STATUS_FILE).exists():
        paths["status_tail"] = active / tail_adjustment.STATUS_FILE
    for key, manifest in [
        ("hfq", "verified_market_hfq_manifest.json"),
        ("reference", "sina_klc_market_manifest.json"),
    ]:
        path = paths[key]
        if sha(path) != _json(hfq / manifest)["files"][path.name]["sha256"]:
            raise ValueError(f"{key} 与行情归档清单不符。")
    return paths


def _clock(as_of, paths):
    if date.fromisoformat(as_of).isoformat() != as_of or as_of < LIVE_START:
        raise ValueError("只接受独立观察起点之后的交易日。")
    sessions = data_update.trading_sessions(paths["calendar"])
    if as_of not in sessions or as_of > data_update.latest_complete_session(calendar_path=paths["calendar"]):
        raise ValueError("目标交易日未收盘或缺少日历。")
    development = sessions[(sessions >= WARM_START) & (sessions <= DEV_END)]
    live = sessions[sessions <= as_of][-WARM:]
    if len(live) != WARM or live[0] <= development[-1]:
        raise ValueError("收盘预热期不完整或侵入开发期。")
    return development, live


def _bench(paths, days):
    base = data._load_benchmark(paths["benchmark"])[["open", "close"]]
    tail = data._load_benchmark(paths["benchmark_tail"])
    if not {"updated_at", "available_at", "instrument"}.issubset(tail):
        raise ValueError("沪深 300 缺少可用时点。")
    tail = tail.loc[tail.index.isin(days) & (tail.index > base.index[-1])]
    local = data._local_naive(tail.available_at, day_end_for_date=True)
    updated = data._local_naive(tail.updated_at, day_end_for_date=True)
    if (
        not tail.instrument.eq("csi300").all()
        or not local.eq(tail.index + pd.Timedelta(hours=15)).all()
        or not updated.ge(local).all()
    ):
        raise ValueError("沪深 300 当日可用时点无效。")
    bench = pd.concat([base, tail[["open", "close"]]]).reindex(days)
    if not np.isfinite(bench).all(axis=None) or not bench.gt(0).all(axis=None):
        raise ValueError("沪深 300 基准缺失。")
    bench["benchmark"] = bench.close.pct_change(fill_method=None)
    return bench.rename_axis("date").reset_index()


def _adjust(raw, hfq):
    if raw.duplicated(KEYS).any() or hfq.duplicated(KEYS).any():
        raise ValueError("行情或复权证据存在重复股票日。")
    effective = pd.to_datetime(hfq.factor_effective_date)
    if (
        effective.isna().any()
        or effective.gt(hfq.date).any()
        or not np.isfinite(hfq.hfq_factor).all()
        or hfq.hfq_factor.le(0).any()
    ):
        raise ValueError("后复权证据未来生效或取值非法。")
    out = raw.join(hfq.set_index(KEYS)[[*PRICES, "hfq_factor"]], on=KEYS, validate="one_to_one")
    verified = out.reference_verified & out.has_trade_price
    for name in PRICES:
        verified &= np.isclose(out[name], out["trade_" + name] * out.hfq_factor, rtol=1e-9)
    out["adjusted_verified"] = verified
    out[PRICES] = out[PRICES].where(verified, axis=0)
    out["feature_volume"] = out.feature_volume.where(verified)
    return out.drop(columns="hfq_factor")


def _bars(conn, paths, roster, days, suffix):
    raw = data._read_bars(conn, roster.index.tolist(), str(days[0].date()), str(days[-1].date()))
    raw = universe.restrict_bars(raw.loc[raw.date.isin(days)], roster)
    prices = raw[["trade_" + k for k in PRICES]]
    raw["has_trade_price"] = (
        raw.has_trade_price.eq(1)
        & np.isfinite(prices).all(axis=1)
        & prices.gt(0).all(axis=1)
        & raw.volume.gt(0)
        & np.isfinite(raw.volume)
        & raw.trade_high.ge(prices[["trade_open", "trade_close"]].max(axis=1))
        & raw.trade_low.le(prices[["trade_open", "trade_close"]].min(axis=1))
    )
    raw["prev_trade_close"] = raw.trade_close.where(raw.has_trade_price).groupby(raw.stock).shift()
    raw = market._match_execution_reference(raw, paths["reference" + suffix], roster.index)
    raw["has_trade_price"] &= raw.reference_verified
    raw["amount"] = raw.amount.where(raw.amount.gt(0) & np.isfinite(raw.amount))
    raw["volume"] = raw.feature_volume
    adjusted = pd.read_parquet(paths["hfq" + suffix])
    adjusted["date"] = pd.to_datetime(adjusted.date)
    return _adjust(raw, adjusted.loc[adjusted.date.isin(days)])


def _window(conn, paths, roster, days):
    parts = []
    for suffix, sub in (("", days[days <= "2026-11-20"]), ("_tail", days[days > "2026-11-20"])):
        if len(sub):
            parts.append(_bars(conn, paths, roster, sub, suffix))
    bars = pd.concat(parts, ignore_index=True).sort_values(KEYS, ignore_index=True)
    status = market._status_evidence(
        [v for k, v in paths.items() if k.startswith("status_")], roster.index, days
    )
    bars = bars.join(status.set_index(KEYS).market_status, on=KEYS, validate="one_to_one")
    if (bars.market_status.notna() & bars.has_trade_price).any():
        raise ValueError("停牌或退市证据与成交冲突。")
    bars["suspended"] = bars.market_status.eq("suspended").fillna(False)
    history = data.load_classification_history(paths["classification"]).assign(board="")
    sectors = data.attach_point_in_time_classifications(
        bars[[*KEYS, "exchange"]], history, board_reference=roster.board
    )
    bars[["industry", "board"]] = sectors[["industry", "board"]]
    bars["list_date"] = bars.stock.map(roster.list_date)
    bars["delist_date"] = bars.stock.map(roster.delist_date)
    bars["signal_eligible"] = (
        bars.adjusted_verified
        & bars.has_trade_price
        & bars.market_status.isna()
        & bars.amount.gt(0)
        & bars.industry.ne("unknown")
        & (bars.date - bars.list_date).dt.days.ge(60)
    )
    if (
        not pd.DatetimeIndex(bars.date.unique()).equals(days)
        or not bars.groupby("date").signal_eligible.any().all()
    ):
        raise ValueError("行情与核验日历不一致，无法跳日。")
    bars = bars.drop(columns=["source", "turnover", "exchange"])
    return bars, _bench(paths, days), status


def read(as_of, *, live_only=False):
    """Load verified quote windows from one read transaction, with no post-development labels."""
    paths = _paths(as_of)
    hashes = {name: sha(path) for name, path in paths.items()}
    dev, live = _clock(as_of, paths)
    roster = universe.load_universe(paths["roster"], "main_star")
    db = raw_db_path().resolve(strict=True)
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("BEGIN")
        latest = _window(connection, paths, roster, live)
        history = None if live_only else _window(connection, paths, roster, dev)
    today = latest[0].loc[latest[0].date.eq(live[-1])]
    active = universe.members(roster, live[-1], live[-1])
    missing = active.index.difference(today.loc[today.has_trade_price, "stock"]).difference(
        latest[2].loc[latest[2].date.eq(live[-1]), "stock"]
    )
    if len(missing):
        raise ValueError(f"当日仍有 {len(missing)} 股缺少核验行情或停复牌证据。")
    if hashes != {name: sha(path) for name, path in _paths(as_of).items()}:
        raise ValueError("读取期间行情证据已变动。")
    evidence = {
        "files": hashes,
        "database": db.name,
        "roster": len(active),
        "verified_trades": int(today.has_trade_price.sum()),
        "adjusted": int(today.adjusted_verified.sum()),
        "eligible": int(today.signal_eligible.sum()),
        "unknown_industry": int(today.industry.eq("unknown").sum()),
        "scope": "main_star",
        "adjustment": "以已生效的后复权因子核对原始价格；历史供应商修订和发布日期不可追溯。",
    }
    return history, latest, roster.reset_index(), evidence
