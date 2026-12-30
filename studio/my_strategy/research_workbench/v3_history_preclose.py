"""Restore missing ex-date reference prices on verified retrospective repairs only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import v3_native_data as dd

SPLIT = pd.Timestamp("2026-11-20")
FIELDS = [*dd.PRICES, "volume", "amount"]
RAW = ["trade_" + k for k in dd.PRICES] + ["volume", "amount"]


def _reference(files: dict, tail: bool) -> Path:
    if not tail:
        return dd.ARCHIVE / "hfq-market/sina_klc_market_reference.parquet"
    # The active pointer can already refer to a later close. Use the capture's exact tail instead.
    for path in (dd.UPDATE / "hfq-tail/versions").glob("*/manifest.json"):
        if dd.sha(path) == files["manifest"]:
            return path.parent / "tail_execution_reference.parquet"
    raise ValueError("无法定位已封存的成交参考尾包。")


def apply(bars: pd.DataFrame, manifest: dict) -> pd.DataFrame:
    """Return a new panel. Fill only empty provider_preclose on matching repaired trades.

    Source files must have the captured hashes. Where available_at exists, enforce the
    Shanghai calendar-day cutoff. Older vendor files without receipt times are retrospective
    evidence only, never proof of on-time availability for a production order.
    """
    needed = (
        bars.history_repaired.eq(True)
        & bars.has_trade_price.eq(True)
        & bars.reference_verified.eq(True)
        & bars.market_status.isna()
        & bars.suspended.eq(False)
        & bars.provider_preclose.isna()
    ).fillna(False)
    if not needed.any():
        return bars
    targets = bars.loc[needed, [*dd.KEYS, *RAW]]
    if (
        targets[dd.KEYS].isna().any(axis=None)
        or targets.duplicated(dd.KEYS).any()
        or not targets.date.between(manifest["first"], manifest["last"]).all()
    ):
        raise ValueError("修复行情日期越界、缺失或证券日重复。")
    files = manifest["identity"]["files"]
    values = bars.provider_preclose.copy()
    for tail, outside in ((False, bars.date.le(SPLIT)), (True, bars.date.gt(SPLIT))):
        mask = needed & outside
        if not mask.any():
            continue
        subset = bars.loc[mask, [*dd.KEYS, *RAW]]
        path = _reference(files, tail)
        digest = files["reference_tail" if tail else "reference"]
        if dd.sha(path) != digest:
            raise ValueError("除权参考原文摘要与行情快照不一致。")
        ref = dd.market._read_market(
            path, [*dd.KEYS, *FIELDS, "preclose", "source"], subset.stock.unique().tolist()
        )
        if dd.sha(path) != digest:
            raise ValueError("读取期间除权参考原文发生变化。")
        ref = ref.set_index(dd.KEYS).reindex(pd.MultiIndex.from_frame(subset[dd.KEYS]))
        valid = ref.source.eq("sina_klc_reported") & ref.preclose.gt(0) & np.isfinite(ref.preclose)
        if "available_at" in ref:
            available = ref.available_at.dropna()
            local = dd.data._local_naive(available, day_end_for_date=True).reindex(ref.index)
            valid &= local.lt(ref.index.get_level_values("date") + pd.Timedelta(days=1))
        # KLC supplied the derived panel's verified raw OHLC, shares and turnover, all unrounded.
        valid &= np.isfinite(ref[FIELDS]).all(axis=1) & ref[FIELDS].gt(0).all(axis=1)
        valid &= (ref[FIELDS].to_numpy() == subset[RAW].to_numpy()).all(axis=1)
        values.loc[mask] = ref.preclose.where(valid).to_numpy()
    return bars.assign(provider_preclose=values)
