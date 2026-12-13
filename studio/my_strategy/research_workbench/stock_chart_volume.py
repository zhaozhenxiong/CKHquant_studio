"""Resolve chart volume in shares without altering the stored market or replay records."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from my_strategy.core.paths import DATA_ROOT
from my_strategy.latent_quant.data import _PRICE_TOLERANCE, _VOLUME_TOLERANCE, _local_naive, _read_market


LOG = logging.getLogger(__name__)
PRICES = ("open", "high", "low", "close")
REFERENCES = (
    DATA_ROOT / "raw/workbench_universe/20261120/hfq-market/sina_klc_market_reference.parquet",
    DATA_ROOT / "raw/workbench_updates/20261120/hfq-tail/tail_execution_reference.parquet",
)


def _check_reference(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    columns = ["stock", "date", *PRICES, "volume"]
    records = []
    for path in REFERENCES:
        if not path.is_file():
            continue
        try:
            source = _read_market(path, columns, [symbol])
            if "available_at" in source:
                available = _local_naive(source["available_at"], day_end_for_date=True)
                source = source.loc[available.lt(source["date"] + pd.Timedelta(days=1))]
            records.append(source[columns])
        except (OSError, KeyError, ValueError) as error:
            LOG.warning("无法读取个股成交量参照 %s (%s): %s", path.name, symbol, error)
    if not records:
        return frame

    reference = pd.concat(records, ignore_index=True).drop_duplicates()
    conflicting = reference.duplicated(["stock", "date"], keep=False)
    disputed_dates = reference.loc[conflicting, "date"]
    reference = reference.loc[~conflicting]
    compared = frame.merge(reference.rename(columns={key: f"ref_{key}" for key in (*PRICES, "volume")}),
                           on=["stock", "date"], how="left", validate="one_to_one")
    has_reference = compared[[f"ref_{key}" for key in PRICES]].notna().all(axis=1)
    matches_price = has_reference.copy()
    for price in PRICES:
        matches_price &= compared[f"trade_{price}"].sub(compared[f"ref_{price}"]).abs().le(_PRICE_TOLERANCE)
    recorded = compared["volume"]
    reference_volume = compared["ref_volume"]
    ratio = reference_volume.div(recorded.where(recorded.gt(0)))
    same_unit = ratio.sub(1).abs().le(_VOLUME_TOLERANCE)
    lot_unit = ratio.div(100).sub(1).abs().le(_VOLUME_TOLERANCE) | ratio.mul(100).sub(1).abs().le(_VOLUME_TOLERANCE)
    verified = matches_price & (same_unit | lot_unit | (recorded.eq(0) & reference_volume.eq(0)))
    conflict = (has_reference & ~matches_price) | compared["date"].isin(disputed_dates)
    unverified = has_reference & matches_price & ~verified & recorded.notna()
    compared.loc[conflict | unverified, "volume_shares"] = np.nan
    compared.loc[unverified, "volume_status"] = "unit_unverified"
    compared.loc[conflict, "volume_status"] = "price_reference_conflict"
    compared.loc[verified, "volume_shares"] = recorded.where(~lot_unit, reference_volume)
    compared.loc[verified & recorded.gt(0), "volume_status"] = "reference_verified"
    return compared[frame.columns]


def resolve(frame: pd.DataFrame, symbol: str, *, warehouse: bool) -> pd.DataFrame:
    """Keep original OHLCV and add supported or explicitly unavailable chart volume."""
    if frame.empty:
        return frame
    evidence = frame.copy()
    volume = pd.to_numeric(evidence["volume"], errors="coerce").astype(float)
    evidence["volume"] = volume
    evidence["volume_shares"] = np.nan
    evidence["volume_status"] = "missing"
    positive = np.isfinite(volume) & volume.gt(0)
    evidence.loc[positive, "volume_status"] = "unit_unverified"
    evidence.loc[volume.eq(0), ["volume_shares", "volume_status"]] = (0.0, "zero_volume")
    if "amount" in evidence:
        amount = pd.to_numeric(evidence["amount"], errors="coerce")
        contradictory_zero = volume.eq(0) & amount.gt(0)
        evidence.loc[contradictory_zero, "volume_shares"] = np.nan
        evidence.loc[contradictory_zero, "volume_status"] = "unit_unverified"
        average_price = amount.div(volume.where(positive))
        supported = average_price.between(evidence["trade_low"] - _PRICE_TOLERANCE,
                                          evidence["trade_high"] + _PRICE_TOLERANCE)
        evidence.loc[supported, "volume_shares"] = volume[supported]
        evidence.loc[supported, "volume_status"] = "amount_supported"
    if warehouse:
        return _check_reference(evidence, symbol)
    if {"reference_verified", "feature_volume"}.issubset(evidence):
        verified_volume = pd.to_numeric(evidence["feature_volume"], errors="coerce")
        verified = evidence["reference_verified"].eq(True) & np.isfinite(verified_volume) & verified_volume.gt(0)
        if "normalized_volume_units" in evidence:
            canonical = volume.where(~evidence["normalized_volume_units"].eq(True) & positive, verified_volume)
        else:
            canonical = verified_volume
        evidence.loc[verified, "volume_shares"] = canonical[verified]
        evidence.loc[verified, "volume_status"] = "reference_verified"
    return evidence
