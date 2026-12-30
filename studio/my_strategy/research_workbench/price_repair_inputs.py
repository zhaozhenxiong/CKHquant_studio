"""Compare archived raw quotations without changing the warehouse or the sealed model panels."""

from __future__ import annotations

from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.latent_quant import data

KEY = ["stock", "date"]
OHLC = ["open", "high", "low", "close"]
PROVIDER = "BaoStock.query_history_k_data_plus.adjustflag-3"
FEATURES = [*data.BASE_FEATURES, *data.EXTRA_FEATURES]
LABELS = {
    "eligible": "原快照合格", "missing_raw": "无完整成交行情", "not_traded": "停牌或无交易",
    "missing_reference": "缺成交参考", "price_mismatch": "成交价与参考不一致",
    "volume_mismatch": "成交量或参考未核验", "missing_factor": "无可核验复权因子",
    "missing_adjusted": "缺后复权价", "warmup": "连续收益不足 20 个交易日",
    "invalid_features": "其他特征不完整",
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def factors(folder: Path) -> tuple[pd.DataFrame, dict]:
    """Allow only explicit positive effective-date factors without recorded disputes."""
    manifest = json.loads((folder / "factor_manifest.json").read_text(encoding="utf-8-sig"))
    hashes = {}
    for name in ("sina_hfq_factor_records.csv", "sina_hfq_stock_status.csv"):
        hashes[name] = digest(folder / name)
        if hashes[name] != manifest["files"][name]["sha256"]:
            raise ValueError("复权因子文件摘要与来源清单不符。")
    events = pd.read_csv(folder / "sina_hfq_factor_records.csv", parse_dates=["effective_date"])
    status = pd.read_csv(folder / "sina_hfq_stock_status.csv")
    valid = status.factor_status.eq("ready") & status.independent_vendor_dispute.isna()
    valid &= status.factor_document_sha256.str.fullmatch("[0-9a-f]{64}", na=False)
    if status.stock.duplicated().any() or events.duplicated(["stock", "effective_date"]).any():
        raise ValueError("复权因子存在冲突记录。")
    return events.loc[events.stock.isin(status.loc[valid, "stock"])], hashes


def providers(folder: Path, stocks: set[str], start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Read the original BaoStock observations, never a quarantine verdict or inferred price."""
    parts, hashes = [], {}
    for path in sorted(folder.glob("*.csv")):
        if path.stem not in stocks:
            continue
        hashes[path.name] = digest(path)
        rows = pd.read_csv(path, parse_dates=["date"])
        if (not rows.stock.eq(path.stem).all() or not rows.source.eq(PROVIDER).all()
                or rows.date.isna().any() or rows.date.duplicated().any() or digest(path) != hashes[path.name]):
            raise ValueError(f"独立行情身份、日期或文件校验失败 {path.name}")
        parts.append(rows.loc[rows.date.between(start, end), [*KEY, *OHLC, "volume", "amount"]])
    if not parts:
        return pd.DataFrame(columns=[*KEY, *OHLC, "volume", "amount"]).astype(
            {"date": "datetime64[us]", **{k: float for k in (*OHLC, "volume", "amount")}}), hashes
    return pd.concat(parts, ignore_index=True), hashes


def _join(frame: pd.DataFrame, evidence: pd.DataFrame, prefix: str) -> pd.DataFrame:
    return frame.join(evidence.set_index(KEY).add_prefix(prefix), on=KEY, validate="one_to_one")


def audit(frame: pd.DataFrame, reference: pd.DataFrame, independent: pd.DataFrame,
          events: pd.DataFrame) -> pd.DataFrame:
    """Explain the original gate. Two independent price sources plus a dated factor permit a repair."""
    frame = frame.copy()
    frame["date"] = frame.date.astype("datetime64[us]")
    events = events.copy()
    events["effective_date"] = events.effective_date.astype("datetime64[us]")
    joined = pd.merge_asof(frame.sort_values("date"), events.sort_values("effective_date"),
                           left_on="date", right_on="effective_date", by="stock", direction="backward")
    x = _join(_join(joined, reference, "ref_"), independent, "bao_")
    if x.effective_date.gt(x.date).any():
        raise ValueError("复权生效日不得晚于行情日。")
    matched = x.ref_source.eq("sina_klc_reported").fillna(False)
    conflict = pd.Series(False, index=x.index)
    for col in OHLC:
        a, b = x["ref_" + col], x["bao_" + col]
        matched &= a.gt(0) & np.isfinite(a) & a.eq(b)
        conflict |= x["trade_" + col].sub(a).abs().gt(data._PRICE_TOLERANCE)
    matched &= x.ref_high.ge(x[["ref_open", "ref_close", "ref_low"]].max(axis=1))
    matched &= x.ref_low.le(x[["ref_open", "ref_close"]].min(axis=1))
    matched &= x.ref_volume.gt(0) & x.ref_volume.eq(x.bao_volume) & np.isfinite(x.ref_volume)
    # KLC rounds turnover value to whole CNY, BaoStock reports fractional CNY.
    matched &= x.ref_amount.gt(0) & x.bao_amount.gt(0) & x.ref_amount.sub(x.bao_amount).abs().le(.500001)
    factor = x.hfq_factor.gt(0) & np.isfinite(x.hfq_factor) & x.effective_date.notna()
    traded = x.has_trade_price.eq(True).fillna(False) & x.volume.gt(0)
    stopped = x.suspended.eq(True).fillna(False) | x.market_status.isin(["suspended", "delisted"])
    gap = x[OHLC].isna().any(axis=1)
    before = x.signal_eligible.eq(True).fillna(False)
    flags = [before, stopped, ~traded, x.ref_close.isna(), conflict, ~x.reference_verified.fillna(False),
             gap & ~factor, gap, x.volatility_20d.isna()]
    x["reason"] = np.select([v.to_numpy(dtype=bool, na_value=False) for v in flags],
                            ["eligible", "not_traded", "missing_raw", "missing_reference", "price_mismatch",
                            "volume_mismatch", "missing_factor", "missing_adjusted", "warmup"], "invalid_features")
    x["eligible_before"] = before
    x["independent_match"] = matched.fillna(False)
    x["repaired"] = (matched & traded & ~stopped & factor & ~before &
                     (gap | ~x.reference_verified.fillna(False))).fillna(False)
    x["repair_blocker"] = np.select(
        [v.to_numpy(dtype=bool, na_value=False) for v in
         (before, x.repaired, stopped | ~traded, ~factor, x.bao_close.isna(), ~matched)],
        ["", "", "无有效交易", "因子缺失或有争议", "缺独立来源", "两源未通过交叉核验"], "保留原价")
    return x.sort_values(KEY).reset_index(drop=True)


def rebuild(audit_rows: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Recompute each affected symbol's trailing features on actual sessions, never across missing days."""
    x = audit_rows.copy()
    mask = x.repaired
    x["raw_close"] = x.trade_close
    x["original_hfq_close"] = x.close
    for col in OHLC:
        x.loc[mask, "trade_" + col] = x.loc[mask, "ref_" + col]
        x.loc[mask, col] = x.loc[mask, "ref_" + col] * x.loc[mask, "hfq_factor"]
    for col in ("volume", "feature_volume", "amount"):
        x.loc[mask, col] = x.loc[mask, "ref_" + ("amount" if col == "amount" else "volume")]
    x.loc[mask, "provider_preclose"] = x.loc[mask, "ref_preclose"]
    affected = x.stock.isin(x.loc[mask, "stock"])
    x.loc[affected, "prev_trade_close"] = x.loc[affected].groupby("stock", sort=False).trade_close.transform(
        lambda series: series.ffill().shift())
    cols = ["date", *OHLC, "feature_volume", "amount"]
    local = [name for name in FEATURES if name != "breadth"]
    parts = [data._stock_features(day, calendar)[local]
             for _, day in x.loc[affected, cols].groupby(x.loc[affected, "stock"], sort=False)]
    if parts:
        calculated = pd.concat(parts).reindex(x.index[affected])
        x.loc[affected, local] = calculated.to_numpy(dtype=float, na_value=np.nan)
    prior = x.groupby("stock", sort=False).date.shift()
    adjacent = prior.eq(x.date.map(pd.Series(calendar, index=calendar).shift()))
    changes = x.close.div(x.groupby("stock", sort=False).close.shift()).sub(1).where(adjacent)
    x["breadth"] = changes.gt(0).where(changes.notna()).astype(float).groupby(x.date).transform("mean")
    ok = x[[*OHLC, *data._TRADE_PRICES]].gt(0).all(axis=1) & x.has_trade_price.eq(True) & x.volume.gt(0)
    ok &= ~x.suspended.fillna(False) & np.isfinite(x[FEATURES].to_numpy(dtype=float, na_value=np.nan)).all(axis=1)
    x["signal_eligible"] = ok.fillna(False)
    return x


def inputs(folder: Path, paths: dict[str, Path], hfq: Path, start: str, end: str):
    """Read market inputs only from a verified training freeze. Never open model or holdout outputs."""
    from my_strategy.latent_quant import execution

    market = pd.read_parquet(folder / "benchmark.parquet", columns=["date", "daily_return"])
    calendar = pd.DatetimeIndex(market.date)
    if (not calendar.is_unique or not calendar.is_monotonic_increasing or end not in calendar
            or calendar[0] > pd.Timestamp(start)):
        raise ValueError("请求范围与冻结日历不一致。")
    calendar = calendar[calendar <= end]
    # Retain a substantial pre-window for the initial 20 returns, trend and missing-session tests.
    calendar = calendar[max(0, calendar.searchsorted(pd.Timestamp(start)) - 120):]
    bounds = [("date", ">=", calendar[0]), ("date", "<=", calendar[-1])]
    cols = [*dict.fromkeys([c for c in execution._EXECUTION_COLUMNS if not c.startswith("limit_")] +
                           ["trade_high", "trade_low", "market_status", "source", "feature_volume",
                            "reference_verified", *OHLC, *FEATURES])]
    frame = pd.read_parquet(folder / "panel.parquet", columns=cols, filters=bounds)
    reference = pd.read_parquet(paths["reference"], filters=bounds)
    events, receipts = factors(hfq)
    independent, files = providers(hfq.parent / "execution-liquidity/stocks", set(frame.stock),
                                    calendar[0], calendar[-1])
    checked = audit(frame, reference, independent, events)
    # The correction file covers the older base archive. Unmodified prices must
    # retain their own factor, including corporate actions in the appended tail.
    original = pd.read_parquet(paths["adjusted"], filters=bounds,
                               columns=[*KEY, "hfq_factor", "factor_effective_date"])
    checked = _join(checked, original, "original_")
    checked["hfq_factor"] = checked.hfq_factor.where(checked.repaired, checked.original_hfq_factor)
    checked["effective_date"] = checked.effective_date.where(checked.repaired, checked.original_factor_effective_date)
    supplied = checked.close.notna() & ~checked.repaired
    if (checked.effective_date.gt(checked.date).any() or checked.effective_date[supplied].isna().any()
            or not checked.hfq_factor[supplied].gt(0).all()):
        raise ValueError("原快照复权生效日或因子无效。")
    return checked, calendar, {"bao_files": files, "factor_files": receipts}
