"""Read-only full-calendar capture and two-feed verification for retrospective V3 research."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from . import price_repair_inputs as ev
from . import v3_native_data as dd
from .runner import _write_table, write_json

KEYS = dd.KEYS
RAW = ["trade_" + p for p in dd.PRICES]
FIELDS = [*dd.PRICES, "volume", "amount"]
SPLIT = pd.Timestamp("2026-11-20")


def inputs(native: dict) -> dict[str, Path]:
    paths = dd._paths(native["as_of"])
    if {k: dd.sha(v) for k, v in paths.items()} != native["market"]["files"]:
        raise ValueError("原生市场证据已更新，请按原版本另建快照。")
    return paths


def slots(roster, days):
    return pd.concat(
        [pd.DataFrame({"date": d, "stock": dd.universe.members(roster, d, d).index}) for d in days],
        ignore_index=True,
    )


def references(paths, stocks, days):
    frames = []
    for suffix in ("", "_tail"):
        frame = dd.market._read_market(paths["reference" + suffix], [*KEYS, *FIELDS], stocks)
        keep = frame.date.isin(days) & (frame.date.gt(SPLIT) if suffix else frame.date.le(SPLIT))
        if "available_at" in frame:
            available = dd.market._local_naive(frame.available_at, day_end_for_date=True)
            keep &= available.lt(frame.date + pd.Timedelta(days=1))
        frames.append(frame.loc[keep, [*KEYS, *FIELDS]])
    return pd.concat(frames, ignore_index=True)


def _reason(rows):
    raw = rows[RAW]
    valid = rows.has_trade_price.eq(1) & np.isfinite(raw).all(axis=1) & raw.gt(0).all(axis=1)
    valid &= rows.volume.gt(0) & np.isfinite(rows.volume)
    valid &= rows.trade_high.ge(raw[["trade_open", "trade_close"]].max(axis=1))
    valid &= rows.trade_low.le(raw[["trade_open", "trade_close"]].min(axis=1))
    prices = np.logical_and.reduce(
        [rows["trade_" + k].sub(rows["ref_" + k]).abs().le(dd.market._PRICE_TOLERANCE) for k in dd.PRICES]
    )
    return np.select(
        [rows.market_status.notna(), rows._merge.eq("left_only"), ~valid, rows.ref_open.isna(), ~prices],
        ["explained", "no_raw", "invalid", "no_ref", "price"],
        default="volume",
    )


def capture(native: dict, db: Path, dest: Path, progress=print):
    """Capture all eligible dates, including the omitted interval, without advancing a daily pointer."""
    db = Path(db).resolve(strict=True)
    identity = {"database": dd.sha(db), "native": native["run_id"], "files": native["market"]["files"]}
    dest.mkdir(parents=True, exist_ok=True)
    receipt = dest / "capture.json"
    if receipt.exists():
        stored = json.loads(receipt.read_text(encoding="utf8"))
        if stored["identity"] != identity or any(dd.sha(dest / k) != v for k, v in stored["files"].items()):
            raise ValueError("采集快照不一致。")
        return stored
    src = inputs(native)
    days = dd.data_update.trading_sessions(src["calendar"])
    days = days[(days >= dd.WARM_START) & (days <= native["as_of"])]
    roster = dd.universe.load_universe(src["roster"], "main_star")
    progress(f"检查 {len(days)} 个交易日的实存证券、成交参考和有效复权")
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("PRAGMA query_only=ON")
        conn.execute("BEGIN")
        bars, bench, status = dd._window(conn, src, roster, days)
        raw = dd.data._read_bars(conn, roster.index.tolist(), str(days[0].date()), str(days[-1].date()))
    base = slots(roster, days)
    flags = base.merge(bars[KEYS + ["has_trade_price"]], on=KEYS, how="left", validate="one_to_one")
    bad = flags.loc[~flags.has_trade_price.eq(True), KEYS].merge(
        status[KEYS + ["market_status"]], on=KEYS, how="left", validate="one_to_one"
    )
    bad = bad.merge(raw, on=KEYS, how="left", validate="one_to_one", indicator=True)
    del raw
    ref = references(src, roster.index, days)
    bad = bad.join(ref.set_index(KEYS).add_prefix("ref_"), on=KEYS, validate="one_to_one")
    bad["reason"] = _reason(bad)
    missing = bad[~bad.reason.eq("explained")].copy()
    result = {
        "identity": identity,
        "first": str(days[0].date()),
        "last": str(days[-1].date()),
        "sessions": len(days),
        "expected": len(base),
        "original_issues": len(missing),
        "stocks": missing.stock.nunique(),
        "reasons": missing.reason.value_counts().to_dict(),
        "files": {},
    }
    for name, table in (
        ("market", bars),
        ("benchmark", bench),
        ("status", status),
        ("roster", roster.reset_index()),
        ("disputes", missing),
        ("gaps", missing[KEYS + ["reason"]]),
    ):
        file = dest / (name + ".parquet")
        _write_table(file, table.reset_index(drop=True))
        result["files"][file.name] = dd.sha(file)
    if inputs(native) != src or dd.sha(db) != identity["database"]:
        raise ValueError("快照期间输入发生变化。")
    write_json(receipt, result)
    return result


def read_quotes(folder: Path):
    receipt = folder / "manifest.json"
    meta = json.loads(receipt.read_text(encoding="utf-8"))
    if (
        meta["source"] != ev.PROVIDER
        or meta["adjustflag"] != 3
        or meta["units"] != {"volume": "shares", "amount": "CNY"}
    ):
        raise ValueError("独立来源、复权标记或成交单位不符。")
    tables = []
    for key in ("quotes.parquet", "status.parquet"):
        table = pd.read_parquet(folder / key)
        if (
            dd.sha(folder / key) != meta["sha256"][key]
            or not table.source.eq(ev.PROVIDER).all()
            or table.duplicated(KEYS).any()
            or table[KEYS].isna().any(axis=None)
        ):
            raise ValueError(f"{key} 发生并发变化或存在重复、无效的独立证据。")
        tables.append(table)
    if not tables[1].tradestatus.eq(0).all() or not tables[0][KEYS].merge(tables[1][KEYS], on=KEYS).empty:
        raise ValueError("非交易证据不一致。")
    return meta, *tables


def reconcile(issues, quotes, stopped, events):
    """Price approval requires two original feeds. Never infer a suspension merely from absent quotes."""
    if (
        not quotes.source.isin([ev.PROVIDER, "Tencent.newfqkline.day"]).all()
        or not stopped.source.eq(ev.PROVIDER).all()
    ):
        raise ValueError("缺少独立证据来源。")
    x = issues.merge(
        quotes[KEYS + FIELDS + ["source"]].rename(
            columns={k: "independent_" + k for k in FIELDS + ["source"]}
        ),
        on=KEYS,
        how="left",
        validate="one_to_one",
    ).merge(stopped[KEYS + ["tradestatus"]], on=KEYS, how="left", validate="one_to_one")
    if ((x.tradestatus.eq(0)) & (x.independent_close.notna() | x.ref_close.gt(0))).any():
        raise ValueError("停牌与已知成交证据冲突。")
    rounded = x.independent_source.eq("Tencent.newfqkline.day")
    lots = rounded & ~x.stock.str.fullmatch(r"68[89]\d{3}\.SH")
    x["volume_tolerance"] = np.where(lots, 50, 0)
    x["amount_tolerance"] = np.where(rounded, 50.0, 0.500001)
    match = x.ref_volume.gt(0) & x.independent_volume.gt(0) & x.ref_amount.gt(0) & x.independent_amount.gt(0)
    match &= x.ref_volume.sub(x.independent_volume).abs().le(x.volume_tolerance)
    match &= x.ref_amount.sub(x.independent_amount).abs().le(x.amount_tolerance)
    match &= ~rounded | x.independent_amount.mod(100).eq(0)
    match &= ~lots | x.independent_volume.mod(100).eq(0)
    match &= np.isfinite(x[["ref_" + k for k in FIELDS]]).all(axis=1)
    for k in dd.PRICES:
        match &= x["ref_" + k].eq(x["independent_" + k]) & x["ref_" + k].gt(0)
    match &= x.ref_low.le(x[["ref_open", "ref_close"]].min(axis=1)) & x.ref_high.ge(
        x[["ref_open", "ref_close"]].max(axis=1)
    )
    x["resolution"] = np.select(
        [x.tradestatus.eq(0), match, x.independent_close.notna()],
        ["suspended", "confirmed", "conflict"],
        default="unavailable",
    )
    x["date"] = x.date.astype("datetime64[us]")
    f = events.copy()
    f["effective_date"] = f.effective_date.astype("datetime64[us]")
    x = pd.merge_asof(
        x.sort_values("date"),
        f.sort_values("effective_date"),
        by="stock",
        left_on="date",
        right_on="effective_date",
        direction="backward",
    )
    ok = (
        x.resolution.eq("confirmed")
        & x.effective_date.le(x.date)
        & x.hfq_factor.gt(0)
        & np.isfinite(x.hfq_factor)
    )
    # The archive is bounded. A late corporate action cannot be ruled out beyond its end.
    x["hfq_factor"] = x.hfq_factor.where(ok & x.date.le(SPLIT))
    return x


def apply_repairs(bars, status, ledger):
    """Return derived history only. Keep original point-in-time classifications and all existing valid prices."""
    repaired = ledger[ledger.resolution.eq("confirmed")].set_index(KEYS)
    idx = pd.MultiIndex.from_frame(bars[KEYS])
    if not idx.is_unique or not repaired.index.is_unique or not repaired.index.isin(idx).all():
        raise ValueError("修复价格与原证券生命周期不一致。")
    mask = idx.isin(repaired.index)
    v = repaired.reindex(idx[mask])
    if bars.loc[mask, "has_trade_price"].any() or bars.loc[mask, "market_status"].notna().any():
        raise ValueError("拒绝覆盖已核验价格或非交易日。")
    bars = bars.copy()
    for k in dd.PRICES:
        bars.loc[mask, "trade_" + k] = v["ref_" + k].to_numpy()
        bars.loc[mask, k] = (v["ref_" + k] * v.hfq_factor).to_numpy()
    bars.loc[mask, "volume"] = v.ref_volume.to_numpy()
    bars.loc[mask, "amount"] = v.ref_amount.to_numpy()
    bars.loc[mask, "feature_volume"] = v.ref_volume.where(v.hfq_factor.notna()).to_numpy()
    bars.loc[mask, ["reference_verified", "has_trade_price", "amount_from_reference"]] = True
    bars.loc[mask, "normalized_volume_units"] = False
    bars.loc[mask, "adjusted_verified"] = v.hfq_factor.notna().to_numpy()
    bars["history_repaired"] = mask
    bars["history_source"] = pd.Series(index=bars.index, dtype="str")
    bars.loc[mask, "history_source"] = v.independent_source.to_numpy()
    extra = ledger.loc[
        ledger.resolution.isin(["suspended", "delisted"]),
        KEYS + ["resolution", "status_source", "status_url"],
    ].rename(columns={"resolution": "market_status", "status_source": "source", "status_url": "source_url"})
    status = pd.concat([status, extra], ignore_index=True).sort_values(KEYS, ignore_index=True)
    if status.duplicated(KEYS).any():
        raise ValueError("存在重复非交易证据。")
    halted = idx.isin(pd.MultiIndex.from_frame(extra[KEYS]))
    if bars.loc[halted, "has_trade_price"].any():
        raise ValueError("非交易证据和成交发生冲突。")
    state = extra.set_index(KEYS).market_status.reindex(idx[halted])
    bars.loc[halted, "suspended"] = state.eq("suspended").to_numpy()
    bars.loc[halted, "market_status"] = state.to_numpy()
    bars["signal_eligible"] = (
        bars.has_trade_price
        & bars.adjusted_verified
        & bars.market_status.isna()
        & bars.amount.gt(0)
        & bars.industry.ne("unknown")
        & bars.industry.notna()
        & (bars.date - bars.list_date).dt.days.ge(60)
    )
    bars["prev_trade_close"] = bars.trade_close.where(bars.has_trade_price).groupby(bars.stock).shift()
    bars["fold"] = np.select(
        [bars.date.lt(dd.DEV_START), bars.date.lt(dd.VALID_START), bars.date.le(dd.DEV_END)],
        ["warmup", "oos_1", "oos_2"],
        default="live",
    )
    return bars, status


def _coverage(bars, status, roster, days):
    audit = (
        slots(roster, days)
        .merge(
            bars[
                KEYS
                + ["has_trade_price", "adjusted_verified", "signal_eligible", "history_repaired", "industry"]
            ],
            how="left",
            on=KEYS,
            validate="one_to_one",
        )
        .merge(status[KEYS + ["market_status"]], how="left", on=KEYS, validate="one_to_one")
    )
    trade = audit.has_trade_price.eq(True)
    stopped = audit.market_status.notna()
    if (trade & stopped).any():
        raise ValueError("行情与非交易状态冲突。")
    flags = pd.DataFrame(
        {
            "expected": 1,
            "verified": trade,
            "explained": stopped,
            "missing": ~(trade | stopped),
            "repaired": audit.history_repaired.eq(True),
            "eligible": audit.signal_eligible.eq(True),
            "no_factor": trade & ~audit.adjusted_verified.eq(True),
            "no_industry": trade & (audit.industry.isna() | audit.industry.eq("unknown")),
        }
    )
    per_day = flags.groupby(audit.date).sum().astype(int)
    if not per_day.index.equals(days) or per_day.eligible.min() <= 0:
        raise ValueError("交易日覆盖不完整。")
    return per_day.reset_index(), pd.concat([audit[KEYS], flags], axis=1).loc[
        flags.missing | flags.no_factor | flags.no_industry
    ].reset_index(drop=True)


def assemble(capture_dir: Path, quotes_dir: Path, dest: Path):
    """Build full history, a per-key decision log and daily coverage in a new research directory."""
    manifest = json.loads((capture_dir / "capture.json").read_text(encoding="utf8"))
    if any(dd.sha(capture_dir / k) != v for k, v in manifest["files"].items()):
        raise ValueError("底层快照摘要不符。")
    meta, quotes, stopped = read_quotes(quotes_dir)
    if meta["gaps_sha256"] != manifest["files"]["gaps.parquet"]:
        raise ValueError("独立报价未绑定当前采集缺口。")
    events, hashes = ev.factors(dd.ARCHIVE / "hfq-market")
    supplements = {}
    root = capture_dir.parent
    other = _extra(root, "prices", "quotes.parquet", supplements)
    if other is not None:
        if (
            supplements["prices"]["disputes_sha256"] != manifest["files"]["disputes.parquet"]
            or supplements["prices"]["missing_sha256"] != meta["sha256"]["missing.parquet"]
        ):
            raise ValueError("补充报价与当前待核清单不符。")
        if (
            not other.source.eq("Tencent.newfqkline.day").all()
            or not other.source_sha256.str.fullmatch("[0-9a-f]{64}", na=False).all()
        ):
            raise ValueError("腾讯未复权原始回执身份不符。")
        quotes = pd.concat([quotes, other[quotes.columns]], ignore_index=True)
    ledger = reconcile(pd.read_parquet(capture_dir / "disputes.parquet"), quotes, stopped, events)
    ledger["status_source"] = ev.PROVIDER
    ledger["status_url"] = "https://www.baostock.com/"
    extra = _extra(root, "nontrading", "status.parquet", supplements)
    if extra is not None:
        if supplements["nontrading"]["inputs"] != {
            "quotes/missing.parquet": meta["sha256"]["missing.parquet"],
            "prices/quotes.parquet": supplements["prices"]["files"]["quotes.parquet"],
            "capture/disputes.parquet": manifest["files"]["disputes.parquet"],
        }:
            raise ValueError("非交易证明与价格证据清单不一致。")
        ledger = attach_status(ledger, extra)
    bars, status = apply_repairs(
        pd.read_parquet(capture_dir / "market.parquet"),
        pd.read_parquet(capture_dir / "status.parquet"),
        ledger,
    )
    from . import v3_history_preclose

    bars = v3_history_preclose.apply(bars, manifest)
    supplemental = _extra(root, "supplemental", "factors.parquet", supplements)
    if supplemental is not None:
        if supplements["supplemental"]["capture"] != manifest["files"]["market.parquet"]:
            raise ValueError("复权数据与本次原价快照不符。")
        apply_factors(bars, supplemental)
    bench = pd.read_parquet(capture_dir / "benchmark.parquet")
    roster = pd.read_parquet(capture_dir / "roster.parquet").set_index("stock")
    daily, unknown = _coverage(bars, status, roster, pd.DatetimeIndex(bench.date))
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "market.json").exists():
        raise FileExistsError("已生成的行情版本不可覆盖。")
    files = {}
    for name, tab in (
        ("ledger", ledger),
        ("market", bars),
        ("status", status),
        ("benchmark", bench),
        ("coverage", daily),
        ("unresolved", unknown),
    ):
        path = dest / (name + ".parquet")
        _write_table(path, tab)
        files[path.name] = dd.sha(path)
    write_json(dest / "acquisition.json", meta)
    write_json(dest / "supplemental.json", supplements)
    files["supplemental.json"] = dd.sha(dest / "supplemental.json")
    files["acquisition.json"] = dd.sha(dest / "acquisition.json")
    counts = {
        k: ledger.loc[ledger.date.ge(first), "resolution"].value_counts().to_dict()
        for k, first in (("all", dd.WARM_START), ("history", pd.Timestamp(dd.DEV_END) + pd.Timedelta(days=1)))
    }
    result = {
        "capture": manifest,
        "quotes": meta["sha256"],
        "factor_hashes": hashes,
        "files": files,
        "resolution": counts,
        "sources": ledger.loc[ledger.resolution.eq("confirmed"), "independent_source"]
        .value_counts()
        .to_dict(),
        "extra_factors": len(supplemental) if supplemental is not None else 0,
        "repaired_preclose": int((bars.history_repaired & bars.provider_preclose.notna()).sum()),
        "totals": daily.drop(columns="date").sum().to_dict(),
        "after_validation": daily.loc[daily.date.gt(dd.DEV_END) & daily.date.lt(dd.LIVE_START)]
        .drop(columns="date")
        .sum()
        .to_dict(),
    }
    write_json(dest / "market.json", result)
    return result


def _extra(root: Path, name: str, key: str, receipts):
    folder = root / name
    path = folder / "receipt.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf8"))
    frame = pd.read_parquet(folder / key)
    if (
        dd.sha(folder / key) != record["files"][key]
        or frame.duplicated(KEYS).any()
        or frame[KEYS].isna().any(axis=None)
    ):
        raise ValueError(f"{name} 证据摘要或唯一性检查未通过。")
    receipts[name] = record
    return frame


def attach_status(ledger, extra):
    """Admit explicit, source-linked nontrading facts only for unexplained nontrading rows."""
    if (
        not extra.market_status.isin(["suspended", "delisted"]).all()
        or extra.source.isna().any()
        or not extra.source_url.str.match(r"^https?://", na=False).all()
        or extra.duplicated(KEYS).any()
    ):
        raise ValueError("停复牌来源、日期或状态无效。")
    evidence = extra.set_index(KEYS)
    idx = pd.MultiIndex.from_frame(ledger[KEYS])
    mask = idx.isin(evidence.index)
    if (
        mask.sum() != len(extra)
        or ledger.loc[mask, "ref_close"].gt(0).any()
        or not ledger.loc[mask, "resolution"].eq("unavailable").all()
    ):
        raise ValueError("停牌与成交、已有状态或存续期冲突。")
    enriched = ledger.copy()
    vals = evidence.reindex(idx[mask])
    for field, name in (
        ("market_status", "resolution"),
        ("source", "status_source"),
        ("source_url", "status_url"),
    ):
        enriched.loc[mask, name] = vals[field].to_numpy()
    return enriched


def apply_factors(bars, proof):
    """Restore only non-disputed effective factors after matching raw prices, units and turnover."""
    idx = pd.MultiIndex.from_frame(bars[KEYS])
    points = proof.set_index(KEYS)
    mask = idx.isin(points.index)
    if (
        not idx.is_unique
        or not points.index.is_unique
        or mask.sum() != len(proof)
        or not proof.factor_effective_date.le(proof.date).all()
        or not proof.hfq_factor.gt(0).all()
        or not np.isfinite(proof.hfq_factor).all()
        or not proof.source_sha256.str.fullmatch("[a-f0-9]{64}", na=False).all()
    ):
        raise ValueError("复权因子缺少对应原行情、来源或生效日。")
    values = points.reindex(idx[mask])
    before = bars.loc[mask]
    fields = [*RAW, "volume", "amount"]
    if (
        before.adjusted_verified.any()
        or not before.has_trade_price.all()
        or not before.reference_verified.all()
        or not np.allclose(before[fields], values[fields], atol=1e-8, rtol=0)
        or not np.allclose(
            values[dd.PRICES], values[RAW].to_numpy() * values.hfq_factor.to_numpy()[:, None], rtol=1e-9
        )
    ):
        raise ValueError("复权与已确认原始行情不一致。")
    bars.loc[mask, dd.PRICES] = values[dd.PRICES].to_numpy()
    bars.loc[mask, "feature_volume"] = values.volume.to_numpy()
    bars.loc[mask, "adjusted_verified"] = True
    bars.loc[mask, "signal_eligible"] = (
        before.industry.notna()
        & before.industry.ne("unknown")
        & before.market_status.isna()
        & before.amount.gt(0)
        & (before.date - before.list_date).dt.days.ge(60)
    )
