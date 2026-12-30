"""Point-in-time continuation of a frozen hybrid model on newer local sessions."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, replace
from hashlib import sha256
import os
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from pyarrow.parquet import read_schema

from my_strategy.core.paths import DATA_ROOT
from my_strategy.core.run_context import stable_hash
from my_strategy.data_manager.external_market import training_benchmark_timing
from my_strategy.latent_quant import models
from my_strategy.latent_quant.data import (
    BASE_FEATURES, EXTRA_FEATURES, _RAW_DIR, _TRADE_PRICES, _UPDATE, _match_execution_reference, _status_evidence, _stock_features,
)

from my_strategy.storage.db_paths import raw_db_path

from .data import (_attach_labels, _load_benchmark, _read_bars, attach_point_in_time_classifications,
                   load_classification_history)
from .expert_config import _ARCHIVE, _raw_sha
from .runner import write_json
from .tail_adjustment import STATUS_FILE, _digest, active_tail_evidence
from .universe import restrict_bars


BENCHMARK = _RAW_DIR / "external_market" / "csi300.parquet"
TAIL_HFQ = _UPDATE / "hfq-tail" / "verified_tail_hfq.parquet"
TAIL_REFERENCE = _UPDATE / "hfq-tail" / "tail_execution_reference.parquet"
KEYS = ["date", "stock"]

# 这些文件的哈希漂移不直接拒绝续算：归档的 KNN 原始分位数和混合分数都会用当前代码
# 逐值重算核对，复现不了同样拒绝，所以漂移只能在数值完全一致时被放过。
DISCLOSED_DRIFT = {"knn_backend.py", "expert_hybrid_study.py", "expert_tail_replay.py"}
RECONCILED_RESEARCH_SOURCES = {
    # V3 dispatch guard with the same Studio overseas archive alias as v2.
    # This exact source differs from the reviewed e46fe3d7 version only in OVERSEAS_ID.
    (
        "326e56692cfd5818d842b9333deb8dcc22171c38aa5c0f229a7f31bd2834903b",
        "aed633e8d85a153d1e4451e3fc70273d1abe468fe2e628296b364209c9b2e1c8",
    ),
    # Studio changes only the default overseas archive alias. Quantile checks still apply.
    (
        "326e56692cfd5818d842b9333deb8dcc22171c38aa5c0f229a7f31bd2834903b",
        "9a7dd357abfdb071340cec5d530ac7d2aa77ef8d82ee8a7d0d9178d6a03644d5",
    ),
    # The V3 entry guard changes only CLI dispatch. Verify all archived quantiles as before.
    (
        "326e56692cfd5818d842b9333deb8dcc22171c38aa5c0f229a7f31bd2834903b",
        "e46fe3d771583bedf3e70c61f10a44c38972cc428e17caff9c7559780f2d8ae3",
    ),
    # Versioned training snapshots only alter freeze routing. Frozen tail
    # inference must still reproduce every archived multimodal quantile.
    (
        "326e56692cfd5818d842b9333deb8dcc22171c38aa5c0f229a7f31bd2834903b",
        "8b75c42c5d4253b8a0a0c94b3ae5f694a3797c0b7edab047c343903da5aad534",
    ),
    (
        "326e56692cfd5818d842b9333deb8dcc22171c38aa5c0f229a7f31bd2834903b",
        "f27f839be95b544c44aafef45df555fef417bebb242736e4c91e55eb03712664",
    ),
    # Editable full-pool windows leave the incumbent's unbounded archived inputs unchanged.
    (
        "326e56692cfd5818d842b9333deb8dcc22171c38aa5c0f229a7f31bd2834903b",
        "50cc1576f3dd53efc4c22a3f17ba152a04b8cccb7271208b3aed6d064512f6e1",
    ),
    # SuperTrend adds a training-only mask. Reconcile all archived multimodal quantiles.
    (
        "326e56692cfd5818d842b9333deb8dcc22171c38aa5c0f229a7f31bd2834903b",
        "6308d11f762490bae90ba44783309a8acca231a16bf4e8a4d81f09dfe1a21e8b",
    ),
}
# Optional signal history and neighbor evidence leave the default frozen KNN path intact.
# _forecast_tail still requires every archived raw KNN quantile to match.
RECONCILED_KNN_SOURCES = {
    (
        "692283c43267435dd008436a40d557c1472ed8ac4cec556aa17bb00f5952e14b",
        "ca131d0e83ee4de76fb3141937a58193cfa77355006c4ce32e4c9ca428307613",
    ),
}


def input_revision(*, physical_revision: bool = True) -> dict:
    from .latent_api import _calendar_path

    raw = raw_db_path().resolve()
    revision = {"raw_db": {"path": str(raw)}}
    if physical_revision:
        for name, path in (("db", raw), ("wal", raw.with_name(raw.name + "-wal"))):
            try:
                stamp = path.stat()
            except FileNotFoundError:
                revision["raw_db"][name] = None
            else:
                revision["raw_db"][name] = {"size": stamp.st_size, "mtime_ns": stamp.st_mtime_ns}
    adjusted, reference, status = _tail_evidence_paths()
    for name, path in {
        "benchmark": BENCHMARK, "calendar": _calendar_path(), "hfq": adjusted, "execution_reference": reference,
        "versioned_status": status, "tail_manifest": adjusted.parent / "manifest.json",
        **{name: _ARCHIVE[name] for name in ("roster", "classification", "status_roster", "status_updates", "status_star")},
    }.items():
        revision[name] = {"path": str(path.resolve()), "sha256": _digest(path)} if path and path.is_file() else None
    return revision


def _window_digest(name: str, path: Path, first: str, end: str) -> str:
    """Hash only benchmark rows or verified calendar dates consumed in this window."""
    if name == "calendar":
        from .data_update import trading_sessions

        dates = trading_sessions(path)
        return stable_hash(dates[(dates >= first) & (dates <= end)].strftime("%Y-%m-%d").tolist())
    frame = pd.read_parquet(path)
    days = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    columns = ["date", "open", "high", "low", "close", "available_at", "updated_at", "source"]
    rows = frame.loc[days.between(first, end)].reindex(columns=columns).copy()
    rows["date"] = days.loc[rows.index].dt.strftime("%Y-%m-%d")
    return _raw_sha(rows.sort_values(columns, kind="stable", na_position="first"))


def scoped_revision(inputs, pinned: dict | None) -> dict | None:
    """Pin the non-database inputs needed to continue an explicitly requested stock replay."""
    end = inputs.identity["end"]
    if not inputs.versions or end <= inputs.versions[-1].end:
        return None
    if pinned and pinned.get("schema") == "single_stock_tail_v1":
        return pinned
    dates = pd.read_parquet(inputs.files["benchmark.parquet"], columns=["date"])["date"]
    first = (pd.Timestamp(dates.max()) + pd.Timedelta(days=1)).date().isoformat()
    if first > end:
        return None
    revision = input_revision(physical_revision=False)
    revision["schema"] = "single_stock_tail_v1"
    for name, through in (("benchmark", end), ("calendar", (pd.Timestamp(end) + pd.Timedelta(days=14)).date().isoformat())):
        if revision.get(name) is None:
            raise ValueError(f"回放尾段缺少 {name} 证据。")
        path = Path(revision[name]["path"])
        revision[name] = {"path": str(path), "scope": {"start": first, "end": through},
                          "sha256": _window_digest(name, path, first, through)}
    return revision


def bind_scoped_bars(inputs, timeline, roster: pd.DataFrame, revision: dict, paths: dict[str, Path]):
    """Bind one consistent database read to the actual tail dates and reuse it for execution."""
    cutoff = pd.Timestamp(pd.read_parquet(inputs.files["panel.parquet"], columns=["date"])["date"].max())
    last = inputs.versions[-1]
    continued = timeline.sessions[timeline.sessions > pd.Timestamp(last.end)]
    if not len(continued):
        return inputs
    days = timeline.benchmark.index[(timeline.benchmark.index > cutoff) & (timeline.benchmark.index <= continued[-1])]
    if not len(days):
        return inputs
    bars = _read_tail_bars(inputs, roster, days, raw_path=paths["raw_db"])
    material = {"dates": days.strftime("%Y-%m-%d").tolist(), "sha256": _tail_raw_sha(bars)}
    if revision.get("raw_slice") is not None and revision["raw_slice"] != material:
        raise ValueError("本次回放区间内的冻结股票池原价量已更新，请重新提交。")
    resolved = {**revision, "raw_slice": material}
    _pinned_market_paths(resolved)
    return replace(inputs, identity={**inputs.identity, "local_tail_inputs": resolved}, tail_bars=bars)


def _tail_evidence_paths() -> tuple[Path, Path, Path | None]:
    active = active_tail_evidence(TAIL_HFQ.parent)
    if active is None:
        return TAIL_HFQ, TAIL_REFERENCE, None
    status = active / STATUS_FILE
    return active / TAIL_HFQ.name, active / TAIL_REFERENCE.name, status if status.is_file() else None


def _warehouse_days(first: str, end: str, *, raw_path: Path | None = None) -> pd.DatetimeIndex:
    with closing(sqlite3.connect((raw_path or raw_db_path()).resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        rows = pd.read_sql_query(
            """SELECT DISTINCT date FROM stock_daily_normalized
               WHERE date > ? AND date <= ? AND has_trade_price = 1 AND open > 0 AND volume > 0 ORDER BY date""",
            connection, params=(first, end), parse_dates=["date"],
        )["date"]
    return pd.DatetimeIndex(rows)


def extend_benchmark(inputs, end: str, benchmark: pd.DataFrame, *, source_paths: dict[str, Path] | None = None) -> pd.DataFrame:
    """Append only published local CSI 300 bars; never synthesize missing sessions."""
    from .data_update import trading_sessions

    if not len(benchmark) or end <= str(benchmark.index[-1].date()):
        return benchmark
    calendar = trading_sessions(source_paths["calendar"] if source_paths is not None else None)
    end_day = pd.Timestamp(end)
    if not len(calendar) or end_day > calendar[-1]:
        raise ValueError(f"已验证交易日历未覆盖回测末日 {end}。")
    required = calendar[(calendar > benchmark.index[-1]) & (calendar <= end_day)]
    if not len(required):
        return benchmark
    source_path = source_paths["benchmark"] if source_paths is not None else BENCHMARK
    if not source_path.is_file():
        raise ValueError(f"实际回测需要覆盖到 {end}，但本地缺少新增日期的沪深300基准行情。")
    source = pd.read_parquet(source_path)
    timing = training_benchmark_timing(source)
    availability = pd.to_datetime(source.get("available_at", pd.Series(pd.NaT, index=source.index)),
                                  format="mixed", utc=True, errors="coerce")
    zoned = source.get("available_at", pd.Series("", index=source.index)).astype(str).str.contains(
        r"(?:Z|[+-]\d{2}:?\d{2})$",
    )
    prices = source.reindex(columns=["open", "high", "low", "close"]).apply(pd.to_numeric, errors="coerce")
    valid = (zoned & availability.eq(timing["published"]) & timing["updated"].ge(timing["published"])
             & timing["updated"].le(pd.Timestamp.now(tz="UTC"))
             & np.isfinite(prices).all(axis=1) & prices.gt(0).all(axis=1)
             & prices["low"].le(prices[["open", "close"]].min(axis=1))
             & prices["high"].ge(prices[["open", "close"]].max(axis=1)))
    raw_days = _warehouse_days(
        str(benchmark.index[-1].date()), end, raw_path=source_paths["raw_db"] if source_paths is not None else None,
    )
    present = pd.DatetimeIndex(timing["date"])
    verified = pd.DatetimeIndex(timing.loc[valid & ~timing["date"].duplicated(keep=False), "date"])
    blockers = []
    for day in required:
        label = f"{day.date()}"
        if day not in raw_days:
            blockers.append(f"{label} 缺少股票原价量")
        if day not in verified:
            reason = "缺少沪深300基准" if day not in present else "沪深300收盘价格、可用时点或收盘后抓取证据无效"
            blockers.append(f"{label} {reason}")
    if blockers:
        raise ValueError("尾段交易日证据缺失，不能缩短实际回测区间：" + "；".join(blockers))
    external = _load_benchmark(source_path).loc[required, ["open", "close"]]
    combined = pd.concat([benchmark, external])
    if "daily_return" in combined.columns:
        combined["daily_return"] = combined["close"].pct_change(fill_method=None)
    return combined


def _read_tail_bars(inputs, roster: pd.DataFrame, days: pd.DatetimeIndex, *, raw_path: Path | None = None) -> pd.DataFrame:
    with closing(sqlite3.connect((raw_path or raw_db_path()).resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("BEGIN")
        return _read_bars(connection, roster.index.tolist(), str(days[0].date()), str(days[-1].date()))


def _breadth(history: pd.DataFrame, tail: pd.DataFrame, calendar: pd.DatetimeIndex, stocks: pd.Index) -> pd.Series:
    prices = pd.concat([history[["date", "stock", "close"]], tail[["date", "stock", "close"]]], ignore_index=True)
    matrix = prices.drop_duplicates(KEYS, keep="last").pivot(index="date", columns="stock", values="close")
    matrix = matrix.reindex(index=calendar, columns=stocks)
    previous = matrix.shift()
    valid = matrix.notna() & previous.notna() & matrix.gt(0) & previous.gt(0)
    rising = matrix.gt(previous) & valid
    return rising.sum(axis=1).div(valid.sum(axis=1).replace(0, np.nan))


def _apply_tail_verification(
    raw: pd.DataFrame, new_days: pd.DatetimeIndex, *, source_paths: dict[str, Path] | None = None,
) -> pd.DataFrame:
    if source_paths is None:
        adjusted_path, reference_path, _ = _tail_evidence_paths()
    else:
        adjusted_path, reference_path = source_paths["hfq"], source_paths["execution_reference"]
    absent = [name for name, path in (("HFQ", adjusted_path), ("KLC", reference_path)) if not path.is_file()]
    if absent:
        raise ValueError(f"{new_days[0].date()} 至 {new_days[-1].date()} 缺少尾段证据文件 {'、'.join(absent)}。")
    adjusted = pd.read_parquet(adjusted_path)
    adjusted["date"] = pd.to_datetime(adjusted["date"], errors="raise")
    adjusted = adjusted.loc[adjusted["date"].isin(new_days) & adjusted["stock"].isin(raw["stock"])]
    if adjusted.duplicated(KEYS).any():
        raise ValueError("尾段复权证据包含重复股票日。")
    effective = pd.to_datetime(adjusted["factor_effective_date"], errors="raise")
    factor = pd.to_numeric(adjusted["hfq_factor"], errors="coerce")
    invalid = effective.isna() | effective.gt(adjusted["date"]) | ~np.isfinite(factor) | factor.le(0)
    if invalid.any():
        day, stock = adjusted.loc[invalid, KEYS].iloc[0]
        raise ValueError(f"{day.date()} {stock} 尾段复权证据包含未来生效或无效因子。")
    raw = _match_execution_reference(raw, reference_path, raw["stock"].unique().tolist())
    columns = ["hfq_factor", "factor_effective_date", *_PRICE_COLUMNS]
    raw = raw.join(adjusted.set_index(KEYS)[columns].rename(columns={
        name: f"verified_{name}" for name in columns
    }), on=KEYS)
    hfq = raw["verified_hfq_factor"].notna()
    for name in _PRICE_COLUMNS:
        expected = raw[f"trade_{name}"] * raw["verified_hfq_factor"]
        hfq &= np.isclose(raw[f"verified_{name}"], expected, rtol=1e-9)
    raw["hfq_verified"] = hfq
    raw["factor_changed"] = pd.to_datetime(raw["verified_factor_effective_date"], errors="coerce").isin(new_days)
    for name in _PRICE_COLUMNS:
        raw[name] = raw[f"verified_{name}"].where(hfq & raw["reference_verified"])
    return raw.drop(columns=[f"verified_{name}" for name in columns])


def _verified_tail_raw(raw, roster, new_days, *, source_paths=None) -> pd.DataFrame:
    raw = restrict_bars(raw.loc[raw["date"].isin(new_days)].copy(), roster)
    for column in (*_TRADE_PRICES, "volume", "amount", "turnover"):
        values = pd.to_numeric(raw[column], errors="coerce")
        raw[column] = values.where(np.isfinite(values) & values.gt(0))
    prices = raw[list(_TRADE_PRICES)]
    raw["raw_trade_verified"] = (
        raw["has_trade_price"].eq(1) & raw["volume"].notna() & prices.notna().all(axis=1)
        & prices["trade_low"].le(prices[["trade_open", "trade_close"]].min(axis=1))
        & prices["trade_high"].ge(prices[["trade_open", "trade_close"]].max(axis=1))
    )
    raw["has_trade_price"] = raw["raw_trade_verified"]
    return _apply_tail_verification(raw, new_days, source_paths=source_paths)


def _tail_status(roster, new_days, *, source_paths=None) -> pd.DataFrame:
    status_keys = ("status_roster", "status_updates", "status_star")
    if source_paths is None:
        paths = [_ARCHIVE[key] for key in status_keys]
        _, _, tail_status = _tail_evidence_paths()
    else:
        paths = [source_paths[key] for key in status_keys if key in source_paths]
        tail_status = source_paths.get("versioned_status")
    if tail_status is not None:
        paths.append(tail_status)
    return _status_evidence(paths, roster.index.tolist(), new_days)


def _tail_classifications(*, source_paths=None):
    path = source_paths["classification"] if source_paths is not None else _ARCHIVE["classification"]
    history = load_classification_history(path) if path.is_file() else None
    return history.assign(board="") if history is not None else None


def _tail_coverage(raw, roster, days, status, classified) -> dict:
    daily = {}
    for day in days:
        rows = raw.loc[raw["date"].eq(day)].set_index("stock")
        active = roster.index[roster["list_date"].le(day) & (roster["delist_date"].isna() | roster["delist_date"].gt(day))]
        daily_status = status.loc[status["date"].eq(day)]
        suspended = daily_status.loc[daily_status["market_status"].eq("suspended"), "stock"]
        delisted = daily_status.loc[daily_status["market_status"].eq("delisted"), "stock"]
        nontrading = pd.Index(suspended).union(pd.Index(delisted))
        traded = rows.index[rows["raw_trade_verified"]]
        referenced = rows.index[rows["reference_verified"]]
        adjusted = rows.index[rows["reference_verified"] & rows["hfq_verified"]]
        known_class = classified.loc[
            classified["date"].eq(day) & ~classified["industry"].fillna("").isin(("", "unknown")), "stock",
        ]
        if len(traded.intersection(nontrading)):
            raise ValueError(f"{day.date()} 交易状态证据与有效成交行情冲突。")
        if not len(adjusted):
            raise ValueError(f"{day.date()} 无同时通过原价量、KLC 与 HFQ 验证的股票。")
        daily[str(day.date())] = {
            "roster_stocks": len(active), "raw_traded": len(traded), "klc_verified": len(referenced),
            "hfq_and_klc_verified": len(adjusted), "industry_evidence": len(active.intersection(known_class)),
            "klc_preclose": int(rows["provider_preclose"].notna().sum()),
            "suspended": sorted(suspended),
            "delisted": sorted(delisted),
            "missing_raw_or_status": sorted(active.difference(traded).difference(nontrading)),
            "missing_execution_reference": sorted(traded.difference(referenced)),
            "missing_hfq": sorted(referenced.difference(adjusted)),
            "missing_industry": sorted(active.difference(known_class)),
        }
    return daily


def _preflight_prices(raw, roster, days, *, source_paths=None):
    raw = _verified_tail_raw(raw, roster, days, source_paths=source_paths)
    status = _tail_status(roster, days, source_paths=source_paths)
    classifications = _tail_classifications(source_paths=source_paths)
    keys = pd.MultiIndex.from_product([days, roster.index], names=KEYS).to_frame(index=False)
    keys["exchange"] = keys["stock"].map(roster["exchange"])
    classified = attach_point_in_time_classifications(keys, classifications, board_reference=roster["board"])
    coverage = _tail_coverage(raw, roster, days, status, classified)
    return raw, status, classifications, coverage


def preflight_tail_inputs(inputs, end: str) -> dict:
    """Verify tail evidence without fitting, generating predictions, or simulating trades."""
    benchmark = pd.read_parquet(inputs.files["benchmark.parquet"])
    if "date" in benchmark.columns:
        benchmark = benchmark.set_index("date")
    benchmark.index = pd.DatetimeIndex(benchmark.index)
    archive_days = pd.read_parquet(inputs.files["panel.parquet"], columns=["date"])
    cutoff = pd.to_datetime(archive_days["date"]).max()
    calendar = extend_benchmark(inputs, end, benchmark).index
    days = calendar[(calendar > cutoff) & (calendar <= pd.Timestamp(end))]
    roster = pd.read_parquet(inputs.files["roster.parquet"])
    roster = roster.set_index("stock") if "stock" in roster else roster
    raw = _read_tail_bars(inputs, roster, days) if len(days) else None
    daily = _preflight_prices(raw, roster, days)[-1] if raw is not None else {}
    return {
        "archive_cutoff": str(cutoff.date()), "requested_end": end, "daily": daily,
        "input_revision": input_revision(),
        "raw_bars_sha256": _tail_raw_sha(raw) if raw is not None else None,
    }


def _tail_raw_sha(raw: pd.DataFrame) -> str:
    return _raw_sha(raw.sort_values(KEYS))


def _annotate_market(frame: pd.DataFrame, roster: pd.DataFrame, status: pd.DataFrame,
                     classifications: pd.DataFrame | None) -> pd.DataFrame:
    frame = attach_point_in_time_classifications(frame, classifications, board_reference=roster["board"])
    for column in ("list_date", "delist_date"):
        frame[column] = frame["stock"].map(roster[column])
    if not status.empty:
        frame = frame.merge(status[[*KEYS, "market_status"]], on=KEYS, how="left", validate="one_to_one")
    else:
        frame["market_status"] = pd.Series(dtype=str)
    traded = frame["has_trade_price"] & frame["trade_open"].gt(0) & frame["volume"].gt(0)
    frame["suspended"] = pd.Series(pd.NA, index=frame.index, dtype="boolean")
    frame.loc[traded, "suspended"] = False
    frame.loc[frame["market_status"].eq("suspended"), "suspended"] = True
    return frame


def _tail_features(archived: pd.DataFrame, raw: pd.DataFrame, new_days: pd.DatetimeIndex,
                   calendar: pd.DatetimeIndex, roster: pd.DataFrame, market: pd.DataFrame,
                   *, source_paths: dict[str, Path] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    raw, status, classifications, coverage = _preflight_prices(raw, roster, new_days, source_paths=source_paths)
    raw["has_trade_price"] = raw["raw_trade_verified"] & raw["reference_verified"]
    raw[list(_TRADE_PRICES)] = raw[list(_TRADE_PRICES)].where(raw["has_trade_price"], axis=0)
    previous = pd.concat([
        archived[["stock", "date", "trade_close"]], raw[["stock", "date", "trade_close"]],
    ]).sort_values(["stock", "date"])
    previous["prev_trade_close"] = previous.groupby("stock")["trade_close"].transform(lambda values: values.ffill().shift())
    raw = raw.join(previous.set_index(KEYS)["prev_trade_close"], on=KEYS)
    verified = raw["has_trade_price"] & raw["hfq_verified"]
    raw["pct_chg"] = raw["trade_close"].div(raw["provider_preclose"].fillna(raw["prev_trade_close"])).sub(1).mul(100)
    fields = [
        "stock", "date", "exchange", *_TRADE_PRICES, *_PRICE_COLUMNS, "volume", "feature_volume", "amount",
        "turnover", "source", "has_trade_price", "prev_trade_close", "provider_preclose",
        "reference_verified", "normalized_volume_units",
        "amount_from_reference", "pct_chg",
    ]
    history = archived.reindex(columns=fields)
    history = history.loc[history["stock"].isin(raw["stock"].unique())]
    combined = pd.concat([history, raw.reindex(columns=fields)], ignore_index=True).sort_values(["stock", "date"])
    parts = [_stock_features(part, calendar) for _, part in combined.groupby("stock", sort=False)]
    tail = pd.concat(parts, ignore_index=True).loc[lambda rows: rows["date"].isin(new_days)].reset_index(drop=True)
    breadth = _breadth(archived, raw, calendar, roster.index)
    tail["breadth"] = tail["date"].map(breadth)
    tail = _annotate_market(tail, roster, status, classifications)
    tail["signal_eligible"] = False
    unverified = int((raw["raw_trade_verified"] & ~verified).sum())
    actions = verified & raw["factor_changed"]
    evidence = {
        "adjustment_basis": "sina_hfq_effective_factor_and_klc_reference",
        "corporate_actions_verified_after_archive": unverified == 0,
        "raw_tail_rows": len(raw),
        "reference_verified": bool((~raw["raw_trade_verified"] | raw["reference_verified"]).all()),
        "verified_tail_rows": int(verified.sum()), "unverified_trade_rows": unverified,
        "corporate_action_rows": int(actions.sum()),
        "corporate_action_stocks": sorted(raw.loc[actions, "stock"].unique().tolist()),
        "daily_input_coverage": coverage,
    }
    return tail, status, evidence


_PRICE_COLUMNS = ("open", "high", "low", "close")
_SECTOR_MARKET = (*KEYS, *_PRICE_COLUMNS, "industry", "amount", "turnover")
_SECTOR_STATUS = ("suspended", "market_status", "list_date", "delist_date")


def _pinned_market_paths(revision: dict) -> dict[str, Path]:
    required = {"raw_db", "benchmark", "calendar", "hfq", "execution_reference", "tail_manifest", "roster", "classification"}
    optional = {"status_roster", "status_updates", "status_star", "versioned_status"}
    if not isinstance(revision, dict) or not required.issubset(revision):
        raise ValueError("原回测缺少冻结尾段市场证据。")
    paths = {}
    for name in sorted(required | optional):
        proof = revision.get(name)
        if proof is None and name in optional:
            continue
        try:
            path = Path(proof["path"]).resolve(strict=True)
            path.relative_to(DATA_ROOT.resolve())
        except (KeyError, OSError, TypeError, ValueError) as error:
            raise ValueError(f"原回测尾段证据路径无法核验：{name}。") from error
        if not path.is_file():
            raise ValueError(f"原回测尾段证据内容与封存哈希不符：{name}。")
        if name != "raw_db":
            scope = proof.get("scope") if name in {"benchmark", "calendar"} else None
            digest = _window_digest(name, path, scope["start"], scope["end"]) if scope else _digest(path)
            if digest != proof.get("sha256"):
                raise ValueError(f"原回测尾段证据内容与封存哈希不符：{name}。")
        paths[name] = path
    return paths


def rebuild_market_panel(
    files: dict[str, Path], sessions: tuple[str, ...], evidence: dict | None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Recover the parent's market tape and frozen benchmark history through its last session."""
    dates = pd.DatetimeIndex(pd.to_datetime(sessions, errors="raise"))
    panel_path = files["panel.parquet"]
    fields = set(read_schema(panel_path).names)
    if not set(_SECTOR_MARKET).issubset(fields):
        raise ValueError("原回测冻结面板缺少行业行情字段。")
    archived = pd.read_parquet(panel_path, columns=[*_SECTOR_MARKET, *(key for key in _SECTOR_STATUS if key in fields)])
    archived["date"] = pd.to_datetime(archived["date"], errors="raise")
    roster = pd.read_parquet(files["roster.parquet"])
    if "stock" in roster:
        roster = roster.set_index("stock")
    if not roster.index.is_unique or not archived["stock"].isin(roster.index).all():
        raise ValueError("原回测面板超出已核验的冻结名录。")
    bench = pd.read_parquet(files["benchmark.parquet"]).set_index("date")
    bench.index = pd.DatetimeIndex(bench.index)
    frame = archived.loc[archived["date"].isin(dates)].copy()
    if dates[-1] > archived["date"].max():
        if not evidence:
            raise ValueError("原回测没有封存新增交易日的市场输入身份。")
        revision = evidence.get("input_revision")
        paths = _pinned_market_paths(revision)
        bench = extend_benchmark(None, sessions[-1], bench, source_paths=paths)
        new_days = bench.index[(bench.index > archived["date"].max()) & (bench.index <= dates[-1])]
        if not len(new_days) or set(new_days.strftime("%Y-%m-%d")) != set(evidence.get("daily_input_coverage") or {}):
            raise ValueError("新增交易日与冻结尾段日期不一致。")
        raw = _read_tail_bars(None, roster, new_days, raw_path=paths["raw_db"])
        raw["date"] = pd.to_datetime(raw["date"], errors="raise")
        if _tail_raw_sha(raw) != evidence.get("raw_bars_sha256"):
            raise ValueError("原回测尾段对应的原价量切片哈希发生变化。")
        raw, status, classifications, coverage = _preflight_prices(raw, roster, new_days, source_paths=paths)
        if coverage != evidence.get("daily_input_coverage"):
            raise ValueError("重建的逐日尾段行情覆盖与原回测不一致。")
        raw["has_trade_price"] = raw["raw_trade_verified"] & raw["reference_verified"]
        raw[list(_TRADE_PRICES)] = raw[list(_TRADE_PRICES)].where(raw["has_trade_price"], axis=0)
        tail = _annotate_market(raw, roster, status, classifications).loc[:, list(archived.columns)]
        frame = pd.concat([frame, tail.loc[tail["date"].isin(dates)]], ignore_index=True)
        _pinned_market_paths(revision)
    if frame.duplicated(KEYS).any() or not pd.DatetimeIndex(sorted(frame["date"].unique())).equals(dates):
        raise ValueError("重建行情面板与原回测的日账本日期不一致。")
    close = bench["close"].reindex(dates)
    if not np.isfinite(close).all() or not close.gt(0).all():
        raise ValueError("原回测的已核验交易日缺少正值沪深300收盘价。")
    return frame, bench.loc[bench.index <= dates[-1], "close"].sort_index()


@dataclass(frozen=True)
class ForecastData:
    latest: object
    report: dict
    config: dict
    hybrid: dict
    fold: dict
    offsets: object
    code: dict
    combined: pd.DataFrame
    training_eligible: pd.Series
    train: pd.DataFrame
    cal: pd.DataFrame
    evaluation: pd.DataFrame
    tail: pd.DataFrame


def _prepared(inputs, latest, report, config: dict, hybrid: dict):
    """Validate the pinned hybrid contract and fingerprint the code that produced it."""
    from . import expert_replay as replay, expert_stock_inference
    from .inference_source import archived_source

    if hybrid.get("engine") != "knn60_multimodal40" or hybrid.get("knn_weight") != 0.6 \
            or hybrid.get("multimodal_weight") != 0.4:
        raise ValueError("新增交易日只能使用已冻结的 KNN 60% + 多模态 40% 配置。")
    calibration = hybrid["knn"]["calibration"]
    offsets = np.asarray(calibration["offsets"], dtype=float)
    if calibration.get("method") != "additive_residual_quantiles" or offsets.shape != (3,) or not np.isfinite(offsets).all():
        raise ValueError("冻结 KNN 校准参数无效。")
    fold = next(row for row in replay._reported_folds(report) if row["period"] == latest.fold)
    dependency_paths = {
        "models.py": Path(models.__file__),
        "expert_research.py": Path(expert_stock_inference.expert_research.__file__),
        "signal_experts.py": Path(models.__file__).with_name("signal_experts.py"),
        "knn_backend.py": Path(models.__file__).with_name("knn_backend.py"),
        "expert_hybrid_study.py": Path(__file__).with_name("expert_hybrid_study.py"),
    }
    code_evidence = {}
    for name, path in dependency_paths.items():
        archived_hash = config.get("code_sha256", {}).get(name)
        if archived_hash is None:
            continue
        preserved = archived_source(latest.path, config, name)
        content = path.read_bytes()
        current_hash = sha256(content).hexdigest()
        current_match = current_hash == archived_hash
        lf = content.replace(b"\r\n", b"\n")
        lf_hash = sha256(lf).hexdigest()
        line_endings_only = not current_match and archived_hash in {
            lf_hash, sha256(lf.replace(b"\n", b"\r\n")).hexdigest(),
        }
        fingerprint_pair = (archived_hash, lf_hash)
        reviewed_research_source = name == "expert_research.py" and fingerprint_pair in RECONCILED_RESEARCH_SOURCES
        reviewed_knn_source = name == "signal_experts.py" and fingerprint_pair in RECONCILED_KNN_SOURCES
        matches = preserved is not None or current_match or line_endings_only
        code_evidence[name] = {
            "archived": archived_hash, "current": current_hash, "match": matches,
            "current_match": current_match, "loaded_source": "archive" if preserved is not None else "workspace",
            "line_endings_only": line_endings_only,
            "requires_native_reconciliation": reviewed_research_source,
        }
        if not matches and name not in DISCLOSED_DRIFT and not (reviewed_research_source or reviewed_knn_source):
            raise ValueError(f"当前 {name} 与冻结混合模型的推理代码不一致。")
    return fold, offsets, code_evidence


def cache_key(source: dict) -> str:
    """Fingerprint the frozen model, the recomputed sessions, the inputs and the code.

    Any change to one of them is a different key, so a cache entry is never
    partially reused: the whole tail prediction is either rebuilt or rejected.
    """
    keys = {"model", "predictions_sha256", "sessions", "code", "orchestrator", "inputs", "datasets"}
    if set(source) != keys or not source["sessions"]:
        raise ValueError("尾段缓存身份必须包含模型、交易日、代码、输入和数据。")
    return stable_hash({name: source[name] for name in sorted(keys)})


def _source_identity(inputs, latest, code_evidence: dict, sessions: list[str]) -> dict:
    from . import expert_replay as replay

    fingerprint = inputs.identity.get("source_files", {}).get(f"{latest.path.name}/{latest.fold}")
    if not fingerprint:
        raise ValueError("新增尾段缓存缺少冻结预测指纹。")
    return {
        "model": f"{latest.path.name}/{latest.fold}",
        "predictions_sha256": fingerprint["predictions_sha256"],
        "sessions": sessions, "code": code_evidence, "orchestrator": replay._sha(Path(__file__)),
        "inputs": inputs.identity.get("local_tail_inputs"), "datasets": inputs.identity.get("datasets"),
    }


def _cache_root() -> Path:
    from . import latent_api

    return latent_api.RUNS.parent / "expert_tail_cache"


def _cache_read(key: str, expected: dict) -> tuple[pd.DataFrame, dict] | None:
    from . import expert_replay as replay, latent_api

    folder = _cache_root() / key
    manifest = latent_api._read(folder / "manifest.json")
    if manifest.get("key") != key or manifest.get("fingerprint") != expected:
        return None
    try:
        scores = pd.read_parquet(folder / "scores.parquet")
    except (OSError, ValueError):
        return None
    if replay._sha(folder / "scores.parquet") != manifest.get("scores_sha256"):
        return None
    return scores, manifest["evidence"]


def _cache_write(key: str, fingerprint: dict, scores: pd.DataFrame, evidence: dict) -> None:
    from . import expert_replay as replay

    folder = _cache_root() / key
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / f"scores.{os.getpid()}.tmp.parquet"
    scores.to_parquet(temporary, index=False)
    temporary.replace(folder / "scores.parquet")
    digest = replay._sha(folder / "scores.parquet")
    write_json(folder / "manifest.json", {
        "key": key, "fingerprint": fingerprint, "scores_sha256": digest,
        "evidence": evidence, "rows": len(scores),
    })


def _continue_scores(inputs, timeline, combined: pd.DataFrame):
    from . import expert_replay as replay, latent_api

    latest = inputs.versions[-1]
    _, report, config = replay._source(latest.path.name)
    hybrid_path = replay._file(latest.path, f"models/{latest.fold}/hybrid.json")
    hybrid = latent_api._read(hybrid_path)
    fold, offsets, code_evidence = _prepared(inputs, latest, report, config, hybrid)

    eligible = combined["signal_eligible"].eq(True)
    if session_policy := config.get("trend_training"):
        from . import expert_trend_training as trend

        sessions = timeline.benchmark.index[timeline.benchmark.index <= timeline.sessions[-1]]
        eligible &= trend.direction(combined, sessions, **trend.parameters(session_policy)).eq(1)
    settled = eligible & np.isfinite(combined["target"]) & combined["label_end"].gt(combined["date"])

    def sample(name: str) -> pd.DataFrame:
        evidence = fold["models"][name]
        rows = combined.loc[
            settled & combined["date"].between(pd.Timestamp(evidence["start"]), pd.Timestamp(evidence["end"]))
            & combined["label_end"].le(pd.Timestamp(evidence["last_label_end"]))
        ]
        observed = models._sample_evidence(rows)
        if any(observed[key] != evidence[key] for key in observed):
            raise ValueError(f"无法重建冻结 {latest.fold}/{name} 的成熟标签样本。")
        return rows

    train, cal = sample("train"), sample("calibration")
    evaluation = combined.loc[
        eligible & combined["date"].between(pd.Timestamp(fold["evaluation_start"]), pd.Timestamp(fold["evaluation_end"]))
    ]
    tail = combined.loc[eligible & combined["date"].isin(timeline.sessions) & combined["date"].gt(latest.end)]
    if tail.empty:
        raise ValueError("新增交易日没有通过预热的合格股票特征，不能伪造候选或收益。")
    data = ForecastData(latest=latest, report=report, config=config, hybrid=hybrid, fold=fold,
                        offsets=offsets, code=code_evidence, combined=combined, training_eligible=eligible,
                        train=train, cal=cal, evaluation=evaluation, tail=tail)
    fingerprint = _source_identity(
        inputs, latest, code_evidence, sorted({str(day.date()) for day in tail["date"]}),
    )
    archived_blended = _reconcile_blend(latest)
    scores, evidence = _cached_forecast(data, fingerprint)
    return scores, {**evidence,
                    "archived_blended_verified_rows": archived_blended,
                    "blend_reconciliation": "full_archived_evaluation_blend_atol_1e-12"}


def _cached_forecast(data, fingerprint: dict) -> tuple[pd.DataFrame, dict]:
    """Reuse a value-identical score frame; otherwise rebuild the whole tail prediction."""
    key = cache_key(fingerprint)
    cached = _cache_read(key, fingerprint)
    if cached is not None:
        scores, evidence = cached
        expected = data.tail[["date", "stock"]].reset_index(drop=True)
        if (len(scores) == len(expected) and scores["date"].reset_index(drop=True).equals(expected["date"])
                and scores["stock"].reset_index(drop=True).equals(expected["stock"])):
            return scores, {**evidence, "cache": {"status": "hit", "key": key}}
    scores, evidence = _forecast_tail(**vars(data))
    _cache_write(key, fingerprint, scores, evidence)
    return scores, {**evidence, "cache": {"status": "miss", "key": key}}


def _reconcile_blend(latest) -> int:
    """Rebuild the archived blend from its own quantiles; it must reproduce exactly."""
    from .expert_hybrid_study import _blend_predictions

    quantiles = list(models.QUANTILE_COLUMNS)
    columns = ["date", "stock", "knn_rank", "multimodal_rank", "hybrid_score", "effective_knn_weight",
               "effective_multimodal_weight", "fallback_reason",
               *(f"knn_{name}" for name in quantiles), *(f"multimodal_{name}" for name in quantiles)]
    from pyarrow.parquet import read_schema

    conditioned = "supertrend_eligible" in read_schema(latest.predictions).names
    if conditioned:
        columns.append("supertrend_eligible")
    archived = pd.read_parquet(latest.predictions, columns=columns)
    if conditioned:
        excluded = ~archived["supertrend_eligible"].eq(True)
        if (not archived.loc[excluded, "fallback_reason"].eq("supertrend_excluded").all()
                or archived.loc[excluded, ["knn_rank", "multimodal_rank", "hybrid_score"]].notna().any(axis=None)):
            raise ValueError("归档为 SuperTrend 排除项提供了决策分。")
        archived = archived.loc[~excluded].copy()
    archived["date"] = pd.to_datetime(archived["date"])
    archived = archived.sort_values(KEYS).reset_index(drop=True)

    def side(prefix: str) -> pd.DataFrame:
        return archived[["date", *[f"{prefix}_{name}" for name in quantiles]]].rename(
            columns={f"{prefix}_{name}": name for name in quantiles})

    rebuilt = _blend_predictions(side("knn"), side("multimodal"))
    for name in ("knn_rank", "multimodal_rank", "hybrid_score",
                 "effective_knn_weight", "effective_multimodal_weight"):
        if not np.allclose(rebuilt[name].to_numpy(dtype=float), archived[name].to_numpy(dtype=float),
                           rtol=0, atol=1e-12, equal_nan=True):
            raise ValueError(f"当前混合规则无法复现归档 {name}，拒绝续算。")
    if not np.array_equal(
        rebuilt["fallback_reason"].fillna("").astype(str).to_numpy(),
        archived["fallback_reason"].fillna("").astype(str).to_numpy(),
    ):
        raise ValueError("当前混合规则无法复现归档降级原因，拒绝续算。")
    return len(archived)


def _knn_continuation(combined: pd.DataFrame, eligible: pd.Series, frozen_end: str,
                      tail: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Replay every eligible session after the fold, then return positions for this batch only.

    Both crossover states and the pool of matured online neighbours depend on
    earlier tail dates. Passing only requested rows changes the same day's
    score when a daily close and a longer replay use different start dates.
    """
    history = combined.loc[eligible & combined["date"].gt(pd.Timestamp(frozen_end))
                           & combined["date"].le(tail["date"].max())]
    positions = history.index.get_indexer(tail.index)
    if (np.any(positions < 0) or not history.iloc[positions][KEYS].equals(tail[KEYS])):
        raise ValueError("请求的尾段股票日无法对齐冻结折后的连续 KNN 历史。")
    return history, positions


def _forecast_tail(*, latest, report, config: dict, hybrid: dict, fold: dict, offsets, code: dict,
                   combined: pd.DataFrame, training_eligible: pd.Series, train: pd.DataFrame, cal: pd.DataFrame,
                   evaluation: pd.DataFrame, tail: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Reconcile the archived evaluation scores, then predict only the new tail."""
    from . import expert_replay as replay, expert_stock_inference
    from .expert_hybrid_study import KNN_ARM, _blend_predictions
    from .inference_source import load_knn_forecaster

    continuation, positions = _knn_continuation(combined, training_eligible, latest.end, tail)
    rows = pd.concat([cal, evaluation, continuation])
    backend = hybrid["knn"]["signal"]["backend"]
    forecast_experts, archived_knn_loaded = load_knn_forecaster(latest.path, config)
    conditioned = config.get("trend_training") is not None
    history = ({"signal_history": combined[["date", "stock", "high", "low", "close", "volume"]]}
               if conditioned else {})
    if conditioned:
        from inspect import signature
        if "knn_provenance" in signature(forecast_experts).parameters:
            history["knn_provenance"] = True
    forecast = forecast_experts(
        train, rows, names=(KNN_ARM,), knn_device=backend["requested_device"],
        knn_query_chunk=int(backend.get("query_chunk", 256)), **history,
    )[KNN_ARM]
    raw_old = forecast.quantiles[len(cal):len(cal) + len(evaluation)]
    archived_columns = ["date", "stock", *[f"knn_raw_{name}" for name in models.QUANTILE_COLUMNS]]
    if conditioned:
        archived_columns.append("supertrend_eligible")
    archived = pd.read_parquet(latest.predictions, columns=archived_columns)
    if conditioned:
        archived = archived.loc[archived.pop("supertrend_eligible").eq(True)].copy()
    archived["date"] = pd.to_datetime(archived["date"])
    expected = evaluation[["date", "stock"]].copy()
    for position, name in enumerate(models.QUANTILE_COLUMNS):
        expected[f"knn_raw_{name}"] = raw_old[:, position]
    left = archived.sort_values(KEYS).reset_index(drop=True)
    right = expected.sort_values(KEYS).reset_index(drop=True)
    if not left[KEYS].equals(right[KEYS]) or not np.allclose(
        left.iloc[:, 2:].to_numpy(dtype=float), right.iloc[:, 2:].to_numpy(dtype=float), rtol=0, atol=1e-12,
    ):
        raise ValueError("新增尾段前重放的旧 KNN 原始分位数与归档不一致，拒绝续算。")
    raw_tail = forecast.quantiles[len(cal) + len(evaluation) + positions]
    shifted = np.sort(raw_tail, axis=1) + offsets
    calibrated = np.sort(shifted, axis=1)
    knn = models._prediction_table(calibrated, tail.index).join(pd.DataFrame(
        raw_tail, index=tail.index, columns=[f"raw_{name}" for name in models.QUANTILE_COLUMNS],
    ))
    knn["date"] = tail["date"]
    archive, archive_hashes = expert_stock_inference.archive_files(
        latest.path, latest.fold, fold, config, replay._file, replay._sha, selected_arm="fusion",
        macro_resolver=replay._content_files if config.get("model_spec") is not None else None,
    )
    verify_native = code.get("expert_research.py", {}).get("requires_native_reconciliation", False)
    native_rows = pd.concat([evaluation, tail]) if verify_native else tail
    training_panel = combined.assign(signal_eligible=training_eligible) if conditioned else combined
    sequence = {"history": combined} if "seq_lstm" in archive.get("experts", {}) else {}
    native, devices = expert_stock_inference.forecast(archive, training_panel, native_rows, **sequence)
    native_verified = 0
    if verify_native:
        names = list(models.QUANTILE_COLUMNS)
        columns = [f"multimodal_{name}" for name in names]
        native_columns = [*KEYS, *columns, *(["supertrend_eligible"] if conditioned else [])]
        stored = pd.read_parquet(latest.predictions, columns=native_columns)
        if conditioned:
            stored = stored.loc[stored.pop("supertrend_eligible").eq(True)].copy()
        stored["date"] = pd.to_datetime(stored["date"])
        reproduced = evaluation[KEYS].join(native.loc[evaluation.index, names])
        stored, reproduced = (frame.sort_values(KEYS).reset_index(drop=True) for frame in (stored, reproduced))
        if not stored[KEYS].equals(reproduced[KEYS]) or not np.allclose(
            stored[columns].to_numpy(dtype=float), reproduced[names].to_numpy(dtype=float), rtol=0, atol=1e-12,
        ):
            raise ValueError("当前多模态推理无法逐值复现归档分位数，拒绝续算。")
        native_verified = len(reproduced)
        native = native.loc[tail.index]
    if not native.index.equals(tail.index):
        raise ValueError("新增多模态预测与 KNN 股票日不对齐。")
    mixed = _blend_predictions(knn, native)
    scores = tail[["date", "stock", "trade_date", "label_end", "target"]].join(mixed)
    if conditioned and getattr(forecast, "provenance", None) is not None:
        proof = forecast.provenance.iloc[len(cal) + len(evaluation) + positions]
        if not proof.index.equals(tail.index):
            raise ValueError("尾段趋势近邻证据与输入股票日不一致。")
        scores = scores.join(proof, validate="one_to_one")
    both = mixed["effective_multimodal_weight"].eq(0.4)
    evidence = {
        "model_run_id": latest.path.name, "model_fold": latest.fold,
        "knn_backend": forecast.evidence["backend"], "multimodal_devices": devices,
        "knn_continuation": {"policy": "all_eligible_after_frozen_fold_v1",
                             "first_session": str(continuation["date"].min().date()),
                             "sessions": int(continuation["date"].nunique()), "rows": len(continuation)},
        "knn_calibration_offsets": offsets.tolist(), "archived_raw_knn_verified_rows": len(evaluation),
        "knn_backend_reconciliation": "full_archived_evaluation_raw_quantiles_atol_1e-12",
        "archived_native_verified_rows": native_verified,
        "archived_knn_source_loaded": archived_knn_loaded,
        "inference_code_sha256": code,
        "hybrid_archive_hashes": archive_hashes, "eligible_tail_rows": len(tail),
        "full_60_40_rows": int(both.sum()), "knn_fallback_rows": int(mixed["effective_knn_weight"].eq(1.0).sum()),
        "invalid_knn_rows": int(mixed["score"].isna().sum()),
        "online_update_rule": "label_end_strictly_before_signal_date",
    }
    return scores, evidence


def adjustment_disclosure(evidence: dict) -> str:
    if evidence.get("corporate_actions_verified_after_archive"):
        actions = evidence.get("corporate_action_rows", 0)
        return f"新增日已按 Sina 生效 HFQ 因子和 KLC 原价量逐项核验；识别 {actions} 行公司行动因子切换。"
    if evidence.get("verified_tail_rows"):
        return (
            f"新增日仅 {evidence['verified_tail_rows']} 行通过 HFQ/KLC 核验，"
            f"其余 {evidence['unverified_trade_rows']} 个交易行因缺少核验证据不产生分数。"
        )
    return "新增日缺少可复现的复权和成交参考证据。"


def generate_tail(inputs, timeline, frame: pd.DataFrame, market: pd.DataFrame, *,
                  include_history: bool = False):
    """Rebuild new stock days, then apply the last frozen hybrid fold without refitting."""
    archived = pd.read_parquet(inputs.files["panel.parquet"])
    archived["date"] = pd.to_datetime(archived["date"], errors="raise")
    archived = archived.sort_values(KEYS).reset_index(drop=True)
    roster = pd.read_parquet(inputs.files["roster.parquet"])
    roster = roster.set_index("stock") if "stock" in roster else roster
    latest = inputs.versions[-1]
    generated_days = timeline.sessions[timeline.sessions > pd.Timestamp(latest.end)]
    new_days = timeline.benchmark.index[
        (timeline.benchmark.index > archived["date"].max()) & (timeline.benchmark.index <= generated_days[-1])
    ]
    status = market.copy()
    evidence = {"generated_dates": [str(day.date()) for day in generated_days]}
    if len(new_days):
        revision = inputs.identity.get("local_tail_inputs") or {}
        scoped = revision.get("schema") == "single_stock_tail_v1"
        source_paths = _pinned_market_paths(revision) if scoped else None
        raw = getattr(inputs, "tail_bars", None) if scoped else _read_tail_bars(inputs, roster, new_days)
        if scoped and (raw is None or revision.get("raw_slice") != {
            "dates": new_days.strftime("%Y-%m-%d").tolist(), "sha256": _tail_raw_sha(raw),
        }):
            raise ValueError("用于评分的尾段原价量与已核验切片不一致。")
        raw = raw.copy()
        raw["date"] = pd.to_datetime(raw["date"], errors="raise")
        calendar = timeline.benchmark.index[timeline.benchmark.index <= generated_days[-1]]
        extra = {"source_paths": source_paths} if scoped else {}
        tail, new_status, details = _tail_features(archived, raw, new_days, calendar, roster, market, **extra)
        if scoped:
            _pinned_market_paths(revision)
        for column in ("reference_verified", "normalized_volume_units", "amount_from_reference", "pct_chg", "provider_preclose"):
            if column not in archived:
                archived[column] = np.nan
        combined = pd.concat([archived, tail.reindex(columns=archived.columns)], ignore_index=True)
        combined = combined.sort_values(KEYS).reset_index(drop=True)
        status = pd.concat([market, new_status], ignore_index=True).drop_duplicates(KEYS, keep="last")
        evidence.update(details)
        evidence["raw_bars_sha256"] = _tail_raw_sha(raw)
        evidence["input_revision"] = revision or input_revision()
    else:
        combined = archived.copy()
    sessions = timeline.benchmark.index[
        (timeline.benchmark.index >= combined["date"].min()) & (timeline.benchmark.index <= generated_days[-1])
    ]
    _attach_labels(combined, sessions, None, timeline.benchmark, horizon=5)
    combined["signal_eligible"] &= (
        np.isfinite(combined[[*BASE_FEATURES, *EXTRA_FEATURES]]).all(axis=1)
        & ~combined["suspended"].fillna(False).astype(bool)
    )
    if len(new_days):
        unknown_industry = combined["industry"].fillna("").isin(("", "unknown"))
        combined.loc[combined["date"].isin(new_days) & unknown_industry, "signal_eligible"] = False
    old = combined.loc[combined["date"].isin(archived["date"])].reset_index(drop=True)
    columns = ["date", "stock", "signal_eligible", *_TRADE_PRICES, *_PRICE_COLUMNS, "volume", "source"]
    pd.testing.assert_frame_equal(
        old[columns], archived[columns].reset_index(drop=True), check_dtype=False,
    )
    scores, inference = _continue_scores(inputs, timeline, combined)
    evidence.update(inference if isinstance(inference, dict) else {"inference": inference})
    active = combined if include_history else combined.loc[combined["date"].isin(timeline.sessions)].reset_index(drop=True)
    status = status.loc[pd.to_datetime(status["date"]).isin(timeline.sessions)].reset_index(drop=True)
    return active, status, scores.reset_index(drop=True), evidence
