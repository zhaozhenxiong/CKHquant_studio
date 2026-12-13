"""Versioned daily market views, independent of any strategy or backtest.

Only ``refresh`` reads the raw warehouse and builds derived tables. Public
readers consume a verified published version and never download or retrain.
Industry bars are equal-weight research indices from adjusted prices and
point-in-time CAPCO membership, not native exchange or vendor indices.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from threading import RLock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from my_strategy.core.paths import ARTIFACT_ROOT
from my_strategy.core.run_context import stable_hash
from my_strategy.data_manager.external_market import training_benchmark_timing
from my_strategy.latent_quant.sector_features import build_sector_daily
from my_strategy.storage.db_paths import raw_db_path

from .capco_industry_names import CAPCO_INDUSTRY_NAMES
from .data import attach_point_in_time_classifications, load_classification_history
from . import data_update, expert_config, expert_tail_replay
from .runner import _write_table, write_json

SCHEMA = "khquant_market_quotes_v1"
ROOT = ARTIFACT_ROOT / "market_quotes"
SOURCE_LABEL = "CAPCO 点时分类 · 等权合成研究指数"
HISTORY_SESSIONS = 252
WARMUP_SESSIONS = 80
_LOCK = RLock()
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
_FILES = ("summary.parquet", "industries.parquet")
_PRICES = ("open", "high", "low", "close")


def _digest(path: Path) -> str:
    result = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _stamp(path: Path) -> dict | None:
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return {"path": str(path.resolve()), "size": info.st_size, "mtime_ns": info.st_mtime_ns}


def _signature() -> dict:
    raw = raw_db_path().resolve()
    return {name: _stamp(path) for name, path in {
        "raw": raw, "wal": raw.with_name(raw.name + "-wal"),
        "benchmark": expert_tail_replay.BENCHMARK,
        "classification": expert_config._ARCHIVE["classification"],
        "adjusted": expert_config._ARCHIVE["adjusted"],
        "tail_pointer": expert_tail_replay.TAIL_HFQ.parent / "current.json",
    }.items()}


def _records(frame: pd.DataFrame) -> list[dict]:
    copy = frame.copy()
    if "date" in copy:
        copy["date"] = pd.to_datetime(copy["date"]).dt.strftime("%Y-%m-%d")
    # pandas' JSON encoder converts NaN to null and numpy scalars to Python values.
    return json.loads(copy.to_json(orient="records", force_ascii=False))


def derive(frame: pd.DataFrame, benchmark_close: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute causal summaries and sector bars from already verified PIT inputs.

    The caller owns price adjustment, membership and the input window. No
    current warehouse data is attached to a frozen backtest in this function.
    """
    work = frame.copy()
    work["date"] = pd.to_datetime(work["date"], errors="raise").dt.normalize()
    if work.empty or work.duplicated(["date", "stock"]).any():
        raise ValueError("市场行情为空或证券日期重复。")
    days = pd.DatetimeIndex(work["date"].unique()).sort_values()
    benchmark = benchmark_close.copy()
    benchmark.index = pd.to_datetime(benchmark.index).normalize()
    if benchmark.index.has_duplicates:
        raise ValueError("市场基准包含重复日期。")
    benchmark = pd.to_numeric(benchmark, errors="raise").sort_index()
    if not np.isfinite(benchmark).all() or not benchmark.gt(0).all():
        raise ValueError("市场基准收盘价无效。")
    if not days.isin(benchmark.index).all():
        raise ValueError("市场基准未覆盖行情交易日。")
    traded = work.get("has_trade_price", pd.Series(True, index=work.index)).eq(True)
    if "market_status" in work:
        traded &= ~work["market_status"].isin(("suspended", "delisted", "closed"))
    work.loc[~traded, list(_PRICES)] = np.nan
    close = pd.to_numeric(work["close"], errors="coerce")
    usable = traded & np.isfinite(close) & close.gt(0)
    matrix = work.assign(close=close.where(usable)).pivot(index="date", columns="stock", values="close").reindex(days)
    previous = matrix.ffill().shift(1)
    comparable = matrix.notna() & previous.notna()
    ma20 = matrix.rolling(20, min_periods=20).mean()
    breadth = matrix.gt(ma20).where(matrix.notna() & ma20.notna())
    price_count = matrix.notna().sum(axis=1)
    raw_count = traded.groupby(work["date"]).sum().reindex(days, fill_value=0)
    amount = pd.to_numeric(work["amount"], errors="coerce")
    amount = amount.where(traded & np.isfinite(amount) & amount.ge(0))
    summary = pd.DataFrame({
        "date": days, "benchmark_return": benchmark.pct_change(fill_method=None).reindex(days).to_numpy(),
        "advance_count": (matrix.gt(previous) & comparable).sum(axis=1).to_numpy(),
        "decline_count": (matrix.lt(previous) & comparable).sum(axis=1).to_numpy(),
        "flat_count": (matrix.eq(previous) & comparable).sum(axis=1).to_numpy(),
        "amount": amount.groupby(work["date"]).sum(min_count=1).reindex(days).to_numpy(),
        "breadth_above_ma20": breadth.mean(axis=1).to_numpy(),
        "breadth_count": breadth.count(axis=1).to_numpy(),
        "traded_count": raw_count.to_numpy(), "price_count": price_count.to_numpy(),
        "comparable_count": comparable.sum(axis=1).to_numpy(),
        "unclassified_count": (traded & work["industry"].eq("unknown")).groupby(work["date"]).sum().reindex(days).to_numpy(),
    })
    summary.loc[summary["comparable_count"].eq(0), ["advance_count", "decline_count", "flat_count"]] = np.nan
    sectors = build_sector_daily(work, benchmark, sessions=days)
    sectors["label"] = sectors["industry"].map(CAPCO_INDUSTRY_NAMES).fillna("未分类")
    return summary, sectors


def snapshot_frames(summary: pd.DataFrame, sectors: pd.DataFrame, day: str | None = None,
                    revision: str = "", source_label: str = SOURCE_LABEL) -> dict:
    """Select one exact day from precomputed tables, without filling missing days."""
    dates = pd.to_datetime(summary["date"]).dt.strftime("%Y-%m-%d").tolist()
    selected = day or (dates[-1] if dates else "")
    if selected not in dates:
        raise ValueError("请选择市场快照提供的交易日；休市日和区间外日期不可用。")
    row = summary.loc[pd.to_datetime(summary["date"]).dt.strftime("%Y-%m-%d").eq(selected)]
    industries = sectors.loc[pd.to_datetime(sectors["date"]).dt.strftime("%Y-%m-%d").eq(selected)]
    metrics = _records(row)[0]
    metrics.pop("date")
    participants = int(industries.get("price_participant_count", pd.Series(dtype=float)).sum())
    return {"status": "available", "date": selected, "dates": dates, "revision": revision,
            "data_revision": revision, "industry_date": selected if participants else None,
            "source": "capco_synthetic", "source_label": source_label, "summary": metrics,
            "industries": _records(industries), "coverage": {
                "raw": {"status": "available", "date": selected, "traded": metrics["traded_count"]},
                "industry": {"status": "available" if participants else "unavailable", "date": selected,
                             "count": len(industries), "price_participant_count": participants,
                             "unclassified_count": metrics["unclassified_count"]},
                "benchmark": {"status": "available" if metrics["benchmark_return"] is not None else "unavailable",
                              "date": selected}}}


def frame_snapshot(frame: pd.DataFrame, benchmark_close: pd.Series, day: str | None = None, *,
                   revision: str = "", source_label: str = SOURCE_LABEL) -> dict:
    return snapshot_frames(*derive(frame, benchmark_close), day, revision, source_label)


def _inputs(target: str | None) -> tuple[pd.DataFrame, pd.Series, pd.DatetimeIndex, dict]:
    latest_close = data_update.latest_complete_session()
    end = target or latest_close
    if not _DAY.fullmatch(end) or end > latest_close:
        raise ValueError("市场快照只能生成到已收盘的交易日。")
    calendar = data_update.trading_sessions()
    calendar = calendar[calendar <= end]
    if calendar.empty or calendar[-1].strftime("%Y-%m-%d") != end:
        raise ValueError("市场快照目标日不是已核验交易日。")
    visible = calendar[-HISTORY_SESSIONS:]
    days = calendar[-(HISTORY_SESSIONS + WARMUP_SESSIONS):]
    with closing(sqlite3.connect(raw_db_path().resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("BEGIN")
        raw = pd.read_sql_query(
            "SELECT stock,date,amount,turnover,has_trade_price FROM stock_daily_normalized WHERE date>=? AND date<=?",
            connection, params=(days[0].strftime("%Y-%m-%d"), end), parse_dates=["date"])
    if raw.empty or raw.duplicated(["stock", "date"]).any():
        raise ValueError("市场原始行情为空或证券日期重复。")
    valid_days = pd.DatetimeIndex(raw.loc[raw["has_trade_price"].eq(1), "date"].unique()).sort_values()
    if not days.isin(valid_days).all():
        raise ValueError("市场原始行情存在缺失交易日，未发布新快照。")
    adjusted, _, _ = expert_tail_replay._tail_evidence_paths()
    price_paths = [expert_config._ARCHIVE["adjusted"], adjusted]
    prices = []
    for path in price_paths:
        if not path.is_file():
            continue
        part = pd.read_parquet(path, columns=["stock", "date", *_PRICES])
        part["date"] = pd.to_datetime(part["date"])
        prices.append(part.loc[part["date"].isin(days)])
    if not prices:
        raise ValueError("市场缺少已核验的复权价格，未发布合成行业指数。")
    prices = pd.concat(prices, ignore_index=True)
    # Published tail evidence extends, rather than silently overriding, the base.
    repeated = prices.duplicated(["stock", "date"], keep=False)
    if repeated.any():
        same = prices.loc[repeated].groupby(["stock", "date"])[list(_PRICES)].nunique(dropna=False).le(1).all(axis=1)
        if not same.all():
            raise ValueError("基础与续接复权价格冲突，未发布市场快照。")
        prices = prices.drop_duplicates(["stock", "date"])
    frame = raw.merge(prices, on=["stock", "date"], how="left", validate="one_to_one")
    frame["exchange"] = frame["stock"].str.rsplit(".", n=1).str[-1]
    classification = expert_config._ARCHIVE["classification"]
    frame = attach_point_in_time_classifications(frame, load_classification_history(classification))
    frame.loc[frame["has_trade_price"].ne(1), list(_PRICES)] = np.nan
    benchmark = pd.read_parquet(expert_tail_replay.BENCHMARK)
    timing = training_benchmark_timing(benchmark)
    benchmark["date"] = pd.to_datetime(benchmark["date"])
    available = pd.to_datetime(benchmark.get("available_at", pd.Series("", index=benchmark.index)),
                               format="mixed", utc=True, errors="coerce")
    observed = pd.Timestamp.now(tz="UTC")
    valid = (~timing["preclose"] & timing["known_update"] & timing["updated"].ge(timing["published"])
             & timing["updated"].le(observed) & available.ge(timing["published"]) & available.le(observed))
    benchmark = benchmark.loc[valid].set_index("date")["close"].sort_index()
    if not days.isin(benchmark.index).all():
        raise ValueError("市场基准缺少已核验收盘数据，未发布新快照。")
    benchmark = benchmark.loc[benchmark.index <= days[-1]].tail(len(days) + 1)
    proofs = {str(path.resolve()): _digest(path) for path in [*price_paths, classification, expert_tail_replay.BENCHMARK] if path.is_file()}
    return frame, benchmark, visible, proofs


def refresh(target: str | None = None) -> dict:
    """Atomically publish a versioned derived view after the close; failure keeps the old pointer."""
    with _LOCK:
        before = _signature()
        frame, benchmark, visible, proofs = _inputs(target)
        summary, sectors = derive(frame, benchmark)
        summary = summary.loc[summary["date"].isin(visible)].reset_index(drop=True)
        sectors = sectors.loc[sectors["date"].isin(visible)].reset_index(drop=True)
        if summary.empty:
            raise ValueError("市场快照缺少可展示的交易日。")
        if _signature() != before:
            raise ValueError("构建期间市场输入发生变化，请重试。")
        identity = {"schema": SCHEMA, "inputs": before, "proofs": proofs,
                    "start": summary["date"].min().strftime("%Y-%m-%d"),
                    "end": summary["date"].max().strftime("%Y-%m-%d"), "implementation": _digest(Path(__file__))}
        reference = _publish_tables(summary, sectors, identity, ROOT)
        write_json(ROOT / "current.json", reference)
        return {"status": "completed", "date": identity["end"], "revision": reference["revision"],
                "message": f"市场行情与行业视图已更新至 {identity['end']}。"}


def _publish_tables(summary: pd.DataFrame, sectors: pd.DataFrame, identity: dict, root: Path) -> dict:
    revision = stable_hash(identity)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / revision
    if not destination.exists():
        with TemporaryDirectory(dir=root) as temporary:
            stage = Path(temporary)
            _write_table(stage / _FILES[0], summary)
            _write_table(stage / _FILES[1], sectors)
            write_json(stage / "manifest.json", {"revision": revision, "identity": identity,
                       "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
                       "files": {name: _digest(stage / name) for name in _FILES}})
            stage.rename(destination)
    manifest = destination / "manifest.json"
    reference = {"revision": revision, "manifest_sha256": _digest(manifest)}
    _read_version(str(root), revision, reference["manifest_sha256"],
                  *[_stamp(destination / name)["mtime_ns"] for name in _FILES])
    return reference


@lru_cache(maxsize=2)
def _read_version(root: str, revision: str, manifest_sha: str, *stamps) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    if not re.fullmatch(r"[0-9a-f]{64}", revision):
        raise ValueError("市场视图版本无效。")
    folder = Path(root) / revision
    manifest = folder / "manifest.json"
    if _digest(manifest) != manifest_sha:
        raise ValueError("市场视图清单摘要不符。")
    record = json.loads(manifest.read_text(encoding="utf-8"))
    if (record.get("revision") != revision or stable_hash(record["identity"]) != revision
            or record["identity"].get("schema") != SCHEMA or set(record["files"]) != set(_FILES)):
        raise ValueError("市场视图身份不一致。")
    for name, digest in record["files"].items():
        if _digest(folder / name) != digest:
            raise ValueError("市场视图数据摘要不符。")
    return record, pd.read_parquet(folder / _FILES[0]), pd.read_parquet(folder / _FILES[1])


def _published() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    pointer = json.loads((ROOT / "current.json").read_text(encoding="utf-8"))
    revision = pointer["revision"]
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{64}", revision):
        raise ValueError("市场视图指针无效。")
    folder = ROOT / revision
    stamps = tuple((folder / name).stat().st_mtime_ns for name in ("manifest.json", *_FILES))
    return _read_version(str(ROOT), revision, pointer["manifest_sha256"], *stamps)


def snapshot(day: str | None = None) -> dict:
    """Read a previously published market day; do not build anything on GET."""
    try:
        manifest, summary, sectors = _published()
    except FileNotFoundError:
        return {"status": "pending", "date": None, "dates": [], "revision": None, "industry_date": None,
                "source_label": SOURCE_LABEL, "summary": {}, "industries": [], "coverage": {},
                "reason": "市场视图尚未生成；等待行情更新完成后的派生阶段。"}
    result = snapshot_frames(summary, sectors, day, manifest["revision"])
    result["generated_at"] = manifest["created_at"]
    if _signature() != manifest["identity"]["inputs"]:
        result.update(status="stale", reason="行情输入已有更新，市场派生视图待核验；当前保留上一已核验版本。")
    metrics = result["summary"]
    result["coverage"]["raw"]["adjusted_prices"] = metrics["price_count"]
    result["coverage"]["raw"]["unverified_adjustment_count"] = metrics["traded_count"] - metrics["price_count"]
    result["coverage"]["adjusted"] = {"status": "partial" if metrics["price_count"] < metrics["traded_count"] else "available",
                                      "date": result["date"], "verified_count": metrics["price_count"],
                                      "missing_count": metrics["traded_count"] - metrics["price_count"]}
    if metrics["price_count"] < metrics["traded_count"] and result["coverage"]["industry"]["status"] == "available":
        result["coverage"]["industry"]["status"] = "partial"
    return result


def _industry_view(manifest: dict, summary: pd.DataFrame, sectors: pd.DataFrame, day: str | None, industry: str,
                   source_label: str = SOURCE_LABEL) -> dict:
    view = snapshot_frames(summary, sectors, day, manifest["revision"])
    data = sectors.loc[sectors["industry"].eq(industry) & sectors["date"].le(pd.Timestamp(view["date"]))].tail(120)
    if data.empty:
        raise ValueError("所选交易日没有此行业的已核验行情。")
    data = data.assign(amount=data["sector_amount"])
    return {"status": "available", "date": view["date"], "industry": industry,
            "label": CAPCO_INDUSTRY_NAMES.get(industry, "未分类"), "source_label": source_label,
            "revision": manifest["revision"], "rows": _records(data)}


def industry(day: str | None, industry: str) -> dict:
    """Read one industry's causally bounded series from the same verified version."""
    return _industry_view(*_published(), day, industry)


def frozen_reference(identity: dict) -> dict | None:
    """Find an explicitly prepared archive projection; never build from a GET."""
    key = stable_hash(identity)
    path = ROOT / "frozen" / "refs" / f"{key}.json"
    if not path.is_file():
        return None
    reference = json.loads(path.read_text(encoding="utf-8"))
    if reference.get("source_sha256") != key:
        raise ValueError("冻结市场引用与请求的回测身份不一致。")
    return reference


def _frozen_tables(reference: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    revision = reference["revision"]
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{64}", revision):
        raise ValueError("冻结市场视图版本无效。")
    root = ROOT / "frozen"
    folder = root / revision
    stamps = tuple((folder / name).stat().st_mtime_ns for name in ("manifest.json", *_FILES))
    tables = _read_version(str(root), revision, reference["manifest_sha256"], *stamps)
    if stable_hash(tables[0]["identity"].get("source")) != reference.get("source_sha256"):
        raise ValueError("冻结市场数据与父回测身份不一致。")
    return tables


def publish_frozen(frame: pd.DataFrame, benchmark_close: pd.Series, identity: dict, *, adjusted: bool = True) -> dict:
    """Explicitly prepare a read-only projection of verified adjusted archive inputs.

    The caller must verify the source files against the archive before calling.
    No current warehouse, classification or adjustment is attached here. Raw
    execution prices are rejected rather than presented as adjusted indices.
    """
    if not adjusted or not identity:
        raise ValueError("冻结行业视图需要父回测身份与已核验的复权价格。")
    fields = [name for name in ("date", "stock", "industry", *_PRICES, "amount", "turnover",
                               "has_trade_price", "market_status", "suspended", "list_date", "delist_date") if name in frame]
    inputs = {"frame": sha256(pd.util.hash_pandas_object(frame[fields], index=False).values.tobytes()).hexdigest(),
              "benchmark": sha256(pd.util.hash_pandas_object(benchmark_close).values.tobytes()).hexdigest()}
    with _LOCK:
        previous = frozen_reference(identity)
        if previous:
            prior, _, _ = _frozen_tables(previous)
            if prior["identity"]["inputs"] != inputs:
                raise ValueError("同一冻结回测的市场输入发生变化，不能覆盖原派生证据。")
            return previous
        summary, sectors = derive(frame, benchmark_close)
        record = {"schema": SCHEMA, "kind": "frozen", "source": identity, "inputs": inputs,
                  "start": summary["date"].min().strftime("%Y-%m-%d"),
                  "end": summary["date"].max().strftime("%Y-%m-%d"), "implementation": _digest(Path(__file__))}
        reference = _publish_tables(summary, sectors, record, ROOT / "frozen")
        reference["source_sha256"] = stable_hash(identity)
        write_json(ROOT / "frozen" / "refs" / f"{reference['source_sha256']}.json", reference)
        return reference


def frozen_snapshot(reference: dict, day: str | None = None) -> dict:
    record, summary, sectors = _frozen_tables(reference)
    return snapshot_frames(summary, sectors, day, record["revision"], "封存行情 · " + SOURCE_LABEL)


def frozen_industry(reference: dict, day: str | None, industry: str) -> dict:
    return _industry_view(*_frozen_tables(reference), day, industry, "封存行情 · " + SOURCE_LABEL)
