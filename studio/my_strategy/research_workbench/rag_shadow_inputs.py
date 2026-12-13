"""Build post-close RAG inputs from the verified local market sources."""

from __future__ import annotations

from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from my_strategy.core.paths import artifact_run_dir
from my_strategy.core.run_context import create_run_context
from my_strategy.latent_quant.data import BASE_FEATURES, EXTRA_FEATURES, _BOARD_POLICY, _market_adjusted
from my_strategy.latent_quant.domestic_runner import BASELINE_ID, _sha
from . import latent_api, rag_shadow
from .data_update import trading_sessions
from .expert_tail_replay import (
    TAIL_HFQ, _ARCHIVE, _read_tail_bars, _tail_features, extend_benchmark,
)
from .rag_shadow_scoring import BUNDLE_SCHEMA, load_daily_bundle
from .rag_training_panel import BASE_FEATURES as MODEL_PRICE_FEATURES
from .rag_training_panel import STRUCTURE_FEATURES, _attach_rag, _structure_enrichment, _trailing_features
from .rag_training_retrieval import NUMERIC_FEATURES, REQUIRED, attach_retrieval
from .runner import _write_table, write_json
from .tail_adjustment import STATUS_FILE, _publish_tail_evidence, active_tail_evidence, update_tail
from .universe import load_universe

PRICES = ("open", "high", "low", "close")
KEYS = ["stock", "date"]


def refresh_sources(day: str, verified_through: dict) -> None:
    """Fill missing tail evidence with the existing verified market updater."""
    from . import market_update

    current = pd.Timestamp(day)
    prior_days = [verified_through.get(role) for role in ("hfq", "execution_reference")]
    if not all(prior_days) or verified_through.get("benchmark") != day:
        raise ValueError("尾段补采需要已核验的复权基线和当日沪深 300。")
    if all(value >= day for value in prior_days):
        return
    dates = trading_sessions()
    missing = dates[(dates > pd.Timestamp(min(prior_days))) & (dates <= current)]
    if missing.empty or missing[-1] != current:
        raise ValueError("尾段补采日期与交易日历不一致。")
    start = missing[0].date().isoformat()
    context = create_run_context(task="rag-shadow-market-evidence", as_of_date=day,
                                 config={"from_date": start, "through": day, "verified_through": verified_through})
    staged = context.subdir("data_snapshots", "tail-acquisition")
    with redirect_stdout(sys.stderr):
        acquired = update_tail(start, day, staged)
    if acquired["status"] != "completed":
        raise ValueError("尾段补采未通过原价量和后复权覆盖校验。")
    version = f"{day.replace('-', '')}-shadow-{_sha(staged / 'manifest.json')[:12]}"
    with market_update.update_lock():
        if rag_shadow._data_dates()["data_date"] != day:
            raise ValueError("尾段补采期间原价日线仓已切换。")
        active = _publish_tail_evidence(staged, TAIL_HFQ.parent, version)
    context.write_metadata({"tail_version": active.name, "tail_manifest_sha256": _sha(active / "manifest.json")})


def _numeric_features(current: pd.DataFrame, study: Path, calendar: pd.DatetimeIndex
                      ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use only mature development labels as the initial production memory."""
    end = pd.Timestamp(rag_shadow.DEVELOPMENT_END)
    archive = pd.read_parquet(study, columns=[*sorted(REQUIRED), "rag_candidate_anchor", "rag_summary"],
                              filters=[("date", "<=", end), ("label_end", "<=", end)])
    for column in ("target", "label_end"):
        current[column] = np.nan if column == "target" else pd.NaT
    query_date = current["date"].iloc[0]
    union = pd.concat([archive, current], ignore_index=True)
    augmented, proof, _ = attach_retrieval(union, calendar=calendar[calendar <= query_date], query_dates=[query_date])
    return augmented.loc[augmented["date"].eq(query_date)], proof.loc[proof["mode"].eq("numeric")].copy()


def prepare_bundle(bundle: Path, *, day: str, now: datetime, roster: pd.DataFrame, index_revision: str) -> dict:
    """Validate and publish a single source-aligned day, without fitting or opening holdout outcomes."""
    requested = pd.Timestamp(rag_shadow._day(day))
    now = now.astimezone(rag_shadow.MARKET_TIME)
    if now.date() != requested.date() or now.hour < 15:
        raise ValueError("只能由真实当日收盘后的可信数据生成影子日包。")
    active = active_tail_evidence(TAIL_HFQ.parent)
    if active is None:
        raise ValueError("缺少已核验的尾段复权和成交参考。")
    base = artifact_run_dir(BASELINE_ID, create=False) / "data_snapshots"
    study = artifact_run_dir(rag_shadow.SOURCE_STUDY, create=False) / "data_snapshots" / "feature-panel.parquet"
    calendar_path = latent_api._calendar_path()
    calendar = trading_sessions(calendar_path)
    next_sessions = calendar[calendar > requested]
    if requested not in calendar or next_sessions.empty:
        raise ValueError("交易日历缺少当前交易日或下一交易日。")
    archived = pd.read_parquet(base / "panel.parquet", columns=[
        *KEYS, "exchange", *(f"trade_{price}" for price in PRICES), *PRICES, "volume", "feature_volume", "amount",
        "turnover", "source", "has_trade_price", "prev_trade_close", "provider_preclose",
        "reference_verified", "normalized_volume_units", "amount_from_reference", "market_status", "volatility_20d",
    ])
    benchmark = pd.read_parquet(base / "benchmark.parquet").set_index("date")
    end = archived["date"].max()
    extra_days = calendar[(calendar > end) & (calendar <= requested)]
    if extra_days.empty:
        raise ValueError("生产日包只能使用新增行情日。")
    extended = extend_benchmark(None, day, benchmark)
    raw = _read_tail_bars(None, roster, extra_days)
    raw["date"] = pd.to_datetime(raw["date"], errors="raise")
    hfq = active / "verified_tail_hfq.parquet"
    reference = active / "tail_execution_reference.parquet"
    source_paths = {**_ARCHIVE, "hfq": hfq, "execution_reference": reference,
                    **({"versioned_status": active / STATUS_FILE} if (active / STATUS_FILE).is_file() else {})}
    tail, statuses, _ = _tail_features(archived, raw, extra_days, extended.index, roster, pd.DataFrame(),
                                       source_paths=source_paths)
    # Training used breadth over the dated full market roster, including stocks outside this 120-stock cohort.
    market_roster = load_universe(_ARCHIVE["roster"], _BOARD_POLICY)
    _, breadth, _ = _market_adjusted(hfq, market_roster, extended.index)
    current = tail.loc[tail["date"].eq(requested)].copy()
    current["breadth"] = current["date"].map(breadth)
    trades = current["has_trade_price"].eq(True) & current["trade_open"].gt(0)
    qualified = (
        trades & np.isfinite(current[[*BASE_FEATURES, *EXTRA_FEATURES]]).all(axis=1)
        & ~current["industry"].fillna("").isin(["", "unknown"])
        & ~current["board"].fillna("").isin(["", "unknown"])
    )
    current["signal_eligible"] = qualified
    price_history = pd.concat([archived, tail.loc[tail["date"].lt(requested)], current], ignore_index=True)
    trailing = _trailing_features(price_history, extended["close"])
    structured, _, _ = _structure_enrichment(trailing)
    query, evidence = _attach_rag(structured.loc[structured["date"].eq(requested)], None)
    if evidence["index_revision"] != index_revision or evidence["index_latest_date"] != day:
        raise ValueError("生成期间 RAG 索引版本发生切换。")
    features, retrieval = _numeric_features(query, study, extended.index)

    raw_day = raw.loc[raw["date"].eq(requested)].set_index("stock").reindex(roster.index)
    raw_day["date"] = requested
    has_trade = raw_day["has_trade_price"].eq(1) & raw_day["trade_open"].gt(0) & raw_day["volume"].gt(0)
    official = statuses.loc[statuses["date"].eq(requested)].set_index("stock")
    raw_day["has_trade_price"] = has_trade
    raw_day["source"] = raw_day["source"].fillna(official["source"]).fillna("raw_warehouse_missing_row")
    raw_day["market_status"] = official["market_status"].reindex(roster.index).fillna("unknown")
    if raw_day.loc[has_trade, "market_status"].ne("unknown").any():
        raise ValueError("逐股交易状态与原价量证据冲突。")
    raw_day.loc[has_trade, "market_status"] = "tradable"
    for price in PRICES:
        raw_day[price] = raw_day[f"trade_{price}"].where(has_trade)
    raw_day = raw_day.reset_index()[[*KEYS, "has_trade_price", "market_status", "source", *PRICES]]

    feature_day = features.set_index("stock").reindex(roster.index)
    feature_day["date"] = requested
    feature_day["signal_eligible"] = feature_day["signal_eligible"].eq(True)
    feature_day["ineligible_reason"] = "缺少合格的复权、流动性或分类特征。"
    feature_day.loc[~has_trade, "ineligible_reason"] = "原价数据无成交，或股票状态缺少可用证据。"
    feature_day.loc[feature_day["signal_eligible"], "ineligible_reason"] = ""
    feature_columns = [*KEYS, "signal_eligible", "ineligible_reason", "industry", "board", "rag_start",
                       *MODEL_PRICE_FEATURES, *STRUCTURE_FEATURES, *NUMERIC_FEATURES]
    execution = pd.read_parquet(reference)
    adjustment = pd.read_parquet(hfq)

    def select_day(frame: pd.DataFrame) -> pd.DataFrame:
        days = pd.to_datetime(frame["date"], errors="raise")
        return frame.assign(date=days).loc[days.eq(requested) & frame["stock"].isin(roster.index)].copy()

    execution = select_day(execution).rename(columns={"preclose": "provider_preclose"})
    execution = execution.merge(current[[*KEYS, "prev_trade_close"]], on=KEYS, how="left", validate="one_to_one")
    benchmark_day = extended.loc[[requested], ["open", "close"]].rename_axis("date").reset_index()
    tables = {"raw": raw_day, "hfq": select_day(adjustment), "execution_reference": execution,
              "benchmark": benchmark_day.assign(stock="000300.SH"), "calendar": pd.read_csv(calendar_path),
              "feature_panel": feature_day.reset_index()[feature_columns], "retrieval": retrieval}
    if active_tail_evidence(TAIL_HFQ.parent) != active:
        raise ValueError("准备日包时已核验复权档发生切换。")
    bundle.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, table in tables.items():
        path = bundle / f"{name}.parquet"
        _write_table(path, table)
        files[name] = {"path": path.name, "sha256": _sha(path)}
    manifest = {
        "schema": BUNDLE_SCHEMA, "date": day, "available_at": now.isoformat(timespec="seconds"),
        "next_session": next_sessions[0].date().isoformat(), "index_day": day, "index_revision": index_revision,
        "roster": sorted(roster.index), "files": files,
        "source_versions": {
            "raw": files["raw"]["sha256"], "hfq": _sha(active / "manifest.json"),
            "execution_reference": _sha(active / "manifest.json"), "calendar": _sha(calendar_path),
            "benchmark": files["benchmark"]["sha256"], "feature_panel": _sha(base / "panel.parquet"),
            "retrieval": _sha(study),
        },
        "retrieval_development_end": rag_shadow.DEVELOPMENT_END,
    }
    write_json(bundle / "manifest.json", manifest)
    try:
        load_daily_bundle(bundle, day=day, roster=sorted(roster.index), index_revision=index_revision, index_day=day)
    except (OSError, KeyError, TypeError, ValueError):
        (bundle / "manifest.json").unlink(missing_ok=True)
        raise
    return manifest
