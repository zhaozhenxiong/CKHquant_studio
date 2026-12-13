"""Sector feature archives, auditable candidate drill-downs, and read-only API payloads."""

from __future__ import annotations

from datetime import date
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from urllib.parse import parse_qs, unquote

import numpy as np
import pandas as pd

from my_strategy.latent_quant.sector_features import (
    build_native_sector_daily, build_sector_daily, strategy_confirmation, summarize_selection_candidates,
)

from . import expert_replay_window, latent_api
from .capco_industry_names import CAPCO_INDUSTRY_NAMES
from .runner import _write_table, write_json


COUNT_FIELDS = ("qualified_count", "purchase_candidate_count", "target_count", "buy_intent_count", "order_count", "fill_count")
FEATURE_FIELDS = (
    "open", "high", "low", "close", "ma20", "ma60", "ma20_slope_5d", "return_1d", "return_5d", "return_20d", "return_60d",
    "relative_strength_20d", "breadth_above_ma20", "advance_ratio", "new_high_20d_count", "new_low_20d_count",
    "volatility_20d", "drawdown_60d", "sector_amount", "market_amount_share", "amount_change_1d", "amount_change_5d",
    "amount_ma5", "amount_ma20", "activity_ratio", "turnover_median", "turnover_coverage", "constituent_count",
    "price_participant_count", "suspended_count", "missing_price_count", "unclassified_count", "price_trend",
    "breadth_trend", "relative_strength_trend", "market_trend_score", "strong_up_resonance", "strong_down_resonance",
    "resonance_state",
)


def sector_key(industry: str) -> str:
    return sha256(industry.encode("utf-8")).hexdigest()[:12]


def _pool_breadth(market: pd.DataFrame, sessions: pd.DatetimeIndex, memberships: pd.DataFrame) -> pd.DataFrame:
    from .fuyao_sector import apply_membership_snapshots

    price = pd.to_numeric(market["close"], errors="coerce")
    valid = np.isfinite(price) & price.gt(0)
    if "has_trade_price" in market:
        valid &= market["has_trade_price"].eq(True)
    if "market_status" in market:
        valid &= ~market["market_status"].isin(("suspended", "delisted", "closed"))
    closes = market.assign(close=price.where(valid)).pivot(index="date", columns="stock", values="close").reindex(sessions)
    average = closes.rolling(20, min_periods=20).mean()
    above = closes.gt(average).astype(float).where(closes.notna() & average.notna())
    members = apply_membership_snapshots(market[["date", "stock"]], memberships)
    members = members.loc[members["industry"].ne("unknown")].copy()
    if members.empty:
        return pd.DataFrame(columns=["date", "industry", "constituent_count", "price_participant_count", "breadth_above_ma20"])
    dates = above.index.get_indexer(members["date"])
    stocks = above.columns.get_indexer(members["stock"])
    if (dates < 0).any() or (stocks < 0).any():
        raise ValueError("时点行业成分与冻结个股行情的交易日或股票键不一致。")
    members["above_ma20"] = above.to_numpy()[dates, stocks]
    return members.groupby(["date", "industry"], as_index=False).agg(
        constituent_count=("stock", "size"),
        price_participant_count=("above_ma20", "count"),
        breadth_above_ma20=("above_ma20", "mean"),
    )


def _benchmark_close(benchmark: pd.Series, sessions: pd.DatetimeIndex) -> pd.Series:
    if isinstance(benchmark, pd.DataFrame):
        if "close" not in benchmark:
            raise ValueError("板块特征缺少沪深300基准收盘价。")
        close = benchmark["close"]
    else:
        close = benchmark
    close = pd.to_numeric(close, errors="coerce")
    close.index = pd.to_datetime(close.index)
    close = close.reindex(sessions)
    if not np.isfinite(close.to_numpy(dtype=float)).all() or not close.gt(0).all():
        raise ValueError("板块特征缺少完整、为正的沪深300基准收盘价。")
    return close.rename("benchmark_close")


def _figure(industry: str, frame: pd.DataFrame, destination: Path, *, native: bool = False) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    data = frame.reset_index(drop=True)
    x = np.arange(len(data))
    days = pd.to_datetime(data["date"])
    blue, orange, aqua, danger, neutral = "#2a78d6", "#eb6834", "#1baf7a", "#b4232a", "#898781"
    with plt.rc_context({
        "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False, "figure.facecolor": "#fcfdfa", "savefig.facecolor": "#fcfdfa",
        "text.color": "#182522", "axes.labelcolor": "#566760",
    }):
        figure, axes = plt.subplots(6, 1, figsize=(15, 19), sharex=True)
        figure.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.06, hspace=0.32)
        title = f"{industry} · 同花顺原生行业指数（价格与相对强度趋势）" if native else f"{industry} · 等权合成指数与趋势共振（研究指标，非可交易价格）"
        figure.suptitle(title, x=0.07, ha="left", fontsize=18, weight="bold")
        price = axes[0]
        valid = data[["open", "high", "low", "close"]].notna().all(axis=1)
        for position, row in data.loc[valid].iterrows():
            color = danger if row["close"] >= row["open"] else aqua
            price.vlines(position, row["low"], row["high"], color=color, linewidth=0.8)
            price.vlines(position, min(row["open"], row["close"]), max(row["open"], row["close"]), color=color, linewidth=3)
        price.plot(x, data["ma20"], label="MA20", color=orange, linewidth=1.6)
        price.plot(x, data["ma60"], label="MA60", color=blue, linewidth=1.6)
        price.plot(x, data["benchmark_normalized"], label="沪深300（同基期）", color=neutral, linewidth=1.4, linestyle="--")
        for state, color, label in (("strong_up", danger, "强上升共振"), ("strong_down", aqua, "强下降共振")):
            mask = data["resonance_state"].eq(state)
            if mask.any():
                boundaries = np.diff(np.r_[False, mask.to_numpy(), False].astype(int))
                for start, end in zip(np.flatnonzero(boundaries == 1), np.flatnonzero(boundaries == -1), strict=True):
                    price.axvspan(start - 0.5, end - 0.5, color=color, alpha=0.08)
                price.plot([], [], color=color, alpha=0.2, linewidth=8, label=label)
        price.legend(loc="upper left", frameon=False, ncol=3)
        price.set_ylabel("同花顺行业指数" if native else "等权合成指数")
        axes[1].bar(x, data["sector_amount"], color=blue, width=0.72, label="板块成交额")
        axes[1].plot(x, data["amount_ma5"], color=orange, linewidth=1.5, label="成交额 MA5")
        axes[1].plot(x, data["amount_ma20"], color=aqua, linewidth=1.5, label="成交额 MA20")
        axes[1].legend(loc="upper left", frameon=False, ncol=3)
        axes[1].set_ylabel("成交额（元）")
        axes[2].plot(x, data["activity_ratio"], color=aqua, linewidth=1.7, label="活跃度 MA5/MA20")
        axes[2].axhline(1, color=neutral, linewidth=1, linestyle="--")
        axes[2].legend(loc="upper left", frameon=False)
        breadth_label = "历史成分宽度不可用（不使用当前成分回填）" if native else "成分股高于各自 MA20 比例"
        axes[3].plot(x, data["breadth_above_ma20"], color=blue, linewidth=1.7, label=breadth_label)
        if native:
            axes[3].text(0.5, 0.5, "无历史成分宽度，不显示 60%／40% 共振阈值", transform=axes[3].transAxes, ha="center", color=neutral)
        else:
            axes[3].axhline(0.6, color=orange, linewidth=1, linestyle="--")
            axes[3].axhline(0.4, color=danger, linewidth=1, linestyle="--")
        axes[3].yaxis.set_major_formatter(PercentFormatter(1))
        axes[3].set_ylim(0, 1)
        axes[3].legend(loc="upper left", frameon=False)
        width = 0.38
        axes[4].bar(x - width / 2, data.get("purchase_candidate_count", 0), width=width, color=aqua, label="Top-N 购买候选")
        axes[4].bar(x + width / 2, data.get("target_count", 0), width=width, color=orange, label="实际目标")
        if native and data[["purchase_candidate_count", "target_count"]].isna().all().all():
            axes[4].text(0.5, 0.5, "无点时成分，实际候选保留在未分类桶", transform=axes[4].transAxes, ha="center", color=neutral)
        axes[4].legend(loc="upper left", frameon=False)
        axes[4].set_ylabel("股票数")
        axes[5].plot(x, data["market_trend_score"], color=blue, linewidth=1.5, drawstyle="steps-mid", label="市场趋势分")
        axes[5].axhline(0, color=neutral, linewidth=1)
        axes[5].set_yticks(range(-2, 3) if native else range(-3, 4))
        axes[5].set_ylim(-2.3, 2.3) if native else axes[5].set_ylim(-3.3, 3.3)
        axes[5].legend(loc="upper left", frameon=False)
        ticks = np.unique(np.linspace(0, max(0, len(data) - 1), min(10, len(data)), dtype=int))
        axes[5].set_xticks(ticks, [days.iloc[index].strftime("%Y-%m-%d") for index in ticks], rotation=25, ha="right")
        for axis in axes:
            axis.grid(axis="y", color="#e7ede8", linewidth=0.7)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
        figure.savefig(destination.with_suffix(".png"), dpi=140)
        figure.savefig(destination.with_suffix(".svg"))
        plt.close(figure)


def write_sector_artifacts(
    root: Path, frame: pd.DataFrame, benchmark: pd.Series | pd.DataFrame,
    selection_candidates: pd.DataFrame, sector_candidates: pd.DataFrame,
    *, provider: str = "capco", include_figures: bool = True, snapshot_identity: dict | None = None,
) -> dict:
    """Build read-only market features and figures from the same frozen replay inputs."""
    required = {"date", "stock", "industry", "open", "high", "low", "close", "amount"}
    if not required.issubset(frame.columns) or frame.empty:
        report = {"status": "unavailable", "reason": "冻结面板缺少板块计算所需的后复权行情或行业字段。"}
        write_json(root / "reports/sector_resonance.json", report)
        return report
    if provider not in {"capco", "ths_fuyao"}:
        raise ValueError("未知板块数据提供方")
    market = frame.copy()
    market["date"] = pd.to_datetime(market["date"], errors="raise")
    sessions = pd.DatetimeIndex(sorted(market["date"].unique()))
    close = _benchmark_close(benchmark, sessions)
    native = provider == "ths_fuyao"
    snapshot_record = None
    breadth_scope = None
    if native:
        from .fuyao_sector import apply_membership_snapshots, load_latest_snapshot, load_snapshot

        snapshot = load_snapshot(snapshot_identity) if snapshot_identity else load_latest_snapshot()
        native_daily = snapshot["daily"].copy()
        native_daily["date"] = pd.to_datetime(native_daily["date"], errors="raise")
        if not native_daily["date"].isin(sessions).any():
            raise ValueError("同花顺冻结快照与本地回测交易日没有交集")
        benchmark_index = pd.DatetimeIndex(pd.to_datetime(benchmark.index)).sort_values()
        warmup = benchmark_index[benchmark_index < sessions[0]][-65:]
        native_sessions = warmup.union(sessions).sort_values()
        native_close = _benchmark_close(benchmark, native_sessions)
        sector = build_native_sector_daily(native_daily, native_close, sessions=native_sessions)
        sector = sector.loc[sector["date"].isin(sessions)].copy()
        if snapshot_identity is not None:
            breadth = _pool_breadth(market, sessions, snapshot["memberships"])
            if not breadth.empty:
                columns = ["constituent_count", "price_participant_count", "breadth_above_ma20"]
                sector = sector.drop(columns=columns).merge(
                    breadth, on=["date", "industry"], how="outer", validate="one_to_one",
                )
                breadth_scope = "point_in_time_replay_universe"
        selection = apply_membership_snapshots(selection_candidates, snapshot["memberships"])
        rebalances = sector_candidates.loc[sector_candidates["is_rebalance"].astype(bool), "date"].unique()
        candidates = summarize_selection_candidates(selection, sessions=sessions, rebalance_dates=rebalances)
        snapshot_record = {
            "snapshot": snapshot["root"].name,
            "observed_at": snapshot["manifest"]["observed_at"],
            "effective_from": snapshot["manifest"]["effective_from"],
            "manifest_sha256": sha256((snapshot["root"] / "manifest.json").read_bytes()).hexdigest(),
            "catalog_rows": snapshot["manifest"]["catalog_rows"],
            "classified_stocks": snapshot["manifest"]["classified_stocks"],
        }
    else:
        sector = build_sector_daily(market, close, sessions=sessions)
        sector["industry_name"] = sector["industry"].map(CAPCO_INDUSTRY_NAMES).fillna(sector["industry"])
        selection = selection_candidates.copy()
        candidates = sector_candidates.copy()
    sector["benchmark_close"] = sector["date"].map(close)
    sector = sector.sort_values(["industry", "date"], kind="stable")
    sector["benchmark_normalized"] = sector.groupby("industry", sort=False)["benchmark_close"].transform(
        lambda values: values / values.dropna().iloc[0] if values.notna().any() else np.nan,
    )
    first_close = sector.groupby("industry", sort=False)["close"].transform(lambda values: values.dropna().iloc[0] if values.notna().any() else np.nan)
    sector["benchmark_normalized"] = sector["benchmark_normalized"] * first_close

    candidates["date"] = pd.to_datetime(candidates["date"], errors="raise")
    candidates = strategy_confirmation(candidates)
    feature_dir = root / "features"
    figure_dir = root / "reports/figures"
    feature_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    _write_table(feature_dir / "sector_daily.parquet", sector)
    sector.to_csv(feature_dir / "sector_daily.csv", index=False, encoding="utf-8-sig")
    _write_table(feature_dir / "sector_candidate_daily.parquet", candidates)
    if native:
        _write_table(feature_dir / "sector_selection_candidates.parquet", selection)
    figures = {}
    for industry in sorted(sector.loc[sector["industry"].ne("unknown"), "industry"].unique()):
        industry_rows = sector.loc[sector["industry"].eq(industry)]
        industry_name = str(industry_rows["industry_name"].dropna().iloc[0]) if industry_rows["industry_name"].notna().any() else industry
        if not include_figures:
            figures[industry] = {"key": sector_key(industry), "name": industry_name, "rows": len(industry_rows)}
            continue
        rows = industry_rows.merge(
            candidates.loc[candidates["industry"].eq(industry), ["date", "industry", *COUNT_FIELDS, "selection_reason", "strategy_confirmation"]
                if "strategy_confirmation" in candidates else ["date", "industry", *COUNT_FIELDS, "selection_reason"]],
            on=["date", "industry"], how="left", validate="one_to_one",
        )
        without_membership = rows["selection_reason"].isna()
        rows.loc[without_membership, "selection_reason"] = "NO_POINT_IN_TIME_MEMBERSHIP" if native else "NO_CANDIDATE_ROWS"
        if "strategy_confirmation" in rows:
            rows.loc[without_membership, "strategy_confirmation"] = "insufficient"
        if rows.empty:
            continue
        key = sector_key(industry)
        rows.to_csv(figure_dir / f"sector_{key}_chart_data.csv", index=False, encoding="utf-8-sig")
        _figure(f"{industry_name} · {industry}" if industry_name != industry else industry,
                rows, figure_dir / f"sector_{key}", native=native)
        figures[industry] = {
            "key": key, "name": industry_name, "rows": len(rows),
            "png": f"reports/figures/sector_{key}.png", "svg": f"reports/figures/sector_{key}.svg",
            "csv": f"reports/figures/sector_{key}_chart_data.csv",
        }
    report = {
        "status": "available", "schema_version": 2, "market_basis": "native_archive",
        "provider": provider,
        "price_basis": "ths_native_index" if native else "equal_weight_adjusted",
        "classification": "ths_fuyao_observed_snapshots" if native else "point_in_time_capco",
        "snapshot": snapshot_record, "breadth_scope": breadth_scope,
        "synthetic_index_notice": (
            ("同花顺原生行业指数。宽度仅覆盖有点时证据的回测股票池，分母为当日可计算 MA20 的匹配股票。"
             if breadth_scope else "同花顺原生行业指数使用真实指数行情；历史成分宽度不可用，不以当前成分回填。")
            if native else "等权合成指数仅供研究，不是可交易价格；成交额变化不是主力净流入。"
        ),
        "resonance_rule": {
            "price": "close>MA20>MA60 and positive MA20 five-session slope; strict reverse for down",
            "breadth": ("point-in-time replay universe; no breadth contribution to native trend score" if breadth_scope else
                        "unavailable_without_point_in_time_constituents" if native else "above-MA20 breadth >=60% / <=40%"),
            "relative_strength": "20-session sector minus CSI300 return",
            "strong": "disabled_without_historical_breadth" if native else "market trend score +/-3 and amount MA5/MA20 >=1",
            "strategy_confirmation": "separate layer; never changes market score",
        },
        "sector_rows": len(sector), "industries": figures,
        "candidate_rows": len(selection), "candidate_daily_rows": len(candidates),
        "first_date": str(sector["date"].min().date()), "last_date": str(sector["date"].max().date()),
    }
    write_json(root / "reports/sector_resonance.json", report)
    return report


def _clean(value):
    if isinstance(value, pd.DataFrame):
        return _records(value)
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    return value


def _records(frame: pd.DataFrame) -> list[dict]:
    return [_clean(row) for row in frame.to_dict(orient="records")]


def _archive(run_id: str, account: str) -> tuple[Path, dict, str]:
    if account != "full_pool":
        raise latent_api.RouteError(400, "invalid_sector_account", "板块候选目前仅提供全池账户。")
    root = latent_api._run_folder(run_id)
    try:
        status = latent_api._read(root / "status.json")
        report = latent_api._read(root / "reports/expert_stock_replay.json")
    except (OSError, ValueError) as error:
        raise latent_api.RouteError(404, "unknown_sector_run", "没有此已完成的组合回测。") from error
    if root.name != run_id or status.get("status") != "completed" or report.get("run", {}).get("run_id") != run_id:
        raise latent_api.RouteError(404, "unknown_sector_run", "没有此已完成的组合回测。")
    if report.get("mode") in {"expert_watchlist", "expert_independent_stock"}:
        if not report.get("accounts", {}).get("full_pool", {}).get("downloads"):
            raise latent_api.RouteError(404, "unknown_sector_account", "此运行没有全池账户。")
        prefix = f"full_pool_{report['source']['cost']}"
    elif report.get("mode") == "expert_portfolio":
        prefix = f"{report['source']['arm']}_{report['source']['cost']}"
    else:
        raise latent_api.RouteError(404, "unknown_sector_run", "此运行不是全市场组合回测。")
    return root, report, prefix


def _tables(root: Path, prefix: str, view_root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, bool]:
    view_root = view_root or root
    report = json.loads((view_root / "reports/sector_resonance.json").read_text(encoding="utf-8"))
    native = report.get("provider") == "ths_fuyao"
    selection_path = (view_root / "features/sector_selection_candidates.parquet" if native else
                      root / f"backtests/custom/{prefix}_selection_candidates.parquet")
    sector_path = view_root / "features/sector_daily.parquet"
    candidates_path = view_root / "features/sector_candidate_daily.parquet"
    sector = pd.read_parquet(sector_path) if sector_path.is_file() else pd.DataFrame(
        columns=["date", "industry", "industry_name", *FEATURE_FIELDS],
    )
    has_candidates = selection_path.is_file() and candidates_path.is_file()
    selection = pd.read_parquet(selection_path) if has_candidates else pd.DataFrame(columns=["date", "industry", "selection_reason"])
    candidates = pd.read_parquet(candidates_path) if has_candidates else pd.DataFrame(
        columns=["date", "industry", *COUNT_FIELDS, "selection_reason", "strategy_confirmation", "is_rebalance"]
    )
    if "is_rebalance" not in candidates:
        candidates["is_rebalance"] = None
    for frame in (sector, selection, candidates):
        frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    if has_candidates:
        _reconcile(selection, candidates)
    return sector, selection, candidates, report, has_candidates


def _reconcile(selection: pd.DataFrame, candidates: pd.DataFrame) -> None:
    actual = selection.assign(
        qualified_count=selection["qualified"].astype(bool).astype(int),
        purchase_candidate_count=selection["purchase_candidate"].astype(bool).astype(int),
        target_count=selection["target_weight"].fillna(0).gt(0).astype(int),
        buy_intent_count=selection["intent_side"].eq("BUY").astype(int),
    ).groupby(["date", "industry"], as_index=False)[list(COUNT_FIELDS)].sum()
    expected = candidates[["date", "industry", *COUNT_FIELDS]].copy()
    merged = expected.merge(actual, on=["date", "industry"], how="outer", suffixes=("_expected", "_actual"), indicator=True)
    if merged["_merge"].ne("both").any():
        raise ValueError("板块候选合计与全市场逐股账本不一致。")
    for field in COUNT_FIELDS:
        if not merged[f"{field}_expected"].fillna(0).eq(merged[f"{field}_actual"].fillna(0)).all():
            raise ValueError(f"板块候选合计与全市场账本不一致：{field}。")


def _unavailable(run_id: str, industry: str | None, reason: str) -> dict:
    result = {"run_id": run_id, "status": "unavailable", "reason": reason, "downloads": {}}
    if industry is not None:
        result.update(industry=industry, series=[])
    return result


def _downloads(run_id: str, prefix: str, *, native: bool = False, view: str = "archived") -> dict:
    base = f"/api/expert/replays/{run_id}/downloads"
    marker = "" if view == "archived" else f"sector-view--{view}--"
    return {
        "sector_daily": f"{base}/{marker}sector_daily.csv",
        "selection_candidates": f"{base}/{marker}sector_selection_candidates.parquet" if native else f"{base}/custom--{prefix}_selection_candidates.parquet",
        "sector_candidates": f"{base}/{marker}sector_candidate_daily.parquet" if native or marker else f"{base}/custom--{prefix}_sector_candidate_daily.parquet",
        "report": f"{base}/{marker}sector_resonance.json",
    }


def _filters(query: str, *, chart: bool = False) -> dict:
    allowed = {"account", "date", "view"} | ({"start", "end"} if chart else set())
    try:
        values = parse_qs(query, max_num_fields=len(allowed))
        if set(values) - allowed or any(len(items) != 1 for items in values.values()):
            raise ValueError("invalid filters")
        result = {key: items[0] for key, items in values.items()}
        if result.get("view", "archived") not in {"archived", "capco", "ths_verified"}:
            raise ValueError("invalid sector view")
        for key in ("date", "start", "end"):
            value = result.get(key, "")
            if value and date.fromisoformat(value).isoformat() != value:
                raise ValueError("invalid date")
        if result.get("start") and result.get("end") and result["start"] > result["end"]:
            raise ValueError("invalid range")
        return result
    except ValueError as error:
        raise latent_api.RouteError(400, "invalid_sector_filter", "板块账户或日期筛选不合法。") from error


def _resolve_window(root: Path, replay: dict) -> expert_replay_window.ReplayWindow:
    try:
        return expert_replay_window.resolve(root, replay)
    except (OSError, ValueError, KeyError, TypeError, latent_api.RouteError) as error:
        raise latent_api.RouteError(409, "archive_range_unavailable", "此回放缺少可核验的全池日账本。") from error


def _selected(filters: dict, window: expert_replay_window.ReplayWindow) -> str:
    day = filters.get("date") or window.end
    if day not in window.sessions:
        raise latent_api.RouteError(400, "unknown_sector_date", "所选日期不在实际回测区间的全池日账本中。")
    return day


def _available_range(sector: pd.DataFrame, candidates: pd.DataFrame) -> dict:
    dates = sector["date"] if not sector.empty else candidates["date"]
    return {"start": dates.min(), "end": dates.max()} if not dates.empty else {"start": None, "end": None}


def _display_name(industry: str, archived_name: str | None, *, native: bool) -> str:
    if archived_name and archived_name != industry:
        return archived_name
    return industry if native else CAPCO_INDUSTRY_NAMES.get(industry, industry)


def _rebalance_days(replay: dict, window: expert_replay_window.ReplayWindow) -> set[pd.Timestamp] | None:
    """The strategy cadence is aligned to the account ledger, including its final day."""
    interval = (replay.get("source", {}).get("selection_policy") or {}).get("rebalance_days")
    if type(interval) is int and interval > 0:
        return set(pd.to_datetime(window.ledger_dates[::interval]))
    return None


def _view(root: Path, replay: dict, prefix: str, requested: str | None) -> tuple[Path, dict]:
    archived = replay.get("sector_resonance") or {}
    native = (archived.get("provider") or replay.get("source", {}).get("sector_provider")) == "ths_fuyao"
    locations = {"archived": (root, "原始归档 · 同花顺" if native else "原始行业归档")}
    if native:
        from .expert_sector_view import resolve_sector_view

        for key, label in (("ths_verified", "同花顺 · 已核验补齐"), ("capco", "CAPCO · 点时等权合成")):
            try:
                derived = resolve_sector_view(root, replay, prefix, view=key)
            except (OSError, ValueError) as error:
                if requested == key:
                    raise latent_api.RouteError(409, "sector_view_invalid", "该行业派生视图的证据未通过校验。") from error
                continue
            if derived is not None:
                locations[key] = (derived, label)
    selected = requested or ("ths_verified" if "ths_verified" in locations else "archived")
    if selected not in locations:
        raise latent_api.RouteError(404, "unknown_sector_view", "此回放没有此行业视图。")
    return locations[selected][0], {
        "view": selected,
        "available_views": [{"id": key, "label": label} for key, (_, label) in locations.items()],
    }


def _coverage(sector: pd.DataFrame, candidates: pd.DataFrame, dates: pd.DatetimeIndex, *, native: bool) -> dict:
    sector = sector.loc[sector["date"].isin(dates)]
    candidates = candidates.loc[candidates["date"].isin(dates)]
    sources = {
        "price": (sector.loc[sector["close"].notna(), "date"], "部分交易日缺少行业行情。"),
        "breadth": (sector.loc[sector["breadth_above_ma20"].notna(), "date"],
                    "部分交易日缺少时点成分或有效价格。" if native else "部分交易日缺少足量个股历史价格。"),
        "candidates": (candidates.loc[candidates["purchase_candidate_count"].notna(), "date"],
                       "部分交易日缺少该口径候选证据。"),
    }
    result = {}
    for key, (values, reason) in sources.items():
        count = values.nunique()
        result[key] = {"start": values.min(), "end": values.max(), "sessions": count,
                       "reason": reason if count < len(dates) else None}
    return result


def _availability(row: dict) -> dict:
    return {
        "price": "available" if row.get("close") is not None else "missing",
        "breadth": "available" if row.get("breadth_above_ma20") is not None else "missing",
        "candidates": "available" if row.get("purchase_candidate_count") is not None else (
            "membership_unavailable" if row.get("selection_reason") == "NO_POINT_IN_TIME_MEMBERSHIP" else "missing"
        ),
    }


def _resonance_evidence(row: dict, *, native: bool) -> dict:
    has_close = row.get("close") is not None
    price = has_close and all(row.get(key) is not None for key in ("ma20", "ma60", "ma20_slope_5d"))
    relative_strength = row.get("relative_strength_20d") is not None
    breadth = row.get("breadth_above_ma20") is not None
    activity = row.get("activity_ratio") is not None
    required = (
        ("MISSING_PRICE", has_close), ("MISSING_PRICE_WARMUP", price),
        ("MISSING_RELATIVE_STRENGTH", relative_strength), ("MISSING_BREADTH", breadth),
        ("MISSING_ACTIVITY", activity),
    )
    reason = next((key for key, available in required if not available), None)
    status = "unavailable" if reason else "available"
    if native and price and relative_strength:
        status = "native_trend_only"
        reason = reason or "NATIVE_FULL_RESONANCE_DISABLED"
    return {"status": status, "reason": reason, "price": price, "relative_strength": relative_strength,
            "breadth": breadth, "activity": activity}


def _execution_totals(root: Path, report: dict, day: str, calendar: tuple[str, ...]) -> dict:
    """Count actual execution/attempt-date ledger rows, independent of the signal cohort."""
    from .expert_replay_archive import read_ledger

    ledger_id = report.get("accounts", {}).get("full_pool", {}).get("ledger_run_id")
    counts = {}
    for name, kind in (("order_count", "orders"), ("fill_count", "trades")):
        try:
            ledger = read_ledger(root, report, "full_pool", kind)
            if not ledger["date"].isin(calendar).all() or (
                ledger_id and not ledger["run_id"].eq(ledger_id).fillna(False).all()
            ):
                raise ValueError("执行账本与已封存的全池运行或交易日不一致。")
            counts[name] = int(ledger["date"].eq(day).sum())
        except (KeyError, OSError, TypeError, ValueError, latent_api.RouteError):
            counts[name] = None
    missing = sum(value is None for value in counts.values())
    return {"date": day, "status": ("available", "partial", "unavailable")[missing], **counts}


def overview(run_id: str, query: str) -> dict:
    filters = _filters(query)
    root, replay, prefix = _archive(run_id, filters.get("account", "full_pool"))
    window = _resolve_window(root, replay)
    view_root, view = _view(root, replay, prefix, filters.get("view"))
    day = _selected(filters, window)
    selected = pd.Timestamp(day)
    context = {"date": selected, "dates": window.sessions, "summary_date": window.end,
               "execution_totals": _execution_totals(root, replay, day, window.ledger_dates), **window.describe(), **view}
    try:
        sector, selection, candidates, report, has_candidates = _tables(root, prefix, view_root)
    except FileNotFoundError as error:
        return _clean(_unavailable(run_id, None, str(error)) | {"sectors": [], "candidate_status": "unavailable", **context})
    candidate_day = candidates.loc[candidates["date"].eq(selected)]
    observed = pd.DatetimeIndex(window.sessions)
    observed_sector = sector.loc[sector["date"].isin(observed)]
    observed_candidates = candidates.loc[candidates["date"].isin(observed)]
    known_industries = set(observed_sector["industry"].dropna()) | set(observed_candidates["industry"].dropna())
    archived_names = report.get("industries", {})
    previous_rebalance = candidates.loc[
        candidates["is_rebalance"].eq(True) & candidates["date"].lt(selected) & candidates["date"].isin(observed), "date",
    ].max()
    complete_empty = has_candidates and candidates.empty
    candidate_available = complete_empty or not candidate_day.empty
    features = sector.loc[sector["date"].eq(selected)]
    daily = candidate_day.merge(features, on=["date", "industry"], how="outer", validate="one_to_one", indicator=True)
    without_membership = daily["_merge"].eq("right_only")
    daily.loc[without_membership, "selection_reason"] = "NO_CANDIDATE_EVIDENCE" if not candidate_available else (
        "NO_POINT_IN_TIME_MEMBERSHIP" if report.get("provider") == "ths_fuyao" else "NO_CANDIDATE_ROWS"
    )
    daily.loc[without_membership, "strategy_confirmation"] = "insufficient"
    if complete_empty:
        daily[list(COUNT_FIELDS)] = 0
    day_reasons = selection.loc[selection["date"].eq(selected), "selection_reason"]
    terminal = selected.strftime("%Y-%m-%d") == window.end and day_reasons.eq("END_OF_EVALUATION").any()
    schedule = _rebalance_days(replay, window)
    archived_rebalance = candidate_day["is_rebalance"].dropna().unique()
    rebalance_due = None
    if not candidate_day.empty:
        if schedule is not None:
            rebalance_due = selected in schedule
        elif not terminal and len(archived_rebalance) == 1:
            rebalance_due = bool(archived_rebalance[0])
    if terminal:
        daily.loc[daily["selection_reason"].eq("NOT_REBALANCE_DAY"), "selection_reason"] = "END_OF_EVALUATION"
    daily = daily.drop(columns="_merge")
    native = report.get("provider") == "ths_fuyao"
    catalog = [{"industry": industry, "industry_name": _display_name(
        industry, archived_names.get(industry, {}).get("name"), native=native,
    )} for industry in sorted(known_industries)]
    previous_price = observed_sector.loc[
        observed_sector["date"].lt(selected) & observed_sector["close"].notna(), "date",
    ].max()
    recent = observed[observed <= selected][-30:]
    histories = {
        industry: history.set_index("date")["close"]
        for industry, history in observed_sector.loc[observed_sector["date"].isin(recent)].groupby("industry", sort=False)
    }
    rows = []
    for row in _records(daily):
        industry = row["industry"]
        name = row.get("industry_name") or archived_names.get(industry, {}).get("name")
        row["industry_name"] = _display_name(industry, name, native=native)
        row["availability"] = _availability(row)
        row["resonance_evidence"] = _resonance_evidence(row, native=native)
        row["sparkline"] = []
        if (history := histories.get(industry)) is not None:
            prices = history.reindex(recent)
            known = prices.dropna()
            if not known.empty:
                row["sparkline"] = _records(pd.DataFrame({"date": recent, "value": prices.to_numpy() / known.iloc[0]}))
        rows.append(row)
    totals = {field: int(candidate_day[field].fillna(0).sum()) if candidate_available else None for field in COUNT_FIELDS}
    notice = report.get("synthetic_index_notice", "等权合成指数仅供研究；成交额变化不是主力净流入；候选与目标分开计数。")
    return _clean({
        "run_id": run_id, "account": "full_pool", "status": "unavailable" if daily.empty else "available",
        "reason": "所选交易日没有封存的板块行情或候选。" if daily.empty else None,
        **context, "available_range": _available_range(sector, candidates), "coverage": _coverage(sector, candidates, observed, native=native),
        "candidate_status": "available" if candidate_available else "unavailable",
        "market_status": "available" if features["close"].notna().any() else "unavailable",
        "decision_reason": "END_OF_EVALUATION" if terminal else None,
        "rebalance_due": rebalance_due, "previous_rebalance_date": previous_rebalance,
        "industry_catalog": catalog, "previous_price_date": previous_price,
        "market_basis": "native_archive", "provider": report.get("provider", "capco"),
        "classification": report.get("classification", "point_in_time_capco"),
        "price_basis": report.get("price_basis", "equal_weight_adjusted"), "snapshot": report.get("snapshot"),
        "notice": notice, "breadth_scope": report.get("breadth_scope"),
        "resonance_basis": "ths_native_trend" if native else "capco_full",
        "totals": totals, "sectors": rows, "downloads": _downloads(run_id, prefix, native=native, view=view["view"]),
    })


def _industry(value: str) -> str:
    industry = unquote(value)
    if not industry or len(industry) > 160 or "/" in industry or "\\" in industry or industry in {".", ".."}:
        raise latent_api.RouteError(400, "invalid_industry", "行业名称不合法。")
    return industry


def chart(run_id: str, industry_value: str, query: str) -> dict:
    industry = _industry(industry_value)
    filters = _filters(query, chart=True)
    root, replay, prefix = _archive(run_id, filters.get("account", "full_pool"))
    window = _resolve_window(root, replay)
    view_root, view = _view(root, replay, prefix, filters.get("view"))
    if "date" in filters:
        _selected(filters, window)
    start, end = max(filters.get("start") or window.start, window.start), min(filters.get("end") or window.end, window.end)
    dates = pd.DatetimeIndex([day for day in window.sessions if start <= day <= end])
    if dates.empty:
        raise latent_api.RouteError(400, "empty_sector_range", "所选区间与实际回测交易日不重叠。")
    ranges = {**window.describe(), **view}
    try:
        sector, selection, candidates, report, has_candidates = _tables(root, prefix, view_root)
    except FileNotFoundError as error:
        return _unavailable(run_id, industry, str(error)) | ranges
    available = set(sector["industry"]) | set(candidates["industry"]) | set(report.get("industries", {}))
    native = report.get("provider") == "ths_fuyao"
    if industry not in available:
        raise latent_api.RouteError(404, "unknown_industry", "此归档没有该行业。")
    ranges["available_range"] = _available_range(sector, candidates)
    features = sector.loc[sector["industry"].eq(industry) & sector["date"].isin(dates)]
    daily = candidates.loc[
        candidates["industry"].eq(industry) & candidates["date"].isin(dates),
        ["date", "industry", *COUNT_FIELDS, "selection_reason", "strategy_confirmation", "is_rebalance"],
    ].copy()
    if has_candidates and candidates.empty and not native:
        daily = pd.DataFrame({"date": dates, "industry": industry, "selection_reason": "NO_CANDIDATE_ROWS",
                              "strategy_confirmation": "insufficient", "is_rebalance": None,
                              **dict.fromkeys(COUNT_FIELDS, 0)})
    rows = pd.DataFrame({"date": dates, "industry": industry}).merge(
        features, on=["date", "industry"], how="left", validate="one_to_one",
    ).merge(daily, on=["date", "industry"], how="left", validate="one_to_one")
    missing_candidate = rows["purchase_candidate_count"].isna()
    rows.loc[missing_candidate, "selection_reason"] = (
        "NO_POINT_IN_TIME_MEMBERSHIP" if native else "NO_CANDIDATE_ROWS"
    )
    if not (has_candidates and candidates.empty and not native):
        rows.loc[~rows["date"].isin(candidates["date"]), "selection_reason"] = "NO_CANDIDATE_EVIDENCE"
    rows.loc[missing_candidate, "strategy_confirmation"] = "insufficient"
    terminal = rows["date"].eq(window.end) & selection.loc[selection["date"].eq(window.end), "selection_reason"].eq("END_OF_EVALUATION").any()
    rows.loc[terminal & ~missing_candidate, "selection_reason"] = "END_OF_EVALUATION"
    schedule = _rebalance_days(replay, window)
    rows["rebalance_due"] = rows["date"].isin(schedule).where(~missing_candidate) if schedule is not None else rows["is_rebalance"].where(~terminal)
    industry_report = report.get("industries", {}).get(industry, {})
    key = industry_report.get("key", sector_key(industry))
    industry_name = _display_name(industry, industry_report.get("name"), native=native)
    rows["industry_name"] = industry_name
    downloads = _downloads(run_id, prefix, native=native, view=view["view"])
    if industry_report.get("csv") and view["view"] == "archived":
        downloads["chart_csv"] = f"/api/expert/replays/{run_id}/downloads/sector--{key}--chart.csv"
    coverage = _coverage(features, daily, dates, native=native)
    records = _records(rows)
    for record in records:
        record["availability"] = _availability(record)
        record["resonance_evidence"] = _resonance_evidence(record, native=native)
    status = "available" if any(item["sessions"] for item in coverage.values()) else "unavailable"
    return _clean({
        "run_id": run_id, "industry": industry, "industry_name": industry_name, "status": status,
        "reason": "所选交易日没有该行业的封存证据。" if status == "unavailable" else None,
        "start": dates[0], "end": dates[-1], **ranges, "coverage": coverage,
        "provider": report.get("provider", "capco"),
        "price_basis": report.get("price_basis", "equal_weight_adjusted"),
        "notice": report.get("synthetic_index_notice", "等权合成指数不是可交易价格；沪深300按同一基期归一化。"),
        "resonance_basis": "ths_native_trend" if native else "capco_full",
        "breadth_scope": report.get("breadth_scope"), "series": records, "downloads": downloads,
    })


def candidates(run_id: str, industry_value: str, query: str) -> dict:
    industry = _industry(industry_value)
    filters = _filters(query)
    root, replay, prefix = _archive(run_id, filters.get("account", "full_pool"))
    window = _resolve_window(root, replay)
    view_root, view = _view(root, replay, prefix, filters.get("view"))
    selected = pd.Timestamp(_selected(filters, window))
    context = {"date": selected, "rows": [], **window.describe(), **view}
    try:
        _, selection, daily, report, has_candidates = _tables(root, prefix, view_root)
    except FileNotFoundError as error:
        return _clean(_unavailable(run_id, industry, str(error)) | context)
    if not has_candidates or (not daily.empty and not daily["date"].eq(selected).any()):
        return _clean(_unavailable(run_id, industry, "所选交易日缺少封存的候选证据。") | context)
    native = report.get("provider") == "ths_fuyao"
    classified = daily.loc[daily["date"].eq(selected), "industry"]
    if native and industry != "unknown" and not classified.eq(industry).any():
        return _clean(_unavailable(run_id, industry, "所选交易日没有该行业的点时成分；可在未分类中核对未归属候选。") |
                      context | {"availability": "membership_unavailable", "unclassified_available": classified.eq("unknown").any()})
    rows = selection.loc[selection["date"].eq(selected) & selection["industry"].eq(industry)].sort_values(
        ["purchase_candidate", "global_rank", "stock"], ascending=[False, True, True], na_position="last",
    )
    return _clean({
        "run_id": run_id, "industry": industry, "status": "available", **context, "rows": rows,
        "downloads": _downloads(run_id, prefix, native=native, view=view["view"]),
    })


def authorized_download(root: Path, report: dict, file_id: str) -> str | None:
    if file_id == "sector_daily.csv":
        return "features/sector_daily.csv"
    if file_id == "sector_daily.parquet":
        return "features/sector_daily.parquet"
    if file_id == "sector_candidate_daily.parquet":
        return "features/sector_candidate_daily.parquet"
    if file_id == "sector_selection_candidates.parquet":
        return "features/sector_selection_candidates.parquet"
    if file_id == "sector_resonance.json":
        return "reports/sector_resonance.json"
    match = re.fullmatch(r"sector--([a-f0-9]{12})--chart\.(csv|png|svg)", file_id)
    if match:
        suffix = "chart_data.csv" if match[2] == "csv" else f".{match[2]}"
        name = f"sector_{match[1]}_{suffix}" if match[2] == "csv" else f"sector_{match[1]}.{match[2]}"
        return f"reports/figures/{name}"
    return None


def view_download(run_id: str, file_id: str) -> Path:
    match = re.fullmatch(r"sector-view--(capco|ths_verified)--(sector_daily\.csv|sector_candidate_daily\.parquet|sector_selection_candidates\.parquet|sector_resonance\.json)", file_id)
    if not match:
        raise latent_api.RouteError(404, "unknown_sector_download", "没有此行业视图工件。")
    root, replay, prefix = _archive(run_id, "full_pool")
    view_root, _ = _view(root, replay, prefix, match[1])
    relative = authorized_download(view_root, replay, match[2])
    path = latent_api._safe(view_root, view_root / relative)
    if not path.is_file():
        raise latent_api.RouteError(404, "unknown_sector_download", "没有此行业视图工件。")
    return path


def download(run_id: str, file_id: str) -> str | None:
    root = latent_api._run_folder(run_id)
    report = latent_api._read(root / "reports/expert_stock_replay.json")
    return authorized_download(root, report, file_id)
