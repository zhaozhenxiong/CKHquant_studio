"""Replay verified RAG accounts with configurable dates, capital, and costs."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import date
from decimal import Decimal
from pathlib import Path
import re
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from my_strategy.core.paths import artifact_run_dir
from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant.domestic_runner import BASELINE_ID, FrozenInputs
from my_strategy.latent_quant.execution import StudyCostModel, Strategy, simulate
from my_strategy.latent_quant import flexible_replay
from my_strategy.latent_quant.flexible import Flexible
from my_strategy.latent_quant.market_evidence import execution_evidence_identity, load_market_evidence
from my_strategy.latent_quant.runner import _verify_ledger

from . import d10_replay_tail, expert_full_rag_confirmation as confirmation, expert_full_rag_panel as full_panel
from . import expert_full_rag_study as full_study, expert_replay, latent_api, production_backtest
from . import full_rag_replay_tail as full_tail, rag_expert_fusion as fusion
from . import production_backtest_rotation as rotation_replay
from .rag_expert_fusion_risk import _ledger, _sessions, _summary
from .rag_shadow_jobs import _engineering_inputs
from .runner import _write_table, write_json


REPORT = "reports/production_rag_replay.json"
URL = "/api/expert/backtest-runs"
_REQUIRED = {"model_id", "start", "end", "cost"}
_OPTIONAL = {"symbols", "initial_cash", "commission_bps", "slippage_bps", "package_id", "selection", "lifecycle_revision",
             "rebalance"}
_SCORES = [*fusion.KEYS, "base_score", "rag_rank", "absolute_q50"]
_MARKET_FILES = {"panel.parquet", "market_status.parquet", "roster.parquet", "benchmark.parquet"}
_CODE = re.compile(r"[0-9]{6}\.(SH|SZ|BJ)")
_DECIMAL = re.compile(r"[0-9]{1,13}(?:\.[0-9]{1,8})?")
RouteError = latent_api.RouteError


def _verified(path: Path, digest: str) -> Path:
    if expert_replay._sha(path) != digest:
        raise ValueError("回测输入摘要与封存记录不一致。")
    return path


def _historical(archive: production_backtest.Archive) -> bool:
    return full_tail.supported(archive)


def _historical_symbols(archive: production_backtest.Archive) -> list[str]:
    observed = archive.report["observations"][0]
    if archive.metadata["replay_basis"] == "prospective_frozen_ledgers":
        path = expert_replay._file(archive.folder, f"confirmation-observations/{observed['session']}/roster.parquet")
        digest = observed["files"]["roster"]
    else:
        path = expert_replay._file(archive.folder, "data_snapshots/roster.parquet")
        digest = observed["historical_tape_sha256"]["roster"]
    stocks = pd.read_parquet(_verified(path, digest), columns=["stock"])["stock"]
    if (len(stocks) != archive.metadata["scope_count"] or stocks.duplicated().any()
            or not stocks.str.fullmatch(_CODE).fillna(False).all()):
        raise ValueError("全量 RAG 冻结股票池与历史回测不一致。")
    return sorted(stocks)


def _historical_model(archive: production_backtest.Archive, arm: str) -> dict:
    return archive.report["incumbent" if arm == "baseline" else "candidate"]


def _historical_portfolio(model: dict) -> dict:
    saved = model.get("portfolio")
    if saved is not None:
        return saved
    return asdict(replace(full_study.BASE_PORTFOLIO, **{key: model["params"][key] for key in full_study.PARAMS}))


def _market_path(archive: production_backtest.Archive, filename: str) -> Path:
    market = archive.report["input_evidence"]["market_source"]
    if market["run_id"] != BASELINE_ID or set(market["sha256"]) != _MARKET_FILES:
        raise ValueError("此生产模型没有可核验的 120 股冻结行情。")
    folder = artifact_run_dir(BASELINE_ID, create=False)
    return _verified(expert_replay._file(folder, f"data_snapshots/{filename}"), market["sha256"][filename])


def _date_text(value: pd.Timestamp) -> str:
    return value.date().isoformat()


def _archive_block(days: pd.DatetimeIndex) -> dict:
    return {"kind": "archive", "start": _date_text(days[0]), "end": _date_text(days[-1]), "sessions": len(days)}


def _historical_provenance(archive: production_backtest.Archive, days: pd.DatetimeIndex) -> list[dict]:
    segments = archive.report.get("segments")
    if not segments:
        days = days[days <= pd.Timestamp(archive.metadata["end"])]
        if days.empty:
            return []
        kind = ("archive" if archive.metadata["replay_basis"] == "prospective_frozen_ledgers"
                else "training_rehearsal")
        return [{**_archive_block(days), "kind": kind}]
    provenance = []
    for segment in segments:
        covered = days[(days >= pd.Timestamp(segment["start"])) & (days <= pd.Timestamp(segment["end"]))]
        if len(covered):
            provenance.append({**_archive_block(covered), "kind": segment["kind"]})
    return provenance


def _calendar(archive: production_backtest.Archive) -> list[tuple[str, pd.DatetimeIndex]]:
    meta = archive.metadata
    if _historical(archive):
        dates = _sessions(archive.report["dates"])
    else:
        dates = pd.read_parquet(_market_path(archive, "benchmark.parquet"), columns=["date"], filters=[
            ("date", ">=", pd.Timestamp(meta["start"])), ("date", "<=", pd.Timestamp(meta["end"])),
        ])
        dates = _sessions(dates["date"].sort_values())
    folds = []
    for fold in meta["folds"]:
        covered = dates[(dates >= pd.Timestamp(fold["start"])) & (dates <= pd.Timestamp(fold["end"]))]
        if (len(covered) < 2 or len(covered) != fold["sessions"]
                or _date_text(covered[0]) != fold["start"] or _date_text(covered[-1]) != fold["end"]):
            raise ValueError("冻结交易日历与生产模型的回测区间不一致。")
        folds.append((fold["id"], covered))
    if not folds or sum(len(covered) for _, covered in folds) != meta["sessions"]:
        raise ValueError("生产模型缺少封存的回测交易日历。")
    return folds


def _defaults(archive: production_backtest.Archive) -> dict:
    if _historical(archive):
        capital = archive.report["initial_cash"]
        costs = archive.report["expense_model"]
    else:
        spec = archive.report["spec"]
        capital, costs = spec["initial_cash"], spec["cost_model"]
    return {"start": archive.metadata["start"], "end": archive.metadata["end"],
            "cost": archive.metadata.get("default_cost", "normal"),
            "initial_cash": capital, "commission_bps": round(costs["commission"] * 10_000, 8),
            "slippage_bps": round(costs["slippage"] * 10_000, 8)}


def _recent_results(model_id: str) -> list[dict]:
    """List successful saved reports so clients can match their exact settings."""
    matches = []
    for path in sorted(latent_api.RUNS.glob(f"*/{REPORT}"), reverse=True):
        try:
            _, report = result(path.parents[1].name)
            if report.get("model_id") != model_id:
                continue
            matches.append({key: report[key] for key in
                            ("run_id", "settings", "report_url", "start", "end", "cost", "sessions")})
        except (OSError, ValueError, KeyError, TypeError, RouteError):
            continue
        if len(matches) == 20:
            break
    return matches


def configuration(model_id: str, package_id: str | None = None) -> dict:
    archive = production_backtest._pinned(model_id, None)
    config = archive_configuration(archive)
    if config["runnable"]:
        config["rebalance"] = rotation_replay.configuration(model_id, config["portfolio"],
            bool(_historical(archive) and _historical_model(archive, "candidate").get("rotation")), package_id)
        config["latest_results"] = _recent_results(model_id)
    return config


def archive_configuration(archive: production_backtest.Archive) -> dict:
    """Build validated replay coverage from an already verified archive without scanning unrelated jobs."""
    if _historical(archive):
        days = _calendar(archive)[0][1]
        coverage = full_tail.coverage(archive)
        end, suffix = coverage["end"], coverage.pop("dates")
        provenance = _historical_provenance(archive, days)
        if suffix:
            provenance.append({**_archive_block(_sessions(suffix)), "kind": full_tail.KIND})
        dates = days.strftime("%Y-%m-%d").tolist() + suffix
        return {**archive.metadata, "runnable": True, "symbols": _historical_symbols(archive),
                "end": end, "sessions": len(dates),
                "folds": [{"id": confirmation.FOLD, "start": dates[0], "end": end, "sessions": len(dates)}],
                "defaults": {**_defaults(archive), "end": end},
                "portfolio": _historical_portfolio(_historical_model(archive, "candidate")),
                "dates": dates, "coverage": {**coverage, "provenance": provenance}}
    if archive.full:
        return {**archive.metadata, "runnable": False, "symbols": [],
                "reason": "当前全量版本提供已封存的账本回放。"}
    archived = _sessions([day for _, days in _calendar(archive) for day in days])
    coverage = d10_replay_tail.coverage(archive)
    end = coverage["end"]
    dates = archived.strftime("%Y-%m-%d").tolist() + coverage["dates"]
    disclosure = {**coverage, "provenance": [_archive_block(archived), *coverage["provenance"]]}
    return {**archive.metadata, "runnable": True, "symbols": archive.report["scope"],
            "end": end, "sessions": len(dates), "defaults": {**_defaults(archive), "end": end},
            "coverage": disclosure, "portfolio": archive.report["spec"]["portfolio"], "dates": dates}


def _date(value) -> str:
    try:
        if isinstance(value, str) and date.fromisoformat(value).isoformat() == value:
            return value
    except ValueError:
        pass
    raise RouteError(400, "invalid_backtest_date", "回测日期需要使用 YYYY-MM-DD。")


def _bps(value, field: str) -> float:
    raw = format(Decimal(str(value)), "f") if type(value) is float else str(value)
    if not _DECIMAL.fullmatch(raw) or not 0 <= float(raw) < 10_000:
        raise RouteError(400, "invalid_backtest_cost", f"{field}须为大于等于 0 且小于 10000 的万分数。")
    return float(raw)


def _select_folds(archive: production_backtest.Archive, start: str, end: str) -> list[tuple[str, pd.DatetimeIndex]]:
    if not archive.metadata["start"] <= start <= end <= archive.metadata["end"]:
        raise RouteError(422, "rag_backtest_coverage",
                         f"该 RAG 版本可配置的日期为 {archive.metadata['start']} 至 {archive.metadata['end']}。")
    windows = []
    for fold, covered in _calendar(archive):
        days = covered[(covered >= pd.Timestamp(start)) & (covered <= pd.Timestamp(end))]
        if len(days) == 1:
            raise RouteError(422, "rag_backtest_short_fold", f"{fold} 至少需要两个交易日，才能模拟收盘信号和次日开盘。")
        if len(days) > 1:
            windows.append((fold, days))
    if not windows:
        raise RouteError(422, "rag_backtest_empty", "所选区间没有可回测的封存交易日。")
    return windows


def _inputs(body: dict, *, pinned: bool = False) -> tuple[production_backtest.Archive, dict]:
    if not _REQUIRED <= set(body) <= _REQUIRED | _OPTIONAL or not isinstance(body["model_id"], str):
        raise RouteError(400, "invalid_rag_backtest_settings", "请指定回测模型、开始日期、结束日期和成本档位。")
    archive = production_backtest._pinned(body["model_id"], None)
    historical = _historical(archive)
    if archive.full and not historical:
        raise RouteError(422, "rag_backtest_readonly", "此全量生产版本目前提供封存账本回放。")
    start, end = _date(body["start"]), _date(body["end"])
    cost = body["cost"]
    if cost not in production_backtest._COSTS:
        raise RouteError(400, "invalid_backtest_cost", "请选择常规或双倍成本。")
    default = _defaults(archive)
    capital = body.get("initial_cash", default["initial_cash"])
    if type(capital) not in (float, int) or not 0 < capital <= 1_000_000_000_000:
        raise RouteError(400, "invalid_backtest_capital", "初始资金须大于 0 且不超过 1 万亿元。")
    commission = _bps(body.get("commission_bps", default["commission_bps"]), "佣金")
    slippage = _bps(body.get("slippage_bps", default["slippage_bps"]), "滑点")
    multipliers = archive.report["costs"] if historical else archive.report["spec"]["costs"]
    if slippage * multipliers[cost] >= 10_000:
        raise RouteError(400, "invalid_backtest_cost", "应用成本档位后滑点须小于成交参考价。")
    symbols = body.get("symbols", [])
    if (not isinstance(symbols, list) or len(symbols) > archive.metadata["scope_count"]
            or any(not isinstance(item, str) or not _CODE.fullmatch(item) for item in symbols)):
        raise RouteError(400, "invalid_backtest_symbols", "关注股需要使用标准证券代码。")
    outside = []
    if symbols:
        scope = _historical_symbols(archive) if historical else archive.report["scope"]
        outside = sorted(set(symbols) - set(scope))
    if outside:
        raise RouteError(422, "rag_backtest_outside_pool", "以下关注股超出该版本的冻结股票池：" + "、".join(outside))
    settings = {"model_id": body["model_id"], "start": start, "end": end, "cost": cost,
                "initial_cash": float(capital), "commission_bps": commission, "slippage_bps": slippage,
                "symbols": sorted(set(symbols))}
    settings.update(package_settings(body))
    if "rebalance" in body:
        model = _historical_model(archive, "candidate") if historical else {}
        portfolio = _historical_portfolio(model) if historical else archive.report["spec"]["portfolio"]
        settings["rebalance"] = rotation_replay.parse(body["rebalance"], settings["model_id"], portfolio,
                                                      bool(model.get("rotation")), pinned=pinned,
                                                      package_id=settings.get("package_id"))
        if settings["rebalance"]["stress"] and slippage * max(multipliers.values()) >= 10_000:
            raise RouteError(400, "invalid_backtest_cost", "对照成本档位的滑点须小于成交参考价。")
    return archive, settings


def package_settings(body: dict) -> dict:
    """Parse package pins independently of current aliases so workers can resume them."""
    settings = {}
    if "package_id" in body:
        if not isinstance(body["package_id"], str) or not re.fullmatch(r"[0-9a-f]{64}", body["package_id"]):
            raise RouteError(400, "invalid_strategy_package", "完整策略版本编号无效。")
        settings["package_id"] = body["package_id"]
    if "selection" in body or "lifecycle_revision" in body:
        revision = body.get("lifecycle_revision")
        if ("package_id" not in settings or body.get("selection") not in ("production", "research_best")
                or type(revision) is not int or revision < 1):
            raise RouteError(400, "invalid_strategy_revision", "请同时指定策略通道、完整版本与有效修订号。")
        settings.update(selection=body["selection"], lifecycle_revision=revision)
    return settings


def _package_source(package_id: str, model_id: str) -> dict:
    """Verify immutable package identity without consulting a moving alias."""
    from my_strategy.model_registry import strategy_lifecycle

    package = strategy_lifecycle.package(package_id)
    digest = stable_hash(package["manifest"])
    if digest != package_id:
        raise ValueError("完整策略包摘要已经变化。")
    return {"package_id": package_id, "manifest_sha256": digest, "model_id": model_id}


def _identity(archive: production_backtest.Archive) -> dict:
    source = {"study_run_id": archive.metadata["run_id"], "study_report": stable_hash(archive.report),
              "policy_id": archive.metadata["policy_id"], "implementation": expert_replay._sha(Path(__file__))}
    if _historical(archive):
        source.update(scoring_implementation=expert_replay._sha(Path(full_panel.__file__)),
                      execution_evidence=execution_evidence_identity())
    return source


def _continuous_window(archive: production_backtest.Archive, start: str, end: str, pinned: dict
                       ) -> tuple[list[tuple[str, pd.DatetimeIndex]], pd.DatetimeIndex, pd.DatetimeIndex]:
    tail = _sessions([_date(row["session"]) for row in pinned["sessions"]])
    if tail.empty or _date_text(tail[0]) <= archive.metadata["end"] or _date_text(tail[-1]) > end:
        raise ValueError("续接交易日与提交范围不一致。")
    if start < archive.metadata["start"] or start > end:
        raise RouteError(422, "rag_backtest_coverage", "回测开始日期超出当前生产模型区间，或晚于结束日期。")
    parts = []
    if start <= archive.metadata["end"]:
        for fold, covered in _calendar(archive):
            days = covered[covered >= pd.Timestamp(start)]
            if len(days):
                parts.append((fold, days))
    tail = tail[tail >= pd.Timestamp(start)]
    days = _sessions([day for _, part in parts for day in part] + list(tail))
    if len(days) < 2 or tail.empty:
        raise RouteError(422, "rag_backtest_short_fold", "连续回测至少需要两个已核验交易日，才能模拟收盘信号和次日开盘。")
    return parts, tail, days


def _pin_tail(archive: production_backtest.Archive, start: str, end: str) -> dict:
    coverage = d10_replay_tail.coverage(archive)
    available_end = coverage["end"]
    if end > available_end:
        raise RouteError(422, "rag_backtest_coverage",
                         f"该 RAG 版本可配置的日期为 {archive.metadata['start']} 至 {available_end}。"
                         f"{coverage['message']}")
    effective_end = max((day for day in coverage["dates"] if day <= end), default=None)
    if effective_end is None:
        raise RouteError(422, "rag_backtest_coverage", "所选结束日期之前还没有经核验的续接交易日。")
    try:
        pinned = d10_replay_tail.pin(archive, effective_end)
    except (OSError, ValueError) as error:
        raise RouteError(422, "rag_backtest_coverage", f"所选日期的 D10 续接证据暂不可用（{error}）。") from error
    _continuous_window(archive, start, end, pinned)
    return pinned


def _full_window(archive: production_backtest.Archive, start: str, end: str, pinned: list[dict]) -> pd.DatetimeIndex:
    available = archive.report["dates"] + full_tail._dates(archive, pinned)
    if start < archive.metadata["start"] or start > end:
        raise RouteError(422, "rag_backtest_coverage", "回测开始日期超出当前模型区间，或晚于结束日期。")
    days = _sessions([day for day in available if start <= day <= end])
    if days.empty:
        raise RouteError(422, "rag_backtest_empty", "所选区间没有已核验的回测交易日。")
    if len(days) < 2:
        raise RouteError(422, "rag_backtest_short_fold", "至少需要两个交易日，才能模拟收盘信号和次日开盘。")
    return days


def validate_package(package_id: str, model_id: str) -> None:
    """Check the immutable archive pairing before editing a pinned form or submitting it."""
    from . import expert_lifecycle

    if not re.fullmatch(r"[0-9a-f]{64}", package_id):
        raise RouteError(400, "invalid_strategy_package", "完整策略版本编号无效。")
    if expert_lifecycle.resolve_package_backtest(package_id).get("model_id") != model_id:
        raise RouteError(409, "strategy_package_mismatch", "完整策略包与所选回测归档不一致，请刷新版本。")


def prepare(body: dict) -> dict:
    archive, settings = _inputs(body)
    source = _identity(archive)
    if "rebalance" in settings:
        source.update(rebalance_sha256=stable_hash(settings), rotation_engine=rotation_replay.implementation())
    if package_id := settings.get("package_id"):
        validate_package(package_id, settings["model_id"])
        source["strategy_package"] = _package_source(package_id, settings["model_id"])
    start, end = settings["start"], settings["end"]
    if _historical(archive):
        pinned = []
        if end > archive.metadata["end"]:
            try:
                coverage = full_tail.coverage(archive)
                if end > coverage["end"]:
                    raise ValueError(f"可配置的结束日期不得晚于 {coverage['end']}。")
                effective_end = max((day for day in coverage["dates"] if day <= end), default=None)
                if effective_end:
                    pinned = full_tail.pin(archive, effective_end)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, RouteError) as error:
                raise RouteError(422, "rag_backtest_coverage", f"可配置的日期以已核验区间为准。所选日期的全量 RAG 续接输入暂不可用（{error}）。") from error
            source.update(full_tail=pinned, tail_implementation=expert_replay._sha(Path(full_tail.__file__)))
        days = _full_window(archive, start, end, pinned)
        # Civil date boundaries may be closed days, but an unverified open day
        # must never disappear from the requested interval as if it were closed.
        calendar = full_tail.trading_sessions()
        expected = calendar[(calendar >= pd.Timestamp(start)) & (calendar <= pd.Timestamp(end))]
        missing = expected.difference(days)
        if len(missing):
            raise RouteError(422, "rag_backtest_coverage", "所选区间缺少已核验评分或成交输入的交易日："
                             + "、".join(missing.strftime("%Y-%m-%d")[:8]) + "。")
        if not days.equals(expected):
            raise RouteError(422, "rag_backtest_coverage", "已核验回测日期与所选区间的交易日历不一致。")
    elif end > archive.metadata["end"]:
        source["tail"] = _pin_tail(archive, start, end)
        source["tail_implementation"] = expert_replay._sha(Path(d10_replay_tail.__file__))
    else:
        _select_folds(archive, start, end)
    check_revision(settings)
    return {"settings": settings, "source": source}


def check_revision(settings: dict) -> None:
    """Validate a moving alias once at submission. A fixed package has no alias."""
    if lane := settings.get("selection"):
        from my_strategy.model_registry import strategy_lifecycle

        current = strategy_lifecycle.resolve(lane)
        if not current or (current["package_id"], current["revision"]) != (
                settings["package_id"], settings["lifecycle_revision"]):
            raise RouteError(409, "strategy_revision_changed", "策略版本已更新，请刷新后核对，或固定原版本继续。")


def _scores(archive: production_backtest.Archive, fold: str, frame: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    relative = f"data_snapshots/{fold}-fusion-scores.parquet"
    record = next((item for item in archive.report["artifacts"] if item["path"] == relative), None)
    if record is None:
        raise ValueError("生产模型缺少所选分折的封存评分。")
    file = _verified(expert_replay._file(archive.folder, relative), record["sha256"])
    frozen = pd.read_parquet(file, columns=_SCORES, filters=[("date", ">=", days[0]), ("date", "<=", days[-1])])
    keys = frame[fusion.KEYS]
    if not pd.MultiIndex.from_frame(keys).sort_values().equals(pd.MultiIndex.from_frame(frozen[fusion.KEYS]).sort_values()):
        raise ValueError("封存评分与冻结行情的证券日期键不一致。")
    return keys.join(frozen.set_index(fusion.KEYS), on=fusion.KEYS, validate="one_to_one")


def _continuous_inputs(archive: production_backtest.Archive, pinned: dict, start: str, end: str
                       ) -> tuple[FrozenInputs, pd.DataFrame, list[dict]]:
    parts, tail_days, days = _continuous_window(archive, start, end, pinned)
    tail, scored, provenance = d10_replay_tail.load(archive, pinned, _date_text(tail_days[0]), _date_text(tail_days[-1]))
    if not tail.sessions.equals(tail_days):
        raise ValueError("已核验续接面板与提交时锁定的交易日不一致。")
    data = tail
    if parts:
        archived_days = _sessions([day for _, covered in parts for day in covered])
        frozen = _engineering_inputs(_date_text(archived_days[0]), _date_text(archived_days[-1]))
        if not frozen.sessions.equals(archived_days) or not frozen.roster.equals(tail.roster):
            raise ValueError("封存交易日或股票池无法与续接面板连续对齐。")
        tape = [_scores(archive, fold, frozen.frame.loc[frozen.frame["date"].isin(covered)], covered)
                for fold, covered in parts]
        scored = pd.concat([*tape, scored], ignore_index=True)
        data = replace(frozen, sessions=days, frame=pd.concat([frozen.frame, tail.frame], ignore_index=True),
                       market_status=pd.concat([frozen.market_status, tail.market_status], ignore_index=True),
                       benchmark_returns=pd.concat([frozen.benchmark_returns, tail.benchmark_returns], verify_integrity=True))
        provenance = [_archive_block(archived_days), *provenance]
    if (not scored.index.equals(data.frame.index) or data.frame.duplicated(fusion.KEYS).any()
            or not scored[fusion.KEYS].equals(data.frame[fusion.KEYS])
            or not data.benchmark_returns.index.equals(days) or data.benchmark_returns.isna().any()
            or not np.isfinite(data.benchmark_returns).all() or data.benchmark_returns.le(-1).any()
            or data.market_status.duplicated(fusion.KEYS).any()):
        raise ValueError("连续回测的行情、评分、交易状态或基准未能逐日对齐。")
    return data, scored, provenance


def _historical_inputs(archive: production_backtest.Archive, days: pd.DatetimeIndex, pinned: list[dict]
                       ) -> tuple[FrozenInputs, dict[str, pd.DataFrame]]:
    tables = full_tail.joined(archive, full_tail.base_tape(archive), pinned)
    data = FrozenInputs(
        tables["market"].loc[lambda frame: frame["date"].isin(days)].reset_index(drop=True), days,
        tables["benchmark"].set_index("date").loc[days, "daily_return"],
        tables["status"].loc[lambda frame: frame["date"].isin(days)],
        tables["roster"].set_index("stock"), {},
    )
    if (not pd.DatetimeIndex(data.frame["date"].unique()).sort_values().equals(days)
            or not np.isfinite(data.benchmark_returns).all() or data.benchmark_returns.le(-1).any()):
        raise ValueError("全量 RAG 历史行情与基准交易日无法对齐。")
    return data, tables


def _historical_scores(frame: pd.DataFrame, tables: dict, arm: str, model: dict) -> pd.Series:
    forecasts = tables["baseline" if arm == "baseline" else "selected"]
    keys = confirmation.KEYS
    ranks = frame[keys].join(forecasts.set_index(keys)[["knn_rank", "multimodal_rank"]],
                             on=keys, validate="one_to_one")
    params = model["params"]
    scores = full_panel.blend(ranks, tables["rag"], knn_weight_pct=params["knn_weight_pct"],
                              rag_weight_pct=params["rag_weight_pct"], fixed_expert_mix=True)
    if not scores.notna().groupby(frame["date"]).any().reindex(frame["date"].unique(), fill_value=False).all():
        raise ValueError("全量 RAG 历史回测存在缺少有效专家评分的交易日。")
    return scores


def _simulate_fold(data, frame: pd.DataFrame, scores: pd.Series, days: pd.DatetimeIndex, *,
                   context, settings: dict, spec: dict, exposure: pd.Series | None, evidence, symbols: list[str],
                   rotation: dict, mode: str = "", cache=None) -> dict:
    roster = data.roster
    if symbols and not mode:
        frame = frame.loc[frame["stock"].isin(symbols)]
        roster = roster.loc[symbols]
    costs = StudyCostModel(**spec["cost_model"])
    costs = replace(costs, commission=settings["commission_bps"] / 10_000, slippage=settings["slippage_bps"] / 10_000)
    spec_inputs = dict(run_id=context.run_id, initial_cash=settings["initial_cash"], market_status=data.market_status,
                       cost_multiplier=spec["costs"][settings["cost"]], base_cost_model=costs,
                       roster=roster, target_exposure=exposure, market_evidence=evidence)
    strategy = Strategy(**spec["portfolio"])
    if mode:
        if rotation:
            raise ValueError("多批轮动策略不支持改写调仓方式。")
        config = settings["rebalance"]
        return flexible_replay.simulate(frame, scores, days, data.benchmark_returns, **spec_inputs,
                    strategy=replace(strategy, rebalance_days=config["period"]), market_cache=cache,
                    flexible=None if mode == "fixed" else Flexible(**config["policy"]), capture_selection=True,
                    allowed=frozenset(symbols) if symbols else None, periodic=mode != "flexible")
    return simulate(frame, scores, days, data.benchmark_returns, **spec_inputs, strategy=strategy, **rotation)


def run(run_id: str, settings: dict, source: dict) -> Path:
    from . import market_decisions
    from .expert_full_rag_round import rotation_options

    archive, options = _inputs(settings, pinned=True)
    identity = _identity(archive)
    config = settings.get("rebalance")
    if config:
        identity.update(rebalance_sha256=stable_hash(settings), rotation_engine=rotation_replay.implementation())
    if package_id := settings.get("package_id"):
        identity["strategy_package"] = _package_source(package_id, settings["model_id"])
    historical = _historical(archive)
    extended = not historical and settings["end"] > archive.metadata["end"]
    pinned = source.get("tail") if extended else None
    if extended:
        if not isinstance(pinned, dict):
            raise ValueError("缺少提交时锁定的 D10 续接来源。")
        identity.update(tail=pinned, tail_implementation=expert_replay._sha(Path(d10_replay_tail.__file__)))
    full_extended = historical and settings["end"] > archive.metadata["end"]
    full_pinned = source.get("full_tail") if full_extended else []
    if full_extended:
        if not isinstance(full_pinned, list):
            raise ValueError("缺少提交时锁定的全量 RAG 续接输入。")
        identity.update(full_tail=full_pinned, tail_implementation=expert_replay._sha(Path(full_tail.__file__)))
    if options != settings or identity != source:
        raise ValueError("提交时锁定的生产模型或配置已变化。")
    if not historical:
        for filename in sorted(_MARKET_FILES - {"benchmark.parquet"}):
            _market_path(archive, filename)
        if archive.report["market_evidence"] != execution_evidence_identity():
            raise ValueError("成交制度证据与生产模型归档不一致。")
    evidence = load_market_evidence()
    if historical:
        days = _full_window(archive, settings["start"], settings["end"], full_pinned)
        folds = [(confirmation.FOLD, days)]
        data, historical_tape = _historical_inputs(archive, days, full_pinned)
    elif extended:
        data, stitched, provenance = _continuous_inputs(archive, pinned, settings["start"], settings["end"])
        folds = [("continuous", data.sessions)]
    else:
        folds = _select_folds(archive, settings["start"], settings["end"])
        data = _engineering_inputs(_date_text(folds[0][1][0]), _date_text(folds[-1][1][-1]))
    start, end = _date_text(folds[0][1][0]), _date_text(folds[-1][1][-1])
    scope_valid = (len(data.roster) == archive.metadata["scope_count"] if historical
                   else sorted(data.roster.index) == sorted(archive.report["scope"]))
    if (not scope_valid or not data.roster.index.is_unique
            or not data.frame["stock"].isin(data.roster.index).all()):
        raise ValueError("冻结成交面板与生产模型的股票池不一致。")

    evidence_identity = (archive.report["observations"] if historical else archive.report["input_evidence"])
    if extended or full_extended:
        evidence_identity = {"archive": evidence_identity, "tail": pinned if extended else full_pinned}
    context = create_run_context(task="production_rag_replay", as_of_date=end, run_id=run_id,
                                 config={"settings": settings, "source": source},
                                 data_version=stable_hash(evidence_identity))
    folder = context.run_dir()
    policy = archive.metadata["policy_id"]
    arms = {"candidate": policy, "baseline": "A"}
    if settings["symbols"]:
        arms["watchlist"] = policy
        if config:
            arms["baseline"] = arms.pop("baseline")
    labels = {"candidate": archive.metadata["label"], "watchlist": "RAG 关注股账户", **production_backtest._LABELS}
    labels["baseline"] = archive.metadata.get("baseline_label", labels["baseline"])
    variants = rotation_replay.variants(config, settings["cost"]) if config else {}
    if config and settings["symbols"]:
        variants["watchlist"] = variants["candidate"]
    analysis_files, diagnostics = [], {name: [] for name in variants}
    for name, (mode, tier) in variants.items():
        label = rotation_replay.LABELS[mode]
        if name in arms:
            labels[name] += " · " + label
        else:
            labels[name] = label + (" · 双倍成本" if tier == "double" else " · 常规成本")
    verified_folds, downloads, decision_files = [], [], []
    ledgers = {arm: [] for arm in [*arms, *variants]}
    for index, (fold, days) in enumerate(folds):
        write_json(folder / "status.json", {"status": "running", "phase": "portfolio", "run_id": run_id,
                   "message": f"正在执行 RAG 回测 {index + 1}/{len(folds)}。",
                   "progress": {"completed": index, "total": len(folds), "percent": index * 100 / len(folds)}})
        frame = data.frame.loc[data.frame["date"].isin(days)]
        if not historical:
            frozen = stitched if extended else _scores(archive, fold, frame, days)
        metrics, cache = {}, {}
        for arm, policy_id in arms.items():
            if arm == "baseline":
                cache.clear()
            rotation = {}
            if historical:
                model = _historical_model(archive, arm)
                rotation = rotation_options(model)
                scores = _historical_scores(frame, historical_tape, arm, model)
                explained = market_decisions.components(frame, historical_tape, arm, model)
                exposure = None
                spec = {"portfolio": _historical_portfolio(model), "cost_model": archive.report["expense_model"],
                        "costs": archive.report["costs"]}
            else:
                scores, exposure, policy_audit = fusion.decision_scores(frozen, days, policy_id)
                explained = frozen.copy()
                explained["score"] = scores
                explained["effective_rag_weight_pct"] = np.where(
                    frozen["date"].map(policy_audit["decision"]).eq("rag") & frozen["rag_rank"].notna(),
                    fusion.POLICIES[policy_id].rag_weight * 100, 0)
                spec = archive.report["spec"]
            symbols = settings["symbols"] if arm == "watchlist" else []
            if arm in variants:
                for name, (mode, tier) in variants.items():
                    if (arm == "watchlist") != (name == "watchlist"):
                        continue
                    trial = _simulate_fold(data, frame, scores, days, context=context, settings=settings | {"cost": tier},
                                           spec=spec, exposure=exposure, evidence=evidence, rotation=rotation,
                                           symbols=symbols, mode=mode, cache=cache)
                    check = _verify_ledger(trial, days, initial_cash=settings["initial_cash"])
                    diagnostics[name].append(rotation_replay.analyze(trial, days, cache, fold))
                    analysis_files.extend(rotation_replay.save_tables(context, URL, fold, name, labels[name],
                                                                      trial, name == arm))
                    if name == arm:
                        outcome = trial
                        rotation_replay.project(outcome, cache, days, symbols, Strategy(**spec["portfolio"]))
                    else:
                        checked = _ledger(trial)
                        ledgers[name].append(checked)
                        metrics[name] = {**_summary([checked]), "verification": check}
                    del trial
            else:
                outcome = _simulate_fold(data, frame, scores, days, context=context, settings=settings,
                                         spec=spec, exposure=exposure, evidence=evidence, rotation=rotation,
                                         symbols=symbols)
            proof = _verify_ledger(outcome, days, initial_cash=settings["initial_cash"])
            account_scores = explained.loc[explained["stock"].isin(symbols)].copy() if symbols else explained
            decision_files.extend(market_decisions.write(folder, fold, arm, outcome, account_scores))
            checked = _ledger(outcome)
            metrics[arm] = {**_summary([checked]), "verification": proof}
            ledgers[arm].append(checked)
            for table, label in production_backtest._TABLES.items():
                path = context.subdir("backtests", fold, arm) / f"{table}.parquet"
                _write_table(path, outcome[table])
                params = urlencode({"fold": fold, "arm": arm, "table": table})
                downloads.append({"label": f"{labels[arm]} {fold} {label}", "fold": fold, "arm": arm,
                                  "table": table, "url": f"{URL}/{run_id}/download?{params}",
                                  "sha256": expert_replay._sha(path)})
            del outcome, account_scores, explained
        verified_folds.append({"id": fold, "start": _date_text(days[0]), "end": _date_text(days[-1]),
                               "sessions": len(days), "metrics": metrics})

    tables = {arm: pd.concat(parts, verify_integrity=True) for arm, parts in ledgers.items()}
    baseline = tables["baseline"]
    if any(not table.index.equals(baseline.index) or not np.allclose(table["benchmark_return"],
           baseline["benchmark_return"], rtol=0, atol=1e-12) for table in tables.values()):
        raise ValueError("实际成交账本的交易日或沪深 300 基准不一致。")
    lines, summaries = [], {}
    returns = {arm: tables[arm]["net_return"] for arm in arms} | {"benchmark": baseline["benchmark_return"]}
    for name, values in returns.items():
        series, amounts = production_backtest._series(name, labels[name], values)
        lines.append(series)
        summaries[name] = amounts if name == "benchmark" else {**_summary(ledgers[name]), **amounts}
    defaults = _defaults(archive) | {"cost": settings["cost"]}
    if all(settings[field] == value for field, value in defaults.items()):
        for arm in ("candidate", "baseline"):
            if arm == "candidate" and config:
                period = (_historical_portfolio(_historical_model(archive, arm)) if historical
                          else archive.report["spec"]["portfolio"])["rebalance_days"]
                if config["applied"] != "fixed" or config["period"] != period:
                    continue
            expected = archive.expected_metrics(arm, settings["cost"])
            if any(not np.isclose(summaries[arm][key], expected[key], rtol=0, atol=1e-10)
                   for key in ("net_return", "max_drawdown")):
                raise ValueError("默认配置重跑结果与生产模型的封存账本不一致。")

    report = {**archive.metadata, "kind": "configured_rag", "run_id": run_id, "source": source,
              "start": start, "end": end, "requested_start": settings["start"], "requested_end": settings["end"],
              "sessions": len(baseline), "cost": settings["cost"], "settings": settings, "folds": verified_folds,
              "performance": {"series": lines}, "metrics": summaries, "downloads": downloads,
              "report_url": f"{URL}/{run_id}/report.json", "model_report_url": archive.metadata["report_url"]}
    report["market_decisions"] = {"schema": market_decisions.SCHEMA,
        "implementation_sha256": expert_replay._sha(Path(market_decisions.__file__)), "files": decision_files}
    if config:
        results = {}
        for name, (mode, tier) in variants.items():
            results[name] = dict(label=labels[name], mode=mode, cost=tier,
                                 **rotation_replay.summary(diagnostics[name], ledgers[name]))
            if name not in arms and tier == settings["cost"]:
                lines.append(production_backtest._series(mode, labels[name], tables[name].net_return)[0])
        report["rotation_analysis"] = {"accounts": results, "downloads": analysis_files}
    if settings.get("package_id"):
        report["package_id"] = settings["package_id"]
        report["settings_sha256"] = stable_hash(settings)
    if historical and (archive.report.get("segments") or full_extended):
        report["segments"] = _historical_provenance(archive, baseline.index)
        if full_extended:
            covered = baseline.index[baseline.index > pd.Timestamp(archive.metadata["end"])]
            if len(covered):
                report["segments"].append({**_archive_block(covered), "kind": full_tail.KIND})
    if extended:
        report.update(continuity="continuous", replay_basis="continuous_verified_replay", provenance=provenance)
    write_json(folder / REPORT, report)
    return folder / REPORT


def result(run_id: str) -> tuple[Path, dict]:
    folder = latent_api._run_folder(run_id)
    if latent_api._read(folder / "status.json").get("status") != "completed":
        raise RouteError(404, "unknown_rag_backtest", "未找到已完成的生产 RAG 回测。")
    path = expert_replay._file(folder, REPORT)
    report = latent_api._read(path)
    if report.get("kind") != "configured_rag" or report.get("run_id") != run_id:
        raise ValueError("回测报告与运行编号不一致。")
    if "rebalance" in report.get("settings", {}) or "rotation_analysis" in report:
        if report.get("source", {}).get("rebalance_sha256") != stable_hash(report["settings"]):
            raise ValueError("调仓参数与封存摘要不一致。")
    if package_id := report.get("settings", {}).get("package_id"):
        if "settings_sha256" in report and stable_hash(report["settings"]) != report["settings_sha256"]:
            raise ValueError("回测参数与封存摘要不一致。")
        if (report.get("package_id") != package_id or report.get("source", {}).get("strategy_package")
                != _package_source(package_id, report["model_id"])):
            raise ValueError("回测报告与提交时锁定的完整策略包不一致。")
    return path, report


def download(run_id: str, fold: str, arm: str, table: str) -> Path:
    report_path, report = result(run_id)
    files = [*report["downloads"], *report.get("rotation_analysis", {}).get("downloads", [])]
    record = next((item for item in files if (item["fold"], item["arm"], item["table"]) == (fold, arm, table)), None)
    if record is None:
        raise RouteError(404, "unknown_backtest_download", "没有此项回测账本。")
    return _verified(expert_replay._file(report_path.parent.parent, f"backtests/{fold}/{arm}/{table}.parquet"), record["sha256"])
