"""One atomic-status, append-only update of stocks and their CSI 300 benchmark."""

from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
from datetime import datetime
import errno
import json
import logging
import os
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from my_strategy.data_manager.config import load_data_config, project_path
from my_strategy.data_manager.external_market import OHLC, ExternalMarketCache, training_benchmark_timing
from my_strategy.storage.db_paths import raw_db_path

from . import close_recovery, data_update, latent_api
from .expert_tail_replay import input_revision


SCHEMA = "khquant_market_update_v1"
DOWNSTREAM = (*close_recovery.CORE[1:], *close_recovery.AUXILIARY)
LOG = logging.getLogger(__name__)
_STAGE_ERRORS = (OSError, ValueError, KeyError, TypeError, RuntimeError, AssertionError, sqlite3.Error,
                 latent_api.RouteError)


class UpdateInProgress(RuntimeError):
    pass


class CoverageError(ValueError):
    def __init__(self, coverage: dict):
        super().__init__(coverage["error"])
        self.coverage = coverage


def result_directory(config: dict | None = None) -> Path:
    config = config if config is not None else load_data_config()
    root = project_path(config.get("data_root", "my_strategy/data"))
    return root / "metadata" / "market_updates"


def benchmark_quality() -> dict:
    """Read the latest benchmark ingestion evidence without opening the warehouse."""
    root = result_directory().parent.parent
    path = root / "raw" / "external_market" / "csi300.parquet"
    try:
        timing = training_benchmark_timing(pd.read_parquet(path))
        if timing.empty or timing["date"].isna().any() or timing["date"].duplicated().any():
            raise ValueError("沪深300缓存日期为空、无效或重复。")
        recent = timing.sort_values("date").tail(data_update.COMPLETENESS_WINDOW)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"status": "unavailable", "preclose_sessions": [], "error": f"无法核验沪深300缓存（{type(error).__name__}）。"}
    sessions = recent.loc[recent["preclose"], "date"].dt.strftime("%Y-%m-%d").tolist()
    return {"status": "warning" if sessions else "available", "preclose_sessions": sessions, "error": ""}


@contextmanager
def _file_lock(name: str):
    """Hold one process-owned update lock beside the configured warehouse."""
    folder = raw_db_path().resolve().parent
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / name).open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise
            raise UpdateInProgress("已有数据更新任务正在运行，请等待其结束。") from error
        yield


def update_lock():
    """Serialize raw warehouse writers across browser and CLI processes."""
    return _file_lock(".market-update.lock")


def scheduler_lock():
    """Hold the process lease for this warehouse across both scheduler loops."""
    return _file_lock(".workbench-scheduler.lock")


def pipeline_lock():
    """Serialize market workers through their downstream publications."""
    return _file_lock(".market-pipeline.lock")


def _stock_sessions(end: str, limit: int = data_update.COMPLETENESS_WINDOW) -> list[tuple[str, int]]:
    path = raw_db_path().resolve(strict=True)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
        rows = connection.execute(
            """SELECT date, COUNT(DISTINCT CASE WHEN has_trade_price=1 THEN stock END) FROM stock_daily_normalized
               WHERE date <= ? GROUP BY date ORDER BY date DESC LIMIT ?""",
            (end, int(limit)),
        ).fetchall()
    return [(str(day), int(count)) for day, count in reversed(rows)]


def _coverage(cache: ExternalMarketCache, end: str, calendar: pd.DatetimeIndex | None = None) -> dict:
    counts = _stock_sessions(end)
    current = pd.Timestamp(end)
    calendar = data_update.trading_sessions() if calendar is None else calendar
    earliest = pd.Timestamp(counts[0][0]) if counts else current
    expected_dates = calendar[(calendar >= earliest) & (calendar <= current)][-data_update.COMPLETENESS_WINDOW:]
    expected = expected_dates.strftime("%Y-%m-%d").tolist()
    if end not in expected:
        raise ValueError(f"目标日期 {end} 不是已核验的交易日。")
    stock_counts = dict(counts)
    sessions = [day for day in expected if stock_counts.get(day, 0) > 0]
    missing_stocks = [day for day in expected if day not in sessions]
    incomplete = data_update.incomplete_sessions_from_counts([(day, stock_counts[day]) for day in sessions])
    path = cache.path_for("csi300")
    benchmark = (pd.read_parquet(path) if path.is_file()
                 else pd.DataFrame(columns=["date", "available_at", "open", "high", "low", "close"]))
    timing = training_benchmark_timing(benchmark)
    dates = timing["date"]
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("沪深300缓存包含无效或重复交易日。")
    published = timing["published"]
    availability = pd.to_datetime(benchmark["available_at"], errors="coerce", utc=True)
    prices = benchmark[OHLC].apply(pd.to_numeric, errors="coerce")
    valid = (np.isfinite(prices).all(axis=1) & prices.gt(0).all(axis=1)
             & prices["low"].le(prices[["open", "close"]].min(axis=1))
             & prices["high"].ge(prices[["open", "close"]].max(axis=1)))
    now = pd.Timestamp.now(tz="UTC")
    valid &= availability.ge(published) & availability.le(now)
    known_update, update_at = timing["known_update"], timing["updated"]
    bad_update = known_update & ~(update_at.ge(published) & update_at.le(now))
    date_keys = dates.dt.strftime("%Y-%m-%d")
    invalid_updates = date_keys[bad_update & date_keys.isin(expected)].tolist()
    unverified_updates = date_keys[~known_update & valid & date_keys.isin(expected)].tolist()
    valid &= ~bad_update
    available = set(dates[valid].dt.strftime("%Y-%m-%d"))
    missing = [day for day in expected if day not in available]
    error = ""
    if missing_stocks:
        error = f"股票交易日 {missing_stocks[0]} 至 {missing_stocks[-1]} 有 {len(missing_stocks)} 日无有效行情。"
    elif missing:
        error = f"股票交易日 {missing[0]} 至 {missing[-1]} 有 {len(missing)} 日缺少有效的收盘沪深300基准。"
        if invalid_updates:
            error += f"基准更新时间异常：{'、'.join(invalid_updates)}。"
    elif incomplete:
        worst = incomplete[0]
        error = (
            f"股票交易日 {worst['date']} 只有 {worst['stocks']} 只，低于近 "
            f"{len(sessions)} 个交易日中位数 {worst['expected']} 的 {data_update.COMPLETENESS_RATIO:.0%}。"
        )
    coverage = {
        "target_date": end, "missing_stock_sessions": missing_stocks,
        "stock_sessions": sessions, "missing_benchmark_sessions": missing,
        "invalid_benchmark_update_sessions": invalid_updates, "unverified_benchmark_update_sessions": unverified_updates,
        "incomplete_sessions": incomplete, "passed": not error, "error": error,
    }
    if error:
        raise CoverageError(coverage)
    return coverage


def _publish_pipeline(result: dict, destination: Path | None, *, config: dict | None,
                      cache: ExternalMarketCache | None) -> None:
    root = cache.metadata_dir / "market_updates" if cache is not None else result_directory(config)
    path = root / f"{result['job_id']}.json"
    result["updated_at"] = latent_api._timestamp()
    data_update._write_result(path, result)
    if destination is not None and destination.resolve() != path.resolve():
        data_update._write_result(destination, result)


def _recheck_partial(target: str) -> dict:
    """Reconcile dated nontrading evidence without rewriting the download receipt."""
    with closing(sqlite3.connect(raw_db_path().resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
        validation = data_update._validate_target(db, target)
        missing = {row[0] for row in db.execute(
            "SELECT stock FROM securities WHERE raw_rows>0 EXCEPT "
            "SELECT stock FROM stock_daily_normalized WHERE date=? AND has_trade_price=1", (target,))}
    unverified = missing.difference(data_update._confirmed_nontrading(target))
    return {"passed": validation["passed"] and not unverified, "validation": validation,
            "verified_no_trade": len(missing) - len(unverified), "missing": sorted(unverified)}


def _can_retry_tail(source: dict, revision: dict, recheck: dict) -> bool:
    """Only the tail may try to resolve unknown trading status against these pinned bars."""
    previous = source.get("local_tail_inputs") or {}
    stock = source.get("stock_update") or {}
    tail = (source.get("pipeline") or {}).get("tail") or {}
    return bool(
        source.get("raw_status") == "partial" and tail.get("status") in {"failed", "running"}
        and stock.get("target_date") == source.get("target_date") and not stock.get("incomplete_sessions")
        and (stock.get("validation") or {}).get("passed") and (recheck.get("validation") or {}).get("passed")
        and recheck.get("missing")
        and all(previous.get(key) and previous[key] == revision.get(key) for key in ("raw_db", "benchmark"))
    )


def staged_skips(source: dict, revision: dict, recheck: dict) -> dict[str, str]:
    """Return only validated, still absent symbols from this exact warehouse revision."""
    from . import close_tail

    if (not _can_retry_tail(source, revision, recheck) or source.get("local_tail_inputs") != revision
            or source.get("schema") != SCHEMA or not (source.get("coverage") or {}).get("passed")
            or source.get("raw_db_path") != str(raw_db_path().resolve())):
        return {}
    try:
        staged = source["pipeline"]["tail"].get("staged") or {}
        rows = close_tail.pending_nontrading(source["target_date"], staged)
        if not rows.keys() <= set(recheck["missing"]):
            raise ValueError("暂存无交易名单与原始行情或已发布状态冲突。")
        return rows
    except _STAGE_ERRORS:
        LOG.warning("暂存证据无法复核，继续下载原仓缺口。", exc_info=True)
        return {}


def _strategy_versions() -> dict:
    """Pin mutable aliases separately from the data revision, without opening the registry for writes."""
    from my_strategy.model_registry import strategy_lifecycle
    from my_strategy.model_registry.registry import DEFAULT_REGISTRY_PATH, read_only_registry

    if not DEFAULT_REGISTRY_PATH.is_file():
        return {}
    versions = {}
    with read_only_registry():
        for role in ("production", "research_best"):
            try:
                active = strategy_lifecycle.resolve(role)
            except _STAGE_ERRORS:
                if role == "production":
                    raise
                LOG.exception("Research selection unavailable during close")
                versions[role] = None
                continue
            if active:
                versions[role] = [active["package_id"], active["revision"]]
    return versions


def strategy_changed(receipt: dict) -> bool:
    """Older receipts carry the research identity only inside the original ledger."""
    if "strategy_versions" in receipt:
        return receipt["strategy_versions"] != _strategy_versions()
    ledger = ((receipt.get("pipeline") or {}).get("ledger") or {}).get("result") or {}
    run_id = ledger.get("run_id")
    if not run_id or not latent_api.ID.fullmatch(run_id):
        return False
    from my_strategy.core.paths import artifact_run_dir
    from .production_backtest_run import REPORT
    path = artifact_run_dir(run_id, create=False) / REPORT
    if not path.is_file():
        return False
    settings = latent_api._read(path).get("settings") or {}
    if not settings.get("package_id") or settings.get("selection") != "research_best":
        return False
    return _strategy_versions().get("research_best") != [settings["package_id"], settings["lifecycle_revision"]]


def _resume_raw(job_id: str, target: str, source_id: str, *, destination: Path | None,
                cache: ExternalMarketCache | None, config: dict | None, origin: str) -> dict:
    root = cache.metadata_dir / "market_updates" if cache is not None else result_directory(config)
    target = datetime.strptime(target, "%Y-%m-%d").date().isoformat()
    if (pd.Timestamp(target) not in data_update.trading_sessions()
            or target > data_update.latest_complete_session(update_after_hour=15)):
        raise ValueError("恢复目标不是已收盘的已核验交易日。")
    if (not latent_api.ID.fullmatch(source_id) or (root / f"{job_id}.json").exists()
            or (destination is not None and destination.exists())):
        raise ValueError("恢复来源或新任务编号无效。")
    source = latent_api._read(root / f"{source_id}.json")
    if (source.get("schema") != SCHEMA or source.get("job_id") != source_id
            or source.get("target_date") != target
            or Path(source.get("raw_db_path", "")).resolve() != raw_db_path().resolve()
            or source.get("raw_status", source.get("status")) not in {"completed", "partial"}
            or not (source.get("coverage") or {}).get("passed")):
        raise ValueError("恢复来源缺少该日已完成的行情与基准。")
    with closing(sqlite3.connect(raw_db_path().resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as connection:
        last = connection.execute("SELECT MAX(date) FROM stock_daily_normalized").fetchone()[0]
    if last != target:
        raise ValueError("行情日期已变化，请运行新的行情核验任务。")
    actual_cache = cache or ExternalMarketCache(config)
    checked = _coverage(actual_cache, target)
    revision = input_revision()
    previous = source.get("local_tail_inputs") or {}
    if any(previous.get(key) and previous[key] != revision.get(key) for key in ("raw_db", "benchmark")):
        raise ValueError("原始行情或沪深300基准已变化，请重新执行增量更新。")
    pipeline = source.get("pipeline", {}) if previous == revision else {}
    if previous != revision and previous.get("raw_db") and previous["raw_db"] == revision.get("raw_db"):
        # A new tail version alone cannot change the raw-bar structure index.
        changed = {key for key in previous.keys() | revision.keys() if previous.get(key) != revision.get(key)}
        if changed <= {"hfq", "execution_reference", "versioned_status", "tail_manifest"}:
            pipeline = {k: v for k, v in source.get("pipeline", {}).items() if k == "evidence"}
    raw_status = "completed"
    if (source.get("raw_status", source.get("status")) == "partial"
            or previous.get("raw_db") != revision.get("raw_db")):
        recheck = _recheck_partial(target)
        if not recheck["passed"]:
            if not _can_retry_tail(source, revision, recheck):
                raise ValueError("原始行情仍有未核验缺口，请重新执行增量更新。")
            # A staged nontrading receipt is not evidence until published and rechecked.
            raw_status = "partial"
            # Keep this retry identifiable if the worker dies before the next checkpoint.
            pipeline = {"tail": {"status": "running", "date": target, "job_id": job_id,
                                 "message": "正在恢复复权与交易状态核验。"}}
        source["raw_recheck"] = recheck
    now = latent_api._timestamp()
    message = "复用已入库行情，恢复交易状态核验。" if raw_status == "partial" else "复用已完成行情，恢复下游核验。"
    result = {**source, "monitor_version": 1, "job_id": job_id, "origin": origin, "status": raw_status, "raw_status": raw_status,
              "phase": "raw_ready", "message": message,
              "resumed_from": source_id, "pid": os.getpid(), "process_token": latent_api._process_token(os.getpid()),
              "started_at": now, "finished_at": now, "pipeline_status": "pending", "pipeline": pipeline,
              "coverage": checked,
              "local_tail_inputs": revision, "error": ""}
    for field in ("core_status", "auxiliary_status", "local_only", "verified_existing", "tail_options"):
        result.pop(field, None)
    if (source.get("core_status") == "completed" and raw_status == "completed"
            and previous == revision and not strategy_changed(source)):
        result["core_status"] = "completed"
    _publish_pipeline(result, destination, config=config, cache=cache)
    return result


def _refresh_evidence(day: str) -> dict:
    from . import evidence_store, score_evidence

    if not evidence_store.index_path().is_file():
        return {"status": "skipped", "message": "尚未配置结构证据索引。"}
    output = score_evidence.refresh(day)
    if not isinstance(output, dict) or output.get("status") != "ready" or output.get("latest_date", "") < day:
        raise ValueError("结构证据索引未核验到目标交易日。")
    return {key: output[key] for key in ("latest_date", "revision", "cases") if key in output}


def _refresh_shadow(result: dict) -> dict:
    from . import rag_observation
    from .rag_shadow import root_path
    from .rag_shadow_jobs import notify_update

    if observed := rag_observation.notify("shadow", result):
        return observed
    if not (root_path() / "routing.json").is_file():
        return {"status": "skipped", "message": "尚未配置影子策略。"}
    return notify_update(result) or {}


def _notify_evolution(result: dict) -> dict:
    from .expert_joint_evolution import _state, notify_update

    if not _state()["enabled"]:
        return {"status": "skipped", "message": "自动联合优化已关闭。"}
    notify_update(result)
    return {"message": "已通知自动联合优化队列。"}


def _notify_fusion(result: dict) -> dict:
    from . import rag_observation
    from .rag_expert_fusion_live import notify_update

    if observed := rag_observation.notify("fusion", result):
        return observed
    return notify_update(result) or {"message": "已通知融合策略队列。"}


def _notify_retraining() -> dict:
    # The durable market receipt is the queue. Only the scheduler holding the
    # warehouse lease consumes it, even if a command-line update exits first.
    return {"status": "completed", "message": "已发布收盘回执，正式调度按重训开关与周期读取。"}


def _refresh_market(day: str) -> dict:
    from .market_quotes import refresh
    from .market_context import refresh_selected_frozen

    result = refresh(day)
    try:
        frozen = refresh_selected_frozen()
    except _STAGE_ERRORS as exc:
        LOG.warning("Retrying market view for production alone: %s", exc)
        frozen = refresh_selected_frozen("production")
        result["repair"] = {"research_best": str(exc)}
    if frozen.get("status") not in {"completed", "skipped"}:
        raise ValueError(frozen.get("message", "策略回测的冻结市场视图未完成。"))
    return {**result, "frozen_strategies": frozen}


def _prepare_tail(target: str, **options) -> dict:
    from .expert_config import _ARCHIVE
    from .expert_joint_evolution import active_hybrid_fallback, prepare_tail

    if not _ARCHIVE["roster"].is_file() or not (base := active_hybrid_fallback()):
        return {"status": "skipped", "message": "未配置冻结股票池或专家来源。"}
    return prepare_tail(target, base, **options)


def _operational_replay(target: str, replay: dict) -> dict:
    """Isolate optional replay failures only after checking the actual live source."""
    from . import production_backtest, production_preflight, stock_score_sources

    channels = replay.get("channels") or {}
    production = channels.get("production", {})
    if not channels or production.get("status") == "failed":
        return replay
    repair = {role: row.get("reason") or "回放未完成" for role, row in channels.items()
              if row.get("status") == "failed"}
    research = channels.get("research_best", {})
    if production.get("status") == "skipped":
        model = production_backtest.current_model(selection="production")
        if model.get("kind") != "expert" or not model.get("package_id"):
            return replay
        try:
            if research.get("status") != "completed" or research.get("end") != target:
                raise ValueError("研究归档未覆盖收盘日。")
            archive = production_backtest._pinned(research["model_id"], None)
            stock_score_sources._incumbent(model, archive.report["incumbent"])
        except _STAGE_ERRORS as exc:
            LOG.warning("Resolving the incumbent independently: %s", exc)
            archive = production_preflight.native_archive(model)
            production_preflight.ensure_coverage(archive, target)
            replay = {**replay, "native_model_id":archive.metadata["model_id"]}
    elif production.get("status") != "completed" or production.get("end") != target:
        return replay
    return {**replay, "status":"completed", "end":target,
            **({"repair":repair, "message":"生产评分已核验，其他通道待恢复。"} if repair else {})}


def _operational_ledger(target: str, replay: dict) -> dict:
    """Preserve independent live publication if only a non-production ledger fails."""
    from . import production_backtest, stock_score_sources

    channels = replay.get("channels") or {}
    primary = channels.get("production", {})
    research = channels.get("research_best", {})
    if replay.get("native_model_id"):
        archive = production_backtest._pinned(replay["native_model_id"], None)
        current = production_backtest.current_model(selection="production")
        stock_score_sources._incumbent(current, archive.report["incumbent"])
        native = _model_ledger(target, archive.metadata)
        if research.get("status") == "completed" and research.get("end") == target:
            try:
                model = production_backtest.current_model(selection="research_best")
                if model["model_id"] != research["model_id"]:
                    raise ValueError("研究模型已改变。")
                other = _model_ledger(target, model)
                return {**other, "native_ledger":native["run_id"], "native_model_id":archive.metadata["model_id"]}
            except _STAGE_ERRORS as exc:
                native["repair"] = {"research_best":str(exc)}
        return {**native, "only_role":"production", "native_baseline":True,
                "native_model_id":archive.metadata["model_id"]}
    if primary.get("status") != "completed":
        return _daily_ledger(target, replay)
    model = production_backtest.current_model(selection="production")
    if (primary["model_id"] != model["model_id"] or primary.get("end") != target
            or model["selection"] != "production"):
        raise ValueError("生产评分来源或截止日发生变化。")
    if research.get("status") == "completed":
        return _daily_ledger(target, replay, isolate_research=True)
    reason = research.get("reason") or "研究回放未就绪。"
    return {**_model_ledger(target, model), "only_role":"production",
            "repair":{"research_best":reason}, "message":"已独立核验生产账本，研究账户等待恢复。"}


def _daily_ledger(target: str, replay: dict, *, isolate_research: bool = False) -> dict:
    """Keep the research anchor for compatibility and publish distinct production first."""
    from . import production_backtest

    channels = replay.get("channels") or {}
    if (channels.get("research_best") or {}).get("status") in {None, "skipped"}:
        return {"status": "skipped", "message": "当前研究版本没有独立的全量回测账本。"}
    models = {}
    for role, label in (("production", "生产"), ("research_best", "研究")):
        channel = channels.get(role) or {}
        model = production_backtest.current_model(selection=role)
        if role == "production" and model.get("kind") == "expert" and channel.get("status") in {None, "skipped"}:
            # The native incumbent is verified against the research archive by close_portfolio.
            continue
        if (channel.get("status") != "completed" or channel.get("model_id") != model["model_id"]
                or channel.get("end") != target or (model.get("package_id") and model["selection"] != role)):
            raise ValueError(f"{label}评分来源或截止日发生变化，请重新核验。")
        models[role] = model

    production = models.get("production")
    research = models["research_best"]
    if production and production.get("package_id") == research.get("package_id"):
        if production["model_id"] != research["model_id"]:
            raise ValueError("同一策略包关联了不同的回放版本。")
        production = None
    primary = _model_ledger(target, production) if production else None
    try:
        result = _model_ledger(target, research)
    except _STAGE_ERRORS as exc:
        if not isolate_research or not primary:
            raise
        LOG.warning("Research ledger unavailable after production verification: %s", exc)
        return {**primary, "only_role": "production", "repair": {"research_best": str(exc)},
                "message": "已独立核验生产账本，研究账户等待恢复。"}
    if primary:
        if primary["run_id"] == result["run_id"]:
            raise ValueError("不同策略包不能复用同一交易账本。")
        result["ledger_run_ids"] = {"production": primary["run_id"], "research_best": result["run_id"]}
        result["message"] = "已分别核验生产与研究账户的净值、委托、成交与持仓。"
    return result


def _model_ledger(target: str, model: dict) -> dict:
    """Verify or reproduce one account, keeping its exact package, start and costs."""
    from my_strategy.core.paths import ARTIFACT_ROOT, artifact_run_dir
    from my_strategy.core.run_context import make_run_id, stable_hash
    from . import market_context, production_backtest_run as account
    from .runner import write_json

    body = {"model_id": model["model_id"], "start": model["start"], "end": target, "cost": model["default_cost"]}
    if model.get("package_id"):
        body["package_id"] = model["package_id"]
        if model.get("selection") in ("production", "research_best"):
            body.update({k: model[k] for k in ("selection", "lifecycle_revision")})
    spec = account.prepare(body)
    pointer = ARTIFACT_ROOT / "close_ledgers" / (stable_hash(spec) + ".json")
    run_id = latent_api._read(pointer).get("run_id")
    if not run_id:
        run_id = make_run_id("close-ledger", target)
        status = artifact_run_dir(run_id) / "status.json"
        write_json(status, {"run_id": run_id, "status": "running", "phase": "ledger"})
        try:
            account.run(run_id, **spec)
            account.check_revision(spec["settings"])
        except _STAGE_ERRORS as error:
            write_json(status, {"run_id": run_id, "status": "failed", "message": str(error)})
            raise
        write_json(status, {"run_id": run_id, "status": "completed", "phase": "completed"})
    _, report = account.result(run_id)
    if (report["end"] != target or stable_hash({k: report[k] for k in spec}) != stable_hash(spec)
            or not report["downloads"]):
        raise ValueError("交易账本来源、配置或日期未通过核验。")
    for item in report["downloads"]:
        account.download(run_id, item["fold"], item["arm"], item["table"])
    if not pointer.exists():
        write_json(pointer, {"run_id": run_id})
    view = latent_api._read(artifact_run_dir(run_id) / "market-view-status.json")
    if view.get("status") != "completed":
        view = market_context.prepare_run_view(run_id, report["cost"])
        if view["status"] != "completed":
            raise ValueError(view["reason"])
    return {"status": "completed", "run_id": run_id, "report_url": report["report_url"],
            "message": f"已核验 {report['sessions']} 个交易日的净值、委托、成交与持仓。"}


def _downstream(result: dict, destination: Path | None, *, config: dict | None,
                cache: ExternalMarketCache | None, defer: tuple[str, ...] = ()) -> dict:
    from .close_tail import PendingCoverage
    from .expert_joint_evolution import refresh_replay

    target = result["target_date"]
    raw_status = result.get("raw_status", result["status"])
    result["raw_status"] = raw_status
    pipeline = result.setdefault("pipeline", {})
    if strategy_changed(result):
        for key in ("replay", "ledger", "market"):
            pipeline.pop(key, None)
    pipeline["raw"] = {"status": raw_status, "date": target, "message": result.get("stock_update", {}).get("message", "")}
    if (result.get("raw_recheck") or {}).get("passed"):
        pipeline["raw"]["message"] = "已复核全部原始行情和非交易证据。"
    for key in ("replay", "ledger", "market"):
        if (pipeline.get(key, {}).get("result") or {}).get("repair") and key not in defer:
            pipeline.pop(key)
            if key == "replay":
                pipeline.pop("ledger", None)
    stages = (("tail", "复权与成交参考", lambda: _prepare_tail(target, **result.get("tail_options", {}))),
              ("evidence", "结构证据索引", lambda: _refresh_evidence(target)),
              ("replay", "评分与回测", lambda: refresh_replay(target, prepared=True)
               if pipeline["tail"]["status"] == "completed" else refresh_replay(target)),
              ("ledger", "交易账本", lambda: _operational_ledger(target, pipeline["replay"].get("result", {}))),
              ("market", "市场行情与行业视图", lambda: _refresh_market(target)),
              ("retraining", "完整专家重训调度", _notify_retraining),
              ("evolution", "自动联合优化队列", lambda: _notify_evolution(result)),
              ("shadow", "影子策略", lambda: _refresh_shadow(result)),
              ("fusion", "融合策略", lambda: _notify_fusion(result)))
    result["pipeline_status"] = "running"
    for name, label, action in stages:
        if name == "retraining":
            # Durable publication boundary. Observation/queue failures have their
            # own retries and cannot turn a verified portfolio into a raw-data gap.
            result["core_status"] = ("completed" if raw_status == "completed" and all(
                pipeline.get(k, {}).get("status") in {"completed", "skipped"} for k in close_recovery.CORE)
                else "partial")
            _publish_pipeline(result, destination, config=config, cache=cache)
        # The structure index consumes the verified tail's corporate actions.
        if name != "tail" and pipeline["tail"]["status"] == "failed":
            pipeline[name] = {"status": "blocked", "date": target, "waiting_for": "tail",
                              "message": "等待复权、成交参考和交易状态核验。"}
            continue
        if name != "tail" and raw_status == "partial":
            pipeline[name] = {"status": "blocked", "date": target, "waiting_for": "raw",
                              "message": "等待原始行情缺口复核。"}
            continue
        if name == "ledger" and pipeline["replay"]["status"] not in {"completed", "skipped"}:
            pipeline[name] = {"status": "blocked", "date": target, "waiting_for": "replay",
                              "message": "等待评分与回测核验。"}
            continue
        if pipeline.get(name, {}).get("status") in {"completed", "skipped"}:
            continue
        if name in defer:
            previous = pipeline.get(name) or {}
            pipeline[name] = {**previous, "status": "failed", "date": target, "deferred": True,
                              "message": previous.get("message") or f"{label}暂不自动重试。"}
            continue
        if name not in {"tail", "evidence", "market"} and pipeline.get("evidence", {}).get("status") == "failed":
            pipeline[name] = {"status": "pending", "date": target, "waiting_for": "evidence",
                              "message": "等待结构证据索引恢复。"}
            continue
        result.update(phase=name, message=f"正在更新{label}。")
        pipeline[name] = {"status": "running", "date": target, "started_at": latent_api._timestamp(),
                          "job_id": result["job_id"],
                          "pid": os.getpid(), "process_token": latent_api._process_token(os.getpid()),
                          "message": result["message"]}
        _publish_pipeline(result, destination, config=config, cache=cache)
        try:
            if name == "replay":
                result["strategy_versions"] = _strategy_versions()
            output = action() or {}
            if name == "replay":
                output = _operational_replay(target, output)
            if name in {"replay", "ledger", "market"} and strategy_changed(result):
                raise ValueError("核验期间策略版本发生变化，请恢复该日下游阶段。")
            if output.get("status", "completed") not in {"completed", "skipped"}:
                raise ValueError(output.get("message", f"{label}未完成。"))
            pipeline[name].update(status=output.get("status", "completed"),
                                  message=output.get("message", f"{label}已处理。"),
                                  finished_at=latent_api._timestamp())
            pipeline[name]["result"] = output
            if name == "tail" and raw_status == "partial":
                result["raw_recheck"] = _recheck_partial(target)
                if result["raw_recheck"]["passed"]:
                    result["raw_status"] = raw_status = "completed"
                else:
                    pipeline["raw"]["message"] = "补充非交易证据后原始行情仍未通过复核。"
            if name == "tail" and (result.get("raw_recheck") or {}).get("passed"):
                pipeline["raw"].update(status="completed", message="补充非交易证据后已复核全部原始行情。")
            # Replay can publish new verified adjustment/tail inputs. A market
            # view made before a failed replay must be refreshed on recovery.
            if name == "replay" and "market" in pipeline:
                pipeline["market"] = {"status": "pending", "date": target, "message": "回放更新后重新核验市场视图。"}
        except _STAGE_ERRORS as error:
            LOG.exception("%s did not complete for %s", name, target)
            pipeline[name].update(status="failed", message=str(error), finished_at=latent_api._timestamp())
            if name == "tail" and isinstance(error, PendingCoverage):
                pipeline[name]["staged"] = error.staged
        # Tail and replay can publish verified inputs. Checkpoint these revisions
        # now so a later worker interruption doesn't invalidate completed work.
        if name in {"tail", "replay"}:
            result["local_tail_inputs"] = input_revision()
        _publish_pipeline(result, destination, config=config, cache=cache)
    errors = [stage["message"] for stage in pipeline.values() if stage["status"] == "failed"]
    if raw_status == "partial" and pipeline["tail"]["status"] != "failed":
        errors.append(pipeline["raw"]["message"])
    auxiliary_failed = any(pipeline.get(k, {}).get("status") == "failed" for k in close_recovery.AUXILIARY)
    result["auxiliary_status"] = ("partial" if auxiliary_failed else "completed" if all(
        pipeline.get(k, {}).get("status") in {"completed", "skipped"} for k in close_recovery.AUXILIARY)
        else "pending")
    failed = result["core_status"] != "completed" or any(
        (stage.get("result") or {}).get("repair") for stage in pipeline.values())
    result.update(status="partial" if failed else raw_status, phase="partial" if failed else raw_status,
                  pipeline_status="partial" if failed else "completed",
                  message=("行情已入库，下游核验未完成，可继续恢复。" if failed else
                           "收盘核心核验已完成，独立任务仍需恢复。" if auxiliary_failed else
                           "行情与下游核验已完成。" if raw_status == "completed" else
                           (result.get("stock_update") or {}).get("message", "行情仍有缺口。")),
                  error="；".join(errors),
                  finished_at=latent_api._timestamp(), progress=None)
    _publish_pipeline(result, destination, config=config, cache=cache)
    return result


def _v3_target(target: str) -> bool:
    """Guard both the queue and direct workers, including delayed starts after a cutover."""
    from . import v3_runtime as rt

    if not rt.enabled():
        return False
    if rt.settings()["market"] is not True:
        raise RuntimeError("V3 行情更新已暂停，禁止补采和核验。")
    if rt.read_report()["next_day"] != target:
        raise ValueError("V3 只能更新紧邻上次日结的下一交易日。")
    return True


def _v3_finish(result: dict, destination: Path | None, *, config, cache) -> dict:
    """Verify the raw warehouse and close evidence without invoking any strategy worker."""
    from . import close_tail
    from . import v3_runtime as rt

    target = result["target_date"]
    pipeline = {"raw": {"status": result["raw_status"], "date": target},
                "tail": {"status": "running", "date": target}}
    result.update(v3_only=True, phase="tail", pipeline=pipeline, pipeline_status="running",
                  status="running", message="正在核验复权、成交参考与交易状态。")
    _publish_pipeline(result, destination, config=config, cache=cache)
    try:
        stock, coverage = result["stock_update"], result["coverage"]
        if (not _v3_target(target) or stock.get("target_date") != target
                or (stock.get("validation") or {}).get("passed") is not True
                or stock.get("incomplete_sessions") or coverage.get("passed") is not True
                or coverage.get("target_date") != target or coverage.get("unverified_benchmark_update_sessions")):
            raise ValueError("个股、沪深 300 或其收盘时点仍未完成核验。")
        manifest = (result["local_tail_inputs"].get("tail_manifest") or {}).get("path")
        through = latent_api._read(Path(manifest)).get("checked_through") if manifest else None
        if not through or through > target:
            raise ValueError("缺少可连续核验的行情版本。")
        tail = close_tail.ensure(target, close_tail.window(target, through), **result.get("tail_options", {}))
        if tail.get("date") != target or tail.get("status") != "completed":
            raise ValueError("复权、成交参考或交易状态不完整。")
        if not _v3_target(target):
            raise RuntimeError("核验期间运行模式变化。")
        latest = input_revision()
        published = (latest.get("tail_manifest") or {}).get("path")
        if not published or latent_api._read(Path(published)).get("checked_through") != target:
            raise ValueError("复权和成交参考尚未发布到目标日。")
        pipeline["tail"].update(status="completed", result=tail)
        if any(latest[k] != result["local_tail_inputs"][k] for k in ("raw_db", "benchmark")):
            raise ValueError("核验期间原价或基准发生变化。")
        result["local_tail_inputs"] = latest
        result["raw_recheck"] = _recheck_partial(target)
        if result["raw_recheck"].get("passed") is not True:
            raise ValueError("交易状态核验后仍有原始行情缺口。")
        pipeline["raw"].update(status="completed")
        result.update(raw_status="completed", phase="verified", message="V3 行情和成交证据已核验。")
        _publish_pipeline(result, destination, config=config, cache=cache)
        rt.mark_verified(target, result["job_id"])
        result.update(status="completed", pipeline_status="completed", phase="completed")
    except _STAGE_ERRORS as error:
        if pipeline["tail"]["status"] != "completed":
            pipeline["tail"].update(status="failed", message=str(error))
        if isinstance(error, close_tail.PendingCoverage):
            pipeline["tail"]["staged"] = error.staged
        result.update(status="partial", pipeline_status="partial", phase="partial",
                      message=str(error), error=str(error))
    result["finished_at"] = latent_api._timestamp()
    _publish_pipeline(result, destination, config=config, cache=cache)
    return result


def run_market_update(job_id: str, end_date: str, result_path: Path | None = None, *,
                      cache: ExternalMarketCache | None = None, config: dict | None = None,
                      origin: str = "cli", verbose: bool = True, stock_update_id: str | None = None,
                      resume_job_id: str | None = None, defer: tuple[str, ...] = (),
                      verify_existing: bool = False, local_only: bool = False,
                      probe: bool = False, defer_sources: tuple[str, ...] = (),
                      retry_raw_job_id: str | None = None) -> dict:
    """Update and verify one close, or resume failed downstream stages of that close."""
    if not latent_api.ID.fullmatch(job_id):
        raise ValueError("更新任务编号无效。")
    native = _v3_target(end_date)
    if native and (resume_job_id or retry_raw_job_id or defer or defer_sources or probe):
        raise ValueError("V3 不能恢复旧版下游任务。")
    if (verify_existing and resume_job_id) or (local_only and not (resume_job_id or verify_existing)):
        raise ValueError("本地核验必须使用已有行情或有效的恢复来源。")
    with pipeline_lock():
        with update_lock():
            if native != _v3_target(end_date):
                raise RuntimeError("更新期间运行模式发生变化。")
            skips = {}
            if retry_raw_job_id:
                if not latent_api.ID.fullmatch(retry_raw_job_id) or verify_existing or resume_job_id:
                    raise ValueError("原仓补采来源无效。")
                root = cache.metadata_dir / "market_updates" if cache is not None else result_directory(config)
                prior = latent_api._read(root / f"{retry_raw_job_id}.json")
                if prior.get("target_date") == end_date and prior.get("job_id") == retry_raw_job_id:
                    skips = staged_skips(prior, input_revision(), _recheck_partial(end_date))
            result = (_resume_raw(job_id, end_date, resume_job_id, destination=result_path,
                                  cache=cache, config=config, origin=origin) if resume_job_id else
                      _run_locked(job_id, end_date, result_path, cache=cache, config=config,
                                  origin=origin, verbose=verbose, stock_update_id=stock_update_id,
                                  **({"verify_existing": True} if verify_existing else {}),
                                  **({"staged_skips": skips} if skips else {})))
        if local_only or probe or defer_sources:
            result.update(local_only=local_only, tail_options=dict(local_only=local_only, probe=probe,
                                                                   defer_sources=list(defer_sources)))
        verified = (result.get("coverage") or {}).get("passed") and result.get("status") in {"completed", "partial"}
        if native:
            if result.get("status") in {"completed", "partial"}:
                return _v3_finish(result, result_path, config=config, cache=cache)
            return result
        if _v3_target(end_date):
            raise RuntimeError("运行模式已变化，停止旧下游调度。")
        return _downstream(result, result_path, config=config, cache=cache, defer=defer) if verified else result



def _run_locked(job_id: str, end_date: str, result_path: Path | None, *,
                cache: ExternalMarketCache | None, config: dict | None, origin: str,
                verbose: bool, stock_update_id: str | None, verify_existing: bool = False,
                staged_skips: dict[str, str] | None = None) -> dict:
    target = datetime.strptime(end_date, "%Y-%m-%d").date().isoformat()
    calendar = data_update.trading_sessions()
    if pd.Timestamp(target) not in calendar or target > data_update.latest_complete_session(update_after_hour=15):
        raise ValueError(f"目标日期 {target} 不是已收盘的已核验交易日。")
    raw = raw_db_path().resolve(strict=True)
    with closing(sqlite3.connect(raw.as_uri() + "?mode=ro", uri=True)) as connection:
        latest = connection.execute("SELECT MAX(date) FROM stock_daily_normalized").fetchone()[0]
    if latest and latest > target:
        raise ValueError(f"原始仓已包含晚于目标日 {target} 的行情 {latest}，拒绝回写。")
    started_at = latent_api._timestamp()
    cache = cache or ExternalMarketCache(config)
    manifest = cache.metadata_dir / "market_updates" / f"{job_id}.json"
    destination = result_path or manifest
    stock_result_path = destination.with_name(destination.stem + ".stocks.json")
    if any(path.exists() for path in (manifest, destination, stock_result_path)):
        raise FileExistsError(f"数据更新任务已存在：{job_id}。请使用新的任务编号。")
    result = {
        "schema": SCHEMA,
        "monitor_version": 1,
        "job_id": job_id,
        "origin": origin,
        "status": "running",
        "phase": "stocks",
        "message": "正在更新个股日线。",
        "target_date": target,
        "raw_db_path": str(raw),
        "pid": os.getpid(),
        "process_token": latent_api._process_token(os.getpid()),
        "progress": None,
        "started_at": started_at,
        "updated_at": started_at,
        "finished_at": None,
        "stock_update": None,
        "benchmark_update": None,
        "benchmark_repairs": None,
        "coverage": None,
        "local_tail_inputs": None,
        "error": "",
    }

    def publish(*, final: bool = False, **fields) -> None:
        result.update(fields, updated_at=latent_api._timestamp())
        data_update._write_result(manifest, result)
        if final and destination.resolve() != manifest.resolve():
            data_update._write_result(destination, result)

    publish()
    try:
        native = _v3_target(target)
        if verify_existing:
            if latest != target:
                raise ValueError("本地行情不再匹配恢复日期。")
            publish(phase="validation", message="核验已有日线和沪深300，重建缺失回执。")
            checked = _coverage(cache, target, calendar)
            recheck = _recheck_partial(target)
            if not recheck["validation"]["passed"]:
                raise ValueError("本地原始行情存在无效或重复记录。")
            status = "completed" if recheck["passed"] else "partial"
            message = "已复核本地行情与基准。" if recheck["passed"] else "已有行情仍需核验交易状态。"
            publish(final=True, verified_existing=True, coverage=checked, raw_recheck=recheck,
                    stock_update={"target_date": target, "validation": recheck["validation"], "message": message},
                    local_tail_inputs=input_revision(), status=status, raw_status=status, pipeline_status="pending",
                    phase="raw_ready", message=message, finished_at=latent_api._timestamp())
            return result
        stock = data_update.run_update(stock_update_id or job_id + "-stocks", target, stock_result_path,
                                       config=config, on_progress=lambda progress: publish(progress=progress),
                                       verbose=verbose, **({"staged_skips": staged_skips} if staged_skips else {}))
        publish(stock_update=stock, phase="benchmark", message="正在更新沪深300基准。", progress=None)
        if stock["status"] == "failed" or stock["after"]["latest_date"] != target:
            raise ValueError(f"股票行情更新失败：{stock['message']}")
        if native != _v3_target(target):
            raise RuntimeError("市场更新期间运行模式发生变化。")
        benchmark = cache.refresh_training_benchmark()
        result["benchmark_update"] = {
            "instrument": benchmark.instrument,
            "symbol": benchmark.symbol,
            "status": benchmark.status,
            "rows": benchmark.rows,
            "error": benchmark.error,
        }
        if benchmark.status != "success":
            raise ValueError(f"沪深300更新失败：{benchmark.error}")
        if native != _v3_target(target):
            raise RuntimeError("基准更新期间运行模式发生变化。")
        publish(phase="validation", message="正在核验股票和基准覆盖。")
        try:
            result["coverage"] = _coverage(cache, target, calendar)
        except CoverageError as failure:
            result["coverage"] = failure.coverage
            if native != _v3_target(target):
                raise RuntimeError("交易日核验期间运行模式发生变化。") from failure
            repairs = cache.repair_preclose_training_benchmark(
                failure.coverage["invalid_benchmark_update_sessions"],
                before_write=lambda plan: publish(benchmark_repairs=plan, message="正在核对并修正沪深300盘中旧值。"),
            )
            if repairs is not None:
                publish(benchmark_repairs=repairs)
            if not repairs or repairs["status"] != "applied":
                raise
            result["coverage"] = _coverage(cache, target, calendar)
        result["local_tail_inputs"] = input_revision()
        status = "partial" if stock["status"] == "partial" else "completed"
    except Exception as exc:
        if isinstance(exc, CoverageError):
            result["coverage"] = exc.coverage
        publish(final=True, status="failed", phase="failed", message=str(exc), error=str(exc),
                finished_at=latent_api._timestamp(), progress=None)
        raise
    publish(final=True, status=status, raw_status=status, pipeline_status="pending", phase="raw_ready",
            message=stock["message"], finished_at=latent_api._timestamp(), progress=None)
    if verbose:
        print(json.dumps({
            "job_id": job_id, "status": status, "target_date": target,
            "coverage": result["coverage"], "result": str(destination),
        }, ensure_ascii=False), flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Append raw stocks, then CSI 300, and verify every new session.")
    parser.add_argument("--job-id", default="market-" + datetime.now().strftime("%Y%m%dT%H%M%S"))
    parser.add_argument("--end-date", default=None, help="Defaults to the latest verified post-close session.")
    parser.add_argument("--result", type=Path, default=None)
    parser.add_argument("--resume-job-id", help=argparse.SUPPRESS)
    parser.add_argument("--retry-raw-job-id", help=argparse.SUPPRESS)
    parser.add_argument("--verify-existing", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--local-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--defer-source", choices=close_recovery.SOURCES, action="append", default=[],
                        help=argparse.SUPPRESS)
    parser.add_argument("--defer", choices=DOWNSTREAM, action="append", default=[], help=argparse.SUPPRESS)
    parser.add_argument("--origin", choices=("cli", "workbench", "scheduled"), default="cli", help=argparse.SUPPRESS)
    args = parser.parse_args()
    target = args.end_date or data_update.latest_complete_session()
    try:
        result = run_market_update(args.job_id, target, args.result, origin=args.origin, resume_job_id=args.resume_job_id,
                                   retry_raw_job_id=args.retry_raw_job_id,
                                   defer=tuple(args.defer), verify_existing=args.verify_existing,
                                   local_only=args.local_only, probe=args.probe, defer_sources=tuple(args.defer_source))
    except UpdateInProgress as error:
        parser.exit(1, f"{error}\n")
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
