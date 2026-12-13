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

from . import data_update, latent_api
from .expert_tail_replay import input_revision


SCHEMA = "khquant_market_update_v1"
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
            or source.get("raw_status", source.get("status")) != "completed"
            or not (source.get("coverage") or {}).get("passed")):
        raise ValueError("恢复来源缺少该日已完成的行情与基准。")
    with closing(sqlite3.connect(raw_db_path().resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as connection:
        last = connection.execute("SELECT MAX(date) FROM stock_daily_normalized").fetchone()[0]
    if last != target:
        raise ValueError("行情日期已变化，请运行新的行情核验任务。")
    actual_cache = cache or ExternalMarketCache(config)
    checked = _coverage(actual_cache, target)
    revision = input_revision()
    # A changed input revision makes every derived stage due again.
    pipeline = source.get("pipeline", {}) if source.get("local_tail_inputs") == revision else {}
    now = latent_api._timestamp()
    result = {**source, "job_id": job_id, "origin": origin, "status": "completed", "raw_status": "completed",
              "phase": "raw_ready", "message": "复用已完成行情，恢复下游核验。",
              "resumed_from": source_id, "pid": os.getpid(), "process_token": latent_api._process_token(os.getpid()),
              "started_at": now, "finished_at": now, "pipeline_status": "pending", "pipeline": pipeline,
              "coverage": checked,
              "local_tail_inputs": revision, "error": ""}
    _publish_pipeline(result, destination, config=config, cache=cache)
    return result


def _refresh_evidence(day: str) -> dict:
    from . import evidence_store

    if not evidence_store.index_path().is_file():
        return {"status": "skipped", "message": "尚未配置结构证据索引。"}
    output = evidence_store.refresh(day)
    if not isinstance(output, dict) or output.get("status") != "ready" or output.get("latest_date", "") < day:
        raise ValueError("结构证据索引未核验到目标交易日。")
    return {key: output[key] for key in ("latest_date", "revision", "cases") if key in output}


def _refresh_shadow(result: dict) -> dict:
    from .rag_shadow import root_path
    from .rag_shadow_jobs import notify_update

    if not (root_path() / "routing.json").is_file():
        return {"status": "skipped", "message": "尚未配置影子策略。"}
    notify_update(result)
    return {}


def _notify_evolution(result: dict) -> dict:
    from .expert_joint_evolution import _state, notify_update

    if not _state()["enabled"]:
        return {"status": "skipped", "message": "自动联合优化已关闭。"}
    notify_update(result)
    return {"message": "已通知自动联合优化队列。"}


def _notify_fusion(result: dict) -> dict:
    from .rag_expert_fusion_live import notify_update

    notify_update(result)
    return {"message": "已通知融合策略队列。"}


def _notify_retraining() -> dict:
    # The durable market receipt is the queue. Only the scheduler holding the
    # warehouse lease consumes it, even if a command-line update exits first.
    return {"status": "completed", "message": "已发布收盘回执，正式调度按重训开关与周期读取。"}


def _refresh_market(day: str) -> dict:
    from .market_quotes import refresh
    from .market_context import refresh_selected_frozen

    result = refresh(day)
    frozen = refresh_selected_frozen()
    if frozen.get("status") not in {"completed", "skipped"}:
        raise ValueError(frozen.get("message", "策略回测的冻结市场视图未完成。"))
    return {**result, "frozen_strategies": frozen}


def _downstream(result: dict, destination: Path | None, *, config: dict | None,
                cache: ExternalMarketCache | None) -> dict:
    from .expert_joint_evolution import refresh_replay

    target = result["target_date"]
    raw_status = result.get("raw_status", result["status"])
    result["raw_status"] = raw_status
    pipeline = result.setdefault("pipeline", {})
    pipeline["raw"] = {"status": raw_status, "date": target, "message": result.get("stock_update", {}).get("message", "")}
    stages = (("evidence", "结构证据索引", lambda: _refresh_evidence(target)),
              ("replay", "评分与回测", lambda: refresh_replay(target)),
              ("market", "市场行情与行业视图", lambda: _refresh_market(target)),
              ("retraining", "完整专家重训调度", _notify_retraining),
              ("evolution", "自动联合优化队列", lambda: _notify_evolution(result)),
              ("shadow", "影子策略", lambda: _refresh_shadow(result)),
              ("fusion", "融合策略", lambda: _notify_fusion(result)))
    result["pipeline_status"] = "running"
    failed = False
    replay_refreshed = False
    for name, label, action in stages:
        if (pipeline.get(name, {}).get("status") in {"completed", "skipped"}
                and not (name == "market" and replay_refreshed)):
            continue
        if name not in {"evidence", "market"} and pipeline.get("evidence", {}).get("status") == "failed":
            pipeline[name] = {"status": "pending", "date": target, "message": "等待结构证据索引恢复。"}
            continue
        result.update(phase=name, message=f"正在更新{label}。")
        pipeline[name] = {"status": "running", "date": target, "started_at": latent_api._timestamp(),
                          "pid": os.getpid(), "process_token": latent_api._process_token(os.getpid()),
                          "message": result["message"]}
        _publish_pipeline(result, destination, config=config, cache=cache)
        try:
            output = action() or {}
            if output.get("status", "completed") not in {"completed", "skipped"}:
                raise ValueError(output.get("message", f"{label}未完成。"))
            pipeline[name].update(status=output.get("status", "completed"),
                                  message=output.get("message", f"{label}已处理。"),
                                  finished_at=latent_api._timestamp())
            pipeline[name]["result"] = output
            # Replay can publish new verified adjustment/tail inputs. A market
            # view made before a failed replay must be refreshed on recovery.
            replay_refreshed = replay_refreshed or name == "replay"
        except _STAGE_ERRORS as error:
            LOG.exception("%s did not complete for %s", name, target)
            pipeline[name].update(status="failed", message=str(error), finished_at=latent_api._timestamp())
            failed = True
        _publish_pipeline(result, destination, config=config, cache=cache)
    result["local_tail_inputs"] = input_revision()
    result.update(status="partial" if failed else raw_status, phase="partial" if failed else raw_status,
                  pipeline_status="partial" if failed else "completed",
                  message=("行情已入库，下游核验未完成，可继续恢复。" if failed else
                           (result.get("stock_update") or {}).get("message", "行情与下游核验已完成。")),
                  error="；".join(stage["message"] for stage in pipeline.values() if stage["status"] == "failed"),
                  finished_at=latent_api._timestamp(), progress=None)
    _publish_pipeline(result, destination, config=config, cache=cache)
    return result


def run_market_update(job_id: str, end_date: str, result_path: Path | None = None, *,
                      cache: ExternalMarketCache | None = None, config: dict | None = None,
                      origin: str = "cli", verbose: bool = True, stock_update_id: str | None = None,
                      resume_job_id: str | None = None) -> dict:
    """Update and verify one close, or resume failed downstream stages of that close."""
    if not latent_api.ID.fullmatch(job_id):
        raise ValueError("更新任务编号无效。")
    with pipeline_lock():
        with update_lock():
            result = (_resume_raw(job_id, end_date, resume_job_id, destination=result_path,
                                  cache=cache, config=config, origin=origin) if resume_job_id else
                      _run_locked(job_id, end_date, result_path, cache=cache, config=config,
                                  origin=origin, verbose=verbose, stock_update_id=stock_update_id))
        verified = (result.get("coverage") or {}).get("passed") and result.get("status") in {"completed", "partial"}
        return _downstream(result, result_path, config=config, cache=cache) if verified else result



def _run_locked(job_id: str, end_date: str, result_path: Path | None, *,
                cache: ExternalMarketCache | None, config: dict | None, origin: str,
                verbose: bool, stock_update_id: str | None) -> dict:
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
        stock = data_update.run_update(stock_update_id or job_id + "-stocks", target, stock_result_path,
                                       config=config, on_progress=lambda progress: publish(progress=progress), verbose=verbose)
        publish(stock_update=stock, phase="benchmark", message="正在更新沪深300基准。", progress=None)
        if stock["status"] == "failed" or stock["after"]["latest_date"] != target:
            raise ValueError(f"股票行情更新失败：{stock['message']}")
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
        publish(phase="validation", message="正在核验股票和基准覆盖。")
        try:
            result["coverage"] = _coverage(cache, target, calendar)
        except CoverageError as failure:
            result["coverage"] = failure.coverage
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
    parser.add_argument("--origin", choices=("cli", "workbench", "scheduled"), default="cli", help=argparse.SUPPRESS)
    args = parser.parse_args()
    target = args.end_date or data_update.latest_complete_session()
    try:
        result = run_market_update(args.job_id, target, args.result, origin=args.origin, resume_job_id=args.resume_job_id)
    except UpdateInProgress as error:
        parser.exit(1, f"{error}\n")
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
