"""Freeze, capture, and replay the fixed 120-stock RAG shadow pipeline."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
from pyarrow.parquet import read_schema

from my_strategy.core.paths import DATA_ROOT, artifact_run_dir
from my_strategy.core.run_context import RunContext, create_run_context, stable_hash
from my_strategy.latent_quant.domestic_runner import BASELINE_ID, FrozenInputs, _sha
from my_strategy.latent_quant.execution import _EXECUTION_COLUMNS
from my_strategy.model_registry.registry import default_registry
from my_strategy.storage.db_paths import raw_db_path
from . import rag_shadow as store
from .data_update import trading_sessions
from .evidence_build import _lock
from .rag_opt_execution import DOUBLE_COST_FLOOR
from .rag_shadow_paper import plan_paper, replay_paper
from .rag_shadow_scoring import archived_day, load_daily_bundle, load_scorer, score_day, source_readiness
from .runner import _write_table, write_json


def _sources() -> tuple[Path, Path]:
    return artifact_run_dir(store.SOURCE_STUDY, create=False), artifact_run_dir(store.REFERENCE, create=False)


def _roster() -> pd.DataFrame:
    source = artifact_run_dir(BASELINE_ID, create=False) / "data_snapshots" / "roster.parquet"
    return pd.read_parquet(source).set_index("stock").sort_index()


def _engineering_inputs(start: str, end: str) -> FrozenInputs:
    base = artifact_run_dir(BASELINE_ID, create=False) / "data_snapshots"
    window = [("date", ">=", pd.Timestamp(start)), ("date", "<=", pd.Timestamp(end))]
    path = base / "panel.parquet"
    fields = set(read_schema(path).names)
    panel = pd.read_parquet(path, columns=[column for column in _EXECUTION_COLUMNS if column in fields], filters=window)
    market = pd.read_parquet(base / "market_status.parquet", filters=window)
    benchmark = pd.read_parquet(base / "benchmark.parquet", filters=window).set_index("date").sort_index()
    panel = panel.sort_values(["date", "stock"]).reset_index(drop=True)
    return FrozenInputs(panel, pd.DatetimeIndex(benchmark.index), benchmark["daily_return"], market,
                        _roster(), {"source_run_id": BASELINE_ID})


def _scorer(candidate: dict):
    scorer = load_scorer(*_sources())
    if stable_hash(scorer.manifest) != candidate["identity"]["model_version"]:
        raise ValueError("当前模型文件和校准参数与候选版本不一致。")
    return scorer


def freeze_candidate(*, root: Path | None = None, registry=None) -> dict:
    """Register a reproducible shadow candidate through the SQLite lifecycle."""
    root = root or store.root_path()
    registry = registry or default_registry()
    root.mkdir(parents=True, exist_ok=True)
    relative, absolute = _sources()
    result = store._read(absolute / "reports" / "rag-optimization.json")
    if result["decision"]["state"] != "research_only" or result.get("locked_history") is not None:
        raise ValueError("固定研发来源与预登记的影子策略状态不符。")
    scorer = load_scorer(relative, absolute)
    symbols = _roster().index.to_list()
    if len(symbols) != store.SCOPE_COUNT or len(set(symbols)) != len(symbols):
        raise ValueError("候选需要固定且无重复的 120 股证券名单。")
    identity = {
        "relative_run": relative.name, "absolute_run": absolute.name, "models": scorer.manifest,
        "model_version": stable_hash(scorer.manifest), "scope": symbols,
        "absolute_floor": DOUBLE_COST_FLOOR, "top_n": 10, "rebalance_days": 5,
        "retrieval_label_end": store.DEVELOPMENT_END, "signal_price_basis": "verified_hfq",
        "fill_price_basis": "next_open_raw", "cost_scenarios": ["normal", "double"],
        "source_report_sha256": _sha(absolute / "reports" / "rag-optimization.json"),
    }
    candidate_id = stable_hash(identity)[:16]
    with _lock(root / "state.lock"):
        path = store._path(root, candidate_id)
        if path.is_file():
            existing = store._record(root, candidate_id)
            entry = registry.find_by_name(store.KIND, f"rag-shadow:{candidate_id}", stage="candidate")
            if entry is None or entry.model_id != existing["registry_model_id"]:
                raise ValueError("候选清单未与 SQLite 研究登记对齐。")
            return existing
        pending_path = path.with_name("registration.json")
        if pending_path.is_file():
            pending = store._read(pending_path)
            context = RunContext(**pending["run"])
            if context.config_hash != stable_hash(identity):
                raise ValueError("待恢复候选的参数摘要与冻结版本不一致。")
        else:
            now = store._now()
            calendar = pd.DatetimeIndex(trading_sessions())
            upcoming = calendar[calendar > pd.Timestamp(now.date())]
            if upcoming.empty:
                raise ValueError("待补充下一交易日的已核验交易日历。")
            context = create_run_context(task="rag-shadow-freeze", as_of_date=now.date(),
                                         data_version=identity["model_version"], config=identity)
            pending = {"run": context.to_dict(), "registered_at": now.isoformat(timespec="seconds"),
                       "first_session": upcoming[0].date().isoformat()}
            write_json(pending_path, pending)
        report = absolute / "reports" / "rag-optimization.json"
        entry = registry.register(name=f"rag-shadow:{candidate_id}", kind=store.KIND,
                                  stage="candidate", run_id=context.run_id, model_path=path,
                                  report_path=report, params={"mode": "shadow", "formal_release_eligible": False,
                                                             "identity_sha256": stable_hash(identity)})
        payload = {
            "schema": store.SCHEMA, "mode": "shadow", "candidate_id": candidate_id,
            "formal_release_eligible": False, "registered_at": pending["registered_at"],
            "first_session": pending["first_session"], "identity": identity,
            "registry_model_id": entry.model_id, "run_id": context.run_id,
        }
        record = {**payload, "manifest_sha256": stable_hash(payload)}
        context.write_metadata({"candidate_id": candidate_id, "candidate_manifest_sha256": record["manifest_sha256"]})
        write_json(path, record)
        return record


def _row_records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records", date_format="iso", double_precision=15, force_ascii=False))


def _neighbors(source: Path, day: str) -> dict[str, list[dict]]:
    path = source / "data_snapshots" / "neighbor-evidence.parquet"
    selects = pd.read_parquet(path, columns=[
        "stock", "neighbor_stock", "neighbor_date", "neighbor_start", "similarity", "rank",
    ], filters=[("date", "==", pd.Timestamp(day)), ("mode", "==", "numeric"), ("rank", "<=", 5)])
    result = {}
    for row in selects.sort_values(["stock", "rank"]).itertuples(index=False):
        begin, end = pd.Timestamp(row.neighbor_start).date().isoformat(), pd.Timestamp(row.neighbor_date).date().isoformat()
        result.setdefault(row.stock, []).append({
            "symbol": row.neighbor_stock, "start": begin, "date": end, "window": 60,
            "score": round(float(row.similarity), 6),
            "evidence_url": "/api/stock-chart/view?" + urlencode({"symbol": row.neighbor_stock, "start": begin, "end": end}),
        })
    return result


def _rows(predictions: pd.DataFrame, symbols: list[str], neighbors: dict[str, list[dict]]) -> list[dict]:
    output = []
    matched = predictions.set_index("stock").to_dict("index")
    for symbol in symbols:
        item = matched.get(symbol)
        if item is None:
            output.append({"symbol": symbol, "status": "abstain", "eligible": False,
                           "reason": "该股票缺少合格的当日行情、结构或近邻特征。"})
            continue
        value = float(item["absolute_q50"])
        threshold = value >= DOUBLE_COST_FLOOR
        output.append({
            "symbol": symbol, "status": "ready", "relative": {key: float(item[key]) for key in store.SCORE_FIELDS},
            "absolute": {key: float(item[f"absolute_{key}"]) for key in store.SCORE_FIELDS},
            "eligible": threshold, "rag_available": bool(item["rag_available"]),
            "reason": "达到绝对收益成本门槛" if threshold else "绝对收益中位预测低于成本门槛",
            "neighbors": neighbors.get(symbol, []),
        })
    return output


def _ledger(replayed: dict) -> list[dict]:
    tables = []
    for cost, package in replayed["scenarios"].items():
        fills = package["trades"].assign(cost_scenario=cost)
        tables.extend(_row_records(fills))
    return tables


def _write_replay(context, result: dict) -> dict:
    for cost, package in result["scenarios"].items():
        for name in ("daily", "orders", "trades", "positions", "selection_daily", "decision_operations"):
            _write_table(context.subdir("backtests") / f"{cost}-{name}.parquet", package[name])
    return {key: value for key, value in result.items() if key != "scenarios"}


def _replay(start: str, end: str, root: Path) -> dict:
    """Run a real engineering replay inside the opened OOS3 development range."""
    start, end = store._day(start), store._day(end)
    if not "2026-04-01" <= start < end <= store.DEVELOPMENT_END:
        raise ValueError("工程回放须位于已打开的第三折 2026-04-01 至 2026-07-28。")
    root = root or store.root_path()
    candidate = store._active(root)
    if candidate is None:
        raise ValueError("请先选择已登记的影子候选。")
    data = _engineering_inputs(start, end)
    sessions = data.sessions
    if len(sessions) < 2 or sessions[0].date().isoformat() != start or sessions[-1].date().isoformat() != end:
        raise ValueError("回放起止日须是实际交易日。")
    scorer = _scorer(candidate)
    relative, absolute = _sources()
    index_revision = store._read(relative / "config" / "study.json")["index_revision"]
    spec = {"start": start, "end": end, "mode": "replay", "candidate_id": candidate["candidate_id"]}
    job_file = store._path(root, candidate["candidate_id"]).parent / "replay-jobs" / (stable_hash(spec) + ".json")
    days = sessions.strftime("%Y-%m-%d").tolist()
    existing_days = set(store._days(root, candidate["candidate_id"], "replay")).intersection(days)
    if job_file.is_file():
        job = store._read(job_file)
        context = RunContext(**job)
        report = context.subdir("reports") / "rag-shadow-engineering.json"
        if report.is_file():
            completed = store._read(report)
            for day, digest in completed["snapshots"].items():
                if store._snapshot(root, candidate["candidate_id"], "replay", day)["sha256"] != digest:
                    raise ValueError("复用的历史回放快照不一致。")
            return completed
    else:
        if existing_days:
            raise ValueError("该区间与另一份已封存的工程回放重叠。")
        context = create_run_context(task="rag-shadow-engineering", as_of_date=end, config=spec,
                                     data_version=index_revision)
        write_json(job_file, context.to_dict())
    for day in existing_days:
        if store._snapshot(root, candidate["candidate_id"], "replay", day)["metadata"]["run_id"] != context.run_id:
            raise ValueError("该区间与另一份已封存的工程回放重叠。")
    day_outputs = {}
    for when in sessions:
        day = when.date().isoformat()
        scored, evidence = archived_day(scorer, day, relative, absolute)
        day_outputs[day] = (scored, evidence)
    forecasts = pd.concat([item[0] for item in day_outputs.values()], ignore_index=True)
    paper = replay_paper(data, forecasts, start=start, through=end, calendar=data.sessions, run_id=context.run_id)
    info = _write_replay(context, paper)
    ledger = _ledger(paper)
    ledger_days = {trade["signal_date"] for trade in ledger}
    last_ledger_day = None
    published = {}
    for day, (scores, proof) in day_outputs.items():
        rows = _rows(scores, candidate["identity"]["scope"], _neighbors(relative, day))
        same_day = [trade for trade in ledger if trade.get("signal_date") == day]
        if day in ledger_days:
            last_ledger_day = day
        metadata = {"run_id": context.run_id, "index_revision": index_revision, "score_reconciliation": proof,
                    "accounting": paper["accounting"], "through": end, "last_ledger_day": last_ledger_day}
        published[day] = store.publish_day(root, candidate, "replay", day, rows=rows,
                                           metadata=metadata, ledger=same_day)["sha256"]
    result = {
        "schema": store.SCHEMA, "state": "replay", "status": "completed", "run_id": context.run_id,
        "candidate_id": candidate["candidate_id"], "first": start, "last": end,
        "replay_sessions": len(sessions), "paper": info, "snapshots": published, "prospective_sessions": 0,
    }
    write_json(context.subdir("reports") / "rag-shadow-engineering.json", result)
    context.write_metadata({"candidate_id": candidate["candidate_id"], "shadow_engineering": result})
    return result


def replay(start: str, end: str, *, root: Path | None = None) -> dict:
    """Serialize engineering replays. Repeated jobs recover the same RunContext."""
    root = root or store.root_path()
    with _lock(root / "replay.lock"):
        return _replay(start, end, root)


def _abstain(root: Path, candidate: dict, day: str, cause: str, **evidence) -> dict:
    result = {"status": "abstain", "as_of": day, "message": cause, **evidence,
              "observed_at": store._now().isoformat(timespec="seconds")}
    write_json(store._path(root, candidate["candidate_id"]).with_name("attempt.json"), result)
    return result


def _verified_update(day: str) -> dict | None:
    from .market_update import result_directory

    for path in sorted(result_directory().glob("*.json"), reverse=True):
        if path.name.endswith(".stocks.json"):
            continue
        try:
            record = store._read(path)
        except (OSError, store.ShadowIntegrityError):
            continue
        if record.get("target_date") == day and record.get("status") in {"completed", "partial"} and (
            record.get("coverage") or {}
        ).get("passed") is True and record.get("schema") == "khquant_market_update_v1":
            if Path(record.get("raw_db_path", "")).resolve() == raw_db_path().resolve():
                return record
    return None


def _live_frames(root: Path, candidate: dict, day: str, raw: pd.DataFrame, forecasts: pd.DataFrame,
                 benchmark_close: float, calendar: pd.DatetimeIndex) -> tuple[FrozenInputs, pd.DataFrame]:
    dates = store._days(root, candidate["candidate_id"], "shadow")
    dates = [other for other in dates if other < day]
    first = dates[0] if dates else day
    expected = calendar[(calendar >= pd.Timestamp(first)) & (calendar < pd.Timestamp(day))]
    if [item.date().isoformat() for item in expected] != dates:
        raise ValueError("影子捕获有交易日缺口，当前账本暂缓延续。")
    rows, scores, closes = [], [], {}
    for other in dates:
        doc = store._snapshot(root, candidate["candidate_id"], "shadow", other)
        meta = doc["metadata"]
        base = artifact_run_dir(meta["run_id"], create=False) / "data_snapshots"
        bar_file, score_file = base / "market.parquet", base / "forecast.parquet"
        if _sha(bar_file) != meta["market_sha256"] or _sha(score_file) != meta["forecast_sha256"]:
            raise ValueError("已封存的影子行情或评分文件校验失败。")
        rows.append(pd.read_parquet(bar_file))
        scores.append(pd.read_parquet(score_file))
        closes[pd.Timestamp(other)] = meta["benchmark_close"]
    rows.append(raw)
    scores.append(forecasts)
    closes[pd.Timestamp(day)] = benchmark_close
    frame = pd.concat(rows, ignore_index=True)
    sessions = calendar[(calendar >= pd.Timestamp(first)) & (calendar <= pd.Timestamp(day))]
    returns = pd.Series(closes).reindex(sessions).pct_change().fillna(0.0)
    market = frame[["date", "stock", "market_status", "source"]]
    return FrozenInputs(frame, sessions, returns, market, _roster(), {}), pd.concat(scores, ignore_index=True)


def _capture(day: str, *, root: Path, update: dict | None = None, refresh_sources: bool = False,
             frozen_sources: dict | None = None) -> dict:
    """Capture only the current candidate's verified post-close day."""
    root = root or store.root_path()
    day = store._day(day)
    candidate = store._active(root)
    if candidate is None:
        return {"status": "waiting", "message": "尚无已启用的影子研究候选。"}
    identity = candidate["candidate_id"]
    report_path = store._snapshot_path(root, identity, "shadow", day)
    if report_path.is_file():
        snap = store._snapshot(root, identity, "shadow", day)
        return {"status": "completed", "run_id": snap["metadata"]["run_id"], "as_of": day, "sha256": snap["sha256"]}
    now = store._now()
    availability = source_readiness(day=day, data_root=DATA_ROOT)
    if day < candidate["first_session"] or day != now.date().isoformat() or now.hour < 15:
        return _abstain(root, candidate, day, "候选首日起，只在实际收盘后封存当日影子信号。", source_readiness=availability)
    record = update or _verified_update(day)
    if (record is None or record.get("target_date") != day or record.get("status") not in {"completed", "partial"}
            or (record.get("coverage") or {}).get("passed") is not True
            or record.get("schema") != "khquant_market_update_v1"
            or Path(record.get("raw_db_path", "")).resolve() != raw_db_path().resolve()):
        return _abstain(root, candidate, day, "缺少当日通过覆盖校验的行情更新凭证。", source_readiness=availability)
    try:
        dates = store._data_dates()
        if dates["data_date"] != day or dates["index_date"] != day or not dates["index_revision"]:
            return _abstain(root, candidate, day, "日线与 RAG 索引当前版本未对齐。", **dates)
        day_inputs = (root / "inputs" if frozen_sources else store.input_root()) / day
        provided = day_inputs / "manifest.json"
        bundle = day_inputs if provided.is_file() else day_inputs / dates["index_revision"]
        if not (bundle / "manifest.json").is_file():
            from . import rag_shadow_inputs

            if availability["status"] != "sources_covered" and refresh_sources:
                rag_shadow_inputs.refresh_sources(day, availability["verified_through"])
                availability = source_readiness(day=day, data_root=DATA_ROOT)
            if availability["status"] != "sources_covered":
                return _abstain(root, candidate, day, "缺少截至当日的已核验复权、撮合或基准数据。", source_readiness=availability)
            rag_shadow_inputs.prepare_bundle(bundle, day=day, now=store._now(), roster=_roster(),
                                             index_revision=dates["index_revision"])
        raw, evidence = load_daily_bundle(bundle, day=day, roster=candidate["identity"]["scope"],
                                          index_revision=dates["index_revision"], index_day=day,
                                          **({"frozen_sources": frozen_sources} if frozen_sources else {}))
        forecasts = score_day(_scorer(candidate), raw, day)
        calendar = pd.DatetimeIndex(trading_sessions())
        next_sessions = calendar[calendar > pd.Timestamp(day)]
        if (not len(next_sessions) or next_sessions[0].date().isoformat() != evidence["next_session"]
                or day not in evidence["calendar"]):
            raise ValueError("日包与服务配置的交易日历不一致。")
        benchmark_close = float(evidence["benchmark_close"])
        context = create_run_context(task="rag-shadow-postclose", as_of_date=day, data_version=dates["index_revision"],
                                     config={"candidate_id": identity, "day": day, "source": evidence})
        snapshot = context.subdir("data_snapshots")
        _write_table(snapshot / "market.parquet", raw)
        _write_table(snapshot / "forecast.parquet", forecasts)
        account, score_history = _live_frames(root, candidate, day, raw, forecasts, benchmark_close, calendar)
        start = account.sessions[0].date().isoformat()
        plan = plan_paper(account, score_history, start=start, signal_date=day, calendar=calendar, run_id=context.run_id)
        ledger, settlement = [], None
        if len(account.sessions) >= 2:
            paper = replay_paper(account, score_history, start=start, through=day, calendar=calendar, run_id=context.run_id)
            settlement = _write_replay(context, paper)
            ledger = [fill for fill in _ledger(paper) if fill.get("date") == day]
        current = store._data_dates()
        if dates != current:
            return _abstain(root, candidate, day, "评分期间行情或索引版本已经切换，等待同版本重试。")
        metadata = {
            **dates, "run_id": context.run_id, "benchmark_close": benchmark_close,
            "source": evidence, "market_sha256": _sha(snapshot / "market.parquet"),
            "forecast_sha256": _sha(snapshot / "forecast.parquet"), "plan": plan, "settlement": settlement,
        }
        blocked = raw.loc[raw["signal_eligible"].ne(True)].set_index("stock")["ineligible_reason"]
        rows = _rows(forecasts, candidate["identity"]["scope"], evidence.get("neighbors") or {})
        for row in rows:
            if row["status"] == "abstain" and row["symbol"] in blocked:
                row["reason"] = str(blocked[row["symbol"]])
        context.write_metadata({"candidate_id": identity, "shadow_postclose": metadata})
        result = store.publish_day(root, candidate, "shadow", day, rows=rows, metadata=metadata, ledger=ledger)
        out = {"status": "completed", "as_of": day, "run_id": context.run_id, "sha256": result["sha256"]}
        write_json(store._path(root, identity).with_name("attempt.json"), out)
        return out
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        return _abstain(root, candidate, day, f"当日影子证据校验失败。{error}", source_readiness=availability)


def capture(day: str, *, root: Path | None = None, update: dict | None = None,
            refresh_sources: bool = False, frozen_sources: dict | None = None) -> dict:
    """Serialize candidate capture, preserving one published result per trading day."""
    root = root or store.root_path()
    if not (root / "routing.json").is_file():
        return {"status": "waiting", "message": "尚无已启用的影子研究候选。"}
    with _lock(root / "capture.lock"):
        return _capture(day, root=root, update=update, refresh_sources=refresh_sources, frozen_sources=frozen_sources)


def notify_update(result: dict) -> dict | None:
    root = store.root_path()
    if not (root / "routing.json").is_file():
        return
    shadow = capture(result["target_date"], root=root, update=result, refresh_sources=True)
    if shadow["status"] == "abstain":
        store.LOG.warning("影子更新弃权。%s", shadow["message"])
        return {"status": "skipped", "message": "影子更新弃权。" + shadow["message"]}
