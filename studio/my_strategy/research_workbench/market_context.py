"""Read-only market context joining independent quotes and pinned strategy ledgers.

User selection is supplied by the tab, never inferred from the newest job.  An
explicit run remains fixed even when lifecycle aliases or live quotes advance.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
from urllib.parse import parse_qs, urlencode

import pandas as pd

from my_strategy.core.run_context import stable_hash
from . import expert_backtest_activity as activity
from . import expert_replay, expert_replay_archive as legacy, expert_replay_window, latent_api, market_close
from . import production_backtest, production_backtest_run, production_backtest_visuals as visuals, score_snapshot


_FIELDS = {"mode", "selection", "run", "model_id", "package_id", "account", "cost", "fold", "date", "view",
           "industry", "table", "page", "close_run", "score_status"}
_SCORE_STATES = ("normal", "fallback", "disabled", "unknown")
_CHANGES = ("previous_rank", "rank_change", "previous_score", "score_change")
_LABELS = {"candidate": "策略全池", "baseline": "同池基线", "watchlist": "关注股", "full_pool": "全池归档"}
_TABLES = {"candidates", "targets", "positions", "orders", "trades", "plan"}
_PAGE_SIZE = 50
LOG = logging.getLogger(__name__)


def _options(query: str) -> dict:
    try:
        values = parse_qs(query, keep_blank_values=True, max_num_fields=len(_FIELDS))
        if set(values) - _FIELDS or any(len(items) != 1 for items in values.values()):
            raise ValueError("Unknown or duplicate market filters")
        result = {key: items[0].strip() for key, items in values.items()}
        result.setdefault("mode", "archive" if result.get("run") or result.get("model_id") else "latest")
        result.setdefault("selection", "production" if result["mode"] == "latest" else "research_best")
        result.setdefault("page", "1")
        if (result["mode"] not in {"latest", "archive"} or result["selection"] not in {"research_best", "production"}
                or result.get("account", "") not in {"", *_LABELS}
                or result.get("cost", "") not in {"", "normal", "double"}
                or not re.fullmatch(r"[1-9][0-9]{0,5}", result["page"])
                or result.get("table", "positions") not in _TABLES):
            raise ValueError("Invalid market selection")
        if result.get("date"):
            expert_replay._day(result["date"])
        if result.get("run") and not latent_api.ID.fullmatch(result["run"]):
            raise ValueError("Invalid market run")
        if "close_run" in result and not latent_api.ID.fullmatch(result["close_run"]):
            raise ValueError("Invalid market report")
        if result.get("model_id") and not re.fullmatch(r"[0-9a-f]{16}", result["model_id"]):
            raise ValueError("Invalid market model")
        if result.get("package_id") and not re.fullmatch(r"[0-9a-f]{64}", result["package_id"]):
            raise ValueError("Invalid strategy package")
        if result.get("fold") and not re.fullmatch(r"[a-z][a-z0-9_]*", result["fold"]):
            raise ValueError("Invalid market fold")
        if "score_status" in result and (result.get("table") != "candidates" or result["score_status"] not in _SCORE_STATES):
            raise ValueError("Invalid score status filter")
    except ValueError as error:
        raise latent_api.RouteError(400, "invalid_market_context", "市场模式、策略、账户或日期参数不合法。") from error
    return result


def _records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records", date_format="iso", double_precision=12))


def _dates(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for key in ("date", "signal_date", "mark_date", "reference_date"):
        if key in frame:
            frame[key] = pd.to_datetime(frame[key], errors="raise").dt.strftime("%Y-%m-%d")
    return frame


@dataclass(frozen=True)
class LegacySource:
    run_id: str
    cost: str
    report: dict
    folder: Path
    accounts: tuple[str, ...]
    selected: dict
    account: str
    model_id: str = ""
    source_type: str = "run"

    def read(self, account: str, table: str) -> pd.DataFrame:
        if account != self.account:
            raise latent_api.RouteError(404, "unknown_market_account", "该归档没有所选账户。")
        path = legacy.ledger_file(self.folder, self.report, account, table)
        activity._check_account_file(self.report, self.selected, account, table, path)
        frame = legacy.read_ledger(self.folder, self.report, account, table)
        ledger_id = self.selected.get("ledger_run_id", self.run_id)
        if "run_id" not in frame or not frame["run_id"].eq(ledger_id).fillna(False).all():
            raise ValueError("市场账本与所选账户的运行身份不一致。")
        return _dates(frame)


def _open_legacy(run: str, options: dict) -> LegacySource:
    account = options.get("account") or "full_pool"
    folder, report, selected = activity._authorized(run, account)
    if options.get("cost") and options["cost"] != report["source"]["cost"]:
        raise latent_api.RouteError(409, "market_cost_mismatch", "所选成本与固定回测不一致。")
    if options.get("model_id"):
        raise latent_api.RouteError(409, "market_model_mismatch", "旧式回测不属于所选 RAG 模型。")
    if options.get("package_id"):
        from . import expert_lifecycle

        package = expert_lifecycle.resolve_package_backtest(options["package_id"])
        original = report.get("source", {})
        if (original.get("package_id", options["package_id"]) != options["package_id"]
                or package.get("kind") != "expert" or not original.get("model_version")
                or original["model_version"] != package.get("model_version")
                or original.get("selection_policy") != package.get("portfolio")):
            raise latent_api.RouteError(409, "market_package_mismatch", "旧回测的原生模型和组合参数与所选策略包不一致。")
    accounts = tuple(report.get("accounts", {})) or ("full_pool",)
    return LegacySource(run, report["source"]["cost"], report, folder, accounts, selected, account)


def _open(options: dict):
    """Resolve only a supplied run/model or the selected authoritative alias."""
    current = None
    latest = options.get("mode") == "latest" and not (options.get("run") or options.get("model_id"))
    if options.get("close_run") or latest:
        resolved = market_close.resolve(options)
        if resolved is not None:
            return resolved
    if run := options.get("run"):
        root = latent_api._run_folder(run)
        if (root / production_backtest_run.REPORT).is_file():
            source = visuals.open_run(run)
        else:
            return _open_legacy(run, options), None
    elif options.get("model_id"):
        source = visuals.open_archive(options["model_id"], options.get("cost") or "normal")
    else:
        try:
            current = production_backtest.current_model(selection=options["selection"])
        except latent_api.RouteError as error:
            if error.status != 404:
                raise
            return None, {"reason": str(error)}
        if latest and current.get("package_id"):
            return None, {"reason": "当前策略尚未发布日结，请到数据与任务查看进度。"}
        if current.get("kind") == "expert":
            # The production lane may still use a legacy expert.  Match its
            # immutable native version, not an unrelated latest research job.
            from . import expert_api

            version = current.get("model_version")
            matched, page = None, 1
            while matched is None:
                catalog = expert_api._market_runs({"page": str(page), "page_size": "100"})
                matched = next((row for row in catalog["runs"]
                                if row.get("kind", "replay") == "replay" and row.get("model_version") == version
                                and row.get("portfolio") == current.get("portfolio")
                                and (not options.get("cost") or row.get("cost") == options["cost"])), None)
                if page >= catalog.get("pagination", {}).get("pages", 1):
                    break
                page += 1
            if matched is None:
                return None, current
            source = _open_legacy(matched["run_id"], options)
            return source, current
        source = visuals.open_archive(current["model_id"], options.get("cost") or current.get("default_cost", "normal"))
    if options.get("model_id") and options["model_id"] != source.model_id:
        raise latent_api.RouteError(409, "market_model_mismatch", "回测与所选模型不一致。")
    if options.get("cost") and options["cost"] != source.cost:
        raise latent_api.RouteError(409, "market_cost_mismatch", "所选成本与固定回测不一致。")
    if options.get("package_id"):
        package_id = options["package_id"]
        if source.source_type == "run":
            valid_package = package_id == source.report.get("package_id")
        else:
            from . import expert_lifecycle

            valid_package = expert_lifecycle.resolve_package_backtest(package_id).get("model_id") == source.model_id
        if not valid_package:
            raise latent_api.RouteError(409, "market_package_mismatch", "回测与所选完整策略包不一致。")
    return source, current


def _account(source, options: dict) -> str:
    selected = options.get("account") or ("full_pool" if isinstance(source, LegacySource) else "candidate")
    if selected not in source.accounts:
        raise latent_api.RouteError(404, "unknown_market_account", "该回测没有此账户。")
    return selected


def _decision(source, account: str, table: str, day: str | None = None) -> pd.DataFrame | None:
    if not isinstance(source, LegacySource):
        from . import market_decisions

        return market_decisions.read(source, account, table, day=day)
    if table not in source.selected.get("downloads", {}):
        return None
    path = legacy.ledger_file(source.folder, source.report, account, table)
    activity._check_account_file(source.report, source.selected, account, table, path)
    frame = pd.read_parquet(path)
    ledger_id = source.selected.get("ledger_run_id", source.run_id)
    if "run_id" in frame and not frame["run_id"].eq(ledger_id).fillna(False).all():
        raise ValueError("市场候选证据与账户身份不一致。")
    if "run_id" not in frame:
        # Original decision evidence intentionally had no redundant run_id.
        # It is accepted only when the existing reader bound its bytes to a
        # terminal receipt or the content-addressed account manifest above.
        if account != "full_pool":
            return None
        cache_bound = (re.fullmatch(r"expert-full-[0-9a-f]{64}", ledger_id or "")
                       and (activity.personal._full_cache_root() / ledger_id / "manifest.json").is_file())
        if not source.report.get("terminal_evidence", {}).get(table) and not cache_bound:
            return None
    if "date" not in frame and "signal_date" in frame:
        frame = frame.assign(date=frame["signal_date"])
    frame = _dates(frame)
    return frame.loc[frame["date"].eq(day)] if day else frame


def _catalog(source, account: str) -> dict:
    if isinstance(source, LegacySource):
        return {"tables": list(source.selected.get("downloads", {})), "revision": source.run_id}
    from . import market_decisions

    return market_decisions.catalog(source, account)


def _daily(source, account: str, options: dict) -> pd.DataFrame:
    frame = _dates(source.read(account, "daily"))
    if isinstance(source, LegacySource):
        window = expert_replay_window.from_daily(source.report, frame["date"])
        frame = frame.loc[frame["date"].isin(window.sessions)]
        if options.get("fold"):
            raise latent_api.RouteError(400, "invalid_market_fold", "旧式回测没有此分段选择。")
    elif options.get("fold"):
        if options["fold"] not in {fold["id"] for fold in source.folds}:
            raise latent_api.RouteError(404, "unknown_market_fold", "该回测没有此分段。")
        frame = frame.loc[frame["fold"].eq(options["fold"])]
    if frame.empty or frame["date"].duplicated().any():
        raise ValueError("市场账户没有可核验且唯一的交易日。")
    return frame.sort_values("date")


def _strategy(source, current: dict | None, options: dict, requested: str = "") -> tuple[dict, list[str]]:
    if source is None:
        return {"status": "unavailable", "label": (current or {}).get("label", "尚无策略结果"),
                "reason": (current or {}).get("reason") or "当前策略尚无可核验的市场回测结果。",
                "account": "", "accounts": [], "folds": [], "synced": False,
                "dates": [], "candidate_status": "unavailable", "summary": {}}, []
    close = (current or {}).get("close")
    account = close["arm"] if close else _account(source, options)
    daily = _daily(source, account, options)
    dates = daily["date"].tolist()
    if options["mode"] == "archive" and requested and requested not in dates:
        raise latent_api.RouteError(422, "market_date_outside_archive", "请选择这份归档实际区间内的交易日。")
    eligible = daily.loc[daily["date"].le(requested)] if requested else daily
    if eligible.empty:
        day, row = "", {}
    else:
        row = eligible.iloc[-1]
        day = row["date"]
    catalog = _catalog(source, account)
    candidates_available = bool(set(catalog["tables"]) & {"selection_candidates", "decision_candidates", "score_components"})
    selected_fold = options.get("fold") or row.get("fold", "")
    positions, orders, trades = (_dates(source.read(account, key)) for key in ("positions", "orders", "trades"))
    if selected_fold:
        positions, orders, trades = (f.loc[f["fold"].eq(selected_fold)] for f in (positions, orders, trades))
    signal_dates = orders.loc[orders["date"].le(day)].get("signal_date", pd.Series(dtype=str)).dropna()
    known_signals = signal_dates.loc[signal_dates.le(day)]
    last_rebalance = known_signals.max() if not known_signals.empty else None
    if "decision_sessions" in catalog["tables"]:
        decisions = _decision(source, account, "decision_sessions")
        if decisions is not None and not decisions.empty:
            if selected_fold and "fold" in decisions:
                decisions = decisions.loc[decisions["fold"].eq(selected_fold)]
            completed_days = decisions.loc[decisions["date"].le(day), "date"]
            last_rebalance = completed_days.max() if not completed_days.empty else None
    position_day = positions.loc[positions["date"].eq(day)]
    states_known = "position_state" in position_day and position_day["position_state"].notna().all()
    stranded = position_day["position_state"].eq("stranded_delisted") if states_known else None
    stranded_count = int(stranded.sum()) if states_known else None
    stranded_value = activity._number(row.get("stranded_delisted_value"))
    if stranded_value is None and states_known and "market_value" in position_day:
        stranded_value = activity._number(position_day.loc[stranded, "market_value"].sum(min_count=1)) if stranded_count else 0.
    signal_day = day if candidates_available else None
    if "finite_scores" in daily:
        valid_scores = daily.loc[daily["date"].le(day) & daily["finite_scores"].gt(0), "date"]
        signal_day = valid_scores.max() if not valid_scores.empty else None
    original = source.report.get("source", {})
    legacy_source = isinstance(source, LegacySource)
    native_label = source.report.get("label") or original.get("label") or (current or {}).get("label") or "归档策略"
    package_id = source.report.get("package_id") or original.get("package_id")
    if not close:
        package_id = package_id or options.get("package_id") or (current or {}).get("package_id")
    backtest = ({"run" if legacy_source else "rag_run": source.run_id} if source.source_type == "run"
                else {"rag_model": source.model_id, "cost": source.cost})
    if package_id:
        backtest["package_id"] = package_id
    if day:
        backtest.update(account=account, date=day, cost=source.cost)
    meta = {
        "status": "available" if day else "unavailable", "kind": "legacy" if legacy_source else "rag",
        "legacy": legacy_source, "source_type": source.source_type, "run_id": source.run_id,
        "model_id": source.model_id, "package_id": package_id, "label": native_label,
        "source_run_id": original.get("source_run_id"), "model_version": original.get("model_version"),
        "selection": (current or {}).get("selection") or ("pinned" if options.get("run") or options.get("model_id") else options["selection"]),
        "evidence_level": (current or {}).get("evidence_level") or source.report.get("evidence_level"),
        "lifecycle_status": "production" if current and options["selection"] == "production" else
                            "research_candidate" if current else "archived",
        "account": account, "accounts": [{"id": key, "label": _LABELS.get(key, key)} for key in source.accounts],
        "cost": source.cost, "fold": selected_fold, "folds": list(getattr(source, "folds", ())),
        "start": dates[0], "end": dates[-1], "dates": dates, "ledger_end": dates[-1], "date": day,
        "signal_date": signal_day, "last_rebalance": last_rebalance,
        "score_count": int(row["finite_scores"]) if pd.notna(row.get("finite_scores")) else None,
        "candidate_status": "available" if candidates_available else "unavailable",
        "candidate_reason": None if candidates_available else "本归档未保存完整候选证据，不能从成交或持仓反推。",
        "sector_available": bool(source.report.get("sector_resonance")),
        "report_url": source.report.get("report_url") or f"/api/expert/replays/{source.run_id}",
        "backtest_url": f"#backtest?{urlencode(backtest)}",
        "revision": stable_hash({"run": source.run_id, "model": source.model_id, "cost": source.cost,
                                 "account": account, "fold": selected_fold, "proofs": catalog["revision"],
                                 "alias": (current or {}).get("lifecycle_revision"),
                                 "close_run": (current or {}).get("close_run")}),
        "summary": {**{key: activity._number(row.get(key)) for key in ("equity", "cash", "market_value", "net_return", "fees")},
                    "positions": len(position_day), "orders": int(orders["date"].eq(day).sum()),
                    "active_positions": len(position_day) - stranded_count if states_known else None,
                    "stranded_positions": stranded_count, "stranded_value": stranded_value,
                    "trades": int(trades["date"].eq(day).sum())},
        "reason": "行情日尚无对应策略账本，以下账户仍显示原估值日。" if requested and day != requested else None,
    }
    if close:
        market_close.decorate(meta, current, requested, source)
    return meta, dates


def _frozen_market(source, day: str) -> dict:
    """Never blend current warehouse prices into a historical account view."""
    if isinstance(source, LegacySource):
        from . import expert_sector

        payload = expert_sector.overview(source.run_id, urlencode({"date": day, "view": "archived"}))
        return {"status": payload["market_status"], "date": day, "dates": payload["dates"],
                "revision": stable_hash(payload), "industry_date": (payload.get("coverage", {}).get("price") or {}).get("end"),
                "source": "legacy_archive", "source_label": payload.get("notice", "封存行业行情"),
                "summary": {}, "industries": payload["sectors"], "coverage": payload.get("coverage", {}),
                "reason": payload.get("reason"), "legacy": payload}
    from . import market_quotes

    reference = market_quotes.frozen_reference(frozen_identity(source))
    if reference:
        result = market_quotes.frozen_snapshot(reference, day)
        result["frozen_reference"] = reference
        return result
    return {"status": "unavailable", "date": day, "dates": [], "industry_date": None,
            "revision": source.run_id, "source": "rag_archive", "source_label": "RAG 固定账本",
            "summary": {}, "industries": [], "coverage": {},
            "reason": "此 RAG 归档的行业行情需从封存输入生成独立派生视图；账户与成交仍可查看。"}


def frozen_identity(source) -> dict:
    """Identify historical market evidence independently of moving aliases."""
    report = (production_backtest._pinned(source.model_id, None).report
              if source.source_type == "archive" else source.report)
    return {"run_id": source.run_id, "model_id": source.model_id, "source_type": source.source_type,
            "report_sha256": stable_hash(report)}


def _frozen_tail(archive, items: list[dict], missing: set[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Resolve only the immutable adjusted bars pinned by this account's replay."""
    from . import expert_tail_replay, full_rag_replay_tail

    blocks, benchmarks = [], []
    versions = (expert_tail_replay.TAIL_HFQ.parent / "versions").resolve()
    for item in items:
        root, report = full_rag_replay_tail._manifest(archive, item)
        days = pd.to_datetime(sorted(missing.intersection(report["dates"])))
        if not len(days):
            continue
        hfq = report["sources"]["input_revision"]["hfq"]
        path = Path(hfq["path"]).resolve(strict=True)
        if (path.parent.parent != versions or path.name != expert_tail_replay.TAIL_HFQ.name
                or expert_replay._sha(path) != hfq["sha256"]):
            raise ValueError("续接复权文件与账户锁定的版本不一致。")
        prices = pd.read_parquet(path, columns=["date", "stock", "open", "high", "low", "close"])
        prices["date"] = pd.to_datetime(prices["date"])
        tape = pd.read_parquet(root / "data_snapshots/market.parquet",
                               columns=["date", "stock", "industry", "amount", "has_trade_price"])
        tape["date"] = pd.to_datetime(tape["date"])
        blocks.append(tape.loc[tape.date.isin(days)].merge(prices, on=["date", "stock"], how="left",
                                                          validate="one_to_one"))
        benchmark = pd.read_parquet(root / "data_snapshots/benchmark.parquet")
        benchmark.index = pd.to_datetime(benchmark["date"])
        benchmarks.append(benchmark.loc[days, "close"])
    if not blocks:
        raise ValueError("原冻结复权行情没有覆盖本次账户全部日期，未切换历史行业视图。")
    frame = pd.concat(blocks, ignore_index=True)
    if set(frame.loc[frame.close.notna(), "date"].dt.strftime("%Y-%m-%d")) != missing:
        raise ValueError("账户续接日缺少可核验复权行情。")
    return frame, pd.concat(benchmarks, verify_integrity=True)


def prepare_frozen(*, run_id: str | None = None, model_id: str | None = None, cost: str = "normal") -> dict:
    """Explicitly publish a derivative from hash-bound adjusted replay inputs.

    This operation is deliberately absent from GET readers. Parent account
    reports and cash ledgers are never rewritten, and live data is never used.
    """
    from . import expert_full_rag_historical_scores, market_quotes
    import pyarrow.parquet as pq

    if bool(run_id) == bool(model_id):
        raise ValueError("请明确指定一份运行或一份归档模型。")
    options = _options(urlencode({"mode": "archive", "cost": cost,
                                 **({"run": run_id} if run_id else {"model_id": model_id})}))
    source, _ = _open(options)
    if source is None or isinstance(source, LegacySource):
        raise ValueError("旧式回测沿用自身封存行业视图。")
    identity = frozen_identity(source)
    if saved := market_quotes.frozen_reference(identity):
        return saved
    archive = production_backtest._pinned(source.model_id, None)
    receipts = [row.get("source_receipt") for row in archive.report.get("observations", []) if row.get("source_receipt")]
    if receipts:
        if any(receipt["market_sources"] != receipts[0]["market_sources"] for receipt in receipts):
            raise ValueError("归档跨越多个行情快照，需显式分段生成行业视图。")
        files, _ = expert_full_rag_historical_scores._source_frames(receipts[0])
        panel, benchmark_path = files["panel.parquet"], files["benchmark.parquet"]
    else:
        panel = production_backtest_run._market_path(archive, "panel.parquet")
        benchmark_path = production_backtest_run._market_path(archive, "benchmark.parquet")
    available = set(pq.ParquetFile(panel).schema.names)
    required = {"date", "stock", "industry", "open", "high", "low", "close", "amount"}
    if not required <= available:
        raise ValueError("封存面板缺少复权 OHLC 或点时行业，不生成虚假的历史行业趋势。")
    columns = sorted(required | (available & {"turnover", "has_trade_price", "market_status"}))
    end = source.folds[-1]["end"]
    frame = pd.read_parquet(panel, columns=columns, filters=[("date", "<=", pd.Timestamp(end))])
    frozen_days = pd.DatetimeIndex(frame["date"].unique()).sort_values()
    start_position = frozen_days.searchsorted(pd.Timestamp(source.folds[0]["start"]))
    frame = frame.loc[frame["date"].ge(frozen_days[max(0, start_position - 80)])]
    expected = _daily(source, source.accounts[0], options)["date"]
    benchmark = pd.read_parquet(benchmark_path)
    if "date" in benchmark:
        benchmark = benchmark.set_index("date")
    closes = benchmark["close"]
    missing = set(expected) - set(pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d"))
    if missing:
        items = source.report.get("source", {}).get("full_tail", []) if run_id else []
        suffix, extra = _frozen_tail(archive, items, missing)
        frame = pd.concat([frame, suffix], ignore_index=True)
        closes = pd.concat([closes, extra], verify_integrity=True)
    return market_quotes.publish_frozen(frame, closes, identity, adjusted=True)


def refresh_selected_frozen(selection: str | None = None) -> dict:
    """Prepare only the selected lifecycle archives after an explicit update."""
    from . import full_rag_replay_tail, market_decisions

    if selection not in {None, "research_best", "production"}:
        raise ValueError("未知的市场策略来源。")
    results, prepared = {}, {}
    for lane in ((selection,) if selection else ("research_best", "production")):
        model = production_backtest.current_model(selection=lane)
        if model.get("kind") == "expert":
            results[lane] = {"status": "skipped", "reason": "旧式策略沿用原归档行业视图。"}
            continue
        identifier = model["model_id"]
        if identifier not in prepared:
            reference = prepare_frozen(model_id=identifier, cost=model.get("default_cost", "normal"))
            score_views = []
            if full_rag_replay_tail.supported(production_backtest._pinned(identifier, None)):
                for cost in ("normal", "double"):
                    path = market_decisions.materialize_components(visuals.open_archive(identifier, cost))
                    score_views.append({"cost": cost, "path": str(path)})
            prepared[identifier] = {"reference": reference, "score_views": score_views}
        results[lane] = {"status": "completed", "model_id": identifier, **prepared[identifier]}
    return {"status": "completed", "selections": results}


def prepare_run_view(run_id: str, cost: str) -> dict:
    """Record a recoverable presentation substage without invalidating cash ledgers."""
    from .runner import write_json

    folder = latent_api._run_folder(run_id)
    path = folder / "market-view-status.json"
    try:
        write_json(path, {"run_id": run_id, "status": "running"})
        reference = prepare_frozen(run_id=run_id, cost=cost)
        result = {"run_id": run_id, "status": "completed", "reference": reference}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, latent_api.RouteError) as error:
        LOG.exception("Frozen market presentation did not complete for %s", run_id)
        result = {"run_id": run_id, "status": "failed", "reason": str(error), "recoverable": True}
    try:
        write_json(path, result)
    except OSError:
        LOG.exception("Cannot persist market presentation receipt for completed replay %s", run_id)
    return result


def _live_source(options: dict, market: dict | None = None):
    """Reject a replaced same-day snapshot without invalidating an explicit historical edition."""
    source, current = _open(options)
    if (not (current or {}).get("close") or options.get("close_run")
            or options["mode"] != "latest" or current["historical"]):
        return source, current, market
    if market is None:
        market = _latest_market(options.get("date"))
    if market.get("date") == current["close"]["as_of"] and (
            market.get("revision") != current["quote_revision"] or market.get("status", "available") != "available"):
        return None, {"reason": "行情版本已变化或待核验，请等待对应日结发布。",
                      "verified_archive": {"date": current["close"]["as_of"], "run": current.get("close_run")}}, market
    return source, current, market


def _resolve_selection(options: dict, direct: dict | None = None) -> None:
    """Follow the executing version only for a moving alias. Never redirect sealed links."""
    if (options["mode"] != "latest" or options["selection"] != "research_best"
            or any(options.get(k) for k in ("close_run", "run", "model_id", "package_id"))):
        return
    if direct is None:
        from . import direct_release
        direct = direct_release.context()
    if direct["enabled"]:
        options["selection"] = "production"


def context(query: str = "") -> dict:
    from . import direct_release
    options = _options(query)
    direct = direct_release.context()
    _resolve_selection(options, direct)
    market = _latest_market(options.get("date")) if options["mode"] == "latest" else None
    source, current, market = _live_source(options, market)
    requested = options.get("date") or (market or {}).get("date") or ""
    strategy, dates = _strategy(source, current, options, requested)
    if strategy.get("close_run") and market is not None:
        strategy["synced"] = bool(strategy["synced"] and market.get("date") == requested
                                  and market.get("industry_date", requested) == requested
                                  and market.get("status", "available") == "available")
    if market is None:
        requested = requested or strategy.get("date", "")
        market = _frozen_market(source, requested) if source else {"status": "unavailable", "date": requested,
            "reason": "没有可复盘的回测。", "industries": [], "summary": {}}
    warnings = [value for value in (market.get("reason"), strategy.get("reason")) if value]
    result = {"mode": options["mode"], "selection": options["selection"], "date": requested,
              "dates": market.get("dates", []) if options["mode"] == "latest" else dates,
              "market": market, "strategy": strategy, "warnings": warnings}
    result["direct"] = direct
    if (current or {}).get("verified_archive", {}).get("run"):
        result["verified_archive"] = current["verified_archive"]
    result["context_revision"] = stable_hash(result)
    return result


def _latest_market(day: str | None = None) -> dict:
    from . import market_quotes

    latest = market_quotes.snapshot()
    if day and latest.get("dates") and day not in latest["dates"]:
        raise latent_api.RouteError(422, "market_date_unavailable", "请选择已核验市场快照提供的交易日。")
    return market_quotes.snapshot(day) if day and latest.get("dates") and day != latest.get("date") else latest


def strategy(query: str = "", *, all_rows: bool = False) -> dict:
    """The close writer can verify the whole pool once. HTTP requests remain paginated."""
    options = _options(query)
    _resolve_selection(options)
    source, current, market = _live_source(options)
    requested = options.get("date") or (market or {}).get("date") or ""
    meta, dates = _strategy(source, current, options, requested)
    table = options.get("table", "positions")
    day = requested or meta.get("date", "")
    frame, status, reason, basis = pd.DataFrame(), "available", None, "sealed_ledger"
    summary = None
    close = (current or {}).get("close")
    bound = market_close.detail(meta, close, table, day) if close and day in dates else None
    if source is None or day not in dates:
        status, reason = "unavailable", "所选日期没有该账户的封存记录。"
    elif bound is not None:
        frame, status, reason = bound
        basis = "published_close"
    elif table == "plan":
        status, reason = "unavailable", "该回测没有已发布的次日预案。"
    elif table in {"candidates", "targets"}:
        account = meta["account"]
        frame = _decision(source, account, "decision_candidates" if table == "targets" else "selection_candidates", day)
        parts = _decision(source, account, "score_components", day)
        if table == "candidates" and (frame is None or frame.empty) and parts is not None and not parts.empty:
            frame = parts.copy()
            finite = pd.to_numeric(frame["score"], errors="coerce").map(lambda value: pd.notna(value) and abs(value) != float("inf"))
            if "signal_eligible" in frame:
                finite &= frame["signal_eligible"].eq(True)
            frame = frame.loc[finite]
            basis, reason = "scores_only", "以下为当日有效评分，调仓目标请查看历史调仓记录。"
        elif table == "candidates" and frame is None:
            # Legacy decision lists can contain just the selected stocks. They are never a ranking universe.
            frame = _decision(source, account, "decision_candidates", day)
            if frame is not None:
                frame = frame.drop(columns=["global_rank", "signal_eligible", "qualified"], errors="ignore")
                basis, reason = "shortlist_only", "仅有归档候选记录，缺少全池评分。"
        elif frame is not None and parts is not None and not frame.empty:
            keys = ["date", "stock", *(["fold"] if "fold" in frame and "fold" in parts else [])]
            extra = [name for name in parts if name not in frame]
            frame = frame.join(parts.set_index(keys)[extra], on=keys, validate="one_to_one")
        if frame is None:
            frame, status, reason = pd.DataFrame(), "unavailable", meta["candidate_reason"]
        elif table == "candidates" and not frame.empty and {"stock", "score"}.issubset(frame):
            handover = bool(meta.get("handover"))
            frame, summary = score_snapshot.enrich(frame, source, account, dates, day,
                                                    handover=handover, decision=_decision)
            if basis == "shortlist_only":
                frame["comparison_reason"] = "缺少全池评分"
            if handover:
                # The incoming model's replay is not yesterday's published account.
                frame = frame.rename(columns={key: "replay_" + key for key in _CHANGES})
        elif table == "targets":
            if "target_weight" in frame:
                frame = frame.loc[frame["target_weight"].gt(0)]
            elif "selected" in frame:
                frame = frame.loc[frame["selected"].eq(True)]
            else:
                frame, status, reason = pd.DataFrame(), "unavailable", "本归档未保存约束后的目标权重。"
    else:
        frame = _dates(source.read(meta["account"], table))
        frame = frame.loc[frame["date"].eq(day)]
    if options.get("fold") and "fold" in frame:
        frame = frame.loc[frame["fold"].eq(options["fold"])]
    if options.get("industry") and "industry" in frame:
        frame = frame.loc[frame["industry"].eq(options["industry"])]
    elif options.get("industry") and not frame.empty:
        frame, status, reason = pd.DataFrame(), "unavailable", "该候选档案没有同日行业归属，不能按行业筛选。"
    if summary is not None and "score_status" in frame:
        counts = frame["score_status"].value_counts()
        summary["scope_counts"] = {key: int(counts.get(key, 0)) for key in _SCORE_STATES}
        if "window_warning" in frame:
            summary["window_warnings"] = int(frame.window_warning.notna().sum())
        if {"rag_weight_pct", "effective_rag_weight_pct"}.issubset(frame):
            enabled = frame.loc[frame["rank"].notna() & frame["rag_weight_pct"].gt(0), "effective_rag_weight_pct"]
            if not enabled.empty and enabled.notna().all():
                summary["scope_rag_coverage"] = float(enabled.gt(0).mean())
        if options.get("score_status"):
            frame = frame.loc[frame["score_status"].eq(options["score_status"])]
    elif options.get("score_status") and not frame.empty:
        frame, status, reason = pd.DataFrame(), "unavailable", "该归档没有评分状态，无法按状态筛选。"
    frame = frame.copy()
    if {"rag_weight_pct", "fallback_reason"}.issubset(frame):
        # Earlier ledgers marked missing cases even for explicitly disabled RAG.
        inactive = frame["rag_weight_pct"].eq(0) & frame["fallback_reason"].isin(["", "rag_unavailable"])
        frame.loc[inactive, "fallback_reason"] = "rag_disabled"
    if "stock" not in frame and "symbol" in frame:
        frame["stock"] = frame["symbol"]
    if "score" in frame and table in {"candidates", "targets"}:
        frame = frame.sort_values(["score", "stock"], ascending=[False, True], kind="stable")
    fields = [key for key in ("stock", "name", "industry", "score", "decision_score", "rank", "rank_from", "rank_to",
                              *_CHANGES, *("replay_" + key for key in _CHANGES), "comparison_reason",
                              "score_status", "score_label", "window_bars", "window_required", "window_reset_date", "window_warning",
                              "rag_reason", "knn_rank", "multimodal_rank",
                              "rag_rank", "rag_weight_pct", "effective_rag_weight_pct", "knn_contribution",
                              "multimodal_contribution", "rag_contribution", "fallback_reason",
                              "rag_neighbors", "rag_case_ids", "rag_latest_label_end",
                              "target_weight", "shares", "market_value", "position_state", "weight", "return_pct",
                              "pnl", "cost_price", "execution_date", "delta_shares", "amount", "estimated_fee",
                              "estimated_slippage",
                              "mark_date", "side", "action", "status", "selection_reason", "reason", "signal_date", "date",
                              "requested_shares", "filled_shares", "price", "execution_price", "fee", "fold") if key in frame]
    page_size = max(1, len(frame)) if all_rows else _PAGE_SIZE
    pages = max(1, (len(frame) + page_size - 1) // page_size)
    page = min(int(options["page"]), pages)
    rows = frame.iloc[(page - 1) * page_size:page * page_size]
    labels = {"stock": "股票", "industry": "行业", "score": "综合分", "rank": "排名", "target_weight": "目标权重",
              "shares": "持仓股数", "market_value": "持仓市值", "position_state": "持仓状态", "side": "方向",
              "action": "动作", "status": "状态", "signal_date": "信号日", "date": "日期", "reason": "原因",
              "knn_rank": "KNN 排名分", "multimodal_rank": "多模态排名分", "rag_rank": "RAG 排名分"}
    labels.update(rag_neighbors="近邻数", rag_case_ids="案例编号", rag_latest_label_end="近邻标签截止")
    labels.update(score_status="评分类型", score_label="评分状态", comparison_reason="比较说明",
                  replay_previous_rank="同版上日排名", replay_previous_score="同版上日综合分",
                  replay_rank_change="排名变化", replay_score_change="分数变化",
                  rank_from="同分序位起", rank_to="同分序位止", window_bars="有效日线数",
                  window_required="所需日线数", window_reset_date="窗口重置日", rag_reason="RAG 检索结果")
    labels.update(name="名称", previous_rank="前日排名", rank_change="排名提升", previous_score="前日评分",
                  score_change="评分变化", execution_date="预计执行日", weight="权重", return_pct="收益率",
                  pnl="盈亏", cost_price="成本价", delta_shares="计划股数变化", amount="金额",
                  estimated_fee="预计费用", estimated_slippage="预计滑点")
    columns = [{"key": key, "label": labels.get(key, key), "format": "percent" if key == "target_weight" else "text"}
               for key in fields]
    return {"context": meta, "date": day, "table": table, "status": status, "reason": reason, "basis": basis,
            "columns": columns, "rows": _records(rows[fields]), "score_summary": summary,
            "pagination": {"page": page, "pages": pages, "total": len(frame), "page_size": page_size},
            "downloads": {} if table == "plan" or meta.get("continuous") else
                         source.downloads(meta["account"]) if source and not isinstance(source, LegacySource) else
                         (source.selected.get("downloads", {}) if source else {})}


def industry(query: str = "") -> dict:
    options = _options(query)
    name = options.get("industry", "")
    if not name or len(name) > 160:
        raise latent_api.RouteError(400, "invalid_market_industry", "请选择一个行业。")
    if options["mode"] == "latest":
        from . import market_quotes

        available = _latest_market(options.get("date"))
        if name not in {row["industry"] for row in available.get("industries", [])}:
            raise latent_api.RouteError(404, "unknown_market_industry", "所选交易日没有该行业的已核验行情。")
        return market_quotes.industry(options.get("date") or None, name)
    source, current = _open(options)
    if isinstance(source, LegacySource):
        from . import expert_sector

        return expert_sector.chart(source.run_id, name, urlencode({"date": options.get("date", ""), "view": "archived"}))
    if source is not None:
        from . import market_quotes

        meta, _ = _strategy(source, current, options, options.get("date", ""))
        if reference := market_quotes.frozen_reference(frozen_identity(source)):
            result = market_quotes.frozen_industry(reference, options.get("date") or meta["date"], name)
            result["rows"] = [row for row in result["rows"] if row["date"] >= meta["start"]]
            return result
    return {"status": "unavailable", "date": options.get("date"), "industry": name, "rows": [],
            "reason": "本归档未保存可核验的行业图表。"}
