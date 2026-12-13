"""Read raw stock history with one completed expert replay's authorized ledger."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import re
from urllib.parse import parse_qs

import pandas as pd

from . import expert_backtest_activity as activity
from . import expert_personal_replay as personal
from . import expert_replay as replay
from . import expert_replay_archive as archive
from . import expert_replay_window, latent_api, stock_chart_api, stock_chart_research, stock_chart_volume


_FIELDS = {"account", "symbol", "start", "end"}
_ACCOUNTS = {"full_pool", "watchlist"}
_UNAVAILABLE_RESEARCH = {"status": "unavailable", "predictions": []}
_ARCHIVE_ERRORS = (AttributeError, KeyError, OSError, TypeError, ValueError, latent_api.RouteError)


def _research_evidence(source: dict, symbol: str, start: str, end: str) -> tuple[list[dict], dict]:
    manifests = source.get("model_versions") or []
    if not manifests:
        return [], dict(_UNAVAILABLE_RESEARCH)
    arm = source.get("arm", "")
    if not re.fullmatch(r"[a-z][a-z0-9_]*", arm):
        raise ValueError("归档研究臂无法核验。")
    source_id = source["source_run_id"]
    source_folder, source_report, _ = replay._source(source_id)
    report_path = replay._file(source_folder, f"reports/{replay.SOURCE_REPORT}")
    if replay._sha(report_path) != source.get("source_report_sha256"):
        raise ValueError("来源研究报告与回放封存哈希不一致。")
    evidence = latent_api._read(replay._file(source_folder, "prediction_evidence.json"))
    files = evidence.get("files")
    if not isinstance(files, dict) or replay.stable_hash(files) != source_report.get("prediction_evidence_sha256"):
        raise ValueError("来源研究的预测证据清单与报告不一致。")

    loaded = {source_id: (source_folder, source_report, files)}
    versions = []
    predictions = []
    for entry in manifests:
        run_id, fold = entry["run_id"], entry["fold"]
        if run_id not in loaded:
            folder, model_report, _ = replay._source(run_id)
            model_evidence = latent_api._read(replay._file(folder, "prediction_evidence.json"))
            model_files = model_evidence.get("files")
            if not isinstance(model_files, dict) or replay.stable_hash(model_files) != model_report.get("prediction_evidence_sha256"):
                raise ValueError("来源研究的预测证据清单与报告不一致。")
            loaded[run_id] = (folder, model_report, model_files)
        folder, model_report, model_files = loaded[run_id]
        fingerprints = source["source_files"][f"{run_id}/{fold}"]
        sealed = {
            "config_sha256": replay._file(folder, "config/study.json"),
            "report_sha256": replay._file(folder, f"reports/{replay.SOURCE_REPORT}"),
            "predictions_sha256": replay._file(folder, f"backtests/{fold}/{arm}_predictions.parquet"),
        }
        for key, path in sealed.items():
            if replay._sha(path) != fingerprints.get(key):
                raise ValueError(f"{run_id}/{fold} 的封存研究或预测哈希不一致。")
        version = replay.Version(
            folder, fold, entry["valid_from"], entry["valid_through"],
            entry["training_max_label_date"], entry.get("available_at"), sealed["predictions_sha256"],
        )
        versions.append(version)
        part = stock_chart_api._predictions(
            folder, "baseline", arm, fold, symbol,
            max(start, version.start), min(end, version.end), replay=True,
        )
        predictions.extend(part)
        price_relative = f"backtests/{fold}/price_seq_lstm_predictions.parquet"
        fold_report = next((row for row in replay._reported_folds(model_report) if row["period"] == fold), None)
        if fold_report and fold_report.get("price_research"):
            price_path = replay._file(folder, price_relative)
            if replay._sha(price_path) != model_files.get(price_relative, {}).get("sha256"):
                raise ValueError(f"{run_id}/{fold} 的绝对收益价格研究哈希不一致。")
    predictions.sort(key=lambda row: row["time"])
    price = replay._price_research(source_folder, source_report, tuple(versions), symbol, start, end)
    return predictions, price


def _unavailable_decisions() -> dict:
    return {"status": "unavailable", "sessions": [], "candidates": [], "operations": []}


def _window(root: Path, report: dict, account: str) -> expert_replay_window.ReplayWindow:
    try:
        return expert_replay_window.resolve(root, report, account)
    except _ARCHIVE_ERRORS as error:
        raise latent_api.RouteError(409, "archive_range_unavailable", "报告缺少可核验的账户日账本区间。") from error


def _query(query: str) -> dict:
    try:
        values = parse_qs(query, keep_blank_values=True, max_num_fields=len(_FIELDS))
        if set(values) - _FIELDS or any(len(items) != 1 for items in values.values()):
            raise ValueError("Invalid archive chart query")
        account = values.get("account", ["full_pool"])[0].strip()
        symbol = values.get("symbol", [""])[0].strip().upper()
        start = values.get("start", [""])[0].strip() or None
        end = values.get("end", [""])[0].strip() or None
        if account not in _ACCOUNTS or not stock_chart_api.SYMBOL.fullmatch(symbol):
            raise ValueError("Invalid archive chart identity")
        for value in (start, end):
            if value is not None and date.fromisoformat(value).isoformat() != value:
                raise ValueError("Invalid archive chart date")
        if start and end and start > end:
            raise ValueError("Inverted archive chart range")
    except ValueError as error:
        raise latent_api.RouteError(400, "invalid_archive_chart_query", "账户、股票、日期或查询参数不合法。") from error
    return {"account": account, "symbol": symbol, "start": start, "end": end}


def _verified_tail_rows(
    report: dict, files: dict[str, Path], digests: dict[str, str], symbol: str, days: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from . import expert_tail_replay as tail

    source = report["source"]
    evidence = report["coverage"]["generated_tail"]
    revision = evidence["input_revision"]
    recorded_days = evidence["daily_input_coverage"]
    if (revision != source.get("local_tail_inputs")
            or digests["roster.parquet"] != source["datasets"]["roster.parquet"]
            or not days <= recorded_days.keys()):
        raise ValueError("尾段行情与原回放封存输入不一致。")
    sessions = pd.DatetimeIndex(pd.to_datetime(sorted(recorded_days), format="%Y-%m-%d"))
    roster = pd.read_parquet(files["roster.parquet"])
    if "stock" in roster:
        roster = roster.set_index("stock")
    paths = tail._pinned_market_paths(revision)
    raw = tail._read_tail_bars(None, roster, sessions, raw_path=paths["raw_db"])
    raw["date"] = pd.to_datetime(raw["date"], errors="raise")
    if tail._tail_raw_sha(raw) != evidence["raw_bars_sha256"]:
        raise ValueError("尾段原价量切片与原回放封存哈希不一致。")
    raw, status, _, coverage = tail._preflight_prices(raw, roster, sessions, source_paths=paths)
    if coverage != recorded_days:
        raise ValueError("尾段逐日行情覆盖与原回放不一致。")
    tail._pinned_market_paths(revision)
    raw["has_trade_price"] = raw["raw_trade_verified"] & raw["reference_verified"]
    dates = pd.DatetimeIndex(pd.to_datetime(sorted(days), format="%Y-%m-%d"))
    return (raw.loc[raw["stock"].eq(symbol) & raw["date"].isin(dates)],
            status.loc[status["stock"].eq(symbol) & pd.to_datetime(status["date"]).isin(dates)])


def _archive_bars(
    root: Path, report: dict, symbol: str, start: str, end: str, warnings: list[str],
) -> tuple[list[dict], list[dict], list[dict]]:
    history_start = stock_chart_api._history_start(start)
    saved = report.get("chart") or {}
    saved_bars, saved_status = [], []
    if saved.get("symbol") == symbol and saved.get("context", {}).get("run_id") == root.name:
        saved_bars, saved_status = ([row for row in saved.get(kind, []) if history_start <= row["time"] <= end]
                                    for kind in ("bars", "nontrading"))

    coverage, source = report.get("coverage", {}), report["source"]
    generated = (coverage.get("generated_tail") or {}).get("generated_dates", [])
    files, digests = {}, {}
    bars, nontrading = [], []
    try:
        folder, _, config = replay._source(source["source_run_id"])
        files, digests = replay._data_files(folder, config)
        names = ("panel.parquet", "market_status.parquet")
        if any(source["datasets"].get(name) != digests[name] for name in names):
            raise ValueError("冻结行情与回放的封存哈希不一致。")
        panel, market = (stock_chart_api._stock_rows(files[name], symbol) for name in names)
        panel = stock_chart_volume.resolve(panel, symbol, warehouse=False)
        bars, nontrading = stock_chart_api._bars(panel, market, history_start, end)
    except _ARCHIVE_ERRORS:
        if not saved_bars:
            warnings.append("来源冻结行情工件无法核验。")
    covered = {row["time"] for row in (*bars, *saved_bars) if "volume_shares" in row or row["close"] is None}
    missing_days = {day for day in generated if history_start <= day <= end} - covered
    if missing_days:
        try:
            filename = f"{source['arm']}_generated_tail_panel.parquet"
            if not re.fullmatch(r"[a-z][a-z0-9_]*_generated_tail_panel\.parquet", filename):
                raise ValueError("回放策略无法核验。")
            relative = f"backtests/custom/{filename}"
            path = latent_api._safe(root, root / relative)
            if path.exists():
                panel = stock_chart_api._stock_rows(replay._file(root, relative), symbol)
                panel = panel.loc[pd.to_datetime(panel["date"]).dt.strftime("%Y-%m-%d").isin(missing_days)]
                market = pd.DataFrame()
            else:
                panel, market = _verified_tail_rows(report, files, digests, symbol, missing_days)
            panel = stock_chart_volume.resolve(panel, symbol, warehouse=False)
            tail_bars, tail_nontrading = stock_chart_api._bars(panel, market, history_start, end)
            bars.extend(tail_bars)
            nontrading.extend(tail_nontrading)
        except _ARCHIVE_ERRORS:
            if missing_days.difference(row["time"] for row in saved_bars):
                warnings.append("回放补齐日期的封存行情工件无法核验。")
    by_day = {row["time"]: row for row in bars}
    for row in saved_bars:
        day = row["time"]
        confirmed = by_day.get(day, {})
        evidence = {"volume_shares": None, "volume_status": "unit_unverified"}
        if all(row.get(field) == confirmed.get(field) for field in ("open", "high", "low", "close", "volume")):
            evidence.update({key: confirmed[key] for key in evidence if key in confirmed})
        by_day[day] = evidence | row
    rows = [by_day[day] for day in sorted(by_day)]
    status_by_day = {row["time"]: row for row in (*nontrading, *saved_status) if start <= row["time"] <= end}
    return ([row for row in rows if row["time"] >= start], [status_by_day[day] for day in sorted(status_by_day)],
            [row for row in rows if row["time"] < start])


def _ui_archive_prices(root: Path, report: dict, symbol: str, start: str, end: str) -> dict:
    warnings = []
    bars, nontrading, history = _archive_bars(root, report, symbol, start, end, warnings)
    if bars:
        saved = report.get("chart") or {}
        name = saved.get("name", symbol) if saved.get("symbol") == symbol else symbol
        return stock_chart_research.attach({
            "symbol": symbol, "name": name, "exchange": symbol.split(".")[1],
            "context": {"price_basis": "raw", "price_source": "frozen_raw", "start": start, "end": end},
            "bars": bars, "nontrading": nontrading, "warnings": warnings,
            "sources": [{"kind": "frozen_raw", "label": "指定回放封存未复权行情", "run_id": root.name}],
        }, history_bars=history, trading_sessions=stock_chart_api._calendar())
    try:
        result = stock_chart_api.view(symbol, start=start, end=end)
    except latent_api.RouteError as error:
        if error.code not in {"invalid_range", "unknown_stock"}:
            raise
        result = {"symbol": symbol, "name": symbol, "bars": [], "nontrading": [], "context": {}}
    if result["bars"]:
        result["context"]["price_source"] = "raw_warehouse_archive_window"
        result["sources"] = [{"kind": "raw_warehouse", "label": "归档窗口内本地未复权历史仓（未封存）", "run_id": None}]
        warnings.append("此股缺少封存行情，显示归档窗口内本地未复权日线。")
    else:
        result["context"].update(price_basis="raw", price_source=None)
        warnings.append("归档窗口内没有可用的封存行情或本地未复权日线。")
    result["warnings"] = [*result.get("warnings", []), *warnings]
    return result


def _cli_chart(root: Path, report: dict, options: dict, selected: dict) -> dict:
    source, coverage, window = (report[key] for key in ("source", "coverage", "window"))
    account, symbol = options["account"], options["symbol"]
    arm, cost = source["arm"], source["cost"]
    if not isinstance(arm, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", arm) or cost not in {"normal", "double"}:
        raise latent_api.RouteError(409, "invalid_archive_cost", "回放的策略或费用档无法核验。")
    actual = _window(root, report, account)
    covered_from, covered_through = actual.start, actual.end
    start, end = stock_chart_api._range(max(options["start"] or covered_from, covered_from),
                                       min(options["end"] or covered_through, covered_through))
    prefix = f"/api/expert/replays/{root.name}"
    warnings = ["行情、订单和持仓来自指定 CLI 回放的归档。"]
    bars, nontrading, history = _archive_bars(root, report, symbol, start, end, warnings)
    saved = report.get("chart") or {}
    exact_symbol = saved.get("symbol") == symbol and saved.get("context", {}).get("run_id") == root.name
    if not bars:
        warnings.append("此股票在所选区间没有可核验的封存行情。")
    events, positions, predictions = [], [], []
    decision_evidence = _unavailable_decisions()
    ledger_status = "covered"
    try:
        for kind in ("orders", "trades", "positions"):
            archive.read_ledger(root, report, account, kind)
        events = stock_chart_api._event_rows(root, arm, "custom", cost, symbol, start, end,
                                            download_prefix=f"{prefix}/downloads/")
        positions = stock_chart_api._positions(root, arm, "custom", cost, symbol, start, end)
    except _ARCHIVE_ERRORS:
        ledger_status = "unavailable"
        warnings.append("此回放缺少可核验的订单、成交或持仓账本。")
    try:
        predictions = stock_chart_api._predictions(root, "baseline", arm, "custom", symbol, start, end, replay=True)
    except _ARCHIVE_ERRORS:
        warnings.append("预测工件无法核验。")
    try:
        if (selected.get("decision_verification") or {}).get("verified") is True:
            decision_evidence = stock_chart_api._decision_evidence(root, arm, "custom", cost, symbol, start, end)
    except _ARCHIVE_ERRORS:
        warnings.append("决策工件无法核验。")
    price = dict(_UNAVAILABLE_RESEARCH)
    if exact_symbol and saved.get("price_research"):
        price.update(saved["price_research"])
        price["predictions"] = [
            {**row, "target": row.get("target") if row.get("label_end") and row["label_end"] <= end else None}
            for row in price["predictions"] if start <= row["time"] <= end
        ]
    return stock_chart_research.attach({
        "symbol": symbol, "name": saved.get("name", symbol) if exact_symbol else symbol, "exchange": symbol.split(".")[1],
        "first_date": bars[0]["time"] if bars else None, "last_date": bars[-1]["time"] if bars else None,
        "context": {
            "run_id": root.name, "profile": "expert", "fold": None, "cost": cost, "start": start, "end": end,
            "price_basis": "raw", "price_source": "frozen_raw" if bars else None,
            "coverage_start": covered_from, "coverage_end": covered_through,
            "archive_start": covered_from, "archive_end": covered_through,
            "replay": {"mode": "expert_portfolio_archive", "run_id": root.name, "source_run_id": source.get("source_run_id"),
                       "approval": source.get("approval"), "account": account,
                       "coverage": {"requested_start": window["start"], "requested_end": window["end"]}},
        },
        "bars": bars, "nontrading": nontrading,
        "strategies": [{"id": account, "label": "多模态专家 · 全池归档账本", "status": ledger_status,
                        "events": events, "positions": positions, "predictions": predictions, "decision_evidence": decision_evidence}],
        "price_research": price, "warnings": warnings,
        "sources": [{"kind": "expert_portfolio_archive", "label": "指定回放授权账本", "run_id": root.name, "report_url": prefix}],
    }, history_bars=history, trading_sessions=stock_chart_api._calendar())


def chart(run_id: str, query: str = "") -> dict:
    options = _query(query)
    account = options["account"]
    root, report, selected = activity._authorized(run_id, account)
    if report.get("mode") == archive.CLI_MODE:
        return _cli_chart(root, report, options, selected)
    if not selected.get("downloads"):
        raise latent_api.RouteError(404, "unknown_chart_account", "此运行没有该账户的可用账本。")
    source = report["source"]
    cost = source["cost"]
    if cost not in {"normal", "double"}:
        raise latent_api.RouteError(409, "invalid_archive_cost", "回放的费用档无法核验。")
    try:
        for kind in ("orders", "trades", "positions"):
            file_id = f"custom--{account}_{cost}_{kind}.parquet"
            replay._file(root, personal.authorized_download(report, file_id))
    except KeyError as error:
        raise latent_api.RouteError(404, "unknown_chart_account", "此运行没有该账户的完整授权账本。") from error

    symbol = options["symbol"]
    coverage = report.get("coverage", {})
    window = report.get("window", {})
    requested_start = coverage.get("requested_start") or window.get("start")
    requested_end = coverage.get("requested_end") or window.get("end")
    model_start, model_end = coverage.get("model_start"), coverage.get("model_end")
    actual = _window(root, report, account)
    archive_start, archive_end = actual.start, actual.end
    start, end = stock_chart_api._range(max(options["start"] or archive_start, archive_start),
                                       min(options["end"] or archive_end, archive_end))
    result = _ui_archive_prices(root, report, symbol, start, end)
    observed = [row["time"] for row in result["bars"] if row.get("close") is not None]
    result.update(first_date=observed[0] if observed else None, last_date=observed[-1] if observed else None)
    context = result["context"]
    prefix = f"/api/expert/replays/{run_id}"
    replay_context = {
        "mode": "expert_portfolio_archive", "run_id": run_id,
        "source_run_id": source.get("source_run_id"), "approval": source.get("approval"), "account": account,
        "coverage": {
            "requested_start": requested_start, "requested_end": requested_end,
            "model_start": model_start, "model_end": model_end,
        },
    }
    context.update({"run_id": run_id, "profile": "expert", "fold": None, "cost": cost, "replay": replay_context,
                    "start": start, "end": end, "coverage_start": archive_start, "coverage_end": archive_end,
                    "archive_start": archive_start, "archive_end": archive_end})
    try:
        predictions, price_research = _research_evidence(source, symbol, start, end)
    except (KeyError, OSError, ValueError) as error:
        raise latent_api.RouteError(409, "archive_research_evidence_changed", "来源研究或冻结预测与回放封存哈希不一致。") from error
    if source.get("model_versions"):
        context["model_as_of"] = max(version["valid_through"] for version in source["model_versions"])
    decision_evidence = _unavailable_decisions()
    if (selected.get("decision_verification") or {}).get("verified") is True:
        decision_evidence = stock_chart_api._decision_evidence(
            root, account, "custom", cost, symbol, start, end,
        )
    result["strategies"] = [*result.get("strategies", []), {
        "id": account, "label": "多模态专家 · 全池归档账本" if account == "full_pool" else "多模态专家 · 关注股归档账本",
        "status": "covered",
        "events": stock_chart_api._event_rows(root, account, "custom", cost, symbol, start, end,
                                               download_prefix=f"{prefix}/downloads/"),
        "positions": stock_chart_api._positions(root, account, "custom", cost, symbol, start, end),
        "predictions": predictions,
        "decision_evidence": decision_evidence,
    }]
    result["price_research"] = price_research
    result["sources"] = [*result.get("sources", []), {
        "kind": "expert_portfolio_archive", "label": "指定回放授权账本", "run_id": run_id, "report_url": prefix,
    }]
    result["warnings"] = [*result.get("warnings", []), "策略事件和持仓来自指定回放的授权账本。"]
    return result
