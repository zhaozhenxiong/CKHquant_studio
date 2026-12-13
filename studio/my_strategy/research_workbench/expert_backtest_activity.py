"""Read a completed portfolio replay's authorized ledgers and score evidence."""

from __future__ import annotations

from datetime import date
from math import isfinite
from pathlib import Path
import re
from urllib.parse import parse_qs

import pandas as pd

from . import expert_personal_replay as personal, expert_replay as replay, expert_replay_archive as archive, latent_api


PAGE_SIZE = 50
_ACCOUNTS = ("full_pool", "watchlist")
_STATES = ("filled", "partial", "rejected", "pretrade_rejected")
_FIELDS = {"account", "month", "symbol", "side", "status", "page", "after_last"}
_SYMBOL = re.compile(r"[0-9]{6}(?:\.(?:SH|SZ|BJ))?")
_FOLD = re.compile(r"oos_[1-3]|historical_replay")
_EVIDENCE_ERRORS = (KeyError, OSError, TypeError, ValueError, latent_api.RouteError)


def _query(query: str) -> dict:
    try:
        values = parse_qs(query, max_num_fields=len(_FIELDS))
        if set(values) - _FIELDS or any(len(items) != 1 for items in values.values()):
            raise ValueError("Invalid activity filters")
        options = {key: items[0].strip() for key, items in values.items()}
        account, month, symbol, side, status, page, after_last = (options.get(key, default) for key, default in (
            ("account", "full_pool"), ("month", ""), ("symbol", ""), ("side", "all"), ("status", "all"), ("page", "1"),
            ("after_last", ""),
        ))
        symbol = symbol.upper()
        if (account not in _ACCOUNTS or status not in (*_STATES, "all") or side not in ("all", "BUY", "SELL")
                or (symbol and not _SYMBOL.fullmatch(symbol))
                or (month and date.fromisoformat(f"{month}-01").isoformat()[:7] != month)
                or not re.fullmatch(r"[1-9][0-9]{0,5}", page) or after_last not in ("", "1")):
            raise ValueError("Invalid activity values")
    except ValueError as error:
        raise latent_api.RouteError(400, "invalid_activity_filter", "账户、月份、股票代码、方向、状态或页码不合法。") from error
    return {"account": account, "month": month, "symbol": symbol, "side": side, "status": status, "page": int(page),
            "after_last": after_last == "1"}


def _authorized(run_id: str, account: str) -> tuple[Path, dict, dict]:
    root = latent_api._run_folder(run_id)
    try:
        state = latent_api._read(replay._file(root, "status.json"))
        report = latent_api._read(replay._file(root, f"reports/{replay.REPORT}"))
    except (OSError, ValueError) as error:
        raise latent_api.RouteError(404, "unknown_activity_run", "没有此已完成的组合回测。") from error
    if (root.name != run_id or state.get("status") != "completed" or report.get("mode") not in ("expert_watchlist", archive.CLI_MODE)
            or report.get("run", {}).get("run_id") != run_id or report.get("run", {}).get("task") != replay.TASK):
        raise latent_api.RouteError(404, "unknown_activity_run", "没有此已完成的组合回测。")
    if report.get("mode") == archive.CLI_MODE:
        selected = archive.full_pool(root, report) if account == "full_pool" else None
    else:
        selected = report.get("accounts", {}).get(account)
    if not isinstance(selected, dict):
        raise latent_api.RouteError(404, "unknown_activity_account", "此运行没有该账户。")
    return root, report, selected


def _ledgers(root: Path, report: dict, account: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    try:
        return tuple(archive.read_ledger(root, report, account, kind) for kind in ("daily", "orders", "trades"))
    except (KeyError, OSError, TypeError, ValueError) as error:
        if report.get("mode") == archive.CLI_MODE:
            raise latent_api.RouteError(409, "archive_activity_unavailable", "此归档缺少可核验的逐日、订单或成交账本。") from error
        raise


def _policy(policy: dict) -> tuple[int, float | None, str]:
    interval, threshold = policy["rebalance_days"], policy.get("min_score")
    mode = policy.get("selection_mode", "absolute_q50")
    if (type(interval) is not int or interval < 1 or mode not in {"absolute_q50", "cross_sectional_rank"}
            or (mode == "absolute_q50" and not isfinite(float(threshold)))
            or (mode == "cross_sectional_rank" and threshold is not None)):
        raise ValueError("Invalid replay selection policy")
    return interval, float(threshold) if threshold is not None else None, mode


def _score_groups(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.assign(negative=rows["score"].lt(0), zero=rows["score"].eq(0)).groupby("date").agg(
        eligible=("score", "size"), qualified=("qualified", "sum"), negative=("negative", "sum"),
        zero=("zero", "sum"), min=("score", "min"), max=("score", "max"),
    )


def _score_counts(report: dict, account: str, sessions: list[str], visible: set[str]) -> tuple[dict, dict]:
    """Recover only from score/config files bound to the original replay."""
    source = report["source"]
    anchors = source.get("source_files", {})
    symbols = list(source.get("symbols", ())) if account == "watchlist" else []
    if symbols and any(not report.get("coverage", {}).get("symbols", {}).get(symbol, {}).get("in_original_pool") for symbol in symbols):
        return {}, {"basis": "unavailable", "reason": "关注股含池外股票，旧运行没有完整封存的账户级分数。"}
    if source.get("approval") not in {"candidate", "research_only", "production_fallback"} or not anchors or not visible:
        return {}, {"basis": "unavailable", "reason": "此运行缺少可校验的历史分数或评估日期。"}
    static_filter = source.get("static_name_filter") is not None
    try:
        excluded = personal._static_excluded_symbols(source)
        run = source["source_run_id"]
        root = latent_api._run_folder(run)
        config_file = replay._file(root, "config/study.json")
        config_sha = replay._sha(config_file)
        interval, threshold, selection_mode = _policy(source.get("selection_policy") or latent_api._read(config_file)["portfolio"])
        strategy_arm = source["arm"]
        if not re.fullmatch(r"[a-z][a-z0-9_]*", strategy_arm):
            raise ValueError("Invalid archived arm")
        dates = set()
        counts = {}
        for version in source["model_versions"]:
            fold = version["fold"]
            if version["run_id"] != run or not _FOLD.fullmatch(fold):
                raise ValueError("Unexpected archived fold")
            within = {day for day in visible if version["valid_from"] <= day <= version["valid_through"]}
            if not within:
                continue
            proof = anchors[f"{run}/{fold}"]
            path = replay._file(root, f"backtests/{fold}/{strategy_arm}_predictions.parquet")
            if proof["config_sha256"] != config_sha or proof["predictions_sha256"] != replay._sha(path) or dates.intersection(within):
                raise ValueError("Archived proof mismatch")
            dates.update(within)
            fields = ["date", "score", *(["stock"] if symbols or static_filter else [])]
            frame = pd.read_parquet(path, columns=fields)
            frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.strftime("%Y-%m-%d")
            present = frame["date"].isin(within)
            if symbols:
                present &= frame["stock"].isin(symbols)
            if static_filter:
                present &= ~frame["stock"].isin(excluded)
            rows = frame.loc[present & frame["score"].map(isfinite), ["date", "score"]]
            groups = _score_groups(rows.assign(qualified=rows["score"].gt(threshold) if threshold is not None else True))
            counts.update(groups.to_dict("index"))
        if not dates:
            raise ValueError("No verified score dates within the replay")
        scheduled = set(sessions[::interval]) & visible
        return (counts, {"basis": "pinned_archive", "rebalance_days": interval,
                         "selection_mode": selection_mode, "score_threshold": threshold,
                         "scored_sessions": len(counts), "score_dates": dates, "scheduled": scheduled})
    except _EVIDENCE_ERRORS:
        return {}, {"basis": "unavailable", "reason": "归档分数或原始调仓配置无法核验。"}


def _check_account_file(report: dict, account: dict, name: str, kind: str, path: Path) -> None:
    if name != "full_pool":
        return
    terminal = (report.get("terminal_evidence") or {}).get(kind)
    if terminal is not None and replay._sha(path) != terminal:
        raise ValueError("Full-pool ledger does not match the original report hash")
    ledger_id = account["ledger_run_id"]
    if not re.fullmatch(r"expert-full-[0-9a-f]{64}", ledger_id):
        return
    cache = personal._full_cache_root()
    folder = latent_api._safe(cache, cache / ledger_id)
    if (folder / "manifest.json").is_file():
        record = latent_api._read(replay._file(folder, "manifest.json"))
        if (ledger_id != f"expert-full-{replay.stable_hash(record['identity'])}"
                or replay._sha(path) != record["hashes"][kind]):
            raise ValueError("Full-pool ledger does not match its archived account cache")


def _account_scores(root: Path, report: dict, account: dict, name: str, daily: pd.DataFrame) -> tuple[dict, dict]:
    """Reconcile the replay's own score rows to every authorized account date."""
    required = {"run_id", "date", "finite_scores", "qualified_scores", "selection_mode", "score_threshold"}
    if not required <= set(daily) or not account["downloads"].get("selection_candidates"):
        raise ValueError("Missing replay score ledger")
    interval, threshold, mode = _policy(report["source"]["selection_policy"])
    path = archive.ledger_file(root, report, name, "selection_candidates")
    _check_account_file(report, account, name, "selection_candidates", path)
    _check_account_file(report, account, name, "daily", archive.ledger_file(root, report, name, "daily"))
    selections = pd.read_parquet(path, columns=["run_id", "date", "stock", "score", "qualified"])
    ledger_id = account["ledger_run_id"]
    if not isinstance(ledger_id, str) or not ledger_id or any(
        frame["run_id"].isna().any() or not frame["run_id"].eq(ledger_id).all() for frame in (daily, selections)
    ):
        raise ValueError("Wrong score ledger account")
    if (not daily["selection_mode"].eq(mode).all()
            or not (daily["score_threshold"].isna() if threshold is None else daily["score_threshold"].eq(threshold)).all()):
        raise ValueError("Score ledger policy mismatch")
    selections["date"] = pd.to_datetime(selections["date"], errors="raise").dt.strftime("%Y-%m-%d")
    if (selections[["date", "stock", "qualified"]].isna().any().any()
            or selections.duplicated(["date", "stock"]).any()
            or not selections["date"].isin(daily["date"]).all()
            or not pd.api.types.is_bool_dtype(selections["qualified"])):
        raise ValueError("Invalid replay score rows")
    if name == "watchlist" and not selections["stock"].isin(report["source"]["symbols"]).all():
        raise ValueError("Score ledger contains another account's stocks")
    values = pd.to_numeric(selections["score"], errors="raise").astype(float)
    finite = values.map(isfinite)
    qualified = finite if threshold is None else finite & values.gt(threshold)
    if values[~finite].notna().any() or selections["qualified"].ne(qualified).any():
        raise ValueError("Replay score qualification mismatch")
    scores = _score_groups(selections.loc[finite].assign(score=values[finite]))
    counts = scores[["eligible", "qualified"]].reindex(daily["date"], fill_value=0)
    ledger = daily.set_index("date")[["finite_scores", "qualified_scores"]]
    if pd.isna(ledger).any().any() or (counts.to_numpy() != ledger.to_numpy()).any():
        raise ValueError("Daily ledger and replay score counts do not match")
    metrics = account["metrics"]
    if (counts["eligible"].sum() != metrics["finite_score_stock_days"]
            or counts["qualified"].sum() != metrics["qualified_stock_days"]):
        raise ValueError("Replay score totals do not match the sealed report")
    return scores.to_dict("index"), {
        "basis": "replay_ledger", "rebalance_days": interval, "score_threshold": threshold, "selection_mode": mode,
        "score_dates": set(daily["date"]),
    }


def _account_schedule(root: Path, report: dict, account: dict, name: str, sessions: list[str]) -> set[str]:
    interval, _, _ = _policy(report["source"]["selection_policy"])
    proof = account["decision_verification"]
    path = archive.ledger_file(root, report, name, "decision_sessions")
    _check_account_file(report, account, name, "decision_sessions", path)
    days = pd.to_datetime(pd.read_parquet(path, columns=["signal_date"])["signal_date"], errors="raise").dt.strftime("%Y-%m-%d")
    if (proof["verified"] is not True or days.isna().any() or days.duplicated().any()
            or not set(days) <= set(sessions[:-1:interval])
            or len(days) != proof["rebalances"] or len(days) != account["metrics"]["planned_rebalance_count"]):
        raise ValueError("Replay schedule does not match the authorized decision calendar")
    return set(days)


def _valid_coverage(active, valid) -> bool:
    return type(active) is int and type(valid) is int and 0 <= valid <= active


def _watchlist_market_coverage(report: dict, folder: Path, visible: set[str], tail_days: dict) -> dict:
    source = report["source"]
    symbols = set(source["symbols"])
    if not symbols or any(not report["coverage"]["symbols"][symbol]["in_original_pool"] for symbol in symbols):
        return {}
    _, _, config = replay._source(folder.name)
    files, digests = replay._data_files(folder, config)
    if any(digests[key] != source["datasets"][key] for key in ("panel.parquet", "roster.parquet", "benchmark.parquet")):
        raise ValueError("Watchlist price sources do not match the original replay")
    roster = pd.read_parquet(files["roster.parquet"])
    if "stock" in roster:
        roster = roster.set_index("stock")
    if not roster.index.is_unique or not symbols <= set(roster.index):
        raise ValueError("Watchlist is not bound to the original roster")
    roster = roster[["list_date", "delist_date"]].apply(pd.to_datetime)
    selected = roster.loc[sorted(symbols)]
    benchmark = pd.read_parquet(files["benchmark.parquet"])
    calendar = benchmark["date"] if "date" in benchmark else benchmark.index
    frozen_days = set(pd.DatetimeIndex(pd.to_datetime(calendar, errors="raise")).strftime("%Y-%m-%d"))
    fields = ["trade_open", "trade_high", "trade_low", "trade_close", "volume"]
    panel = pd.read_parquet(files["panel.parquet"], filters=[("stock", "in", sorted(symbols))],
                            columns=["date", "stock", "has_trade_price", *fields])
    panel["date"] = pd.to_datetime(panel["date"], errors="raise").dt.strftime("%Y-%m-%d")
    if panel.duplicated(["date", "stock"]).any():
        raise ValueError("Watchlist raw price archive contains duplicate dates")
    traded = panel["has_trade_price"].eq(True) & panel[fields].gt(0).all(axis=1)
    valid_by_day = panel.loc[traded].groupby("date")["stock"].agg(set).to_dict()
    market = {}
    for day in sorted(visible & (frozen_days | tail_days.keys())):
        when = pd.Timestamp(day)
        active = selected["list_date"].le(when) & (selected["delist_date"].isna() | selected["delist_date"].gt(when))
        eligible = set(selected.index[active])
        if day in frozen_days:
            valid = len(eligible & valid_by_day.get(day, set()))
        else:
            entry = tail_days[day]
            if (not _valid_coverage(entry.get("roster_stocks"), entry.get("raw_traded"))
                    or any(not isinstance(entry.get(key), list) for key in ("suspended", "missing_raw_or_status"))):
                continue
            suspended, missing = set(entry["suspended"]), set(entry["missing_raw_or_status"])
            unavailable = suspended | missing
            all_active = roster["list_date"].le(when) & (roster["delist_date"].isna() | roster["delist_date"].gt(when))
            members = set(roster.index[all_active])
            if (not unavailable <= members or suspended & missing or len(members) != entry["roster_stocks"]
                    or len(members - unavailable) != entry["raw_traded"]):
                continue
            valid = len(eligible - unavailable)
        market[day] = {"active_members": len(eligible), "valid_raw": valid}
    return market


def _market_coverage(report: dict, account: str, visible: set[str]) -> dict:
    """Read archived price coverage independently of score and rebalance evidence."""
    source = report["source"]
    if not visible or not source.get("source_report_sha256"):
        return {}
    market = {}
    tail = report.get("coverage", {}).get("generated_tail") or {}
    revision = tail.get("input_revision")
    tail_days = tail.get("daily_input_coverage", {}) if revision and revision == source.get("local_tail_inputs") else {}
    try:
        folder = latent_api._run_folder(source["source_run_id"])
        path = replay._report_path(folder)
        if replay._sha(path) != source["source_report_sha256"]:
            raise ValueError("Source report hash mismatch")
        if account == "full_pool" and not source.get("static_name_filter"):
            old = latent_api._read(path).get("input_coverage", {}).get("daily_coverage", {})
            market.update({day: old[day] for day in visible & old.keys()
                           if _valid_coverage(old[day].get("active_members"), old[day].get("valid_raw"))})
            for day in (visible & tail_days.keys()) - market.keys():
                active, valid = (tail_days[day].get(name) for name in ("roster_stocks", "raw_traded"))
                if _valid_coverage(active, valid):
                    market[day] = {"active_members": active, "valid_raw": valid}
            return market
        if account == "watchlist":
            return _watchlist_market_coverage(report, folder, visible, tail_days)
    except _EVIDENCE_ERRORS:
        pass
    return market


def _research_status(report: dict) -> dict:
    """Read release evidence independently from score recovery."""
    source = report["source"]
    approval = source.get("approval")
    result = {
        "status": "research_only" if approval in {"candidate", "research_only"} else (approval or "unavailable"),
        "approval": approval,
        "source_run_id": source.get("source_run_id"),
        "release_gate": {"basis": "unavailable", "passed": None,
                         "reason": "来源研究报告或发布门状态无法核验。"},
    }
    if not source.get("source_report_sha256") or not source.get("source_run_id"):
        return result
    try:
        root = latent_api._run_folder(source["source_run_id"])
        path = replay._report_path(root)
        if replay._sha(path) != source["source_report_sha256"]:
            raise ValueError("Source report hash mismatch")
        if approval == "production_fallback":
            result["release_gate"] = {
                "basis": "pinned_archive", "passed": None, "state": "production_fallback_not_promotion",
                "selection": source.get("selection_evidence"),
                "reasons": ["按用户决定使用当前测试最优臂作为生产回退；未宣称通过独立前瞻晋升验收。"],
            }
            return result
        decision = latent_api._read(path).get("decision")
        if not isinstance(decision, dict):
            raise ValueError("Missing research decision")
        result["release_gate"] = {
            "basis": "pinned_archive",
            "passed": False if decision.get("state") == "research_only" else None,
            "state": decision.get("state"),
            "historical_numerical_gate": decision.get("historical_numerical_gate"),
            "point_in_time_verified": decision.get("point_in_time_verified"),
            "qualified_forward_results": decision.get("qualified_forward_results"),
            "reasons": [item for item in decision.get("reasons", []) if isinstance(item, str)],
        }
    except (OSError, TypeError, ValueError, latent_api.RouteError):
        pass
    return result


def _months(first: str, last: str) -> list[str]:
    if not first or not last or first > last:
        return []
    return pd.period_range(first, last, freq="M").astype(str).tolist()


def _number(value):
    return float(value) if pd.notna(value) and isfinite(float(value)) else None


def _entry(row: pd.Series) -> dict:
    shares = _number(row["filled_shares"])
    return {
        "signal_date": str(row["signal_date"]) if pd.notna(row["signal_date"]) else None,
        "date": row["date"], "symbol": row["stock"], "side": row["side"], "status": row["status"],
        "reason": str(row["reason"]) if pd.notna(row["reason"]) else None,
        "market_status": str(row["market_status"]) if pd.notna(row["market_status"]) else None,
        "requested_shares": _number(row["requested_shares"]), "filled_shares": shares,
        "price": _number(row["execution_price"]) if shares else None, "fee": _number(row["fee"]), "action": row["trade_action"],
        "source_row": int(row["source_row"]),
    }


def _inactivity(sessions: list[str], orders: pd.DataFrame, scores: dict, scheduled: set | None,
                evidence: dict, last: str | None, visible: set[str], known_scores: set[str] | None = None) -> dict:
    whole_run = last is None
    after = orders if whole_run else orders.loc[orders["date"].gt(last)]
    zero = after.loc[after["filled_shares"].eq(0)]
    same_day = orders.loc[orders["date"].eq(last) & orders["filled_shares"].eq(0)] if last else orders.iloc[0:0]
    reasons = []
    if not zero.empty:
        grouped = zero.assign(reason=zero["reason"].where(zero["reason"].notna(), None)).groupby(
            ["status", "reason", "side"], dropna=False, as_index=False,
        ).agg(order_count=("date", "size"), first_date=("date", "min"), last_date=("date", "max"))
        grouped = grouped.sort_values(["order_count", "status", "side"], ascending=[False, True, True], kind="stable")
        for row in grouped.itertuples(index=False):
            reasons.append({"status": row.status, "reason": str(row.reason) if pd.notna(row.reason) else None,
                            "side": row.side, "count": int(row.order_count), "first_date": row.first_date,
                            "last_date": row.last_date})
    run_days = [day for day in sessions if day in visible]
    if known_scores is None:
        known_scores = visible if scheduled is not None else set()
    on = [day for day in run_days if scheduled is not None and day in scheduled]
    off = [day for day in run_days if scheduled is not None and day not in scheduled]

    def scores_cover(days):
        return bool(known_scores) and set(days) <= known_scores

    def score_total(key, days):
        if scores_cover(days):
            return sum(scores[day][key] for day in days if day in scores)
        return None

    has_on_scores = scheduled is not None and scores_cover(on)
    on_scores = [scores[day] for day in on if day in scores]
    full_run = {
        "sessions": len(run_days),
        "score_days": sum(day in scores for day in run_days) if scores_cover(run_days) else None,
        "rebalances": len(on) if scheduled is not None else None,
        "eligible_stock_days": score_total("eligible", run_days),
        "eligible_on_rebalance": score_total("eligible", on) if scheduled is not None else None,
        "qualified_stock_days": score_total("qualified", run_days),
        "qualified_on_rebalance": score_total("qualified", on) if scheduled is not None else None,
        "qualified_off_rebalance": score_total("qualified", off) if scheduled is not None else None,
        "negative_on_rebalance": score_total("negative", on) if scheduled is not None else None,
        "zero_on_rebalance": score_total("zero", on) if scheduled is not None else None,
        "all_negative_on_rebalance": (bool(on_scores) and _all_negative(on_scores)) if has_on_scores else None,
        "score_min_on_rebalance": min((row["min"] for row in on_scores), default=None) if has_on_scores else None,
        "score_max_on_rebalance": max((row["max"] for row in on_scores), default=None) if has_on_scores else None,
        "orders": len(orders),
        "buy_orders": int(orders["side"].eq("BUY").sum()),
        "sell_orders": int(orders["side"].eq("SELL").sum()),
        "zero_fill_orders": int(orders["filled_shares"].eq(0).sum()),
        "rejected_orders": int(orders["status"].eq("rejected").sum()),
        "pretrade_rejected_orders": int(orders["status"].eq("pretrade_rejected").sum()),
        "reason_code": None,
    }
    if whole_run:
        if not orders.empty:
            full_run["reason_code"] = "UNFILLED_ORDERS"
        elif scheduled is not None:
            if not full_run["rebalances"]:
                full_run["reason_code"] = "NO_SCHEDULED_REBALANCES"
            elif not has_on_scores:
                full_run["reason_code"] = None
            elif not full_run["eligible_on_rebalance"]:
                full_run["reason_code"] = "NO_FINITE_SCORES"
            elif not full_run["qualified_on_rebalance"]:
                full_run["reason_code"] = "NO_QUALIFIED_CANDIDATES"
            else:
                full_run["reason_code"] = "QUALIFIED_CANDIDATES_WITHOUT_ORDERS"
    result = {
        "basis": evidence.get("basis", "unavailable"),
        "reason": evidence.get("reason"),
        "scope": "whole_run" if whole_run else "after_last_trade",
        "never_traded": whole_run,
        "selection_cause": None,
        "last_order_date": orders["date"].max() if not orders.empty else None,
        "orders_after_last": len(after),
        "buy_orders_after_last": int(after["side"].eq("BUY").sum()),
        "sell_orders_after_last": int(after["side"].eq("SELL").sum()),
        "zero_fill_after_last": len(zero),
        "zero_fill_on_last_trade_date": len(same_day) if last else None,
        "zero_fill_reasons": reasons,
        "whole_window": {
            "sessions": len(visible), "score_days": None, "rebalances": None, "finite_score_rows": None,
            "positive_stock_days": None, "positive_on_rebalance": None, "positive_off_rebalance": None,
            "max_score": None, "missing_score_days": None,
        },
        "sessions_after_last": None,
        "score_days_after_last": None,
        "rebalances_after_last": None,
        "positive_on_rebalance_after_last": None,
        "positive_off_rebalance_after_last": None,
        "full_run": full_run,
    }
    result["whole_window"].update(
        score_days=full_run["score_days"], rebalances=full_run["rebalances"],
        finite_score_rows=full_run["eligible_stock_days"],
        positive_on_rebalance=full_run["qualified_on_rebalance"], positive_off_rebalance=full_run["qualified_off_rebalance"],
    )
    if scores_cover(run_days):
        result["whole_window"].update(
            positive_stock_days=full_run["eligible_stock_days"] - score_total("negative", run_days) - score_total("zero", run_days),
            max_score=max((scores[day]["max"] for day in run_days if day in scores), default=None),
            missing_score_days=sorted(day for day in run_days if day not in scores),
        )
    days = [day for day in run_days if whole_run or day > last]
    result["sessions_after_last"] = len(days)
    if scores_cover(days):
        result["score_days_after_last"] = sum(day in scores for day in days)
    if scheduled is not None:
        on_after = [day for day in days if day in scheduled and not (whole_run and day == sessions[-1])]
        off_after = [day for day in days if day not in on_after]
        result.update(rebalances_after_last=len(on_after), positive_on_rebalance_after_last=score_total("qualified", on_after),
                      positive_off_rebalance_after_last=score_total("qualified", off_after))
    if whole_run:
        if not after.empty and after["filled_shares"].gt(0).any():
            result["selection_cause"] = "LEDGER_RECONCILIATION_REQUIRED"
        elif not after.empty:
            result["selection_cause"] = "ORDERS_NOT_FILLED"
        elif scheduled is not None:
            result["selection_cause"] = {
                "NO_QUALIFIED_CANDIDATES": "NO_QUALIFIED_CANDIDATES",
                "NO_FINITE_SCORES": "NO_FINITE_SCORES",
                "NO_SCHEDULED_REBALANCES": "NO_SCHEDULED_REBALANCES",
                "QUALIFIED_CANDIDATES_WITHOUT_ORDERS": "NO_ORDER_INTENTS_OR_UNVERIFIED_SELECTION",
            }.get(full_run["reason_code"])
    return result


def _all_negative(rows: list[dict]) -> bool:
    eligible = sum(row["eligible"] for row in rows)
    return eligible > 0 and sum(row["negative"] for row in rows) == eligible


def _evidence(basis: str, covered: int, total: int, reason: str) -> dict:
    status = "unavailable" if not covered else "verified" if covered == total else "partial"
    return {"status": status, "basis": basis if covered else "unavailable", "covered_sessions": covered,
            "total_sessions": total, **({"reason": reason} if status != "verified" else {})}


def _result(root: Path, report: dict, account: dict, options: dict, daily: pd.DataFrame,
            orders: pd.DataFrame, trades: pd.DataFrame) -> dict:
    from .expert_replay_window import from_daily

    window = None if daily.empty else from_daily(report, daily["date"])
    sessions = list(window.ledger_dates) if window else []
    visible = set(window.sessions) if window else set()
    name = options["account"]
    use_replay = bool(visible and report.get("coverage", {}).get("generated_tail"))
    scores, proof = ({}, {}) if use_replay else _score_counts(report, name, sessions, visible)
    if visible and (use_replay or proof["basis"] == "unavailable"):
        try:
            scores, proof = _account_scores(root, report, account, name, daily)
        except _EVIDENCE_ERRORS:
            if use_replay:
                scores, proof = _score_counts(report, name, sessions, visible)
    known_scores = proof.pop("score_dates", visible if "scheduled" in proof else set()) & visible
    scores = {day: values for day, values in scores.items() if day in visible}
    scheduled = proof.pop("scheduled", None)
    schedule_basis = "pinned_archive"
    if visible and account["downloads"].get("decision_sessions"):
        try:
            scheduled = _account_schedule(root, report, account, name, sessions) & visible
            schedule_basis = "replay_ledger"
        except _EVIDENCE_ERRORS:
            scheduled = None
    market = _market_coverage(report, name, visible)
    total = len(visible)
    proof.update(
        scored_sessions=len(scores),
        score=_evidence(proof["basis"], len(known_scores), total, proof.get("reason") or "部分回测交易日没有可核验的分数。"),
        schedule=_evidence(schedule_basis, total if scheduled is not None else 0, total, "原回测的调仓会话无法核验。"),
        raw=_evidence("archived_inputs", len(market), total, "部分交易日缺少同账户的原价覆盖证据。"),
    )
    daily = daily.loc[daily["date"].isin(visible)].sort_values("date")
    orders = orders.assign(source_row=range(1, len(orders) + 1)).loc[orders["date"].isin(visible)].copy()
    trades = trades.loc[trades["date"].isin(visible)].copy()
    proof.update(
        approval=report["source"].get("approval"), source_arm=report["source"].get("arm"),
        source_run_id=report["source"].get("source_run_id"),
    )
    coverage, recorded = report.get("coverage", {}), report.get("window", {})
    begin = window.requested_start if window else coverage.get("requested_start") or recorded.get("start")
    end = window.requested_end if window else coverage.get("requested_end") or recorded.get("end")
    month_keys = _months(begin, end) if begin and end else []
    months = []
    for month in month_keys:
        days = daily.loc[daily["date"].str.startswith(month)]
        entries = orders.loc[orders["date"].str.startswith(month)]
        executed = trades.loc[trades["date"].str.startswith(month)]
        states = entries["status"].value_counts()
        date_list = days["date"].tolist()
        month_counts = [scores[day] for day in date_list if day in scores]
        score_evidence_sessions = sum(day in known_scores for day in date_list)
        raw_evidence_sessions = sum(day in market for day in date_list)
        has_score_evidence = bool(date_list) and score_evidence_sessions == len(date_list)
        has_market_evidence = bool(date_list) and raw_evidence_sessions == len(date_list)
        has_schedule = bool(date_list) and scheduled is not None
        statuses = {key: int(states.get(key, 0)) if date_list else None for key in _STATES}
        months.append({"month": month, "sessions": len(days), "orders": len(entries) if date_list else None,
                       "trades": len(executed) if date_list else None, **statuses,
                       "fees": _number(executed["fee"].sum()) if date_list else None,
                       "cash_at_end": _number(days["cash"].iloc[-1]) if date_list else None,
                       "stale_positions_at_end": _number(days["stale_positions"].iloc[-1]) if date_list else None,
                       "delisted_positions_at_end": _number(days["delisted_positions"].iloc[-1])
                       if date_list and "delisted_positions" in days else None,
                       "first_date": date_list[0] if date_list else None, "last_date": date_list[-1] if date_list else None,
                       "rebalance_days": sum(day in scheduled for day in date_list) if has_schedule else None,
                       "score_evidence_sessions": score_evidence_sessions, "raw_evidence_sessions": raw_evidence_sessions,
                       "score_days": len(month_counts) if has_score_evidence else None,
                       "active_stock_days": sum(market[day]["active_members"] for day in date_list) if has_market_evidence else None,
                       "valid_raw_stock_days": sum(market[day]["valid_raw"] for day in date_list) if has_market_evidence else None,
                       "eligible_stock_days": sum(row["eligible"] for row in month_counts) if has_score_evidence else None,
                       "positive_on_rebalance": sum(scores[day]["qualified"] for day in date_list if day in scores and day in scheduled)
                       if has_score_evidence and has_schedule else None,
                       "positive_off_rebalance": sum(scores[day]["qualified"] for day in date_list if day in scores and day not in scheduled)
                       if has_score_evidence and has_schedule else None})
    trades["stock"] = trades["symbol"].astype(object)
    trades["side"] = trades["action"].map({"BUY": "BUY", "ADD": "BUY", "SELL": "SELL", "REDUCE": "SELL"}).astype(object)
    orders["stock"] = orders["stock"].astype(object)
    orders["side"] = orders["side"].astype(object)
    trade_info = trades.groupby(["date", "stock", "side"], as_index=False).agg(fee=("fee", "sum"), trade_action=("action", "first"))
    for key in ("date", "stock", "side"):
        trade_info[key] = trade_info[key].astype(orders[key].dtype)
    rows = orders.merge(trade_info, on=["date", "stock", "side"], how="left", validate="many_to_one")
    rows["trade_action"] = rows["trade_action"].where(rows["trade_action"].notna(), None).astype(object)
    rows.loc[rows["trade_action"].isna(), "trade_action"] = None
    last = trades["date"].max() if not trades.empty else None
    diagnosis = _inactivity(sessions, orders, scores, scheduled, proof, last, visible, known_scores)
    if options["after_last"]:
        rows = rows.loc[rows["date"].gt(last) & rows["filled_shares"].eq(0)] if last else rows.iloc[0:0]
    if options["month"]:
        rows = rows.loc[rows["date"].str.startswith(options["month"])]
    if options["symbol"]:
        prefix = options["symbol"] + "." if len(options["symbol"]) == 6 else options["symbol"]
        rows = rows.loc[rows["stock"].str.startswith(prefix)]
    if options["side"] != "all":
        rows = rows.loc[rows["side"].eq(options["side"])]
    if options["status"] != "all":
        rows = rows.loc[rows["status"].eq(options["status"])]
    rows = rows.sort_values(["date", "stock", "side"], ascending=[False, True, True], kind="stable")
    total = len(rows)
    pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
    page = min(options["page"], pages)
    offset = (page - 1) * PAGE_SIZE
    ranges = window.describe() if window else {"requested_range": {"start": begin, "end": end},
                                              "effective_range": None, "ledger_scope": None}
    return {"account": options["account"], **ranges, "summary": {"sessions": len(daily), "trades": len(trades), "orders": len(orders),
             "last_trade_date": last, "last_order_date": diagnosis["last_order_date"],
             "unfilled_after_last": diagnosis["zero_fill_after_last"] if last else None,
             "unfilled_on_last_trade_date": diagnosis["zero_fill_on_last_trade_date"]},
            "inactivity_diagnosis": diagnosis,
            "months": months, "entries": [_entry(row) for _, row in rows.iloc[offset : offset + PAGE_SIZE].iterrows()],
            "filtered": {"page": page, "page_size": PAGE_SIZE, "total": total, "pages": pages},
            "downloads": account.get("downloads", {}), "evidence": proof,
            "research_status": _research_status(report)}


def activity(run_id: str, query: str = "") -> dict:
    """Return bounded pages of an existing account's simulated events."""
    options = _query(query)
    root, report, account = _authorized(run_id, options["account"])
    if not account.get("downloads") and report.get("mode") != archive.CLI_MODE:
        daily, orders, trades = (pd.DataFrame(columns=columns) for columns in (
            ["date", "cash", "stale_positions"], ["date", "stock", "side", "status", "filled_shares"], ["date", "symbol", "action", "fee"],
        ))
    else:
        daily, orders, trades = _ledgers(root, report, options["account"])
    return _result(root, report, account, options, daily, orders, trades)
