"""Verified, read-only stock scores from one lifecycle lane or one selected account."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.run_context import stable_hash
from . import expert_backtest_activity as activity, expert_replay, expert_replay_archive as legacy
from . import expert_replay_window, full_rag_replay_tail as tail, latent_api, market_decisions as decisions
from . import production_backtest as production, production_backtest_run as configured
from . import production_backtest_visuals as visuals, stock_chart_api as chart


def _ranked(rows: pd.DataFrame, symbol: str, *, full_pool: bool = True) -> pd.DataFrame:
    """Use same-day eligible scores with the simulator's descending score, ascending symbol order."""
    if rows.duplicated(["date", "stock"]).any() or rows[["date", "stock"]].isna().any(axis=None):
        raise ValueError("评分包含空值或重复的股票日期键。")
    valid = np.isfinite(rows["score"])
    if "signal_eligible" in rows:
        valid &= rows["signal_eligible"].eq(True)
    rows = rows.loc[valid].sort_values(["date", "score", "stock"], ascending=[True, False, True])
    if full_pool:
        rows["rank"] = rows.groupby("date", sort=False).cumcount() + 1
    result = rows.loc[rows.stock.eq(symbol)].copy()
    if full_pool and not result.empty:
        # Equal scores share a range, but the trading order still uses the original symbol tie-break.
        key = result.set_index("date").score
        ties = rows.loc[rows.score.eq(rows.date.map(key))].groupby("date").agg(
            rank_from=("rank", "min"), rank_to=("rank", "max"))
        ties["eligible"] = rows.groupby("date").size()
        result = result.join(ties, on="date")
    if "knn_rank" in result and "effective_rag_weight_pct" in result:
        if "rag_latest_label_end" in result:
            maturity = pd.to_datetime(result.rag_latest_label_end)
            if (result.rag_q50.notna() & ~maturity.lt(result.date)).any():
                raise ValueError("RAG 近邻标签未在评分日前成熟。")
        result["rag_weight"] = result.effective_rag_weight_pct / 100
        part = 1 - result["rag_weight"]
        both = result.multimodal_rank.between(0, 1, inclusive="right")
        internal = result.get("knn_weight_pct", decisions.panel.BASE_KNN_WEIGHT)
        result["knn_weight"] = part * np.where(both, internal / 100, 1.)
        result["multi_weight"] = part - result.knn_weight
        reproduced = (result.knn_rank.fillna(0.) * result.knn_weight + result.multimodal_rank.fillna(0) * result.multi_weight
                      + result.rag_rank.fillna(0) * result.rag_weight)
        if (not result.rag_weight.between(0, 1).all() or not result.knn_weight.between(0, 1).all()
                or not result.multi_weight.between(0, 1).all()
                or (result.knn_weight.gt(0) & result.knn_rank.isna()).any()
                or not np.allclose(result.score, reproduced, atol=1e-12, rtol=0)):
            raise ValueError("专家贡献无法复算归档评分。")
    return result


def _targets(rows: pd.DataFrame, candidates: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """A missing decision is distinct from an explicit zero target."""
    if candidates.empty or rows.empty:
        return rows
    table = candidates.loc[candidates.stock.eq(symbol), ["signal_date", "score", "target_weight"]].copy()
    table["date"] = pd.to_datetime(table.pop("signal_date"))
    joined = rows.merge(table, on="date", how="left", validate="one_to_one", suffixes=("", "_recorded"))
    real = joined.score_recorded.notna()
    if not np.allclose(joined.loc[real, "score"], joined.loc[real, "score_recorded"], rtol=0, atol=1e-12):
        raise ValueError("调仓候选分与同日历史评分不一致。")
    joined["target"] = joined.target_weight.gt(0).astype("boolean").where(real)
    return joined.drop(columns=["score_recorded", "target_weight"])


@lru_cache(maxsize=16)
def _window(root: Path, fingerprint: str, symbol: str, start: str, end: str, lane: str,
            knn: int, rag: int) -> pd.DataFrame:
    """Only cache one symbol after recomputing its whole-market ranks from verified inputs."""
    bounds = [("date", ">=", pd.Timestamp(start)), ("date", "<=", pd.Timestamp(end))]
    tables = {}
    for name in (lane, "rag", "market"):
        path = expert_replay._file(root, f"data_snapshots/{name}.parquet")
        cols = ["date", "stock", "signal_eligible"] if name == "market" else None
        tables[name] = pd.read_parquet(path, filters=bounds, columns=cols)
    model = {"params": {"knn_weight_pct": knn, "rag_weight_pct": rag}}
    rows = decisions.components(tables["market"], tables, lane, model)
    return _ranked(rows, symbol)


def _incumbent(active: dict, model: dict) -> None:
    if (not active.get("package_id") or model.get("strategy_package_id") != active["package_id"]
            or any(not model.get(key) or model[key] != active.get(key)
                   for key in ("model_id", "model_version", "source_run_id"))):
        raise ValueError("全量回放的基线与现任策略包不一致，不能用另一版本补分。")


def _lineage(archive, account: str) -> dict:
    model = configured._historical_model(archive, account)
    candidate = archive.report["candidate"]
    return {"source_run_id": model.get("source_run_id"), "round_id": archive.report["round_id"],
            "model_id": model.get("model_id") or archive.metadata["model_id"],
            "top_n": model["params"]["top_n"], "rag_panel_run_id": candidate.get("rag_panel_run_id"),
            "rag_scores_sha256": candidate.get("scores_sha256")}


def _current(symbol: str, start: str, end: str, source: str, cost: str) -> tuple[pd.DataFrame, dict]:
    label = "现任策略" if source == "production" else "RAG 融合候选"
    active = production.current_model(selection="production" if source == "production" else "research_best")
    baseline = source == "production" and active.get("kind") == "expert"
    binding = active
    if baseline:
        from . import production_preflight
        try:
            binding = production.current_model(selection="research_best")
        except production._VERIFY_ERRORS:
            binding = production_preflight.native_archive(active).metadata
    if binding.get("replay_basis") == "historical_training_replay":
        # current_model already verified every tape and ledger. Reopen only its exact report.
        root = latent_api._run_folder(binding["run_id"])
        report = latent_api._read(expert_replay._file(root, production.confirmation.REPORT))
        if production._rehearsal_id(report) != binding["model_id"] or report["run_id"] != root.name:
            raise ValueError("历史评分版本在查询期间发生变化。")
        archive = production.Archive(root, binding, report, True)
    else:
        archive = production._pinned(binding["model_id"], None)
    if baseline and archive.report["incumbent"].get("strategy_package_id") != active.get("package_id"):
        archive = production_preflight.native_archive(active)
        binding = archive.metadata
    if not tail.supported(archive) or archive.metadata["run_id"] != binding["run_id"]:
        raise ValueError("缺少当前版本的完整全池评分归档。")
    if baseline:
        _incumbent(active, archive.report["incumbent"])
    lane = "baseline" if baseline else "selected"
    params = configured._historical_model(archive, lane)["params"]
    cover = tail.coverage(archive)
    source_end = cover["end"]
    notes = ["历史回放分数按当日合格全池排序。未记录调仓的日期不推算目标。"]
    if cover["reason"]:
        notes.append(cover["reason"])
    meta = {**_lineage(archive, lane), "run_id": binding["run_id"], "package_id": active["package_id"],
            "source_label": f"{label} · {active['label']} · 历史回放", "source_end": source_end,
            "source_start": binding["start"], "account": lane, "cost": cost, "notes": notes}
    parts = []

    def read(root: Path, digest: str, left: str, right: str) -> pd.DataFrame:
        return _window(root, digest, symbol, max(left, start), min(right, end),
                       lane, params["knn_weight_pct"], params["rag_weight_pct"]).copy()

    if start <= binding["end"] and end >= binding["start"]:
        if binding["replay_basis"] == "historical_training_replay":
            rows = read(archive.folder, stable_hash(archive.report), binding["start"], binding["end"])
        else:
            tables = tail.base_tape(archive)
            frame = tables["market"].loc[lambda x: x.date.between(pd.Timestamp(start), pd.Timestamp(end))]
            rows = _ranked(decisions.components(frame, tables, lane, {"params": params}), symbol)
        fold = archive.metadata["folds"][0]["id"]
        path = production._checked_file(archive, cost, fold, lane, "decision_candidates")
        parts.append(_targets(rows, pd.read_parquet(path, filters=[("stock", "=", symbol)]), symbol))
    through = min(end, source_end)
    dates = [day for day in cover["dates"] if day <= through]
    if dates and dates[-1] >= start:
        items = tail.pin(archive, dates[-1])
        meta["tail_runs"] = [item["run_id"] for item in items]
        for item in items:
            left, right = item["dates"][0], item["dates"][-1]
            if right >= start:
                parts.append(read(latent_api._run_folder(item["run_id"]), item["sha256"], left, right))
        notes.append("归档后续日期仅使用同一策略已核验的盘后评分，未追补模拟调仓。")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["date", "score"]), meta


def _configured(symbol: str, start: str, end: str, run: str, account: str, cost: str, fold: str):
    source = visuals.open_run(run)
    source.verify_account(account)
    if cost and cost != source.cost:
        raise ValueError("所选费用档与回放不一致。")
    if fold and fold not in {item["id"] for item in source.folds}:
        raise ValueError("回放没有所选分段。")
    report = source.report
    label = {"baseline": "基线", "candidate": "全池", "watchlist": "关注股"}[account]
    meta = {"run_id": run, "account": account, "cost": source.cost, "model_id": source.model_id,
            "source_run_id": report["source"]["study_run_id"], "top_n": None,
            "source_label": f"所选回测 · {label}", "notes": []}
    if report.get("replay_basis") == "historical_training_replay":
        archive = production._pinned(source.model_id, None)
        if (report["source"]["study_run_id"] != archive.metadata["run_id"]
                or report["source"]["study_report"] != stable_hash(archive.report)):
            raise ValueError("所选回测的专家版本与原始归档不一致。")
        meta.update(_lineage(archive, account))
        meta["package_id"] = (archive.report["incumbent"].get("strategy_package_id")
                              if account == "baseline" else report.get("settings", {}).get("package_id"))
    # Only use files actually bound to this run, preserving the exact historical weights.
    frames = []
    for part in source.folds:
        if fold and part["id"] != fold:
            continue
        meta.setdefault("source_start", part["start"])
        meta["source_end"] = part["end"]
        if end < part["start"] or start > part["end"]:
            continue
        files = report["market_decisions"]
        if files["schema"] != decisions.SCHEMA:
            raise ValueError("回放评分索引版本不受支持。")
        selected = {}
        for key in ("score_components", "decision_candidates"):
            relative = f"market_decisions/{part['id']}/{account}/{key}.parquet"
            entries = [row for row in files["files"] if (row["account"], row["table"], row["fold"])
                       == (account, key, part["id"])]
            if not entries and key == "decision_candidates":
                continue
            if len(entries) != 1 or entries[0]["path"] != relative:
                raise ValueError("回放缺少唯一的账户评分或决策文件。")
            path = expert_replay._file(source.folder, relative)
            configured._verified(path, entries[0]["sha256"])
            filters = ([("date", ">=", pd.Timestamp(max(part["start"], start))),
                        ("date", "<=", pd.Timestamp(min(part["end"], end)))]
                       if key == "score_components" else [("stock", "=", symbol)])
            table = pd.read_parquet(path, filters=filters)
            if not table.run_id.eq(run).fillna(False).all():
                raise ValueError("回放记录属于其他运行。")
            selected[key] = table
        scores = selected["score_components"]
        if not scores.empty:
            if "fold" in scores and not scores.fold.eq(part["id"]).fillna(False).all():
                raise ValueError("评分记录与账户账本分段不符。")
            scores["date"] = pd.to_datetime(scores.date)
            rows = _ranked(scores, symbol, full_pool=account != "watchlist")
            # Older files carry the fold only in the verified manifest and directory.
            rows["fold"] = part["id"]
            frames.append(_targets(rows, selected.get("decision_candidates", pd.DataFrame()), symbol))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["date", "score"]), meta


def _personal(symbol: str, start: str, end: str, root: Path, account: str, cost: str):
    report = latent_api._read(expert_replay._file(root, f"reports/{expert_replay.REPORT}"))
    if not legacy.completed(root, report) or account not in {"watchlist", "full_pool", "single_stock"}:
        raise ValueError("无已完成的所选账户回放。")
    source = report["source"]
    if cost and cost != source["cost"]:
        raise ValueError("回测费用档不符。")
    if report["mode"] == legacy.CLI_MODE:
        if account != "full_pool":
            raise ValueError("旧式组合回放仅有全池账户。")
        window = expert_replay_window.resolve(root, report)
        path = expert_replay._file(root, f"backtests/custom/{source['arm']}_predictions.parquet")
        inputs = pd.read_parquet(path, columns=["stock", "date", "score"], filters=[
            ("date", ">=", pd.Timestamp(max(start, window.start))),
            ("date", "<=", pd.Timestamp(min(end, window.end)))])
        if not inputs.date.isin(pd.to_datetime(window.sessions)).all():
            raise ValueError("归档预测日期不在核验账本内。")
        return _ranked(inputs, symbol), {"run_id": root.name, "account": account, "cost": source["cost"],
                "model_id": source["arm"], "source_run_id": source["source_run_id"], "top_n": None,
                "source_label": "所选回测 · 全池归档", "source_start": window.start, "source_end": window.end,
                "notes": ["旧版回放仅按归档原始预测排序，缺少逐日调仓和专家分解。"]}
    if account not in report.get("accounts", {}) or (account != "full_pool" and symbol not in source["symbols"]):
        raise ValueError("该股票不在所选账户中。")
    selected = report["accounts"][account]
    if not selected.get("downloads", {}).get("selection_candidates"):
        raise ValueError("此回放未归档逐日评分。")
    daily = legacy.ledger_file(root, report, account, "daily")
    activity._check_account_file(report, selected, account, "daily", daily)
    sessions = pd.read_parquet(daily, columns=["run_id", "date", "finite_scores"])
    if not sessions.run_id.eq(selected["ledger_run_id"]).fillna(False).all():
        raise ValueError("日账本与账户编号不符。")
    window = expert_replay_window.from_daily(report, sessions.date)
    path = legacy.ledger_file(root, report, account, "selection_candidates")
    activity._check_account_file(report, selected, account, "selection_candidates", path)
    inputs = pd.read_parquet(path, columns=["run_id", "date", "stock", "score", "planned_rebalance", "target_weight"],
                             filters=[("date", ">=", max(start, window.start)), ("date", "<=", min(end, window.end))])
    if (not inputs.run_id.eq(selected["ledger_run_id"]).fillna(False).all()
            or (account != "full_pool" and not inputs.stock.isin(source["symbols"]).all())
            or not inputs.date.isin(window.sessions).all()):
        raise ValueError("回放评分与所选账户标识或交易日不符。")
    counts = sessions.loc[sessions.date.between(start, end) & sessions.date.isin(window.sessions)].set_index("date")
    totals = inputs.loc[np.isfinite(inputs.score)].groupby("date").size().reindex(counts.index, fill_value=0)
    if not totals.eq(counts.finite_scores).fillna(False).all():
        raise ValueError("账户评分数量与日账本不符。")
    inputs["date"] = pd.to_datetime(inputs.date)
    rows = _ranked(inputs, symbol, full_pool=account == "full_pool")
    rows["target"] = rows.target_weight.gt(0).astype("boolean").where(rows.planned_rebalance)
    return rows, {"run_id": root.name, "model_id": source.get("model_id"), "source_run_id": source["source_run_id"],
                  "source_label": f"所选回放 · {selected['label']}", "source_start": window.start,
                  "source_end": window.end, "top_n": source["selection_policy"]["top_n"],
                  "account": account, "cost": source["cost"], "notes": ["原账户逐日评分未包含专家分解。"]}


def _archive(symbol: str, start: str, end: str, run: str, fold: str, cost: str, arm: str):
    fold = fold or chart.DEFAULT_FOLD
    cost = cost or chart.DEFAULT_COST
    _, _, _, window = chart._context(run, fold, cost)
    if arm not in {item["id"] for item in window["arms"]}:
        raise ValueError("请指定该分折中唯一的策略。")
    view = chart.view(symbol, run_id=run, fold=fold, cost=cost, arms=(arm,), start=start, end=end)
    strategy = view["strategies"][0]
    # A legacy prediction's target is a future label, not an account allocation.
    rows = pd.DataFrame([(item["time"], item["score"]) for item in strategy["predictions"]
                         if item["score"] is not None], columns=["date", "score"])
    rows["date"] = pd.to_datetime(rows.date)
    evidence = pd.DataFrame(strategy["decision_evidence"]["candidates"])
    return _targets(rows, evidence, symbol), {
        "run_id": run, "model_id": arm, "source_run_id": run, "source_label": "冻结策略 · " + strategy["label"],
        "source_start": window["start"], "source_end": window["end"], "top_n": None, "cost": cost,
        "notes": ["原策略分数采用归档口径，不推算全池排名。"]}


def load(symbol: str, start: str, end: str, *, source: str, replay: str = "", account: str = "", run: str = "",
         cost: str = "", fold: str = "", arm: str = "") -> tuple[pd.DataFrame, dict]:
    """Read a single verified series in the inclusive signal-date window, or raise ValueError."""
    try:
        if (not chart.SYMBOL.fullmatch(symbol) or expert_replay._day(start) > expert_replay._day(end)
                or cost not in {"", "normal", "double"}):
            raise ValueError("股票、日期范围或费用档无效。")
        if source == "repair" and not (run or account or replay or fold or arm or cost):
            from .score_context import research_scores

            rows, meta = research_scores(symbol, start, end)
        elif source == "report" and run and not (replay or fold or arm or cost):
            from .score_context import report_scores

            rows, meta = report_scores(symbol, start, end, run, account)
        elif source in {"production", "candidate"} and not (run or replay or account or fold or arm):
            rows, meta = _current(symbol, start, end, source, cost or "normal")
        elif source == "replay" and replay and not run:
            root = latent_api._run_folder(replay)
            if (root / configured.REPORT).is_file() and not arm:
                rows, meta = _configured(symbol, start, end, replay, account or "candidate", cost, fold)
            elif (root / f"reports/{expert_replay.REPORT}").is_file() and not (fold or arm):
                rows, meta = _personal(symbol, start, end, root, account or "full_pool", cost)
            elif not account:
                rows, meta = _archive(symbol, start, end, replay, fold, cost, arm)
            else:
                raise ValueError("所选回放和账户不匹配。")
        else:
            raise ValueError("请选择唯一的评分来源。")
        if (rows.date.duplicated().any() or rows.date.isna().any() or not np.isfinite(rows.score.astype(float)).all()
                or (not rows.empty and not rows.date.between(pd.Timestamp(start), pd.Timestamp(end)).all())):
            raise ValueError("评分包含重复、无效或区间外的交易日。")
        return rows.sort_values("date").reset_index(drop=True), meta
    except latent_api.RouteError as error:
        raise ValueError(str(error)) from error
    except (KeyError, TypeError, OSError) as error:
        raise ValueError("此来源缺少可核验的历史评分，请检查所选模型或回放。") from error
