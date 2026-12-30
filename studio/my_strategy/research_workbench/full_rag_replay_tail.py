"""Publish and pin verified daily inputs for full-universe configured replays."""

from contextlib import closing
import logging
from pathlib import Path
import sqlite3

import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.storage.db_paths import raw_db_path

from . import expert_full_rag_backfill as backfill, expert_full_rag_confirmation as confirmation
from . import expert_replay, latent_api
from .data_update import trading_sessions
from .evidence_build import _lock
from .runner import _write_table, write_json


LOG = logging.getLogger(__name__)
HEAD = "full-rag-replay-tail.json"
STATUS = "full-rag-replay-tail-status.json"
REPORT = "reports/full_rag_replay_tail.json"
SCHEMA = "khquant_full_rag_configured_replay_tail_v1"
KIND = "verified_replay_tail"
_ERRORS = (OSError, ValueError, KeyError, TypeError, RuntimeError, AssertionError, latent_api.RouteError)


def supported(archive) -> bool:
    return archive.full and archive.metadata.get("replay_basis") in {
        "historical_training_replay", "prospective_frozen_ledgers",
    }


def base_tape(archive) -> dict:
    if archive.metadata["replay_basis"] == "prospective_frozen_ledgers":
        record = confirmation._round(archive.metadata["run_id"])
        observed = confirmation._observations(archive.folder, record, archive.report["dates"])
        if observed != archive.report["observations"]:
            raise ValueError("封存的前瞻回测快照发生变化。")
        return confirmation._combine(archive.folder, observed)
    tables, report = confirmation.load_historical_tape(archive.metadata["run_id"])
    if report != archive.report:
        raise ValueError("封存的全量 RAG 历史回测证据发生变化。")
    return tables


def _sessions(after: str, through: str) -> list[str]:
    calendar = trading_sessions().strftime("%Y-%m-%d")
    return calendar[(calendar > after) & (calendar <= through)].tolist()


def _manifest(archive, item: dict) -> tuple[Path, dict]:
    root = latent_api._run_folder(item["run_id"])
    path = expert_replay._file(root, REPORT)
    report = latent_api._read(path)
    if (confirmation.SHA(path) != item["sha256"] or report["schema"] != SCHEMA
            or report["run_id"] != item["run_id"] or report["dates"] != item["dates"]
            or report["base"] != stable_hash(archive.report)
            or set(report["files"]) != set(confirmation.TAPE_FILES)
            or any(confirmation.SHA(expert_replay._file(root, f"data_snapshots/{name}.parquet")) != digest
                   for name, digest in report["files"].items())):
        raise ValueError("全量 RAG 续接输入摘要与已核验记录不一致。")
    return root, report


def _dates(archive, items: list[dict]) -> list[str]:
    previous = archive.metadata["end"]
    dates = []
    for item in items:
        _, report = _manifest(archive, item)
        block = report["dates"]
        # The signed publication already checked the official calendar. Later
        # calendar extensions must not change a queued job's pinned inputs.
        if (not block or block != sorted(set(block)) or block[0] <= previous
                or report.get("previous_end", previous) != previous):
            raise ValueError("全量 RAG 续接交易日历有缺口。")
        dates.extend(block)
        previous = block[-1]
    return dates


def _head(archive) -> list[dict]:
    path = archive.folder / HEAD
    if not path.is_file():
        return []
    info = latent_api._read(path)
    if info["schema"] != SCHEMA or info["base"] != stable_hash(archive.report):
        raise ValueError("全量 RAG 续接索引与封存回测不一致。")
    return info["items"]


def market_end() -> str | None:
    try:
        with closing(sqlite3.connect(raw_db_path().resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            return conn.execute("SELECT MAX(date) FROM stock_daily_normalized").fetchone()[0]
    except sqlite3.Error:
        return None


def coverage(archive) -> dict:
    last_market = market_end()
    archive_end = archive.metadata["end"]
    reason = ""
    try:
        days = _dates(archive, _head(archive))
    except _ERRORS as error:
        LOG.warning("Invalid full RAG replay tail for %s: %s", archive.metadata["run_id"], error)
        days = []
        reason = "续接文件未通过校验。"
    end = days[-1] if days else archive_end
    pending = _sessions(end, last_market) if last_market and last_market > end else []
    if pending and not reason:
        status_file = archive.folder / STATUS
        try:
            item = latent_api._read(status_file) if status_file.is_file() else {}
        except _ERRORS:
            item = {}
        reason = (item.get("message") if item.get("session") == pending[0] else None
                  ) or "等待后复权、成交参考和逐日评分核验。"
    return {"archive_end": archive_end, "end": end, "dates": days, "market_end": last_market,
            "next_session": pending[0] if pending else None, "reason": reason}


def pin(archive, through: str) -> list[dict]:
    items = [item for item in _head(archive) if item["dates"][0] <= through]
    if through not in _dates(archive, items):
        raise ValueError("结束日期缺少已核验的全量 RAG 续接输入。")
    return items


def joined(archive, base: dict, items: list[dict]) -> dict:
    """Build one continuous input tape. Each chunk has its own immutable run."""
    if not items:
        return base
    dates = list(archive.report["dates"])
    chunks = {name: [] for name in confirmation.TAPE_FILES}
    for item in items:
        root, report = _manifest(archive, item)
        dates.extend(report["dates"])
        for name in confirmation.TAPE_FILES:
            chunks[name].append(pd.read_parquet(root / f"data_snapshots/{name}.parquet"))
    # Every published chunk was verified against the same roster and prior close.
    suffix = {name: frames[0] if name == "roster" else pd.concat(frames, ignore_index=True)
              for name, frames in chunks.items()}
    return backfill._combine(base, suffix, pd.DatetimeIndex(dates))


def _archive_coverage(tables: dict, day: pd.Timestamp) -> dict:
    """Account for each listed security using the frozen market and dated status evidence."""
    roster = tables["roster"]
    active = set(roster.loc[pd.to_datetime(roster.list_date).le(day) &
                            (roster.delist_date.isna() | pd.to_datetime(roster.delist_date).gt(day)), "stock"])
    market, status = tables["market"], tables["status"]
    traded = set(market.loc[market.date.eq(day) & market.has_trade_price.eq(True), "stock"])
    closed = set(status.loc[status.date.eq(day) & status.market_status.isin(["suspended", "delisted"]), "stock"])
    if traded & closed:
        raise ValueError(f"{day.date()} 归档成交与非交易证据冲突。")
    return {"roster_stocks": len(active), "traded": len(traded),
            "missing_raw_or_status": sorted(active - traded - closed)}


def _archived_tape(record: dict, sessions: pd.DatetimeIndex) -> tuple[dict, dict]:
    """Bridge an evaluation day only with its own frozen fold and mature retrieval panel."""
    from . import expert_full_rag_historical_inputs as history, expert_full_rag_historical_scores as scores
    from . import expert_full_rag_panel as panel, expert_full_rag_round as rounds, expert_tail_replay

    receipt = rounds.selected_source(record)
    saved, report = panel.load(receipt["rag_panel_run_id"])
    evidence = report["retrieval"]
    if (report["scores_sha256"] != receipt["scores_sha256"]
            or report["source_run_id"] != receipt["source_run_id"]
            or report["source_files"] != receipt["market_sources"]
            or report["index_revision"] != receipt["rag_index_revision"]
            or evidence["index_revision"] != report["index_revision"]
            or evidence["index_latest_date"] < str(sessions[-1].date())
            or evidence["label_maturity_policy"] != scores.MATURITY
            or evidence["label_verification"] != scores.RECOMPUTED):
        raise ValueError("封存日缺少同版 RAG 评分或标签时点证据。")
    rag = saved.loc[saved.date.isin(sessions)].copy()
    del saved
    scores._validate(rag, sessions)
    tables, proof = history.load(record, sessions)
    folds = proof["experts"]["selected"]
    if not folds or any(fold.get("continued_dates") for fold in folds):
        raise ValueError("封存日必须使用所属样本外折的原始预测。")
    eligible = tables["market"].loc[tables["market"].signal_eligible.eq(True), panel.KEYS]
    if not pd.MultiIndex.from_frame(eligible).sort_values().equals(pd.MultiIndex.from_frame(rag[panel.KEYS]).sort_values()):
        raise ValueError("封存日 RAG 评分与同版合格股票日不同。")
    tables["rag"] = rag
    coverage = {str(day.date()): _archive_coverage(tables, day) for day in sessions}
    proof["experts"]["selected"] = {"archived_windows": folds, "daily_input_coverage": coverage}
    proof.update(replay_origin="archived_oof", source_receipt=receipt, rag=evidence,
                 input_revision=expert_tail_replay.input_revision())
    return tables, proof


def _publish(archive, items: list[dict], existing: list[str], dates: list[str], *, archived=False) -> dict:
    record = confirmation._round(archive.report["round_id"])
    base = joined(archive, base_tape(archive), items)
    reader = _archived_tape if archived else confirmation._read_tape
    suffix, proof = reader(record, pd.DatetimeIndex(dates))
    if any(proof[key] != archive.report[key] for key in (*backfill.SCOPE, "initial_cash", "expense_model")):
        raise ValueError("续接前后的冻结股票池、账户资金或费用不一致。")
    daily = proof["experts"]["selected"]["daily_input_coverage"]
    for day in dates:
        missing = daily[day]["missing_raw_or_status"]
        if missing:
            raise ValueError(f"{day} 缺少 {len(missing)} 只股票的成交或非交易证据（{', '.join(missing[:8])}）。")
    backfill._combine(base, suffix, pd.DatetimeIndex([*archive.report["dates"], *existing, *dates]))
    config = {"base": stable_hash(archive.report), "dates": dates, "model_id": archive.metadata["model_id"]}
    context = create_run_context(task="full-rag-replay-tail", as_of_date=dates[-1], config=config,
                                 data_version=stable_hash(proof))
    files = {}
    for name, frame in suffix.items():
        path = context.subdir("data_snapshots") / f"{name}.parquet"
        _write_table(path, frame)
        files[name] = confirmation.SHA(path)
    context.write_metadata({"config": config, "sources": proof})
    path = context.run_dir() / REPORT
    previous_end = existing[-1] if existing else archive.metadata["end"]
    write_json(path, {**config, "schema": SCHEMA, "run_id": context.run_id, "previous_end": previous_end,
                      "files": files, "sources": proof,
                      "implementation_sha256": confirmation.SHA(Path(__file__))})
    item = {"run_id": context.run_id, "dates": dates, "sha256": confirmation.SHA(path)}
    _manifest(archive, item)
    write_json(archive.folder / HEAD, {"schema": SCHEMA, "base": config["base"], "items": [*items, item]})
    return item


def extend(archive, target: str) -> dict:
    """Publish continuous diagnostic evidence without creating promotion observations."""
    target = expert_replay._day(target)
    with _lock(archive.folder / "full-rag-replay-tail.lock"):
        items = _head(archive)
        existing = _dates(archive, items)
        after = existing[-1] if existing else archive.metadata["end"]
        dates = _sessions(after, target)
        if not dates:
            return {"end": after, "added": 0}
        if dates[-1] != target or target > (market_end() or ""):
            raise ValueError("续接目标须为已入库的交易日。")
        # A freshly sealed model can have OOF evidence on the seal date. Never run
        # the post-evaluation inference path over that day, even on a later retry.
        cutoff = after
        if archive.metadata["replay_basis"] == "historical_training_replay":
            from . import expert_full_rag_panel as panel
            record = confirmation._round(archive.report["round_id"])
            cutoff = panel.source_scope(record["selected"]["source_run_id"])[3]["end"]
        for archived in (True, False):
            block = [day for day in dates if (day <= cutoff) == archived]
            if not block:
                continue
            try:
                last = _publish(archive, items, existing, block, archived=archived)
            except _ERRORS as error:
                if len(block) == 1:
                    write_json(archive.folder / STATUS, {"session": block[0], "target": target, "message": str(error)})
                    raise
                LOG.warning("Replay through %s failed, checking dates in order: %s", block[-1], error)
                for day in block:
                    try:
                        last = _publish(archive, items, existing, [day], archived=archived)
                    except _ERRORS as day_error:
                        write_json(archive.folder / STATUS, {"session": day, "target": target, "message": str(day_error)})
                        raise
                    items.append(last)
                    existing.append(day)
            else:
                items.append(last)
                existing.extend(block)
        return {"end": target, "added": len(dates), "run_id": last["run_id"]}


def main() -> None:
    import argparse
    import json

    from . import expert_joint_evolution, production_backtest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    archive = production_backtest._pinned(args.model_id, None)
    if not supported(archive):
        parser.error("该版本没有全量 RAG 评分档案。")
    expert_joint_evolution._prepare(args.end)
    print(json.dumps(extend(archive, args.end), ensure_ascii=False))


if __name__ == "__main__":
    main()
