"""Join verified full-pool historical inputs to an existing sealed replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context

from . import expert_full_rag_confirmation as confirmation, expert_full_rag_panel
from . import expert_full_rag_round, expert_replay, latent_api
from .data_update import trading_sessions
from .evidence_build import _lock
from .runner import _write_table, write_json


SCOPE = ("scope", "scope_count", "roster_sha256")


def _segment(sessions: pd.DatetimeIndex, kind: str) -> dict:
    return {"kind": kind, "start": sessions[0].date().isoformat(), "end": sessions[-1].date().isoformat(),
            "sessions": len(sessions)}


def _combine(early: dict, recent: dict, sessions: pd.DatetimeIndex) -> dict:
    pd.testing.assert_frame_equal(
        early["roster"].sort_values("stock").reset_index(drop=True),
        recent["roster"].sort_values("stock").reset_index(drop=True),
        check_like=True, check_dtype=False,
    )
    first_close = recent["benchmark"].iloc[0]
    prior_close = early["benchmark"]["close"].iloc[-1]
    if not np.isclose(first_close["close"] / prior_close - 1, first_close["daily_return"], atol=1e-10, rtol=0):
        raise ValueError("续接前后的沪深 300 收盘价和日收益不能对账。")
    keys = confirmation.KEYS
    rag_cols = [*keys, "rag_q50", "rag_latest_label_end"]
    tables = {"roster": recent["roster"]}
    for name in confirmation.TAPE_FILES:
        if name == "roster":
            continue
        left, right = early[name], recent[name]
        if name == "rag":
            cols = [key for key in rag_cols if key in left and key in right]
            left, right = left[cols], right[cols]
        tables[name] = pd.concat([left, right], ignore_index=True)
    benchmark = tables["benchmark"]
    if (not pd.DatetimeIndex(benchmark["date"]).equals(sessions)
            or not np.isfinite(benchmark[["open", "close", "daily_return"]]).all(axis=None)):
        raise ValueError("合并后的沪深 300 日历和行情不连续。")
    market = tables["market"]
    codes = tables["roster"]["stock"]
    market_keys = pd.MultiIndex.from_frame(market[keys])
    if (not market_keys.is_unique or not market["stock"].isin(codes).all()
            or not pd.DatetimeIndex(sorted(market["date"].unique())).equals(sessions)
            or market.loc[market["has_trade_price"].eq(True), "date"].nunique() != len(sessions)):
        raise ValueError("合并后的原价成交面板与完整交易日历或冻结股票池不一致。")
    status = tables["status"]
    if not status["stock"].isin(codes).all() or not status["date"].isin(sessions).all() or status.duplicated(keys).any():
        raise ValueError("合并后的交易状态存在区间或股票池冲突。")
    for name in ("baseline", "selected", "rag"):
        signals = tables[name]
        signal_keys = pd.MultiIndex.from_frame(signals[keys])
        if (not signal_keys.is_unique or not signal_keys.isin(market_keys).all()
                or not pd.DatetimeIndex(sorted(signals["date"].unique())).equals(sessions)):
            raise ValueError(f"{name} 的股票日期与完整成交面板不一致。")
    rag = tables["rag"]
    available = rag.loc[rag["rag_q50"].notna()]
    if (available["date"].nunique() != len(sessions) or not np.isfinite(available["rag_q50"]).all()
            or ("rag_latest_label_end" in available and
                not pd.to_datetime(available["rag_latest_label_end"]).lt(available["date"]).all())):
        raise ValueError("完整区间的 RAG 评分缺少同日有效分数或成熟标签。")
    return tables


def _existing(round_id: str, anchor_id: str, start: str) -> dict | None:
    for run_id in confirmation.rehearsal_ids():
        report = latent_api._read(latent_api._run_folder(run_id) / confirmation.REPORT)
        if report.get("round_id") != round_id or report.get("start") != start or "segments" not in report:
            continue
        source = report["observations"][0].get("tail_rehearsal")
        if source and source["run_id"] == anchor_id:
            return confirmation.verified_rehearsal(run_id)
    return None


def build(round_id: str, anchor_id: str, start: str) -> dict:
    """Publish one diagnostic backed by earlier OOF scores and the unchanged recent tape."""
    from . import expert_full_rag_historical_inputs as inputs, expert_full_rag_historical_scores as scores

    start = expert_replay._day(start)
    record = confirmation._round(round_id)
    round_root = latent_api._run_folder(round_id)
    with _lock(round_root / "historical-backfill.lock"):
        if existing := _existing(round_id, anchor_id, start):
            return existing
        recent, anchor = confirmation.load_historical_tape(anchor_id)
        if anchor["round_id"] != round_id or not start < anchor["start"] or "segments" in anchor:
            raise ValueError("历史补齐须接到该轮的原始历史复验。")
        calendar = trading_sessions()
        sessions = calendar[(calendar >= pd.Timestamp(start)) & (calendar <= pd.Timestamp(anchor["end"]))]
        dates = sessions.strftime("%Y-%m-%d").tolist()
        prior = sessions[sessions < pd.Timestamp(anchor["start"])]
        if not dates or dates[0] != start or dates[len(prior):] != anchor["dates"]:
            raise ValueError("历史复验与原有已核验账本之间的交易日不连续。")
        config = {"round_id": round_id, "dates": dates}
        context = create_run_context(task="expert-full-rag-confirmation-rehearsal", as_of_date=anchor["end"],
                                     config=config, data_version=record["selection_sha256"])
        root = context.run_dir()

        def progress(phase: str, message: str, status: str = "running") -> None:
            write_json(root / "status.json", {"status": status, "phase": phase, "run_id": context.run_id,
                                              "message": message})

        try:
            progress("archive_inputs", "核对样本外专家评分、原价成交与沪深 300 日历。")
            early, expert_proof = inputs.load(record, prior)
            if any(expert_proof[key] != anchor[key] for key in SCOPE):
                raise ValueError("原有历史复验与补齐区间无法使用同一全量股票池。")
            progress("rag_scores", "核对封存 RAG 样本外评分并补齐剩余历史日期。")
            early["rag"], rag_proof = scores.load(record, prior)
            tables = _combine(early, recent, sessions)
            source = expert_full_rag_round.selected_source(record)
            panel_end = pd.Timestamp(expert_full_rag_panel.metadata(source["rag_panel_run_id"])["end"])
            segments = [_segment(days, kind) for kind, days in (
                ("archived_oof", prior[prior <= panel_end]),
                ("reconstructed_history", prior[prior > panel_end]),
                ("frozen_rehearsal", sessions[len(prior):]),
            ) if len(days)]
            progress("freeze_tape", "封存完整区间的股票日行情和评分。")
            snapshots = context.subdir("data_snapshots")
            hashes = {}
            for name, frame in tables.items():
                target = snapshots / f"{name}.parquet"
                _write_table(target, frame)
                hashes[name] = confirmation.SHA(target)
            anchor_path = expert_replay._file(latent_api._run_folder(anchor_id), confirmation.REPORT)
            proof = {key: anchor[key] for key in (*SCOPE, "initial_cash", "expense_model")}
            proof |= {"segments": segments, "forecast_history": expert_proof, "rag_history": rag_proof,
                      "implementation_sha256": confirmation.SHA(Path(__file__)),
                      "tail_rehearsal": {"run_id": anchor_id, "report_sha256": confirmation.SHA(anchor_path)},
                      "historical_tape_sha256": hashes}
            context.write_metadata({"config": config, "sources": proof})
            progress("broker_replay", "运行同一连续账户的常规和双倍成本回测。")
            confirmation._archive(root, context.run_id, record, dates, tables, [proof], proof,
                                  mode="historical_rehearsal")
            verified = confirmation.verified_rehearsal(context.run_id)
            progress("complete", "历史评分、行情和回测账本均已核验。", "completed")
            return verified
        except Exception as error:
            progress("failed", str(error), "failed")
            raise


def build_from_oof(round_id: str, start: str, end: str) -> dict:
    """Replay archived OOF predictions on their own frozen market, without a tail anchor.

    A newly trained source already covers the latest close.  Those dates must
    use its archived fold predictions; treating them as post-fit inference would
    either fail the timing contract or incorrectly substitute a newer model.
    """
    from . import expert_full_rag_historical_inputs as inputs, expert_full_rag_historical_scores as scores

    first, last = expert_replay._day(start), expert_replay._day(end)
    record = confirmation._round(round_id)
    source = expert_full_rag_round.selected_source(record)
    _, _, _, scope = expert_full_rag_panel.source_scope(source["source_run_id"])
    if not scope["start"] <= first <= last <= scope["end"]:
        raise ValueError("无尾段锚点的回测须处于所选专家归档的样本外日期内。")
    round_root = latent_api._run_folder(round_id)
    with _lock(round_root / "historical-backfill.lock"):
        for run_id in confirmation.rehearsal_ids():
            saved = latent_api._read(latent_api._run_folder(run_id) / confirmation.REPORT)
            proof = (saved.get("observations") or [{}])[0]
            if (saved.get("round_id") == round_id and saved.get("start") == first and saved.get("end") == last
                    and proof.get("replay_origin") == "archived_oof_without_post_fit_anchor"
                    and saved.get("frozen_selection_sha256") == record["selection_sha256"]):
                return confirmation.verified_rehearsal(run_id)
        calendar = trading_sessions()
        sessions = calendar[(calendar >= pd.Timestamp(first)) & (calendar <= pd.Timestamp(last))]
        dates = sessions.strftime("%Y-%m-%d").tolist()
        if (len(dates) < 2 or dates[0] != first or dates[-1] != last
                or last >= confirmation.clock._timestamp(record["frozen_at"]).date().isoformat()):
            raise ValueError("历史 OOF 复验须为封存日前真实且连续的归档交易日。")
        config = {"round_id": round_id, "dates": dates}
        context = create_run_context(task="expert-full-rag-confirmation-rehearsal", as_of_date=last,
                                     config=config, data_version=record["selection_sha256"])
        root = context.run_dir()

        def progress(phase: str, message: str, status: str = "running") -> None:
            write_json(root / "status.json", {"status": status, "phase": phase, "run_id": context.run_id, "message": message})

        try:
            progress("archive_inputs", "核对新训练归档的样本外评分与同池成交数据。")
            tables, expert_proof = inputs.load(record, sessions)
            progress("rag_scores", "读取同版本归档的成熟 RAG 样本外评分。")
            tables["rag"], rag_proof = scores.load(record, sessions)
            if set(tables) != set(confirmation.TAPE_FILES):
                raise ValueError("历史 OOF 复验缺少完整行情或两路专家评分。")
            snapshots = context.subdir("data_snapshots")
            hashes = {}
            for name, frame in tables.items():
                path = snapshots / f"{name}.parquet"
                _write_table(path, frame)
                hashes[name] = confirmation.SHA(path)
            proof = {key: expert_proof[key] for key in (*SCOPE, "initial_cash", "expense_model")}
            proof |= {"replay_origin": "archived_oof_without_post_fit_anchor", "source_receipt": source,
                      "forecast_history": expert_proof, "rag_history": rag_proof,
                      "segments": [_segment(sessions, "archived_oof")], "historical_tape_sha256": hashes,
                      "implementation_sha256": confirmation.SHA(Path(__file__))}
            context.write_metadata({"config": config, "sources": proof})
            progress("broker_replay", "在同一冻结市场复验候选与现任的连续账户。")
            confirmation._archive(root, context.run_id, record, dates, tables, [proof], proof,
                                  mode="historical_rehearsal")
            report = confirmation.verified_rehearsal(context.run_id)
            progress("complete", "新训练模型历史回测和两档成本账本已核验。", "completed")
            return report
        except Exception as error:
            progress("failed", str(error), "failed")
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--anchor-run")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", help="Use archived OOF inputs directly, without a post-fit tail anchor")
    args = parser.parse_args()
    if not args.end and not args.anchor_run:
        parser.error("请提供 --anchor-run 或无锚点回放的 --end。")
    report = (build_from_oof(args.round_id, args.start, args.end) if args.end else
              build(args.round_id, args.anchor_run, args.start))
    print(json.dumps({key: report[key] for key in ("run_id", "start", "end", "sessions", "segments")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
