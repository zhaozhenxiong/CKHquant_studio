"""One-time point-in-time reconstruction before the first D10 forward capture."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant.domestic_runner import FrozenInputs, _sha
from my_strategy.latent_quant.execution import _EXECUTION_COLUMNS

from . import (
    d10_replay_tail, expert_replay, expert_tail_replay, production_backtest, rag_expert_fusion as fusion,
    rag_expert_fusion_live as live, rag_shadow, rag_shadow_inputs, rag_shadow_jobs, rag_shadow_scoring,
)
from .data_update import trading_sessions
from .evidence_build import _lock
from .rag_expert_fusion_inputs import EXPERT_RUN, _decision_component
from .rag_training import verify_links
from .rag_training_retrieval import REQUIRED, attach_retrieval
from .runner import _write_table, write_json


def _expert_inputs(locked: dict, first: str, end: str):
    base = live.expert_fallback.load(live._run_dir(EXPERT_RUN))
    release = live.expert_tuned_fallback.resolve_version(base, locked["base_expert_version"])
    if not release or release["release_id"] != locked["base_expert_release"]:
        raise ValueError("没有已登记的 D10 专家版本。")
    spec = {"symbol": locked["scope"][0], "start": first, "end": end, "release": release,
            "arm": release["arm"], "release_id": release["release_id"], "cost": "normal",
            "source_run_id": release["source_run_id"], "model_version": release["model_version"]}
    inputs = expert_replay._inputs(spec)
    return inputs, expert_replay._timeline(inputs)


def _expert_scores(inputs, timeline, scope: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    latest = inputs.versions[-1]
    dates = timeline.requested
    if latest.last_fit_label >= dates[0].strftime("%Y-%m-%d") or any(
        timeline.assignment.get(day) != latest for day in dates
    ):
        raise ValueError("专家历史补算日未被同一时点合规的冻结折覆盖。")
    component = ("knn", "multimodal")
    fields = [*fusion.KEYS, *(f"{name}_{column}" for name in component for column in ("q10", "q50", "q90", "rank"))]
    historic = dates[dates <= pd.Timestamp(latest.end)]
    original = pd.read_parquet(latest.predictions, columns=fields, filters=[
        ("date", ">=", historic[0]), ("date", "<=", historic[-1]),
    ])
    baseline = original[fusion.KEYS].assign(**{f"{name}_score": _decision_component(original, name) for name in component})
    native = pd.DataFrame()
    details = None
    tail = dates[dates > pd.Timestamp(latest.end)]
    if not tail.empty:
        bounded = replace(timeline, sessions=tail, assignment={day: latest for day in tail})
        status = pd.DataFrame(columns=["date", "stock", "market_status", "source"])
        native, _, forecasts, details = expert_tail_replay.generate_tail(inputs, bounded, pd.DataFrame(), status)
        if details["generated_dates"] != tail.strftime("%Y-%m-%d").tolist() or (
            details.get("online_update_rule") != "label_end_strictly_before_signal_date"
        ):
            raise ValueError("专家历史续算交易日或在线近邻标签时点不符。")
        baseline = pd.concat([baseline, forecasts[fusion.KEYS].assign(
            **{f"{name}_score": _decision_component(forecasts, name) for name in component}
        )], ignore_index=True)
    rows = baseline.loc[baseline["stock"].isin(scope)].reset_index(drop=True)
    if not pd.DatetimeIndex(sorted(rows["date"].unique())).equals(dates):
        raise ValueError("历史时点的专家分数缺少锁定池交易日。")
    return rows, native, {
        "fold": latest.fold, "fit_label_end": latest.last_fit_label, "release_id": inputs.identity["release_id"],
        "model_version": inputs.identity["model_version"], "archive_predictions_sha256": _sha(latest.predictions),
        "frozen_prediction_end": latest.end, "extended_inference": details,
    }


def _tail_breadth(days: pd.DatetimeIndex, calendar: pd.DatetimeIndex, roster: pd.DataFrame,
                  hfq: Path) -> tuple[pd.Series, dict]:
    daily = rag_shadow_inputs
    fields = ["date", "stock", *daily.PRICES, "factor_effective_date"]
    previous = calendar[calendar.get_loc(days[0]) - 1]
    archive = daily._ARCHIVE["adjusted"]
    anchor = pd.read_parquet(archive, columns=fields, filters=[("date", "==", previous.date())])
    if anchor.empty:
        raise ValueError(f"{previous:%Y-%m-%d} 缺少计算全市场上涨家数所需的冻结后复权前收。")
    adjusted = pd.read_parquet(hfq, columns=fields)
    combined = pd.concat([anchor, adjusted], ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"], errors="raise")
    combined["factor_effective_date"] = pd.to_datetime(combined["factor_effective_date"], errors="raise")
    combined = combined.loc[combined["date"].isin(days.union([previous]))]
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "market-hfq.parquet"
        _write_table(path, combined)
        _, breadth, _ = daily._market_adjusted(path, roster, calendar)
    if not breadth.loc[days].notna().all():
        raise ValueError("尾段交易日缺少可核验的全市场涨跌家数。")
    return breadth, {"seed": previous.strftime("%Y-%m-%d"), "seed_hfq_sha256": _sha(archive)}


def _rag_queries(panel: pd.DataFrame, sessions: pd.DatetimeIndex, roster: pd.DataFrame,
                 benchmark: pd.DataFrame, revision: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Rebuild causal queries for prices later than the frozen feature panel."""
    daily = rag_shadow_inputs
    days = sessions[sessions > panel["date"].max()]
    if days.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}
    paths = expert_tail_replay._pinned_market_paths(revision)
    raw = expert_tail_replay._read_tail_bars(None, roster, days, raw_path=paths["raw_db"])
    raw["date"] = pd.to_datetime(raw["date"], errors="raise")
    tail, statuses, evidence = expert_tail_replay._tail_features(
        panel, raw, days, benchmark.index, roster, pd.DataFrame(), source_paths=paths,
    )
    if not evidence["reference_verified"] or not evidence["corporate_actions_verified_after_archive"]:
        raise ValueError(f"固定股票池尾段缺少已核验的原价、复权或撮合资料：{evidence['daily_input_coverage']}")
    market_roster = daily.load_universe(paths["roster"], daily._BOARD_POLICY)
    breadth, breadth_proof = _tail_breadth(days, benchmark.index, market_roster, paths["hfq"])
    tail["breadth"] = tail["date"].map(breadth)
    tail["signal_eligible"] = (
        tail["has_trade_price"].eq(True) & tail["trade_open"].gt(0)
        & np.isfinite(tail[[*daily.BASE_FEATURES, *daily.EXTRA_FEATURES]]).all(axis=1)
        & ~tail["industry"].fillna("").isin(["", "unknown"])
        & ~tail["board"].fillna("").isin(["", "unknown"])
    )
    trailing = daily._trailing_features(pd.concat([panel, tail], ignore_index=True), benchmark["close"])
    structured, structure, _ = daily._structure_enrichment(trailing)
    requested = structured.loc[structured["date"].isin(days)]
    queries, index = daily._attach_rag(requested, None)
    return queries, tail, statuses, {"market": evidence, "structure": structure, "index": index,
                                    "breadth": breadth_proof}


def _retrieve(scorer, queries: pd.DataFrame, memory: pd.DataFrame, calendar: pd.DatetimeIndex):
    query = queries.copy()
    query["target"], query["label_end"] = np.nan, pd.NaT
    frame = pd.concat([memory, query], ignore_index=True)
    features, links, metadata = attach_retrieval(frame, calendar=calendar, query_dates=query["date"].unique())
    proof = verify_links(frame, links)
    numeric = links.loc[links["mode"].eq("numeric")].copy()
    if not numeric["neighbor_label_end"].le(pd.Timestamp(rag_shadow.DEVELOPMENT_END)).all():
        raise ValueError("检索样本使用了开发截止日后的结果。")
    scores = pd.concat([rag_shadow_scoring.score_day(scorer, rows, day.strftime("%Y-%m-%d"))
                        for day, rows in features.loc[features["date"].isin(query["date"])].groupby("date")],
                       ignore_index=True)
    return scores.rename(columns={"q50": "rag_score"}), numeric, {**metadata, **proof}


def _verified_market(trade: pd.DataFrame, statuses: pd.DataFrame, sessions: pd.DatetimeIndex,
                     scope: list[str], native: pd.DataFrame) -> pd.DataFrame:
    if not native.empty:
        fields = [*fusion.KEYS, "trade_open", "trade_close"]
        selected = native.loc[native["stock"].isin(scope), fields]
        prices = trade[fields].merge(selected, on=fusion.KEYS, suffixes=("_rag", "_expert"),
                                     validate="one_to_one")
        expected = trade.loc[trade["date"].isin(selected["date"]) & trade["has_trade_price"].eq(True)]
        if len(prices) != len(expected) or any(not np.allclose(
            prices[f"{field}_rag"], prices[f"{field}_expert"], atol=1e-5, rtol=0,
        ) for field in ("trade_open", "trade_close")):
            raise ValueError("补算的 RAG 与专家未使用一致的原价。")
    output = []
    for day in sessions:
        try:
            output.append(live._fallback_market(trade.loc[trade["date"].eq(day)], statuses, scope,
                                                day.strftime("%Y-%m-%d")))
        except ValueError as error:
            raise ValueError(f"{day:%Y-%m-%d} 无法核验锁定股票的原价或非交易状态。") from error
    rows = pd.concat(output, ignore_index=True)
    cols = list(dict.fromkeys([*_EXECUTION_COLUMNS, "market_status", "source"]))
    return rows[[name for name in cols if name in rows]].sort_values(["date", "stock"]).reset_index(drop=True)


def _generate(archive, locked: dict, dates: pd.DatetimeIndex, context):
    date_strings = dates.strftime("%Y-%m-%d").tolist()
    sources = archive.report["input_evidence"]
    path = live._run_dir(sources["market_source"]["run_id"]) / "data_snapshots"
    for name, digest in sources["market_source"]["sha256"].items():
        if _sha(path / name) != digest:
            raise ValueError("冻结市场来源的摘要发生变化。")
    roster = rag_shadow_jobs._roster()
    panel = pd.read_parquet(path / "panel.parquet", filters=[("date", "<=", dates[-1])])
    original_status = pd.read_parquet(path / "market_status.parquet", filters=[
        ("date", ">=", dates[0]), ("date", "<=", dates[-1]),
    ])
    benchmark = pd.read_parquet(path / "benchmark.parquet").set_index("date")
    inputs, timeline = _expert_inputs(locked, date_strings[0], date_strings[-1])
    if not timeline.requested.equals(dates):
        raise ValueError("专家与 D10 的交易日历不同。")
    revision = inputs.identity["local_tail_inputs"]
    paths = expert_tail_replay._pinned_market_paths(revision)
    benchmark = expert_tail_replay.extend_benchmark(None, date_strings[-1], benchmark, source_paths=paths)
    if not np.allclose(benchmark.loc[dates, "close"], timeline.benchmark.loc[dates, "close"], atol=1e-8, rtol=0):
        raise ValueError("专家与 D10 的沪深 300 日线不同。")
    expert, native, expert_proof = _expert_scores(inputs, timeline, locked["scope"])
    queries, tail, statuses, tail_proof = _rag_queries(panel, dates, roster, benchmark, revision)
    relative, _ = rag_shadow_jobs._sources()
    feature_file = relative / "data_snapshots" / "feature-panel.parquet"
    if _sha(feature_file) != sources["rag_feature_panel_sha256"]:
        raise ValueError("冻结 RAG 特征面板摘要发生变化。")
    archive_queries = pd.read_parquet(feature_file, columns=sorted({
        *REQUIRED, *rag_shadow_scoring._NUMERIC, "rag_candidate_anchor", "rag_summary",
    } - {"label_end", "target", *rag_shadow_inputs.NUMERIC_FEATURES}), filters=[
        ("date", ">=", dates[0]), ("date", "<=", dates[-1]),
    ])
    queries = pd.concat([archive_queries, queries], ignore_index=True)
    if not pd.DatetimeIndex(sorted(queries["date"].unique())).equals(dates):
        raise ValueError("缺少连续的历史 RAG 查询。")
    cutoff = pd.Timestamp(rag_shadow.DEVELOPMENT_END)
    memory = pd.read_parquet(feature_file, columns=sorted({*REQUIRED, "rag_candidate_anchor", "rag_summary"}),
                             filters=[("date", "<=", cutoff), ("label_end", "<=", cutoff)])
    candidate = rag_shadow._record(rag_shadow.root_path(), locked["rag_candidate_id"])
    scorer = rag_shadow_jobs._scorer(candidate)
    calendar = benchmark.index[benchmark.index <= dates[-1]]
    rag, links, retrieval = _retrieve(scorer, queries, memory, calendar)

    trade = pd.concat([panel.loc[panel["date"].isin(dates)], tail], ignore_index=True)
    market = _verified_market(trade, pd.concat([original_status, statuses], ignore_index=True),
                              dates, locked["scope"], native)
    expected = pd.MultiIndex.from_frame(market[fusion.KEYS])
    elig = queries.set_index(fusion.KEYS)["signal_eligible"].reindex(expected).eq(True)
    market["signal_eligible"] = elig.to_numpy()
    closes = benchmark["close"].loc[[pd.Timestamp(archive.metadata["end"]), *dates]]
    returns = closes.pct_change().iloc[1:]
    data = FrozenInputs(market, dates, returns, market[[*fusion.KEYS, "market_status", "source"]], roster, {})
    scores = fusion.build_scores(data, expert, rag)
    if not np.isfinite(closes).all() or not closes.gt(0).all():
        raise ValueError("历史区间缺少沪深 300 收盘价。")
    paired = scores["base_score"].notna() & scores["rag_rank"].notna() & scores["absolute_q50"].notna()
    count = scores.assign(paired=paired).groupby("date").agg(expert_rows=("base_score", "count"),
                                                           paired_rows=("paired", "sum"))
    daily_rag = rag.groupby("date").size().reindex(dates, fill_value=0)
    blocked = count.index[count["expert_rows"].lt(fusion.PORTFOLIO.top_n) | daily_rag.eq(0)]
    if not blocked.empty:
        raise ValueError("以下交易日缺少可核验的专家评分或 RAG 查询：" + "、".join(blocked.strftime("%Y-%m-%d")))
    _, _, daily = fusion.decision_scores(scores, dates, archive.metadata["policy_id"])
    count["decision"] = daily["decision"]
    count["mode"] = np.where(daily["decision"].eq("base"), "degraded_68_32", "fusion")
    if expert_tail_replay.input_revision() != revision:
        raise ValueError("核验期间行情版本发生变化。")
    benchmark_output = pd.DataFrame({"date": dates, "close": closes.loc[dates].to_numpy(),
                                     "daily_return": returns.to_numpy()})
    context.write_metadata({"expert": expert_proof, "rag": {"candidate": candidate["manifest_sha256"],
                           "last_fit_label": scorer.last_label_end, "retrieval": retrieval},
                            "market": tail_proof, "cutoff": rag_shadow.DEVELOPMENT_END})
    provenance = {
        "reconstruction": "historical_as_of_replay", "independent_forward": False,
        "producer_sha256": _sha(Path(__file__)),
        "expert": expert_proof, "daily_coverage": {day: count.loc[pd.Timestamp(day)].to_dict() for day in date_strings},
        "rag": {"candidate_sha256": candidate["manifest_sha256"], "last_fit_label": scorer.last_label_end,
                "mature_label_cutoff": rag_shadow.DEVELOPMENT_END, "retrieval": retrieval},
        "market": tail_proof, "local_tail_inputs": revision,
    }
    return {"market.parquet": market, "scores.parquet": scores[d10_replay_tail.SCORE_FIELDS],
            "benchmark.parquet": benchmark_output, "near-neighbor-audit.parquet": links}, provenance


def build(model_id: str, end: str) -> dict:
    """Publish a verified historical prefix atomically and independently of forward capture."""
    archive = production_backtest._pinned(model_id, None)
    locked = live._lock_record(live.root_path())
    last = rag_shadow._day(end)
    cutoff = archive.metadata["end"]
    if (archive.full or archive.metadata["policy_id"] != "D10" or locked["winner"] != "D10"
            or locked["development_run_id"] != archive.metadata["run_id"] or locked["development_cutoff"] != cutoff
            or locked["scope"] != sorted(archive.report["scope"])
            or not cutoff < last < locked["first_session"]):
        raise ValueError("历史补算只接受锁定 D10 模型及其前瞻首日之前的缺口。")
    calendar = trading_sessions()
    dates = calendar[(calendar > pd.Timestamp(cutoff)) & (calendar <= pd.Timestamp(last))]
    date_strings = dates.strftime("%Y-%m-%d").tolist()
    if not date_strings or date_strings[-1] != last:
        raise ValueError("历史补算结束日须是有效交易日。")
    destination = d10_replay_tail.history_folder(archive)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with _lock(destination.with_suffix(".lock")):
        if destination.exists():
            record = d10_replay_tail._history(archive)
            if record is None or record["sessions"] != date_strings:
                raise ValueError("已存在不同区间的历史补算包。")
            return record
        context = create_run_context(task="d10-historical-backfill", as_of_date=last,
                                     config={"model_id": model_id, "sessions": date_strings},
                                     data_version=stable_hash(archive.report["input_evidence"]))
        tables, provenance = _generate(archive, locked, dates, context)
        with TemporaryDirectory(dir=destination.parent) as temporary:
            stage = Path(temporary) / "bundle"
            stage.mkdir()
            for name, table in tables.items():
                _write_table(stage / name, table)
            record = live._with_hash({
                "schema": d10_replay_tail.HISTORY_SCHEMA, "model_id": model_id, "run_id": context.run_id,
                "study_run_id": archive.metadata["run_id"], "study_report": stable_hash(archive.report),
                "sessions": date_strings, "source": provenance,
                "files": {name: _sha(stage / name) for name in sorted(d10_replay_tail.HISTORY_FILES)},
                "near_neighbor_audit_sha256": _sha(stage / "near-neighbor-audit.parquet"),
            })
            write_json(stage / "manifest.json", record)
            write_json(context.subdir("reports") / "d10-historical-backfill.json", record)
            stage.rename(destination)
            return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    record = build(args.model_id, args.end)
    print(f"{record['run_id']}: {len(record['sessions'])} trading days, SHA-256 {record['sha256']}")


if __name__ == "__main__":
    main()
