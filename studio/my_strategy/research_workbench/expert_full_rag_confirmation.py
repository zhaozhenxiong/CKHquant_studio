"""Collect daily full-pool score tapes and confirm one frozen candidate."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant import execution
from my_strategy.latent_quant.runner import COSTS, _verify_ledger

from . import (
    expert_full_rag_evidence, expert_full_rag_panel as panel, expert_full_rag_study as study,
    expert_replay, expert_tail_replay, latent_api, rag_expert_fusion_live as clock, rag_shadow_jobs,
)
from .data_update import trading_sessions
from .evidence_build import _lock
from .runner import _write_table, write_json
from . import expert_decision_evidence, expert_promotion_policy as policy
from .expert_lifecycle_checks import RISK_SCHEMA, portfolio_policy, risk_constraints


SCHEMA = "khquant_expert_full_rag_confirmation_v1"
OBSERVATION = "khquant_expert_full_rag_observation_v1"
REPORT = "reports/expert_full_rag_confirmation.json"
FOLD = "confirmation"
ARMS = {"baseline": "incumbent", "selected": "selected"}
TABLES = ("daily", "orders", "trades", "positions")
TAPE_FILES = ("market", "status", "roster", "benchmark", "rag", *ARMS)
KEYS = panel.KEYS
SHA = expert_replay._sha


def _round(round_id: str) -> dict:
    from my_strategy.model_registry.expert_full_rag_release import paired_weight_valid
    from . import expert_full_rag_round

    record = expert_full_rag_round.load(round_id)
    stamp = clock._timestamp(record["frozen_at"])
    first = expert_replay._day(record["first_session"])
    count = record["confirmation_sessions"]
    if (first <= stamp.date().isoformat() or type(count) is not int or count < 2
            or not paired_weight_valid(record["selected"], record.get("selection_policy"))
            or record["selected"]["max_fit_end"] >= first):
        raise ValueError("融合候选没有在首个前瞻交易日前锁定有效的训练与确认口径。")
    return record


def _inputs(model: dict, first: str, last: str):
    source = model["source_run_id"]
    root, _, _, scope = panel.source_scope(source)
    if model.get("mode") and model["mode"] != scope["mode"]:
        raise ValueError("冻结专家与确认模式不一致。")
    if ((model.get("source_sha256") and model["source_sha256"] != scope["source_sha256"])
            or (model.get("source_config_sha256") and model["source_config_sha256"] !=
                SHA(expert_replay._file(root, "config/study.json")))):
        raise ValueError("封存专家报告或配置摘要在确认前发生变化。")
    # Only the pinned source used by the recorded policy is read. No resolver
    # can substitute a newer champion while a confirmation is in progress.
    if model.get("kind") in ("expert_hybrid_tuned_fallback", "expert_hybrid_fallback"):
        from .expert_full_rag_historical_inputs import _release
        release = _release(root, model)
    else:
        release = {"status": "candidate", "release_id": source, "source_run_id": source, "arm": study.ARM}
    spec = {"symbol": "600000.SH", "start": first, "end": last, "release": release, "diagnostic": True,
            "arm": study.ARM, "source_run_id": source, "release_id": release["release_id"], "cost": "normal"}
    inputs = expert_replay._inputs(spec)
    if not inputs.versions:
        raise ValueError("专家来源缺少可验证的冻结折。")
    latest = inputs.versions[-1]
    if ((model.get("predictions_sha256") and model["predictions_sha256"] != SHA(latest.predictions))
            or (model.get("hybrid_sha256") and model["hybrid_sha256"] !=
                SHA(expert_replay._file(latest.path, f"models/{latest.fold}/hybrid.json")))):
        raise ValueError("封存专家的预测或校准模型摘要已变化。")
    wanted = model.get("max_fit_end")
    if wanted is not None and latest.last_fit_label != wanted:
        raise ValueError("确认时的专家拟合截止日与封存选择不同。")
    if latest.last_fit_label >= first or first <= latest.end:
        raise ValueError("确认区间须晚于最后封存模型的评价与拟合时点。")
    return inputs, scope["scope"]


def _forecast(inputs, sessions: pd.DatetimeIndex):
    timeline = expert_replay._timeline(inputs)
    if not timeline.requested.equals(sessions):
        raise ValueError("实际行情日与封存确认区间不一致。")
    timeline = replace(timeline, sessions=sessions, assignment={day: timeline.assignment[day] for day in sessions})
    statuses = pd.DataFrame(columns=[*KEYS, "market_status", "source"])
    history, statuses, predictions, proof = expert_tail_replay.generate_tail(
        inputs, timeline, pd.DataFrame(), statuses, include_history=True,
    )
    if (proof.get("generated_dates") != sessions.strftime("%Y-%m-%d").tolist()
            or proof.get("online_update_rule") != "label_end_strictly_before_signal_date"):
        raise ValueError("专家推理缺少逐日标签可用时点证据。")
    daily = proof.get("daily_input_coverage", {})
    if (not proof.get("reference_verified") or any(
        not daily.get(day, {}).get("hfq_and_klc_verified") for day in sessions.strftime("%Y-%m-%d")
    )):
        raise ValueError("确认区间的可执行行情覆盖未通过。")
    return timeline, history, statuses, predictions, proof


def _read_tape(record: dict, sessions: pd.DatetimeIndex) -> tuple[dict[str, pd.DataFrame], dict]:
    revision = expert_tail_replay.input_revision()
    first, last = sessions[[0, -1]].strftime("%Y-%m-%d")
    from . import expert_full_rag_round

    receipt = expert_full_rag_round.selected_source(record)
    selected, scope = _inputs(receipt, first, last)
    incumbent, incumbent_scope = _inputs(record["incumbent"], first, last)
    if (scope != incumbent_scope or selected.cost_model != incumbent.cost_model
            or selected.config["initial_cash"] != incumbent.config["initial_cash"]
            or (record.get("expense_model") is not None and record["expense_model"] != asdict(selected.cost_model))
            or (record.get("initial_cash") is not None and record["initial_cash"] != selected.config["initial_cash"])
            or (record.get("execution_evidence") is not None and
                record["execution_evidence"] != execution.execution_evidence_identity())):
        raise ValueError("冻结候选和现任模型缺少共同股池、原价、资金或费用证据。")
    timeline, history, statuses, candidate, selected_proof = _forecast(selected, sessions)
    if (record["selected"]["source_run_id"] == record["incumbent"]["source_run_id"]):
        baseline, base_proof = candidate, selected_proof
        other_history = history
    else:
        other, other_history, other_statuses, baseline, base_proof = _forecast(incumbent, sessions)
        if (not timeline.benchmark.loc[sessions].astype(float).equals(other.benchmark.loc[sessions].astype(float))
                or not statuses.equals(other_statuses)):
            raise ValueError("模型行情状态或基准日期不一致。")
        priced = [name for name in execution._EXECUTION_COLUMNS if name in history]
        quotes = history.loc[history["date"].isin(sessions), priced].reset_index(drop=True)
        other_quotes = other_history.loc[other_history["date"].isin(sessions), priced].reset_index(drop=True)
        pd.testing.assert_frame_equal(quotes, other_quotes)
        del other_quotes, quotes
    # Identical source IDs can still mean different multimodal models on the two arms.
    if expert_full_rag_round.rotation_options(receipt):
        from . import v2_rotation_expert
        tree = receipt["rotation_expert"]
        candidate = v2_rotation_expert.apply(selected, history, candidate, sessions, tree)
        selected_proof = {**selected_proof, "rotation_expert_sha256": tree["sha256"]}
    if expert_full_rag_round.rotation_options(record["incumbent"]):
        from . import v2_rotation_expert
        tree = record["incumbent"]["rotation_expert"]
        baseline = v2_rotation_expert.apply(incumbent, other_history, baseline, sessions, tree)
        base_proof = {**base_proof, "rotation_expert_sha256": tree["sha256"]}
    del other_history
    roster = expert_replay._roster(selected)
    if (not roster.index.equals(expert_replay._roster(incumbent).index)
            or scope != record.get("scope", scope)
            or len(roster) != record.get("scope_count", len(roster))
            or stable_hash(sorted(roster.index)) != record.get("universe_sha256", stable_hash(sorted(roster.index)))):
        raise ValueError("确认账户的冻结股票池不同。")
    keys = history.loc[history["date"].isin(sessions) & history["signal_eligible"].eq(True), KEYS]
    rag, rag_proof = expert_full_rag_evidence.score(
        history, timeline.benchmark.index, timeline.benchmark, query_keys=keys,
    )
    paired = rag.loc[rag["rag_q50"].notna()]
    if (rag_proof["index_latest_date"] < last or rag_proof["label_maturity_policy"] !=
            "neighbor_label_end_strictly_before_query_session"
            or not paired["rag_latest_label_end"].lt(paired["date"]).all()
            or not rag.groupby("date")["rag_q50"].count().gt(0).reindex(sessions, fill_value=False).all()
            or panel.index_revision() != rag_proof["index_revision"]):
        raise ValueError("全池 RAG 确认缺少当日索引或严格早于信号日的成熟近邻。")
    if expert_tail_replay.input_revision() != revision:
        raise ValueError("确认期间行情、复权或成交证据发生变化。")
    market = history.loc[history["date"].isin(sessions),
                         [key for key in execution._EXECUTION_COLUMNS if key in history]].copy()
    if not market["stock"].isin(roster.index).all():
        raise ValueError("成交面板超出冻结股票池。")
    extra = [*KEYS, "knn_rank", "multimodal_rank"]
    files = {"market": market, "status": statuses, "roster": roster.reset_index(),
             "benchmark": timeline.benchmark.loc[sessions].rename_axis("date").reset_index(),
             "rag": rag, "baseline": baseline[extra], "selected": candidate[extra]}
    proof = {"scope": scope, "scope_count": len(roster), "roster_sha256": stable_hash(sorted(roster.index)),
             "initial_cash": float(selected.config["initial_cash"]), "expense_model": asdict(selected.cost_model),
             "input_revision": revision, "rag": rag_proof,
             "expert_datasets": {"selected": selected.identity["datasets"], "baseline": incumbent.identity["datasets"]},
             "experts": {"baseline": base_proof, "selected": selected_proof}}
    return files, proof


def _archive(root: Path, run_id: str, record: dict, dates: list[str], tables: dict,
             observations: list[dict], proof: dict, *, mode: str) -> dict:
    from .expert_full_rag_round import rotation_options
    sessions = pd.DatetimeIndex(pd.to_datetime(dates))
    benchmark = tables["benchmark"].set_index("date")["daily_return"]
    roster = tables["roster"].set_index("stock")
    market = tables["market"].reset_index(drop=True)
    status = tables["status"]
    if (not roster.index.is_unique or not pd.DatetimeIndex(benchmark.index).equals(sessions)
            or not market["stock"].isin(roster.index).all() or market.duplicated(KEYS).any()
            or status.duplicated(KEYS).any() or not np.isfinite(benchmark).all()):
        raise ValueError("确认行情、股池或基准无法对账。")
    evidence = execution.load_market_evidence()
    reports, artifact_files = {}, []
    upgraded = mode == "prospective" and "selection_policy" in record
    costs = COSTS | {"stress": record["selection_policy"]["gates"]["stress_multiplier"]} if upgraded else COSTS
    for arm, field in ARMS.items():
        params = record[field]["params"]
        fixed_portfolio = record[field].get("portfolio")
        strategy = (execution.Strategy(**fixed_portfolio) if fixed_portfolio is not None
                    else replace(study.BASE_PORTFOLIO, **{key: params[key] for key in study.PARAMS}))
        scores = market[KEYS].join(
            tables[arm].set_index(KEYS)[["knn_rank", "multimodal_rank"]], on=KEYS, validate="one_to_one",
        )
        scores = panel.blend(scores, tables["rag"], knn_weight_pct=params["knn_weight_pct"],
                             rag_weight_pct=params["rag_weight_pct"], fixed_expert_mix=True)
        if not scores.notna().groupby(market["date"]).any().reindex(sessions, fill_value=False).all():
            raise ValueError("确认账户缺少有效专家评分的交易日。")
        reports[arm] = {}
        for cost, multiplier in costs.items():
            output = execution.simulate(market, scores, sessions, benchmark, run_id=run_id, strategy=strategy,
                                        initial_cash=proof["initial_cash"], cost_multiplier=multiplier,
                                        base_cost_model=execution.StudyCostModel(**proof["expense_model"]),
                                        market_status=status, roster=roster, market_evidence=evidence,
                                        **rotation_options(record[field]))
            checks = _verify_ledger(output, sessions, initial_cash=proof["initial_cash"])
            result = {key: output["metrics"][key] for key in
                      ("total_return", "benchmark_return", "max_drawdown", "mean_daily_turnover")}
            if upgraded:
                result.update(policy.ledger_metrics(output["daily"]))
            reports[arm][cost] = {**result, "sessions": len(dates), "trade_rows": len(output["trades"]),
                                  "verification": checks, "risk_verification": risk_constraints(output, strategy)}
            for table in (*TABLES, *expert_decision_evidence.TABLES):
                relative = f"backtests/{FOLD}/{arm}/{cost}/{table}.parquet"
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                _write_table(target, output[table])
                artifact_files.append({"path": relative, "sha256": SHA(target)})
    report = {"schema": SCHEMA, "mode": mode, "run_id": run_id, "round_id": record["run_id"],
              "frozen_selection_sha256": record["selection_sha256"], "candidate": record["selected"],
              "incumbent": record["incumbent"], "locked_at": record["frozen_at"],
              "dates": dates, "start": dates[0], "end": dates[-1], "sessions": len(dates),
              "scope": proof["scope"], "scope_count": len(roster), "roster_sha256": proof["roster_sha256"],
              "initial_cash": proof["initial_cash"], "expense_model": proof["expense_model"], "costs": costs,
              **({"selection_policy": record["selection_policy"]} if upgraded else {}),
              "observations": observations, "artifacts": artifact_files,
              "decision_evidence_schema": RISK_SCHEMA, **reports}
    if "segments" in proof:
        _verify_segments(dates, proof["segments"])
        report["segments"] = proof["segments"]
    write_json(root / REPORT, report)
    return report


def _expected(record: dict) -> list[str]:
    calendar = trading_sessions()
    days = calendar[calendar >= pd.Timestamp(record["first_session"])][:record["confirmation_sessions"]]
    return days.strftime("%Y-%m-%d").tolist()


def calendar_warning(record: dict) -> str:
    """Report uncovered dates separately from actual observations."""
    if not record.get("first_session") or not record.get("confirmation_sessions"):
        return ""
    try:
        missing = record["confirmation_sessions"] - len(_expected(record))
    except (OSError, ValueError) as error:
        return f"确认日历暂不可用，请检查数据源（{type(error).__name__}）。"
    return f"确认日历还缺 {missing} 个交易日，等待交易所公告续期。" if missing > 0 else ""


def _observations(root: Path, record: dict, expected: list[str]) -> list[dict]:
    rows = []
    folders = sorted(p for p in (root / "confirmation-observations").glob("????-??-??") if p.is_dir())
    if [folder.name for folder in folders] != expected[:len(folders)]:
        raise ValueError("收盘观察缺少连续的真实交易日。")
    for folder in folders:
        item = clock._checked(folder / "manifest.json", OBSERVATION)
        stamp = clock._timestamp(item["observed_at"])
        if (item["session"] != folder.name or stamp.date().isoformat() != folder.name or stamp.hour < 15
                or stamp <= clock._timestamp(record["frozen_at"])
                or clock._timestamp(item["market_update"]["finished_at"]) > stamp
                or clock._timestamp(item["market_update"]["finished_at"]).date() != stamp.date()
                or item["frozen_selection_sha256"] != record["selection_sha256"]
                or ("selection_policy" in record and item.get("implementation") != record["selection_policy"]["implementation"])
                or item["previous_sha256"] != (rows[-1]["sha256"] if rows else None)
                or set(item["files"]) != set(TAPE_FILES)
                or any(SHA(folder / f"{name}.parquet") != digest for name, digest in item["files"].items())):
            raise ValueError("收盘观察的日期、模型或文件校验失败。")
        rows.append(item)
    return rows


def _combine(root: Path, rows: list[dict]) -> dict:
    source = root / "confirmation-observations"
    tables = {}
    for name in TAPE_FILES:
        frames = [pd.read_parquet(source / row["session"] / f"{name}.parquet") for row in rows]
        if name == "roster":
            for other in frames[1:]:
                pd.testing.assert_frame_equal(frames[0], other)
            tables[name] = frames[0]
        else:
            tables[name] = pd.concat(frames, ignore_index=True)
    return tables


def _state(record: dict, rows: list[dict], status: str, reason: str = "") -> dict:
    expected = _expected(record)
    next_session = expected[len(rows)] if len(rows) < len(expected) else None
    return {"status": status, "round_id": record["run_id"], "first_session": record["first_session"],
            "calendar_warning": calendar_warning(record),
            "confirmation_sessions": record["confirmation_sessions"], "observed_sessions": len(rows),
            "through": rows[-1]["session"] if rows else None, "next_session": next_session, "reason": reason}


def _progress(round_id: str, target: str, update: dict | None) -> dict:
    root = latent_api._run_folder(round_id)
    with _lock(root / "confirmation.lock"):
        record = _round(round_id)
        expected = _expected(record)
        rows = _observations(root, record, expected)
        if (root / REPORT).is_file():
            return _state(record, rows, "completed") | {"report": verified_report(round_id)}
        if "selection_policy" in record and record["selection_policy"] != policy.freeze():
            return _state(record, rows, "blocked", "专家推理、融合或撮合规则已变化，须重新封存候选。") | {"policy_changed": True}
        if len(rows) < len(expected):
            next_day = expected[len(rows)]
            now = clock._now()
            today = now.date().isoformat()
            if today > next_day:
                return (_state(record, rows, "blocked", f"{next_day} 无同日收盘快照，确认不能回填。")
                        | {"missed_session": next_day})
            if today < next_day or target != next_day or now.hour < 15:
                return _state(record, rows, "collecting" if rows else "waiting", f"等待 {next_day} 收盘。")
            official = update or rag_shadow_jobs._verified_update(target)
            receipt = clock._validated_market_update(official, target, now)
            receipt["sha256"] = stable_hash(official)
            tables, proof = _read_tape(record, pd.DatetimeIndex([pd.Timestamp(target)]))
            if rows and any(proof[key] != rows[0]["source"][key] for key in
                            ("scope", "scope_count", "roster_sha256", "initial_cash", "expense_model")):
                raise ValueError("收盘快照的共同股池、初始资金或费率在确认期间发生变化。")
            if "selection_policy" in record and record["selection_policy"] != policy.freeze():
                return _state(record, rows, "blocked", "同日采集期间计算规则变化，须重新封存。") | {"policy_changed": True}
            observed = clock._now()
            if observed.date().isoformat() != target:
                raise ValueError("快照完成时已跨日，不能标为同日收盘观察。")
            destination = root / "confirmation-observations" / target
            destination.parent.mkdir(exist_ok=True)
            with TemporaryDirectory(dir=destination.parent) as temporary:
                stage = Path(temporary) / "capture"
                stage.mkdir()
                for name, frame in tables.items():
                    _write_table(stage / f"{name}.parquet", frame)
                item = clock._with_hash({
                    **({"implementation": record["selection_policy"]["implementation"]} if "selection_policy" in record else {}),
                    "schema": OBSERVATION, "session": target, "observed_at": observed.isoformat(timespec="seconds"),
                    "frozen_selection_sha256": record["selection_sha256"],
                    "previous_sha256": rows[-1]["sha256"] if rows else None,
                    "market_update": receipt, "source": proof,
                    "files": {name: SHA(stage / f"{name}.parquet") for name in TAPE_FILES},
                })
                write_json(stage / "manifest.json", item)
                stage.rename(destination)
            rows.append(item)
        if len(rows) != record["confirmation_sessions"]:
            reason = "等待补充后续已核验交易日历。" if len(rows) == len(expected) else ""
            return _state(record, rows, "collecting" if rows else "waiting", reason)
        report = _archive(root, round_id, record, expected, _combine(root, rows), rows, rows[0]["source"], mode="prospective")
        return _state(record, rows, "completed") | {"report": report}


def advance(round_id: str, target_day: str, *, market_update: dict | None = None) -> dict:
    """Capture exactly the next real session after this round was frozen."""
    return _progress(round_id, expert_replay._day(target_day), market_update)


def verified_report(round_id: str) -> dict:
    """Recheck a prospective result and all of its input and ledger fingerprints."""
    root = latent_api._run_folder(round_id)
    record = _round(round_id)
    data = latent_api._read(expert_replay._file(root, REPORT))
    dates = data["dates"]
    frozen_days = pd.DatetimeIndex(dates)
    if (not dates or dates[0] != record["first_session"] or frozen_days.hasnans
            or not frozen_days.is_unique or not frozen_days.is_monotonic_increasing):
        raise ValueError("确认报告的封存日期无效。")
    rows = _observations(root, record, dates)
    if len(rows) != len(dates) or len(dates) != record["confirmation_sessions"]:
        raise ValueError("确认报告缺少完整的同日收盘观察。")
    expected = {"schema": SCHEMA, "mode": "prospective", "run_id": round_id, "round_id": round_id,
                "dates": dates, "start": dates[0], "end": dates[-1], "sessions": record["confirmation_sessions"],
                "candidate": record["selected"], "incumbent": record["incumbent"], "locked_at": record["frozen_at"],
                "frozen_selection_sha256": record["selection_sha256"], "observations": rows, "costs": COSTS}
    if "selection_policy" in record:
        expected["selection_policy"] = record["selection_policy"]
        expected["costs"] = COSTS | {"stress": record["selection_policy"]["gates"]["stress_multiplier"]}
    if data.get("selection_policy") != record.get("selection_policy") or any(data.get(key) != value for key, value in expected.items()):
        raise ValueError("模型、确认日期或当日原始收盘观察与报告不一致。")
    for key in ("scope", "scope_count", "roster_sha256", "initial_cash", "expense_model"):
        if any(data[key] != row["source"][key] for row in rows):
            raise ValueError("确认报告的股池和成本与每日观察不一致。")
    _verify_report_ledgers(root, data)
    return data


def _verify_report_ledgers(root: Path, data: dict) -> None:
    dates = data["dates"]
    recorded_tables = (*TABLES, *expert_decision_evidence.TABLES) if data.get("decision_evidence_schema") == RISK_SCHEMA else TABLES
    required = {f"backtests/{FOLD}/{arm}/{cost}/{table}.parquet"
                for arm in ARMS for cost in data["costs"] for table in recorded_tables}
    files = data["artifacts"]
    if len(files) != len(required) or {row["path"] for row in files} != required:
        raise ValueError("确认报告缺少可核验的两路完整账本。")
    for row in files:
        if SHA(expert_replay._file(root, row["path"])) != row["sha256"]:
            raise ValueError("确认账本的 SHA-256 与报告不一致。")
    sessions = pd.DatetimeIndex(dates)
    common_benchmark = None
    for arm in ARMS:
        for cost in data["costs"]:
            ledger = {key: pd.read_parquet(root / f"backtests/{FOLD}/{arm}/{cost}/{key}.parquet") for key in recorded_tables}
            metrics = data[arm][cost]
            validated = _verify_ledger(ledger, sessions, initial_cash=data["initial_cash"])
            if data.get("decision_evidence_schema") == RISK_SCHEMA:
                declared = metrics["risk_verification"]
                model = data["incumbent" if arm == "baseline" else "candidate"]
                actual = risk_constraints(ledger, portfolio_policy(model))
                from .expert_full_rag_round import rotation_options
                if options := rotation_options(model):
                    from .v2_rebalance_review import _check_schedule
                    _check_schedule(ledger, model["portfolio"], options, sessions)
                if declared != actual:
                    # Before detachments had a separate summary, every holding counted as a slot.
                    legacy = {key: value for key, value in actual.items() if key != "detached_positions"}
                    positions = ledger["positions"].loc[lambda rows: rows["shares"].gt(0)]
                    legacy_over_cap = positions.groupby("date")["stock"].nunique().gt(actual["constraints"]["top_n"]).any()
                    if declared != legacy or legacy_over_cap:
                        raise ValueError("确认报告的组合约束证据无法从真实账本复验。")
            daily = ledger["daily"]
            if "selection_policy" in data and any(metrics.get(key) != value for key, value in policy.ledger_metrics(daily).items()):
                raise ValueError("确认期回撤、换手、风险比或分段收益无法由账本复验。")
            growth = float(daily["equity"].iloc[-1]) / data["initial_cash"] - 1
            benchmark = daily["benchmark"]
            if common_benchmark is None:
                common_benchmark = benchmark
            elif not common_benchmark.equals(benchmark):
                raise ValueError("确认账户使用的基准收益不一致。")
            if (metrics["trade_rows"] != len(ledger["trades"]) or metrics["verification"] != validated
                    or metrics["sessions"] != len(dates)
                    or not np.isclose(metrics["total_return"], growth, atol=1e-10, rtol=0)):
                raise ValueError("确认报告的净收益无法从已校验成交账本复算。")


def rehearsal_ids() -> list[str]:
    """Find completed retrospective output folders in descending run order."""
    reports = latent_api.RUNS.glob(f"*-expert-full-rag-confirmation-rehears*/{REPORT}")
    return [path.parents[1].name for path in sorted(reports, reverse=True)]


def _verify_segments(dates: list[str], segments: list[dict]) -> None:
    allowed = {"archived_oof", "reconstructed_history", "frozen_rehearsal"}
    consumed = 0
    for segment in segments:
        count = segment["sessions"]
        covered = dates[consumed:consumed + count] if type(count) is int and count > 0 else []
        if (segment["kind"] not in allowed or not covered or len(covered) != count
                or segment["start"] != covered[0] or segment["end"] != covered[-1]):
            raise ValueError("历史复验来源的分段与交易日历不一致。")
        consumed += count
    if consumed != len(dates):
        raise ValueError("历史复验来源没有覆盖所有实际交易日。")


def verified_rehearsal(run_id: str) -> dict:
    """Verify a historical replay without treating it as a promotion report."""
    root = latent_api._run_folder(run_id)
    data = latent_api._read(expert_replay._file(root, REPORT))
    if (data.get("schema") != SCHEMA or data.get("mode") != "historical_rehearsal"
            or data.get("run_id") != run_id):
        raise ValueError("此运行缺少全量 RAG 历史复验报告。")
    record = _round(data["round_id"])
    dates = data["dates"]
    first, last = (expert_replay._day(data[key]) for key in ("start", "end"))
    # These sessions are part of the immutable report and metadata. New
    # publications validate the current official calendar before archiving.
    actual = pd.DatetimeIndex(dates)
    config = {"round_id": record["run_id"], "dates": dates}
    run = latent_api._read(expert_replay._file(root, "metadata.json"))
    if (len(dates) < 2 or [dates[0], dates[-1]] != [first, last]
            or actual.hasnans or not actual.is_unique or not actual.is_monotonic_increasing
            or dates != actual.strftime("%Y-%m-%d").tolist()
            or last >= clock._timestamp(record["frozen_at"]).date().isoformat()
            or data["sessions"] != len(dates) or data["costs"] != COSTS
            or data["candidate"] != record["selected"] or data["incumbent"] != record["incumbent"]
            or data["locked_at"] != record["frozen_at"]
            or data["frozen_selection_sha256"] != record["selection_sha256"]
            or run.get("task") != "expert-full-rag-confirmation-rehearsal" or run.get("run_id") != run_id
            or run.get("as_of_date") != last or run.get("config") != config
            or run.get("config_hash") != stable_hash(config) or run.get("data_version") != record["selection_sha256"]):
        raise ValueError("历史复验的冻结选择、交易日或运行证据不一致。")
    observations = data["observations"]
    if len(observations) != 1:
        raise ValueError("历史复验缺少同池行情和评分证据。")
    source = observations[0]
    if source.get("replay_origin") == "archived_oof_without_post_fit_anchor":
        from . import expert_full_rag_round

        if (run.get("sources") != source or source.get("source_receipt") != expert_full_rag_round.selected_source(record)
                or "tail_rehearsal" in source or not source.get("forecast_history") or not source.get("rag_history")):
            raise ValueError("历史 OOF 复验缺少同版本专家、评分与运行来源绑定。")
    if any(data[key] != source[key] for key in
           ("scope", "scope_count", "roster_sha256", "initial_cash", "expense_model")):
        raise ValueError("历史复验股池或成本与保存的输入不一致。")
    if data.get("segments") != source.get("segments"):
        raise ValueError("历史复验的分段来源摘要不一致。")
    if "segments" in data:
        _verify_segments(dates, data["segments"])
    hashes = source["historical_tape_sha256"]
    if set(hashes) != set(TAPE_FILES) or any(
        SHA(expert_replay._file(root, f"data_snapshots/{name}.parquet")) != digest
        for name, digest in hashes.items()
    ):
        raise ValueError("历史复验行情或评分文件摘要不一致。")
    _verify_report_ledgers(root, data)
    return data


def load_historical_tape(run_id: str) -> tuple[dict[str, pd.DataFrame], dict]:
    """Load the scoring and market tables bound to one historical run."""
    report = verified_rehearsal(run_id)
    root = latent_api._run_folder(run_id)
    tables = {name: pd.read_parquet(expert_replay._file(root, f"data_snapshots/{name}.parquet"))
              for name in TAPE_FILES}
    return tables, report


def rehearse(round_id: str, start: str, end: str) -> dict:
    """Use historical evidence for engineering verification without a promotion claim."""
    record = _round(round_id)
    first, last = expert_replay._day(start), expert_replay._day(end)
    calendar = trading_sessions()
    sessions = calendar[(calendar >= pd.Timestamp(first)) & (calendar <= pd.Timestamp(last))]
    dates = sessions.strftime("%Y-%m-%d").tolist()
    if (len(dates) < 2 or dates[0] != first or dates[-1] != last
            or last >= clock._timestamp(record["frozen_at"]).date().isoformat()):
        raise ValueError("工程回放只接受锁定日前已有证据的连续历史交易日。")
    context = create_run_context(task="expert-full-rag-confirmation-rehearsal", as_of_date=last,
                                 config={"round_id": round_id, "dates": dates},
                                 data_version=record["selection_sha256"])
    tables, proof = _read_tape(record, sessions)
    path = context.subdir("data_snapshots")
    hashes = {}
    for name, frame in tables.items():
        target = path / f"{name}.parquet"
        _write_table(target, frame)
        hashes[name] = SHA(target)
    observed = {**proof, "historical_tape_sha256": hashes}
    return _archive(context.run_dir(), context.run_id, record, dates, tables, [observed], proof, mode="historical_rehearsal")


if __name__ == "__main__":
    import argparse
    import json

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--round-id", required=True)
    cli.add_argument("--rehearse-start", required=True)
    cli.add_argument("--rehearse-end", required=True)
    args = cli.parse_args()
    report = rehearse(args.round_id, args.rehearse_start, args.rehearse_end)
    print(json.dumps({"run_id": report["run_id"], "mode": report["mode"], "sessions": report["sessions"],
                      "comparison": {arm: report[arm]["double"]["total_return"] for arm in ARMS}}, ensure_ascii=False))
