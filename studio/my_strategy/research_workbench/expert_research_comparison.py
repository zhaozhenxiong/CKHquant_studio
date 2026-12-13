"""Compare frozen research policies on development sessions, without selecting on holdout."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from math import isclose, prod
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.paths import artifact_run_dir
from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant import execution
from my_strategy.latent_quant.runner import COSTS, _verify_ledger
from my_strategy.model_registry import strategy_lifecycle as lifecycle

from . import expert_decision_evidence as decisions, expert_full_rag_panel as panel
from . import expert_full_rag_study as study, expert_replay, latent_api
from . import expert_lifecycle_checks as checks, full_rag_replay_tail, production_backtest
from .evidence_build import _lock
from .runner import _write_table, write_json


SCHEMA = "khquant_expert_research_comparison_v1"
REPORT = "reports/expert_research_comparison.json"
TABLES = ("daily", "orders", "trades", "positions", *decisions.TABLES)
KEYS = ["date", "stock"]


def _receipt(path: Path) -> dict:
    return {"path": str(path.resolve(strict=True)), "sha256": expert_replay._sha(path)}


def _sorted(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    if frame.duplicated(keys).any() or frame[keys].isna().any().any():
        raise ValueError("研究比较输入含重复或空的股票交易日。")
    return frame.sort_values(keys).reset_index(drop=True)


def _fingerprint(frame: pd.DataFrame) -> str:
    values = pd.util.hash_pandas_object(frame, index=False).values.tobytes()
    return stable_hash({"columns": list(frame), "rows": len(frame), "values": sha256(values).hexdigest()})


def _window(tables: dict, window: dict) -> tuple[dict, pd.DatetimeIndex]:
    first, last = (pd.Timestamp(window[key]) for key in ("start", "end"))
    result = {name: frame.copy() if name == "roster" else frame.loc[frame["date"].between(first, last)].copy()
              for name, frame in tables.items()}
    result["benchmark"] = _sorted(result["benchmark"], ["date"])
    sessions = pd.DatetimeIndex(result["benchmark"]["date"])
    if (len(sessions) < 2 or len(sessions) != window["sessions"] or sessions[0] != first or sessions[-1] != last
            or not np.isfinite(result["benchmark"]["daily_return"]).all()):
        raise ValueError("研究比较缺少完整的冻结开发交易日或基准。")
    for name in ("market", "status", "selected", "rag"):
        result[name] = _sorted(result[name], KEYS)
    result["roster"] = _sorted(result["roster"], ["stock"])
    return result, sessions


def _same_market(canonical: dict, previous: dict) -> dict:
    proof = {}
    for name, keys in (("market", KEYS), ("status", KEYS), ("roster", ["stock"]), ("benchmark", ["date"])):
        # Provenance URLs may be refreshed; every execution/status/listing value
        # is compared exactly, including missing values and the complete keys.
        ignored = {"source", "source_url"} if name in {"status", "roster"} else set()
        left, right = canonical[name], previous[name]
        columns = sorted(set(left) - ignored)
        if set(columns) != set(right) - ignored:
            raise ValueError(f"研究比较的{name}字段不完整。")
        left, right = (_sorted(frame[columns], keys) for frame in (left, right))
        try:
            pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=True, check_freq=False)
        except AssertionError as error:
            raise ValueError(f"研究比较的{name}在开发窗口存在行情、状态、名录或基准差异。") from error
        proof[name] = {"columns": columns, "rows": len(left), "sha256": _fingerprint(left),
                       "ignored_provenance": sorted(ignored)}
    return proof


def _causal_scores(tables: dict, report: dict, sessions: pd.DatetimeIndex) -> None:
    keys = pd.MultiIndex.from_frame(tables["market"][KEYS])
    provided = pd.MultiIndex.from_frame(tables["selected"][KEYS])
    if not keys.equals(provided):
        raise ValueError("研究比较不能删除缺少专家评分的股票日。")
    rag = tables["rag"]
    eligible = pd.MultiIndex.from_frame(tables["market"].loc[tables["market"]["signal_eligible"].eq(True), KEYS])
    if not eligible.equals(pd.MultiIndex.from_frame(rag[KEYS])) or "rag_latest_label_end" not in rag:
        raise ValueError("研究比较缺少完整的同股池 RAG 成熟时点证据。")
    known = rag["rag_q50"].notna()
    maturity = pd.to_datetime(rag.loc[known, "rag_latest_label_end"], errors="raise")
    if maturity.isna().any() or not maturity.lt(rag.loc[known, "date"]).all():
        raise ValueError("研究比较的 RAG 案例尚未成熟。")
    observations = report.get("observations") or []
    history = observations[0].get("forecast_history", {}) if len(observations) == 1 else {}
    windows = (history.get("experts") or {}).get("selected") or []
    covered = set()
    for window in windows:
        days = sessions[(sessions >= window["start"]) & (sessions <= window["end"])]
        if len(days) and pd.Timestamp(window["fit_label_end"]) < days[0]:
            covered.update(days)
    if covered != set(sessions):
        raise ValueError("研究比较缺少逐日绑定的样本外原生专家证据。")


def _policy(archive, manifest: dict) -> tuple[execution.Strategy, dict, dict]:
    from . import expert_full_rag_round as rounds

    candidate = archive.report["candidate"]
    if candidate["source_run_id"] != manifest["source_expert"]["source_run_id"]:
        raise ValueError("研究归档没有绑定研究策略包的源专家。")
    if (manifest.get("candidate_receipt")
            and lifecycle.candidate_identity(manifest["candidate_receipt"]) != lifecycle.candidate_identity(candidate)):
        raise ValueError("研究归档的候选参数与策略包不同。")
    if candidate.get("portfolio") or manifest.get("portfolio"):
        policy = candidate.get("portfolio") or manifest["portfolio"]
        return execution.Strategy(**policy), candidate["params"], {"basis": "sealed_portfolio"}
    # Legacy rounds did not copy the complete candidate policy. Recover only
    # when two frozen receipts agree on every non-searched portfolio setting.
    record = rounds.load(manifest["run_id"])
    source = candidate["source_run_id"]
    _, _, config, _ = panel.source_scope(source)
    baseline = record["incumbent"].get("portfolio") or {}
    native = config.get("portfolio") or {}
    unchanged = set(asdict(execution.Strategy())) - set(study.PARAMS)
    if (not unchanged.issubset(baseline) or not unchanged.issubset(native)
            or any(baseline[key] != native[key] for key in unchanged)):
        raise ValueError("历史研究版本缺少可交叉核验的完整组合规则。")
    policy = {key: native[key] for key in unchanged} | {key: candidate["params"][key] for key in study.PARAMS}
    return execution.Strategy(**policy), candidate["params"], {
        "basis": "legacy_policy_recovered_from_two_sealed_receipts", "source_run_id": source,
        "round_id": record["run_id"], "unchanged_fields": sorted(unchanged),
    }


def _ledger(result: dict, sessions, cash: float, strategy) -> dict:
    verified = _verify_ledger(result, sessions, initial_cash=cash)
    decision = decisions.reconcile(result)
    risk = checks.risk_constraints(result, strategy)
    daily = result["daily"]
    net_return = float(daily["equity"].iloc[-1] / cash - 1)
    if not np.isfinite(net_return):
        raise ValueError("研究比较的账户收益无效。")
    return {"total_return": net_return, "sessions": len(sessions), "verification": verified,
            "decision_verification": decision, "risk_verification": risk}


def _candidate_ledger(record: dict, tables: dict, sessions, period: str) -> tuple[dict, list[dict]]:
    root = latent_api._run_folder(record["run_id"])
    candidate = record["selected"]
    prefix = f"backtests/{period}/candidate-{candidate['entrypoint']}/{record['comparison_cost']}"
    receipts = {row["path"]: row for row in candidate.get("development_artifacts", [])}
    ledger, artifacts = {}, []
    for name in TABLES:
        path = f"{prefix}/{name}.parquet"
        receipt = receipts.get(path)
        if not receipt or _receipt(expert_replay._file(root, path))["sha256"] != receipt["sha256"]:
            raise ValueError("候选开发账本缺失或与冻结摘要不同。")
        ledger[name] = pd.read_parquet(root / path)
        artifacts.append(_receipt(root / path))
    row = _ledger(ledger, sessions, record["initial_cash"], checks.portfolio_policy(candidate))
    if not isclose(row["total_return"], candidate["development_folds"][period]["total_return"], abs_tol=1e-10, rel_tol=0):
        raise ValueError("候选开发收益与真实账本不一致。")
    cost = execution.scaled_study_cost(COSTS[record["comparison_cost"]], execution.StudyCostModel(**record["expense_model"]))
    rates = {"commission_rate": cost.commission, "minimum_commission": cost.min_commission,
             "slippage_rate": cost.slippage, "sell_stamp_tax_rate": cost.stamp_tax, "transfer_fee_rate": cost.transfer_fee}
    if any(key not in ledger["daily"] or not ledger["daily"][key].eq(value).all() for key, value in rates.items()):
        raise ValueError("候选开发账本的实际费用与本轮比较口径不同。")
    benchmark = (1 + tables["benchmark"]["daily_return"]).copy()
    benchmark.iloc[0] = 1.
    if not np.allclose(ledger["daily"]["benchmark"], benchmark.cumprod() * record["initial_cash"], rtol=0, atol=1e-7):
        raise ValueError("候选开发账本的基准与唯一比较行情不同。")
    # Legacy round receipts pin market-evidence files, but not executor code.
    # Reconcile all original tables under today's shared executor before reusing
    # them; source scores and canonical execution quotes must reproduce the fill.
    params = candidate["params"]
    scores = panel.blend(tables["selected"], tables["rag"], knn_weight_pct=params["knn_weight_pct"],
                         rag_weight_pct=params["rag_weight_pct"], fixed_expert_mix=True)
    replayed = execution.simulate(tables["market"], scores, sessions,
        tables["benchmark"].set_index("date")["daily_return"], run_id=record["run_id"],
        strategy=checks.portfolio_policy(candidate), initial_cash=record["initial_cash"],
        cost_multiplier=COSTS[record["comparison_cost"]], base_cost_model=execution.StudyCostModel(**record["expense_model"]),
        market_status=tables["status"], roster=tables["roster"].set_index("stock"), market_evidence=execution.load_market_evidence())
    for name in TABLES:
        try:
            pd.testing.assert_frame_equal(replayed[name].reset_index(drop=True), ledger[name].reset_index(drop=True),
                                          check_dtype=False, check_exact=True, check_freq=False)
        except AssertionError as error:
            raise ValueError(f"候选开发{name}不能由同canonical行情、评分和当前执行器逐数重现。") from error
    row["canonical_replay_reconciled"] = True
    return row, artifacts


def compare(record: dict, package_id: str, incumbent: dict, candidate_backtest: dict, registry=None) -> dict:
    """Seal a paired, independently reset development replay; never read holdout metrics.

    Missing/corrupt legacy evidence raises ValueError; the caller retains the
    research alias and reports comparison_pending for controlled retry.
    """
    from .expert_lifecycle import resolve_package_backtest

    manifest = lifecycle.package(package_id, registry)["manifest"]
    if (manifest.get("run_id") != record["run_id"]
            or lifecycle.candidate_identity(manifest.get("candidate_receipt") or {}) != lifecycle.candidate_identity(record["selected"])):
        raise ValueError("研究比较候选没有绑定本轮不可变策略包。")
    old_metadata = resolve_package_backtest(incumbent["package_id"], registry)
    new_archive, old_archive = (production_backtest._pinned(item["model_id"], registry)
                                for item in (candidate_backtest, old_metadata))
    if any(archive.metadata.get("replay_basis") != "historical_training_replay" for archive in (new_archive, old_archive)):
        raise ValueError("研究比较需要完整的已核历史评分归档。")
    if new_archive.report["candidate"] != record["selected"]:
        raise ValueError("新回放没有绑定本轮封存候选。")
    canonical, previous = (full_rag_replay_tail.base_tape(archive) for archive in (new_archive, old_archive))
    strategy, params, policy_receipt = _policy(old_archive, incumbent["manifest"])
    source = record["standard" if record["selected"]["mode"] == "standard" else "trend"]
    history = new_archive.report["observations"][0]["forecast_history"]
    if (history["expert_datasets"]["selected"] != source["market_sources"]
            or new_archive.report["initial_cash"] != record["initial_cash"]
            or new_archive.report["expense_model"] != record["expense_model"]
            or record["execution_evidence"] != execution.execution_evidence_identity()):
        raise ValueError("候选开发账本与新canonical回放的行情、资金、费用或执行证据不同。")
    tapes, candidate_rows, artifacts, markets = {}, {}, [], {}
    if set(record["development"]["windows"]) != set(study.DEVELOPMENT):
        raise ValueError("研究比较需要全部封存开发窗口。")
    for period, window in record["development"]["windows"].items():
        if period not in study.DEVELOPMENT:
            raise ValueError("研究比较只接受封存的开发窗口。")
        current, sessions = _window(canonical, window)
        old, old_sessions = _window(previous, window)
        if not sessions.equals(old_sessions):
            raise ValueError("研究比较的开发交易日不一致。")
        markets[period] = _same_market(current, old)
        _causal_scores(old, old_archive.report, sessions)
        _causal_scores(current, new_archive.report, sessions)
        candidate_rows[period], files = _candidate_ledger(record, current, sessions, period)
        artifacts.extend(files)
        tapes[period] = (current, old, sessions)
    comparison = {"windows": record["development"]["windows"], "cost": record["comparison_cost"],
                  "cash": record["initial_cash"], "expense_model": record["expense_model"], "market": markets,
                  "execution": record["execution_evidence"], "reset": "independent_cash_account_per_development_fold",
                  "executor_sha256": expert_replay._sha(Path(execution.__file__))}
    comparison_id = stable_hash(comparison)
    config = {"round_id": record["run_id"], "candidate_package_id": package_id,
              "incumbent_package_id": incumbent["package_id"], "incumbent_revision": incumbent["revision"],
              "comparison_id": comparison_id, "candidate_archive": _receipt(new_archive.folder / "reports/expert_full_rag_confirmation.json"),
              "incumbent_archive": _receipt(old_archive.folder / "reports/expert_full_rag_confirmation.json"),
              "helper_sha256": expert_replay._sha(Path(__file__))}
    run_id = f"expert-research-comparison-{stable_hash(config)[:32]}"
    root = artifact_run_dir(run_id)
    path = root / REPORT
    with _lock(root / ".comparison.lock"):
        if path.exists():
            report = latent_api._read(path)
            if (report.get("schema") != SCHEMA or report.get("config") != config
                    or report.get("comparison") != comparison or report.get("independent_oos") is not False
                    or report.get("candidate") != candidate_rows or report.get("incumbent_policy") != asdict(strategy)
                    or set(report.get("incumbent", {})) != set(tapes)):
                raise ValueError("封存研究比较的配置已变化。")
            expected = artifacts + [_receipt(root / f"backtests/{period}/incumbent/{table}.parquet")
                                    for period in tapes for table in TABLES]
            expected = {receipt["path"]: receipt for receipt in expected}
            cached = report.get("artifacts")
            if (not isinstance(cached, list) or len(cached) != len(expected)
                    or any(not isinstance(receipt, dict) or not isinstance(receipt.get("path"), str) for receipt in cached)
                    or {receipt["path"] for receipt in cached} != set(expected)):
                raise ValueError("封存研究比较账本清单不完整或包含额外、重复路径。")
            if any(receipt != expected[receipt["path"]] for receipt in cached):
                raise ValueError("封存研究比较账本摘要与候选封存记录或实际账本不同。")
            for period, (_, _, sessions) in tapes.items():
                ledger = {table: pd.read_parquet(root / f"backtests/{period}/incumbent/{table}.parquet") for table in TABLES}
                if _ledger(ledger, sessions, comparison["cash"], strategy) != report["incumbent"][period]:
                    raise ValueError("封存研究比较收益与真实账本不一致。")
            for arm in ("candidate", "incumbent"):
                actual = prod(1 + row["total_return"] for row in report[arm].values()) - 1
                if not isclose(actual, report[f"{arm}_net_return"], abs_tol=1e-10, rel_tol=0):
                    raise ValueError("封存研究比较复利收益与真实账本不一致。")
        else:
            create_run_context(task="expert-research-comparison", as_of_date=max(row["end"] for row in comparison["windows"].values()),
                               config=config, data_version=comparison_id, run_id=run_id)
            incumbent_rows = {}
            for period, (current, old, sessions) in tapes.items():
                market = current["market"]
                scores = market[KEYS].join(old["selected"].set_index(KEYS)[["knn_rank", "multimodal_rank"]], on=KEYS, validate="one_to_one")
                score = panel.blend(scores, old["rag"], knn_weight_pct=params["knn_weight_pct"],
                                    rag_weight_pct=params["rag_weight_pct"], fixed_expert_mix=True)
                result = execution.simulate(market, score, sessions, current["benchmark"].set_index("date")["daily_return"],
                    run_id=run_id, strategy=strategy, initial_cash=comparison["cash"], cost_multiplier=COSTS[comparison["cost"]],
                    base_cost_model=execution.StudyCostModel(**comparison["expense_model"]), market_status=current["status"],
                    roster=current["roster"].set_index("stock"), market_evidence=execution.load_market_evidence())
                incumbent_rows[period] = _ledger(result, sessions, comparison["cash"], strategy)
                for table in TABLES:
                    target = root / f"backtests/{period}/incumbent/{table}.parquet"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    _write_table(target, result[table])
                    artifacts.append(_receipt(target))
            report = {"schema": SCHEMA, "config": config, "comparison": comparison, "independent_oos": False,
                      "candidate": candidate_rows, "incumbent": incumbent_rows, "incumbent_policy": asdict(strategy),
                      "policy_recovery": policy_receipt, "artifacts": artifacts,
                      "candidate_net_return": prod(1 + row["total_return"] for row in candidate_rows.values()) - 1,
                      "incumbent_net_return": prod(1 + row["total_return"] for row in incumbent_rows.values()) - 1}
            if not isclose(report["candidate_net_return"], record["selected"]["development_net_return"], abs_tol=1e-10, rel_tol=0):
                raise ValueError("候选开发复利收益与封存选择不一致。")
            write_json(path, report)
    evaluation = lifecycle.record_evaluation(package_id, {
        "schema": lifecycle.EVALUATION_SCHEMA, "policy_version": lifecycle.POLICY,
        "package_id": package_id, "compared_incumbent_id": incumbent["package_id"], "comparison_id": comparison_id,
        "candidate_net_return": report["candidate_net_return"], "incumbent_net_return": report["incumbent_net_return"],
        "checks": dict.fromkeys(lifecycle.CHECKS, True) | {"independent_oos": False},
        "report": _receipt(path), "comparison": comparison, "basis": "paired_frozen_development_replay",
    }, registry)
    return {"evaluation_id": evaluation["evaluation_id"], "comparison_id": comparison_id,
            "candidate_net_return": report["candidate_net_return"], "incumbent_net_return": report["incumbent_net_return"],
            "report": _receipt(path)}
