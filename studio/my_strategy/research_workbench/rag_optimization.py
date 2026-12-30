"""Preregister and run the numeric-neighbor portfolio optimization study."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.paths import artifact_run_dir
from my_strategy.core.run_context import RunContext, create_run_context, stable_hash
from my_strategy.latent_quant.domestic_runner import _sha
from my_strategy.latent_quant.evaluation import paired_block_interval
from .runner import _write_table, write_json

LOG = logging.getLogger(__name__)
TASK = "rag-portfolio-optimization"
SCHEMA = "khquant_numeric_rag_optimization_v1"
BASELINE_RUN = "sample-rag-training-study-reference"
DEVELOPMENT_PERIODS = ("oos_1", "oos_2", "oos_3")
DEVELOPMENT_END = "2026-07-28"
LOCKED_WINDOW = ("2026-07-29", "2026-11-20")
COSTS = ("normal", "double")
INITIAL_CASH = 1_000_000.0
ABSOLUTE_GATE = 0.00372
EXECUTION_ABLATIONS = ("retain15", "rebalance10", "cost_gate", "weak_half")
NEIGHBOR_ABLATIONS = ("industry_liquidity", "regime_match", "shrinkage")
SEED = 42
BLOCK_SESSIONS = 20


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _source() -> Path:
    source = artifact_run_dir(BASELINE_RUN, create=False)
    if _read(source / "status.json").get("status") != "completed":
        raise ValueError("原始近邻研究尚未完成。")
    return source


def _protocol() -> dict:
    return {
        "baseline_run_id": BASELINE_RUN,
        "development_periods": DEVELOPMENT_PERIODS, "development_end": DEVELOPMENT_END,
        "locked_history": {"first": LOCKED_WINDOW[0], "last": LOCKED_WINDOW[1],
                           "scope": "untuned_by_this_study_historical_archive_prior_projects_may_have_seen"},
        "next_stage": {"requires_unseen_forward_sessions": 60, "release_mode": "research_only"},
        "fit": {"seed": SEED, "iteration_budget": 120, "device": "CPU"},
        "execution": {
            "fixed_variants": list(EXECUTION_ABLATIONS), "initial_cash": INITIAL_CASH, "top_n": 10,
            "retention_rank": 15, "rebalance_slow_days": 10, "absolute_net_positive_floor": ABSOLUTE_GATE,
            "weak_exposure": 0.5, "benchmark": "000300.SH", "normal_and_double_cost": True,
        },
        "neighbors": {"fixed_variants": list(NEIGHBOR_ABLATIONS), "fixed_window": 60, "neighbors": 30},
        "gate": {
            "development": "positive_pooled_two_cost_differences_vs_numeric_baseline_and_two_of_three_double_cost_fold_wins_and_no_worse_worst_fold_drawdown",
            "ranking": "largest_double_cost_net_difference_then_worst_fold_drawdown_then_name",
            "locked_history": "positive_net_and_benchmark_excess_at_double_cost_and_paired_ci95_lower_above_zero_vs_original_numeric_and_no_worse_drawdown",
            "paired_block_sessions": BLOCK_SESSIONS, "paired_bootstrap_draws": 2000,
        },
    }


def prepare() -> Path:
    """Seal comparisons and the release gate before building any new forecasts."""
    source = _source()
    report = source / "reports" / "rag-training-study.json"
    panel = source / "data_snapshots" / "feature-panel.parquet"
    inputs = {"study_sha256": _sha(report), "feature_panel_sha256": _sha(panel)}
    config = {**_protocol(), "inputs": inputs}
    context = create_run_context(
        task=TASK, as_of_date=DEVELOPMENT_END, config=config, seed=SEED, data_version=stable_hash(inputs),
    )
    root = context.run_dir()
    write_json(context.subdir("config") / "protocol.json", config)
    write_json(root / "status.json", {"status": "prepared", "run_id": context.run_id,
                                     "preregistered_at": datetime.now().astimezone().isoformat(),
                                     "protocol_hash": stable_hash(config)})
    return root


def _open_study(run_id: str) -> tuple[RunContext, dict, Path]:
    if not run_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for char in run_id):
        raise ValueError("研究运行编号无效。")
    root = artifact_run_dir(run_id, create=False)
    state = _read(root / "status.json")
    config = _read(root / "config" / "protocol.json")
    if state["status"] != "prepared" or state["protocol_hash"] != stable_hash(config):
        raise ValueError("需要使用尚未运行且清单哈希校验通过的预登记研究。")
    keys = ("run_id", "as_of_date", "git_commit", "config_hash", "data_version", "seed", "created_at", "task", "artifact_root")
    metadata = _read(root / "metadata.json")
    source = _source()
    reported = _sha(source / "reports" / "rag-training-study.json")
    panel = _sha(source / "data_snapshots" / "feature-panel.parquet")
    if config["inputs"] != {"study_sha256": reported, "feature_panel_sha256": panel}:
        raise ValueError("预登记后原运行制品发生变化。")
    if stable_hash(config) != stable_hash({**_protocol(), "inputs": config["inputs"]}):
        raise ValueError("当前程序协议与预登记内容存在差异。")
    return RunContext(**{key: metadata[key] for key in keys}), config, source



def model_and_portfolio_spec() -> dict:
    """Constants set before any new candidate forecasts or returns."""
    return {
        "candidate_retention": {"target_count": 10, "rank_limit": 15, "holdings": "actual_broker_positions"},
        "slow_rebalance_sessions": 10,
        "absolute_gate": {"gross_q50_at_least": ABSOLUTE_GATE,
                          "label": "five_sessions_open_to_open_T_plus_1_to_T_plus_6"},
        "weak_half": {"exposure": 0.5, "trigger": "top_10_absolute_q50_median_at_or_below_zero_or_unavailable"},
        "industry_liquidity": {"industry": "point_in_time_exact", "liquidity": "trailing_20_day_median_amount",
                               "candidate_to_query_liquidity_ratio": [0.5, 2.0]},
        "regime_match": {"benchmark": "000300.SH", "lookback": 20, "as_of": "previous_close", "bins": [-0.03, 0.03]},
        "shrinkage": {"minimum_cases": 10, "prior_sample_weight": 10, "reliability_unit": "distinct_anchor_dates",
                      "prior": "strictly_mature_pool"},
    }


def seal_spec(root: Path) -> None:
    path = root / "config" / "model-and-portfolio-spec.json"
    expected = model_and_portfolio_spec()
    if path.is_file():
        if _read(path) != expected:
            raise ValueError("模型和组合预登记明细存在变化。")
    else:
        write_json(path, expected)


def _fold_return(returns: pd.Series) -> float:
    return float(np.prod(1.0 + returns.to_numpy()) - 1.0)


def choose_for_locked_history(execution: dict, returns: list[dict]) -> dict:
    """Choose one arm with the fixed development gate."""
    if len(execution["folds"]) != len(DEVELOPMENT_PERIODS) or len(returns) != len(DEVELOPMENT_PERIODS):
        raise ValueError("历史复验决策要求预登记的三折开发结果。")
    baseline = "baseline"
    candidates = [*EXECUTION_ABLATIONS, *NEIGHBOR_ABLATIONS]
    reviews = {}
    for name in candidates:
        deltas = {
            cost: paired_block_interval(
                [(row[cost][name], row[cost][baseline]) for row in returns],
                seed=SEED, block_size=BLOCK_SESSIONS,
            ) for cost in COSTS
        }
        wins = sum(_fold_return(row["double"][name]) > _fold_return(row["double"][baseline]) for row in returns)
        worst = {
            arm: min(fold["arms"][arm]["execution"]["double"]["max_drawdown"] for fold in execution["folds"])
            for arm in (baseline, name)
        }
        checks = {
            "normal_and_double_return_gain": all(deltas[cost]["net_return_difference"] > 0 for cost in COSTS),
            "double_cost_positive_folds": wins >= 2,
            "worst_fold_drawdown_no_worse": worst[name]+1e-12 >= worst[baseline],
        }
        reviews[name] = {"passed": all(checks.values()), "checks": checks, "double_cost_wins": wins,
                         "paired": deltas, "worst_fold_drawdown": worst[name]}
    passed = [name for name in candidates if reviews[name]["passed"]]
    chosen = min(passed, key=lambda name: (
        -reviews[name]["paired"]["double"]["net_return_difference"],
        -reviews[name]["worst_fold_drawdown"], name,
    )) if passed else None
    return {"winner": chosen, "arms": reviews, "selection_rule": _protocol()["gate"]}


def evaluate_locked_history(execution: dict, returns: list[dict], winner: str) -> dict:
    """Evaluate the one historical replay selected in development."""
    if len(execution["folds"]) != 1 or len(returns) != 1:
        raise ValueError("锁定复验只接受一套历史窗口结果。")
    row = execution["folds"][0]
    metrics = row["arms"][winner]["execution"]["double"]
    baseline = row["arms"]["baseline"]["execution"]["double"]
    differences = {
        reference: paired_block_interval(
            [(returns[0]["double"][winner], returns[0]["double"][reference])],
            seed=SEED, block_size=BLOCK_SESSIONS,
        )
        for reference in ("baseline", "structure", "online_knn")
    }
    checks = {
        "positive_absolute_net_return": metrics["total_return"] > 0,
        "positive_csi300_excess": metrics["excess_return"] > 0,
        "paired_double_cost_ci_above_zero": differences["baseline"]["ci95_low"] > 0,
        "drawdown_no_worse": metrics["max_drawdown"]+1e-12 >= baseline["max_drawdown"],
    }
    return {"state": "needs_new_forward_study" if all(checks.values()) else "research_only",
            "checks": checks, "historical_replay_passed": all(checks.values()), "paper_sessions": 0,
            "window": list(LOCKED_WINDOW), "paired": differences, "winner": winner}


def _panel(source: Path, data) -> pd.DataFrame:
    upper = data.sessions[-1]
    panel = pd.read_parquet(source / "data_snapshots" / "feature-panel.parquet",
                            filters=[("date", "<=", upper)])
    original = data.frame
    if not panel[["date", "stock"]].equals(original[["date", "stock"]]):
        raise ValueError("特征面板与冻结股票日不一致。")
    # The historical end can precede the original study's final label boundary.
    for key in ("trade_date", "label_end", "target"):
        panel[key] = original[key]
    return panel


def _same_pool_proxy(data, windows) -> dict:
    """Equal-weight diagnostic of prior-close eligible stocks with adjacent prices."""
    raw = data.frame
    pivot = lambda key: raw.pivot(index="date", columns="stock", values=key).reindex(data.sessions)
    close = pivot("close")
    prior_eligible = pivot("signal_eligible").eq(True).shift(fill_value=False)
    gross = (close/close.shift()-1).where(prior_eligible)
    out = {}
    for window in windows:
        series = gross.loc[window.evaluate].iloc[1:]
        daily = series.mean(axis=1)
        counts = series.count(axis=1)
        out[window.period] = {
            "compounded_return": _fold_return(daily.dropna()),
            "observed_sessions": int(daily.notna().sum()),
            "mean_adjacent_priced_names": float(counts.mean()),
            "type": "diagnostic_prior_close_eligible_equal_weight_adjusted_close_to_close",
        }
    return out



def _calendar_windows():
    from my_strategy.latent_quant.domestic_runner import BASELINE_ID
    from my_strategy.latent_quant.runner import plan_windows

    path = artifact_run_dir(BASELINE_ID, create=False) / "data_snapshots" / "benchmark.parquet"
    return plan_windows(pd.DatetimeIndex(pd.read_parquet(path, columns=["date"])["date"]))


def _prediction_metrics(data, windows, forecasts) -> dict:
    from .rag_training_models import _score

    summaries = {}
    for window in windows:
        models = {}
        first, last = window.evaluate[0], window.evaluate[-1]
        for arm, prediction in forecasts[window.period].items():
            if arm == "absolute":
                continue
            frame = data.frame.loc[prediction.index, ["date", "stock", "target", "label_end"]]
            if not frame["date"].between(first, last).all():
                raise ValueError(f"{window.period}/{arm} 的预测不在预定窗口。")
            frame["target"] = frame["target"].where(frame["label_end"].le(last))
            scored = frame.join(prediction, validate="one_to_one")
            quality = _score(scored)
            scored = scored.dropna(subset=["target", "q50"])
            leading = scored.sort_values(["date", "q50", "stock"], ascending=[True, False, True])
            top_labels = leading.groupby("date").head(10).groupby("date")["target"].mean()
            universe = scored.groupby("date")["target"].mean()
            quality["top10_target_spread"] = float((top_labels - universe).mean())
            models[arm] = quality
        summaries[window.period] = models
    return summaries


def _research_inputs(context, source, data, windows, names):
    from .rag_opt_neighbors import VARIANT_FEATURES, build_variants, verify_variant_cutoffs
    from .rag_training import verify_links

    original = _panel(source, data)
    if not names:
        return original, {}, {}
    LOG.info("构建近邻消融，%d 个股票日，行情截至 %s", len(original), data.sessions[-1].date())
    augmented, evidence, metadata = build_variants(
        original, data.benchmark_close, evaluation_end=data.sessions[-1], calendar=data.sessions,
    )
    timing = verify_links(original, evidence)
    if len(windows) == 3:
        cutoffs = [pd.Timestamp(value) for value in ("2025-05-20", "2025-12-16", "2026-06-18")]
        timing["recomputed_cutoffs"] = verify_variant_cutoffs(
            original, augmented, evidence, data.benchmark_close, data.sessions, cutoffs,
        )
    dataset = context.subdir("data_snapshots")
    _write_table(dataset / "optimization-neighbor-audit.parquet", evidence)
    columns = [column for name in names for column in VARIANT_FEATURES[name]]
    _write_table(dataset / "optimization-variant-features.parquet", augmented[["stock", "date", *columns]])
    return augmented, {name: (VARIANT_FEATURES[name], VARIANT_FEATURES[name][-1]) for name in names}, {
        "configuration": metadata, "point_in_time": timing,
    }


def _locked_replay(parent, source, winner, window, development):
    from .rag_opt_execution import POLICIES, Policy, run_policies
    from .rag_opt_models import forecasts_for_windows
    from .rag_training_panel import load_data

    if (window.evaluate[0].date().isoformat(), window.evaluate[-1].date().isoformat()) != LOCKED_WINDOW:
        raise ValueError("历史复验日历与预登记日期不一致。")
    lock = {
        "selected": winner, "first": LOCKED_WINDOW[0], "last": LOCKED_WINDOW[1],
        "parent_run": parent.run_id, "selection_sha256": stable_hash(development),
        "selected_at": datetime.now().astimezone().isoformat(),
    }
    path = parent.subdir("validation") / "locked-history-selection.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(lock, handle, ensure_ascii=False, indent=2)
    child = create_run_context(task="rag-optimization-locked-history", as_of_date=LOCKED_WINDOW[1],
                               seed=parent.seed, config=lock, data_version=parent.data_version)
    LOG.info("开发门槛通过，锁定 %s 后复验历史尾段，运行 %s", winner, child.run_id)
    data = load_data(requested_end=LOCKED_WINDOW[1])
    windows = [window]
    near_arms = [winner] if winner in NEIGHBOR_ABLATIONS else []
    frame, variants, retrieval = _research_inputs(child, source, data, windows, near_arms)
    forecasts, lineage = forecasts_for_windows(data, frame, windows, child, variants=variants)
    defaults = {policy.name: policy for policy in POLICIES}
    selected = defaults[winner] if winner in defaults else Policy(winner, forecast=winner)
    policies = (defaults["baseline"], defaults["structure"], defaults["online_knn"], selected)
    execution, returns = run_policies(data, [(window.period, window.evaluate)], forecasts, child, policies=policies)
    result = {
        "run": child.to_dict(), "lock": lock, "execution": execution,
        "retrieval": retrieval, "model_lineage": lineage, "same_pool_proxy": _same_pool_proxy(data, windows),
        "prediction": _prediction_metrics(data, windows, forecasts),
        "decision": evaluate_locked_history(execution, returns, winner),
    }
    report = child.subdir("reports") / "locked-history.json"
    write_json(report, result)
    write_json(child.run_dir() / "status.json", {"status": "completed", "run_id": child.run_id, "report": str(report)})
    child.write_metadata({"report": str(report), "decision": result["decision"]})
    return result


def run(run_id: str) -> Path:
    from .inference_source import archive_sources
    from .rag_opt_accounting import audit_accounting, frozen_forecasts
    from .rag_opt_execution import run_policies
    from .rag_opt_models import forecasts_for_windows
    from .rag_training_panel import load_data

    context, config, source = _open_study(run_id)
    root = context.run_dir()
    seal_spec(root)
    state_path = root / "status.json"
    phase = "accounting"
    try:
        write_json(state_path, {"status": "running", "phase": phase, "run_id": run_id})
        windows = [window for window in _calendar_windows() if window.period in DEVELOPMENT_PERIODS]
        if tuple(window.period for window in windows) != DEVELOPMENT_PERIODS:
            raise ValueError("原研究的样本外分折已变化。")
        if windows[-1].evaluate[-1].date().isoformat() != DEVELOPMENT_END:
            raise ValueError("开发数据超出预登记截止日。")
        source_code = {f"research_workbench/{name}": _sha(Path(__file__).with_name(name)) for name in (
            "rag_optimization.py", "rag_opt_accounting.py", "rag_opt_execution.py", "rag_opt_models.py", "rag_opt_neighbors.py",
        )}
        source_code["execution.py"] = _sha(Path(__file__).parents[1] / "latent_quant" / "execution.py")
        archived = archive_sources(root, source_code)
        data = load_data(requested_end=DEVELOPMENT_END)
        report = root / "validation" / "accounting.json"
        accounting = _read(report) if report.is_file() else audit_accounting(data, source, windows, context)
        if not accounting["baseline_parity"]:
            raise ValueError("原研究账本必须可复现。")
        archives = {
            f"{window.period}/{arm}": _sha(source / "backtests" / window.period / f"{arm}_predictions.parquet")
            for window in windows for arm in ("numeric", "structure", "online_knn")
        }
        frozen = frozen_forecasts(data, source, windows)

        phase = "neighbor_features"
        write_json(state_path, {"status": "running", "phase": phase, "run_id": run_id})
        frame, specs, retrieval = _research_inputs(context, source, data, windows, NEIGHBOR_ABLATIONS)

        phase = "forecast"
        LOG.info("近邻因果核验已完成，训练三个近邻对照和绝对收益 Q50")
        write_json(state_path, {"status": "running", "phase": phase, "run_id": run_id})
        forecasts, lineage = forecasts_for_windows(data, frame, windows, context, frozen_forecasts=frozen, variants=specs)

        phase = "development_replay"
        LOG.info("开始开发窗的常规与双倍成本撮合")
        write_json(state_path, {"status": "running", "phase": phase, "run_id": run_id})
        execution, returns = run_policies(data, [(w.period, w.evaluate) for w in windows], forecasts, context, source_root=source)
        if any(set(execution["baseline_parity"][window.period]) != set(COSTS) for window in windows):
            raise ValueError("冻结基线比对缺少档位。")
        development = {
            "execution": execution, "retrieval": retrieval, "model_lineage": lineage,
            "source_prediction_sha256": archives, "same_pool_proxy": _same_pool_proxy(data, windows),
            "prediction": _prediction_metrics(data, windows, forecasts),
            "selection": choose_for_locked_history(execution, returns),
        }
        write_json(context.subdir("reports") / "development.json", development)
        winner = development["selection"]["winner"]
        locked = None
        if winner is not None:
            phase = "locked_history"
            write_json(state_path, {"status": "running", "phase": phase, "run_id": run_id, "winner": winner})
            historical = next(window for window in _calendar_windows() if window.period == "historical_replay")
            locked = _locked_replay(context, source, winner, historical, development["selection"])

        result = {
            "schema": SCHEMA, "run": context.to_dict(), "config": config, "spec": model_and_portfolio_spec(),
            "source_code_sha256": source_code, "source_archive": archived, "accounting": accounting,
            "development": development, "locked_history": locked,
            "decision": (locked["decision"] if locked else {"state": "research_only", "winner": None,
                         "historical_replay_passed": False, "paper_sessions": 0, "locked_history_opened": False}),
        }
        final = context.subdir("reports") / "rag-optimization.json"
        write_json(final, result)
        context.write_metadata({"report": str(final), "decision": result["decision"], "config": config})
        write_json(state_path, {"status": "completed", "run_id": run_id, "decision": result["decision"]["state"],
                               "report": str(final)})
        return final
    except Exception as error:
        write_json(state_path, {"status": "failed", "phase": phase, "run_id": run_id, "error": str(error)})
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true", help="Seal protocol and original input hashes.")
    action.add_argument("--run-id", help="Run the previously prepared study.")
    args = parser.parse_args()
    from my_strategy.cli import require_legacy_command

    require_legacy_command()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.prepare:
        path = prepare()
        seal_spec(path)
        print(json.dumps({"run_id": path.name, "study": str(path)}, ensure_ascii=False))
    else:
        print(json.dumps({"report": str(run(args.run_id))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
