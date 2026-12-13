"""Regression cases for validation evidence and chronological training boundaries."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from my_strategy.execution import BrokerSimulator, CostModel, Order
from my_strategy.ml.label_builder import add_forward_return_labels
from my_strategy.validation.data_quality import validate_ohlcv
from my_strategy.validation.leakage import (
    label_end_dates, purged_time_masks, validate_feature_columns_no_lookahead,
    validate_feature_label_timing, validate_time_split,
)
from my_strategy.validation.signal_timing import validate_signal_execution_timing
from my_strategy.validation.strategy_acceptance import run_leakage_acceptance


def test_label_features_are_rejected_even_when_whitelisted_as_future_columns():
    result = validate_feature_columns_no_lookahead(
        ["ma5", " Future_Return_5d "], label_columns=["future_return_5d"],
        allowed_future_columns=["future_return_5d"],
    )
    assert not result["ok"]
    assert result["issues"][0]["code"] == "LABEL_IN_FEATURES"


@pytest.mark.parametrize("field", ["train_end", "valid_end", "data_end"])
@pytest.mark.parametrize("value", ["NaT", "", "invalid"])
def test_invalid_split_dates_fail(field, value):
    params = {"train_end": "2025-12-31", "valid_end": "2026-06-30", "data_end": "2026-12-11", field: value}
    assert not validate_time_split(**params)["ok"]


def test_timing_requires_actual_columns_and_valid_timestamps():
    frame = pd.DataFrame({"date": ["2026-12-09"], "label_end": ["2026-12-10"]})
    assert not validate_feature_label_timing(frame, feature_available_col="available_at")["ok"]
    assert not validate_feature_label_timing(frame.assign(date="NaT"), label_end_col="label_end")["ok"]
    assert not validate_signal_execution_timing(frame)["ok"]
    signal = pd.DataFrame({"signal_time": ["2026-12-09T15:00:00+08:00"],
                           "execution_time": ["2026-12-10T01:30:00Z"]})
    assert validate_signal_execution_timing(signal)["ok"]
    assert not validate_signal_execution_timing(signal.assign(execution_time="NaT"))["ok"]


def test_price_and_volume_validation_rejects_non_finite_or_missing_inputs():
    frame = pd.DataFrame({"date": ["2026-12-09"], "open": [10.], "high": [11.],
                          "low": [9.], "close": [10.], "volume": [100.]})
    assert validate_ohlcv(frame)["ok"]
    for column in ("open", "high", "low", "close", "volume"):
        assert not validate_ohlcv(frame.assign(**{column: np.inf}))["ok"]
        assert not validate_ohlcv(frame.assign(**{column: np.nan}))["ok"]
    assert not validate_ohlcv(frame.drop(columns="volume"))["ok"]
    assert validate_ohlcv(frame.drop(columns="volume"), require_volume=False)["ok"]
    assert not validate_ohlcv(frame.assign(date="bad"))["ok"]


def acceptance(**kwargs):
    return run_leakage_acceptance(run_id="fixture", feature_columns=["ma5"],
                                  train_end="2025-12-31", valid_end="2026-06-30",
                                  data_end="2026-12-11", **kwargs)


def test_static_acceptance_reports_unchecked_runtime_evidence():
    report = acceptance()
    assert report.status == "partial"
    assert report.checks["feature_label_timing"] == report.checks["signal_execution_timing"] == "not_checked"
    assert acceptance(fail_on_warning=True).status == "failed"


def test_acceptance_evaluates_supplied_feature_and_execution_rows():
    features = pd.DataFrame({"date": ["2026-12-09T15:00:00"],
                             "feature_available_at": ["2026-12-09T15:00:00"],
                             "label_end_at": ["2026-12-10T09:30:00"]})
    executions = pd.DataFrame({"signal_time": ["2026-12-09T15:00:00"],
                               "execution_time": ["2026-12-10T09:30:00"]})
    assert acceptance(feature_timing_frame=features, execution_timing_frame=executions).status == "success"
    leaked = features.assign(feature_available_at="2026-12-10T15:00:00")
    result = acceptance(feature_timing_frame=leaked, execution_timing_frame=executions)
    assert result.status == "failed" and result.checks["feature_label_timing"] == "fail"
    same_close = executions.assign(execution_time="2026-12-09T15:00:00")
    assert acceptance(feature_timing_frame=features, execution_timing_frame=same_close).status == "failed"


def test_forward_classification_tail_has_no_invented_zero_labels():
    frame = pd.DataFrame({"close": [10., 11., 12., 13.]})
    result = add_forward_return_labels(frame, horizons=[2])
    assert result["future_up_2d"].iloc[:2].eq(1.).all()
    assert result[["future_return_2d", "future_up_2d"]].iloc[-2:].isna().all().all()


def test_purged_splits_remove_labels_crossing_validation_and_test_boundaries():
    dates = pd.bdate_range("2026-01-01", periods=14)
    frame = pd.DataFrame({"date": dates, "stock": "000001.SZ"})
    frame["label_end"] = label_end_dates(frame, "future_return_2d")
    train, valid, test = purged_time_masks(frame, train_end=str(dates[4].date()), valid_end=str(dates[9].date()))
    assert frame.loc[train, "label_end"].lt(dates[5]).all()
    assert frame.loc[valid, "label_end"].lt(dates[10]).all()
    assert frame.loc[test, "label_end"].notna().all()
    assert train.sum() == 3 and valid.sum() == 3 and test.sum() == 2
    with pytest.raises(ValueError, match="invalid time split"):
        purged_time_masks(frame, train_end="NaT", valid_end=str(dates[9].date()))


def test_ml_and_deep_training_reject_actual_label_features_before_fitting():
    from my_strategy.train_ml_model import train_model
    from my_strategy.train_deep_model import train_deep_model

    shared = {"dataset": pd.DataFrame(), "model_name": "invalid", "model_type": "ridge",
              "label_column": "future_return_5d", "feature_columns": ["future_return_5d"],
              "train_end": "2025-12-31", "valid_end": "2026-06-30"}
    with pytest.raises(ValueError, match="future-looking"):
        train_model(**shared)
    with pytest.raises(ValueError, match="future-looking"):
        train_deep_model(**shared, lookback=5, max_samples=100)


def test_rl_split_never_uses_row_fallback_or_reward_past_boundary():
    from my_strategy.train_rl_agent import split_experiences

    frame = pd.DataFrame({"date": ["2026-01-01", "2026-01-02", "2026-01-05"],
                          "next_date": ["2026-01-02", "2026-01-05", "2026-01-06"],
                          "reward": [.01, .03, .02]})
    train, valid = split_experiences(frame, "2026-01-05")
    assert train["date"].tolist() == ["2026-01-01"]
    assert valid["date"].tolist() == ["2026-01-05"]
    with pytest.raises(ValueError, match="nonempty"):
        split_experiences(frame, "2026-02-01")


@pytest.mark.parametrize("initial_cash", [float("nan"), float("inf"), 0., -10.])
def test_broker_rejects_invalid_initial_capital(initial_cash):
    with pytest.raises(ValueError, match="initial_cash"):
        BrokerSimulator(initial_cash=initial_cash)


@pytest.mark.parametrize("changes", [{"side": "HOLD"}, {"price": np.nan}, {"price": np.inf},
                                     {"shares": 1.5}, {"shares": True}, {"target_weight": np.nan}])
def test_invalid_orders_leave_cash_positions_and_ledger_untouched(changes):
    broker = BrokerSimulator(initial_cash=10000)
    order = Order(date="2026-01-05", symbol="000001.SZ", side="BUY", shares=100, price=10.)
    with pytest.raises(ValueError):
        broker.submit(replace(order, **changes))
    assert broker.cash == 10000 and broker.positions == {} and broker.ledger.to_frame().empty


def test_broker_computes_prior_weight_before_changing_cash():
    broker = BrokerSimulator(initial_cash=10000., cost_model=CostModel(commission=0., stamp_tax=0., min_commission=0.))
    order = Order(date="2026-01-05", symbol="000001.SZ", side="BUY", shares=100, price=10.)
    broker.submit(order)
    second = broker.submit(replace(order, date="2026-01-06"))
    assert second.position_weight_before == pytest.approx(.1)
    with pytest.raises(ValueError):
        broker.submit(order, mark_price=np.nan)
    assert broker.cash == 8000 and broker.shares(order.symbol) == 200


@pytest.mark.parametrize("params", [{"commission": np.nan}, {"stamp_tax": np.inf}, {"min_commission": -1.},
                                    {"slippage": 1.}])
def test_invalid_fee_configuration_is_rejected(params):
    with pytest.raises(ValueError):
        CostModel(**params)



def test_acceptance_rejects_missing_supplied_evidence_columns():
    result = acceptance(feature_timing_frame=pd.DataFrame({"date": ["2026-12-09"]}),
                        execution_timing_frame=pd.DataFrame({"date": ["2026-12-10"]}))
    assert result.status == "failed"
    assert result.checks["signal_execution_timing"] == "fail"


def test_backtest_audit_records_corrupt_artifacts_and_invalid_metrics(tmp_path):
    import json
    from my_strategy.validation.strategy_acceptance import audit_backtest_report

    (tmp_path / "daily.csv").write_bytes(b"")
    report = {"strategy_name": "fixture", "stock": "000001.SZ", "stock_name": "fixture",
              "latest_decision": {"date": "2026-12-11"},
              "metrics": {"total_return": float("inf"), "annual_return": 0., "max_drawdown": 0.,
                          "sharpe_ratio": 0., "n_trades": 0, "win_rate": 0.},
              "files": {"daily": "daily.csv"}}
    target = tmp_path / "report.json"
    target.write_text(json.dumps(report), encoding="utf-8")
    result = audit_backtest_report(target, run_id="fixture", require_figures=False, require_ledger=False)
    assert result.status == "failed"
    assert {"INVALID_CSV", "INVALID_METRICS"}.issubset({item.code for item in result.issues})


def test_acceptance_cli_never_substitutes_another_runs_latest_report(tmp_path):
    from my_strategy.scripts.strategy_acceptance import _find_report_for_run

    directory = tmp_path / "reports"
    directory.mkdir()
    (directory / "old-run_multi_agent_report.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="new-run"):
        _find_report_for_run(tmp_path, "new-run")
