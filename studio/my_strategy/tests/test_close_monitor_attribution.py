"""Regression tests for the live account handover and publication of risk evidence."""
from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import daily_risk, evolution_guard, evolution_review


def sample():
    days = pd.bdate_range("2026-09-30", periods=61).strftime("%Y-%m-%d")
    account = dict(status="ready", model_id="active", label="当前模型", package_id="package",
                   history=[dict(date=d, equity=100., benchmark=100., drawdown=0., fees=.01) for d in days])
    review = dict(signals=[dict(date=d, hit_rate=.5, turnover=.1, mean_score=.5) for d in days],
                  experts=[dict(label="组合评分", trend=[dict(date=d, rank_ic=.05) for d in days])])
    return days[-1], account, review


@pytest.mark.parametrize("key", ["benchmark", "fees", "drawdown", "equity"])
def test_monitor_before_and_after_serialization(key):
    day, a, info = sample()
    a["history"][-1]["fees"] = .2
    x = a["history"][-1]
    x[key] = np.float64(x[key])
    before = evolution_guard.monitor(day, a, info)
    after = evolution_guard.monitor(day, json.loads(json.dumps(a)), info)
    assert before == after
    assert before["status"] == "watch"
    assert next(c for c in before["checks"] if c["key"] == "fees")["alert"] is True
    x[key] = np.float32(x[key])
    json.dumps(evolution_guard.monitor(day, a, info), allow_nan=False)


@pytest.mark.parametrize("invalid", [None, np.nan, np.inf, -np.inf, False, np.bool_(True), "1", -1.0])
def test_missing_or_invalid_expense_is_not_stable(invalid):
    day, a, info = sample()
    a["history"][-1]["fees"] = invalid
    result = evolution_guard.monitor(day, a, info)
    assert result["status"] == "insufficient"
    assert next(c for c in result["checks"] if c["key"] == "fees")["alert"] is None


def test_fee_warning_visible_once_and_never_reduces_existing_risk():
    day, account, info = sample()
    account["history"][-1]["fees"] = np.float64(.2)
    monitor = evolution_guard.monitor(day, account, info)
    center = {"checks": [{"code": "other", "level": "critical"}], "groups": [{"key": "model", "level": "normal"}]}
    daily_risk.include_monitor(center, monitor)
    daily_risk.include_monitor(center, monitor)
    assert len(center["checks"]) == 2 and center["level"] == "critical"
    assert "费用占期初净值" in center["checks"][1]["message"]
    assert center["groups"][0]["level"] == "attention"


def test_continuous_and_replayed_windows_do_not_cross_the_anchor():
    _, a, _ = sample()
    a["continuation"] = {"anchor": a["history"][-2]["date"]}
    a["model_history"] = deepcopy(a["history"])
    a["model_history"][-1]["equity"] = 110.
    a["history"][-1]["equity"] = 98.
    details, alert = daily_risk.model_evidence(a)
    assert "连续账户" in alert and "-2.00%" in alert
    assert any("历史回测" in line and "+10.00%" in line for line in details)
    assert any("接管后 1 日" in line and "-2.00%" in line for line in details)
    a["continuation"]["anchor"] = a["history"][-1]["date"]
    assert any("尚无" in line for line in daily_risk.model_evidence(a)[0])
    a["continuation"]["anchor"] = "2020-01-01"
    assert any("无法核验" in line for line in daily_risk.model_evidence(a)[0])
    a["model_history"] = a["model_history"][:-1]
    assert not any("+10.00%" in line for line in daily_risk.model_evidence(a)[0])


def test_execution_identity_is_distinct_from_older_research_evidence():
    old = dict(round_id="old", warnings=["旧规则"], message="独立确认", confirmation={"status": "active"},
               monitoring={"production": {"status": "watch"}}, ranking=[{"selected": True}])
    assert evolution_review.for_execution(old, {}) == old
    data = evolution_review.for_execution(old, {"enabled": True, "round_id": "current", "state": "active"})
    assert data["round_id"] == "old" and data["execution_round_id"] == "current"
    assert data["evaluation_scope"] == "historical"
    assert data["historical_confirmation"] == old["confirmation"]
    assert data["monitoring"] == old["monitoring"]
    assert "独立确认" not in data["message"] and "旧规则" not in data["warnings"]
    assert "execution_round_id" not in old
