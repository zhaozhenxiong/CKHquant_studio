"""Rejection and lineage tests for the adaptive research backtest."""

from __future__ import annotations

import pandas as pd
import pytest

from my_strategy.research_workbench import adaptive_scores as scores
from my_strategy.research_workbench import adaptive_study as study


def _paths(key, gain):
    return [
        {
            "id": key,
            "cost": cost,
            "offset": offset,
            "net_return": gain,
            "drawdown": -0.10,
            "valid": True,
            "stale": 0,
            "warning_fills": 0,
            "excess": gain,
            "sharpe": 1.0,
            "calmar": 1.0,
            "turnover": 0.2,
            "regime_win": 0.5,
        }
        for cost, offset in [*(("double", i) for i in range(14)), ("normal", 0), ("stress", 0)]
    ]


@pytest.mark.parametrize("dependency", ["confirmation", "ml_rank", "flexible_study"])
def test_builder_and_score_identity_agree_across_checkout_line_endings(tmp_path, monkeypatch, dependency):
    module = tmp_path / (dependency + ".py")
    monkeypatch.setattr(getattr(scores.inputs, dependency), "__file__", str(module))
    source = {"package_id": "one", "center": "center", "frozen": "frozen"}
    module.write_bytes(b"LIMIT = 1\r\n")
    before = scores.inputs.builder_code(), scores.policy_id(source)
    raw = scores.inputs.sha(module)
    module.write_bytes(b"LIMIT = 1\n")
    assert before == (scores.inputs.builder_code(), scores.policy_id(source))
    assert raw != scores.inputs.sha(module)
    module.write_bytes(b"LIMIT = 2\n")
    assert scores.inputs.builder_code() != before[0]
    assert scores.policy_id(source) != before[1]


def test_pair_requires_complete_matched_ledgers_and_positive_interval():
    base = _paths("A0", 0.1)
    rows = _paths("A18", 0.15)
    bounds = {"ci95_low": 0.01, "ci95_high": 0.1}

    def passes(duplicate=None):
        return study.assess(rows, base, bounds, duplicate, 14)["passed"]

    assert passes() and not passes("A17")
    assert not study.assess(_paths("A3", 0.2), base, bounds, None, 14)["passed"]
    for side in (base, rows):
        for field in ("stale", "warning_fills"):
            side[-1][field] = 1
            assert not passes()
            side[-1][field] = 0
    bounds["ci95_low"] = 0
    assert not passes()
    bounds["ci95_low"] = 0.01
    rows[-1]["net_return"] = 0.09
    assert not passes()
    rows.pop()
    with pytest.raises(ValueError, match="不完整"):
        passes()


def test_recovery_rejects_incomplete_trade_manifest(tmp_path):
    with pytest.raises(ValueError, match="清单"):
        study._check_files(tmp_path, [{"id": "A18", "cost": "double", "offset": 0, "fold": "oos_2", "files": {}}])


def test_prior_requires_actual_trading_prices_and_never_uses_today(tmp_path, monkeypatch):
    dates = pd.bdate_range("2025-04-01", periods=8)
    day, now = (d.date().isoformat() for d in (dates[0], dates[-1]))
    folder = tmp_path / "policy"
    folder.mkdir()
    root = tmp_path / "run"
    path = root / "signals" / "close.parquet"
    path.parent.mkdir(parents=True)
    pd.DataFrame({"date": [dates[0]], "stock": ["A"]}).to_parquet(path)
    prev = {
        "run_id": "run",
        "as_of": day,
        "status": "completed",
        "policy": "policy",
        "files": {"signals/close.parquet": study.inputs.sha(path)},
    }
    scores.write_json(root / "status.json", prev)
    scores.write_json(folder / (day + ".json"), prev)
    scores.write_json(folder / (now + ".json"), {"run_id": "today"})
    monkeypatch.setattr(scores, "SCORE_HOME", tmp_path)
    monkeypatch.setattr(scores.latent_api, "_run_folder", lambda run_id: tmp_path / run_id)
    bench = pd.DataFrame({"date": dates, "open": 1.0})
    market = pd.DataFrame(
        {"date": dates, "stock": "A", "open": range(1, 9), "trade_open": 1, "volume": 10, "has_trade_price": True}
    )
    assert scores._prior("policy", now, market, bench)[0].y5.item() == pytest.approx(2.5)
    for field in ("trade_open", "volume", "has_trade_price"):
        with pytest.raises(ValueError, match="实际"):
            scores._prior("policy", now, market.drop(columns=field), bench)
        missing = market.copy()
        missing.loc[6, field] = False if field == "has_trade_price" else 0
        assert scores._prior("policy", now, missing, bench)[0].y5.isna().all()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        scores._prior("policy", now, market, bench)


def test_load_rejects_changed_or_partial_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(scores.latent_api, "_run_folder", lambda _: tmp_path)
    config = {"policy": "one", "source": {"as_of": "2026-12-28"}, "research_only": True}
    files = {}
    for name in (
        "signals/close.parquet",
        "signals/panel.parquet",
        "signals/scores.parquet",
        "reports/trajectory.json",
        "models/adaptive_fusion.json",
        "models/adaptive_tree.json",
    ):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"verified")
        files[name] = study.inputs.sha(path)
    receipt = {
        "run_id": "run",
        "policy": "one",
        "status": "completed",
        "as_of": "2026-12-28",
        "config_hash": scores.stable_hash(config),
        "files": files,
    }
    scores.write_json(tmp_path / "metadata.json", {"config": config})
    scores.write_json(tmp_path / "status.json", receipt)
    assert len(scores.load(receipt)) == 6
    scores.write_json(tmp_path / "metadata.json", {"config": config | {"policy": "other"}})
    with pytest.raises(ValueError):
        scores.load(receipt)
    scores.write_json(tmp_path / "metadata.json", {"config": config})
    files.pop("signals/close.parquet")
    scores.write_json(tmp_path / "status.json", receipt)
    with pytest.raises(ValueError):
        scores.load(receipt)
