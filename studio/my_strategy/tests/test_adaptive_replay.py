"""Signed development-only V3 replay, including negative and cash-prefix cases."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.research_workbench import adaptive_portal
from my_strategy.research_workbench import adaptive_replay as api


@pytest.mark.parametrize(
    "query",
    [
        "arm=../A0",
        "arm=A99",
        "arm=A0&arm=A1",
        "cost=triple",
        "cost=normal&offset=1",
        "cost=stress&offset=1",
        "offset=-1",
        "offset=0.5",
        "run=",
        "run=production",
        "fold=oos_3",
        "compare=A17,A17",
        "compare=A0,<script>",
        "compare=A1,A2,A3,A4",
        "selection=production",
        "run=../abc-adaptive-evolution-xyz",
    ],
)
def test_rejects_unbound_or_mixed_inputs_before_lookup(query, monkeypatch):
    monkeypatch.setattr(adaptive_portal, "report", lambda *args: pytest.fail("Unexpected read"))
    out = []
    api.handle_get(SimpleNamespace(_json=lambda *args: out.append(args)), query)
    assert out[0][0] == 400


def test_historical_pin_is_not_a_latest_alias(monkeypatch):
    monkeypatch.setattr(adaptive_portal, "report", lambda run_id: {"run_id": "other"})
    with pytest.raises(ValueError, match="固定研究"):
        api.replay("run=day-adaptive-evolution-v1")


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, pd.DataFrame):
        data.to_parquet(path)
    else:
        path.write_text(json.dumps(data), encoding="utf8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def archive(tmp_path, monkeypatch):
    run_id = "day-adaptive-evolution-1"
    study_id = "day-adaptive-study-1"
    root = tmp_path / study_id
    monkeypatch.setattr(api.latent_api, "RUNS", tmp_path)
    monkeypatch.setattr(api.adaptive_study, "LABELS", {"A0": "对照", "A18": "候选"})
    dates = ["2026-05-18", "2026-05-19", "2026-05-20"]
    report = {
        "run_id": run_id,
        "study_run": study_id,
        "start": dates[0],
        "end": dates[-1],
        "period": 2,
        "model_id": "model",
        "package_id": "package",
        "as_of": "2026-12-28",
        "policy": "frozen",
        "top_n": 1,
        "params": {},
        "winner": None,
        "research_only": True,
        "development_only": True,
    }
    profiles, digests = [], {}
    for arm in api.adaptive_study.LABELS:
        profiles.append({"id": arm, "label": arm, "passed": False, "wins": 0, "reasons": [], "affected_paths": 0})
        rows = []
        for cost, offset in [("double", 0), ("double", 1), ("normal", 0), ("stress", 0)]:
            row = {
                "id": arm,
                "offset": offset,
                "cost": cost,
                "fold": "oos_2",
                "files": {},
                "net_return": 0.08,
                "excess": 0.03,
                "drawdown": 0,
            }
            path = f"backtests/oos_2/{arm}_{offset:02d}_{cost}"
            days = dates[offset:]
            daily = pd.DataFrame(
                {
                    "date": days,
                    "equity": [100.0, 100.0, 108.0][offset:],
                    "cash": [100.0, 100.0, 48.0][offset:],
                    "benchmark": [100.0, 103.0, 105.0][offset:],
                    "market_value": [0.0, 0.0, 60.0][offset:],
                    "fill_count": [0, 0, 1][offset:],
                    "order_records": [0, 0, 1][offset:],
                    "modeled_slippage_paid": 0.0,
                    "stale_positions": 0,
                    "delisted_positions": 0,
                    "turnover": 0.0,
                    "fees": 0.0,
                    "net_return": [0.0, 0.0, 0.08][offset:],
                    "target_exposure": 1.0,
                }
            )
            stock = "000001.SZ"
            fill = {"date": dates[-1], "signal_date": dates[-2]}
            frames = {
                "daily": daily,
                "trades": pd.DataFrame([dict(fill, symbol=stock, shares=5, cash_flow=-52.0, price=10.0, fee=2.0)]),
                "orders": pd.DataFrame(
                    [
                        dict(
                            fill,
                            stock=stock,
                            status="filled",
                            reason="",
                            side="BUY",
                            industry="C39",
                            requested_shares=5,
                            filled_shares=5,
                            target_weight=0.5,
                            open=10.0,
                            modeled_slippage_paid=0.0,
                            possible_risk_warning_boundary=False,
                        )
                    ]
                ),
                "positions": pd.DataFrame(
                    [
                        {
                            "date": dates[-1],
                            "stock": stock,
                            "industry": "C39",
                            "shares": 5,
                            "mark_price": 12.0,
                            "mark_date": dates[-1],
                            "market_value": 60.0,
                            "mark_is_stale": False,
                        }
                    ]
                ),
            }
            for name, frame in frames.items():
                filename = f"{path}/{name}.parquet"
                row["files"][filename] = _save(root / filename, frame.assign(run_id=study_id))
            rows.append(row)
        name = f"arm_{arm}.json"
        digests[name] = _save(root / "reports" / name, {"run_id": study_id, "rows": rows})
    report.update(profiles=profiles)
    study = dict(report, run_id=study_id, files=digests)
    report["study_digest"] = _save(root / "reports/summary.json", study)
    _save(
        root / "status.json", {"run_id": study_id, "status": "completed", "report_sha256": report["study_digest"]}
    )
    monkeypatch.setattr(adaptive_portal, "report", lambda run_id: report)
    return root, run_id


def test_reconciles_cash_prefix_pnl_and_same_start_benchmark(archive):
    _, run_id = archive
    data = api.replay(f"run={run_id}&arm=A18&offset=1&compare=none")
    assert data["dates"] == ["2026-05-18", "2026-05-19", "2026-05-20"]
    assert data["benchmark"] == [1.0, 1.03, 1.05]
    assert [c["id"] for c in data["curves"]] == ["A0", "A18"]
    assert data["curves"][1]["nav"] == [1.0, 1.0, 1.08]
    assert len(data["ledger"]["days"]) == 2
    assert data["ledger"]["pnl"][0]["pnl"] == 8
    assert data["ledger"]["orders"][0]["fee"] == 2
    assert api.replay("cost=stress&compare=none")["cost"] == "stress"
    with pytest.raises(api.latent_api.RouteError, match="起点"):
        api.replay("offset=2&compare=none")


@pytest.mark.parametrize(
    "filename",
    [
        "reports/summary.json",
        "reports/arm_A18.json",
        "backtests/oos_2/A0_00_double/daily.parquet",
        "backtests/oos_2/A18_01_double/positions.parquet",
        "backtests/oos_2/A18_01_double/trades.parquet",
    ],
)
def test_tampered_file_never_degrades_to_a_different_ledger(archive, filename):
    root, _ = archive
    (root / filename).write_bytes(b"invalid")
    out = []
    api.handle_get(SimpleNamespace(_json=lambda *args: out.append(args)), "arm=A18&offset=1&compare=none")
    assert out[0][0] == 409
    assert "ledger" not in out[0][1]
