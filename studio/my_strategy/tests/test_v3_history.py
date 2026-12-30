"""Checks for isolated historical reconstruction and read-side guards."""

import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import v3_history as history
from my_strategy.research_workbench import v3_history_data as data
from my_strategy.research_workbench import v3_history_feedback as feedback
from my_strategy.research_workbench import v3_history_monitor as monitor
from my_strategy.research_workbench import v3_stock_structure as chart

DATE = pd.Timestamp("2026-05-25")
KEY = {"stock": "000001.SZ", "date": DATE}
PRICE = {"open": 10.0, "close": 11.0, "low": 9.0, "high": 11.0, "volume": 10000.0, "amount": 100000.0}


@pytest.mark.parametrize(
    "delta,approved",
    [
        ({}, True),
        ({"volume": 10050, "amount": 99950}, True),
        ({"volume": 10051}, False),
        ({"amount": 99949}, False),
        ({"close": 10.99}, False),
        ({"open": 12}, False),
    ],
)
def test_reconcile(delta, approved):
    issues = pd.DataFrame([{**KEY, **{"ref_" + k: v for k, v in (PRICE | delta).items()}}])
    quotes = pd.DataFrame([{**KEY, **PRICE, "source": "Tencent.newfqkline.day"}])
    stopped = quotes.assign(tradestatus=0, source=data.ev.PROVIDER)
    factors = pd.DataFrame(
        [{"stock": KEY["stock"], "effective_date": DATE + pd.Timedelta(days=1), "hfq_factor": 2.0}]
    )
    result = data.reconcile(issues, quotes, stopped.iloc[:0], factors)
    assert result.resolution.iloc[0] == ("confirmed" if approved else "conflict")
    assert result.hfq_factor.isna().all()
    with pytest.raises(ValueError, match="停牌"):
        data.reconcile(issues, quotes, stopped, factors)


def test_effective_factor_only():
    raw = {
        **KEY,
        **{"trade_" + k: PRICE[k] for k in data.dd.PRICES},
        "volume": PRICE["volume"],
        "amount": PRICE["amount"],
    }
    bars = pd.DataFrame(
        [
            {
                **raw,
                "has_trade_price": True,
                "reference_verified": True,
                "adjusted_verified": False,
                "industry": "unknown",
                "list_date": pd.Timestamp("2005-01-01"),
                "market_status": None,
                "signal_eligible": False,
                **{k: np.nan for k in data.dd.PRICES},
            }
        ]
    )
    proof = pd.DataFrame(
        [
            {
                **raw,
                **{k: 2 * PRICE[k] for k in data.dd.PRICES},
                "hfq_factor": 2.0,
                "factor_effective_date": DATE,
                "source_sha256": "a" * 64,
            }
        ]
    )
    with pytest.raises(ValueError):
        data.apply_factors(bars, proof.assign(factor_effective_date=DATE + pd.Timedelta(days=1)))
    with pytest.raises(ValueError):
        data.apply_factors(bars, proof.assign(volume=100))
    data.apply_factors(bars, proof)
    assert bars.close.iloc[0] == 22 and bars.adjusted_verified.all() and not bars.signal_eligible.any()
    with pytest.raises(ValueError):
        data.apply_factors(bars, proof)


def test_nontrading_requires_proof():
    ledger = pd.DataFrame(
        [{**KEY, "resolution": "unavailable", "ref_close": np.nan, "status_source": "", "status_url": ""}]
    )
    proof = pd.DataFrame(
        [
            {
                **KEY,
                "source": "exchange",
                "market_status": "suspended",
                "source_url": "https://example.org/record",
            }
        ]
    )
    result = data.attach_status(ledger, proof)
    assert result.resolution.tolist() == ["suspended"] and ledger.resolution.tolist() == ["unavailable"]
    for invalid in (
        proof.assign(market_status="missing"),
        proof.assign(source_url=""),
        pd.concat([proof, proof]),
    ):
        with pytest.raises(ValueError):
            data.attach_status(ledger, invalid)
    with pytest.raises(ValueError):
        data.attach_status(ledger.assign(ref_close=10), proof)
    with pytest.raises(ValueError):
        data.attach_status(result, proof)


def test_future_feedback():
    for shift in (0, 1):
        with pytest.raises(ValueError, match="未成熟"):
            feedback._step({}, [(DATE + pd.Timedelta(days=shift),)], pd.DataFrame([KEY]))


def test_sealed_closes_win(tmp_path):
    def snapshot(name, dates, prices):
        file = tmp_path / (name + ".parquet")
        pd.DataFrame({"date": pd.to_datetime(dates), "price": prices}).to_parquet(file)
        return {"market": file}

    paths = {
        **snapshot("latest", ["2026-12-25", "2026-12-29"], [99, 3]),
        "archive": snapshot("historical", ["2026-12-25", "2026-12-28"], [1, 99]),
        "cutover": "2026-12-28",
        "daily_files": {"2026-12-28": snapshot("prior", ["2026-12-28"], [2])},
    }
    assert chart._series(paths, "market", []).price.tolist() == [1, 2, 3]
    assert chart._series(paths, "market", [("date", "<", pd.Timestamp("2026-12-28"))]).price.tolist() == [1]


def test_version_guards(monkeypatch, tmp_path):
    monkeypatch.setattr(history, "INDEX", tmp_path / "index.json")
    n = {
        "as_of": "2026-12-29",
        "policy": "p",
        "model_id": "m",
        "market": {"files": {"roster": "r", "calendar": "c"}},
    }
    assert history.active(n) is None
    history.INDEX.write_text("{}", encoding="utf8")
    doc = {"as_of": "2026-12-28", "policy": "p", "model": "m", "calendar": "c", "roster": "r"}
    monkeypatch.setattr(history, "load", lambda p: (doc, {}))
    assert history.active(n)[0]["model"] == "m"
    for key in ("model_id", "policy", "as_of"):
        assert history.active({**n, key: "0"}) is None
    with pytest.raises(ValueError):
        history._folder("../data")
    history._verified(history.INDEX, history.rt.checksum(history.INDEX), 1, 2, 3)
    with pytest.raises(ValueError):
        history._verified(history.INDEX, "0" * 64, 1, 2, 3)


def test_live_monitor_does_not_change_account(monkeypatch, tmp_path):
    index = tmp_path / "index.json"
    index.write_text("{}", encoding="utf8")
    monkeypatch.setattr(history, "INDEX", index)
    monkeypatch.setattr(monitor, "LATEST", tmp_path / "monitor" / "latest.json")
    report = {"run_id": "123", "date": "2026-12-29"}
    assert monitor.status(report)["status"] == "pending"
    monkeypatch.setattr(monitor, "check", lambda r: {"status": "verified"})
    assert monitor.record(report) == monitor.status(report)
    assert monitor.status(dict(report, run_id="456"))["status"] == "pending"
    index.write_text(json.dumps({"v": 2}), encoding="utf8")
    assert monitor.status(report)["status"] == "pending"

    def fail(report):
        raise ValueError("broken chain")

    monkeypatch.setattr(monitor, "check", fail)
    assert monitor.record(report)["status"] == "failed"
    assert monitor.status(report)["status"] == "failed"
    assert report == {"run_id": "123", "date": "2026-12-29"}
