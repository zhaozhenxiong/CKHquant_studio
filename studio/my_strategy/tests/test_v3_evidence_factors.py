"""No vendor, account or production directories. Synthetic action and cutoff checks."""

import pandas as pd
import pytest

from my_strategy.research_workbench import v3_evidence_factors as fx


def _mock_cdr(tmp_path, monkeypatch):
    path = tmp_path / "source.pdf"
    path.write_bytes(b"reviewed disclosure")
    source = ("2024-05-18", "2024-05-23", "2024-05-24", 2.835, 0.2798, path.name, fx.dd.sha(path))
    monkeypatch.setitem(fx.NOTICES, fx.CDR, [source])
    monkeypatch.setitem(fx.DISCLOSURES, path.name, "https://example.org/announcement.pdf")
    action = {"cqr": source[2], "djr": source[1], "fh_sh": "2.835"}
    row = {
        "SECUCODE": fx.CDR,
        "NOTICE_DATE": source[0],
        "EQUITY_RECORD_DATE": source[1],
        "EX_DIVIDEND_DATE": source[2],
        "BONUS_IT_RATIO": None,
        "BONUS_RATIO": None,
        "PRETAX_BONUS_RMB": 2.835,
    }
    fx.write_json(
        tmp_path / f"{fx.CDR}.earnings.json",
        {"success": True, "result": {"pages": 1, "count": 1, "data": [row]}},
    )
    dates = pd.to_datetime(["2020-10-29", source[1], source[2]])
    t = pd.DataFrame(index=dates)
    for key in fx.PRICE:
        t[key] = [10.0, 40.03, 39.50]
        t["adjusted_" + key] = [10.0, 40.03, 39.78]
    t["action"] = [{}, {}, action]
    return t, pd.DataFrame({"preclose": [39.75]}, index=dates[-1:])


def test_depositary_uses_diluted_per_certificate_amount(tmp_path, monkeypatch):
    frame, ref = _mock_cdr(tmp_path, monkeypatch)
    evidence = fx._events(tmp_path, fx.CDR, frame, ref, {})
    assert evidence[0]["hfq_factor"] == pytest.approx(40.03 / (40.03 - 0.2798))
    assert evidence[0]["previous_factor"] == 1
    assert evidence[0]["deduction_per_unit"] != evidence[0]["paid_per_ten"] / 10


@pytest.mark.parametrize("issue", ["document", "anchor", "ex_price", "same_day_action", "vendor_scale"])
def test_cdr_unproven_or_conflicting_inputs_stop(tmp_path, monkeypatch, issue):
    frame, ref = _mock_cdr(tmp_path, monkeypatch)
    if issue == "document":
        (tmp_path / "source.pdf").write_bytes(b"altered")
    if issue == "anchor":
        frame.iloc[0, frame.columns.get_loc("adjusted_low")] = 9.0
    if issue == "ex_price":
        ref.iloc[0, 0] = 39.76
    if issue == "same_day_action":
        frame.action.iloc[-1]["djr"] = "2024-05-24"
    if issue == "vendor_scale":
        frame.iloc[-1, frame.columns.get_loc("adjusted_high")] = 42.0
    with pytest.raises(ValueError):
        fx._events(tmp_path, fx.CDR, frame, ref, {})


def test_only_effective_events_and_empty_keys_permitted():
    days = pd.date_range("2024-06-03", periods=4)
    bars = pd.DataFrame(
        {
            "stock": fx.STEEL,
            "date": days,
            "adjusted_verified": [False, False, False, True],
            "trade_close": 10.0,
            "close": [None, None, None, 12.0],
        }
    )
    chain = [
        {
            "stock": fx.STEEL,
            "published": "2024-05-22",
            "effective": "2024-06-03",
            "hfq_factor": 1.1,
            "sha256": "a",
        },
        {
            "stock": fx.STEEL,
            "published": "2024-06-04",
            "effective": "2024-06-05",
            "hfq_factor": 1.2,
            "sha256": "b",
        },
    ]
    output = fx._expand(bars, chain)
    assert output.hfq_factor.tolist() == [1.1, 1.1, 1.2]
    assert output.source_sha256.tolist() == ["a", "a", "b"]
    with pytest.raises(ValueError):
        fx._expand(bars, chain[1:])
    with pytest.raises(ValueError):
        fx._expand(bars, [chain[0], dict(chain[1], published="2024-06-06")])
    with pytest.raises(ValueError):
        fx._expand(bars.assign(close=11.0), chain)


def test_no_second_attempt_after_refusal(tmp_path, monkeypatch):
    records = []
    monkeypatch.setattr(fx, "sleep", lambda _: None)
    monkeypatch.setattr(fx, "_catalog", lambda: {"a": "https://example.org/a", "b": "https://example.org/b"})

    def refused(self, url, **kwargs):
        records.append(url)
        return type("Reply", (), {"status_code": 403, "content": b"refused"})()

    monkeypatch.setattr(fx.requests.Session, "get", refused)
    initial = fx.collect(tmp_path)
    assert initial["a"]["status"] == 403 and initial["b"]["status"] is None
    assert fx.collect(tmp_path) == initial and len(records) == 1
