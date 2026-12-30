"""Offline risk-state boundaries and independent release invariants."""

import pandas as pd
import pytest

from my_strategy.research_workbench import v3_evidence_data as data
from my_strategy.research_workbench import v3_evidence_view as view
from my_strategy.research_workbench import v3_evidence_warnings as warnings
from my_strategy.research_workbench import v3_history_monitor as monitor
from my_strategy.research_workbench import v3_warning_archive as archive
from my_strategy.research_workbench import v3_warning_daily as daily


@pytest.mark.parametrize(
    ("name", "status"),
    [
        ("＊ＳＴ海", "*ST"),
        (" ST  股份", "ST"),
        ("退市甲", "delisting"),
        ("乙退", "delisting"),
        ("中证", "normal"),
        ("", "unknown"),
    ],
)
def test_name(name, status):
    assert archive.state(name) == status


def test_explicit_date():
    then = pd.Timestamp("2025-04-25")
    msg = "实施起始日为2025年4月28日。实施后A股简称为*ST甲。"
    assert archive.parse_decision(msg, then)[:2] == (pd.Timestamp("2025-04-28"), "*ST")
    assert archive.parse_decision("申请撤销其他风险警示", then) is None
    assert archive.parse_decision(msg, pd.Timestamp("2025-05-01")) is None
    assert archive.parse_decision(msg + "撤销起始日为2025年4月29日。", then) is None


def test_no_backwards_fill():
    slots = pd.DataFrame({"stock": "600000.SH", "date": pd.date_range("2025-04-23", periods=3)})
    events = pd.DataFrame(
        [
            [
                "600000.SH",
                slots.date[1],
                "ST",
                "s",
                "https://www.sse.com.cn/",
                "b" * 64,
                slots.date[1] + pd.Timedelta(hours=10),
            ]
        ],
        columns=warnings.FIELDS,
    )
    out = warnings.panel(slots, events)
    assert list(out.warning_open) == ["unknown", "unknown", "ST"]
    assert list(out.warning_close) == ["unknown", "ST", "ST"]
    with pytest.raises(ValueError):
        warnings.panel(slots, pd.concat([events, events]))


@pytest.mark.parametrize("batch", ["..", "../capture", "20260102-000000-1111/222", ""])
def test_batch_boundary(batch):
    with pytest.raises(ValueError):
        data.folder(batch)


def test_weekend_collection(monkeypatch):
    calls = []

    def get(d):
        calls.append(d)
        return {"as_of": d, "event_count": 1, "status": "partial" if d.endswith("07") else "completed"}

    monkeypatch.setattr(daily, "collect", get)
    result = monitor._collect_closed_days(
        "2025-06-05", "2025-06-09", {"as_of": "2025-06-06", "status": "completed"}
    )
    assert calls == ["2025-06-06", "2025-06-07", "2025-06-08"]
    assert result["failed_days"] == ["2025-06-07"]
    assert result["status"] == "partial"
    assert monitor._collect_closed_days("2025-06-09", "2025-06-09") == {"status": "pending"}


def test_sealed_warning_tamper(tmp_path):
    path = tmp_path / "proof"
    path.write_bytes(b"abc")
    digest = view.rt.checksum(path)
    view._verify(path, digest)
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError):
        view._verify(path, digest)


def test_old_overlay():
    rows = [{"date": "2025-01-01", "score": 0.5}]
    view.annotate({}, rows, symbol="000001.SZ")
    assert "warning" not in rows[0]
    assert view.load({"data": {}}) is None
