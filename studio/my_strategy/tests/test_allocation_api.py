"""Portfolio research is a read-only, same-development projection."""

from hashlib import sha256
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy import research_workbench
from my_strategy.research_workbench import allocation_api as api, cli

DEV = "1-trend-development-x"
ATTR = "2-allocation-attribution-x"
STUDY = {"run_id": "3-allocation-study-x", "development_id": DEV, "start": "2025-03-03",
         "end": "2026-05-13", "development_only": True}


@pytest.fixture()
def archive(tmp_path, monkeypatch):
    monkeypatch.setattr(api.latent_api, "RUNS", tmp_path)
    monkeypatch.setattr(research_workbench, "allocation_evolution",
                        SimpleNamespace(dashboard=lambda: STUDY.copy()), raising=False)
    return tmp_path


def _save(root, name, task, **fields):
    folder = root / name
    (folder / "reports").mkdir(parents=True, exist_ok=True)
    raw = json.dumps({"run_id": name, "round_id": "round", "development_only": True, **fields}).encode()
    (folder / "reports/summary.json").write_bytes(raw)
    digest = sha256(raw).hexdigest()
    (folder / "metadata.json").write_text(json.dumps({
        "run_id": name, "config": {}, "task": task, "config_hash": api.allocation_inputs.ab.stable_hash({})}))
    (folder / "status.json").write_text(json.dumps({
        "status": "completed", "run_id": name, "report_sha256": digest}))
    return digest


def _make(root, **patch):
    digest = _save(root, DEV, "trend-development")
    row = dict(development_id=DEV, development_sha256=digest, start=STUDY["start"], end=STUDY["end"],
               sessions=290, rebalance_count=24, changed_count=10, replaced_slots=22, total_slots=192,
               arms={}, decay={}, periods=[], risks={}, unrelated="omit")
    _save(root, ATTR, "allocation-attribution", **{**row, **patch})


def test_missing_and_completed_reports_never_create_artifacts(archive):
    assert api.overview() == {"evolution": STUDY, "attribution": {}, "warnings": []}
    assert not list(archive.iterdir())
    _make(archive)
    before = list(archive.rglob("*"))
    view = api.overview()
    assert view["attribution"]["run_id"] == ATTR
    assert "unrelated" not in view["attribution"]
    assert not view["warnings"]
    assert list(archive.rglob("*")) == before


@pytest.mark.parametrize("name", [ATTR, DEV])
def test_corrupt_report_never_replaces_valid_independent_study(archive, name):
    _make(archive)
    (archive / name / "reports/summary.json").write_text("{}")
    view = api.overview()
    assert view["evolution"] == STUDY
    assert view["warnings"] and not view["attribution"]


@pytest.mark.parametrize("changed", [
    {"development_only": False}, {"development_sha256": "0" * 64},
    {"round_id": "other"}, {"start": "2025-03-04"}, {"development_id": "../outside"},
    {"arms": {"multi": {"net_return": float("nan")}}},
])
def test_incompatible_or_incomplete_attribution_hidden(archive, changed):
    _make(archive, **changed)
    view = api.overview()
    assert view["evolution"] == STUDY and view["attribution"] == {}


def test_attribution_can_stand_alone_but_not_mix_with_different_development(archive, monkeypatch):
    _make(archive)
    evolution = research_workbench.allocation_evolution
    monkeypatch.setattr(evolution, "dashboard", lambda: dict(STUDY, development_id="other"))
    assert not api.overview()["attribution"]
    monkeypatch.setattr(evolution, "dashboard", lambda: dict(STUDY, development_only=False))
    view = api.overview()
    assert view["attribution"]["development_id"] == DEV
    assert not view["evolution"] and view["warnings"]


def test_route_refuses_caller_selected_run_and_exposes_only_read_result(archive):
    _make(archive)
    calls = []
    request = SimpleNamespace(_local_request=lambda: True, _json=lambda *args: calls.append(args),
                              path="/api/allocation?run_id=other")
    cli.WorkbenchHandler.do_GET(request)
    assert calls.pop()[0] == 400
    request.path = "/api/allocation"
    cli.WorkbenchHandler.do_GET(request)
    assert calls == [(200, api.overview())]
    for path in ("/allocation.js", "/allocation.css"):
        assert (cli.WEB_ROOT / cli.STATIC[path][0]).is_file()


def test_close_pnl_includes_fees_stale_marks_and_fully_sold_positions():
    days = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]
    daily = pd.DataFrame({"date": days, "equity": [500, 510, 510, 498]})
    positions = pd.DataFrame([dict(date=d, stock="X", mark_date=days[1], market_value=110, shares=10)
                              for d in days[1:3]])
    trades = pd.DataFrame([
        dict(date=days[1], signal_date=days[0], symbol="X", position_before=0, position_after=10,
             fee=1, price=9.9, cash_flow=-100),
        dict(date=days[3], signal_date=days[2], symbol="X", position_before=10, position_after=0,
             fee=1, price=9.9, cash_flow=98),
    ])
    booked = api._settlements(daily, positions, trades)
    assert booked[days[0]] == []
    assert booked[days[1]][0]["pnl"] == 10
    assert booked[days[2]][0]["pnl"] == 0 and booked[days[2]][0]["mark_date"] == days[1]
    sale = booked[days[3]][0]
    assert sale["pnl"] == -12 and sale["quantity"] == -10 and sale["shares"] == 0
    with pytest.raises(ValueError, match="权益"):
        api._settlements(daily, positions, trades.iloc[:1])
    with pytest.raises(ValueError, match="时点"):
        api._settlements(daily, positions, trades.assign(signal_date=trades.date))
    with pytest.raises(ValueError, match="重复"):
        api._settlements(daily, pd.concat([positions, positions]), trades)
