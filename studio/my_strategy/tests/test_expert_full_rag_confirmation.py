from dataclasses import asdict
from datetime import datetime

import pandas as pd
import pytest

from my_strategy.research_workbench import expert_full_rag_confirmation as confirmation
from my_strategy.research_workbench.runner import write_json


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    from my_strategy.research_workbench import expert_full_rag_round

    now = {"stamp": datetime.fromisoformat("2026-12-09T13:00:00+08:00")}
    days = pd.bdate_range("2026-12-07", "2026-12-15")
    root = tmp_path / "round-test"
    root.mkdir()
    numbers = confirmation.study.BASELINE
    record = {"run_id": root.name, "selection_sha256": "d" * 64, "frozen_at": now["stamp"].isoformat(),
              "first_session": "2026-12-10", "confirmation_sessions": 2,
              "incumbent": {"params": numbers, "source_run_id": "incumbent"}, "selected": {
                  "source_run_id": "candidate",
                  "max_fit_end": "2026-07-28",
                  "params": numbers | {"rag_weight_pct": 10},
              }}

    def tape(_, sessions):
        symbols = [f"60000{n}.SH" for n in range(6)]
        ds = sessions[0]
        market = pd.DataFrame({"date": ds, "stock": symbols, "signal_eligible": True, "has_trade_price": True,
                               "trade_open": 10., "trade_close": 10. + (ds.day - 10) / 10.,
                               "provider_preclose": 10., "volume": 5_000_000., "amount": 50_000_000.,
                               "industry": [f"group{i}" for i in range(6)], "board": ["sh_main"] * 6,
                               "suspended": False, "market_status": "tradable", "source": "fixture"})
        scores = market[confirmation.KEYS].assign(knn_rank=[.1, .2, .3, .4, .5, .6], multimodal_rank=.7)
        rag = market[confirmation.KEYS].assign(rag_q50=[.15, .11, .09, .05, .04, .0],
                                             rag_latest_label_end=ds - pd.offsets.BDay())
        return ({"market": market, "status": market[[*confirmation.KEYS, "market_status", "source"]],
                 "roster": pd.DataFrame({"stock": symbols, "delist_date": pd.NaT}),
                 "benchmark": pd.DataFrame({"date": [ds], "daily_return": .001}),
                 "rag": rag, "baseline": scores, "selected": scores}, {
                     "scope": "main_star", "scope_count": len(symbols), "roster_sha256": "e" * 64,
                     "initial_cash": 1_000_000., "expense_model": asdict(confirmation.execution.StudyCostModel()),
                     "experts": {arm: {"online_update_rule": "label_end_strictly_before_signal_date",
                                        "generated_dates": [ds.date().isoformat()]} for arm in confirmation.ARMS},
                 })

    def move(day, hour="17:00:00"):
        now["stamp"] = datetime.fromisoformat(f"{day}T{hour}+08:00")
        return {"schema": "khquant_market_update_v1", "target_date": day, "status": "completed",
                "coverage": {"passed": True}, "raw_db_path": str(tmp_path / "raw.db"), "job_id": "test",
                "finished_at": day + "T16:02:00+08:00"}

    monkeypatch.setattr(expert_full_rag_round, "load", lambda _: record)
    monkeypatch.setattr(confirmation.latent_api, "_run_folder", lambda _: root)
    monkeypatch.setattr(confirmation, "trading_sessions", lambda: days)
    monkeypatch.setattr(confirmation, "_read_tape", tape)
    monkeypatch.setattr(confirmation.clock, "_now", lambda: now["stamp"])
    monkeypatch.setattr(confirmation.clock, "raw_db_path", lambda: tmp_path / "raw.db")
    return root, move


def test_only_same_day_capture_can_complete_and_replay_ledgers(fixture):
    root, close = fixture
    wait = confirmation.advance(root.name, "2026-12-09")
    assert wait["status"] == "waiting" and wait["next_session"] == "2026-12-10"
    day = "2026-12-10"
    assert confirmation.advance(root.name, day, market_update=close(day, "14:00:00"))["observed_sessions"] == 0
    first = confirmation.advance(root.name, day, market_update=close(day))
    assert first["status"] == "collecting" and first["observed_sessions"] == 1
    last = "2026-12-11"
    done = confirmation.advance(root.name, last, market_update=close(last))
    assert done["status"] == "completed"
    report = confirmation.verified_report(root.name)
    assert report["mode"] == "prospective" and report["dates"] == [day, last]
    assert report["baseline"]["double"]["trade_rows"] > 0
    assert report["selected"]["double"]["verification"]["next_session_verified"]
    report["selected"]["double"]["total_return"] += .01
    write_json(root / confirmation.REPORT, report)
    with pytest.raises(ValueError, match="净收益"):
        confirmation.verified_report(root.name)


def test_missing_first_observation_cannot_be_backfilled(fixture):
    root, close = fixture
    day = "2026-12-11"
    assert confirmation.advance(root.name, day, market_update=close(day))["status"] == "blocked"
    assert confirmation.advance(root.name, "2026-12-10")["status"] == "blocked"
    assert not (root / "confirmation-observations").exists()



def test_historical_tape_stays_separate_and_validates_artifact_hashes(fixture, monkeypatch):
    from types import SimpleNamespace

    round_root, _ = fixture
    rehearsal_root = round_root.parent / "rehearsal-test"
    rehearsal_root.mkdir()
    read_day = confirmation._read_tape

    def read_tape(record, sessions):
        batches = [read_day(record, pd.DatetimeIndex([day])) for day in sessions]
        return ({name: batches[0][0][name] if name == "roster" else
                 pd.concat([tables[name] for tables, _ in batches], ignore_index=True)
                 for name in confirmation.TAPE_FILES}, batches[0][1])

    def write_context(*, task, as_of_date, data_version, config):
        write_json(rehearsal_root / "metadata.json", {
            "task": task, "as_of_date": as_of_date, "data_version": data_version, "run_id": rehearsal_root.name,
            "config": config, "config_hash": confirmation.stable_hash(config),
        })
        snapshots = rehearsal_root / "data_snapshots"
        snapshots.mkdir()
        return SimpleNamespace(run_id=rehearsal_root.name, run_dir=lambda: rehearsal_root, subdir=lambda _: snapshots)

    monkeypatch.setattr(confirmation, "_read_tape", read_tape)
    monkeypatch.setattr(confirmation, "create_run_context", write_context)
    monkeypatch.setattr(confirmation.latent_api, "_run_folder", lambda key: round_root.parent / key)
    run = confirmation.rehearse(round_root.name, "2026-12-07", "2026-12-08")
    tables, checked = confirmation.load_historical_tape(run["run_id"])
    assert checked["mode"] == "historical_rehearsal"
    assert checked["candidate"]["params"]["rag_weight_pct"] == 10
    assert len(tables["market"]) == 12
    with pytest.raises((ValueError, confirmation.latent_api.RouteError)):
        confirmation.verified_report(run["run_id"])
    (rehearsal_root / "data_snapshots" / "rag.parquet").write_bytes(b"bad")
    with pytest.raises(ValueError, match="文件摘要"):
        confirmation.verified_rehearsal(run["run_id"])

def test_completed_confirmation_uses_frozen_dates_after_calendar_revision(fixture, monkeypatch):
    root, close = fixture
    for day in ("2026-12-10", "2026-12-11"):
        confirmation.advance(root.name, day, market_update=close(day))
    expected = confirmation.verified_report(root.name)
    monkeypatch.setattr(confirmation, "trading_sessions", lambda: pytest.fail("re-read mutable calendar"))
    assert confirmation.verified_report(root.name) == expected


def test_prospective_checks_derive_facts_and_old_ledgers_cannot_claim_risk(fixture, monkeypatch):
    from my_strategy.research_workbench import expert_lifecycle_checks as checks

    root, close = fixture
    for day in ("2026-12-10", "2026-12-11"):
        confirmation.advance(root.name, day, market_update=close(day))
    record = confirmation._round(root.name)
    report = confirmation.verified_report(root.name)
    fold = {"train": {"last_label_end": "2026-07-20"}, "calibration": {"last_label_end": "2026-07-28"}}
    monkeypatch.setattr(confirmation.panel, "source_scope", lambda _: (None, {"folds": [fold]}, None, None))
    assert all(checks.prospective_checks(report, record).values())
    fold["calibration"]["last_label_end"] = "2026-12-10"
    assert not checks.prospective_checks(report, record)["no_leakage"]
    fold["calibration"]["last_label_end"] = "2026-07-28"
    report.pop("decision_evidence_schema")
    report["artifacts"] = [row for row in report["artifacts"] if not row["path"].split("/")[-1].startswith("decision_")]
    for arm in confirmation.ARMS:
        for cost in confirmation.COSTS:
            report[arm][cost].pop("risk_verification")
    write_json(root / confirmation.REPORT, report)
    legacy = confirmation.verified_report(root.name)
    result = checks.prospective_checks(legacy, record)
    assert result["cash"] and result["independent_oos"] and not result["risk_constraints"]


def test_v2_same_day_implementation_change_invalidates_observation(fixture, monkeypatch):
    root, close = fixture
    record = confirmation._round(root.name)
    record["selection_policy"] = confirmation.policy.freeze()
    record["selected"]["weight_policy"] = confirmation.policy.VERSION
    monkeypatch.setattr(confirmation.policy, "implementation", lambda: "another")
    day = "2026-12-10"
    result = confirmation.advance(root.name, day, market_update=close(day))
    assert result["policy_changed"] and result["status"] == "blocked"
    assert not (root / "confirmation-observations").exists()


def test_v2_seals_both_real_cost_arms_and_reconciles_all_three_ledger_sets(fixture, monkeypatch):
    from my_strategy.model_registry import expert_full_rag_release as release
    from my_strategy.research_workbench import expert_lifecycle_checks as checks

    root, close = fixture
    record = confirmation._round(root.name)
    record.update(selection_policy=confirmation.policy.freeze(), confirmation_sessions=20)
    record["selected"]["weight_policy"] = confirmation.policy.VERSION
    record["selected"]["params"]["knn_weight_pct"] = 0
    record["incumbent"]["params"] = dict(record["incumbent"]["params"], knn_weight_pct=60)
    sessions = pd.bdate_range("2026-12-10", periods=20)
    monkeypatch.setattr(confirmation, "trading_sessions", lambda: sessions)
    for day in sessions.strftime("%Y-%m-%d"):
        result = confirmation.advance(root.name, day, market_update=close(day))
    assert result["status"] == "completed"
    report = confirmation.verified_report(root.name)
    assert report["costs"] == {"normal": 1., "double": 2., "stress": 3.}
    assert report["baseline"]["stress"]["trade_rows"] and report["selected"]["stress"]["trade_rows"]
    assert report["observations"][0]["implementation"] == record["selection_policy"]["implementation"]
    # The only active leg has identical ranks in the fixture. Zero KNN cannot bypass the quality gate.
    assert not checks._knn_dispersion_verified(root, report)
    assert not release._prospective_returns(report)["promotion_gate"]["passed"]
    report["selected"]["stress"]["max_drawdown"] -= .1
    write_json(root / confirmation.REPORT, report)
    with pytest.raises(ValueError, match="风险比"):
        confirmation.verified_report(root.name)
