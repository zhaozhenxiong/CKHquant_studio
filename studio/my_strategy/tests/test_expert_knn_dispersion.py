"""Candidate concentration is evaluated on verified close observations only."""
from datetime import datetime

import pandas as pd
import pytest

from my_strategy.research_workbench import expert_full_rag_confirmation as confirmation
from my_strategy.research_workbench import expert_lifecycle_checks as checks


def _round(root, groups):
    days = pd.bdate_range("2026-01-05", periods=len(groups)).strftime("%Y-%m-%d").tolist()
    observations = []
    for day, count in zip(days, groups, strict=True):
        folder = root / "confirmation-observations" / day
        folder.mkdir(parents=True)
        rank = [.5] * count + [.6 + i / 100 for i in range(10 - count)]
        pd.DataFrame({"date": day, "stock": [str(i) for i in range(10)],
                      "knn_rank": rank}).to_parquet(folder / "selected.parquet")
        pd.DataFrame({"date": [day], "rag_q50": [.01],
                      "rag_latest_label_end": ["2025-12-31"]}).to_parquet(folder / "rag.parquet")
        proof = {"generated_dates": [day], "eligible_tail_rows": 10,
                 "online_update_rule": "label_end_strictly_before_signal_date"}
        observations.append({"session": day, "observed_at": day + "T15:05:00+08:00",
                             "source": {"experts": dict.fromkeys(confirmation.ARMS, proof)}})
    model = {"params": {"knn_weight_pct": 68}, "source_run_id": "test"}
    return {"dates": days, "observations": observations, "candidate": model}


@pytest.mark.parametrize("groups, passed", [
    ([8] * 5, False), ([7] * 5, True), ([8] * 4 + [7] + [9] * 4, True),
    ([7] + [8] * 5 + [7], False), ([9, 8], False), ([7, 9], True),
])
def test_continuous_candidate_ties(tmp_path, groups, passed):
    assert checks._knn_dispersion_verified(tmp_path, _round(tmp_path, groups)) is passed


@pytest.mark.parametrize("defect", ["missing", "duplicate", "nonfinite", "wrong_session", "partial", "no_rank"])
def test_incomplete_rank_evidence_fails_closed(tmp_path, defect):
    report = _round(tmp_path, [1] * 5)
    folder = tmp_path / "confirmation-observations" / report["dates"][2]
    path = folder / "selected.parquet"
    frame = pd.read_parquet(path)
    if defect == "missing":
        path.unlink()
    else:
        if defect == "duplicate":
            frame.loc[0, "stock"] = frame.loc[1, "stock"]
        if defect == "nonfinite":
            frame.loc[0, "knn_rank"] = float("nan")
        if defect == "wrong_session":
            frame.loc[0, "date"] = report["dates"][0]
        if defect == "partial":
            frame = frame.iloc[:-1]
        if defect == "no_rank":
            del frame["knn_rank"]
        frame.to_parquet(path)
    assert not checks._knn_dispersion_verified(tmp_path, report)


def test_six_checks_keep_oos_distinct_from_concentration_and_reject_future(tmp_path, monkeypatch):
    report = _round(tmp_path, [8] * 5)
    model = report["candidate"]
    record = {"selected": model, "incumbent": model, "confirmation_sessions": 5,
              "frozen_at": "2025-12-31T18:00:00+08:00"}
    report.update(incumbent=model, run_id="tmp", locked_at=record["frozen_at"], mode="prospective",
                  decision_evidence_schema=checks.RISK_SCHEMA)
    verified = dict.fromkeys(["cash_verified", "equity_verified", "next_session_verified"], True)
    for arm in confirmation.ARMS:
        report[arm] = dict.fromkeys(confirmation.COSTS, {"verification": verified,
                                                         "risk_verification": {"verified": True}})
    monkeypatch.setattr(confirmation, "verified_report", lambda _: report)
    monkeypatch.setattr(confirmation.latent_api, "_run_folder", lambda _: tmp_path)
    fold = {"train": {"last_label_end": "2025-12-01"}, "calibration": {"last_label_end": "2025-12-30"}}
    monkeypatch.setattr(confirmation.panel, "source_scope", lambda _: (None, {"folds": [fold]}, None, None))
    now = datetime.fromisoformat("2026-01-09T16:00:00+08:00")
    monkeypatch.setattr(confirmation.clock, "_now", lambda: now)
    result = checks.prospective_checks(report, record)
    assert len(result) == 6 and result["independent_oos"] and result["no_leakage"]
    assert not result["risk_constraints"]
    now = now.replace(hour=14)
    assert not checks.prospective_checks(report, record)["independent_oos"]
