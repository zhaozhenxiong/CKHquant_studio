"""Stock-chart evidence keeps model, target, price and raw-ledger layers separate."""

import numpy as np
import pandas as pd

from my_strategy.research_workbench import expert_replay, stock_chart_api


def test_decision_evidence_filters_stock_and_gracefully_marks_old_archives(tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    assert stock_chart_api._decision_evidence(folder, "fusion", "oos_1", "normal", "002436.SZ", "2025-01-01", "2025-02-01")["status"] == "unavailable"
    root = folder / "backtests" / "oos_1"
    root.mkdir(parents=True)
    prefix = root / "fusion_normal"
    pd.DataFrame({"signal_date": ["2025-01-06"], "finite_score_rows": [2], "qualified_candidates": [1],
                  "selected_targets": [1], "max_score": [0.02]}).to_parquet(f"{prefix}_decision_sessions.parquet")
    pd.DataFrame({"signal_date": ["2025-01-06"] * 2, "stock": ["002436.SZ", "600001.SH"],
                  "score": [0.02, 0.01], "score_rank": [1, 2], "target_weight": [0.1, 0.1],
                  "exclusion_reason": ["", ""]}).to_parquet(f"{prefix}_decision_candidates.parquet")
    pd.DataFrame({"signal_date": ["2025-01-06"], "stock": ["002436.SZ"], "side": ["BUY"],
                  "target_weight": [0.1], "desired_shares": [100], "requested_shares": [100],
                  "filled_shares": [100], "order_date": ["2025-01-07"], "order_status": ["filled"],
                  "plan_reason": [""], "order_reason": [""], "execution_price": [10.0],
                  "fill_count": [1], "fill_shares": [100]}).to_parquet(f"{prefix}_decision_operations.parquet")
    evidence = stock_chart_api._decision_evidence(folder, "fusion", "oos_1", "normal", "002436.SZ", "2025-01-01", "2025-02-01")
    assert evidence["status"] == "verified_at_creation"
    assert len(evidence["candidates"]) == len(evidence["operations"]) == 1
    assert evidence["operations"][0]["fill_shares"] == 100


def test_adjusted_price_endpoint_is_not_allowed_on_raw_price_axis(tmp_path):
    folder = tmp_path / "run"
    root = folder / "backtests" / "oos_1"
    root.mkdir(parents=True)
    pd.DataFrame({
        "date": pd.to_datetime(["2025-01-06", "2025-01-07"]), "stock": "002436.SZ",
        "absolute_base_price": [10.0, 11.0], "absolute_label_end": pd.to_datetime(["2025-01-13", "2025-01-14"]),
        "q10": [-0.02, -0.01], "q50": [0.01, 0.02], "q90": [0.04, 0.05],
        "price_q10": [9.8, 10.89], "price_q50": [10.1, 11.22], "price_q90": [10.4, 11.55],
        "target": [0.015, np.nan],
    }).to_parquet(root / "price_seq_lstm_predictions.parquet")
    evidence = stock_chart_api._price_predictions(
        folder, "oos_1", "002436.SZ", "2025-01-01", "2025-01-13", {"target_kind": "absolute_return_5d_close_to_close"},
    )
    assert evidence["status"] == "available" and evidence["raw_chart_overlay_allowed"] is False
    assert evidence["execution_input"] is False and evidence["path_interpolation"] is False
    assert evidence["predictions"][0]["target"] == 0.015 and evidence["predictions"][1]["target"] is None


def test_expert_replay_combines_price_research_across_selected_fold_versions(tmp_path):
    source = tmp_path / "source"
    folds = []
    versions = []
    for fold, day in (("oos_1", "2025-01-06"), ("oos_3", "2026-04-01")):
        root = source / "backtests" / fold
        root.mkdir(parents=True)
        pd.DataFrame({
            "date": pd.to_datetime([day]), "stock": "002436.SZ", "absolute_base_price": [10.0],
            "absolute_label_end": pd.to_datetime([day]), "absolute_target": [0.01], "scored": [True],
            "q10": [-0.02], "q50": [0.01], "q90": [0.04],
            "price_q10": [9.8], "price_q50": [10.1], "price_q90": [10.4], "target": [0.01],
        }).to_parquet(root / "price_seq_lstm_predictions.parquet")
        folds.append({"period": fold, "price_research": {"target_kind": "absolute_return_5d_close_to_close"}})
        versions.append(expert_replay.Version(source, fold, day, day, day, None, source / "unused"))
    evidence = expert_replay._price_research(source, {"folds": folds}, versions, "002436.SZ", "2025-01-01", "2026-11-20")
    assert evidence["status"] == "available" and evidence["execution_input"] is False
    assert [row["time"] for row in evidence["predictions"]] == ["2025-01-06", "2026-04-01"]
    assert expert_replay._price_research(
        source, {"folds": [{"period": "oos_1", "price_research": None}]}, versions[:1], "002436.SZ", "2025-01-01", "2026-11-20",
    )["status"] == "unavailable"
