from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import rag_expert_fusion_inputs as inputs


def test_development_read_bound_rejects_sealed_dates():
    assert inputs._slice("2026-04-01", "2026-07-28") == [
        ("date", ">=", pd.Timestamp("2026-04-01")), ("date", "<=", pd.Timestamp("2026-07-28")),
    ]
    for start, end in (("2026-04-01", "2026-07-29"), ("2025-03-01", "2025-03-05"),
                       ("2026-04-03", "2026-04-01")):
        with pytest.raises(ValueError, match="开发日期范围"):
            inputs._slice(start, end)


def test_component_respects_calibrated_values_ties_and_invalid_quantiles():
    day = pd.Timestamp("2025-03-03")
    archive = pd.DataFrame({
        "date": [day] * 4,
        "knn_q10": [-.01, -.01, -.01, -.01],
        "knn_q50": [.01, .01, .03, .05],
        "knn_q90": [.02, .02, .04, .04],
        "knn_raw_q50": [.10, -.25, .01, 1.0],
        "knn_rank": [.5, .5, 1.0, np.nan],
    })
    scores = inputs._decision_component(archive, "knn")
    np.testing.assert_allclose(scores.to_numpy(), [.01, .01, .03, np.nan], equal_nan=True)
    archive.loc[0, "knn_rank"] = 1.0
    with pytest.raises(ValueError, match="无法复现"):
        inputs._decision_component(archive, "knn")


def test_retrieval_timing_reads_numeric_development_only(tmp_path: Path):
    folder = tmp_path / "data_snapshots"
    folder.mkdir()
    p = folder / "neighbor-evidence.parquet"
    table = pd.DataFrame({
        "mode": ["numeric", "numeric", "mixed"],
        "date": pd.to_datetime(["2026-07-28", "2026-07-29", "2026-07-28"]),
        "neighbor_date": pd.to_datetime(["2026-07-10"] * 3),
        "neighbor_label_end": pd.to_datetime(["2026-07-27", "2026-07-30", "2026-07-29"]),
    })
    table.to_parquet(p, index=False)
    proof = inputs._retrieval_timing(tmp_path, "2026-07-28", "2026-07-28")
    assert proof["strict_label_maturity"] is True and proof["audited_numeric_neighbors"] == 1
    table.loc[0, "neighbor_label_end"] = pd.Timestamp("2026-07-28")
    table.to_parquet(p, index=False)
    with pytest.raises(ValueError, match="成熟标签"):
        inputs._retrieval_timing(tmp_path, "2026-07-28", "2026-07-28")


def test_archive_identity_cannot_open_another_fold_or_duplicate_security():
    with pytest.raises(ValueError, match="授权开发范围"):
        inputs._assert_window({"period": "historical_replay", "evaluation_start": "2025-03-03",
                               "evaluation_end": "2025-09-30"}, "oos_1", "2025-03-03", "2025-09-30")
    rows = pd.DataFrame({"stock": ["600000.SH"] * 2, "date": pd.to_datetime(["2025-03-03"] * 2)})
    with pytest.raises(ValueError, match="唯一且有效"):
        inputs._assert_keys(rows, "test")
