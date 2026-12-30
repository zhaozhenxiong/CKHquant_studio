"""Small independent sealed score fixtures for point-in-time display."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import v3_stock_scores as view

SYMBOL = "000002.SZ"
DATES = ["2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06", "2025-03-07", "2025-12-30"]


@pytest.fixture
def paths(tmp_path):
    models = []
    panel = []
    states = []
    market = []
    for i, day in enumerate(DATES):
        fold = "live" if i == 5 else "oos_1"
        if i in (1, 2):
            prior = np.eye(11)[i - 1].tolist()
            models.append(
                {
                    "date": day,
                    "max_label_end": DATES[i - 1],
                    "sources": view.fusion.SOURCES,
                    "evolution": [{"weights": prior}],
                }
            )
        state = {
            "date": pd.Timestamp(day),
            "fold": fold,
            "risk": 0.15,
            "state": "上涨",
            "feedback_days": i,
            "feedback_through": pd.Timestamp(DATES[i - 1]) if i else pd.NaT,
            "fit_through": pd.Timestamp(models[-1]["max_label_end"]) if models else pd.NaT,
        }
        state.update({k: 0.0 for k in view.MARKET})
        state.update({"skill_" + k: 50.0 for k in view.fusion.NAMES})
        states.append(state)
        for n in range(1, 6):
            stock = f"{n:06d}.SZ"
            market.append(
                {
                    "stock": stock,
                    "date": pd.Timestamp(day),
                    "signal_eligible": n != 5 and not (i == 3 and stock == SYMBOL),
                    "industry": "A" if n < 4 else "B",
                }
            )
            if stock == SYMBOL and i == 3:
                continue
            value = 0.5 if n < 4 else 0.6
            raw = {
                "date": pd.Timestamp(day),
                "fold": fold,
                "stock": stock,
                "state": "上涨",
                "train_end": pd.Timestamp("2025-01-03"),
                "rag_case_ids": None,
                "rag_latest_label_end": pd.NaT,
            }
            raw.update({k: 0.2 for k in view.fusion.SOURCES})
            raw.update({k: 1.0 for k in view.fusion.CONFIDENCE})
            raw.update(
                {
                    "knn": value,
                    "multi": value / 2,
                    "rag": np.nan,
                    "rag_confidence": np.nan,
                    "V3-14": np.nan if i == 0 else value if i == 1 else value / 2,
                    "V3-04": value * 0.75,
                }
            )
            panel.append(raw)
    files = {
        "scores": pd.DataFrame(panel),
        "market": pd.DataFrame(market),
        "states": pd.DataFrame(states),
        "benchmark": pd.DataFrame({"date": pd.to_datetime([*DATES, "2025-05-06"])}),
    }
    paths = {k: tmp_path / (k + ".parquet") for k in files}
    for k, frame in files.items():
        frame.to_parquet(paths[k], index=False)
    paths["training"] = tmp_path / "training.json"
    paths["training"].write_text(json.dumps({"fusion": {"models": models}}), encoding="utf-8")
    return paths


def test_fit_switch_tiebreaking_eligibility_and_gaps(paths):
    result = view.build(paths, SYMBOL, DATES[0], DATES[-1], "V3-14")
    json.dumps(result, allow_nan=False)
    early, first, second, excluded, after, live = result["history"]
    assert early["status"] == "not_fitted" and early["score"] is None
    assert first["verified"] and first["score"] == 0.5 and first["weights"]["knn"] == 1
    assert first["rank"] == 3 and first["rank_min"] == 2 and first["rank_max"] == 4
    assert first["pool_size"] == 4 and first["ties"] == 3 and first["industry_rank"] == 2
    assert first["industry_size"] == 3 and first["industry_ties"] == 3
    assert second["score_change"] == -0.25 and second["rank_change"] == 0 and second["weights"]["multi"] == 1
    assert second["contributions"]["multi"] == 0.25 and second["components"]["rag"] is None
    assert not excluded["eligible"] and excluded["rank"] is None
    assert not any(row["previous_date"] for row in (after, live))
    assert result["gaps"] == [{"after": DATES[-2], "before": DATES[-1]}]
    assert view.build(paths, SYMBOL, DATES[2], DATES[2], "V3-14")["history"][0]["score_change"] == -0.25


def test_missing_or_not_active_never_invents_scores(paths):
    assert view.build(paths, SYMBOL, "2025-04-01", "2025-04-30", "V3-14")["history"] == []
    assert view.build(paths, "999999.SZ", DATES[0], DATES[-1], "V3-14")["history"] == []
    result = view.build(paths, SYMBOL, DATES[0], DATES[1], "V3-04")
    first = result["history"][0]
    assert first["verified"] and first["weights"]["knn"] == 0.5 and first["weights"]["rag"] == 0
    assert first["rag_case_ids"] == [] and len(first["scores"]) == 14
    with pytest.raises(ValueError, match="策略"):
        view.build(paths, SYMBOL, DATES[0], DATES[-1], "A18")


@pytest.mark.parametrize(
    ("name", "field", "value", "reason"),
    [
        ("scores", "train_end", pd.Timestamp(DATES[1]), "时点"),
        ("scores", "V3-14", 0.2, "贡献"),
        ("states", "feedback_through", pd.Timestamp(DATES[1]), "成熟"),
        ("states", "fit_through", pd.Timestamp(DATES[1]), "门控"),
    ],
)
def test_rejects_future_and_score_drift(paths, name, field, value, reason):
    frame = pd.read_parquet(paths[name])
    mask = frame.date.eq(pd.Timestamp(DATES[1]))
    frame.loc[mask, field] = value
    frame.to_parquet(paths[name])
    with pytest.raises(ValueError, match=reason):
        view.build(paths, SYMBOL, DATES[0], DATES[-1], "V3-14")
