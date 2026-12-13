import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import evidence_features, evidence_store, evidence_text
from my_strategy.research_workbench import expert_full_rag_evidence as rag
from my_strategy.research_workbench.evidence_build import SCHEMA


@pytest.fixture
def source(tmp_path):
    days = pd.bdate_range("2025-01-02", periods=180)
    calendar = tuple(days.strftime("%Y-%m-%d"))
    path = tmp_path / "evidence.sqlite"
    query_stock = "000001.SZ"
    candidates = {query_stock: (135, .99), "000002.SZ": (100, .01), "600001.SH": (105, .03),
                  "688001.SH": (164, .80)}
    metadata = {
        "status": "ready", "revision": "evidence-revision", "run_id": "evidence-run",
        "latest_date": calendar[-1], "price_basis": "unadjusted",
    }
    with sqlite3.connect(path) as conn:
        conn.executescript(SCHEMA)
        conn.execute(f"PRAGMA application_id={evidence_store.APPLICATION_ID}")
        conn.execute(f"PRAGMA user_version={evidence_store.SCHEMA_VERSION}")
        conn.execute("INSERT INTO manifest VALUES (1, ?)", (json.dumps(metadata),))
        conn.executemany("INSERT INTO sessions VALUES (?, 100)", ((day,) for day in calendar))
        for ordinal, (stock, (anchor, _)) in enumerate(candidates.items()):
            prices = 20 + .04 * np.arange(len(days)) + np.sin(np.arange(len(days)) * .21 + ordinal)
            bars = pd.DataFrame({
                "stock": stock, "date": calendar, "open": prices - .1, "high": prices + .3,
                "low": prices - .4, "close": prices, "volume": 1_000. + 100 * np.sin(np.arange(len(days))),
                "has_trade_price": True, "corporate_action": False,
            })
            conn.execute("INSERT INTO symbol_inputs VALUES (?, ?, ?)", (stock, len(bars), evidence_store._pack_bars(bars)))
            for number in ((anchor, 170) if stock == query_stock else (anchor,)):
                case, = [
                    row for row in evidence_features.build_symbol_cases(bars, calendar, {}, anchor=calendar[number])
                    if row["window"] == 60
                ]
                conn.execute("INSERT INTO cases VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                    stock, 60, case["start"], case["end"], np.asarray(case["vector"], dtype="<f4").tobytes(),
                    evidence_text.encode_text(case["summary"], case["tags"]).tobytes(),
                    json.dumps(case["tags"]), case["summary"], "{}", "{}", "test", "test",
                ))
    keys = pd.DataFrame({
        "stock": [query_stock, query_stock, "600999.SH"],
        "date": days[[170, 177, 177]],
    })
    panel = pd.concat([
        pd.DataFrame([
            {"stock": stock, "date": days[anchor], "label_end": days[anchor + 6], "target": target}
            for stock, (anchor, target) in candidates.items()
        ]), keys,
    ], ignore_index=True).assign(signal_eligible=True)
    benchmark = pd.DataFrame({"date": days, "open": 100.})
    return panel, days, benchmark, keys, path


def test_full_rag_scores_mature_only_and_preserve_uncovered_rows(source):
    panel, days, benchmark, keys, path = source
    scores, info = rag.score(
        panel, days, benchmark, query_keys=keys, index_path=path, device="cpu", workers=1,
        candidate_batch=1, query_batch=1, top_k=5, min_cases=2,
    )
    first, later, missing = scores.itertuples(index=False)
    assert first.rag_q50 == pytest.approx(.02)
    assert first.rag_neighbors == 2
    assert later.rag_q50 == pytest.approx(.03)
    assert later.rag_neighbors == 3
    assert "000001.SZ:" not in first.rag_case_ids
    assert "688001.SH:" not in first.rag_case_ids
    assert "688001.SH:" in later.rag_case_ids
    assert first.rag_latest_label_end < first.date
    assert later.rag_latest_label_end < later.date
    assert missing.rag_reason == "evidence_window_unavailable"
    assert np.isnan(missing.rag_q50)
    assert info["available_rows"] == 2
    assert info["query_stocks"] == 2
    assert info["archived_anchors_checked"] == 1
    assert info["coverage_by_board"]["sh_main"]["available"] == 0


def test_full_rag_rejects_incorrect_label_maturity(source):
    panel, days, benchmark, keys, path = source
    panel.loc[panel["stock"].eq("688001.SH"), "label_end"] = days[169]
    with pytest.raises(ValueError, match="T\\+1"):
        rag.score(panel, days, benchmark, query_keys=keys, index_path=path, device="cpu", workers=1)


def test_full_rag_recomputes_excess_targets_from_executable_prices(source):
    panel, days, benchmark, _, _ = source
    labels = panel.loc[panel["target"].notna()].copy()
    observations = []
    for row in labels.itertuples(index=False):
        start = days[days.get_loc(row.date) + 1]
        observations.extend([
            {"stock": row.stock, "date": start, "open": 20.},
            {"stock": row.stock, "date": row.label_end, "open": 20. * (1 + row.target)},
        ])
    enriched = pd.concat([panel, pd.DataFrame(observations)], ignore_index=True).assign(
        volume=10., trade_open=20., has_trade_price=True,
    )
    checked, basis = rag._label_candidates(enriched, days, benchmark, days[-1])
    assert len(checked) == 4
    assert basis == "recomputed_verified_executable_open_and_benchmark"
    enriched.loc[enriched["open"].gt(30), "has_trade_price"] = False
    with pytest.raises(ValueError, match="冻结开盘价"):
        rag._label_candidates(enriched, days, benchmark, days[-1])
