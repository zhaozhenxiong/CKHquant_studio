import pandas as pd
import pytest

from my_strategy.research_workbench import expert_full_rag_panel as panel, expert_full_rag_round as rd
from my_strategy.research_workbench import expert_full_rag_study as study


def test_conditional_expert_ratio_stays_fixed_with_and_without_rag():
    day = pd.Timestamp("2026-07-27")
    scores = pd.DataFrame({
        "date": day, "stock": ["600001.SH", "600002.SH", "600003.SH"],
        "knn_rank": [.2, .4, .8], "multimodal_rank": [.8, .5, float("nan")],
    })
    rag = scores[["date", "stock"]].assign(rag_q50=[.2, float("nan"), .9])
    out = panel.blend(scores, rag, knn_weight_pct=68, rag_weight_pct=10, fixed_expert_mix=True)
    assert out.tolist() == pytest.approx([
        .9 * (.68 * .2 + .32 * .8) + .1 * .5,
        .68 * .4 + .32 * .5,
        .9 * .8 + .1,
    ])
    with pytest.raises(ValueError, match="权重"):
        panel.blend(scores, rag, knn_weight_pct=61, rag_weight_pct=10, fixed_expert_mix=True)


def test_round_ranks_all_five_methods_using_development_double_cost_only():
    search_space = {"blend": list(study.BLENDS)}
    for key in study.PARAMS:
        search_space[key] = [study.PORTFOLIO_BASELINE[key]]
    search_space["rebalance_days"] = [study.PORTFOLIO_BASELINE["rebalance_days"], 15]
    calls = []

    class Replay:
        def __init__(self, mode):
            self.mode = mode

        def summary(self, periods, params, cost):
            calls.append((periods, cost))
            assert params["knn_weight_pct"] == 68
            result = (.5 if self.mode == "supertrend" else .01) + params["rag_weight_pct"] / 100
            return {"aggregate": {"compounded_return": result}, "folds": {}}

    sources = {
        mode: {"mode": mode, "source_run_id": mode, "rag_panel_run_id": "rag-" + mode,
               "max_fit_end": "2026-03-31", "search_space": search_space,
               "source_sha256": "a" * 64, "source_config_sha256": "b" * 64, "scores_sha256": "c" * 64,
               "predictions_sha256": "d" * 64, "hybrid_sha256": "e" * 64}
        for mode in ("standard", "supertrend")
    }
    ranked, baseline = rd._select(Replay("standard"), Replay("supertrend"), sources, trials=2, seed=42,
                                 status=lambda *_: None)
    assert {row["entrypoint"] for row in ranked} == set(rd.ENTRYPOINTS)
    assert ranked[0]["mode"] == "supertrend"
    assert ranked[0]["params"]["rag_weight_pct"] == 30
    for row in ranked:
        if row["entrypoint"] in study.MODES:
            assert {trial["mode"] for trial in row["trials"]} == {"standard", "supertrend"}
    assert rd.search_summary(ranked, 2, [])["adaptive_trials"] == 0
    assert next(row for row in ranked if row["entrypoint"] == "blend_weight")["params"]["rag_weight_pct"] == 30
    assert baseline["params"]["rag_weight_pct"] == 0
    assert set(calls) == {(study.DEVELOPMENT, "double")}


def test_manual_replay_uses_current_data_and_real_tpe_phase():
    sources = {mode: {**{k: mode for k in ("mode", "source_run_id", "rag_panel_run_id", "max_fit_end",
               "source_sha256", "source_config_sha256", "scores_sha256", "predictions_sha256", "hybrid_sha256")},
               "search_space": {"blend": list(study.BLENDS), **study.portfolio.SEARCH_SPACE}}
               for mode in ("standard", "supertrend")}
    calls = set()

    class Replay:
        def __init__(self, mode):
            self.mode = mode

        def summary(self, periods, params, cost):
            key = self.mode, tuple(sorted(params.items()))
            assert key not in calls
            calls.add(key)
            assert periods == study.DEVELOPMENT and cost == "double"
            value = .3 if self.mode == "supertrend" and params["rag_weight_pct"] == 13 else .1
            return {"aggregate": {"compounded_return": value}, "folds": {}}

    manual = [{"package_id": "f"*64, "mode": "supertrend", "entrypoint": "blend_weight",
               "params": study.PORTFOLIO_BASELINE | study.DEFAULT_BLEND | {"rag_weight_pct": 13}}]
    ranked, _ = rd._select(Replay("standard"), Replay("supertrend"), sources, trials=8, seed=42,
                           status=lambda *_: None, manual=manual)
    assert ranked[0]["development_net_return"] == .3
    assert ranked[0]["mode"] == "supertrend"
    assert any(r.get("manual_package_id") == "f"*64 for r in ranked[0]["trials"])
    summary = rd.search_summary(ranked, 8, manual)
    assert summary["adaptive_trials"] == 8 and summary["manual_replayed"] == 1
    assert summary["unique_trials"] == len(calls) - 1
    assert summary["unique_trials"] < summary["total_trials"]


def test_new_round_search_skips_other_arms_but_keeps_control_and_stops_when_grid_exhausted():
    grid = {name: [value] for name, value in study.PORTFOLIO_BASELINE.items()}
    grid["rebalance_days"] = [10, 12]
    grid["blend"] = ["68:0", "68:5"]
    control = study.BASELINE | {"rebalance_days": 10}
    previous = [control, control | {"rebalance_days": 12}, control | {"rag_weight_pct": 5}]

    def sample():
        return rd._search(replay=None, standard={"search_space": grid}, point=control,
                          joint=True, seed=42, trials=8, previous=previous,
                          score=lambda _, params: {"params": params, "development_net_return": .2})

    rows = sample()
    assert rows == sample()
    assert rows[0]["sampling"] == "inherited"
    assert [r["params"] for r in rows] == [control, control | {"rebalance_days": 12, "rag_weight_pct": 5}]
    assert sum(r["pruned_duplicates"] for r in rows) == rows[-1]["trial_number"] - 1


def test_manual_admission_never_imports_future_parameters_or_manual_returns():
    grid = {"blend": list(study.BLENDS), **study.portfolio.SEARCH_SPACE}
    identity = {"scope": "main_star", "search_space": grid, "expert_mix": study.EXPERT_MIX, "mode": "standard",
                "windows": {"oos_1": {"end": "2025-10-31"}, "oos_2": {"end": "2026-03-31"}}}
    item = {"selected_params": study.PORTFOLIO_BASELINE | study.DEFAULT_BLEND,
            "variant": "portfolio", "source_expert": {"source_run_id": "old-source"},
            "universe": {"fingerprint": "stocks"}, "search_identity": identity, "development_net_return": 999}
    later = identity | {"windows": identity["windows"] | {"oos_2": {"end": "2026-04-01"}}}
    rows = [{"package_id": str(i), "manifest": value} for i, value in enumerate([
        item, item | {"search_identity": later}, item | {"universe": {"fingerprint": "other"}},
        item | {"selected_params": study.BASELINE}, {},
        item | {"search_identity": identity | {"windows": None}},
        item | {"search_identity": identity | {"windows": identity["windows"] | {"oos_1": {"end": "2025-02-31"}}}},
        item | {"source_expert": None}, item | {"selected_params": []}, item])]
    last = rows.pop()
    assert rd._manual_inputs([rows[4], last], identity, "stocks")[1]["params"] == item["selected_params"]
    valid, *blocked = rd._manual_inputs(rows, identity, "stocks")
    assert valid["params"] == item["selected_params"] and "development_net_return" not in valid
    assert all(row.get("reason") and "params" not in row for row in blocked)


def test_development_round_rejects_different_frozen_scoring_inputs():
    common = dict.fromkeys(("scope", "source_files", "scores_sha256", "rag_index_revision", "initial_cash",
                           "expense_model", "cost_multipliers", "execution_evidence"), "source")
    common["windows"] = {name: {"start": "2025-01-01", "end": "2025-01-03", "sessions": 3}
                         for name in study.DEVELOPMENT}
    rd._bounds(common, common)
    with pytest.raises(ValueError, match="不一致"):
        rd._bounds(common, common | {"scores_sha256": "different"})


def test_every_entrypoint_winner_archives_actual_checks_and_rejects_changed_return(tmp_path):
    calls = []

    class Replay:
        def summary(self, periods, params, cost, *, archive):
            calls.append((periods, cost, archive))
            return {"aggregate": {"compounded_return": .2},
                    "folds": {"oos_1": {"verification": {"cash_verified": True}}},
                    "artifacts": [{"path": f"{archive[1]}/daily.parquet", "sha256": "a" * 64}]}

    rows = [{"entrypoint": entry, "mode": "standard", "params": dict(rd.study.PORTFOLIO_BASELINE), "development_net_return": .2}
            for entry in rd.ENTRYPOINTS]
    rd._archive_candidates(tmp_path, rows, {"standard": Replay()}, lambda *_: None)
    assert len(calls) == 5
    assert {call[2][1] for call in calls} == {f"candidate-{entry}" for entry in rd.ENTRYPOINTS}
    assert all(row["development_folds"]["oos_1"]["verification"]["cash_verified"] for row in rows)
    assert all(row["portfolio"]["cash_buffer"] == rd.study.BASE_PORTFOLIO.cash_buffer for row in rows)
    rows[0]["development_net_return"] = .3
    with pytest.raises(ValueError, match="收益不一致"):
        rd._archive_candidates(tmp_path, rows, {"standard": Replay()}, lambda *_: None)


def test_source_pair_reuses_the_newest_common_verified_revision(monkeypatch):
    standard = {"run_id": "std-old", "source_run_id": "std", "scope": "main_star", "windows": {},
                "source_files": {}, "scores_sha256": "scores", "index_revision": "common"}
    trend = standard | {"run_id": "trend-old", "source_run_id": "trend"}
    newest = standard | {"run_id": "std-new", "index_revision": "newer"}
    rows = {record["run_id"]: record for record in (newest, trend, standard)}
    monkeypatch.setattr(rd.panel, "catalog", lambda: list(rows.values()))
    monkeypatch.setattr(rd.panel, "metadata", rows.__getitem__)
    monkeypatch.setattr(rd.panel, "index_revision", lambda: "common")
    assert rd._paired_panels({"standard_run_id": "std", "trend_run_id": "trend",
                              "standard_panel_id": None, "trend_panel_id": None}) == {
        "standard": "std-old", "trend": "trend-old",
    }


def test_frozen_source_receipt_is_required_even_for_earliest_round():
    choice = {"mode": "standard", "source_run_id": "native", "rag_panel_run_id": "rag",
              "max_fit_end": "2026-07-28"}
    source = choice | {"source_sha256": "a" * 64, "source_config_sha256": "b" * 64, "scores_sha256": "c" * 64}
    frozen = {"selected": choice, "standard": source}
    assert rd.selected_source(frozen) == source
    with pytest.raises(ValueError, match="摘要"):
        rd.selected_source(frozen | {"selected": choice | {"source_config_sha256": "d" * 64}})

def test_automatic_round_refreshes_both_panels_when_index_changed(monkeypatch):
    old = {"run_id": "std-old", "source_run_id": "std", "scope": "main_star", "windows": {},
           "source_files": {}, "scores_sha256": "scores", "index_revision": "old"}
    rows = {"std-old": old, "trend-old": old | {"run_id": "trend-old", "source_run_id": "trend"}}
    monkeypatch.setattr(rd.panel, "catalog", lambda: list(rows.values()))
    monkeypatch.setattr(rd.panel, "metadata", rows.__getitem__)
    monkeypatch.setattr(rd.panel, "index_revision", lambda: "current")
    builds = []
    def build(**values):
        builds.append(values)
        return {"run_id": values["source_run_id"] + "-current"}
    monkeypatch.setattr(rd.panel, "build", build)
    result = rd._paired_panels({"standard_run_id": "std", "trend_run_id": "trend",
                                "standard_panel_id": None, "trend_panel_id": None})
    assert result == {"standard": "std-current", "trend": "trend-current"}
    assert [row["expected_revision"] for row in builds] == ["current", "current"]
    assert rd._paired_panels({"standard_run_id": "std", "trend_run_id": "trend",
                              "standard_panel_id": "std-old", "trend_panel_id": "trend-old"}) == {
        "standard": "std-old", "trend": "trend-old"}
