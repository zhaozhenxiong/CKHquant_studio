"""Priority nominations must never reuse evidence or reprice the other arm."""
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.research_workbench import (
    expert_full_rag_confirmation as confirm, expert_full_rag_round as rounds,
    expert_joint_evolution as evo, v2_pipeline, v2_rotation_expert,
)


def test_waiting_round_can_only_be_superseded_before_first_observation(tmp_path, monkeypatch):
    monkeypatch.setattr(evo.latent_api, "_run_folder", lambda rid: tmp_path / rid)
    record = {"run_id": "new", "priority_rotation": {"parent": "old"},
              "first_session": "2026-12-14", "request": {"as_of_date": "2026-12-11"}}
    old = dict(round_id="old", observed_sessions=0, first_session="2026-12-14", status="waiting")
    state = dict(rag_round=old, state="waiting_confirmation", enabled=True, promotion_enabled=True,
                 rag_round_enabled=True, pending_date="2026-12-11")
    today = "2026-12-13"
    evo._replaceable(state, record, today)
    for patch in (dict(rag_round=dict(old, observed_sessions=1)), dict(rag_round=dict(old, round_id="stale")),
                  dict(pending_date="2026-12-14"), dict(promotion_enabled=False), dict(rag_build="inflight")):
        with pytest.raises(ValueError):
            evo._replaceable(state | patch, record, today)
    with pytest.raises(ValueError):
        evo._replaceable(state, record, record["first_session"])
    (tmp_path / "old/confirmation-observations/2026-12-14").mkdir(parents=True)
    with pytest.raises(ValueError, match="已存在"):
        evo._replaceable(state, record, today)


def test_nomination_never_restarts_previous_research_or_uses_a_partial_policy(monkeypatch):
    monkeypatch.setattr(evo, "_state", lambda: {"candidate_replay": {"priority_rotation": True}})
    assert not v2_pipeline.pending()
    assert rounds.rotation_options({"params": {}}) == {}
    for patch in ({"rotation": rounds.ROTATION}, {"rotation_expert": {"sha256": "a"}},
                  {"rotation": dict(rounds.ROTATION, locked_band=.2), "rotation_expert": {"sha256": "a"}}):
        with pytest.raises(ValueError, match="轮动"):
            rounds.rotation_options(patch)


def test_refresh_extends_pending_priority_without_changing_either_alias(monkeypatch):
    from my_strategy.research_workbench import expert_lifecycle, full_rag_replay_tail, production_backtest

    pending = dict(priority_rotation=True, round_id="new", model_id="p7", package_id="package")
    monkeypatch.setattr(evo, "_state", lambda: dict(rag_round={"round_id": "new"}, candidate_replay=pending))
    monkeypatch.setattr(production_backtest, "current_model", lambda selection: {"model_id": selection})
    archive = {**pending, "replay_basis": "historical_training_replay"}
    monkeypatch.setattr(expert_lifecycle, "resolve_package_backtest", lambda package: archive)
    monkeypatch.setattr(production_backtest, "_pinned", lambda model, _: model)
    monkeypatch.setattr(full_rag_replay_tail, "coverage", lambda _: {"end": "2026-12-11"})
    calls = []
    def extend(model, target):
        calls.append(model)
        return {"end": target, "added": 1}
    monkeypatch.setattr(full_rag_replay_tail, "extend", extend)
    assert evo.refresh_replay("2026-12-14", prepared=True)["status"] == "completed"
    assert calls == ["p7"]
    archive["model_id"] = "other"
    assert evo.refresh_replay("2026-12-14", prepared=True)["status"] == "failed"
    assert calls == ["p7"]


@pytest.mark.parametrize("same_source", [False, True])
@pytest.mark.parametrize("candidate_is_p7", [False, True])
def test_prospective_ranks_are_isolated_on_both_arms(monkeypatch, same_source, candidate_is_p7):
    sessions = pd.DatetimeIndex(["2026-12-14"])
    raw = {"source_run_id": "common"}
    upgraded = dict(raw, source_run_id="common" if same_source else "other",
                    rotation=rounds.ROTATION, rotation_expert={"sha256": "abc"})
    record = dict(selected=upgraded, incumbent=raw) if candidate_is_p7 else dict(selected=raw, incumbent=upgraded)
    monkeypatch.setattr(rounds, "selected_source", lambda row: row["selected"])
    monkeypatch.setattr(confirm.expert_tail_replay, "input_revision", lambda: "frozen")
    def inputs(model, *_):
        return SimpleNamespace(cost_model=confirm.execution.StudyCostModel(), config={"initial_cash": 1e6},
                               identity={"datasets": {}}, source=model["source_run_id"]), "main_star"

    monkeypatch.setattr(confirm, "_inputs", inputs)
    monkeypatch.setattr(confirm.expert_replay, "_roster", lambda _: pd.DataFrame(index=pd.Index(["A"], name="stock")))
    monkeypatch.setattr(confirm.panel, "index_revision", lambda: "abc")
    data = pd.DataFrame(dict(date=sessions, stock="A", signal_eligible=True))
    ranks = data.assign(knn_rank=.75, multimodal_rank=.20)
    delta = 0.
    def forecast(source, dates):
        other = source.source != record["selected"]["source_run_id"]
        index = pd.DataFrame({"close": [1. + (delta if other else 0)]}, index=dates,
                             dtype="Float64" if other else "float64")
        return (SimpleNamespace(benchmark=index), data.assign(own_history=source.source),
                pd.DataFrame(), ranks, {})

    def apply(source, history, predictions, days, receipt):
        assert history.own_history.iloc[0] == source.source
        return predictions.assign(multimodal_rank=.9)

    monkeypatch.setattr(confirm, "_forecast", forecast)
    monkeypatch.setattr(v2_rotation_expert, "apply", apply)
    monkeypatch.setattr(confirm.expert_full_rag_evidence, "score", lambda *a, **kw: (
        data.assign(rag_q50=.1, rag_latest_label_end=pd.Timestamp("2026-12-11")),
        dict(index_latest_date="2026-12-14", index_revision="abc",
             label_maturity_policy="neighbor_label_end_strictly_before_query_session")))
    tables, proof = confirm._read_tape(record, sessions)
    for name in ("selected", "baseline"):
        use_tree = (name == "selected") == candidate_is_p7
        assert tables[name].multimodal_rank.iloc[0] == (.9 if use_tree else .2)
        assert tables[name].knn_rank.iloc[0] == .75
        assert ("rotation_expert_sha256" in proof["experts"][name]) == use_tree
    if not same_source:
        delta = .00001
        with pytest.raises(ValueError, match="基准"):
            confirm._read_tape(record, sessions)


def test_priority_uses_actual_upgraded_scores_and_sealed_v2_rules(tmp_path, monkeypatch):
    from my_strategy.research_workbench import v2_rotation_candidate as priority

    days = pd.bdate_range("2025-01-02", periods=6)
    rows = pd.DataFrame({"date": days.repeat(3), "stock": list("ABC") * 6,
                         "knn_rank": [.2, .5, .8] * 6, "multimodal_rank": .5})
    tapes = {k: SimpleNamespace(scores=rows.loc[rows.date.isin(segment)], sessions=segment)
             for k, segment in zip(rounds.study.DEVELOPMENT, [days[:3], days[3:]], strict=True)}
    replay = SimpleNamespace(tapes=tapes.__getitem__)
    path = tmp_path / "rolling.parquet"
    actual = rows.rename(columns={"knn_rank": "knn_v1", "multimodal_rank": "multi_v2"})
    actual["fold"] = ["oos_1"] * 9 + ["oos_2"] * 9
    actual.to_parquet(path)
    degraded = priority._rotation_quality(replay, path)
    assert not degraded["knn_weights"]
    actual["multi_v2"] = [.1, .3, .9] * 6
    actual.to_parquet(path)
    measured = priority._rotation_quality(replay, path)
    assert 68 in measured["knn_weights"]

    policy = rounds.promotion.freeze()
    source = {"mode": "standard", "source_run_id": "source", "rag_panel_run_id": "rag",
              "max_fit_end": "2025-01-01", **dict.fromkeys(
                  ("source_sha256", "source_config_sha256", "scores_sha256"), "a" * 64)}
    files, models = [], []
    for name in ("tree", "history"):
        location = tmp_path / name
        location.write_bytes(name.encode())
        digest = priority.expert_replay._sha(location)
        files.append({"path": name, "sha256": digest})
        models.append({"source_run_id": "source", "path": str(location), "sha256": digest,
                       "through": "2025-01-15", "max_label_end": "2025-01-14", "blocks": []})
    params = {"knn_weight_pct": 68, "rag_weight_pct": 5, "top_n": 8, "rebalance_days": 20,
              "max_weight": .15, "max_industry_weight": .15}
    selected = source | {"params": params, "entrypoint": "rotation", "rotation": rounds.ROTATION,
                         "rotation_expert": models[0], "rotation_history": models[1],
                         "portfolio": params | {"cash_buffer": 0, "max_board_weight": .5},
                         "weight_policy": policy["version"]}
    record = {"run_id": "priority", "selection_policy": policy, "standard": source,
              "confirmation_sessions": rounds.CONFIRMATION_SESSIONS, "comparison_cost": "double",
              "request": {"as_of_date": "2025-01-15"}, "first_session": "2025-01-16",
              "priority_rotation": {"mode": priority.MODE, "files": files, "selection_policy": policy},
              "selected": selected, "development": {"quality": {"standard": measured},
                  "weight_policy": policy["version"], "candidates": [selected]}}
    monkeypatch.setattr(priority.latent_api, "_run_folder", lambda _: tmp_path)
    rounds._verify_selection(record, record)
    record["development"]["quality"]["standard"] = degraded
    with pytest.raises(ValueError, match="质量"):
        rounds._verify_selection(record, record)
    del record["selection_policy"]
    with pytest.raises(ValueError, match="新版晋升"):
        rounds._verify_selection(record, record)
    # Previously sealed nominations are still readable.
    del record["priority_rotation"]["selection_policy"], record["development"]["weight_policy"], selected["weight_policy"]
    rounds._verify_selection(record, record)
