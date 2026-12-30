"""Training context and job API boundaries for the Expert SuperTrend comparison."""

from types import SimpleNamespace

import pytest

from my_strategy.model_registry import registry, strategy_lifecycle
from my_strategy.research_workbench import (
    cli, direct_release, expert_api, expert_full_rag_panel, expert_joint_evolution, production_backtest,
)


@pytest.mark.parametrize("managed", [False, True])
def test_training_context_keeps_market_freeze_and_model_roles_separate(monkeypatch, managed):
    expert = {"status": "production_fallback", "label": "Expert 68/32", "as_of": "2026-11-20"}
    registered = {"model_id": "d9a2369e36de2a4e", "label": "RAG · D10"}
    candidate = {"status": "candidate", "label": "RAG full", "model_id": "14fd309d0f279892",
                 "start": "2025-03-03", "end": "2026-12-08", "scope_count": 3902,
                 "confirmation_status": "waiting", "production_model": registered,
                 "segments": [{"kind": "reconstructed_history"}]}
    monkeypatch.setattr(expert_api, "current_strategy", lambda: expert)
    monkeypatch.setattr(cli, "_market", lambda: {"latest_date": "2026-12-08"})
    monkeypatch.setattr(expert_api, "_study_defaults", lambda: {
        "date_limits": {"max": "2026-11-20", "first_possible_evaluation": "2024-09-24"},
    })
    store = SimpleNamespace(champion=lambda _: SimpleNamespace(model_id=registered["model_id"]))
    monkeypatch.setattr(registry, "default_registry", lambda: store)
    monkeypatch.setattr(strategy_lifecycle, "resolve", lambda *_: {"kind": "expert"} if managed else None)
    monkeypatch.setattr(production_backtest, "current_model", lambda _: candidate)
    monkeypatch.setattr(expert_full_rag_panel, "index_revision", lambda: "cases")
    monkeypatch.setattr(expert_joint_evolution, "_state", lambda: {
        "enabled": True, "rag_round_enabled": True, "promotion_enabled": True,
        "rag_round": {"status": "waiting", "first_session": "2026-12-10", "observed_sessions": 0,
                      "confirmation_sessions": 20},
    })
    profile = expert_api._training_context()
    assert profile["market_date"] == "2026-12-08"
    assert profile["research_snapshot_date"] == profile["evaluation"]["max"] == "2026-11-20"
    assert profile["expert_fallback"] == expert
    assert profile["registered_rag"] == registered
    assert profile["attribution_model"]["model_id"] == candidate["model_id"]
    assert profile["candidate"]["model_id"] != registered["model_id"]
    assert profile["rag"]["index_ready"] is True
    assert profile["promotion"] == {
        "enabled": True, "cost": "double", "minimum_gain": 0, "status": "waiting",
        "first_session": "2026-12-10", "observed_sessions": 0, "confirmation_sessions": 20,
    }
    monkeypatch.setattr(strategy_lifecycle, "resolve", lambda *_: {"kind": "expert", "package_id": "active"})
    direct = {"enabled": True, "policy": "round_winner_v1", "state": "active", "round_id": "current"}
    monkeypatch.setattr(direct_release, "context", lambda: direct)
    for state in ("active", "paused"):
        direct["state"] = state
        active = expert_api._training_context()
        assert active["direct"] == direct
        assert active["candidate"] == profile["candidate"]
        assert active["promotion"] == {
            "enabled": state == "active", "cost": "double", "policy": "round_winner_v1",
            "status": state, "observation_only": True,
        }


class Handler:
    def _json(self, status, data):
        self.response = status, data


def test_comparison_submission_pins_prepared_identity(monkeypatch):
    from my_strategy.research_workbench import expert_trend_ablation

    body = {"standard_run_id": "standard", "trend_run_id": "conditioned", "rag_panel_run_id": "panel"}
    spec = body | {"end": "2026-07-28"}
    identity = {"tape_sha256": "a" * 64}

    def prepare(values):
        assert values == body
        return {"spec": spec, "identity": identity}

    def submit(kind, settings, fingerprint, as_of):
        assert kind == "trend-ablation"
        assert settings == spec | {"input_identity": identity}
        assert fingerprint == identity and as_of == spec["end"]
        return {"status": "running", "run_id": "comparison"}

    monkeypatch.setattr(expert_trend_ablation, "prepare", prepare)
    monkeypatch.setattr(expert_api, "_json_body", lambda *_args, **_kwargs: body)
    monkeypatch.setattr(expert_api, "_submit", submit)
    handler = Handler()
    assert expert_api.handle_post(handler, "/api/expert/trend-comparison")
    assert handler.response == (202, {"status": "running", "run_id": "comparison"})


def test_attribution_route_preserves_pinned_archive_and_filters(monkeypatch):
    from my_strategy.research_workbench import expert_rag_attribution, production_backtest_visuals

    monkeypatch.setattr(production_backtest_visuals, "open_archive", lambda model, cost: (model, cost))
    monkeypatch.setattr(expert_rag_attribution, "attribution",
                        lambda source, query: {"source": source, "query": query})
    handler = Handler()
    path = "/api/expert/backtest-archive/attribution"
    assert expert_api.handle_get(handler, path, "model_id=candidate&cost=double&date=2026-08-03&page=2")
    assert handler.response == (200, {"source": ("candidate", "double"), "query": "date=2026-08-03&page=2"})
    assert expert_api.handle_get(handler, path, "model_id=candidate&cost=normal&cost=double")
    assert handler.response[0] == 400
