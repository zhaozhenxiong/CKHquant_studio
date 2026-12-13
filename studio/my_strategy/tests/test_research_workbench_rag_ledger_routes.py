"""Route RAG visualizations to the exact requested rehearsal or configured run."""

import pytest

from my_strategy.research_workbench import expert_api


class Handler:
    def _json(self, status, payload):
        self.response = status, payload


@pytest.mark.parametrize("resource,query", [
    ("activity", "account=watchlist&month=2026-08&page=2"),
    ("holdings", "account=baseline"),
    ("ledger", "account=candidate&table=trades&page=2"),
])
def test_rag_visual_routes_select_the_requested_source(monkeypatch, resource, query):
    from my_strategy.research_workbench import production_backtest_visuals

    monkeypatch.setattr(production_backtest_visuals, "open_run", lambda run_id: ("run", run_id))
    monkeypatch.setattr(production_backtest_visuals, "open_archive", lambda model, cost: ("archive", model, cost))
    monkeypatch.setattr(expert_api, "_rag_ledger_view", lambda res, source, filters: {
        "resource": res, "source": source, "filters": filters,
    })

    configured = Handler()
    path = f"/api/expert/backtest-runs/pinned-run/{resource}"
    assert expert_api.handle_get(configured, path, query)
    assert configured.response == (200, {"resource": resource, "source": ("run", "pinned-run"), "filters": query})

    archive = Handler()
    path = f"/api/expert/backtest-archive/{resource}"
    assert expert_api.handle_get(archive, path, f"model_id=ac0b000000000000&cost=double&{query}")
    assert archive.response == (200, {"resource": resource, "source": ("archive", "ac0b000000000000", "double"),
                                      "filters": query})


@pytest.mark.parametrize("query", ["model_id=ac0b000000000000", "model_id=one&model_id=two&cost=double"])
def test_archive_visual_requires_one_model_and_cost(query):
    handler = Handler()
    assert expert_api.handle_get(handler, "/api/expert/backtest-archive/ledger", query)
    status, payload = handler.response
    assert status == 400
    assert payload["code"] == "invalid_backtest_request"
