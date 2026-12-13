"""Read completed matched comparisons for a sealed SuperTrend research version."""

from __future__ import annotations

from . import latent_api

REPORT = "reports/expert_trend_comparison.json"


def related(source_run_id: str, model_version: str) -> list[dict]:
    """Return recent, completed comparisons for this exact candidate version."""
    results = []
    for candidate in sorted(latent_api.RUNS.glob("*-expert-trend-comparison-*"), reverse=True):
        try:
            folder = latent_api._run_folder(candidate.name)
            if folder != latent_api.RUNS.resolve() / candidate.name or latent_api._worker_status(candidate.name).get("status") != "completed":
                continue
            path = latent_api._safe(folder, folder / REPORT)
            report = latent_api._read(path)
            source = report["sources"]["conditioned"]
            if (report["run"]["run_id"] != candidate.name or source.get("source_run_id") != source_run_id
                    or source.get("model_version") != model_version):
                continue
            costs = {cost: {"combined": section["combined"], "paired": section["paired"]}
                     for cost, section in report["costs"].items() if cost in {"normal", "double"}}
            results.append({"run_id": candidate.name, "effective": report["effective"],
                            "costs": costs, "research_gate": report.get("research_gate")})
        except (OSError, ValueError, TypeError, KeyError, latent_api.RouteError):
            continue
        if len(results) == 3:
            break
    return results
