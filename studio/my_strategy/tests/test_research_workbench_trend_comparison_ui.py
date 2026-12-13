"""Check that the trend comparisons and independent archive drilldown are wired into the page."""

from pathlib import Path


WEB = Path(__file__).resolve().parents[1] / "research_workbench" / "web"


def test_trend_context_distinguishes_model_roles_and_form_rag_use():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    script = (WEB / "expert.js").read_text(encoding="utf-8")
    assert 'id="expert-trend-context-title">趋势训练与对照来源' in html
    assert 'id="expert-trend-training-dates"' in html
    for field in ("expert_fallback", "registered_rag", "candidate", "market_date", "research_snapshot_date"):
        assert f"data.{field}" in script or f"context.{field}" in script
    assert 'trainingForm.elements.namedItem("rag_full")' in script
    assert 'const here = visible();' in script
    assert 'contextPanel.hidden = comparison.hidden = !here;' in script


def test_comparison_uses_verified_sources_and_both_cost_tiers():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    script = (WEB / "expert.js").read_text(encoding="utf-8")
    assert 'id="expert-trend-comparison-form"' in html
    assert 'const compareEndpoint = "/api/expert/trend-comparison"' in script
    assert 'JSON.stringify({standard_run_id, trend_run_id, rag_panel_run_id' in script
    assert 'const values = arm.metrics?.[cost]' in script
    assert 'const titles = ["normal", "double"]' in script
    assert 'catalog.latest_job' in script
    assert 'job.result_url' in script


def test_attribution_uses_separate_pinned_archive_and_price_observation():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    script = (WEB / "expert.js").read_text(encoding="utf-8")
    assert '<details class="panel expert-trend-attribution"' in html
    assert 'context?.attribution_model' in script
    assert '/api/expert/backtest-archive/attribution?' in script
    assert 'orderCell(row.candidate), orderCell(row.baseline)' in script
    assert 'pct(price.price_return)' in script
