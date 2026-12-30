from pathlib import Path


WEB = Path(__file__).resolve().parents[1] / "research_workbench" / "web"


def test_backtest_page_has_progress_and_market_summary_regions():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert 'id="strategy-progress"' in html
    assert '<progress id="strategy-progress-bar"' in html
    assert 'id="strategy-progress-text"' in html
    assert 'id="market-summary"' in html
    assert 'id="market-summary-content"' in html


def test_backtest_polling_and_sector_view_feed_the_new_regions():
    backtest = (WEB / "strategy-backtest.js").read_text(encoding="utf-8")
    sectors = (WEB / "sector-chart.js").read_text(encoding="utf-8")
    assert "job?.progress" in backtest
    assert "renderProgress(snapshot)" in backtest
    assert "SectorResonance?.show(portfolioRun, accounts, report, { date, industry, view })" in backtest
    assert "showActivity(portfolioRun, accounts)" in backtest
    assert "showHoldings(portfolioRun, accounts)" in backtest
    assert "showCandidates(report, run)" in backtest
    assert "function renderMarketSummary(" in sectors
    assert "marketSummaryNode" in sectors


def test_backtest_dates_and_summary_follow_the_approved_range_contract():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    backtest = (WEB / "strategy-backtest.js").read_text(encoding="utf-8")
    sectors = (WEB / "sector-chart.js").read_text(encoding="utf-8")
    market = (WEB / "market-page.js").read_text(encoding="utf-8")
    assert 'id="strategy-date-note"' in html
    assert "回测期末市场概要" in html
    assert "refreshOverview()" in backtest
    assert "state.overview?.data?.latest_date" in backtest
    assert "const observation = report.actual_window" in backtest
    assert "payload?.effective_range || report.actual_window?.effective_range" in sectors
    assert "arr(report.actual_window?.dates).includes(requestedDay)" in market
    assert "endOverview" in sectors
    assert "summaryContent.innerHTML = accountSummary + marketMetrics" in sectors
    assert "requestedEnd > end" in sectors
    assert "该历史归档在" in sectors
    assert "coverage.generated_tail?.generated_dates" in sectors
    assert "同一冻结模型补算" in sectors
    assert "sectorView.show(run, report.accounts, report" in market


def test_backtest_keeps_old_results_while_new_submissions_use_the_resolved_model():
    backtest = (WEB / "strategy-backtest.js").read_text(encoding="utf-8")
    assert 'context.get("model_version") !== archivedVersion' in backtest
    assert "fallbackArchive && !modelVersionKey.test(archivedVersion)" in backtest
    assert "local.model = !model.model_id && !differentFallback" in backtest
    assert "当前表单按现行策略运行。已展示的图表和账本仍对应原回测。" in backtest
    assert "const source = job.replay_source;" in backtest
    assert "replaceRun(submitted);" in backtest


def test_rag_config_can_advance_independently_of_the_archived_result():
    backtest = (WEB / "strategy-backtest.js").read_text(encoding="utf-8")
    assert "if (!pinned || ((job || packageId || preset) && changed))" in backtest
    assert "body.rebalance = readRotation()" in backtest
    assert "function rotationReport(archive)" in backtest
    assert "function markRotationEvents(archive)" in backtest
    assert 'query.set("package_id", packageId)' in backtest
    assert "values.end = config.defaults?.end || config.end" in backtest
    assert 'if (!Object.hasOwn(local.ragDates, "end") && input("end").value' in backtest
    assert 'readStorage("sessionStorage", ragDateKey, null)' in backtest
    assert 'writeStorage("sessionStorage", ragDateKey,' in backtest
    assert "if (pinned && configured || !local.ragConfig?.runnable)" in backtest
    assert 'const continuous = coverage?.archive_end && end > coverage.archive_end' in backtest
    assert 'archive.continuity === "continuous" ? ragProvenance(archive.provenance)' in backtest


def test_full_rag_training_replay_uses_its_cost_without_a_production_link():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    backtest = (WEB / "strategy-backtest.js").read_text(encoding="utf-8")

    assert 'id="strategy-incumbent-link"' not in html
    assert 'value?.replay_basis === "historical_training_replay"' in backtest
    assert "cost ||= config.default_cost || config.defaults?.cost" in backtest
    assert "automatic ? production?.default_cost" in backtest
    assert "confirmation[production.confirmation_status]" in backtest
    assert 'training ? (pinned ? "固定优化候选" : "研究最优候选")' in backtest
    assert 'training ? (configured ? "候选回测" : "历史复验")' in backtest
    assert 'const segments = ragProvenance(archive.segments)' in backtest
    assert 'id="strategy-report-binding"' in html
    assert 'matchesRagSettings(report.settings)' in backtest
    assert "archived_oof:" in backtest and "reconstructed_history:" in backtest and "frozen_rehearsal:" in backtest
    assert "查看生产回测" not in backtest


def test_training_replay_uses_two_calendars_and_discloses_effective_trading_dates():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    backtest = (WEB / "strategy-backtest.js").read_text(encoding="utf-8")
    for name in ("start", "end"):
        assert f'<input name="{name}" type="date" required aria-describedby="strategy-date-coverage">' in html
    assert "field.min = config.start" in backtest
    assert "field.max = config.end" in backtest
    assert "const sessions = arr(config.dates)" in backtest
    assert "const dates = sessions.filter((day) => day >= start && day <= end)" in backtest
    assert "实际交易日 ${effective.start} 至 ${effective.end}" in backtest
    assert 'form.addEventListener("input", onConfigEdit)' in backtest
    assert 'form.addEventListener("change", onConfigEdit)' in backtest
    assert 'bindDateFields(null, { start, end })' in backtest


def test_rag_replay_displays_market_date_and_verified_coverage_gap():
    backtest = (WEB / "strategy-backtest.js").read_text(encoding="utf-8")
    assert "行情入库截至 ${coverage.market_end}" in backtest
    assert "下一个待核验交易日 ${next}" in backtest
    assert "coverage?.reason || coverage?.message" in backtest
    assert 'verified_replay_tail: "逐日核验续接"' in backtest


def test_rag_report_uses_the_saved_account_and_ledger_views():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    backtest = (WEB / "strategy-backtest.js").read_text(encoding="utf-8")

    assert 'id="strategy-rag-report"' in html
    for section in ("daily", "orders", "trades", "positions"):
        assert f'data-ledger-table="{section}"' in html
    assert "renderRagReport(archive, source)" in backtest
    assert "showActivity(archive.run_id, accounts, source)" in backtest
    assert "showHoldings(archive.run_id, accounts, source)" in backtest
    assert "showLedger(source, accounts)" in backtest
    assert "/api/expert/backtest-runs/${encodeURIComponent(run)}/${endpoint}?${params}" in backtest
    assert "/api/expert/backtest-archive/${endpoint}?${params}" in backtest
    assert "request !== ledgerView.refresh" in backtest


def test_market_page_uses_shared_industry_drilldown_and_full_range_charts():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    market = (WEB / "market-page.js").read_text(encoding="utf-8")
    sectors = (WEB / "sector-chart.js").read_text(encoding="utf-8")
    assert 'id="market-sector-detail"' in html
    assert 'id="market-sector-downloads"' in html
    assert 'id="market-sector-summary"' in html
    assert 'id="market-sector-theme"' in html
    assert "function createSectorView(" in sectors
    assert "SectorResonance?.create(" in market
    assert 'params.set("start"' in sectors
    assert 'params.set("end"' in sectors
    assert 'data-sector-range="all"' in sectors


def test_standalone_market_page_reuses_frozen_replay_sectors():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    app = (WEB / "app.js").read_text(encoding="utf-8")
    market = (WEB / "market-page.js").read_text(encoding="utf-8")
    sectors = (WEB / "sector-chart.js").read_text(encoding="utf-8")
    server = (WEB.parent / "cli.py").read_text(encoding="utf-8")
    assert 'href="#market" data-page="market"' in html
    assert 'id="page-market"' in html
    assert 'id="market-run"' in html
    assert 'id="market-date"' in html
    assert 'id="market-page-summary"' in html
    assert 'id="market-industry-rows"' in html
    assert '<script src="/market-page.js" defer></script>' in html
    assert '"/market-page.js": ("market-page.js"' in server
    assert '"market"' in app
    assert '"/api/expert/market-runs"' in market
    assert "SectorResonance?.create(" in market
    assert "sectorView.show(run, report.accounts, report" in market
    assert "renderMarketSummary" in sectors


def test_backtest_and_market_share_archived_end_actions():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    app = (WEB / "app.js").read_text(encoding="utf-8")
    backtest = (WEB / "strategy-backtest.js").read_text(encoding="utf-8")
    market = (WEB / "market-page.js").read_text(encoding="utf-8")
    assert 'id="market-end-actions"' in html
    for page in (backtest, market):
        assert "/api/expert/replays/${encodeURIComponent(run)}/candidates" in page
        assert "renderReplayEnd(" in page
    assert "payload.signal_date" in app and "payload.trade_date" in app
    assert "待执行、未成交" in app and "历史预申报" in app
    assert "row.requested_shares" in app
    assert 'payload.score_semantics === "rank_blend"' in app


def test_market_page_labels_cli_runs_and_adapts_legacy_portfolio_ledgers():
    market = (WEB / "market-page.js").read_text(encoding="utf-8")
    sectors = (WEB / "sector-chart.js").read_text(encoding="utf-8")
    assert 'item.origin === "cli" ? "命令行" : "工作台"' in market
    assert 'identityMetric("归档运行号", match.run_id)' in market
    assert "function portfolioAccounts(" in market
    assert "report.ledger_metrics" in market
    assert "sectorView.show(run, report.accounts, report" in market
    assert "report.window?.window_return" in sectors
