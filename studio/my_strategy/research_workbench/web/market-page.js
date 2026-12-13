"use strict";

window.LegacyMarket = (() => {
  const page = $("#page-market");
  if (!page) return;
  const browser = page.querySelector(".market-browser");
  const runInput = $("#market-run");
  const dateInput = $("#market-legacy-date");
  const statusNode = $("#market-page-status");
  const summaryRoot = $("#market-page-summary");
  const summaryContent = $("#market-page-summary-content");
  const summaryDate = $("#market-page-summary-date");
  const rowsNode = $("#market-industry-rows");
  const backtestLink = $("#market-backtest-link");
  const archiveIdentity = $("#market-archive-identity");
  const archiveDetails = $("#market-archive-details");
  const archiveModelBrief = $("#market-archive-model-brief");
  const actionsNode = $("#market-end-actions");
  const actionsJump = $("#market-end-jump");
  const columnButtons = [...page.querySelectorAll("[data-market-columns]")];
  const runKey = /^[a-z0-9][a-z0-9_.-]{0,127}$/i;
  const local = { generation: 0, runs: [], run: "", report: null, browseScroll: null };

  function updateStickyHeight() {
    if (!page.hidden) page.style.setProperty("--market-sticky-height", `${Math.ceil(browser.getBoundingClientRect().height)}px`);
  }
  if (typeof ResizeObserver === "function") new ResizeObserver(updateStickyHeight).observe(browser);

  function current(generation) { return generation === local.generation; }
  function context() { return new URLSearchParams(location.hash.split("?")[1]); }
  function syncLocation(run, day = sectorView?.getDate() || "", industry = sectorView?.getIndustry() || "",
    view = sectorView?.getView() || "") {
    const params = new URLSearchParams({ run });
    if (day) params.set("date", day);
    if (industry) params.set("industry", industry);
    if (view) params.set("view", view);
    history.replaceState(null, "", `#market?${params}`);
    backtestLink.href = `#backtest?${params}`;
  }

  function industryChanged(industry) {
    const scroller = rowsNode.querySelector(".table-scroll");
    if (industry && scroller?.getClientRects().length) {
      local.browseScroll = { run: local.run, date: sectorView.getDate(), top: scroller.scrollTop, left: scroller.scrollLeft };
      archiveDetails.open = false;
    } else if (!industry && local.browseScroll) {
      const previous = local.browseScroll;
      local.browseScroll = null;
      requestAnimationFrame(() => {
        if (local.run !== previous.run || sectorView.getDate() !== previous.date || sectorView.getIndustry()) return;
        const list = rowsNode.querySelector(".table-scroll");
        if (!list) return;
        list.scrollTop = previous.top;
        list.scrollLeft = previous.left;
      });
    }
    syncLocation(local.run);
  }

  const sectorView = window.SectorResonance?.create({
    root: $("#market-industries"),
    statusNode,
    dateInput,
    sortInput: $("#market-sort"),
    themeButton: $("#market-sector-theme"),
    summaryNode: $("#market-sector-summary"),
    marketSummary: { root: summaryRoot, content: summaryContent, date: summaryDate },
    overviewNode: rowsNode,
    detailNode: $("#market-sector-detail"),
    downloadsNode: $("#market-sector-downloads"),
    sourceNote: $("#market-sector-source-note"),
    searchInput: $("#market-industry-search"),
    viewControlHost: $("#market-view-control"),
    compactMarket: true,
    onDateChange: (day) => { syncLocation(local.run, day); window.dispatchEvent(new CustomEvent("khquant:market-legacy-date", { detail: day })); },
    onIndustryChange: industryChanged,
    onViewChange: () => {
      local.browseScroll = null;
      syncLocation(local.run);
    },
  });

  function renderRuns(selected) {
    const records = local.runs.slice();
    if (selected && !records.some((item) => item.run_id === selected)) records.unshift({ run_id: selected });
    runInput.replaceChildren(...records.map((item) => {
      const day = item.actual_end || item.end || "日期未记录";
      const origin = item.origin === "cli" ? "命令行" : "工作台";
      const stamp = item.run_id.match(/^\d{8}-(\d{2})(\d{2})(\d{2})-/);
      const suffix = stamp ? `${stamp[1]}:${stamp[2]}:${stamp[3]}` : item.run_id;
      const label = `${day} · ${origin} · ${suffix}`;
      return option(item.run_id, label);
    }));
    runInput.value = selected;
    runInput.disabled = !records.length;
    const match = records.find((item) => item.run_id === selected);
    const window = local.report?.actual_window;
    const requested = window?.requested_range || { start: match?.requested_start, end: match?.requested_end };
    const actual = window?.effective_range || { start: match?.actual_start, end: match?.actual_end };
    const source = local.report?.source || {};
    const archivedScoreEnd = arr(source.model_versions)
      .map((fold) => fold.valid_through).filter((day) => isoDate.test(day)).sort().at(-1);
    const archiveStatus = {
      production_fallback: "生产回退", production: "生产", approved: "已批准",
    }[source.approval];
    const archivedModel = source.model_version || source.release_id;
    archiveModelBrief.textContent = [archiveStatus, archivedScoreEnd].filter(Boolean).join(" · ");
    archiveModelBrief.hidden = !archiveModelBrief.textContent;
    archiveDetails.hidden = !match;
    archiveIdentity.innerHTML = match ? metricItems([
      ["请求区间", requested.start && requested.end ? `${requested.start} 至 ${requested.end}` : null],
      ["实际区间", actual.start && actual.end ? `${actual.start} 至 ${actual.end}` : null],
      ["成本档位", match.cost === "double" ? "双倍成本" : match.cost === "normal" ? "常规成本" : null],
      ...(archiveStatus ? [["归档模型状态", archiveStatus]] : []),
      ...(archivedScoreEnd ? [["冻结评分快照截至", archivedScoreEnd]] : []),
    ]) + (archivedModel ? identityMetric("归档模型版本", archivedModel) : "")
      + (source.source_run_id ? identityMetric("来源研究", source.source_run_id) : "")
      + identityMetric("归档运行号", match.run_id) : "";
  }

  function loading() {
    local.browseScroll = null;
    archiveDetails.open = false;
    sectorView?.clear();
    actionsNode.hidden = true;
    actionsJump.hidden = true;
    summaryRoot.hidden = false;
    summaryDate.textContent = "读取中";
    summaryContent.innerHTML = empty("正在读取当日市场", "数据来自这份回测归档。");
    rowsNode.innerHTML = empty("正在读取行业表现", "不会重新运行回测或回填最新行情。");
  }

  function showError(error) {
    local.report = null;
    local.browseScroll = null;
    actionsNode.hidden = true;
    actionsJump.hidden = true;
    sectorView?.clear();
    summaryRoot.hidden = false;
    summaryDate.textContent = "不可用";
    summaryContent.innerHTML = empty("市场数据读取失败", error.message);
    statusNode.textContent = error.message;
    dateInput.disabled = true;
  }

  function portfolioAccounts(report) {
    const accounts = report.accounts || {};
    if (accounts.full_pool || !report.ledger_metrics || !report.sector_resonance) return accounts;
    return {
      ...accounts,
      full_pool: {
        label: "全股票池",
        metrics: report.ledger_metrics,
        verification: report.verification || null,
        downloads: {},
      },
    };
  }

  function renderMarketEnd(payload, run) {
    const orders = arr(payload.orders);
    const readyToGenerate = payload.status === "unavailable" && payload.can_generate === true;
    const hasPlan = orders.length > 0;
    const state = readyToGenerate ? "已核验，观察名单待生成"
      : payload.status === "unavailable" ? "期末资料不可用"
        : hasPlan ? payload.freshness === "stale" ? "历史预申报" : "待执行，尚未成交" : "期末无新增预申报";
    const reason = readyToGenerate ? "可在对应回测中生成研究观察名单。" : payload.reason || payload.empty_reason;
    const next = new URLSearchParams({ run, focus: "operations" });
    actionsNode.innerHTML = `<div class="market-end-strip">
      <div class="market-end-heading">
        <h2 id="market-end-title" tabindex="-1">回测期末操作</h2>
        <span class="market-end-state" data-state="${payload.status === "unavailable" && !readyToGenerate ? "unavailable" : "ready"}">${h(state)}</span>
      </div>
      <dl class="market-end-dates">${metricItems([["期末信号日", payload.signal_date || "—"], ["下一计划交易日", payload.trade_date || "—"]])}</dl>
      <a class="table-button market-end-link" href="#backtest?${h(next)}">前往期末操作</a>
    </div>${reason ? `<p class="strategy-note market-end-reason">${h(reason)}</p>` : ""}`;
    if (hasPlan || payload.downloads?.candidates) {
      const disclosure = document.createElement("details");
      disclosure.className = "market-evidence market-pending-details";
      disclosure.innerHTML = "<summary>打开已归档预申报</summary><div></div>";
      renderReplayEnd(disclosure.lastElementChild, payload, run);
      actionsNode.append(disclosure);
    }
    actionsNode.hidden = false;
    actionsJump.textContent = payload.signal_date ? `期末 ${payload.signal_date.slice(5)}` : "期末操作";
    actionsJump.setAttribute("aria-label", [`期末操作 ${payload.signal_date || ""}`, state].join("，"));
    actionsJump.hidden = false;
  }

  async function loadRun(run, generation) {
    local.report = null;
    loading();
    renderRuns(run);
    statusNode.textContent = "正在读取回测档案与市场账本…";
    let report = await api(`/api/expert/replays/${encodeURIComponent(run)}`);
    if (!current(generation) || page.hidden) return;
    const accounts = portfolioAccounts(report);
    if (!accounts.full_pool) throw new Error("指定回测没有全池账户，不能生成市场视图。");
    if (!sectorView) throw new Error("行业共享组件没有加载。");
    report = { ...report, accounts };
    local.run = run;
    local.report = report;
    renderRuns(run);
    const operation = api(`/api/expert/replays/${encodeURIComponent(run)}/candidates`).then((payload) => {
      if (!current(generation) || page.hidden) return;
      renderMarketEnd(payload, run);
    }).catch((error) => {
      if (!current(generation) || page.hidden) return;
      renderMarketEnd({ status: "unavailable", signal_date: report.actual_window?.effective_range?.end,
        reason: error.message }, run);
    });
    const requestedDay = context().get("date") || "";
    await sectorView.show(run, report.accounts, report, {
      date: arr(report.actual_window?.dates).includes(requestedDay) ? requestedDay : "",
      industry: context().get("industry") || "",
      view: context().get("view") || "",
    });
    if (!current(generation) || page.hidden) return;
    syncLocation(run);
    await operation;
  }

  async function show() {
    const generation = ++local.generation;
    if (page.hidden) { sectorView?.clear(); return; }
    try {
      const catalog = await api("/api/expert/market-runs");
      if (!current(generation) || page.hidden) return;
      local.runs = arr(catalog.runs).filter((item) => runKey.test(item.run_id));
      const requested = context().get("run") || "";
      const run = runKey.test(requested) ? requested : local.runs[0]?.run_id || "";
      if (!run) {
        local.run = "";
        local.report = null;
        actionsNode.hidden = true;
        actionsJump.hidden = true;
        sectorView?.clear();
        renderRuns("");
        dateInput.replaceChildren();
        dateInput.disabled = true;
        summaryRoot.hidden = true;
        summaryContent.replaceChildren();
        summaryDate.textContent = "等待回测";
        rowsNode.innerHTML = empty("还没有可查看的市场档案", "请先在策略回测页完成一次全市场回测。");
        statusNode.textContent = "暂无已完成的全市场回测。";
        backtestLink.href = "#backtest";
        return;
      }
      await loadRun(run, generation);
    } catch (error) {
      if (current(generation)) showError(error);
    }
  }

  return { show, clear: () => { ++local.generation; sectorView?.clear(); } };
})();

(() => {
  const page = $("#page-market");
  if (!page) return;
  const dateInput = $("#market-date"), selection = $("#market-selection"), account = $("#market-account"), cost = $("#market-cost"), fold = $("#market-fold");
  const local = { generation: 0, contextRequest: 0, catalogRequest: 0, detail: 0, strategyRequest: 0, context: null, query: "", controller: null, contextController: null, timer: null, busy: false,
    industry: "", table: "candidates", tablePage: 1, tablePages: 1, catalogPage: 1, catalogPages: 1, legacy: false,
    chart: null, chartData: [], chartRange: "all", readout: -1, theme: "light" };
  const route = () => new URLSearchParams(location.hash.split("?")[1]);
  const mode = () => route().get("mode") || (route().has("run") || route().has("model_id") ? "archive" : "latest");
  const visible = () => !page.hidden && !document.hidden;
  const current = (generation) => generation === local.generation && !page.hidden;
  function change(values, { reset = false, reload = true } = {}) {
    const params = reset ? new URLSearchParams() : route();
    for (const [key, value] of Object.entries(values)) { if (value == null || value === "") params.delete(key); else params.set(key, value); }
    history.replaceState(null, "", `#market${params.size ? `?${params}` : ""}`);
    if (reload) show();
  }
  function requestParams() {
    const params = route(), source = params.get("selection") || "follow";
    const follow = source === "follow" ? window.StrategySelection?.read() : null;
    const query = new URLSearchParams({ mode: mode(), selection: source === "production" || follow?.selection === "production" ? "production" : "research_best" });
    const identity = mode() === "latest" && follow ? follow.follow_alias
      ? { account: follow.account, cost: follow.cost } : follow : {};
    for (const key of ["run", "model_id", "package_id", "account", "cost", "fold"]) if (params.get(key) || identity[key]) query.set(key, params.get(key) || identity[key]);
    if (params.get("date")) query.set("date", params.get("date"));
    return query;
  }
  function money(value) {
    const n = num(value);
    return !Number.isFinite(n) ? "—" : Math.abs(n) >= 1e12 ? `${decimals(n / 1e12, 2)} 万亿` : Math.abs(n) >= 1e8 ? `${decimals(n / 1e8, 2)} 亿` : Math.abs(n) >= 1e4 ? `${decimals(n / 1e4, 2)} 万` : decimals(n, 2);
  }
  function detailParams() {
    const params = new URLSearchParams(local.query), source = local.context.strategy || {};
    if (source.source_type === "run" && source.run_id) {
      params.set("run", source.run_id);
      params.delete("model_id");
    } else if (source.model_id) {
      params.delete("run");
      params.set("model_id", source.model_id);
    }
    for (const key of ["package_id", "account", "cost", "fold"]) if (source[key]) params.set(key, source[key]);
    params.set("date", local.context.date);
    return params;
  }
  function signed(value) { return `<span class="market-signed ${num(value) > 0 ? "up" : num(value) < 0 ? "down" : ""}">${h(pct(value))}</span>`; }
  function options(input, rows, selected) {
    input.replaceChildren(...rows.map((row) => option(typeof row === "string" ? row : row.id, typeof row === "string" ? row : row.label || row.id)));
    if (rows.some((row) => (row.id || row) === selected)) input.value = selected;
    input.disabled = !rows.length;
  }
  function renderContext(payload) {
    const s = payload.strategy || {}, m = payload.market || {};
    $("#market-freshness").innerHTML = [["行情", m.date], ["行业", m.industry_date], ["信号", s.signal_date], ["账户", s.ledger_end]].map(([label, date]) => `<span${date && m.date && date < m.date ? ' data-stale="true"' : ""}><span>${h(label)}</span><strong>${h(date || "待就绪")}</strong></span>`).join("");
    page.querySelectorAll("[data-market-mode]").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.marketMode === payload.mode)));
    selection.value = route().get("selection") || "follow";
    selection.closest("label").hidden = payload.mode === "archive";
    options(account, arr(s.accounts), s.account);
    cost.value = s.cost || "normal";
    cost.disabled = s.source_type === "run";
    options(fold, arr(s.folds).map((f) => typeof f === "string" ? f : { id: f.id, label: f.label || `${f.id} · ${f.start} 至 ${f.end}` }), s.fold);
    fold.closest("label").hidden = arr(s.folds).length < 2;
    $("#market-run").closest("label").hidden = payload.mode !== "archive";
    $("#market-catalog-pager").hidden = payload.mode !== "archive" || local.catalogPages <= 1;
    $("#market-backtest-link").href = typeof s.backtest_url === "string" && s.backtest_url.startsWith("#backtest") ? s.backtest_url : "#backtest";
    const dates = arr(payload.dates), index = dates.indexOf(payload.date);
    dateInput.disabled = !dates.length; dateInput.min = dates[0] || ""; dateInput.max = dates.at(-1) || ""; dateInput.value = payload.date || "";
    $("#market-day-prev").disabled = index <= 0;
    $("#market-day-next").disabled = index < 0 || index >= dates.length - 1;
    $("#market-follow-latest").hidden = payload.mode === "latest" && !route().has("date");
    $("#market-archive-details").hidden = false;
    $("#market-archive-model-brief").hidden = false;
    $("#market-archive-model-brief").textContent = payload.mode === "archive" ? "固定复盘" : s.label || "待生成";
    $("#market-archive-identity").innerHTML = metricItems([["策略", s.label], ["实际区间", s.start && s.end ? `${s.start} 至 ${s.end}` : "—"], ["行业口径", m.source_label], ["信号日", s.signal_date]])
      + (s.package_id ? identityMetric("策略包版本", s.package_id) : "") + (s.run_id ? identityMetric("归档运行号", s.run_id) : "");
    $("#market-page-status").textContent = arr(payload.warnings).join("；") || s.reason || (payload.mode === "archive" ? "固定查看此回测的行情与账本。" : "自动检查行情与策略版本，分别显示实际日期。");
  }
  function renderQuotes(m) {
    const s = m.summary || {};
    $("#market-quote-date").textContent = m.date || "等待行情";
    $("#market-quote-summary").innerHTML = [["沪深300当日", signed(s.benchmark_return)], ["上涨／下跌家数", `<span class="up">${h(count(s.advance_count))}</span><span class="market-number-separator"> / </span><span class="down">${h(count(s.decline_count))}</span>`], ["市场成交额", h(money(s.amount))], ["高于 MA20 比例", h(pct(s.breadth_above_ma20))]].map(([label, value]) => `<div><dt>${h(label)}</dt><dd>${value}</dd></div>`).join("");
    $("#market-quote-note").textContent = [m.reason, `原始行情 ${count(s.traded_count)} 股；涨跌统计使用 ${count(s.comparable_count)} 只可比复权样本，MA20 广度覆盖 ${count(s.breadth_count)} 股。`,
      m.coverage?.adjusted?.missing_count ? `${count(m.coverage.adjusted.missing_count)} 股尚缺可核验复权，未计入行业价格与广度。` : ""].filter(Boolean).join(" ");
    $("#market-live-source").textContent = m.source_label || "行业数据待就绪";
    renderIndustries();
  }
  function renderIndustries() {
    const m = local.context?.market || {}, needle = $("#market-live-search").value.trim().toLowerCase(), sort = $("#market-live-sort").value;
    const rows = arr(m.industries).filter((row) => `${row.industry} ${row.label}`.toLowerCase().includes(needle));
    rows.sort((a, b) => (Number.isFinite(num(b[sort])) ? num(b[sort]) : -Infinity) - (Number.isFinite(num(a[sort])) ? num(a[sort]) : -Infinity) || String(a.industry).localeCompare(String(b.industry)));
    $("#market-live-rows").innerHTML = rows.length ? scrollTable([["行业"], ["当日涨跌", "numeric"], ["趋势", "numeric"], ["20日相对强度", "numeric"]], rows.map((row) => [`<button type="button" class="market-industry-choice" data-live-industry="${h(row.industry)}" aria-pressed="${row.industry === local.industry}"><strong>${h(row.label || row.industry)}</strong><small>${h(row.industry)} · ${h(count(row.constituent_count))} 股</small></button>`, signed(row.return_1d), h(decimals(row.market_trend_score, 0)), signed(row.relative_strength_20d)])) : empty(m.status === "pending" ? "行业数据待就绪" : needle ? "没有匹配行业" : "暂无可核验行业行情", m.reason || "切换日期或检查数据更新状态。");
  }
  function destroyChart() { local.chart?.remove(); local.chart = null; }
  function readout(index) {
    const row = local.chartData[index]; if (!row) return;
    local.readout = index;
    $("#market-live-readout").textContent = `${row.date}　指数 ${decimals(row.close, 3)}　当日 ${pct(row.return_1d)}　成交额 ${money(row.amount ?? row.sector_amount)}　20日相对强度 ${pct(row.relative_strength_20d)}`;
  }
  function renderChart(payload) {
    destroyChart();
    const host = $("#market-live-chart"); host.replaceChildren();
    const rows = arr(payload.rows).filter((row) => isoDate.test(row.date) && Number.isFinite(num(row.close)));
    local.chartData = local.chartRange === "all" ? rows : rows.slice(-Number(local.chartRange));
    $("#market-live-chart-title").textContent = payload.label || payload.industry || "行业走势";
    $("#market-live-chart-note").textContent = payload.reason || `${payload.source_label || "等权合成研究指数"}。成交额为成分股成交额合计。`;
    if (!local.chartData.length || !window.LightweightCharts) { host.innerHTML = empty("行业图暂不可用", payload.reason || "所选范围缺少走势。"); $("#market-live-readout").textContent = ""; return; }
    const dark = local.theme === "dark";
    local.chart = window.LightweightCharts.createChart(host, { width: host.clientWidth, height: 305,
      layout: { background: { color: dark ? "#1b2723" : "#ffffff" }, textColor: dark ? "#b8c7bf" : "#60727b", fontSize: 11 },
      grid: { vertLines: { visible: false }, horzLines: { color: dark ? "#34463d" : "#edf1f2" } }, rightPriceScale: { borderVisible: false, scaleMargins: { top: .08, bottom: .28 } }, timeScale: { borderVisible: false, rightOffset: 2 } });
    const price = local.chart.addLineSeries({ color: dark ? "#8fc9b4" : "#0b7565", lineWidth: 2, priceLineVisible: false });
    price.setData(local.chartData.map((row) => ({ time: row.date, value: num(row.close) })));
    const volume = local.chart.addHistogramSeries({ priceFormat: { type: "volume" }, priceScaleId: "volume", priceLineVisible: false, lastValueVisible: false });
    volume.priceScale().applyOptions({ scaleMargins: { top: .8, bottom: 0 } });
    volume.setData(local.chartData.filter((row) => Number.isFinite(num(row.amount ?? row.sector_amount))).map((row) => ({ time: row.date, value: num(row.amount ?? row.sector_amount), color: num(row.return_1d) >= 0 ? "#bd6a7048" : "#448c7548" })));
    local.chart.timeScale().fitContent();
    local.chart.subscribeCrosshairMove((param) => { if (typeof param.time === "string") readout(local.chartData.findIndex((row) => row.date === param.time)); });
    readout(local.chartData.length - 1);
  }
  async function loadIndustry(industry) {
    if (!industry || !local.context || local.legacy) return;
    const generation = local.generation, detail = ++local.detail;
    local.industry = industry; renderIndustries(); change({ industry }, { reload: false });
    local.industryPayload = null;
    destroyChart();
    $("#market-live-chart").innerHTML = empty("正在读取行业走势", "正在核对所选行业与数据版本。");
    $("#market-live-readout").textContent = "";
    $("#market-live-chart-title").textContent = arr(local.context.market?.industries).find((row) => row.industry === industry)?.label || industry;
    const params = detailParams(); params.set("industry", industry);
    $("#market-live-chart-note").textContent = "正在读取行业走势…";
    try { const payload = await api(`/api/expert/market/industry?${params}`, { signal: local.controller.signal });
      if (current(generation) && detail === local.detail) {
        if (local.context.mode === "latest" && payload.revision && local.context.market?.revision && payload.revision !== local.context.market.revision) {
          show({ quiet: true });
          return;
        }
        local.industryPayload = payload; renderChart(payload);
      }
    } catch (error) { if (current(generation) && detail === local.detail && error.name !== "AbortError") renderChart({ industry, reason: error.message }); }
  }
  function stockLink(symbol) {
    const s = local.context.strategy, params = new URLSearchParams({ symbol, as_of: local.context.date || "", cost: s.cost || "normal", account: s.account || "candidate" });
    if (s.legacy) {
      params.set("backtest_run", s.run_id);
      params.set("overlay", "1");
      if (s.source_run_id && s.model_version) {
        params.set("source_run", s.source_run_id);
        params.set("model_version", s.model_version);
        if (s.package_id) params.set("package_id", s.package_id);
      }
    }
    else { params.set("market_return", location.hash); params.set("market_source_type", s.source_type || "archive"); if (s.package_id) params.set("package_id", s.package_id); if (s.model_id) params.set("market_model", s.model_id); if (s.source_type === "run" && s.run_id) params.set("market_run", s.run_id); }
    return `#stock-chart?${params}`;
  }
  function cell(value, column) {
    if (value == null || value === "") return "—";
    if (["stock", "symbol"].includes(column.key)) return `<a class="table-button" href="${h(stockLink(String(value)))}">${h(value)}</a>`;
    if (column.key.endsWith("weight_pct")) return `${h(decimals(value, 1))}%`;
    if (value === "rag_disabled") return "策略未启用 RAG";
    if (/rank|score|contribution/.test(column.key) && Number.isFinite(num(value))) return h(decimals(value, 4));
    if (/price|fee|market_value/.test(column.key) && Number.isFinite(num(value))) return h(decimals(value, 2));
    if (/shares/.test(column.key)) return h(count(value));
    if (["percent", "percentage"].includes(column.format)) return h(pct(value));
    if (column.format === "money") return h(money(value));
    if (["integer", "count"].includes(column.format)) return h(count(value));
    if (["number", "score"].includes(column.format)) return h(decimals(value, 4));
    const labels = { BUY: "买入", SELL: "卖出", ADD: "加仓", REDUCE: "减仓", filled: "已成交", partial: "部分成交", rejected: "已拒单", pretrade_rejected: "下单前拦截", stranded_delisted: "退市挂账", listed: "活跃持仓", expert_unavailable: "专家评分缺失", rag_unavailable: "RAG 证据缺失，沿用专家评分", multimodal_unavailable: "多模态缺失，沿用 KNN" };
    return h(typeof value === "object" ? JSON.stringify(value) : labels[value] || value);
  }
  function renderStrategy(payload) {
    const s = payload.strategy || {}, summary = s.summary || {};
    $("#market-strategy").hidden = false;
    $("#market-strategy-identity").textContent = s.label || "尚未生成对应回测";
    const channel = s.selection || payload.selection;
    const publication = channel === "production" ? "当前生产" : channel === "research_best" || s.lifecycle_status === "candidate" ? "研究候选" : "固定历史策略";
    $("#market-strategy-state").textContent = `${publication} · ${s.source_type === "archive" ? "封存回测" : payload.mode === "archive" ? "固定回测" : "成功回测"}`;
    $("#market-strategy-notice").textContent = s.reason || (s.signal_date && s.signal_date !== payload.date ? `行情日 ${payload.date}，信号日 ${s.signal_date}。策略记录保留实际日期。` : `最近调仓日 ${s.last_rebalance || "未归档"}。非调仓日保留持仓，计划不计作成交。`);
    if (isoDate.test(s.last_rebalance || "") && s.last_rebalance !== payload.date && arr(payload.dates).includes(s.last_rebalance)) {
      const jump = document.createElement("button"); jump.type = "button"; jump.className = "table-button";
      jump.dataset.marketDate = s.last_rebalance; jump.textContent = "查看上次调仓";
      $("#market-strategy-notice").append(" ", jump);
    }
    $("#market-strategy-summary").innerHTML = metricItems([["账户权益", money(summary.equity)], ["现金", money(summary.cash)], ["持仓市值", money(summary.market_value)], ["活跃持仓", count(summary.active_positions ?? summary.positions)]]);
    if (num(summary.stranded_positions) > 0) $("#market-strategy-notice").append(` 另有 ${count(summary.stranded_positions)} 笔退市挂账 ${decimals(summary.stranded_value, 2)} 元，保留在账户权益中。`);
    page.querySelectorAll("[data-market-table]").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.marketTable === local.table)));
  }
  async function loadStrategy(number = 1) {
    const generation = local.generation, detail = ++local.strategyRequest;
    const params = detailParams(); params.set("table", local.table); params.set("page", String(Math.max(1, number)));
    const target = $("#market-strategy-rows"); strategyLoading();
    try { const payload = await api(`/api/expert/market/strategy?${params}`, { signal: local.controller.signal });
      if (!current(generation) || detail !== local.strategyRequest) return;
      $("#market-strategy-evidence-note").hidden = !payload.reason;
      $("#market-strategy-evidence-note").textContent = payload.reason || "";
      const labels = { decision_score: "决策分", knn_contribution: "KNN 贡献", multimodal_contribution: "多模态贡献", rag_contribution: "RAG 贡献", rag_weight_pct: "RAG 权重", effective_rag_weight_pct: "实际 RAG 权重", fallback_reason: "回退原因", mark_date: "估值日", requested_shares: "委托股数", filled_shares: "成交股数", execution_price: "成交价", price: "价格", fee: "费用", selection_reason: "筛选原因", fold: "独立折段" };
      const columns = arr(payload.columns).map((c) => ({ ...c, label: labels[c.key] || c.label || c.key }));
      const primary = { candidates: ["stock", "industry", "score", "knn_rank", "multimodal_rank", "rag_rank", "effective_rag_weight_pct", "fallback_reason"], targets: ["stock", "industry", "target_weight", "score", "effective_rag_weight_pct", "fallback_reason", "selection_reason"], positions: ["stock", "industry", "shares", "market_value", "position_state", "mark_date"], orders: ["stock", "side", "requested_shares", "filled_shares", "execution_price", "status", "reason"], trades: ["stock", "action", "shares", "price", "fee", "date"] }[local.table];
      const shown = columns.filter((c) => primary.includes(c.key)), extra = columns.filter((c) => !primary.includes(c.key));
      const headings = shown.map((c) => [c.label, ["number", "score", "percent", "money", "integer"].includes(c.format) ? "numeric" : ""]);
      if (extra.length) headings.push(["证据"]);
      const records = arr(payload.rows).map((row) => [...shown.map((c) => cell(row[c.key], c)), ...(extra.length ? [`<details class="market-row-evidence"><summary>详情</summary><dl>${extra.map((c) => `<div><dt>${h(c.label)}</dt><dd>${cell(row[c.key], c)}</dd></div>`).join("")}</dl></details>`] : [])]);
      target.innerHTML = ["unavailable", "pending"].includes(payload.status) ? empty(local.table === "candidates" ? "候选证据未归档" : "所选记录暂不可用", payload.reason || payload.message || "此档案未保存对应证据，可查看已有持仓与成交。") : records.length ? scrollTable(headings, records) : empty("当日无此类记录", payload.reason || payload.message || "非调仓、空目标或无成交时，其他账本仍可独立查看。");
      local.tablePage = payload.pagination?.page || 1; local.tablePages = payload.pagination?.pages || 1;
      $("#market-strategy-pages").textContent = `${local.tablePage} / ${local.tablePages} 页 · ${count(payload.pagination?.total ?? payload.rows?.length)} 条`;
      page.querySelector('[data-market-page="prev"]').disabled = local.tablePage <= 1;
      page.querySelector('[data-market-page="next"]').disabled = local.tablePage >= local.tablePages;
      const downloads = Array.isArray(payload.downloads) ? payload.downloads : Object.entries(payload.downloads || {}).map(([label, url]) => ({ label, url }));
      $("#market-strategy-downloads").innerHTML = downloads.filter((d) => typeof d.url === "string" && d.url.startsWith("/api/")).map((d) => `<a class="table-button" href="${h(d.url)}" download>${h(d.label || "下载原账本")}</a>`).join("");
    } catch (error) { if (current(generation) && detail === local.strategyRequest && error.name !== "AbortError") target.innerHTML = empty("策略记录读取失败", error.message); }
    finally { if (current(generation) && detail === local.strategyRequest) target.removeAttribute("aria-busy"); }
  }
  function strategyLoading() {
    const target = $("#market-strategy-rows");
    target.setAttribute("aria-busy", "true");
    target.innerHTML = empty("正在读取所选账户", "正在核对日期、账户与回测版本。");
    $("#market-strategy-evidence-note").hidden = true;
    $("#market-strategy-downloads").replaceChildren();
    $("#market-strategy-pages").textContent = "读取中";
    page.querySelectorAll("[data-market-page]").forEach((button) => { button.disabled = true; });
  }
  async function loadCatalog() {
    const generation = local.generation, request = ++local.catalogRequest, requestedPage = local.catalogPage;
    try { const payload = await api(`/api/expert/market-runs?page=${requestedPage}&page_size=30`);
      if (!current(generation) || request !== local.catalogRequest) return;
      local.catalogPage = payload.pagination?.page || requestedPage;
      const selected = local.context?.strategy?.run_id || route().get("run"), records = arr(payload.runs).map((r) => ({ id: r.run_id, label: `${r.actual_end || r.end || "未记录"} · ${r.kind === "rag-replay" || r.kind === "rag" ? "RAG" : r.origin === "cli" ? "命令行" : "混合回测"} · ${r.run_id.slice(9, 15)}` }));
      records.unshift({ id: "", label: "选择已完成回测" }); if (selected && !records.some((r) => r.id === selected)) records.unshift({ id: selected, label: `当前固定回测 · ${selected}` });
      options($("#market-run"), records, selected || "");
      local.catalogPages = payload.pagination?.pages || payload.pages || 1;
      $("#market-catalog-page").textContent = `${local.catalogPage} / ${local.catalogPages}`;
      $("#market-catalog-pager").hidden = mode() !== "archive" || local.catalogPages <= 1;
      page.querySelector('[data-market-catalog="prev"]').disabled = local.catalogPage <= 1;
      page.querySelector('[data-market-catalog="next"]').disabled = local.catalogPage >= local.catalogPages;
    } catch (error) { if (current(generation) && request === local.catalogRequest) $("#market-page-status").textContent = `档案目录读取失败：${error.message}`; }
  }
  function schedule() { clearTimeout(local.timer); if (visible() && mode() === "latest") local.timer = setTimeout(() => show({ quiet: true }), 30000); }
  async function show({ quiet = false } = {}) {
    clearTimeout(local.timer);
    if (!visible()) { ++local.contextRequest; local.busy = false; local.contextController?.abort(); local.controller?.abort(); window.LegacyMarket?.clear(); return; }
    if (quiet && local.busy) { schedule(); return; }
    const query = requestParams().toString(), request = ++local.contextRequest;
    let generation = local.generation;
    local.contextController?.abort(); local.contextController = new AbortController(); local.busy = true;
    if (!quiet) { generation = ++local.generation; local.controller?.abort(); local.controller = new AbortController(); }
    if (!quiet) $("#market-page-status").textContent = "正在核对行情与策略来源…";
    try { const payload = await api(`/api/expert/market/context?${query}`, { signal: local.contextController.signal });
      if (!current(generation) || request !== local.contextRequest) return;
      if (quiet && local.query === query && local.context?.context_revision === payload.context_revision) return;
      if (quiet) { generation = ++local.generation; local.controller?.abort(); local.controller = new AbortController(); }
      local.query = query; local.context = payload; ++local.strategyRequest;
      local.legacy = payload.mode === "archive" && Boolean(payload.strategy?.legacy) && payload.strategy.account === "full_pool";
      $("#market-modern").hidden = local.legacy; $("#market-legacy").hidden = !local.legacy; $("#market-view-control").hidden = !local.legacy;
      $("#market-end-actions").hidden = true; $("#market-end-jump").hidden = true;
      strategyLoading(); renderContext(payload); renderStrategy(payload);
      if (local.legacy) await window.LegacyMarket.show();
      else { window.LegacyMarket?.clear(); renderQuotes(payload.market || {});
        const rows = arr(payload.market?.industries), chosen = route().get("industry") || local.industry;
        const industry = rows.some((r) => r.industry === chosen) ? chosen : rows[0]?.industry;
        if (industry) loadIndustry(industry); else renderChart({ reason: payload.market?.reason || "行业行情尚未就绪。" });
      }
      if (current(generation)) { renderContext(payload); loadStrategy(); if (payload.mode === "archive") loadCatalog(); }
      delete page.dataset.marketError;
    } catch (error) { if (current(generation) && error.name !== "AbortError") { $("#market-page-status").textContent = error.message; if (!local.context) $("#market-freshness").innerHTML = empty("市场数据读取失败", error.message); page.dataset.marketError = "true"; } }
    finally { if (request === local.contextRequest) { local.busy = false; schedule(); } }
  }
  dateInput.addEventListener("change", () => { if (!arr(local.context?.dates).includes(dateInput.value)) { $("#market-page-status").textContent = "请选择可用交易日；休市或缺少核验的日期不能选用。"; dateInput.value = local.context?.date || ""; return; } change({ date: dateInput.value }); });
  for (const [id, step] of [["market-day-prev", -1], ["market-day-next", 1]]) $("#" + id).addEventListener("click", () => { const dates = arr(local.context?.dates), next = dates[dates.indexOf(local.context?.date) + step]; if (next) change({ date: next }); });
  $("#market-follow-latest").addEventListener("click", () => change({ mode: "latest", selection: selection.value }, { reset: true }));
  selection.addEventListener("change", () => change({ selection: selection.value, run: "", model_id: "", account: "", fold: "" }));
  for (const [input, key] of [[account, "account"], [cost, "cost"], [fold, "fold"]]) input.addEventListener("change", () => change({ [key]: input.value }));
  $("#market-run").addEventListener("change", () => { const run = $("#market-run").value; if (/^[a-z0-9][a-z0-9_.-]{0,127}$/i.test(run)) change({ mode: "archive", run }, { reset: true }); });
  page.addEventListener("click", (event) => {
    const button = event.target.closest("button"); if (!button) return;
    if (button.dataset.marketMode) change({ mode: button.dataset.marketMode, selection: selection.value }, { reset: true });
    if (button.dataset.liveIndustry) loadIndustry(button.dataset.liveIndustry);
    if (button.dataset.marketDate) change({ date: button.dataset.marketDate });
    if (button.dataset.marketTable) { local.table = button.dataset.marketTable; renderStrategy(local.context); loadStrategy(); }
    if (button.dataset.marketPage) loadStrategy(local.tablePage + (button.dataset.marketPage === "next" ? 1 : -1));
    if (button.dataset.marketCatalog) { local.catalogPage += button.dataset.marketCatalog === "next" ? 1 : -1; loadCatalog(); }
    if (button.dataset.marketRange) { local.chartRange = button.dataset.marketRange; page.querySelectorAll("[data-market-range]").forEach((b) => b.setAttribute("aria-pressed", String(b === button))); if (local.industryPayload) renderChart(local.industryPayload); }
    if (button.dataset.marketColumns) { $("#market-industry-rows").dataset.columns = button.dataset.marketColumns; page.querySelectorAll("[data-market-columns]").forEach((b) => b.setAttribute("aria-pressed", String(b === button))); }
  });
  $("#market-live-search").addEventListener("input", renderIndustries); $("#market-live-sort").addEventListener("change", renderIndustries);
  $("#market-live-chart").addEventListener("keydown", (event) => { if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return; event.preventDefault(); readout(event.key === "Home" ? 0 : event.key === "End" ? local.chartData.length - 1 : Math.max(0, Math.min(local.chartData.length - 1, local.readout + (event.key === "ArrowRight" ? 1 : -1)))); });
  $("#market-modern-theme").addEventListener("click", () => { local.theme = local.theme === "light" ? "dark" : "light"; page.dataset.marketTheme = local.theme; $("#market-modern-theme").setAttribute("aria-pressed", String(local.theme === "dark")); $("#market-modern-theme").textContent = local.theme === "dark" ? "切换浅色" : "切换暗色"; if (local.industryPayload) renderChart(local.industryPayload); });
  if (typeof ResizeObserver === "function") new ResizeObserver(() => { if (local.chart && !page.hidden) local.chart.applyOptions({ width: $("#market-live-chart").clientWidth }); page.style.setProperty("--market-sticky-height", `${Math.ceil(page.querySelector(".market-browser").getBoundingClientRect().height)}px`); }).observe(page);
  window.addEventListener("hashchange", () => show()); $("#refresh").addEventListener("click", () => show());
  window.addEventListener("khquant:strategy-selection", () => { if (visible() && mode() === "latest" && (route().get("selection") || "follow") === "follow") show(); });
  window.addEventListener("khquant:market-legacy-date", (event) => change({ date: event.detail }));
  window.addEventListener("khquant:data-state", (event) => { if (visible() && mode() === "latest" && event.detail?.latest_date && event.detail.latest_date !== local.context?.market?.date) show({ quiet: true }); });
  window.addEventListener("khquant:strategy-edited", () => { if (visible()) $("#market-page-status").textContent = "回测配置已变更，仍显示上次成功结果。"; });
  document.addEventListener("visibilitychange", () => { if (visible()) show({ quiet: true }); else { clearTimeout(local.timer); ++local.contextRequest; local.contextController?.abort(); local.busy = false; } });
  show();
})();
