"use strict";

(() => {
  const page = $("#page-stock-chart");
  const form = $("#stock-chart-form");
  const symbolInput = $("#stock-chart-symbol");
  const suggestions = $("#stock-chart-suggestions");
  const costSelect = $("#stock-chart-cost");
  const startInput = $("#stock-chart-start");
  const endInput = $("#stock-chart-end");
  const apply = $("#stock-chart-apply");
  const replayButton = $("#stock-chart-replay");
  const replaySettings = form.querySelector(".stock-chart-settings");
  const replayCoverage = $("#stock-replay-coverage");
  const replaySuggest = $("#stock-replay-suggest");
  const replayRetry = $("#stock-replay-retry");
  const replayResult = $("#stock-replay-result");
  const forecastButton = $("#stock-forecast-run");
  const forecastForm = $("#stock-forecast-form");
  const forecastHistory = $("#stock-forecast-history");
  const forecastSettings = $("#stock-forecast-settings");
  const rangeNote = $("#stock-chart-range-note");
  const overlay = $("#stock-chart-overlay");
  const overlayStatus = $("#stock-chart-overlay-status");
  const portfolioLinks = $("#stock-chart-portfolio-links");
  const modelBox = $("#stock-chart-current-model");
  const latestBox = $("#stock-chart-latest");
  const rankBox = $("#stock-chart-rank");
  const assumptions = {
    initial_cash: $("#stock-chart-initial-cash"), commission_bps: $("#stock-chart-commission"),
    slippage_bps: $("#stock-chart-slippage"),
  };
  const accountFields = Object.keys(assumptions);
  const stage = $("#stock-chart-stage");
  const markerLayer = $("#stock-chart-markers");
  const ledger = $("#stock-chart-ledger-rows");
  const replayLedgerStatus = $("#stock-chart-replay-ledger-status");
  const defaultSymbol = "002436.SZ";
  const costNames = { normal: "常规成本", double: "双倍佣金／滑点" };
  const accountNames = { full_pool: "全池", watchlist: "关注股" };
  const sideNames = { BUY: "买入", SELL: "卖出", REDUCE: "减仓" };
  const actionNames = { buy: "买入", add: "加仓", hold: "持有", reduce: "减仓", sell: "卖出", watch: "观察", unavailable: "暂无可用动作" };
  const stageNames = { signal: "盘后信号", fill: "模拟成交", partial: "部分成交", rejected: "拒单" };
  const stateNames = {
    available: "证据可用", covered: "证据可用", replayed: "已回放", replayed_without_orders: "已计算 · 无委托",
    no_events: "区间无事件", not_covered: "研究未覆盖",
    missing_evidence: "研究证据缺失", traded: "原始行情", tradable: "原始行情", suspended: "停牌", delisted: "退市",
    missing: "缺少行情", no_trade_price: "无有效成交价",
  };
  const local = {
    symbol: defaultSymbol, view: null, viewRequest: 0, model: null, accountWindow: null,
    suggestions: [], suggestionIndex: -1, searchTimer: null, searchRequest: 0,
    filter: "all", events: [], byId: new Map(), rows: new Map(), groups: [],
    activeId: "", activeGroup: "", chart: null, bars: new Map(), frame: 0, loading: false, pinned: false,
    dateMode: "auto", manualStart: false, portfolioRequest: 0,
    appliedRange: null, chartRequestRange: null, dataStatus: null, singleReplay: null, forecast: null,
  };
  const numeric = (value) => Number.isFinite(num(value));
  const dateText = (value) => typeof value === "string" ? value.slice(0, 10) : "";
  const exactPrice = (value) => numeric(value) ? num(value).toFixed(5) : "—";
  const exactFee = (value) => numeric(value) ? num(value).toFixed(8) : "—";
  const variant = (event) => event.stage === "fill" && event.status === "partial" ? "partial" : event.stage;
  const eventName = (event) => event.status === "pending" ? "期末待模拟执行" : stageNames[variant(event)] || text(event.stage);
  const sideName = (event) => sideNames[event.action] || sideNames[event.side] || text(event.side);
  const eventSide = (event) => event.action === "REDUCE" || event.side === "SELL" || event.action === "SELL" ? "sell"
    : event.side === "BUY" || event.action === "BUY" ? "buy" : "";
  const eventDay = (event) => dateText(event.time);
  const filledShares = (event) => event.stage === "signal" ? null
    : event.stage === "fill" ? event.filled_shares ?? event.shares : event.filled_shares;
  const availableBars = (bar) => [bar.open, bar.high, bar.low, bar.close].every(numeric);
  const urlHash = () => new URLSearchParams(location.hash.split("?")[1] || "");
  const openPage = () => !page.hidden;
  const sealedChart = (query = urlHash()) => Boolean(query.get("backtest_run") || query.get("run_id"));
  const validRun = (value) => /^[a-z0-9][a-z0-9_.-]{0,127}$/i.test(value || "");

  function publishEvidenceContext(result) {
    const meta = result?.research?.meta;
    const context = result?.context;
    const expert = context?.profile === "expert";
    const detail = result?.research?.status === "available" && meta?.data_end ? {
      symbol: result.symbol, name: result.name, date: dateText(meta.data_end),
      start: local.appliedRange?.start || context?.start,
      end: local.appliedRange?.end || context?.end,
      report: ScoreContext.report(urlHash()),
      replay: context?.run_id ? {
        replay: context.run_id, cost: context.cost,
        ...(expert ? { account: context.replay?.account || result.strategies?.[0]?.id } : { fold: context.fold }),
      } : null,
      arms: context?.run_id && !expert ? arr(result.strategies).map(({id, label}) => ({id, label})) : [],
    } : null;
    document.dispatchEvent(new CustomEvent("khquant:stock-chart-context", { detail }));
  }

  function endpoint(action, params = {}) {
    return `/api/stock-chart/${action}?${new URLSearchParams(params)}`;
  }

  function feedback(message = "") {
    const target = $("#stock-chart-error");
    target.textContent = message;
    target.hidden = !message;
  }

  function calculation(message = "") {
    const target = $("#stock-chart-calculation");
    target.textContent = message;
    target.hidden = !message;
  }

  function closeSuggestions() {
    suggestions.hidden = true;
    symbolInput.setAttribute("aria-expanded", "false");
    symbolInput.removeAttribute("aria-activedescendant");
  }

  function searchInfo(message = "") {
    const node = $("#stock-chart-search-info");
    node.textContent = message;
    node.hidden = !message;
  }

  function buildSuggestions(rows) {
    local.suggestions = rows;
    local.suggestionIndex = -1;
    symbolInput.removeAttribute("aria-activedescendant");
    suggestions.replaceChildren(...rows.map((stock, index) => {
      const item = document.createElement("li");
      item.id = `stock-chart-suggestion-${index}`;
      item.dataset.suggestion = index;
      item.setAttribute("role", "option");
      item.setAttribute("aria-selected", "false");
      item.innerHTML = `<strong>${h(stock.name || stock.symbol)}</strong><span class="code">${h(stock.symbol)}</span>`;
      return item;
    }));
    suggestions.hidden = !rows.length;
    symbolInput.setAttribute("aria-expanded", String(!!rows.length));
  }

  async function search(query, request, choose = false) {
    if (!query) return;
    try {
      const result = await api(endpoint("search", { q: query }));
      if (request !== local.searchRequest) return;
      const matches = arr(result.symbols);
      if (choose && matches.length === 1) {
        selectMatched(matches[0].symbol);
        return;
      }
      buildSuggestions(matches);
      searchInfo(matches.length ? "" : "本地行情仓未匹配该代码或名称。");
    } catch (error) {
      if (request === local.searchRequest) searchInfo(error.message);
    }
  }

  function controlsDisabled(disabled) {
    for (const field of [startInput, endInput, apply]) field.disabled = disabled;
    const canReplay = !sealedChart() && modelAvailable();
    for (const field of [costSelect, ...Object.values(assumptions)]) field.disabled = disabled || !canReplay;
    replayButton.disabled = true;
    overlay.disabled = disabled || !arr(local.view?.strategies).some((strategy) => Object.hasOwn(accountNames, strategy.id)
      && (arr(strategy.events).length || arr(strategy.predictions).length || arr(strategy.positions).length));
    apply.textContent = disabled ? "读取中…" : "应用行情区间";
  }

  function renderRangeNote() {
    const range = local.appliedRange;
    const pending = range && (startInput.value !== range.start || endInput.value !== range.end);
    rangeNote.textContent = pending ? "日期已修改。点击“应用行情区间”更新图表。" : "";
    rangeNote.hidden = !pending;
  }

  function overlayEvidence(message = "", links = []) {
    overlayStatus.textContent = message;
    portfolioLinks.replaceChildren(...links);
  }

  function portfolioLink(run, account, symbol, cost, start, end) {
    const query = new URLSearchParams({ symbol, backtest_run: run, account, cost, start, end, overlay: "1" });
    const link = document.createElement("a");
    link.href = `#stock-chart?${query}`;
    link.className = "stock-chart-source-link";
    link.textContent = `查看${accountNames[account]}组合动作`;
    return link;
  }

  async function refreshPortfolioLinks() {
    const request = ++local.portfolioRequest;
    const linked = urlHash();
    const sourceBar = document.getElementById("stock-chart-market-source");
    if (sourceBar) { sourceBar.hidden = true; sourceBar.replaceChildren(); }
    const marketReturn = linked.get("market_return");
    if (marketReturn && /^#market(?:\?|$)/.test(marketReturn) && marketReturn.length < 4096) {
      const back = document.createElement("a");
      back.className = "stock-chart-source-link";
      back.href = marketReturn;
      back.textContent = "返回同一市场视图";
      const links = [back];
      const run = linked.get("market_run"), model = linked.get("market_model");
      const configured = linked.get("market_source_type") === "run" && validRun(run);
      const legacy = !linked.has("market_source_type") && !model && validRun(linked.get("backtest_run"));
      if (legacy || configured || /^[0-9a-f]{16}$/.test(model || "")) {
        const report = document.createElement("a");
        const query = new URLSearchParams(legacy ? { run: linked.get("backtest_run") }
          : configured ? { rag_run: run } : { rag_model: model, cost: linked.get("cost") || "normal" });
        for (const key of ["account", "date", "cost"]) {
          const value = linked.get("market_" + key);
          if (value) query.set(key, value);
        }
        for (const key of ["package_id", "report_page", "report_run", "report_account", "report_date"]) {
          if (linked.get(key)) query.set(key, linked.get(key));
        }
        report.className = "stock-chart-source-link";
        report.href = `#backtest?${query}`;
        report.textContent = legacy ? "查看来源回测账本" : "查看来源 RAG 回测账本";
        links.push(report);
      }
      const note = legacy ? "从市场复盘打开。可返回来源回测查看该账户的交易明细。"
        : "从 RAG 市场记录打开。此图展示所选日期内的本地原价；该账户的逐笔成交请查看来源回测账本。";
      overlayEvidence(note, links);
      if (sourceBar) {
        const description = document.createElement("p"); description.textContent = note;
        const visibleLinks = links.map((link) => {
          const copy = document.createElement("a"); copy.href = link.href; copy.textContent = link.textContent; copy.className = "table-button"; return copy;
        });
        sourceBar.replaceChildren(description, ...visibleLinks);
        sourceBar.hidden = false;
      }
      return;
    }
    const account = linked.get("account") || "full_pool";
    const strategy = arr(local.view?.strategies).find((item) => item.id === account);
    if (sealedChart(linked) || local.view?.context?.run_id) {
      const contextAccount = local.view?.context?.replay?.account;
      const empty = contextAccount === account && strategy?.status === "covered" && !arr(strategy.events).length;
      overlayEvidence(empty ? `此区间的${accountNames[account]}账本没有该股票的订单或成交。` : "");
      return;
    }
    if (!local.view || !overlay.disabled) {
      overlayEvidence();
      return;
    }
    const symbol = local.symbol;
    const { start, end } = local.view.context || {};
    const { cost } = requestSettings();
    if (!start || !end) { overlayEvidence(); return; }
    const current = () => request === local.portfolioRequest && openPage() && !sealedChart();
    overlayEvidence("叠加动作需要选择一份组合回测账本，正在查找…");
    try {
      const catalog = await api("/api/expert/market-runs");
      if (!current()) return;
      const candidates = arr(catalog.runs).filter((run) => run.origin === "ui" && run.kind !== "rag-replay" && run.cost === cost
        && /^[a-z0-9][a-z0-9_.-]{0,127}$/i.test(run.run_id)
        && /^\d{4}-\d{2}-\d{2}$/.test(run.actual_start) && /^\d{4}-\d{2}-\d{2}$/.test(run.actual_end)
        && run.actual_start <= end && start <= run.actual_end);
      for (const run of candidates) {
        const id = run.run_id;
        const reportUrl = `/api/expert/replays/${encodeURIComponent(id)}`;
        const report = await api(reportUrl).catch(() => null);
        if (!current()) return;
        if (report?.mode !== "expert_watchlist" || report.run?.run_id !== id
          || report.source?.cost !== cost || report.source?.plan_next) continue;
        const hasLedger = (name) => ["daily", "orders", "trades", "positions"].every((kind) =>
          report.accounts?.[name]?.downloads?.[kind] === `${reportUrl}/downloads/custom--${name}_${cost}_${kind}.parquet`);
        if (!hasLedger("full_pool")) continue;
        const rangeStart = start < run.actual_start ? run.actual_start : start;
        const rangeEnd = end > run.actual_end ? run.actual_end : end;
        const links = [portfolioLink(id, "full_pool", symbol, cost, rangeStart, rangeEnd)];
        if (arr(report.source.symbols).includes(symbol) && hasLedger("watchlist")) {
          links.push(portfolioLink(id, "watchlist", symbol, cost, rangeStart, rangeEnd));
        }
        overlayEvidence(`选择组合回测账本后可叠加 · 最近回测 ${dateText(run.created_at)} · ${rangeStart} 至 ${rangeEnd} · ${costNames[cost]}`, links);
        return;
      }
      overlayEvidence("这个日期和成本口径没有可叠加的组合回测。可在策略回测页查看或运行组合。");
    } catch {
      if (current()) overlayEvidence("暂时无法读取组合回测列表。可从策略回测页打开归档个股图。");
    }
  }

  function modelAvailable() {
    return (["approved", "production_fallback"].includes(local.model?.status) && Boolean(local.model.model_id))
      || (local.model?.status === "research_only" && Boolean(local.model.source_run_id) && /^[a-f0-9]{64}$/.test(local.model.model_version || ""));
  }

  function selectedModel(context = {}) {
    const source = context.replay?.source_run_id;
    const modelMatches = source ? source === (local.model?.source_run_id || local.model?.run_id)
      : context.model_id ? context.model_id === local.model?.model_id : !context.run_id;
    return modelMatches ? local.model : null;
  }

  function frozenModelCutoff(context = {}) {
    return dateText(context.model_as_of || selectedModel(context)?.as_of);
  }

  function renderModel() {
    const context = local.view?.context;
    const pinnedId = context?.model_id;
    const archiveSource = context?.replay?.source_run_id;
    const selected = selectedModel(context);
    const status = context?.replay?.approval || selected?.status;
    const tag = { approved: "正式模型", candidate: "研究候选", research_only: "研究候选", production_fallback: "生产回退" }[status]
      || (context?.run_id ? "归档回放" : "待发布");
    const cutoff = frozenModelCutoff(context);
    const label = local.pinned || ["production_fallback", "approved", "unavailable"].includes(status) ? selected?.label : "";
    const sourceRun = archiveSource || selected?.source_run_id || urlHash().get("source_run") || "";
    const modelId = pinnedId || selected?.model_id;
    modelBox.innerHTML = `<strong>${h(tag)}</strong>${label ? ` <span>${h(label)}</span>` : ""}` +
      (cutoff ? ` <span>冻结模型截至 ${h(cutoff)}</span>` : "") +
      (modelId ? ` <code>${h(modelId)}</code>` : "") +
      ((archiveSource || local.pinned) && sourceRun && sourceRun !== modelId ? ` <span>研究 ${h(sourceRun)}</span>` : "") +
      (urlHash().get("candidate_run") ? ` <span>候选回放 ${h(urlHash().get("candidate_run"))}</span>` : "");
  }

  function stateToURL() {
    const settings = requestSettings();
    if (local.appliedRange) Object.assign(settings, local.appliedRange);
    if (local.singleReplay?.id && local.singleReplay.criteria) {
      const { start, end, cost } = local.singleReplay.criteria;
      Object.assign(settings, { start: start || settings.start, end: end || settings.end, cost: cost || settings.cost });
      for (const key of accountFields) {
        if (local.singleReplay.criteria[key] !== undefined) settings[key] = local.singleReplay.criteria[key];
        else delete settings[key];
      }
    } else if (local.dateMode === "auto") {
      delete settings.end;
      if (!local.manualStart) delete settings.start;
    }
    const query = new URLSearchParams({ symbol: local.symbol, ...settings });
    const previous = urlHash();
    if (previous.get("symbol") === local.symbol && (previous.get("research_v2") === "1" || previous.get("study") === "repair")) {
      query.set("research_v2", "1");
      for (const key of ["research_run","research_extension","research_tail"]) {
        if (previous.get(key)) query.set(key, previous.get(key));
      }
    }
    for (const key of ["report_run", "report_date", "report_account", "report_page", "score_metric", "intent_id", "intent_run", "intent_revision", "source_run", "model_version", "backtest_run", "candidate_run", "account", "as_of", "run_id", "fold",
      "market_return", "market_run", "market_model", "market_source_type", "market_account", "market_date", "market_cost", "package_id"]) {
      if (previous.get(key)) query.set(key, previous.get(key));
    }
    if (local.singleReplay?.id && !sealedChart(query)) query.set("single_replay", local.singleReplay.id);
    if (local.pinned && local.model?.model_version) query.set("model_version", local.model.model_version);
    if (overlay.checked) query.set("overlay", "1");
    history.replaceState(null, "", `#stock-chart?${query}`);
  }

  function chooseSymbol(symbol, settings = {}) {
    const origin = ScoreContext.report(urlHash());
    endInput.max = origin?.date || "";
    if (origin && (!settings.end || settings.end > origin.date)) settings.end = origin.date;
    $("#stock-chart-market-source").hidden = true;
    local.symbol = symbol.toUpperCase();
    local.filter = "all";
    ++local.searchRequest;
    closeSuggestions();
    searchInfo();
    symbolInput.value = local.symbol;
    startInput.value = dateText(settings.start);
    const archive = Boolean(settings.as_of || settings.backtest_run || settings.run_id);
    local.dateMode = archive ? "archive" : settings.end ? "explicit" : "auto";
    local.manualStart = Boolean(settings.start);
    endInput.value = dateText(settings.end || settings.as_of);
    costSelect.value = Object.hasOwn(costNames, settings.cost) ? settings.cost : "normal";
    local.singleReplay = !settings.backtest_run && !settings.run_id && validRun(settings.single_replay) ? {
      id: settings.single_replay, status: "loading",
      criteria: { symbol: local.symbol, start: dateText(settings.start), end: dateText(settings.end), cost: settings.cost || "",
        source_run_id: settings.source_run || "", model_version: settings.model_version || "",
        package_id: settings.source_run && !settings.market_source_type && !settings.market_model ? settings.package_id : "",
        ...Object.fromEntries(accountFields.filter((key) => settings[key] !== undefined).map((key) => [key, settings[key]])) },
    } : null;
    for (const [key, input] of Object.entries(assumptions)) input.value = settings[key] || "";
    overlay.checked = settings.overlay === "1";
    $("#stock-chart-overlay-label").textContent = settings.account === "watchlist" ? "叠加关注股组合动作" : "叠加全池组合动作";
    return loadView();
  }

  function requestSettings() {
    const fields = { start: startInput.value, end: endInput.value, cost: costSelect.value || "normal" };
    for (const [key, input] of Object.entries(assumptions)) {
      if (input.value !== "" && input.validity.valid) fields[key] = key === "initial_cash" ? input.valueAsNumber : input.value;
    }
    return fields;
  }

  function resetView(message) {
    window.StockLab?.clear();
    publishEvidenceContext(null);
    local.forecast = null;
    forecastControls();
    forecastStatus("");
    forecastHistory.replaceChildren();
    $("#stock-forecast-history-note").textContent = "";
    $("#stock-forecast-summary").hidden = true;
    for (const id of ["stock-research-quality", "stock-research-forecast-table", "stock-research-audit", "stock-research-scenario-note"]) {
      $("#" + id).replaceChildren();
    }
    local.events = [];
    local.byId.clear();
    local.activeId = local.activeGroup = "";
    local.groups = [];
    markerLayer.replaceChildren();
    for (const box of [latestBox, rankBox]) {
      box.hidden = true;
      box.replaceChildren();
    }
    stage.hidden = true;
    $("#stock-chart-empty").hidden = false;
    $("#stock-chart-empty").textContent = message;
    $("#stock-chart-fit").disabled = true;
    $("#stock-chart-description").textContent = "";
    $("#stock-chart-dates").replaceChildren();
    $("#stock-layer-status").textContent = "";
    $("#stock-research-indicator-readout").textContent = "";
    for (const field of page.querySelectorAll("#stock-forecast-layers input")) {
      field.disabled = true;
      field.checked = false;
    }
    $("#stock-chart-readout").replaceChildren();
    $("#stock-chart-evidence-title").textContent = "区间证据";
    $("#stock-chart-coverage").textContent = "等待行情和回测账本。";
    $("#stock-chart-name").textContent = local.symbol || "日线图";
    renderSelection();
    renderLedger();
  }

  async function loadView(runReplay = null) {
    if (endInput.max && !endInput.value) endInput.value = endInput.max;
    const request = ++local.viewRequest;
    const query = new URLSearchParams({ symbol: local.symbol });
    if (startInput.value) query.set("start", startInput.value);
    if (endInput.value) query.set("end", endInput.value);
    const linked = urlHash();
    const backtestRun = linked.get("backtest_run") || "";
    let viewUrl = "";
    if (backtestRun) {
      query.set("account", linked.get("account") || "full_pool");
      viewUrl = `/api/expert/replays/${encodeURIComponent(backtestRun)}/stock-chart?${query}`;
    } else {
      const archiveRun = linked.get("run_id") || "";
      if (archiveRun) {
        query.set("run_id", archiveRun);
        query.set("cost", linked.get("cost") || $("#stock-chart-cost").value || "normal");
      }
      if (linked.get("fold")) query.set("fold", linked.get("fold"));
      viewUrl = endpoint("view", Object.fromEntries(query));
    }
    local.loading = true;
    checkReplay();
    replayResult.hidden = true;
    local.view = null;
    local.accountWindow = null;
    local.appliedRange = null;
    local.chartRequestRange = null;
    local.dataStatus = null;
    ++local.portfolioRequest;
    overlayEvidence();
    feedback();
    calculation();
    resetView("正在读取本地行情…");
    controlsDisabled(true);
    renderRangeNote();
    stage.setAttribute("aria-busy", "true");
    void api("/api/data/status").then((status) => {
      if (request !== local.viewRequest) return;
      local.dataStatus = status;
      if (local.view) renderDates();
    }).catch(() => {});
    try {
      const [prices, current] = await Promise.allSettled([
        api(viewUrl),
        readLinkedModel(linked, { refresh: true }),
      ]);
      if (request !== local.viewRequest) return;
      local.model = current.status === "fulfilled" ? current.value : null;
      local.pinned = Boolean(linked.get("source_run"));
      if (prices.status === "fulfilled") local.view = prices.value;
      renderModel();
      if (prices.status === "fulfilled") {
        const { symbol, name, context } = local.view;
        local.symbol = symbol || local.symbol;
        symbolInput.value = [...new Set([local.symbol, name].filter(Boolean))].join(" ");
        if (sealedChart(linked) && Object.hasOwn(costNames, context?.cost)) costSelect.value = context.cost;
        if (!startInput.value) startInput.value = dateText(context?.start);
        if (!endInput.value) endInput.value = dateText(context?.end);
        local.appliedRange = { start: startInput.value, end: endInput.value };
        local.chartRequestRange = {
          start: query.get("start") || dateText(local.view.context?.start),
          end: query.get("end") || dateText(local.view.context?.end),
        };
        renderView();
      }
      if (local.singleReplay?.id && !sealedChart(linked)) {
        try {
          await followSingleReplay(request);
        } catch (error) {
          if (request === local.viewRequest) showReplayError(error.message, "unavailable");
        }
        return;
      }
      if (prices.status === "rejected") {
        throw prices.reason;
      }
      stateToURL();
      if (sealedChart(linked)) {
        renderLatest(null, current.status === "rejected" && local.pinned ? current.reason?.message
          : "当前为归档图。策略动作以同一运行的图上标记与账本为准。");
        return;
      }
      if (!modelAvailable()) {
        const reason = current.status === "rejected" ? current.reason?.message : local.model?.reason;
        renderLatest(null, reason || "暂时没有可运行的当前模型。");
        return;
      }
      if (!runReplay) {
        renderLatest(null, "点击“运行单股回放”生成策略动作。图表工具栏可单独执行未来预测。");
        return;
      }
      try {
        await loadStockReplay(request, runReplay);
      } catch (error) {
        if (request === local.viewRequest) {
          if (local.singleReplay) showReplayError(error.message, local.singleReplay.id ? "unavailable" : "failed");
          else feedback(error.message);
        }
      }
    } catch (error) {
      if (request !== local.viewRequest) return;
      resetView("当前股票在所选区间没有可展示的本地行情。");
      feedback(error.message);
    } finally {
      if (request === local.viewRequest) {
        local.loading = false;
        controlsDisabled(false);
        checkReplay();
        const last = latestBar();
        const through = local.view?.research?.bars?.at(-1)?.time;
        if (!stage.hidden && last && through > last.time) {
          forecastStatus("区间末尾包含停牌或缺价日，请将结束日期设为最后真实收盘日 " + last.time + " 后再预测。", "failed");
        } else if (!stage.hidden && last && local.view?.research?.meta?.data_end === last.time) {
          local.forecast = { symbol: local.symbol, as_of: last.time, close: last.close, request, busy: false, run: null };
          forecastControls();
          void readForecastHistory(local.forecast, !sealedChart() && !local.singleReplay);
        }
        stage.removeAttribute("aria-busy");
        void refreshPortfolioLinks();
      }
    }
  }

  async function loadStockReplay(request, checked) {
    const payload = replayPayload();
    if (checked && (checked.key !== JSON.stringify(payload) ||
        (local.model.source_run_id && checked.source_run_id !== local.model.source_run_id) ||
        (local.model.model_version && checked.model_version !== local.model.model_version))) {
      throw new Error("回放参数或模型已变化，请重新核验。");
    }
    local.singleReplay = { id: null, criteria: payload, status: "loading" };
    replayState("loading", "正在提交独立单股回放。");
    const job = await submitReplay(payload, checked);
    if (request !== local.viewRequest) return;
    local.singleReplay.id = job.job_id;
    stateToURL();
    await followSingleReplay(request, job);
  }

  function replayPayload() {
    const payload = { symbol: local.symbol, ...requestSettings() };
    if (local.pinned) {
      payload.source_run_id = local.model.source_run_id;
      if (local.model.model_version) payload.model_version = local.model.model_version;
      const link = urlHash();
      if (link.has("package_id") && !link.has("market_model") && !link.has("market_source_type")) {
        if (!/^[a-f0-9]{64}$/.test(link.get("package_id")) || link.getAll("package_id").length !== 1
            || link.get("source_run") !== payload.source_run_id || link.get("model_version") !== payload.model_version) {
          throw new Error("单股回放策略包与专家来源不一致。");
        }
        payload.package_id = link.get("package_id");
      }
    }
    return payload;
  }

  async function submitReplay(payload, checked) {
    const job = await api("/api/expert/stock-replays", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
    });
    if (!validRun(job.job_id) || job.kind !== "replay" || job.run_id !== job.job_id) throw new Error("无法核验回放任务编号。");
    if (payload.package_id && payload.package_id !== job.replay_source?.package_id) throw new Error("回放返回的策略包与提交版本不一致。");
    if (["source_run_id", "model_version"].some(key => checked?.[key] && job.replay_source?.[key] !== checked[key])) {
      throw new Error("回放任务与预检模型不一致，未绑定该任务。请刷新后重试。");
    }
    return job;
  }

  function replayState(status, message = "") {
    local.singleReplay.status = status;
    local.singleReplay.message = message;
    calculation(status === "completed" ? "" : message);
    renderLedger();
  }

  function showReplayError(message, status) {
    replayState(status, message);
    renderLatest(null, message);
  }

  function matchesCriteria(actual, expected, keys) {
    return keys.every((key) => {
      if (expected[key] == null || expected[key] === "") return true;
      if (accountFields.includes(key)) return actual?.[key] != null && Number(actual[key]) === Number(expected[key]);
      return actual?.[key] === expected[key];
    });
  }

  async function followSingleReplay(request, submitted) {
    const binding = local.singleReplay;
    const id = binding.id;
    const statusUrl = `/api/expert/jobs/${encodeURIComponent(id)}`;
    let state = submitted || await api(statusUrl);
    if (request !== local.viewRequest) return;
    const fields = ["symbol", "start", "end", "cost"];
    const modelFields = ["source_run_id", "model_version", "package_id"];
    const source = state.replay_source || {};
    const validate = (entry) => {
      if (entry.job_id !== id || entry.run_id !== id || entry.kind !== "replay"
        || (binding.criteria.package_id && !entry.replay_source)
        || (entry.replay_request && (entry.replay_request.scope !== "single_stock"
          || !matchesCriteria(entry.replay_request, binding.criteria, fields)))
        || (entry.replay_source && (!matchesCriteria(entry.replay_source, binding.criteria, modelFields)
          || !matchesCriteria(entry.replay_source, source, modelFields)))) {
        throw new Error("回放记录与当前股票、日期、成本或来源模型不一致。");
      }
    };
    validate(state);
    if (state.replay_request) {
      binding.criteria = { ...binding.criteria, ...state.replay_request };
      stateToURL();
    }
    while (request === local.viewRequest && ["queued", "running"].includes(state.status)) {
      replayState(state.status, state.message || "正在核对模型和回放账本。");
      await new Promise((resolve) => setTimeout(resolve, 950));
      if (request !== local.viewRequest) return;
      state = await api(statusUrl);
      if (request !== local.viewRequest) return;
      validate(state);
    }
    if (request !== local.viewRequest) return;
    if (state.status !== "completed") {
      showReplayError(state.message || "单股回放未完成。", state.status === "failed" ? "failed" : "unavailable");
      return;
    }
    const result = await api(`/api/expert/replays/${encodeURIComponent(id)}`);
    if (request !== local.viewRequest) return;
    if (result.mode !== "expert_independent_stock" || result.run?.run_id !== id || result.chart?.context?.run_id !== id
      || result.chart?.symbol !== local.symbol || result.source?.scope !== "single_stock"
      || !matchesCriteria(result.source, binding.criteria, [...fields, ...accountFields, ...modelFields])
      || !matchesCriteria(result.source, state.replay_source || {}, modelFields)) {
      throw new Error("回放报告与当前股票、日期、成本或来源模型不一致。");
    }
    for (const key of fields) binding.criteria[key] = result.source[key];
    local.view = result.chart;
    local.accountWindow = result.window;
    local.appliedRange = { start: binding.criteria.start, end: binding.criteria.end };
    local.chartRequestRange = local.appliedRange;
    startInput.value = binding.criteria.start;
    endInput.value = binding.criteria.end;
    costSelect.value = binding.criteria.cost;
    binding.status = "completed";
    binding.message = "";
    renderModel();
    renderView();
    renderLatest(result.latest_action || result.chart.latest_action);
    calculation();
    stateToURL();
  }

  function predictionMetrics(prediction) {
    const quantiles = (prefix) => ["q10", "q50", "q90"].map((key) => pct(prediction[prefix + key])).join("／");
    if (!["rank_blend", "knn60_multimodal40_decision_rank"].includes(prediction.score_semantics)) {
      return [["五日超额收益 q10／q50／q90", quantiles("")]];
    }
    return [["融合排名分", decimals(prediction.score, 4)], ["KNN 分位", quantiles("knn_")],
      ["多模态分位", quantiles("multimodal_")], ["实际权重 KNN／多模态", `${pct(prediction.effective_knn_weight)}／${pct(prediction.effective_multimodal_weight)}`],
      ...(prediction.fallback_reason ? [["回退原因", prediction.fallback_reason]] : [])];
  }

  function renderLatest(action, reason) {
    latestBox.hidden = false;
    rankBox.hidden = !action?.original_pool;
    if (!action) {
      latestBox.innerHTML = '<h2>最新单股动作</h2><p>' + h(reason || "所选区间内暂无可用动作。") + "</p>";
      rankBox.replaceChildren();
      return;
    }
    const state = action.state;
    const direction = ["buy", "add"].includes(state) ? "buy" : ["sell", "reduce"].includes(state) ? "sell" : "";
    const fields = [
      ["信号日", dateText(action.signal_date)], ["下一计划执行日", dateText(action.next_trade_date)],
      ["当前持仓", numeric(action.current_shares) ? `${count(action.current_shares)} 股` : "—"],
      ["当前仓位", pct(action.current_weight)], ["目标仓位", pct(action.target_weight)],
      ...predictionMetrics(action),
      ["调仓状态", action.rebalance_due ? "当日调仓" : action.signal_date ? "未到调仓日" : "—"],
    ];
    const pending = action.pending_order;
    if (pending?.requested_shares > 0) {
      fields.push(["待模拟执行", `${sideNames[pending.side] || pending.side} ${count(pending.requested_shares)} 股`]);
    }
    latestBox.innerHTML = `<header><h2>最新单股动作</h2><strong class="stock-chart-side-${direction || "neutral"}">${h(action.label || actionNames[state] || "暂无可用动作")}</strong></header>` +
      `<dl>${metricItems(fields)}</dl>` + (action.reason ? `<p>${h(action.reason)}</p>` : "");
    const original = action.original_pool;
    if (!original) {
      rankBox.replaceChildren();
      return;
    }
    const inserted = original.rank_basis === "hypothetical_insertion";
    const total = numeric(original.total) ? num(original.total) + Number(inserted) : null;
    const rank = original.rank_basis === "unavailable" ? "不可用"
      : numeric(original.rank) && numeric(total) ? `${count(original.rank)}／${count(total)}` : "—";
    const status = actionNames[String(original.action || "").toLowerCase()] || original.action;
    rankBox.innerHTML = '<h2>全池参考</h2><dl>' + metricItems([
      [inserted ? "拟插入全池排名" : "同日分数排名", rank], ["全池动作", status], ["全池该股持仓", numeric(original.shares) ? `${count(original.shares)} 股` : "—"],
      ["全池该股仓位", pct(original.weight)],
    ]) + "</dl>" + (original.reason ? `<p>${h(original.reason)}</p>` : "");
  }

  function buildChart() {
    if (local.chart) return local.chart;
    if (!window.KHQuantStockResearch) return null;
    const chart = window.KHQuantStockResearch.create({
      host: $("#stock-chart-price"),
      onInspect: (bar, forecast, date, frequency) => renderReadout(bar, date, forecast, frequency),
      onDaySelected: (date) => document.dispatchEvent(new CustomEvent("khquant:stock-day", {
        detail: { symbol: local.symbol, date },
      })),
      onRender: positionMarkers,
    });
    local.chart = chart;
    return local.chart;
  }

  document.addEventListener("khquant:score-day", ({detail}) => {
    if (!openPage() || local.loading || detail.symbol !== local.symbol || stage.hidden) return;
    if (local.bars.has(detail.date) && local.chart?.state.frequency === "日线") local.chart.locate(detail.date);
  });

  function latestBar() {
    return [...local.bars.values()].findLast((bar) => availableBars(bar));
  }

  function forecastControls() {
    const current = local.forecast;
    const pending = !current || current.busy;
    const preview = document.querySelector('meta[name="khquant-read-only"]')?.content === "true";
    forecastButton.disabled = pending || preview;
    forecastButton.textContent = current?.busy ? "预测处理中…" : "执行未来预测";
    forecastButton.title = preview ? "只读预览，请在 8124 执行" : current?.run ? "重新执行并保留现有预测" : "预测未来五个交易日";
    $("#stock-forecast-fields").disabled = forecastButton.disabled;
    forecastHistory.disabled = pending || forecastHistory.options.length < 2;
  }

  function forecastStatus(message, state = "", progress = null) {
    const box = $("#stock-forecast-status"), bar = $("#stock-forecast-progress");
    box.hidden = !message;
    box.dataset.state = state;
    $("#stock-forecast-message").textContent = message;
    bar.hidden = !Number.isFinite(progress);
    if (!bar.hidden) bar.value = progress;
  }

  function matchesForecast(context, job) {
    return validRun(job.run_id) && job.symbol === context.symbol && job.as_of === context.as_of
      && Number.isFinite(job.close) && Math.abs(job.close - context.close) < 1e-7;
  }

  async function readForecastHistory(context, restore = false) {
    const { symbol, as_of, request } = context;
    const note = $("#stock-forecast-history-note");
    const ticket = context.historyTicket = Symbol();
    try {
      const data = await api(endpoint("forecasts", { symbol, as_of }));
      if (request !== local.viewRequest || ticket !== context.historyTicket) return;
      const runs = arr(data.runs).filter((run) => matchesForecast(context, run));
      const labels = { queued: "已排队", running: "预测中", failed: "执行失败", pass: "质量通过", fail: "质量未通过", unavailable: "不可用" };
      forecastHistory.replaceChildren(option("", "原图 · 保留加载时的预测状态"));
      for (const run of runs) {
        const mode = run.mode === "kronos" ? "Kronos" : "融合";
        const status = labels[run.quality_status] || labels[run.status] || "已完成";
        forecastHistory.append(option(run.run_id, `${shortTime(run.created_at)} · ${mode} · ${count(run.parameters?.samples)} 条 · ${status}`));
      }
      forecastHistory.value = context.run?.run_id || "";
      note.textContent = runs.length ? "选择记录即可查看，原始回放与账本保持不变。" : `${symbol} 截至 ${as_of} 暂无独立预测。`;
      forecastControls();
      if (restore && !context.busy && !context.run && local.view.research.prediction.status === "not_executed") {
        const latest = runs.find((run) => ["queued", "running", "completed"].includes(run.status));
        if (latest) void followForecast(context, latest.run_id);
      }
    } catch (error) {
      if (request === local.viewRequest && ticket === context.historyTicket) note.textContent = "历史读取失败 · " + error.message;
    }
  }

  async function followForecast(context, runId, payload) {
    if (!context || context.busy) return;
    context.busy = true;
    context.historyTicket = null;
    forecastControls();
    const { symbol, as_of, close, request } = context;
    forecastStatus(runId ? "正在核对历史预测…" : "正在提交五日预测…", "queued", 0);
    try {
      const read = () => api(endpoint("forecast", { run_id: runId }));
      let job = runId ? await read() : await api("/api/stock-chart/forecast", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ symbol, as_of, close, ...payload }),
      });
      const started = performance.now() / 1000 - (job.elapsed || 0);
      while (request === local.viewRequest) {
        if (!matchesForecast(context, job) || (runId && job.run_id !== runId)) throw new Error("任务编号、股票、截止日或收盘价不匹配。");
        runId = job.run_id;
        const elapsed = job.status === "running" ? Math.max(job.elapsed, performance.now() / 1000 - started) : job.elapsed;
        const info = [job.device, numeric(elapsed) ? decimals(elapsed, 1) + " 秒" : ""].filter(Boolean);
        if (job.status === "completed") {
          const prediction = job.prediction;
          if (!["pass", "fail"].includes(prediction?.status) || prediction.forecast?.length !== 5) {
            throw new Error(prediction?.reason || "缺少已核验的五日路径。");
          }
          const end = local.view.research.bars?.at(-1)?.time || context.as_of;
          if (prediction.forecast.some((row, i, rows) => !isoDate.test(row.date) || row.date <= (i ? rows[i - 1].date : end))) {
            throw new Error("预测日期重复或与历史行情重叠，请核验交易日历。");
          }
          // Keep the original chart and any archived replay prediction intact.
          local.chart.mount({ ...local.view, research: { ...local.view.research, prediction }, forecast_run_id: runId });
          context.run = job;
          const mode = prediction.fusion?.status === "available" ? "融合研究" : "Kronos";
          const status = prediction.status === "pass" ? "质量通过" : "质量未通过，仅展示采样情景";
          const origin = !payload ? "已恢复" : "已完成";
          forecastStatus([`${origin}${mode}`, status, ...info].join(" · "), prediction.status === "pass" ? "completed" : "failed");
          break;
        }
        if (!["queued", "running"].includes(job.status)) throw new Error(job.message || "预测任务未完成。");
        const progress = Math.min(100, Math.max(0, Number(job.progress) || 0));
        forecastStatus([job.message || "正在预测", progress + "%", ...info].join(" · "), job.status, progress);
        await new Promise((resolve) => setTimeout(resolve, 1200));
        if (request !== local.viewRequest) return;
        job = await read();
      }
    } catch (error) {
      if (request === local.viewRequest) forecastStatus("预测未更新 · " + error.message, "failed");
    } finally {
      if (request === local.viewRequest) {
        context.busy = false;
        forecastControls();
        void readForecastHistory(context);
      }
    }
  }

  forecastSettings.addEventListener("click", () => {
    forecastForm.hidden = !forecastForm.hidden;
    forecastSettings.setAttribute("aria-expanded", String(!forecastForm.hidden));
    if (!forecastForm.hidden && local.forecast && !local.forecast.busy) void readForecastHistory(local.forecast);
  });
  forecastHistory.addEventListener("change", () => {
    if (forecastHistory.value) void followForecast(local.forecast, forecastHistory.value);
    else {
      local.forecast.run = null;
      local.chart.mount(local.view);
      forecastStatus("");
      forecastControls();
    }
  });
  forecastButton.addEventListener("click", () => {
    for (const name of ["temperature", "top_p"]) {
      const input = forecastForm.elements.namedItem(name);
      input.setCustomValidity(input.valueAsNumber <= 0 ? "请输入大于零的数值。" : "");
    }
    if (!forecastForm.checkValidity()) {
      if (forecastForm.hidden) forecastSettings.click();
      forecastForm.reportValidity();
      return;
    }
    const payload = Object.fromEntries(new FormData(forecastForm));
    for (const name of ["lookback", "samples", "temperature", "top_p", "seed"]) payload[name] = Number(payload[name]);
    void followForecast(local.forecast, null, payload);
  });
  forecastForm.addEventListener("submit", (event) => { event.preventDefault(); forecastButton.click(); });

  function renderReadout(bar, date = "", forecast = null, frequency = "日线") {
    window.StockLab?.cursor(forecast || frequency !== "日线" ? null : dateText(bar?.time || date));
    const readout = $("#stock-chart-readout");
    if (forecast) {
      const fused = local.chart?.state.fusion.find((row) => row.date === date);
      const range = (row) => ["close_p10", "close", "close_p90"].map((key) => decimals(row[key], 2)).join(" / ");
      readout.innerHTML = metricItems([["预测交易日", date], ["Kronos P10 / P50 / P90", range(forecast)],
        ...(fused ? [["融合 P10 / P50 / P90", range(fused)]] : []),
        ["模型中位量", count(forecast.volume)], ["性质", "冻结模型情景 · 非实际成交"]]);
      return;
    }
    const daily = frequency === "日线";
    const period = bar?.period_start && bar?.period_end ? `${bar.period_start} 至 ${bar.period_end}`
      : bar?.period || bar?.time || date;
    const volumeShares = bar && Object.hasOwn(bar, "volume_shares") ? bar.volume_shares : bar?.volume;
    const volume = numeric(volumeShares) ? `${count(volumeShares)} 股`
      : bar?.volume_status === "unit_unverified" ? "单位待核"
        : bar?.volume_status === "price_reference_conflict" ? "价格待核" : "—";
    const fields = [[daily ? "交易日" : frequency === "周线" ? "交易周" : "交易月", daily ? bar?.time || date : period],
      ["开", decimals(bar?.open, 2)], ["高", decimals(bar?.high, 2)], ["低", decimals(bar?.low, 2)], ["收", decimals(bar?.close, 2)],
      [daily ? "成交量" : "成交量（当期累计）", volume]];
    if (bar?.status === "incomplete") fields.push(["状态", "行情覆盖不完整"]);
    else if (!daily && bar?.is_closed === false) fields.push(["状态", "形成中"]);
    else if (bar && !availableBars(bar)) fields.push(["状态", stateNames[bar.status] || bar.status || "无有效价格"]);
    readout.innerHTML = metricItems(fields);
  }

  function renderDates() {
    const result = local.view;
    const context = result?.context || {};
    const last = latestBar();
    const requested = local.chartRequestRange;
    const archiveEnd = dateText(context.archive_end);
    const frozenEnd = frozenModelCutoff(context);
    const update = local.dataStatus?.active_job;
    const updateTarget = dateText(update?.target_date || local.dataStatus?.target_date);
    $("#stock-chart-dates").innerHTML = metricItems([
      ["实际收盘", last ? `${decimals(last.close, 2)} 元` : null],
      ["区间行情末根", dateText(last?.time)],
      ["请求区间", requested?.start && requested?.end ? `${requested.start} 至 ${requested.end}` : null],
      ...(archiveEnd ? [["归档回放截止", archiveEnd]] : []),
      ["冻结模型截止", frozenEnd || "未核验"],
      ...(updateTarget ? [[update ? "正在更新目标" : "当前可更新至", updateTarget]] : []),
    ]);
  }

  function renderView() {
    const result = local.view;
    const context = result.context || {};
    const held = new Map(arr(result.bars).map((bar) => [dateText(bar.time), bar]));
    for (const row of arr(result.nontrading)) {
      const day = dateText(row.time);
      if (day && !held.has(day)) held.set(day, { time: day, status: row.status });
    }
    // Event-only dates retain a slot without implying a trade-price observation.
    for (const strategy of arr(result.strategies)) {
      for (const event of arr(strategy.events)) {
        const day = eventDay(event);
        if (event.status !== "pending" && day && !held.has(day)) held.set(day, { time: day, status: "missing" });
      }
    }
    local.bars = new Map([...held.entries()].sort(([left], [right]) => left.localeCompare(right)));
    const observed = [...local.bars.values()].filter(availableBars);
    const title = [...new Set([result.name, result.symbol || local.symbol].filter(Boolean))].join("  ");
    $("#stock-chart-name").textContent = title;
    const priceLabel = context.price_source === "raw_warehouse_archive_window" ? "归档区间内的本地原价"
      : ["frozen_raw", "snapshot"].includes(context.price_source) ? "封存未复权日线" : "未复权日线";
    $("#stock-chart-description").textContent = [priceLabel, context.model_id ? "独立单股回放" : "",
      context.cost && costNames[context.cost]].filter(Boolean).join(" · ");
    renderDates();
    renderRangeNote();
    const emptyBox = $("#stock-chart-empty");
    const researchReady = result.research?.status === "available";
    emptyBox.hidden = !!observed.length && researchReady;
    stage.hidden = !observed.length || !researchReady;
    $("#stock-chart-fit").disabled = !observed.length || !researchReady;
    const plot = observed.length && researchReady ? buildChart() : null;
    if (plot) {
      plot.mount(result);
    } else {
      emptyBox.hidden = false;
      emptyBox.textContent = observed.length ? result.research?.reason || "研究图层暂不可用，仍可检查行情与账本证据。" : "所选区间没有可展示的原始日线。";
      stage.hidden = true;
      $("#stock-chart-fit").disabled = true;
      renderReadout(latestBar());
    }
    renderCoverage();
    renderEvents();
    publishEvidenceContext(result);
    window.StockLab?.show(result.symbol || local.symbol, context, local.appliedRange, observed);
  }

  function renderCoverage() {
    const result = local.view;
    const context = result.context || {};
    const raw = [...local.bars.values()].filter(availableBars);
    const untraded = arr(result.nontrading).filter((row) => row.status === "suspended").length;
    const coverage = context.replay?.coverage;
    const items = [["有效行情", `${count(raw.length)} 日`],
      [context.run_id ? "归档覆盖区间" : "证券行情覆盖区间",
        context.coverage_start && context.coverage_end ? `${dateText(context.coverage_start)} 至 ${dateText(context.coverage_end)}` : context.model_id ? "当前区间无覆盖" : "本地行情"],
      ["有证据停牌", `${count(untraded)} 日`]];
    const requested = local.chartRequestRange;
    const clippedStart = dateText(context.start);
    const clippedEnd = dateText(context.end);
    items.push(
      ["请求区间", requested?.start && requested?.end ? `${requested.start} 至 ${requested.end}` : "—"],
      ["实际载入区间", clippedStart && clippedEnd ? `${clippedStart} 至 ${clippedEnd}` : "—"],
      [context.run_id ? "归档区间行情末根" : "证券真实行情截止",
        dateText(context.run_id ? raw.at(-1)?.time : result.last_date) || "区间无日线"],
    );
    if (coverage?.model_start && local.accountWindow?.initial_position === "cash") items.push(
      ["独立账户起点", dateText(coverage.model_start)],
      ["起始仓位", "全现金"],
      ["起始资金", `${count(local.accountWindow.initial_cash)} 元`],
    );
    const singleRows = arr(arr(result.strategies).find((strategy) => strategy.id === "single_stock")?.predictions);
    if (singleRows.length) items.push(["单股分数覆盖", `${dateText(singleRows[0].time)} 至 ${dateText(singleRows.at(-1).time)}`]);
    if (coverage?.eligible_first_session) items.push(["特征通过预热", `${dateText(coverage.eligible_first_session)} 至 ${dateText(coverage.eligible_last_session)}`]);
    const effective = [...new Set(Object.values(context.replay?.devices?.effective_devices || {}).filter((item) => item !== "rule"))];
    if (effective.length) items.push(["模型推理", effective.join("／")]);
    const entries = visibleStrategies();
    const warnings = arr(result.warnings);
    const strategies = entries.length ? `<ul class="stock-chart-state-list">${entries.map((strategy) => {
      const status = !arr(strategy.events).length && strategy.status === "covered" ? "no_events"
        : !arr(strategy.events).length && strategy.status === "replayed" ? "replayed_without_orders" : strategy.status;
      return `<li><strong>${h(strategy.label || strategy.id)}</strong><span>${h(stateNames[status] || status || "—")}</span></li>`;
    }).join("")}</ul>` : "";
    const archive = arr(result.sources).find((source) => /^\/api\/expert\/replays\/[a-z0-9_.-]+$/i.test(source.report_url || ""));
    $("#stock-chart-coverage").innerHTML = `<dl class="stock-chart-evidence-list">${metricItems(items)}</dl>${strategies}` +
      (warnings.length ? `<ul class="stock-chart-warnings">${warnings.map((message) => `<li>${h(message)}</li>`).join("")}</ul>` : "") +
      (archive ? `<a class="stock-chart-source-link" href="${h(archive.report_url)}">查看回放报告</a>` : "");
    renderResearchEvidence();
  }

  function renderResearchEvidence() {
    const strategies = visibleStrategies();
    const modelRows = strategies.map((strategy) => {
      const prediction = arr(strategy.predictions).at(-1);
      return `<section class="stock-chart-model-row"><strong>${h(strategy.label || strategy.id)}</strong>` +
        (prediction ? `<dl>${metricItems([["信号日", dateText(prediction.time)], ...predictionMetrics(prediction), ["第5日端点", dateText(prediction.label_end)]])}</dl>`
          : "<p>未执行或无该股票的冻结模型预测。</p>") + "</section>";
    });
    const price = local.view?.price_research || {};
    const endpointPrediction = arr(price.predictions).at(-1);
    const priceHtml = price.status === "available" && endpointPrediction
      ? `<section class="stock-chart-model-row"><strong>独立绝对收益价位研究</strong><dl>${metricItems([
        ["信号日／基准复权收盘", `${dateText(endpointPrediction.time)}／${exactPrice(endpointPrediction.base_price)}`],
        ["绝对收益 q10／q50／q90", `${pct(endpointPrediction.q10)}／${pct(endpointPrediction.q50)}／${pct(endpointPrediction.q90)}`],
        ["第5日复权价位 q10／q50／q90", `${exactPrice(endpointPrediction.price_q10)}／${exactPrice(endpointPrediction.price_q50)}／${exactPrice(endpointPrediction.price_q90)}`],
        ["成熟实际收益", numeric(endpointPrediction.target) ? pct(endpointPrediction.target) : "尚未成熟"],
      ])}</dl><p>${h(price.note || "复权端点仅供研究。")}</p></section>`
      : `<section class="stock-chart-model-row"><strong>独立绝对收益价位研究</strong><p>${price.status === "available" ? "该股票在此区间没有冻结价位预测。" : "未执行；当前归档没有独立价位研究。"}</p></section>`;
    $("#stock-chart-model-evidence").innerHTML = modelRows.join("") + priceHtml +
      "<p class=\"stock-research-note\">收益分位衡量第5日相对沪深300的预测收益。混合策略的排名分按同交易日截面合成。所有结果仅供研究。</p>";

    const operations = strategies.flatMap((strategy) => {
      const label = strategy.label || strategy.id;
      const rows = arr(strategy.decision_evidence?.operations).map((operation) => ({ ...operation, label }));
      if (strategy.id !== "single_stock") return rows;
      for (const event of arr(strategy.events)) {
        if (event.status !== "pending" || rows.some((operation) => operation.order_status === "pending"
          && operation.signal_date === event.signal_date && operation.side === event.side)) continue;
        rows.push({ ...event, label, order_date: event.execution_date, order_status: "期末待模拟执行" });
      }
      return rows;
    });
    const zeroSessions = strategies.flatMap((strategy) => arr(strategy.decision_evidence?.sessions)
      .filter((session) => session.qualified_candidates === 0).map((session) => dateText(session.signal_date)));
    const target = $("#stock-chart-target-operations");
    const targetSummary = !strategies.length ? "选择回测账本后可查看该股票的策略目标。"
      : strategies.some((strategy) => !strategy.decision_evidence || strategy.decision_evidence.status === "unavailable")
        ? "此归档未保存目标操作明细，订单、模拟成交和拒单可在下方账本查看。"
        : "此区间没有该股票的目标操作。";
    target.innerHTML = (operations.length ? scrollTable([
      ["信号日", "nowrap"], ["计划／执行日", "nowrap"], ["策略", "nowrap"], ["目标操作", "nowrap"], ["目标仓位", "numeric"],
      ["委托股数", "numeric"], ["成交股数", "numeric"], ["订单状态", "nowrap"], ["原因", "wrap"],
    ], operations.toReversed().map((operation) => [
      h(dateText(operation.signal_date)), h(dateText(operation.order_date)), h(operation.label), h(sideName(operation)), h(pct(operation.target_weight)),
      h(count(operation.requested_shares)), h(count(operation.fill_shares)), h(operation.order_status === "pending" ? "期末待模拟执行" : operation.order_status || "未生成订单"),
       h(operation.order_reason || operation.plan_reason),
    ])) : `<p class="stock-chart-target-empty">${h(targetSummary)}</p>`) +
      (zeroSessions.length ? `<p class="stock-research-note">其中 ${count(zeroSessions.length)} 个调仓日在全池严格 score &gt; 0 后零候选：${h(zeroSessions.slice(0, 6).join("、"))}${zeroSessions.length > 6 ? "…" : ""}</p>` : "");
  }

  function visibleStrategies() {
    return arr(local.view?.strategies).filter((strategy) => strategy.id === "single_stock"
      || (["full_pool", "watchlist"].includes(strategy.id) && overlay.checked));
  }

  function renderEvents() {
    local.events = visibleStrategies().flatMap((strategy) => {
      return arr(strategy.events).filter((event) => event.status !== "pending" || strategy.id === "single_stock").map((event, row) => ({ ...event,
        key: `${strategy.id}|${event.id ?? row}`, arm: strategy.id, label: strategy.label || strategy.id,
      }));
    }).sort((left, right) => eventDay(left).localeCompare(eventDay(right)) || left.stage.localeCompare(right.stage));
    local.byId = new Map(local.events.map((item) => [item.key, item]));
    if (!local.byId.has(local.activeId)) local.activeId = local.activeGroup = "";
    renderGroups();
    renderSelection();
    renderLedger();
  }

  function groupKey(event) {
    return `${eventDay(event)}|${variant(event)}|${eventSide(event)}|${event.arm}`;
  }

  function renderGroups() {
    const grouped = new Map();
    for (const event of local.events) {
      const key = groupKey(event);
      if (!eventDay(event)) continue;
      if (!grouped.has(key)) grouped.set(key, []);
      grouped.get(key).push(event);
    }
    const groups = [...grouped].map(([key, events]) => {
      const first = events[0];
      const day = eventDay(first);
      const stage = variant(first);
      const side = eventSide(first);
      const reference = first.arm === "full_pool";
      const sides = [...new Set(events.map(sideName))];
      const button = document.createElement("button");
      button.type = "button";
      button.className = `stock-chart-marker ${stage} ${side ? `stock-chart-side-${side}` : ""}`;
      button.dataset.stockGroup = key;
      button.dataset.stockSide = side;
      button.dataset.stockTrack = first.arm;
      button.hidden = true;
      button.title = `${day} ${first.label} ${eventName(first)} ${sides.join("／")}`;
      button.setAttribute("aria-label", button.title);
      const caption = events.length > 1 ? String(events.length) : sides[0]?.slice(0, 1) || "";
      button.innerHTML = `<i class="stock-chart-glyph ${stage}" aria-hidden="true"></i><span aria-hidden="true">${h(caption)}</span>`;
      const opposite = side === "buy" ? "sell" : "buy";
      const split = side && grouped.has(`${day}|${stage}|${opposite}|${first.arm}`);
      const peer = grouped.has(`${day}|${stage}|${side}|${reference ? "single_stock" : "full_pool"}`);
      return { key, day, events, button, stage, side, split, peer, reference };
    });
    local.groups = groups;
    markerLayer.replaceChildren(...groups.map((group) => group.button));
    updateSelected();
    positionMarkers();
  }

  function positionMarkers() {
    if (local.frame) return;
    local.frame = requestAnimationFrame(() => {
      local.frame = 0;
      const plot = local.chart;
      if (!plot || stage.hidden || !openPage()) return;
      const height = $("#stock-chart-price").clientHeight;
      markerLayer.classList.toggle("compact", plot.compact());
      for (const group of local.groups) {
        const item = group.events.find((event) => numeric(event.price));
        const point = plot.point(group.day, item ? num(item.price) : null);
        if (!point) {
          group.button.hidden = true;
          continue;
        }
        const offsets = { signal: 17, fill: -17, partial: -34, rejected: -49 };
        const level = group.stage === "signal" ? Math.max(point.priceY ?? 18, point.lowY ?? 18) : Math.min(point.priceY ?? 81, point.highY ?? 81);
        const y = Math.min(height - 62, Math.max(12, level + offsets[group.stage]));
        group.button.hidden = !point.visible || point.x < 4 || point.x > point.width - 4 || !Number.isFinite(y);
        if (!group.button.hidden) {
          const sideOffset = group.split ? (group.side === "buy" ? -8 : 8) : 0;
          const trackOffset = group.peer ? (group.reference ? 6 : -6) : 0;
          group.button.style.left = `${Math.min(point.width - 8, Math.max(8, point.x + sideOffset + trackOffset))}px`;
          group.button.style.top = `${y + (group.reference ? 8 : 0)}px`;
        }
      }
    });
  }

  function ledgerLink(event) {
    if (/^\/api\/(?:latent\/runs|stock-chart\/replays)\/[a-z0-9_-]+\/downloads\/[a-z0-9_.-]+$/i.test(event.source_url || "")) return event.source_url;
    if (/^\/api\/expert\/replays\/[a-z0-9_.-]+\/downloads\/[a-z0-9_.-]+$/i.test(event.source_url || "")) return event.source_url;
    if (event.source_url?.startsWith("/api/stock-chart/legacy-evidence?")) {
      const candidate = new URL(event.source_url, location.origin);
      const fields = [...candidate.searchParams.keys()].sort();
      if (candidate.origin === location.origin && candidate.pathname === "/api/stock-chart/legacy-evidence"
          && fields.join(",") === "event_id,source_id,symbol") return candidate.pathname + candidate.search;
    }
    const context = local.view?.context || {};
    const filename = String(event.source_file || "").split(/[\\/]/).at(-1);
    const runId = context.run_id;
    if (!/^[a-z0-9_-]+$/i.test(runId || "") || !/^[a-z0-9_]+$/i.test(context.fold || "")) return "";
    const valid = new Set([
      `${event.arm}_${context.cost}_orders.parquet`, `${event.arm}_${context.cost}_trades.parquet`,
      `${event.arm}_predictions.parquet`, "domestic_predictions.parquet",
    ]);
    return valid.has(filename) && /^[a-z0-9_.-]+$/i.test(filename)
      ? `/api/latent/runs/${encodeURIComponent(runId)}/downloads/${encodeURIComponent(`${context.fold}--${filename}`)}` : "";
  }

  function renderSelection() {
    const active = local.byId.get(local.activeId);
    const region = $("#stock-chart-events");
    $("#stock-chart-event-day").textContent = active ? eventDay(active) : "";
    if (!active) {
      region.textContent = local.view && !local.events.length ? "当前策略和区间没有可定位的事件。" : "选择图上标记或账本行，查看对应记录。";
      return;
    }
    const group = local.groups.find((item) => item.key === groupKey(active));
    const options = group && group.events.length > 1 ? `<div class="stock-chart-group-list" aria-label="同一交易日的事件">${group.events.map((entry) =>
      `<button type="button" class="table-button" data-stock-event="${h(entry.key)}"${entry.key === active.key ? ' aria-current="true"' : ""}>${h(entry.label)} · ${h(sideName(entry))}</button>`
    ).join("")}</div>` : "";
    const executionLabel = { signal: "计划执行日", fill: "成交日", rejected: "尝试执行日" };
    const details = [["信号日期", active.signal_date], [executionLabel[active.stage] || "执行日", active.execution_date],
      [active.stage === "signal" ? "信号参考价" : "模拟成交价", active.stage === "rejected" ? "—" : exactPrice(active.price)],
      ["委托股数", count(active.requested_shares)], ["成交股数", count(filledShares(active))], ["费用（元）", exactFee(active.fee)]];
    if (numeric(active.transfer_fee)) details.push(["其中过户费（元）", exactFee(active.transfer_fee)]);
    const link = ledgerLink(active);
    const downloadName = link.startsWith("/api/stock-chart/legacy-evidence?") ? "legacy-trade.csv"
      : link ? decodeURIComponent(link.split("/").at(-1)) : "";
    const source = active.source_file ? `<p class="stock-chart-source">${h(active.source_file)}${numeric(active.source_row) ? ` · 源行 ${h(active.source_row)}` : ""}</p>` : "";
    region.innerHTML = `<div class="stock-chart-selection"><strong>${h(active.label)}</strong>${eventTag(active)}</div>${options}` +
      `<dl class="stock-chart-event-values">${metricItems(details)}</dl>` +
      (active.reason ? `<p class="stock-chart-reason">${h(active.reason)}</p>` : "") + source +
      (link ? `<a class="stock-chart-source-link" href="${h(link)}" download="${h(downloadName)}">下载对应证据表</a>` : "");
  }

  function eventTag(event) {
    const side = eventSide(event);
    return `<span class="stock-chart-event-tag ${h(variant(event))} ${side ? `stock-chart-side-${side}` : ""}" data-stock-side="${side}"><i class="stock-chart-glyph ${h(variant(event))}" aria-hidden="true"></i>${h(eventName(event))} · ${h(sideName(event))}</span>`;
  }

  function renderLedger() {
    for (const button of page.querySelectorAll("[data-stock-stage]")) {
      button.setAttribute("aria-pressed", String(button.dataset.stockStage === local.filter));
    }
    const shown = local.events.filter((event) => local.filter === "all" || event.stage === local.filter);
    local.rows = new Map();
    const replay = local.singleReplay;
    const { id, status, criteria } = replay || {};
    const range = criteria?.start && criteria?.end ? `${criteria.start} 至 ${criteria.end}` : "";
    const account = arr(local.view?.strategies).find((strategy) => strategy.id === "single_stock");
    const lastScore = status === "completed" ? dateText(arr(account?.predictions).at(-1)?.time) : "";
    const state = { loading: "正在读取单股回放", queued: "单股回放已排队", running: "单股回放运行中",
      failed: "单股回放失败", unavailable: "暂无法核验单股回放", completed: "单股回放已完成" }[status];
    replayLedgerStatus.hidden = !state;
    replayLedgerStatus.textContent = [state, id, range, lastScore ? `分数覆盖至 ${lastScore}` : "", replay?.message].filter(Boolean).join(" · ");
    if (!shown.length) {
      const pending = ["loading", "queued", "running"].includes(status);
      const title = pending ? "等待回放账本" : status === "failed" ? "本次回放未生成账本"
        : status === "unavailable" ? "暂无法读取回放账本"
        : local.events.length ? "所选筛选没有记录" : status === "completed" ? "所选区间没有账本事件" : "暂无账本记录";
      const note = pending ? "任务完成后会显示独立单股的信号、模拟成交和拒单。"
        : ["failed", "unavailable"].includes(status) ? replay.message : local.events.length ? "可以切换筛选查看其他类型的记录。"
          : status === "completed" ? "本次回放已完成，所选账户在此区间无委托、成交或拒单。"
            : local.view?.context?.run_id ? "当前归档的所选账户在此区间没有账本事件。"
              : local.view ? "请选择回放，或运行独立单股回放。" : "待载入回测证据。";
      ledger.innerHTML = empty(title, note);
      return;
    }
    ledger.innerHTML = table([
      ["事件日期", "nowrap"], ["账户来源"], ["事件", "nowrap"], ["信号日", "nowrap"], ["计划／执行日", "nowrap"],
      ["参考／成交价", "numeric"], ["委托股数", "numeric"], ["成交股数", "numeric"], ["费用（元）", "numeric"], ["原因", "wrap"],
    ], shown.toReversed().map((event) => [
      `<button type="button" class="table-button code" data-stock-event="${h(event.key)}">${h(eventDay(event))}</button>`,
      `<span class="stock-chart-track" data-stock-track="${h(event.arm)}">${h(event.label)}</span>`, eventTag(event), h(event.signal_date), h(event.execution_date),
      h(event.stage === "rejected" ? "—" : exactPrice(event.price)), h(count(event.requested_shares)),
      h(count(filledShares(event))), h(exactFee(event.fee)), h(event.reason),
    ]));
    local.rows = new Map([...ledger.querySelectorAll("[data-stock-event]")].map((node) => [node.dataset.stockEvent, node]));
    updateSelected();
  }

  function updateSelected() {
    for (const [id, node] of local.rows) {
      if (id === local.activeId) node.setAttribute("aria-current", "true");
      else node.removeAttribute("aria-current");
    }
    for (const group of local.groups) {
      group.button.setAttribute("aria-pressed", String(group.key === local.activeGroup));
    }
  }

  function locateCandle(event) {
    const plot = local.chart;
    const day = eventDay(event);
    if (!plot || stage.hidden || !local.bars.has(day)) return;
    plot.locate(day);
    renderReadout(local.bars.get(day), day);
  }

  function chooseEvent(id, fromChart = false) {
    const event = local.byId.get(id);
    if (!event) return;
    local.activeId = event.key;
    local.activeGroup = groupKey(event);
    if (local.filter !== "all" && event.stage !== local.filter) {
      local.filter = "all";
      renderLedger();
    }
    updateSelected();
    renderSelection();
    locateCandle(event);
    if (fromChart) {
      const row = local.rows.get(event.key)?.closest("tr");
      if (row) ledger.scrollTop = Math.max(0, row.offsetTop - ledger.offsetTop - 43);
    }
    if (!fromChart && !stage.hidden) stage.scrollIntoView({ block: "nearest" });
  }

  function selectMatched(symbol) {
    const settings = Object.fromEntries(urlHash());
    if (symbol.toUpperCase() !== local.symbol && settings.report_page === "intent") {
      const target = new URLSearchParams({symbol: symbol.toUpperCase(), cost: costSelect.value});
      for (const key of ["start", "end"]) if (settings[key]) target.set(key, settings[key]);
      location.hash = "#stock-chart?" + target;
      return;
    }
    if (symbol.toUpperCase() !== local.symbol) delete settings.single_replay;
    return chooseSymbol(symbol, settings);
  }

  function moveSuggestion(index) {
    const items = [...suggestions.children];
    if (!items.length) return;
    local.suggestionIndex = (index + items.length) % items.length;
    items.forEach((item, position) => item.setAttribute("aria-selected", String(position === local.suggestionIndex)));
    const current = items[local.suggestionIndex];
    symbolInput.setAttribute("aria-activedescendant", current.id);
    current.scrollIntoView({ block: "nearest" });
  }

  symbolInput.addEventListener("focus", () => symbolInput.select());
  symbolInput.addEventListener("input", () => {
    clearTimeout(local.searchTimer);
    closeSuggestions();
    searchInfo();
    const request = ++local.searchRequest;
    const query = symbolInput.value.trim();
    if (query) local.searchTimer = setTimeout(() => search(query, request), 180);
  });
  symbolInput.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      closeSuggestions();
    } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      if (!suggestions.hidden) {
        event.preventDefault();
        const start = local.suggestionIndex < 0 && event.key === "ArrowUp" ? 0 : local.suggestionIndex;
        moveSuggestion(start + (event.key === "ArrowDown" ? 1 : -1));
      }
    } else if (event.key === "Enter") {
      event.preventDefault();
      clearTimeout(local.searchTimer);
      const query = symbolInput.value.trim();
      const chosen = !suggestions.hidden && local.suggestions[Math.max(0, local.suggestionIndex)];
      if (chosen) selectMatched(chosen.symbol);
      else if (/^\d{6}\.(?:SH|SZ|BJ)$/i.test(query)) selectMatched(query.toUpperCase());
      else search(query, ++local.searchRequest, true);
    }
  });
  suggestions.addEventListener("pointerdown", (event) => event.preventDefault());
  suggestions.addEventListener("click", (event) => {
    const item = event.target.closest("[data-suggestion]");
    if (item) selectMatched(local.suggestions[Number(item.dataset.suggestion)].symbol);
  });
  document.addEventListener("click", (event) => {
    if (!event.target.closest(".stock-chart-search")) closeSuggestions();
  });
  // A single-stock replay can have a shorter calendar than both the price chart and V2.
  let replayTicket = 0, replayTimer, checkedReplay, suggestion;
  function checkReplay(range = null, delay = 0) {
    clearTimeout(replayTimer);
    const ticket = ++replayTicket;
    checkedReplay = suggestion = null;
    replayButton.disabled = true;
    replaySuggest.hidden = replayRetry.hidden = true;
    replayCoverage.textContent = "";
    if (!replaySettings.open || local.loading || !openPage() || !local.view || sealedChart() || !modelAvailable()) return;
    if (!form.checkValidity() || endInput.value < startInput.value) {
      replayCoverage.textContent = "请核对回放日期、资金和费用。";
      return;
    }
    replayCoverage.textContent = "正在核验单股回放区间…";
    replayTimer = setTimeout(async () => {
      try {
        const payload = replayPayload();
        const key = JSON.stringify(payload);
        if (range) Object.assign(payload, range);
        const result = await api("/api/expert/replay-preflight", {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
        });
        if (ticket !== replayTicket) return;
        const { source_run_id, model_version, requested, supported, suggestion: proposed } = result;
        if (requested?.start !== payload.start || requested?.end !== payload.end ||
            (local.model.source_run_id && source_run_id !== local.model.source_run_id) ||
            (local.model.model_version && model_version !== local.model.model_version)) {
          throw new Error("模型或核验区间已变化，请刷新后重新核验。");
        }
        const span = supported ? `可回放范围 ${supported.start} 至 ${supported.end}。` : "";
        if (result.status !== "ready") {
          replayCoverage.textContent = span + (result.message || "该区间不可回放。");
          if (proposed && proposed.start >= payload.start && proposed.start <= proposed.end && proposed.end <= payload.end
              && (proposed.start !== payload.start || proposed.end !== payload.end)) {
            suggestion = {start: proposed.start, end: proposed.end};
            replaySuggest.textContent = `使用可回放区间 ${proposed.start} 至 ${proposed.end}`;
            replaySuggest.hidden = false;
          }
          return;
        }
        const separate = Boolean(range) || payload.start !== local.appliedRange?.start || payload.end !== local.appliedRange?.end;
        checkedReplay = {key, payload, source_run_id, model_version, separate};
        replayCoverage.textContent = span +
          (separate ? `仅回放 ${payload.start} 至 ${payload.end}，主图和 V2 评分区间不变。` : "") +
          (readOnlyPreview ? "预览只读。" : "");
        replayButton.disabled = readOnlyPreview;
      } catch (error) {
        if (ticket !== replayTicket) return;
        replayCoverage.textContent = "回放预检未通过。" + error.message;
        replayRetry.hidden = false;
      }
    }, delay);
  }

  async function submitSeparate(checked) {
    const request = local.viewRequest;
    const payload = checked.payload;
    local.loading = true;
    controlsDisabled(true);
    checkReplay();
    replayCoverage.textContent = "正在提交独立区间回放…";
    replayResult.hidden = true;
    try {
      const job = await submitReplay(payload, checked);
      if (request !== local.viewRequest) return;
      const query = urlHash();
      for (const key of accountFields) query.delete(key);
      for (const [key, value] of Object.entries(payload)) query.set(key === "source_run_id" ? "source_run" : key, value);
      query.set("single_replay", job.job_id);
      replayResult.href = "#stock-chart?" + query;
      replayResult.textContent = `查看独立回放进度与账本 · ${payload.start} 至 ${payload.end} →`;
      replayResult.hidden = false;
      replayCoverage.textContent = "已提交。主图和 V2 评分区间保持不变。";
    } catch (error) {
      if (request !== local.viewRequest) return;
      replayCoverage.textContent = error.message;
      replayRetry.hidden = false;
    } finally {
      if (request === local.viewRequest) {
        local.loading = false;
        controlsDisabled(false);
      }
    }
  }

  replaySettings.addEventListener("toggle", () => checkReplay());
  replaySuggest.addEventListener("click", () => checkReplay(suggestion));
  replayRetry.addEventListener("click", () => checkReplay());
  for (const input of [startInput, endInput, ...Object.values(assumptions)]) input.addEventListener("input", () => {
    replayResult.hidden = true;
    renderRangeNote();
    checkReplay(null, 250);
  });
  costSelect.addEventListener("change", () => {
    replayResult.hidden = true;
    checkReplay();
    if (!local.loading) void refreshPortfolioLinks();
  });

  function applyRange(runReplay) {
    if (local.loading || !startInput.reportValidity() || !endInput.reportValidity() || (runReplay && !form.reportValidity())) return;
    if (endInput.value < startInput.value) {
      feedback("结束日期必须在开始日期当天或之后。");
      endInput.focus();
      return;
    }
    const settings = requestSettings();
    const bound = local.singleReplay?.criteria;
    if (runReplay || (bound && (!matchesCriteria(settings, bound, ["start", "end", "cost", ...accountFields])
      || accountFields.some((key) => settings[key] !== undefined && bound[key] === undefined)))) {
      local.singleReplay = null;
      local.filter = "all";
      stateToURL();
    }
    if (startInput.value !== local.appliedRange?.start) local.manualStart = true;
    if (endInput.value !== local.appliedRange?.end && local.dateMode === "auto") local.dateMode = "explicit";
    void loadView(runReplay);
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    applyRange(false);
  });
  replayButton.addEventListener("click", () => {
    if (replayButton.disabled || !checkedReplay || local.loading || !form.reportValidity()) return;
    if (checkedReplay.key !== JSON.stringify(replayPayload())) return checkReplay();
    if (checkedReplay.separate) void submitSeparate(checkedReplay);
    else applyRange(checkedReplay);
  });
  overlay.addEventListener("change", () => {
    if (local.view) {
      renderCoverage();
      renderEvents();
    }
    stateToURL();
  });
  page.addEventListener("click", (event) => {
    const group = event.target.closest("[data-stock-group]");
    if (group) {
      const entry = local.groups.find((item) => item.key === group.dataset.stockGroup);
      if (entry) chooseEvent(entry.events[0].key, true);
    }
    const row = event.target.closest("[data-stock-event]");
    if (row) chooseEvent(row.dataset.stockEvent, !ledger.contains(row));
    const filter = event.target.closest("[data-stock-stage]");
    if (filter) {
      local.filter = filter.dataset.stockStage;
      renderLedger();
    }
  });
  $("#stock-chart-fit").addEventListener("click", () => local.chart?.fit());
  $("#stock-chart-reset").addEventListener("click", () => {
    history.replaceState(null, "", "#stock-chart");
    chooseSymbol(defaultSymbol, {});
  });
  $("#stock-research-export").addEventListener("click", () => {
    if (!local.view) return;
    const payload = { ...local.view, ...(local.forecast?.run ? { independent_forecast: local.forecast.run } : {}),
      exported_at: new Date().toISOString(), export_scope: "actual_bars_derived_research_frozen_scenarios_and_ledger" };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `khquant-${local.symbol}-${dateText(local.view.context?.end) || "chart"}-evidence.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  $("#refresh").addEventListener("click", () => {
    if (!openPage()) return;
    refreshOverview({ selectDefault: false });
    chooseSymbol(local.symbol, Object.fromEntries(urlHash()));
  });

  function onViewChange() {
    if (!openPage() || requestedPage() === "workspace") {
      ++local.viewRequest;
      ++local.searchRequest;
      checkReplay();
      return;
    }
    const query = urlHash();
    const chosen = query.get("symbol") || defaultSymbol;
    chooseSymbol(chosen, Object.fromEntries(query));
  }
  window.addEventListener("hashchange", onViewChange);
  onViewChange();
})();
