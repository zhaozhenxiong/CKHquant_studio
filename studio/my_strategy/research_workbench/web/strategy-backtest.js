"use strict";

(() => {
  const page = $("#page-backtest");
  const form = $("#strategy-form");
  const submit = $("#strategy-run");
  const feedback = $("#strategy-status");
  const coverageNote = $("#strategy-date-coverage");
  const useCoverage = $("#strategy-use-covered-dates");
  const progressRoot = $("#strategy-progress");
  const progressBar = $("#strategy-progress-bar");
  const progressText = $("#strategy-progress-text");
  const search = $("#strategy-symbol");
  const suggestions = $("#strategy-suggestions");
  const watchStatus = $("#strategy-watch-status");
  const chips = $("#strategy-watchlist");
  const clear = $("#strategy-clear");
  const bulk = $("#strategy-bulk");
  const bulkAdd = $("#strategy-bulk-add");
  const stage = $("#strategy-chart-stage");
  const performancePanel = $("#strategy-performance");
  const setup = $("#strategy-setup");
  const viewStatus = $("#strategy-view-status");
  const placeholder = $("#strategy-chart-empty");
  const chartNode = $("#strategy-equity");
  const scrub = $("#strategy-scrub");
  const currentLink = $("#strategy-current-link");
  const modelContextNote = $("#strategy-model-context");
  const modelSelection = $("#strategy-model-selection");
  const selectionNote = $("#strategy-selection-note");
  const selectionPin = $("#strategy-selection-pin");
  const archiveSetup = $("#strategy-archive-setup");
  const archiveCost = $("#strategy-archive-cost");
  const archiveNote = $("#strategy-archive-note");
  const archivePin = $("#strategy-archive-pin");
  const result = $("#strategy-result");
  const activity = $("#strategy-activity");
  const activityForm = $("#strategy-activity-form");
  const activityStatus = $("#strategy-activity-status");
  const activityRows = $("#strategy-activity-rows");
  const activityPager = $("#strategy-activity-pager");
  const chartMonth = $("#strategy-show-month");
  const holdingsPanel = $("#strategy-holdings");
  const holdingsAccount = $("#strategy-holdings-account");
  const holdingsStatus = $("#strategy-holdings-status");
  const holdingsRows = $("#strategy-holdings-rows");
  const ragReport = $("#strategy-rag-report");
  const ledger = $("#strategy-ledger");
  const ledgerForm = $("#strategy-ledger-form");
  const ledgerStatus = $("#strategy-ledger-status");
  const ledgerRows = $("#strategy-ledger-rows");
  const ledgerPager = $("#strategy-ledger-pager");
  const colors = {};
  function chartTheme() {
    const dark = document.documentElement.dataset.theme === "dark";
    Object.assign(colors, dark
      ? { full_pool: "#5edac3", watchlist: "#c7b1f2", candidate: "#5edac3", baseline: "#f3ca7c", benchmark: "#95b6e8",
          fixed: "#ea9eac", flexible: "#66c5fa", hybrid: "#faa77b" }
      : { full_pool: "#0d6251", watchlist: "#745485", candidate: "#0d6251", baseline: "#a15e21", benchmark: "#536b82",
          fixed: "#b22952", flexible: "#1469c4", hybrid: "#c44312" });
    const css = getComputedStyle(document.documentElement);
    const grid = { color: css.getPropertyValue("--rule").trim() };
    return {
      layout: { background: { color: css.getPropertyValue("--surface").trim() }, textColor: css.getPropertyValue("--muted").trim(), attributionLogo: false },
      grid: { vertLines: grid, horzLines: grid }, rightPriceScale: { borderColor: grid.color }, timeScale: { borderColor: grid.color },
    };
  }
  chartTheme();
  const names = { full_pool: "全池", candidate: "RAG 全池", baseline: "同池基线", watchlist: "关注股", benchmark: "沪深 300" };
  const labels = { daily: "日账本", orders: "订单", trades: "成交", positions: "持仓" };
  const orderLabels = { filled: "成交", partial: "部分成交", rejected: "拒单", pretrade_rejected: "下单前拦截" };
  const actionLabels = { BUY: "买入", ADD: "加仓", REDUCE: "减仓", SELL: "卖出" };
  const reasons = { no_previous_session_liquidity: "缺少前一交易日流动性", liquidity_below_lot: "流动性不足一手",
    position_limit: "已达持仓数量上限", concentration: "已达集中度上限", cash_buffer: "可用现金不足",
    delisted: "已退市", suspended: "停牌", no_open: "缺少开盘价", limit_up: "涨停无法买入", limit_down: "跌停无法卖出",
    replacement_not_sold: "配对卖单未完全成交", unverified_market_status: "交易状态未核验" };
  const watchKey = "khquant.strategy.watchlist.v1";
  const ragWatchKey = "khquant.strategy.rag-watchlist.v1";
  const ragDateKey = "khquant.strategy.rag-dates.v1";
  const jobKey = "khquant.strategy.job.v1";
  const code = /^\d{6}\.(?:SH|SZ|BJ)$/;
  const shortCode = /^\d{6}$/;
  const runKey = /^[a-z0-9][a-z0-9_.-]{0,127}$/i;
  const archiveModelKey = /^[0-9a-f]{16}$/;
  const isTrainingReplay = (value) => value?.replay_basis === "historical_training_replay";
  const modelVersionKey = /^[0-9a-f]{64}$/;
  const isoDay = /^\d{4}-\d{2}-\d{2}$/;
  const active = (job) => ["queued", "running"].includes(job?.status);
  const input = (name) => form.elements.namedItem(name);
  const requestOptions = (body) => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const local = { model: null, job: null, rendered: "", portfolioRun: "", pending: false, importing: false, timer: null, request: 0, search: 0, searchTimer: null,
    matches: [], highlighted: -1, chart: null, series: [], dates: [], readoutDay: "", initialized: false,
    candidatePending: false, candidateRequest: 0, pinned: false, report: null, activityEvidence: null,
    dirty: false, synchronizing: false, datePreview: null, dateRequest: 0, dateTimer: null, manualEnd: false,
    archiveKey: "", productionTimer: null, ragView: false, ragConfig: null, ragResult: "", ragDirty: false, ragFormKey: "",
    ragDates: {}, expertFormValues: null, pollFailures: 0, displayedRag: null, selection: "production" };
  const activityView = { run: "", refresh: 0, page: 1, pages: 1, afterLast: false };
  const holdingsView = { run: "", refresh: 0 };
  const ledgerView = { source: null, refresh: 0, table: "daily", page: 1 };
  const activityField = (name) => activityForm.elements.namedItem(name);
  const ledgerField = (name) => ledgerForm.elements.namedItem(name);
  setup.before(performancePanel);

  function markDirty() {
    if (local.synchronizing) return;
    saveDraft();
    if (local.ragConfig) local.ragDirty = true;
    if ((!local.rendered || !local.report) && !local.ragResult) return;
    local.dirty = true;
    $("#strategy-result-stale").hidden = false;
    result.classList.add("strategy-result-is-stale");
    feedback.textContent = "配置已变更。再次运行后可查看新结果。";
    result.querySelectorAll("[data-candidate-generate]").forEach((button) => { button.disabled = true; });
    renderReportBinding();
    window.dispatchEvent(new CustomEvent("khquant:strategy-edited"));
  }

  function clearDirty() {
    local.dirty = false;
    $("#strategy-result-stale").hidden = true;
    result.classList.remove("strategy-result-is-stale");
  }

  function readStorage(storage, key, fallback) {
    try { return JSON.parse(window[storage].getItem(key)) ?? fallback; } catch { return fallback; }
  }

  function writeStorage(storage, key, value) {
    try { window[storage].setItem(key, JSON.stringify(value)); } catch { /* Storage is optional. */ }
  }

  function savedWatchlist(key) {
    const saved = arr(readStorage("localStorage", key, []));
    return new Map(saved.filter((item) => code.test(item?.symbol)).map((item) => [item.symbol, item]));
  }

  const expertWatchlist = savedWatchlist(watchKey);
  let watchlist = new Map(expertWatchlist);
  window.KHIntentSources ||= {};
  window.KHIntentSources.watchlist = () => [...watchlist.values()];
  const inRagScope = (symbol) => !local.ragConfig || local.ragConfig.pool.has(symbol);
  const draftFields = ["start","end","cost","initial_cash","commission_bps","slippage_bps","sector_provider"];
  const baseFields = () => Object.fromEntries(draftFields.map(name=>[name,input(name).value]));
  const defaultFields = baseFields();
  let draftKey = "", excludedRag = [];

  function saveDraft() {
    if (!draftKey || form.hidden) return;
    writeStorage("sessionStorage",draftKey,{
      fields:{...baseFields(), rebalance:readRotation()}, entries:[...watchlist.values(),...excludedRag], bulk:bulk.value, manualEnd:local.manualEnd,
      trend:$("#strategy-supertrend").checked, filter:$("#strategy-static-name-filter").checked,
    });
  }

  function draftFor(id) {
    draftKey = "khquant.strategy.draft.v1/"+id;
    const saved = readStorage("sessionStorage",draftKey,null);
    search.value = "";
    closeSuggestions();
    bulk.value = typeof saved?.bulk==="string" ? saved.bulk : "";
    $("#strategy-paste").open=Boolean(bulk.value);
    excludedRag = [];
    if (!saved?.fields || !Array.isArray(saved.entries)) return null;
    const entries = new Map(saved.entries.filter(x=>code.test(x?.symbol)).map(x=>[x.symbol,x]));
    return {...saved,entries};
  }

  function expertDraft(id, defaults) {
    const saved=draftFor("expert/"+id);
    local.manualEnd=Boolean(saved?.fields.end && saved.manualEnd!==false);
    for(const name of draftFields) input(name).value=saved?.fields[name] ?? defaults[name];
    watchlist=saved?.entries || new Map(expertWatchlist);
    updateWatchlist();
    $("#strategy-supertrend").checked=Boolean(saved?.trend);
    $("#strategy-static-name-filter").checked=Boolean(saved?.filter)&&!$("#strategy-static-name-filter").disabled;
    local.initialized=Boolean(input("start").value && input("end").value);
  }

  function updateWatchlist(message, { dirty = false } = {}) {
    // Reading an archive, clearing search or changing models must not replace the user's default draft.
    if (dirty && draftKey && followsProduction(backtestRoute())) {
      if (!local.ragConfig) {
        expertWatchlist.clear();
        for (const [key,value] of watchlist) expertWatchlist.set(key,value);
      }
      writeStorage("localStorage", local.ragConfig ? ragWatchKey : watchKey, [...watchlist.values(),...excludedRag]);
    }
    clear.disabled = !(watchlist.size || excludedRag.length) || local.importing;
    chips.hidden = !watchlist.size;
    chips.innerHTML = [...watchlist.values()].map(({ symbol, name }) => `<li><button type="button" class="strategy-chip" data-remove-symbol="${h(symbol)}" aria-label="移除 ${h(symbol)}"><strong>${h(symbol)}</strong>${name ? `<span>${h(name)}</span>` : ""}<span aria-hidden="true">×</span></button></li>`).join("");
    watchStatus.textContent = message || (watchlist.size ? `已选 ${count(watchlist.size)} 只。回测时同时生成关注股账户。` :
      excludedRag.length ? "名单全部在固定池外。请补充池内股票，或明确清空名单后运行全池。" : "空名单时运行全池。");
    staticNameControl();
    if (dirty) markDirty();
  }

  function closeSuggestions() {
    suggestions.hidden = true;
    search.setAttribute("aria-expanded", "false");
    search.removeAttribute("aria-activedescendant");
    local.highlighted = -1;
  }

  function showMatches(items) {
    local.matches = items.filter((item) => code.test(item.symbol) && inRagScope(item.symbol));
    suggestions.innerHTML = local.matches.map(({ symbol, name }, index) => `<li id="strategy-match-${index}" role="option" aria-selected="false" data-match="${index}"><strong>${h(symbol)}</strong><span>${h(name)}</span></li>`).join("");
    local.highlighted = -1;
    search.removeAttribute("aria-activedescendant");
    suggestions.hidden = !local.matches.length;
    search.setAttribute("aria-expanded", String(!suggestions.hidden));
  }

  async function find(query) {
    const selected = await api(`/api/stock-chart/search?${new URLSearchParams({ q: query })}`);
    return arr(selected.symbols);
  }

  function addMatch(match) {
    if (!match || !inRagScope(match.symbol)) return;
    watchlist.set(match.symbol, { symbol: match.symbol, name: match.name || "" });
    search.value = "";
    local.search += 1;
    closeSuggestions();
    updateWatchlist("", { dirty: true });
    search.focus();
  }

  search.addEventListener("input", () => {
    const q = search.value.trim();
    const request = ++local.search;
    clearTimeout(local.searchTimer);
    closeSuggestions();
    if (!q) { updateWatchlist(); return; }
    local.searchTimer = setTimeout(async () => {
      try {
        const matches = await find(q);
        if (request !== local.search || document.activeElement !== search) return;
        showMatches(matches);
        if (!local.matches.length) watchStatus.textContent = local.ragConfig && matches.length
          ? "匹配股票超出该模型的固定股票池。" : "未找到匹配股票。";
      } catch (error) {
        if (request === local.search) watchStatus.textContent = error.message;
      }
    }, 180);
  });

  search.addEventListener("keydown", (event) => {
    if (event.key === "Escape") { closeSuggestions(); return; }
    if (suggestions.hidden) { if (event.key === "Enter") event.preventDefault(); return; }
    if (event.key === "Enter") { event.preventDefault(); addMatch(local.matches[Math.max(0, local.highlighted)]); return; }
    if (!["ArrowDown", "ArrowUp"].includes(event.key)) return;
    event.preventDefault();
    const last = local.matches.length - 1;
    local.highlighted = event.key === "ArrowDown" ? Math.min(last, local.highlighted + 1) : Math.max(0, local.highlighted - 1);
    const selected = suggestions.children[local.highlighted];
    for (const item of suggestions.children) item.setAttribute("aria-selected", String(item === selected));
    search.setAttribute("aria-activedescendant", selected.id);
    selected.scrollIntoView({ block: "nearest" });
  });

  suggestions.addEventListener("pointerdown", (event) => event.preventDefault());
  suggestions.addEventListener("click", (event) => addMatch(local.matches[Number(event.target.closest("[data-match]")?.dataset.match)]));
  search.addEventListener("blur", closeSuggestions);
  chips.addEventListener("click", (event) => {
    const button = event.target.closest("[data-remove-symbol]");
    if (button && watchlist.delete(button.dataset.removeSymbol)) { updateWatchlist("", { dirty: true }); search.focus(); }
  });
  clear.addEventListener("click", () => {
    watchlist.clear();
    excludedRag=[];
    if(local.ragConfig)showRagScope();
    updateWatchlist("", { dirty: true }); search.focus();
  });

  bulkAdd.addEventListener("click", async () => {
    const tokens = [...new Set(bulk.value.toUpperCase().split(/[\s,，、;；]+/).filter(Boolean))];
    if (!tokens.length) { watchStatus.textContent = "请粘贴股票代码。"; return; }
    local.importing = true;
    const scope=watchlist;
    bulkAdd.disabled = true;
    clear.disabled = true;
    controls();
    watchStatus.textContent = "正在核对股票代码…";
    const unresolved = [];
    const excluded = [];
    let added = 0;
    try {
      for (let offset = 0; offset < tokens.length; offset += 8) {
        const batch = await Promise.all(tokens.slice(offset, offset + 8).map(async (token) => {
          if (!code.test(token) && !shortCode.test(token)) return { token };
          try {
            const matches = (await find(token)).filter((item) => code.test(item.symbol) &&
              (code.test(token) ? item.symbol === token : item.symbol.startsWith(`${token}.`)));
            return { token, found: matches.length === 1 ? matches[0] : null };
          } catch { return { token }; }
        }));
        if(scope!==watchlist)return;
        for (const { token, found } of batch) {
          if (!found) { unresolved.push(token); continue; }
          if (!inRagScope(found.symbol)) { excluded.push(token); continue; }
          if (!watchlist.has(found.symbol)) added += 1;
          watchlist.set(found.symbol, { symbol: found.symbol, name: found.name || "" });
        }
      }
      bulk.value = [...unresolved, ...excluded].join(" ");
      if (!bulk.value) $("#strategy-paste").open = false;
      const note = unresolved.length ? `。未识别 ${unresolved.slice(0, 8).join("、")}${unresolved.length > 8 ? `等 ${unresolved.length} 项` : ""}，请核对交易所后缀。` : "。";
      const outside = excluded.length ? ` 超出固定股票池 ${excluded.slice(0, 8).join("、")}${excluded.length > 8 ? `等 ${excluded.length} 项` : ""}。` : "";
      updateWatchlist(`新增 ${count(added)} 只，已选 ${count(watchlist.size)} 只${note}${outside}`, { dirty: added > 0 });
    } finally {
      local.importing = false;
      bulkAdd.disabled = false;
      clear.disabled = !(watchlist.size || excludedRag.length);
      controls();
    }
  });

  function staticNameControl() {
    const checkbox = $("#strategy-static-name-filter");
    const note = $("#strategy-static-name-note");
    const supported = !watchlist.size && local.model?.status === "research_only";
    checkbox.disabled = !supported || local.pending || local.importing || active(local.job);
    if (!supported) checkbox.checked = false;
    note.textContent = watchlist.size
      ? "静态名称筛选只用于空关注股的全池账户；请先清空关注股。"
      : local.model?.status !== "research_only"
        ? "仅历史研究候选可显式启用；正式模型和当前发布回放不可用。"
        : `按冻结名录截至 ${local.model.as_of || "来源截止日"} 的末态名称剔除；不是逐日历史非 ST，存在未来信息。`;
  }

  function modelContext(body) {
    if (local.model?.source_run_id && modelVersionKey.test(local.model.model_version || "")) {
      body.source_run_id = local.model.source_run_id;
      body.model_version = local.model.model_version;
      if (local.model.package_id) {
        body.package_id = local.model.package_id;
        if (local.model.lifecycle_revision && ["research_best", "production"].includes(local.selection)) {
          body.selection = local.selection;
          body.lifecycle_revision = local.model.lifecycle_revision;
        }
      }
    }
    return body;
  }

  function productionDates(through) {
    const model = local.model;
    if (local.selection !== "production" || !followsProduction(backtestRoute()) ||
        model?.kind !== "expert" || local.ragConfig || page.hidden) return false;
    const verified = isoDay.test(through) ? through : "";
    const facts = $("#strategy-model").querySelector(".model-facts");
    if (facts) facts.innerHTML = metricItems([["可回测至",verified || "待核验"],["原始冻结截止",model.as_of || "未知"]]);
    $("#strategy-date-note").textContent = "行情最新 " + (state.overviewError ? "读取失败" : state.overview?.data?.latest_date || "未知")
      + "。原始冻结版本保留，收盘核验后自动续接。" + (local.manualEnd ? "已保留手选结束日期。" : "");
    if (!verified || local.manualEnd || local.pending || active(local.job) || local.rendered ||
        input("end").value === verified || input("start").value > verified) return false;
    input("end").value = verified;
    return true;
  }

  function checkDates() {
    const request = ++local.dateRequest;
    clearTimeout(local.dateTimer);
    if (adaptiveRoute()) return;
    local.datePreview = null;
    useCoverage.hidden = true;
    const start = input("start").value;
    const end = input("end").value;
    coverageNote.textContent = "";
    controls();
    if (local.ragConfig) {
      checkRagDates(start, end);
      if (!local.pending && !local.importing && !active(local.job)) {
        feedback.textContent = typeof readOnlyPreview !== "undefined" && readOnlyPreview && local.datePreview.status === "ready"
          ? "只读预览，请在 8124 运行回测。" : local.datePreview.message;
      }
      controls();
      return;
    }
    if (!local.model?.run_id || local.model.status === "unavailable" || !start || !end) return;
    if (end < start) {
      coverageNote.textContent = "结束日期应在开始日期当天或之后。";
      return;
    }
    coverageNote.textContent = "正在核对所选模型的回测日期…";
    local.dateTimer = setTimeout(async () => {
      try {
        const checked = await api("/api/expert/replay-preflight", requestOptions(modelContext({ start, end, symbols: [] })));
        if (request !== local.dateRequest) return;
        local.datePreview = checked;
        const supported = checked.supported;
        if (supported && followsProduction(backtestRoute())) bindDateFields(supported);
        if (!active(local.job) && !local.pending && !local.rendered) {
          feedback.textContent = checked.status !== "ready" ? checked.message :
            readOnlyPreview ? "日期已核验，请在 8124 运行回测。" : "日期已核验，可运行回测。";
        }
        if (productionDates(supported?.end)) {
          checkDates();
          return;
        }
        const interval = checked.effective;
        coverageNote.textContent = [
          checked.message,
          supported && `可回测 ${supported.start} 至 ${supported.end}。`,
          interval && `本次交易日 ${interval.start} 至 ${interval.end}，共 ${interval.sessions} 日。`,
        ].filter(Boolean).join(" ");
        useCoverage.hidden = !checked.suggestion;
        if (checked.suggestion) useCoverage.textContent = `采用 ${checked.suggestion.start} 至 ${checked.suggestion.end}`;
      } catch (error) {
        if (request === local.dateRequest) {
          productionDates(null);
          coverageNote.textContent = error.message;
          if (!active(local.job) && !local.pending) feedback.textContent = "日期核验失败，请核对数据覆盖。";
        }
      } finally {
        if (request === local.dateRequest) controls();
      }
    }, 250);
  }

  function checkRagDates(start, end) {
    const config = local.ragConfig;
    const supported = `${config.start} 至 ${config.end}`;
    const coverage = config.coverage;
    const next = coverage?.next_session || coverage?.next_required_session;
    const provenance = ragProvenance(coverage?.provenance, { includeArchive: false });
    const coverageSummary = [
      `可回测 ${supported}。`,
      coverage?.market_end && `行情入库截至 ${coverage.market_end}。`,
      coverage?.archive_end && `原始封存回测截至 ${coverage.archive_end}。`,
      ...provenance.map((source) => source + "。"),
      next && `下一个待核验交易日 ${next}。`,
      coverage?.reason || coverage?.message,
    ].filter(Boolean);
    const invalid = (message) => {
      local.datePreview = { status: "invalid", message };
      coverageNote.textContent = [...coverageSummary, message].join(" ");
    };
    if (!start || !end) {
      invalid("请选择开始与结束日期。");
      return;
    }
    if (start < config.start || end > config.end || end <= start) {
      invalid("请选择范围内的回测区间，结束日需晚于开始日。");
      const suggestion = { start: start < config.start ? config.start : start, end: end > config.end ? config.end : end };
      if (suggestion.end > suggestion.start) {
        local.datePreview.suggestion = suggestion;
        useCoverage.hidden = false;
        useCoverage.textContent = `采用 ${suggestion.start} 至 ${suggestion.end}`;
      }
      return;
    }
    const sessions = arr(config.dates);
    const training = isTrainingReplay(config);
    const dates = sessions.filter((day) => day >= start && day <= end);
    const continuous = coverage?.archive_end && end > coverage.archive_end;
    const touched = continuous ? [] : arr(config.folds).filter((fold) => fold.start <= end && fold.end >= start);
    if (dates.length < 2 || !continuous && (!touched.length || touched.some((fold) =>
      dates.filter((day) => day >= fold.start && day <= fold.end).length === 1))) {
      const constraint = continuous ? "连续回放至少需要两个已核验交易日。"
        : "所选区间需包含有效交易日，每个纳入的研究折至少两日。";
      invalid(constraint);
      return;
    }
    const effective = { start: dates[0], end: dates.at(-1), sessions: dates.length };
    const adjusted = effective.start !== start || effective.end !== end;
    local.datePreview = { status: "ready", effective,
      message: adjusted ? `已就绪，实际交易日 ${effective.start} 至 ${effective.end}。` : "已就绪，可按所选日期和费用运行。" };
    const replay = training ? "按历史复验账户回放" : continuous ? "按连续账户回放" : `共 ${count(touched.length)} 个独立回测折`;
    coverageNote.textContent = [...coverageSummary,
      adjusted && `所选日历区间 ${start} 至 ${end}，休市边界按区间内交易日执行。`,
      `实际交易日 ${effective.start} 至 ${effective.end}，本次覆盖 ${count(dates.length)} 个交易日，${replay}。`].filter(Boolean).join(" ");
  }

  useCoverage.addEventListener("click", () => {
    const suggestion = local.datePreview?.suggestion;
    if (!suggestion) return;
    for (const name of ["start", "end"]) {
      if (input(name).value === suggestion[name]) continue;
      if (name === "end") local.manualEnd = true;
      input(name).value = suggestion[name];
      rememberRagDate(name);
    }
    markDirty();
    checkDates();
  });

  function controls() {
    modelSelection.disabled = local.pending || active(local.job);
    if (local.ragView) {
      submit.disabled = !local.ragConfig?.runnable || local.pending || local.importing || active(local.job)
        || local.datePreview?.status !== "ready";
      return;
    }
    const versionRequired = local.model?.status !== "production_fallback";
    submit.disabled = !local.model?.run_id || local.model.status === "unavailable" || (versionRequired && !modelVersionKey.test(local.model.model_version || ""))
      || local.pending || local.importing || active(local.job) || local.datePreview?.status !== "ready";
    staticNameControl();
    const overlay = $("#strategy-supertrend");
    const builtInTrend = local.model?.trend_training;
    overlay.disabled = Boolean(builtInTrend) || local.model?.status === "approved" || local.pending || active(local.job);
    if (builtInTrend || local.model?.status === "approved") overlay.checked = false;
    $("#strategy-supertrend-note").textContent = builtInTrend
      ? `此候选按 ${expertTrendLabel(builtInTrend)} 筛选上行样本并选股。`
      : "计划调仓日仅让收盘趋势向上的股票参与专家排名。";
  }

  function renderProgress(job) {
    const visible = local.pending || ["replay", "rag-replay"].includes(job?.kind)
      && ["queued", "running", "completed", "failed"].includes(job?.status);
    progressRoot.hidden = !visible;
    if (!visible) {
      progressText.textContent = "";
      progressBar.removeAttribute("value");
      return;
    }
    const reported = job?.progress || {};
    const percent = Number.isFinite(num(reported.percent)) ? Math.max(0, Math.min(100, num(reported.percent))) : null;
    const counts = Number.isInteger(reported.completed) && Number.isInteger(reported.total) && reported.total > 0
      ? ` · ${count(reported.completed)}／${count(reported.total)} 日` : "";
    progressRoot.dataset.state = job?.status || "queued";
    if (job?.status === "completed") {
      progressBar.value = 100;
      progressText.textContent = "100% · 已完成";
    } else if (percent === null) {
      progressBar.removeAttribute("value");
      progressText.textContent = job?.status === "failed" ? "任务失败" : "正在准备";
    } else {
      progressBar.value = percent;
      progressText.textContent = `${decimals(percent, 0)}%${counts}${job?.status === "failed" ? " · 失败" : ""}`;
    }
  }

  function chartReadout(date) {
    if (!date) return;
    local.readoutDay = date;
    const indices = local.dates.indexOf(date);
    if (indices >= 0) scrub.value = String(indices);
    $("#strategy-readout").innerHTML = `<strong class="strategy-readout-date">${h(date)}</strong>` + local.series.map(({ id, label, byDay }) => {
      const point = byDay.get(date);
      return `<div class="strategy-readout-line" style="--series:${colors[id]}"><span>${h(label)}</span><strong>${h(decimals(point?.nav, 4))}</strong>
        <small>累计 ${h(pct(point?.cumulative_return))} · 回撤 ${h(pct(point?.drawdown))}</small></div>`;
    }).join("");
  }

  function chartDate(time) {
    if (typeof time === "string") return time;
    if (time && typeof time === "object") {
      return `${time.year}-${String(time.month).padStart(2, "0")}-${String(time.day).padStart(2, "0")}`;
    }
    return null;
  }

  document.addEventListener("khquant:theme", () => {
    const theme = chartTheme();
    if (!local.chart) return;
    local.chart.applyOptions(theme);
    for (const item of local.series) item.line?.applyOptions({ color: colors[item.id] });
    chartReadout(local.readoutDay);
  });

  function renderChart(performance, evidence) {
    $("#rotation-chart-note")?.remove();
    local.chart?.remove();
    local.chart = null;
    local.series = arr(performance?.series).filter(({ id }) => Object.hasOwn(colors, id)).map(({ id, label, points }) => {
      const byDay = new Map(arr(points).filter((point) => isoDay.test(point.date) && Number.isFinite(num(point.nav))).map((point) => [point.date, point]));
      return { id, label: label || names[id], byDay };
    }).filter(({ byDay }) => byDay.size);
    local.dates = [...new Set(local.series.flatMap(({ byDay }) => [...byDay.keys()]))].sort();
    placeholder.hidden = Boolean(local.dates.length);
    stage.hidden = !local.dates.length;
    if (!local.dates.length) {
      placeholder.textContent = evidence?.reason || "归档未提供可绘制的净值。";
      return;
    }
    scrub.max = String(local.dates.length - 1);
    if (window.LightweightCharts) {
      const chart = window.LightweightCharts.createChart(chartNode, { autoSize: true, ...chartTheme() });
      for (const item of local.series) {
        const { id, byDay } = item;
        const line = chart.addLineSeries({ color: colors[id], lineWidth: id === "benchmark" ? 1 : 2,
          lineStyle: id === "benchmark" ? window.LightweightCharts.LineStyle.Dashed : window.LightweightCharts.LineStyle.Solid,
          priceLineVisible: false, pointMarkersVisible: byDay.size === 1,
          priceFormat: { type: "price", precision: 4, minMove: 0.0001 } });
        line.setData([...byDay].sort(([a], [b]) => a.localeCompare(b)).map(([time, point]) => ({ time, value: num(point.nav) })));
        item.line = line;
      }
      chart.subscribeCrosshairMove(({ time }) => chartReadout(chartDate(time)));
      chart.timeScale().fitContent();
      local.chart = chart;
    } else { placeholder.hidden = false; placeholder.textContent = "图表库加载失败，可用日期控件查询净值。"; }
    chartReadout(local.dates.at(-1));
  }

  function renderEquityDiagnosis(response = local.activityEvidence) {
    const box = $("#strategy-equity-diagnosis");
    const report = local.report;
    if (!report) { box.replaceChildren(); return; }
    const accountId = report.accounts?.[response?.account] ? response.account : report.accounts?.full_pool ? "full_pool"
      : report.accounts?.watchlist ? "watchlist" : "";
    if (!accountId) {
      box.textContent = "归档未提供可浏览的账户账本。";
      return;
    }
    const series = local.series.find((item) => item.id === accountId);
    const points = [...(series?.byDay?.values() || [])].sort((left, right) => left.date.localeCompare(right.date));
    let changedBefore = -1;
    const finalNav = num(points.at(-1)?.nav);
    if (Number.isFinite(finalNav)) {
      for (let index = points.length - 2; index >= 0; index -= 1) {
        if (num(points[index].nav) !== finalNav) { changedBefore = index; break; }
      }
    }
    const lastChange = changedBefore >= 0 ? points[changedBefore + 1].date : null;
    const flatSessions = lastChange ? points.length - changedBefore - 2 : 0;
    const account = report.accounts?.[accountId] || {};
    const stranded = num(account.metrics?.stranded_delisted_value_at_end);
    const month = arr(response?.months).at(-1);
    let cash = num(month?.cash_at_end);
    const initial = num(report.window?.initial_cash ?? report.source?.initial_cash);
    if (!Number.isFinite(cash) && account.metrics?.listed_positions_at_end === 0
      && Number.isFinite(finalNav) && Number.isFinite(initial) && Number.isFinite(stranded)) {
      cash = finalNav * initial - stranded;
    }
    const combined = Number.isFinite(cash) && Number.isFinite(stranded) ? decimals(cash + stranded, 2) : "—";
    const summary = response?.summary;
    box.innerHTML = metrics([
      [`${names[accountId]}最后成交日`, summary ? summary.last_trade_date || "无成交"
        : activityView.error ? "账本读取失败" : "读取账本中"],
      ["净值最后变化日", lastChange || (points.length ? "所选区间内无变化" : "—")],
      ["其后净值不变交易日", lastChange ? count(flatSessions) : "—"],
      ["期末现金＋退市滞留估值（元）", combined],
    ]) + (activityView.error ? `<p class="warn-text">${h(activityView.error)}</p>` : "") + (lastChange && flatSessions > 0
      ? `<p>末段 ${count(flatSessions)} 个交易日净值严格不变。期末现金 ${decimals(cash, 2)} 元，退市滞留固定估值 ${decimals(stranded, 2)} 元；最后成交日与最后估值变化日不是同一概念。</p>`
      : points.length && !lastChange ? "<p>所选区间内净值没有变化；这不代表图表漏画，仍应以订单和日账本核验。</p>" : "");
  }

  scrub.addEventListener("input", () => chartReadout(local.dates[Number(scrub.value)]));

  function selectChartDay(day, account) {
    if (!local.dates.includes(day)) return;
    chartReadout(day);
    if (!local.chart) return;
    const item = local.series.find(({ id, byDay }) => (account ? id === account : id !== "benchmark") && byDay.has(day));
    if (!item?.line) return;
    const scale = local.chart.timeScale();
    const range = scale.getVisibleRange();
    if (range && (day < chartDate(range.from) || day > chartDate(range.to))) {
      const index = local.dates.indexOf(day);
      scale.setVisibleRange({ from: local.dates[Math.max(0, index - 12)], to: local.dates[Math.min(local.dates.length - 1, index + 12)] });
    }
    local.chart.setCrosshairPosition(num(item.byDay.get(day).nav), day, item.line);
  }

  function holdingState(row) {
    const states = [row.stranded_delisted ? "退市滞留" : (row.market_status === "suspended" ? "停牌" : "在市")];
    if (row.mark_is_stale) states.push("陈旧估值");
    if (row.status !== "verified") states.push("收益未核验");
    return states.join("；");
  }

  function holdingLink(payload, stock) {
    const context = payload.context || {};
    const query = new URLSearchParams({ symbol: stock, as_of: payload.as_of, backtest_run: context.run_id,
      account: payload.account || "full_pool", overlay: "1" });
    if (context.source_run_id) query.set("source_run", context.source_run_id);
    if (context.model_version) query.set("model_version", context.model_version);
    if (context.package_id) query.set("package_id", context.package_id);
    return `#stock-chart?${query}`;
  }

  function replayDetailUrl(run, endpoint, params, source) {
    if (!source) return `${resultFor(run)}/${endpoint}?${params}`;
    if (source.configured) return `/api/expert/backtest-runs/${encodeURIComponent(run)}/${endpoint}?${params}`;
    params.set("model_id", source.model_id);
    params.set("cost", source.cost);
    return `/api/expert/backtest-archive/${endpoint}?${params}`;
  }

  function replayAccounts(accounts, source) {
    return (source ? ["candidate", "baseline", "watchlist"] : ["full_pool", "watchlist"]).filter((id) => accounts[id]);
  }

  function ledgerDownload(url) {
    return typeof url === "string" && /^\/api\/expert\/(?:replays\/[a-z0-9_.-]+\/downloads\/[a-z0-9_.-]+$|backtest-(?:runs\/[a-z0-9_.-]+|archive)\/download\?)/i.test(url);
  }

  function renderHoldings(payload) {
    const { summary = {}, reconciliation = {}, context = {} } = payload;
    const items = arr(payload.holdings);
    $("#strategy-holdings-state").textContent = summary.status === "verified" ? "账本已核验" : "未完全核验";
    $("#strategy-holdings-notice").textContent = payload.research_notice || "历史模拟持仓与收益，不构成当前投资建议。";
    const totals = [
      ["期末持仓", count(summary.positions)], ["在市持仓", count(summary.listed_positions)],
      ["退市滞留持仓", count(summary.stranded_delisted_positions)], ["剩余成本（元）", decimals(summary.cost_basis, 2)],
      ["期末市值（元）", decimals(summary.market_value, 2)], ["未实现收益（元）", decimals(summary.unrealized_pnl, 2)],
      ["未实现收益率", pct(summary.unrealized_return)],
      [holdingsView.source ? "持仓标的已实现收益（元）" : "已实现收益（元）", decimals(summary.realized_pnl, 2)],
      [holdingsView.source ? "持仓标的累计贡献（元）" : "累计收益贡献（元）", decimals(summary.total_pnl, 2)],
    ];
    if (summary.stranded_delisted_positions) totals.push(["退市零回收后累计贡献（元）", decimals(summary.zero_recovery_pnl, 2)]);
    const pnl = payload.account_pnl;
    const allTrades = pnl ? metrics([
      ["账户已实现收益（元）", decimals(pnl.realized_pnl, 2)],
      ["账户未实现收益（元）", decimals(pnl.unrealized_pnl, 2)],
      ["账户总盈亏（元）", decimals(pnl.total_pnl, 2)],
    ]) : "";
    $("#strategy-holdings-summary").innerHTML = (items.length ? metrics(totals) : "") + (allTrades
      ? `<details class="panel-inset"><summary>该账户全部交易 · ${h(range(context.fold_start, context.fold_end))}</summary>${allTrades}</details>` : "");
    holdingsRows.innerHTML = items.length ? scrollTable([
      ["股票", "code"], ["状态"], ["持股数", "numeric"], ["每股成本", "numeric"], ["剩余成本（元）", "numeric"],
      ["估值价", "numeric"], ["估值日", "code"], ["市值（元）", "numeric"], ["未实现收益（元）", "numeric"],
      ["未实现收益率", "numeric"], ["已实现收益（元）", "numeric"], ["累计收益贡献（元）", "numeric"],
      ["历史目标权重", "numeric"], ["最后成交", "code"],
    ], items.map((row) => [
      holdingsView.source ? h(row.stock)
        : `<a class="table-button" href="${h(holdingLink(payload, row.stock))}" title="查看同一回测上下文中的个股证据">${h(row.stock)}</a>`,
      h(holdingState(row)), count(row.shares), decimals(row.cost_per_share, 6), decimals(row.cost_basis, 2),
      decimals(row.mark_price, 5), h(row.mark_date), decimals(row.market_value, 2), decimals(row.unrealized_pnl, 2),
      pct(row.unrealized_return), decimals(row.realized_pnl, 2), decimals(row.total_pnl, 2),
      pct(row.last_target_weight), h(row.last_trade_date),
    ])) : empty(summary.status === "unavailable" ? "持仓收益不可用" : "期末无持仓",
      reconciliation.reason || "此账户在回测截止日没有非零持仓。");
    const advice = arr(payload.advice);
    const adviceBox = $("#strategy-holdings-advice");
    adviceBox.hidden = Boolean(holdingsView.source && !advice.length);
    adviceBox.innerHTML = adviceBox.hidden ? "" : `<strong>历史研究建议（截至 ${h(payload.as_of || "未知日期")}）</strong>` +
      (advice.length ? `<ul>${advice.map((item) => `<li><strong>${item.level === "warning" ? "风险核查" : "研究提示"}</strong> ${h(item.text)}</li>`).join("")}</ul>` : "<p>没有额外研究提示。</p>");
    const download = Object.entries(payload.downloads || {}).filter(([name, path]) =>
      ["positions", "trades"].includes(name) && ledgerDownload(path)).map(([name, path]) =>
      `<a class="table-button" href="${h(path)}" download>下载${h(labels[name])}</a>`).join("");
    $("#strategy-holdings-downloads").innerHTML = download;
    holdingsStatus.textContent = summary.status === "verified" && reconciliation.passed
      ? `已与 ${context.run_id || "此回测"} 的期末日账本对账；费用与滑点不重复扣减。`
      : (reconciliation.reason || "持仓收益未完全核验，请先检查账本。");
  }

  async function loadHoldings() {
    if (!holdingsView.run && !holdingsView.source) return;
    const request = ++holdingsView.refresh;
    const params = new URLSearchParams({ account: holdingsAccount.value });
    holdingsStatus.textContent = "正在读取期末持仓账本…";
    holdingsRows.setAttribute("aria-busy", "true");
    try {
      const response = await api(replayDetailUrl(holdingsView.run, "holdings", params, holdingsView.source));
      if (request !== holdingsView.refresh) return;
      renderHoldings(response);
    } catch (error) {
      if (request !== holdingsView.refresh) return;
      $("#strategy-holdings-state").textContent = "读取失败";
      $("#strategy-holdings-summary").replaceChildren();
      $("#strategy-holdings-advice").replaceChildren();
      $("#strategy-holdings-downloads").replaceChildren();
      holdingsRows.innerHTML = empty("持仓收益暂不可用", error.message);
      holdingsStatus.textContent = error.message;
    } finally {
      if (request === holdingsView.refresh) holdingsRows.removeAttribute("aria-busy");
    }
  }

  function showHoldings(run, accounts, source = null) {
    holdingsView.run = run;
    holdingsView.source = source;
    holdingsView.refresh += 1;
    const namesInRun = replayAccounts(accounts, source);
    holdingsPanel.hidden = !namesInRun.length;
    if (holdingsPanel.hidden) return;
    holdingsAccount.replaceChildren(...namesInRun.map((id) => option(id, names[id])));
    const account = source?.focus?.account || backtestRoute().get("account");
    if (namesInRun.includes(account)) holdingsAccount.value = account;
    $("#strategy-holdings-state").textContent = "历史研究";
    $("#strategy-holdings-summary").replaceChildren();
    $("#strategy-holdings-advice").replaceChildren();
    $("#strategy-holdings-downloads").replaceChildren();
    holdingsRows.replaceChildren();
    loadHoldings();
  }

  holdingsAccount.addEventListener("change", () => { loadHoldings(); publishMarketSelection(holdingsAccount.value); });

  function researchStatus(response) {
    const research = response.research_status || {};
    if (research.status !== "research_only") return "";
    const gate = research.release_gate || {};
    const status = "<p>研究状态：<code>research_only</code>（仅研究，未发布）。";
    if (gate.basis !== "pinned_archive") return `${status}发布门证据不可核验：${h(gate.reason || "缺少锁定研究决策")}。</p>`;
    if (gate.passed !== false) return `${status}已读取锁定研究决策，但不能据此判定发布门通过。</p>`;
    const reasons = arr(gate.reasons).filter((item) => typeof item === "string" && item);
    return `${status}发布门未通过：历史数值门 ${gate.historical_numerical_gate === true ? "通过" : "未通过"}，点时核验 ${gate.point_in_time_verified === true ? "通过" : "未通过"}，合格前瞻结果 ${gate.qualified_forward_results === true ? "有" : "无"}。</p>${reasons.length ? `<ul>${reasons.map((item) => `<li>${h(item)}</li>`).join("")}</ul>` : ""}`;
  }

  function scoreWindowEvidence(whole, evidence) {
    if (!whole) return "";
    const positive = evidence.selection_mode !== "cross_sectional_rank" && num(evidence.score_threshold) === 0
      ? `，严格正分 ${count(whole.positive_stock_days)} 股日` : "";
    return `<p>全窗口 ${count(whole.sessions)} 个交易日，${count(whole.score_days)} 个分数覆盖日、${count(whole.rebalances)} 个计划调仓日；有限分数 ${count(whole.finite_score_rows)} 股日${positive}，最高分 ${decimals(whole.max_score, 6)}。</p>
      ${arr(whole.missing_score_days).length ? `<p>缺少有限分数的日期：${h(whole.missing_score_days.join("、"))}</p>` : ""}`;
  }

  function mayExplainScoreAndSchedule(diagnosis, evidence) {
    return ["pinned_archive", "replay_ledger"].includes(diagnosis.basis)
      && (!evidence.score || evidence.score.status === "verified")
      && (!evidence.schedule || evidence.schedule.status === "verified");
  }

  function activityEvidenceText(evidence) {
    if (evidence.basis === "saved_ledger") return "月度统计来自本次保存的日账本、订单和成交。";
    const knownScores = evidence.score?.status === "verified" || (!evidence.score && evidence.basis === "pinned_archive");
    const parts = [];
    if (knownScores) {
      const source = evidence.basis === "replay_ledger" ? "分数已与账户日账本和候选明细对账。" : "分数统计来自锁定预测。";
      parts.push(source + (evidence.selection_mode === "cross_sectional_rank"
        ? "有限分数参与横截面排名。" : `达标门槛为分数大于 ${pct(evidence.score_threshold)}。`));
    }
    if (evidence.schedule?.status === "verified" || (!evidence.schedule && knownScores)) {
      parts.push(`每 ${count(evidence.rebalance_days)} 个交易日核对计划调仓。`);
    }
    for (const [label, item] of [["分数", evidence.score], ["调仓", evidence.schedule], ["原价", evidence.raw]]) {
      if (!item) continue;
      if (item.status === "verified" && label === "原价") parts.push("原价覆盖使用所选账户股票池。");
      if (item.status === "partial") parts.push(`${label}证据覆盖 ${count(item.covered_sessions)}／${count(item.total_sessions)} 个交易日。`);
      if (item.status === "unavailable") parts.push(item.reason || `${label}证据暂不可核验。`);
    }
    return parts.join(" ") || evidence.reason || "此运行未提供可核验的账户分数。";
  }

  function emptyActivityDiagnosis(response, box) {
    const { summary = {}, evidence = {}, inactivity_diagnosis: diagnosis = {} } = response;
    const full = diagnosis.full_run || {};
    const orderFacts = `<p>全运行订单 ${count(full.orders ?? summary.orders)} 条，其中买入 ${count(full.buy_orders)} 条、卖出 ${count(full.sell_orders)} 条；拒单 ${count(full.rejected_orders)} 条、下单前拦截 ${count(full.pretrade_rejected_orders)} 条。全运行汇总不受月份筛选影响。</p>`;
    let scoreEvidence;
    if (!mayExplainScoreAndSchedule(diagnosis, evidence)) {
      scoreEvidence = `<p>${h(activityEvidenceText(evidence))} 交易与拒单记录来自订单和成交账本。</p>`;
    } else {
      const coverage = `<p>全运行 ${count(full.sessions)} 个共同交易日、${count(full.score_days)} 个分数覆盖日，其中 ${count(full.rebalances)} 个计划调仓信号日；调仓日有效分数 ${count(full.eligible_on_rebalance)} 股日，达标 ${count(full.qualified_on_rebalance)} 股日；非调仓日达标 ${count(full.qualified_off_rebalance)} 股日不触发交易。</p>`;
      const threshold = pct(evidence.score_threshold);
      const reasons = {
        NO_SCHEDULED_REBALANCES: "<p>可核验配置原因：全运行没有计划调仓信号日。</p>",
        NO_FINITE_SCORES: "<p>可核验分数原因：计划调仓日没有有限分数，达标候选为 0。</p>",
        NO_QUALIFIED_CANDIDATES: `<p>可核验分数原因：计划调仓日没有分数严格大于 ${h(threshold)} 的候选，订单账本为 0。</p>`,
        QUALIFIED_CANDIDATES_WITHOUT_ORDERS: `<p>计划调仓日存在 ${count(full.qualified_on_rebalance)} 个达标股日，但订单账本为 0；旧归档没有目标仓位和订单意图明细，不能进一步推断未下单原因。</p>`,
        UNFILLED_ORDERS: `<p>订单账本已有 ${count(full.orders)} 条记录，但成交账本为空；以下原因来自原订单状态，不能改写成分数原因。</p>`,
      };
      let detail = reasons[full.reason_code] || "<p>分数与订单已分别汇总；现有归档不能进一步确定执行链原因。</p>";
      if (full.reason_code === "NO_QUALIFIED_CANDIDATES" && full.all_negative_on_rebalance) {
        detail = `<p>可核验分数原因：计划调仓日 ${count(full.negative_on_rebalance)}／${count(full.eligible_on_rebalance)} 股日分数均小于 0，严格条件分数大于 ${h(threshold)} 下没有达标候选。调仓日分数范围为 ${h(decimals(full.score_min_on_rebalance, 6))} 至 ${h(decimals(full.score_max_on_rebalance, 6))}。</p>`;
      }
      scoreEvidence = coverage + scoreWindowEvidence(diagnosis.whole_window, evidence) + detail;
    }
    const reasonRows = arr(diagnosis.zero_fill_reasons).map((row) => `<li>${h(actionLabels[row.side] || row.side)} · ${h(orderLabels[row.status] || row.status)} · ${h(orderReason(row) || "未注明原因")}：${count(row.count)} 条（${h(row.first_date)} 至 ${h(row.last_date)}）</li>`).join("");
    box.innerHTML = `<strong>为什么整个区间没有成交？</strong><p>为什么没有购买记录？本运行共 ${count(full.orders ?? summary.orders)} 条订单、${count(summary.trades)} 笔成交。</p>${orderFacts}${scoreEvidence}${reasonRows ? `<ul>${reasonRows}</ul>` : ""}${researchStatus(response)}
      <p>零成交是本次真实回放结果，策略现金净值保持不变；不得为制造交易而降低归档门槛或添加订单。后续研究须另建对照并继续通过原发布门。</p>`;
    box.hidden = false;
  }

  function activityDiagnosis(response) {
    const box = $("#strategy-activity-diagnosis");
    const { summary = {}, evidence = {}, inactivity_diagnosis: diagnosis = {} } = response;
    if (activityView.source && summary.last_trade_date && !diagnosis.zero_fill_after_last) {
      box.hidden = true;
      return;
    }
    const reasonRows = arr(diagnosis.zero_fill_reasons).map((row) => `<li>${h(actionLabels[row.side] || row.side)} · ${h(orderLabels[row.status] || row.status)} · ${h(orderReason(row) || "未注明原因")}：${count(row.count)} 条（${h(row.first_date)} 至 ${h(row.last_date)}）</li>`).join("");
    if (!summary.last_trade_date) {
      emptyActivityDiagnosis(response, box);
      return;
    }
    const supported = mayExplainScoreAndSchedule(diagnosis, evidence);
    const scoreEvidence = supported
      ? scoreWindowEvidence(diagnosis.whole_window, evidence) + `<p>最后成交后有 ${count(diagnosis.rebalances_after_last)} 个计划调仓信号日，调仓日达标 ${count(diagnosis.positive_on_rebalance_after_last)} 股日；非调仓日达标 ${count(diagnosis.positive_off_rebalance_after_last)} 股日不触发交易。</p>`
      : `<p>${h(activityEvidenceText(evidence))} 交易与拒单记录来自订单和成交账本。</p>`;
    const rankEvidence = evidence.selection_mode === "cross_sectional_rank" ? "有限分数均参与横截面排名。" : "达标只是入场条件之一。";
    const afterLast = count(diagnosis.zero_fill_after_last);
    box.innerHTML = `<strong>为什么之后没有成交？</strong>${scoreEvidence}
      <p>本运行共 ${count(summary.orders)} 条订单、${count(summary.trades)} 笔成交。后续买入订单 ${count(diagnosis.buy_orders_after_last)} 条、卖出订单 ${count(diagnosis.sell_orders_after_last)} 条。${supported ? rankEvidence : ""}全运行汇总不受月份筛选影响。</p>
      ${reasonRows ? `<ul>${reasonRows}</ul>` : ""}
      <p>最后成交当天另有 ${count(diagnosis.zero_fill_on_last_trade_date)} 条零成交订单，不计入“其后 ${afterLast} 条”。</p>
      ${num(diagnosis.zero_fill_after_last) > 0 ? `<button type="button" class="table-button" data-activity-after-last="1">查看这 ${afterLast} 条</button>` : ""}`;
    box.hidden = false;
  }

  function activityMetrics(response) {
    const { summary = {}, evidence = {} } = response;
    const diagnosis = response.inactivity_diagnosis || {};
    const full = diagnosis.full_run || {};
    local.activityEvidence = response;
    renderEquityDiagnosis(response);
    const month = summary.last_trade_date?.slice(0, 7);
    $("#strategy-activity-summary").innerHTML = metrics([
      ["模拟成交", count(summary.trades)], ["订单记录", count(summary.orders)],
      ["全运行最后成交", summary.last_trade_date || "从未成交"],
      ...(summary.last_trade_date ? [["其后零成交订单（不含当日）", count(summary.unfilled_after_last)]] : [
        ...(activityView.source ? [] : [["计划调仓", count(full.rebalances)], ["调仓日达标", count(full.qualified_on_rebalance)]]),
        ["拒单", count(full.rejected_orders)], ["下单前拦截", count(full.pretrade_rejected_orders)],
      ]),
    ]) + (month ? `<button type="button" class="table-button" data-activity-month="${h(month)}" data-activity-day="${h(summary.last_trade_date)}">查看最后成交月</button>` : "");
    if (activityView.source && !response.inactivity_diagnosis) $("#strategy-activity-diagnosis").hidden = true;
    else activityDiagnosis(response);
    $("#strategy-activity-evidence").textContent = activityEvidenceText(evidence);
    const items = arr(response.months);
    const monthField = activityField("month");
    const selected = monthField.value;
    monthField.replaceChildren(option("", "所有月份"), ...items.slice().reverse().map(({ month: value }) => option(value, value)));
    monthField.value = items.some((item) => item.month === selected) ? selected : "";
    const qualified = evidence.selection_mode === "cross_sectional_rank" ? "排名合格" : "达标";
    $("#strategy-activity-months").innerHTML = items.length ? scrollTable([
      ["月份", "code"], ["交易日", "numeric"],
      ...(activityView.source ? [] : [["原价覆盖（股日）", "numeric"], ["计划调仓", "numeric"],
        ["分数覆盖日", "numeric"], ["有分数股日", "numeric"], [`调仓日${qualified}`, "numeric"], [`非调仓日${qualified}`, "numeric"]]),
      ["成交", "numeric"], ["部分成交", "numeric"], ["拒单", "numeric"],
      ["下单前拦截", "numeric"], ["总费用（元）", "numeric"], ["期末现金（元）", "numeric"],
      ["陈旧估值持仓", "numeric"], ["退市滞留持仓", "numeric"],
    ], items.slice().reverse().map((row) => [
      `<button type="button" class="table-button" data-activity-month="${h(row.month)}" data-activity-day="${h(row.last_date || "")}">${h(row.month)}</button>`,
      count(row.sessions),
      ...(activityView.source ? [] : [row.valid_raw_stock_days == null || row.active_stock_days == null ? "—"
        : `<span title="${h(pct(num(row.valid_raw_stock_days) / num(row.active_stock_days)))}">${count(row.valid_raw_stock_days)}／${count(row.active_stock_days)}</span>`,
        count(row.rebalance_days), count(row.score_days), count(row.eligible_stock_days), count(row.positive_on_rebalance), count(row.positive_off_rebalance)]),
      count(row.trades), count(row.partial), count(row.rejected), count(row.pretrade_rejected),
      decimals(row.fees, 2), decimals(row.cash_at_end, 2), count(row.stale_positions_at_end), count(row.delisted_positions_at_end),
    ])) : empty("暂无月度记录", "此运行没有取得共同回放日期。");
  }

  function activityTable(response) {
    const { filtered = {}, downloads = {} } = response;
    const items = arr(response.entries);
    const download = ledgerDownload(downloads.orders)
      ? ` <a class="table-button" href="${h(downloads.orders)}" download>下载原始订单</a>` : "";
    const month = activityField("month").value;
    const hasDays = !month || arr(response.months).some((item) => item.month === month && item.sessions > 0);
    activityRows.innerHTML = (items.length ? scrollTable([
      ["执行／尝试日", "code"], ["信号日", "code"], ["股票", "code"], ["方向"], ["委托股数", "numeric"],
      ["成交股数", "numeric"], ["成交价", "numeric"], ["费用（元）", "numeric"], ["状态"], ["原因"], ["原账本行", "numeric"],
    ], items.map((row) => [
      `<button type="button" class="table-button" data-activity-day="${h(row.date)}">${h(row.date)}</button>`, h(row.signal_date),
      h(row.symbol), h(actionLabels[row.action] || actionLabels[row.side] || row.side), count(row.requested_shares),
      count(row.filled_shares), decimals(row.price, 5), decimals(row.fee, 4),
      h(orderLabels[row.status] || row.status), h(orderReason(row)), count(row.source_row),
    ])) : empty(hasDays ? "没有符合筛选的订单" : "该月份没有回放覆盖", hasDays ? "可切换月份、股票代码或订单状态。" : "月度表保留了请求范围内缺少模型或行情证据的月份。")) + (download ? `<div class="strategy-downloads">${download}</div>` : "");
    activityView.page = filtered.page || 1;
    activityView.pages = filtered.pages || 1;
    activityPager.hidden = activityView.pages <= 1;
    $("[data-activity-page=prev]").disabled = activityView.page <= 1;
    $("[data-activity-page=next]").disabled = activityView.page >= activityView.pages;
    $("#strategy-activity-pages").textContent = `第 ${activityView.page}／${activityView.pages} 页`;
    activityStatus.textContent = activityView.afterLast
      ? `全运行最后成交后的零成交订单 ${count(filtered.total)} 条。`
      : `符合筛选的订单 ${count(filtered.total)} 条。`;
  }

  function orderReason(row) {
    if (["price_limit", "approximate_price_limit"].includes(row.reason)) {
      const limit = row.side === "BUY" ? "涨停" : "跌停";
      return row.reason === "price_limit" ? `开盘触及${limit}，未成交` : `开盘触及${limit}，按板块默认限幅估计`;
    }
    return reasons[row.reason] || row.reason;
  }

  async function loadActivity(pageNumber = 1) {
    if (!activityView.run && !activityView.source) return;
    const request = ++activityView.refresh;
    const params = new URLSearchParams(new FormData(activityForm));
    if (params.get("side") === "all") params.delete("side");
    if (activityView.afterLast) params.set("after_last", "1");
    params.set("page", String(pageNumber));
    activityStatus.textContent = "正在读取回测账本…";
    activityView.error = "";
    activityRows.setAttribute("aria-busy", "true");
    try {
      const response = await api(replayDetailUrl(activityView.run, "activity", params, activityView.source));
      if (request !== activityView.refresh) return;
      activityMetrics(response);
      activityTable(response);
    } catch (error) {
      if (request !== activityView.refresh) return;
      activityRows.replaceChildren();
      activityPager.hidden = true;
      activityStatus.textContent = error.message;
      activityView.error = error.message;
      renderEquityDiagnosis();
    } finally {
      if (request === activityView.refresh) activityRows.removeAttribute("aria-busy");
    }
  }

  function showActivity(run, accounts, source = null) {
    activityView.run = run;
    activityView.source = source;
    activityView.refresh += 1;
    activityView.afterLast = false;
    activityView.error = "";
    local.activityEvidence = null;
    renderEquityDiagnosis(null);
    const namesInRun = replayAccounts(accounts, source);
    activity.hidden = !namesInRun.length;
    chartMonth.hidden = activity.hidden || !local.dates.length;
    if (activity.hidden) return;
    activityForm.reset();
    activityField("account").replaceChildren(...namesInRun.map((id) => option(id, names[id])));
    const account = source?.focus?.account || backtestRoute().get("account");
    if (namesInRun.includes(account)) activityField("account").value = account;
    activityField("month").replaceChildren(option("", "所有月份"));
    $("#strategy-activity-summary").replaceChildren();
    $("#strategy-activity-diagnosis").replaceChildren();
    $("#strategy-activity-diagnosis").hidden = true;
    $("#strategy-activity-months").replaceChildren();
    $("#strategy-activity-evidence").textContent = "";
    activityRows.replaceChildren();
    activityPager.hidden = true;
    loadActivity();
  }

  activityForm.addEventListener("submit", (event) => { event.preventDefault(); activityView.afterLast = false; loadActivity(); });
  activityField("account").addEventListener("change", () => { activityView.afterLast = false; loadActivity(); publishMarketSelection(activityField("account").value); });
  activity.addEventListener("click", (event) => {
    const control = event.target.closest("[data-activity-day], [data-activity-page], [data-activity-after-last]");
    if (!control) return;
    if (control.dataset.activityAfterLast) {
      activityField("month").value = "";
      activityField("symbol").value = "";
      activityField("side").value = "all";
      activityField("status").value = "all";
      activityView.afterLast = true;
      loadActivity();
      return;
    }
    if (control.dataset.activityPage) {
      loadActivity(activityView.page + (control.dataset.activityPage === "next" ? 1 : -1));
      return;
    }
    activityView.afterLast = false;
    selectChartDay(control.dataset.activityDay);
    if (control.dataset.activityMonth) {
      activityField("month").value = control.dataset.activityMonth;
      loadActivity();
    }
  });
  chartMonth.addEventListener("click", () => {
    if (!local.readoutDay) return;
    activityView.afterLast = false;
    activityField("month").value = local.readoutDay.slice(0, 7);
    activity.scrollIntoView({ block: "start" });
    loadActivity();
  });

  function ledgerCell(value, format) {
    if (format === "money") return decimals(value, 2);
    if (format === "number") return decimals(value, 4);
    if (format === "integer") return count(value);
    if (format === "percent") return pct(value);
    return h(value);
  }

  async function loadLedger(pageNumber = 1) {
    const source = ledgerView.source;
    if (!source) return;
    const request = ++ledgerView.refresh;
    const params = new URLSearchParams(new FormData(ledgerForm));
    params.set("table", ledgerView.table);
    params.set("page", String(pageNumber));
    ledgerStatus.textContent = "正在读取账本…";
    ledgerRows.replaceChildren();
    ledgerRows.setAttribute("aria-busy", "true");
    ledgerPager.hidden = true;
    try {
      const response = await api(replayDetailUrl(source.run_id, "ledger", params, source));
      if (request !== ledgerView.refresh) return;
      const columns = arr(response.columns);
      const rows = arr(response.rows);
      const filtered = response.filtered || {};
      ledgerRows.innerHTML = rows.length && columns.length ? scrollTable(columns.map(({ label, format }) =>
        [label, ["number", "integer", "percent", "money"].includes(format) ? "numeric" : format === "date" ? "code" : ""]),
      rows.map((row) => columns.map(({ key, format }) => ledgerCell(row[key], format))))
        : empty("没有符合筛选的记录", "可切换账户、日期或股票代码。");
      ledgerView.page = filtered.page || 1;
      const pages = filtered.pages || 1;
      ledgerPager.hidden = pages <= 1;
      $("#strategy-ledger-pages").textContent = `第 ${ledgerView.page}／${pages} 页`;
      $("[data-ledger-page=prev]").disabled = ledgerView.page <= 1;
      $("[data-ledger-page=next]").disabled = ledgerView.page >= pages;
      ledgerStatus.textContent = `${names[response.account] || ""} · ${labels[response.table] || labels[ledgerView.table]} · ${count(filtered.total)} 条记录`;
    } catch (error) {
      if (request !== ledgerView.refresh) return;
      ledgerStatus.textContent = error.message;
    } finally {
      if (request === ledgerView.refresh) ledgerRows.removeAttribute("aria-busy");
    }
  }

  function setLedgerTable(tableName) {
    ledgerView.table = tableName;
    const symbol = ledgerField("symbol");
    symbol.disabled = tableName === "daily";
    symbol.closest("label").hidden = symbol.disabled;
    ledger.querySelectorAll("[data-ledger-table]").forEach((button) => {
      button.setAttribute("aria-pressed", String(button.dataset.ledgerTable === tableName));
    });
    loadLedger();
  }

  function showLedger(source, accounts = {}) {
    ledgerView.refresh += 1;
    ledgerView.source = source;
    const available = source ? replayAccounts(accounts, source) : [];
    ledger.hidden = !available.length;
    ledgerRows.removeAttribute("aria-busy");
    if (ledger.hidden) return;
    ledgerForm.reset();
    ledgerField("account").replaceChildren(...available.map((id) => option(id, names[id])));
    if (source.focus?.account) ledgerField("account").value = source.focus.account;
    ledgerField("date").min = source.start || "";
    ledgerField("date").max = source.end || "";
    ledgerField("date").value = source.focus?.date || "";
    setLedgerTable("daily");
  }

  ledgerForm.addEventListener("submit", (event) => { event.preventDefault(); loadLedger(); });
  ledgerField("account").addEventListener("change", () => { loadLedger(); publishMarketSelection(ledgerField("account").value); });
  ledger.addEventListener("click", (event) => {
    const control = event.target.closest("[data-ledger-table], [data-ledger-page]");
    if (control?.dataset.ledgerTable) setLedgerTable(control.dataset.ledgerTable);
    if (control?.dataset.ledgerPage) loadLedger(ledgerView.page + (control.dataset.ledgerPage === "next" ? 1 : -1));
  });

  function accountPanel(id, account) {
    const metricsReport = account.metrics || {};
    const downloads = Object.entries(account.downloads || {}).filter(([name, path]) => Object.hasOwn(labels, name) &&
      /^\/api\/expert\/replays\/[a-z0-9_.-]+\/downloads\/[a-z0-9_.-]+$/i.test(path)).map(([name, path]) =>
      `<a class="table-button" href="${h(path)}" download>下载${h(labels[name])}</a>`).join("");
    const stranded = metricsReport.stranded_delisted_value_at_end;
    const continuous = id === "full_pool" && (local.report?.source?.full_pool_continuous || local.report?.archive?.origin === "cli");
    const execution = metrics([
      [continuous ? "完整账本扣费收益" : "区间扣费收益", pct(metricsReport.total_return)],
      ["最大回撤", pct(metricsReport.max_drawdown)],
      ...(id === "watchlist" ? [["同口径沪深300", pct(metricsReport.benchmark_return)]] : []),
      ["日均换手", pct(metricsReport.mean_daily_turnover)], ["拒单率", pct(metricsReport.reject_rate)],
      ["模拟成交", count(metricsReport.trade_count)], ["交易费用（元）", decimals(metricsReport.fees, 2)],
      ["模拟滑点金额（元）", decimals(metricsReport.modeled_slippage_paid, 2)],
      [metricsReport.listed_positions_at_end === undefined ? "期末持仓" : "期末在市持仓",
        count(metricsReport.listed_positions_at_end ?? metricsReport.positions_at_end)],
      ...(stranded === undefined || stranded === null ? [] : [
        ["退市滞留持仓", count(metricsReport.delisted_positions_at_end)],
        ["退市滞留估值（元）", decimals(stranded, 2)],
        ["退市资产零回收收益", pct(metricsReport.zero_recovery_return)],
      ]),
    ]);
    const note = num(stranded) > 0 ? '<p class="panel-inset strategy-note">退市持仓按最后核验价格估值。零回收收益将这部分估值置零。</p>' : "";
    const title = id === "full_pool" && local.report?.source?.static_name_filter ? "全池账户 · 静态名称剔除情景" : `${names[id]}账户`;
    return panel(title, execution + note + (downloads ? `<div class="strategy-downloads">${downloads}</div>` : ""));
  }

  function range(start, end) { return start && end ? `${start} 至 ${end}` : "—"; }

  function focusEndOperations(run) {
    const context = new URLSearchParams(location.hash.split("?")[1]);
    const host = $("#strategy-candidates");
    if (!host || page.hidden || context.get("run") !== run || context.get("focus") !== "operations") return;
    host.tabIndex = -1;
    host.focus({ preventScroll: true });
    host.scrollIntoView({ block: "start" });
  }

  async function showCandidates(report, run) {
    const host = $("#strategy-candidates");
    const request = ++local.candidateRequest;
    host.innerHTML = panel("回测期末操作", empty("正在读取期末证据", "使用本次封存回测。"));
    try {
      const payload = await api(`/api/expert/replays/${encodeURIComponent(run)}/candidates`);
      if (request === local.candidateRequest && local.rendered === run) {
        renderReplayEnd(host, payload, run, { allowGenerate: !local.dirty });
      }
    } catch (error) {
      if (request === local.candidateRequest && local.rendered === run) {
        renderReplayEnd(host, { status: "unavailable", signal_date: report.actual_window?.effective_range?.end,
          reason: error.message }, run);
      }
    }
    if (request === local.candidateRequest) focusEndOperations(run);
  }

  function syncArchiveForm(report) {
    const prior = [input("start").value, input("end").value];
    const source = report.source || {};
    const fees = source.execution_costs || {};
    const costMultiplier = source.cost === "double" ? 2 : 1;
    const baseBps = (rate) => Number.isFinite(num(rate))
      ? (num(rate) * 10000 / costMultiplier).toFixed(8).replace(/\.?0+$/, "") : null;
    local.synchronizing = true;
    try {
      for (const [name, value] of Object.entries({
        start: source.start, end: source.end, cost: source.cost, initial_cash: source.initial_cash,
        sector_provider: source.sector_provider,
        commission_bps: baseBps(fees.commission), slippage_bps: baseBps(fees.slippage),
      })) {
        if (value !== undefined && value !== null && input(name)) input(name).value = String(value);
      }
      const previous = new Map(watchlist);
      watchlist = new Map();
      for (const symbol of arr(source.symbols)) {
        if (code.test(symbol)) watchlist.set(symbol, previous.get(symbol) || { symbol, name: "" });
      }
      const saved=draftFor("archive/"+currentRun());
      if(saved){
        for(const name of draftFields)input(name).value=saved.fields[name]??input(name).value;
        watchlist=saved.entries;
      }
      updateWatchlist();
      $("#strategy-static-name-filter").checked = Boolean(saved?.filter ?? source.static_name_filter);
      $("#strategy-supertrend").checked = Boolean(saved?.trend ?? source.supertrend_filter);
    } finally {
      local.synchronizing = false;
    }
    clearDirty();
    if (prior[0] !== input("start").value || prior[1] !== input("end").value) checkDates();
  }

  function foldEvidence(source) {
    const versions = arr(source.model_versions);
    if (!versions.length) return "";
    const rows = versions.map((item) => {
      const historical = item.fold === "historical_replay";
      return [h(item.fold), h(range(item.valid_from, item.valid_through)), h(item.training_max_label_date),
        historical ? "否 · 仅历史复核" : "是 · 滚动样本外折"];
    });
    return `<details class="panel panel-inset"><summary>净值折段与冠军选择资格</summary><p>不同日期可能来自不同滚动折；历史复核段不参与冠军选择，不能把整条曲线称为同一段样本外验收。</p>
      ${scrollTable([["折段"], ["生效日期"], ["训练标签截止"], ["参与冠军选择"]], rows)}</details>`;
  }

  function render(report, run, parent = null) {
    const portfolioRun = parent?.parent_run_id || run;
    const { account, date, industry, view } = locationContext(report);
    syncArchiveForm(report);
    local.report = report;
    local.portfolioRun = portfolioRun;
    local.activityEvidence = null;
    const { source = {}, window: dates = {}, coverage = {}, accounts = {} } = report;
    const staticFilter = source.static_name_filter;
    const trend = source.trend_training;
    const trendMetrics = trend ? [["趋势模型", `SuperTrend 上行样本 · ${expertTrendLabel(trend)}`]]
      : source.supertrend_filter ? [["趋势过滤", "SuperTrend 日线 ATR(14) × 3，仅向上"]] : [];
    const fees = source.execution_costs || {};
    const requested = range(coverage.requested_start || source.start, coverage.requested_end || source.end);
    const observation = report.actual_window;
    const observed = observation?.effective_range;
    const actual = range(observed?.start, observed?.end);
    const missing = arr(coverage.unavailable_symbols);
    const notes = arr(report.warnings).filter((note) => typeof note === "string" && note);
    if (missing.length) notes.push(`缺少覆盖的股票 ${[...new Set(missing)].join("、")}`);
    const listed = arr(source.symbols || report.symbols);
    const archive = report.archive;
    const equityEvidence = archive?.performance;
    const ledger = observation?.ledger_scope || archive?.ledger_scope;
    const fullRunRange = range(ledger?.start, ledger?.end);
    const windowBasis = archive?.origin === "cli" || source.full_pool_continuous;
    const finalModel = arr(source.model_versions).at(-1);
    const scope = panel("回测口径", metrics([
      ["请求区间", requested], ["实际区间", actual], ["交易日", count(observation?.dates?.length)],
      ...(finalModel ? [["末折训练标签截止", finalModel.training_max_label_date], ["冻结评分原始截止", finalModel.valid_through]] : []),
      ["登记编号", source.model_id], ["冻结研究编号", source.source_run_id], ["状态", source.approval === "candidate" ? "研究候选" : currentLabels[source.approval] || source.approval],
      ...(staticFilter ? [
        ["名称筛选", "全池 · 静态名称剔除情景"], ["冻结名录截止", staticFilter.input_cutoff],
        ["保留／排除股票", `${count(staticFilter.retained_count)}／${count(staticFilter.excluded_count)}`],
        ["逐日历史风险警示", "未验证 · 存在未来信息"],
      ] : []),
      ...trendMetrics,
      ["成本档位", source.cost === "double" ? "双倍佣金与滑点" : "常规成本"], ["初始资金（元）", count(dates.initial_cash ?? source.initial_cash)],
      ["实际佣金（万分之）", Number.isFinite(num(fees.commission)) ? decimals(fees.commission * 10000, 4) : "—"],
      ["实际滑点（万分之）", Number.isFinite(num(fees.slippage)) ? decimals(fees.slippage * 10000, 4) : "—"],
      ["最低佣金（元）", fees.min_commission], ["印花税（仅卖出）", pct(fees.stamp_tax)],
      ["过户费（双边，万分之）", decimals(num(fees.transfer_fee) * 10000, 4)], ["基准", report.performance?.benchmark],
    ]) + `<dl class="archive-identities">${identityMetric(...modelIdentity(source))}${identityMetric(parent ? "父回测运行号" : "归档运行号", portfolioRun)}` +
      (parent ? identityMetric("次日候选运行号", run) : "") + "</dl>" +
      `<div class="panel-inset"><p>关注股范围 ${listed.length ? h(listed.join("、")) : "空名单"}</p>` +
      (parent ? `<p id="strategy-portfolio-binding">行业、持仓、订单与月度活跃度使用父回测，截止 ${h(parent.signal_date)}。期末操作使用 ${h(parent.trade_date)} 的次日候选。 <a class="table-button" href="#backtest?${new URLSearchParams({ run: portfolioRun, date: parent.signal_date })}">打开父回测</a></p>` : "") +
      (requested !== actual && actual !== "—" ? "<p>实际区间取请求范围内已封存的账户日账本。</p>" : "") +
      notes.map((note) => `<p>${h(note)}</p>`).join("") +
      '<p>信号以盘后数据生成，模拟使用下一交易日开盘价。账户独立计算现金、成交和费用。</p>' +
      (listed.length ? '<p>自选账户从所选区间的期初现金起算，以本次输入的固定名单进行历史排名，沿用策略的单股及行业上限。</p>' : "") +
      '</div>');
    performancePanel.hidden = false;
    setup.open = false;
    renderChart(report.performance, equityEvidence);
    const lastDay = local.dates.at(-1);
    const accountSummary = local.series.filter(({ id }) => id !== "benchmark").flatMap(({ id, byDay }) => {
      const account = id === "watchlist" ? "自选" : "全池";
      const drawdowns = [...byDay.values()].map((point) => num(point.drawdown)).filter(Number.isFinite);
      return [[`${account}区间扣费收益`, pct(byDay.get(lastDay)?.cumulative_return)],
        [`${account}区间最大回撤`, pct(drawdowns.length ? Math.min(...drawdowns) : null)]];
    });
    const benchmark = local.series.find((series) => series.id === "benchmark")?.byDay.get(lastDay);
    const openingDate = equityEvidence?.base_date || dates.opening_date;
    $("#strategy-archive-context").textContent = windowBasis
      ? [archive?.origin === "cli" ? "命令行归档" : "工作台归档", fullRunRange !== "—" ? `完整账本 ${fullRunRange}` : "",
        openingDate ? `窗口起算 ${openingDate} 收盘` : ""].filter(Boolean).join(" · ")
      : "工作台归档 · 期初净值 1";
    $("#strategy-result-state").textContent = local.dates.length ? "结果已就绪" : "净值不可用";
    if (equityEvidence?.status === "partial") $("#strategy-result-state").textContent = "基准证据不全";
    $("#strategy-result-state").className = `pill ${local.dates.length && equityEvidence?.status !== "partial" ? "" : "warn"}`;
    if (equityEvidence?.status === "partial" && equityEvidence.reason) {
      $("#strategy-archive-context").textContent += ` · ${equityEvidence.reason}`;
    }
    $("#strategy-equity-summary").innerHTML = metricItems([
      [windowBasis ? "观察窗口" : "实际区间", actual],
      ...accountSummary,
      [accounts.watchlist && openingDate ? "沪深300（全池口径）" : "沪深300", pct(benchmark?.cumulative_return)],
      ...trendMetrics,
      ["成本档位", source.cost === "double" ? "双倍成本" : source.cost === "normal" ? "常规成本" : null],
      ...(archive?.origin === "cli" ? [["完整账本累计收益", pct(report.ledger_metrics?.total_return)]] : []),
    ]);
    result.innerHTML = scope + foldEvidence(source) + ["full_pool", "watchlist"].filter((id) => accounts[id]).map((id) => accountPanel(id, accounts[id])).join("") +
      '<div id="strategy-candidates"></div>';
    showActivity(portfolioRun, accounts);
    showHoldings(portfolioRun, accounts);
    local.rendered = run;
    if(readStorage("sessionStorage",draftKey,null)?.fields)markDirty();
    showCandidates(report, run);
    if (date) selectChartDay(date, account);
    window.SectorResonance?.show(portfolioRun, accounts, report, { date, industry, view });
    publishMarketSelection(account || "full_pool", true);
  }

  function publishMarketSelection(account, onRender = false) {
    if (page.hidden || local.dirty || local.ragDirty) return;
    const route = new URLSearchParams(location.hash.split("?")[1]);
    // Inspecting the daily report must not freeze tomorrow's market to today's ledger.
    if (onRender && (route.has("report_run") || route.get("rag_run")?.includes("-close-ledger-"))) return;
    const pinned = ["rag_model", "rag_run", "run", "source_run", "model_version", "package_id", "strategy"].some((key) => route.has(key));
    if (onRender && !pinned) {
      const previous = window.StrategySelection?.read?.();
      if (!route.has("selection") && previous && !previous.follow_alias && (previous.run || previous.model_id)) return;
      window.StrategySelection?.publish({ source_type: "archive", selection: local.selection, follow_alias: true });
      return;
    }
    const rag = local.displayedRag;
    if (rag) {
      const followAlias = rag.kind !== "configured_rag" && !pinned;
      window.StrategySelection?.publish({ source_type: rag.kind === "configured_rag" ? "run" : "archive",
        kind: "rag", run: rag.kind === "configured_rag" ? rag.run_id : "", model_id: rag.model_id,
        package_id: rag.package_id || local.ragConfig?.package_id || "", selection: local.selection,
        follow_alias: followAlias, account: account || "candidate", cost: rag.cost, label: rag.label });
    } else if (local.report && local.portfolioRun) {
      window.StrategySelection?.publish({ source_type: "run", kind: "legacy", run: local.portfolioRun,
        selection: local.selection, follow_alias: false, package_id: local.report.source?.package_id || "",
        account: account || "full_pool", cost: local.report.source?.cost || "normal",
        label: local.report.source?.label || "混合策略回测" });
    }
  }

  function resultFor(run) { return `/api/expert/replays/${encodeURIComponent(run)}`; }
  function currentRun() { return new URLSearchParams(location.hash.split("?")[1]).get("run"); }
  function locationContext(report = local.report) {
    const params = new URLSearchParams(location.hash.split("?")[1]);
    const date = params.get("date");
    const account = params.get("account");
    if (["account", "date", "cost"].some((key) => params.getAll(key).length > 1)
        || params.has("cost") && params.get("cost") !== report.source?.cost) {
      throw new RangeError("回测链接参数重复或成本与账本不一致。");
    }
    if (account !== null && account !== "full_pool" && !(account === "watchlist" && report.accounts?.watchlist)) {
      throw new RangeError("该回测不含链接指定的账户。");
    }
    return { account, date: arr(report.actual_window?.dates).includes(date) ? date : "", industry: params.get("industry") || "",
      view: params.get("view") || "" };
  }

  function replaceRun(job, preservePortfolioContext = false) {
    const previous = new URLSearchParams(location.hash.split("?")[1]);
    const query = new URLSearchParams({ run: job.run_id });
    const source = job.replay_source;
    if (source?.package_id) query.set("package_id", source.package_id);
    if (runKey.test(source?.source_run_id || "")) query.set("source_run", source.source_run_id);
    if (modelVersionKey.test(source?.model_version || "")) query.set("model_version", source.model_version);
    if (preservePortfolioContext) {
      for (const key of ["date", "industry", "view"]) {
        if (previous.get(key)) query.set(key, previous.get(key));
      }
    }
    history.replaceState(null, "", `#backtest?${query}`);
  }

  async function readReplayJob(run) {
    const job = await api(`/api/expert/jobs/${encodeURIComponent(run)}`).catch((error) => {
      if (error.code === "unknown_job") return null;
      throw error;
    });
    if (job && (job.kind !== "replay" || job.run_id !== run)) throw new Error("任务与回测编号不一致。");
    return job;
  }

  async function resolveContext() {
    const context = new URLSearchParams(location.hash.split("?")[1]);
    const selected = currentRun();
    if (!selected) return { context, report: null, selected };
    if (!runKey.test(selected)) throw new Error("回测编号无效。");
    let report = null;
    let job = local.job?.run_id === selected ? local.job : null;
    if (job && job.status !== "completed") job = await readReplayJob(selected);
    if (!job || job.status === "completed") {
      try {
        report = await api(resultFor(selected));
      } catch (error) {
        if (job || error.code !== "unknown_result") throw error;
        job = await readReplayJob(selected);
        if (!job) throw error;
        if (job.status === "completed") report = await api(resultFor(selected));
      }
    }
    const source = report?.source || job?.replay_source || {};
    const archivedSource = source.source_run_id || "";
    const archivedVersion = source.model_version || "";
    if (!archivedSource) throw new Error("此回放缺少可核验的来源研究。");
    if (context.get("source_run") && context.get("source_run") !== archivedSource) {
      throw new Error("链接中的研究与回放来源不一致。");
    }
    if (archivedVersion && context.get("model_version") && context.get("model_version") !== archivedVersion) {
      throw new Error("链接中的模型版本与回放归档不一致。");
    }
    const fallbackArchive = source.approval === "production_fallback" || source.release?.status === "production_fallback";
    if (fallbackArchive && !modelVersionKey.test(archivedVersion)) {
      context.delete("source_run");
      context.delete("model_version");
    } else {
      context.set("source_run", archivedSource);
      if (archivedVersion) context.set("model_version", archivedVersion);
    }
    return { context, report, selected, job, fallbackArchive: fallbackArchive ? source : null };
  }

  function showError(error) {
    local.model = null;
    local.pinned = false;
    renderCurrentModel($("#strategy-model"), { status: "unavailable", reason: error.message });
    feedback.textContent = error.message;
    viewStatus.hidden = false;
    viewStatus.className = "notification error";
    viewStatus.textContent = error.message;
  }

  async function openResult(run, request, archived = null) {
    if (!runKey.test(run)) return;
    if (local.rendered === run && local.portfolioRun === run) {
      if (request !== local.request || page.hidden) return;
      if (local.report) {
        const { account, date, industry, view } = locationContext();
        if (account && (activityField("account").value !== account || holdingsAccount.value !== account)) {
          showActivity(run, local.report.accounts || {});
          showHoldings(run, local.report.accounts || {});
          publishMarketSelection(account, true);
        }
        selectChartDay(date || local.dates.at(-1), account);
        window.SectorResonance?.show(run, local.report.accounts, local.report, { date, industry, view });
        focusEndOperations(run);
      }
      feedback.textContent = local.dirty ? "已保留编辑的草稿，账本仍对应原回测。" : "回测结果已就绪。";
      return;
    }
    const report = archived || await api(resultFor(run));
    if (request !== local.request || page.hidden) return;
    const source = report.source || {};
    if (local.pinned && (source.source_run_id !== local.model?.source_run_id
      || (source.model_version && source.model_version !== local.model?.model_version))) {
      throw new Error("回放账本与指定研究或模型版本不一致。");
    }
    let portfolio = report;
    let parent = null;
    if (source.plan_next === true) {
      parent = report.portfolio_context;
      const parentRun = parent?.parent_run_id || "";
      if (parent?.status !== "verified" || !runKey.test(parentRun) || parentRun === run) {
        throw new Error(parent?.reason || "次日候选缺少可核验的父回测。");
      }
      portfolio = await api(resultFor(parentRun));
      if (portfolio.run?.run_id !== parentRun || portfolio.source?.plan_next
        || portfolio.actual_window?.effective_range?.end !== parent.signal_date) {
        throw new Error("父回测编号或期末日期与次日候选绑定不一致。");
      }
    }
    if (request === local.request && !page.hidden) {
      render(portfolio, run, parent);
      viewStatus.hidden = true;
      feedback.textContent = local.dirty ? "已保留编辑的草稿，账本仍对应原回测。"
        : local.dates.length ? "回测结果已就绪。" : "归档已读取，暂无可绘制净值。";
    }
  }

  function clearPortfolioResult() {
    local.rendered = local.portfolioRun = "";
    local.report = null;
    local.candidateRequest += 1;
    clearDirty();
    renderChart(null);
    performancePanel.hidden = true;
    showActivity("", {});
    showHoldings("", {});
    showLedger(null);
    ragReport.hidden = true;
    ragReport.replaceChildren();
    window.SectorResonance?.clear();
    result.replaceChildren();
  }

  function backtestRoute() {
    return new URLSearchParams(location.hash.split("?")[1]);
  }

  function adaptiveRoute(route = backtestRoute()) {
    return route.getAll("selection").includes("adaptive") || route.has("arm")
      || route.getAll("run").some(id => id.includes("-adaptive-evolution-"));
  }

  function followsProduction(route) {
    return !adaptiveRoute(route)
      && !["run", "source_run", "model_version", "rag_model", "rag_run", "strategy"].some((field) => route.has(field));
  }

  function selectedAlias(route) {
    if (route.getAll("selection").length > 1) throw new Error("只能选择一个策略版本通道。");
    const selection = route.get("selection") || "production";
    if (!["production", "research_best"].includes(selection)) throw new Error("策略版本选择无效。");
    return typeof window !== "undefined" && window.RoundWinner?.enabled ? "production" : selection;
  }

  function syncSelection(route, automatic) {
    const expertOnly = route.get("strategy") === "expert" && !["run", "source_run", "model_version"].some((key) => route.has(key));
    local.selection = automatic ? selectedAlias(route) : expertOnly ? "expert" : "pinned";
    modelSelection.querySelector('option[value="pinned"]').disabled = local.selection !== "pinned";
    const expertOption = modelSelection.querySelector('option[value="expert"]');
    expertOption.hidden = expertOption.disabled = local.selection !== "expert";
    modelSelection.value = local.selection;
    selectionPin.hidden = true;
    describeSelection();
  }

  function describeSelection() {
    selectionNote.textContent = local.selection === "production"
      ? window.RoundWinner?.enabled ? `跟随${window.RoundWinner.title}。每轮第一名通过数据和风险核验后接管，提交回测时锁定模型与数据版本。`
        : "跟随已发布的生产策略。提交回测时锁定当时的模型与数据版本。"
      : local.selection === "research_best"
        ? "按同口径开发窗口选优。完整历史回放供诊断，独立确认后才可能晋升生产。"
        : local.selection === "expert" ? "当前使用来源专家自定义回测。提交时锁定专家与数据版本。"
          : "当前固定历史版本。模型升级不会改变本次报告与账本。";
  }

  function bindSelectionPin(model) {
    if (local.selection === "pinned") return;
    const route = new URLSearchParams();
    if (model.kind === "archived_rag" && archiveModelKey.test(model.model_id || "")) {
      route.set("rag_model", model.model_id);
      if (model.package_id) route.set("package_id", model.package_id);
    }
    else if (runKey.test(model.source_run_id || "") && modelVersionKey.test(model.model_version || "")) {
      route.set("source_run", model.source_run_id);
      route.set("model_version", model.model_version);
      if (model.package_id) route.set("package_id", model.package_id);
    } else return;
    if (["normal", "double"].includes(input("cost").value)) route.set("cost", input("cost").value);
    selectionPin.href = `#backtest?${route}`;
    selectionPin.hidden = false;
    modelSelection.querySelector('option[value="pinned"]').disabled = false;
  }

  function bindDateFields(config, values = {}) {
    for (const name of ["start", "end"]) {
      const field = input(name);
      if (config) {
        field.min = config.start;
        field.max = config.end;
      } else {
        field.removeAttribute("min");
        field.removeAttribute("max");
      }
      if (values[name] !== undefined && field.value !== values[name]) field.value = values[name];
    }
  }

  function rememberRagDate(name) {
    if (local.synchronizing || !local.ragConfig || !local.ragFormKey.startsWith("active/")) return;
    const value = input(name).value;
    if (local.ragDates[name] === value) return;
    local.ragDates[name] = value;
    writeStorage("sessionStorage", ragDateKey, { modelId: local.ragConfig.model_id, values: local.ragDates });
  }

  function archiveView(enabled) {
    if (enabled === local.ragView) return;
    clearPortfolioResult();
    local.ragView = enabled;
    local.ragConfig = null;
    local.ragFormKey = "";
    local.ragResult = "";
    local.ragDirty = false;
    local.ragDates = {};
    local.archiveKey = "";
    local.displayedRag = null;
    $("#strategy-report-binding").hidden = true;
    local.dateRequest += 1;
    clearTimeout(local.dateTimer);
    local.datePreview = null;
    archiveSetup.hidden = !enabled;
    form.hidden = enabled;
    if (enabled) {
      local.expertFormValues = Object.fromEntries(["start", "end", "cost", "initial_cash", "commission_bps", "slippage_bps"]
        .map((name) => [name, input(name).value]));
      setup.after(performancePanel);
      setup.open = true;
      chartMonth.hidden = true;
      renderProgress(null);
    } else {
      $("#strategy-rotation")?.remove();
      setup.before(performancePanel);
      chartNode.setAttribute("aria-label", "全池、关注股与基准净值对照图");
      form.querySelectorAll("[data-expert-only]").forEach((node) => { node.hidden = false; });
      $("#strategy-rag-watch-scope").hidden = true;
      const { start, end, ...values } = local.expertFormValues || {};
      bindDateFields(null, { start, end });
      for (const [name, value] of Object.entries(values)) input(name).value = value;
      for (const name of ["initial_cash", "commission_bps", "slippage_bps"]) input(name).removeAttribute("placeholder");
      local.initialized = Boolean(input("start").value && input("end").value);
      watchlist = new Map(expertWatchlist);
      updateWatchlist();
    }
  }

  function showRagScope() {
    const note = $("#strategy-rag-watch-scope");
    note.hidden=false;
    note.textContent = `关注股限于本模型固定的 ${count(local.ragConfig.scope_count)} 只股票。`+
      (excludedRag.length ? " 此名单中超出股票池的代码未参与回测，原记录保留。"+excludedRag.map(x=>x.symbol).join("、") : "");
  }

  const rotationLabels = { fixed: "固定调仓", flexible: "灵活调仓", hybrid: "混合调仓" };
  const rotationInputs = [
    ["weak_days","普通确认天数",2,5], ["severe_days","严重确认天数",2,5], ["min_hold","最短持仓天数",1,252],
    ["limit","每日最多换股",1,20], ["cooldown","冷却天数",0,252], ["gap","替代最低分差",0,1],
    ["weak_score","普通分数上限",0,1], ["severe_score","严重分数上限",0,1], ["prior_fraction","前日入围比例",.001,1],
    ["weak_rank","普通排名阈值",0,1], ["severe_rank","严重排名阈值",0,1],
  ];
  const rotationChecks = [["use_rank","同时核对排名"], ["use_severe","启用严重走弱"],
    ["trend","同时核对价格走弱"], ["adaptive","按市场宽度调整确认天数"]];

  function rotationRoute() {
    const route = backtestRoute();
    if (route.has("rag_run") || !route.has("rebalance")) return null;
    const mode = route.get("rebalance");
    const period = route.has("period") ? Number(route.get("period")) : undefined;
    if (!Object.hasOwn(rotationLabels, mode) || period !== undefined &&
        (!Number.isInteger(period) || period < 1 || period > 252)) throw new Error("调仓链接的模式或周期无效。");
    let policy;
    try { policy = JSON.parse(route.get("policy") || "{}"); }
    catch { throw new Error("无法读取调仓参数。"); }
    if (!policy || typeof policy !== "object" || Array.isArray(policy)) throw new Error("调仓参数格式无效。");
    return {mode, period, policy, compare:route.get("compare")==="1", stress:route.get("stress")==="1"};
  }

  function readRotation() {
    const base = local.ragConfig?.rebalance;
    if (!base?.available || !input("rotation_mode")) return undefined;
    const mode = input("rotation_mode").value;
    const compare = input("rotation_compare").checked, stress = input("rotation_stress").checked;
    if (mode === "follow") return {mode, compare, stress, version:base.version};
    const policy = {};
    for (const [key] of rotationInputs) policy[key] = Number(input("rot_"+key).value);
    for (const [key] of rotationChecks) policy[key] = input("rot_"+key).checked;
    return {mode, compare, stress, period:Number(input("rotation_period").value), policy};
  }

  function updateRotationNote() {
    const selected = readRotation();
    if (!selected) return;
    const base = local.ragConfig.rebalance, follow = selected.mode === "follow";
    const mode = follow ? base.applied : selected.mode;
    const detail = $("#strategy-rotation details");
    detail.hidden = follow || (mode === "fixed" && !selected.compare);
    detail.querySelectorAll("input").forEach(node => { node.disabled = detail.hidden; });
    input("rotation_period").disabled = follow || (mode === "flexible" && !selected.compare);
    const p = follow ? base.policy : selected.policy;
    const cycle = follow ? base.period : selected.period;
    const text = mode === "flexible" ? "首日建仓信号，之后仅按走弱信号和空缺换仓。" :
      `每 ${cycle} 个交易日定期调整。`;
    $("#rotation-note").textContent = (follow ? "生效方案 · " : "本次模拟 · ") + rotationLabels[mode] + "。"+text+
      (mode === "fixed" ? "" : `普通走弱连续 ${p.weak_days} 日${p.use_severe ? "、严重走弱连续 "+p.severe_days+" 日" : ""}确认，每日最多提前换 ${p.limit} 只。`)+
      (follow ? " 仅跟随已启用的调仓规则，开发候选和并行观察不改变此设置。" : " 本次试算不更改正式调仓规则。")+
      (selected.compare ? " 同一评分、资金和区间对照三种全池调仓方式。" : "");
    const invalid = !detail.hidden && (p.severe_score > p.weak_score || (p.use_rank && p.severe_rank < p.weak_rank));
    input("rotation_mode").setCustomValidity(invalid ? "严重分数上限应不高于普通上限，严重排名比例应不小于普通比例。" : "");
  }

  function bindRotation(base, saved) {
    $("#strategy-rotation")?.remove();
    if (!base) return;
    const section = document.createElement("div");
    section.id = "strategy-rotation";
    section.className = "strategy-advanced";
    $("#strategy-date-note").after(section);
    if (!base.available) {
      section.className = "strategy-note";
      section.textContent = base.reason;
      return;
    }
    const values = rotationRoute() || saved || {};
    const policy = {...base.policy,...values.policy};
    const check = (key, label, on) => `<label class="check-field strategy-note"><input name="${key}" type="checkbox" ${on ? "checked" : ""}>${label}</label>`;
    section.innerHTML = `<div class="strategy-fields">
      <label class="field">调仓方式<select name="rotation_mode"><option value="follow">跟随生效方案</option>
      ${Object.entries(rotationLabels).map(([id,name])=>`<option value="${id}">${name}</option>`).join("")}</select></label>
      <label class="field">定期周期（交易日）<input name="rotation_period" type="number" min="1" max="252" value="${h(values.period ?? base.period)}" required></label>
      <div>${check("rotation_compare","三组对照",values.compare)}${check("rotation_stress","常规与双倍成本",values.stress)}</div>
      </div><p class="strategy-note" id="rotation-note" role="status"></p>
      <details><summary>调仓参数与替代条件</summary><div class="strategy-fields">
      ${rotationInputs.map(([key,label,min,max])=>`<label class="field">${label}<input type="number" name="rot_${key}" required
        min="${min}" max="${max}" step="${max===1 ? "any":"1"}" value="${h(policy[key])}"></label>`).join("")}
      ${rotationChecks.map(([key,label])=>check("rot_"+key,label,policy[key])).join("")}</div>
      <p class="strategy-note">低于分数上限，且排名落在相应比例之外时计数。0.3 表示前 30%。关注股只限制买入范围，排名和前日入围比例均按全池。仅对本次回测生效。</p></details>`;
    input("rotation_mode").value = Object.hasOwn(rotationLabels, values.mode) ? values.mode : "follow";
    updateRotationNote();
  }

  function bindRagForm(config, key, settings = null, archiveCostName = "") {
    const previous = local.ragConfig;
    const sameForm = local.ragFormKey === key && previous?.model_id === config.model_id;
    if (sameForm) {
      if (!settings && archiveCostName && !local.ragDirty) input("cost").value = archiveCostName;
      local.ragConfig = { ...config, pool: previous.pool };
      if (previous.rebalance?.version !== config.rebalance?.version) bindRotation(config.rebalance, settings?.rebalance || readRotation());
      if (settings || previous.end === config.end && previous.start === config.start
        && JSON.stringify(previous.coverage) === JSON.stringify(config.coverage)
        && JSON.stringify(previous.dates) === JSON.stringify(config.dates)) return;
      const values = {};
      if (!Object.hasOwn(local.ragDates, "end") && input("end").value === (previous.defaults?.end || previous.end)) {
        values.end = config.defaults?.end || config.end;
      }
      bindDateFields(config, values);
      checkDates();
      return;
    }
    local.ragFormKey = key;
    const saved=draftFor("rag/"+key);
    if(saved) {
      settings={...saved.fields,symbols:[...saved.entries.keys()]};
      local.ragDirty=true;
    }
    const savedDates = key.startsWith("active/") ? readStorage("sessionStorage", ragDateKey, null) : null;
    local.ragDates = savedDates?.modelId === config.model_id ? (savedDates.values || {}) : {};
    local.ragConfig = { ...config, pool: new Set(arr(config.symbols).filter((symbol) => code.test(symbol))) };
    form.hidden = !config.runnable;
    form.querySelectorAll("[data-expert-only]").forEach((node) => { node.hidden = true; });
    if (!config.runnable) return;
    local.synchronizing = true;
    try {
      const defaults = config.defaults || {};
      bindDateFields(config, {
        start: settings?.start ?? local.ragDates.start ?? (defaults.start || config.start),
        end: settings?.end ?? local.ragDates.end ?? (defaults.end || config.end),
      });
      input("cost").value = settings?.cost || archiveCostName || defaults.cost || "normal";
      for (const name of ["initial_cash", "commission_bps", "slippage_bps"]) {
        input(name).value = settings?.[name] ?? "";
        input(name).placeholder = defaults[name] ?? "";
      }
      const ragWatchlist = saved?.entries || savedWatchlist(ragWatchKey);
      const requested=settings ? arr(settings.symbols) : [...ragWatchlist.keys()];
      const selected = requested.filter(inRagScope);
      watchlist = new Map(selected.map((symbol) => [symbol, ragWatchlist.get(symbol) || { symbol, name: "" }]));
      excludedRag=requested.filter(symbol=>!inRagScope(symbol)).map(symbol=>ragWatchlist.get(symbol)||{symbol,name:""});
      updateWatchlist();
      showRagScope();
      const portfolio = config.portfolio || {};
      bindRotation(config.rebalance, settings?.rebalance);
      $("#strategy-date-note").textContent = `固定 ${count(config.scope_count)} 股。` + (config.rotation
        ? " 最多持有 8 只，每 5 个交易日轮换 2 个名额。未到期权重偏差在 2 个百分点以内时保留股数，风控优先。"
        : portfolio.top_n && portfolio.rebalance_days
        ? ` 活跃持仓最多 ${portfolio.top_n} 只。` : "")
        + (isTrainingReplay(config) ? " 从区间首个交易日起算，改变起点会移动调仓日。" : "")
        + " 盘后打分，下一交易日开盘模拟成交。";
      submit.textContent = `运行 ${config.label} 回测`;
      checkDates();
    } finally { local.synchronizing = false; }
  }

  function reportHref(url) {
    return typeof url === "string" && /^\/api\/(expert|rag-expert-fusion)\//.test(url) ? url : null;
  }

  function archiveDownloads(files, folds) {
    return arr(folds).map((fold) => {
      const links = arr(files).filter((file) => file.fold === fold.id && reportHref(file.url));
      if (!links.length) return "";
      return `<details class="panel-inset"><summary>${h(fold.start)} 至 ${h(fold.end)} · ${count(fold.sessions)} 日</summary>
        <div class="strategy-downloads">${links.map((file) =>
          `<a class="table-button" href="${h(file.url)}">${h(file.label)}</a>`).join("")}</div></details>`;
    }).join("");
  }

  function ragProvenance(blocks, { includeArchive = true } = {}) {
    const sourceLabels = { archive: "原始封存区间", historical: "历史补算", forward: "当日收盘后实录",
      training_rehearsal: "训练候选历史复验", archived_oof: "归档样本外评分复算",
      reconstructed_history: "后续历史补算", frozen_rehearsal: "原封存历史复验", verified_replay_tail: "逐日核验续接" };
    return arr(blocks).filter((block) => Object.hasOwn(sourceLabels, block?.kind)
      && (includeArchive || block.kind !== "archive") && isoDay.test(block.start) && isoDay.test(block.end))
      .map((block) => `${sourceLabels[block.kind]} ${range(block.start, block.end)}`
        + (block.degraded_sessions ? `（${count(block.degraded_sessions)} 日按规则回退 68/32）` : ""));
  }

  function renderRagModel(model, caption, period, run, archived = false) {
    const subtitle = model.scope_label || `${count(model.scope_count)} 只证券`;
    const training = isTrainingReplay(model);
    const periodLabel = run ? "实际回测区间" : training ? "历史复验区间" : archived ? "封存回测区间" : "可回测区间";
    $("#strategy-model").innerHTML = `<div><strong>${h(expertStrategyLabel(model.label))}</strong><span class="pill">${h(caption)}</span></div>
      <div class="model-summary"><dl class="model-facts">${metricItems([["股票池", subtitle], [periodLabel, period]])}</dl>
      <details class="model-details"><summary>版本与来源</summary><dl class="current-model-identity">
      ${model.package_id ? identityMetric("完整策略版本", model.package_id) : run ? "旧报告仅能核验模型编号" : ""}
      ${identityMetric(training ? "回测版本" : "登记编号", model.model_id)}${identityMetric(run || training ? "回测运行号" : "研究运行号", model.run_id)}
      ${training && model.round_id ? identityMetric("优化轮次", model.round_id) : ""}</dl></details></div>`;
  }

  function rotationReport(archive) {
    const cfg = archive.settings?.rebalance;
    const accounts = archive.rotation_analysis?.accounts;
    if (!cfg || !accounts) return "";
    const rows = Object.entries(accounts).map(([id,entry]) => {
      const five = entry.horizons["5"];
      return [h(id === "watchlist" ? "关注股 · " + rotationLabels[entry.mode] : rotationLabels[entry.mode]),
        entry.cost === "normal" ? "常规" : "双倍", pct(entry.net_return), pct(entry.max_drawdown),
        decimals(entry.sharpe,2), pct(entry.turnover), decimals(entry.fees + entry.slippage,2),
        decimals(entry.mean_holding,1), count(entry.exits)+"/"+count(entry.attempts),
        five.count ? pct(five.positive/five.count) : "—", pct(five.mean)];
    });
    const events = Object.entries(accounts).filter(([,v])=>v.attempts).map(([id,v])=>{
      const label = (id==="watchlist" ? "关注股 · " : "") + rotationLabels[v.mode] +
        (v.cost==="normal" ? " · 常规成本" : " · 双倍成本");
      const format = (value, reason) => [orderLabels[value] || "—", reason && (reasons[reason] || reason)].filter(Boolean).map(h).join(" · ");
      const detail = v.events.map(e => [
        `<button type="button" class="table-button" data-turn-day="${h(e.date)}">${h(e.date)}</button>`,
        h(e.stock), h(e.reason), e.replacement ? h(e.replacement) : "留现金", decimals(e.gap,3),
        h(e.execution_date || "—"), format(e.sale, e.sale_reason), format(e.buy, e.buy_reason),
        decimals(e.fees+e.slippage,2),
        ...[1,3,5,10,20].map(days=>!e.sold ? "—" : e.outcomes[days] === undefined ? "未到期" :
          e.outcomes[days]===null ? "缺价" : pct(e.outcomes[days].excess)),
        pct(e.outcomes[5]?.original),
      ]);
      return `<details class="panel-inset"><summary>${h(label)} · 提前换仓 ${count(v.attempts)} 次</summary>
        ${scrollTable([["观察期"],["已到期有价"],["改善"],["原股上涨"],["缺价"],["未到期"],["平均收益差"]],
          Object.entries(v.horizons).map(([horizon,r])=>[h(horizon)+" 日", count(r.count),count(r.positive),count(r.rebound),
            count(r.missing),count(r.immature),pct(r.mean)]))}
        ${scrollTable([["信号日"],["换出股"],["触发原因"],["拟换入"],["分差"],["委托日"],["卖出"],["买入"],
          ["费用及滑点"],["1 日差"],["3 日差"],["5 日差"],["10 日差"],["20 日差"],["原股 5 日"]],detail)}</details>`;
    }).join("");
    const p = cfg.policy;
    return `<div class="panel-head"><h3>调仓效果对照</h3><span class="pill">${h(rotationLabels[cfg.applied])}</span></div>
      <div class="panel-inset strategy-note">全池按照本次模型评分，期间不跨折追踪。定期周期 ${count(cfg.period)} 日。普通走弱 ${count(p.weak_days)} 日${p.use_severe ? "、严重走弱 "+count(p.severe_days)+" 日" : ""}确认，每日最多提前换 ${count(p.limit)} 只。${cfg.mode === "follow" ? "提交时跟随生效方案。" : "自定义回测。"}
      <p>持仓天数按已清仓的持仓段计算。提前退出为完成数 / 请求数。收益差按成交价至各期末收盘价相减，未换入按现金计，仅统计已完全卖出且有价格的样本。净值另按账本计入实际费用。</p></div>
      ${scrollTable([["调仓方式"],["成本"],["净收益"],["最大回撤"],["年化夏普"],["累计换手"],["费用及滑点"],["平均持仓日"],["提前退出"],["5 日改善率"],["5 日平均差"]],rows)}
      ${events || '<p class="panel-inset strategy-note">本次没有触发提前换仓。</p>'}`;
  }

  function markRotationEvents(archive) {
    const events = arr(archive.rotation_analysis?.accounts?.candidate?.events);
    const line = local.series.find(s=>s.id==="candidate")?.line;
    if (!events.length || !line?.setMarkers) return;
    const dates = [...new Set(events.map(e=>e.date))];
    line.setMarkers(dates.map(time=>({time, color:colors.candidate, shape:"circle", position:"aboveBar", size:.5})));
    const note = document.createElement("p");
    note.className = "panel-inset strategy-note";
    note.setAttribute("role","status");
    note.textContent = "圆点表示全池提前换仓信号。点击日期查看当日原因。";
    stage.after(note);
    note.id = "rotation-chart-note";
    local.chart.subscribeClick(({time})=>{
      const day = chartDate(time);
      const rows = events.filter(e=>e.date===day);
      if (rows.length) note.textContent = day+" · "+rows.map(e=>`${e.stock} ${e.reason} → ${e.replacement||"留现金"}`).join("，");
    });
  }

  ragReport.addEventListener("click",event=>{
    const button = event.target.closest("[data-turn-day]");
    if (button) {
      selectChartDay(button.dataset.turnDay, "candidate");
      performancePanel.scrollIntoView({block:"start"});
    }
  });

  function renderRagReport(archive, source) {
    const report = reportHref(archive.report_url);
    const accounts = replayAccounts(archive.metrics || {}, source);
    const rows = [...accounts, ...(archive.metrics?.benchmark ? ["benchmark"] : [])].map((id) => {
      const account = archive.metrics[id];
      const label = local.series.find((series) => series.id === id)?.label || names[id];
      const checks = arr(archive.folds).map(({ metrics }) => metrics?.[id]?.verification);
      const verification = checks.some(Boolean) ? checks : [account.verification];
      const checksPassed = verification.flatMap((check) => [check?.cash_verified, check?.equity_verified, check?.next_session_verified]);
      const verified = checksPassed.includes(false) ? "未通过" : checksPassed.every((passed) => passed === true) ? "通过" : "—";
      return [h(label), pct(account.net_return), pct(account.max_drawdown),
        decimals(account.fees, 2), decimals(account.slippage, 2), pct(account.turnover),
        pct(account.prior_mean_listed_exposure), verified];
    });
    ragReport.hidden = !rows.length && !report;
    ragReport.innerHTML = `<div class="panel-head"><h2 id="strategy-rag-report-title">回测报告</h2>
      ${report ? `<a class="table-button" href="${h(report)}">查看完整报告</a>` : ""}</div>
      ${rows.length ? scrollTable([
        ["账户"], ["净收益", "numeric"], ["最大回撤", "numeric"], ["费用（元）", "numeric"],
        ["滑点（元）", "numeric"], ["累计换手", "numeric"], ["平均在市敞口", "numeric"], ["现金、权益及次日成交时点校验"],
      ], rows) : ""}${rotationReport(archive)}`;
  }

  function currentRagSettings() {
    const defaults = local.ragConfig?.defaults || {};
    const settings = { model_id: local.ragConfig?.model_id, symbols: [...watchlist.keys()].sort() };
    if (local.ragConfig?.package_id) settings.package_id = local.ragConfig.package_id;
    if (readRotation()) settings.rebalance = readRotation();
    for (const name of ["start", "end", "cost"]) settings[name] = input(name).value;
    for (const name of ["initial_cash", "commission_bps", "slippage_bps"]) {
      settings[name] = Number(input(name).value || defaults[name]);
    }
    return settings;
  }

  function matchesRagSettings(saved) {
    const current = currentRagSettings();
    const equalRotation = (a,b) => {
      if (!b) return false;
      return a.mode===b.mode && a.compare===b.compare && a.stress===b.stress &&
        (a.mode==="follow" ? a.version===b.version :
          a.period===b.period && Object.entries(a.policy).every(([k,v])=>v===b.policy?.[k]));
    };
    return saved && Object.entries(current).every(([name, value]) => name === "symbols"
      ? JSON.stringify([...arr(saved.symbols)].sort()) === JSON.stringify(value)
      : name === "rebalance" ? equalRotation(value, saved.rebalance)
      : saved[name] === value);
  }

  function renderReportBinding() {
    const shown = local.displayedRag;
    const node = $("#strategy-report-binding");
    node.hidden = !shown || !local.ragConfig?.runnable;
    if (node.hidden) return;
    const matches = shown.kind === "configured_rag" && matchesRagSettings(shown.settings);
    node.dataset.state = matches ? "ready" : "attention";
    node.textContent = matches ? "当前配置的已完成回测"
      : `当前配置尚未运行。下方展示 ${shown.start} 至 ${shown.end} 的${shown.kind === "configured_rag" ? "已完成回测" : "封存报告"}。`;
  }

  function ragFocus(archive, pinned) {
    const route = pinned ? backtestRoute() : new URLSearchParams();
    const account = route.get("account") ?? "candidate";
    const date = route.get("date") ?? "";
    if (["account", "date", "cost"].some((key) => route.getAll(key).length > 1)
        || route.has("cost") && route.get("cost") !== archive.cost) {
      throw new RangeError("回测链接参数重复或成本与账本不一致。");
    }
    if (!replayAccounts(archive.metrics || {}, true).includes(account)) {
      throw new RangeError("该回测不含链接指定的账户。");
    }
    const series = arr(archive.performance?.series).find(({ id }) => id === account);
    if (route.has("date") && (!isoDay.test(date) || !arr(series?.points).some((point) => point.date === date))) {
      throw new RangeError("该账户在指定日期没有账本记录。");
    }
    return { account, date };
  }

  function renderProductionArchive(archive, pinned) {
    const focus = ragFocus(archive, pinned);
    const configured = archive.kind === "configured_rag";
    local.displayedRag = archive;
    renderReportBinding();
    const training = isTrainingReplay(archive);
    const period = range(archive.start, archive.end);
    const costs = archive.cost === "double" ? "双倍成本" : "常规成本";
    const publication = training ? (pinned ? "固定优化候选" : "研究最优候选")
      : configured ? "该次回测绑定" : archive.status === "approved"
        ? (pinned ? "已发布的历史版本" : local.selection === "production" ? (window.RoundWinner?.enabled ? window.RoundWinner.title : "当前生产模型") : "研究最优版本") : "历史版本";
    const account = archive.metrics?.candidate || {};
    const baseline = archive.metrics?.baseline || {};
    const netGain = num(account.net_return) - num(baseline.net_return);
    if (pinned && configured || !local.ragConfig?.runnable) {
      renderRagModel(archive, publication, period, configured, !configured);
    }
    if (training) {
      archiveNote.textContent = pinned ? "查看此训练候选的历史复验账本。"
        : "全量 RAG 使用冻结专家来源，自动优化融合与组合参数。";
    } else {
      archiveNote.textContent = configured ? "可打开同版本的原始封存账本。"
        : `${pinned ? "当前查看固定版本。" : "自动跟随最新发布。"}按封存区间和股票池查看历史账本。`;
    }
    archiveCost.closest("label").hidden = configured || Boolean(local.ragConfig?.runnable);
    archivePin.hidden = pinned && !configured;
    archivePin.textContent = "查看原始封存报告";
    archivePin.href = `#backtest?${new URLSearchParams({ rag_model: archive.model_id, cost: archive.cost })}`;

    const benchmark = arr(archive.performance?.series).find(({ id }) => id === "benchmark")?.points?.at(-1);
    $("#strategy-equity-summary").innerHTML = metricItems([
      [archive.label + " 净收益", pct(account.net_return)], ["同池基线净收益", pct(baseline.net_return)],
      ["净收益差", Number.isFinite(netGain) ? `${decimals(netGain * 100, 2)} 个百分点` : "—"],
      ["策略最大回撤", pct(account.max_drawdown)], ["基线最大回撤", pct(baseline.max_drawdown)],
      ["沪深 300", pct(benchmark?.cumulative_return)], ["成本档位", costs],
      ...(archive.metrics?.watchlist ? [["关注股净收益", pct(archive.metrics.watchlist.net_return)],
        ["关注股最大回撤", pct(archive.metrics.watchlist.max_drawdown)]] : []),
    ]);
    $("#strategy-result-state").textContent = training ? (configured ? "候选回测" : "历史复验")
      : configured ? "本次回测" : "封存回测";
    const segments = ragProvenance(archive.segments);
    const provenance = configured && archive.continuity === "continuous" ? ragProvenance(archive.provenance) : [];
    $("#strategy-archive-context").textContent = [
      `${period} · ${count(archive.sessions)} 个交易日`,
      focus.date && `账本定位至${names[focus.account]} ${focus.date}，持仓按期末展示`,
      archive.continuity === "continuous" && "连续账户",
      ...new Set([...segments, ...provenance]),
    ].filter(Boolean).join(" · ");
    $("#strategy-equity-diagnosis").replaceChildren();
    performancePanel.hidden = false;
    chartNode.setAttribute("aria-label", `${training ? "训练候选" : "发布模型"}、同池基线与沪深 300 净值对照图`);
    renderChart(archive.performance);
    markRotationEvents(archive);
    if (focus.date) selectChartDay(focus.date, focus.account);
    const source = { configured, focus, run_id: archive.run_id, model_id: archive.model_id, cost: archive.cost,
      start: archive.start, end: archive.end };
    const accounts = archive.metrics || {};
    renderRagReport(archive, source);
    showLedger(source, accounts);
    showHoldings(archive.run_id, accounts, source);
    showActivity(archive.run_id, accounts, source);
    const files = archiveDownloads([...arr(archive.downloads), ...arr(archive.rotation_analysis?.downloads)], archive.folds);
    result.innerHTML = files ? `<section class="panel" aria-labelledby="strategy-archive-files-title">
      <div class="panel-head"><h2 id="strategy-archive-files-title">下载账本</h2></div>${files}</section>` : "";
    publishMarketSelection(focus.account, true);
  }

  async function openProductionArchive(modelId, cost, pinned, request) {
    const key = `${modelId}/${cost}/${pinned}/${pinned ? location.hash : ""}`;
    archiveCost.value = cost;
    if (local.archiveKey === key) { archiveCost.disabled = false; return; }
    archiveNote.textContent = "正在读取封存的回测账本…";
    archiveCost.disabled = true;
    try {
      const params = new URLSearchParams({ model_id: modelId, cost });
      const archive = await api(`/api/expert/backtest-archive?${params}`);
      if (request !== local.request || page.hidden) return;
      if (archive.model_id !== modelId || archive.cost !== cost || archive.kind !== "archived_rag") {
        throw new Error("回测归档与所选版本或成本档位不一致。");
      }
      renderProductionArchive(archive, pinned);
      local.archiveKey = key;
    } finally {
      if (request === local.request) archiveCost.disabled = false;
    }
  }

  async function readRagJob(run) {
    if (!runKey.test(run)) throw new Error("RAG 回测编号无效。");
    // The close workflow writes a verified result without submitting an interactive job.
    if (!run.includes("-close-ledger-")) {
      try {
        const job = await api(`/api/expert/jobs/${encodeURIComponent(run)}`);
        if (job.kind !== "rag-replay" || job.run_id !== run || !archiveModelKey.test(job.model_id || "")) {
          throw new Error("任务与 RAG 回测版本不一致。");
        }
        return { job };
      } catch (error) {
        if (error.status !== 404 || error.code !== "unknown_job") throw error;
      }
    }
    const report = await api(`/api/expert/backtest-runs/${encodeURIComponent(run)}`);
    const settings = report.settings;
    if (report.kind !== "configured_rag" || report.run_id !== run || !archiveModelKey.test(report.model_id || "")
        || settings?.model_id !== report.model_id || settings.package_id !== report.package_id
        || report.package_id != null && !modelVersionKey.test(report.package_id)
        || !["normal", "double"].includes(report.cost) || settings.cost !== report.cost
        || settings.start !== (report.requested_start || report.start) || settings.end !== (report.requested_end || report.end)) {
      throw new Error("已归档账本与回测版本或配置不一致。");
    }
    return { report };
  }

  async function openRagResult(job, request) {
    const result = local.ragResult === job.run_id && local.displayedRag
      || await api(`/api/expert/backtest-runs/${encodeURIComponent(job.run_id)}`);
    if (request !== local.request || page.hidden) return;
    if (result.kind !== "configured_rag" || result.model_id !== job.model_id || result.run_id !== job.run_id
        || result.package_id !== job.settings?.package_id) {
      throw new RangeError("回测账本与本次运行绑定的生产模型不一致。");
    }
    bindRagForm(local.ragConfig, job.run_id, result.settings);
    renderProductionArchive(result, true);
    local.ragResult = job.run_id;
    feedback.textContent = result.package_id ? "已用本次配置完成回测。" : "旧报告仅核验模型编号，未记录完整策略包。";
  }

  async function openRagView({ modelId, packageId, revision, cost, pinned, job, report, request }) {
    archiveView(true);
    const preset = rotationRoute();
    const key = report?.run_id || job?.run_id || `${pinned ? "archive" : "active"}/${modelId}/${packageId || ""}/${revision || ""}` +
      (preset ? "/"+JSON.stringify(preset) : "");
    const changed = local.ragFormKey !== key;
    const draft = pinned && !job && !report && packageId && packageId === local.ragConfig?.package_id
      && local.ragConfig?.model_id === modelId && local.ragConfig.runnable ? currentRagSettings() : null;
    if (changed) {
      if (local.ragFormKey) clearPortfolioResult();
      local.archiveKey = "";
      local.ragResult = "";
      local.ragDirty = false;
      local.ragConfig = null;
      local.job = null;
      form.hidden = true;
      archiveSetup.open = pinned && !job && !packageId;
      $("#strategy-model").textContent = "正在核对 RAG 版本和回测区间…";
    }
    if (report) {
      local.ragFormKey = key;
      local.job = null;
      archiveSetup.open = false;
      renderProgress(null);
      renderProductionArchive(report, true);
      local.ragResult = report.run_id;
      controls();
      feedback.textContent = report.package_id ? "已核验归档回测账本。" : "旧报告仅核验模型编号，未记录完整策略包。";
      return;
    }
    if (!pinned || ((job || packageId || preset) && changed)) {
      const previous = local.ragConfig;
      const query = new URLSearchParams({ model_id: modelId });
      if (packageId) query.set("package_id", packageId);
      const config = await api(`/api/expert/backtest-config?${query}`);
      if (request !== local.request || page.hidden) return;
      if (config.model_id !== modelId) throw new Error("回测配置与所选版本不一致。");
      if (packageId) config.package_id = packageId;
      if (revision) config.lifecycle_revision = revision;
      cost ||= config.default_cost || config.defaults?.cost || "normal";
      bindRagForm(config, key, job?.settings || draft, cost);
      bindSelectionPin(config);
      if (!config.runnable) archiveSetup.open = true;
      if (previous !== local.ragConfig) {
        const publication = job ? "该次回测绑定" : pinned ? "已固定策略包" : local.selection === "production" ? (window.RoundWinner?.enabled ? window.RoundWinner.title : "当前生产模型")
          : isTrainingReplay(config) ? "研究最优候选" : "研究最优版本";
        renderRagModel(config, publication, range(config.start, config.end), false);
      }
    } else if (changed) local.ragFormKey = key;
    local.job = job;
    renderProgress(job);
    controls();
    if (job) {
      archiveSetup.open = false;
      archiveCost.closest("label").hidden = true;
      archiveNote.textContent = "本次使用表单中的日期和费用口径。";
      await poll(request);
    } else {
      const latest = !pinned && arr(local.ragConfig?.latest_results).find((entry) => matchesRagSettings(entry.settings));
      if (latest) {
        if (local.ragResult !== latest.run_id) {
          const report = await api(`/api/expert/backtest-runs/${encodeURIComponent(latest.run_id)}`);
          if (request !== local.request || page.hidden) return;
          if (report.model_id !== modelId || report.run_id !== latest.run_id || !matchesRagSettings(report.settings)) {
            throw new Error("最近回测与当前配置不一致。");
          }
          local.archiveKey = "";
          renderProductionArchive(report, false);
          local.ragResult = latest.run_id;
        }
      } else {
        local.ragResult = "";
        await openProductionArchive(modelId, cost || "normal", pinned, request);
      }
    }
  }

  function scheduleProductionRefresh() {
    clearTimeout(local.productionTimer);
    if (followsProduction(backtestRoute()) && !page.hidden && !document.hidden) {
      local.productionTimer = setTimeout(refreshProduction, 30000);
    }
  }

  function refreshProduction() {
    if (followsProduction(backtestRoute()) && !page.hidden && !document.hidden && !local.pending && !local.importing) {
      return show({ quiet: true });
    }
    scheduleProductionRefresh();
  }

  archiveCost.addEventListener("change", () => {
    const route = backtestRoute();
    route.set("cost", archiveCost.value);
    history.replaceState(null, "", `#backtest?${route}`);
    show({ quiet: true });
  });

  modelSelection.addEventListener("change", () => {
    if (modelSelection.value === "pinned" && !selectionPin.hidden) {
      location.hash = selectionPin.hash;
      return;
    }
    if (!["production", "research_best"].includes(modelSelection.value)) return;
    const route = new URLSearchParams({selection: modelSelection.value});
    const cost = input("cost").value;
    if (["normal", "double"].includes(cost)) route.set("cost", cost);
    location.hash = `#backtest?${route}`;
  });

  input("cost").addEventListener("change", () => {
    if (!local.ragConfig?.runnable || !followsProduction(backtestRoute())) return;
    const route = backtestRoute();
    route.set("cost", input("cost").value);
    history.replaceState(null, "", `#backtest?${route}`);
    show({ quiet: true });
  });

  currentLink.addEventListener("click", (event) => {
    if (location.hash.split("?")[0] !== "#backtest" || !followsProduction(backtestRoute())) return;
    event.preventDefault();
    local.ragDirty = false;
    show();
  });

  async function poll(request, delay = 0, archived = null) {
    clearTimeout(local.timer);
    const job = local.job;
    if (page.hidden || !job || !/^\/api\/expert\/jobs\/[a-z0-9_.-]+$/i.test(job.status_url)) return;
    if (delay) { local.timer = setTimeout(() => poll(request), delay); return; }
    try {
      const snapshot = active(job) ? await api(job.status_url) : job;
      if (request !== local.request || page.hidden) return;
      local.job = snapshot;
      local.pollFailures = 0;
      viewStatus.hidden = true;
      if (snapshot.kind === "replay") writeStorage("sessionStorage", jobKey, snapshot);
      renderProgress(snapshot);
      feedback.textContent = snapshot.message || "正在回放模拟账户…";
      if (active(snapshot)) poll(request, 1200);
      else if (snapshot.status === "completed") {
        if (snapshot.kind === "rag-replay") await openRagResult(snapshot, request);
        else await openResult(snapshot.run_id, request, archived);
      }
    } catch (error) {
      if (request === local.request && !page.hidden) {
        if (error instanceof RangeError) {
          clearPortfolioResult();
          showError(error);
        } else if (active(local.job) || local.job?.status === "completed") {
          viewStatus.hidden = false;
          viewStatus.className = "notification warning";
          viewStatus.textContent = error.message;
          local.pollFailures += 1;
          feedback.textContent = "连接中断，正在自动恢复任务状态…";
          poll(request, Math.min(15000, 1200 * 2 ** Math.min(local.pollFailures, 4)), archived);
        } else showError(error);
      }
    } finally { if (request === local.request) controls(); }
  }

  async function show({ quiet = false } = {}) {
    clearTimeout(local.timer);
    clearTimeout(local.productionTimer);
    const request = ++local.request;
    const route = backtestRoute();
    if (page.hidden || !adaptiveRoute(route)) window.AdaptiveReplay?.closeBacktest();
    if (page.hidden) return;
    if (adaptiveRoute(route)) {
      clearTimeout(local.dateTimer);
      ++local.dateRequest;
      submit.disabled = true;
      return window.AdaptiveReplay.backtest(route);
    }
    viewStatus.hidden = true;
    const automatic = followsProduction(route);
    const pinnedRag = route.get("rag_model");
    const ragRun = route.get("rag_run");
    const requestedPackage = route.get("package_id");
    currentLink.hidden = automatic;
    currentLink.textContent = "返回默认回测";
    modelContextNote.hidden = true;
    let production = null;
    try {
      syncSelection(route, automatic);
      if (route.getAll("package_id").length > 1 || requestedPackage !== null &&
          (!modelVersionKey.test(requestedPackage) || !(pinnedRag || ragRun || route.has("run") ||
            route.has("source_run") && route.has("model_version")))) {
        throw new Error("请使用带有完整版本编号的固定回测链接。");
      }
      const legacyVersion = ["run", "source_run", "model_version", "strategy"].some((field) => route.has(field));
      if (route.getAll("rag_model").length > 1 || route.getAll("rag_run").length > 1
        || (pinnedRag !== null && (!archiveModelKey.test(pinnedRag) || ragRun !== null || legacyVersion))
        || (ragRun !== null && (!runKey.test(ragRun) || legacyVersion))) {
        throw new Error("RAG 回测链接的模型版本无效。");
      }
      const modelUrl = !automatic || local.selection === "production"
        ? "/api/expert/backtest-model?selection=production" : "/api/expert/backtest-model";
      production = await api(modelUrl).catch((error) => { if (automatic) throw error; return null; });
      if (request !== local.request || page.hidden) return;
      if (production?.label && !automatic) currentLink.textContent = `返回默认回测 · ${production.label}`;
      if (automatic && isTrainingReplay(production)) {
        const confirmation = { waiting: "独立确认尚未开始。", collecting: "正在收集独立确认。", blocked: "独立确认遇到数据缺口。",
          completed: "本轮独立确认已结束。" };
        const promotion = typeof production.promotion_enabled === "boolean"
          ? production.promotion_enabled ? "自动晋升已开启。" : "自动晋升已关闭。" : "";
        modelContextNote.textContent = window.RoundWinner?.enabled ? "采用提交时已发布的版本，观察期表现仅供复盘。" : promotion + (confirmation[production.confirmation_status] || "");
        modelContextNote.dataset.state = !window.RoundWinner?.enabled && production.confirmation_status === "blocked" ? "attention" : "ready";
        modelContextNote.hidden = !modelContextNote.textContent;
      }
      if (automatic && quiet && local.ragDirty && (local.ragConfig?.model_id !== production?.model_id
          || local.ragConfig?.package_id !== production?.package_id
          || local.ragConfig?.lifecycle_revision !== production?.lifecycle_revision)) {
        currentLink.hidden = false;
        currentLink.textContent = `载入当前默认策略 · ${production?.label || "查看"}`;
        modelContextNote.hidden = false;
        modelContextNote.textContent = "默认回测版本已更新。当前表单保留已编辑的回测配置。";
        return;
      }
      if (ragRun || pinnedRag || automatic && production?.kind === "archived_rag") {
        const { job, report } = ragRun ? await readRagJob(ragRun) : {};
        if (request !== local.request || page.hidden) return;
        const binding = job || report;
        const modelId = binding?.model_id || pinnedRag || production.model_id;
        if (!archiveModelKey.test(modelId || "")) throw new Error("RAG 策略版本编号无效。");
        local.model = null;
        const requestedCost = route.get("cost");
        const cost = ["double", "normal"].includes(requestedCost) ? requestedCost
          : automatic ? production?.default_cost : "";
        if (binding && requestedPackage && requestedPackage !== binding.settings?.package_id) {
          throw new Error("回测运行记录和链接的完整策略版本不一致。");
        }
        await openRagView({ modelId, packageId: automatic ? production.package_id : binding?.settings?.package_id || requestedPackage,
          revision: automatic ? production.lifecycle_revision : null, cost,
          pinned: Boolean(pinnedRag || binding), job, report, request });
        return;
      }
      if (automatic && production?.kind !== "expert") throw new Error("生产回测模型无法核验。");
      if (quiet && !local.ragView && production && local.model?.model_id === production.model_id
          && local.model?.model_version === production.model_version
          && local.model?.package_id === production.package_id
          && local.model?.lifecycle_revision === production.lifecycle_revision) {
        if (local.selection === "production") {
          await refreshOverview();
          if (request === local.request && !page.hidden && !local.pending && !active(local.job)) checkDates();
        }
        return;
      }
    } catch (error) {
      if (request !== local.request || page.hidden) return;
      if (local.archiveKey && !archiveSetup.hidden && quiet) {
        archiveCost.value = local.archiveKey.split("/")[1];
        archiveNote.textContent = `最新回测读取失败。页面保留上次核验的归档。${error.message}`;
      } else {
        clearPortfolioResult();
        local.archiveKey = "";
        showError(error);
      }
      return;
    } finally {
      if (request === local.request) scheduleProductionRefresh();
    }

    archiveView(false);
    if (local.job?.kind === "rag-replay") local.job = null;
    const selectedRun = currentRun();
    if (selectedRun && (selectedRun !== local.rendered || local.portfolioRun !== local.rendered)) {
      clearPortfolioResult();
      viewStatus.hidden = false;
      viewStatus.className = "notification";
      viewStatus.textContent = "正在读取回测归档…";
    }
    local.model = null;
    local.pinned = false;
    $("#strategy-model").textContent = "正在核对研究与模型版本…";
    controls();
    try {
      if (!local.job) local.job = readStorage("sessionStorage", jobKey, null);
      if (!currentRun() && !route.has("source_run") && !route.has("model_version") && local.job?.run_id && active(local.job)) {
        replaceRun(local.job);
      }
      if (!currentRun()) local.job = null;
      const { context, report, selected, job, fallbackArchive } = await resolveContext();
      const recordedPackage = report?.source?.package_id || job?.replay_source?.package_id;
      if (requestedPackage && recordedPackage && requestedPackage !== recordedPackage) {
        throw new Error("回测运行记录与完整策略版本不一致。");
      }
      const sourceRun = context.get("source_run") || "";
      const [model] = await Promise.all([
        (automatic && !selected ? Promise.resolve(production) : readLinkedModel(context, { refresh: true })).catch((error) => {
          if (!report) throw error;
          return { status: "unavailable", reason: error.message };
        }),
        refreshOverview(),
      ]);
      if (request !== local.request || page.hidden) return;
      if (selected && (job || local.job?.run_id === selected)) {
        local.job = job;
        writeStorage("sessionStorage", jobKey, job);
      }
      const differentFallback = fallbackArchive && (model.source_run_id !== fallbackArchive.source_run_id
        || (model.model_version || "") !== (fallbackArchive.model_version || ""));
      local.model = !model.model_id && !differentFallback && report?.source?.source_run_id === model.source_run_id && report.source.model_id
        ? { ...model, model_id: report.source.model_id }
        : model;
      local.pinned = Boolean(sourceRun && model.source_run_id === sourceRun);
      if (!automatic && (recordedPackage || requestedPackage)) {
        local.model = { ...local.model, package_id: recordedPackage || requestedPackage };
      }
      renderCurrentModel($("#strategy-model"), local.model);
      if(!selected){
        const id=local.selection+"/"+(local.model.package_id||local.model.model_version||local.model.source_run_id||"");
        if(draftKey!=="khquant.strategy.draft.v1/expert/"+id){
          if(local.rendered)clearPortfolioResult();
          expertDraft(id,defaultFields);
        }
      }
      bindSelectionPin(local.model);
      if (selected) {
        modelContextNote.hidden = false;
        modelContextNote.textContent = `该次回测绑定 ${local.model.label || "其归档模型"}。` +
          (production?.label ? ` 默认回测版本为 ${production.label}。` : "");
      }
      submit.textContent = selected ? "按该版本运行回测" : "运行回测";
      const latestMarketDay = state.overview?.data?.latest_date || "";
      const dateNote = $("#strategy-date-note");
      if (dateNote) {
        const archiveNote = differentFallback && model.run_id
          ? " 当前表单按现行策略运行。已展示的图表和账本仍对应原回测。"
          : "";
        dateNote.textContent = `行情最新 ${latestMarketDay || "读取失败"}。模型冻结截至 ${model.as_of || "未知"}。${archiveNote}`;
      }
      if (!local.initialized && (isoDay.test(model.as_of) || isoDay.test(latestMarketDay))) {
        input("start").value = model.analysis_start || (model.as_of < "2025-03-03" ? model.as_of : "2025-03-03");
        input("end").value = model.status === "production_fallback" && isoDay.test(latestMarketDay) ? latestMarketDay : model.as_of;
        local.initialized = Boolean(isoDay.test(input("start").value) && isoDay.test(input("end").value));
      }
      productionDates(null);
      checkDates();
      if (local.job && (!selected || selected === local.job.run_id)) {
        viewStatus.hidden = true;
        if (active(local.job)) setup.open = true;
        renderProgress(local.job);
        await poll(request, 0, report);
      } else {
        renderProgress(null);
        if (selected) await openResult(selected, request, report);
        else {
          if (automatic && local.model.run_id && local.model.status !== "unavailable") publishMarketSelection("full_pool", true);
          setup.open = true;
          feedback.textContent = local.model.run_id ? "正在核对回测日期…" : (local.model.reason || "当前策略模型待发布。");
        }
      }
    } catch (error) { if (request === local.request) showError(error); }
    finally { if (request === local.request) controls(); }
  }

  result.addEventListener("click", async (event) => {
    if (adaptiveRoute()) return;
    const button = event.target.closest("[data-candidate-generate]");
    if (!button || local.candidatePending || button.disabled) return;
    const backtest = button.dataset.candidateGenerate;
    if (!runKey.test(backtest)) return;
    const request = local.request;
    local.candidatePending = true;
    button.disabled = true;
    button.textContent = "正在生成预申报…";
    try {
      const submitted = await api("/api/expert/candidates", requestOptions({ backtest_run_id: backtest }));
      if (request !== local.request || page.hidden) return;
      local.job = submitted;
      writeStorage("sessionStorage", jobKey, submitted);
      clearPortfolioResult();
      replaceRun(submitted, true);
      await poll(request);
    } catch (error) {
      if (request === local.request) feedback.textContent = error.message;
      button.disabled = false;
    } finally {
      local.candidatePending = false;
      button.textContent = "生成研究观察名单";
    }
  });

  function onConfigEdit(event) {
    if (event.target.closest("#strategy-rotation")) updateRotationNote();
    if(event.target===search || event.target===bulk){
      if(event.target===bulk)saveDraft();
      return;
    }
    if (event.target.name === "end" && !local.synchronizing) local.manualEnd = true;
    markDirty();
    if (event.target.name === "start" || event.target.name === "end") {
      rememberRagDate(event.target.name);
      checkDates();
    }
  }
  form.addEventListener("input", onConfigEdit);
  form.addEventListener("change", onConfigEdit);
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (adaptiveRoute() || submit.disabled || !form.reportValidity()) return;
    if (local.ragConfig && !watchlist.size && excludedRag.length) {
      feedback.textContent = "名单全部在固定池外，未提交全池回测。请补充池内股票或主动清空名单。";
      return;
    }
    const data = new FormData(form);
    const body = Object.fromEntries(["start", "end", "cost", "initial_cash", "commission_bps", "slippage_bps"].map((name) => [name, data.get(name)]).filter(([, value]) => value !== ""));
    if (body.end < body.start) { feedback.textContent = "结束日期应在开始日期当天或之后。"; return; }
    if (Object.hasOwn(body, "initial_cash")) {
      body.initial_cash = Number(body.initial_cash);
      if (!(body.initial_cash > 0)) { feedback.textContent = "初始资金必须大于 0。"; return; }
    }
    body.symbols = [...watchlist.keys()];
    const rag = local.ragConfig;
    if (rag) {
      body.model_id = rag.model_id;
      if (readRotation()) body.rebalance = readRotation();
      if (rag.package_id) {
        body.package_id = rag.package_id;
        if (rag.lifecycle_revision && ["research_best", "production"].includes(local.selection)) {
          body.selection = local.selection;
          body.lifecycle_revision = rag.lifecycle_revision;
        }
      }
    } else {
      body.sector_provider = data.get("sector_provider") || "ths_fuyao";
      if ($("#strategy-static-name-filter").checked) body.static_name_filter = "archive_non_st_v1";
      if (local.model.status !== "production_fallback" && (!local.model.source_run_id || !modelVersionKey.test(local.model.model_version || ""))) {
        feedback.textContent = "完整统一模型版本不可核验，已阻止新回测提交。";
        return;
      }
      modelContext(body);
      if ($("#strategy-supertrend").checked) body.supertrend_filter = true;
    }
    local.pending = true;
    controls();
    renderProgress({ kind: rag ? "rag-replay" : "replay", status: "queued" });
    const request = local.request;
    feedback.textContent = "正在锁定当前模型、股票池和回测设置…";
    try {
      const endpoint = rag ? "/api/expert/backtest-runs" : "/api/expert/portfolio-replays";
      const submitted = await api(endpoint, requestOptions(body));
      if (rag) {
        if (submitted.kind !== "rag-replay" || submitted.model_id !== rag.model_id || !runKey.test(submitted.run_id)
            || submitted.settings?.package_id !== rag.package_id) {
          throw new Error("提交结果与回测配置绑定的版本不一致。");
        }
        if (request === local.request && !page.hidden) {
          local.pending = false;
          local.ragDirty = false;
          clearDirty();
          history.pushState(null, "", `#backtest?${new URLSearchParams({ rag_run: submitted.run_id })}`);
          await show();
        }
        return;
      }
      local.job = submitted;
      writeStorage("sessionStorage", jobKey, submitted);
      if (request === local.request && !page.hidden) {
        if (local.rendered && local.rendered !== submitted.run_id) {
          clearPortfolioResult();
          placeholder.textContent = "等待新的回测结果。";
        }
        replaceRun(submitted);
        await poll(request);
      }
    } catch (error) { if (request === local.request) feedback.textContent = error.message; }
    finally { local.pending = false; renderProgress(local.job); controls(); }
  });

  updateWatchlist();
  window.addEventListener("khquant:policy", () => {
    if (page.hidden || !followsProduction(backtestRoute())) return;
    if (local.selection !== "production" || backtestRoute().has("selection")) return show();
    describeSelection();
  });
  window.addEventListener("hashchange", show);
  window.addEventListener("focus", refreshProduction);
  document.addEventListener("visibilitychange", refreshProduction);
  $("#refresh").addEventListener("click", show);
  show();
})();
