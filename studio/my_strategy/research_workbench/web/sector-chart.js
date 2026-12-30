"use strict";

(() => {
  function createSectorView(options) {
    const root = options?.root;
    if (!root) return null;
    const statusNode = options.statusNode;
    const dateInput = options.dateInput;
    const sortInput = options.sortInput;
    const themeButton = options.themeButton;
    const summaryNode = options.summaryNode;
    const marketSummaryNode = options.marketSummary?.root || null;
    const marketSummaryContent = options.marketSummary?.content || null;
    const marketSummaryDate = options.marketSummary?.date || null;
    const overviewNode = options.overviewNode;
    const detailNode = options.detailNode;
    const downloadsNode = options.downloadsNode;
    const sourceNote = options.sourceNote || null;
    const searchInput = options.searchInput || null;
    const compactMarket = options.compactMarket === true;
    const instanceId = String(root.id || "sector-view").replace(/[^a-z0-9_-]/gi, "-");
    const dateOptionsId = `${instanceId}-date-options`;
    if (!statusNode || !dateInput || !sortInput || !themeButton || !summaryNode || !overviewNode || !detailNode || !downloadsNode) {
      throw new Error("行业视图缺少必要的页面节点。");
    }
    const viewControl = document.createElement("label");
    viewControl.className = "field sector-view-choice";
    viewControl.hidden = true;
    const viewInput = document.createElement("select");
    viewControl.append(compactMarket ? "行业口径" : "行业视图", viewInput);
    if (options.viewControlHost) options.viewControlHost.append(viewControl);
    else summaryNode.before(viewControl);
    const marketLink = options.marketLink ? document.createElement("a") : null;
    if (marketLink) {
      marketLink.className = "button button-quiet";
      marketLink.id = "sector-market-link";
      marketLink.textContent = "查看对应市场";
      root.querySelector(".sector-controls").append(marketLink);
    }
  const palettes = {
    light: { teal: "#1baf7a", amber: "#eb6834", slate: "#2a78d6", danger: "#e34948", muted: "#898781" },
    dark: { teal: "#199e70", amber: "#d95926", slate: "#3987e5", danger: "#e66767", muted: "#898781" },
  };
  const colors = { ...palettes.light };
  const isoDay = /^\d{4}-\d{2}-\d{2}$/;
  const themeKey = "khquant.strategy.sector-theme.v1";
  const downloadNames = {
    sector_daily: "板块日表",
    selection_candidates: "股票候选明细",
    sector_candidates: "行业候选汇总",
    report: "板块共振报告",
    chart_csv: "行业归档源 CSV（完整区间）",
  };
  const selectionReasons = {
    NOT_REBALANCE_DAY: "当日未到调仓日，Top-N 候选和新增目标均为 0。原有持仓见回测账本。",
    END_OF_EVALUATION: "所选回测区间已到期末。下一开盘计划见「回测期末操作」。",
    NO_SESSION_ROWS: "当日没有可用会话行。",
    NO_POINT_IN_TIME_MEMBERSHIP: "此日期没有该行业的点时成分快照，行业候选数不可拆分；实际候选保留在未分类桶。",
    NO_CANDIDATE_EVIDENCE: "该日缺少封存候选账本。",
    NO_CANDIDATE_ROWS: "该日无该行业的逐股记录。",
    NO_FINITE_SCORES: "当日没有有限分数。",
    NO_ELIGIBLE_ROWS: "当日没有符合基础条件的股票行。",
    NO_QUALIFIED_CANDIDATES: "没有满足当前选择模式的合格候选。",
    DEFENSIVE_CASH: "防守暴露为 0，账户保持现金。",
    NO_TARGET_WEIGHTS: "现金、集中度和持仓约束后没有正目标权重。",
    NO_ORDER_INTENTS: "目标与当前持仓相比没有需要下单的差异。",
  };
  const resonanceReasons = {
    MISSING_PRICE: "缺行业行情",
    MISSING_PRICE_WARMUP: "均线历史不足",
    MISSING_RELATIVE_STRENGTH: "缺相对强度证据",
    MISSING_BREADTH: "缺行业宽度证据",
    MISSING_ACTIVITY: "缺活跃度证据",
  };
  const local = {
    run: "",
    generation: 0,
    detailRequest: 0,
    controllers: new Set(),
    overview: null,
    endOverview: null,
    report: null,
    dates: [],
    date: "",
    view: "",
    sort: "trend",
    selected: "",
    chartPayload: null,
    chartRows: [],
    chartRange: "all",
    chartContext: null,
    evidenceWindows: new Map(),
    charts: [],
    chartObserver: null,
    readoutDay: "",
    keyboardReadout: false,
    syncing: false,
    syncingRange: false,
    theme: readTheme(),
  };

  function readTheme() {
    if (document.documentElement.dataset.theme === "dark") return "dark";
    try {
      const saved = JSON.parse(window.localStorage.getItem(themeKey));
      return saved === "dark" ? "dark" : "light";
    } catch { return "light"; }
  }

  function finite(value) { return Number.isFinite(num(value)); }
  function positive(value) { return finite(value) && num(value) > 0; }
  function nonNegative(value) { return finite(value) && num(value) >= 0; }
  function flag(value) {
    if (value === true || value === 1) return true;
    return typeof value === "string" && ["1", "true", "yes", "y"].includes(value.trim().toLowerCase());
  }

  function rawIndustry(row) {
    const value = row?.industry === null || row?.industry === undefined ? "" : String(row.industry).trim();
    return value || "unknown";
  }

  function unknownIndustry(row) {
    return ["", "unknown", "__unknown__", "unclassified", "none", "null", "n/a", "na", "未知", "未分类"]
      .includes(String(row?.industry ?? "").trim().toLowerCase());
  }

  function industryLabel(row) {
    if (unknownIndustry(row)) return "未分类";
    const name = String(row?.industry_name || "").trim();
    const code = rawIndustry(row);
    return name || code;
  }

  function nativeThs() { return (local.chartPayload || local.overview)?.provider === "ths_fuyao"; }

  function viewId(value) {
    return typeof value === "string" && /^[a-z][a-z0-9_]{0,31}$/.test(value) ? value : "";
  }

  function sectorParams(values = {}) {
    const params = new URLSearchParams({ account: "full_pool", ...values });
    if (local.view) params.set("view", local.view);
    return params;
  }

  function renderViewOptions(payload) {
    const views = arr(payload.available_views).filter((view) => viewId(view?.id) && typeof view.label === "string");
    viewControl.hidden = views.length < (compactMarket ? 1 : 2) || !views.some((view) => view.id === payload.view);
    if (viewControl.hidden) return;
    viewInput.replaceChildren(...views.map((view) => option(view.id, view.label)));
    viewInput.value = payload.view;
    viewInput.disabled = views.length < 2;
  }

  function updateMarketLink() {
    if (!marketLink) return;
    const params = new URLSearchParams({ run: local.run });
    for (const [key, value] of [["date", local.date], ["industry", local.selected], ["view", local.view]]) {
      if (value) params.set(key, value);
    }
    marketLink.href = `#market?${params}`;
  }

  function metricReason(value, fallback) {
    return value && (selectionReasons[value] || (!/^[A-Z_]+$/.test(value) && value)) || fallback;
  }

  function coverageText(payload, key, label, fallback) {
    const coverage = payload.coverage?.[key];
    if (!coverage) return "";
    const start = isoDay.test(coverage.start) ? coverage.start : coverage.end;
    const range = isoDay.test(coverage.end)
      ? `${start === coverage.end ? coverage.end : `${start} 至 ${coverage.end}`}（${count(coverage.sessions)} 日）`
      : metricReason(coverage.reason, fallback);
    return `${label} ${range}`;
  }

  function marketDateAction(day, label) {
    return local.dates.includes(day)
      ? ` <button type="button" class="table-button" data-sector-date-jump="${h(day)}">${h(label)}</button>`
      : "";
  }

  function layerCoverage(payload) {
    const breadthLabel = payload.breadth_scope === "point_in_time_replay_universe" ? "回测池 MA20 宽度" : "MA20 宽度";
    return [coverageText(payload, "price", "行业行情", "无已核验的行情"),
      coverageText(payload, "breadth", breadthLabel, "缺少点时成分或计算证据"),
      coverageText(payload, "candidates", "行业候选", "无可核验的行业候选")].filter(Boolean).join(" · ");
  }

  function effectiveRange() {
    return local.overview?.effective_range || local.endOverview?.effective_range
      || local.report?.actual_window?.effective_range || {};
  }

  function basisLabel(value) {
    return ({ native_archive: "原生封存板块数据", recomputed_features: "由同一冻结输入确定性复算" })[value] || value || "未注明";
  }

  function resonanceKind(value) {
    const state = String(value ?? "").trim().toLowerCase();
    if (!state) return "";
    const strong = state.includes("strong") || state.includes("强");
    if (!strong) return "";
    if (state.includes("down") || state.includes("negative") || state.includes("下降") || state.includes("下跌")) return "down";
    if (state.includes("up") || state.includes("positive") || state.includes("上升") || state.includes("上涨")) return "up";
    return "";
  }

  function resonanceText(value) {
    const raw = String(value ?? "").trim();
    if (!raw) return "—";
    const key = raw.toLowerCase();
    const labels = {
      strong_up: "强上升市场共振", strong_uptrend: "强上升市场共振", strong_up_resonance: "强上升市场共振",
      strong_upward_resonance: "强上升市场共振", strong_positive: "强上升市场共振",
      strong_down: "强下降市场共振", strong_downtrend: "强下降市场共振", strong_down_resonance: "强下降市场共振",
      strong_downward_resonance: "强下降市场共振", strong_negative: "强下降市场共振",
      up: "上升趋势", uptrend: "上升趋势", up_trend: "上升趋势", rising: "上升趋势",
      down: "下降趋势", downtrend: "下降趋势", down_trend: "下降趋势", falling: "下降趋势",
      neutral: "中性／无强共振", none: "无强共振", insufficient: "证据不足", insufficient_evidence: "证据不足",
      unknown: "未知", not_rebalance_day: "非调仓日",
    };
    return labels[key] || raw;
  }

  function resonanceDisplay(row) {
    const evidence = row.resonance_evidence;
    if (evidence?.status === "native_trend_only") {
      const detail = [evidence.breadth ? "回测池宽度可用" : "缺时点成分宽度",
        evidence.activity ? "" : "缺活跃度证据"].filter(Boolean).join(" · ");
      return { label: "原生趋势可用", detail };
    }
    if (evidence?.status === "unavailable") {
      return { label: resonanceReasons[evidence.reason] || "缺共振计算证据" };
    }
    return { label: resonanceText(row.resonance_state) };
  }

  function resonanceHtml(row) {
    const kind = resonanceKind(row.resonance_state);
    const key = String(row.resonance_state ?? "").toLowerCase();
    const tone = kind || (key.includes("up") || key.includes("上升") ? "up" : key.includes("down") || key.includes("下降") ? "down" : "neutral");
    const { label, detail } = resonanceDisplay(row);
    return `<span class="sector-state ${tone}"><i aria-hidden="true"></i>${h(label)}</span>`
      + (detail ? `<small class="sector-state-note">${h(detail)}</small>` : "");
  }

  function confirmationText(row, rebalanceDue = row.rebalance_due) {
    const value = row.strategy_confirmation;
    const candidates = row.purchase_candidate_count;
    const pendingLabel = rebalanceDue === false ? "非调仓日"
      : row.selection_reason === "END_OF_EVALUATION" ? "区间期末" : "未达确认条件";
    if (value === true) return "有策略确认";
    if (value === false) return pendingLabel;
    const raw = String(value ?? "").trim();
    if (!raw) return "—";
    const key = raw.toLowerCase();
    const labels = {
      confirmed: "有策略确认", yes: "有策略确认", true: "有策略确认", "1": "有策略确认",
      not_confirmed: pendingLabel, unconfirmed: pendingLabel, no: pendingLabel, false: pendingLabel, "0": pendingLabel,
      insufficient: "证据不足", insufficient_evidence: "证据不足", unknown: "证据不足",
      not_rebalance_day: "非调仓日",
    };
    if (labels[key]) return labels[key];
    if (["无", "无策略确认"].includes(raw)) return pendingLabel;
    if (["有", "有策略确认", "证据不足", "非调仓日"].includes(raw)) return raw;
    return raw || (num(candidates) > 0 ? "有候选，确认证据未注明" : "—");
  }

  function signed(value, formatter) {
    if (!finite(value)) return "—";
    const number = num(value);
    return `<span class="sector-signed ${number > 0 ? "up" : number < 0 ? "down" : "flat"}">${h(`${number > 0 ? "+" : ""}${formatter(number)}`)}</span>`;
  }

  function signedPct(value) { return signed(value, pct); }
  function signedScore(value) { return signed(value, (number) => decimals(number, 0)); }

  function chartDate(time) {
    if (typeof time === "string") return isoDay.test(time) ? time : "";
    if (time && typeof time === "object") {
      const day = `${time.year}-${String(time.month).padStart(2, "0")}-${String(time.day).padStart(2, "0")}`;
      return isoDay.test(day) ? day : "";
    }
    return "";
  }

  function tableRegion(label, contents) {
    return `<div class="sector-table-region" role="region" aria-label="${h(label)}" tabindex="0">${contents}</div>`;
  }

  function safeDownload(path) {
    return typeof path === "string" && /^\/api\/(?!\/)[^\s\\]+$/.test(path) ? path : "";
  }

  function fileKind(path) {
    const clean = String(path).split("?", 1)[0].toLowerCase();
    if (clean.endsWith(".parquet")) return "Parquet";
    if (clean.endsWith(".csv")) return "CSV";
    if (clean.endsWith(".json")) return "JSON";
    if (clean.endsWith(".html")) return "HTML";
    return "文件";
  }

  function downloadLinks(downloads, allowed) {
    return allowed.map((key) => {
      const path = safeDownload(downloads?.[key]);
      if (!path) return "";
      return `<a class="table-button sector-download" href="${h(path)}" download>${h(downloadNames[key] || key)}<small>${h(fileKind(path))}</small></a>`;
    }).join("");
  }

  function invalidate() {
    local.generation += 1;
    local.detailRequest += 1;
    for (const controller of local.controllers) controller.abort();
    local.controllers.clear();
  }

  async function request(path, generation) {
    const controller = new AbortController();
    local.controllers.add(controller);
    try { return await api(path, { signal: controller.signal }); }
    finally { local.controllers.delete(controller); }
  }

  function current(generation, run = local.run) {
    return generation === local.generation && Boolean(run) && run === local.run;
  }

  function destroyCharts() {
    local.chartObserver?.disconnect();
    local.chartObserver = null;
    for (const record of local.charts) {
      try { record.chart.remove(); } catch { /* The chart host may already be detached. */ }
    }
    local.charts = [];
    local.keyboardReadout = false;
    local.syncing = false;
    local.syncingRange = false;
  }

  function applyTheme() {
    root.dataset.sectorTheme = local.theme;
    themeButton.setAttribute("aria-pressed", String(local.theme === "dark"));
    themeButton.setAttribute("aria-label", local.theme === "dark" ? "切换板块区域为浅色模式" : "切换板块区域为暗色模式");
    themeButton.textContent = local.theme === "dark" ? "切换浅色" : "切换暗色";
    Object.assign(colors, palettes[local.theme]);
    if (local.charts.length) renderCharts();
  }

  function chartThemeOptions() {
    const dark = local.theme === "dark";
    return {
      layout: {
        background: { color: dark ? "#1b2723" : "#fcfdfa" },
        textColor: dark ? "#b8c7bf" : "#566760",
        attributionLogo: false,
        fontSize: 11,
      },
      grid: {
        vertLines: { color: dark ? "#26362f" : "#edf1ee" },
        horzLines: { color: dark ? "#2b3b34" : "#e7ede8" },
      },
      rightPriceScale: { borderColor: dark ? "#43544c" : "#d5ded8" },
      timeScale: { borderColor: dark ? "#43544c" : "#d5ded8", timeVisible: false },
      crosshair: {
        vertLine: { color: colors.muted, labelBackgroundColor: colors.slate },
        horzLine: { color: colors.muted, labelBackgroundColor: colors.slate },
      },
    };
  }

  function populateDates(payload) {
    local.dates = [...new Set(arr(payload.dates).filter((day) => isoDay.test(day)))].sort();
    const responseDate = isoDay.test(payload.date) ? payload.date : "";
    const selectedDate = local.dates.includes(local.date) ? local.date : "";
    local.date = responseDate || selectedDate || local.dates.at(-1) || "";
    dateInput.value = local.date;
    if (dateInput.tagName === "SELECT") {
      dateInput.replaceChildren(...local.dates.slice().reverse().map((day) => option(day, day)));
      dateInput.value = local.date;
      dateInput.disabled = !local.dates.length;
      return;
    }
    if (local.dates.length) {
      dateInput.min = local.dates[0];
      dateInput.max = local.dates.at(-1);
      dateInput.setAttribute("list", dateOptionsId);
      let choices = root.querySelector("[data-sector-date-options]");
      if (!choices) {
        choices = document.createElement("datalist");
        choices.id = dateOptionsId;
        choices.dataset.sectorDateOptions = "";
        root.append(choices);
      }
      choices.replaceChildren(...local.dates.map((day) => option(day, day)));
    } else {
      dateInput.removeAttribute("min");
      dateInput.removeAttribute("max");
      dateInput.removeAttribute("list");
      root.querySelector("[data-sector-date-options]")?.remove();
    }
  }

  function nonRebalanceNote(payload) {
    if (payload?.candidate_status === "unavailable") return false;
    if (typeof payload?.rebalance_due === "boolean") return !payload.rebalance_due;
    if (payload?.decision_reason === "END_OF_EVALUATION") return false;
    const texts = [payload?.reason, payload?.notice, ...arr(payload?.sectors).flatMap((row) => [row?.strategy_confirmation, row?.selection_reason])];
    return texts.some((value) => String(value ?? "").toUpperCase().includes("NOT_REBALANCE_DAY"));
  }

  function renderSummary(payload) {
    const totals = payload.totals || {};
    const execution = payload.execution_totals || {};
    const date = payload.date || local.date || "未注明日期";
    const signalItems = [
      ["合格分数股票", totals.qualified_count, "有限分数且满足当前选择模式；排名模式下不等于建议买入。"],
      ["Top-N 购买候选", totals.purchase_candidate_count, "全市场统一排序后的集中度前候选，尚未应用行业／单板仓位上限。"],
      ["实际目标", totals.target_count, "当日新生成的正权重目标数。现有持仓以账户持仓账本为准。"],
      ["买入订单意图", totals.buy_intent_count, "目标与当前持仓比较后形成的买入／加仓意图，不是成交。"],
    ];
    const executionItems = [
      ["订单记录", execution.order_count, finite(execution.order_count) ? "按执行或尝试日期统计，可来自此前的调仓信号。" : "此日缺少可核验的订单账本。"],
      ["模拟成交", execution.fill_count, finite(execution.fill_count) ? "按成交日期统计，包括此前信号在当日的成交。" : "此日缺少可核验的成交账本。"],
    ];
    const group = (title, items, type) => `<section class="sector-total-group ${type}"><h3>${h(title)}</h3>
      <dl class="sector-totals">${items.map(([label, value, definition]) => `<div><dt>${h(label)}</dt><dd>${h(count(value))}</dd><dd class="sector-definition">${h(definition)}</dd></div>`).join("")}</dl></section>`;
    const previous = payload.previous_rebalance_date;
    const previousLink = local.dates.includes(previous)
      ? `<p class="sector-prior-rebalance"><button type="button" class="table-button" data-sector-date-jump="${h(previous)}">查看上次调仓 · ${h(previous)}</button></p>` : "";
    const coverage = layerCoverage(payload);
    const priceMissing = payload.market_status === "unavailable" && payload.candidate_status === "available";
    summaryNode.innerHTML = `<div class="sector-basis"><strong>全市场 · ${h(date)}</strong><span>${h(basisLabel(payload.market_basis))}</span></div>
      <div class="sector-total-groups">${group(`信号日 · ${date}`, signalItems, "signal")}${group(`执行日 · ${date}`, executionItems, "execution")}</div>
      ${coverage ? `<p class="sector-notice">${h(coverage)}</p>` : ""}
      ${priceMissing ? '<p class="sector-day-reason">所选日缺少行业行情。候选和目标仍按本日已封存的回测账本显示。</p>' : ""}
      <p class="sector-day-reason" data-sector-day-reason ${nonRebalanceNote(payload) ? "" : "hidden"}>${h(selectionReasons.NOT_REBALANCE_DAY)}</p>
      ${previousLink}
      ${payload.decision_reason === "END_OF_EVALUATION" ? '<p class="sector-day-reason">本次回测已到期末。区间外的下一开盘计划见「回测期末操作」。</p>' : ""}
      ${payload.candidate_status === "unavailable" ? '<p class="sector-day-reason">所选交易日缺少候选账本，候选数量不可核验。</p>' : ""}
      ${payload.resonance_basis === "ths_native_trend" ? '<p class="sector-notice">同花顺原生口径评估价格趋势与相对强度，完整共振未评估。</p>' : ""}
      ${payload.notice ? `<p class="sector-notice">${h(payload.notice)}</p>` : ""}
      <details class="sector-definitions"><summary>核对数量口径</summary><p>信号日汇总合格分数、Top-N、目标和买入意图。执行日汇总该日订单账本和模拟成交账本；候选明细中的订单与成交沿用源信号日。</p><p>数字 0 来自当日可核验的账本。短横线表示该项缺证据。行业的「策略确认」要求当日有该行业股票进入 Top-N，并且近 5 日该行业的候选数量均值达到此前 60 日的候选数量中位数。行业涨跌与市场共振独立计算。</p></details>`;
  }

  function renderMarketSummary(payload, target = null) {
    const summaryRoot = target?.root || marketSummaryNode;
    const summaryContent = target?.content || marketSummaryContent;
    const summaryDate = target?.date || marketSummaryDate;
    if (!summaryRoot || !summaryContent) return;
    const report = target && Object.hasOwn(target, "report") ? target.report || {} : local.report || {};
    if (!report.accounts?.full_pool) {
      summaryRoot.hidden = true;
      summaryContent.replaceChildren();
      return;
    }
    summaryRoot.hidden = false;
    const coverage = report.coverage || {};
    const source = report.source || {};
    const archivedDay = payload?.summary_date || report.actual_window?.effective_range?.end || "";
    const day = compactMarket ? payload?.date || local.date : archivedDay;
    if (summaryDate) summaryDate.textContent = day ? (compactMarket ? day : `截至 ${day}`) : "日期不可用";
    if (!payload) {
      summaryContent.innerHTML = empty("正在读取市场概要", "只读取本次回测已经封存的全市场账本。");
      return;
    }
    const seriesPoint = (id) => arr(report.performance?.series).find((series) => series.id === id)?.points;
    const fullPoints = arr(seriesPoint("full_pool"));
    const benchmarkPoints = arr(seriesPoint("benchmark"));
    const fullPoint = fullPoints.find((point) => point.date === archivedDay) || null;
    const archivedBenchmark = benchmarkPoints.find((point) => point.date === archivedDay);
    const benchmarkIndex = benchmarkPoints.findIndex((point) => point.date === day);
    const benchmarkPoint = benchmarkIndex >= 0 ? benchmarkPoints[benchmarkIndex] : null;
    const previousBenchmark = benchmarkIndex > 0 ? benchmarkPoints[benchmarkIndex - 1] : null;
    const openingDate = report.archive?.performance?.base_date || report.window?.opening_date;
    const previousNav = previousBenchmark ? num(previousBenchmark.nav) : openingDate && openingDate < day ? 1 : NaN;
    const benchmarkDaily = previousNav > 0 ? num(benchmarkPoint?.nav) / previousNav - 1 : NaN;
    const requestedStart = coverage.requested_start || source.start;
    const requestedEnd = coverage.requested_end || source.end;
    const actual = payload?.effective_range || report.actual_window?.effective_range || {};
    const start = actual.start;
    const end = actual.end;
    const rangeNotes = [];
    if (requestedStart && start && requestedStart < start) {
      rangeNotes.push(`该历史归档的请求开始日为 ${requestedStart}，观测日账本从 ${start} 开始。`);
    }
    if (requestedEnd && end && requestedEnd > end) {
      rangeNotes.push(`该历史归档在 ${end} 之后没有封存的回测账本。新回测须先通过新增交易日的输入校验。`);
    }
    const generatedDates = arr(coverage.generated_tail?.generated_dates);
    if (generatedDates.length) {
      const tail = coverage.generated_tail;
      const adjustment = tail.corporate_actions_verified_after_archive
        ? `新增日已按 Sina 生效 HFQ 因子和 KLC 原价量核验，识别 ${tail.corporate_action_rows || 0} 行公司行动因子切换。`
        : tail.verified_tail_rows
          ? `新增日 ${tail.verified_tail_rows} 条交易行通过复权核验，${tail.unverified_trade_rows || 0} 条缺少证据的交易行已排除评分。`
          : "新增复权证据覆盖情况见该回放的封存清单。";
      rangeNotes.push(`${generatedDates[0]} 至 ${generatedDates.at(-1)} 已由同一冻结模型补算，候选、订单、成交和收益均来自新增账本；${adjustment}`);
    }
    const windowBasis = report.archive?.origin === "cli" || source.full_pool_continuous;
    const evidence = report.archive?.performance;
    if (windowBasis && evidence?.status !== "available" && evidence?.reason) rangeNotes.push(evidence.reason);
    const rangeNotice = rangeNotes.length
      ? `<p class="market-summary-range-notice" role="note">${h(rangeNotes.join(" "))}</p>` : "";
    const fullReturn = fullPoint ? fullPoint.cumulative_return : windowBasis ? null : report.window?.window_return;
    const accountSummary = metrics([
      ["请求区间", requestedStart && requestedEnd ? `${requestedStart} 至 ${requestedEnd}` : "—"],
      ["实际回测区间", start && end ? `${start} 至 ${end}` : "—"],
      [windowBasis ? "全池窗口收益" : "全池累计收益", pct(fullReturn)],
      [windowBasis ? "沪深300窗口收益" : "沪深300累计收益", pct(archivedBenchmark?.cumulative_return)],
    ]) + rangeNotice;
    if (compactMarket) {
      renderCompactMarketSummary(summaryContent, payload, benchmarkDaily, archivedDay, fullReturn, archivedBenchmark, rangeNotice);
      return;
    }
    if (payload.status !== "available" || payload.market_status === "unavailable") {
      summaryContent.innerHTML = accountSummary + empty("行业市场概要暂不可用",
        payload.reason || (payload.candidate_status === "available" ? "所选日缺少行业行情，可在下方查看同日的候选和目标。" : "所选日缺少封存行业行情与候选账本。"));
      return;
    }
    const sectors = arr(payload.sectors).filter((row) => !unknownIndustry(row));
    const trading = sectors.filter((row) => finite(row.return_1d));
    const ordered = trading.slice().sort((a, b) => num(b.return_1d) - num(a.return_1d) || industryLabel(a).localeCompare(industryLabel(b), "zh-CN"));
    const returns = ordered.map((row) => num(row.return_1d)).sort((a, b) => a - b);
    const middle = Math.floor(returns.length / 2);
    const median = returns.length ? (returns.length % 2 ? returns[middle] : (returns[middle - 1] + returns[middle]) / 2) : NaN;
    const advancing = returns.filter((value) => value > 0).length;
    const declining = returns.filter((value) => value < 0).length;
    const flat = returns.length - advancing - declining;
    const trends = sectors.map((row) => num(row.market_trend_score)).filter(Number.isFinite);
    const trendUp = trends.filter((value) => value > 0).length;
    const trendDown = trends.filter((value) => value < 0).length;
    const candidates = payload.totals?.purchase_candidate_count;
    const marketMetrics = metrics([
      ["沪深300当日", pct(benchmarkDaily)],
      ["行业上涨／下跌", returns.length ? `${count(advancing)}／${count(declining)}` : "—"],
      ["行业平盘", returns.length ? count(flat) : "—"],
      ["行业收益中位数", pct(median)],
      ["趋势分为正／为负", trends.length ? `${count(trendUp)}／${count(trendDown)}` : "—"],
      ["Top-N 购买候选", count(candidates)],
    ]);
    const narrative = returns.length
      ? `${day}，${count(returns.length)} 个具有当日指数收益的行业中，${count(advancing)} 个上涨、${count(declining)} 个下跌、${count(flat)} 个平盘，行业收益中位数为 ${pct(median)}。趋势分为正的行业 ${count(trendUp)} 个，为负的行业 ${count(trendDown)} 个。`
      : `${day} 没有可计算当日收益的行业指数；缺失值没有转换为零。`;
    const accountNarrative = windowBasis && openingDate
      ? ` 窗口净值以 ${openingDate} 收盘为基期。完整账本从 ${report.actual_window?.ledger_scope?.start || "归档起点"} 起算。`
      : "";
    const highlights = [...ordered.slice(0, 3), ...ordered.slice(-3).reverse()]
      .filter((row, index, rows) => rows.findIndex((item) => rawIndustry(item) === rawIndustry(row)) === index);
    const highlightTable = highlights.length ? `<div class="market-summary-leaders"><h3>行业领涨与领跌 · 按当日指数收益</h3>${scrollTable([
      ["行业"], ["当日收益", "numeric"], ["趋势分", "numeric"], ["20日相对强度", "numeric"],
    ], highlights.map((row) => [h(industryLabel(row)), signedPct(row.return_1d), signedScore(row.market_trend_score), signedPct(row.relative_strength_20d)]))}</div>` : "";
    summaryContent.innerHTML = accountSummary + marketMetrics +
      `<p class="market-summary-narrative">${h(narrative + accountNarrative)}</p>` + highlightTable +
      `<p class="market-summary-source">行业上涨／下跌按行业指数当日收益符号计数，不是个股涨跌家数；Top-N 候选属于策略确认层，不改变市场趋势。历史模拟不构成投资建议。</p>`;
  }

  function renderCompactMarketSummary(target, payload, benchmarkDaily, archivedDay, fullReturn, archivedBenchmark, rangeNotice) {
    const sectors = arr(payload.sectors).filter((row) => !unknownIndustry(row));
    const priced = sectors.filter((row) => positive(row.close));
    const trading = priced.filter((row) => finite(row.return_1d))
      .sort((a, b) => num(b.return_1d) - num(a.return_1d));
    const advancing = trading.filter((row) => num(row.return_1d) > 0).length;
    const declining = trading.filter((row) => num(row.return_1d) < 0).length;
    const flat = trading.length - advancing - declining;
    const breadth = trading.length ? `<div class="market-move-bar" aria-label="上涨 ${advancing}，平盘 ${flat}，下跌 ${declining}" role="img">
      ${[[advancing, "up"], [flat, "flat"], [declining, "down"]].map(([size, direction]) =>
        size ? `<i class="${direction}" style="flex-grow:${size}"></i>` : "").join("")}</div>`
      : "";
    const main = `<dl class="metrics market-day-metrics">
      ${metricItems([["沪深300当日", pct(benchmarkDaily)]])}
      <div><dt>行业上涨／下跌</dt><dd>${trading.length ? `${count(advancing)}／${count(declining)}` : "—"}</dd>${breadth}</div>
      ${metricItems([["Top-N 购买候选", count(payload.totals?.purchase_candidate_count)]])}
    </dl>`;
    const latestPrice = payload.previous_price_date;
    const coverage = payload.coverage?.price?.end;
    const breadthCount = sectors.filter((row) => finite(row.breadth_above_ma20)).length;
    const primary = priced.filter((row) => /^881\d{3}\.TI$/i.test(rawIndustry(row))).length;
    const detail = priced.filter((row) => /^884\d{3}\.TI$/i.test(rawIndustry(row))).length;
    const scope = payload.provider === "ths_fuyao" ? `（主行业 ${primary}，细分行业 ${detail}${priced.length > primary + detail ? `，其他 ${priced.length - primary - detail}` : ""}）` : "";
    const returns = !trading.length ? "，当日收益缺少前收盘数据" : trading.length < priced.length
      ? `，${count(trading.length)} 个可算当日收益，${count(flat)} 个平盘` : `，${count(flat)} 个平盘`;
    const notice = !priced.length ? `<p class="market-day-notice">${h(payload.reason ||
      (isoDay.test(coverage) ? `所选日缺行业行情，本次归档行业行情截至 ${coverage}。` : "所选日缺少可核验的行业行情。"))}${marketDateAction(latestPrice, `查看 ${latestPrice} 行情`)}</p>`
      : `<p class="market-day-footnote">行情覆盖 ${count(priced.length)} 个行业${scope}${returns}。</p>`;
    const leaders = [["领涨", trading.find((row) => num(row.return_1d) > 0)], ["领跌", trading.findLast((row) => num(row.return_1d) < 0)]]
      .filter(([, row]) => row);
    const middle = Math.floor(trading.length / 2);
    const median = !trading.length ? NaN : trading.length % 2 ? num(trading[middle].return_1d)
      : (num(trading[middle - 1].return_1d) + num(trading[middle].return_1d)) / 2;
    const scores = sectors.map((row) => num(row.market_trend_score)).filter(Number.isFinite);
    const indicators = metrics([
      ["行业收益中位数", pct(median)],
      ["趋势分为正／为负", scores.length ? `${count(scores.filter((score) => score > 0).length)}／${count(scores.filter((score) => score < 0).length)}` : "—"],
    ]);
    const ranked = [...trading.slice(0, 3), ...trading.slice(-3).reverse()]
      .filter((row, index, rows) => rows.indexOf(row) === index);
    const ranking = scrollTable([["行业"], ["当日收益", "numeric"], ["趋势分", "numeric"], ["20日相对强度", "numeric"]],
      ranked.map((row) => [
        `<button type="button" class="table-button" data-sector-industry="${h(rawIndustry(row))}">${h(industryLabel(row))}</button>`,
        signedPct(row.return_1d), signedScore(row.market_trend_score), signedPct(row.relative_strength_20d),
      ]));
    const signal = payload.decision_reason === "END_OF_EVALUATION"
      ? "当日为回测期末，下一开盘计划见回测期末操作。"
      : nonRebalanceNote(payload) ? "当日为非调仓日，候选和新增目标均为 0。" : "";
    const prior = payload.previous_rebalance_date;
    target.innerHTML = main + notice +
      (breadthCount ? `<p class="market-day-footnote">MA20 宽度覆盖 ${count(breadthCount)} 个行业。</p>` : "") +
      (leaders.length ? `<div class="market-leaders">
      ${leaders.map(([label, row]) => `<button type="button" data-sector-industry="${h(rawIndustry(row))}">
        <span>${label}</span><strong>${h(industryLabel(row))}</strong>${signedPct(row.return_1d)}</button>`).join("")}</div>` : "") +
      (signal ? `<p class="market-day-footnote">${h(signal)}${marketDateAction(prior, `上次调仓 ${prior}`)}</p>` : "") +
      (trading.length ? `<details class="market-evidence market-period-summary">
        <summary>当日宽度与涨跌榜明细</summary>${indicators}${ranking}</details>` : "") +
      `<details class="market-evidence market-period-summary">
        <summary>回测期末市场概要${archivedDay ? ` · <time datetime="${h(archivedDay)}">${h(archivedDay)}</time>` : ""}</summary>
        ${metrics([["全池收益", pct(fullReturn)], ["沪深300收益", pct(archivedBenchmark?.cumulative_return)]])}
        ${rangeNotice}</details>`;
  }

  function sparkline(row) {
    const points = arr(row.sparkline).filter((point) => isoDay.test(point?.date));
    const values = points.filter((point) => finite(point.value));
    if (!values.length) return '<span class="sector-no-spark">—</span>';
    const width = 92;
    const height = 30;
    const numbers = values.map((point) => num(point.value));
    let minimum = Math.min(...numbers);
    let maximum = Math.max(...numbers);
    if (minimum === maximum) { minimum -= 0.5; maximum += 0.5; }
    const coordinates = points.map((point, index) => {
      if (!finite(point.value)) return null;
      const x = points.length === 1 ? width / 2 : 2 + index * (width - 4) / (points.length - 1);
      const y = height - 3 - (num(point.value) - minimum) * (height - 6) / (maximum - minimum);
      return [x, y];
    });
    const path = coordinates.map((point, index) => point
      ? `${coordinates[index - 1] ? "L" : "M"}${point[0].toFixed(2)},${point[1].toFixed(2)}` : "").join(" ");
    const last = values.at(-1);
    const [x, y] = coordinates.findLast(Boolean);
    const title = `${industryLabel(row)}近期序列，截至 ${last.date}：${decimals(last.value, 3)}`;
    return `<svg class="sector-spark" viewBox="0 0 ${width} ${height}" role="img" tabindex="0" aria-label="${h(title)}"><title>${h(title)}</title><path d="${path}" fill="none" stroke="${colors.teal}" stroke-width="1.7" vector-effect="non-scaling-stroke"/><circle cx="${x.toFixed(2)}" cy="${y.toFixed(2)}" r="2.2" fill="${colors.teal}"/></svg>`;
  }

  function normalizeSort(value) {
    return ["trend", "candidates", "return", "relative", "name"].includes(value) ? value : "trend";
  }

  const sortFields = { trend: "market_trend_score", candidates: "purchase_candidate_count", return: "return_1d", relative: "relative_strength_20d" };

  function marketSort(payload) {
    const sectors = arr(payload.sectors).filter((row) => !unknownIndustry(row));
    for (const entry of sortInput.options) {
      const field = sortFields[entry.value];
      entry.disabled = !!field && !sectors.some((row) => finite(row[field]));
    }
    const requested = [...sortInput.options].find((entry) => entry.value === local.sort);
    const selected = requested?.disabled ? "name" : local.sort;
    sortInput.value = selected;
    return { selected, note: requested?.disabled ? `${requested.textContent}缺少可排序的当日数据，按行业名称显示。` : "" };
  }

  function sortedSectors(sort) {
    const query = String(searchInput?.value || "").trim().toLowerCase();
    const field = sortFields[sort];
    return arr(local.overview?.sectors).filter((row) => !query || industryLabel(row).toLowerCase().includes(query)
      || rawIndustry(row).toLowerCase().includes(query)).slice().sort((a, b) => {
      const unknown = Number(unknownIndustry(a)) - Number(unknownIndustry(b));
      if (unknown) return unknown;
      if (!field) return industryLabel(a).localeCompare(industryLabel(b), "zh-CN");
      const left = num(a[field]), right = num(b[field]);
      if (Number.isFinite(left) !== Number.isFinite(right)) return Number.isFinite(left) ? -1 : 1;
      const primary = right - left;
      if (Number.isFinite(primary) && primary) return primary;
      const secondary = sort === "candidates" ? num(b.market_trend_score) - num(a.market_trend_score) : num(b.purchase_candidate_count) - num(a.purchase_candidate_count);
      if (Number.isFinite(secondary) && secondary) return secondary;
      return industryLabel(a).localeCompare(industryLabel(b), "zh-CN");
    });
  }

  function renderOverview() {
    const payload = local.overview;
    if (!payload) return;
    const sorting = compactMarket ? marketSort(payload) : { selected: local.sort, note: "" };
    if (payload.status !== "available") {
      overviewNode.innerHTML = empty("该归档没有可用的板块数据", `${payload.reason || "此归档未封存板块明细。"} 不会用最新数据伪造补齐。`);
      return;
    }
    const sectors = sortedSectors(sorting.selected);
    if (!sectors.length) {
      const query = searchInput?.value.trim();
      overviewNode.innerHTML = query ? `<div class="empty"><strong>找不到匹配行业</strong>
        <p>未找到与「${h(query)}」匹配的行业名称或代码。</p>
        <button type="button" class="table-button" data-sector-clear-search>清除搜索</button></div>`
        : empty("此日期没有行业记录", "可切换其他归档交易日。");
      return;
    }
    const rows = sectors.map((row) => {
      const raw = rawIndustry(row);
      const label = industryLabel(row);
      const participants = num(row.price_participant_count);
      const constituents = num(row.constituent_count);
      const coverage = finite(participants) && finite(constituents) && constituents > 0 ? participants / constituents : NaN;
      return [
        `<button type="button" class="table-button sector-industry-link" data-sector-industry="${h(raw)}" aria-pressed="${String(local.selected === raw)}" aria-label="查看 ${h(label)} 行业详情" title="${h(raw)}">${h(label)}</button>${compactMarket && label !== raw && !unknownIndustry(row) ? `<small class="market-industry-code">${h(raw)}</small>` : ""}${unknownIndustry(row) ? '<small class="sector-unranked">不参与排名</small>' : ""}`,
        ...(compactMarket ? [sparkline(row)] : []),
        signedPct(row.return_1d), signedPct(row.return_5d), signedPct(row.return_20d),
        signedScore(row.market_trend_score), resonanceHtml(row), signedPct(row.relative_strength_20d),
        h(pct(row.breadth_above_ma20)), signedPct(row.amount_change_5d), h(decimals(row.activity_ratio, 3)),
        h(count(row.qualified_count)), h(count(row.purchase_candidate_count)), h(count(row.target_count)),
        `<span class="sector-coverage">${h(count(row.price_participant_count))}／${h(count(row.constituent_count))}<small>${h(pct(coverage))} 有价覆盖</small></span>`,
        h(confirmationText(row, payload.rebalance_due)),
        ...(compactMarket ? [] : [sparkline(row)]),
      ];
    });
    overviewNode.dataset.sort = sorting.selected;
    const recentColumn = ["近期序列", "", "recent"];
    const columns = [
      ["行业", "", "name"], ...(compactMarket ? [recentColumn] : []),
      ["当日收益", "numeric", "day"], ["5日收益", "numeric", "week"], ["20日收益", "numeric", "month"],
      ["趋势分", "numeric", "trend"], [payload.resonance_basis === "ths_native_trend" ? "原生行业趋势" : "市场共振状态", "", "state"],
      ["20日相对强度", "numeric", "relative"], ["MA20上宽度", "numeric", "breadth"],
      ["5日成交额变化", "numeric", "amount"], ["活跃度", "numeric", "activity"], ["合格分数", "numeric", "qualified"],
      ["Top-N候选", "numeric", "candidate"], ["实际目标", "numeric", "target"],
      ["有价／成分覆盖", "numeric", "coverage"], ["策略确认", "", "confirmation"],
      ...(compactMarket ? [] : [recentColumn]),
    ].map(([label, type, key]) => [label, compactMarket ? `${type} market-col-${key}`.trim() : type]);
    const note = sorting.note ? `<p class="market-sort-note market-day-footnote">${h(sorting.note)}</p>` : "";
    overviewNode.innerHTML = note + tableRegion(compactMarket ? "行业表现表" : "行业共振总览表", scrollTable(columns, rows));
  }

  function renderOverviewDownloads(payload) {
    const links = downloadLinks(payload.downloads, ["sector_daily", "selection_candidates", "sector_candidates", "report"]);
    downloadsNode.innerHTML = links || '<span class="sector-note">此归档未提供板块下载文件。</span>';
  }

  function sectorFor(industry) {
    return arr(local.overview?.sectors).find((row) => rawIndustry(row) === industry) || null;
  }

  function catalogIndustry(industry) {
    return sectorFor(industry) || arr(local.overview?.industry_catalog).find((row) => rawIndustry(row) === industry) || null;
  }

  function updateDayReason(rows) {
    const reasons = [...new Set(arr(rows).map((row) => String(row.selection_reason || "").toUpperCase()))];
    if (!reasons.includes("NOT_REBALANCE_DAY")) return;
    const note = summaryNode.querySelector("[data-sector-day-reason]");
    if (note) note.hidden = false;
  }

  async function loadOverview({ preserveSelection = false } = {}) {
    const generation = local.generation;
    const run = local.run;
    const selected = preserveSelection ? local.selected : "";
    const params = sectorParams();
    if (local.date) params.set("date", local.date);
    root.setAttribute("aria-busy", "true");
    overviewNode.setAttribute("aria-busy", "true");
    statusNode.textContent = "正在读取全市场板块总览…";
    if (!preserveSelection) overviewNode.innerHTML = empty("正在读取板块总览", "只读取当前回测的全池账户，不会重新运行回测。");
    else overviewNode.classList.add("sector-loading");
    try {
      const payload = await request(`/api/expert/replays/${encodeURIComponent(run)}/sectors?${params}`, generation);
      if (!current(generation, run)) return;
      renderViewOptions(payload);
      if (!compactMarket && !local.endOverview && payload.date !== payload.summary_date && isoDay.test(effectiveRange().end)) {
        try {
          const summaryParams = sectorParams({ date: effectiveRange().end });
          const endPayload = await request(`/api/expert/replays/${encodeURIComponent(run)}/sectors?${summaryParams}`, generation);
          if (!current(generation, run)) return;
          local.endOverview = endPayload;
        } catch (error) {
          if (error.name === "AbortError") return;
          local.endOverview = { status: "unavailable", summary_date: effectiveRange().end, reason: error.message };
        }
      }
      if (!local.endOverview || payload.date === payload.summary_date) local.endOverview = payload;
      local.overview = payload;
      if (compactMarket) local.view = viewId(payload.view);
      if (sourceNote) sourceNote.textContent = payload.provider === "ths_fuyao"
        ? "同花顺行业分类 · 原生行业指数 · 当前成分快照不回填历史"
        : "点时 CAPCO 行业 · 等权合成指数 · 候选与实际目标分层";
      populateDates(payload);
      renderSummary(payload);
      renderMarketSummary(compactMarket ? payload : local.endOverview);
      renderOverviewDownloads(payload);
      renderOverview();
      if (payload.status === "available") {
        statusNode.textContent = `${local.date || "未注明日期"} · ${count(arr(payload.sectors).length)} 条行业记录 · ${basisLabel(payload.market_basis)}`;
      } else statusNode.textContent = `板块数据不可用：${payload.reason || "旧归档未封存所需账本。"}`;
      if (selected && (compactMarket ? catalogIndustry(selected) : payload.status === "available" && sectorFor(selected))) {
        local.selected = selected;
        renderOverview();
        loadDetail();
      } else {
        local.selected = "";
        detailNode.replaceChildren();
        if (compactMarket && selected) options.onIndustryChange?.("");
      }
      updateMarketLink();
    } catch (error) {
      if (!current(generation, run) || error.name === "AbortError") return;
      local.overview = null;
      renderMarketSummary(local.endOverview || { status: "unavailable", summary_date: effectiveRange().end, reason: error.message });
      summaryNode.replaceChildren();
      downloadsNode.replaceChildren();
      detailNode.replaceChildren();
      overviewNode.innerHTML = empty("板块总览读取失败", error.message);
      statusNode.textContent = error.message;
    } finally {
      if (current(generation, run)) {
        root.removeAttribute("aria-busy");
        overviewNode.removeAttribute("aria-busy");
        overviewNode.classList.remove("sector-loading");
      }
    }
  }

  function updateDetailIndustryOptions(query = "") {
    const select = detailNode.querySelector("[data-market-detail-industry]");
    if (!select) return;
    const industries = arr(local.overview?.industry_catalog);
    const rows = (industries.length ? industries : arr(local.overview?.sectors)).filter((row) =>
      !query || [industryLabel(row), rawIndustry(row)].some((label) => label.toLowerCase().includes(query))
    ).sort((a, b) => industryLabel(a).localeCompare(industryLabel(b), "zh-CN"));
    const placeholder = option("", rows.length ? "选择行业" : "无匹配行业");
    placeholder.disabled = true;
    select.replaceChildren(placeholder, ...rows.map((row) => option(rawIndustry(row), industryLabel(row))));
    select.value = rows.some((row) => rawIndustry(row) === local.selected) ? local.selected : "";
    select.disabled = !rows.length;
  }

  function detailSkeleton(industry) {
    const row = sectorFor(industry);
    const label = industryLabel(row || catalogIndustry(industry) || { industry });
    const basis = nativeThs() ? "同花顺原生行业指数 · 宽度取可核验的点时成分与个股观察" : "等权后复权合成指数 · 点时 CAPCO 行业";
    const groups = compactMarket ? `<div class="market-chart-picker" role="group" aria-label="行业图表组">
      ${[["market", "行情"], ["participation", "宽度与活跃度"], ["strategy", "策略"]].map(([value, text]) =>
        `<button class="button button-quiet" type="button" data-market-chart="${value}" aria-pressed="${value === (detailNode.dataset.chartGroup || "market")}">${text}</button>`).join("")}</div>` : "";
    const navigation = compactMarket ? `<div class="market-detail-nav">
      <label class="field">搜索行业<input type="search" data-market-detail-search placeholder="行业名称或代码" autocomplete="off"></label>
      <label class="field market-selected-industry">切换行业<select data-market-detail-industry></select></label></div>` : "";
    const candidates = `<div data-sector-candidate-summary></div><p class="sector-detail-status" data-sector-candidate-status role="status">${compactMarket ? "展开后核对归档账本。" : "正在读取候选股票…"}</p><div data-sector-candidate-table></div>`;
    const daily = `<div data-sector-daily-table>${empty("正在读取行业日表", "日表保留归档的缺值。")}</div>`;
    const evidence = compactMarket ? `<div class="market-detail-summary">
        <p class="market-day-footnote">${h(local.date)} · 信号批次对账</p>
        ${metrics([["合格分数", count(row?.qualified_count)], ["Top-N 候选", count(row?.purchase_candidate_count)],
          ["实际目标", count(row?.target_count)], ["本批订单", count(row?.order_count)], ["本批成交", count(row?.fill_count)]])}
      </div>
      <details class="market-detail-evidence" data-market-candidate-evidence><summary>候选股票与执行对账</summary>${candidates}</details>
      <details class="market-detail-evidence" data-market-daily-evidence><summary>行业逐日真实数据表</summary>${daily}</details>`
      : `<section class="sector-subsection" aria-labelledby="${instanceId}-candidate-heading"><div class="sector-subsection-head"><h4 id="${instanceId}-candidate-heading">候选股票与执行对账</h4><span>${h(local.date || "—")}</span></div>${candidates}</section>
      <section class="sector-subsection" aria-labelledby="${instanceId}-daily-heading"><div class="sector-subsection-head"><h4 id="${instanceId}-daily-heading">行业逐日真实数据表</h4><span>所有图表值均可在此核对</span></div>${daily}</section>`;
    const missingDay = compactMarket && !row ? '<p class="market-day-notice">所选日缺少此行业当日记录，历史序列可在下方查看。</p>' : "";
    detailNode.innerHTML = `<div class="sector-detail-head"><div><h3${compactMarket ? ' tabindex="-1"' : ""}>${h(label)}</h3><p>行业下钻 · ${h(local.date || "当前日期")} · ${h(basis)}</p></div><button type="button" class="button button-quiet" data-sector-close>${compactMarket ? "返回行业列表" : "关闭行业详情"}</button></div>
      ${navigation}
      ${missingDay}
      <p class="sector-detail-status" data-sector-chart-status role="status">正在读取行业图表…</p>
      <div class="sector-range-controls" role="group" aria-label="行业图表时间窗口"><span>图表窗口</span><button type="button" class="button button-quiet" data-sector-range="all" aria-pressed="true">完整回测区间</button><button type="button" class="button button-quiet" data-sector-range="60" aria-pressed="false">近60日</button><button type="button" class="button button-quiet" data-sector-range="20" aria-pressed="false">近20日</button>${compactMarket ? '<span data-sector-chart-window aria-live="polite"></span>' : ""}</div>
      ${groups}
      <div class="sector-downloads sector-detail-downloads" data-sector-chart-downloads></div>
      <div class="sector-charts" data-sector-charts aria-busy="true">${empty("正在读取行业图表", "正在核对该行业的归档覆盖。")}</div>
      ${evidence}
      <p class="sector-attribution"><a href="https://www.tradingview.com/" target="_blank" rel="noopener noreferrer">TradingView Lightweight Charts™</a> Copyright (c) 2023 TradingView, Inc.</p>`;
    if (compactMarket) {
      updateDetailIndustryOptions();
      const dailyDetails = detailNode.querySelector("[data-market-daily-evidence]");
      dailyDetails.addEventListener("toggle", () => {
        if (dailyDetails.open && local.chartRows.length) renderDailyTable(chartWindowRows());
      });
    }
  }

  function candidateReasonHtml(rows) {
    const reasons = [...new Set(arr(rows).map((row) => String(row.selection_reason || "").trim()).filter(Boolean))];
    if (!reasons.length) return "";
    return `<div class="sector-selection-reasons"><strong>选择账本原因</strong>${reasons.slice(0, 4).map((reason) => `<p><code>${h(reason)}</code> · ${h(selectionReasons[reason] || reason)}</p>`).join("")}</div>`;
  }

  function sumField(rows, key) {
    let found = false;
    let total = 0;
    for (const row of rows) {
      if (!finite(row[key])) continue;
      found = true;
      total += num(row[key]);
    }
    return found ? total : null;
  }

  function reconciliation(rows, industry) {
    const expected = sectorFor(industry);
    if (!expected) return '<p class="sector-reconcile warn">总览中找不到此行业，无法执行候选数量对账。</p>';
    if (nativeThs() && expected.selection_reason === "NO_POINT_IN_TIME_MEMBERSHIP") {
      return '<div class="sector-reconcile unknown"><strong>点时成分不可用，不执行行业候选对账</strong><p>该日期没有此行业的历史成分快照，不能把行业候选数写成 0；实际候选与执行数量保留在未分类桶并对账。</p></div>';
    }
    const actual = {
      qualified_count: rows.filter((row) => flag(row.qualified)).length,
      purchase_candidate_count: rows.filter((row) => flag(row.purchase_candidate)).length,
      target_count: rows.filter((row) => finite(row.target_weight) && num(row.target_weight) > 0).length,
      buy_intent_count: rows.filter((row) => ["BUY", "ADD"].includes(String(row.intent_side || "").toUpperCase())).length,
      order_count: sumField(rows, "order_count"),
      fill_count: sumField(rows, "fill_count"),
    };
    const labels = {
      qualified_count: "合格分数", purchase_candidate_count: "Top-N 候选", target_count: "实际目标",
      buy_intent_count: "买入意图", order_count: "本批订单", fill_count: "本批成交",
    };
    const checks = Object.entries(labels).map(([key, label]) => {
      const want = finite(expected[key]) ? num(expected[key]) : null;
      const got = actual[key];
      const match = want !== null && got !== null && want === got;
      const comparable = want !== null && got !== null;
      return `<li class="${!comparable ? "unknown" : match ? "match" : "mismatch"}"><span>${h(label)}</span><strong>明细 ${h(got === null ? "—" : count(got))}／总览 ${h(want === null ? "—" : count(want))}</strong><small>${!comparable ? "无法比较" : match ? "一致" : "不一致"}</small></li>`;
    }).join("");
    const comparable = Object.keys(labels).filter((key) => finite(expected[key]) && actual[key] !== null);
    const passed = comparable.length && comparable.every((key) => num(expected[key]) === actual[key]);
    return `<div class="sector-reconcile ${passed ? "match" : "warn"}"><strong>${passed ? "候选与执行数量已对账" : "对账结果需核查"}</strong><ul>${checks}</ul><p>Top-N 按 <code>purchase_candidate</code> 标记计，实际目标按 <code>target_weight &gt; 0</code> 计。订单与成交归到原信号批次。</p></div>`;
  }

  function intentLabel(value) {
    return ({ BUY: "买入", ADD: "加仓", REDUCE: "减仓", SELL: "卖出" })[String(value || "").toUpperCase()] || value || "—";
  }

  function renderCandidates(payload, industry) {
    const summary = detailNode.querySelector("[data-sector-candidate-summary]");
    const table = detailNode.querySelector("[data-sector-candidate-table]");
    const status = detailNode.querySelector("[data-sector-candidate-status]");
    if (!summary || !table || !status) return;
    if (payload.status !== "available") {
      summary.innerHTML = "";
      table.innerHTML = empty("此行业候选明细不可用", `${payload.reason || "旧归档没有封存股票候选明细。"} 不会伪造候选、订单或成交。`);
      status.textContent = payload.reason || "候选明细不可用。";
      return;
    }
    const rows = arr(payload.rows).slice().sort((a, b) => {
      const rankA = finite(a.global_rank) ? num(a.global_rank) : Number.POSITIVE_INFINITY;
      const rankB = finite(b.global_rank) ? num(b.global_rank) : Number.POSITIVE_INFINITY;
      return rankA - rankB || String(a.stock || "").localeCompare(String(b.stock || ""), "zh-CN");
    });
    updateDayReason(rows);
    summary.innerHTML = reconciliation(rows, industry) + candidateReasonHtml(rows);
    status.textContent = `${payload.date || local.date || "未注明日期"} · 返回 ${count(rows.length)} 行股票候选账本。`;
    if (!rows.length) {
      table.innerHTML = empty("此行业当日没有候选账本行", "零值原因以选择账本和总览为准，不从其他日期沿用候选。");
      return;
    }
    table.innerHTML = tableRegion(`${industryLabel(sectorFor(industry) || { industry })}候选股票表，可横向滚动`, scrollTable([
      ["股票", "code"], ["全市场排名", "numeric"], ["分数", "numeric"], ["合格"], ["Top-N候选"], ["当前持股", "numeric"],
      ["目标权重", "numeric"], ["意图"], ["选择原因"], ["本批订单", "numeric"], ["本批成交", "numeric"],
    ], rows.map((row) => {
      const query = new URLSearchParams({ symbol: row.stock, backtest_run: local.run, account: "full_pool",
        as_of: payload.date || local.date, overlay: "1" });
      return [
        `<a class="table-button" href="#stock-chart?${query}">${h(row.stock)}</a>`, h(finite(row.global_rank) ? count(row.global_rank) : "—"), h(decimals(row.score, 6)),
        h(row.qualified === null || row.qualified === undefined ? "—" : flag(row.qualified) ? "合格" : "未合格"),
        h(row.purchase_candidate === null || row.purchase_candidate === undefined ? "—" : flag(row.purchase_candidate) ? "Top-N" : "否"),
        h(count(row.current_shares)), h(pct(row.target_weight)), h(intentLabel(row.intent_side)),
        h(selectionReasons[row.selection_reason] || row.selection_reason || (flag(row.purchase_candidate) ? "进入全市场 Top-N（集中度前）" : "—")),
        h(count(row.order_count)), h(count(row.fill_count)),
      ];
    })));
  }

  async function loadCandidates(generation, detailRequest, industry) {
    const run = local.run;
    const params = sectorParams();
    if (local.date) params.set("date", local.date);
    try {
      const payload = await request(`/api/expert/replays/${encodeURIComponent(run)}/sectors/${encodeURIComponent(industry)}/candidates?${params}`, generation);
      if (!current(generation, run) || detailRequest !== local.detailRequest || industry !== local.selected) return;
      renderCandidates(payload, industry);
    } catch (error) {
      if (!current(generation, run) || detailRequest !== local.detailRequest || error.name === "AbortError") return;
      const status = detailNode.querySelector("[data-sector-candidate-status]");
      const table = detailNode.querySelector("[data-sector-candidate-table]");
      if (status) status.textContent = error.message;
      if (table) table.innerHTML = empty("候选股票读取失败", error.message);
    }
  }

  function queueCandidates(generation, detailRequest, industry) {
    const section = detailNode.querySelector("[data-market-candidate-evidence]");
    if (!section) return loadCandidates(generation, detailRequest, industry);
    let requested = false;
    section.addEventListener("toggle", () => {
      if (!section.open || requested) return;
      requested = true;
      const status = section.querySelector("[data-sector-candidate-status]");
      status.textContent = "正在读取候选股票…";
      loadCandidates(generation, detailRequest, industry);
    });
    return Promise.resolve();
  }

  function cleanChartRows(payload) {
    const byDay = new Map();
    for (const row of arr(payload.series)) if (isoDay.test(row?.date)) byDay.set(row.date, row);
    return [...byDay.values()].sort((a, b) => a.date.localeCompare(b.date));
  }

  function renderDailyTable(rows) {
    const target = detailNode.querySelector("[data-sector-daily-table]");
    if (!target || (compactMarket && target.closest("[data-market-daily-evidence]")?.open === false)) return;
    if (!rows.length) {
      target.innerHTML = empty("没有可展示的行业日表", "API 没有返回有效日期行；缺失值不会插值补齐。");
      return;
    }
    target.innerHTML = tableRegion("行业逐日真实数据，可横向滚动", scrollTable([
      ["日期", "code"], ["开", "numeric"], ["高", "numeric"], ["低", "numeric"], ["收", "numeric"], ["MA20", "numeric"], ["MA60", "numeric"],
      ["沪深300同基期", "numeric"], ["成交额", "numeric"], ["成交额MA5", "numeric"], ["成交额MA20", "numeric"], ["活跃度", "numeric"],
      ["MA20上宽度", "numeric"], ["Top-N候选", "numeric"], ["实际目标", "numeric"], ["趋势分", "numeric"],
      [local.chartPayload?.resonance_basis === "ths_native_trend" ? "原生行业趋势" : "市场共振状态"], ["策略确认"], ["选择原因"],
    ], rows.map((row) => [
      h(row.date), h(decimals(row.open, 3)), h(decimals(row.high, 3)), h(decimals(row.low, 3)), h(decimals(row.close, 3)),
      h(decimals(row.ma20, 3)), h(decimals(row.ma60, 3)), h(decimals(row.benchmark_normalized, 3)), h(count(row.sector_amount)),
      h(count(row.amount_ma5)), h(count(row.amount_ma20)), h(decimals(row.activity_ratio, 3)), h(pct(row.breadth_above_ma20)),
      h(count(row.purchase_candidate_count)), h(count(row.target_count)), h(decimals(row.market_trend_score, 0)),
      resonanceHtml(row), h(confirmationText(row)),
      h(selectionReasons[row.selection_reason] || row.selection_reason || "—"),
    ])));
  }

  function csvCell(value) {
    if (value === null || value === undefined) return "";
    const text = typeof value === "object" ? JSON.stringify(value) : String(value);
    return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  }

  function chartWindowRows() {
    const sessions = Number.parseInt(local.chartRange, 10);
    if (!Number.isFinite(sessions)) return local.chartRows;
    if (!compactMarket || !isoDay.test(local.date)) return local.chartRows.slice(-sessions);
    const end = local.chartRows.findLastIndex((row) => row.date <= local.date) + 1;
    return local.chartRows.slice(Math.max(0, end - sessions), end);
  }

  function exportChartCsv(full = false) {
    const rows = full ? local.chartRows : chartWindowRows();
    if (!rows.length || !local.selected) return;
    const columns = ["date", "open", "high", "low", "close", "ma20", "ma60", "benchmark_normalized", "sector_amount", "amount_ma5", "amount_ma20",
      "activity_ratio", "breadth_above_ma20", "purchase_candidate_count", "target_count", "market_trend_score", "resonance_state", "strategy_confirmation", "selection_reason"];
    const layers = ["price", "breadth", "candidates"];
    const lines = [[...columns, ...layers.map((key) => `${key}_status`), "resonance_evidence_status", "resonance_evidence_reason"].join(","), ...rows.map((row) => [
      ...columns.map((key) => csvCell(row[key])), ...layers.map((key) => csvCell(row.availability?.[key])),
      csvCell(row.resonance_evidence?.status), csvCell(row.resonance_evidence?.reason),
    ].join(","))];
    const blob = new Blob(["﻿", lines.join("\r\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    const derived = local.view && local.view !== "archived" ? `-${local.view}` : "";
    const identity = `${local.run}-${local.selected}${derived}`.replace(/[^a-z0-9_.-]+/gi, "_").slice(0, 150);
    anchor.href = url;
    anchor.download = `${identity || "sector-chart"}-${full ? "full-chart" : "chart"}.csv`;
    anchor.hidden = true;
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 0);
  }

  function renderChartDownloads(payload) {
    const target = detailNode.querySelector("[data-sector-chart-downloads]");
    if (!target) return;
    const links = downloadLinks(payload.downloads, ["chart_csv", "selection_candidates", "report"]);
    const windowExport = local.chartRows.length
      ? '<button type="button" class="table-button sector-download" data-sector-export>导出当前区间 CSV</button>' : "";
    const fullExport = local.chartRows.length && !payload.downloads?.chart_csv && local.view && local.view !== "archived"
      ? '<button type="button" class="table-button sector-download" data-sector-export="full">导出完整区间 CSV</button>' : "";
    target.innerHTML = windowExport + fullExport + links;
  }

  function legendHtml(items) {
    return `<div class="sector-chart-legend" aria-label="图例">${items.map(([label, tone, mark = "line"]) => `<span><i class="${mark} ${tone}" aria-hidden="true"></i>${h(label)}</span>`).join("")}</div>`;
  }

  function lineData(rows, key, valid = finite) {
    return rows.map((row) => valid(row[key]) ? { time: row.date, value: num(row[key]) } : { time: row.date });
  }

  function constantData(rows, value) { return rows.map((row) => ({ time: row.date, value })); }

  function candleData(rows) {
    return rows.map((row) => {
      const values = ["open", "high", "low", "close"].map((key) => num(row[key]));
      const valid = values.every((value) => Number.isFinite(value) && value > 0) &&
        values[2] <= Math.min(values[0], values[3]) && values[1] >= Math.max(values[0], values[3]) && values[2] <= values[1];
      return valid ? { time: row.date, open: values[0], high: values[1], low: values[2], close: values[3] } : { time: row.date };
    });
  }

  function primaryValue(kind, row) {
    if (!row) return NaN;
    if (kind === "price") return candleData([row])[0].close;
    if (kind === "amount") return nonNegative(row.sector_amount) ? num(row.sector_amount) : NaN;
    if (kind === "activity") return nonNegative(row.activity_ratio) ? num(row.activity_ratio) : NaN;
    if (kind === "breadth") return nonNegative(row.breadth_above_ma20) ? num(row.breadth_above_ma20) : NaN;
    if (kind === "candidates") {
      if (!nonNegative(row.purchase_candidate_count) && !nonNegative(row.target_count)) return NaN;
      return Math.max(nonNegative(row.purchase_candidate_count) ? num(row.purchase_candidate_count) : 0, nonNegative(row.target_count) ? num(row.target_count) : 0);
    }
    if (kind === "trend") return finite(row.market_trend_score) ? num(row.market_trend_score) : NaN;
    return NaN;
  }

  function evidenceNote(kind, row) {
    if (kind === "trend" && row.resonance_evidence) return resonanceDisplay(row).detail || "";
    const layer = ["amount", "activity", "trend"].includes(kind) ? "price" : kind;
    const status = row.availability?.[layer];
    if (status === "membership_unavailable") return selectionReasons.NO_POINT_IN_TIME_MEMBERSHIP;
    if (status !== "missing") return "";
    if (layer === "price") return "该日无封存行业行情。";
    if (layer === "breadth") return "该日无可核验的 MA20 行业宽度。";
    return metricReason(row.selection_reason, "该日无可核验的行业候选与目标。");
  }

  function readoutFields(kind) {
    const amount = (value) => count(value);
    return ({
      price: [
        ["开", (row) => decimals(row.open, 3)], ["高", (row) => decimals(row.high, 3)], ["低", (row) => decimals(row.low, 3)], ["收", (row) => decimals(row.close, 3)],
        ["MA20", (row) => decimals(row.ma20, 3)], ["MA60", (row) => decimals(row.ma60, 3)], ["沪深300同基期", (row) => decimals(row.benchmark_normalized, 3)],
      ],
      amount: [["板块成交额", (row) => amount(row.sector_amount)], ["MA5", (row) => amount(row.amount_ma5)], ["MA20", (row) => amount(row.amount_ma20)]],
      activity: [["活跃度 MA5／MA20", (row) => decimals(row.activity_ratio, 3)], ["参考线", () => "1.000"]],
      breadth: [["MA20上成分比例", (row) => pct(row.breadth_above_ma20)],
        ...(nativeThs() ? [] : [["+1 阈值", () => "60.00%"], ["-1 阈值", () => "40.00%"]])],
      candidates: [["Top-N购买候选", (row) => count(row.purchase_candidate_count)], ["实际目标", (row) => count(row.target_count)],
        ["选择原因", (row) => evidenceNote("candidates", row) || selectionReasons[row.selection_reason] || row.selection_reason || "—"],
        ["策略确认", confirmationText]],
      trend: [["市场趋势分", (row) => finite(row.market_trend_score) ? `${num(row.market_trend_score) > 0 ? "+" : ""}${decimals(row.market_trend_score, 0)}` : "—"],
        ["市场状态", (row) => resonanceDisplay(row).label], ["策略确认", confirmationText]],
    })[kind] || [];
  }

  function fillReadout(record, day) {
    const row = record.rows.get(day);
    record.readout.replaceChildren();
    const date = document.createElement("strong");
    date.textContent = day || "无日期";
    record.readout.append(date);
    if (!row) {
      const missing = document.createElement("span");
      missing.textContent = "该日无记录";
      record.readout.append(missing);
      return;
    }
    const evidence = evidenceNote(record.kind, row);
    const fields = readoutFields(record.kind);
    if (evidence && record.kind !== "candidates") fields.push(["证据", () => evidence]);
    for (const [label, value] of fields) {
      const item = document.createElement("span");
      item.className = "sector-readout-item";
      const name = document.createElement("small");
      name.textContent = label;
      const number = document.createElement("b");
      number.textContent = value(row);
      item.append(name, number);
      record.readout.append(item);
    }
  }

  function updateReadouts(day, synchronize = true, source = null) {
    if (!isoDay.test(day)) return;
    local.readoutDay = day;
    for (const record of local.charts) fillReadout(record, day);
    if (!synchronize || local.syncing) return;
    local.syncing = true;
    try {
      for (const record of local.charts) {
        if (record === source || !record.primary) continue;
        const row = record.rows.get(day);
        const value = primaryValue(record.kind, row);
        const series = typeof record.primary === "function" ? record.primary(day) : record.primary;
        if (finite(value) && series) record.chart.setCrosshairPosition(value, day, series);
        else record.chart.clearCrosshairPosition();
      }
    } catch { /* A missing custom point must not break the shared readout. */ }
    finally { local.syncing = false; }
  }

  function fillTooltip(record, day) {
    const row = record.rows.get(day);
    record.tooltip.replaceChildren();
    const heading = document.createElement("strong");
    heading.textContent = day;
    record.tooltip.append(heading);
    if (!row) return;
    const evidence = evidenceNote(record.kind, row);
    const fields = readoutFields(record.kind);
    if (evidence && record.kind !== "candidates") fields.push(["证据", () => evidence]);
    for (const [label, value] of fields) {
      const line = document.createElement("div");
      const name = document.createElement("span");
      name.textContent = label;
      const number = document.createElement("b");
      number.textContent = value(row);
      line.append(name, number);
      record.tooltip.append(line);
    }
  }

  function showTooltip(record, day, event = null) {
    if (!day || !record.rows.has(day)) { record.tooltip.hidden = true; return; }
    fillTooltip(record, day);
    record.tooltip.hidden = false;
    const rect = record.frame.getBoundingClientRect();
    const hostRect = record.host.getBoundingClientRect();
    const x = event ? event.clientX - rect.left : hostRect.left - rect.left + hostRect.width / 2;
    const y = event ? event.clientY - rect.top : 18;
    const left = Math.max(8, Math.min(x + 14, rect.width - record.tooltip.offsetWidth - 8));
    const top = Math.max(8, Math.min(y + 14, rect.height - record.tooltip.offsetHeight - 8));
    record.tooltip.style.left = `${left}px`;
    record.tooltip.style.top = `${top}px`;
  }

  function wireChart(record) {
    record.chart.subscribeCrosshairMove((param) => {
      if (local.syncing || local.keyboardReadout) return;
      const day = chartDate(param.time);
      if (day) updateReadouts(day, true, record);
    });
    record.chart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
      if (!range || local.syncingRange) return;
      local.syncingRange = true;
      try {
        for (const other of local.charts) {
          if (other !== record && (!compactMarket || (other.firstDay === record.firstDay && other.lastDay === record.lastDay))) {
            other.chart.timeScale().setVisibleLogicalRange(range);
          }
        }
      } catch { /* Different missing-data patterns can limit synchronization. */ }
      finally { local.syncingRange = false; }
    });
    function showPointerDay(event) {
      if (local.keyboardReadout && event.type === "pointermove" && event.pointerType === "mouse"
          && !event.movementX && !event.movementY) return;
      local.keyboardReadout = false;
      const rect = record.host.getBoundingClientRect();
      const day = chartDate(record.chart.timeScale().coordinateToTime(event.clientX - rect.left));
      if (!day) { record.tooltip.hidden = true; return; }
      updateReadouts(day, true, record);
      showTooltip(record, day, event);
    }
    record.host.addEventListener("pointermove", showPointerDay);
    record.host.addEventListener("pointerdown", showPointerDay);
    record.host.addEventListener("pointerleave", () => { record.tooltip.hidden = true; });
    record.host.addEventListener("focus", () => {
      const day = record.rows.has(local.readoutDay) ? local.readoutDay : record.lastDay;
      if (day) { updateReadouts(day, true, record); showTooltip(record, day); }
    });
    record.host.addEventListener("blur", () => { record.tooltip.hidden = true; });
    record.host.addEventListener("keydown", (event) => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
      event.preventDefault();
      local.keyboardReadout = true;
      const days = (compactMarket ? record.plotRows : chartWindowRows()).map((row) => row.date);
      const currentDay = local.readoutDay || days.at(-1);
      const index = Math.max(0, days.indexOf(currentDay));
      const next = event.key === "Home" ? 0 : event.key === "End" ? days.length - 1 : Math.max(0, Math.min(days.length - 1, index + (event.key === "ArrowRight" ? 1 : -1)));
      if (days[next]) { updateReadouts(days[next], true, record); showTooltip(record, days[next]); }
    });
  }

  function lineSeries(chart, data, color, options = {}) {
    const settings = {
      color, lineWidth: options.lineWidth || 2, lineStyle: options.lineStyle ?? window.LightweightCharts.LineStyle.Solid,
      lineType: options.lineType ?? window.LightweightCharts.LineType.Simple,
      priceLineVisible: false, lastValueVisible: options.lastValueVisible !== false, crosshairMarkerRadius: 4,
      ...(options.priceFormat ? { priceFormat: options.priceFormat } : {}),
      ...(options.autoscaleInfoProvider ? { autoscaleInfoProvider: options.autoscaleInfoProvider } : {}),
    };
    if (compactMarket) {
      const blocks = [];
      let block = null;
      for (const point of data) {
        if (!("value" in point)) { block = null; continue; }
        if (!block) { block = []; blocks.push(block); }
        block.push(point);
      }
      if (blocks.length > 1 || blocks[0]?.length === 1) {
        const byDay = new Map();
        for (const [index, points] of blocks.entries()) {
          const series = chart.addLineSeries({ ...settings, pointMarkersVisible: points.length === 1,
            lastValueVisible: settings.lastValueVisible && index === blocks.length - 1 });
          const days = new Map(points.map((point) => [point.time, point]));
          for (const point of points) byDay.set(point.time, series);
          series.setData(index ? points : data.map(({ time }) => days.get(time) || { time }));
        }
        return (day) => byDay.get(day);
      }
    }
    const series = chart.addLineSeries(settings);
    series.setData(data);
    return series;
  }

  function addResonanceMarkers(series, rows) {
    const markers = [];
    let previous = "";
    const validDates = new Set(candleData(rows).filter((point) => positive(point.close)).map((point) => point.time));
    for (const row of rows) {
      const kind = resonanceKind(row.resonance_state);
      if (kind && kind !== previous && validDates.has(row.date)) {
        markers.push({ time: row.date, position: kind === "up" ? "belowBar" : "aboveBar", color: kind === "up" ? colors.danger : colors.teal,
          shape: kind === "up" ? "arrowUp" : "arrowDown", text: kind === "up" ? "强上升" : "强下降", size: 1 });
      }
      previous = kind;
    }
    if (markers.length && typeof series.setMarkers === "function") series.setMarkers(markers);
  }

  function groupedBarsView() {
    let bars = [];
    let barSpacing = 8;
    return {
      defaultOptions() {
        return { ...window.LightweightCharts.customSeriesDefaultOptions, priceFormat: { type: "price", precision: 0, minMove: 1 }, lastValueVisible: false, priceLineVisible: false };
      },
      priceValueBuilder(data) {
        const candidate = nonNegative(data?.purchase) ? num(data.purchase) : 0;
        const target = nonNegative(data?.target) ? num(data.target) : 0;
        return [0, candidate, target];
      },
      isWhitespace(data) { return !nonNegative(data?.purchase) && !nonNegative(data?.target); },
      renderer() {
        return {
          draw(target, priceToCoordinate) {
            target.useBitmapCoordinateSpace(({ context, horizontalPixelRatio, verticalPixelRatio }) => {
              const zero = priceToCoordinate(0);
              if (zero === null || !Number.isFinite(zero)) return;
              const pairWidth = Math.max(2, Math.floor(barSpacing * horizontalPixelRatio * 0.78));
              const gap = Math.max(2, Math.round(2 * horizontalPixelRatio));
              const width = Math.max(1, Math.floor((pairWidth - gap) / 2));
              for (const bar of bars) {
                const candidate = nonNegative(bar.originalData?.purchase) ? num(bar.originalData.purchase) : null;
                const targetValue = nonNegative(bar.originalData?.target) ? num(bar.originalData.target) : null;
                const center = Math.round(bar.x * horizontalPixelRatio);
                const baseline = Math.round(zero * verticalPixelRatio);
                const entries = [[candidate, colors.teal, center - gap / 2 - width], [targetValue, colors.amber, center + gap / 2]];
                for (const [value, color, left] of entries) {
                  if (value === null) continue;
                  context.fillStyle = color;
                  if (value === 0) {
                    context.fillRect(Math.round(left), baseline - 1, width, 2);
                    continue;
                  }
                  const coordinate = priceToCoordinate(value);
                  if (coordinate === null || !Number.isFinite(coordinate)) continue;
                  const top = Math.round(coordinate * verticalPixelRatio);
                  context.fillRect(Math.round(left), Math.min(top, baseline), width, Math.max(1, Math.abs(baseline - top)));
                }
              }
            });
          },
        };
      },
      update(data) { bars = data.bars; barSpacing = data.barSpacing; },
    };
  }

  function buildPrice(record) {
    const chart = record.chart;
    const candle = chart.addCandlestickSeries({ upColor: colors.danger, downColor: colors.teal, borderVisible: false,
      wickUpColor: colors.danger, wickDownColor: colors.teal, priceLineVisible: false, lastValueVisible: true });
    candle.setData(candleData(record.plotRows));
    addResonanceMarkers(candle, record.plotRows);
    lineSeries(chart, lineData(record.plotRows, "ma20", positive), colors.amber, { lastValueVisible: false });
    lineSeries(chart, lineData(record.plotRows, "ma60", positive), colors.slate, { lineStyle: window.LightweightCharts.LineStyle.Dashed, lastValueVisible: false });
    lineSeries(chart, lineData(record.plotRows, "benchmark_normalized", positive), colors.muted, { lineStyle: window.LightweightCharts.LineStyle.Dotted, lastValueVisible: false });
    record.primary = candle;
  }

  function buildAmount(record) {
    const histogram = record.chart.addHistogramSeries({ color: colors.teal, priceLineVisible: false, lastValueVisible: true, priceFormat: { type: "volume" } });
    histogram.setData(lineData(record.plotRows, "sector_amount", nonNegative));
    lineSeries(record.chart, lineData(record.plotRows, "amount_ma5", nonNegative), colors.amber, { lastValueVisible: false, priceFormat: { type: "volume" } });
    lineSeries(record.chart, lineData(record.plotRows, "amount_ma20", nonNegative), colors.slate, { lineStyle: window.LightweightCharts.LineStyle.Dashed, lastValueVisible: false, priceFormat: { type: "volume" } });
    record.primary = histogram;
  }

  function buildActivity(record) {
    record.primary = lineSeries(record.chart, lineData(record.plotRows, "activity_ratio", nonNegative), colors.teal);
    lineSeries(record.chart, constantData(record.plotRows, 1), colors.amber, { lineStyle: window.LightweightCharts.LineStyle.Dashed, lineWidth: 1, lastValueVisible: false });
  }

  function buildBreadth(record) {
    const priceFormat = { type: "custom", minMove: 0.01, formatter: (value) => `${(value * 100).toFixed(0)}%` };
    record.primary = lineSeries(record.chart, lineData(record.plotRows, "breadth_above_ma20", nonNegative), colors.teal, { priceFormat });
    if (!nativeThs()) {
      lineSeries(record.chart, constantData(record.plotRows, 0.6), colors.amber, { lineStyle: window.LightweightCharts.LineStyle.Dashed, lineWidth: 1, lastValueVisible: false, priceFormat });
      lineSeries(record.chart, constantData(record.plotRows, 0.4), colors.danger, { lineStyle: window.LightweightCharts.LineStyle.Dashed, lineWidth: 1, lastValueVisible: false, priceFormat });
    }
    record.chart.priceScale().applyOptions({ scaleMargins: { top: 0.12, bottom: 0.12 } });
  }

  function buildCandidates(record) {
    const data = record.plotRows.map((row) => {
      const purchase = nonNegative(row.purchase_candidate_count) ? num(row.purchase_candidate_count) : null;
      const target = nonNegative(row.target_count) ? num(row.target_count) : null;
      if (purchase === null && target === null) return { time: row.date };
      return { time: row.date, value: Math.max(purchase || 0, target || 0), purchase, target };
    });
    const series = record.chart.addCustomSeries(groupedBarsView(), { lastValueVisible: false, priceLineVisible: false });
    series.setData(data);
    record.primary = series;
  }

  function buildTrend(record) {
    record.primary = lineSeries(record.chart, lineData(record.plotRows, "market_trend_score"), colors.teal,
      { lineType: window.LightweightCharts.LineType.WithSteps, priceFormat: { type: "price", precision: 0, minMove: 1 },
        autoscaleInfoProvider: () => ({ priceRange: { minValue: -3.5, maxValue: 3.5 } }) });
    lineSeries(record.chart, constantData(record.plotRows, 0), colors.muted, { lineStyle: window.LightweightCharts.LineStyle.Dashed, lineWidth: 1, lastValueVisible: false,
      priceFormat: { type: "price", precision: 0, minMove: 1 } });
  }

  function chartSpecs() {
    const native = nativeThs();
    const replayBreadth = local.chartPayload?.breadth_scope === "point_in_time_replay_universe";
    return [
      { kind: "price", title: native ? "1 · 同花顺原生行业指数 K 线与沪深300（共同基期）" : "1 · 等权后复权合成 K 线与沪深300（共同基期）",
        note: native ? "真实行业指数 OHLC；MA20／MA60 与归一化沪深300共用同一价格轴。原生口径仅评估行业趋势。" : "合成指数不可交易；MA20／MA60 与归一化沪深300共用同一价格轴。箭头明确标出强共振状态起点，逐日状态见下表。",
        legend: [[native ? "同花顺行业K线 · 上涨／下跌" : "合成K线 · 上涨／下跌", "teal", "candle"], ["MA20", "amber"], ["MA60", "slate", "dash"], ["沪深300同基期", "muted", "dot"]], build: buildPrice },
      { kind: "amount", title: "2 · 板块成交额与均线", note: "成交额放大只表示交易活跃，不代表真实资金净流入。柱、MA5 和 MA20 均为同一成交额单位。",
        legend: [["板块成交额", "teal", "bar"], ["成交额 MA5", "amber"], ["成交额 MA20", "slate", "dash"]], build: buildAmount },
      { kind: "activity", title: "3 · 交易活跃度", note: native ? "activity_ratio = 成交额 MA5／MA20；仅描述活跃程度，不单独构成强共振。" : "activity_ratio = 成交额 MA5／MA20；大于等于 1 才满足强共振的活跃度条件。",
        legend: [["活跃度", "teal"], ["1.0 参考线", "amber", "dash"]], build: buildActivity },
      { kind: "breadth", title: replayBreadth ? "4 · 回测股票池行业宽度" : "4 · 板块宽度",
        note: replayBreadth ? "分母为该日点时行业成分中可计算 MA20 的回测股票。缺少点时成分或有效行情的日期留空。"
          : native ? "仅在有点时成分和有效个股观察的日期显示可核验宽度。" : "宽度为个股位于各自 MA20 之上的比例，60% 为 +1 阈值，40% 为 -1 阈值。",
        legend: [["MA20上成分比例", "teal"], ...(native ? [] : [["+1 阈值 60%", "amber", "dash"], ["-1 阈值 40%", "danger", "dash"]])], build: buildBreadth },
      { kind: "candidates", title: "5 · Top-N 购买候选与实际目标（分组柱）", note: "候选在集中度约束前，目标在约束后。基线上的短线表示账本确认为 0 的数值，缺证据的日期留空。",
        legend: [["Top-N购买候选", "teal", "bar"], ["实际目标", "amber", "bar"]], build: buildCandidates },
      { kind: "trend", title: "6 · 市场趋势分与策略确认", note: native ? "原生趋势分由价格与20日相对强度构成，范围为 -2 至 +2。回测池宽度单列，完整共振未评估。" : "趋势分固定为 -3 至 +3 的阶梯线；策略确认单独读取，不改变市场趋势分。",
        legend: [["市场趋势分", "teal"], ["0 参考线", "muted", "dash"]], build: buildTrend },
    ];
  }

  const marketChartGroups = {
    market: ["price", "amount"], participation: ["activity", "breadth"], strategy: ["candidates", "trend"],
  };

  function createChartRecord(host, spec, plotRows, dimensions) {
    const frame = host.closest(".sector-chart-frame");
    const readout = frame.parentElement.querySelector(".sector-chart-readout");
    const tooltip = frame.querySelector(".sector-tooltip");
    const chart = window.LightweightCharts.createChart(host, {
      autoSize: !compactMarket,
      ...(compactMarket ? dimensions : {}),
      ...chartThemeOptions(),
      rightPriceScale: { ...chartThemeOptions().rightPriceScale, scaleMargins: { top: 0.12, bottom: 0.14 } },
      timeScale: { ...chartThemeOptions().timeScale,
        rightOffset: compactMarket ? 0 : 2,
        barSpacing: compactMarket ? dimensions.width / plotRows.length : 8,
      },
      localization: { locale: "zh-CN" },
    });
    const firstDay = plotRows[0].date;
    const lastDay = plotRows.at(-1).date;
    const record = { kind: spec.kind, chart, host, frame, readout, tooltip, primary: null,
      firstDay, lastDay, plotRows, dimensions, rows: new Map(plotRows.map((row) => [row.date, row])) };
    local.charts.push(record);
    spec.build(record);
    if (!compactMarket) chart.timeScale().fitContent();
    else {
      const scale = chart.timeScale();
      const markReady = () => {
        if (!host.isConnected || host.style.visibility !== "hidden") return;
        const range = scale.getVisibleRange();
        if (!range || chartDate(range.from) !== firstDay || chartDate(range.to) !== lastDay) return;
        host.style.visibility = "";
        host.removeAttribute("aria-busy");
      };
      scale.subscribeVisibleTimeRangeChange(markReady);
      scale.subscribeSizeChange(markReady);
    }
    wireChart(record);
    return record;
  }

  function setRangeReadout(rows) {
    const range = detailNode.querySelector("[data-sector-chart-window]");
    if (range) range.textContent = rows.length ? `图表区间 ${rows[0].date} 至 ${rows.at(-1).date} · ${count(rows.length)} 个交易日`
      : "当前图表窗口无交易日";
  }

  function coverageBrief(spec, valid, visibleRows) {
    const validSpan = valid.length ? ` · ${valid[0].date}${valid.length > 1 ? ` 至 ${valid.at(-1).date}` : ""}` : "";
    const zeroDay = spec.kind === "candidates" && visibleRows.find((row) => row.date === local.date);
    const zero = zeroDay && num(zeroDay.purchase_candidate_count) === 0 && num(zeroDay.target_count) === 0;
    const benchmarkOnly = spec.kind === "price" && !valid.length && visibleRows.some((row) => positive(row.benchmark_normalized));
    const detail = zero ? ` · ${local.date} 候选 0、实际目标 0 · ${metricReason(zeroDay.selection_reason, confirmationText(zeroDay))}`
      : benchmarkOnly ? " · 行业行情缺失，当前仅可绘制沪深300" : "";
    return `<p class="sector-chart-coverage">有效 ${count(valid.length)} / ${count(visibleRows.length)} 个交易日${h(validSpan + detail)}</p>`;
  }

  function compactEvidence(spec, rows, zero, reason) {
    const fields = spec.kind === "candidates" ? readoutFields("candidates").slice(0, 3) : readoutFields(spec.kind).slice(0, 1);
    const table = rows.length <= 8 ? tableRegion(`${spec.title}有效日明细`, scrollTable(
      [["日期"], ...fields.map(([label]) => [label])],
      rows.map((row) => [h(row.date), ...fields.map(([, value]) => h(value(row)))]),
    )) : "";
    return `<div class="sector-chart-evidence"><p>${zero ? "已核验的日期内，候选与实际目标均为 0。" : h(reason || "当前时间窗的有效交易日较少。")}</p>
      ${table}<button type="button" class="button button-quiet" data-sector-evidence-range="${spec.kind}" data-evidence-window="valid">查看有效区间图</button>
      <button type="button" class="button button-quiet" data-sector-evidence-range="${spec.kind}" data-evidence-window="window">按当前时间窗绘图</button></div>`;
  }

  function renderChartCard(spec, visibleRows, messages) {
    const valid = visibleRows.filter((row) => finite(primaryValue(spec.kind, row)));
    const zero = spec.kind === "candidates" && valid.length > 0 && valid.every((row) =>
      num(row.purchase_candidate_count) === 0 && num(row.target_count) === 0);
    const sparse = valid.length > 0 && valid.length <= 8 && (valid.length <= 2 || valid.length * 3 <= visibleRows.length);
    const canSummarize = compactMarket && (sparse || zero);
    const evidenceWindow = canSummarize ? local.evidenceWindows.get(spec.kind) : "";
    const first = valid[0]?.date;
    const last = valid.at(-1)?.date;
    const plotRows = evidenceWindow === "valid" ? visibleRows.filter((row) => row.date >= first && row.date <= last)
      : compactMarket ? visibleRows : local.chartRows;
    const drawable = valid.length > 0 || (spec.kind === "price" && visibleRows.some((row) => positive(row.benchmark_normalized)));
    const coverage = compactMarket ? coverageBrief(spec, valid, visibleRows) : "";
    let content = empty("此面板暂无可绘制数据", messages[spec.kind] || "当前窗口内此指标没有可核验的数值。");
    if (canSummarize && !evidenceWindow) {
      const reason = local.chartPayload?.coverage?.[spec.kind]?.reason ? messages[spec.kind] : "";
      content = compactEvidence(spec, valid, zero, reason);
    }
    else if (drawable) {
      const controls = canSummarize ? `<div class="sector-chart-evidence"><p>${evidenceWindow === "valid" ? `图示有效区间 ${first} 至 ${last}` : "图示为当前时间窗"}</p>
        <button type="button" class="button button-quiet" data-sector-evidence-range="${spec.kind}">返回证据明细</button></div>` : "";
      content = controls + legendHtml(spec.legend) +
        `<div class="sector-chart-readout" id="${instanceId}-readout-${spec.kind}" aria-label="${h(spec.title)}当前日期读数"></div><div class="sector-chart-frame"><div class="sector-chart-host" data-chart-host="${spec.kind}" tabindex="0" role="group"${compactMarket ? ' style="visibility:hidden" aria-busy="true"' : ""} aria-label="${h(spec.title)}。左右方向键逐日读取，Home 和 End 跳转首尾。" aria-describedby="${instanceId}-readout-${spec.kind}"></div><div class="sector-tooltip" role="tooltip" hidden></div></div>`;
    }
    return { spec, plotRows, markup: `<section class="sector-chart-card" data-chart-card="${spec.kind}"><div class="sector-chart-card-head"><h5>${h(spec.title)}</h5><p>${h(spec.note)}</p></div>${coverage}${content}</section>` };
  }

  function renderCharts() {
    destroyCharts();
    const host = detailNode.querySelector("[data-sector-charts]");
    if (!host) return;
    host.removeAttribute("aria-busy");
    if (!local.chartRows.length) {
      host.innerHTML = empty("没有可绘制的行业序列", "null、NaN 和无效价格关系不会转换为零；请核对下方 API 原始行。");
      return;
    }
    if (!window.LightweightCharts) {
      host.innerHTML = empty("图表库加载失败", "六个面板无法绘制，但下方行业日表仍提供全部真实数值。");
      return;
    }
    const visibleRows = chartWindowRows();
    setRangeReadout(visibleRows);
    if (!visibleRows.length) {
      host.innerHTML = empty("当前图表窗口无交易日", "可切回完整回测区间查看行业历史。");
      return;
    }
    const group = marketChartGroups[detailNode.dataset.chartGroup] || marketChartGroups.market;
    const specs = chartSpecs().filter((spec) => !compactMarket || group.includes(spec.kind));
    const messages = {
      breadth: metricReason(local.chartPayload?.coverage?.breadth?.reason, "当前窗口缺少可核验的点时成分或宽度证据。"),
      candidates: metricReason(local.chartPayload?.coverage?.candidates?.reason, "当前窗口内该行业无可核验的候选与目标。"),
    };
    const cards = specs.map((spec) => renderChartCard(spec, visibleRows, messages));
    host.innerHTML = cards.map(({ markup }) => markup).join("");
    const mounts = cards.map((card) => ({ ...card, node: host.querySelector(`[data-chart-host="${card.spec.kind}"]`) }))
      .filter(({ node }) => node);
    function mountCharts() {
      let updated = false;
      local.syncingRange = true;
      try {
        for (const { node, spec, plotRows } of mounts) {
          const width = node.clientWidth;
          const height = node.clientHeight;
          if (!node.isConnected || (compactMarket && (!width || !height))) continue;
          const record = local.charts.find((item) => item.host === node);
          if (record) {
            if (width === record.dimensions.width && height === record.dimensions.height) continue;
            record.chart.resize(width, height, true);
            record.dimensions = { width, height };
          } else {
            try { createChartRecord(node, spec, plotRows, { width, height }); }
            catch (error) {
              const partial = local.charts.find((item) => item.host === node);
              if (partial) {
                partial.chart.remove();
                local.charts = local.charts.filter((item) => item !== partial);
              }
              node.closest(".sector-chart-card").innerHTML =
                empty(`${spec.title}暂不可绘制`, `${error.message}。可使用行业日表核对数值。`);
            }
          }
          updated = true;
        }
        if (updated) applyChartRange(visibleRows);
      } finally {
        local.syncingRange = false;
      }
      if (updated) {
        const requestedDay = local.readoutDay || local.date;
        const initialDay = visibleRows.some((row) => row.date === requestedDay) ? requestedDay : visibleRows.at(-1).date;
        updateReadouts(initialDay, false);
      }
    }
    mountCharts();
    if (compactMarket && mounts.length && typeof ResizeObserver === "function") {
      local.chartObserver = new ResizeObserver(mountCharts);
      for (const { node } of mounts) if (node.isConnected) local.chartObserver.observe(node);
    }
  }

  function applyChartRange(rows) {
    for (const record of local.charts) {
      const from = compactMarket ? record.firstDay : rows[0].date;
      const to = compactMarket ? record.lastDay : rows.at(-1).date;
      if (from === to) record.chart.timeScale().fitContent();
      else record.chart.timeScale().setVisibleRange({ from, to });
    }
  }

  function setChartRange(value) {
    if (!local.chartRows.length || !["all", "60", "20"].includes(value) || value === local.chartRange) return;
    local.chartRange = value;
    local.evidenceWindows.clear();
    for (const button of detailNode.querySelectorAll("[data-sector-range]")) {
      button.setAttribute("aria-pressed", String(button.dataset.sectorRange === value));
    }
    const rows = chartWindowRows();
    renderDailyTable(rows);
    renderCharts();
  }

  async function loadChart(generation, detailRequest, industry) {
    const run = local.run;
    const params = sectorParams();
    const range = effectiveRange();
    if (isoDay.test(range.start)) params.set("start", range.start);
    if (isoDay.test(range.end)) params.set("end", range.end);
    const status = detailNode.querySelector("[data-sector-chart-status]");
    try {
      const payload = await request(`/api/expert/replays/${encodeURIComponent(run)}/sectors/${encodeURIComponent(industry)}/chart?${params}`, generation);
      if (!current(generation, run) || detailRequest !== local.detailRequest || industry !== local.selected) return;
      destroyCharts();
      local.chartPayload = payload;
      local.chartRows = cleanChartRows(payload);
      const heading = detailNode.querySelector(".sector-detail-head h3");
      if (heading) heading.textContent = industryLabel({ industry: payload.industry || industry, industry_name: payload.industry_name });
      renderChartDownloads(payload);
      renderDailyTable(chartWindowRows());
      if (status) {
        const source = payload.provider === "ths_fuyao" ? "同花顺原生行业指数" : "等权后复权合成";
        const start = payload.start || local.chartRows[0]?.date || range.start;
        const end = payload.end || local.chartRows.at(-1)?.date || range.end;
        const window = start && end ? `回测区间 ${start} 至 ${end} · ${count(local.chartRows.length)} 个交易日` : "";
        const chosen = local.chartRows.find((row) => row.date === local.date);
        const missingOnDay = compactMarket && local.chartRows.length && isoDay.test(local.date) && !finite(primaryValue("price", chosen))
          ? `${local.date} 缺少封存行业行情，仍可查看历史走势` : "";
        status.textContent = [window, payload.status === "available" ? source : payload.reason || "旧归档未封存行业图表。",
          layerCoverage(payload), missingOnDay].filter(Boolean).join(" · ");
      }
      if (!local.chartRows.length) {
        const charts = detailNode.querySelector("[data-sector-charts]");
        if (charts) { charts.removeAttribute("aria-busy"); charts.innerHTML = empty("此行业图表不可用", `${payload.reason || "旧归档未封存行业图表。"} 不会用最新行情伪造历史序列。`); }
        return;
      }
      renderCharts();
    } catch (error) {
      if (!current(generation, run) || detailRequest !== local.detailRequest || error.name === "AbortError") return;
      destroyCharts();
      if (status) status.textContent = error.message;
      const charts = detailNode.querySelector("[data-sector-charts]");
      if (charts) { charts.removeAttribute("aria-busy"); charts.innerHTML = empty("行业图表读取失败", error.message); }
      const daily = detailNode.querySelector("[data-sector-daily-table]");
      if (daily) daily.innerHTML = empty("行业日表读取失败", error.message);
    }
  }

  function loadDetail() {
    if (!local.selected || !local.run) return Promise.resolve();
    const industry = local.selected;
    const generation = local.generation;
    const detailRequest = ++local.detailRequest;
    destroyCharts();
    local.chartPayload = null;
    local.chartRows = [];
    const key = `${local.run}#${local.view}`;
    const sameArchive = compactMarket && local.chartContext?.key === key;
    if (!sameArchive) {
      local.chartRange = "all";
      local.evidenceWindows.clear();
      delete detailNode.dataset.chartGroup;
    } else if (local.chartContext.industry !== industry || local.chartContext.date !== local.date) {
      local.evidenceWindows.clear();
    }
    if (!sameArchive || local.chartContext.date !== local.date) local.readoutDay = compactMarket ? local.date : "";
    local.chartContext = { key, industry, date: local.date };
    detailSkeleton(industry);
    for (const button of detailNode.querySelectorAll("[data-sector-range]")) {
      button.setAttribute("aria-pressed", String(button.dataset.sectorRange === local.chartRange));
    }
    renderOverview();
    return Promise.all([loadChart(generation, detailRequest, industry), queueCandidates(generation, detailRequest, industry)]);
  }

  function clear() {
    invalidate();
    destroyCharts();
    local.run = "";
    local.overview = null;
    local.endOverview = null;
    local.report = null;
    local.dates = [];
    local.date = "";
    local.view = "";
    local.selected = "";
    local.chartPayload = null;
    local.chartRows = [];
    local.readoutDay = "";
    root.hidden = true;
    root.removeAttribute("aria-busy");
    overviewNode.removeAttribute("aria-busy");
    overviewNode.classList.remove("sector-loading");
    viewControl.hidden = true;
    viewInput.replaceChildren();
    statusNode.textContent = "";
    dateInput.value = "";
    if (dateInput.tagName === "SELECT") {
      dateInput.replaceChildren();
      dateInput.disabled = true;
    }
    dateInput.removeAttribute("min");
    dateInput.removeAttribute("max");
    dateInput.removeAttribute("list");
    $("#sector-date-options")?.remove();
    summaryNode.replaceChildren();
    overviewNode.replaceChildren();
    detailNode.replaceChildren();
    downloadsNode.replaceChildren();
    if (marketSummaryNode) marketSummaryNode.hidden = true;
    marketSummaryContent?.replaceChildren();
    if (marketSummaryDate) marketSummaryDate.textContent = "等待结果";
  }

  function show(runId, accounts, report, initial = {}) {
    if (!runId || !accounts?.full_pool) { clear(); return Promise.resolve(); }
    clear();
    local.run = String(runId);
    local.report = report || null;
    local.date = isoDay.test(initial.date) ? initial.date : "";
    local.view = viewId(initial.view);
    local.selected = initial.industry ? String(initial.industry) : "";
    local.sort = normalizeSort(sortInput.value);
    root.hidden = false;
    updateMarketLink();
    renderMarketSummary(null);
    summaryNode.replaceChildren();
    detailNode.replaceChildren();
    downloadsNode.replaceChildren();
    return loadOverview({ preserveSelection: Boolean(local.selected) });
  }

  function refresh() {
    if (!local.run || root.hidden) return Promise.resolve();
    const date = local.date;
    invalidate();
    destroyCharts();
    local.date = date;
    return loadOverview({ preserveSelection: true });
  }

  function selectDate(value) {
    if (value && (!isoDay.test(value) || (local.dates.length && !local.dates.includes(value)))) {
      dateInput.value = local.date;
      statusNode.textContent = "请选择此归档提供的交易日；日期输入框已列出可用日期。";
      return;
    }
    dateInput.value = value;
    invalidate();
    destroyCharts();
    local.date = value;
    options.onDateChange?.(value);
    updateMarketLink();
    loadOverview({ preserveSelection: true });
  }

  dateInput.addEventListener("change", () => selectDate(dateInput.value));
  function jumpToArchiveDay(event) {
    const jump = event.target.closest("[data-sector-date-jump]");
    if (!jump || !local.dates.includes(jump.dataset.sectorDateJump)) return false;
    selectDate(jump.dataset.sectorDateJump);
    dateInput.focus({ preventScroll: true });
    return true;
  }
  summaryNode.addEventListener("click", jumpToArchiveDay);

  sortInput.addEventListener("change", () => {
    local.sort = normalizeSort(sortInput.value);
    renderOverview();
  });

  viewInput.addEventListener("change", () => {
    const view = viewId(viewInput.value);
    if (!view || view === local.overview?.view) return;
    invalidate();
    destroyCharts();
    local.view = view;
    local.overview = null;
    local.endOverview = null;
    const preserve = compactMarket && Boolean(local.selected);
    if (!preserve) local.selected = "";
    local.chartPayload = null;
    local.chartRows = [];
    detailNode.replaceChildren();
    options.onViewChange?.(view);
    updateMarketLink();
    loadOverview({ preserveSelection: preserve });
  });

  document.addEventListener("khquant:theme", event => {
    local.theme = event.detail;
    applyTheme();
  });
  themeButton.addEventListener("click", () => {
    local.theme = local.theme === "dark" ? "light" : "dark";
    try { window.localStorage.setItem(themeKey, JSON.stringify(local.theme)); } catch { /* Theme persistence is optional. */ }
    applyTheme();
  });

  function selectIndustry(industry) {
    if (!(compactMarket ? catalogIndustry(industry) : local.overview?.status === "available" && sectorFor(industry))) return;
    invalidate();
    local.selected = industry;
    options.onIndustryChange?.(local.selected);
    updateMarketLink();
    loadDetail();
    if (!compactMarket) {
      detailNode.scrollIntoView({ block: "start" });
      return;
    }
    const generation = local.generation;
    requestAnimationFrame(() => {
      if (!current(generation) || local.selected !== industry) return;
      detailNode.querySelector("h3")?.focus({ preventScroll: true });
      detailNode.scrollIntoView({ block: "start" });
    });
  }

  function openIndustry(event) {
    const button = event.target.closest("[data-sector-industry]");
    if (button) selectIndustry(button.dataset.sectorIndustry);
  }
  if (compactMarket) marketSummaryContent?.addEventListener("click", (event) => {
    if (!jumpToArchiveDay(event)) openIndustry(event);
  });
  overviewNode.addEventListener("click", (event) => {
    if (event.target.closest("[data-sector-clear-search]") && searchInput) {
      searchInput.value = "";
      renderOverview();
      searchInput.focus();
      return;
    }
    openIndustry(event);
  });

  if (compactMarket) {
    detailNode.addEventListener("input", (event) => {
      if (event.target.matches("[data-market-detail-search]")) updateDetailIndustryOptions(event.target.value.trim().toLowerCase());
    });
    detailNode.addEventListener("change", (event) => {
      if (event.target.matches("[data-market-detail-industry]")) selectIndustry(event.target.value);
    });
  }

  detailNode.addEventListener("click", (event) => {
    const exporter = event.target.closest("[data-sector-export]");
    if (exporter) { exportChartCsv(exporter.dataset.sectorExport === "full"); return; }
    const evidenceWindow = event.target.closest("[data-sector-evidence-range]");
    if (compactMarket && evidenceWindow) {
      const kind = evidenceWindow.dataset.sectorEvidenceRange;
      const window = evidenceWindow.dataset.evidenceWindow;
      if (window) local.evidenceWindows.set(kind, window);
      else local.evidenceWindows.delete(kind);
      renderCharts();
      detailNode.querySelector(`[data-sector-evidence-range="${kind}"]`)?.focus({ preventScroll: true });
      return;
    }
    const range = event.target.closest("[data-sector-range]");
    if (range) { setChartRange(range.dataset.sectorRange); return; }
    const group = event.target.closest("[data-market-chart]");
    if (compactMarket && group) {
      if (group.dataset.marketChart === (detailNode.dataset.chartGroup || "market")) return;
      detailNode.dataset.chartGroup = group.dataset.marketChart;
      for (const peer of detailNode.querySelectorAll("[data-market-chart]")) peer.setAttribute("aria-pressed", String(group === peer));
      if (local.chartRows.length) renderCharts();
      return;
    }
    if (event.target.closest("[data-sector-close]")) {
      const closed = local.selected;
      invalidate();
      destroyCharts();
      local.selected = "";
      local.chartPayload = null;
      local.chartRows = [];
      detailNode.replaceChildren();
      options.onIndustryChange?.("");
      updateMarketLink();
      renderOverview();
      if (compactMarket) {
        const replacement = [...overviewNode.querySelectorAll("[data-sector-industry]")]
          .find((button) => button.dataset.sectorIndustry === closed);
        (replacement || searchInput)?.focus({ preventScroll: true });
      }
    }
  });

  statusNode.setAttribute("role", "status");
  statusNode.setAttribute("aria-live", "polite");
  statusNode.setAttribute("aria-atomic", "true");
  dateInput.setAttribute("aria-label", "选择板块总览交易日");
  sortInput.setAttribute("aria-label", "行业总览排序方式");
  themeButton.type = "button";
  searchInput?.addEventListener("input", renderOverview);
  if (!sortInput.options.length) sortInput.replaceChildren(option("trend", "按市场趋势分"), option("candidates", "按 Top-N 购买候选"));
  if (compactMarket) sortInput.append(option("name", "行业名称"));
  applyTheme();

  return {
    show, clear, refresh, renderMarketSummary,
    getDate: () => local.date,
    getIndustry: () => local.selected,
    getView: () => local.view,
  };
  }

  function setBacktestLocation(values) {
    const params = new URLSearchParams(location.hash.split("?")[1]);
    for (const [key, value] of Object.entries(values)) {
      if (value) params.set(key, value);
      else params.delete(key);
    }
    history.replaceState(null, "", `#backtest?${params}`);
  }

  const backtestView = createSectorView({
    root: $("#strategy-sectors"),
    statusNode: $("#sector-status"),
    dateInput: $("#sector-date"),
    sortInput: $("#sector-sort"),
    themeButton: $("#sector-theme"),
    summaryNode: $("#sector-summary"),
    marketSummary: { root: $("#market-summary"), content: $("#market-summary-content"), date: $("#market-summary-date") },
    overviewNode: $("#sector-overview"),
    detailNode: $("#sector-detail"),
    downloadsNode: $("#sector-downloads"),
    sourceNote: $("#sector-source-note"),
    marketLink: true,
    onDateChange: (date) => setBacktestLocation({ date }),
    onIndustryChange: (industry) => setBacktestLocation({ industry }),
    onViewChange: (view) => setBacktestLocation({ view, industry: "" }),
  });

  window.SectorResonance = {
    create: createSectorView,
    show: (...args) => backtestView ? backtestView.show(...args) : Promise.resolve(),
    clear: () => backtestView?.clear(),
    refresh: () => backtestView ? backtestView.refresh() : Promise.resolve(),
    renderMarketSummary: (payload, target) => backtestView?.renderMarketSummary(payload, target),
  };
})();
