"use strict";

const $ = (selector) => document.querySelector(selector);
const views = new Set(["expert", "backtest", "market", "stock-chart", "data"]);
const retiredViews = { diagnostics: "expert", factors: "expert", models: "expert", tuning: "backtest", signals: "stock-chart", latent: "expert" };
const boardNames = { sh_main: "沪市主板", sz_main: "深市主板", star: "科创板", chinext: "创业板", bse: "北交所" };
const currentLabels = { approved: "已批准", research_only: "研究候选", production_fallback: "生产回退", unavailable: "待发布" };
const updateLabels = { queued: "等待启动", running: "更新中", completed: "已完成", partial: "部分完成", failed: "失败", interrupted: "已中断" };
const isoDate = /^\d{4}-\d{2}-\d{2}$/;
const pageRelease = document.querySelector('meta[name="khquant-release"]')?.content;
const state = {
  overview: null,
  overviewError: "",
  refreshInFlight: null,
  currentRequest: null,
  currentPending: false,
  dataStatus: null,
  dataStatusError: "",
  dataStatusInFlight: null,
  dataPollInFlight: null,
  dataPollTimer: null,
  dataGeneration: 0,
  dataUpdatePending: false
};

const text = (value) => value === undefined || value === null || value === "" ? "—" : String(value);
const h = (value) => text(value).replace(/[&<>"']/g, (character) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
})[character]);
const num = (value) => value === null || value === undefined || value === "" || typeof value === "boolean" ? NaN : Number(value);
const decimals = (value, digits = 3) => Number.isFinite(num(value)) ? num(value).toFixed(digits) : "—";
const pct = (value) => Number.isFinite(num(value)) ? `${(num(value) * 100).toFixed(2)}%` : "—";
const count = (value) => Number.isFinite(num(value)) ? num(value).toLocaleString("zh-CN") : "—";
const arr = (value) => Array.isArray(value) ? value : [];
const shortTime = (value) => text(value).replace("T", " ").slice(0, 19);
const memberCount = (value) => Array.isArray(value) ? count(value.length) : count(value);

// The user's selected account is local to this tab. Model aliases stay global.
window.StrategySelection = (() => {
  const key = "khquant.market.strategy-selection.v1";
  function read() {
    try { return JSON.parse(sessionStorage.getItem(key)) || null; } catch { return null; }
  }
  function publish(value) {
    if (!value || !["run", "archive"].includes(value.source_type)) return;
    const previous = read();
    const selected = { ...value, updated_at: new Date().toISOString() };
    try { sessionStorage.setItem(key, JSON.stringify(selected)); } catch { /* The current tab still receives the event. */ }
    if (JSON.stringify({ ...previous, updated_at: null }) !== JSON.stringify({ ...selected, updated_at: null })) {
      window.dispatchEvent(new CustomEvent("khquant:strategy-selection", { detail: selected }));
    }
  }
  return { read, publish };
})();

function empty(title, message) {
  return `<div class="empty"><strong>${h(title)}</strong><p>${h(message)}</p></div>`;
}

function panel(title, body, extra = "") {
  return `<section class="panel"><div class="panel-head"><h2>${h(title)}</h2>${extra}</div>${body}</section>`;
}

function metricItems(items) {
  return items.map(([label, value]) => {
    const days = typeof value === "string" ? value.split(" 至 ") : [];
    const formatted = days.length && days.every((day) => isoDate.test(day))
      ? days.map((day) => `<time datetime="${day}">${day}</time>`).join(' <span class="date-separator">至</span> ')
      : h(value);
    return `<div><dt>${h(label)}</dt><dd>${formatted}</dd></div>`;
  }).join("");
}

function metrics(items) {
  return `<dl class="metrics">${metricItems(items)}</dl>`;
}

function table(columns, rows) {
  if (!rows.length) return empty("暂无记录", "此范围内暂无记录。");
  const heading = columns.map(([label, className = ""]) => `<th scope="col" class="${className}">${h(label)}</th>`).join("");
  const body = rows.map((row) => `<tr>${row.map((value, index) => `<td class="${columns[index][1] || ""}">${value}</td>`).join("")}</tr>`).join("");
  return `<table><thead><tr>${heading}</tr></thead><tbody>${body}</tbody></table>`;
}

function scrollTable(columns, rows) {
  return `<div class="table-scroll">${table(columns, rows)}</div>`;
}

function renderReplayEnd(target, payload, run, { allowGenerate = false } = {}) {
  const pending = arr(payload.orders);
  const archived = payload.candidate_of || run;
  const rankBlend = payload.score_semantics === "rank_blend";
  const state = payload.status === "unavailable" ? payload.can_generate === true ? "已核验，观察名单待生成" : "证据不足"
    : !pending.length ? "无新增预申报"
      : payload.freshness === "stale" ? "历史预申报" : "待执行、未成交";
  const more = allowGenerate && payload.can_generate
    ? `<p><button class="button" type="button" data-candidate-generate="${h(run)}">生成研究观察名单</button></p>` : "";
  const columns = [["股票"], ["操作"], ["目标权重", "numeric"], ["计划股数", "numeric"],
    [rankBlend ? "融合排名分" : "预测中位数", "numeric"], ["状态"]];
  if (rankBlend) columns.push(["KNN 分位"], ["多模态分位"], ["权重／回退"]);
  const actions = { BUY: "买入", ADD: "加仓", SELL: "卖出", REDUCE: "减仓", HOLD: "持有" };
  const quote = (order, prefix) => ["q10", "q50", "q90"].map((key) => pct(order[prefix + key])).join(" / ");
  const rows = pending.map((row) => {
    const query = new URLSearchParams({ symbol: row.stock, backtest_run: archived,
      account: "full_pool", as_of: payload.signal_date || "", overlay: "1" });
    if (payload.candidate_of && payload.run_id && payload.run_id !== archived) query.set("candidate_run", payload.run_id);
    const values = [
      `<a class="table-button" href="#stock-chart?${query}">${h(row.stock)}</a>`, h(actions[row.side] || row.side),
      pct(row.target_weight), count(row.requested_shares), rankBlend ? decimals(row.score, 4) : pct(row.q50),
      h(row.status === "pending" ? payload.freshness === "stale" ? "历史预申报、未模拟成交" : "待执行、未成交" : row.reason || row.status),
    ];
    if (rankBlend) values.push(h(quote(row, "knn_")), h(quote(row, "multimodal_")),
      h([`${pct(row.effective_knn_weight)} / ${pct(row.effective_multimodal_weight)}`, row.fallback_reason].filter(Boolean).join(" · ")));
    return values;
  });
  const notice = payload.reason || payload.empty_reason || (pending.length ? "预申报来自本次封存回测，尚无成交。" : "");
  const csv = payload.downloads?.candidates;
  target.innerHTML = panel("回测期末操作", metrics([
    ["期末信号日", payload.signal_date], ["下一计划交易日", payload.trade_date], ["状态", state],
  ]) + `<div class="panel-inset">${notice ? `<p>${h(notice)}</p>` : ""}${more}
    ${csv ? `<a class="table-button" href="${h(csv)}" download>下载候选 CSV</a>` : ""}</div>` +
    (rows.length ? scrollTable(columns, rows) : ""));
}

async function api(path, options) {
  const headers = new Headers(options?.headers);
  if (/^[a-f0-9]{64}$/.test(pageRelease || "")) headers.set("X-KHQuant-Release", pageRelease);
  const response = await fetch(path, { cache: "no-store", ...options, headers });
  if (headers.has("X-KHQuant-Release") && response.headers.get("X-KHQuant-Release") !== pageRelease) {
    throw new Error("工作台已更新，请重新载入页面。");
  }
  const result = await response.json().catch(() => null);
  if (!response.ok || !result) {
    const message = result?.message || result?.error || `请求失败（HTTP ${response.status}）`;
    const error = new Error(typeof message === "string" ? message : message.message || "请求失败");
    error.code = result?.code;
    error.status = response.status;
    error.payload = result;
    throw error;
  }
  return result;
}

function option(value, label) {
  const result = document.createElement("option");
  result.value = value;
  result.textContent = label;
  return result;
}

function readCurrentModel({ refresh = false } = {}) {
  if (!state.currentPending && (refresh || !state.currentRequest)) {
    state.currentPending = true;
    // Expert charts and source-run links require the expert identity, while
    // production packages are displayed through /api/expert/lifecycle.
    const request = api("/api/expert/source-current").catch((error) => {
      if (state.currentRequest === request) state.currentRequest = null;
      throw error;
    }).finally(() => {
      state.currentPending = false;
    });
    state.currentRequest = request;
  }
  return state.currentRequest;
}

async function readLinkedModel(params, { refresh = false } = {}) {
  const sourceRun = params.get("source_run") || "";
  const modelVersion = params.get("model_version") || "";
  if (!sourceRun && !modelVersion) return readCurrentModel({ refresh });
  if (!/^[a-z0-9][a-z0-9_.-]{0,127}$/i.test(sourceRun)) throw new Error("来源研究编号无效。");
  const active = await readCurrentModel({ refresh }).catch(() => null);
  if (active?.status === "production_fallback" && active.source_run_id === sourceRun &&
      (!modelVersion || modelVersion === active.model_version)) {
    return active;
  }
  if (modelVersion) {
    const query = new URLSearchParams({ source_run: sourceRun, model_version: modelVersion });
    return api(`/api/expert/strategy-context?${query}`);
  }
  const research = await api(`/api/expert/runs/${encodeURIComponent(sourceRun)}`);
  const unified = research.unified || {};
  const historical = research.historical_replay?.status === "available" ? research.historical_replay : {};
  if (research.run?.run_id !== sourceRun || research.decision?.state !== "research_only") {
    throw new Error("指定研究尚未形成可回测的统一候选。");
  }
  const coverage = research.input_coverage || {};
  return { ...research, run_id: sourceRun, source_run_id: sourceRun,
    model_id: research.model_id || "", model_version: historical.model_version || unified.model_version || "",
    analysis_start: historical.analysis_start || coverage.first_evaluation_session,
    as_of: historical.as_of || coverage.last_evaluation_session, status: "research_only",
    label: research.final_portfolio?.arm === "online_knn_volume_trend" ? "纯在线 KNN · 指定研究候选"
      : research.final_portfolio?.arm === "knn60_multimodal40" ? "KNN 60% + 多模态 40% · 指定研究候选" : "多模态专家 · 指定统一研究候选" };
}

function linkedModelParams(query, model) {
  if (model?.source_run_id) query.set("source_run", model.source_run_id);
  if (model?.model_version) query.set("model_version", model.model_version);
  return query;
}

function modelIdentity(model) {
  const fallback = model?.status === "production_fallback" || model?.approval === "production_fallback"
    || model?.release?.status === "production_fallback";
  if (fallback && (model?.production_source === "tuned_hybrid" || model?.blend_policy || model?.release?.blend_policy)) {
    return ["调优策略版本", model.model_version || model.release?.model_version];
  }
  return fallback ? ["回退清单指纹", model.fallback_manifest_sha256 || model.release?.fallback_manifest_sha256]
    : ["统一模型版本", model?.model_version];
}

function identityMetric(label, value) {
  const short = typeof value === "string" && value.length > 18 ? `${value.slice(0, 12)}…` : value;
  return `<div><dt>${h(label)}</dt><dd class="identity-value"><span title="${h(value)}">${h(short || "归档未提供")}</span>` +
    (value ? `<button type="button" class="identity-copy" data-copy-identity="${h(value)}" aria-label="复制${h(label)}">复制</button>` : "") +
    "</dd></div>";
}

document.addEventListener("click", async (event) => {
  const button = event.target.closest("[data-copy-identity]");
  if (!button) return;
  try {
    await navigator.clipboard.writeText(button.dataset.copyIdentity);
    button.textContent = "已复制";
  } catch {
    const value = button.previousElementSibling;
    value.textContent = button.dataset.copyIdentity;
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(value);
    selection.removeAllRanges();
    selection.addRange(range);
    button.textContent = "已选中";
  }
});

function renderCurrentModel(target, model) {
  const fusion = model?.production_fallback;
  if (fusion?.status === "approved") {
    target.innerHTML = `<div><strong>${h(fusion.label)}</strong><span class="pill">自动升级生产回退</span></div>
      <div class="model-summary"><dl class="model-facts">${metricItems([["确认截至", fusion.acceptance?.end]])}</dl>
      <details class="model-details"><summary>版本与来源</summary><dl class="current-model-identity">
      ${identityMetric("模型版本", fusion.model_version)}${identityMetric("登记编号", fusion.model_id)}
      ${identityMetric("研究运行号", fusion.run_id)}</dl></details></div>`;
    return;
  }
  const label = currentLabels[model?.status] || currentLabels.unavailable;
  const health = model?.score_health;
  const fold = arr(health?.folds).find((item) => item.status === "attention");
  const warning = fold ? `<p class="current-model-health warn-text">分数诊断 · ${h(fold.period)}：${h(arr(fold.concerns)[0] || health.summary)} 仅作历史复核，不改变发布状态。</p>` : "";
  const tuned = model?.production_source === "tuned_hybrid";
  const tunedDetails = tuned ? identityMetric("基线回退清单指纹", model.fallback_manifest_sha256)
    + identityMetric("优化运行号", model.study_run_id) : "";
  const tunedWarning = model?.tuned_warning ? `<p class="current-model-health warn-text">${h(model.tuned_warning)}</p>` : "";
  target.innerHTML = `<div><strong>${h(model?.label || "当前策略模型")}</strong><span class="pill ${model?.status === "approved" ? "" : "warn"}">${h(label)}</span></div>` +
    (model?.run_id ? `<div class="model-summary"><dl class="model-facts">${metricItems([["冻结数据截止", model.as_of]])}</dl><details class="model-details"><summary>版本与来源</summary><dl class="current-model-identity">${identityMetric(...modelIdentity(model))}${identityMetric("研究运行号", model.run_id)}${identityMetric("登记编号", model.model_id)}${tunedDetails}</dl></details></div>${warning}${tunedWarning}`
      : `<p>${h(model?.reason || "当前没有可用于回放的策略模型。")}</p>`);
}

function renderData() {
  const data = state.overview?.data || {};
  $("#market-status").textContent = state.overviewError ? "行情覆盖读取失败"
    : data.latest_date ? `行情截至 ${data.latest_date}` : state.overview ? "暂无行情覆盖" : "读取行情覆盖…";
  $("#market-dot").className = `status-dot ${state.overviewError ? "error" : data.latest_date ? "ready" : ""}`;
  $("#coverage").innerHTML = metricItems([["最早交易日", data.data_start], ["最新交易日", data.latest_date], ["最新日股票", count(data.latest_stocks)]]);
  $("#data-detail").textContent = state.overviewError || (state.overview ? `${count(data.total_stocks)} 只股票在行情源中有历史记录。` : "正在读取本地行情数据。");
  const classification = arr(state.overview?.classification_options || state.overview?.classifications);
  $("#classification-detail").textContent = classification.length
    ? `已配置${classification.map((item) => item.label).join("、")}。缺失分类保留为未知。`
    : "缺失分类保留为未知。";
  const universe = state.overview?.universe;
  const target = $("#universe-content");
  target.hidden = !universe;
  if (universe) {
    const rows = Object.entries(universe.active_by_board || {}).map(([board, total]) => [
      h(boardNames[board] || board), memberCount(total), memberCount(universe.active_trading_by_board?.[board]),
    ]);
    target.innerHTML = panel("已配置股票池覆盖", metrics([
      ["覆盖日期", universe.date], ["在册证券", memberCount(universe.active_stocks)],
      ["有交易行情", memberCount(universe.active_trading_stocks)], ["当日无成交行情", memberCount(universe.active_missing_stocks)],
    ]) + '<p class="field-help">当日无成交行情包含停牌、退市等情况。尚待核验的缺口见数据更新中的当前缺失。</p>' +
      (rows.length ? scrollTable([["板块"], ["在册证券", "numeric"], ["有交易行情", "numeric"]], rows) : ""));
  }
}

function refreshOverview() {
  if (!state.refreshInFlight) {
    state.refreshInFlight = api("/api/overview").then((result) => {
      state.overview = result;
      window.dispatchEvent(new CustomEvent("khquant:data-state", { detail: result.data }));
      state.overviewError = "";
    }).catch((error) => {
      state.overviewError = error.message;
    }).finally(() => {
      state.refreshInFlight = null;
      renderData();
      renderDataUpdate();
      window.dispatchEvent(new Event("workbench:overview"));
    });
  }
  return state.refreshInFlight;
}

function dataJobActive(job = state.dataStatus?.job) {
  return ["queued", "running"].includes(job?.status);
}

const readOnlyPreview = document.querySelector('meta[name="khquant-read-only"]')?.content === "true";
if (readOnlyPreview) {
  const notice = document.createElement("p");
  notice.className = "notification";
  notice.textContent = "只读预览 · 可查看已保存的结果。更新、训练、晋升和运行回测请使用 8124 正式入口。";
  $("#notification").before(notice);
  const controls = [
    "#expert-lifecycle-controls input", "#expert-lifecycle-controls button", "#expert-run", "#expert-retry-registration",
    "#expert-rag-archive-start", "#expert-evolution-enabled", "#expert-evolution-rag",
    "#expert-evolution-promotion", "#expert-evolution-restore", "#expert-bayesian-start",
    "#expert-bayesian-pause", "#expert-bayesian-resume", "#expert-trend-comparison-form button[type=submit]",
    "#strategy-run", "[data-candidate-generate]", "#stock-chart-replay", "#update-data",
  ].join(",");
  const disableWrites = () => document.querySelectorAll(controls).forEach((node) => {
    if (!node.disabled) node.disabled = true;
  });
  disableWrites();
  new MutationObserver(disableWrites).observe($("#workspace"), {
    subtree: true, childList: true, attributes: true, attributeFilter: ["disabled"],
  });
}

function renderDataUpdate() {
  const payload = state.dataStatus;
  const job = payload?.active_job || payload?.job;
  const latest = payload && Object.hasOwn(payload, "latest_job") ? payload.latest_job : !dataJobActive(job) ? job : null;
  const result = latest?.result;
  const stock = result?.stock_update || result;
  const benchmark = result?.benchmark_update;
  const benchmarkRepairs = result?.benchmark_repairs;
  const benchmarkQuality = payload?.benchmark_quality;
  const coverage = result?.coverage;
  const progress = job?.progress;
  const status = job?.status;
  const statePill = $("#data-update-state");
  const current = payload?.current_readiness;
  const ready = current && ["raw", "market", "evidence", "replay"].every((key) => current[key]?.status === "completed");
  statePill.textContent = state.dataStatusError ? "读取失败" : !dataJobActive(job) && current
    ? ready ? "回测数据已就绪" : "当前数据待核验" : updateLabels[status] || "未开始";
  statePill.className = `pill ${state.dataStatusError || status === "failed" && !ready ? "fail" : ["partial", "interrupted"].includes(status) && !ready ? "warn" : ""}`;
  $("#data-update-metrics").innerHTML = metricItems([
    ["当前应更新至", payload?.target_date],
    ["当前已入库至", current?.raw?.latest_date || state.overview?.data?.latest_date],
    ["更新范围", payload?.scope_label || job?.scope_label || "原始仓全部股票"],
    ...(current?.raw ? [["当前缺失", count(current.raw.missing_count)]] : []),
    ...(dataJobActive(job) ? [
      ["任务目标", job.target_date],
      ["处理进度", progress ? `${count(progress.processed)}／${count(progress.total)}` : job.message || "正在准备"],
    ] : []),
  ]);
  const timing = $("#data-update-timing");
  const hour = Number.isInteger(payload?.update_after_hour) ? String(payload.update_after_hour).padStart(2, "0") : "";
  timing.textContent = readOnlyPreview ? "本预览实例不执行调度任务。" : !hour ? "" : payload.auto_update_after_close
    ? `正式工作台运行时，交易日北京时间 ${hour}:00 启动收盘更新。未补齐会限次重试，重启后检查漏跑任务。`
    : `交易日北京时间 ${hour}:00 起可更新当日行情。`;
  timing.hidden = !timing.textContent;
  $("#data-update-status").textContent = state.dataStatusError || (state.dataUpdatePending ? "正在提交数据更新…" : "") ||
    (dataJobActive(job) ? job.message || "正在更新行情和基准…" : "") ||
    (payload?.update_unavailable_reason || (payload ? "" : "正在读取更新状态…"));
  const qualityMessage = $("#data-benchmark-quality");
  const preclose = arr(benchmarkQuality?.preclose_sessions);
  qualityMessage.textContent = preclose.length ? `基准缓存待核验收盘价 ${preclose.join("、")}`
    : benchmarkQuality?.status === "unavailable" ? "沪深300缓存状态暂不可核验。" : "";
  qualityMessage.hidden = !qualityMessage.textContent;
  qualityMessage.classList.toggle("warn-text", Boolean(preclose.length));
  $("#data-research-cutoff").textContent = payload?.research_snapshot_date
    ? [`${payload.research_snapshot_source === "training" ? "最新训练快照" : "原始研究快照"}截至 ${payload.research_snapshot_date}。`, payload.research_notice].filter(Boolean).join("") : "";
  $("#update-data").disabled = readOnlyPreview || state.dataUpdatePending || dataJobActive(job) || !payload || Boolean(payload.update_unavailable_reason);
  const summary = stock?.summary;
  const missingBenchmark = arr(coverage?.missing_benchmark_sessions);
  const missingStocks = arr(coverage?.missing_stock_sessions);
  const incomplete = arr(coverage?.incomplete_sessions);
  const uncertainBenchmark = arr(coverage?.unverified_benchmark_update_sessions);
  const pipeline = dataJobActive(job) ? {...current, ...payload?.pipeline} : current || result?.pipeline || {};
  const phaseLabels = { raw: "行情与基准", market: "市场行情与行业视图", evidence: "结构证据", replay: "评分与回测",
    retraining: "完整专家重训", evolution: "自动联合优化", confirmation: "独立确认" };
  const phaseStatus = { completed: "已完成", ready: "已就绪", running: "处理中", queued: "待处理",
    failed: "失败", partial: "待补齐", skipped: "未启用", pending: "待处理", interrupted: "已中断", unavailable: "不可用" };
  $("#data-pipeline").innerHTML = Object.entries(phaseLabels).map(([key, label]) => {
    const phase = ["retraining", "evolution", "confirmation"].includes(key) && current ? current[key] : pipeline[key];
    const status = phase?.status || (key === "raw" ? result?.status : "");
    const date = phase?.date || phase?.target_date || (key === "raw" ? result?.target_date : "");
    return `<li data-state="${h(status)}"><span class="pipeline-dot" aria-hidden="true"></span>
      <div><strong>${label}</strong><span>${h(date || "等待任务记录")}</span>
      ${phase?.message ? `<p>${h(phase.message)}</p>` : ""}</div>
      <span class="pipeline-state">${h(phaseStatus[status] || "待核验")}</span></li>`;
  }).join("");
  $("#data-update-result").innerHTML = latest ? `<section class="update-result" aria-label="最近一次更新任务">
    <h3>上次任务记录</h3><p>${h([{cli: "命令行", scheduled: "收盘自动更新"}[latest.origin] || "工作台", latest.target_date, updateLabels[latest.status] || latest.status].filter(Boolean).join(" · "))}</p>
    <p class="strategy-note">${h(shortTime(latest.finished_at || latest.updated_at))}</p>
    <p>${h(latest.message)}</p>${result ? metrics([
      ["成功处理", count(summary?.success)], ["失败", count(summary?.failed)],
      ["达到目标日", count(summary?.target_success)],
      ...(Number.isInteger(summary?.cache_hits) ? [["复用有效日线", count(summary.cache_hits)]] : []),
      ...(Number.isInteger(summary?.verified_no_trade) ? [["已核实无交易", count(summary.verified_no_trade)]] : []),
      ["沪深300", benchmark?.status === "success" ? "更新成功" : benchmark ? "更新失败" : "本次无记录"],
    ]) : ""}
    ${missingStocks.length ? `<p class="warn-text">缺少股票行情的交易日 ${h(missingStocks.join("、"))}</p>` : ""}
    ${incomplete.length ? `<p class="warn-text">有 ${count(incomplete.length)} 个交易日未通过股票覆盖检查。</p>` : ""}
    ${missingBenchmark.length ? `<p class="warn-text">缺少已核验收盘基准的交易日 ${h(missingBenchmark.join("、"))}</p>` : ""}
    ${uncertainBenchmark.length ? `<p class="strategy-note">有 ${count(uncertainBenchmark.length)} 个基准交易日缺少抓取时间记录。</p>` : ""}
    ${benchmark?.error ? `<p class="warn-text">${h(benchmark.error)}</p>` : ""}
    ${benchmarkRepairs?.status === "applied" && arr(benchmarkRepairs.rows).length ? `<p>已修复沪深300盘中旧值 ${h(benchmarkRepairs.rows.map((row) => row.date).join("、"))}</p>` : ""}
    ${benchmarkRepairs?.status === "blocked" && arr(benchmarkRepairs.blocked).length ? `<p class="warn-text">基准修复待核验 ${h(benchmarkRepairs.blocked.map((row) => row.date).join("、"))}</p>` : ""}
    ${arr(stock?.failure_examples).length ? `<details><summary>查看失败样例</summary><ul>${stock.failure_examples.map((item) => `<li>${h(item)}</li>`).join("")}</ul></details>` : ""}
    <dl class="update-run-identity">${identityMetric("任务编号", latest.job_id)}</dl></section>` : "";
}

function scheduleDataPoll() {
  clearTimeout(state.dataPollTimer);
  state.dataPollTimer = null;
  if (document.hidden) return;
  const job = state.dataStatus?.active_job || state.dataStatus?.job;
  const tracking = dataJobActive(job) && !$("#page-data").hidden;
  state.dataPollTimer = setTimeout(() => {
    if (tracking) return pollDataJob(job.job_id, state.dataGeneration);
    return Promise.allSettled([refreshOverview(), refreshDataStatus()]);
  }, tracking ? 2500 : 30000);
}

async function pollDataJob(jobId, generation) {
  if (generation !== state.dataGeneration || state.dataPollInFlight) return state.dataPollInFlight;
  const request = api(`/api/data/jobs/${encodeURIComponent(jobId)}`).then(async (job) => {
    if (generation !== state.dataGeneration || state.dataStatus?.job?.job_id !== jobId) return;
    state.dataStatus = { ...state.dataStatus, job, active_job: dataJobActive(job) ? job : null,
      latest_job: dataJobActive(job) ? state.dataStatus?.latest_job : job };
    state.dataStatusError = "";
    renderDataUpdate();
    if (dataJobActive(job)) scheduleDataPoll();
    else await Promise.all([refreshOverview(), refreshDataStatus()]);
  }).catch((error) => {
    if (generation !== state.dataGeneration) return;
    state.dataStatusError = error.message;
    renderDataUpdate();
    scheduleDataPoll();
  }).finally(() => {
    if (state.dataPollInFlight === request) state.dataPollInFlight = null;
  });
  state.dataPollInFlight = request;
  return request;
}

function refreshDataStatus() {
  if (state.dataUpdatePending) return;
  clearTimeout(state.dataPollTimer);
  if (state.dataStatusInFlight) return state.dataStatusInFlight;
  const generation = ++state.dataGeneration;
  const request = api("/api/data/status").then((result) => {
    if (generation !== state.dataGeneration) return;
    state.dataStatus = result;
    state.dataStatusError = "";
    renderDataUpdate();
  }).catch((error) => {
    if (generation !== state.dataGeneration) return;
    state.dataStatusError = error.message;
    renderDataUpdate();
  }).finally(() => {
    if (state.dataStatusInFlight === request) state.dataStatusInFlight = null;
    if (generation === state.dataGeneration) scheduleDataPoll();
  });
  state.dataStatusInFlight = request;
  return request;
}

$("#update-data").addEventListener("click", async () => {
  if (state.dataUpdatePending || dataJobActive()) return;
  clearTimeout(state.dataPollTimer);
  const generation = ++state.dataGeneration;
  state.dataUpdatePending = true;
  state.dataStatusError = "";
  $("#data-update-status").textContent = "正在提交数据更新…";
  renderDataUpdate();
  let job;
  try {
    job = await api("/api/data/updates", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    if (generation === state.dataGeneration) state.dataStatus = { ...state.dataStatus, job, active_job: job };
  } catch (error) {
    if (generation === state.dataGeneration) state.dataStatusError = error.message;
  } finally {
    state.dataUpdatePending = false;
    renderDataUpdate();
    scheduleDataPoll();
  }
  if (job && generation === state.dataGeneration) await pollDataJob(job.job_id, generation);
});

document.addEventListener("visibilitychange", () => {
  if (document.hidden) clearTimeout(state.dataPollTimer);
  else Promise.allSettled([refreshOverview(), refreshDataStatus()]);
});

function requestedPage() {
  return location.hash.slice(1).split("?", 1)[0];
}

function showPage() {
  const requested = requestedPage();
  if (requested === "workspace") return;
  const retired = Object.hasOwn(retiredViews, requested) && retiredViews[requested];
  const page = views.has(requested) ? requested : retired || "expert";
  if (retired) {
    const params = new URLSearchParams(location.hash.split("?")[1]);
    const symbol = params.get("symbol");
    const query = retired === "stock-chart" && symbol ? `?${new URLSearchParams({ symbol })}` : "";
    history.replaceState(null, "", `#${page}${query}`);
  }
  $("#workspace").dataset.workbenchPage = page;
  for (const name of views) $(`#page-${name}`).hidden = name !== page;
  const nav = $(".navigation");
  const link = nav.querySelector(`[data-page="${page}"]`);
  nav.querySelector("[aria-current]")?.removeAttribute("aria-current");
  link.setAttribute("aria-current", "page");
  if (nav.scrollWidth > nav.clientWidth) {
    const visible = nav.getBoundingClientRect();
    const tab = link.getBoundingClientRect();
    if (tab.right > visible.right) nav.scrollLeft += tab.right - visible.right + 4;
    if (tab.left < visible.left) nav.scrollLeft -= visible.left - tab.left + 4;
  }
  scheduleDataPoll();
}

$("#refresh").addEventListener("click", () => {
  const refresh = $("#refresh");
  refresh.disabled = true;
  const requests = [refreshOverview(), readCurrentModel({ refresh: true }), refreshDataStatus()];
  Promise.allSettled(requests).then(() => { refresh.disabled = false; });
});
window.addEventListener("hashchange", showPage);
showPage();
refreshOverview();
refreshDataStatus();
