"use strict";

const $ = (selector) => document.querySelector(selector);
const views = new Set(["daily", "portfolio", "risk", "recap", "expert", "backtest", "allocation", "adaptive", "market", "stock-chart", "watch", "intent", "quality", "data", "settings"]);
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
  dataStatusAt: 0,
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

// Live aliases share a ledger. Never use the current policy to rewrite a pinned report.
window.RoundWinner = {
  enabled: false,
  samePackage: false,
  apply(direct) {
    if (!direct) return;
    const enabled = direct.enabled === true;
    const samePackage = enabled && (direct.state === "active" || Boolean(direct.active_package_id && direct.active_package_id === direct.package_id));
    if (enabled === this.enabled && this.state === direct?.state && this.samePackage === samePackage) return;
    this.enabled = enabled;
    this.samePackage = samePackage;
    this.state = direct?.state;
    this.title = samePackage ? "研究最优" : "当前执行版本";
    for (const id of ["strategy-model-selection", "market-selection", "account-preference"]) {
      const select = $("#" + id);
      if (!select) continue;
      const alias = select.querySelector('[value="research_best"]');
      alias.hidden = alias.disabled = enabled;
      if (enabled && select.value === alias.value) select.value = "production";
      select.querySelector('[value="production"]').textContent =
        enabled ? this.title : id === "account-preference" ? "生产模型" : "当前生产";
    }
    $("#market-follow-latest").textContent = enabled ? "返回" + this.title : "返回最新生产";
    window.dispatchEvent(new Event("khquant:policy"));
  },
  status(direct) {
    return ({active:"已接管", pending:"待接管", blocked:"接管受阻", paused:"已暂停"})[direct?.state] || "待核验";
  },
};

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
  function clear() {
    try { sessionStorage.removeItem(key); } catch { /* Storage may be disabled for this tab. */ }
  }
  return { read, publish, clear };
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
    ]) + '<p class="field-help">无成交行情包含停牌、退市等情况。待核验明细见收盘自动工作流。</p>' +
      (rows.length ? scrollTable([["板块"], ["在册证券", "numeric"], ["有交易行情", "numeric"]], rows) : ""));
  }
}

function refreshOverview() {
  if (!state.refreshInFlight) {
    state.refreshInFlight = api("/api/overview").then((result) => {
      state.overview = result;
      window.RoundWinner.apply(result.direct);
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
    "#strategy-run", "[data-candidate-generate]", "#stock-chart-replay", "#update-data", "#resume-data",
  ].join(",");
  const disableWrites = () => document.querySelectorAll(controls).forEach((node) => {
    if (!node.disabled) node.disabled = true;
  });
  disableWrites();
  new MutationObserver(disableWrites).observe($("#workspace"), {
    subtree: true, childList: true, attributes: true, attributeFilter: ["disabled"],
  });
}

const dataPhases = { raw: "行情与沪深300基准", tail: "后复权与成交参考", evidence: "结构证据",
  replay: "评分与回测", stock_score: "V2 个股评分", ledger: "交易账本", market: "市场行情与行业视图",
  daily: "收盘报告与模拟持仓", delivery: "市场信号与日报核对", personal: "个人组合估值与评分" };
const requiredDataPhases = ["raw", "tail", "evidence", "replay", "market"];
const closeSteps = [
  ["行情更新", ["raw"]],
  ["数据核验", ["tail", "evidence"]],
  ["模型评分", ["replay"]],
  ["组合与市场", ["ledger", "market", "personal"]],
  ["收盘报告", ["daily", "delivery"]],
];
const retryLabels = { waiting_source: "等待数据源", network_error: "网络异常", invalid_evidence: "数据核验异常",
  waiting_status: "等待交易状态", waiting_hfq: "等待后复权", local_only: "等待本地证据" };
const tailSources = { reference: "成交参考", hfq: "后复权", status: "交易状态" };
const trainingPhases = { retraining: "完整专家重训", evolution: "自动联合优化", publication: "新模型接管" };
const researchPhases = {
  stock_score: dataPhases.stock_score, shadow: "影子策略更新", fusion: "融合策略调度",
  confirmation: "独立确认" };
const reportStages = {core:"核心报告", review:"持仓分析", evolution:"模型进化", shadow:"影子模拟",
  challenger:"候选对照", recap:"策略复盘", exports:"文件导出"};
const completePhase = status => ["completed", "ready", "skipped", "scheduled"].includes(status);
const problemPhase = status => ["failed", "blocked", "interrupted", "unavailable", "stale", "retrying", "partial"].includes(status);
const phaseState = phase => phase?.waiting_for && !phase.last_error && ["blocked", "stale", "pending"].includes(phase.status)
  ? "waiting" : phase?.status;
const phaseLabels = { ...updateLabels, ready: "已就绪", running: "处理中", queued: "已排队", partial: "待补齐",
  skipped: "已跳过", pending: "待核验", unavailable: "不可用", blocked: "已阻塞", waiting: "等待中",
  scheduled: "按期执行", retrying: "等待重试", stale: "待刷新" };
const updateOrigins = { cli: "命令行", scheduled: "收盘自动更新", workbench: "工作台" };

function tailEvidence(phase) {
  const staged = phase?.staged;
  return staged?.run_id && staged.date === phase.date && staged.message && arr(staged.days).length ? staged : phase;
}

function tailGap(phase) {
  const day = arr(tailEvidence(phase)?.days).find(item => item.date === phase.date);
  if (!day) return "";
  const missing = [["成交参考待补", day.missing_reference], ["交易状态待核验", day.missing_status]];
  if (phase.retry_kind === "waiting_hfq") missing.push(["后复权待补", day.missing_hfq]);
  return missing.filter(([, symbols]) => arr(symbols).length)
    .map(([label, symbols]) => label + " " + count(symbols.length) + " 只").join(" · ");
}

function dataGaps(label, symbols) {
  if (!arr(symbols).length) return "";
  return `<details class="data-gaps"><summary>${h(label)} · ${count(symbols.length)} 只</summary>
    <div tabindex="0">${h(symbols.join("  "))}</div></details>`;
}

function dataPhaseInfo(key, phase) {
  const notes = [];
  // Counts, gap lists and summary must always describe the same evidence.
  const source = key === "tail" ? tailEvidence(phase) : phase;
  const staged = source !== phase ? source : null;
  if (key === "stock_score" && phase.model_id) {
    notes.push(`模型 ${phase.model_id}`);
    if (phase.date < phase.frozen_end) notes.push(`待生成截至 ${phase.frozen_end} 的冻结评分。`);
    const pending = arr(phase.pending_dates);
    if (pending.length) {
      const dates = pending.length <= 3 ? pending.join("、") : `${pending[0]} 至 ${pending.at(-1)}`;
      notes.push(`增量已完成 ${count(phase.total_days - pending.length)} / ${count(phase.total_days)} 个交易日，待补 ${dates}。`);
    }
  }
  if (staged) notes.push("本轮暂存 · 尚未发布");
  else if (key === "tail" && phase.last_error && arr(phase.days).length) notes.push("当前已发布数据");
  if (source.message) notes.push(source.message);
  if (key === "raw" && phase.staged_no_trade) {
    notes.push(`暂存无交易 ${count(phase.staged_no_trade)} 只，发布后复核。仍需补采 ${count(phase.download_pending)} 只。`);
  }
  if (staged?.requests) {
    for (const [field, label] of [["reference", "成交参考"], ["hfq", "后复权"]]) {
      const batch = staged.requests[field];
      if (!batch || !(batch.requested || batch.postponed)) continue;
      notes.push([`${label}本轮请求 ${count(batch.requested)} 只`,
        batch.probes ? `含抽查 ${count(batch.probes)} 只` : "",
        `延后 ${count(batch.postponed)} 只`, `请求异常 ${count(batch.failures)} 只`].filter(Boolean).join(" · "));
    }
  }
  if (key === "publication") {
    if (phase.model_id) notes.push(`本轮第一名 ${phase.model_id}`);
    if (phase.active_package_id) notes.push(`当前执行包 ${phase.active_package_id.slice(0, 12)}`);
    if (phase.package_id && phase.package_id !== phase.active_package_id) notes.push(`待接管包 ${phase.package_id.slice(0, 12)}`);
    if (phase.round_id) notes.push(`研究轮次 ${phase.round_id}`);
  }
  if (key === "evolution" && phase.model_id) notes.push(`选优模型 ${phase.model_id}`);
  const sources = key === "tail" && phase.sources;
  const retry = !sources && phase.next_retry_at ? `下次重试 ${shortTime(phase.next_retry_at)}` : "";
  let attempts = "";
  if (sources) {
    for (const [name, label] of Object.entries(tailSources)) {
      const item = sources[name];
      if (!item?.state) continue;
      const stateLabel = { completed: "已核验", waiting: "待补齐", invalid: "核验异常", error: "请求异常" }[item.state];
      const next = phase.next_retry_at && item.state !== "completed" && item.next_retry_at;
      notes.push([`${label} · ${stateLabel || "待核验"}`, `等待 ${count(item.waits)} 次`, `异常 ${count(item.errors)} 次`,
        next ? "下次检查 " + shortTime(next) : ""].filter(Boolean).join(" · "));
    }
  } else if (phase.attempts && phase.max_attempts && !completePhase(phase.status)) {
    attempts = phase.executions ? `累计自动执行 ${count(phase.executions)} 次`
      : `自动执行 ${count(phase.attempts)} / ${count(phase.max_attempts)} 次`;
  }
  if (attempts || retry) notes.push([attempts, retry].filter(Boolean).join(" · "));
  if (key === "publication" && phase.status === "blocked" && phase.blocked_type === "evidence") {
    notes.push("等待核验依据或校验程序更新后重试，无需重复更新行情。");
  } else if (attempts && !retry && phase.attempts >= phase.max_attempts && phase.status === "blocked") {
    notes.push(key === "publication" ? "本批输入的接管重试已达上限，维持原执行版本。" : "本阶段自动重试已达上限。");
  }
  if (key === "retraining" && phase.enabled !== false && phase.next_run) notes.push(`预计下次重训 ${phase.next_run}`);
  if (key === "confirmation" && phase.status !== "skipped") {
    if (phase.confirmation_sessions) notes.push(`已观察 ${count(phase.observed_sessions)} / ${count(phase.confirmation_sessions)} 个交易日`);
    if (phase.calendar_warning) notes.push(phase.calendar_warning);
  }
  let info = notes.map((note) => `<p>${h(note)}</p>`).join("");
  if (key === "publication") return info + '<a class="table-button" href="#expert?tab=evolution">查看版本</a>';
  if (phase.last_error && phase.last_error !== source.message) {
    info += `<details class="data-gaps"><summary>最近异常</summary><p>${h(phase.last_error)}</p></details>`;
  }
  if (key === "ledger" && phase.result?.run_id) return info + `<p>运行编号 ${h(phase.result.run_id)}</p>`;
  if (key === "delivery" && phase.channels) {
    const parts = Object.entries(state.overview?.direct?.enabled ? {production:window.RoundWinner.title} : { production: "生产", research_best: "研究" }).map(([role, title]) => {
      const channel = phase.channels[role];
      if (!channel) return "";
      return `<div class="report-stage"><span>${title}</span><b>${h(phaseLabels[channel.status] || "待核验")}</b>
        ${dataPhaseInfo(role, channel)}</div>`;
    }).join("");
    const button = phase.can_retry && phase.run_id && !readOnlyPreview
      ? `<button type="button" class="table-button" data-recheck-market="${h(phase.run_id)}"
          ${state.dataUpdatePending || dataJobActive(state.dataStatus?.active_job) ? "disabled" : ""}>仅重新核对市场</button>` : "";
    return info + parts + button + '<a class="table-button" href="#market?mode=latest&selection=production">查看最新市场</a>';
  }
  if (key === "daily" && phase.status) {
    const stages = Object.entries(reportStages).filter(([name]) => phase.stages?.[name]);
    const parts = stages.map(([name,title]) => {
      const stage = phase.stages[name];
      return `<div class="report-stage"><span>${title}</span><b>${h(phaseLabels[stage.status] || "待核验")}</b>
        ${completePhase(stage.status) ? "" : dataPhaseInfo(name,stage)}</div>`;
    }).join("");
    return info + parts + '<a class="table-button" href="#daily">查看收盘总览</a>';
  }
  if (key === "raw") return info + dataGaps(phase.missing_count > arr(phase.missing_examples).length
    ? "待核验股票示例" : "查看待核验股票", phase.missing_examples);
  if (key !== "tail" || !arr(source.days).length) return info;
  if (staged) info += `<details class="data-gaps"><summary>暂存任务编号</summary><p>${h(staged.run_id)}</p></details>`;
  return info + `<div class="data-tail-days">${source.days.map((day) =>
    `<div><p>${h(day.date)} · 有成交 ${count(day.traded)} 只</p>
      <p>成交参考 ${count(day.reference)} · 后复权 ${count(day.hfq)}</p>
      ${dataGaps("缺成交参考", day.missing_reference)}${dataGaps("缺后复权", day.missing_hfq)}
      ${dataGaps("交易状态待核验", day.missing_status)}</div>`
  ).join("")}</div>`;
}

function phaseButton(key, label, status) {
  return `<button class="table-button" type="button" data-phase-key="${key}">${label} · ${h(status)}</button>`;
}

function renderDataRows(list, entries, current, job) {
  const issues = [];
  entries.forEach(([key, label], index) => {
    const phase = current?.[key] || {};
    const status = phaseState(phase) || (key === "raw" && job ? job.status : "pending");
    const date = phase.date || phase.target_date || (key === "raw" && job?.target_date);
    const row = list.children[index] || list.appendChild(document.createElement("li"));
    const releaseLabel = key === "publication" && ({ active: "已生效", paused: "已暂停", pending: "待接管" })[phase.state];
    const title = releaseLabel || problemPhase(status) && retryLabels[phase.retry_kind] || phaseLabels[status] || "待核验";
    if (problemPhase(status)) issues.push({ key, button: phaseButton(key, label, title) });
    const content = `<span class="pipeline-dot" aria-hidden="true"></span>
      <strong>${label}${date ? `<time>${h(date)}</time>` : ""}</strong>
      <span class="pipeline-state">${h(title)}</span>
      <div>${dataPhaseInfo(key, phase)}</div>`;
    // Keep open gap lists, focus and scrolling intact during job polling.
    if (row.lastContent !== content) {
      row.id = "data-phase-" + key;
      row.dataset.state = status;
      row.innerHTML = content;
      row.lastContent = content;
    }
  });
  while (list.children.length > entries.length) list.lastElementChild.remove();
  return issues;
}

function renderDataGroup(group, title, phases, current, job) {
  const entries = Object.entries(phases).filter(([key]) => current?.[key]);
  const problems = renderDataRows(group.querySelector("ol"), entries, current, job);
  const active = entries.filter(([key]) => ["running", "queued"].includes(current[key].status));
  const scores = phases.stock_score && current?.stock_score;
  const extra = phases.stock_score && current?.daily?.secondary_pending && current.daily.core_status === "completed";
  group.hidden = !entries.length && !extra && !group.querySelector("#data-research-cutoff")?.textContent;
  group.querySelector("summary").textContent = [title, entries.length ? `${entries.length} 项` : "",
    active.length ? `${active.length} 项处理中` : "", problems.length ? `${problems.length} 项需关注` : "",
    scores && !completePhase(scores.status) ? scores.date ? `V2 评分至 ${scores.date}` : "V2 评分待补齐" : "",
    extra ? "日报研究附项待补齐" : ""].filter(Boolean).join(" · ");
  const alerts = group.querySelector(".data-task-alerts");
  alerts.hidden = !problems.length && !extra;
  const buttons = problems.map(item => item.button).join("") +
    (extra ? phaseButton("daily", "日报研究附项", "查看明细") : "");
  if (alerts.lastContent !== buttons) alerts.innerHTML = alerts.lastContent = buttons;
  return problems;
}

function renderDataPipeline(current, job, supervision) {
  const list = $("#data-pipeline");
  const issues = [], running = [];
  let finished = 0, total = 0;
  for (const [name, keys] of closeSteps) {
    const entries = keys.filter(key => current?.[key] || requiredDataPhases.includes(key) || key === "daily" && supervision)
      .map(key => [key, dataPhases[key]]);
    if (!entries.length) continue;
    const item = list.children[total++] || list.appendChild(document.createElement("li"));
    if (!item.firstElementChild) item.innerHTML = `<details><summary></summary><ol class="data-pipeline" aria-label="${name}明细"></ol></details>`;
    const details = item.firstElementChild;
    const problems = renderDataRows(details.querySelector("ol"), entries, current, job);
    const statuses = entries.map(([key]) => phaseState(current?.[key]));
    const active = statuses.some(status => ["running", "queued"].includes(status));
    const done = statuses.every(completePhase);
    const status = done ? "completed" : active ? "running" : problems.length ? "partial" : "waiting";
    if (done) finished++;
    if (active) running.push(name);
    issues.push(...problems);
    const first = current?.[problems[0]?.key];
    const label = retryLabels[first?.retry_kind] || (first ? phaseLabels[first.status] : phaseLabels[status]);
    const summary = details.querySelector("summary");
    const line = `<span>${count(total)}</span><strong>${name}</strong><b>${h(label)}</b>`;
    if (summary.lastContent !== line) summary.innerHTML = summary.lastContent = line;
    // Preserve the user's expansion and keyboard focus across unchanged polls.
    if (item.dataset.state !== status) {
      item.dataset.state = status;
      if (active || problems.length) details.open = true;
      else if (done && !details.contains(document.activeElement) && !details.querySelector("details[open]")) details.open = false;
    }
  }
  while (list.children.length > total) list.lastElementChild.remove();
  const progress = $("#task-progress");
  progress.hidden = !current;
  const last = supervision?.last_progress_at;
  if (current) progress.innerHTML = `<strong>收盘主流程　${finished} / ${total}</strong>
    <span>${running.length && !supervision?.stalled ? "处理中 · " + running.join("、") : current.checked_at ? "核验于 " + h(shortTime(current.checked_at)) : ""}</span>
    <progress aria-label="收盘流程进度" value="${finished}" max="${total}"></progress>
    ${last ? `<span>最近进展 ${h(shortTime(last))}</span>` : ""}
    ${supervision?.local_watch && !dataJobActive(job) ? "<span>本地证据更新后自动复核</span>" : ""}`;
  const training = renderDataGroup($("#data-training-tasks"), "训练与进化", trainingPhases, current, job);
  const phases = current?.confirmation?.observation_only ? {...researchPhases, confirmation: "上线观察"} : researchPhases;
  const extra = renderDataGroup($("#data-research-tasks"), "研究辅助", phases, current, job);
  // The first unresolved cause gets the banner. All other independent errors stay in their own sections.
  const root = issues[0] || training[0] || extra[0];
  const release = root?.key === "publication" && current.evolution?.state === "selected" && current.publication;
  const alert = supervision?.alert;
  const next = dataJobActive(job) ? null : release ? release.next_retry_at : supervision?.next_retry_at || current?.[root?.key]?.next_retry_at;
  const gap = root?.key === "tail" ? tailGap(current.tail) : "";
  const attention = $("#data-attention");
  attention.hidden = !root && !alert && !next;
  attention.classList.toggle("critical", Boolean(alert));
  const content = [
    alert ? `<strong>${h(alert)}</strong>` : "",
    root && !supervision?.stalled ? release
      ? `<strong>选优完成，${release.status === "retrying" ? "接管等待重试" : "接管受阻"}</strong>` +
        '<span>模拟账户继续沿用当前版本。</span><button class="table-button" type="button" data-phase-key="publication">查看原因</button>'
      : root.button : "",
    gap ? `<span>${h(gap)}</span>` : "",
    next ? `<span>下次检查 ${h(shortTime(next))}</span>` : "",
  ].join("");
  if (attention.lastContent !== content) attention.innerHTML = attention.lastContent = content;
}

$("#page-data").addEventListener("click", (event) => {
  const key = event.target.closest("[data-phase-key]")?.dataset.phaseKey;
  const row = document.getElementById("data-phase-" + key);
  if (row) {
    const group = row.closest("details");
    if (group) group.open = true;
    row.tabIndex = -1;
    row.focus({ preventScroll: true });
    row.scrollIntoView({ block: "center" });
  }
});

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
  const active = dataJobActive(job);
  const supervision = payload?.target_date && payload.supervision?.day_id === payload.target_date ? payload.supervision : null;
  const current = payload?.current_readiness && { ...payload.current_readiness };
  // A report preview may be readable while its remaining sections are being written.
  const sections = Object.values(current?.daily?.stages || {});
  const optionalReport = current?.daily?.status === "partial" && current.daily.core_status === "completed" && current.daily.secondary_pending;
  if (optionalReport) {
    current.daily = { ...current.daily, status: "completed" };
  } else if (current?.daily?.status === "partial" && sections.some(item => item.status === "running")
      && !sections.some(item => problemPhase(item.status))) {
    current.daily = { ...current.daily, status: "running" };
  }
  if (active && current && job.target_date === payload.target_date) {
    const stages = job.result?.pipeline || {};
    if (!stages.raw && (progress || ["stocks", "benchmark"].includes(job.phase))) {
      current.raw = { status, date: job.target_date, message: job.message, latest_date: current.raw?.latest_date };
    }
    if (!stages.market && current.market?.status === "stale" && !current.market.last_error) {
      current.market = { ...current.market, status: "waiting" };
    }
    // Polling a new job must not show a previous attempt's deadline as a future retry.
    for (const key of [...requiredDataPhases, "ledger"]) {
      const phase = current[key];
      if (!stages[key] && (phase?.status === "retrying" && phase.next_retry_at ||
          phase?.status === "blocked" && (phase.last_error || phase.staged))) {
        current[key] = { date: phase.date, status: "pending", message: "等待本轮核验。" };
      }
    }
    // Live receipts advance synchronous stages. A dispatch receipt cannot prove a training or optimization result.
    for (const [key, stage] of Object.entries(stages)) {
      if (key === "stock_score" || ["retraining", "evolution", "confirmation", "daily"].includes(key) && stage.status === "completed") continue;
      if (key === "evolution" && current.evolution?.state === "selected" && current.evolution.date === job.target_date) continue;
      if (key === "raw") {
        const missing = job.result.raw_recheck?.missing;
        current.raw = { ...stage, latest_date: job.result.stock_update?.after?.latest_date || current.raw?.latest_date,
          missing_count: missing?.length ?? (stage.status === "completed" ? 0 : null), missing_examples: missing?.slice(0, 8) };
      } else {
        current[key] = { date: job.target_date, ...stage.result, ...stage };
      }
    }
  }
  const phases = requiredDataPhases.map(key => phaseState(current?.[key]));
  if (current?.ledger) phases.push(phaseState(current.ledger));
  const ready = current && phases.every((value) => ["completed", "ready", "skipped"].includes(value));
  const daily = current?.daily?.status;
  const reportRunning = daily === "running" || daily === "queued";
  const dailyPending = daily && !["completed", "ready", "skipped"].includes(daily);
  if (dailyPending) phases.push(daily);
  const delivery = current?.delivery;
  const checking = delivery && !delivery.production_ready;
  const personal = current?.personal;
  const personalPending = personal && !completePhase(personal.status);
  if (personalPending) phases.push(personal.status);
  if (checking) phases.push(delivery.status);
  const researchProblem = ["shadow", "fusion", "retraining", "evolution"].some(key => problemPhase(phaseState(current?.[key])));
  const partial = delivery?.production_ready && (delivery.status === "partial" || dailyPending);
  const retrying = phases.includes("retrying");
  const blocked = !(ready && partial) && !retrying && phases.some((value) => ["blocked", "failed", "interrupted", "unavailable"].includes(value));
  const tailReason = problemPhase(phaseState(current?.tail)) && retryLabels[current.tail.retry_kind];
  statePill.textContent = state.dataStatusError ? "请求失败" : supervision?.stalled ? "进度停滞"
    : active || !current ? updateLabels[status] || "未开始"
    : tailReason && !problemPhase(phaseState(current.raw)) ? tailReason
    : ready && reportRunning ? `收盘报告${phaseLabels[daily]}`
    : ready && checking ? `市场交付${phaseLabels[delivery.status] || "待核验"}`
    : ready && personalPending && !dailyPending ? `组合评分${phaseLabels[personal.status] || "待核验"}`
    : ready && partial ? "主账户已核对 · 部分待补齐"
    : ready && dailyPending ? `收盘报告${phaseLabels[daily] || "待核验"}`
    : ready && delivery?.production_ready && daily === "completed" ? "主账户已交付"
    : ready && optionalReport ? "主报告已就绪"
    : blocked ? "处理受阻" : retrying ? "等待重试"
    : ready ? daily ? "收盘报告已就绪" : "回测数据已就绪" : "数据待核验";
  statePill.className = `pill ${state.dataStatusError || supervision?.stalled || !active && blocked && !supervision?.local_watch ? "fail" : current && (!ready || dailyPending || checking || personalPending || partial) && !active ? "warn" : ""}`;
  const account = delivery?.production_ready && delivery.channels?.production;
  $("#data-update-metrics").innerHTML = metricItems([
    ["目标交易日", payload?.target_date],
    ["行情已入库至", current?.raw?.latest_date || state.overview?.data?.latest_date],
    ["评分与回测截至", current?.replay?.end || payload?.current_readiness?.replay?.date],
    ...(Number.isInteger(current?.raw?.download_pending)
      ? [["原仓待补采", count(current.raw.download_pending)], ["暂存无交易", count(current.raw.staged_no_trade)]]
      : [["原始仓待核验", count(current?.raw?.missing_count)]]),
    ...(account?.model_id ? [["日结模型", account.model_id], ["账户信号日", account.signal_date]] : []),
    ...(active && progress ? [
      ["任务目标", job.target_date], ["处理进度", `${count(progress.processed)}／${count(progress.total)}`],
    ] : []),
  ]);
  const timing = $("#data-update-timing");
  const hour = Number.isInteger(payload?.update_after_hour) ? String(payload.update_after_hour).padStart(2, "0") : "";
  timing.textContent = readOnlyPreview ? "本预览实例不执行调度任务。" : !hour ? "" : payload.auto_update_after_close
    ? `工作台运行时，每个交易日北京时间 ${hour}:00 自动更新原始仓全部股票和沪深300基准，核验后继续评分与回测。`
    : `交易日北京时间 ${hour}:00 起可更新当日行情。`;
  timing.hidden = !timing.textContent;
  $("#data-update-status").textContent = state.dataStatusError || (state.dataUpdatePending ? "正在提交任务…" : "") ||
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
  $("#update-data").disabled = readOnlyPreview || state.dataUpdatePending || active || reportRunning || !payload || Boolean(payload.update_unavailable_reason);
  const resume = $("#resume-data");
  resume.hidden = !latest || latest.target_date !== payload.target_date ||
    ready && !dailyPending && !optionalReport && !researchProblem && latest.status === "completed";
  const reportOnly = latest?.status === "completed" && ready && (["partial", "blocked"].includes(daily) || optionalReport);
  resume.disabled = resume.hidden || $("#update-data").disabled;
  const pending = current?.raw?.download_pending;
  resume.textContent = reportOnly ? optionalReport ? "恢复日报研究附项" : "恢复收盘报告"
    : pending > 0 ? `重试 ${count(pending)} 只行情` : pending === 0 ? "继续校验"
    : ready ? "恢复未完成任务" : "恢复收盘主流程";
  $("#resume-help").hidden = resume.hidden;
  $("#resume-help").textContent = reportOnly ? "先核对行情和执行版本。版本未变化时仅恢复未完成的报告阶段。" :
    pending > 0 ? "复核暂存证据后补采未决日线，再继续成交参考和交易状态核验。证据变化时重新检查缺口。" :
    pending === 0 ? "当前没有待补采日线。继续核验成交参考和交易状态，发布后再复核原仓。" :
    "恢复时先核对行情版本，复用已通过核验的结果。行情有变化时会重新更新。";
  const summary = stock?.summary;
  const missingBenchmark = arr(coverage?.missing_benchmark_sessions);
  const missingStocks = arr(coverage?.missing_stock_sessions);
  const incomplete = arr(coverage?.incomplete_sessions);
  const uncertainBenchmark = arr(coverage?.unverified_benchmark_update_sessions);
  renderDataPipeline(current || job?.result?.pipeline || payload?.pipeline, job, supervision);
  window.CloseDiagnostics?.monitor(payload);
  if (window.ResearchJobs) {
    let section = $("#data-research-jobs");
    if (!section) {
      section = document.createElement("div");
      section.id = "data-research-jobs";
      $("#data-pipeline").after(section);
    }
    const html = window.ResearchJobs.render(payload?.research_jobs) || "";
    section.hidden = !html;
    if (section.lastContent !== html) section.innerHTML = section.lastContent = html;
  }
  const historyList = $("#data-update-history");
  historyList.parentElement.hidden = !arr(payload?.history).length;
  historyList.innerHTML = arr(payload?.history).map((item) => `<li>
    <strong>${h(item.target_date)} · ${h(updateOrigins[item.origin] || "工作台")} · ${h(updateLabels[item.status] || item.status)}</strong>
    <p>${h(shortTime(item.updated_at))}</p><p>${h(item.message)}</p>
    <dl class="update-run-identity">${identityMetric("任务编号", item.job_id)}</dl></li>`).join("");
  $("#data-update-result").parentElement.hidden = !latest;
  $("#data-update-result").innerHTML = latest ? `<section class="update-result" aria-label="最近一次更新任务">
    <h3>上次任务记录</h3><p>${h([updateOrigins[latest.origin] || "工作台", latest.target_date, updateLabels[latest.status] || latest.status].filter(Boolean).join(" · "))}</p>
    <p class="strategy-note">${h(shortTime(latest.finished_at || latest.updated_at))}</p>
    <p>${h(latest.message)}</p>${result ? metrics([
      ["成功处理", count(summary?.success)], [result.raw_recheck ? "复核后待补" : "失败", count(result.raw_recheck?.missing?.length ?? summary?.failed)],
      ["达到目标日", count(summary?.target_success)],
      ...(Number.isInteger(summary?.cache_hits) ? [["复用有效日线", count(summary.cache_hits)]] : []),
      ...(Number.isInteger(summary?.verified_no_trade) ? [["已核实无交易", count(result.raw_recheck?.verified_no_trade ?? summary.verified_no_trade)]] : []),
      ...(summary?.staged_no_trade && !result.raw_recheck?.passed ? [["暂存无交易", count(summary.staged_no_trade)]] : []),
      ["沪深300", benchmark?.status === "success" ? "更新成功" : benchmark ? "更新失败" : "本次无记录"],
    ]) : ""}
    ${missingStocks.length ? `<p class="warn-text">缺少股票行情的交易日 ${h(missingStocks.join("、"))}</p>` : ""}
    ${incomplete.length ? `<p class="warn-text">有 ${count(incomplete.length)} 个交易日未通过股票覆盖检查。</p>` : ""}
    ${missingBenchmark.length ? `<p class="warn-text">缺少已核验收盘基准的交易日 ${h(missingBenchmark.join("、"))}</p>` : ""}
    ${uncertainBenchmark.length ? `<p class="strategy-note">有 ${count(uncertainBenchmark.length)} 个基准交易日缺少抓取时间记录。</p>` : ""}
    ${benchmark?.error ? `<p class="warn-text">${h(benchmark.error)}</p>` : ""}
    ${benchmarkRepairs?.status === "applied" && arr(benchmarkRepairs.rows).length ? `<p>已修复沪深300盘中旧值 ${h(benchmarkRepairs.rows.map((row) => row.date).join("、"))}</p>` : ""}
    ${benchmarkRepairs?.status === "blocked" && arr(benchmarkRepairs.blocked).length ? `<p class="warn-text">基准修复待核验 ${h(benchmarkRepairs.blocked.map((row) => row.date).join("、"))}</p>` : ""}
    ${arr(stock?.failure_examples).length ? `<details><summary>${result.raw_recheck?.passed ? "查看复核前的下载异常" : "查看失败样例"}</summary><ul>${stock.failure_examples.map((item) => `<li>${h(item)}</li>`).join("")}</ul></details>` : ""}
    <dl class="update-run-identity">${identityMetric("任务编号", latest.job_id)}</dl></section>` : "";
}

function scheduleDataPoll() {
  clearTimeout(state.dataPollTimer);
  state.dataPollTimer = null;
  if (document.hidden) return;
  const job = state.dataStatus?.active_job || state.dataStatus?.job;
  const tracking = dataJobActive(job) && !$("#page-data").hidden;
  state.dataPollTimer = setTimeout(() => {
    // Job polls do not carry the supervisor's stall and progress checks.
    if (tracking) return Date.now() - state.dataStatusAt < 30000
      ? pollDataJob(job.job_id, state.dataGeneration) : refreshDataStatus();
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
    state.dataStatusAt = Date.now();
    state.dataStatusError = "";
    renderDataUpdate();
    window.CloseReport?.onDataStatus();
    const scores = result.current_readiness?.stock_score;
    if (scores?.base_run_id) document.dispatchEvent(new CustomEvent("khquant:stock-score", { detail: scores }));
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

async function submitDataUpdate(resume, delivery) {
  if (readOnlyPreview || state.dataUpdatePending || dataJobActive(state.dataStatus?.active_job || state.dataStatus?.job)) return;
  clearTimeout(state.dataPollTimer);
  const generation = ++state.dataGeneration;
  state.dataUpdatePending = true;
  state.dataStatusError = "";
  renderDataUpdate();
  let job;
  try {
    job = await api("/api/data/updates", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: resume ? JSON.stringify({ resume: true, delivery }) : "{}",
    });
    if (generation === state.dataGeneration && !delivery) state.dataStatus = { ...state.dataStatus, supervision: null, job, active_job: dataJobActive(job) ? job : null };
  } catch (error) {
    if (generation === state.dataGeneration) state.dataStatusError = error.message;
  } finally {
    state.dataUpdatePending = false;
    renderDataUpdate();
    scheduleDataPoll();
  }
  if (job && generation === state.dataGeneration) {
    if (job.delivery_retry_requested) {
      await refreshDataStatus();
      if (!state.dataStatusError) $("#data-update-status").textContent = job.message;
    } else if (job.daily_retry_requested) {
      await Promise.allSettled([refreshDataStatus(), window.CloseReport?.refresh()]);
      if (!state.dataStatusError) $("#data-update-status").textContent = "已请求恢复未完成的收盘报告，进度将自动刷新。";
    } else await pollDataJob(job.job_id, generation);
  }
}

$("#update-data").addEventListener("click", () => submitDataUpdate(false));
$("#resume-data").addEventListener("click", () => submitDataUpdate(true));
$("#data-pipeline").addEventListener("click", (event) => {
  const run = event.target.closest("[data-recheck-market]")?.dataset.recheckMarket;
  if (run) submitDataUpdate(true, run);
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
  const page = views.has(requested) ? requested : retired || "daily";
  if (retired) {
    const params = new URLSearchParams(location.hash.split("?")[1]);
    const symbol = params.get("symbol");
    const query = retired === "stock-chart" && symbol ? `?${new URLSearchParams({ symbol })}` : "";
    history.replaceState(null, "", `#${page}${query}`);
  }
  const previous = $("#workspace").dataset.workbenchPage;
  $("#workspace").dataset.workbenchPage = page;
  for (const name of views) {
    const section = $(`#page-${name}`);
    if (section) section.hidden = name !== page;
  }
  if (previous && previous !== page) window.scrollTo?.(0, 0);
  const nav = $(".navigation");
  if ($("#menu-toggle").getAttribute("aria-expanded") === "true") toggleMobileMenu(false);
  const link = nav.querySelector(`[data-page="${page}"]`);
  nav.querySelector("[aria-current]")?.removeAttribute("aria-current");
  link.setAttribute("aria-current", "page");
  const group = link.closest("details");
  if (group) group.open = true;
  document.title = `${link.textContent.trim()} · KHQuant`;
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
  const requests = [refreshOverview(), readCurrentModel({ refresh: true }), refreshDataStatus(), window.CloseReport?.refresh()];
  Promise.allSettled(requests).then(() => { refresh.disabled = false; });
});
const smallNav = window.matchMedia("(max-width: 670px)");
function toggleMobileMenu(open) {
  const button = $("#menu-toggle");
  button.textContent = open ? "收起栏目" : "全部栏目";
  button.setAttribute("aria-expanded",String(open));
  if (!open) document.querySelectorAll(".navigation details").forEach(group => { group.open = true; });
}
$("#menu-toggle").addEventListener("click",event => toggleMobileMenu(event.currentTarget.getAttribute("aria-expanded") !== "true"));
$(".navigation").addEventListener("click", event => {
  if (smallNav.matches && event.target.closest("a")) toggleMobileMenu(false);
});
$(".sidebar").addEventListener("keydown", event => {
  if (event.key === "Escape" && $("#menu-toggle").getAttribute("aria-expanded") === "true") {
    toggleMobileMenu(false);
    $("#menu-toggle").focus();
  }
});
$(".skip-link").addEventListener("click", event => {
  event.preventDefault();
  $("#workspace").focus();
  $("#workspace").scrollIntoView({block:"start"});
});
smallNav.addEventListener("change", () => {
  toggleMobileMenu(false);
  if (smallNav.matches) showPage();
});
window.addEventListener("hashchange", showPage);
showPage();
refreshOverview();
refreshDataStatus();
