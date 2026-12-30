"use strict";

(() => {
  const endpoint = "/api/rag-shadow";
  const open = $("#stock-shadow-open");
  const close = $("#stock-shadow-close");
  const panel = $("#stock-shadow-panel");
  const headline = $("#stock-shadow-subtitle");
  const metadata = $("#stock-shadow-metadata");
  const feedback = $("#stock-shadow-feedback");
  const details = $("#stock-shadow-details");
  const refresh = $("#stock-shadow-refresh");
  const replay = $("#stock-shadow-replay");
  const current = $("#stock-shadow-current");
  const fusionStatus = $("#stock-fusion-status");
  const fusionReport = $("#stock-fusion-report");
  const fusionSignal = $("#stock-fusion-signal");
  const statusLabels = { ready: "已封存", waiting: "等待输入", abstain: "已弃权", unavailable: "暂无结果" };
  const pctFormat = new Intl.NumberFormat("zh-CN", { style: "percent", maximumFractionDigits: 3 });
  const integer = new Intl.NumberFormat("zh-CN");
  let chart = null;
  let latestReplay = "";
  let selectedReplay = "";
  let statusRequest = null;
  let stockRequest = null;

  const validDate = (value) => typeof value === "string" && /^\d{4}-\d{2}-\d{2}$/.test(value);
  const validSymbol = (value) => typeof value === "string" && /^\d{6}\.(SH|SZ|BJ)$/.test(value);
  const pct = (value) => Number.isFinite(value) ? pctFormat.format(value) : "—";
  const string = (value) => typeof value === "string" ? value : "";
  const count = (value) => Number.isSafeInteger(value) && value >= 0 ? integer.format(value) : "—";

  function safeLink(value, permitted) {
    if (!string(value).startsWith("/")) return "";
    try {
      const url = new URL(value, location.href);
      return url.origin === location.origin && permitted.includes(url.pathname) ? url.pathname + url.search : "";
    } catch {
      return "";
    }
  }

  function fields(items) {
    return items.map(([label, value]) =>
      `<div><dt>${h(label)}</dt><dd>${h(value || "—")}</dd></div>`,
    ).join("");
  }

  function setFeedback(message, error = false) {
    feedback.textContent = message;
    feedback.classList.toggle("error", error);
  }

  function updateActions() {
    replay.hidden = !!selectedReplay || !validDate(latestReplay);
    replay.disabled = !chart;
    if (!replay.hidden) replay.textContent = `查看工程回放 ${latestReplay}`;
    current.hidden = !selectedReplay;
  }

  function showStatus(value) {
    latestReplay = string(value.latest_replay?.as_of) || string(value.latest_replay);
    const observed = count(value.prospective_sessions);
    const required = count(value.required_sessions);
    const sources = value.attempt?.source_readiness?.verified_through;
    headline.textContent = ["影子运行", statusLabels[value.status] || "状态待核验", string(value.message),
      validDate(value.observation?.first_session) ? `独立观察自 ${value.observation.first_session} 起，原缺口不补记。` : string(value.recovery)]
      .filter(Boolean).join(" · ");
    metadata.innerHTML = fields([
      ["候选股票池", Number.isSafeInteger(value.scope_count) ? `${count(value.scope_count)} 只` : ""],
      ["前瞻验收", `${observed} / ${required} 个交易日`],
      ...(validDate(value.observation?.first_session) ? [["独立影子采集日", count(value.engineering_shadow_days)]] : []),
      ...(value.accounting_review ? [["公司行动对账", { verified: "独立复核通过", blocked: "待核验", waiting: "待结算" }[value.accounting_review.status]]] : []),
      ["行情日期", string(value.data_date)],
      ["索引日期", string(value.index_date)],
      ...(sources ? [["复权核验截至", string(sources.hfq)], ["成交参考核验截至", string(sources.execution_reference)]] : []),
      ["最近尝试", string(value.attempt?.as_of)],
      ...(value.first_missing ? [["最后核验", string(value.last_verified)], ["首个缺口", string(value.first_missing)]]
        : [["最新影子信号日", string(value.as_of)]]),
      ["候选编号", string(value.candidate_id)],
      ["模型版本", string(value.model_version)],
      ["RAG 修订版本", string(value.index_revision)],
    ]);
    metadata.hidden = false;
    updateActions();
  }

  function renderNeighbor(item) {
    const symbol = string(item.symbol);
    const end = string(item.date) || string(item.end);
    const start = string(item.start);
    const href = validSymbol(symbol) && validDate(start) && validDate(end)
      ? `#stock-chart?${new URLSearchParams({ symbol, start, end })}` : "";
    const evidence = safeLink(item.evidence_url, ["/api/research-evidence/case", "/api/stock-chart/view"]);
    const title = href
      ? `<a href="${h(href)}" target="_blank" rel="noopener" aria-label="${h(`查看 ${symbol} 近邻 K 线`)}">${h(symbol)}</a>`
      : `<strong>${h(symbol || "历史近邻")}</strong>`;
    const interval = [start, end].filter(validDate).join(" 至 ");
    return `<li><div class="stock-evidence-case-head">${title}${interval ? `<span>${h(interval)}</span>` : ""}
      ${Number.isFinite(item.score) ? `<span>相似度 ${h(pct(item.score))}</span>` : ""}
      ${evidence ? `<a href="${h(evidence)}" target="_blank" rel="noopener">证据 JSON</a>` : ""}</div></li>`;
  }

  function renderStock(value, requested) {
    if (value.symbol !== requested.symbol || value.state !== requested.mode || (
      value.as_of !== requested.as_of && (value.status === "ready" || value.as_of)
    )) throw new Error("候选响应的股票、日期或运行方式与请求不符。");
    const replaying = requested.mode === "replay";
    const prefix = `${replaying ? "工程回放" : "影子运行"} · ${requested.symbol} · ${requested.as_of}`;
    const reason = string(value.reason) || string(value.message);
    const ledger = safeLink(value.ledger_url, ["/api/rag-shadow/ledger"]);
    const ledgerDate = validDate(value.ledger_as_of) ? ` ${value.ledger_as_of}` : "";
    const accounting = string(value.accounting_review?.message)
      || (value.accounting?.status === "blocked" ? "公司行动证据缺失或权益待对账" : "");
    const ledgerMarkup = ledger ? `<p><a href="${h(ledger)}" target="_blank" rel="noopener">查看模拟成交账本${h(ledgerDate)}</a></p>` : "";
    if (value.status !== "ready") {
      setFeedback(`${prefix} · ${reason || statusLabels[value.status] || "暂无评分"}`);
      if (ledger || accounting) {
        details.innerHTML = `${accounting ? `<p>${h(accounting)}</p>` : ""}${ledgerMarkup}`;
        details.hidden = false;
      }
      return;
    }
    const relative = value.relative ?? {};
    const absolute = value.absolute ?? {};
    const items = Array.isArray(value.neighbors) ? value.neighbors.filter((item) => item !== null && typeof item === "object") : [];
    const nextOpen = validDate(value.execute_date) ? value.execute_date : "";
    const intents = (Array.isArray(value.intents?.normal) ? value.intents.normal : []).map((item) => {
      if (item.side !== "BUY" && item.side !== "SELL") return "";
      const shares = Number.isInteger(item.requested_shares) ? ` ${item.requested_shares} 股` : "";
      return `${item.side === "BUY" ? "买入" : "卖出"}${shares}`;
    }).filter(Boolean).join("、");
    const eligibility = value.eligible === true ? "通过成本门槛" : value.eligible === false ? "未通过成本门槛" : "准入待核验";
    const versions = [
      ["评分候选", string(value.candidate_id)],
      ["评分模型", string(value.model_version)],
      ["评分索引", string(value.index_revision)],
    ].filter(([, version]) => version);
    setFeedback("");
    details.innerHTML = `<div class="stock-shadow-scorehead"><h3>${h(prefix)}</h3>
      <p>${h(replaying ? "历史工程验证 · 模拟成交" : "盘后影子信号 · 次日模拟成交")}</p></div>
      <dl class="stock-shadow-facts">${fields([
        ["准入状态", eligibility],
        ["相对收益 Q10", pct(relative.q10)], ["相对收益 Q50", pct(relative.q50)], ["相对收益 Q90", pct(relative.q90)],
        ["绝对收益 Q50", pct(absolute.q50)],
        ...(nextOpen ? [["下一模拟开盘", nextOpen], ["当日订单意图", intents || "无"]] : []),
        ...versions,
      ])}</dl>
      ${accounting ? `<p><strong>账本状态</strong> · ${h(accounting)}</p>` : ""}
      ${reason ? `<p>${h(reason)}</p>` : ""}
      ${items.length ? `<details><summary>历史近邻（${items.length} 条）</summary>
        <ul class="stock-evidence-list">${items.map(renderNeighbor).join("")}</ul></details>` : ""}
      ${ledgerMarkup}`;
    details.hidden = false;
  }

  function resetStock() {
    stockRequest?.abort();
    stockRequest = null;
    details.replaceChildren();
    details.hidden = true;
  }

  async function loadStock() {
    resetStock();
    if (!chart) {
      setFeedback("等待图表载入有效日 K。");
      return;
    }
    const mode = selectedReplay ? "replay" : "shadow";
    const asOf = selectedReplay || chart.date;
    if (!validDate(asOf)) {
      setFeedback("暂无可用的候选评分日。");
      return;
    }
    const requested = { symbol: chart.symbol, as_of: asOf, mode };
    const request = new AbortController();
    stockRequest = request;
    const kind = mode === "replay" ? "工程回放" : "影子";
    setFeedback(`正在读取 ${requested.symbol} 的${kind}评分…`);
    try {
      const payload = await api(`${endpoint}/stock?${new URLSearchParams(requested)}`, { signal: request.signal });
      if (stockRequest === request) renderStock(payload, requested);
    } catch (error) {
      if (stockRequest === request) setFeedback(`评分读取失败。${string(error.message) || "请重试。"}`, true);
    } finally {
      if (stockRequest === request) stockRequest = null;
    }
  }

  async function loadFusion(request) {
    fusionReport.hidden = true;
    fusionSignal.hidden = true;
    fusionStatus.textContent = "正在读取融合策略…";
    try {
      const value = await api("/api/rag-expert-fusion/status", { signal: request.signal });
      if (statusRequest !== request) return;
      const forward = value.forward ?? {};
      const days = count(value.qualified_forward_sessions);
      const winner = string(value.promotion?.winner) || string(forward.winner);
      const lifecycle = value.status === "blocked" ? "融合版本核验未通过" : value.official === true ? "正式策略" : value.status === "research_only" ? "净收益未超过基线"
        : value.status === "ready_for_promotion" ? "达到晋升标准" : value.status === "fallback" ? "已回退到 68/32" : "待登记";
      const interrupted = ["blocked", "missing_session"].includes(forward.status);
      const study = value.observation;
      fusionStatus.textContent = [lifecycle, winner, interrupted ? "独立前瞻中断" : `前瞻观察 ${days} 日`,
        interrupted && (validDate(forward.as_of) ? `最后核验 ${forward.as_of}` : "暂无可核验前瞻日"),
        validDate(value.attempt_day) && `最近尝试 ${value.attempt_day}`,
        validDate(value.scheduled_first_session) && `原定首日 ${value.scheduled_first_session}`,
        forward.status === "missing_session" && validDate(forward.next_session) && `首个缺口 ${forward.next_session}`,
        string(forward.reason), Array.isArray(value.changed_methods) && value.changed_methods.join("、"),
        !study && string(value.recovery),
        study && (study.status === "blocked" ? "新观察暂停，请核对冻结证据" :
          `独立研究 ${string(study.winner)} · 自 ${string(study.first_session)} 起 · 已核验 ${count(study.prospective_sessions)} / ${count(study.required_sessions)} 日`),
        study?.status === "missing_session" && `独立研究缺少 ${string(study.next_session)}`,
        study?.last_attempt?.status === "abstain" && (!study.as_of || study.last_attempt.as_of > study.as_of) && string(study.last_attempt.reason),
        study?.calendar_warning && `日历截至 ${string(study.calendar_last_session)}，待续期`,
        validDate(forward.first_session) && `首日 ${forward.first_session}`,
        forward.calendar_warning && validDate(forward.calendar_last_session) && `已核验日历截至 ${forward.calendar_last_session}`]
        .filter(Boolean).join(" · ");
      const run = string(value.development_run_id);
      if (/^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/.test(run)) {
        fusionReport.href = `/api/rag-expert-fusion/report?${new URLSearchParams({ run_id: run })}`;
        fusionReport.hidden = false;
      }
      fusionSignal.hidden = value.official !== true;
    } catch (error) {
      if (statusRequest === request) fusionStatus.textContent = string(error.message) || "融合状态暂时无法读取。";
    }
  }

  async function loadStatus() {
    statusRequest?.abort();
    const request = new AbortController();
    statusRequest = request;
    headline.textContent = "正在读取候选状态…";
    metadata.hidden = true;
    refresh.disabled = true;
    const fusion = loadFusion(request);
    try {
      const value = await api(`${endpoint}/status`, { signal: request.signal });
      if (statusRequest === request) showStatus(value);
    } catch (error) {
      if (statusRequest === request) {
        headline.textContent = `候选状态读取失败。${string(error.message) || "请重试。"}`;
        metadata.hidden = true;
        latestReplay = "";
        updateActions();
      }
    } finally {
      await fusion;
      if (statusRequest === request) {
        statusRequest = null;
        refresh.disabled = false;
      }
    }
  }

  document.addEventListener("khquant:stock-chart-context", (event) => {
    const next = event.detail;
    chart = validSymbol(next?.symbol) && validDate(next?.date) ? next : null;
    updateActions();
    if (!panel.hidden) void loadStock();
  });

  open.addEventListener("click", () => {
    panel.hidden = false;
    latestReplay = "";
    selectedReplay = "";
    updateActions();
    open.setAttribute("aria-expanded", "true");
    $("#stock-shadow-title").focus({ preventScroll: true });
    panel.scrollIntoView({ block: "start" });
    void loadStatus();
    void loadStock();
  });
  close.addEventListener("click", () => {
    panel.hidden = true;
    resetStock();
    statusRequest?.abort();
    statusRequest = null;
    refresh.disabled = false;
    open.setAttribute("aria-expanded", "false");
    open.focus();
  });
  refresh.addEventListener("click", () => {
    void loadStatus().then(() => { if (!panel.hidden) void loadStock(); });
  });
  replay.addEventListener("click", () => {
    if (!validDate(latestReplay) || !chart) return;
    selectedReplay = latestReplay;
    updateActions();
    current.focus();
    void loadStock();
  });
  current.addEventListener("click", () => {
    selectedReplay = "";
    updateActions();
    (replay.hidden ? refresh : replay).focus();
    void loadStock();
  });
})();
