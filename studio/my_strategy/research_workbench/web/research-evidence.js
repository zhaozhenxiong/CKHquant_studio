"use strict";

(() => {
  const open = $("#stock-evidence-open");
  const close = $("#stock-evidence-close");
  const panel = $("#stock-evidence-panel");
  const form = $("#stock-evidence-form");
  const date = $("#stock-evidence-date");
  const windowField = $("#stock-evidence-window");
  const keywords = $("#stock-evidence-keywords");
  const index = $("#stock-evidence-index");
  const contextNote = $("#stock-evidence-context");
  const feedback = $("#stock-evidence-feedback");
  const results = $("#stock-evidence-results");
  const submit = $("#stock-evidence-submit");
  const endpoint = "/api/research-evidence";
  const horizons = ["5", "10", "20"];
  const proportion = new Intl.NumberFormat("zh-CN", { style: "percent", maximumFractionDigits: 2 });
  const count = new Intl.NumberFormat("zh-CN");
  let context = null;
  let active = null;

  const validDate = (value) => /^\d{4}-\d{2}-\d{2}$/.test(value || "");
  const validSymbol = (value) => /^\d{6}\.(SH|SZ|BJ)$/.test(value || "");
  const pct = (value) => Number.isFinite(value) ? proportion.format(value) : "—";
  const integer = (value) => Number.isFinite(value) ? count.format(value) : "—";

  function setFeedback(message = "", error = false) {
    feedback.textContent = message;
    feedback.classList.toggle("error", error);
  }

  function clearSearch() {
    active?.abort();
    active = null;
    submit.disabled = !context;
    submit.textContent = "检索历史案例";
    form.removeAttribute("aria-busy");
    results.replaceChildren();
    results.hidden = true;
    setFeedback();
  }

  function updateContext(next) {
    const available = validSymbol(next?.symbol) && validDate(next?.date);
    if (available && context?.symbol === next.symbol && context?.date === next.date) return;
    context = available ? next : null;
    date.value = context?.date || "";
    date.max = context?.date || "";
    date.disabled = !context;
    open.disabled = !context;
    contextNote.textContent = context
      ? `当前个股 ${context.symbol}${context.name ? ` ${context.name}` : ""}，图上最后交易日 ${context.date}。`
      : "等待图表载入有效日 K。";
    clearSearch();
  }

  function showIndex(value) {
    const basis = value?.price_basis === "unadjusted" ? "（未复权日线）" : "";
    index.textContent = value?.status === "ready"
      ? `索引截至 ${value.latest_date}${basis}，覆盖 ${integer(value.symbols)} 只证券，${integer(value.cases)} 个历史窗口。`
      : "相似案例索引暂不可用。";
  }

  async function loadIndex() {
    index.textContent = "正在读取相似案例索引…";
    try {
      showIndex(await api(`${endpoint}/status`));
    } catch {
      index.textContent = "索引状态读取失败。可重新打开面板重试。";
    }
  }

  function chartLink(item) {
    if (!validSymbol(item.symbol) || !validDate(item.start) || !validDate(item.end)) return "";
    const query = new URLSearchParams({ symbol: item.symbol, start: item.start, end: item.end });
    return `#stock-chart?${query}`;
  }

  function renderCase(item) {
    const href = chartLink(item);
    const label = [item.symbol, item.name].filter(Boolean).join(" ");
    const title = href
      ? `<a href="${h(href)}" target="_blank" rel="noopener" aria-label="${h(`在新标签页查看 ${label} 的案例 K 线`)}">${h(label)}</a>`
      : `<strong>${h(label)}</strong>`;
    const subtitle = [item.industry, `${item.start} 至 ${item.end}`].filter(Boolean).join(" · ");
    const score = Number.isFinite(item.score) ? `<span>相似度 ${pct(item.score)}</span>` : "";
    const outcomes = horizons.map((days) => {
      const outcome = item.outcomes?.[days];
      const asOf = validDate(outcome?.date) ? ` title="截至 ${h(outcome.date)}"` : "";
      return `<div${asOf}><dt>${days} 日收益</dt><dd>${pct(outcome?.return)}</dd></div>`;
    }).join("");
    return `<li><div class="stock-evidence-case-head">${title}<span>${h(subtitle)}</span>${score}</div>
      ${item.summary ? `<p>${h(item.summary)}</p>` : ""}
      <dl class="stock-evidence-outcomes">${outcomes}</dl></li>`;
  }

  function renderStatistics(statistics) {
    const rows = horizons.map((days) => {
      const value = statistics?.[days];
      const range = Number.isFinite(value?.p25_return) && Number.isFinite(value?.p75_return)
        ? `${pct(value.p25_return)} 至 ${pct(value.p75_return)}` : "—";
      const sample = value?.sufficient === false
        ? `<span class="stock-evidence-low-sample" title="样本不足">${integer(value.n)}（偏少）</span>` : integer(value?.n);
      return `<tr><th scope="row">${days} 日</th><td class="numeric">${sample}</td><td class="numeric">${pct(value?.positive_fraction)}</td>
        <td class="numeric">${pct(value?.median_return)}</td><td class="numeric">${range}</td>
        <td class="numeric">${pct(value?.median_relative_return)}</td><td class="numeric">${pct(value?.median_max_drawdown)}</td></tr>`;
    }).join("");
    return `<section><h3 id="stock-evidence-statistics-title">历史后续走势</h3>
      <div class="table-scroll" role="region" aria-labelledby="stock-evidence-statistics-title" tabindex="0">
        <table aria-labelledby="stock-evidence-statistics-title"><thead><tr><th scope="col">交易日</th>
          <th scope="col" class="numeric">样本</th><th scope="col" class="numeric">上涨占比</th>
          <th scope="col" class="numeric">收益中位数</th><th scope="col" class="numeric">收益 P25–P75</th>
          <th scope="col" class="numeric">超额收益中位数</th><th scope="col" class="numeric">最大回撤中位数</th>
        </tr></thead><tbody>${rows}</tbody></table>
      </div></section>`;
  }

  function renderResult(payload, resource, requested) {
    const query = payload.query || {};
    const cases = Array.isArray(payload.cases) ? payload.cases : [];
    const counterexamples = Array.isArray(payload.counterexamples) ? payload.counterexamples : [];
    const stats = payload.statistics || {};
    const run = payload.index?.run_id;
    if (payload.index?.status === "ready") showIndex(payload.index);
    const selection = query.anchor && query.anchor !== requested.as_of
      ? `（最近可用交易日 ${query.anchor}）` : "";
    const source = `${query.symbol || requested.symbol} · 截至 ${query.as_of || requested.as_of}${selection} · ${query.window || requested.window} 日窗口`;
    const limited = payload.assessment === "limited_sample" || payload.status === "insufficient"
      || horizons.some((days) => stats[days]?.sufficient === false);
    const threshold = Number.isFinite(payload.minimum_samples) ? `（各期限至少 ${payload.minimum_samples} 例）` : "";
    const sample = Number.isFinite(payload.sample_size) ? `至少一期纳入统计的案例为 ${payload.sample_size} 个。` : "";
    const noCases = "当前条件没有找到可用历史案例。可缩短窗口或清空关键词再检索。";
    const status = cases.length
      ? `显示 ${cases.length} 个历史案例。${sample}${limited ? `至少一个观察期限样本偏少${threshold}。` : ""}`
      : (query.summary ? noCases : payload.message || payload.reason || noCases);
    setFeedback(status, payload.status === "unavailable");
    if (!cases.length && !query.summary) return;
    results.hidden = false;
    results.innerHTML = `<div><h3>查询依据</h3><p class="stock-evidence-citations">${h(source)}</p>
      ${query.summary ? `<p>${h(query.summary)}</p>` : ""}</div>
      ${Object.keys(stats).length ? renderStatistics(stats) : ""}
      ${cases.length ? `<section aria-label="匹配案例"><h3>匹配案例</h3><ul class="stock-evidence-list">${cases.map(renderCase).join("")}</ul></section>` : ""}
      ${counterexamples.length ? `<details open><summary>代表性反例（${counterexamples.length}）</summary>
        <ul class="stock-evidence-list">${counterexamples.map(renderCase).join("")}</ul></details>` : ""}
      <div class="stock-evidence-citations"><p>统计仅计入研究截止日前已观察完整的后续区间。相似度用于排序。</p>
        ${run ? `<p>索引运行 ${h(run)}</p>` : ""}<p><a href="${h(resource)}" target="_blank" rel="noopener">查看证据 JSON</a></p></div>`;
  }

  document.addEventListener("khquant:stock-chart-context", (event) => updateContext(event.detail));
  open.addEventListener("click", () => {
    panel.hidden = false;
    open.setAttribute("aria-expanded", "true");
    date.focus({ preventScroll: true });
    panel.scrollIntoView({ block: "start" });
    void loadIndex();
  });
  close.addEventListener("click", () => {
    panel.hidden = true;
    open.setAttribute("aria-expanded", "false");
    open.focus();
  });
  form.addEventListener("input", clearSearch);
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!context || active || !form.reportValidity()) return;
    const requested = { symbol: context.symbol, as_of: date.value, window: windowField.value, limit: "8" };
    if (keywords.value.trim()) requested.q = keywords.value.trim();
    const resource = `${endpoint}/search?${new URLSearchParams(requested)}`;
    clearSearch();
    const request = new AbortController();
    active = request;
    form.setAttribute("aria-busy", "true");
    submit.disabled = true;
    submit.textContent = "检索中…";
    setFeedback("正在检索历史形态与结构事件…");
    try {
      const payload = await api(resource, { signal: request.signal });
      if (active === request) renderResult(payload, resource, requested);
    } catch (error) {
      if (active === request) setFeedback(`检索失败。${error.message || "请重试。"}`, true);
    } finally {
      if (active === request) {
        active = null;
        submit.disabled = !context;
        submit.textContent = "检索历史案例";
        form.removeAttribute("aria-busy");
      }
    }
  });
})();
