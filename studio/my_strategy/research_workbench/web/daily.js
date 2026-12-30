"use strict";

// A report is an immutable, dated snapshot. Only the latest view follows a new close.
(() => {
  if (!$("#page-daily")) return;
  const prefKey = "khquant.close.preferences.v1";
  const defaults = { theme: "light", account: "production", range: "60", refresh: true };
  const accounts = { production: "生产模型", research_best: "研究优选" };
  const labels = { ready: "已就绪", blocked: "已阻塞", unavailable: "暂无报告", running: "生成中",
    partial: "部分就绪", hold: "维持组合", completed: "已完成", pending: "待核验", waiting: "等待中", failed: "失败",
    matched: "已核对", difference: "有差异" };
  const local = { run: "", data: null, request: 0, pending: false, lastCheck: 0, error: "",
    metric: "net", order: "weight", filter: "", action: "", prefs: { ...defaults } };
  const prefersDark = window.matchMedia("(prefers-color-scheme: dark)");
  const route = () => $("#workspace").dataset.workbenchPage;
  const pages = { daily:"收盘总览", portfolio:"组合与持仓", risk:"风险中心", recap:"策略复盘" };
  const reportPage = () => Object.hasOwn(pages,route());
  const present = v => Number.isFinite(num(v));
  const number = (v, digits = 2) => present(v)
    ? num(v).toLocaleString("zh-CN", { minimumFractionDigits: digits, maximumFractionDigits: digits }) : "—";
  const signed = (v, fmt = pct) => `<span class="${num(v) > 0 ? "price-up" : num(v) < 0 ? "price-down" : ""}">${num(v) > 0 ? "+" : ""}${fmt(v)}</span>`;
  const money = v => present(v) ? Math.abs(v) >= 1e8 ? `${number(v / 1e8)} 亿`
    : Math.abs(v) >= 1e4 ? `${number(v / 1e4)} 万` : `${number(v)} 元` : "—";
  const pill = (label, variant = "") => `<span class="pill ${variant}">${h(label)}</span>`;
  const status = (key, label) => pill(label || labels[key] || "待核验", ["ready", "hold", "completed", "matched"].includes(key)
    ? "" : ["blocked", "failed", "unavailable"].includes(key) ? "fail" : "warn");
  const note = body => `<p class="close-note">${body}</p>`;
  const notice = (body, danger = false) => `<div class="close-notice${danger ? " critical" : ""}" role="status">${body}</div>`;
  const facts = items => `<dl class="close-facts">${items.map(([label, v]) => `<div><dt>${label}</dt><dd>${v}</dd></div>`).join("")}</dl>`;
  const sheet = (head, rows, message = "该日暂无记录") => rows.length
    ? scrollTable(head.map(s => s.startsWith("=") ? [s.slice(1), "numeric"] : [s]), rows) : note(h(message));
  const options = (pairs, cur) => pairs.map(([v, name]) =>
    `<option value="${v === "" ? "" : h(v)}"${v === cur ? " selected" : ""}>${h(name)}</option>`).join("");
  const select = (key, label, pairs, cur) =>
    `<select data-choice="${key}" aria-label="${label}">${options(pairs, cur)}</select>`;
  const link = (href, label) => `<a class="close-link" href="${h(href)}">${label}<span aria-hidden="true"> →</span></a>`;
  const flags = rows => arr(rows).map(row => notice(
    `<strong>${h(row.title)}</strong>${h(row.message)}`, ["danger", "critical", "error", "blocked"].includes(row.level))).join("");

  function applyTheme() {
    const pref = local.prefs.theme;
    const dark = pref === "auto" ? prefersDark.matches : pref === "dark";
    const theme = dark ? "dark" : "light";
    document.documentElement.dataset.theme = theme;
    const button = $("#theme-switch");
    button.title = dark ? "切换浅色模式" : "切换深色模式";
    button.setAttribute("aria-label", button.title);
    document.dispatchEvent(new CustomEvent("khquant:theme", { detail: theme }));
  }

  function settings() {
    try {
      const saved = JSON.parse(localStorage.getItem(prefKey));
      for (const key of Object.keys(defaults)) {
        const input = $("#" + key + "-preference");
        if (key === "refresh" ? typeof saved?.[key] === "boolean"
          : [...input.options].some(o => o.value === saved?.[key])) local.prefs[key] = saved[key];
      }
    } catch { $("#preference-status").textContent = "无法读取本地偏好，已采用默认值。"; }
    local.account = local.prefs.account;
    local.range = local.prefs.range;
    function change(key, value) {
      local.prefs[key] = value;
      if (key === "theme") applyTheme();
      if (key === "account" || key === "range") local[key] = value;
      try {
        localStorage.setItem(prefKey, JSON.stringify(local.prefs));
        $("#preference-status").textContent = "已保存到本机浏览器。";
      } catch { $("#preference-status").textContent = "本地存储不可用，设置仅在当前页面有效。"; }
    }
    for (const [key, value] of Object.entries(local.prefs)) {
      const input = $("#" + key + "-preference");
      const field = key === "refresh" ? "checked" : "value";
      input[field] = value;
      input.addEventListener("change", () => change(key, input[field]));
    }
    $("#theme-switch").addEventListener("click", () => {
      const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      $("#theme-preference").value = theme;
      change("theme", theme);
    });
    prefersDark.addEventListener("change", () => { if (local.prefs.theme === "auto") applyTheme(); });
    applyTheme();
  }

  function toolbar(report = {}) {
    const runs = arr(local.data?.history).filter(item => item.run_id).map(item => {
      const id = text(item.run_id);
      const label = /^\d{8}-\d{6}-\d+/.test(id) ? `${id.slice(9,11)}:${id.slice(11,13)}:${id.slice(13,15)} · ${id.slice(16,22)}` : id;
      return [item.run_id, `${text(item.date)} · ${label}`];
    });
    if (local.run && !runs.some(([run]) => run === local.run)) runs.unshift([local.run, report.date || "指定版本"]);
    const selected = report.accounts?.[local.account];
    const download = report.run_id && local.data?.exports_ready !== false && !local.error &&
      selected?.status === "ready" && (!selected.as_of || selected.as_of === report.date)
      ? `<details class="report-download">
      <summary class="button button-quiet"><svg aria-hidden="true" viewBox="0 0 24 24"><path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5"/></svg>导出</summary>
      <div>${["html", "xlsx", "pdf"].map(format => {
        const params = new URLSearchParams({ run: report.run_id, account: local.account, format });
        return `<a href="/api/daily/export?${h(params)}" download>${format.toUpperCase()}</a>`;
      }).join("")}</div></details>` : "";
    const single = report.direct?.enabled || (!local.run && window.RoundWinner?.enabled);
    const label = report.direct?.state === "active" ? "研究最优" : "当前执行版本";
    return (single ? pill(label + " · 连续账户") : select("account", "模拟账户", Object.entries(accounts), local.account)) +
      select("run", "报告日期与版本", [["", report.date && !local.run ? `最新 · ${report.date}` : "最新报告"], ...runs], local.run) + download;
  }

  function exposure(a) {
    return num(a.equity) > 0 && present(a.market_value) ? pct(a.market_value / a.equity) : "—";
  }

  function overview(a, center = {}) {
    const {totals = {}, change = {}} = center;
    return `<div class="account-strip panel">
      <dl><dt>模拟总资产 · 元</dt><dd>${number(a.equity)}</dd><dd>${present(change.pnl) ? "较昨 " + signed(change.pnl,number) : "现金 " + money(a.cash)}</dd></dl>
      <dl><dt>当日收益</dt><dd>${signed(a.net_return)}</dd><dd>超额 ${signed(a.daily_excess_return)}</dd></dl>
      <dl><dt>累计收益 ${a.start ? `<small>自 ${h(a.start)}</small>` : ""}</dt><dd>${signed(a.total_return)}</dd><dd>超额 ${signed(a.excess_return)}</dd></dl>
      <dl><dt>当前回撤</dt><dd>${pct(a.drawdown)}</dd><dd>最大 ${pct(a.max_drawdown)}</dd></dl>
      <dl><dt>总股票仓位 · ${count(a.positions?.length)} 只</dt><dd>${present(totals.gross_exposure) ? pct(totals.gross_exposure) : exposure(a)}</dd>
        <dd>${present(totals.listed_exposure) ? "在市 " + pct(totals.listed_exposure) : money(a.market_value)}</dd></dl>
    </div>`;
  }

  const severity = ["normal", "attention", "warning", "critical"];
  const levelName = { normal:"正常", attention:"关注", warning:"预警", critical:"严重" };
  const byRisk = (a,b) => severity.indexOf(b.level) - severity.indexOf(a.level);
  const movement = v => !present(v) ? "—" : v > 0 ? `上升 ${count(v)}` : v < 0 ? `下降 ${count(-v)}` : "持平";
  const badge = key => `<span class="risk-badge" data-level="${h(key)}">${levelName[key] || "未评估"}</span>`;

  function briefing(center, account, historical) {
    const {level,summary,checks,change = {},totals = {}} = center;
    const attention = arr(checks).slice().sort(byRisk);
    const first = attention[0] || arr(account.risks)[0];
    const flag = level || (first?.level === "error" ? "critical" : first?.level);
    const noteText = summary || account.plan?.message || "该版本没有风险汇总，请核对持仓与操作计划。";
    const changeText = present(change.exposure) ? `<span>在市仓位较昨 ${signed(change.exposure,v=>number(v*100))} 个百分点</span>` : "";
    return `<section class="close-brief panel" aria-label="收盘摘要">
      <div class="brief-main"><h2>${historical ? "当日摘要" : "今日摘要"}</h2><p>${h(noteText)}</p>
        <div>${changeText}${present(totals.cash) ? `<span>可用现金 ${money(totals.cash)}</span>` : ""}</div></div>
      <div class="brief-risk" data-level="${h(flag)}">
        <div>${badge(flag)}<strong>${first ? h(first.title) : level === "normal" ? "未触发风险提示" : "风险快照缺失"}</strong></div>
        ${first?.message ? `<p>${h(first.message)}</p>` : ""}
        ${link(reportHash("risk"), attention.length ? `查看 ${attention.length} 项风险提示` : "查看风险中心")}
      </div></section>`;
  }

  function exposures(t) {
    return panel("仓位核对", facts([["总股票仓位",pct(t.gross_exposure)],["在市仓位",pct(t.listed_exposure)],
      ["可交易仓位",pct(t.tradable_exposure)],["受限市值",money(t.restricted_value)],["滞留市值",money(t.stranded_value)],
      ["可用现金",money(t.cash)]]) +
      note("总仓位包含滞留市值。在市仓位扣除退市滞留，可交易仓位扣除全部受限市值。三项均以账户总权益为分母。"));
  }

  function riskCenter(center, a, review) {
    const groups = arr(center?.groups).slice().sort(byRisk);
    if (!groups.length) return notice("此版本未记录分项风险检查，以下展示原报告中的组合风险。") + risk(a,review);
    const checks = arr(center.checks).slice().sort(byRisk);
    const cards = groups.map(group => {
      const warnings = checks.filter(c => c.category === group.key);
      const stocks = group.key === "stock" && arr(a.positions).length;
      const details = stocks ? a.positions.map(row => `<li>${security(row)}
        <span>${pct(row.weight)} · ${h(row.status)}</span></li>`).join("") :
        arr(group.details).map(line => `<li>${h(line)}</li>`).join("");
      return `<section class="risk-group" data-level="${h(group.level)}">
        <h3>${h(group.title)}${badge(group.level)}</h3>
        ${warnings.length ? warnings.map(c => `<p><b>${h(levelName[c.level])} · ${h(c.title)}</b>${h(c.message)}</p>`).join("") : `<p>${h(group.message)}</p>`}
        ${details ? `<details class="close-fold"><summary>查看${h(group.title)}依据</summary><ul class="${stocks ? "risk-holdings" : ""}">${details}</ul></details>` : ""}
      </section>`;
    });
    return `<section class="panel"><div class="panel-head"><h2>分项风险检查 ${badge(center.level)}</h2>${link(reportHash("portfolio"),"核对持仓与计划")}</div>
      ${note(h(center.summary))}<div class="risk-groups">${cards.join("")}</div></section>` + exposures(center.totals || {}) + risk(a,review,true);
  }

  // Both curves start at the same close. Missing points are explicit gaps, never zero-filled.
  function chart(a, market) {
    const ranges = [["20", "20 日"], ["60", "60 日"], ["120", "120 日"], ["0", "全部"]];
    const metrics = [["net", a.continuation ? "连续账户收益" : "区间收益"], ["drawdown", "组合回撤"], ["exposure", "在市仓位"], ["turnover", "换手率"], ["breadth", "市场宽度"]];
    if (a.continuation && arr(a.model_history).length) metrics.splice(1,0,["model","当前模型历史回测"]);
    const mode = metrics.some(([key]) => key === local.metric) ? local.metric : "net";
    const returns = mode === "net" || mode === "model";
    const sessions = Number(local.range);
    const rows = arr(mode === "breadth" ? market.history : mode === "model" ? a.model_history : a.history).slice(sessions ? -sessions - (returns ? 1 : 0) : 0);
    const first = rows[0];
    const names = returns ? [mode === "model" ? "模型回测" : "模拟组合", "沪深300"] : [mode === "breadth" ? "站上 20 日均线" : metrics.find(([v]) => v === mode)[1]];
    const compare = (row, key) => {
      const base = !sessions && num(a.initial_cash) > 0 ? a.initial_cash : first[key];
      return num(base) > 0 && present(row[key]) ? row[key] / base - 1 : NaN;
    };
    const points = rows.map(row => returns ? [compare(row, "equity"), compare(row, "benchmark")] : [num(row[mode])]);
    const values = points.flat().filter(Number.isFinite);
    const controls = `<div class="chart-controls">${select("metric", "曲线指标", metrics, mode)}
      <div role="group" aria-label="图表区间">${ranges.map(([value, label]) =>
        `<button type="button" data-range="${value}" aria-pressed="${local.range === value}">${label}</button>`).join("")}</div></div>`;
    if (!values.length) return panel("收盘走势", note("所选区间暂无可核验的曲线数据。"), controls);
    const high = Math.max(0, ...values), low = Math.min(0, ...values);
    const step = Math.max(high - low, .005) / 4;
    const min = low - step * .25, max = low + step * 4.25;
    const x = i => rows.length === 1 ? 500 : i * 1000 / (rows.length - 1);
    const y = v => 240 * (max - v) / (max - min);
    const fmt = v => Math.abs(v) < .00001 ? "0%" : (v * 100).toFixed(step >= .01 ? 1 : 2) + "%";
    const ticks = Array.from({ length: 5 }, (_, i) => low + step * i);
    const paths = names.map((_, j) => {
      let line = "", fill = "", start;
      points.forEach((p, i) => {
        if (!present(p[j])) return;
        if (start == null) start = x(i);
        line += `${present(points[i-1]?.[j]) ? "L" : "M"}${x(i).toFixed(2)},${y(p[j]).toFixed(2)} `;
        if (!present(points[i+1]?.[j])) {
          if (!present(points[i-1]?.[j])) line += "h.1 ";
          fill += `${line.slice(line.lastIndexOf("M"))}V240H${start}Z `;
          start = null;
        }
      });
      return `${j ? "" : `<path d="${fill}" fill="url(#curve-shade)"/>`}
        <path class="curve curve-${j}" d="${line}" fill="none" stroke-linecap="round" vector-effect="non-scaling-stroke"/>`;
    }).join("");
    const dates = [...new Set([0, Math.floor((rows.length - 1) / 2), rows.length - 1])];
    const changes = mode === "net" ? arr(local.data?.report?.direct?.events)
      .map(event => ({event, i:rows.findIndex(row => row.date === event.day)}))
      .filter(({i}) => i >= 0 && present(points[i][0])).sort((a,b) => a.i - b.i || a.event.revision - b.event.revision) : [];
    const marks = changes.map(({event,i}) =>
      `<g class="handoff"><title>${h(event.day)} · ${h(event.label)}</title>
        <path d="M${x(i)},0 V240" stroke="var(--amber)" stroke-dasharray="4 4" fill="none" vector-effect="non-scaling-stroke"/>
        <circle cx="${x(i)}" cy="${y(points[i][0])}" r="5" fill="var(--amber)"/></g>`).join("");
    const timeline = changes.length ? `<details class="close-fold"><summary>模型交接 · ${changes.length} 次</summary>` +
      note("虚线标记交接日。分段收益从交接日收盘起算，至下一次交接或图表末日，按连续账户净值计算。") +
      sheet(["交接日","接管模型","原版本","新版本","=预估交接成本","=分段收益"], changes.map(({event,i}, n) => {
        const end = rows[changes[n+1]?.i ?? rows.length-1];
        return [h(event.day),h(event.label),h(event.previous_package_id?.slice(0,12)),h(event.package_id?.slice(0,12)),
          pct(event.switch_cost), end.date > rows[i].date && num(rows[i].equity) > 0 && present(end.equity)
            ? signed(end.equity/rows[i].equity-1) : "—"];
      })) + "</details>" : "";
    local.curve = { names, rows, points, x, y, changes };
    const basis = !a.continuation || mode === "breadth" ? "" : mode === "model"
      ? " · 当前模型按固定版本独立回放，未继承生产持仓"
      : " · "+h(a.continuation.anchor)+" 交接，生产模拟账户保留原有持仓和历史损益";
    return panel("收盘走势", note(h(first.date)+" 至 "+h(rows.at(-1).date)+" · "+rows.length+" 个收盘记录"+basis)+`<div class="curve-wrap">
      <div class="curve-readout"></div>
      <div class="curve-plot" role="slider" tabindex="0" aria-label="按左右方向键查看收盘数据" aria-valuemin="1" aria-valuemax="${rows.length}">
        ${ticks.map(v => `<div class="curve-grid" style="top:${y(v)/2.4}%"><span>${fmt(v)}</span></div>`).join("")}
        <svg aria-hidden="true" viewBox="0 0 1000 240" preserveAspectRatio="none">
          <defs><linearGradient id="curve-shade" x2="0%" y2="100%"><stop stop-color="var(--teal)" stop-opacity=".19"/><stop offset="100%" stop-color="var(--teal)" stop-opacity=".01"/></linearGradient></defs>
          ${paths}${marks}
        </svg>
        <div class="curve-guide">${names.map((_, j) => `<i class="point-${j}"></i>`).join("")}</div>
      </div>
      <div class="curve-dates">${dates.map(i => `<time>${h(rows[i].date)}</time>`).join("")}</div>
    </div>${timeline}`, controls);
  }

  function bindChart() {
    const node = $(".page:not([hidden]) .curve-plot");
    if (!node) return;
    const { names, rows, points, x, y } = local.curve;
    const guide = node.querySelector(".curve-guide");
    const end = rows.length - 1;
    let active;
    function read(i) {
      if (i === active || i < 0 || i > end) return;
      active = i;
      const captions = names.map((label, j) => `${label} ${pct(points[i][j])}`);
      const change = local.curve.changes.find(item => item.i === i);
      if (change) captions.push("模型交接 · " + text(change.event.label));
      guide.style.left = x(i)/10 + "%";
      [...guide.children].forEach((dot, j) => {
        dot.hidden = !present(points[i][j]);
        if (!dot.hidden) dot.style.top = y(points[i][j])/2.4 + "%";
      });
      node.previousElementSibling.innerHTML = `<time>${h(rows[i].date)}</time>` +
        captions.map((caption, j) => `<span class="key-${j}">${h(caption)}</span>`).join("");
      node.setAttribute("aria-valuenow", i+1);
      node.setAttribute("aria-valuetext", [rows[i].date, ...captions].join("，"));
    }
    function point(event) {
      const rect = node.getBoundingClientRect();
      read(Math.round(end * (event.clientX - rect.left) / rect.width));
    }
    node.addEventListener("pointermove", point);
    node.addEventListener("pointerdown", point);
    node.addEventListener("pointerleave", e => { if (e.pointerType === "mouse") read(end); });
    node.addEventListener("keydown", e => {
      const i = { ArrowLeft: active-1, ArrowRight: active+1, Home: 0, End: end }[e.key];
      if (Number.isInteger(i)) { e.preventDefault(); read(i); }
    });
    read(end);
  }

  function pulse(market) {
    const s = market.summary || {};
    const counts = [s.advance_count, s.flat_count, s.decline_count];
    const total = counts.reduce((sum, v) => sum + num(v), 0);
    const range = arr(market.exposure_band);
    return panel("市场与仓位", `<div class="market-pulse-close">
      <div class="pulse-line"><strong>${h(market.regime)}</strong>
        <span>沪深300　${signed(s.benchmark_return)}</span></div>
      <p>${h(market.advice)}</p>
      ${range.length === 2 ? `<div class="exposure-band">研究参考仓位　<strong>${pct(range[0])} – ${pct(range[1])}</strong></div>` : ""}
      <div class="breadth"><span class="price-up">涨 ${count(s.advance_count)}</span>平 ${count(s.flat_count)}<span class="price-down">跌 ${count(s.decline_count)}</span></div>
      ${total > 0 ? `<div class="balance" aria-hidden="true">${counts.map(v => `<i style="width:${100*v/total}%"></i>`).join("")}</div>` : ""}
      ${facts([["成交额", money(s.amount)], ["站上 20 日均线", pct(s.breadth_above_ma20)],
        ["20 日新高 / 新低", `${count(s.new_high_20d_count)} / ${count(s.new_low_20d_count)}`],
        ["20 日年化波动", pct(s.volatility_20d)]])}
    </div>`, link(destination("market"), "市场详情"));
  }

  function bars(rows, relative = false) {
    const valid = rows.filter(([,v]) => present(v));
    if (!valid.length) return note("暂无可比数据。");
    const max = Math.max(...valid.map(([,v]) => Math.abs(v))) || 1;
    return `<div class="close-bars${relative ? " relative" : ""}">${valid.map(([label, value]) =>
      `<div><span>${h(label)}</span><span class="bar-track"><i style="width:${(relative ? 50 : 100)*Math.abs(value)/max}%" class="${value < 0 ? "negative" : ""}"></i></span><b>${relative ? signed(value) : pct(value)}</b></div>`
    ).join("")}</div>`;
  }

  function industries(market) {
    const rows = arr(market.industries).filter(row => present(row.relative_strength_20d))
      .sort((a,b) => b.relative_strength_20d - a.relative_strength_20d);
    const sample = rows.length > 8 ? [...rows.slice(0,4), ...rows.slice(-4)] : rows;
    return panel("行业相对强度", bars(sample.map(row => [row.label || row.industry, row.relative_strength_20d]), true) +
      `<details class="close-fold"><summary>全部行业 · ${rows.length}</summary>${sheet(["行业", "=当日涨跌", "=20 日相对强度", "=成交额占比"],
        rows.map(r => [h(r.label || r.industry), signed(r.return_1d), signed(r.relative_strength_20d), pct(r.market_amount_share)]))}</details>`,
      pill("近 20 日", "neutral"));
  }

  function strategy(report) {
    const { market = {}, shadow = {} } = report;
    const comparison = [["固定仓位", shadow.fixed], ["动态仓位", shadow.dynamic]].filter(([,item]) => item);
    return panel("市场判断依据", sheet(["指标", "=读数", "参照"], arr(market.signals).map(row =>
      [h(row.label), h(row.value), h(row.detail)])) +
      `<h3 class="close-caption">固定与动态仓位 · 影子对照</h3>` +
      (shadow.message ? note(h(shadow.message)) : "") +
      (comparison.length === 2 ? sheet(["仓位", "=净收益", "=最大回撤", "=换手", "=费用"],
        comparison.map(([name, row]) => [name, signed(row.net_return), pct(row.max_drawdown), pct(row.turnover), money(row.fees)])) : "") +
      note("市场仓位区间仅供研究。调仓目标以该模拟账户的计划为准。"));
  }

  function stockName(item) {
    return !item.name || ["-","—",item.stock].includes(item.name) ? "" : item.name;
  }

  function security(item) {
    const name = stockName(item);
    return `<button type="button" class="security-link" data-stock-detail="${h(item.stock)}">${h(name || item.stock)}${name ? `<small>${h(item.stock)}</small>` : ""}</button>`;
  }

  function budget(totals) {
    if (!totals || !present(totals.adjustments)) return "";
    const t = totals;
    const gross = present(t.buy_amount) && present(t.sell_amount) ? number(num(t.buy_amount) + num(t.sell_amount)) + " 元" : "—";
    return `<div class="plan-budget">
      ${facts([["预计买入 · 元",number(t.buy_amount)],["预计卖出 · 元",number(t.sell_amount)],
        ["预估费用 · 元",number(t.fees)],["预估滑点 · 元",number(t.slippage)],["预估余额 · 元",number(t.estimated_cash)]])}
      <p>调仓总额 ${gross} · 预计调整 ${count(t.adjustments)} 只 · 受阻 ${count(t.blocked)} 只 · 持有 ${count(t.hold)} 只。金额仅统计可执行项，以次日模拟成交为准。</p>
    </div>`;
  }

  function planPreview(rows) {
    return `<ul class="plan-preview">${rows.map(r => `<li>
      ${security(r)}
      <div>${pill(r.action, r.status === "blocked" ? "fail" : num(r.delta_shares) > 0 ? "buy" : "sell")}
        ${r.status === "blocked" ? "<b>受阻</b>" : signed(r.delta_shares,count) + " 股"}</div>
      <span>${pct(r.weight)} → ${pct(r.target_weight)}</span>
      <p>${h(r.reason)}</p>
    </li>`).join("")}</ul>`;
  }

  function proposedRisk(a) {
    const risk = local.data?.plan_reviews?.[local.account]?.risk;
    if (!risk || risk.signal_date !== a.as_of || !arr(risk.items).length) return "";
    const items = risk.items.slice().sort((a,b) => Number(b.confirmed) - Number(a.confirmed) ||
      Number(b.name_hint) - Number(a.name_hint));
    const warning = risk.hints ? notice(`名称含 ST 的证券 ${count(risk.hints)} 只，合计目标权重 ${pct(risk.hint_weight)}，预计买入 ${number(risk.hint_amount)} 元。名称仅作提示，不能据此判定历史警示状态。`) : "";
    const limit = (value, cap) => pct(value) + (present(cap) ? " / 上限 " + pct(cap) : "");
    return panel("调仓预案风险 · 拟买入 " + count(items.length) + " 只", warning +
      facts([["已确认风险警示", count(risk.confirmed) + " 只"], ["警示状态未知", count(risk.unknown) + " 只"],
        ["目标最高单股权重",limit(risk.max_stock,a.limits?.stock)],
        ["目标最高行业权重 · " + h(industry(risk.industry)),limit(risk.max_industry,a.limits?.industry)]]) +
      note(`${h(risk.signal_date)} 信号日开盘前可核验证据。${risk.evidence_available ? "" : "风险警示资料暂不可读。"}未知不代表无风险。目标权重按有目标的预案行统计，实际成交以模拟账本为准。`) +
      '<details class="close-fold"><summary>逐只核对风险警示与拟买入金额</summary>' +
      sheet(["证券","时点证据","名称提示","=目标权重","=预计买入（元）"], items.map(r => [security(r),
        r.confirmed ? pill("已确认风险警示","fail") : "未知", r.name_hint ? pill("含 ST","warn") : "无",
        pct(r.weight), number(r.amount)])) + "</details>", pill("调仓前估算", "neutral"));
  }

  function archivedPositions() {
    const prior = local.data?.last_holdings, a = prior?.accounts?.[local.account];
    if (route() !== "portfolio" || local.run || !a || !prior.run_id || !(prior.date < local.data.target_date) ||
        a.as_of !== prior.date || !arr(local.data.history).some(r => r.run_id === prior.run_id && r.date === prior.date)) return "";
    const query = new URLSearchParams({account:local.account,run:prior.run_id});
    return panel("上次已核验持仓 · " + prior.date,
      notice(`仅供历史核对。以下为 ${h(prior.date)} 收盘持仓，${h(local.data.target_date)} 的估值与成交尚未核验。`) +
      facts([["账户权益（元）",number(a.equity)],["现金（元）",number(a.cash)],["持仓",count(a.positions.length)+" 只"]]) +
      sheet(["证券","=股数","=市值（元）","=权重","=当时评分","=当时排名"], a.positions.map(r =>
        [h([r.stock,stockName(r)].join(" ")),count(r.shares),number(r.market_value),pct(r.weight),decimals(r.score,4),count(r.rank)]),
        "该日收盘未持有证券。") + note(link("#portfolio?" + query, "打开当日归档")),pill("历史快照","warn"));
  }

  const nextSignal = p => p?.next_rebalance_date > p?.signal_date ? p.next_rebalance_date : null;

  function handoverNote(a) {
    return a.as_of && a.continuation?.anchor === a.as_of
      ? note("模型接管日不跨版本比较排名。表中 — 表示缺少可比值，个股页的同版回放变化另列。") : "";
  }

  function executionLabel(row) {
    return ({filled:"已成交",partial:"部分成交",rejected:"已拒绝",pretrade_rejected:"交易前受阻"})[row.order_status] || "无委托";
  }

  function settlementSummary(result) {
    if (!result) return "";
    const pin = result.run_id && new URLSearchParams({account:local.account,run:result.run_id});
    if (result.status === "replaced") return notice("结算使用同日另一份预案。 " + link("#portfolio?" + pin, "查看生效报告"));
    if (result.status !== "settled") return note("尚无可核对的对应账本，暂不判断成交结果。");
    return note(`${h(result.date)} 已核对 ${count(result.items.length)} 项，成交股数与原计划有差异 ${count(result.items.filter(i => i.filled_shares !== i.planned_shares).length)} 项。 ` +
      link("#portfolio?" + pin,"查看结算日账本"));
  }

  function planBlock(a, full, historical, totals) {
    const p = a.plan || {};
    const priority = r => r.status === "blocked" ? 0 : r.status === "hold" || !num(r.delta_shares) ? 3 : r.delta_shares < 0 ? 1 : 2;
    const items = arr(p.items).slice().sort((a,b) => priority(a) - priority(b));
    const valid = p.status === "ready" || p.status === "hold";
    const kinds = [...new Set(items.map(r => r.action).filter(Boolean))];
    if (!kinds.includes(local.action)) local.action = "";
    const filtered = items.filter(r => !local.action || r.action === local.action);
    const date = p.status === "hold" ? p.next_execution_date : p.execution_date;
    const execution = p.status === "ready" && local.data?.plan_reviews?.[local.account]?.execution;
    const done = execution?.status === "settled";
    const settled = new Map(arr(execution?.items).map(row => [row.stock,row]));
    const phase = done ? "已结算" : execution?.status === "replaced" ? "已被替代" :
      execution ? "待核验" : "待模拟执行";
    const header = `<div class="plan-header">${status(execution && !done ? "pending" : p.status, p.status === "ready" ? phase : null)}
      <span>信号 ${h(p.signal_date)}</span>${date && valid ? `<span>${p.status === "hold" ? "下次预计执行" : "计划执行"} ${h(date)}</span>` : ""}
      ${present(p.target_exposure) && valid ? `<span>目标仓位 <b>${pct(p.target_exposure)}</b></span>` : ""}
      ${nextSignal(p) ? `<span>下次调仓信号 ${h(nextSignal(p))}</span>` : ""}</div>`;
    const summary = settlementSummary(execution) +
      (p.message && (full || p.status !== "hold") ? note((execution ? "原预案说明 · " : "") + h(p.message)) : "");
    const filters = kinds.length > 1 ? select("action", "筛选动作", [["", "全部动作"], ...kinds.map(k =>
      [k, `${k} · ${items.filter(r => r.action === k).length}`])], local.action) : "";
    const rows = full ? filtered : filtered.filter(r=>priority(r) < 3).slice(0,6);
    const table = !valid || !items.length ? "" : !full ? planPreview(rows) :
      sheet(["证券", "动作", "状态", "=当前 → 目标", "=调整股数", ...(done ? ["=成交股数","结算说明"] : []), "=参考金额", "=预估费用", "=滑点", "=排名", "排名变化", "=评分", "依据"], rows.map(r => [security(r),
        pill(r.action, num(r.delta_shares) > 0 ? "buy" : num(r.delta_shares) < 0 ? "sell" : "neutral"),
        settled.has(r.stock) ? executionLabel(settled.get(r.stock)) :
          r.status === "blocked" ? pill("受阻","fail") : h(r.status === "ready" ? phase : labels[r.status] || r.status),
        `${pct(r.weight)} → ${pct(r.target_weight)}`, signed(r.delta_shares, count),
        ...(done ? [signed(settled.get(r.stock)?.filled_shares,count), h(settled.get(r.stock)?.reason)] : []), money(r.amount),
        money(r.estimated_fee), money(r.estimated_slippage), count(r.rank), movement(r.rank_change), decimals(r.score,4), h(r.reason)]));
    const hold = !full && p.status === "hold" && !rows.length;
    const footer = hold ? `维持 ${count(items.length)} 只持仓${present(totals?.estimated_cash) ? " · 预计现金余额 " + number(totals.estimated_cash) + " 元" : ""}`
      : valid && items.length ? `重点显示 ${rows.length} / ${items.length} 项 · 受阻与调仓优先` : "";
    return panel(historical ? "历史操作计划" : "下一交易日操作计划", header + summary + (valid && !hold ? budget(totals) : "") + (full ? handoverNote(a) : "") + table +
      (!full ? `<div class="plan-footer"><span>${footer}</span>
        ${link(reportHash("portfolio"), "查看持仓与完整计划")}</div>` : ""),
      full && valid && items.length ? filters : "");
  }

  function industry(code) {
    return arr(local.data.report.market?.industries).find(item => item.industry === code)?.label || code || "未分类";
  }

  function holdingHealth(a) {
    const f = a.flexible;
    if (!f || !a.as_of || f.as_of !== a.as_of || !["preview","shadow","active","fixed"].includes(f.mode)) return null;
    return new Map(arr(f.health).map(row => [row.stock, row]));
  }

  function healthLabel(row) {
    if (!row) return pill("待核验","neutral");
    const {status:key, weak_days:weak} = row;
    const label = {normal:"正常",watch:"观察",weak:"持续走弱",confirmed:"确认退出",queued:"排队复核",
      missing:"缺少评分",restricted:"交易受限"}[key] || "待核验";
    const color = key === "normal" ? "" : key === "confirmed" ? "fail" : "warn";
    const severe = key === "confirmed" && row.severe_days >= 2;
    return pill((severe ? "严重走弱" : label) + (num(weak) > 0 ? ` · ${count(severe ? row.severe_days : weak)} 日` : ""),color);
  }

  function healthHistory(a, stock) {
    const row = holdingHealth(a)?.get(stock);
    if (!row) return "";
    const history = arr(row.history).filter(day => day.date <= a.as_of).slice(-5);
    return `<h3 class="close-caption">持仓健康 · 近 5 个交易日 ${healthLabel(row)}</h3>` +
      note(`连续走弱 ${count(row.weak_days)} 日，其中连续严重走弱 ${count(row.severe_days)} 日。${row.reason ? h(row.reason) : ""}`) +
      sheet(["交易日","=正式评分","=全池排名"],history.map(day => [h(day.date), decimals(day.score,4), count(day.rank)]),
        "尚无可核验的连续记录。");
  }

  function swapList(actions) {
    const name = (code, label) => stockName({stock:code,name:label}) ? `${h(label)} · ${h(code)}` : h(code);
    return `<ul class="flex-swaps">${actions.map(row => `<li>
      <div><b>${row.refill ? "现金补位" : name(row.stock,row.name)}</b> ${row.refill ? "" : decimals(row.score,4)}
        → <b>${row.replacement ? name(row.replacement,row.replacement_name) : "保留现金"}</b>
        ${row.replacement ? decimals(row.replacement_score,4) + (row.replacement_rank ? " · 全池第 " + count(row.replacement_rank) : "") : " · 暂无合格替代股"}
        ${present(row.gap) ? (row.refill ? " · 较上次退出评分 " : " · 评分差 ") + signed(row.gap, v => decimals(v,4)) : ""}
        ${row.replacement && present(row.target_weight) ? " · 目标仓位 " + pct(row.target_weight) : ""}</div>
      <div>${h(row.reason)} · 计划执行 ${h(row.execution_date)} · 预估费用 ${money(row.estimated_fee)} · 滑点 ${money(row.estimated_slippage)}</div>
      ${arr(row.constraints).length ? "<div>" + row.constraints.map(h).join(" · ") + "</div>" : ""}
    </li>`).join("")}</ul>`;
  }

  function shadowResults(f) {
    const p = f.performance || {};
    const rows = arr(f.settlements);
    const actions = arr(f.shadow_actions);
    if (!f.performance && !rows.length && !actions.length && !arr(f.shadow_holdings).length) return "";
    return `<details class="close-fold"><summary>换仓效果与模拟成交</summary>` +
      facts([["灵活调仓累计收益",signed(p.net_return)],["定期调仓累计收益",signed(p.baseline_return)],["收益差",signed(p.excess_return)],
        ["累计换手",pct(p.turnover)],["累计费用",money(p.fees)],["累计滑点",money(p.slippage)],
        ["主动退出",count(p.exits)],["未完全成交",count(p.unfilled)]]) +
      sheet(["退出后","=已到期样本","=平均收益差","=原股反弹率"],arr(p.horizons).map(r =>
        [`${count(r.days)} 日`,count(r.count),num(r.count) > 0 ? signed(r.mean_excess) : "—",
          num(r.count) > 0 ? pct(r.rebound_rate) : "—"]), "尚无已到期的换仓样本。") +
      note("从实际卖出日算起，比较替换股与原股的价格收益。未买入时按现金计，组合收益已扣费。") +
      (arr(f.shadow_holdings).length ? note((f.mode === "active" ? "定期调仓对照持仓　" : "并行持仓　") + f.shadow_holdings.map(h).join("、")) : "") +
      (actions.length ? '<h3 class="close-caption">并行账户换仓预案</h3>' + swapList(actions) : "") +
      '<h3 class="close-caption">并行账户模拟成交</h3>' +
      (rows.length ? `<ul class="flex-swaps">${rows.map(r => `<li>
        <div><b>${h(r.stock)}</b> · ${r.side === "BUY" ? "买入" : r.side === "SELL" ? "卖出" : "—"}
          · 成交 ${count(r.filled_shares)} / ${count(r.requested_shares)} 股</div>
        <div>${h(r.date)}${r.reason ? " · " + h(r.reason) : ""}</div>
      </li>`).join("")}</ul>` : note("当日没有并行账户换仓成交记录。")) + "</details>";
  }

  function flexibleRules(f) {
    const p = f.policy;
    if (!p) return "";
    const cooldown = Object.entries(f.cooldown || {}).map(([s,n]) => `${h(s)} 剩 ${count(n)} 日`).join("、");
    const threshold = (score,rank,days) => "评分低于 " + decimals(score,2) +
      (p.use_rank === false ? "" : " 且跌出全池前 " + pct(rank)) + `，连续 ${count(days)} 日确认退出。`;
    return `<details class="close-fold"><summary>换仓条件与冷却期</summary>` +
      note(threshold(p.weak_score,p.weak_rank,p.weak_days) +
        (p.use_severe === false ? "" : threshold(p.severe_score,p.severe_rank,p.severe_days)) +
        (p.adaptive ? "市场上涨占比低于 40% 时，一般走弱确认期缩短一日，最少两日。" : "") +
        (p.trend ? "还需收盘价较前一日走低。" : "") +
        `最少持有 ${count(p.min_hold)} 日，每日最多替换 ${count(p.limit)} 只。` +
        (num(p.prior_fraction) < 1 ? `候选前一日须在全池前 ${pct(p.prior_fraction)}。` : "") +
        `候选评分优势至少 ${decimals(p.gap,2)}，卖出后冷却 ${count(p.cooldown)} 个交易日。` +
        (f.version ? "规则版本 " + h(f.version) : "")) +
      (cooldown ? note("冷却中　" + cooldown) : "") + "</details>";
  }

  function rotationView(a) {
    const f = a?.flexible, live = local.data?.rotation_status;
    if (!f || !live || local.run || local.error || a !== local.data.report?.accounts?.production ||
        !a.model_id || !a.package_id || live.model_id !== a.model_id || live.package_id !== a.package_id ||
        live.date !== a.as_of || f.as_of !== a.as_of || !["shadow","active","fixed"].includes(f.mode)) return f;
    const diagnostic = live.observation === "diagnostic";
    const study = live.study;
    const comparison = study?.status === "ready" ? study.comparison : null;
    const message = live.message + (diagnostic ? " 默认规则仅作观察，不计入接管进度。" : "");
    return {...f, diagnostic, message, comparison, gates:study?.status === "ready" ? study.gates : null};
  }

  function flexibleComparison(c) {
    if (!c || arr(c.arms).length !== 2) return "";
    const [base,rule] = c.arms;
    const status = c.eligible ? "通过历史对照，接管另需独立验证" : "无方案入选";
    return `<details class="close-fold"><summary>开发期回测 · ${status}</summary>` +
      note(`共 ${count(c.trials)} 个方案、${count(c.experiments)} 组实验。双倍费用覆盖 ${count(rule.phases)} 个调仓起点，常规费用仅测原起点。`) +
      sheet(["方案","=原起点净收益","=净收益中位数","=最大回撤中位数","=原起点日均换手","=常规费用净收益"],
        [base,rule].map((r,i) => [i ? (c.eligible ? "入选方案 · " : "诊断对照 · ") + h(r.id) : "定期调仓", signed(r.net_return),
          signed(r.median_return),signed(r.drawdown),pct(r.turnover),signed(r.normal_return)])) +
      note("双倍费用原起点，完全退出 " + count(rule.exits) + " 次。收益差按替换股与原股的价格变化计算，未买入按现金计。") +
      sheet(["退出后","=已到期样本","=未到期","=缺价","=平均收益差","=原股反弹率"],arr(c.horizons).map(r =>
        [count(r.days) + " 日",count(r.count),count(r.immature),count(r.missing),signed(r.mean_excess),pct(r.rebound_rate)])) +
      note("开发期复验 · " + h(c.run_id)) + "</details>";
  }

  function rotationCounts(f) {
    const rows = arr(f.health);
    const total = (...states) => rows.filter(r => states.includes(r.status)).length;
    return facts([["健康持仓",count(total("normal"))],["观察 / 持续走弱",count(total("watch","weak"))],
      ["确认走弱",count(total("confirmed"))],["排队复核",count(total("queued"))],
      ["受限 / 缺分",count(total("restricted","missing"))],["合格股票池",count(f.pool)]]);
  }

  function rotationBudget(f) {
    const b = f.impact;
    if (!b || !arr(f.actions).length) return "";
    return facts([["换仓前现金",money(b.prior_cash)],["预计剩余现金",money(b.cash)],
      ["预计费用及滑点",money(b.fees)],["暂缓委托",count(b.blocked)]]) +
      (arr(b.industries).length ? sheet(["行业","=当前权重","=预计权重"], b.industries.map(r =>
        [h(industry(r.industry)),pct(r.before),pct(r.after)])) : "") +
      note("以收盘估值试算，暂缓委托未计入变动。次日开盘复核资金、交易限制及行业上限，退出未完成时暂停对应买入。");
  }

  function rotationRisk(a) {
    const f = rotationView(a);
    if (!f) return "";
    if (!holdingHealth(a)) return panel("换仓风险",notice(h(f.message || "当日评分证据未通过核验。"),true));
    const weak = arr(f.health).filter(r => r.status !== "normal");
    const p = f.performance;
    const actions = arr(f.actions);
    const notices = [];
    if (actions.length && actions.length >= f.policy?.limit) notices.push("当日替换达到上限，其余持仓在下一交易日重新核验。");
    if (actions.some(x => !x.replacement)) notices.push("存在无替代股的退出计划，完成卖出后保留现金。");
    if (f.impact?.blocked) notices.push("部分委托受交易、资金或集中度约束。");
    if (p?.unfilled) notices.push("本期有 " + count(p.unfilled) + " 笔灵活调仓委托未完全成交。");
    if (p?.drawdown < p?.control_drawdown) notices.push("灵活调仓最大回撤大于同期定期调仓。");
    return panel("换仓风险",rotationCounts(f) +
      note(h(f.as_of) + " · " + (f.mode === "active" ? "正式模拟" : f.mode === "fixed" ? "定期调仓" : "持仓试算") +
        " · " + h(f.message)) + notices.map(t => notice(t)).join("") +
      sheet(["证券","状态","=评分","=全池排名","核验依据"],weak.map(r => [security(r),healthLabel(r),
        decimals(r.score,4),count(r.rank),h(r.reason)]),"当前持仓均未触发走弱或证据异常。") +
      rotationBudget(f) + (p ? facts([["累计换手",pct(p.turnover)],["费用及滑点",money(p.fees+p.slippage)],
        ["较定期多付成本",money(p.cost_delta)],["累计收益差",signed(p.excess_return)]]) : ""),
      link(reportHash("portfolio"),"查看持仓预案"));
  }

  function rotationRecap(a) {
    const f = rotationView(a);
    if (!f) return "";
    const p = holdingHealth(a) && f.performance;
    const linkToStudy = link("#allocation?tab=rotation","当前版本研究");
    if (!p) return panel("灵活调仓复盘",note(h(f.message) +
      " 本期尚无独立结算记录，历史开发实验单独列示。") + flexibleComparison(f.comparison),linkToStudy);
    const terms = [1,3,5,10,20];
    const change = (r,n) => Object.hasOwn(r.outcomes || {},String(n))
      ? (present(r.outcomes[n]) ? signed(r.outcomes[n]) : "缺价") : r.completed ? "未到期" : "未退出";
    const history = arr(p.recent).slice().reverse();
    const stockLink = (s,d) => s ? link("#stock-chart?" + new URLSearchParams({symbol:s,end:d,as_of:d,cost:a.cost}), h(s)) : "现金";
    return panel("灵活调仓复盘",note(h(f.as_of) + " · " + (f.mode === "active" ? "正式模拟与定期对照" : "并行模拟与定期账户") +
      " · 本版本累计，换模后独立计算。" + h(f.message || "")) +
      facts([["申请 / 完整退出",count(p.requests) + " / " + count(p.exits)],["灵活调仓净收益",signed(p.net_return)],
        ["定期净收益",signed(p.baseline_return)],["扣费后净贡献",signed(p.excess_return)],
        ["成本差额",money(p.cost_delta)],["未完全成交",count(p.unfilled)]]) +
      sheet(["退出后","=到期","=改善 / 落后","=平均改善","=平均落后","=原股反弹率","=缺价","=未到期"],
        arr(p.horizons).map(r => [count(r.days)+" 日",count(r.count),count(r.improved)+" / "+count(r.worse),
          signed(r.mean_gain),signed(r.mean_loss),pct(r.rebound_rate),count(r.missing),count(r.immature)])) +
      note("分期限比较成交价至对应收盘的价格收益差，未买入按现金计。正负样本分别求平均，原股反弹不一定意味着换仓落后。") +
      '<details class="close-fold"><summary>逐笔换仓 · 最近 ' + count(history.length) + ' 次申请</summary>' +
      sheet(["信号日","执行日","原股票","替换股","=卖出股数",...terms.map(n => "="+n+" 日"),"原因"],
        history.map(r => [h(r.signal_date),h(r.date),stockLink(r.stock,r.signal_date),
          r.bought ? stockLink(r.replacement,r.signal_date) : r.completed ? "现金" : "未替换", count(r.filled),
          ...terms.map(n => change(r,n)),h(r.reason)]),"暂无提前退出申请。") + "</details>",linkToStudy);
  }

  function flexiblePanel(a) {
    const f = rotationView(a);
    if (!f) return "";
    const title = "灵活调仓";
    if (!["shadow","active","preview","fixed"].includes(f.mode))
      return panel(title,notice(h(f.message || "未通过调仓核验，暂停试算。"),true),pill("暂停","fail"));
    if (!a.as_of || f.as_of !== a.as_of)
      return panel(title,notice("持仓健康与账户日期不一致，已隐藏换仓建议。",true));
    const preview = f.mode === "preview", active = f.mode === "active";
    const status = active ? "已启用" : preview ? "只读回看" : f.mode === "fixed" ? "仅定期" :
      f.diagnostic ? "定期执行 · 规则观察" : "并行验证";
    const actions = arr(f.actions), g = f.progress;
    const meter = (label,value,max) => `<div class="strategy-progress">
      <div class="strategy-progress-heading">${label}<b>${count(value)} / ${count(max)}</b></div>
      ${num(value) >= 0 && num(max) > 0 ? `<progress aria-label="${label}" value="${Math.min(value,max)}" max="${num(max)}"></progress>` : ""}</div>`;
    const progress = f.diagnostic && g ? facts([["试算交易日",count(g.days)],["试算完整退出",count(g.events)]]) :
      !preview && g ? `<div class="plan-header">
      ${meter("观察交易日",g.days,g.required_days)}
      ${meter("独立触发次数",g.events,g.required_events)}
      ${g.eligible === true ? pill("达到验证门槛") : ""}</div>` : "";
    const scope = active ? "正式模拟账户已启用，合并后的交易安排见操作计划。" :
      "按正式持仓试算，不改变正式操作计划。" + (preview ? "回看数据不计入并行验证。" : "");
    return panel(title,rotationCounts(f) + progress + note(scope + (actions.length ? "" : "当日没有主动换仓建议。") +
      (f.message ? " " + h(f.message) : "")) + (actions.length ? swapList(actions) : "") +
      rotationBudget(f) + note("下次定期信号 " + h(nextSignal(a.plan) || "待日历核验") +
        "　" + link(reportHash("risk"),"换仓风险") + "　" + link(reportHash("recap"),"换仓复盘") +
        "　" + link(destination("expert"),"进化设置")) +
      (f.gates ? note("开发门槛通过 " + count(f.gates.qualified) + " / " + count(f.gates.comparable) + "　" +
        link("#allocation?tab=rotation","查看各项未通过原因")) : "") +
      flexibleRules(f) + flexibleComparison(f.comparison) + (preview ? "" : shadowResults(f)),pill(status,active ? "" : "neutral"));
  }

  function holdings(a) {
    const health = holdingHealth(a);
    const rows = arr(a.positions).filter(item => [item.stock, item.name, item.industry, industry(item.industry)].join(" ").toLowerCase()
      .includes(local.filter.trim().toLowerCase())).sort((a,b) =>
      (present(b[local.order]) ? num(b[local.order]) : -Infinity) - (present(a[local.order]) ? num(a[local.order]) : -Infinity));
    const title = a.flexible?.mode === "active" ? "持仓健康" : "持仓健康 · 试算";
    return sheet(["证券", ...(health ? [title] : []), "=权重", "状态", "=浮动盈亏", "=收益率", "=排名", "排名变化", "=评分", "行业", "=市值", "=股数", "=成本", "=收盘估值", "=当日贡献", "=持有日"],
      rows.map(r => [security(r), ...(health ? [healthLabel(health.get(r.stock))] : []),
        pct(r.weight), r.restricted ? pill(r.status || "受限","warn") : h(r.status), signed(r.pnl, number),
        signed(r.return_pct), count(r.rank), movement(r.rank_change), decimals(r.score,4), h(industry(r.industry)), number(r.market_value),
        count(r.shares), number(r.cost_price), number(r.mark_price), signed(r.contribution), count(r.holding_days)]),
      local.filter ? "没有匹配的持仓，请调整筛选条件。" : "该账户收盘时没有持仓。");
  }

  function positions(a) {
    const filters = `<div class="position-controls">
      <input type="search" aria-label="筛选持仓" placeholder="代码、简称或行业" data-holdings-filter value="${local.filter ? h(local.filter) : ""}">
      ${select("order", "持仓由高到低排序", [["weight","权重 ↓"], ["return_pct","收益率 ↓"], ["contribution","当日贡献 ↓"],
        ["score","评分 ↓"], ["rank_change","排名改善 ↓"], ["holding_days","持有日 ↓"]], local.order)}</div>`;
    const hint = holdingHealth(a)?.size ? note("点击证券名称查看近 5 个交易日的正式评分、排名和连续走弱依据。") : "";
    return panel(`模拟持仓 · ${count(a.positions?.length)} 只`, `<div id="holdings-table">${holdings(a)}</div>` + handoverNote(a) + hint, filters);
  }

  function tradeList(rows) {
    const action = { BUY: "买入", SELL: "卖出", ADD: "加仓", REDUCE: "减仓" };
    return sheet(["证券", "操作", "=成交价", "=股数", "=费用", "信号日", "成交日"],
      rows.map(r => [security(r), h(action[r.action] || r.action), number(r.price), count(r.shares),
        number(r.fee), h(r.signal_date), h(r.date)]), "该日没有模拟成交。");
  }

  function accounting(a) {
    const rec = a.reconciliation || {};
    return panel("计划与模拟成交核对", (rec.message ? note(h(rec.message)) : "") +
      (arr(rec.items).length ? sheet(["证券", "=计划股数", "=成交股数", "说明"], rec.items.map(r =>
        [security(r), count(r.planned_shares), count(r.filled_shares), h(r.reason)])) : "") +
      `<h3 class="close-caption">当日模拟成交</h3>` + tradeList(arr(a.trades)), status(rec.status)) +
      panel("观察名单", note(`正式评分 · ${h(a.label)} · 模型 ${h(a.model_id)}。与同版个股页使用相同的全池排名。`) +
        sheet(["证券", "行业", "=排名", "=评分"], arr(a.watchlist).map(r =>
        [security(r), h(industry(r.industry)), count(r.rank), decimals(r.score,4)]), "该日暂无可核验的观察名单。"), pill("仅供跟踪", "neutral"));
  }

  function contributors(a) {
    const byIndustry = new Map();
    for (const row of arr(a.positions)) {
      const key = industry(row.industry);
      if (present(row.weight)) byIndustry.set(key, (byIndustry.get(key) || 0) + row.weight);
    }
    const pnl = arr(a.attribution).slice().sort((a,b) => Math.abs(b.contribution) - Math.abs(a.contribution));
    return `<div class="close-grid equal">${panel("持仓行业权重", bars([...byIndustry].sort((a,b) => b[1]-a[1])))}
      ${panel("当日个股归因", sheet(["证券", "=当日贡献", "=当日损益"], pnl.map(r =>
        [security(r), signed(r.contribution), signed(r.pnl, number)])))}</div>`;
  }

  function risk(a, review, detailed = false) {
    const r = review.risk || {};
    return panel("组合风险", (detailed ? "" : flags(a.risks)) + facts([
      ["20 日年化波动", pct(r.volatility)], ["平均相关系数", decimals(r.correlation)],
      ["流动性受限 / 只", count(r.illiquid)], ["滞留市值", money(a.stranded_value)],
      ["压力损失", money(r.stress_loss)], ["当日换手率", pct(a.turnover)], ["当日费用", money(a.fees)],
    ]) + note("压力情景按在市持仓下跌 10% 估算。缺少足够观测时显示「—」。"),
    route() === "risk" ? "" : link(reportHash("risk"),"风险中心"));
  }

  function analysis(review) {
    const bins = arr(review.score_bins);
    const peak = Math.max(...bins, 1);
    const histogram = bins.length ? `<div class="score-histogram">${bins.map((v,i) =>
      `<div title="${decimals(i/10,1)} – ${decimals((i+1)/10,1)}"><b>${count(v)}</b><i style="height:${100*v/peak}%"></i><span>${decimals(i/10,1)}</span></div>`
    ).join("")}</div>` + note("横轴为分段下限，组距 0.1。柱顶为当日证券数。") : note("该账户暂无评分分布。");
    const separated = arr(review.horizons).some(r => present(r.immature));
    const caption = separated ? "=有效 / 未到期 / 缺价" : "=有效 / 缺失";
    const details = (r, key) => {
      const prefix = key ? key + "_" : "";
      const valid = count(r[key ? prefix+"count" : "observations"]);
      return separated ? `${valid} / ${count(r[prefix+"immature"])} / ${count(r[prefix+"price_missing"])}`
        : `${valid} / ${count(r[prefix+"missing"])}`;
    };
    return `<div class="close-grid equal">
      ${panel("评分分布", histogram)}
      ${panel("专家排序表现", sheet(["专家", "=Rank IC", "=有效日", "=样本数"], arr(review.experts).map(r =>
        [h(r.label), signed(r.rank_ic, v => decimals(v,4)), count(r.count), count(r.observations)])) +
        note("未来 5 日已成熟收益与当日评分的截面秩相关，按日等权。"))}</div>` +
      panel("交易与选股复盘", sheet(["观察期", "=买入后", caption, "=卖出后", caption, "=评分前十", caption],
        arr(review.horizons).map(r => [`${count(r.days)} 日`, signed(r.buy_return), details(r,"buy"), signed(r.sell_return),
          details(r,"sell"), signed(r.pick_return), details(r,"")])) + (review.note ? note(h(review.note)) : ""),
        link(reportHash("recap"),"策略复盘"));
  }

  function rolling(review) {
    return panel("组合滚动表现", sheet(["窗口", "=净收益", "=超额收益", "=累计换手", "=费用"],
      arr(review.rolling).map(r => [`${count(r.days)} 日`, signed(r.net_return), signed(r.excess_return), pct(r.turnover), money(r.fees)])),
      link(reportHash("recap"),"周期复盘"));
  }

  function challengerReview(candidate) {
    if (!candidate) return "";
    return '<h3 class="close-caption">封存候选 · 每日影子模拟</h3>' +
      (candidate.message ? note(h(candidate.message)) : "") +
      (candidate.status === "ready" ? facts([
        ["模型", h(candidate.model_id)], ["截至", h(candidate.date)], ["净收益", signed(candidate.net_return)],
        ["最大回撤", pct(candidate.max_drawdown)], ["换手率", pct(candidate.turnover)], ["费用", money(candidate.fees)],
        ["持仓数", count(candidate.count)], ["总资产", money(candidate.equity)], ["现金", money(candidate.cash)],
      ]) + note("仅作历史对照，独立确认进度单独计算。") : "");
  }

  function searchSpace(space = {}) {
    const joint = space.joint || {};
    const groups = [
      ["RAG 权重", space.rag_weight_pct, v => count(v) + "%"],
      ["联合搜索 · KNN / RAG (%)", joint.blend, h],
      ["调仓间隔（交易日）", joint.rebalance_days, count],
      ["候选数量", joint.top_n, count],
      ["单股上限", joint.max_weight, pct],
      ["行业上限", joint.max_industry_weight, pct],
    ].filter(([,rows]) => arr(rows).length);
    if (!groups.length) return "";
    return `<details class="close-fold"><summary>参数搜索范围</summary>${sheet(["参数", "候选取值"],
      groups.map(([label,rows,fmt]) => [label, rows.map(v => fmt(v)).join("、")]))}</details>`;
  }

  function evolution(e = {}, expanded = false) {
    const { training: train = {}, confirmation: c = {}, search = {} } = e;
    const direct = local.data.report.direct;
    const single = direct?.enabled;
    const account = local.data.report.accounts?.production || {};
    const observation = direct?.observation || {};
    const activeRound = e.execution_round_id || observation.round_id ||
      (direct?.state === "active" && (!direct.active_package_id || direct.active_package_id === direct.package_id) ? direct.round_id : null);
    const historical = single && (!activeRound || activeRound !== e.round_id);
    const models = single ? [] : arr(e.models);
    const ranking = arr(e.ranking);
    const info = single ? facts([
      ["研究最优", window.RoundWinner.status(direct)], ["最近交接", h(observation.day || arr(direct.events)[0]?.day)],
      ["执行模型", h(account.model_id)], ["生效策略包", h(account.package_id?.slice(0,12))],
      ["已训练至", h(train.completed_through)], ["下次重训", h(train.next_run)],
    ]) + note(`执行轮次　${h(activeRound || "待核验")}`) +
      note(`接管后已观察 ${count(observation.sessions)} 个交易日。第 5、10、20 日仅复核表现，不影响接管。`) +
      (direct.reason ? note(h(direct.reason)) : "") : (e.message ? note(h(e.message)) : "") + facts([
      ["独立确认 · 交易日", `${count(c.observed_sessions)} / ${count(c.confirmation_sessions)}`],
      ["下一观察日", h(c.next_session)], ["已训练至", h(train.completed_through)], ["下次重训", h(train.next_run)],
    ]);
    const warnings = single ? "" : [...arr(e.warnings), c.calendar_warning].filter(Boolean).map(v => notice(h(v))).join("");
    const modelTable = models.length ? sheet(["用途", "模型", "登记编号", "修订", "=同窗净收益"], models.map(m =>
      [h(({production:"生产", research_best:"研究优选", candidate:"候选"})[m.role] || m.role),
        h(m.label), h(m.model_id), h(m.revision), signed(m.net_return)])) : "";
    const params = p => !p ? "—" : [
      `前 ${count(p.top_n)} 只 · ${count(p.rebalance_days)} 日`,
      `单股 ${pct(p.max_weight)} · 行业 ${pct(p.max_industry_weight)}`,
      present(p.knn_weight_pct) ? `KNN ${count(p.knn_weight_pct)}%` : "",
      present(p.rag_weight_pct) ? `RAG ${count(p.rag_weight_pct)}%` : "",
    ].filter(Boolean).join(" / ");
    const weights = { excess_return:"超额", drawdown:"回撤", sharpe:"夏普", calmar:"卡玛", turnover:"换手", stability:"稳定性", regime_win_rate:"分状态胜率" };
    const detail = ranking.length ? `<details class="close-fold"${expanded && !historical ? " open" : ""}>
      <summary>${historical ? "历史研究排名" : single ? "开发期排名" : "开发期影子排名"} · 双倍成本</summary>
      ${historical ? note("此轮次与执行轮次不同。下表保留当时封存的候选和复评结果，仅供对照。") : ""}
      ${note(`${h(e.start)} 至 ${h(e.end)}　搜索 ${count(search.total_trials)} 次，去重后 ${count(search.unique_trials)} 次，重复 ${count(search.duplicates)} 次。${single ? "每轮第一名通过核验后接管，后续表现供观察。" : "排名仅用于研究，生产切换仍需独立确认。"}`)}
      ${e.method ? note(h(e.method)) : ""}
      ${e.weights ? note(Object.entries(e.weights).map(([k,v]) => `${h(weights[k] || k)} ${count(v)}%`).join(" · ")) : ""}
      ${sheet(["方案", "=评分", "=净收益", "=超额收益", "=回撤", "=夏普", "=卡玛", "=日均换手", "=稳定性", "=分状态胜率", "参数"],
        ranking.map(r => [h(r.name) + (r.selected ? pill(single ? "当时封存" : "封存候选") : ""), number(r.score,1), signed(r.net_return), signed(r.excess_return),
          pct(r.drawdown), number(r.sharpe), number(r.calmar), pct(r.turnover), pct(r.stability), pct(r.regime_win_rate), params(r.params)]))}
      ${arr(e.rolling).length ? sheet(["开发期末", "=优选方案", "=沪深300", "=超额收益"], e.rolling.map(r =>
        [`${count(r.sessions)} 日`, signed(r.candidate), signed(r.baseline), signed(r.excess)])) : ""}
      ${e.drift ? facts([["前 20 日超额",signed(e.drift.previous_excess)], ["近 20 日超额",signed(e.drift.recent_excess)], ["超额变化",signed(e.drift.change)]]) : ""}
      ${!single && e.decision ? note(h(e.decision)) : ""}
      ${e.round_id ? note(`研究轮次　${h(e.round_id)}`) : ""}
      ${single ? arr(e.historical_warnings || e.warnings).filter(v => !/独立确认|排队|晋升/.test(v)).map(v => note(h(v))).join("") : ""}
      ${searchSpace(e.search_space)}
    </details>` : "";
    const history = arr(e.history).length ? `<details class="close-fold"><summary>版本与评估记录</summary>
      ${sheet(["日期", "事件"], e.history.map(row => [h(row.date), h(row.label || row.action)]))}</details>` : "";
    return panel("模型进化评估", info + warnings + modelTable + (single ? "" : challengerReview(local.data.report.shadow?.challenger)) + detail + history,
      expanded ? pill(e.day || "收盘快照", "neutral") : link(destination("expert"), "模型与训练"));
  }

  function lineage(report, a) {
    const cost = { normal: "常规成本", double: "双倍佣金与滑点" }[a.cost] || a.cost;
    return `<details class="panel close-fold"><summary>报告来源与版本</summary>${sheet(["项目","标识"],
      [["报告日期",h(report.date)], ["生成时间",h(shortTime(report.created_at))], ["报告编号", h(report.run_id)], ["账户",h(a.label)],
        ["模型",h(a.model_id)], ["模型包",h(a.package_id)], ["模拟账本",h(a.ledger_run_id)], ["成本口径", h(cost)], ["市场快照",h(report.market?.revision)]])}</details>`;
  }

  function reportHash(page) {
    const params = new URLSearchParams({ account: local.account });
    if (local.run) params.set("run", local.run);
    return `#${page}?${params}`;
  }

  // The report ID is distinct from both a model training run and a market ledger.
  function destination(page, query = new URLSearchParams()) {
    const report = local.data?.report, account = report?.accounts?.[local.account];
    if (page === "market" && (!arr(local.data?.history).some(r => r.run_id === report?.run_id)
        || account?.status !== "ready" || !account.ledger_run_id)) {
      return `#market?mode=latest&selection=${local.account}`;
    }
    if (!report?.date || !report.run_id) return "#" + page;
    query.set("report_page",route());
    query.set("report_run",report.run_id);
    query.set("report_account",local.account);
    query.set("report_date",report.date);
    if (page === "expert") query.set("tab","evolution");
    if (page === "market") {
      query.set("selection",local.account);
      query.set("date",report.date);
      if (account?.status === "ready" && account.ledger_run_id) {
        query.set("mode","archive");
        query.set("run",account.ledger_run_id);
        if (account.arm) query.set("account",account.arm);
        if (account.cost) query.set("cost",account.cost);
      }
    }
    return `#${page}?${query}`;
  }

  function syncLinks() {
    const context = new URLSearchParams(location.hash.split("?")[1]);
    const from = context.get("report_page");
    const origin = $("#report-origin");
    origin.hidden = reportPage() || !local.run || !(Object.hasOwn(pages,from) || from === "watch");
    const id = context.get("intent_id"), run = context.get("intent_run"), revision = context.get("intent_revision");
    if (route() === "stock-chart" && from === "intent" && /^[a-f0-9]{32}$/.test(id) &&
        ((run && !revision && /^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}$/.test(run)) ||
         (!run && revision && /^[1-9][0-9]*$/.test(revision)))) {
      origin.hidden = false;
      origin.innerHTML = link("#intent?" + new URLSearchParams(run ? {id,run} : {id,revision}), "返回原意向组合");
    } else if (!origin.hidden) {
      const back = from === "watch" ? link(reportHash("watch"),"返回自选观察") : link(reportHash(from),`返回${pages[from]}`);
      origin.innerHTML = back +
        `<span>${h(context.get("report_date"))} · ${h(accounts[local.account])} · 原报告</span>` +
        link(`#daily?account=${local.account}`,"转到最新报告");
    }
    for (const page of [...Object.keys(pages), "watch"]) {
      const tab = document.querySelector(`.navigation [data-page="${page}"]`);
      tab.href = local.run || local.account !== local.prefs.account ? reportHash(page) : "#" + page;
    }
    for (const page of ["market","expert"]) {
      const tab = document.querySelector(`.navigation [data-page="${page}"]`);
      tab.href = reportPage() && local.run ? destination(page) : "#" + page;
      if (reportPage() && !local.run && page === "market") tab.href = `#market?mode=latest&selection=${local.account}`;
    }
  }

  function message() {
    const {status: key, message: msg, target_date: target, report: r} = local.data || {};
    const stale = !local.run && target && r?.date && r.date < target;
    if (local.error) return notice(`读取失败　${h(local.error)} <button class="table-button" type="button" data-retry-report>重新读取</button>`, true);
    if (!local.data) return note("正在读取收盘报告…");
    const pending = Object.entries(reportStages).filter(([name]) => {
      const stage = local.data.stages?.[name];
      return stage && !completePhase(stage.status);
    }).map(([name,title]) => `${title} · ${phaseLabels[local.data.stages[name].status] || "待核验"}`);
    if (route() === "data" && r?.date && r.date === target && key === "partial" &&
        local.data.core_status === "completed" && local.data.secondary_pending) {
      return status("completed", "主报告已就绪") + notice(h(pending.join("　") || "日报研究附项待补齐"));
    }
    if (!r?.date || key !== "ready" || stale) return notice(
      `${status(key)} ${stale ? `目标交易日 ${h(target)}，当前展示 ${h(r.date)} 的历史报告。` : ""}${msg ? h(msg) : ""}
        ${pending.length && reportPage() ? `<span>${h(pending.join("　"))}</span>` : ""}
        ${reportPage() ? '<button type="button" class="table-button" data-retry-report>重新读取</button>' + link("#data", "检查工作流") : ""}`,
      key === "blocked" || key === "failed");
    return "";
  }

  function reportContent(report) {
    if (!report?.date) {
      const latest = arr(local.data?.history)[0];
      const query = latest && new URLSearchParams({ account: local.account, run: latest.run_id });
      return message() + archivedPositions() + (local.data && !local.run ? panel("收盘报告进度",
        note(`目标交易日 ${h(local.data.target_date)}。${local.prefs.refresh ? "当前页面每 30 秒自动检查一次。" : "自动刷新已关闭，可点「重新读取」检查进度。"}`) +
        (latest ? note(link(`#${route()}?${query}`, `查看 ${h(latest.date)} 已归档的报告`)) : "")) : "");
    }
    const { market = {}, accounts: source = {} } = report;
    const account = source[local.account] || {};
    const hist = Boolean(local.run || local.error || report.date < local.data.target_date);
    const review = report.review?.[local.account] || {};
    const staleAccount = account.as_of && account.as_of !== report.date;
    const ok = account.status === "ready" && !staleAccount;
    const identifier = report.direct?.enabled ? (report.direct.state === "active" ? "研究最优" : "当前执行版本") : account.label || accounts[local.account];
    const cost = { normal: "常规成本", double: "双倍成本" }[account.cost];
    const top = `<div class="account-info">${pill(hist ? "历史快照" : "收盘快照", hist ? "warn" : "")}
      <time>${h(report.date)}</time><span>${h(identifier)} · 模拟账户${cost ? " · " + cost : ""}</span>
      ${report.next_day ? `<span>下一交易日 ${h(report.next_day)}</span>` : ""}</div>`;
    const alerts = message() + flags(arr(report.alerts).filter(row => !row.account ||
      row.account === local.account && row.message !== account.message && row.message !== account.plan?.message));
    const unavailable = notice(staleAccount ? "账本日期与报告日期不一致，已隐藏该账户数据。" :
      h(account.message || "该账户尚无可核验账本。请选择其他账户或检查收盘工作流。"), true);
    const center = report.risk_center?.[local.account];
    const primary = overview(account, center);
    const end = lineage(report, account);
    const start = top + alerts;
    if (!ok) return start + unavailable + (route() === "daily" ? pulse(market) + industries(market) : "") + end;
    if (route() === "recap") return start + rotationRecap(account) + '<div id="recap-body"></div>' + end;
    if (route() === "risk") return start + (account.continuation && !report.source?.account_evidence_revision
      ? notice("旧版归档中近 5、20、60 日超额为连续账户表现，可能包含交接前记录。费用预警以修订版报告为准。") : "") +
      proposedRisk(account) + rotationRisk(account) + riskCenter(center,account,review) + end;
    const accountPlan = planBlock(account, route() === "portfolio", hist, center?.totals);
    if (route() === "portfolio") return start + primary + flexiblePanel(account) + positions(account) + proposedRisk(account) + accountPlan +
      (center?.totals ? exposures(center.totals) : "") + contributors(account) + accounting(account) +
      `<div class="close-grid equal">${risk(account, review)}${rolling(review)}</div>` + analysis(review) + end;
    return start + briefing(center || {},account,hist) + primary + accountPlan +
      `<div class="close-grid">${chart(account,market)}${pulse(market)}</div>
       <div class="close-grid equal">${risk(account, review)}${rolling(review)}</div>
       <div class="close-grid equal">${industries(market)}${strategy(report)}</div>` + evolution(report.evolution) + end;
  }

  function render() {
    const page = route();
    const report = local.data?.report;
    if (report?.direct?.enabled || (!local.run && window.RoundWinner?.enabled)) local.account = "production";
    syncLinks();
    if (page === "expert") {
      const target = $("#close-evolution");
      target.hidden = !report?.evolution && !local.error;
      target.innerHTML = message() + (report?.evolution ? evolution(report.evolution, true) : "");
      window.ExpertConsole?.daily(report || null,local.run);
    } else if (page === "data") {
      const receipt = $("#close-receipt");
      receipt.hidden = false;
      const f = rotationView(report?.accounts?.production);
      const title = f?.diagnostic ? "定期执行 · 规则观察" :
        {active:"已启用",fixed:"定期执行",preview:"只读回看",shadow:"并行验证",blocked:"待核验"}[f?.mode];
      const rotation = title ? pill("灵活调仓 · " + title, f.mode === "blocked" ? "warn" : "neutral") +
        (f.mode === "blocked" ? "<span>" + h(f.message) + "</span>" : "") +
        link("#portfolio","核对持仓") : "";
      receipt.innerHTML = `<strong>收盘报告</strong>${report?.date ? `<time>${h(report.date)}</time>` : ""}${message() || status(local.data.status)}${rotation}${link("#daily", "收盘总览")}`;
    } else if (reportPage()) {
      const target = $("#page-" + page);
      const tools = target.querySelector(".report-tools");
      const content = target.querySelector(".report-content");
      const controls = toolbar(report || {});
      if (tools.innerHTML !== controls) tools.innerHTML = controls;
      content.innerHTML = reportContent(report);
      window.dispatchEvent(new CustomEvent("khquant:daily-context", {detail:local.run ? null : report?.accounts?.[local.account]}));
      if (page === "recap" && $("#recap-body")) window.Recap?.render(report, local.account);
      bindChart();
    }
  }

  function scoreFacts(row) {
    return facts([["当日评分",decimals(row.score,4)],["前一日评分",decimals(row.previous_score,4)],["评分变化",signed(row.score_change,v => decimals(v,4))],
      ["当日排名",count(row.rank)],["前一日排名",count(row.previous_rank)],["排名变化",movement(row.rank_change)]]);
  }

  async function loadScoreChanges(dialog, report, role, row) {
    const a = report.accounts[role];
    const target = dialog.querySelector("[data-close-score]");
    const params = new URLSearchParams({symbol:row.stock, start:report.date, date:report.date,
      report_run:report.run_id, report_date:report.date, report_account:role});
    try {
      const result = await api("/api/expert/account-scores?" + params);
      if (!dialog.open) return;
      const day = result.history?.[0];
      if (result.status !== "ready" || result.report_run !== report.run_id || result.report_date !== report.date ||
          result.report_account !== role || result.symbol !== row.stock || result.history?.length !== 1 ||
          ["model_id","package_id","ledger_run_id","cost"].some(k => !a[k] || result[k] !== a[k]) ||
          day?.date !== report.date || day.rank !== row.rank || !Number.isFinite(day.score) ||
          !Number.isFinite(row.score) || Math.abs(day.score-row.score) > 1e-9) {
        target.innerHTML = scoreFacts(row) + notice("原账本评分未通过核验，仅展示日报原值。");
        return;
      }
      const reason = day.comparison_reason || (result.handover_date === report.date ? "接管日按同版回放比较。" : "");
      target.innerHTML = scoreFacts(day) + (reason ? note(h(reason)) : "");
    } catch {
      if (dialog.open) target.innerHTML = scoreFacts(row) + notice("暂时无法读取同版账本，未补入前一日数据。");
    }
  }

  function drill(stock) {
    const report = local.data?.report;
    const a = report?.accounts?.[local.account];
    if (!a || a.status !== "ready") return;
    const hasStock = row => row.stock === stock;
    const holding = arr(a.positions).find(hasStock);
    const plan = arr(a.plan?.items).find(hasStock);
    const watch = arr(a.watchlist).find(hasStock);
    const row = holding || plan || watch || {};
    const current = {stock, score:row.score, rank:row.rank};
    const needsChanges = report.run_id && Number.isFinite(current.score) && Number.isFinite(current.rank);
    const dialog = document.createElement("dialog");
    dialog.className = "close-dialog";
    dialog.setAttribute("aria-labelledby", "security-title");
    const query = new URLSearchParams({ symbol: stock, end: report.date, as_of: report.date });
    if (a.cost) query.set("cost",a.cost);
    const name = stockName(row);
    dialog.innerHTML = `<div class="panel-head"><h2 id="security-title">${h(name || stock)} ${name ? h(stock) : ""}</h2>
      <button class="button button-quiet" type="button">关闭</button></div>
      ${note(`${h(report.date)}　${h(accounts[local.account])} · ${h(industry(row.industry))}`)}
      ${holding ? facts([["持仓股数",count(holding.shares)],["仓位",pct(holding.weight)],["收盘估值",number(holding.mark_price)],
        ["成本价",number(holding.cost_price)],["浮动盈亏",signed(holding.pnl,number)],["当日贡献",signed(holding.contribution)],
        ["持有天数",count(holding.holding_days)],["状态",h(holding.status)]]) : note("收盘时未持有。")}
      ${holding ? healthHistory(a, stock) : ""}
      ${holding ? `<h3 class="close-caption">建仓依据</h3>${note(h(holding.entry_reason || "该版本未记录建仓依据。"))}
        ${facts([["建仓信号日",h(holding.entry_signal_date)],["建仓成交日",h(holding.entry_date)],["建仓评分",decimals(holding.entry_score,4)],["建仓排名",count(holding.entry_rank)]])}
        ${holding.risk_reason ? notice(h(holding.risk_reason)) : ""}` : ""}
      <h3 class="close-caption">评分与排名变化</h3>
      ${note(`正式评分 · ${h(a.label)} · 模型 ${h(a.model_id)}`)}
      <div data-close-score aria-live="polite">${scoreFacts(current)}
        ${needsChanges ? note("正在核对前一交易日评分…") : ""}</div>
      ${plan ? `<h3 class="close-caption">计划 · ${h(plan.action)}${plan.status === "blocked" ? " · 受阻" : ""}</h3>${note(h(plan.reason))}
        ${facts([["目标权重",pct(plan.target_weight)],["调整股数",signed(plan.delta_shares,count)],["预估费用",money(plan.estimated_fee)],["预估滑点",money(plan.estimated_slippage)]])}` : ""}
      <h3 class="close-caption">当日模拟成交</h3>${tradeList(arr(a.trades).filter(hasStock))}
      ${note(link(destination("stock-chart",query),"查看该日个股行情") + "　个股图单独加载行情与策略证据。")}`;
    dialog.querySelectorAll("[data-stock-detail]").forEach(btn => btn.replaceWith(btn.textContent));
    document.body.append(dialog);
    dialog.querySelector("button").onclick = () => dialog.close();
    dialog.addEventListener("close", () => dialog.remove(), {once:true});
    dialog.showModal();
    if (needsChanges) loadScoreChanges(dialog, report, local.account, current);
  }

  function redraw(key) {
    const target = $("#page-" + route());
    const opened = [...target.querySelectorAll(".close-fold")].map(el => el.open);
    const scroll = window.scrollY;
    render();
    target.querySelectorAll(".close-fold").forEach((el,i) => { if (opened[i] != null) el.open = opened[i]; });
    if (key) target.querySelector(key)?.focus({ preventScroll:true });
    window.scrollTo(0, scroll);
  }

  async function refresh(background = false) {
    const page = route();
    if (document.hidden || !reportPage() && !["data","expert"].includes(page)) return;
    if (background && (local.pending || local.run || Date.now() - local.lastCheck < 10000 ||
      reportPage() && !local.prefs.refresh)) return;
    const id = ++local.request;
    const selected = local.run;
    local.pending = true;
    local.lastCheck = Date.now();
    try {
      const result = await api("/api/daily" + (selected ? `?run=${encodeURIComponent(selected)}` : ""));
      if (id !== local.request || page !== route()) return;
      if (selected && result.report?.run_id !== selected) throw new Error("未找到指定报告，未切换到其他版本。");
      if (local.error || JSON.stringify(result) !== JSON.stringify(local.data)) {
        if (local.data?.report?.run_id !== result.report?.run_id) {
          document.querySelector(".close-dialog[open]")?.close();
        }
        local.error = "";
        local.data = result;
        redraw();
      }
    } catch (error) {
      if (id !== local.request || page !== route()) return;
      local.error = error.message;
      redraw();
    } finally {
      if (id === local.request) local.pending = false;
    }
  }

  function enter() {
    document.querySelector(".close-dialog[open]")?.close();
    const query = new URLSearchParams(location.hash.split("?")[1]);
    const ownsReport = reportPage() || route() === "watch";
    const run = query.get(ownsReport ? "run" : "report_run") || "";
    const account = query.get(ownsReport ? "account" : "report_account");
    if (Object.hasOwn(accounts, account)) local.account = account;
    if (run !== local.run) { local.run = run; local.data = null; local.error = ""; }
    local.request++;
    local.pending = false;
    local.filter = local.action = "";
    syncLinks();
    if (reportPage() || ["expert", "data"].includes(route())) {
      render();
      refresh();
    }
  }

  document.querySelectorAll(".close-page").forEach(root => {
    root.addEventListener("change", event => {
      const key = event.target.dataset.choice;
      const value = event.target.value;
      if (key === "run" || key === "account") {
        const params = new URLSearchParams({ account:key === "account" ? value : local.account });
        const run = key === "run" ? value : local.run;
        if (run) params.set("run", run);
        location.hash = `#${route()}?${params}`;
      } else if (["metric", "action", "order"].includes(key)) {
        local[key] = value;
        redraw(`[data-choice="${key}"]`);
      }
    });
    root.addEventListener("input", event => {
      if (!event.target.matches("[data-holdings-filter]")) return;
      local.filter = event.target.value;
      $("#holdings-table").innerHTML = holdings(local.data.report.accounts[local.account]);
    });
    root.addEventListener("click", event => {
      const button = event.target.closest("button");
      if (button?.dataset.range) {
        local.range = button.dataset.range;
        redraw(`[data-range="${local.range}"]`);
      }
      if (button?.dataset.stockDetail) drill(button.dataset.stockDetail);
      if (!event.target.closest(".report-download")) root.querySelector(".report-download")?.removeAttribute("open");
    });
  });
  document.addEventListener("click", event => {
    if (event.target.closest("[data-retry-report]")) refresh();
    if (!event.target.closest(".report-download summary")) {
      document.querySelector(".report-download[open]")?.removeAttribute("open");
    }
  });
  document.addEventListener("keydown", event => {
    if (event.key !== "Escape") return;
    const el = document.querySelector(".report-download[open]");
    if (el) { el.open = false; el.querySelector("summary").focus(); }
  });
  function onDataStatus() {
    const timing = $("#data-update-timing")?.textContent;
    if (timing) $("#close-schedule").textContent = timing;
    refresh(true);
  }
  settings();
  window.CloseReport = { refresh, onDataStatus };
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && !local.pending && !local.data) refresh();
  });
  window.addEventListener("khquant:policy", () => {
    if (!local.run && window.RoundWinner.enabled) local.account = "production";
    if (reportPage()) render();
    else syncLinks();
  });
  window.addEventListener("hashchange", enter);
  enter();
})();
