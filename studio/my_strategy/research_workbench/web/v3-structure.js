"use strict";

// Read-only V3 adapter for the shared chart renderer. Nothing here resolves a model or starts a job.
(() => {
  const escape = (s) =>
    String(s ?? "").replace(
      /[&<>"']/g,
      (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
    );
  const fmt = (v, digits = 2) => (Number.isFinite(v) ? v.toFixed(digits) : "—");
  const date = (v) => String(v || "").slice(0, 10);
  const pct = (v) => (Number.isFinite(v) ? fmt(v * 100, 1) + "%" : "—");
  const qty = (v) =>
    !Number.isFinite(v)
      ? "—"
      : v >= 1e8
        ? fmt(v / 1e8) + " 亿股"
        : v >= 1e4
          ? fmt(v / 1e4) + " 万股"
          : fmt(v, 0) + " 股";
  const indexed = (rows, key) => new Map((rows || []).map((x) => [date(x[key]), x]));
  const layers = [
    ["structure", "笔", true],
    ["zones", "中枢", true],
    ["fractals", "分型"],
    ["divergences", "背驰"],
    ["sources", "来源 B/S", true],
    ["wyckoff", "威科夫", true],
    ["ict", "ICT / FVG", true],
    ["volume", "成交量", true],
    ["ma", "MA 5/10/20/60"],
    ["boll", "BOLL"],
    ["chips", "70% 筹码"],
    ["supertrend", "SuperTrend"],
  ];
  const marks = ["account", "replay"];
  const frame = (name, symbol, trades) => `
    <div id="stock-chart-stage-workspace" class="vs-workspace">
      <div class="vs-tools">
        <h3>${escape(name || symbol)}${name && name !== symbol ? "　" + escape(symbol) : ""}</h3>
        <div class="vs-actions">
          <div class="vs-switch" role="group" aria-label="K 线周期">
            ${["日线", "周线", "月线"].map((f) => `<button type="button" data-stock-frequency="${f}">${f}</button>`).join("")}
          </div>
          <div class="vs-switch" role="group" aria-label="可见区间">
            ${["all", 120, 60, 40, 20].map((n) => `<button type="button" data-stock-window="${n}">${n === "all" ? "全部" : n + " 根"}</button>`).join("")}
          </div>
          <button type="button" id="stock-research-fullscreen">全屏</button>
        </div>
      </div>
      <div class="vs-layers">
        ${layers.map(([key, text, on]) => `<label><input type="checkbox" data-research-layer="${key}" ${on ? "checked" : ""}>${text}</label>`).join("")}
        ${marks.map((k) => `<label><input type="checkbox" data-trades="${k}" checked ${trades.some((t) => t.source === k) ? "" : "disabled"}>${k === "account" ? "● 账户模拟" : "◇ V3 回测"}</label>`).join("")}
      </div>
      <div class="vs-read"><div data-price></div><div id="stock-research-indicator-readout"></div></div>
      <div class="vs-layout">
        <div class="vs-left">
          <div data-market></div>
          <svg data-trace role="img" aria-label="历史评分与收盘对齐，仅连接连续有效的评分"></svg>
        </div>
        <div id="stock-research-chip-profile" hidden></div>
      </div>
      <div class="vs-window">
        <span id="stock-research-range-label"></span>
        <div class="vs-slide">
          <button type="button" data-zoom="1.25" aria-label="缩小">−</button>
          <input type="range" id="stock-research-pan" aria-label="平移历史窗口" min="0" max="0" value="0">
          <button type="button" data-zoom="0.8" aria-label="放大">＋</button>
        </div>
        <span id="stock-research-visible-range"></span>
      </div>
      <div id="stock-research-selection" hidden><span id="stock-research-selection-caption"></span>
        <button type="button" id="stock-research-reset-selection">取消固定</button></div>
      <p class="vs-sub">滚轮或加减键缩放，拖动平移，点击 K 线固定日期。周月线联动该周期最后实际收盘日。评分缺失处留空。</p>
    </div>
    <div class="vs-evidence">
      <h3>结构与量价依据</h3>
      <div id="stock-research-summary"></div>
      <p class="vs-sub">摘要统计至图末，笔与中枢按锚点回溯绘制。B/S 按首次可用日标注。结构、技术趋势分与同股近邻上涨占比仅作解释，不参与 V3 评分。点击图层可对照模拟与回测成交。</p>
      <div class="vs-tabs" role="tablist" aria-label="研究明细">
        ${[
          ["events", "来源事件"],
          ["history", "结构确认"],
          ["ledger", "模拟与回测成交"],
        ]
          .map(
            ([k, t], i) =>
              `<button type="button" role="tab" data-research-tab="vs-${k}" aria-controls="vs-${k}" tabindex="${i ? -1 : 0}" aria-selected="${!i}">${t}</button>`,
          )
          .join("")}
      </div>
      <div id="vs-events" role="tabpanel">
        <div class="vs-tools"><select id="stock-research-event-family" aria-label="事件类型">
          <option value="">全部来源</option><option value="structure">CZSC 结构</option><option value="wyckoff">威科夫量价</option><option value="ict">ICT</option>
        </select><span class="vs-sub">固定 K 线仅展示所选周期事件</span></div>
        <div id="stock-research-source-events"></div>
      </div>
      <div id="vs-history" role="tabpanel" hidden><div class="vs-scroll" id="stock-research-history-table"></div></div>
      <div id="vs-ledger" role="tabpanel" hidden><div class="vs-scroll" data-ledger></div></div>
    </div>`;

  function ledger(trades) {
    if (!trades.length) return '<p class="vs-sub">本图覆盖日期内没有已核验的模拟或回测成交。</p>';
    return `<table><thead><tr><th>来源</th><th>成交日</th><th>信号日</th><th>方向</th><th>成交价</th><th>股数</th><th>费用</th></tr></thead><tbody>${trades
      .map(
        (t) => `
      <tr><td>${escape(t.label || (t.source === "account" ? "连续模拟账户" : "V3 回测"))}</td>
      <td><button type="button" data-locate="${escape(t.date)}">${escape(t.date)}</button></td>
      <td>${escape(t.signal_date || "—")}</td><td>${t.action === "BUY" ? "买入" : "卖出"}</td>
      <td>${fmt(t.price, 3)}</td><td>${fmt(t.shares, 0)}</td><td>${fmt(t.fee)}</td></tr>`,
      )
      .join("")}</tbody></table>`;
  }

  // Overlay filled circles for continuous-account fills and hollow diamonds for simulated replay fills.
  function overlay(g, state, indexForDate, trades, enabled) {
    const output = [];
    const bar = state.B[state.hover];
    if (Number.isFinite(bar?.close)) {
      const y = g.y(bar.close);
      output.push(
        `<path d="M${g.left},${y} H${g.W - g.right}" class="vs-cursor"/><rect x="${g.W - g.right + 1}" y="${y - 9}" width="${g.right - 1}" height="18" rx="3" fill="var(--ink)"/><text x="${g.W - g.right + 6}" y="${y + 4}" style="fill:var(--card)">${fmt(bar.close)}</text>`,
      );
    }
    const lanes = new Map();
    for (const t of trades) {
      if (!enabled[t.source]) continue;
      const i = indexForDate(t.date);
      if (!Number.isInteger(i) || i < state.start || i > state.end) continue;
      const x = g.x(i),
        anchor = Math.max(g.top, Math.min(g.priceBottom, g.y(t.price)));
      const lane = lanes.get(i) || 0;
      lanes.set(i, lane + 1);
      const buy = t.action === "BUY",
        solid = t.source === "account";
      const shift = anchor > (g.top + g.priceBottom) / 2 ? -1 : 1;
      const y = Math.max(g.top + 11, Math.min(g.priceBottom - 11, anchor + shift * (lane * 23 + 13)));
      const color = buy ? "var(--red)" : "var(--main)";
      const caption =
        (solid ? "账户模拟" : "V3 回测") + " · " + (buy ? "买入" : "卖出") + " " + fmt(t.shares, 0) + " 股";
      const detail =
        (t.label || "") +
        " " +
        t.date +
        " 成交 " +
        fmt(t.price, 3) +
        " 元 · 信号日 " +
        (t.signal_date || "—");
      output.push(`<g data-fill="${t.source}"><title>${escape(caption + " " + detail)}</title>
        <path d="M${x} ${anchor}V${y}" stroke="${color}"/><circle cx="${x}" cy="${anchor}" r="2.4" fill="${color}"/>
        ${solid ? `<circle cx="${x}" cy="${y}" r="9" fill="${color}"/>` : `<path d="M${x} ${y - 11}l11 11 -11 11 -11 -11Z" fill="var(--card)" stroke="${color}" stroke-width="1.5"/>`}
        <text x="${x}" y="${y + 3.5}" text-anchor="middle" style="fill:${solid ? "var(--card)" : color};font-weight:700">${buy ? "买" : "卖"}</text></g>`);
      g.interaction.push({ x0: x - 11, x1: x + 11, y0: y - 11, y1: y + 11, text: caption, detail });
    }
    return output.join("");
  }

  function trace(svg, state, history) {
    const g = state.geometry;
    if (!g) return;
    const end = g.W - g.right;
    const output = [
      `<path d="M${g.left} 12H${end} M${g.left} 40H${end} M${g.left} 68H${end}" class="vs-grid"/><text x="${end + 8}" y="16">评分 1</text><text x="${end + 8}" y="44">0.5</text><text x="${end + 8}" y="71">0</text>`,
    ];
    let path = "",
      continuous = false;
    for (let i = state.start; i <= state.end; i++) {
      const value = history.get(state.dates[i])?.score;
      if (
        !Number.isFinite(state.B[i].close) ||
        state.B[i].status === "incomplete" ||
        !Number.isFinite(value) ||
        value < 0 ||
        value > 1
      ) {
        continuous = false;
        continue;
      }
      const x = g.x(i),
        y = 68 - value * 56;
      path += (continuous ? "L" : "M") + x + " " + y;
      if (i === state.hover || !continuous || g.step >= 10)
        output.push(`<circle cx="${x}" cy="${y}" r="${i === state.hover ? 3.5 : 1.8}" fill="var(--main)"/>`);
      continuous = true;
    }
    if (path) output.push(`<path d="${path}" fill="none" stroke="var(--main)" stroke-width="1.65"/>`);
    else output.push(`<text x="${g.left + 5}" y="33">本窗口暂无对应历史评分</text>`);
    if (Number.isInteger(state.hover)) output.push(`<path class="vs-cursor" d="M${g.x(state.hover)} 0V72"/>`);
    svg.setAttribute("viewBox", `0 0 ${g.W} 76`);
    svg.innerHTML = output.join("");
  }

  function readout(bar, day, frequency, feature, score, volume, indicator) {
    const status = {
      forming: "形成中",
      incomplete: "周期缺失",
      suspended: "停牌",
      missing: "缺少行情",
      not_listed: "尚未上市",
      delisted: "已退市",
    }[bar.status];
    const up = bar.close >= bar.open;
    const state =
      { up: "上行", down: "下行", sideways: "震荡", unavailable: "待预热" }[feature?.daily_trend_state] || "";
    const relative = indicator?.relative_volume20;
    return `<div class="vs-quote"><strong>${escape(day)}　${escape(frequency)}</strong>
        ${status ? `<b class="vs-warn">${status}</b>` : ""}
        ${[
          ["开", bar.open],
          ["高", bar.high],
          ["低", bar.low],
          ["收", bar.close],
        ]
          .map(
            ([k, n]) =>
              `<span>${k} <b class="${!Number.isFinite(n) ? "" : up ? "vs-up" : "vs-down"}">${fmt(n)}</b></span>`,
          )
          .join("")}
        <span>量 <b>${qty(bar.volume)}</b></span><span>较前 20 ${frequency[0]}均量 <b>${fmt(relative)}${Number.isFinite(relative) ? " 倍" : ""}</b></span>
        <span>日收盘位置 <b>${pct(volume?.w_close_location)}</b></span>
      </div>
      <div class="vs-quote">
        <span>当日评分 <b>${fmt(score?.score, 4)}</b></span>
        <span>排名 <b>${fmt(score?.rank, 0)}</b></span>
        <span>日趋势分 <b class="vs-purple">${fmt(feature?.score, 1)}${Number.isFinite(feature?.score) ? " / 100" : ""}</b> ${state}</span>
        <span>SuperTrend <b class="vs-purple">${fmt(feature?.supertrend)}</b></span>
        <span>同股近邻上涨占比 <b>${pct(feature?.trend_knn_monitor)}</b></span>
      </div>`;
  }

  function gapMarks(g, state) {
    let html = "";
    for (let i = state.start; i <= state.end; i++) {
      const bar = state.B[i];
      if (bar.status !== "missing" && bar.status !== "incomplete") continue;
      html += `<rect data-gap="${state.dates[i]}" x="${g.x(i) - g.step / 2}" width="${g.step}" y="${g.top}" height="${g.priceBottom - g.top}" fill="var(--ochre)" fill-opacity=".10"/>`;
    }
    return html;
  }

  function mount(host, data, { symbol, name, history = [], trades = [], onDay } = {}) {
    if (!host || !window.KHQuantStockResearch) throw Error("结构图组件未加载。");
    if (data?.meta?.symbol && data.meta.symbol !== symbol) throw Error("行情结构与证券代码不一致。");
    const daily = data?.layers?.frequencies?.["日线"];
    if (!daily?.bars?.some((b) => Number.isFinite(b.close))) {
      host.textContent = data?.reason || "当前窗口没有可核验的日线。";
      return { focus: () => {}, destroy: () => host.replaceChildren() };
    }
    const prices = indexed(daily.bars, "time");
    const tech = indexed(data.technical?.rows, "time"),
      scores = indexed(history, "date");
    const volumes = indexed(data.layers.volume_rows, "date");
    const validTrades = trades
      .filter(
        (t) =>
          marks.includes(t.source) &&
          ["BUY", "SELL"].includes(t.action) &&
          (!t.stock || t.stock === symbol) &&
          (!t.symbol || t.symbol === symbol) &&
          Number.isFinite(t.price) &&
          t.price > 0 &&
          Number.isFinite(t.shares) &&
          t.shares > 0 &&
          Number.isFinite(prices.get(t.date)?.close),
      )
      .sort((a, b) => b.date.localeCompare(a.date));
    const indicators = (daily.indicators?.rows || []).map((row) => ({
      ...row,
      supertrend: tech.get(date(row.time))?.supertrend,
    }));
    const source_events = (data.layers.source_events || [])
      .map((row) => {
        const day = date(row.first_available_at || row.confirmed_at);
        if (!day || !prices.has(day) || day < date(row.date)) return null;
        const marker_label = String(row.event_type || "").replace(/ 量价参考|参考$/, "");
        return {
          ...row,
          date: day,
          marker_label,
          event_type: row.event_type + (date(row.date) === day ? "" : " · 锚点 " + date(row.date)),
        };
      })
      .filter(Boolean);
    const research = {
      ...data,
      prediction: null,
      layers: {
        ...data.layers,
        source_events,
        frequencies: {
          ...data.layers.frequencies,
          日线: { ...daily, indicators: { ...daily.indicators, rows: indicators } },
        },
      },
    };
    const scope = document.createElement("div");
    scope.className = "v3-structure";
    scope.innerHTML = frame(name, symbol, validTrades);
    host.replaceChildren(scope);
    const get = (selector) => scope.querySelector(selector);
    const svg = get("[data-trace]");
    const enabled = { account: true, replay: true };
    get("[data-ledger]").innerHTML = ledger(validTrades);
    const gapDays = daily.bars.filter((b) => b.status === "missing");
    if (gapDays.length) {
      const notice = document.createElement("p");
      notice.className = "vs-warn";
      notice.textContent = `浅褐色区域表示行情或周期缺失。日线有 ${gapDays.length} 个交易日缺少可核验行情，未补价。`;
      get(".vs-workspace").append(notice);
    }
    const dark = () => document.documentElement.classList.contains("dark");
    let muted = true,
      destroyed = false,
      selected = null;
    function inspect(bar, _future, day, frequency) {
      if (!bar || destroyed) return;
      const indicator = chart.state.indicators.get(day);
      get("[data-price]").innerHTML = readout(
        bar,
        day,
        frequency,
        tech.get(day),
        scores.get(day),
        volumes.get(day),
        indicator,
      );
      if (selected === day) return;
      selected = day;
      if (!muted) onDay?.(day);
    }
    function afterRender() {
      if (destroyed) return;
      const state = chart.state;
      trace(svg, state, scores);
      for (const b of scope.querySelectorAll("[data-stock-window]")) {
        const count = state.end - state.start + 1;
        const active =
          count === state.T ? b.dataset.stockWindow === "all" : Number(b.dataset.stockWindow) === count;
        b.classList.toggle("active", active);
        b.setAttribute("aria-pressed", String(active));
      }
      for (const k of ["supertrend", "ict"]) {
        const field = get(`[data-research-layer="${k}"]`);
        field.disabled = state.frequency !== "日线" || (k === "supertrend" && !tech.size);
        field.checked = !field.disabled && !!state.layers[k];
      }
    }
    const chart = window.KHQuantStockResearch.create({
      host: get("[data-market]"),
      scope,
      historyOnly: true,
      dark: dark(),
      onInspect: inspect,
      onRender: afterRender,
      decorate: (g, state, indexForDate) =>
        gapMarks(g, state) + overlay(g, state, indexForDate, validTrades, enabled),
    });
    get("#stock-research-svg").setAttribute(
      "aria-label",
      "历史 K 线与结构参考，拖动平移，加减键缩放，点击锁定日期",
    );
    chart.state.layers.supertrend = tech.size > 0;
    chart.mount({ symbol, research });
    get(`[data-stock-window="${scope.clientWidth < 560 ? 20 : 60}"]`).click();
    muted = false;
    for (const input of scope.querySelectorAll("[data-trades]"))
      input.addEventListener("change", () => {
        enabled[input.dataset.trades] = input.checked;
        chart.resize();
      });
    for (const b of scope.querySelectorAll("[data-zoom]"))
      b.addEventListener("click", () => chart.zoom(Number(b.dataset.zoom)));
    for (const b of scope.querySelectorAll("[data-locate]"))
      b.addEventListener("click", () => {
        chart.setFrequency("日线");
        chart.locate(b.dataset.locate);
        get("[data-market]").scrollIntoView({ block: "center" });
      });
    function traceDay(e) {
      const s = chart.state,
        g = s.geometry;
      if (!g) return;
      const i = Math.floor((e.clientX - svg.getBoundingClientRect().left - g.left) / g.step) + s.start;
      if (i >= s.start && i <= s.end) chart.locate(s.dates[i]);
    }
    svg.addEventListener("click", traceDay);
    const theme = new MutationObserver(() => {
      if (!destroyed) chart.setTheme(dark());
    });
    theme.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
    return {
      focus(day) {
        if (destroyed || !prices.has(day)) return;
        muted = true;
        try {
          if (chart.state.frequency !== "日线" && !chart.state.dateIndex.has(day)) chart.setFrequency("日线");
          chart.locate(day);
        } finally {
          muted = false;
        }
      },
      destroy() {
        if (destroyed) return;
        destroyed = true;
        theme.disconnect();
        chart.destroy();
        scope.remove();
      },
    };
  }
  window.V3Structure = { mount };
})();
