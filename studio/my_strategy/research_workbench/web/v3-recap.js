"use strict";
window.V3Recap = (() => {
  // The equity panel always reads the independent replay. The optional current-book view only changes estimates.
  const has = (x) => typeof x === "number" && Number.isFinite(x);
  const sum = (a) => a.reduce((v, x) => v + x, 0);
  const mean = (a) => (a.length ? sum(a) / a.length : null);
  const dev = (a) => {
    const m = mean(a);
    return a.length > 1 ? Math.sqrt(sum(a.map((v) => (v - m) ** 2)) / (a.length - 1)) : null;
  };
  const day = (v) => v?.slice(0, 10);
  const scaled = (value, ref) => (has(value) && ref > 0 ? value / ref - 1 : null);
  const costs = { normal: "常规成本", double: "双倍成本", stress: "三倍成本" };
  const stages = {
    oos_1: "开发",
    oos_2: "验证",
    backfill: "历史补算",
    recalculated: "收盘复算",
    live: "收盘封存",
  };
  const modes = { amount: "金额", growth: "累计收益", net: "净值" };
  const ranges = { 20: "20日", 60: "60日", 120: "120日", 250: "250日", all: "全部" };
  const tools = {
    rank: "综合评分榜",
    buy: "买入 / 加仓",
    sell: "卖出 / 减仓",
    hold: "持有",
    blocked: "风险与限制",
    goal: "目标组合",
    positions: "回放持仓",
  };
  const actionKeys = {
    buy: ["买入", "加仓"],
    sell: ["卖出", "减仓"],
    hold: ["持有"],
    blocked: ["受限", "禁止交易"],
  };
  const groups = ["Top5", "Top10", "Top20", "Top50", "Top100", "目标组合", "沪深300"];
  const inks = ["#368a9e", "#cf823c", "#8062b2", "#4384cd", "#a68640", "var(--main)", "var(--blue)"];
  const warnings = {
    normal: "正常",
    ST: "ST",
    "*ST": "*ST",
    unknown: "待核验",
    delisting: "退市整理",
    conflict: "证据冲突",
  };
  const experts = { knn: "KNN", multi: "多模态", rag: "RAG", factors: "策略因子", score: "综合评分" };
  const rankFilters = {
    all: "全部条件",
    up: "5 日排名改善",
    streak: "连续改善 ≥ 3 日",
    new20: "新进前 20",
    new50: "新进前 50",
    industry: "行业第一",
    consensus: "三专家均在前 30%",
    held: "回放已持有",
    watch: "我的自选",
    safe: "警示状态正常",
  };
  const restrictedBuy = (s) => s.warning !== "normal" && actionKeys.buy.includes(s.action);
  const advice = (s) => (restrictedBuy(s) ? "受限" : s.action);
  const isAction = (s, k) => actionKeys[k]?.includes(advice(s));
  const newRank = (s, n) => has(s.rank) && s.rank <= n && has(s.rank_change) && s.rank + s.rank_change > n;
  const changeClass = (s) =>
    isAction(s, "buy") ? "add" : isAction(s, "sell") ? "exit" : isAction(s, "blocked") ? "limit" : "stay";
  const keyOr = (object, k, fallback) => (Object.hasOwn(object, k) ? k : fallback);
  function stats(rows) {
    const first = rows[0],
      last = rows.at(-1);
    let peak = first.equity,
      peakDate = first.date,
      worst = 0,
      start,
      end;
    const curve = rows.map((r) => {
      if (r.equity >= peak) {
        peak = r.equity;
        peakDate = r.date;
      }
      const ret = scaled(r.equity, first.equity),
        base = scaled(r.benchmark, first.benchmark);
      const dd = scaled(r.equity, peak);
      if (dd < worst) {
        worst = dd;
        start = peakDate;
        end = r.date;
      }
      return { ...r, ret, base, dd, excess: ret - base };
    });
    const returns = rows.slice(1).map((r, i) => scaled(r.equity, rows[i].equity));
    const relative = rows.slice(1).map((r, i) => returns[i] - scaled(r.benchmark, rows[i].benchmark));
    const n = returns.length,
      sd = dev(returns),
      tracking = dev(relative),
      ann = n ? (last.equity / first.equity) ** (252 / n) - 1 : null;
    const months = new Map();
    rows.slice(1).forEach((r, i) => {
      const month = r.date.slice(0, 7);
      months.set(month, (months.get(month) || 1) * (1 + returns[i]));
    });
    const after = end
      ? rows.find((r) => r.date > end && r.equity >= rows.find((a) => a.date === start).equity)
      : null;
    return {
      curve,
      worst,
      start,
      end,
      after,
      ann,
      annualVol: has(sd) ? sd * Math.sqrt(252) : null,
      sharpe: sd > 0 ? (mean(returns) / sd) * Math.sqrt(252) : null,
      tracking: has(tracking) ? tracking * Math.sqrt(252) : null,
      information: tracking > 0 ? (mean(relative) / tracking) * Math.sqrt(252) : null,
      monthly: months.size ? [...months.values()].filter((v) => v > 1).length / months.size : null,
      win: n ? relative.filter((v) => v > 0).length / n : null,
      underwater: start
        ? rows.findIndex((a) => a.date === (after?.date || last.date)) -
          rows.findIndex((a) => a.date === start)
        : 0,
    };
  }
  // The x scale is shared across the three panels. Missing observations leave breaks.
  function line(values, y) {
    let pen = false;
    return values
      .map((v, i) => {
        if (!has(v)) {
          pen = false;
          return "";
        }
        const t = (pen ? "L" : "M") + i + " " + y(v).toFixed(3);
        pen = true;
        return t;
      })
      .join("");
  }
  function graph(series, format, { area = false, markers, zero = false } = {}) {
    const values = series.flatMap((s) => s.data.filter(has));
    const total = series[0].data.length,
      w = Math.max(1, total - 1);
    if (!values.length) return '<small class="vr-empty">该区间未积累足够数据</small>';
    if (area || zero) values.push(0);
    let min = Math.min(...values),
      max = Math.max(...values);
    const pad = (max - min || Math.abs(max) || 0.01) * 0.06;
    max += pad;
    min -= pad;
    const y = (v) => (100 * (max - v)) / (max - min);
    const path = (d, c, fill = "none") =>
      `<path d="${d}" fill="${fill}" stroke="${c}" vector-effect="non-scaling-stroke" stroke-linejoin="round"/>`;
    const grid = Array.from({ length: area ? 3 : 5 }, (_, i) => {
      const t = i / (area ? 2 : 4);
      return `<div class="vr-rule" style="top:${t * 100}%"><span>${format(max - (max - min) * t)}</span></div>`;
    }).join("");
    const traces = series
      .map((s) => {
        const d = line(s.data, y),
          z = y(0);
        if (!area) return path(d, s.ink);
        // A vertical mask at zero separates positive and negative portions.
        const one = (c, top, bottom) =>
          `<g style="clip-path:inset(${top}% 0 ${bottom}% 0)"><g opacity=".13">${path(d + `L${w} ${z}L0 ${z}Z`, "none", c)}</g>${path(d, c)}</g>`;
        return `${one("var(--main)", 0, 100 - z)}${one("var(--red)", z, 0)}<line x2="${w}" y1="${z}" y2="${z}" stroke="var(--muted)" vector-effect="non-scaling-stroke" stroke-width=".75"/>`;
      })
      .join("");
    const point =
      total === 1
        ? series
            .filter((s) => has(s.data[0]))
            .map((s) => `<i class="vr-dot" style="left:50%;top:${y(s.data[0])}%;background:${s.ink}"></i>`)
            .join("")
        : "";
    const events = markers
      ? markers
          .map((r, i) => {
            if (!r.rebalance && !r.buys && !r.sells && !r.switching) return "";
            return `<span class="vr-pin" style="left:${total === 1 ? 50 : (i * 100) / w}%">${r.switching ? '<i class="vr-model"></i>' : ""}${r.buys ? '<i class="vr-enter"></i>' : ""}${r.sells ? '<i class="vr-out"></i>' : ""}${r.rebalance ? '<i class="vr-deal"></i>' : ""}</span>`;
          })
          .join("")
      : "";
    return `<div class="vr-axis${area ? " vr-mini" : ""}"><div class="vr-chart">${grid}<svg viewBox="0 0 ${w} 100" preserveAspectRatio="none" aria-hidden="true">${traces}</svg>${point}${events}<i class="vr-cursor"></i></div></div>`;
  }
  async function render({
    D,
    A,
    N,
    params,
    watch,
    api,
    armList,
    h,
    num,
    pct,
    money,
    rate,
    pill,
    card,
    table,
    metrics,
    note,
  }) {
    const arm = keyOr(armList, params.get("arm"), A.arm || "V3-14"),
      cost = keyOr(costs, params.get("cost"), "double");
    const request = (kind, extra = {}) =>
      api("/api/v3/" + kind + "?" + new URLSearchParams({ run: D.run_id, arm, ...extra }));
    const q = await request("recap", { cost });
    const opt = (key, options, v, label) =>
      `<select data-vr-select="${key}" aria-label="${h(label)}">${Object.entries(options)
        .map(([a, b]) => `<option value="${h(a)}"${a === String(v) ? " selected" : ""}>${h(b)}</option>`)
        .join("")}</select>`;
    const choices = (key, options, v) =>
      `<div class="vr-choices">${Object.entries(options)
        .map(
          ([a, b]) =>
            `<button data-vr-choice="${key}" value="${h(a)}" aria-pressed="${String(v) === a}">${h(b)}</button>`,
        )
        .join("")}</div>`;
    const top = `<div class="vr-controls"><label>策略 ${opt("arm", armList, arm, "选择回放策略")}</label>
    ${opt("cost", costs, cost, "回放交易成本")}
    <span title="${h(q.model_id || N.model_id)}">模型 ${h((q.model_id || N.model_id || "").slice(0, 10))}</span>
    <span class="vr-right">${pill("独立回放")}</span></div>`;
    if (q.status !== "completed" || !q.daily?.length)
      return {
        html: `<div id="vr3">${top}${note(q.message || "等待独立回放完成，请稍后刷新。", q.status === "failed")}</div>`,
        mount: () => mount(null),
      };
    if (q.run_id !== D.run_id || q.arm !== arm || q.cost !== cost || !q.recap)
      throw Error("回放版本不符，请刷新重试。");
    const rows = q.daily.map((r, i) => ({
      ...r,
      date: day(r.date),
      switching: i > 0 && q.daily[i - 1].origin !== r.origin,
    }));
    const first = rows[0].date,
      last = rows.at(-1).date;
    const param = (k, d) => params.get(k) || d;
    const start = param("start", first),
      end = param("end", last);
    const active = rows.filter((r) => r.date >= start && r.date <= end);
    if (!active.length)
      return { html: note("所选区间没有交易日。", true) + '<a href="#recap">恢复默认区间</a>' };
    const requested = params.get("day") || params.get("focus");
    const canBook = (date) => date === D.date && date === A.as_of && arm === A.arm && !A.protected;
    const ctx = {
      book: params.get("book") === "account" ? "account" : "replay",
      selected: active.find((r) => r.date === requested)?.date || active.at(-1).date,
      list: active,
      mode: keyOr(modes, param("mode", "amount"), "amount"),
      rolling: [5, 20, 60, 120].includes(Number(params.get("roll"))) ? Number(params.get("roll")) : 0,
      range: start === first && end === last ? "all" : String(active.length),
      category: keyOr(tools, param("tab", "rank"), "rank"),
      search: param("stock", ""),
      limit: 20,
      filter: "all",
      horizon: "5",
      journal: "performance",
      sort: "rank",
      pick: null,
      results: null,
    };
    const text = (x) => h(x ?? "—");
    const take = (d, items) => items.filter((v) => day(v.date) === d);
    const digits = (x) => num(x, 0);
    const signalLink = (date) => `<button class="vr-link" data-vr-day="${h(date)}">${text(date)}</button>`;
    const stockLink = (stock, name, focus) =>
      `<a href="#stock-chart?${h(new URLSearchParams({ stock, arm, cost, start: ctx.list[0].date, end: ctx.list.at(-1).date, focus }).toString())}">${text(name || stock)}</a>${name && name !== stock ? `<small>${text(stock)}</small>` : ""}`;
    const field = (k, label, v) =>
      `<input aria-label="${label}" data-vr-date="${k}" type="date" min="${first}" max="${last}" value="${h(v)}">`;
    const strip = (items) =>
      `<div class="vr-facts">${items.map(([l, v]) => `<div><span>${l}</span><b>${v}</b></div>`).join("")}</div>`;
    const html = `<div id="vr3" data-arm="${h(arm)}" data-day="${ctx.selected}" data-recap="${h(q.recap)}">${top}
    <div class="vr-controls vr-dates">${choices("range", ranges, ctx.range)}
      <div class="toolbar">${field("start", "回放开始", active[0].date)}<span>至</span>${field("end", "回放结束", active.at(-1).date)}
      <button data-vr-click="apply">应用</button></div></div>
    <div id="vr-message" role="status">${requested && requested !== ctx.selected ? note("所选日期没有回放，当前展示区间最后一日。", true) : ""}</div>
    <div id="vr-stats"></div>
    <div class="vr-controls vr-shortcuts"><strong id="vr-when"></strong><span id="vr-brief"></span>
      <button data-vr-go="rank" class="vr-link vr-right">高分选股 ↓</button><button data-vr-go="buy" class="vr-link">买入 / 加仓 ↓</button><button data-vr-go="sell" class="vr-link">卖出 / 减仓 ↓</button><button data-vr-go="outcome" class="vr-link">推荐效果 ↓</button></div>
    <section class="vr-performance"><div class="cap"><h2>策略权益与沪深 300</h2>${choices("mode", modes, ctx.mode)}</div>
      <div id="vr-panels"></div>
      <div class="vr-step"><button data-vr-click="prev">上一日</button>${field("day", "定位回放日", ctx.selected)}<button data-vr-click="next">下一日</button>
      <button data-vr-click="last">最新</button><input aria-label="选择回放交易日" type="range" id="vr-range" min="0" step="1">
      <button data-vr-click="before">上次调仓</button><button data-vr-click="after">下次调仓</button></div>
      <div id="vr-day-alert" role="status"></div><small class="vr-basis">仅供研究。按各日可用模型独立模拟，每 ${digits(q.period)} 个交易日调仓，信号次日开盘尝试成交。警示依历史材料还原，证据截至 ${text(q.warning_through || "待核验")}。全程成交中，代理前收 ${digits(q.metrics?.proxy_preclose_fills)} 笔，近似限幅 ${digits(q.metrics?.approximate_fills)} 笔，ST 或 *ST 成交 ${digits(q.metrics?.warning_fills)} 笔，退市整理 ${digits(q.metrics?.delisting_fills)} 笔，证据不全 ${digits(q.metrics?.unknown_fills)} 笔。</small>
      <details class="vr-info"><summary>绩效与计算方式</summary><div id="vr-ratios"></div></details>
    </section>
    <div id="vr-market"></div><div id="vr-formal"></div>
    <div id="vr-books"></div><div id="vr-picks" aria-live="polite"></div>
    <section id="vr-journal"><nav class="vr-tabs">${choices("journal", { performance: "逐日权益", decisions: "调仓记录", tickets: "订单与成交", outcome: "推荐效果", contribution: "收益归因" }, ctx.journal)}</nav><div id="vr-records"></div></section>
  </div>`;
    return { html, mount: () => mount(ctx) };
    function mount(ctx) {
      const host = document.querySelector("#vr3"),
        find = (s) => host.querySelector(s);
      let dead = false,
        epoch = 0,
        timer,
        panel,
        loadKey = 0;
      let destination = ctx?.search || params.has("tab") ? "picks" : null;
      if (params.get("tab") === "outcomes") destination = "journal";
      function goToResults() {
        if (destination) find("#vr-" + destination)?.scrollIntoView({ block: "start" });
        destination = null;
      }
      const controller = new AbortController();
      const listen = (event, f) => host.addEventListener(event, f, { signal: controller.signal });
      const clickKey = (k) => find(`[data-vr-click="${k}"]`);
      const fieldKey = (k) => find(`[data-vr-date="${k}"]`);
      const updateChoices = (key, v) =>
        host
          .querySelectorAll(`[data-vr-choice="${key}"]`)
          .forEach((b) => b.setAttribute("aria-pressed", String(b.value === String(v))));
      function route(changes, refresh = false) {
        const p = new URLSearchParams(location.hash.split("?")[1]);
        for (const [key, value] of Object.entries(changes)) {
          if (value == null || value === "") p.delete(key);
          else p.set(key, value);
        }
        const hash = "#recap?" + p;
        if (refresh) location.hash = hash;
        else history.replaceState(history.state, "", hash);
      }
      function dates() {
        return [ctx.list[0].date, ctx.list.at(-1).date];
      }
      const within = (r) => day(r.date) >= ctx.list[0].date && day(r.date) <= ctx.list.at(-1).date;
      function showStats() {
        const st = stats(ctx.list),
          r = st.curve.at(-1);
        find("#vr-stats").innerHTML = metrics([
          ["策略累计收益", rate(r.ret), `${h(arm)} · ${ctx.list.length} 日`],
          ["沪深 300", rate(r.base), "同区间基准收益"],
          ["超额收益", rate(r.excess), "累计收益差"],
          ["区间最大回撤", rate(st.worst), text(st.end || "无回撤")],
          ["夏普比率", num(st.sharpe), "年化 · 零无风险利率"],
        ]);
        const trades = q.trades.filter(within);
        const age = new Map(),
          ages = [];
        for (const t of q.trades) {
          const key = t.symbol || t.stock;
          if (t.action === "BUY" && !age.has(key)) age.set(key, t.date);
          if (t.action === "SELL" && t.position_after === 0 && age.has(key)) {
            if (within(t)) ages.push(rows.filter((r) => r.date >= age.get(key) && r.date < t.date).length);
            age.delete(key);
          }
        }
        find("#vr-ratios").innerHTML =
          strip([
            ["年化收益", pct(st.ann)],
            ["年化波动", pct(st.annualVol)],
            ["卡玛比率", num(st.worst < 0 ? st.ann / -st.worst : null)],
            ["跟踪误差", pct(st.tracking)],
            ["信息比率", num(st.information)],
            ["日跑赢率", pct(st.win)],
            ["月胜率", pct(st.monthly)],
            ["成交笔数", digits(trades.length)],
            ["已平仓平均持有日", num(mean(ages), 1)],
            ["日均换手", pct(mean(ctx.list.map((r) => r.turnover).filter(has)))],
            ["费用 · 元", money(sum(ctx.list.map((r) => r.fees)))],
            ["滑点 · 元", money(sum(ctx.list.map((r) => r.slippage ?? r.modeled_slippage_paid ?? 0)))],
            ["回撤起点", text(st.start)],
            ["恢复日", text(st.after?.date || (st.start ? "未恢复" : "—"))],
            ["水下交易日", st.underwater],
          ]) +
          `<small>独立回放从 ${first} 起，以 ${money(q.initial_cash)} 元连续计算。区间收益与净值从首个选中收盘起算，金额显示原账本权益。年化按 252 个交易日，月胜率包含首尾不足整月的观察期。收益差按策略减基准计算，交易费用与滑点计入模拟执行。</small>`;
        const values = (key, rateKey) =>
          st.curve.map((r) =>
            ctx.mode === "amount" ? r[key] / 10000 : r[rateKey] + (ctx.mode === "net" ? 1 : 0),
          );
        const strategy = values("equity", "ret"),
          index = values("benchmark", "base");
        const fmt =
          ctx.mode === "amount" ? (v) => num(v, 2) + "万" : ctx.mode === "net" ? (v) => num(v, 3) : pct;
        const relative = st.curve.map((r, i) => {
          if (!ctx.rolling) return r.excess;
          const j = rows.findIndex((a) => a.date === r.date),
            prior = rows[j - ctx.rolling];
          return prior ? scaled(r.equity, prior.equity) - scaled(r.benchmark, prior.benchmark) : null;
        });
        panel = { st, relative, fmt, strategy, index };
        find("#vr-panels").innerHTML = `<div class="vr-led" id="vr-led"></div>
      <div class="vr-main-chart">${graph(
        [
          { data: strategy, ink: "var(--main)" },
          { data: index, ink: "var(--blue)" },
        ],
        (v) =>
          num(ctx.mode === "growth" ? 100 * v : v, ctx.mode === "net" ? 3 : 1) +
          (ctx.mode === "growth" ? "%" : ""),
        { markers: st.curve },
      )}</div>
      <div class="vr-readout"><strong>超额收益 <span id="vr-relative"></span></strong>
      ${opt("roll", { 0: "区间累计", 5: "滚动 5 日", 20: "滚动 20 日", 60: "滚动 60 日", 120: "滚动 120 日" }, ctx.rolling, "超额收益周期")}</div>
      ${graph([{ data: relative, ink: "var(--main)" }], (v) => num(v * 100, 1) + "%", { area: true })}
      <div class="vr-readout"><strong>区间回撤 <span id="vr-dd"></span></strong>
        <span class="vr-events">▲ 买入　▼ 卖出　◆ 调仓　┊ 阶段切换</span></div>
      ${graph([{ data: st.curve.map((r) => r.dd), ink: "var(--red)" }], (v) => num(v * 100, 1) + "%", { area: true })}
      <div class="vr-ticks"><span>${dates()[0]}</span><span>${dates()[1]}</span></div>`;
        find("#vr-range").max = String(ctx.list.length - 1);
        cursor();
      }
      function cursor(index = ctx.list.findIndex((r) => r.date === ctx.selected)) {
        const r = panel.st.curve[index];
        if (!r) return;
        const pos = ctx.list.length === 1 ? 50 : (index * 100) / (ctx.list.length - 1);
        host.querySelectorAll("#vr-panels .vr-cursor").forEach((e) => (e.style.left = pos + "%"));
        find("#vr-led").innerHTML =
          `<b>${r.date}</b><span class="vr-key">${h(arm)}　<b>${panel.fmt(panel.strategy[index])}</b></span><span class="vr-key vr-base">沪深 300　<b>${panel.fmt(panel.index[index])}</b></span><span>${text(stages[r.origin])} · ${r.rebalance ? "调仓信号" : "非调仓"} · 买 ${r.buys ?? 0} / 卖 ${r.sells ?? 0}</span>`;
        find("#vr-relative").innerHTML = rate(panel.relative[index]);
        find("#vr-dd").innerHTML = rate(r.dd);
      }
      function navigateRange(a, b, range) {
        const chosen = rows.filter((r) => r.date >= a && r.date <= b);
        find("#vr-message").innerHTML = "";
        if (!a || !b || !chosen.length || a > b) {
          find("#vr-message").innerHTML = note("请选择包含交易日的有效区间。", true);
          return;
        }
        ctx.list = chosen;
        ctx.range = range;
        updateChoices("range", range);
        fieldKey("start").value = dates()[0];
        fieldKey("end").value = dates()[1];
        route({ start: range === "all" ? null : dates()[0], end: range === "all" ? null : dates()[1] });
        if (!chosen.some((r) => r.date === ctx.selected)) ctx.selected = dates()[1];
        showStats();
        choose(ctx.selected);
      }
      function step(k) {
        const i = ctx.list.findIndex((r) => r.date === ctx.selected);
        return k === "prev"
          ? ctx.list[i - 1]
          : k === "next"
            ? ctx.list[i + 1]
            : k === "before"
              ? ctx.list
                  .slice(0, i)
                  .reverse()
                  .find((r) => r.rebalance)
              : k === "after"
                ? ctx.list.slice(i + 1).find((r) => r.rebalance)
                : rows.at(-1);
      }
      function select(i) {
        if (i == null || i < 0 || i >= ctx.list.length) return;
        choose(ctx.list[i].date);
      }
      function jump(value) {
        const j = ctx.list.findIndex((r) => r.date === value);
        if (j >= 0) {
          find("#vr-message").innerHTML = "";
          select(j);
        } else {
          fieldKey("day").value = ctx.selected;
          find("#vr-day-alert").textContent = "该日期不在区间内，或没有开市。已保留原交易日。";
        }
      }
      function formal() {
        if (
          ctx.selected !== D.date ||
          arm !== A.arm ||
          A.plan?.signal_date !== D.date ||
          A.plan.owner_package_id !== A.package_id
        )
          return "";
        const plan = A.plan,
          items = plan.items || [];
        return `<section class="vr-sealed"><details><summary>正式模拟计划 · ${text(plan.rebalance_due ? "调仓日" : "非调仓日")}　${text(A.protected ? "保护中" : plan.status === "hold" ? "持有" : plan.status === "ready" ? "已封存" : "查看计划")}　${pill("原计划只读")}</summary>
      <p>${text(plan.message)}　信号 ${text(plan.signal_date)}　下次调仓 ${text(plan.next_rebalance_date)}　预计执行 ${text(plan.next_execution_date)}</p>
      ${table(
        ["证券", "正式动作", "现有权重", "目标权重", "股数变化", "说明"],
        items.map((x) => [
          stockLink(x.stock, x.name, ctx.selected),
          text(x.action),
          pct(x.weight),
          pct(x.target_weight),
          digits(x.delta_shares),
          text(x.reason),
        ]),
      )}</details></section>`;
      }
      function choose(date) {
        const i = ctx.list.findIndex((r) => r.date === date);
        if (i < 0) return;
        const r = ctx.list[i],
          token = ++epoch;
        host.dataset.day = ctx.selected = date;
        find("#vr-day-alert").textContent = "";
        fieldKey("day").value = date;
        for (const k of ["prev", "next", "before", "after", "last"])
          clickKey(k).disabled = !step(k) || (k === "last" && date === last);
        find("#vr-range").value = i;
        cursor(i);
        if (!canBook(date)) ctx.book = "replay";
        if (token > 1) route({ day: date, arm, cost, book: ctx.book === "account" ? "account" : null });
        find("#vr-when").textContent = date;
        find("#vr-brief").textContent = r.scored
          ? digits(r.scored) + " 只有效评分 · " + (r.rebalance ? "调仓信号日" : "非调仓日")
          : r.exposure > 0
            ? "暂无评分 · 保留持仓"
            : "暂无评分 · 持有现金";
        find("#vr-books").innerHTML = canBook(date)
          ? `<div class="bar">${choices("book", { replay: "独立回放持仓", account: "用当前持仓试算" }, ctx.book)}<small>仅调整当日持仓比较和调仓建议，曲线与正式计划保持原口径。</small></div>`
          : "";
        find("#vr-formal").innerHTML = formal();
        ctx.pick = ctx.results = ctx.bySymbol = null;
        ctx.page = 0;
        find("#vr-market").innerHTML = "";
        find("#vr-picks").innerHTML = note(`正在核验 ${date} 的评分和目标组合…`);
        showJournal();
        clearTimeout(timer);
        timer = setTimeout(async () => {
          try {
            const pick = await request("recap-day", { recap: q.recap, cost, day: date, book: ctx.book });
            if (dead || epoch !== token) return;
            if (
              pick.day !== date ||
              pick.book !== ctx.book ||
              pick.recap !== q.recap ||
              pick.arm !== arm ||
              pick.run_id !== q.run_id ||
              pick.cost !== cost ||
              !Array.isArray(pick.stocks)
            )
              throw Error("选股日期与回放不一致。");
            ctx.pick = pick;
            ctx.bySymbol = new Map(pick.stocks.map((s) => [s.stock, s]));
            const w = pick.weights || {};
            const head = Object.entries(experts)
              .filter(([k]) => has(w[k]))
              .map(
                ([k, name], i) =>
                  `<span class="vr-key" style="--key:${inks[i]}">${name} <b>${pct(w[k])}</b></span>`,
              )
              .join("");
            find("#vr-market").innerHTML = card(
              `${date} · ${stages[r.origin] || "市场概览"}`,
              strip([
                ["市场状态", text(r.state)],
                ["风险评分", num(r.risk, 3)],
                ["有效评分", digits(pick.ranked)],
                ["目标持仓", `${digits(pick.target_count)} 只`],
                ["模型目标仓位", pick.ranked ? pct(pick.target_exposure) : "—"],
                ["回放实际仓位", pct(r.exposure)],
              ]) +
                (head ? `<div class="vr-led">平均评分权重 ${head}</div>` : "") +
                (!pick.ranked ? note("本日没有可用评分。保留预热期或缺失状态，不按空组合清仓。", true) : ""),
              pill(r.rebalance ? "回放调仓信号日" : "非调仓日"),
            );
            showPicks();
            if (ctx.journal === "contribution" || (ctx.journal === "outcome" && ctx.results)) showJournal();
          } catch (err) {
            if (!dead && epoch === token)
              find("#vr-picks").innerHTML =
                note(err.message, true) + '<button data-vr-click="retry">重试当日选股</button>';
          } finally {
            if (!dead && epoch === token) goToResults();
          }
        }, 110);
      }
      function showPicks() {
        const p = ctx.pick;
        const counts = Object.fromEntries(
          Object.keys(actionKeys).map((k) => [k, p.stocks.filter((r) => isAction(r, k)).length]),
        );
        counts.blocked = p.stocks.filter((s) => isAction(s, "blocked") || s.warning !== "normal").length;
        const tabs = { ...tools, positions: ctx.book === "account" ? "当前持仓" : "回放持仓" };
        for (const [k, c] of Object.entries(counts)) tabs[k] += ` ${c}`;
        find("#vr-picks").innerHTML = card(
          "每日选股与调仓推演",
          `<p class="vr-sub">按 ${h(ctx.selected)} 收盘后的${ctx.book === "account" ? "正式模拟账户持仓" : "独立回放持仓"}估算。目标仓位受行业、板块和资金约束。未生成委托。</p><small class="vr-caution">买入与加仓仅列警示状态正常的股票。提示风险或警示不明的拟增持标的列入「风险与限制」。目标组合、历史回放及分组验证沿用原模型规则。</small>
      <nav class="vr-tabs">${choices("category", tabs, ctx.category)}</nav>
      <div class="vr-controls vr-filter">
      <input type="search" placeholder="股票代码、名称或行业" aria-label="查找回放股票" value="${h(ctx.search)}" id="vr-search">
      ${opt("filter", { ...rankFilters, held: ctx.book === "account" ? "当前已持有" : "回放已持有" }, ctx.filter, "筛选选股条件")}
      ${opt("sort", { rank: "综合评分优先", rank_5: "5 日排名提升", score_change: "评分涨幅优先", weight: "持仓权重优先" }, ctx.sort, "选股排序")}
      ${opt("limit", { 10: "前 10", 20: "前 20", 50: "前 50", 100: "前 100", 200: "前 200", 0: "全部" }, ctx.limit, "显示上限")}
      <button data-vr-click="reset">重置</button></div>
      <div id="vr-list"></div><small>等级以全池排名比例划分，S、A、B、C 分别截至前 1%、5%、10%、30%，其余为 D。排名变化为正表示改善。价格和估算金额单位为元。</small>`,
          pill("若当日调仓 · 仅供研究", true),
        );
        showList();
      }
      function showList() {
        const str = ctx.search.trim().toUpperCase(),
          k = ctx.category;
        const checks = {
          all: () => true,
          up: (s) => s.rank_5 > 0,
          streak: (s) => s.streak >= 3,
          new20: (s) => newRank(s, 20),
          new50: (s) => newRank(s, 50),
          industry: (s) => s.industry_rank === 1,
          consensus: (s) => s.consensus,
          held: (s) => s.shares > 0,
          watch: (s) => watch.includes(s.stock),
          safe: (s) => s.warning === "normal",
        };
        const selected = ctx.pick.stocks.filter((s) => {
          if (
            str &&
            ![s.stock, s.name, s.industry].some((v) =>
              String(v ?? "")
                .toUpperCase()
                .includes(str),
            )
          )
            return false;
          if (!checks[ctx.filter](s)) return false;
          if (k === "rank") return has(s.rank) || !!str;
          if (k === "goal") return s.target_weight > 0;
          if (k === "positions") return s.shares > 0;
          return isAction(s, k) || (k === "blocked" && s.warning !== "normal");
        });
        const sort = ctx.sort;
        if (sort === "rank") selected.sort((a, b) => (a.rank ?? Infinity) - (b.rank ?? Infinity));
        else selected.sort((a, b) => (b[sort] ?? -Infinity) - (a[sort] ?? -Infinity));
        const panel = k === "rank" && ctx.limit ? selected.slice(0, ctx.limit) : selected;
        find('[data-vr-select="limit"]').hidden = k !== "rank";
        const start = ctx.page * 50,
          rows = panel.slice(start, start + 50);
        const change = (v) => (!has(v) ? "—" : v > 0 ? "↑ " + digits(v) : v < 0 ? "↓ " + digits(-v) : "0");
        const detail = (s) => `<details class="vr-reason"><summary>详情</summary>
      <p>${text(s.reason)}</p><small>评分 ${num(s.score, 4)} · 变动 ${num(s.score_change, 4)}</small>
      <small>较上日名次 ${change(s.rank_change)}　连升 ${digits(s.streak)} 日</small><small>5 / 10 / 20 日名次变化　${[s.rank_5, s.rank_10, s.rank_20].map(change).join(" / ")}</small><small>同期评分变化　${[s.score_5, s.score_10, s.score_20].map((v) => num(v, 4)).join(" / ")}</small>
      <small>收盘价 ${money(s.price)}　持股 ${digits(s.shares)} ${isAction(s, "blocked") ? "" : `　预计费用 ${money(s.estimated_fee)}　滑点 ${money(s.estimated_slippage)}`}</small>${s.shares ? `<small>建仓日 ${text(s.entry_date)}　持股成本 ${money(s.cost_price)}　持仓盈亏率 ${pct(s.return_pct)}　入选评分 ${num(s.entry_score, 4)}　入选名次 ${digits(s.entry_rank)}</small>` : ""}</details>`;
        const info = (s) =>
          `<span class="vr-${changeClass(s)}">${text(advice(s))}</span>${s.warning !== "normal" ? `<small class="vr-limit">${text(warnings[s.warning] || "待核验")}</small>` : ""}`;
        const page =
          panel.length > 50
            ? `<div class="vr-pager"><small>${start + 1}–${start + rows.length} / ${panel.length}　按页导出</small><button data-vr-click="earlier"${!start ? " disabled" : ""}>上一页</button><button data-vr-click="later"${start + rows.length >= panel.length ? " disabled" : ""}>下一页</button></div>`
            : "";
        const risk = (s) => text(warnings[s.warning] || "待核验");
        const cols =
          k === "rank"
            ? [
                "证券",
                "排名",
                "综合评分",
                "推演动作",
                "5 日排名变化",
                "行业 · 名次",
                "KNN",
                "多模态",
                "RAG",
                "目标权重",
                "依据",
              ]
            : [
                "证券",
                "推演动作",
                "评分 · 排名",
                "现仓 → 目标",
                "股数变化",
                "估计金额",
                "行业",
                "警示",
                "原因",
                "依据",
              ];
        const result = table(
          cols,
          rows.map((s) => {
            const stock = stockLink(s.stock, s.name, ctx.selected);
            return k === "rank"
              ? [
                  stock,
                  digits(s.rank),
                  `<b>${num(s.score, 4)}</b> ${text(s.grade || "")}`,
                  info(s),
                  change(s.rank_5),
                  text(s.industry) + " · " + digits(s.industry_rank),
                  num(s.knn, 4),
                  num(s.multi, 4),
                  num(s.rag, 4),
                  pct(s.target_weight),
                  detail(s),
                ]
              : [
                  stock,
                  info(s),
                  num(s.score, 4) + " · " + digits(s.rank),
                  pct(s.weight) + " → " + pct(s.target_weight),
                  isAction(s, "blocked") ? "—" : digits(s.delta_shares),
                  isAction(s, "blocked") ? "—" : money(s.amount),
                  text(s.industry),
                  risk(s),
                  `<div class="vr-explain">${text(s.reason)}</div>`,
                  detail(s),
                ];
          }),
        );
        find("#vr-list").innerHTML = page + result;
      }
      function attribution() {
        const selected = ctx.selected,
          i = rows.findIndex((r) => r.date === selected);
        const baseline = i > 0 ? rows[i - 1] : null;
        const yesterday = take(baseline?.date, q.positions),
          today = take(selected, q.positions),
          fills = take(selected, q.trades);
        const pnl = new Map();
        const add = (s, v) => pnl.set(s, (pnl.get(s) || 0) + v);
        for (const row of yesterday) add(row.stock, -row.market_value);
        for (const row of today) add(row.stock, row.market_value);
        for (const t of fills)
          add(t.symbol || t.stock, t.cash_flow ?? (t.action === "BUY" ? -1 : 1) * t.price * t.shares - t.fee);
        const delta = rows[i].equity - (baseline?.equity ?? q.initial_cash);
        const rest = delta - sum([...pnl.values()]);
        const actual = [...pnl.entries()]
          .sort((a, b) => b[1] - a[1])
          .map(([s, v]) => [
            stockLink(s, ctx.bySymbol?.get(s)?.name, selected),
            money(v),
            rate(v / (baseline?.equity ?? q.initial_cash)),
          ]);
        if (Math.abs(rest) > 0.005)
          actual.push(["其他账本变动", money(rest), rate(rest / (baseline?.equity ?? q.initial_cash))]);
        return (
          `<p>${selected}　回放盈亏 <b>${money(delta)}</b> 元</p><small>按收盘市值变化加当日净交易现金流计算，已含模拟成本。贡献以期初权益为分母。</small>` +
          table(["证券", "收益贡献 · 元", "收益贡献率"], actual)
        );
      }
      function outcome(r) {
        const n = Number(ctx.horizon),
          matched = (x) => x.horizon === n;
        const items = r.groups.filter(matched),
          stocks = ctx.pick?.stocks || [];
        const points = r.history || [];
        const lines = groups.map((k, i) => {
          let value = 1;
          return {
            ink: inks[i],
            data: points.map((a) => {
              if (!has(a[k])) return null;
              value *= 1 + a[k];
              return value - 1;
            }),
          };
        });
        const historyChart = points.length
          ? `<div class="vr-led">${groups.map((k, i) => `<span class="vr-key" style="--key:${inks[i]}">${k}</span>`).join("")}</div>
      <div class="vr-returns">${graph(lines, (v) => num(v * 100, 1) + "%", { zero: true })}</div>
      <div class="vr-ticks"><span>${text(points[0].date)}</span><span>${text(points.at(-1).date)}</span></div>
      <small>按实现日累计至选定日。逐日更新的分组开盘毛收益复利，不含费用。缺失处断线，当日未计入复利。此处不代表策略成交。</small>`
          : "";
        const signal = stocks.filter(
          (x) => x.target_weight > 0 || isAction(x, "sell") || (x.rank && x.rank <= 20),
        );
        const cumulative = (stock, horizon) => {
          const ret = r.by_stock?.[stock]?.[horizon];
          return has(ret)
            ? rate(ret)
            : r.groups.some((g) => g.horizon === horizon && g.end)
              ? "不可核验"
              : "待验证";
        };
        return `<div class="bar"><h3>${text(ctx.selected)} 收盘选股 · 事后验证</h3>${choices("horizon", { 1: "1日", 5: "5日", 10: "10日", 20: "20日" }, ctx.horizon)}</div>
      <small>${text(r.method || "观察期从次日开盘起算。")}结果只供复盘，不参与当日评分或建议。</small>
      ${table(
        ["分组", "验证截至", "可验证 / 总数", "区间收益", "上涨占比", "超额收益"],
        items.map((x) => [
          text(x.group),
          x.end ? text(x.end) : "待验证",
          `${digits(x.count)} / ${digits(x.total)}`,
          rate(x.return_pct),
          pct(x.win_rate),
          rate(x.excess),
        ]),
      )}
      <small>排名组按可核验样本等权。目标组合按模型权重计算，无法交易的部分保留现金。尚未到期及无法核验时，收益留空。</small>
      <h3>专家表现 · ${n} 日</h3><small>Rank IC 采用全截面有效配对，至少 20 对。上涨占比与超额只看各评分来源的前 20 名。</small>
      ${table(
        ["评分来源", "前20有效数", "Rank IC", "前20上涨占比", "前20超额"],
        r.experts
          .filter(matched)
          .map((x) => [
            text(experts[x.expert] || x.expert),
            digits(x.count),
            num(x.rank_ic, 4),
            pct(x.win_rate),
            rate(x.top20_excess),
          ]),
      )}
      <h3>前 20 名、目标组合与拟减持个股</h3>${table(
        ["证券", "推演动作", "评分", "排名", ...[1, 5, 10, 20].map((t) => t + " 日")],
        signal.map((s) => [
          stockLink(s.stock, s.name, ctx.selected),
          text(advice(s)),
          num(s.score, 4),
          digits(s.rank),
          ...[1, 5, 10, 20].map((n) => cumulative(s.stock, n)),
        ]),
      )}
      ${points.length ? "<h3>分组累计收益</h3>" + historyChart : ""}`;
      }
      async function showJournal() {
        const rev = ++loadKey,
          box = find("#vr-records"),
          k = ctx.journal;
        if (k === "contribution") {
          box.innerHTML = attribution();
          return;
        }
        if (k === "outcome") {
          box.innerHTML = note("正在核验已到期的观察窗口…");
          try {
            const result =
              ctx.results || (await request("recap-outcomes", { recap: q.recap, day: ctx.selected }));
            if (dead || rev !== loadKey) return;
            if (
              result.arm !== arm ||
              result.date !== ctx.selected ||
              result.recap !== q.recap ||
              result.run_id !== q.run_id
            )
              throw Error("效果归属与所选策略或日期不符。");
            ctx.results = result;
            box.innerHTML = outcome(result);
          } catch (e) {
            if (!dead && rev === loadKey) box.innerHTML = note(e.message, true);
          }
          return;
        }
        const curve = [...panel.st.curve].reverse();
        const current = (day) => (day === ctx.selected ? pill("选中") : "");
        if (k === "performance") {
          box.innerHTML = table(
            [
              "交易日",
              "阶段",
              "权益 · 元",
              "基准 · 元",
              "日收益",
              "超额收益",
              "回撤",
              "换手",
              "费用",
              "滑点",
              "成交",
            ],
            curve.map((r) => [
              signalLink(r.date) + " " + current(r.date),
              text(stages[r.origin]),
              money(r.equity),
              money(r.benchmark),
              rate(r.net_return),
              rate(r.excess),
              rate(r.dd),
              pct(r.turnover),
              money(r.fees),
              money(r.slippage ?? r.modeled_slippage_paid),
              `${digits(r.buys)} 买 / ${digits(r.sells)} 卖`,
            ]),
          );
          return;
        }
        if (k === "decisions") {
          box.innerHTML = table(
            ["信号日", "阶段", "有效排名", "权益 · 元", "执行日", "订单", "成交", "未成交"],
            curve
              .filter((r) => r.rebalance)
              .map((r) => {
                const orders = q.orders.filter((v) => day(v.signal_date) === r.date);
                const fills = orders.filter((v) => v.filled_shares > 0);
                return [
                  signalLink(r.date) + " " + current(r.date),
                  text(stages[r.origin]),
                  digits(r.scored),
                  money(r.equity),
                  text(day(orders[0]?.date)),
                  digits(orders.length),
                  digits(fills.length),
                  digits(orders.length - fills.length),
                ];
              }),
          );
          return;
        }
        const all = q.orders.filter(within).reverse();
        const reasons = {
          cash_buffer: "预留现金",
          position_limit: "持仓上限",
          price_limit: "涨跌停限制",
          suspended: "停牌",
        };
        const state = {
          filled: "已成交",
          partial: "部分成交",
          rejected: "拒绝",
          pretrade_rejected: "交易前拦截",
        };
        const items = ctx.dayOnly ? take(ctx.selected, all) : all;
        box.innerHTML =
          `<div class="bar"><small>按执行日显示。信号于前一交易日收盘产生。收盘警示对应信号日，开盘警示对应执行日。</small><label><input type="checkbox" id="vr-day-only"${ctx.dayOnly ? " checked" : ""}> 仅 ${text(ctx.selected)}</label></div>` +
          table(
            [
              "执行日",
              "信号日",
              "证券",
              "方向",
              "目标权重",
              "申请股数",
              "成交股数",
              "成交价",
              "收盘 → 开盘警示",
              "订单状态",
              "限幅依据",
              "前收来源",
              "滑点 · 元",
            ],
            items.map((o) => [
              signalLink(day(o.date)),
              text(day(o.signal_date)),
              stockLink(o.stock, o.name, day(o.date)),
              o.side === "BUY" ? "买入" : "卖出",
              pct(o.target_weight),
              digits(o.requested_shares),
              digits(o.filled_shares),
              num(o.execution_price, 3),
              text(warnings[o.warning_close]) + " → " + text(warnings[o.warning_open]),
              text(state[o.status] || o.status) +
                (o.reason ? " · " + text(reasons[o.reason] || o.reason) : ""),
              text(
                {
                  observed_limit_ratio: "已知限幅",
                  approximate_board_limit: "近似限幅",
                  not_applicable: "不适用",
                }[o.limit_basis] || o.limit_basis,
              ),
              text(
                { provider_preclose: "行情前收", previous_raw_close_proxy: "昨日原价代理" }[
                  o.preclose_source
                ] || o.preclose_source,
              ),
              money(o.modeled_slippage_paid),
            ]),
          );
      }
      function indexAt(event, chart) {
        const box = chart.getBoundingClientRect();
        const fraction = Math.max(0, Math.min(1, (event.clientX - box.left) / box.width));
        return Math.round(fraction * (ctx.list.length - 1));
      }
      function draw(event) {
        const target = event.target.closest("#vr-panels .vr-chart");
        if (target) cursor(indexAt(event, target));
      }
      listen("pointermove", draw);
      listen("pointerout", (e) => {
        const chart = e.target.closest("#vr-panels .vr-chart");
        if (chart && !chart.contains(e.relatedTarget)) cursor();
      });
      listen("input", (e) => {
        if (e.target.id === "vr-search") {
          ctx.search = e.target.value;
          ctx.page = 0;
          route({ stock: ctx.search.trim() });
          showList();
        }
        if (e.target.id === "vr-range") {
          const n = Number(e.target.value);
          cursor(n);
          fieldKey("day").value = ctx.list[n].date;
        }
      });
      listen("change", (e) => {
        const b = e.target,
          key = b.dataset.vrSelect;
        if (key === "arm" || key === "cost") {
          route({ [key]: b.value }, true);
          return;
        }
        if (b.id === "vr-range") {
          select(Number(b.value));
          return;
        }
        if (b.dataset.vrDate === "day") {
          jump(b.value);
          return;
        }
        if (b.id === "vr-day-only") {
          ctx.dayOnly = b.checked;
          showJournal();
          return;
        }
        if (key === "roll") {
          ctx.rolling = Number(b.value);
          route({ roll: b.value });
          showStats();
          return;
        }
        if (["sort", "filter", "limit"].includes(key)) {
          ctx[key] = key === "limit" ? Number(b.value) : b.value;
          ctx.page = 0;
          showList();
        }
      });
      listen("click", (e) => {
        const chart = e.target.closest("#vr-panels .vr-chart");
        if (chart) {
          select(indexAt(e, chart));
          return;
        }
        const b = e.target.closest("button");
        if (!b) return;
        const { vrClick: action, vrChoice: key, vrDay: chosen, vrGo: go } = b.dataset;
        if (go) {
          if (go === "outcome") {
            destination = "journal";
            ctx.journal = go;
            updateChoices("journal", go);
            route({ tab: "outcomes" });
            showJournal();
          } else {
            destination = "picks";
            Object.assign(ctx, { category: go, page: 0, search: "", filter: "all", sort: "rank" });
            route({ tab: go, stock: null });
            if (ctx.pick) showPicks();
          }
          if (ctx.pick || clickKey("retry")) goToResults();
          return;
        }
        if (chosen) {
          jump(chosen);
          find(".vr-step").scrollIntoView({ block: "start" });
          return;
        }
        if (["prev", "next", "before", "after", "last"].includes(action)) {
          const r = step(action);
          if (!r) return;
          if (action === "last" && r.date !== dates()[1]) {
            ctx.selected = r.date;
            navigateRange(first, last, "all");
            return;
          }
          choose(r.date);
          return;
        }
        if (action === "apply") {
          navigateRange(fieldKey("start").value, fieldKey("end").value, "custom");
          return;
        }
        if (action === "reset") {
          Object.assign(ctx, { search: "", limit: 20, filter: "all", sort: "rank", page: 0 });
          route({ stock: null });
          showPicks();
          return;
        }
        if (action === "retry") {
          choose(ctx.selected);
          return;
        }
        if (["earlier", "later"].includes(action)) {
          ctx.page += action === "later" ? 1 : -1;
          showList();
          return;
        }
        if (!key) return;
        if (key === "range") {
          navigateRange(
            b.value === "all" ? first : rows[Math.max(0, rows.length - Number(b.value))].date,
            last,
            b.value,
          );
          return;
        }
        ctx[key] = b.value;
        updateChoices(key, b.value);
        if (key === "book") {
          choose(ctx.selected);
          return;
        }
        if (key === "mode") {
          route({ mode: b.value });
          showStats();
        }
        if (key === "category") {
          ctx.page = 0;
          ctx.search = "";
          ctx.filter = "all";
          ctx.sort = "rank";
          route({ tab: b.value, stock: null });
          showPicks();
        }
        if (key === "journal" || key === "horizon") {
          route({ tab: ctx.journal === "outcome" ? "outcomes" : ctx.category });
          showJournal();
        }
      });
      if (ctx) {
        const outcomes = params.get("tab") === "outcomes";
        if (outcomes) {
          ctx.journal = "outcome";
          updateChoices("journal", "outcome");
        }
        showStats();
        choose(ctx.selected);
      }
      return {
        destroy() {
          dead = true;
          clearTimeout(timer);
          controller.abort();
        },
      };
    }
  }
  return { render };
})();
