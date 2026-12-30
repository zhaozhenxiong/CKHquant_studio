"use strict";
const $ = (s) => document.querySelector(s),
  M = $("#view"),
  ro = !!$("meta[name=khquant-read-only]");
const release = $("meta[name=khquant-release]").content,
  watchKey = "khquant.observations.v1";
const params = () => new URLSearchParams(location.hash.split("?")[1]);
const h = (x) =>
  String(x ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const has = (x) => x !== null && x !== undefined && Number.isFinite(Number(x));
const num = (x, d = 2) =>
  has(x) ? Number(x).toLocaleString("zh-CN", { minimumFractionDigits: d, maximumFractionDigits: d }) : "—";
const money = (x) => num(x),
  pct = (x) => (has(x) ? num(x * 100) + "%" : "—"),
  rate = (x) => `<span class="${x > 0 ? "pos" : x < 0 ? "neg" : ""}">${pct(x)}</span>`;
const short = (s) => h(s?.slice(0, 12)),
  date = (s) => h(s?.slice(0, 10)),
  on = (x) => (x ? "已开启" : "已关闭");
const F = {
  knn: "KNN 近邻",
  multi: "多模态",
  rag: "RAG 案例",
  trend: "趋势",
  momentum: "动量",
  breakout: "突破",
  reversal: "反转",
  volume: "量价",
  industry: "行业",
  defense: "防御",
  liquidity: "流动性",
};
let D,
  A,
  S,
  N,
  rows,
  watch = [],
  seq = 0,
  toastTimer;
try {
  watch = JSON.parse(localStorage.getItem(watchKey) || "[]").filter((s) => /^\d{6}\.(SZ|SH|BJ)$/.test(s));
  document.documentElement.classList.toggle("dark", localStorage.getItem("khquant.v3.dark") === "true");
} catch {
  watch = [];
}
function toast(text) {
  const el = $("#toast");
  el.textContent = text;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), 4500);
}
async function api(path, body) {
  const r = await fetch(
    path,
    body === undefined
      ? { cache: "no-store" }
      : {
          method: "POST",
          headers: { "X-KHQuant-Release": release, "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  if (r.headers.get("X-KHQuant-Release") !== release) throw Error("发布版本已更新，请重新载入。");
  const data = await r.json();
  if (!r.ok) throw Error(data.message || "请求失败");
  return data;
}
const pill = (s, w = false) => `<span class="pill ${w ? "warn" : ""}">${h(s)}</span>`;
const note = (s, w = false) => `<div class="note ${w ? "warn" : ""}">${h(s)}</div>`;
const card = (title, body, aside = "") =>
  `<section><div class="cap"><h2>${h(title)}</h2>${aside}</div>${body}</section>`;
const metrics = (items) =>
  `<div class="metrics">${items.map(([a, b, c]) => `<div class="metric"><small>${h(a)}</small><strong>${b}</strong><small>${c || ""}</small></div>`).join("")}</div>`;
const grid = (left, right, cls = "grid2") => `<div class="${cls}">${left}${right}</div>`;
const rules = (items) =>
  items.map(([a, b]) => `<div class="rule"><span>${a}</span><b>${b}</b></div>`).join("");
const meters = (items, scale = 1) =>
  items
    .map(
      ([a, b]) =>
        `<div class="weight"><span>${h(a)}</span><div class="track"><i style="width:${Math.max(0, Math.min(100, (b * 100) / scale))}%"></i></div><b>${scale === 1 ? pct(b) : num(b, 1)}</b></div>`,
    )
    .join("");
const tabs = (p, map, sel) =>
  `<nav class="tabs">${Object.entries(map)
    .map(([x, name]) => `<a href="#${p}?tab=${x}" class="${sel === x ? "active" : ""}">${name}</a>`)
    .join("")}</nav>`;
const opt = (name, items, value) =>
  `<select aria-label="${h(name)}" data-p="${name}">${Object.entries(items)
    .map(([id, v]) => `<option value="${h(id)}" ${id === String(value) ? "selected" : ""}>${h(v)}</option>`)
    .join("")}</select>`;
const armList = () => Object.fromEntries(Object.entries(N.labels).map(([k, v]) => [k, k + " · " + v]));
const armValue = (def = "V3-10") => {
  const v = params().get("arm") || def;
  if (!Object.hasOwn(N.labels, v)) throw Error("所选研究版本不在本次评分中。");
  return v;
};
const watchButton = (s) =>
  `<button data-watch="${h(s)}">${watch.includes(s) ? "取消自选" : "＋ 自选"}</button>`;
const stockLink = (s, n) =>
  `<a href="#stock-chart?stock=${encodeURIComponent(s)}">${h(n || s)}</a>${n && n !== s ? `<small>${h(s)}</small>` : ""}`;
const btn = (label, action, disabled = false) =>
  `<button data-action="${action}" ${ro || disabled ? "disabled" : ""}>${h(label)}</button>`;
function table(head, body) {
  if (!body.length) return '<div class="muted">暂无记录</div>';
  return `<div class="tbl-actions"><small>共 ${body.length} 条</small><button data-csv>导出 CSV ↓</button></div><div class="tbl"><table><thead><tr>${head.map((x, i) => `<th data-col="${i}" title="点击排序">${h(x)}</th>`).join("")}</tr></thead><tbody>${body.map((r) => `<tr>${r.map((x) => `<td>${x ?? "—"}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
function curve(a) {
  if (a.length < 2) return note("从交接日开始独立累计，尚无后续日结。");
  const w = 760,
    hh = 225,
    list = a.flatMap((r) => [r.equity, r.benchmark]).filter(has),
    min = Math.min(...list),
    max = Math.max(...list),
    x = (i) => 70 + (i * 676) / (a.length - 1),
    y = (v) => 18 + ((max - v) * 180) / Math.max(1, max - min);
  const line = (k, c) =>
    `<polyline fill="none" stroke="${c}" stroke-linejoin="round" stroke-width="2.5" points="${a.map((r, i) => (has(r[k]) ? x(i) + "," + y(r[k]) : "")).join(" ")}"/>`;
  return `<div class="legend"><b>━ 模拟权益</b><span>━ 基准权益</span><span>单位 &nbsp;万元</span></div><svg class="chart" role="img" aria-label="模拟权益与基准" viewBox="0 0 ${w} ${hh}">${[0, 0.25, 0.5, 0.75, 1].map((f) => `<path stroke="var(--edge)" d="M70 ${18 + 180 * f}h676"/><text x="60" y="${23 + 180 * f}" text-anchor="end">${num((max - f * (max - min)) / 1e4, 1)}</text>`).join("")}${line("benchmark", "var(--blue)")}${line("equity", "var(--main)")}</svg><div class="legend"><span>${date(a[0].date)}</span><span>${date(a.at(-1).date)}</span></div>`;
}
const manual = (a) => a.evidence_level === "manual_simulation";
const strategyName = (a) => [a.arm, N.labels[a.arm]].filter(Boolean).join(" · ");
function manualNotice(a) {
  if (!manual(a)) return "";
  return note(
    `${a.arm} 已手动接入模拟账户。此次接入不代表通过自动接管验证。只使用 ${a.effective_after} 之后（不含当日）按时封存并通过核验的新收盘信号，沿用原调仓节奏，在下一交易日开盘模拟执行。接入前收益不计入该策略业绩。`,
    true,
  );
}
function holdings(a) {
  const scored = !!a.arm && !a.protected;
  const columns = scored ? [a.arm + " 评分", "排名"] : [];
  const marks = (x) => {
    if (!scored) return [];
    if (x.score_package_id && x.score_package_id !== a.package_id) return ["—", "—"];
    return [num(x.score, 4), num(x.rank, 0)];
  };
  return table(
    ["证券", "行业", ...columns, "持股", "成本", "估值", "市值", "权重", "浮动收益", "持有天数", "状态"],
    a.positions.map((x) => [
      stockLink(x.stock, x.name),
      h(x.industry),
      ...marks(x),
      num(x.shares, 0),
      num(x.cost_price, 3),
      money(x.mark_price),
      money(x.market_value),
      pct(x.weight),
      rate(x.return_pct),
      x.holding_days,
      h(x.status),
    ]),
  );
}
function trades(a) {
  return table(
    ["日期", "证券", "方向", "成交价", "股数", "费用", "信号日"],
    a
      .slice()
      .reverse()
      .map((x) => [
        date(x.date),
        stockLink(x.symbol || x.stock, x.name),
        h({ buy: "买入", sell: "卖出", BUY: "买入", SELL: "卖出" }[x.action] || x.action),
        num(x.price, 3),
        num(x.shares, 0),
        money(x.fee),
        date(x.signal_date),
      ]),
  );
}
function sinceAppointment(a) {
  const start = a.effective_after || D.start.date;
  const part = a.history.filter((x) => x.date >= start);
  if (part.length < 2 || part[0].date !== start) return {start, gain:"待累计", drawdown:"待累计"};
  const end = part.at(-1).equity;
  return {start, gain:rate(end / part[0].equity - 1), drawdown:rate(end / Math.max(...part.map(x=>x.equity)) - 1)};
}
function accountStats(a) {
  const p = sinceAppointment(a);
  return metrics([
    ["当前模拟权益 · 元", money(a.equity), "现金 " + money(a.cash)],
    ["持仓数量", a.positions.length + " 只", "仓位 " + pct(a.market_value / a.equity)],
    ["接入后当前回撤", p.drawdown, "按日结权益计算"],
    ["接入后账户收益", p.gain, "自 " + date(p.start) + " 收盘起"],
  ]);
}
async function researchSummary(arm = A.arm || "V3-14") {
  try {
    const q = await api("/api/v3/recap?" + new URLSearchParams({run:D.run_id,arm,cost:"double",brief:"1"}));
    if (q.status !== "completed") return {message:q.message};
    if (q.run_id !== D.run_id || q.arm !== arm || q.daily.at(-1)?.date !== D.date)
      throw Error("复盘日期或策略已变化，请刷新。");
    return q;
  } catch (e) {
    return {message:e.message};
  }
}
function researchStats(q) {
  if (!q.metrics) return note(q.message || "等待独立回放", true);
  const m = q.metrics;
  return metrics([
    ["回放权益 · 元", money(m.ending_equity), "起始 " + money(q.initial_cash)],
    ["策略收益", rate(m.net_return), "沪深 300 " + pct(q.daily.at(-1).benchmark / q.initial_cash - 1)],
    ["累计超额", num(m.excess * 100) + " 个百分点", "双倍成本"],
    ["最大回撤", rate(m.drawdown), q.daily.length + " 个交易日"],
  ]);
}
function decision() {
  const best = D.research_best;
  return card(
    "模拟账户执行状态",
    rules([
      ["执行策略", A.arm ? h(strategyName(A)) : "保护模式"],
      ["生产版本", h(A.label)],
      ...(manual(A) ? [["手动接入时间", h(A.appointed_at.slice(0, 19).replace("T", " ")) + " 上海时间"]] : []),
      ["研究最优", best?.candidate && !best.protected ? h(best.candidate) : "暂无合格候选"],
      ["自动接管", on(D.settings.promotion)],
      ["下一待结算日", date(D.next_day)],
      ...(A.arm ? [["下次调仓日", date(A.plan.next_rebalance_date) || "待日历确认"]] : []),
      ["交易预案", h(A.plan.message)],
    ]) + manualNotice(A),
    '<a href="#expert">版本管理 →</a>',
  );
}
async function daily() {
  const q = await researchSummary();
  const leaders = q.leaders?.length
    ? '<div class="bar"><b>收盘综合评分前五</b><a href="#recap?tab=rank">查看全榜与限制 →</a></div>' +
      rules(q.leaders.map(s => [
        num(s.rank, 0) + "　" + stockLink(s.stock, s.name),
        num(s.score, 4) + "　" + (!has(s.rank_change) ? "—" : s.rank_change === 0 ? "持平" :
          (s.rank_change > 0 ? "↑ " : "↓ ") + num(Math.abs(s.rank_change), 0) + " 名")
      ])) + "<small>按有效评分排序。买卖试算另核对持仓、资金与风险警示。</small>"
    : "";
  return (
    researchStats(q) +
    grid(
      card(
        (q.arm || A.arm || "V3-14") + " · 独立回放与沪深 300",
        (q.daily ? curve(q.daily) : "") +
          "<small>含开发、验证与历史补算，仅供研究。模拟账户执行情况单独列示。</small>" + leaders,
        '<a href="#recap">逐日复盘与选股 →</a>',
      ),
      decision(),
      "cols",
    ) +
    accountStats(A) +
    grid(
      weights(),
      card(
        "当前持仓 · 权重前五",
        meters(
          A.positions
            .slice()
            .sort((a, b) => b.weight - a.weight)
            .slice(0, 5)
            .map((r) => [r.name || r.stock, r.weight]),
        ),
        '<a href="#portfolio">全部持仓 →</a>',
      ),
    )
  );
}
function portfolio() {
  return (
    accountStats(A) +
    manualNotice(A) +
    note(A.plan.message) +
    (A.arm && !A.protected ? '<section class="toolbar"><b>按当前持仓试算</b><a href="#recap?book=account&tab=buy">建议买入与加仓 →</a><a href="#recap?book=account&tab=sell">建议减仓与卖出 →</a><small>仅作收盘对比，实际预案见下方。</small></section>' : "") +
    card("连续持仓", holdings(A), pill(A.arm ? strategyName(A) : A.label)) +
    card(
      "下一交易日预案",
      table(
        ["证券", "方向", "目标权重", "变动股数", "原因"],
        (A.plan.items || []).map((x) => [
          stockLink(x.stock, x.name),
          h(x.action || x.side),
          pct(x.target_weight),
          num(x.delta_shares, 0),
          h(x.reason),
        ]),
      ),
      date(D.next_day) + (A.arm ? " · 下次调仓日 " + (date(A.plan.next_rebalance_date) || "待日历确认") : ""),
    )
  );
}
function risk() {
  const industries = {};
  for (const x of A.positions) industries[x.industry] = (industries[x.industry] || 0) + x.weight;
  const limits = S.portfolio;
  return (
    metrics([
      ["接入后当前回撤", sinceAppointment(A).drawdown, "当前模拟账户"],
      [
        "最大单股",
        pct(Math.max(0, ...A.positions.map((x) => x.weight))),
        "目标上限 " + pct(limits.max_weight),
      ],
      [
        "最大行业",
        pct(Math.max(0, ...Object.values(industries))),
        "目标上限 " + pct(limits.max_industry_weight),
      ],
      ["滞留估值", money(A.stranded_value), "不可用作现金"],
    ]) +
    note(
      "约束在生成目标时检查，估值变化可能导致持仓权重漂移。" +
        (A.protected ? "保护期保留原持仓，价格风险仍然存在。" : ""),
      true,
    ) +
    grid(
      card("行业暴露", meters(Object.entries(industries).sort((a, b) => b[1] - a[1]))),
      card(
        "日结风险记录",
        A.risks.map((x) => `<p><b>${h(x.title)}</b>　${h(x.message)}</p>`).join("") ||
          "本次日结未报告额外异常。",
      ),
    ) +
    card("持仓检查", holdings(A))
  );
}
function recap() {
  return window.V3Recap.render({D,A,S,N,params:params(),watch,api,armList:armList(),h,num,pct,money,rate,pill,card,table,metrics,note});
}
const weightArm = () => (A.arm === "V3-14" ? "V3-14" : "V3-10");
const marketWeights = () => (A.arm === "V3-14" ? N.evolved_weights : N.weights);
function weights() {
  const w = marketWeights();
  return card(
    (A.arm === "V3-14" ? "进化评分权重 · " : "动态权重 · ") + weightArm(),
    meters([
      [F.knn, w.knn],
      [F.multi, w.multi],
      [F.rag, w.rag],
      [
        "八因子合计",
        Object.keys(F)
          .slice(3)
          .reduce((v, k) => v + w[k], 0),
      ],
    ]) + "<small>全市场有效样本的平均评分权重。个股权重随可用证据变化，持仓比例另按组合规则计算。</small>",
    '<a href="#adaptive?tab=weights">贡献明细 →</a>',
  );
}
function market() {
  const m = D.market;
  return (
    metrics([
      ["市场状态", h(N.state), "概率最高的状态"],
      ["风险分", num(N.risk * 100, 1), "满分 100"],
      ["评分覆盖", num(N.coverage.live, 0) + " 只", "缺证据 " + N.coverage.unscored + " 只"],
      ["案例覆盖", num(N.coverage.rag_scored, 0) + " 只", "RAG 相似历史"],
    ]) +
    grid(
      card(
        "市场状态概率",
        meters([
          ["上涨", m.p_up],
          ["温和上涨", m.p_mild],
          ["震荡", m.p_range],
          ["剧烈震荡", m.p_choppy],
          ["下跌", m.p_down],
          ["危机", m.p_crisis],
        ]),
      ),
      card(
        "行情特征",
        meters(
          [
            ["趋势", m.trend],
            ["广度", m.breadth],
            ["波动", m.volatility],
            ["流动性", m.liquidity],
            ["轮动", m.rotation],
            ["情绪", m.sentiment],
          ],
          100,
        ),
      ),
    ) +
    weights()
  );
}

function gate() {
  const a = S.profiles.find((x) => x.id === S.selected),
    c = S.profiles.find((x) => x.id === S.control);
  if (!a) return note("本轮研究没有预选候选，当前模拟账户执行安排不变。", true);
  return card(
    "开发预选与独立验证",
    metrics([
      ["事前锁定", a.id, h(a.label)],
      ["双倍成本净收益", rate(a.net_return), c.id + " 对照 " + pct(c.net_return)],
      ["相对对照", rate(a.delta), "配对中位数 " + pct(a.median_delta)],
      ["胜出起点", a.wins + " / " + a.offsets, "至少 9 个起点"],
    ]) +
      note(a.reasons.join(" · ") || "通过开发和验证，等待前向观察。", !a.passed) +
      `<small>验证期 ${S.windows.oos_2.start} 至 ${S.windows.oos_2.end}。开发期先锁定一条策略，验证排名不会反选。</small>`,
    '<a href="#backtest?arm=' + a.id + '">逐笔回放 →</a>',
  );
}
function ranking() {
  return (
    manualNotice(A) +
    gate() +
    card(
      "14 条研究策略 · 验证折",
      table(
        ["策略", "常规收益", "双倍收益", "压力收益", "双倍回撤", "净差", "胜出起点", "夏普", "换手", "结论"],
        S.profiles.map((x) => [
          `<a href="#backtest?arm=${x.id}">${x.id}　${h(x.label)}</a>`,
          rate(x.normal_return),
          rate(x.net_return),
          rate(x.stress_return),
          rate(x.drawdown),
          rate(x.delta),
          x.wins + "/14",
          num(x.sharpe),
          pct(x.turnover),
          x.id === S.control ? "固定对照" : x.id !== S.selected ? "未预选" : x.passed ? "进入观察" : "未通过",
        ]),
      ),
      pill(S.scenarios + " 条路径"),
    ) +
    card(
      "开发折 · 锁定过程",
      table(
        ["策略", "综合分", "双倍收益", "回撤", "胜出起点", "有效性"],
        S.development.map((x) => [
          x.id,
          num(x.score, 4),
          rate(x.net_return),
          rate(x.drawdown),
          x.wins,
          x.valid ? "有效" : "风险拒绝",
        ]),
      ),
    )
  );
}
function lifecycle() {
  return (
    grid(decision(), weights()) +
    accountStats(A) +
    gate() +
    card(
      "日结与版本",
      rules([
        ["V3 日结", h(D.run_id)],
        ["评分运行", h(D.native_run)],
        ["研究复验", h(D.engine_run)],
        ["生产包", h(A.package_id)],
        ["版本记录", '<a href="#expert?tab=history">查看历史 →</a>'],
      ]),
    )
  );
}
function observation() {
  const o = D.observation;
  return (
    rollingView() +
    (manual(A) && !o.arm
      ? note("暂无合格候选进入独立观察。当前模拟账户继续使用手动接入的 " + A.arm + "。")
      : note(D.observation_message)) +
    metrics([
      ["候选", h(o.arm || "暂无"), "生产 " + h(A.arm || "保护")],
      ["独立观察", (o.sessions || 0) + " 天", "至少 60 个交易日"],
      ["完整周期", (o.cycles || 0) + " / 5", "每周期 14 日"],
      ["自动接管", on(D.settings.promotion), "仅 V3 合格候选"],
    ]) +
    card(
      "自动接管条件",
      rules([
        ["开发预选和验证", S.winning_candidate || "未通过"],
        ["真实封存的独立观察", o.passed ? "通过" : "待达标"],
        ["双倍成本净差区间下限", pct(o.interval?.ci95_low)],
        ["风险与交易证据", h(o.reasons?.join(" · ") || "以完整交易账本为准")],
      ]),
    ) +
    card(
      "独立账户对照",
      table(
        ["成本", "候选收益", "对照收益", "净差", "候选回撤", "对照回撤"],
        Object.entries(o.metrics || {}).map(([k, x]) => [
          h(k),
          rate(x.net_return),
          rate(x.control_return),
          rate(x.delta),
          rate(x.drawdown),
          rate(x.control_drawdown),
        ]),
      ),
    ) +
    note(
      "每日收盘后至下个交易日开盘前封存。至少 5 个完整周期，双倍成本配对区间下限高于零，三档成本均不落后，且回撤不扩大。",
    )
  );
}
function factors() {
  return (
    weights() +
    card(
      "专家和因子 · 分项贡献",
      table(
        ["来源", "市场平均权重", "历史能力分", "用途"],
        Object.entries(F).map(([k, label], i) => [
          label,
          pct(marketWeights()[k]),
          num(D.market["skill_" + k]),
          i < 3 ? "专家信号" : "策略因子",
        ]),
      ),
    ) +
    note(
      "历史能力依据已到期的反馈更新，当前反馈截至 " +
        date(D.market.feedback_through) +
        "。缺失证据时该信号可弃权。",
    )
  );
}
const jobState = () =>
  ({
    idle: "空闲",
    starting: "启动中",
    running: "运行中",
    retrying: "等待重试",
    failed: "失败",
    completed: "已完成",
    stalled: "心跳超时",
    interrupted: "中断",
  })[D.queue.state] || h(D.queue.state);
function training() {
  return (
    card(
      "V3 训练与复验",
      rules([
        ["运行状态", jobState()],
        ["最近阶段", h(D.queue.message || D.queue.stage || "等待新的完整行情")],
          ["最近任务产物", h(D.queue.result || "暂无")],
        ["训练包", h(N.training_run)],
        ["模型身份", h(N.model_id)],
        ["策略身份", h(N.policy)],
        ["随机种子", N.seed],
        ["复训频率", "每 5 个交易日（冻结训练期）"],
      ]),
      `<div class="toolbar">${btn("重训并复验", "train")}${btn("重新复验", "study")}</div>`,
    ) +
    card(
      "时间切分与模型输入",
      table(
        ["阶段", "拟合截止边界", "最晚标签", "训练行数", "KNN 邻居", "RAG 检索", "网络轮数"],
        Object.entries(N.fits).map(([k, x]) => [
          k === "oos_1" ? "开发折" : "验证折",
          x.cutoff,
          x.max_label_end,
          num(x.training_rows, 0),
          x.k,
          x.retrieved,
          x.epochs,
        ]),
      ),
    ) +
    note(
      "scikit-learn 近邻、PyTorch 多模态网络与历史案例检索分别评分。训练窗口固定，重新训练用于复现。每个有效收盘更新市况、个股评分和已成熟的在线反馈。",
    )
  );
}
async function historyView() {
  const run = params().get("run");
  if (run) {
    const r = await api(
      run === "anchor" ? "/api/v3/anchor" : "/api/v3/history?run=" + encodeURIComponent(run),
    );
    return (
      note("历史只读 · " + r.run_id) +
      manualNotice(r.production) +
      card("历史持仓 · " + r.date, holdings(r.production), '<a href="#expert?tab=history">返回版本 →</a>')
    );
  }
  const x = await api("/api/v3/history");
  return (
    card(
      "V3 策略事件",
      table(
        ["通道", "修订号", "事件", "策略包", "时间"],
        D.events.map((e) => [
          e.channel === "production" ? "生产" : "研究最优",
          e.revision,
          h(
            {
              v3_protected: "保护接管",
              v3_manual_simulation: "手动接入模拟账户",
              v3_activated: "接管",
              v3_rolled_back: "退回",
              v3_selected: "研究入选",
              v3_no_winner: "未入选",
            }[e.action] || e.action,
          ),
          short(e.package_id),
          h(e.created_at),
        ]),
      ),
      btn("退回上一 V3 版本", "rollback", !D.rollback.allowed),
    ) +
    card(
      "封存日结",
      table(
        ["运行编号", "校验值"],
        x.history.map((r) => [
          `<a href="#expert?tab=history&run=${encodeURIComponent(r.run_id)}">${h(r.run_id)}</a>`,
          short(r.sha256),
        ]),
      ),
      '<a href="#expert?tab=history&run=anchor">交接前快照 →</a>',
    )
  );
}
async function lab(page) {
  const map =
    page === "expert"
      ? {
          lifecycle: "策略总览",
          evolution: "自动进化",
          training: "训练",
          models: "模型",
          factors: "因子",
          evaluation: "评估",
          observations: "独立观察",
          history: "历史版本",
        }
      : {
          market: "市场状态",
          weights: "动态权重",
          stock: "个股评分",
          ranking: "研究排名",
          recipes: "组合策略",
          returns: "收益回放",
          observations: "独立观察",
          history: "历史版本",
        };
  const key = params().get("tab") || Object.keys(map)[0];
  const view = {
    market,
    weights: factors,
    stock: () => stocks(false),
    ranking,
    recipes: allocation,
    returns: replay,
    observations: observation,
    history: historyView,
    lifecycle,
    evolution: () => observation() + gate(),
    training,
    models: () => training() + weights(),
    factors,
    evaluation: ranking,
  };
  if (!Object.hasOwn(map, key)) throw Error("该页签未在 V3 启用。");
  return tabs(page, map, key) + (await view[key]());
}
async function scores() {
  const id = D.run_id;
  if (!rows || rows.run_id !== id) rows = await api("/api/v3/scores?run=" + id);
  return rows.stocks;
}
const search = () =>
  `<form class="toolbar" id="lookup"><input type="search" name="q" aria-label="股票代码或名称" placeholder="输入代码或股票名称" value="${h(params().get("q"))}"><button>查询</button></form>`;
async function stocks(onlyWatch) {
  const a = armValue(A.arm || "V3-10"),
    list = await scores(),
    q = (params().get("q") || "").toUpperCase(),
    page = Math.max(0, parseInt(params().get("page")) || 0);
  const filtered = list
    .filter((r) =>
      q ? (r.stock + (r.name || "")).toUpperCase().includes(q) : !onlyWatch || watch.includes(r.stock),
    )
    .sort((x, y) => (y[a] ?? -1) - (x[a] ?? -1));
  const start = page * 100,
    lines = filtered.slice(start, start + 100);
  const missing = watch.filter((s) => !list.some((r) => r.stock === s));
  return (
    card(
      onlyWatch ? "自选观察" : "全市场评分",
      `<div class="bar">${search()}${opt("arm", armList(), a)}</div>` +
        table(
          ["证券", "行业", "收盘", a + " 评分", "KNN", "多模态", "RAG", "信号资格", "自选"],
          lines.map((x) => [
            stockLink(x.stock, x.name),
            h(x.industry),
            money(x.trade_close),
            num(x[a], 4),
            num(x.knn, 4),
            num(x.multi, 4),
            num(x.rag, 4),
            x.signal_eligible ? "合格" : "受限",
            watchButton(x.stock),
          ]),
        ) +
        `<div class="bar"><small>匹配 ${filtered.length} 只 · 每页最多 100 只 · 仅作研究</small><div class="toolbar"><button data-shift="-1" ${!page ? "disabled" : ""}>上一页</button>${page + 1}<button data-shift="1" ${start + 100 >= filtered.length ? "disabled" : ""}>下一页</button></div></div>`,
      onlyWatch ? '<a href="#adaptive?tab=stock">浏览全市场 →</a>' : pill("V3 研究"),
    ) +
    (onlyWatch && missing.length
      ? note("当前无评分或不在股票池，继续保留自选记录 " + missing.join("、"))
      : "")
  );
}
let activeStock;
async function stockView() {
  if (params().get("q")) return stocks(false);
  const symbol = params().get("stock") || params().get("symbol") || watch[0] || A.positions[0]?.stock;
  if (!symbol) return stocks(false);
  return V3Stock.open(symbol);
}
async function allocation() {
  const a = armValue(A.arm || "V3-11");
  const [o, list, q] = await Promise.all([api("/api/v3/targets?run=" + D.run_id + "&arm=" + a), scores(), researchSummary(a)]);
  const data = new Map(list.map((r) => [r.stock, r]));
  return (
    note("收盘假设目标，仅供组合研究。实际连续账户按已核验的生产策略和交易条件执行。") +
    card(
      "目标组合",
      metrics([
        ["股票数", Object.keys(o.weights).length, "上限 " + S.portfolio.top_n],
        [
          "目标仓位",
          pct(Object.values(o.weights).reduce((a, b) => a + b, 0)),
          "现金缓冲 " + pct(S.portfolio.cash_buffer),
        ],
        ["单股上限", pct(S.portfolio.max_weight), "行业上限 " + pct(S.portfolio.max_industry_weight)],
        [
          "配置方法",
          h({ equal: "等权", risk_parity: "风险平价", min_variance: "最小方差" }[o.sizing] || o.sizing),
          h(o.sizing_status),
        ],
      ]) +
        table(
          ["证券", "行业", "评分", "排名", "目标权重"],
          Object.entries(o.weights)
            .sort((a, b) => b[1] - a[1])
            .map(([s, w]) => [
              stockLink(s, data.get(s)?.name),
              h(data.get(s)?.industry),
              num(o.scores[s], 4),
              o.ranks[s],
              pct(w),
            ]),
        ),
      opt("arm", armList(), a),
    ) +
    card("14 条策略 · 连续独立回放", q.compare ? table(
      ["策略", "收益", "对沪深 300 超额", "最大回撤", "日均换手", "交易费用 · 元", "回放成交"],
      q.compare.map(m=>[
        `<a href="#recap?arm=${h(m.id)}&tab=goal">${h(armList()[m.id])}</a>`, rate(m.net_return),
        num(m.excess*100) + " 个百分点", rate(m.drawdown), pct(m.turnover), money(m.fees), num(m.trades,0)
      ])
    ) + "<small>相同起点、双倍成本。区间含开发与历史补算，点击策略查看每日目标及调仓明细。</small>" : note(q.message,true),
    `<a href="#recap?arm=${h(a)}&tab=goal">查看组合变动 →</a>`)
  );
}

async function replayPath() {
  const p = params(),
    a = armValue(A.arm || S.selected || S.control),
    fold = p.get("fold") || "oos_2",
    cost = p.get("cost") || "double",
    offset = cost === "double" ? p.get("offset") || "0" : "0";
  const data = await api(
    "/api/v3/replay?" + new URLSearchParams({ arm: a, fold, cost, offset, run: D.run_id }),
  );
  const d = data.daily,
    first = d[0],
    last = d.at(-1),
    change = last.equity / first.equity - 1;
  let peak = first.equity,
    dd = 0;
  for (const r of d) {
    peak = Math.max(peak, r.equity);
    dd = Math.min(dd, r.equity / peak - 1);
  }
  const choices = Object.fromEntries(Array.from({ length: 14 }, (_, i) => [i, "起点 +" + i]));
  const form = `<div class="toolbar">${opt("arm", armList(), a)}${opt("fold", { oos_1: "开发折", oos_2: "验证折" }, fold)}${opt("cost", { normal: "常规成本", double: "双倍成本", stress: "三倍压力" }, cost)}${cost === "double" ? opt("offset", choices, offset) : ""}</div>`;
  return (
    form +
    note(
      "封存研究回放 · " +
        a +
        " " +
        N.labels[a] +
        " · 收盘生成信号，次交易日开盘模拟执行。该路径收益独立于连续账户。",
    ) +
    metrics([
      ["期末权益 · 元", money(last.equity), "初始 " + money(first.equity)],
      ["净收益", rate(change), "基准 " + pct(last.benchmark / first.benchmark - 1)],
      ["最大回撤", rate(dd), d.length + " 个交易日"],
      ["总费用", money(d.reduce((v, r) => v + r.fees, 0)), data.trades.length + " 笔成交"],
    ]) +
    card(
      "回测权益",
      curve(d) +
        `<small>佣金 ${pct(first.commission_rate)}　最低 ${money(first.minimum_commission)} 元　滑点 ${pct(first.slippage_rate)}　卖出印花税 ${pct(first.sell_stamp_tax_rate)}　过户费 ${num(first.transfer_fee_rate * 100, 3)}%</small>`,
    ) +
    card(
      "委托与成交差异",
      table(
        ["信号日", "执行日", "证券", "方向", "委托股数", "成交股数", "原因"],
        data.orders
          .filter((x) => x.filled_shares !== x.requested_shares)
          .map((x) => [
            date(x.signal_date),
            date(x.date),
            h(x.stock),
            h(x.side),
            x.requested_shares,
            x.filled_shares,
            h(x.reason),
          ]),
      ),
    ) +
    card("成交账本", trades(data.trades)) +
    card(
      "复验凭据",
      rules([
        ["运行编号", h(data.engine_run)],
        ["策略身份", h(S.strategy_id)],
        ["路径", a + " · " + h(fold) + " · " + h(cost) + " · " + h(offset)],
      ]),
    )
  );
}
async function recapHealth() {
  const q = await researchSummary();
  return card("独立策略复盘", q.metrics ? rules([
    ["已核验范围", date(q.daily[0].date) + " 至 " + date(q.daily.at(-1).date)],
    ["有效评分日", h(q.arm) + " · " + q.daily.filter(r=>r.scored>0).length + " / " + q.daily.length],
    ["警示证据截至", date(q.warning_through)],
    ["研究版本", h(q.recap)],
    ["每日更新", D.settings.research ? "日结后核验，成功后切换" : "研究已暂停"],
  ]) + "<small>历史补算与研究成交均不计入账户和前向观察。警示未核实的股票暂停新增仓位试算。</small>" : note(q.message,true),
    '<a href="#recap">检查逐日结果 →</a>');
}
function continuity() {
  const c = D.continuity;
  if (!c || c.status === "unavailable") return "";
  const label = {verified:"连续",warning:"有行情缺口",failed:"巡检失败",pending:"等待巡检"};
  return card("评分连续性", rules([
    ["历史与日结", h(label[c.status] || "待核查")],
    ...(c.live ? [
      ["验证期后", c.historical + " 日历史补算 · " + c.sealed + " 日封存收盘"],
      ["最近 20 / 250 日覆盖", c.recent20 + " / " + c.recent250 + " 日"],
      ["当日行情", c.live.verified + " 条成交 · " + c.live.explained + " 条非交易 · " + c.live.missing + " 条待核验"],
      ["封存收盘缺复权 / 行业", c.live.no_factor + " / " + c.live.no_industry],
      ...(c.evidence_through ? [["研究副本核验至", h(c.evidence_through)]] : []),
      ...(c.warning_daily ? [["警示材料采集", c.warning_daily.status === "completed"
        ? h(c.warning_daily.as_of) + " · " + h(c.warning_daily.event_count) + " 条线索待复核"
        : pill("材料待核验", true)]] : []),
      ["巡检时间", h(new Date(c.checked_at).toLocaleString("zh-CN", {timeZone:"Asia/Shanghai"}))],
    ] : []),
  ]) + '<small>正式服务每天和每次日结后核对日期、来源及评分。历史补算只用于研究。</small>',
    '<a href="#market?tab=history&view=quality">查看历史数据质量 →</a>');
}
function settingsView() {
  const switches = {
    market: ["行情与成交参考", "开启后恢复来源更新、补采与成交参考核验。"],
    research: ["每日研究", "逐日封存 14 条策略。开发折结束锁定候选，验证折结束后核验 448 条路径。"],
    training: ["自动复训", "每 5 个交易日重建冻结窗口模型，身份不一致时阻断。"],
    promotion: ["自动接管", "只允许完成全部验证和独立观察的 V3 候选接管。"],
  };
  return (
    card(
      "自动任务",
      Object.entries(switches)
        .map(
          ([k, [x, y]]) =>
            `<div class="rule"><div><b>${x}</b><small>${y}</small></div><button data-toggle="${k}" class="${D.settings[k] ? "primary" : ""}" ${ro ? "disabled" : ""}>${on(D.settings[k])}</button></div>`,
        )
        .join(""),
    ) +
    card(
      "本机服务",
      rules([
        ["工作模式", ro ? "只读预览" : "本地模拟"],
        ["发布指纹", h(release)],
        ["运行协议", "V3 专用"],
        ["真实下单", "未连接"],
      ]),
    )
  );
}
async function ops(page) {
  const [x, j] = await Promise.all([api("/api/health/ready"), api("/api/data/status")]),
    r = x.readiness;
  return (
    metrics([
      ["有效日结", D.date, "连续账户"],
      ["原始最新", r.raw_latest_date, "待核验的行情不得用于评分"],
      ["成交参考", j.verified ? "已核验" : !j.market_enabled ? "已暂停" : "等待核验", date(j.target_date)],
      ["研究任务", jobState(), h(D.queue.stage || "独立队列")],
    ]) +
    note(j.message || "", !j.market_enabled) +
    card(
      "收盘流程",
      rules([
        ["行情与核验", on(j.market_enabled)],
        ["当前任务", h(j.active_job?.job_id || "无")],
        ["最近状态", h(j.latest_job?.message || j.status)],
        ["V3 日结", h(D.queue.message || D.queue.stage || "等待下一份核验回执")],
        ["最近确认", h(D.created_at)],
        ["日历目标", date(r.target_date)],
          ["日历覆盖至", date(r.calendar_end)],
      ]),
      `<div class="toolbar">${btn("更新行情", "market", !j.market_enabled)}${btn("仅核验", "verify", !j.market_enabled)}${btn("运行日结", "close", !j.verified || !j.market_enabled)}${btn("重试日结后任务", "resume", !["failed", "interrupted", "retrying"].includes(D.queue.state))}<a href="#settings">调度开关 →</a></div>`,
    ) +
    card(
      "证据与覆盖",
      rules([
        ["已评分证券", N.coverage.live],
        ["缺证据弃权", N.coverage.unscored],
        ["案例覆盖", N.coverage.rag_scored],
        ["收盘时点", N.on_time ? "按时封存" : "事后复算，不记入前向观察"],
        ["最近反馈", date(D.market.feedback_through)],
        ["复验路径", S.scenarios],
        ["服务版本", h(x.revision)],
      ]),
    ) +
    continuity() + (page === "quality" ? gate() : training())
  );
}
function change(values) {
  const p = params();
  for (const [key, value] of Object.entries(values)) {
    if (!value && value !== 0) p.delete(key);
    else p.set(key, value);
  }
  location.hash = location.hash.split("?")[0] + "?" + p;
}
async function render(refresh = false) {
  const rev = ++seq,
    page = location.hash.slice(1).split("?")[0] || "daily";
  const nav = [...document.querySelectorAll("[data-page]")];
  for (const a of nav) a.classList.toggle("active", a.dataset.page === page);
  $("#main-navigation").classList.remove("open");
  $("#menu-toggle").setAttribute("aria-expanded", "false");
  const title = nav.find((a) => a.dataset.page === page)?.textContent || "收盘总览";
  $("#title").textContent = title;
  document.title = title + " · KHQuant V3";
  M.setAttribute("aria-busy", "true");
  activeStock?.destroy();
  activeStock = null;
  if (!refresh) M.innerHTML = note("正在读取已核验的 V3 记录…");
  try {
    if (!D || refresh) {
      const d = await api("/api/v3/state");
      if (rev !== seq) return;
      D = d;
      A = D.production;
      N = D.native;
      S = D.study;
    }
    $("#stamp").textContent =
      "日结 " + D.date + "　·　" + (D.settings.market ? "行情更新开启" : "补采与核验已暂停");
    $("#tag").innerHTML =
      (ro ? pill("只读预览") + " " : "") +
      (manual(A)
        ? pill("V3 手动接入 · " + A.arm + " · 模拟", true)
        : pill(A.protected ? "V3 保护 · 暂停新策略交易" : "V3 生产 · " + A.arm, A.protected));
    const views = {
      daily,
      portfolio,
      risk,
      recap,
      market: async () => {
        const tab=params().get("tab")==="history"?"history":"close";
        return tabs("market",{close:"当日市场",history:"历史评分与复盘"},tab) + (tab==="history"?await V3History.open():market());
      },
      intent: () => intentView(),
      watch: () => stocks(true),
      "stock-chart": stockView,
      allocation,
      backtest: replay,
      adaptive: () => lab(page),
      expert: () => lab(page),
      settings: settingsView,
      data: () => ops(page),
      quality: () => ops(page),
    };
    if (
      params().has("run") &&
      !(page === "intent" || (["adaptive", "expert"].includes(page) && params().get("tab") === "history"))
    )
      throw Error("本入口不支持历史编号，请从历史版本查看。");
    const body = await (Object.hasOwn(views, page) ? views[page] : daily)();
    const evidence = ["quality","settings","data"].includes(page) ? await recapHealth() : "";
    if (rev !== seq) return;
    M.innerHTML = typeof body === "string" ? body : body.html;
    if (evidence) M.insertAdjacentHTML("beforeend", evidence);
    if (page === "settings") M.insertAdjacentHTML("beforeend", continuity());
    if (["market","adaptive","expert","backtest","risk","data","quality","settings"].includes(page))
      M.insertAdjacentHTML("beforeend", '<section class="toolbar"><a href="#recap">当前策略独立回放 →</a><a href="#recap?tab=outcomes">选股效果与专家评分验证 →</a><small>只读研究，不计入账户与前向观察。</small></section>');
    if (body.mount) activeStock = body.mount();
    M.dataset.page = page;
    if (!refresh) window.scrollTo(0, 0);
  } catch (e) {
    if (rev !== seq) return;
    M.innerHTML = note(e.message, true) + '<a href="#daily">返回收盘总览</a>';
    M.dataset.page = "error";
    if (refresh) {
      D = null;
      $("#tag").innerHTML = pill("暂停使用", true);
    }
  } finally {
    if (rev === seq) M.setAttribute("aria-busy", "false");
  }
}
function sortColumn(th) {
  const table = th.closest("table"),
    tb = table.tBodies[0],
    i = Number(th.dataset.col),
    sign = th.dataset.dir === "desc" ? 1 : -1;
  th.dataset.dir = sign === 1 ? "asc" : "desc";
  const pick = (r) => r.cells[i].innerText.replace(/[,％%]/g, "").trim();
  const list = [...tb.rows].sort((a, b) => {
    const x = pick(a),
      y = pick(b);
    return sign * (has(x) && has(y) ? Number(x) - Number(y) : x.localeCompare(y, "zh-CN", { numeric: true }));
  });
  tb.append(...list);
}
function download(button) {
  const t = button.parentElement.nextElementSibling.querySelector("table");
  const csv = [...t.rows]
    .map((r) =>
      [...r.cells]
        .map((c) => {
          const v = c.innerText.replace(/\s+/g, " ").replaceAll('"', '""');
          return '"' + (/^[=+@-]/.test(v) && !/^[-+]\d[\d,.%]*$/.test(v) ? "'" : "") + v + '"';
        })
        .join(","),
    )
    .join("\r\n");
  const el = document.createElement("a");
  el.href = URL.createObjectURL(new Blob(["\ufeff", csv], { type: "text/csv;charset=utf-8" }));
  const historical = button.closest("#vh")?.dataset;
  el.download = historical
    ? `KHQuant-history-${historical.day}-${historical.arm}.csv`
    : "KHQuant-" + D.date + "-" + M.dataset.page + ".csv";
  el.click();
  setTimeout(() => URL.revokeObjectURL(el.href), 500);
}
M.addEventListener("submit", (e) => {
  if (e.target.id === "lookup") {
    e.preventDefault();
    change({ q: e.target.q.value.trim(), page: null, stock: null, symbol: null });
  }
});
M.addEventListener("change", (e) => {
  if (e.target.dataset.p)
    change({
      [e.target.dataset.p]: e.target.value,
      ...(e.target.dataset.p === "cost" ? { offset: null } : {}),
    });
});
M.addEventListener("click", async (e) => {
  const b = e.target.closest("button,th");
  if (!b) return;
  const { watch: s, col, csv, shift, toggle, action } = b.dataset;
  if (col !== undefined) return sortColumn(b);
  if (csv !== undefined) return download(b);
  if (shift) return change({ page: Math.max(0, (Number(params().get("page")) || 0) + Number(shift)) });
  if (s) {
    const next = watch.includes(s) ? watch.filter((v) => v !== s) : [...watch, s];
    try {
      localStorage.setItem(watchKey, JSON.stringify(next));
      watch = next;
      await render(true);
    } catch {
      toast("浏览器未允许存储自选");
    }
    return;
  }
  if (ro || (!toggle && !action)) return;
  b.disabled = true;
  try {
    if (toggle) {
      if (toggle === "market" && !D.settings.market && !confirm("恢复后会继续补采和成交参考核验，确认恢复？"))
        return;
      await api("/api/v3/settings", { [toggle]: !D.settings[toggle] });
    } else if (action === "rollback") {
      if (!D.rollback.allowed || !confirm("确认退回已核验的上一 V3 包？")) return;
      await api("/api/v3/rollback", { target: D.rollback.target_package_id, account_run: D.run_id });
    } else if (["market", "verify"].includes(action)) {
      await api("/api/data/updates", action === "market" ? {} : { resume: true });
    } else await api("/api/v3/run", { action });
    await render(true);
    toast("操作已受理");
  } catch (e) {
    toast(e.message);
  } finally {
    b.disabled = false;
  }
});
$("#refresh").onclick = () => render(true);
$("#theme").onclick = () => {
  const dark = document.documentElement.classList.toggle("dark");
  localStorage.setItem("khquant.v3.dark", String(dark));
};
$("#menu-toggle").onclick = (e) =>
  e.target.setAttribute("aria-expanded", String($("#main-navigation").classList.toggle("open")));
window.addEventListener("hashchange", () => render());
setInterval(() => {
  if (
    !document.hidden &&
    D &&
    ["starting", "running", "retrying"].includes(D.queue.state) &&
    ["expert", "data", "quality"].includes(M.dataset.page) &&
    M.getAttribute("aria-busy") !== "true"
  )
    render(true);
}, 10000);
render();

function rollingView() {
  const r = D.rolling,
    st = {
      idle: "待首个有效收盘",
      development: "开发样本累计",
      validation: "锁定后验证",
      await_release: "等下一有效收盘",
      completed: "验证已结束",
      paused: "暂停取样",
      gap: "缺少连续交易日",
    };
  return card(
    "下一轮市场验证",
    rules([
      ["进度", h(st[r.stage] || r.stage)],
      ["按时封存", (r.sessions || 0) + " / " + (r.required || 297) + " 日"],
      ["开发与验证", "开发 149 日 · 验证 148 日"],
    ]) + note("开发折结束时锁定候选，验证结束后的下一有效收盘才发布结果。事后复算和交接前业绩不计入样本。"),
  );
}
async function replay() {
  if (!location.hash.startsWith("#backtest")) return replayPath();
  const tab = params().get("tab") || "replay";
  return (
    tabs("backtest", { replay: "策略回测", custom: "自定义实验" }, tab) +
    (tab === "custom" ? await labForm() : await replayPath())
  );
}
function labResult(r) {
  if (!r) return "";
  const keys = { normal: "常规", double: "双倍", stress: "三倍" };
  return card(
    "实验验证 · 对照 V3-04",
    metrics([
      ["双倍成本净差", rate(r.delta), date(r.start) + " 至 " + date(r.end)],
      ["配对区间下限", pct(r.ci95_low), "上限 " + pct(r.ci95_high)],
      ["搜索记录", r.trials?.length || "单次", "仅限开发折"],
    ]) +
      table(
        ["成本", "实验收益", "对照收益", "实验回撤", "对照回撤", "实验成交"],
        Object.entries(keys).map(([k, n]) => [
          n,
          rate(r.candidate[k].net_return),
          rate(r.baseline[k].net_return),
          rate(r.candidate[k].drawdown),
          rate(r.baseline[k].drawdown),
          r.candidate[k].trades,
        ]),
      ) +
      note(r.reasons?.join(" · ") || "仅供研究，不进入自动接管。") +
      `<details><summary>查看选中参数和试验明细</summary><pre>${h(JSON.stringify({ selected: r.selected, trials: r.trials }, null, 2))}</pre></details><small>${h(r.run_id)}</small>`,
    pill("研究实验"),
  );
}
async function labForm() {
  const id = params().get("experiment");
  const x = await api("/api/v3/lab" + (id ? "?run=" + encodeURIComponent(id) : ""));
  const d = x.defaults;
  const options = (name, label, values, cur) =>
    `<label>${label}<select name="${name}">${Object.entries(values)
      .map(([k, v]) => `<option value="${h(k)}" ${cur === k ? "selected" : ""}>${h(v)}</option>`)
      .join("")}</select></label>`;
  const field = (name, label, value, low, high, step = 1) =>
    `<label>${h(label)}<input type="number" name="${name}" value="${value}" min="${low}" max="${high}" step="${step}" required></label>`;
  const weights = Object.entries(F)
    .map(([k, v], i) => field("w_" + k, v + " %", [34, 33, 33][i] || 0, 0, 100, 0.01))
    .join("");
  const form = `<form id="lab-form" class="stack">
 <div class="fields">${options("signal", "研究信号", { fixed: "自定义权重", ...armList() }, "fixed")}
 ${options("mode", "方式", { single: "单次实验", search: "有限搜索" }, "single")}
 ${options("sizing", "仓位分配", { equal: "等权", score: "按评分", rank: "按名次", confidence: "按置信度", inverse_vol: "波动率倒数", risk_parity: "风险平价", min_variance: "最小方差" }, "equal")}
 ${options("risk", "风险控制", { none: "固定敞口", market: "市况调节" }, "none")}</div>
 <div id="weights"><h3>评分权重 · 合计 100%</h3><div class="fields">${weights}</div></div>
 <div class="fields">${field("top_n", "持仓数", d.top_n, 3, 50)}${field("period", "调仓周期（日）", d.period, 2, 30)}
 ${field("batches", "调仓批次", 1, 1, 5)}${field("trials", "搜索上限", 4, 2, x.max_trials)}
 ${Object.entries({
   max_weight: "单股上限",
   max_industry_weight: "行业上限",
   max_board_weight: "板块上限",
   cash_buffer: "现金缓冲",
   exposure: "目标敞口",
 })
   .map(([k, n]) => field(k, n + " %", Math.round(d[k] * 100), x.limits[k][0]*100, x.limits[k][1]*100, 0.01))
   .join("")}</div>
 <div class="toolbar"><button class="primary" ${ro || !x.can_run ? "disabled" : ""}>提交独立实验</button><button type="button" id="lab-refresh">刷新状态</button><span class="muted">${h(x.message || x.status)}</span></div></form>`;
  return (
    note("使用 V3 冻结样本和独立账本。调仓批次需整除持仓数和调仓周期，搜索只使用开发期。") +
    card("组合参数", form) +
    labResult(x.result) +
    card(
      "实验记录",
      table(
        ["编号", "验证净差"],
        (x.history || []).map((r) => [
          `<a href="#backtest?tab=custom&experiment=${encodeURIComponent(r.run_id)}">${h(r.run_id)}</a>`,
          rate(r.delta),
        ]),
      ),
    )
  );
}
M.addEventListener("change", (e) => {
  if (e.target.name === "signal" && $("#weights")) {
    $("#weights").hidden = e.target.value !== "fixed";
    $("#lab-form [name=sizing]").value = ({"V3-11":"risk_parity","V3-12":"min_variance"})[e.target.value] || "equal";
  }
});
M.addEventListener("click", (e) => {
  if (e.target.id === "lab-refresh") render(true);
});
M.addEventListener("submit", async (e) => {
  if (e.target.id !== "lab-form") return;
  e.preventDefault();
  if (ro) return;
  const data = { native_run: D.native_run },
    w = {};
  for (const [k, v] of new FormData(e.target)) {
    if (k.startsWith("w_")) w[k.slice(2)] = Number(v) / 100;
    else if (["mode", "signal", "sizing", "risk"].includes(k)) data[k] = v;
    else data[k] = Number(v) / (["period", "top_n", "trials", "batches"].includes(k) ? 1 : 100);
  }
  if (data.signal === "fixed") data.weights = w;
  const b = e.target.querySelector(".primary");
  b.disabled = true;
  try {
    await api("/api/v3/lab", data);
    toast("实验已提交");
    if (params().get("experiment")) change({ experiment: null });
    else await render(true);
  } catch (err) {
    toast(err.message);
  } finally {
    b.disabled = false;
  }
});
