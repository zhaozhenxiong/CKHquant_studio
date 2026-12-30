/* Retrospective research only. The workbench installs its shared helpers after this file. */
window.V3History = (() => {
  "use strict";
  const views = { market: "全市场评分", replay: "组合复盘", quality: "行情质量" };
  const size = 50;
  let current,
    version = 0,
    cached;
  const href = (x, patch = {}) =>
    h(
      "#market?" +
        new URLSearchParams({
          tab: "history",
          day: x.day,
          arm: x.arm,
          view: x.view,
          ...patch,
        }),
    );
  const dayLink = (x, day) => `<a href="${href(x, { day })}">${date(day)}</a>`;
  const stock = (x, symbol, day, name) => {
    const q = new URLSearchParams({ stock: symbol, focus: day, arm: x.arm });
    return `<a href="#stock-chart?${h(q)}">${h(name || symbol)}</a>${name ? "<small>" + h(symbol) + "</small>" : ""}`;
  };
  const count = (v) => num(v, 0);
  const warnings = {
    normal: "正常", ST: "ST", "*ST": "*ST", delisting: "退市整理", unknown: "未核实", conflict: "证据冲突",
  };
  const warningName = (value) => Object.hasOwn(warnings, value) ? warnings[value] : warnings.unknown;

  function warning(item, detail = false) {
    if (!item) return detail ? "" : "—";
    const pair = "开盘 " + warningName(item.open) + " · 收盘 " + warningName(item.close);
    const status = pill(pair, item.open !== "normal" || item.close !== "normal");
    const source = [item.source, item.available_at && "研究采用时点 " + item.available_at].filter(Boolean).join(" · ");
    if (!detail) return `<span title="${h(source)}">${status}</span>`;
    const link = /^https?:\/\/[^\s/]+/i.test(item.url || "")
      ? `<a target="_blank" rel="noopener noreferrer" href="${h(item.url)}">查看依据 ↗</a>` : "";
    return `<div class="toolbar"><strong>风险警示</strong>${status}
        <small>${h(source)}</small>${link}<small>依据公告和证券简称事后复原，仅供研究。</small></div>`;
  }

  function evidenceSummary(e) {
    if (!e) return "";
    const totals = e.totals, repairs = e.repairs, counts = e.risk?.counts;
    const dates = [date(e.from), date(e.through)].filter(Boolean).join(" 至 ");
    const information = [];
    if (totals) information.push(
      ["已核验原价 / 应有", count(totals.verified) + " / " + count(totals.expected)],
      ["已解释非交易", count(totals.explained)],
      ["待核验行情", pill(count(totals.missing), totals.missing > 0)],
      ["缺行业 / 缺复权", count(totals.no_industry) + " / " + count(totals.no_factor)],
    );
    if (repairs) information.push(
      ["补核停复牌及退市", count(repairs.status)],
      ["补核行业 / 复权", count(repairs.industry) + " / " + count(repairs.factors)],
    );
    const coverage = information.length ? card(
      "全期行情核验 · 证券日",
      `<small>${dates}${has(e.sessions) ? " · " + count(e.sessions) + " 个交易日" : ""}</small>` + rules(information),
    ) : "";
    const risk = counts ? card(
      "历史风险警示 · 证券日",
      `<small>按历史公告和简称变更复原。开盘时点为研究假设，未核实或冲突单列。</small>` +
        rules(Object.entries(warnings).map(([key, label]) => [label,
          ["unknown", "conflict"].includes(key) && counts[key] > 0 ? pill(count(counts[key]), true) : count(counts[key])])),
      pill("仅供研究", true),
    ) : "";
    return coverage && risk ? grid(coverage, risk) : coverage + risk;
  }

  function evidenceComparison(x) {
    const rows = x.data.evidence?.comparison;
    if (!Array.isArray(rows) || !rows.length) return "";
    const percent = (v) => has(v) ? num(v, 2) + "%" : "—";
    return card(
      "V3-14 · 分阶段研究对照",
      table(
        ["阶段", "研究口径", "净收益", "最大回撤", "订单数", "警示成交", "代理前收成交"],
        rows.map((r) => [h(r.phase), h(r.label), percent(r.return_pct), percent(r.drawdown_pct), count(r.orders),
          has(r.warning_fills) ? count(r.warning_fills) : "—", has(r.proxy_preclose_fills) ? count(r.proxy_preclose_fills) : "—"]),
      ) +
        "<small>V3-14 双倍成本回放。D、E 使用复原状态，其他组未按新证据统计警示成交。代理前收由历史行情推算。各阶段均为事后研究。</small>",
      pill("独立复盘", true),
    );
  }
  const score = (v) => (has(v) ? num(v * 100, 2) : "—");
  const option = (v, label, active) =>
    `<option value="${h(v)}"${active ? " selected" : ""}>${h(label)}</option>`;
  const jump = (x, direction, label) => {
    const day = x.data.days[x.index + direction]?.date;
    return day
      ? `<a class="vh-step" href="${href(x, { day })}">${label}</a>`
      : `<span class="vh-step" aria-disabled="true">${label}</span>`;
  };

  function controls(x) {
    const d = x.data;
    const dayOptions = d.days.map((r) => option(r.date, r.date, r.date === x.day)).join("");
    const arms = Object.entries(armList())
      .map(([id, title]) => option(id, title, id === x.arm))
      .join("");
    return `<div class="vh-controls">
      <div class="vh-date">${jump(x, -1, "前一日")}
        <select aria-label="历史交易日" data-vh="day">${dayOptions}</select>${jump(x, 1, "后一日")}</div>
      <select aria-label="历史策略" data-vh="arm">${arms}</select>
      <small>第 ${x.index + 1} / ${d.sessions} 个交易日</small></div>
      <nav class="vh-nav" aria-label="历史研究视图">${Object.entries(views)
        .map(
          ([view, title]) =>
            `<a href="${href(x, { view })}"${view === x.view ? ' aria-current="page"' : ""}>${title}</a>`,
        )
        .join("")}</nav>`;
  }

  // Keep the hit targets in HTML for touch and keyboard parity with the day picker.
  function plot(x, rows, lines, unit) {
    const width = 840,
      height = 142,
      all = lines.flatMap((l) => l.values).filter(has);
    const hi = Math.max(...all),
      lo = Math.min(...all),
      span = Math.max(hi - lo, 1e-8);
    const step = width / rows.length,
      X = (i) => (i + 0.5) * step,
      Y = (n) => 12 + ((hi - n) / span) * (height - 24);
    const line = (l) => `<polyline fill="none" stroke="var(--${l.color})" stroke-width="2"
      vector-effect="non-scaling-stroke" stroke-linejoin="round" points="${l.values.map((v, i) => X(i) + "," + Y(v)).join(" ")}"/>
      <circle fill="var(--${l.color})" cx="${X(x.index)}" cy="${Y(l.values[x.index])}" r="4"/>`;
    const format = (l, i) => unit(l.values[i]) + (l.suffix || "");
    const tip = (i) => [rows[i].date, ...lines.map((l) => l.name + " " + format(l, i))].join("　");
    const slots = rows
      .map(
        (r, i) => `<a tabindex="-1" aria-label="${h(tip(i))}" title="${h(tip(i))}"
      href="${href(x, { day: r.date })}"${r.date === x.day ? ' aria-current="date"' : ""}></a>`,
      )
      .join("");
    return `<div class="vh-lines">${lines.map((l) => `<span style="--line:var(--${l.color})">${l.name} <b>${format(l, x.index)}</b></span>`).join("")}
      <small>${date(x.day)} · 点图切换交易日</small></div>
      <div class="vh-plot"><div><small>${unit(hi)}</small><small>${unit(lo)}</small></div>
      <div class="vh-track"><svg role="img" aria-label="${h(tip(x.index))}" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none">
       ${[12, height / 2, height - 12].map((y) => `<path stroke="var(--edge)" d="M0 ${y}h${width}"/>`).join("")}
       ${lines.map(line).join("")}</svg><div class="vh-hits">${slots}</div></div></div>
      <div class="legend vh-range"><span>${date(rows[0].date)}</span><span>${date(rows[Math.floor(rows.length / 2)].date)}</span><span>${date(rows.at(-1).date)}</span></div>`;
  }

  function timeline(x) {
    const rows = x.data.days,
      day = rows[x.index];
    return (
      plot(
        x,
        rows,
        [
          { name: "风险分", color: "ochre", values: rows.map((r) => r.risk * 100) },
          {
            name: "原价核验率",
            color: "main",
            values: rows.map((r) => (100 * r.verified) / r.expected),
            suffix: "%",
          },
        ],
        (v) => num(v, 1),
      ) +
      `<div class="vh-state">${pill(day.state)}
        <span>上涨状态 ${pct(day.p_up)}</span><span>下跌状态 ${pct(day.p_down)}</span>
        <span>已核验 ${count(day.verified)} / ${count(day.expected)}</span>
        <span>已解释非交易 ${count(day.explained)}</span>
        ${pill("待核验 " + count(day.missing), day.missing > 0)}</div>`
    );
  }

  function reason(r, arm) {
    if (r.market_status === "suspended") return "停牌";
    if (r.market_status === "delisted") return "已退市";
    if (!r.has_trade_price) return "无核验成交";
    if (!r.adjusted_verified) return "缺复权证据";
    if (!r.industry || r.industry === "unknown") return "缺行业";
    if (r.new_listing) return "上市不足 60 天";
    if (!r.signal_eligible) return "未进入评分";
    if (!r.feature_ready) return "特征窗口不完整";
    if (!has(r[arm])) return "策略弃权";
    return r.history_repaired ? "已补核" : "已核验";
  }

  function stocksTable(x) {
    const text = x.search.toLowerCase().trim();
    const filtered = x.ranked.filter(
      (r) =>
        (!text || [r.stock, r.name, r.industry].some((s) => s?.toLowerCase().includes(text))) &&
        (x.filter === "all" ||
          (x.filter === "scored"
            ? r.rank != null
            : x.filter === "missing"
              ? r.rank == null
              : r.history_repaired)),
    );
    if (!filtered.length) return note("没有匹配的证券。请检查代码或放宽筛选条件。");
    const pages = Math.ceil(filtered.length / size);
    x.page = Math.min(pages - 1, Math.max(0, x.page));
    const rows = x.all ? filtered : filtered.slice(x.page * size, (x.page + 1) * size);
    const showRisk = x.data.stocks.some((r) => r.warning);
    const pager = `<div class="vh-pager"><small>筛选后 ${count(filtered.length)} 只</small>
      ${
        !x.all && pages > 1
          ? `<button data-vh-page="-1" ${x.page ? "" : "disabled"}>上一页</button>
       <span>${x.page + 1} / ${pages}</span>
       <button data-vh-page="1" ${x.page + 1 === pages ? "disabled" : ""}>下一页</button>`
          : ""
      }
      ${pages > 1 ? `<button data-vh-all>${x.all ? "分页显示" : "显示全部"}</button>` : ""}</div>`;
    return (
      pager +
      table(
        ["证券", "排名", x.arm + " 分", "KNN", "多模态", "RAG", "原价收盘", "行业", "依据",
          ...(showRisk ? ["风险警示 · 研究"] : [])],
        rows.map((r) => [
          stock(x, r.stock, x.day, r.name),
          count(r.rank),
          `<b>${score(r[x.arm])}</b>`,
          score(r.knn),
          score(r.multi),
          score(r.rag),
          money(r.trade_close),
          h(r.industry && r.industry !== "unknown" ? r.industry : "—"),
          h(reason(r, x.arm)),
          ...(showRisk ? [warning(r.warning)] : []),
        ]),
      ).replace("导出 CSV", x.all || pages === 1 ? "导出 CSV" : "导出本页 CSV")
    );
  }

  function market(x) {
    const source = x.data.stocks,
      arm = x.arm;
    const available = source.filter((r) => r.signal_eligible && has(r[arm])).length;
    x.ranked = source
      .map((r) => ({ ...r, rank: r.ranks?.[arm] ?? null }))
      .sort((a, b) => (a.rank ?? Infinity) - (b.rank ?? Infinity) || a.stock.localeCompare(b.stock));
    if (x.ranked.some((r, i) => (has(r[arm]) && r.signal_eligible ? r.rank !== i + 1 : r.rank != null)))
      throw Error("历史评分与该日全市场排名不一致，请刷新后重试。");
    return (
      card("市场状态与行情覆盖", timeline(x), pill(x.day)) +
      card(
        "全市场评分 · " + x.day,
        `<div class="vh-tools">
        <input data-vh-search type="search" placeholder="代码、名称或行业" aria-label="筛选证券">
        <select data-vh-filter aria-label="筛选评分">
          <option value="all">全部证券</option><option value="scored">有分数</option>
          <option value="missing">无分数</option><option value="repaired">已补核行情</option>
        </select><small>按百分制展示，排名按原分数降序，同分按代码升序。表头只排序当前显示的记录。</small></div>
        <div id="vh-rows">${stocksTable(x)}</div>`,
        pill(arm + " 有分数 " + count(available) + " / " + count(source.length)),
      )
    );
  }

  function quality(x) {
    const d = x.data,
      rows = d.days,
      day = rows[x.index];
    const total = (k) => rows.reduce((n, r) => n + r[k], 0);
    const missing = total("missing"),
      ok = total("verified");
    return (
      evidenceSummary(d.evidence) +
      card(
        "待核验行情趋势",
        plot(
          x,
          rows,
          [
            { name: "待核验证券", color: "ochre", values: rows.map((r) => r.missing) },
            { name: "已补核证券", color: "main", values: rows.map((r) => r.repaired) },
          ],
          count,
        ),
        pill(date(x.day) + " · " + day.state),
      ) +
      grid(
        card(
          "复盘区间 · 证券日",
          rules([
            ["原价核验", count(ok) + " / " + count(total("expected"))],
            ["其中补核通过", count(total("repaired"))],
            ["已解释非交易", count(total("explained"))],
            ["待核验", pill(count(missing), missing > 0)],
            ["缺复权 / 缺行业", count(total("no_factor")) + " / " + count(total("no_industry"))],
          ]),
        ),
        card(
          "评分时点与覆盖",
          rules([
            ["有分数的证券日 · " + x.arm, count(d.scored[x.arm])],
            ["特征预热", count(d.warmup) + " 个交易日"],
            ["模拟成熟反馈", count(d.simulated_releases) + " 次，标签截至 " + date(d.feedback_through)],
            ["门控拟合截至", date(d.fit_through)],
            ["交接日冻结输入排名复核", d.parity.verified ? "一致" : "待核验"],
          ]),
        ),
      ) +
      evidenceComparison(x) +
      card(
        "逐日核验明细",
        `<small>点击日期查看当日评分。补核已计入核验数，缺复权与缺行业可能重叠。</small>` +
          table(
            [
              "交易日",
              "市场状态",
              "风险分",
              "应有",
              "核验",
              "补核",
              "非交易",
              "待核验",
              "缺复权",
              "缺行业",
              "V3-14 评分",
            ],
            [...rows]
              .reverse()
              .map((r) => [
                `<a href="${href(x, { day: r.date, view: "market" })}">${date(r.date)}</a>`,
                h(r.state),
                score(r.risk),
                count(r.expected),
                count(r.verified),
                count(r.repaired),
                count(r.explained),
                r.missing ? pill(count(r.missing), true) : "0",
                count(r.no_factor),
                count(r.no_industry),
                count(r.scored),
              ]),
          ),
      )
    );
  }

  function comparison(x, r) {
    return card(
      "策略对比 · 同一起点与成本",
      table(
        ["策略", "净收益", "超额", "最大回撤", "夏普", "换手", "费用（元）", "滑点（元）", "成交", "受阻"],
        r.arms.map((a) => [
          `<a href="${href(x, { arm: a.id })}"${x.arm === a.id ? ' aria-current="true"' : ""}>${h(a.id)}　${h(a.label)}</a>`,
          rate(a.net_return),
          rate(a.excess),
          rate(a.drawdown),
          num(a.sharpe),
          pct(a.turnover),
          money(a.fees),
          money(a.slippage),
          count(a.trades),
          count(a.blocked),
        ]),
      ),
      pill("点击策略切换复盘"),
    );
  }

  function transactions(x, d) {
    const positions = d.positions.filter((p) => p.date === x.day),
      day = d.daily[x.index];
    const blocked = d.orders.filter((o) => !o.filled_shares);
    const reasonNames = {
      no_open: "无可核验开盘价",
      position_limit: "持仓数限制",
      price_limit: "开盘涨跌停",
      approximate_price_limit: "触及估算涨跌停",
      suspended: "停牌",
      delisted: "退市",
      no_limit_reference: "缺限价参考",
    };
    const action = (v) => (v === "BUY" ? '<b class="pos">买入</b>' : '<b class="neg">卖出</b>');
    const trades = [...d.trades].reverse();
    const event = d.decision_sessions.some((r) => r.signal_date === x.day);
    return (
      card(
        "当日持仓 · " + x.day,
        `<div class="vh-state">${pill(event ? "调仓信号日" : "非调仓信号日")}<span>权益 ${money(day.equity)}</span>
        <span>现金 ${money(day.cash)}</span><span>日收益 ${rate(day.net_return)}</span><span>成交 ${count(day.fill_count)} 笔</span></div>` +
          (positions.length
            ? table(
                ["证券", "行业", "股数", "估值价", "市值", "权重", "估值日期"],
                positions.map((p) => [
                  stock(x, p.stock, x.day),
                  h(p.industry),
                  count(p.shares),
                  money(p.mark_price),
                  money(p.market_value),
                  pct(p.market_value / day.equity),
                  p.mark_is_stale ? pill(p.mark_date + " 沿用", true) : date(p.mark_date),
                ]),
              )
            : note("本日收盘无持仓。信号在下一交易日开盘按成交条件执行。")),
        `<a href="${href(x, { view: "market" })}">查看当日评分</a>`,
      ) +
      card(
        "区间成交账 · " + x.arm,
        `<small>按成交日倒序。点击信号日或成交日查看对应持仓，点击证券定位到成交日图表。</small>` +
          table(
            ["成交日", "证券", "方向", "股数", "开盘原价", "成交价", "费用", "滑点", "信号日"],
            trades.map((t) => [
              dayLink(x, t.date),
              stock(x, t.symbol, t.date),
              action(t.action),
              count(t.shares),
              money(t.open),
              num(t.price, 4),
              money(t.fee),
              money(t.modeled_slippage_paid),
              dayLink(x, t.signal_date),
            ]),
          ),
      ) +
      (blocked.length
        ? card(
            "未成交订单",
            table(
              ["日期", "证券", "方向", "原因", "信号日"],
              blocked.map((o) => [
                dayLink(x, o.date),
                stock(x, o.stock, o.date),
                action(o.side),
                h(reasonNames[o.reason] || o.reason),
                dayLink(x, o.signal_date),
              ]),
            ),
          )
        : "")
    );
  }

  async function replay(x) {
    const r = x.data.replay;
    if (!r) return note("这个历史版本还没有独立回放账本。可先查看逐日评分和行情核验。", true);
    if (
      r.source_history !== x.data.run_id ||
      !r.research_only ||
      r.publication_allowed ||
      r.forward ||
      r.on_time
    )
      throw Error("回放与本次历史版本不一致，请刷新后重试。");
    const query = new URLSearchParams({ run: D.run_id, history: x.data.run_id, arm: x.arm });
    const key = r.run_id + "?" + query;
    const d = cached?.key === key ? cached.data : await api("/api/v3/history-replay?" + query);
    if (
      d.run_id !== r.run_id ||
      d.source_history !== r.source_history ||
      d.arm !== x.arm ||
      !d.research_only ||
      d.on_time ||
      d.forward ||
      d.publication_allowed ||
      d.daily.length !== x.data.days.length ||
      d.daily.some((v, i) => v.date !== x.data.days[i].date)
    )
      throw Error("成交账与历史评分的策略或交易日不匹配，请刷新后重试。");
    cached = { key, data: d };
    const m = d.metrics;
    return (
      card(
        x.arm + " · " + m.label,
        metrics([
          ["区间净收益", rate(m.net_return), "双倍成本后"],
          ["基准收益", rate(r.benchmark_return), "同期收盘基准"],
          ["区间超额", rate(m.excess), "净收益减基准收益"],
          ["最大回撤", rate(m.drawdown), count(m.trades) + " 笔成交"],
        ]) +
          plot(
            x,
            d.daily,
            [
              { name: "策略权益（万元）", color: "main", values: d.daily.map((t) => t.equity / 1e4) },
              { name: "基准权益（万元）", color: "blue", values: d.daily.map((t) => t.benchmark / 1e4) },
            ],
            (v) => num(v, 2),
          ) +
          `<small>初始 ${num(r.initial_cash / 1e4, 0)} 万元，每 ${r.period} 个交易日调仓，最多 ${r.portfolio.top_n} 只。收盘生成信号，下一交易日开盘模拟执行。缺少历史风险警示证据时沿用板块涨跌幅近似规则。</small>`,
        pill("独立回放 · 双倍成本", true),
      ) +
      comparison(x, r) +
      (x.arm === "V3-14" ? evidenceComparison(x) : "") +
      transactions(x, d)
    );
  }

  async function open() {
    const ticket = ++version,
      p = params(),
      arm = armValue("V3-14"),
      run = D.run_id;
    const view = Object.hasOwn(views, p.get("view")) ? p.get("view") : "market";
    const requested = p.get("day");
    const read = (args) => api("/api/v3/history-scores?" + new URLSearchParams({ run, ...args }));
    let data = await read(requested && view === "market" ? { day: requested } : {});
    if (!data.available) return note("尚无经过核验的历史研究版本。生产日结不受影响。");
    const day = requested || data.end;
    if (view === "market" && !data.stocks) data = await read({ day, history: data.run_id });
    const index = data.days.findIndex((v) => v.date === day);
    if (
      index < 0 ||
      data.on_time ||
      !data.research_only ||
      data.publication_allowed ||
      (view === "market" && data.day !== day)
    )
      throw Error("请选择历史研究区间内的有效交易日。");
    const x = { data, day, index, arm, view, search: "", filter: "all", page: 0, all: false };
    const content = view === "market" ? market(x) : view === "quality" ? quality(x) : await replay(x);
    if (ticket === version) current = x;
    const gaps = data.days.reduce((n, r) => n + r.missing, 0);
    return `<div id="vh" class="stack" data-day="${h(x.day)}" data-arm="${h(x.arm)}">
      <section><div class="cap"><h2>历史研究　${date(data.start)} 至 ${date(data.end)}</h2>
        ${pill("事后复算 · 只读", true)}</div>
        <p class="muted">冻结模型按日补算，模拟反馈仅使用此前已成熟的标签。本区间不计入模拟账户、前向观察或策略晋级。${
          gaps ? `仍有 ${count(gaps)} 个证券日缺报价，相关证券当日不成交，已有持仓沿用最近核验价。` : ""
        }</p>${controls(x)}</section>
      ${content}
      <section><details><summary>数据与回放版本</summary>${rules([
        ["历史数据", h(data.run_id)],
        ["原生模型", h(data.native_run)],
        ["历史回放", h(data.replay?.run_id || "暂无")],
        [
          "独立复算时间",
          h(new Date(data.calculated_at).toLocaleString("zh-CN", { timeZone: "Asia/Shanghai" })) +
            " 上海时间",
        ],
      ])}</details></section></div>`;
  }

  function refreshRows() {
    const host = document.querySelector("#vh-rows");
    if (host && current) host.innerHTML = stocksTable(current);
  }

  document.addEventListener("change", (e) => {
    if (!current || !e.target.closest("#vh")) return;
    const key = e.target.dataset.vh;
    if (key === "day" || key === "arm")
      location.hash =
        "#market?" +
        new URLSearchParams({
          tab: "history",
          day: current.day,
          arm: current.arm,
          view: current.view,
          [key]: e.target.value,
        });
    if (e.target.matches("[data-vh-filter]")) {
      current.filter = e.target.value;
      current.page = 0;
      refreshRows();
    }
  });
  document.addEventListener("input", (e) => {
    if (current && e.target.matches("#vh [data-vh-search]")) {
      current.search = e.target.value;
      current.page = 0;
      current.all = false;
      refreshRows();
    }
  });
  document.addEventListener("click", (e) => {
    const button = e.target.closest("#vh [data-vh-page],#vh [data-vh-all]");
    if (!button || !current) return;
    if (button.hasAttribute("data-vh-all")) current.all = !current.all;
    else current.page += Number(button.dataset.vhPage);
    refreshRows();
  });
  return { open, warning };
})();
