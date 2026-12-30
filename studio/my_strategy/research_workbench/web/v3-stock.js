"use strict";

// Native stock research uses the same signed close as the surrounding workbench.
window.V3Stock = (() => {
  const color = { score: "var(--main)", knn: "#4489bd", multi: "#d49136", rag: "#9379bc" };
  const label = { score: "综合评分", knn: "KNN", multi: "多模态", rag: "RAG" };
  const modes = { normal: "常规成本", double: "双倍成本", stress: "三倍压力" };
  const folds = { oos_1: "开发回测", oos_2: "验证回测", live: "收盘评分", backfill: "历史补算 · 不计前向" };
  const sourceName = (r) =>
    r.fold === "live" && r.on_time === false ? "收盘复算 · 不计前向" : folds[r.fold];
  const side = (action) => (action === "BUY" ? "买入" : action === "SELL" ? "卖出" : h(action));
  const field = (name, items, selected, attr = "") =>
    `<select aria-label="${h(name)}" ${attr}>${Object.entries(items)
      .map(([v, t]) => `<option value="${h(v)}" ${v === String(selected) ? "selected" : ""}>${h(t)}</option>`)
      .join("")}</select>`;
  const signed = (x, d = 4) => (has(x) ? (x > 0 ? "+" : "") + num(x, d) : "—");
  const at = (day) => `<button class="vx-day" data-day="${h(day)}">${h(day)}</button>`;
  const jump = (to, text) => `<button data-jump="${to}">${text} ↑</button>`;
  const rank = (r, k = "rank", size = "pool_size") =>
    has(r?.[k]) ? num(r[k], 0) + "<small> / " + num(r[size], 0) + "</small>" : "—";
  const missing = (r) =>
    r?.history_reason ||
    { not_fitted: "该日尚未完成拟合", ineligible: "当日不具备评分资格", missing: "缺少评分证据" }[
      r?.status
    ] ||
    "该日没有封存评分";
  const zero = (v) => (has(v) ? v : 0);

  function ribbon(x, day) {
    const r = x.rows.get(day),
      b = x.bars.get(day),
      t = x.tech.get(day);
    const cell = (name, value, info) =>
      `<div><small>${h(name)}</small><strong>${value}</strong><small>${info}</small></div>`;
    const delta = (n, unit = "名") =>
      has(n)
        ? n === 0
          ? "较上日持平"
          : (n > 0 ? "上升 " : "下降 ") + num(Math.abs(n), 0) + unit
        : "无相邻排名";
    const rankTip = (value, ties) => (has(value) && ties > 1 ? "同分 " + ties + " 只" : "");
    return (
      cell(
        day || "未选收盘",
        money(b?.close),
        b?.is_closed
          ? "收盘价 · 元"
          : ({ suspended: "停牌 · ", delisted: "退市 · ", not_listed: "未上市 · " }[b?.status] || "") +
              "无核验收盘",
      ) +
      cell(
        x.data.arm + " 评分",
        num(r?.score, 4),
        has(r?.score) ? (r.previous_date ? "较上日 " + signed(r.score_change) : sourceName(r)) : missing(r),
      ) +
      cell("合格池排名", rank(r), rankTip(r?.rank, r?.ties) || delta(r?.rank_change)) +
      cell(
        "行业排名",
        rank(r, "industry_rank", "industry_size"),
        h(r?.industry || "") + " " + delta(r?.industry_rank_change),
      ) +
      cell(
        "技术趋势分",
        num(t?.score, 1),
        has(t?.score) ? "SuperTrend " + (t.direction > 0 ? "上行" : "下行") : "无技术证据",
      ) +
      cell("同股近邻上涨占比", pct(t?.trend_knn_monitor), "历史相似状态 · 5 日")
    );
  }
  function header(x) {
    const d = x.data;
    return `<section class="vx-toolbar">
      <div class="bar">
        <div class="toolbar"><h2>${h(d.name)} <small>${h(d.stock)}</small></h2>${watchButton(d.stock)}
        <form id="vx-search" role="search" autocomplete="off">
          <input type="search" name="q" aria-label="股票代码或名称" placeholder="输入代码或股票名称" maxlength="40" list="vx-list" required>
          <datalist id="vx-list"></datalist><button>查询</button></form>
        </div>
        <div class="toolbar">${field("评分策略", armList(), d.arm, 'data-p="arm"')}
        ${pill(d.arm === d.production_arm ? "当前模拟策略" : "研究对照", d.arm !== d.production_arm)}</div>
      </div>
      <div class="bar vx-range">
        <form class="toolbar" id="vx-window">
          <input name="start" aria-label="开始日期" type="date" min="2024-06-03" max="${d.as_of}" value="${d.start}" required>
          <span>至</span><input name="end" aria-label="结束日期" type="date" min="2024-06-03" max="${d.as_of}" value="${d.end}" required>
          <button>应用区间</button><button type="button" data-range="reset">重置</button>
        </form>
        <nav class="vx-links">${Object.entries({
          history: "评分走势",
          structure: "结构图",
          features: "评分依据",
          cases: "相似案例",
          actions: "交易回放",
        })
          .map(([k, v]) => `<button data-jump="${k}">${v}</button>`)
          .join("")}</nav>
      </div>
      <div class="vx-strip" id="vx-read">${ribbon(x, x.day)}</div>
      <div id="vx-warning"></div>
    </section>`;
  }

  const panels = {
    rank: "排名趋势",
    weight: "动态权重",
    factors: "因子贡献",
    change: "评分动量",
    shift: "名次变化",
  };
  const factorKeys = [
    "trend",
    "momentum",
    "breakout",
    "reversal",
    "volume",
    "industry",
    "defense",
    "liquidity",
  ];
  const factorColors = [
    "#2678bf",
    "#e1932e",
    "#098876",
    "#9065bc",
    "#cc5f79",
    "#469cb9",
    "#8ca82a",
    "#aa745c",
  ];
  const scoreLines = Object.keys(color).map((id) => ({
    id,
    title: label[id],
    stroke: color[id],
    read: (r) => (id === "score" ? r?.score : r?.components?.[id]),
  }));
  const formatScore = (v) => num(v, 4);
  const showRank = (v) => num(v, 0);
  const selectAux = (name, options, value, key) => field(name, options, value, `data-vx-option="${key}"`);
  const ratio = (v, size) => (has(v) && size > 0 ? v / size : null);

  function changes(rows, count, key) {
    // A missing close or a research boundary restarts the lookback.
    let run = 0;
    return rows.map((r, i) => {
      const before = rows[i - 1];
      const linked =
        before &&
        r &&
        before.date === r.previous_date &&
        before.fold === r.fold &&
        has(r[key]) &&
        has(before[key]) &&
        (key !== "industry_rank" || r.industry === before.industry);
      run = linked ? run + 1 : 0;
      if (run < count) return null;
      return key === "score" ? r.score - rows[i - count].score : rows[i - count][key] - r[key];
    });
  }

  function analysis(x) {
    const { panel, scale, threshold, period, chart } = x.options;
    const rows = x.points;
    if (panel === "rank") {
      const relative = scale === "relative";
      const bound = Math.max(2, ...rows.map((r) => r?.pool_size || 0));
      const cut = Number.parseInt(threshold, 10);
      const limits = threshold.endsWith("%") ? (size) => (size * cut) / 100 : () => cut;
      const ref =
        threshold === "off"
          ? null
          : rows.map((r) => {
              const size = r?.pool_size;
              if (!size || !has(r.rank)) return null;
              return relative ? limits(size) / size : limits(size);
            });
      return {
        fields:
          selectAux("排名口径", { relative: "相对排名", raw: "原始名次" }, scale, "scale") +
          selectAux(
            "全池参考线",
            {
              off: "无参考线",
              10: "前 10 名",
              20: "前 20 名",
              50: "前 50 名",
              100: "前 100 名",
              "10%": "前 10%",
              "20%": "前 20%",
            },
            threshold,
            "threshold",
          ),
        series: [
          {
            id: "pool",
            title: "全池排名",
            stroke: "#3183c4",
            read: (r) => (relative ? ratio(r?.rank, r?.pool_size) : r?.rank),
          },
          {
            id: "sector",
            title: "行业排名",
            stroke: "#d78426",
            industry: true,
            read: (r) => (relative ? ratio(r?.industry_rank, r?.industry_size) : r?.industry_rank),
          },
        ],
        reference: ref,
        top: relative ? 0 : 1,
        bottom: relative ? 1 : bound,
        format: relative ? pct : showRank,
        axis: relative ? (v) => Math.round(v * 100) + "%" : showRank,
        note:
          "越靠上越好。" +
          (relative ? "相对排名按名次除以当日合格数量计算。" : "两线共用名次刻度。") +
          (ref ? "虚线为全池参考线。" : ""),
      };
    }
    if (panel === "weight") {
      const stacked = chart === "area";
      return {
        fields: selectAux("权重图形", { line: "折线", area: "堆叠面积" }, chart, "chart"),
        series: [
          ...scoreLines.slice(1).map((s) => ({ ...s, id: "w_" + s.id, read: (r) => r?.weights?.[s.id] })),
          {
            id: "w_factors",
            title: "八因子合计",
            stroke: "var(--main)",
            read: (r) => {
              const values = factorKeys.map((k) => r?.weights?.[k]);
              return values.every(has) ? values.reduce((a, b) => a + b, 0) : null;
            },
          },
        ],
        stacked,
        format: pct,
        axis: (v) => Math.round(v * 100) + "%",
        note: "显示该股评分的有效权重，合计 100%。组合持仓比例另行计算。",
      };
    }
    if (panel === "factors") {
      const series = factorKeys.map((id, i) => ({
        id,
        title: F[id],
        stroke: factorColors[i],
        read: (r) => r?.contributions?.[id],
      }));
      const top = Math.max(0.01, ...series.map((s) => Math.max(...rows.map((r) => s.read(r) ?? 0))));
      return {
        series,
        top,
        axis: (v) => num(v, 3),
        note: "贡献 = 因子评分 × 该股有效权重。此处仅展示八个策略因子，专家贡献见评分依据。",
      };
    }
    const shift = panel === "shift";
    const series = shift
      ? ["rank", "industry_rank"].map((key, i) => ({
          id: "delta_" + key,
          title: i ? "行业提升" : "全池提升",
          stroke: i ? "#d78426" : "#3183c4",
          industry: i === 1,
          values: changes(rows, Number(period), key),
        }))
      : [1, 5, 10, 20].map((count, i) => ({
          id: "delta" + count,
          title: count + " 日",
          stroke: scoreLines[i].stroke,
          values: changes(rows, count, "score"),
        }));
    const bound = Math.max(
      shift ? 2 : 0.01,
      ...series.map((s) => Math.max(...s.values.map((v) => Math.abs(v)))),
    );
    return {
      series,
      top: bound,
      bottom: -bound,
      fields: shift
        ? selectAux(
            "排名变化周期",
            { 1: "近 1 日", 5: "近 5 日", 10: "近 10 日", 20: "近 20 日" },
            period,
            "period",
          )
        : "",
      axis: shift ? showRank : (v) => num(v, 2),
      format: (v) => signed(v, shift ? 0 : 4),
      note: shift
        ? "正数为名次提升。连续改善仅统计所选区间内的相邻交易日。"
        : "当日评分减去对应交易日前的评分。跨阶段、缺失或所选区间不足时留空。",
    };
  }

  function legend(series, stacked = false) {
    return series
      .map((s) => {
        const key = s.id,
          mark = stacked
            ? `<i style="background:${s.stroke}"></i>`
            : `<input type="checkbox" data-series="${key}" style="accent-color:${s.stroke}" checked>`;
        return `<label>${mark}${h(s.title)} <b data-val="${key}"></b></label>`;
      })
      .join("");
  }

  // Both plots share real session coordinates. Each unobserved span breaks the SVG path.
  function plot(x, config, primary = false) {
    const { top = 1, bottom = 0, axis = (v) => num(v), stacked, series, reference } = config;
    const { sessions } = x.data,
      { width, left, span } = x.layout;
    const px = (i) => left + span * (sessions.length === 1 ? 0.5 : i / (sessions.length - 1));
    const py = (v) => 16 + ((top - v) * 134) / (top - bottom);
    const point = (i, v) => px(i).toFixed(2) + " " + py(v).toFixed(2);
    const axes = [0, 0.25, 0.5, 0.75, 1]
      .map((p) => {
        const value = top + p * (bottom - top);
        const y = py(value);
        const strong = value === 0 && bottom < 0;
        return `<path d="M${left} ${y}h${span}" stroke="${strong ? "var(--muted)" : "var(--edge)"}" stroke-dasharray="${strong ? "none" : "4 3"}"/><text x="${left - 7}" y="${y + 4}" text-anchor="end">${axis(value)}</text>`;
      })
      .join("");
    const dates = [...new Set([0, Math.floor((sessions.length - 1) / 2), sessions.length - 1])]
      .map(
        (i) =>
          `<text x="${px(i)}" y="170" text-anchor="${i === 0 ? "start" : i === sessions.length - 1 ? "end" : "middle"}">${h(sessions[i])}</text>`,
      )
      .join("");
    const bands = [];
    let start = 0;
    while (start < sessions.length) {
      const source = x.points[start]?.fold;
      let next = start + 1;
      while (next < sessions.length && x.points[next]?.fold === source) next++;
      const w = px(next - 1) - px(start);
      if (source === "backfill" || !source) {
        bands.push(
          `<rect x="${px(start)}" y="16" width="${w}" height="134" fill="${source ? "#119988" : "var(--wash)"}" opacity="${source ? ".07" : "1"}"/>`,
        );
        if (w > 114)
          bands.push(
            `<text x="${px(start) + w / 2}" y="${source ? 12 : 82}" text-anchor="middle">${source ? "历史补算" : "未封存评分"}</text>`,
          );
      }
      start = next;
    }
    const totals = sessions.map(() => 0);
    let visible = false;
    const lines = (stacked ? series : [...series].reverse())
      .map((s) => {
        let line = "",
          area = "",
          dots = "",
          forward = [],
          reverse = [];
        const flush = () => {
          if (!forward.length) return;
          const path = "M" + forward.join("L");
          line += path;
          if (stacked) area += path + "L" + reverse.reverse().join("L") + "Z";
          if (forward.length === 1) {
            const [xx, yy] = forward[0].split(" ");
            dots += `<circle cx="${xx}" cy="${yy}" r="2.4"/>`;
          }
          forward = [];
          reverse = [];
        };
        x.points.forEach((r, i) => {
          const v = s.values ? s.values[i] : s.read(r);
          const prior = x.points[i - 1];
          if (!has(v) || r?.fold !== prior?.fold || (s.industry && r?.industry !== prior?.industry)) flush();
          if (!has(v)) return;
          if (stacked) {
            if (!series.every((c) => has(c.read(r)))) {
              flush();
              return;
            }
            reverse.push(point(i, totals[i]));
            totals[i] += v;
          }
          forward.push(point(i, stacked ? totals[i] : v));
        });
        flush();
        if (!line) return "";
        visible = true;
        const width = s.id === "score" ? 2.3 : primary || series.length > 4 ? 1.2 : 1.65;
        return `<g data-line="${s.id}" fill="${s.stroke}" opacity="${primary && s.id !== "score" ? 0.72 : 1}">${area ? `<path d="${area}" opacity=".67"/>` : ""}
        <path d="${line}" fill="none" stroke="${s.stroke}" stroke-width="${width}" vector-effect="non-scaling-stroke"/>${dots}</g>`;
      })
      .join("");
    let guide = "",
      pen = false;
    reference?.forEach((v, i) => {
      if (!has(v) || v < top || v > bottom) {
        pen = false;
        return;
      }
      guide += (pen ? "L" : "M") + point(i, v);
      pen = true;
    });
    const title = primary ? "历史评分" : panels[x.options.panel];
    return `<svg id="${primary ? "vx-plot" : "vx-analysis-plot"}" class="vx-plot" viewBox="0 0 ${width} 179" role="img" aria-label="${title}曲线，选日查看分项">
      ${bands.join("")}${axes}${guide ? `<path data-guide d="${guide}" stroke="var(--main)" stroke-dasharray="6 4" fill="none"/>` : ""}${lines}${dates}
      ${visible ? "" : `<text x="${width / 2}" y="97" text-anchor="middle">当前区间无可用${title}数据</text>`}
      <line id="${primary ? "vx-cursor" : "vx-analysis-cursor"}" class="vx-cursor" y1="14" y2="151" stroke="var(--ink)" stroke-width="1.2" stroke-dasharray="3 3"/></svg>`;
  }

  function analysisPanel(x) {
    const config = analysis(x);
    x.analysis = config;
    return `<div class="vx-subhead"><div class="toolbar vx-legend">${legend(config.series, config.stacked)}</div>
        <div class="toolbar">${config.fields || ""}</div></div>
        <div class="vx-graph">${plot(x, config)}</div>
        <div class="vx-caption"><small>${config.note}</small><b id="vx-streak"></b></div>`;
  }

  function timeline(x) {
    const d = x.data,
      active = d.history.filter((r) => has(r.score));
    const count = d.history.filter((r) => r.fold === "backfill").length;
    const showRisk = d.history.some((r) => r.warning);
    const info = `<small>${h(d.arm)} 有效评分 ${active.length} / ${d.sessions.length} 个交易日。缺失处留空。${count ? `其中 ${count} 日为历史补算，仅供研究，不计入前向观察。 <a href="#market?tab=history&arm=${h(d.arm)}">全市场历史评分 →</a>` : "开发、验证和收盘评分单独标记。"}</small>`;
    return `<section id="vx-history"><div class="cap"><h2>历史评分变化 <time id="vx-day-index">${h(x.day)}</time></h2><div class="toolbar vx-legend">${legend(scoreLines)}</div></div>
    <div class="vx-graph" id="vx-scores">${plot(x, { series: scoreLines }, true)}</div>
    <div class="vx-switch" role="group" aria-label="逐日分析视图">
      ${Object.entries(panels)
        .map(
          ([key, title]) =>
            `<button data-panel="${key}" aria-pressed="${key === x.options.panel}">${title}</button>`,
        )
        .join("")}
      <a id="vx-recap">复盘当日选股 →</a>
    </div>
    <div id="vx-analysis">${analysisPanel(x)}</div>
    <div class="vx-picker"><input class="vx-slider" type="range" aria-label="选择评分交易日" min="0" max="${d.sessions.length - 1}" value="${d.sessions.length - 1}">
    <div class="toolbar"><button data-step="-1">上一评分日</button><input type="date" aria-label="定位交易日" id="vx-date" min="${d.start}" max="${d.end}" value="${x.day}"><button data-step="1">下一评分日</button><button data-step="last">末日</button></div></div>
    <div class="bar">${info}<button data-jump="structure">定位 K 线 ↓</button></div>
    <details id="vx-daily"><summary>逐日评分、排名与专家分</summary>${table(
      [
        "交易日",
        "来源",
        "综合评分",
        "变化",
        "全池排名",
        "行业排名",
        "KNN",
        "多模态",
        "RAG",
        "市场状态",
        ...(showRisk ? ["风险警示 · 研究"] : []),
      ],
      [...d.history]
        .reverse()
        .map((r) => [
          at(r.date),
          sourceName(r),
          has(r.score) ? num(r.score, 5) : missing(r),
          signed(r.score_change, 5),
          rank(r),
          rank(r, "industry_rank", "industry_size"),
          num(r.components.knn, 4),
          num(r.components.multi, 4),
          num(r.components.rag, 4),
          h(r.state),
          ...(showRisk ? [window.V3History?.warning?.(r.warning) || "—"] : []),
        ]),
    )}</details></section>`;
  }

  function evidence(x, r, day) {
    const d = x.data,
      tech = x.tech.get(day);
    const title = day + "　" + (r ? sourceName(r) : "暂无评分");
    const detail = tech?.trend_knn_monitor_detail;
    const technical =
      rules([
        ["趋势分 · 0 至 100", num(tech?.score, 1)],
        ["SuperTrend · 元", num(tech?.supertrend, 3)],
        ["ATR 占收盘价", pct(tech?.atr_pct)],
        ["相对前 20 日均量 · 倍", num(x.indicators.get(day)?.relative_volume20, 2)],
        ["同股近邻 5 日上涨占比", pct(tech?.trend_knn_monitor)],
        ["证据用途", "独立技术分析"],
      ]) +
      (detail
        ? `<details><summary>同股近邻明细 · ${detail.neighbor_count} 个样本</summary><small>按距离加权，收益按后复权收盘价计算。标签最晚截至 ${h(detail.max_label_end)}。</small>${table(
            ["相似日", "标签截止", "距离", "5 日涨跌"],
            detail.neighbors.map((v) => [h(v.date), h(v.label_end), num(v.distance, 4), pct(v.return_5d)]),
          )}</details>`
        : tech?.trend_knn_monitor_reason
          ? `<small>${h(tech.trend_knn_monitor_reason)}</small>`
          : "");
    if (!r)
      return grid(
        card("评分依据 · " + day, note(missing(r) + "。当前仅展示该日可用的行情和技术分析。", true)),
        card("技术趋势", technical),
      );
    const m = r.market;
    const one = card(
      title,
      rules([
        ["市场状态", h(r.state)],
        ["市场风险分", num(100 * r.risk, 1)],
        ["市场广度", num(m.breadth, 3)],
        ["趋势 / 波动", num(m.trend, 3) + " / " + num(m.volatility, 3)],
        ["上行 / 下行概率", pct(m.p_up) + " / " + pct(m.p_down)],
        ["当日参选资格", r.eligible ? "具备" : "受限"],
      ]),
      pill(r.verified ? "贡献已核对" : "无有效综合分", !r.verified),
    );
    const two = card(
      "技术趋势",
      technical +
        `<small>同股近邻仅使用该股过去已知的 5 日结果，区别于正式评分中的全市场 KNN。结构与量价供解释使用。</small>`,
    );
    const prev = x.rows.get(r.previous_date);
    const parts = Object.entries(F).map(([key, v]) => {
      const weight = r.weights[key],
        c = r.contributions[key],
        prior = prev?.contributions[key];
      return [
        h(v),
        num(r.components[key], 4),
        num(r.skill[key], 2),
        pct(r.confidence[key]),
        pct(weight),
        `<div class="vx-contribution"><i style="width:${Math.min(100, 100 * zero(c))}%"></i>${num(c, 5)}</div>`,
        has(c) && has(prior) ? signed(c - prior, 5) : "—",
      ];
    });
    const summary = has(r.score)
      ? `<p class="vx-calc">${h(d.arm)} · ${h(day)} <b>${num(r.score, 5)}</b>　专家贡献 ${num(
          ["knn", "multi", "rag"].reduce((a, k) => a + zero(r.contributions[k]), 0),
          5,
        )}　八因子贡献 ${num(
          Object.keys(F)
            .slice(3)
            .reduce((a, k) => a + zero(r.contributions[k]), 0),
          5,
        )}　${prev ? "较 " + h(prev.date) + " 变化 " + signed(r.score_change, 5) : "无相邻评分"}</p>`
      : note(missing(r), true);
    const experts = card(
      "三位专家与八因子贡献",
      summary +
        table(["评分来源", "分值", "能力分", "置信度", "权重", "贡献", "贡献变化"], parts) +
        `<small>每项贡献由该股分值乘以有效权重计算。历史能力仅取当时已成熟的反馈，置信度只用于有对应指标的专家。权重与持仓比例分别计算。</small>`,
      jump("history", "切换日期"),
    );
    const alternatives = card(
      "14 条 V3 策略 · " + day,
      table(
        ["策略", "评分"],
        Object.entries(N.labels).map(([a, l]) => [
          h(a + "　" + l) + (d.arm === a ? "　" + pill("当前查看") : ""),
          num(r.scores[a], 5),
        ]),
      ),
    );
    const lineage = card(
      "评分与排名依据",
      rules([
        ["全池并列区间", has(r.rank) ? r.rank_min + " – " + r.rank_max : "—"],
        ["行业并列区间", has(r.industry_rank) ? r.industry_rank_min + " – " + r.industry_rank_max : "—"],
        ["KNN 近邻数 / 平均距离", num(r.knn_neighbors, 0) + " / " + num(r.knn_distance, 4)],
        ["门控生效日", r.model_date || "—"],
        ["训练标签截止", r.train_end || "—"],
        ["拟合标签截止", r.fit_through || "—"],
        ["反馈截止", r.feedback_through || "—"],
      ]) + "<small>按原始分数排序，同分按股票代码升序排列。区间展示并列股票占据的名次。</small>",
    );
    return grid(one, two) + experts + grid(alternatives, lineage);
  }

  function cases(r, day) {
    const samples = r?.cases || [];
    const intro = samples.length
      ? metrics([
          ["同行业案例", samples.length + " 条", h(r.industry)],
          ["平均相似度", pct(r.rag_mean_similarity), "检索记忆"],
          ["超额为正占比", pct(r.win_5), "已成熟 5 日结果"],
          [
            "超额 10% / 90% 分位",
            pct(r.rag_q10) + " / " + pct(r.rag_q90),
            "标签截至 " + h(r.rag_latest_label_end),
          ],
        ]) +
        table(
          ["股票", "案例日", "结果成熟日", "相似度", "5 日收益", "5 日超额"],
          samples.map((c) => [
            stockLink(c.stock, c.name),
            h(c.date),
            h(c.end),
            pct(c.similarity),
            rate(c.absolute),
            rate(c.excess),
          ]),
        ) +
        "<small>案例为当时训练库中的同行业近邻，按次日开盘至第六日开盘计算。超额相对沪深 300，未扣交易费。点股票名切换分析对象。</small>"
      : note("这一天没有可核验的同行业案例。");
    const bands = has(r?.score)
      ? card(
          "同股历史校准 · " + day,
          table(
            ["持有期", "已成熟样本", "超额为正占比", "平均超额"],
            r.calibration.map((c) => [c.horizon + " 日", c.n, pct(c.win), rate(c.mean)]),
          ) +
            `<small>取该股同一评分段（第 ${Math.min(10, Math.floor(r.score * 10) + 1)} / 10 段）的开发或验证折样本。只统计在所选日前已成熟的同折开盘到开盘超额，按 0.1 等宽分段。样本可能重叠，不计交易成本。</small>`,
        )
      : "";
    return card("RAG 历史相似案例 · " + day, intro, jump("history", "切换日期")) + bands;
  }
  const fills = (data) =>
    table(
      ["来源", "信号日", "成交日", "方向", "股数", "成交价", "费用", "成交后持有"],
      data.map((t) => [
        h(t.label || "单股模拟"),
        date(t.signal_date),
        at(date(t.date)),
        side(t.action),
        num(t.shares, 0),
        num(t.price, 4),
        money(t.fee),
        num(t.position_after, 0),
      ]),
    );
  const orders = (data) =>
    table(
      ["来源", "信号日", "执行日", "方向", "委托", "成交", "状态", "原因"],
      data.map((t) => [
        h(t.label || "单股模拟"),
        date(t.signal_date),
        date(t.date),
        side(t.side),
        num(t.requested_shares, 0),
        num(t.filled_shares, 0),
        h(t.status),
        h(t.reason || "—"),
      ]),
    );
  const decisions = (data) =>
    table(
      ["来源", "信号日", "评分", "名次", "目标权重", "依据"],
      data.map((t) => [
        h(t.label || "单股模拟"),
        at(date(t.date)),
        num(t.score, 5),
        num(t.rank, 0),
        pct(t.weight ?? t.target_weight),
        h(t.reason || "—"),
      ]),
    );
  function activity(x) {
    const d = x.data,
      p = d.position,
      q = d.plan;
    const summary =
      d.end === d.as_of
        ? metrics([
            ["模拟持股", num(p?.shares || 0, 0) + " 股", h(d.as_of) + " · 连续账户"],
            ["成本 / 收盘估值", money(p?.cost_price) + " / " + money(p?.mark_price), "元 / 股"],
            ["实际仓位", pct(p?.weight || 0), p ? "浮动收益 " + pct(p.return_pct) : "未持有"],
            ["次日预案", h(q?.action || "无指令"), h(q?.reason || "")],
          ])
        : note("历史区间只列示当时的成交证据，不显示今天的持仓或预案。");
    const path =
      field("组合回放成本", modes, d.cost, 'data-p="cost"') +
      (d.cost === "double"
        ? field(
            "回测起点",
            Object.fromEntries(Array.from({ length: 14 }, (_, i) => [i, "起点 +" + i])),
            d.offset,
            'data-p="offset"',
          )
        : "");
    return card(
      "账户与组合回放",
      summary +
        `<p class="vx-calc">连续账户成交按日结账本展示。${h(d.arm)} 组合回测按所选参数展示，切换参数只影响研究视图。</p>` +
        fills(d.trades) +
        `<details><summary>委托、部分成交与拒单 · ${d.orders.length}</summary>${orders(d.orders)}</details>
    <details><summary>调仓日入选依据 · ${d.decisions.length}</summary>${decisions(d.decisions)}</details>`,
      `<div class="toolbar">${path}</div>`,
    );
  }

  function replayForm(x) {
    const d = x.data,
      w = S.windows.oos_2;
    const input = (key, title, type, value, props = "") =>
      `<label>${title}<input type="${type}" name="${key}" value="${value}" required ${props}></label>`;
    return card(
      "单股独立回放 · " + d.arm,
      `<p>按已封存的组合目标单独模拟这只股票。起点固定为 0，区间开始时为空仓，闲置资金留作现金。使用原调仓日期，下一交易日开盘模拟成交。</p>
  <form id="vx-replay">
    <label>研究窗口${field("单股回放窗口", { oos_1: "开发折", oos_2: "验证折" }, "oos_2", 'name="fold"')}</label>
    ${input("start", "起始日", "date", w.start)}${input("end", "截止日", "date", w.end)}
    ${input("cash", "初始资金 · 元", "number", 1000000, 'min="100" max="10000000000" step="0.01"')}
    ${input("commission", "佣金 · 万分之", "number", 3, 'min="0" max="100" step="any"')}
    ${input("slippage", "滑点 · 万分之", "number", 5, 'min="0" max="100" step="any"')}
    <label>成本${field("单股成本", modes, d.cost, 'name="cost"')}</label>
    <button class="primary" ${ro ? "disabled" : ""}>${ro ? "预览只读" : "运行单股回放"}</button></form>
  <div id="vx-result" role="status"><small>产生独立研究记录，保留原账户。未入选期间不生成买单，期末不强制卖出。</small></div>`,
    );
  }

  function replayResult(r) {
    const m = r.metrics;
    return (
      metrics([
        ["期末权益", money(m.equity), "初始 " + money(m.initial_cash)],
        ["净收益", rate(m.net_return), "基准 " + pct(m.benchmark_return)],
        ["最大回撤", pct(m.drawdown), "相对基准 " + pct(m.excess)],
        ["成交", num(m.fills, 0) + " 笔", "费用 " + money(m.fees) + " · 滑点 " + money(m.slippage)],
      ]) +
      (m.fills ? fills(r.trades) : note("本区间没有模拟成交，请查看目标与委托明细。")) +
      `<details><summary>逐日权益和成交核对</summary>${orders(r.orders)}${decisions(r.signals)}
     ${table(
       ["交易日", "权益", "现金", "持股", "回撤", "估值"],
       r.daily.map((v) => [
         date(v.date),
         money(v.equity),
         money(v.cash),
         num(v.shares, 0),
         pct(v.drawdown),
         v.stale ? "陈旧" : "正常",
       ]),
     )}</details>
     <small>${h(r.rules.join("　"))}</small><small>运行编号 ${h(r.run_id)}</small>`
    );
  }

  function bindForms(root, x, signal) {
    const find = (s) => root.querySelector(s);
    const search = find("#vx-search"),
      box = search.elements.q;
    let timer,
      items = [];
    signal.addEventListener("abort", () => clearTimeout(timer));
    const lookup = async (q) => {
      const result = await api("/api/v3/stock-search?" + new URLSearchParams({ run: x.data.run, q }));
      if (signal.aborted || box.value.trim() !== q) return [];
      items = result.symbols;
      find("#vx-list").innerHTML = items
        .map((v) => `<option value="${h(v.symbol)}">${h(v.name)}</option>`)
        .join("");
      return items;
    };
    box.oninput = () => {
      clearTimeout(timer);
      items = [];
      const q = box.value.trim();
      if (q) timer = setTimeout(() => lookup(q).catch((e) => toast(e.message)), 190);
    };
    search.onsubmit = async (e) => {
      e.preventDefault();
      const q = box.value.trim();
      if (!q) return;
      clearTimeout(timer);
      try {
        const a = items.length ? items : await lookup(q);
        if (signal.aborted || q !== box.value.trim()) return;
        const target =
          a.find((s) => s.name === q || s.symbol.split(".")[0] === q || s.symbol === q.toUpperCase()) ||
          (a.length === 1 ? a[0] : null);
        if (target) change({ stock: target.symbol, symbol: null, q: null, page: null });
        else if (a.length) change({ q, stock: null, symbol: null, page: null });
        else toast("没有匹配的股票。");
      } catch (err) {
        toast(err.message);
      }
    };
    find("#vx-window").onsubmit = (e) => {
      e.preventDefault();
      const p = Object.fromEntries(new FormData(e.target));
      if (p.start > p.end) return toast("请检查起止日期");
      change(p);
    };
    const form = find("#vx-replay"),
      f = form.elements;
    const windowLimits = () => {
      const w = S.windows[f.fold.value];
      for (const k of ["start", "end"]) {
        f[k].min = w.start;
        f[k].max = w.end;
        f[k].value = w[k];
      }
    };
    f.fold.onchange = windowLimits;
    windowLimits();
    form.onsubmit = async (e) => {
      e.preventDefault();
      if (ro) return;
      const b = form.querySelector("button"),
        output = find("#vx-result");
      const body = Object.fromEntries(new FormData(form));
      for (const k of ["cash", "commission", "slippage"]) body[k] = Number(body[k]);
      b.disabled = true;
      output.textContent = "正在校验目标权重和逐笔账本…";
      try {
        const r = await api("/api/v3/stock-replay", {
          ...body,
          run: x.data.run,
          stock: x.data.stock,
          arm: x.data.arm,
        });
        if (!signal.aborted) output.innerHTML = replayResult(r);
      } catch (err) {
        output.innerHTML = note(err.message, true);
      } finally {
        b.disabled = false;
      }
    };
  }

  function mount(x) {
    let chart, frame;
    const root = $("#vx-stock"),
      ctrl = new AbortController(),
      { signal } = ctrl,
      d = x.data,
      days = d.sessions;
    const find = (s) => root.querySelector(s);
    const input = find(".vx-slider"),
      valid = d.history.filter((r) => has(r.score)).map((r) => r.date);
    function showValues(i) {
      const row = x.points[i],
        { left, span } = x.layout;
      const px = left + span * (days.length === 1 ? 0.5 : i / (days.length - 1));
      root.querySelectorAll(".vx-cursor").forEach((cursor) => {
        for (const a of ["x1", "x2"]) cursor.setAttribute(a, px);
      });
      for (const s of scoreLines) find(`[data-val="${s.id}"]`).textContent = formatScore(s.read(row));
      for (const s of x.analysis.series) {
        const v = s.values ? s.values[i] : s.read(row);
        find(`[data-val="${s.id}"]`).textContent = (x.analysis.format || formatScore)(v);
      }
      const streak = find("#vx-streak");
      if (x.options.panel === "shift") {
        let n = 0;
        while (i > n && x.improved[i - n] > 0) n++;
        streak.textContent = has(x.improved[i]) ? `全池连续提升 ${n} 日` : "缺少相邻排名";
      }
    }
    function redrawPanel() {
      root
        .querySelectorAll("[data-panel]")
        .forEach((b) => b.setAttribute("aria-pressed", b.dataset.panel === x.options.panel));
      find("#vx-analysis").innerHTML = analysisPanel(x);
      showValues(days.indexOf(x.day));
    }
    function inspect(day, move = false) {
      const i = days.indexOf(day);
      if (i < 0) return;
      x.day = day;
      find("#vx-day-index").textContent = day;
      find("#vx-date").value = day;
      input.value = i;
      const row = x.rows.get(day);
      find("#vx-read").innerHTML = ribbon(x, day);
      find("#vx-warning").innerHTML = window.V3History?.warning?.(row?.warning, true) || "";
      showValues(i);
      find("#vx-recap").href = "#recap?" + new URLSearchParams({ day, arm: d.arm, stock: d.stock });
      const details = find("#vx-daily");
      details.querySelector("[aria-current]")?.removeAttribute("aria-current");
      const selected = details.querySelector(`[data-day="${day}"]`);
      selected?.setAttribute("aria-current", "date");
      find('[data-step="-1"]').disabled = !valid.some((t) => t < day);
      find('[data-step="1"]').disabled = !valid.some((t) => t > day);
      if (move) chart?.focus(day);
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        find("#vx-features").innerHTML = evidence(x, row, day);
        find("#vx-cases").innerHTML = cases(row, day);
      });
    }
    chart = V3Structure.mount(find("#v3-structure"), d.structure, {
      symbol: d.stock,
      name: d.name,
      history: d.history,
      trades: d.trades,
      onDay: (day) => {
        if (day !== x.day) inspect(day);
      },
    });
    inspect(x.day, x.day !== days.at(-1) || !x.bars.get(x.day)?.is_closed);
    bindForms(root, x, signal);
    const locate = (day) => {
      if (!days.includes(day)) {
        toast("该日期不在当前交易日区间内。");
        find("#vx-date").value = x.day;
        return;
      }
      inspect(day, true);
    };
    const pointer = (e) => {
      const svg = e.target.closest(".vx-plot");
      if (!svg) return;
      const b = svg.getBoundingClientRect(),
        p = ((x.layout.width * (e.clientX - b.left)) / b.width - x.layout.left) / x.layout.span;
      const day = days[Math.max(0, Math.min(days.length - 1, Math.round(p * (days.length - 1))))];
      if (day !== x.day || e.type === "click") locate(day);
    };
    find("#vx-history").onpointermove = (e) => {
      if (e.pointerType === "mouse") pointer(e);
    };
    find("#vx-history").onclick = pointer;
    input.oninput = () => locate(days[+input.value]);
    find("#vx-date").onchange = (e) => locate(e.target.value);
    root.onchange = (e) => {
      const option = e.target.dataset.vxOption;
      if (option) {
        x.options[option] = e.target.value;
        redrawPanel();
        find(`[data-vx-option="${option}"]`)?.focus({ preventScroll: true });
      }
      const key = e.target.dataset.series;
      if (key) {
        const g = find('[data-line="' + key + '"]');
        if (g) g.style.display = e.target.checked ? "" : "none";
      }
    };
    const go = (k) => find("#vx-" + k)?.scrollIntoView({ block: "start" });
    root.onclick = (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      if (b.dataset.panel) {
        x.options.panel = b.dataset.panel;
        redrawPanel();
      }
      const { step, day, jump, range } = b.dataset;
      if (step)
        locate(
          step === "last"
            ? days.at(-1)
            : step === "1"
              ? valid.find((v) => v > x.day)
              : valid.findLast((v) => v < x.day),
        );
      if (jump) go(jump);
      if (day) {
        locate(day);
        if (days.includes(day)) go("structure");
      }
      if (range) change({ start: null, end: null });
    };
    return {
      destroy() {
        ctrl.abort();
        cancelAnimationFrame(frame);
        chart?.destroy();
      },
    };
  }

  async function open(symbol) {
    const p = params(),
      args = new URLSearchParams({ stock: symbol, run: D.run_id });
    for (const k of ["start", "end", "arm", "cost", "offset"]) if (p.has(k)) args.set(k, p.get(k));
    let d;
    try {
      d = await api("/api/v3/stock?" + args);
    } catch (err) {
      return (
        search() +
        note(err.message, true) +
        '<a href="#stock-chart">重置个股区间与版本</a><a href="#adaptive?tab=stock">选择其他股票</a>'
      );
    }
    if (!d.sessions.length)
      return (
        search() +
        note("该区间没有交易日。", true) +
        '<a href="#stock-chart?stock=' +
        h(symbol) +
        '">恢复默认区间</a>'
      );
    const rows = (a, key) => new Map(a.map((r) => [r[key], r]));
    const x = {
      data: d,
      options: { panel: "rank", scale: "relative", threshold: "10%", period: "1", chart: "line" },
      layout: window.matchMedia("(max-width: 760px)").matches
        ? { width: 440, left: 55, span: 376 }
        : { width: 1000, left: 45, span: 938 },
      rows: rows(d.history, "date"),
      bars: rows(d.structure.bars, "time"),
      tech: rows(d.structure.technical.rows, "time"),
      indicators: rows(d.structure.layers.frequencies?.["日线"]?.indicators?.rows || [], "time"),
      day: d.sessions.includes(p.get("focus")) ? p.get("focus") : d.sessions.at(-1),
    };
    x.points = d.sessions.map((day) => x.rows.get(day));
    x.improved = changes(x.points, 1, "rank");
    const html = `<div id="vx-stock" class="stack">${header(x)}${timeline(x)}
    <section id="vx-structure"><div id="v3-structure"></div></section>
    <div id="vx-features" class="stack"></div><div id="vx-cases" class="stack"></div>
    <div id="vx-actions" class="stack">${activity(x)}${replayForm(x)}</div>
    <section><details><summary>原生数据与版本凭据</summary>${rules([
      ["日结", h(d.run)],
      ...(d.retrospective
        ? [
            ["历史补算", h(d.retrospective.run_id)],
            ["补算区间", d.retrospective.start + " 至 " + d.retrospective.end],
            ["图线来源", d.retrospective.as_of + " 前采用事后核验行情，开发和验证评分保留原版。"],
          ]
        : []),
      ["原生评分", h(d.native_run)],
      ["训练与案例", h(d.training_run)],
      ["组合回测", h(d.engine_run)],
    ])}</details></section></div>`;
    return { html, mount: () => mount(x) };
  }
  return { open };
})();
