"use strict";

// Independent, historical evidence. These panels never publish a strategy selection.
(() => {
  const costs = [["double", "双倍佣金与滑点"], ["normal", "常规成本"]];
  const validDay = (value) => /^\d{4}-\d{2}-\d{2}$/.test(value || "");
  const validSymbol = (value) => /^\d{6}\.(SH|SZ|BJ)$/.test(value || "");
  const note = (message) => `<p class="rv-note">${h(message)}</p>`;
  const title = (label, extra = "") => `<div class="rv-heading"><h3>${h(label)}</h3>${extra}</div>`;
  const grid = (headers, rows) => scrollTable(headers.map((key, i) => [key, i ? "numeric" : ""]), rows);
  const range = (data) => `${text(data.start)} 至 ${text(data.end)}`;
  const byReturn = (a, b) => (b.net_return ?? -Infinity) - (a.net_return ?? -Infinity);
  const score = (x) => decimals(x, 4);
  const money = (x) => Number.isFinite(x) ? x.toLocaleString("zh-CN", { maximumFractionDigits: 2 }) : "—";

  function select(key, label, options, current) {
    return `<label class="field">${h(label)}<select data-rv="${key}">${options.map(([value, name]) =>
      `<option value="${h(value)}"${current === value ? " selected" : ""}>${h(name)}</option>`
    ).join("")}</select></label>`;
  }

  function costChoice(key, rows, state) {
    const options = costs.filter(([cost]) => rows.some((entry) => entry.cost === cost));
    if (!options.some(([value]) => state[key] === value)) state[key] = options[0]?.[0];
    return options.length ? select(key, key === "offsetCost" ? "诊断成本" : "开发成本", options, state[key]) : "";
  }

  function link(stock, date, data, name) {
    if (!validSymbol(stock) || !validDay(date)) return h(stock);
    const q = new URLSearchParams({symbol: stock, end: date, research_v2: "1"});
    if (data.run_id) q.set("research_run", data.run_id);
    if (data.market.segment !== "development" && data.extension_run_id) q.set("research_extension", data.extension_run_id);
    if (data.market.segment === "tail" && data.tail_run_id) q.set("research_tail", data.tail_run_id);
    return `<a class="table-button" href="#stock-chart?${h(q)}">${h(stock)}${name ? " " + h(name) : ""}</a>`;
  }

  function ranking(rows) {
    if (!rows.length) return note("此口径暂无开发试验。");
    return grid(["融合模式", "RAG 占比", "净收益", "最大回撤", "日均换手", "费用（元）", "成交笔数"],
      rows.map((r) => [h(r.name), Number.isFinite(r.rag_pct) ? `${r.rag_pct}%` :
        ["confidence", "with_trend", "regime"].includes(r.mode) ? "动态" : "—",
        pct(r.net_return), pct(r.drawdown), pct(r.turnover), money(r.fees), count(r.trades)]));
  }

  function healthBreakdown(rows) {
    if (!rows.some((r) => arr(r.quintiles).length === 5)) return "";
    return `<details><summary>分组超额收益与版本变化</summary>` +
      grid(["专家", "最低组", "第 2 组", "第 3 组", "第 4 组", "最高组", "排名相关", "前 10 重合率", "IC 天数", "前 20 缺标签"],
        rows.map((r) => [h(r.name), ...[0, 1, 2, 3, 4].map((i) => pct(r.quintiles?.[i])),
          score(r.rank_corr), pct(r.top10_overlap), count(r.ic_days), count(r.top20_missing)])) +
      note("按当日评分由低到高分为五组。同分样本可能集中在同一组。排名相关和前 10 重合率对比对应的原始专家。") +
      `</details>`;
  }

  function expert(data, state) {
    const rag = data.rag || {};
    const rows = arr(data.experiments);
    const cost = costChoice("experimentCost", rows, state);
    const progress = data.refresh;
    const steps = {stability:"调仓起点",experts:"滚动专家",cases:"案例核验",ablation:"固定融合",fusion:"动态融合",grid:"组合试验",publish:"研究发布"};
    const refresh = {running:"正在更新",failed:"更新失败",paused:"已暂停"};
    return (progress ? note(`新一轮复验${refresh[progress.state] || "待核验"} · ${steps[progress.stage] || "准备中"}。仍显示上次完整结果。`) : "") +
      title("专家评分质量") +
      grid(["专家", "Rank IC", "ICIR", "最大同分组", "覆盖率", "前 5 超额", "前 10 超额", "前 20 超额"],
        arr(data.health).map((r) => [h(r.name), score(r.ic ?? r.rank_ic), score(r.icir), pct(r.tie_rate), pct(r.coverage),
          pct(r.top5), pct(r.top10), pct(r.top20)])) +
      note("Rank IC 衡量评分与后续收益的排序相关性，ICIR 衡量其稳定性。最大同分组为每日最大同分占比的均值。前 5、10、20 为开盘到开盘的 5 个交易日超额收益均值，未扣费。") +
      healthBreakdown(arr(data.health)) +
      (data.variants?.length ? `<details><summary>训练窗口与近邻数量对照</summary>` +
        grid(["试验", "Rank IC", "ICIR", "最大同分组", "前 5 超额", "前 10 超额"],
          data.variants.map((r) => [h(r.name), score(r.rank_ic), score(r.icir), pct(r.tie_rate), pct(r.top5), pct(r.top10)])) +
        note("默认使用 250 日和 24 个近邻。历史不足时使用全部可用样本。表内超额不含费用。") + "</details>" : "") +
      title("历史案例质量") +
      metrics([["RAG 覆盖率", pct(rag.coverage)], ["平均近邻数", decimals(rag.neighbors, 1)],
        ["5 日上涨比例", pct(rag.win_rate)], ["5 日收益中位数", pct(rag.median_return)]]) +
      (rag.horizons ? grid(["案例期限", "有效标签数", "平均上涨比例", "收益中位数", "最大不利波动中位数"],
        ["5","10","20"].filter((period) => rag.horizons[period]).map((period) => {
          const row = rag.horizons[period];
          return [`${period} 个交易日`, count(row.valid), pct(row.win_rate), pct(row.median_return),
            pct(row.median_worst_excursion)];
        })) : "") +
      note("同一案例可多次匹配。逐次计算上涨比例和绝对收益中位数，再分别取平均值和中位数。不利波动按每组案例最差值取中位数。") +
      title("同窗开发排名", cost) + ranking(rows.filter((r) => r.cost === state.experimentCost).sort(byReturn)) +
      note("在策略回测页的研究中心可对比各模式的净值路径和不同调仓起点。");
  }

  // Align the two series on trading date. A missing value starts a new segment.
  function plot(host, rows, names, percent) {
    const fmt = percent ? pct : score;
    const values = rows.flatMap((r) => r.values).filter(Number.isFinite);
    if (!values.length) return note("所选窗口缺少可用的序列。");
    const high = Math.max(...values), low = Math.min(...values);
    const x = (i) => rows.length === 1 ? 300 : 600 * i / (rows.length - 1);
    const y = (v) => high === low ? 64 : 122 - 116 * (v - low) / (high - low);
    const lines = names.map((name, index) => {
      let path = "", pen = "M";
      for (const [i, row] of rows.entries()) {
        const v = row.values[index];
        if (!Number.isFinite(v)) { pen = "M"; continue; }
        path += `${pen}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
        pen = "L";
      }
      return `<path class="rv-line-${index}" d="${path}" vector-effect="non-scaling-stroke"/>`;
    });
    const readout = (i) => `<time>${h(rows[i].date)}</time>` + names.map((name, index) =>
      `<span class="rv-line-${index}">${h(name)} <b>${fmt(rows[i].values[index])}</b></span>`).join("");
    const last = rows.length - 1;
    host.readChart = (index, container) => {
      container.querySelector("output").innerHTML = readout(index);
      container.querySelector(".rv-cursor").setAttribute("x", x(index));
    };
    return `<div class="rv-plot">
      <output>${readout(last)}</output>
      <div class="rv-frame"><div><span>${fmt(high)}</span><span>${fmt(low)}</span></div>
        <svg viewBox="0 0 600 128" preserveAspectRatio="none" role="img" aria-label="${h(names.join(" 与 "))}的历史曲线">
          ${low < 0 && high > 0 ? `<path class="rv-zero" d="M0,${y(0)}h600"/>` : ""}
          ${lines.join("")}<rect class="rv-cursor" x="${x(last)}" width="1" height="128"/>
        </svg></div>
      <input type="range" aria-label="选择曲线交易日" min="0" max="${last}" value="${last}"${last ? "" : " disabled"}>
      <div class="rv-days"><span>${h(rows[0].date)}</span><span>${h(rows[last].date)}</span></div>
    </div>`;
  }

  function curves(state, models) {
    const series = models.map((model) => {
      const rows = arr(model.curve);
      return new Map(rows.map((r, i) => {
        const previous = rows[i - 20]?.nav;
        const rolling = previous > 0 && Number.isFinite(r.nav) ? r.nav / previous - 1 : null;
        return [r.date, state.metric === "rolling" ? rolling : state.metric === "drawdown" ? r.drawdown : r.nav];
      }));
    });
    const dates = [...new Set(series.flatMap((map) => [...map.keys()]))].sort();
    const excess = state.metric === "excess";
    const rows = dates.map((date) => {
      const values = series.map((map) => map.get(date));
      if (excess) return {date, values: [values.every(Number.isFinite) ? values[0] - values[1] : null]};
      return {date, values};
    });
    const labels = excess ? ["主模型减对照模型的累计收益差"] : models.map((m) => m.name);
    return plot(state, rows, labels, state.metric !== "nav");
  }

  function calendar(models) {
    const maps = models.map((m) => new Map(arr(m.monthly).map((row) => [row.month, row.net_return])));
    const months = [...new Set(maps.flatMap((m) => [...m.keys()]))].sort();
    if (!months.length) return "";
    return title("月度净收益") + `<div class="rv-months">` + months.map((month) =>
      `<div><time>${h(month)}</time>${maps.map((m, i) => {
        const v = m.get(month);
        const level = (v > 0 ? "up" : v < 0 ? "down" : "flat") + (Math.abs(v) >= .05 ? " strong" : "");
        return `<span class="${level}" title="${h(models[i].name)}">${pct(v)}</span>`;
      }).join("")}</div>`).join("") + `</div>` +
      note((models.length > 1 ? "上行显示主模型，下行显示对照模型。" : "") + "红色为正，绿色为负，深色表示涨跌幅达到 5%。");
  }

  function compare(data, state) {
    const all = arr(data.experiments);
    const cost = costChoice("experimentCost", all, state);
    const rows = all.filter((r) => r.cost === state.experimentCost);
    const heading = title("开发窗对照", cost);
    if (!rows.length) return heading + note("尚无可对照的开发结果。");
    const options = rows.map((r) => [r.mode, r.name.split(" / 现金")[0]]);
    const first = rows.find((r) => r.mode === state.primary) || rows.find((r) => r.rag_pct === 5) || rows[0];
    const other = rows.filter((r) => r.mode !== first.mode);
    const second = other.find((r) => r.mode === state.reference) || other.find((r) => r.rag_pct === 0) || other[0];
    state.primary = first.mode;
    state.reference = second?.mode;
    if (!second && state.metric === "excess") state.metric = "nav";
    const models = second ? [first, second] : [first];
    const gap = Number.isFinite(first.net_return) && Number.isFinite(second?.net_return)
      ? note(`本窗主模型较对照模型的净收益差为 ${decimals(100 * (first.net_return - second.net_return), 2)} 个百分点。`) : "";
    const choices = [["nav", "净值"], ["drawdown", "回撤"], ["rolling", "滚动 20 日收益"]];
    if (second) choices.push(["excess", "累计收益差"]);
    return heading + `<div class="rv-fields">` +
      select("primary", "主模型", options, first.mode) +
      (second ? select("reference", "对照模型", options.filter(([mode]) => mode !== first.mode), second.mode) : "") +
      select("metric", "曲线", choices, state.metric) + `</div>` +
      ranking(models) + gap +
      (models.every((m) => m.portfolio) ? grid(["组合参数", "持仓上限", "调仓周期", "个股上限", "行业上限", "现金缓冲"],
        models.map(({name, portfolio:p}) => [h(name), count(p.top_n), count(p.rebalance_days) + " 日",
          pct(p.max_weight), pct(p.max_industry_weight), pct(p.cash_buffer)])) : "") +
      curves(state, models) + calendar(models) +
      (first.ledgers ? `<details class="rv-ledger"><summary>主模型成交账本 · ${count(first.trades)} 笔</summary>
        <div role="status">展开时核验成交明细</div></details>` : "");
  }

  async function loadLedger(el, run, mode, cost) {
    if (!el.open || el.dataset.loading) return;
    el.dataset.loading = "1";
    const area = el.querySelector("div");
    area.textContent = "正在核验成交记录…";
    try {
      const query = new URLSearchParams({run, mode, cost});
      const result = await api(`/api/expert/research-v2?${query}`);
      if (!el.isConnected) return;
      if (result.status !== "ready" || result.run_id !== run) throw new Error(result.message || "账本版本已变化。");
      area.innerHTML = note("两个开发折独立建账，各自从初始资金开始。滑点已计入成交价。") +
        grid(["成交日", "信号日", "开发折", "股票", "方向", "成交价", "股数", "费用", "滑点", "剩余现金"],
          result.trades.map((r) => [h(r.date), h(r.signal_date), h(r.fold), h(r.symbol),
            r.action === "BUY" ? "买" : r.action === "SELL" ? "卖" : h(r.action), score(r.price),
            count(r.shares), money(r.fee), money(r.modeled_slippage_paid), money(r.cash_after)]));
    } catch (error) {
      delete el.dataset.loading;
      area.textContent = error.message;
    }
  }

  function stability(data, state) {
    if (!data?.rows?.length) return title("调仓起点") + note("尚无历史起点复验。");
    const cost = costChoice("offsetCost", data.rows, state);
    const rows = arr(data.rows).filter((r) => r.cost === state.offsetCost);
    const entries = rows.filter((r) => Number.isInteger(r.offset) && r.offset >= 0 && r.offset < data.period)
      .sort((a, b) => a.offset - b.offset);
    const values = entries.map((r) => r.net_return).filter(Number.isFinite).sort((a, b) => a - b);
    let summary = note("偏移组尚未齐全，暂不计算整体统计。");
    const size = values.length;
    if (size && size === data.period && entries.length === size && new Set(entries.map((r) => r.offset)).size === size) {
      const mean = values.reduce((sum, v) => sum + v, 0) / size;
      const spread = Math.sqrt(values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / size);
      const median = (values[Math.floor((size - 1) / 2)] + values[Math.floor(size / 2)]) / 2;
      const wins = entries.every((r) => Number.isFinite(r.baseline_return))
        ? entries.filter((r) => r.net_return > r.baseline_return).length / size : null;
      const limit = Math.max(Math.abs(values[0]), Math.abs(values.at(-1))) || 1;
      summary = metrics([["净收益中位数", pct(median)], ["最低", pct(values[0])], ["最高", pct(values.at(-1))],
        ["收益标准差", pct(spread)], ["跑赢同期基线", pct(wins)]]) +
        `<div class="rv-offsets">${entries.map((r) => `<div><span>偏移 ${r.offset} 日</span>
          <div class="rv-bar"><i class="${r.net_return >= 0 ? "rv-gain" : "rv-loss"}" style="width:${50 * Math.abs(r.net_return) / limit}%"></i></div>
          <span>${pct(r.net_return)}</span></div>`).join("")}</div>`;
    }
    return `<section class="rv-stability">` + title("调仓起点分布", cost) +
      note(`封存候选历史诊断 · ${range(data)} · 每 ${count(data.period)} 个交易日调仓。该分布不随上方开发模型切换，其他账户另列。`) +
      summary + `<details><summary>逐组收益、费用与换手</summary>` +
      grid(["账户", "净收益", "同期基线", "最大回撤", "累计换手", "费用（元）", "滑点（元）"],
        rows.map((r) => [h(r.label), pct(r.net_return), pct(r.baseline_return), pct(r.drawdown), pct(r.turnover),
          money(r.fees), money(r.slippage)])) + `</details></section>`;
  }

  function market(data, state) {
    const m = data.market;
    if (m?.date !== state.market.date || (m.industry || "") !== (state.market.industry || "")) {
      throw new Error("评分与当前交易日或行业不符，请重新查询。");
    }
    const segment = {development:"开发窗", frozen:"冻结推理", tail:"盘后增量"}[m.segment];
    const sector = m.industry && state.byIndustry;
    const rows = arr(sector ? m.industry_top : m.top);
    const delta = (v, format) => (v > 0 ? "+" : "") + format(v);
    const toggle = m.industry ? `<div class="rv-scope">
      <button type="button" data-rv-scope="all" aria-pressed="${!sector}">全池 · ${count(m.eligible)}</button>
      <button type="button" data-rv-scope="industry" aria-pressed="${!!sector}">${h(m.industry_name || m.industry)} · ${count(m.industry_count)}</button></div>` : "";
    return title(`${m.date} · ${text(m.regime)} · ${segment || "已核验评分"}`) +
      note(`全池 ${count(m.eligible)} 只股票的平均权重。排名与评分随交易日更新，独立于策略账本。`) +
      metrics([["KNN 权重", pct(m.knn_weight)], ["多模态权重", pct(m.multi_weight)],
        ["RAG 权重", pct(m.rag_weight)], ["趋势权重", pct(m.trend_weight)], ["RAG 覆盖", pct(m.coverage)]]) +
      title("研究候选排名", toggle) +
      (rows.length ? grid(["股票", ...(sector ? ["行业排名"] : []), "全池排名", "排名变化", "综合分", "评分变化"],
        rows.map(r => [link(r.stock, m.date, data, r.name), ...(sector ? [count(r.industry_rank)] : []),
          count(r.rank), delta(r.rank_change, count), score(r.score), delta(r.score_change, score)])) +
        note(m.previous_date ? `展示前 20 只，与上一交易日 ${m.previous_date} 比较。排名变化为正表示全池名次上升。`
          : "上一交易日暂无已核验评分，变化值留空。") :
        note(m.industry_error || "该行业当日没有合格评分。"));
  }

  async function accountScores(state, signal) {
    const {report, replay} = state.context;
    if (!report && replay) return {status:"replay", message:"当前为回测记录，未关联收盘报告。下方仅展示 V2 个股研究。"};
    if (state.context.unbound) return {status:"unavailable", message:"原页面未绑定同日收盘报告，未引用其他版本。"};
    const params = new URLSearchParams({symbol:state.symbol, start:state.start, date:state.date});
    if (report) {
      if (!report.run || !report.account || !validDay(report.date)) return {status:"unavailable", message:"报告信息不完整。"};
      params.set("report_run", report.run);
      params.set("report_account", report.account);
      params.set("report_date", report.date);
    }
    const result = await api("/api/expert/account-scores?" + params, {signal});
    if (result.status !== "ready") return {status:"unavailable", message:result.message};
    const pending = !report && result.report_date < state.date && result.requested_end === state.date &&
      Array.isArray(result.pending_dates) && result.pending_dates.at(-1) === state.date &&
      result.pending_dates.every((d,i,days)=>validDay(d) && d > (i ? days[i-1] : result.report_date));
    if (!result.report_run || !result.report_account || !validDay(result.report_date) ||
        !result.model_id || !result.ledger_run_id || !result.package_id ||
        (!report && (result.report_account !== "production" || (result.report_date !== state.date && !pending))) ||
        (report && (report.run !== result.report_run || report.account !== result.report_account || report.date !== result.report_date)) ||
        result.symbol !== state.symbol || !Array.isArray(result.history) || !result.history.length ||
        result.history.some((row,i,rows) => !validDay(row.date) || row.date < state.start || row.date > state.date ||
          row.date > result.report_date || (i && row.date <= rows[i-1].date))) {
      return {status:"unavailable", message:"收盘评分与所选股票、区间或报告版本不符。"};
    }
    const history = pending ? result.history.concat(result.pending_dates.map(date=>({date,score:null,rank:null}))) : result.history;
    return {...result, history, pending, days:new Map(history.map(row => [row.date,row]))};
  }

  function accountHeader(state, day) {
    const a = state.account;
    if (!a) return "";
    if (a.status !== "ready") return `<div class="rv-account rv-partial" role="status">${note(a.status === "replay"
      ? a.message : "正式评分暂不可用。" + (a.message || "未找到已发布的收盘报告。"))}</div>`;
    const r = a.days.get(day);
    const changes = (v,fmt) => !Number.isFinite(v) ? "—" : v === 0 ? "持平"
      : (v > 0 ? "+" : "−") + (Math.abs(v) < .00005 ? "<0.0001" : fmt(Math.abs(v)));
    const handover = day === a.handover_date, previous = r?.published_comparison;
    const shown = [["正式综合分",score(r?.score)], ["全池排名",ScoreContext.rank(r)+(r?.eligible ? " / "+count(r.eligible) : "")],
      [handover?"同版分数变化":"分数变化",changes(r?.score_change,score)], [handover?"同版排名变化":"排名变化",changes(r?.rank_change,count)]];
    if (Number.isFinite(r?.holding_shares)) shown.push(["收盘持仓",r.holding_shares ? count(r.holding_shares)+" 股" : "未持有"]);
    if (typeof r?.rebalance_target === "boolean") shown.push(["调仓计划",r.rebalance_target ? "调仓目标" : "无调仓目标"]);
    const components = [["KNN",r?.knn_contribution],["多模态",r?.multimodal_contribution],["RAG",r?.rag_contribution]]
      .filter(([,value])=>Number.isFinite(value)).map(([key,value])=>[key+" 贡献",score(value)]);
    const ids = [["报告",a.report_run],["账户",a.report_account],["模型",a.model_id],["策略包",a.package_id],["账本",a.ledger_run_id]];
    const gap = day > a.report_date ? "所选日期晚于已发布报告。" : "所选交易日没有可核验的正式评分。";
    return `<section class="rv-account">${title(state.symbol+" · "+day+" · "+(a.label || "收盘账户"))}
      ${metrics(shown)}
      ${a.pending ? note("正式评分覆盖 "+count(a.history.filter(row=>Number.isFinite(row.score)).length)+" / "+count(a.history.length)+" 日 · 已核验至 "+a.report_date+"，后续 "+a.pending_dates.length+" 个交易日待发布。") : ""}
      ${handover && previous ? note("与 "+previous.date+" 实际发布值比较 · 原排名 "+count(previous.rank)+"，排名变化 "+changes(previous.rank_change,count)+"。跨模型差异仅供核对，不计入连续走弱。") : ""}
      ${validDay(a.handover_date) && state.start <= a.handover_date ? note(a.handover_date + " 接管。此前曲线和接管日的变化按本版回放计算，历史发布值请查当日日报。") : ""}
      ${r?.comparison_reason ? note(r.comparison_reason) : ""}
      ${!Number.isFinite(r?.score) ? note(gap) : ""}
      <details class="rv-origin"><summary>正式评分来源 · 收盘报告 ${h(a.report_date)}</summary>
        ${note("与同版市场及观察名单使用相同的全池排名。排名变化为正表示名次上升。")}
        ${r?.score_label ? note(r.score_label) : ""}${components.length ? metrics(components) : ""}
        <dl class="metrics">${ids.filter(([,v])=>v).map(([label,id])=>identityMetric(label,id)).join("")}</dl>
      </details></section>`;
  }

  const stockLines = [
    ["account_score", "正式综合分", "var(--rv-main)"], ["account_rank", "全池排名", "var(--rv-rank)"],
    ["trend_strength", "技术趋势分", "var(--rv-strength)"], ["trend_knn_monitor", "同股近邻上涨占比", "var(--rv-monitor)"],
    ["score", "V2 研究分", "var(--rv-research)"], ["rank", "V2 研究排名", "var(--rv-research)"],
    ["knn_rank", "V2 KNN", "#305cbd"],
    ["multimodal_rank", "V2 多模态", "#9155b0"], ["rag_rank", "V2 RAG", "#b1551f"],
    ["trend", "V2 上行模型趋势分", "var(--rv-trend)"], ["trend_knn_rank", "有效趋势 KNN", "#2d8099"],
    ["trend_multimodal_rank", "趋势多模态", "#af699b"], ["close", "收盘价", "#815507"],
  ];

  const trendLabels = {active:"参与", excluded:"未参与", disabled:"已停用", unknown:"待核验", missing:"缺研究分"};
  const trendDirection = row => row.trend_direction === 1 ? "上行" : row.trend_direction === -1 ? "下行" : "";
  function strengthLabel(row) {
    if (!Number.isFinite(row.trend_strength)) return row.trend_strength_reason || "暂无技术趋势分";
    const band = Number.isFinite(row.trend_band) ? ` · 趋势线 ${decimals(row.trend_band, 2)} 元` : "";
    return `${score(row.trend_strength)} ${trendDirection(row)}${band}`;
  }

  function modelTrend(row) {
    return row.trend_status === "active" && Number.isFinite(row.trend) ? score(row.trend) : trendLabels[row.trend_status] || "待核验";
  }

  function trendDetail(row) {
    const active = row.trend_status === "active" && Number.isFinite(row.trend);
    const label = active ? `模型趋势分 ${score(row.trend)}` : trendLabels[row.trend_status] || "待核验";
    const detail = active ? `权重 ${pct(row.trend_weight)} · 贡献 ${score(row.trend_contribution)}`
      : row.trend_reason || row.missing_reason || "当日无可核验的趋势分。";
    const marker = detail.includes(label) ? "" : `<b>${h(label)}</b>`;
    return `<time>${h(row.date)}</time> ${marker} ${h(detail)}`;
  }

  function stockPlot(state, rows, day, boundary, trend) {
    if (!rows.length) return note("所选区间没有交易日。");
    const official = state.account?.status === "ready";
    const primary = official ? "account_score" : "score";
    rows = rows.map(row => {
      const account = state.account?.days?.get(row.date);
      return {...row, account_score:account?.score, account_rank:account?.rank,
        trend:row.trend_status === "active" ? row.trend : null,
        trend_knn_rank:row.trend_status === "active" && row.trend_knn_status === "neighbor" ? row.trend_knn_rank : null};
    });
    const width = Math.min(rows.length, state.width || rows.length);
    const start = Math.max(0, Math.min(rows.length - width, state.from || 0));
    const last = start + width - 1;
    const focus = rows.findIndex((row) => row.date === day);
    const cursor = focus >= start && focus <= last ? focus : last;
    const visible = rows.slice(start, last + 1);
    const split = boundary ? visible.findIndex((r) => r.date > boundary) : -1;
    const x = (i) => width === 1 ? 300 : 3 + 594 * (i - start) / (width - 1);
    const hasTrendScore = rows.some(r => Number.isFinite(r.trend));
    const keys = stockLines.filter(([key]) => key === "trend" ? trend || hasTrendScore
      : key === "trend_strength" ? trend && rows.some(r => Number.isFinite(r.trend_strength))
      : key === primary || rows.some(r => Number.isFinite(r[key])));
    const emptyTrend = (key) => key === "trend" && !hasTrendScore;
    const selected = key => (key === primary || state.lines.has(key)) && !emptyTrend(key);
    const active = keys.filter(([key]) => selected(key));
    const isRank = key => ["rank","account_rank"].includes(key);
    const fmt = (key, value) => key === "close" ? decimals(value, 2) : isRank(key) ? count(value)
      : key === "trend_knn_monitor" ? pct(value) : score(value);
    const legend = keys.map(([key, label, color]) =>
      `<button type="button" data-rv-line="${key}" style="--line:${color}" aria-pressed="${selected(key)}"${key === primary || emptyTrend(key) ? " disabled" : ""}>${label}</button>`).join("");
    const readout = (row) => `<time>${h(row.date)}</time>` + active.map(([key, label, color]) =>
      `<span style="color:${color}">${label} <b>${key === "trend" ? modelTrend(row)
        : key === "trend_strength" ? h(strengthLabel(row)) : fmt(key, row[key])}</b></span>`).join("") +
      (selected("score") && row.target === true ? "<b>V2 研究目标</b>" : "") +
      (official && !Number.isFinite(row.account_score) ? "<small>该日没有正式评分</small>" : "") +
      (selected("score") && row.missing_reason ? `<small>V2 · ${h(row.missing_reason)}</small>` : "");
    function trendStrip() {
      if (!trend) return "";
      // Bound each run halfway between the same session centres used by the curves and hitIndex.
      const bands = [];
      let left = 0;
      visible.forEach((row, i) => {
        if (i + 1 < width && visible[i+1].trend_status === row.trend_status) return;
        const right = i + 1 === width ? 600 : x(start + i + .5);
        bands.push(`<rect data-trend="${h(row.trend_status)}" x="${left}" width="${right-left}" height="12"/>`);
        left = right;
      });
      const labels = Object.entries(trendLabels).filter(([key]) => visible.some(r => r.trend_status === key))
        .map(([key,label]) => `<span data-trend="${key}">${label}</span>`).join("");
      const latest = validDay(trend.last)
        ? `<button type="button" data-score-day="${h(trend.last)}">区间最近参与 ${h(trend.last)}</button>`
        : hasTrendScore ? "<span>区间内参与状态待核验</span>" : "<span>趋势专家在该区间内无趋势分</span>";
      return `<div class="rv-frame rv-trend"><div>上行模型</div>
        <svg viewBox="0 0 600 12" preserveAspectRatio="none" role="img" aria-label="趋势专家逐日参与状态">
          ${bands.join("")}<rect class="rv-cursor" x="${x(cursor)}" width="1.5" height="12"/>
        </svg></div>
        <div class="rv-trend-info"><div class="rv-trend-detail">${trendDetail(rows[cursor])}</div>
          <div class="rv-trend-key">${labels}${latest}</div></div>`;
    }
    function frame(series, side = "") {
      const values = visible.flatMap((row) => series.map(([key]) => row[key])).filter(Number.isFinite);
      if (!values.length) return note(`当前视窗暂无${side ? series[0][1] : "评分"}。`);
      const strength = series.some(([key]) => key === "trend_strength" || key === "trend_knn_monitor");
      const top = strength ? 1 : side === "rank" ? Math.min(...values) : Math.max(...values);
      const bottom = strength ? 0 : side === "rank" ? Math.max(...values) : Math.min(...values);
      const y = (v) => top === bottom ? 64 : 6 + (v - top) / (bottom - top) * 116;
      const paths = series.map(([key, , color]) => {
        let path = "", pen = "M";
        visible.forEach((row, i) => {
          if (!Number.isFinite(row[key])) { pen = "M"; return; }
          const point = `${x(start + i).toFixed(2)},${y(row[key]).toFixed(2)}`;
          path += pen + point + (pen === "M" ? "l0,0" : "");
          pen = "L";
        });
        const dashed = key === "trend_multimodal_rank" && state.lines.has("trend");
        const weight = width === 1 ? 6 : key === primary || key === "trend_strength" ? 2.2 : 1.5;
        return `<path data-series="${key}" stroke="${color}" stroke-linecap="round" stroke-width="${weight}"${dashed ? ' stroke-dasharray="4 5"' : ""} d="${path}" vector-effect="non-scaling-stroke"/>`;
      }).join("");
      const marks = side || !selected("score") ? "" : visible.map((row,i) => row.target === true
        ? `<path d="M${x(start + i)},1l-4,6h8Z" fill="var(--amber)"/>` : "").join("");
      const divider = split > 0 && selected("score") ? `<path d="M${x(start + split - .5)},0v128" stroke="var(--muted)" stroke-dasharray="4 3" stroke-width="1"/>` : "";
      return `<div class="rv-frame${side ? " rv-secondary" : ""}">
        <div><span>${fmt(side, top)}</span>${strength ? "<span>0.5000</span>" : ""}<span>${fmt(side, bottom)}</span></div>
        <svg viewBox="0 0 600 128" preserveAspectRatio="none" role="img" aria-label="${series.map(([,name]) => name).join("、")}历史曲线">
          ${strength ? '<line class="rv-zero" x1="0" x2="600" y1="64" y2="64" stroke-dasharray="4 3"/>' : ""}
          ${divider}${paths}${marks}<rect class="rv-cursor" x="${x(cursor)}" width="1.5" height="128"/>
        </svg></div>`;
    }
    state.readChart = (index, container) => {
      const row = rows[index];
      if (!row) return;
      container.querySelector("output").innerHTML = readout(row);
      if (trend) container.querySelector(".rv-trend-detail").innerHTML = trendDetail(row);
      container.querySelectorAll(".rv-cursor").forEach((el) => el.setAttribute("x", x(index)));
      container.querySelector('[data-rv="focus"]').value = index;
    };
    const min = Math.min(8, rows.length);
    const rankLines = active.filter(([key]) => isRank(key));
    const closeLines = active.filter(([key]) => key === "close");
    const overlap = selected("trend") && selected("trend_multimodal_rank") &&
      visible.some(row => Number.isFinite(row.trend) && row.trend === row.trend_multimodal_rank);
    return `<div class="rv-plot rv-stock-plot" data-first="${start}" data-last="${last}" data-cursor="${cursor}">
      <div class="rv-heading"><h3>历史评分变化</h3>
        <div class="rv-zoom">${[["in","放大",width <= min],["out","缩小",width === rows.length],["all","全区间",width === rows.length]].map(
          ([key,label,disabled]) => `<button type="button" data-rv-zoom="${key}"${disabled ? " disabled" : ""}>${label}</button>`).join("")}</div></div>
      <div class="rv-legend">${legend}</div>
      <output>${readout(rows[cursor])}</output>
      ${frame(active.filter(([key]) => key !== "close" && !isRank(key)))}
      ${rankLines.length ? frame(rankLines,"rank") : ""}${trendStrip()}
      ${closeLines.length ? frame(closeLines,"close") : ""}
      <input data-rv="focus" type="range" aria-label="选择评分交易日" min="${start}" max="${last}" value="${cursor}"${width === 1 ? " disabled" : ""}>
      <div class="rv-days"><span>${h(rows[start].date)}</span><span>${h(rows[last].date)}</span></div>
      ${width < rows.length ? `<label class="rv-pan">平移<input type="range" data-rv="pan" min="0" max="${rows.length-width}" value="${start}"></label>` : ""}
      ${overlap ? note("虚线为趋势多模态。仅该分项参与时，上行模型与多模态曲线重合。") : ""}
      ${split > 0 && selected("score") ? note(`竖虚线分隔 V2 开发记录与冻结规则推理，开发期截至 ${boundary}。`) : ""}
      ${note("悬停查看数值，点击曲线或拖动滑块选日。与主图重合的日线可双向定位。" +
        (selected("score") && visible.some((r) => r.target === true) ? " ▲ 表示 V2 研究目标。" : "") +
        (state.lines.has("close") ? " 收盘价使用未复权原价。" : ""))}
    </div>`;
  }

  function trendInputs(r) {
    if (r.trend_status !== "active" || !Number.isFinite(r.trend))
      return r.trend_reason ? note(r.trend_reason) : "";
    const inputs = r.trend_components;
    if (!Number.isFinite(inputs?.knn_weight) || !Number.isFinite(inputs?.multimodal_weight))
      return note("趋势专家已参与，内部评分或权重尚未核验。");
    const {knn_method:method, knn_reason:code, knn_tie_share:share} = inputs;
    const ties = inputs.tied > 0 && inputs.pool >= inputs.tied
      ? ` · KNN 同分 ${count(inputs.tied)} / ${count(inputs.pool)} 只` : "";
    const prediction = inputs.knn_status_reason || (method === "neighbor" ? `近邻预测 · ${count(inputs.knn_neighbor_count)} 个近邻`
      : method === "conditional_fallback" ? "条件分位回退 · 使用相同条件下的历史分位数"
      : code === "missing_features" ? "当日特征不全" : code === "insufficient_history" ? "成熟样本不足"
      : "预测方法未记录，同分无法证明回退");
    const adjustment = inputs.mode === "multi" ? "本版趋势分全部来自多模态，KNN 仅供监测。"
      : {knn_degraded:"KNN 已停用，保留多模态分。", multi_degraded:"多模态已停用，保留 KNN 分。",
      knn_only:"仅 KNN 参与。",multi_only:"仅多模态参与。"}[inputs.reason] || "";
    const ratio = value => pct(value).replace(".00%", "%");
    const warning = share >= .80 ? `<div class="rv-trend-alert">当日趋势 KNN 最大同分组占有效评分的 ${pct(share)}，${inputs.knn_weight===0?"该分项未计入趋势分。":"组内区分能力有限。"}</div>` : "";
    const diagnostics = [["有效样本",inputs.knn_sample_count,count],["最近距离",inputs.knn_nearest_distance,score],
      ["平均距离",inputs.knn_mean_distance,score],["置信度",inputs.knn_confidence,pct],
      ["原始中位数",inputs.knn_raw_q50,pct],["输出中位数",inputs.knn_q50,pct]]
      .filter(([,v])=>Number.isFinite(v)).map(([key,value,fmt])=>[key,fmt(value)]);
    return `<div class="rv-trend-inputs"><strong>趋势专家内部 · ${score(r.trend)}</strong>
      ${inputs.knn_status === "fallback" || method === "conditional_fallback" ? "归档回退值" : "归档 KNN"} ${score(inputs.knn_rank)} × ${ratio(inputs.knn_weight)} + 多模态 ${score(inputs.multimodal_rank)} × ${ratio(inputs.multimodal_weight)}
      <div>${h(prediction)}${ties}</div>${warning}
      ${note(adjustment + "趋势子分按上行样本独立排名。上行模型占 V2 研究分权重 " + pct(r.trend_weight) + "。")}
      ${diagnostics.length ? `<details><summary>趋势 KNN 预测证据</summary>${metrics(diagnostics)}
        ${inputs.max_label_end ? note("训练标签截至 " + inputs.max_label_end) : ""}</details>` : ""}
      <a href="#quality">查看趋势质量与历史同分比例</a></div>`;
  }

  function components(r) {
    const factors = [
      ["KNN", r.knn_rank, r.knn_weight, r.knn_contribution, r.knn_confidence],
      ["多模态", r.multimodal_rank, r.multi_weight, r.multimodal_contribution, r.multi_confidence],
      ["RAG", r.rag_rank, r.rag_weight, r.rag_contribution],
      ...(r.trend_status === "active" ? [["上行模型", r.trend, r.trend_weight, r.trend_contribution]] : []),
    ];
    return title("V2 研究分构成") +
      ScoreContext.contributions(factors) +
      grid(["专家", "输入分", "实际权重", "贡献分", "置信度"],
      factors.map(([name, value, weight, contribution, confidence]) => [
        name, score(value), pct(weight),
        Number.isFinite(contribution) ? score(contribution) : weight === 0 ? "0.0000" :
          Number.isFinite(value) && Number.isFinite(weight) ? score(value * weight) : "—",
        pct(confidence),
      ])) +
      metrics([["KNN 近邻数", count(r.knn_neighbors)], ["KNN 距离", score(r.knn_distance)],
        ["RAG 5 日超额中位数", pct(r.rag_q50)], ["案例平均相似度", score(r.mean_similarity)],
        ...(Number.isFinite(r.rag_neighbors) ? [["RAG 近邻数", count(r.rag_neighbors)]] : [])]);
  }

  function coverage(data) {
    const c = data.coverage;
    if (!c) return "";
    const missing = arr(c.missing);
    const trend = data.source === "v2" && c.trend;
    const days = Number.isFinite(trend?.strength_available)
      ? new Map(arr(data.stock?.history).map(row => [row.date, row])) : null;
    const aligned = days && validDay(c.last) && [c.market_end, c.source_end, trend.strength_last].every(d => d === c.last);
    const incomplete = missing.length || c.available < c.expected || c.end > c.market_end;
    return `<div class="rv-coverage${incomplete ? " rv-partial" : ""}" role="status">
      <strong>V2 研究评分覆盖 ${count(c.available)} / ${count(c.expected)} 日</strong>
      ${days ? `<strong class="rv-strength-count">技术趋势覆盖 ${count(trend.strength_available)} / ${count(trend.expected)} 日</strong>` : ""}
      ${Number.isFinite(trend?.monitor_available) ? `<strong>同股近邻监测 ${count(trend.monitor_available)} / ${count(trend.expected)} 日</strong>` : ""}
      ${trend ? `<strong class="rv-trend-count">模型趋势参与 ${count(trend.available)} / ${count(trend.expected)} 日</strong>` : ""}
      ${aligned ? `<span>行情、V2 研究分与技术趋势均截至 ${h(c.last)}</span>` :
        `<span>行情截至 ${h(c.market_end)}</span>
         <span>V2 研究评分截至 ${h(c.last || "—")}</span><span>来源截至 ${h(c.source_end)}</span>
         ${days && trend.strength_last ? `<span>技术趋势截至 ${h(trend.strength_last)}</span>` : ""}`}
      ${c.reason ? note(c.reason) : ""}</div>` +
      ScoreContext.calendar(data, data.stock?.date, day => {
        const row = days?.get(day);
        return row ? `技术趋势分 ${strengthLabel(row)} · 模型趋势分 ${modelTrend(row)} · 同股近邻上涨占比 ${pct(row.trend_knn_monitor)}` : "";
      });
  }

  function monitorInfo(row) {
    const m = row.trend_knn_monitor_detail;
    if (!m) return row.trend_knn_monitor_reason ? note("同股近邻监测 · " + row.trend_knn_monitor_reason) : "";
    const momentum = {up:"上行", sideways:"震荡", down:"下行"}[row.daily_trend_state] || "待核验";
    const d = row.daily_trend_detail;
    return `<details class="rv-monitor"><summary>同股近邻监测 · ${count(m.neighbor_count)} 个近邻 · 仅供诊断</summary>
      ${note(`在该股近 ${count(m.window)} 个交易日的已知样本中，按距离加权统计相似状态之后 ${count(m.horizon)} 个交易日收盘上涨的比例。该值不参与正式评分与 V2 研究评分。`)}
      ${metrics([["5/20 日动量",momentum], ["近 5 日涨跌",pct(d?.return_5d)], ["近 20 日涨跌",pct(d?.return_20d)],
        ["有效样本",count(m.sample_count)], ["上涨近邻",count(m.positive_count)], ["收益中位数",pct(m.median_return)],
        ["最近距离",score(m.nearest_distance)], ["平均距离",score(m.mean_distance)], ["标签截至",m.max_label_end]])}</details>`;
  }

  function stock(data, state) {
    const r = data.stock;
    const history = arr(r?.history);
    if (r?.stock !== state.symbol || !validDay(r.date) || r.date > state.date || r.date < state.start ||
        (state.focus && r.date !== state.focus) || data.source !== "v2" ||
        (data.coverage && (data.coverage.start !== state.start || data.coverage.end !== state.date)) ||
        history.some((s, i) => !validDay(s.date) || s.date < state.start || s.date > state.date ||
          (i && s.date <= history[i - 1].date))) {
      throw new Error("研究结果与查询股票、区间或来源不符，请重新核对。");
    }
    const cases = arr(r.cases).filter((s) => validDay(s.date) && s.date < r.date);
    const hasStrength = Number.isFinite(data.coverage?.trend?.strength_available);
    const strength = Number.isFinite(r.trend_strength);
    return coverage(data) +
      title(`${h(r.stock)} · ${h(r.date)}${r.regime && r.regime !== data.source_label ? " · " + h(r.regime) : ""}`) +
      metrics([["V2 研究分", score(r.score)], ["V2 研究排名", ScoreContext.rank(r)+(r.eligible?" / "+count(r.eligible):"")],
        ...(hasStrength ? [["技术趋势分", strength ? `${score(r.trend_strength)} ${trendDirection(r)}` : "暂缺"],
          ["同股近邻上涨占比",pct(r.trend_knn_monitor)], ["上行模型趋势分", modelTrend(r)], ["上行模型权重",pct(r.trend_weight)]] : [])]) +
      (hasStrength ? `<details class="rv-strength-info"><summary>${strength && Number.isFinite(r.trend_band)
        ? "SuperTrend 趋势线 " + decimals(r.trend_band,2) + " 元" : h(r.trend_strength_reason || "趋势线暂缺")} · 技术趋势分以 0.5 为中线，独立于模型评分</summary>
        ${note("收盘价高于趋势线时技术趋势分大于 0.5，低于趋势线时小于 0.5。趋势线按当日原价显示。")}
        ${note("技术趋势分 = 0.5 + 0.5 × 价差 ÷（价差绝对值 + ATR）。价差为后复权收盘价减同口径趋势线，ATR 为平均真实波幅。")}
        ${note("上行模型仅在满足上行筛选等条件时参与 V2 研究分。")}</details>` : "") +
      monitorInfo(r) +
      (r.rank_to>r.rank_from ? note("并列范围按未取整分数计算，实际顺序沿用原模型。") : "") +
      (r.reason ? note(r.reason) : "") +
      stockPlot(state, history, r.date, data.development_end, data.coverage?.trend) +
      (!hasStrength || r.trend_status === "active" ? trendInputs(r) : "") +
      (Number.isFinite(r.score) ? components(r) : "") +
      (arr(r.structure).length ? title("结构与量价依据") + metrics(r.structure.map((row) => [row.label, row.value])) : "") +
      title("历史相似案例") +
      (cases.length && r.rag_weight === 0 ? note("当日 RAG 权重为 0，以下案例仅供对照，未计入 V2 研究分。") : "") +
      (cases.length ? grid(["股票", "案例日", "相似度", "5 日绝对收益", "5 日超额收益"],
        cases.map((s) => [h(s.stock), h(s.date), score(s.similarity), pct(s.net_return), pct(s.excess_return)])) +
        (cases.some((s) => !Number.isFinite(s.similarity)) ? note("未核实逐条相似度的案例以横线标记。") : "")
        : note("此日及此来源没有可展示的成熟案例。")) +
      note("调仓目标与成交分别核验。实际成交见对应回测账本，未来路径可在主图单独执行 Kronos 预测。");
  }

  function render(data, key, state) {
    const heading = key === "market" ? `V2 市场状态融合 · 评分截至 ${text(data.source_end)}`
      : key === "stock" ? (data.model_id ? "模型 " + data.model_id : "历史个股研究") : `开发窗 · ${range(data)}`;
    const content = key === "expert" ? expert(data, state)
      : key === "backtest" ? compare(data, state) + stability(data.stability, state)
      : key === "market" ? market(data, state) : stock(data, state);
    const identity = [["研究运行", data.run_id], ["来源专家", data.source_run_id], ["模型", data.model_id],
      ["模型版本", data.model_version], ["延伸评分", data.extension_run_id], ["盘后评分", data.tail_run_id], ["策略包", data.package_id]]
      .filter(([, value]) => value);
    const scope = window.RoundWinner?.enabled ? "只读研究结果，执行账户和回测设置保持不变。" : "只读研究结果，不改变生产版本、回测设置或独立确认。";
    return `<div class="rv-intro"><strong>${h(heading)}</strong>${key === "stock"
      ? "V2 仅供个股研究，持仓与调仓以收盘报告为准。" : scope}</div>` +
      content + arr(data.notes).map(note).join("") +
      (identity.length ? `<details class="rv-origin"><summary>研究来源</summary><dl class="metrics">` +
        identity.map(([label, id]) => identityMetric(label, id)).join("") + `</dl></details>` : "");
  }

  for (const panel of document.querySelectorAll(".research-v2")) {
    const body = panel.querySelector(".rv-body");
    const key = panel.id.slice("research-v2-".length);
    const isStock = key === "stock";
    const isMarket = key === "market";
    const state = { metric: "nav", experimentCost: "double", offsetCost: "double" };
    if (isStock) Object.assign(state, {follow: true});
    let request = null, data = null, linkedRun = null;

    function cancel() {
      request?.abort();
      request = null;
      data = null;
      state.account = null;
      state.readChart = null;
      body.setAttribute("aria-busy", "false");
    }

    function picker() {
      if (!isStock || !state.symbol) return "";
      return `<form class="rv-date">
        <div class="field rv-source">个股研究<strong>V2 市场状态融合</strong></div>
        <label class="rv-follow"><input type="checkbox" data-rv="follow" ${state.follow ? "checked" : ""}>跟随主图区间</label>
        <div class="rv-period">
          <label class="field">评分开始日<input type="date" data-rv="start" required value="${h(state.start)}"></label>
          <label class="field">研究截止日<input type="date" data-rv="date" required ${state.reportDate?'max="'+h(state.reportDate)+'"':""} value="${h(state.date)}"></label>
          <button type="submit" class="button button-quiet">查询</button>
        </div>
      </form>`;
    }

    function fail(message, result = {}, extra = "") {
      const reload = message?.includes("工作台已更新");
      const reason = result.coverage?.reason === message ? "当前区间暂无评分。" : message;
      body.innerHTML = accountHeader(state, state.focus || state.date) + picker() + coverage(result) + `<div class="rv-error" role="status">${h(reason)}
        <button type="button" class="button button-quiet" ${reload ? "data-rv-reload" : "data-rv-retry"}>${reload ? "重新载入" : "重试"}</button></div>` + extra;
    }

    function versionChanged() {
      const header = accountHeader(state, state.focus || state.date);
      cancel();
      body.innerHTML = header + `<div class="rv-error" role="status">研究版本已变化，无法继续核对来源榜单。
        <button type="button" class="button button-quiet" data-rv-latest>查看最新研究</button></div>`;
    }

    function draw() {
      const calendar = body.querySelector(".score-calendar");
      const offset = calendar?.open ? calendar.querySelector(".score-months")?.scrollTop : null;
      if (isStock && data.status !== "ready") {
        fail(data.message || "V2 个股研究暂不可用。", data, stockPlot(state, data.stock.history, data.stock.date));
      } else {
        body.innerHTML = (isStock ? accountHeader(state, data.stock.date) : "") + picker() + render(data, key, state);
      }
      if (isStock && offset!=null && body.querySelector(".score-calendar")) {
        body.querySelector(".score-calendar").open=true;
        body.querySelector(".score-months").scrollTop=offset;
      }
      if (key === "backtest" && body.querySelector) {
        const el = body.querySelector(".rv-ledger");
        const {primary, experimentCost} = state;
        const run = data.run_id;
        el?.addEventListener("toggle", () => loadLedger(el, run, primary, experimentCost));
      }
    }

    function selectDay(day, fromChart = false, recenter = false) {
      if (!data || !validDay(day) || !data.stock.history.some((row) => row.date === day)) return;
      if (!fromChart) document.dispatchEvent(new CustomEvent("khquant:score-day", {
        detail: { symbol: state.symbol, date: day },
      }));
      if (data.stock.date === day && !request) return;
      state.focus = day;
      if ((fromChart || recenter) && state.width) {
        const index = data.stock.history.findIndex((r) => r.date === day);
        state.from = Math.max(0, index - Math.floor(state.width / 2));
      }
      void load(true);
    }

    function hitIndex(event, svg) {
      const {first, last} = svg.closest(".rv-plot").dataset;
      const rect = svg.getBoundingClientRect();
      const fraction = ((event.clientX - rect.left) / rect.width * 600 - 3) / 594;
      return Number(first) + Math.round(Math.max(0, Math.min(1, fraction)) * (last - first));
    }

    function stockClick(event) {
      const session=event.target.closest("[data-score-day]");
      if(session) {selectDay(session.dataset.scoreDay,false,true);return;}
      const svg = event.target.closest(".rv-stock-plot svg");
      if (svg) {
        selectDay(data.stock.history[hitIndex(event, svg)].date);
        return;
      }
      const line = event.target.closest("[data-rv-line]")?.dataset.rvLine;
      const zoom = event.target.closest("[data-rv-zoom]")?.dataset.rvZoom;
      if (line) {
        if (state.lines.has(line)) state.lines.delete(line);
        else state.lines.add(line);
      } else if (zoom) {
        const plot = event.target.closest(".rv-plot");
        const {first, last} = plot.dataset;
        const total = data.stock.history.length;
        const count = last - first + 1;
        const center = Number(plot.querySelector('[data-rv="focus"]').value);
        state.width = zoom === "all" ? total : Math.min(total, Math.max(8, Math.round(count * (zoom === "in" ? .5 : 2))));
        state.from = Math.max(0, Math.min(total - state.width, center - Math.floor(state.width / 2)));
      } else return;
      draw();
      body.querySelector(line ? `[data-rv-line="${line}"]` : `[data-rv-zoom="${zoom}"]`)?.focus({preventScroll:true});
    }

    async function load(keepPlot = false) {
      if (keepPlot === true) request?.abort();
      else cancel();
      if (!panel.open || panel.closest(".page")?.hidden) return;
      if (isMarket && !state.market) {
        body.innerHTML = note("等待市场交易日核验。");
        return;
      }
      if (isStock && !state.symbol) {
        body.innerHTML = note("等待当前股票及对应的历史交易日。");
        return;
      }
      body.setAttribute("aria-busy", "true");
      if (keepPlot !== true) body.innerHTML = picker() + `<p class="rv-note" role="status">正在核对研究归档…</p>`;
      const controller = request = new AbortController();
      const params = {symbol:state.symbol, start:state.start, date:state.date, source:"v2"};
      if (state.focus) params.focus = state.focus;
      const marketParams = isMarket && {market_date:state.market.date};
      if (isMarket && state.market.industry) marketParams.industry = state.market.industry;
      const query = isStock || isMarket ? `?${new URLSearchParams(isMarket ? marketParams : params)}` : "";
      try {
        const unavailable = error => ({status:"unavailable", message:error.message});
        const [result, account] = await Promise.all([
          api(`/api/expert/research-v2${query}`, {signal:controller.signal}).catch(unavailable),
          isStock ? accountScores(state, controller.signal).catch(unavailable) : null,
        ]);
        if (controller !== request) return;
        if (keepPlot === true && account?.status === "ready" && state.account?.status === "ready" &&
            ["report_run","report_account","report_date","ledger_run_id","model_id","package_id"].some(k=>account[k]!==state.account[k])) {
          state.account = null;
          data = null;
          state.focus = null;
          fail("收盘报告版本已变化，请重新查询该区间。");
          return;
        }
        state.account = account;
        if (linkedRun && (result.run_id || result.status === "ready") &&
            (result.run_id !== linkedRun || (state.extension && result.extension_run_id !== state.extension) ||
              (state.tail && result.tail_run_id !== state.tail))) {
          versionChanged();
          return;
        }
        if (result.status !== "ready") {
          if (account?.status === "ready") {
            data = {...result, stock:{date:state.focus || state.date, history:account.history.map(({date}) => ({date}))}};
            draw();
            return;
          }
          data = null;
          fail(result.message || "暂无可核验的研究归档。", result);
          return;
        }
        if (keepPlot === true && data?.status === "ready" && state.run && (result.run_id !== state.run || result.model_id !== data?.model_id ||
            result.package_id !== data?.package_id || result.tail_run_id !== data?.tail_run_id ||
            result.extension_run_id !== data?.extension_run_id)) {
          data = null;
          state.focus = null;
          fail("评分版本已变化，请重新查询该区间。");
          return;
        }
        state.run = result.run_id;
        data = result;
        draw();
      } catch (error) {
        if (controller === request) {
          data = null;
          fail(error.message);
        }
      } finally {
        if (controller === request) {
          request = null;
          body.setAttribute("aria-busy", "false");
        }
      }
    }

    panel.addEventListener("toggle", load);
    panel.addEventListener("submit", (event) => {
      event.preventDefault();
      const start = event.target.querySelector('[data-rv="start"]');
      const end = event.target.querySelector('[data-rv="date"]');
      end.setCustomValidity(start.value > end.value ? "开始日期不能晚于截止日。" : "");
      if (!end.reportValidity()) return;
      state.start = start.value;
      state.date = end.value;
      if (state.start !== state.context.start || state.date !== state.context.end) state.follow=false;
      state.focus = state.width = state.from = null;
      load();
    });
    panel.addEventListener("click", (event) => {
      if (event.target.closest("[data-rv-retry]")) load();
      if (event.target.closest("[data-rv-reload]")) location.reload();
      const scope = event.target.closest("[data-rv-scope]");
      if (isMarket && scope && data) {
        state.byIndustry = scope.dataset.rvScope === "industry";
        draw();
      }
      if (event.target.closest("[data-rv-latest]")) {
        linkedRun = null;
        load();
      }
      if (isStock && data) stockClick(event);
    });
    panel.addEventListener("change", (event) => {
      const field = event.target, name = field.dataset.rv;
      if (isStock && name === "follow") {
        state.follow = field.checked;
        if (!state.follow) return;
        state.start = state.context.start;
        state.date = state.context.end;
        state.focus = state.width = state.from = null;
        load();
        return;
      }
      if (isStock && data && name === "pan") {
        state.from = field.valueAsNumber;
        const rows = data.stock.history;
        const selected = rows.findIndex(row=>row.date===data.stock.date);
        const next = Math.max(state.from,Math.min(selected,state.from+state.width-1));
        if(next===selected)draw();
        else selectDay(rows[next].date);
        return;
      }
      if (isStock && data && name === "focus") {
        selectDay(data.stock.history[field.valueAsNumber]?.date);
        return;
      }
      if (!["primary", "reference", "metric", "experimentCost", "offsetCost"].includes(name)) return;
      if (data) {
        state[name] = field.value;
        draw();
        body.querySelector(`[data-rv="${name}"]`)?.focus({preventScroll:true});
      }
    });
    panel.addEventListener("input", (event) => {
      const name = event.target.dataset.rv;
      if (isStock && (name === "date" || name === "start")) {
        state.follow = false;
        body.querySelector('[data-rv="follow"]').checked = false;
        body.querySelector('[data-rv="date"]').setCustomValidity("");
      }
      const plot = event.target.closest(".rv-plot");
      if (plot && name !== "pan") state.readChart?.(event.target.valueAsNumber, plot);
    });
    if (isStock) {
      window.addEventListener("khquant:policy", () => {
        if (data && !request && panel.open) draw();
      });
      let publication = null;
      document.addEventListener("khquant:stock-score", ({detail}) => {
        const next = [detail.base_run_id, detail.model_id, detail.date, detail.status].join("/");
        if (next === publication) return;
        if (!panel.open || panel.closest(".page")?.hidden || !state.symbol) {
          publication = next;
          return;
        }
        if (linkedRun && linkedRun !== detail.base_run_id) {
          publication = next;
          versionChanged();
          return;
        }
        // Never discard a date range the user has typed but not submitted.
        if (["start", "date"].some(key => {
          const input = body.querySelector(`[data-rv="${key}"]`);
          return input && input.value !== state[key];
        })) return;
        publication = next;
        if (data?.run_id === detail.base_run_id && data.model_id === detail.model_id &&
            data.coverage?.source_end === detail.date) return;
        void load();
      });
      panel.addEventListener("pointermove", (event) => {
        const svg = event.target.closest(".rv-stock-plot svg");
        if (svg) state.readChart?.(hitIndex(event, svg), svg.closest(".rv-plot"));
      });
      panel.addEventListener("pointerout", (event) => {
        const svg = event.target.closest(".rv-stock-plot svg");
        if (!svg || svg.contains(event.relatedTarget)) return;
        const container = svg.closest(".rv-plot");
        state.readChart?.(Number(container.dataset.cursor), container);
      });
      document.addEventListener("khquant:stock-day", ({detail}) => {
        if (panel.open && detail?.symbol === state.symbol) selectDay(detail.date, true);
      });
      document.addEventListener("khquant:stock-chart-context", ({detail}) => {
        const available = validSymbol(detail?.symbol) && validDay(detail?.start) && validDay(detail?.end);
        if (!available) {
          state.symbol = null;
          load();
          return;
        }
        const marketLink = new URLSearchParams(location.hash.split("?")[1]);
        const fromMarket = marketLink.get("research_v2") === "1" && marketLink.get("symbol") === detail.symbol;
        const version = fromMarket ? marketLink.get("research_run") : null;
        const extension = fromMarket && marketLink.get("research_extension");
        const tail = fromMarket && marketLink.get("research_tail");
        const metric = detail.report && marketLink.get("score_metric");
        if (metric && !panel.closest(".page")?.hidden) panel.open = true;
        // Unbound archive links must not silently acquire another edition of that day's report.
        const unbound = !detail.report && (marketLink.has("market_date") || marketLink.has("report_date") ||
          marketLink.has("report_account") || (marketLink.has("intent_id") && marketLink.has("end")));
        const accountKey = JSON.stringify([detail.report, detail.replay, unbound]);
        const changed = detail.symbol !== state.context?.symbol || version !== state.context?.linkedRun ||
          metric !== state.context?.metric || extension !== state.extension || tail !== state.tail ||
          fromMarket !== state.context?.fromMarket || accountKey !== state.context?.accountKey;
        linkedRun = version;
        state.extension = extension;
        state.tail = tail;
        state.symbol = detail.symbol;
        state.context = { symbol: detail.symbol, start: detail.start, end: detail.end, linkedRun, fromMarket, accountKey, metric,
          report:detail.report, replay:detail.replay, unbound };
        state.reportDate = detail.report?.date;
        if (changed) {
          state.follow = true;
          state.lines = new Set(["account_score", "account_rank", "trend_strength"]);
        }
        if (state.follow) {
          state.start = detail.start;
          state.date = detail.end;
        }
        state.focus = state.width = state.from = null;
        load();
      });
    } else if (isMarket) {
      window.addEventListener("khquant:market-context", ({detail}) => {
        state.market = validDay(detail?.date) ? detail : null;
        void load();
      });
      let publication;
      document.addEventListener("khquant:stock-score", ({detail}) => {
        const next = [detail.base_run_id, detail.model_id, detail.date, detail.status].join("/");
        if (publication !== next && state.market && !request &&
            (data?.run_id !== detail.base_run_id || data?.source_end !== detail.date)) void load();
        publication = next;
      });
    } else {
      $("#refresh").addEventListener("click", load);
    }
    function enterPage() {
      if (isStock) {
        const route = new URLSearchParams(location.hash.split("?")[1]);
        const fromMarket = !panel.closest(".page")?.hidden && route.get("research_v2") === "1";
        linkedRun = fromMarket ? route.get("research_run") : null;
        if (fromMarket || (!panel.closest(".page")?.hidden && route.get("study")==="repair")) panel.open = true;
      }
      if (panel.closest(".page")?.hidden) cancel();
      else if (panel.open && !isStock && !isMarket) load();
    }
    window.addEventListener("hashchange", enterPage);
    enterPage();
  }
})();
