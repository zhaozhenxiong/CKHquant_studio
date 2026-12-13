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
  const flag = (value) => value === true ? "是" : value === false ? "否" : "—";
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

  function link(stock, date, run) {
    if (!validSymbol(stock) || !validDay(date)) return h(stock);
    const q = new URLSearchParams({symbol: stock, end: date, research_v2: "1"});
    if (run) q.set("research_run", run);
    return `<a class="table-button" href="#stock-chart?${h(q)}">${h(stock)}</a>`;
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

  function market(data) {
    const m = data.market;
    if (!validDay(m?.date)) return note("尚无已核验的研究截面。");
    return title(`${m.date} · ${text(m.regime)}`) +
      note("此处使用研究日的历史评分，独立于页面上方的行情日及所选回测。选择股票可查看同日依据。") +
      metrics([["KNN 权重", pct(m.knn_weight)], ["多模态权重", pct(m.multi_weight)],
        ["RAG 权重", pct(m.rag_weight)], ["趋势权重", pct(m.trend_weight)], ["RAG 覆盖", pct(m.coverage)]]) +
      title("研究候选排名") + grid(["股票", "排名", "综合分"],
        arr(m.top).map((r) => [link(r.stock, m.date, data.run_id), count(r.rank), score(r.score)]));
  }

  function components(r) {
    const factors = [
      ["KNN", r.knn_rank, r.knn_weight, r.knn_confidence],
      ["多模态", r.multimodal_rank, r.multi_weight, r.multi_confidence],
      ["RAG", r.rag_rank, r.rag_weight],
      ["趋势", r.trend, r.trend_weight],
    ];
    return title("市场状态融合") + grid(["专家", "输入分", "实际权重", "贡献分", "置信度"],
      factors.map(([name, value, weight, confidence]) => [
        name, score(value), pct(weight),
        weight === 0 ? "0.0000" : Number.isFinite(value) && Number.isFinite(weight) ? score(value * weight) : "—",
        pct(confidence),
      ])) +
      metrics([["KNN 近邻数", count(r.knn_neighbors)], ["KNN 距离", score(r.knn_distance)],
        ["RAG 5 日超额中位数", pct(r.rag_q50)], ["案例平均相似度", score(r.mean_similarity)]]);
  }

  function stock(data, state) {
    const r = data.stock;
    if (r?.stock !== state.symbol || !validDay(r.date) || r.date > state.date) {
      throw new Error("研究结果与查询股票或截止日不符，请重新核对。");
    }
    const history = arr(r.history).filter((s) => validDay(s.date) && s.date <= r.date);
    const cases = arr(r.cases).filter((s) => validDay(s.date) && s.date < r.date);
    return title(`${r.stock} · ${r.date} · ${text(r.regime)}`) +
      (state.date > r.date ? note(`查询截至 ${state.date}，实际可用的研究评分截至 ${r.date}。`) : "") +
      metrics([["综合分", score(r.score)], ["全池排名", count(r.rank)], [`评分前 ${count(r.top_n)}`, flag(r.selected)], ["调仓目标", flag(r.target)]]) +
      (r.reason ? note(r.reason) : "") +
      note("评分排名、调仓目标和实际成交是三种不同的记录。成交请查看所选回测的账本。") +
      components(r) +
      (history.length ? title("历史评分变化") + plot(state, history.map((s) => ({date:s.date, values:[s.score]})), ["综合分"], false) : "") +
      (arr(r.structure).length ? title("结构与量价依据") + metrics(r.structure.map((row) => [row.label, row.value])) : "") +
      title("历史相似案例") + (cases.length ? grid(["股票", "案例日", "相似度", "5 日绝对收益", "5 日超额收益"],
        cases.map((s) => [h(s.stock), h(s.date), score(s.similarity), pct(s.net_return), pct(s.excess_return)])) +
        (cases.some((s) => !Number.isFinite(s.similarity)) ? note("未核实逐条相似度的案例以横线标记。") : "")
        : note("该交易日无可展示的成熟案例。"));
  }

  function render(data, key, state) {
    const heading = key === "stock" ? "历史个股研究" : `开发窗 · ${range(data)}`;
    const content = key === "expert" ? expert(data, state)
      : key === "backtest" ? compare(data, state) + stability(data.stability, state)
      : key === "market" ? market(data) : stock(data, state);
    const identity = [["研究运行", data.run_id], ["来源专家", data.source_run_id], ["模型", data.model_id]]
      .filter(([, value]) => value);
    return `<div class="rv-intro"><strong>${h(heading)}</strong>只读研究结果，不改变生产版本、回测设置或独立确认。</div>` +
      content + arr(data.notes).map(note).join("") +
      (identity.length ? `<details class="rv-origin"><summary>研究来源</summary><dl class="metrics">` +
        identity.map(([label, id]) => identityMetric(label, id)).join("") + `</dl></details>` : "");
  }

  for (const panel of document.querySelectorAll(".research-v2")) {
    const body = panel.querySelector(".rv-body");
    const key = panel.id.slice("research-v2-".length);
    const isStock = key === "stock";
    const state = { metric: "nav", experimentCost: "double", offsetCost: "double" };
    let request = null, data = null, linkedRun = null;

    function cancel() {
      request?.abort();
      request = null;
      data = null;
      state.readChart = null;
      body.setAttribute("aria-busy", "false");
    }

    function picker() {
      return isStock && state.symbol ? `<form class="rv-date"><label class="field">研究截止日
        <input type="date" data-rv="date" required max="${h(state.max)}" value="${h(state.date)}"></label>
        <button type="submit" class="button button-quiet">查询</button></form>` : "";
    }

    function fail(message) {
      const reload = message?.includes("工作台已更新");
      body.innerHTML = picker() + `<div class="rv-error" role="status">${h(message)}
        <button type="button" class="button button-quiet" ${reload ? "data-rv-reload" : "data-rv-retry"}>${reload ? "重新载入" : "重试"}</button></div>`;
    }

    function draw() {
      body.innerHTML = picker() + render(data, key, state);
      if (key === "backtest" && body.querySelector) {
        const el = body.querySelector(".rv-ledger");
        const {primary, experimentCost} = state;
        const run = data.run_id;
        el?.addEventListener("toggle", () => loadLedger(el, run, primary, experimentCost));
      }
    }

    async function load() {
      cancel();
      if (!panel.open || panel.closest(".page")?.hidden) return;
      if (isStock && !state.symbol) {
        body.innerHTML = note("等待当前股票及对应的历史交易日。");
        return;
      }
      body.setAttribute("aria-busy", "true");
      body.innerHTML = `<p class="rv-note" role="status">正在核对研究归档…</p>`;
      const controller = request = new AbortController();
      const query = isStock ? `?${new URLSearchParams({symbol:state.symbol, date:state.date})}` : "";
      try {
        const result = await api(`/api/expert/research-v2${query}`, {signal:controller.signal});
        if (controller !== request) return;
        if (result.status !== "ready") {
          fail(result.message || "暂无可核验的研究归档。");
          return;
        }
        if (linkedRun && linkedRun !== result.run_id) {
          body.innerHTML = `<div class="rv-error" role="status">研究版本已变化，无法继续核对来源榜单。
            <button type="button" class="button button-quiet" data-rv-latest>查看最新研究</button></div>`;
          return;
        }
        data = result;
        draw();
      } catch (error) {
        if (controller === request) {
          data = null;
          fail(error.message);
        }
      } finally {
        if (controller === request) body.setAttribute("aria-busy", "false");
      }
    }

    panel.addEventListener("toggle", load);
    panel.addEventListener("submit", (event) => {
      event.preventDefault();
      state.date = event.target.querySelector('[data-rv="date"]').value;
      load();
    });
    panel.addEventListener("click", (event) => {
      if (event.target.closest("[data-rv-retry]")) load();
      if (event.target.closest("[data-rv-reload]")) location.reload();
      if (event.target.closest("[data-rv-latest]")) {
        linkedRun = null;
        load();
      }
    });
    panel.addEventListener("change", (event) => {
      const field = event.target, name = field.dataset.rv;
      if (!["primary", "reference", "metric", "experimentCost", "offsetCost"].includes(name)) return;
      if (data) {
        state[name] = field.value;
        draw();
        body.querySelector(`[data-rv="${name}"]`)?.focus({preventScroll:true});
      }
    });
    panel.addEventListener("input", (event) => {
      const plot = event.target.closest(".rv-plot");
      if (plot) state.readChart?.(event.target.valueAsNumber, plot);
    });
    if (isStock) {
      document.addEventListener("khquant:stock-chart-context", ({detail}) => {
        const available = validSymbol(detail?.symbol) && validDay(detail?.date);
        state.symbol = available ? detail.symbol : null;
        state.date = state.max = available ? detail.date : null;
        load();
      });
    } else {
      $("#refresh").addEventListener("click", load);
    }
    function enterPage() {
      if (isStock) {
        const route = new URLSearchParams(location.hash.split("?")[1]);
        const fromMarket = !panel.closest(".page")?.hidden && route.get("research_v2") === "1";
        linkedRun = fromMarket ? route.get("research_run") : null;
        if (fromMarket) panel.open = true;
      }
      if (panel.closest(".page")?.hidden) cancel();
      else if (panel.open && !isStock) load();
    }
    window.addEventListener("hashchange", enterPage);
    enterPage();
  }
})();
