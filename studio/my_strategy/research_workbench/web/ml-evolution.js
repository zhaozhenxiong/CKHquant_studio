"use strict";

// The development study has a separate clock. Never attach its scores to an account or a pinned report.
(() => {
  const evaluation = $("#expert-view-evaluation");
  if (!evaluation) return;
  const center = document.createElement("section");
  center.id = "ml-evolution";
  center.setAttribute("aria-labelledby", "ml-title");
  center.className = "panel";
  evaluation.prepend(center);
  const strip = document.createElement("aside");
  strip.className = "ml-context";
  strip.setAttribute("aria-label", "策略进化研究摘要");
  const link = '<a href="#expert?tab=evaluation">策略进化中心 →</a>';
  const path = "/api/ml-evolution";
  const status = data => ({
    ready:"开发复验完成", unverified:"待核验", blocked:"已阻塞", failed:"研究失败",
    starting:"正在启动", running:"研究中", pending:"待运行",
  })[data.status] || "状态未知";
  const busy = data => ["starting", "running"].includes(data.status);
  const message = value => `<p class="ml-note">${h(value)}</p>`;
  const delta = value => {
    const v = num(value);
    if (!Number.isFinite(v)) return "—";
    if (v && Math.abs(v) < .000001) return `${v > 0 ? "增加" : "减少"}不足 0.01 个基点`;
    const bps = v !== 0 && Math.abs(v) < .00005;
    return `${v > 0 ? "+" : ""}${decimals(v * (bps ? 10000 : 100),2)} 个${bps ? "基点" : "百分点"}`;
  };
  const winners = data => arr(data.profiles).filter(p => p.id !== "A0" && !p.same_as && p.qualified);
  const period = item => item?.start && item?.end ? `${item.start} 至 ${item.end}` : "开发期";
  const swapReady = swap => swap && (!swap.status || swap.status === "ready");
  const modelName = id => ({base:"原模型", ridge:"岭回归", lgb:"LightGBM 回归", rank:"LambdaRank", tcn:"TCN 时序卷积"})[
    String(id).replace(/\d+$/, "")] || id;
  const modelLabel = id => `${modelName(id)} ${String(id).match(/\d+$/)?.[0] || ""} 日`;
  const headline = data => {
    const selected = winners(data).find(p => p.id === data.winner);
    if (selected) return `开发优选 · ${selected.label || selected.id}`;
    return winners(data).length ? `${winners(data).length} 个方案通过开发复验` : "暂无通过复验的候选";
  };
  const locked = params => ["run", "run_id", "revision", "report_run", "backtest_run", "candidate_run", "study",
    "source_run", "market_run", "model_version", "model_id", "close_run", "package_id"].some(key => params.has(key));
  const params = () => new URLSearchParams(location.hash.split("?")[1]);
  const historicalMarket = () => locked(params()) || params().has("date") || params().get("mode") === "archive";
  const field = (label, value, caption) =>
    `<div><dt>${h(label)}</dt><dd>${h(value)}</dd><small>${h(caption)}</small></div>`;
  const gauge = (label, v) => `<span class="ml-gauge">${h(label)}${Number.isFinite(num(v)) && v >= 0 && v <= 1
    ? `<meter min="0" max="1" value="${num(v)}" aria-label="${h(label)}"></meter><b>${pct(v)}</b>` : " 暂缺"}</span>`;
  const anomaly = item => item.anomaly === true ? "检测到异常" : item.anomaly === false ? "未检出异常" : "异常待核验";
  const driftRows = item => Object.entries(item?.expert_drift || {}).map(([key,value]) => {
    const [name, metric] = key.split("_");
    return [h(({knn:"KNN",multi:"多模态",rag:"RAG"})[name] || name),
      metric === "missing" ? "缺少评分" : "最大同分占比", pct(value.current), pct(value.reference),
      pct(value.limit), count(value.days)];
  });

  function regime(item, compact = false) {
    const p = item?.probabilities;
    if (!p || !isoDate.test(item.date)) return "";
    if (compact) {
      return `${h(item.date)} · 上涨 ${pct(p.up)} / 震荡 ${pct(p.sideways)} / 下跌 ${pct(p.down)} · 次日状态切换概率 ${pct(item.transition_probability)} · ${anomaly(item)}`;
    }
    const drift = driftRows(item);
    return `<h3>市场状态概率 · ${h(item.date)} 开发模拟</h3>
      <div class="ml-weights">${gauge("上涨",p.up)}${gauge("震荡",p.sideways)}${gauge("下跌",p.down)}</div>` +
      message(`次日状态切换概率 ${pct(item.transition_probability)}。研究日${anomaly(item)}，共 ${count(item.days)} 个观察日，${count(item.anomaly_days)} 个异常日。`) +
      (drift.length ? '<details class="ml-rank"><summary>专家评分缺口与同分监测</summary>' +
        scrollTable([["专家"],["指标"],["期末占比","numeric"],["训练中位数","numeric"],
          ["预警阈值","numeric"],["超出天数","numeric"]],drift) + "</details>" : "");
  }

  function historyChart(rows, names, label) {
    if (!Array.isArray(rows) || rows.length < 2) return "";
    const colors = ["var(--teal)", "#9567cf", "#d98a2c"];
    const series = Object.entries(names);
    const line = series.map(([key], i) => {
      let command = "M", d = "";
      rows.forEach((row, j) => {
        if (!Number.isFinite(row[key])) { command = "M"; return; }
        const x = (j * 600 / (rows.length - 1)).toFixed(1);
        const y = (100 * (1 - row[key])).toFixed(1);
        d += command + x + " " + y + " ";
        command = "L";
      });
      return `<path d="${d}" fill="none" stroke="${colors[i]}" stroke-width="2" vector-effect="non-scaling-stroke"/>`;
    }).join("");
    const legend = series.map(([,name], i) =>
      `<span><i style="background:${colors[i]}"></i>${h(name)}</span>`).join("");
    return `<details class="ml-history"><summary>${h(label)} · ${rows.length} 日</summary>
      <div class="ml-legend">${legend}</div>
      <svg role="img" aria-label="${h(label)}，取值范围 0 到 100%，虚线为 50%" viewBox="0 -3 600 106" preserveAspectRatio="none">
      <path d="M0 50H600" stroke="currentColor" stroke-opacity=".4" stroke-dasharray="4,4"/>${line}</svg>
      <div class="ml-axis"><span>${h(rows[0].date)}</span><span>0 至 100% · 虚线 50%</span><span>${h(rows.at(-1).date)}</span></div>
    </details>`;
  }

  function decisions(data) {
    if (!arr(data.profiles).length) return message("本轮尚无同窗复验账本。");
    const rows = data.profiles.map(p => {
      const qualifier = p.id === "A0" ? "定期调仓基准" : p.same_as ? "重复路径" :
        p.qualified === true ? (p.id === data.winner ? "开发优选" : "通过复验") :
          p.qualified === false ? "未通过" : "待核验";
      const recipe = data.search?.proposals?.[p.id];
      const evidence = [
        p.same_as && `与${data.profiles.find(item => item.id === p.same_as)?.label || p.same_as}的成交路径相同。`,
        ...arr(p.reasons),
        recipe && `${modelLabel(recipe.model)}权重 ${pct(recipe.weight)}，${recipe.other === "A0" ? "定期基准" : "在线加权"} ${pct(1 - recipe.weight)}，${recipe.risk ? "启用" : "关闭"}协方差约束`,
        p.interval && p.id !== "A0" && `默认起点净收益差的 95% 配对区块区间为 ${delta(p.interval.ci95_low)} 至 ${delta(p.interval.ci95_high)}`,
        p.score != null && `相对基准综合得分 ${decimals(p.score,2)}`,
        p.sharpe != null && `夏普 ${decimals(p.sharpe,2)} · Calmar ${decimals(p.calmar,2)} · 市场状态胜率 ${pct(p.regime_win)}`,
      ].filter(Boolean);
      const reasons = evidence.length
        ? `<details><summary>${h(qualifier)}</summary>${evidence.map(line => `<p>${h(line)}</p>`).join("")}</details>` : h(qualifier);
      return [`<strong>${h(p.label || p.id)}</strong>`, pct(p.net_return), pct(p.normal_return), pct(p.drawdown),
        pct(p.turnover), p.id === "A0" ? "基准" : `${count(p.wins)} / ${count(p.offsets)}`,
        p.id === "A0" ? "基准" : delta(p.median_delta), reasons];
    });
    return '<h3>组合复验 · 同一开发窗口</h3>' +
      message("用第一段开发数据搜索参数，再用第二段与定期调仓 A0 配对复验。除常规净收益外，均按双倍成本计算。各起点共用历史行情。展开结论可核对原因。") +
      scrollTable([["方案"], ["双倍成本净收益","numeric"], ["常规净收益","numeric"], ["最大回撤","numeric"],
        ["换手率","numeric"], ["胜出起点","numeric"], ["净收益差中位数","numeric"], ["结论"]], rows);
  }

  function results(data) {
    const {swap, hedge, search} = data;
    const rank = arr(data.rank);
    const tcn = rank.find(row => row.id === "tcn14");
    const experts = [["knn","KNN"], ["multimodal","多模态"], ["rag","RAG"]];
    return `<dl class="expert-facts">
      ${field("目标持仓数", count(data.top_n), `每 ${count(data.period)} 个交易日调仓`)}
      ${field("独立参数 / 搜索次数", `${count(search?.unique)} / ${count(search?.trials)}`, `${count(search?.pareto)} 个非劣方案`)}
      ${field("通过复验", count(winners(data).length), "剔除基准与重复交易路径")}
      ${field("在线权重更新", count(hedge?.updates), "仅采用已成熟的标签")}
    </dl>` +
    decisions(data) +
    (swap ? `<h3>换仓价值 · ${h(period(swap))}</h3>` +
      (swapReady(swap) ? message("从同一账户状态出发，比较换入与继续持有的五日净收益。整段回放按双倍成本核算。") :
        message("样本或回放核验不足，尚不能判断换仓效果。")) +
      `<dl class="expert-facts">
        ${field("成熟样本 / 总数", `${count(swap.mature)} / ${count(swap.count)}`, `${count(swap.oof)} 个跨期预测样本`)}
        ${field("五日平均净收益差", delta(swap.mean_net_delta), "换入减持有")}
        ${field("换仓方案净收益", pct(swap.net_return), `基准 ${pct(swap.baseline_return)}`)}
        ${field("最大回撤", pct(swap.drawdown), `换手率 ${pct(swap.turnover)}`)}
      </dl>` +
      (swapReady(swap) && swap.phases ? message(`跨期预测所选动作相对持有的净收益差为 ${delta(swap.oof_choice_delta)}。回放胜出 ${count(swap.wins)} / ${count(swap.phases)} 个起点，净收益差中位数 ${delta(swap.median_delta)}。`) : "") +
      (swap.brier?.swap != null ? message(`换仓概率校准覆盖 ${count(swap.calibrated_snapshots)} / ${count(swap.snapshots)} 次拟合。换仓方向的 Brier 分数为 ${decimals(swap.brier.swap,4)}，越接近零越好。`) : "") +
      (swapReady(swap) && swap.choices ? message(`跨期决策 · 持有 ${count(swap.choices.hold ?? 0)} 次 · 减仓 ${count(swap.choices.trim ?? 0)} 次 · 替换 ${count(swap.choices.swap ?? 0)} 次`) : "") : "") +
    (hedge?.weights ? '<h3>在线融合 · 开发期末权重</h3><div class="ml-weights">' +
      experts.map(([key, name]) => gauge(name, hedge.weights[key])).join("") + "</div>" : "") +
    historyChart(hedge?.history, {knn:"KNN",multi:"多模态",rag:"RAG"}, "开发期专家权重轨迹") +
    regime(data.regime) +
    (rank.length ? `<details class="ml-rank"><summary>多周期选股 · ${count(rank.length)} 组跨期预测</summary>` +
      message("Rank IC 衡量全池排序相关性，NDCG@20 衡量前 20 名的排序质量。预测指标与组合净收益分别核验。") +
      (tcn?.fallback_count ? message(`TCN ${tcn.status === "unavailable" ? "依赖不可用" : tcn.status === "insufficient" ? "样本不足" : "窗口不完整"}，${count(tcn.fallback_count)} 条沿用原评分。下表覆盖率仅统计模型自身输出，表现指标包含沿用的评分。`) : "") +
      scrollTable([["模型"],["预测期","numeric"],["Rank IC","numeric"],["NDCG@20","numeric"],
        ["前 20 超额","numeric"],["评分覆盖","numeric"],["标签覆盖","numeric"],["有效日","numeric"]],
      rank.map(r => [h(modelName(r.id)), count(r.horizon) + " 日", decimals(r.ic,4), decimals(r.ndcg,4),
        pct(r.top_excess), pct(r.coverage), pct(r.label_coverage), count(r.days)])) + "</details>" : "");
  }

  let data, timer, request, saving = false;
  const writable = () => !readOnlyPreview && !locked(params());
  const allowed = action => writable() && !saving && data &&
    (action === "run" ? !busy(data) && data.can_run === true :
      action === "auto" && data.can_configure === true && typeof data.automatic === "boolean");

  function render(error = "") {
    const focus = center.contains(document.activeElement) ? document.activeElement.dataset.mlAction : null;
    const ready = data?.status === "ready";
    const button = (action, label) => `<button class="button ${action !== "run" ? "button-quiet" : "button-primary"}"
      type="button" data-ml-action="${action}" ${action === "refresh" ? (saving ? "disabled" : "") : allowed(action) ? "" : "disabled"}>${h(label)}</button>`;
    const toggle = data?.automatic === true ? "暂停自动研究" : "开启自动研究";
    const pending = data && busy(data);
    center.innerHTML = `<div class="panel-head"><div><h2 id="ml-title">策略进化中心</h2>
      <p>${locked(params()) ? "当前版本研究 · 与所选历史报告分开显示。" : '历史开发实验 · 仅供对照，不更改当前执行策略。 <a class="table-button" href="#adaptive">查看 V3 自适应进化 →</a>'}</p></div>
      <span class="pill${ready ? "" : " attention"}">${data ? h(status(data)) : error ? "读取失败" : "读取中"}</span></div>
      <div class="ml-controls">
        <strong>${data?.automatic == null ? "自动研究状态待核验" : data.automatic ? "自动研究已开启" : "自动研究已暂停"}</strong>
        ${!writable() ? '<span>只读查看</span>' : data ? button("auto", toggle) +
          button("run", pending ? "正在运行" : data.status === "failed" ? "重试研究" : "运行研究") : ""}
        ${button("refresh", "刷新研究")}
      </div>
      <div class="ml-feedback" role="status">${error ? `<strong class="attention">${h(error)}</strong>` : ""}
        ${saving ? "正在提交…" : data ? h([data.stage, data.attempt ? `第 ${count(data.attempt)} 次` : "",
        data.message || (ready ? "自动研究随正式训练与联合优化一同调度。" : status(data)),
        pending ? "暂停自动研究只影响后续任务。" : ""].filter(Boolean).join(" · ")) : ""}
      </div>` +
      (ready ? `<div class="ml-window"><strong>${h(headline(data))}</strong>组合复验 ${h(period(data))}</div>` + results(data) : "") +
      (data?.run_id || data?.model_id ? `<details class="panel-inset"><summary>运行与版本</summary>
        <dl class="archive-identities">${identityMetric("研究运行",data.run_id)}${identityMetric("模型",data.model_id)}${identityMetric("策略包",data.package_id)}</dl></details>` : "");
    if (focus) center.querySelector(`[data-ml-action="${focus}"]`)?.focus({preventScroll:true});
  }

  function stockSummary(stock, symbol, chartEnd) {
    if (!symbol || !stock || stock.symbol !== symbol || !isoDate.test(stock.date)) return "本股暂无多周期研究评分";
    const query = params();
    const cutoff = [chartEnd, query.get("as_of"), query.get("end"), query.get("report_date")]
      .filter(s => isoDate.test(s)).sort()[0];
    if (cutoff && stock.date > cutoff) return "所选日期早于研究评分日";
    const scores = Object.entries(stock.scores || {}).filter(([days]) => /^\d+$/.test(days));
    const swap = stock.swap;
    const choice = {hold:"继续持有", trim:"减仓", swap:"替换"}[swap?.choice];
    const decision = choice && isoDate.test(swap.date) && swap.date <= stock.date
      ? `<span class="ml-choice">${h(swap.date)} 双倍成本模拟 · ${h(choice)}${swap.choice === "swap" && swap.replacement ? "为 " + h(swap.replacement) : ""} · 相对持有预计净收益差 ${decimals(swap.best_bps,2)} 个基点</span>` : "";
    return `${h(symbol)} · ${h(stock.date)} · LambdaRank 评分百分位 ${scores.map(([d,v]) =>
      `<span>${h(d)} 日 <b>${pct(v)}</b></span>`).join("") || "暂无评分"}${decision}` +
      historyChart(stock.history, {rank5:"5 日",rank14:"14 日"}, "开发期排名百分位");
  }

  function summary(page, symbol, chartEnd) {
    if (data.status !== "ready") return [status(data), page === "data" ? data.message : ""].filter(Boolean).map(h).join(" · ");
    const {swap, hedge, rank, stock} = data;
    if (page === "stock-chart") return stockSummary(stock,symbol,chartEnd);
    if (["portfolio","intent","recap"].includes(page) && swapReady(swap)) {
      return `${h(period(swap))} · 换仓比持有五日平均差 ${delta(swap.mean_net_delta)} · ${count(swap.mature)} 个样本`;
    }
    if (page === "risk") {
      const risk = arr(data.profiles).find(p => p.id === "risk");
      if (risk) return `${h(period(data))} · 协方差约束最大回撤 ${pct(risk.drawdown)} · 换手率 ${pct(risk.turnover)}`;
    }
    if (page === "market") {
      const state = regime(data.regime, true);
      if (state) return state;
      if (hedge) return `${h(data.end)} · 在线融合 ${count(hedge.updates)} 次更新 · KNN ${pct(hedge.weights?.knn)} · 多模态 ${pct(hedge.weights?.multimodal)} · RAG ${pct(hedge.weights?.rag)}`;
    }
    if (page === "quality" && data.regime?.expert_drift) {
      const drift = Object.values(data.regime.expert_drift);
      return `${h(data.regime.date)} · 专家缺分与同分监测 ${count(drift.length)} 项 · ${count(drift.filter(r => r.current > r.limit).length)} 项超阈值`;
    }
    if (["watch","quality"].includes(page) && arr(rank).length) return `${h(period(data))} · ${count(rank.length)} 组多周期排序结果`;
    if (page === "data") return `${h(status(data))} · ${data.automatic == null ? "自动研究状态待核验" : data.automatic ? "自动研究已开启" : "自动研究已暂停"}`;
    return `${h(period(data))} · ${h(headline(data))}`;
  }

  // Dynamic pages replace their direct children while loading. Reattach a single read-only strip.
  const observer = new MutationObserver(attach);
  function attach() {
    if (strip.isConnected) return;
    const page = requestedPage() || "daily";
    if (page === "expert") $("#page-expert .expert-tabs").after(strip);
    else $(page === "stock-chart" ? ".stock-chart-controls" : `#page-${page} > .page-head`)?.after(strip);
  }

  async function load(chart, poll = false) {
    clearTimeout(timer);
    request?.abort();
    observer.disconnect();
    strip.remove();
    const page = requestedPage() || "daily";
    const symbol = page === "stock-chart" && chart?.symbol;
    const full = page === "expert" && !evaluation.hidden;
    const host = views.has(page) && $(`#page-${page}`);
    if (params().get("selection") === "adaptive" || params().get("tab") === "adaptive" || params().has("v3_run")) return;
    if (!host || host.hidden || ["settings", "adaptive"].includes(page) || (!full && locked(params()))) return;
    if (page === "market" && historicalMarket()) return;
    if (page === "stock-chart" && !symbol) return; // Wait for the validated chart context.
    const controller = request = new AbortController();
    if (full && !poll) {
      data = null;
      render();
    }
    try {
      const next = await api(path + (symbol ? "?" + new URLSearchParams({symbol}) : full ? "?details=1" : ""), {signal:controller.signal});
      if (controller.signal.aborted) return;
      if (page === "market" && historicalMarket()) return;
      data = next;
      if (full) render();
      else if (data.status === "ready" || ["expert","data","allocation"].includes(page)) {
        strip.innerHTML = `<strong>机器学习研究</strong><span>${summary(page, symbol, chart?.end || chart?.date)}</span>${link}`;
        attach();
        if (["watch","intent","allocation","quality"].includes(page)) observer.observe(host, {childList:true});
      }
      if (busy(data) && (full || page === "data")) timer = setTimeout(() => load(undefined, true), 6000);
    } catch (error) {
      if (controller.signal.aborted) return;
      data = null;
      if (full) render(error.message);
      else if (["expert","data"].includes(page)) {
        strip.innerHTML = `<strong>开发研究</strong><span>读取失败 · ${h(error.message)}</span>${link}`;
        attach();
      }
    }
  }

  center.addEventListener("toggle", event => {
    if (!event.target.open || !event.target.closest("td")) return;
    const viewport = event.target.closest(".table-scroll");
    if (viewport) viewport.scrollLeft = viewport.scrollWidth;
  }, true);
  center.addEventListener("click", async event => {
    const action = event.target.closest("[data-ml-action]")?.dataset.mlAction;
    if (!action || saving || evaluation.hidden || requestedPage() !== "expert") return;
    if (action === "refresh") return load();
    if (!allowed(action)) return;
    const body = action === "auto" ? {action, enabled:!data.automatic} : {action};
    saving = true;
    clearTimeout(timer);
    request?.abort();
    render();
    try {
      await api(path, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
    } catch (error) {
      saving = false;
      if (!evaluation.hidden && requestedPage() === "expert") render(error.message);
      return;
    }
    saving = false;
    if (requestedPage() === "expert") load();
  });
  document.addEventListener("khquant:stock-chart-context", event => {
    if (requestedPage() === "stock-chart") load(event.detail);
  });
  window.addEventListener("khquant:market-context", event => {
    if (requestedPage() !== "market" || !event.detail) return;
    if (historicalMarket() || event.detail.mode === "archive") strip.remove();
    else if (!strip.isConnected) load();
  });
  window.addEventListener("hashchange", () => load());
  $("#refresh").addEventListener("click", () => {
    if (!saving && requestedPage() !== "stock-chart") load();
  });
  load();
})();
