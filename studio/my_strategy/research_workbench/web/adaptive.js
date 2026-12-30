"use strict";

// V3 research has three clocks: the latest scored close, the frozen development window and forward observations.
(() => {
  const root = $("#page-adaptive");
  if (!root) return;
  const apiPath = "/api/adaptive";
  const sections = {
    market:"市场状态", experts:"专家权重", factors:"策略因子", ranking:"进化排行榜", stock:"个股评分", returns:"收益归因",
    recipes:"策略组合", observations:"独立观察", archive:"进化历史",
  };
  const experts = {knn:"KNN", multi:"多模态", rag:"RAG"};
  const factors = {trend:"趋势", momentum:"动量", breakout:"突破", reversal:"反转", volume:"量价",
    industry:"行业轮动", defense:"防御", liquidity:"流动性"};
  const axes = {trend:"趋势", breadth:"市场宽度", volatility:"波动", liquidity:"流动性", rotation:"轮动", sentiment:"情绪"};
  const states = {p_up:"强势上涨", p_mild:"温和上涨", p_range:"低波震荡", p_choppy:"高波震荡", p_down:"下跌", p_crisis:"危机"};
  const interpretation = {
    trend:"5 日均线相对 20 日均线的强度", momentum:"过去 20 日扣除最近 5 日的价格动量",
    breakout:"收盘价相对前 20 日高点的位置，叠加量能变化", reversal:"按波动率调整的 20 日均线负偏离",
    volume:"过去 10 日涨跌方向加权的成交量占比", industry:"剔除本股后的行业强度，叠加个股中短期动量差",
    defense:"20 日下行波动与距近期高点的回撤", liquidity:"近 20 日平均成交额与价格冲击",
  };
  const statusNames = {ready:"研究完成", running:"研究中", failed:"研究失败", stale:"已过期", missing:"尚未运行"};
  const active = () => requestedPage() === "adaptive";
  const params = () => new URLSearchParams(location.hash.split("?")[1]);
  const historical = () => [...params().keys()].some(k => k !== "stock" && k !== "view");
  const readOnly = () => readOnlyPreview || historical();
  const finite = v => Number.isFinite(num(v));
  const points = v => finite(v) ? `${num(v) > 0 ? "+" : ""}${decimals(v * 100,2)}` : "—";
  const note = line => `<p class="av-note">${h(line)}</p>`;
  const sub = (name, caption = "") => `<div class="panel-head"><h2>${h(name)}</h2>${caption ? `<p>${h(caption)}</p>` : ""}</div>`;
  const fact = (label,value,caption) => `<div><dt>${h(label)}</dt><dd>${h(value)}</dd><small>${h(caption)}</small></div>`;
  const numeric = title => [title, "numeric"];
  const sum = values => values.length && values.every(finite) ? values.reduce((a,b) => a + num(b), 0) : null;
  const ratio = (row, names) => sum(Object.keys(names).map(k => row?.weights?.[k]));
  const stockPattern = /^\d{6}(?:\.(?:SH|SZ|BJ))?$/;
  let data, pending, timer, posting = false, supplement, versions;
  const portal = window.AdaptivePortal;
  let section = "market", day = "", symbol = "";

  function bar(value, max = 1) {
    const width = finite(value) && value >= 0 && value <= max ? value * 100 / max : null;
    return `<span class="av-bar" aria-hidden="true">${width == null ? "" : `<i style="width:${width}%"></i>`}</span>`;
  }

  function measures(record, names, scale) {
    return Object.entries(names).map(([key,name]) => `<div class="av-measure"><span>${h(name)}</span>
      ${bar(record[key],scale)}<b>${scale === 1 ? pct(record[key]) : decimals(record[key],1)}</b></div>`).join("");
  }

  function allocation(row) {
    const latest = row.date === data.as_of;
    const knn = num(data.params?.knn_weight_pct) / 100, rag = num(data.params?.rag_weight_pct) / 100;
    const values = [];
    if (latest && finite(knn) && finite(rag)) {
      values.push(["A0 · 正式名义",pct(knn * (1-rag)),pct((1-knn) * (1-rag)),pct(rag),pct(0),"—"]);
      const effective = supplement?.effective;
      if (effective) values.push(["A0 · 全池平均", ...Object.keys(experts).map(key => pct(effective[key])),pct(0),"—"]);
    }
    values.push(["A18 · 全池平均", ...Object.keys(experts).map(key => pct(row.weights?.[key])),
      pct(ratio(row,factors)),pct(row.base_weight ?? row.weights?.base)]);
    return sub("评分分配", latest && finite(data.overlap) ? `A0 和 A18 的前 20 名重合 ${count(data.overlap)} 只` : row.date) +
      scrollTable([["配方"],...["KNN","多模态","RAG","八类因子","原配方回退"].map(numeric)],values) +
      (values.length >= 2 ? note(`A0 在证据齐全时，先给 RAG 分配 ${pct(rag)}，再将余下部分的 ${pct(knn)} 分给 KNN。缺少 RAG 时回退到专家评分。`) : "") +
      note("A18 按股票调整评分权重。若三位专家都不可用，则回退到原配方。单股占比请查个股评分，实际仓位由组合和风险约束决定。");
  }

  function market(row) {
    return `<div class="av-grid"><div>${sub("市场六维评分", "满分 100")}${measures(row,axes,100)}</div>
      <div>${sub("状态概率",row.state)}${measures(row,states,1)}</div></div>` +
      note("六维评分越高，对应特征越强。状态概率表示当前市场与各状态的匹配程度，不能用来预测次日涨跌。") +
      (row.anomaly ? note("市场出现异常波动或成交萎缩，风险值已上调。") : "") +
      allocation(row);
  }

  function trace(history) {
    if (history.length < 2) return "";
    // The latest close can follow a long, deliberately excluded period. Never bridge it.
    const split = history.map((row,i) => i > 0 && (row.fold !== history[i-1].fold ||
      Date.parse(row.date) - Date.parse(history[i-1].date) > 10 * 86400000));
    const paths = Object.keys(experts).map((key,i) => {
      let d = "", op = "M", marks = "";
      history.forEach((row,j) => {
        const v = num(row.weights?.[key]);
        if (!Number.isFinite(v) || v < 0 || v > 1) { op = "M"; return; }
        const x = (j * 760 / (history.length - 1)).toFixed(2), y = ((1 - v) * 138).toFixed(2);
        if (split[j]) op = "M";
        if (op === "M" || j === history.length - 1) {
          marks += `<circle cx="${x}" cy="${y}" r="3"><title>${h(row.date)} · ${h(experts[key])} ${pct(v)}</title></circle>`;
        }
        d += op + x + " " + y + " ";
        op = "L";
      });
      return `<g class="av-series-${i}" fill="currentColor"><path d="${d}" fill="none" stroke="currentColor" stroke-width="2" vector-effect="non-scaling-stroke"/>${marks}</g>`;
    }).join("");
    return sub("三位专家的评分权重", `截至所选日期的 ${history.length} 个观察日`) +
      `<figure class="av-trace"><figcaption>${Object.values(experts).map((name,i) =>
        `<span class="av-series-${i}">${h(name)}</span>`).join("")}</figcaption>
        <div><span>100%<br>50%<br>0%</span><svg role="img" aria-label="历史评分权重" viewBox="0 -3 760 144" preserveAspectRatio="none">
        <path d="M0 0H760M0 69H760M0 138H760" stroke="var(--rule)" vector-effect="non-scaling-stroke"/>${paths}</svg></div>
        <div><time>${h(history[0].date)}</time><time>${h(history.at(-1).date)}</time></div></figure>` +
      (split.some(Boolean) ? note("横轴按已核验的观察日排列，跨开发折和缺少连续观察的区间不连线。") : "");
  }

  function factorHistory() {
    const windowLabel = `${text(data.start)} 至 ${text(data.end)}`;
    return sub("第二开发折 · 因子历史诊断", windowLabel) +
      note("下表仅使用第二开发折已到期的样本，与上方观察日分开统计。ICIR 为日 Rank IC 均值除以标准差，未年化。") +
      (data.metrics ? scrollTable([["因子"], ...[5,14].flatMap(n =>
        [numeric(`${n} 日 Rank IC`), numeric(`${n} 日 ICIR`), numeric(`${n} 日有效天数`)])],
      Object.entries(factors).map(([key,label]) => [h(label), ...[5,14].flatMap(n => {
        const stats = data.metrics[key]?.[n];
        return [decimals(stats?.rank_ic,4),decimals(stats?.icir,3),count(stats?.days)];
      })])) : note("本轮暂无可核对的历史统计。"));
  }

  function quality(row, index) {
    const ai = section === "experts";
    const universe = ai ? experts : factors;
    const prior = data.history[index-1];
    return sub(ai ? "AI 专家权重与健康度" : "策略因子中心", `A18 · 平均权重合计 ${pct(ratio(row,universe))}`) +
      scrollTable([[ai ? "专家" : "因子"],numeric("权重"),["健康度"],numeric("能力分 / 100"),numeric("Rank IC"),
        numeric("有效覆盖"),numeric("最大同分占比"),numeric("较上次观察（百分点）")],
      Object.entries(universe).map(([key,label]) => {
        const weight = row.weights?.[key], old = prior?.weights?.[key];
        return [h(label), bar(weight) + pct(weight), h(row.health?.[key]), decimals(row.skill?.[key],1),
          decimals(row.ic?.[key],4), pct(row.coverage?.[key]), pct(row.ties?.[key]),
          prior?.fold === row.fold && finite(weight) && finite(old) ? points(weight - old) : "—"];
      })) +
      note("能力分使用已到期的反馈。Rank IC 衡量评分与后续收益的排序相关性。最大同分占比达到 80% 时暂停，连续 5 日达到阈值则停用，连续 5 个健康日后恢复。横线表示无可用数据。") +
      (row.date===data.as_of && supplement?.diagnostics ? `<details class="v3-drawer"><summary>多周期反馈与独立诊断</summary>${portal.models(supplement,!ai)}</details>`:"") +
      (!ai && row.date===data.as_of && supplement ? portal.extensionPanel(supplement):"")+
      (ai ? trace(data.history.slice(0,index + 1).slice(-60)) :
        `<details class="panel-inset"><summary>八类因子的计算口径</summary>
         ${Object.entries(interpretation).map(([key,desc]) => note(`${factors[key]} · ${desc}`)).join("")}</details>` +
        factorHistory());
  }

  function timeline() {
    const rows = arr(data.history);
    if (!rows.length) return note("暂无已核验的市场观察。");
    let index = rows.findIndex(row => row.date === day);
    if (index < 0) index = rows.length-1;
    const row = rows[index];
    const cutoff = row.feedback_through;
    const feedback = cutoff ? `当日门控的五日收益反馈截至 ${cutoff}。` :
      cutoff === null ? "当日门控暂无已到期的五日收益反馈。" : "当日门控未记录五日收益反馈截止日。";
    const live = row.fold === "live" ? "开发折与新收盘之间的留出区间未用于权重反馈。" +
      (cutoff && cutoff > data.end ? "已纳入到期的新收盘信号。" : "等待新收盘信号的五日收益到期。") : "";
    return `<div class="av-tools"><label>观察日 <select id="av-day">${rows.slice().reverse().map(r =>
      `<option value="${h(r.date)}"${r.date === row.date ? " selected" : ""}>${h(r.date)}</option>`).join("")}</select></label>
      <span>${h(row.state)} · 风险值 ${pct(row.risk)}</span>
      <span>${h(({oos_1:"第一开发折",oos_2:"第二开发折"})[row.fold] || (row.date === data.as_of ? "收盘评分" : "历史评分"))}</span></div>` +
      note(feedback + live) + (section === "market" ? market(row) : quality(row,index));
  }

  function evidence(profile) {
    if (profile.id === "A0") return "定期基准";
    const decision = profile.passed === true ? profile.id === data.winner ? "开发优选" : "通过筛选" :
      profile.passed === false ? "未通过" : "待核验";
    const reasons = arr(profile.reasons).map(h);
    if (profile.same_as) reasons.push(`与 ${h(profile.same_as)} 的成交路径相同`);
    if (finite(profile.median_delta)) reasons.push(`配对收益差中位数 ${points(profile.median_delta)} 个百分点`);
    if (finite(profile.ci95_low) && finite(profile.ci95_high)) {
      reasons.push(`净收益差 95% 区间为 ${points(profile.ci95_low)} 至 ${points(profile.ci95_high)} 个百分点`);
    }
    return reasons.length ? `<details><summary>${decision}</summary>${reasons.map(v => `<p>${v}</p>`).join("")}</details>` : decision;
  }

  function performance() {
    const names = row => `<b>${h(row.id)}</b> ${h(row.label)}${portal?.actions(data,row.id)||""}`;
    const rows = arr(data.profiles);
    const period = `${text(data.start)} 至 ${text(data.end)} · ${count(data.period)} 日调仓 · 持仓上限 ${count(data.top_n)} 只`;
    if (section === "ranking") {
      const arm = params().get("arm");
      const sorted = rows.slice().sort((a,b) => Number(b.id===arm)-Number(a.id===arm) ||
        (finite(a.score) && finite(b.score) ? b.score - a.score : finite(b.score) - finite(a.score)));
      const paths = num(data.period) + 2;
      const affected = rows.find(r => r.id === "A0")?.affected_paths;
      return sub("进化排行榜", period) +
        (arm?note("链接指定的配方 "+arm+" 已置顶，其余按原综合分排序。"):"") +
        note("按相对 A0 的综合分排序，只从通过筛选的配方中选优。展开结论可查原因和区间。各起点共用行情。风险路径指回放中出现期末陈旧估值或风险警示边界成交。") +
        (affected > 0 ? `<div class="av-message" data-warning="true">A0 基准有 ${count(affected)} / ${count(paths)} 条风险路径，所有配对均受影响。</div>` : "") +
        scrollTable([["配方"],["结论"],numeric("综合分"),numeric("风险路径"),numeric("净收益差（百分点）"),numeric("双倍净收益"),numeric("最大回撤"),
          numeric("夏普"), numeric("胜出起点"),numeric("常规净收益"),numeric("三倍净收益")],
          sorted.map(r => [names(r),evidence(r),decimals(r.score,2),`${count(r.affected_paths)} / ${count(paths)}`,points(r.delta),pct(r.net_return),pct(r.drawdown),
            decimals(r.sharpe,2),r.id === "A0" ? "—" : `${count(r.wins)} / ${count(r.offsets)}`,pct(r.normal_return),pct(r.stress_return)]));
    }
    const tests = arr(data.attribution);
    return sub("消融对照", "双倍成本 · 净收益差") +
      (tests.length ? `<div class="av-tests">${tests.map(item =>
        `<div><span>${h(item.name)}${item.candidate && item.reference ?
          ` <small>${h(item.candidate)} − ${h(item.reference)}</small>` : ""}</span><b>${points(item.delta)} 个百分点</b></div>`).join("")}</div>` :
        note("暂无可核对的消融对照。")) +
      note("A17 将 20% 的评分预算固定分配给八类因子，其余采用动态专家。A18 动态调整因子预算。各组共用部分交易路径，收益差不可直接相加。") +
      sub("收益与执行成本", period) +
      scrollTable([["配方"],numeric("相对沪深 300"),numeric("相对 A0（百分点）"),numeric("三倍成本相对 A0（百分点）"),
        numeric("换手率"),numeric("费用（元）"),numeric("滑点（元）")],
        rows.map(r => [names(r),pct(r.excess),points(r.delta),points(r.stress_delta),pct(r.turnover),decimals(r.fees,2),decimals(r.slippage,2)])) +
      note("除标注三倍成本的列外，按双倍成本比较。费用和滑点已计入组合净收益。");
  }

  function explain(rows, requested) {
    if (!rows.length) return note("该收盘日没有个股评分。");
    if (requested && !stockPattern.test(requested)) return note("请输入六位股票代码，可附加 .SH、.SZ 或 .BJ。");
    const matching = requested ? rows.filter(row => row.stock === requested || row.stock.split(".")[0] === requested) : [rows[0]];
    if (!matching.length) return note("该代码不在本次收盘评分表内。");
    if (matching.length > 1) return note("多个市场有此代码，请附加交易所后缀。");
    const item = matching[0], ids = arr(item.rag_case_ids);
    const parts = Object.entries({...experts,...factors,base:"原配方"}).map(([key,label]) => {
      const weight = num(item.weights?.[key]), score = num(item.scores?.[key]);
      return [h(label),pct(score),pct(weight),decimals(weight === 0 ? 0 : score * weight * 100, 3)];
    });
    return sub(`${item.stock} · A18 评分解释`, `${data.as_of} · 全池第 ${count(item.rank)} 名`) +
      `<dl class="expert-facts">
      ${fact("综合分 / 100",decimals(num(item.score)*100,2),`原配方 ${decimals(num(item.base)*100,2)} 分`)}
      ${fact("KNN 置信度",pct(item.knn_confidence),`近邻 ${count(item.knn_neighbors)} 个 · 距离 ${decimals(item.knn_distance,3)}`)}
      ${fact("多模态置信度",pct(item.multi_confidence),`评分权重 ${pct(item.weights?.multi)}`)}
      ${fact("RAG 平均相似度",pct(item.rag_mean_similarity),`案例 ${count(item.rag_neighbors)} 个`)}
      </dl>` +
      (ids.length ? `<details class="panel-inset"><summary>检索案例编号 · ${ids.length} 条</summary>${note(ids.join(" · "))}</details>` :
        note("无可用的检索案例编号。")) +
      scrollTable([["评分来源"],numeric("分位"),numeric("有效权重"),numeric("贡献分")],parts) +
      note("贡献分由当日分位乘以有效权重，再换算为百分制。分数用于研究排序，不能解释为未来收益率。");
  }

  function stocks() {
    const rows = arr(data.stocks).slice().sort((a,b) => a.rank - b.rank);
    const input = symbol || rows[0]?.stock || "";
    return `<form id="av-form" class="av-tools">
      <label>股票代码 <input name="stock" type="search" placeholder="六位代码" required maxlength="9" value="${input ? h(input) : ""}"></label>
      <button class="button button-quiet" type="submit">查询评分</button><span>${h(data.as_of)} · ${count(rows.length)} 只</span></form>
      <div role="status">${explain(rows,symbol)}</div>`;
  }

  function body() {
    if (section === "observations") return portal.observe(data);
    if (section === "archive") return portal.history(versions);
    if (section === "recipes") return portal.recipes(supplement || data);
    return section === "stock" ? stocks() : ["ranking","returns"].includes(section) ? performance() : timeline();
  }

  function updateView() {
    for (const tab of root.querySelectorAll("[data-view]")) tab.setAttribute("aria-pressed", String(tab.dataset.view === section));
    $("#av-content").innerHTML = body();
  }

  function overview() {
    const forward = data.forward;
    const latest = arr(data.history).at(-1);
    const chosen = arr(data.profiles).find(p => data.winner && p.id === data.winner && p.passed === true);
    return `<dl class="expert-facts panel">
      ${fact("最近评分日",data.as_of, latest?.state)}
      ${fact("A18 · KNN 平均权重",pct(latest?.weights?.knn),latest?.health?.knn)}
      ${fact("开发优选",chosen?.id || "暂无通过",`复验截至 ${text(data.end)}`)}
      ${fact("前瞻观察",forward?.status || "待观察",forward
        ? `${count(forward.sessions)} / ${count(Math.max(forward.min_sessions,forward.min_cycles*data.period+1))} 日 · ${count(forward.cycles)} / ${count(forward.min_cycles)} 周期`
        : "等待独立观察资料")}
      </dl>
      ${forward?.message ? `<div class="av-forward">前瞻观察 · ${h(forward.message)}</div>` : ""}
      <div class="av-menu" role="group" aria-label="研究视图">${Object.entries(sections).map(([key,label]) =>
        `<button type="button" data-view="${key}" aria-pressed="${key === section}">${label}</button>`).join("")}</div>
      <section id="av-content" class="panel">${body()}</section>`;
  }

  function canSubmit() {
    return !readOnly() && !posting && data && ["ready","failed","missing","stale"].includes(data.status) && data.can_run !== false;
  }

  function render(error = "") {
    const ready = data?.status === "ready";
    const running = data?.status === "running";
    const status = data ? statusNames[data.status] || "状态待核验" : error ? "读取失败" : "读取中";
    const run = data?.status === "failed" ? "重试研究" : ready ? "重新研究" : "运行研究";
    const feedback = error || (posting ? "正在提交研究任务…" : [data?.stage,data?.message].filter(Boolean).join(" · "));
    root.innerHTML = `<div class="page-head"><div>
      <h1>自适应进化 <span class="pill">V3 研究</span></h1>
      <p>按收盘行情评估三位专家与八类因子。仅供模拟研究，不改动正式账户。${params().has("run") ? "已固定历史版，观察进度沿用该次快照。" : ""}</p></div>
      <div class="av-actions"><span role="status">${h(status)}</span>
      ${!ready?'<a class="table-button" href="#expert?tab=history">历史研究</a>':params().has("run")?'<a class="table-button" href="#adaptive">返回最新研究</a>':""}
      <button type="button" class="button button-quiet" data-av="refresh" ${posting ? "disabled" : ""}>刷新</button>
      ${readOnly() ? "<span>只读查看</span>" : data ? `<button class="button button-primary" type="button" data-av="run" ${canSubmit() ? "" : "disabled"}>${running ? "运行中" : run}</button>` : ""}
      </div></div>
      ${feedback || running ? `<div class="av-message" role="status" data-warning="${Boolean(error || ["failed","stale"].includes(data?.status))}">${running ? '<progress aria-label="研究进度"></progress>' : ""}
        ${h(feedback || "正在计算")}</div>` : ""}
      ${ready && data.settings?.reasons?.length ? `<div class="av-message" data-warning="true">最近核验日 ${h(data.as_of)} · ${h(data.settings.reasons.join("，"))}</div>` : ""}
      ${ready ? overview() : ""}
      ${data?.run_id || data?.model_id ? `<details class="panel panel-inset"><summary>运行与版本</summary>
      ${note(`研究运行 ${text(data.run_id)}`)}${note(`模型版本 ${text(data.model_id)}`)}</details>` : ""}`;
  }

  async function load(reset = false) {
    clearTimeout(timer);
    pending?.abort();
    if (reset) {
      day = "";
      symbol = (params().get("stock") || "").trim().toUpperCase();
      const view = params().get("view");
      section = Object.hasOwn(sections, view) ? view : symbol ? "stock" : "market";
      data = null;
    }
    if (!active() || posting) return;
    if (!data) render();
    const request = pending = new AbortController();
    try {
      const q=params();
      if ([...q.keys()].some(k=>!["view","stock","run","arm","offset","cost"].includes(k) || q.getAll(k).length!==1)
          || q.has("run") && !q.get("run")) throw new Error("不支持的历史查询，请从进化历史选择有效版本。");
      const next = await api(q.has("run") ? apiPath + "/detail?" + new URLSearchParams({run:q.get("run")}) : apiPath, {signal:request.signal});
      if (request.signal.aborted || !active()) return;
      if (q.has("run") && q.get("run")!==next.run_id || (q.has("arm") && !arr(next.profiles).some(r=>r.id===q.get("arm")))) {
        throw new Error("所选配方或历史版本无法核对。");
      }
      if (!Object.hasOwn(statusNames,next.status)) throw new Error("研究状态无法核验。");
      if (next.status === "ready" && (!isoDate.test(next.as_of) || next.research_only !== true ||
          arr(next.history).at(-1)?.date !== next.as_of || arr(next.stocks).some(r => r.date && r.date !== next.as_of) ||
          next.history.some(r => r.feedback_through != null && (!isoDate.test(r.feedback_through) || r.feedback_through >= r.date)))) {
        throw new Error("研究日期或来源不一致，已暂停展示本轮评分。");
      }
      if (data?.run_id !== next.run_id) day = "";
      supplement=null;
      versions=null;
      if (next.status==="ready" && next.run_id) {
        const [details, records] = await Promise.allSettled([
          api(apiPath+"/diagnostics?"+new URLSearchParams({run:next.run_id}), {signal:request.signal}),
          api(apiPath+"/history", {signal:request.signal})]);
        if (request.signal.aborted || !active()) return;
        if (details.value?.run_id===next.run_id) supplement=details.value;
        versions=records.value;
      }
      data = next;
      render();
      if (data.status === "running") timer = setTimeout(() => load(), 6000);
    } catch (error) {
      if (request.signal.aborted || !active()) return;
      data = null;
      render(error.message);
    }
  }

  root.addEventListener("click", async event => {
    const target = event.target.closest("button");
    if (!active() || !target || posting) return;
    if (target.dataset.view && data?.status === "ready") {
      section = target.dataset.view;
      const query=params();
      query.set("view",section);
      history.replaceState(null,"","#adaptive?"+query);
      updateView();
      return;
    }
    if (target.dataset.av === "refresh") return load();
    if (target.dataset.av !== "run" || !canSubmit()) return;
    posting = true;
    pending?.abort();
    clearTimeout(timer);
    render();
    try {
      const result = await api(apiPath + "/run", {method:"POST",headers:{"Content-Type":"application/json"},body:"{}"});
      if (result.status === "failed") throw new Error(result.message || "未能提交研究。");
      if (result.status === "running") data = result;
    } catch (error) {
      posting = false;
      if (active()) render(error.message);
      return;
    }
    posting = false;
    if (active()) {
      render();
      load();
    }
  });
  root.addEventListener("change", event => {
    if (event.target.id !== "av-day") return;
    day = event.target.value;
    updateView();
    $("#av-day")?.focus({preventScroll:true});
  });
  root.addEventListener("submit", event => {
    if (event.target.id !== "av-form") return;
    event.preventDefault();
    symbol = event.target.elements.stock.value.trim().toUpperCase();
    updateView();
    $("#av-form input")?.select();
  });
  window.addEventListener("hashchange", () => load(true));
  $("#refresh").addEventListener("click", () => load());
  load(true);
})();
