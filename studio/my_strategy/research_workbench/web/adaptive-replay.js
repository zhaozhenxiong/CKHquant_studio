"use strict";

// An independent, GET-only reader. Neither archived arms nor their run ids are production aliases.
window.AdaptiveReplay = (() => {
  const page = $("#page-backtest");
  const entry = document.createElement("a");
  entry.className = "button";
  entry.href = "#backtest?selection=adaptive";
  entry.textContent = "V3 研究回放";
  $("#strategy-current-link").after(entry);
  let controller, replayHost;
  const colors = ["#5d80cf","#138b79","#d88133","#9e6bb9","#ba527c"];
  const costs = {normal:"常规成本",double:"双倍成本",stress:"三倍成本"};
  const money = v => Number.isFinite(v) ? v.toLocaleString("zh-CN",{minimumFractionDigits:2,maximumFractionDigits:2}) : "—";
  const rate = n => `<span class="avr-rate" data-sign="${Math.sign(n)}">${n > 0 ? "+" : ""}${pct(n)}</span>`;
  const grid = (cols, rows, textColumns=1) => scrollTable(cols.map((k,i) => [k,i<textColumns ? "nowrap" : "numeric"]),rows);
  const hint = t => `<p class="avr-note">${h(t)}</p>`;
  const field = (name, title, options, selected) => `<label>${h(title)}
    <select data-avr="${name}">${options.map(([k,v]) =>
      `<option value="${String(k) === "" ? "" : h(k)}"${k === selected ? " selected" : ""}>${h(v)}</option>`).join("")}</select></label>`;
  const option = arm => [arm.id,arm.id + " · " + arm.label];
  const selected = data => data.curves.find(row => row.id === data.arm);
  const focus = data => data.arms.find(row => row.id === data.arm);
  const peerIds = d => d.curves.map(c => c.id).filter(k => k !== d.arm && k !== "A0");
  const routes = {backtest:{selection:"adaptive"},allocation:{tab:"adaptive"}};

  function link(mode, data, date, values = {}) {
    const params = { ...routes[mode],run:data.run_id,arm:data.arm,cost:data.cost,offset:data.offset,
      compare:peerIds(data).join(",") || "none",date,...values };
    return "#" + mode + "?" + new URLSearchParams(params);
  }

  function sources(mode, data, date) {
    const dest = mode === "backtest" ? "allocation" : "backtest";
    const pin = {arm:data.arm,cost:data.cost,offset:data.offset};
    const context = new URLSearchParams({view:"ranking",run:data.run_id,...pin});
    const model = new URLSearchParams({tab:"models",v3_run:data.run_id,...pin});
    return `<a class="table-button" href="${h(link(dest,data,date))}">${mode === "backtest" ? "查看组合研究" : "查看策略回测"}</a>
      <a class="table-button" href="#adaptive?${h(context.toString())}">查看进化排名</a>
      <a class="table-button" href="#expert?${h(model.toString())}">模型与训练</a>
      ${mode==="backtest"?'<button type="button" class="table-button" data-experiment>自定义实验</button>':""}
      <a class="table-button" href="${h(link(mode,data,date))}">固定本次回放</a>`;
  }

  function controls(mode, d, date) {
    const peers = peerIds(d);
    const ids = new Set(d.curves.map(c => c.id));
    const add = d.arms.filter(x => !ids.has(x.id));
    const options = Array.from({length:d.cost === "double" ? d.period : 1},(_,i) => [i,`+${i} 日 · ${d.dates[i]}`]);
    return `<section class="panel avr-settings">
      <div class="panel-head"><h2>V3 · 第二开发折</h2><span class="pill">仅研究 · 不变更正式账户</span>
        <div class="avr-links">${sources(mode,d,date)}</div></div>
      <div class="avr-fields">
        ${field("arm","主方案 · "+count(d.arms.length)+" 组", d.arms.map(option), d.arm)}
        ${field("cost","交易成本",Object.entries(costs),d.cost)}
        ${field("offset","调仓起点",options,d.offset)}
        ${peers.length < 3 ? field("add","添加对照",[["","最多 3 组"],...add.map(option)],"") : ""}
      </div><div class="avr-peers">
        <strong>固定对照 A0</strong>${peers.map(k => `<button class="button" type="button" data-drop="${h(k)}"
          aria-label="移除对照 ${h(k)}">${h(k)} · ${h(d.arms.find(a=>a.id===k).label)} ×</button>`).join("")}
        <span>双倍成本覆盖 ${count(d.period)} 个起点，常规与三倍仅起点 0。</span>
      </div>
      <details><summary>研究来源 · ${h(d.start)} 至 ${h(d.end)} · ${count(d.dates.length)} 个交易日</summary>
        ${hint("研究运行 " + d.run_id)}${hint("复验运行 "+d.study_run)}
        ${hint("模型 "+d.model_id+" · 完整版本 "+d.package_id)}
        ${hint("目标 "+count(d.top_n)+" 只 · 每 "+count(d.period)+" 个交易日调仓 · 单股上限 "+pct(d.params?.max_weight)
          +" · 行业上限 "+pct(d.params?.max_industry_weight))}
        ${hint("研究收盘日 "+d.as_of+" 与历史回放末日 "+d.end+" 分开。收盘信号在下一交易日开盘尝试成交。")}
      </details></section>`;
  }

  function overview(d) {
    const a = selected(d), p = focus(d), b = d.curves[0];
    const reasons = p.id === "A0" ? "正式固定配方的历史对照。" : p.passed ? "通过开发门槛，仍需独立观察。"
      : "未通过开发门槛。" + p.reasons.join("、") + "。";
    return `<section class="panel">
      <div class="panel-head"><h2>${h(a.id)} · ${h(a.label)}</h2><span class="pill">${h(costs[d.cost])} · 起点 +${count(d.offset)}</span></div>
      ${metrics([["扣费净收益",pct(a.net_return)],["较 A0 / 百分点",decimals((a.net_return - b.net_return)*100,2)],
        ["较市场 / 百分点",decimals(a.excess*100,2)],["最大回撤",pct(a.drawdown)],["夏普比率",decimals(a.sharpe,2)],["日均换手",pct(a.turnover)]])}
      ${p.id === "A17" ? hint("动态专家评分叠加固定 20% 因子预算。该比例用于评分，不代表持仓比例。") : ""}
      ${hint("全路径审查 · " + reasons+" 期末陈旧估值或风险警示边界影响 "+p.affected_paths+" / "+(d.period+2)+" 条路径。")}
    </section>`;
  }

  function series(d) {
    let peak = 1;
    return [...d.curves.map((x,i) => ({...x,color:colors[i]})),
      {id:"市场基准",color:"var(--muted)",nav:d.benchmark,dd:d.benchmark.map(n => n/(peak=Math.max(peak,n))-1)}];
  }

  function chart(d, lines, kind, index) {
    const isDrawdown = kind === "dd";
    const title = isDrawdown ? "相对前期高点的回撤" : "累计净值";
    const all = lines.flatMap(c => c[kind]);
    const hi = Math.max(...all), lo = Math.min(...all);
    const x = i => 60+712*i/(d.dates.length-1);
    const y = n => 16+166*(hi-n)/Math.max(hi-lo,1e-9);
    const ticks = [hi,(lo+hi)/2,lo].map(n => `<line x1="60" x2="772" y1="${y(n)}" y2="${y(n)}" />
      <text x="54" text-anchor="end" y="${y(n)+4}">${isDrawdown ? pct(n) : decimals(n,3)}</text>`).join("");
    const path = c => c[kind].map((n,i)=>`${x(i).toFixed(1)},${y(n).toFixed(2)}`).join(" ");
    return `<div class="avr-chart"><h3>${title}</h3><svg role="img" data-series="${kind}" viewBox="0 0 790 210"
      aria-label="${title}，下方可切换交易日">${ticks}
      ${lines.map(c => `<polyline points="${path(c)}" fill="none" stroke="${c.color}" stroke-width="${c.id===d.arm?2.6:1.6}"
        stroke-dasharray="${c.id==="市场基准"?"4 4":"none"}"/>`).join("")}
      <line class="avr-marker" x1="${x(index)}" x2="${x(index)}" y1="13" y2="184"/>
      <text x="60" y="204">${h(d.start)}</text><text x="772" text-anchor="end" y="204">${h(d.end)}</text>
      </svg></div>`;
  }

  function legend(lines, index, date) {
    return `<strong>${h(date)}</strong>` + lines.map(c => `<span><i style="background:${c.color}"></i>${h(c.id)}
      <b>${decimals(c.nav[index],4)}</b> · ${pct(c.dd[index])}</span>`).join("");
  }

  function comparison(d, lines, index) {
    const rows = d.curves.map((c,i) => [`<i style="background:${colors[i]}"></i>${h(c.id)} · ${h(c.label)}`,
      rate(c.net_return),rate(c.net_return-d.curves[0].net_return),rate(c.excess),pct(c.drawdown),
      decimals(c.sharpe,2),pct(c.exposure),pct(c.turnover),money(c.fees),money(c.slippage),count(c.trades),
      count(c.warning_fills),count(c.stale)]);
    return panel("同口径对照",`<div class="avr-charts">${chart(d,lines,"nav",index)}${chart(d,lines,"dd",index)}</div>
      <div class="avr-legend">${legend(lines,index,d.dates[index])}</div>
      ${hint("图例按所选交易日显示净值与回撤。点选曲线可同步下方账本，延迟起点之前按持币计。")}
      ${grid(["全期方案","净收益","相对 A0","市场超额","回撤","夏普","平均仓位","日均换手","费用 / 元","滑点 / 元","成交","风险边界","期末陈旧"],rows)}
      ${hint("市场基准全期收益 "+pct(d.benchmark.at(-1)-1)+"。费用已扣除，滑点计入成交价。")}`);
  }
  const sum = (rows,k) => rows.reduce((v,r) => v+(r[k]||0),0);
  const reason = {position_limit:"仓位上限",no_previous_session_liquidity:"前日流动性不足",
    suspended:"停牌",upper_limit:"涨停",lower_limit:"跌停",no_open:"缺少开盘价",insufficient_cash:"现金不足"};

  function orders(rows) {
    if (!rows.length) return hint("该日无委托。可切换到调仓执行日查看成交、费用与未成交原因。");
    return grid(["股票","信号日","方向","目标权重","委托股数","成交股数","开盘价","成交价","费用 / 元","滑点 / 元","净现金流 / 元","执行结果"],
      rows.map(r => [h(r.stock),h(r.signal_date),r.side === "BUY" ? "买入" : "卖出",pct(r.target_weight),
        count(r.requested_shares),count(r.filled_shares),decimals(r.open,2),decimals(r.price,4),money(r.fee),
        money(r.modeled_slippage_paid),money(r.cash_flow),
        h((r.status === "filled" ? "成交" : reason[r.reason] || r.reason || r.status) + (r.possible_risk_warning_boundary ? " · 风险边界" : ""))]),3);
  }

  function groups(rows, key) {
    const grouped = new Map();
    for (const r of rows) {
      const label = r[key] || "未分类";
      if (!grouped.has(label)) grouped.set(label,{name:label,pnl:0,value:0,n:0});
      const v = grouped.get(label);
      v.pnl += r.pnl || 0;
      v.value += r.market_value || 0;
      v.n += Number(r.shares > 0);
    }
    return [...grouped.values()];
  }

  function journal(d, date, tab) {
    const a = selected(d), l = d.ledger;
    const day = l.days.find(r => r.date === date);
    if (!day) return hint("尚未到达所选调仓起点，持有初始现金 "+money(d.capital)+" 元。");
    const fills = l.orders.filter(r => r.date === date);
    const positions = l.positions.filter(r => r.date === date).sort((x,y)=>y.market_value-x.market_value);
    const pnl = l.pnl.filter(r => r.date === date);
    const byStock = new Map(groups(pnl,"stock").map(r=>[r.name,r.pnl]));
    const sectors = groups([...positions,...pnl],"industry").sort((x,y)=>y.value-x.value);
    const book = () => grid(["股票","行业","收盘股数","估值日","估值价","市值 / 元","实际权重","当日损益 / 元"],
      positions.map(r => [h(r.stock),h(r.industry),count(r.shares),h(r.mark_date)+(r.mark_is_stale?" · 陈旧":""),
        decimals(r.mark_price,2),money(r.market_value),pct(r.market_value/day.equity),money(byStock.get(r.stock))]),2);
    const industry = () => grid(["行业代码","持股数","市值 / 元","收盘权重","当日损益 / 元"],
      sectors.map(r => [h(r.name),count(r.n),money(r.value),pct(r.value/day.equity),money(r.pnl)]));
    const risk = () => metrics([["最大单股",pct((positions[0]?.market_value||0)/day.equity)],
      ["最大行业",pct((sectors[0]?.value||0)/day.equity)],["陈旧估值",count(day.stale_positions)],
      ["退市持仓",count(day.delisted_positions)],["未完全成交",count(fills.filter(r=>r.status!=="filled").length)],
      ["当日风险边界成交",count(fills.filter(r=>r.possible_risk_warning_boundary && r.filled_shares>0).length)]]) +
      hint(`全期风险警示状态未知的成交 ${count(a.unknown_warning)} 笔，疑似风险警示边界成交 ${count(a.warning_fills)} 笔。风险边界为模拟诊断，无法证明实际可成交。`);
    const contributions = () => {
      const cumulative = groups(l.pnl.filter(r=>r.date<=date),"stock").sort((x,y)=>y.pnl-x.pnl);
      return hint("损益按收盘市值变动加成交净现金流核算，包含已卖出股票，费用与滑点已计入。累计至该日 "
        +money(day.equity-d.capital)+" 元。") + grid(["股票","当日损益 / 元","累计损益 / 元","相对初始资金贡献"],
        cumulative.map(r=>[h(r.name),money(byStock.get(r.name)||0),money(r.pnl),pct(r.pnl/d.capital)]));
    };
    const parts = {positions:book,orders:()=>orders(fills),industry,risk,pnl:contributions};
    return metrics([["收盘权益 / 元",money(day.equity)],["现金 / 元",money(day.cash)],["实际仓位",pct(day.market_value/day.equity)],
      ["当日损益 / 元",money(sum(pnl,"pnl"))],["持股数",count(positions.length)],["成交 / 委托",count(day.fill_count)+" / "+count(day.order_records)]])
      + parts[tab]();
  }

  function dates(d, date, tab) {
    const sessions = d.ledger.days.filter(x => x.order_records>0);
    return `<section class="panel avr-book">
      <div class="panel-head"><h2>${h(d.arm)} · 逐日账本</h2>
        <div class="avr-fields">
          ${field("date","收盘交易日",d.dates.map(k=>[k,k]),date)}
          ${field("rebalance","调仓执行日",[["","请选择日期"],...sessions.map(k=>[k.date,k.date+" · "+k.fill_count+" 笔成交"])],date)}
        </div></div>
      <div class="avr-step"><button type="button" class="table-button" data-move="-1">前一日</button>
        <input type="range" min="0" max="${d.dates.length-1}" value="${d.dates.indexOf(date)}" aria-label="切换回放交易日">
        <button type="button" class="table-button" data-move="1">后一日</button></div>
      <div class="avr-tabs" role="group" aria-label="回放明细">${Object.entries({positions:"持仓",orders:"委托与交易",industry:"行业分布",risk:"风险",pnl:"收益归因"})
        .map(([k,v])=>`<button type="button" data-ledger="${k}" aria-pressed="${k===tab}">${v}</button>`).join("")}</div>
      <div class="avr-journal">${journal(d,date,tab)}</div></section>`;
  }

  function render(root, mode, data, initial) {
    let date = initial || data.end;
    let tab = "positions";
    const lines = series(data);
    const index = data.dates.indexOf(date);
    if (index < 0) throw new Error("指定交易日不属于本次开发回放。");
    const compare = comparison(data, lines, index);
    const book = dates(data,date,tab);
    root.innerHTML = controls(mode,data,date)+overview(data)
      +(mode === "backtest" ? compare + book + '<div id="av-lab"></div>' : book + compare);
    const find = q => root.querySelector(q);
    function update() {
      const i = data.dates.indexOf(date);
      find('[data-avr="date"]').value = date;
      const rebalance = find('[data-avr="rebalance"]');
      rebalance.value = date;
      if (!rebalance.value) rebalance.value = "";
      find('input[type="range"]').value = String(i);
      find('[data-move="-1"]').disabled = i === 0;
      find('[data-move="1"]').disabled = i === data.dates.length-1;
      for (const btn of root.querySelectorAll("[data-ledger]")) btn.setAttribute("aria-pressed",String(btn.dataset.ledger===tab));
      for (const marker of root.querySelectorAll(".avr-marker")) {
        const x = 60+712*i/(data.dates.length-1);
        marker.setAttribute("x1",x);
        marker.setAttribute("x2",x);
      }
      find(".avr-links").innerHTML = sources(mode,data,date);
      find(".avr-legend").innerHTML = legend(lines,i,date);
      find(".avr-journal").innerHTML = journal(data,date,tab);
    }
    function choose(day) {
      if (!day || day === date) return;
      date = day;
      history.replaceState(null,"",link(mode,data,date));
      update();
    }
    root.addEventListener("change", e => {
      const name = e.target.dataset.avr;
      if (!name) return;
      const v = e.target.value;
      if (name === "date" || name === "rebalance") {
        if (name === "rebalance") tab = "orders";
        if (v && v === date) update();
        else choose(v);
        return;
      }
      const values = {};
      if (name === "add" && v) values.compare = [...peerIds(data),v].join(",");
      if (name === "arm") {
        values.arm = v;
        if (data.arm !== "A0" && peerIds(data).includes(v)) {
          values.compare = peerIds(data).map(k => k===v ? data.arm : k).join(",");
        }
      }
      if (name === "offset") values.offset = v;
      if (name === "cost") { values.cost = v; if(v!=="double") values.offset = 0; }
      location.hash = link(mode,data,date,values);
    });
    find('input[type="range"]').addEventListener("input",e=>choose(data.dates[Number(e.target.value)]));
    root.addEventListener("click", e => {
      const btn = e.target.closest("button")?.dataset;
      if (btn?.experiment!==undefined) {
        const lab=find("#v3-experiment");
        if (lab) {lab.open=true; lab.querySelector("summary").focus();lab.scrollIntoView({block:"start"});}
      }
      if (btn?.move) choose(data.dates[data.dates.indexOf(date)+Number(btn.move)]);
      if (btn?.ledger) { tab = btn.ledger; update(); }
      if (btn?.drop) location.hash = link(mode,data,date,{compare:peerIds(data).filter(id=>id!==btn.drop).join(",") || "none"});
      const svg = e.target.closest("svg[data-series]");
      if (svg) {
        const box = svg.getBoundingClientRect();
        const t = Math.min(1, Math.max(0,((e.clientX-box.left)*790/box.width-60)/712));
        choose(data.dates[Math.round(t*(data.dates.length-1))]);
      }
    });
    update();
    if (mode === "backtest") window.dispatchEvent(new CustomEvent("khquant:adaptive-replay",{detail:data}));
  }
  async function open(host, mode, route) {
    controller?.abort();
    const signal = (controller = new AbortController()).signal;
    const root = document.createElement("div");
    root.className = "avr-root";
    root.innerHTML = '<p role="status">正在核验 V3 版本、交易日与逐笔账本…</p>';
    host.append(root);
    try {
      const trigger = mode === "backtest" ? "selection" : "tab";
      const params = new URLSearchParams(route);
      if (params.get(trigger) !== "adaptive" || [...params.keys()].some(k =>
        ![trigger,"run","arm","cost","offset","date","compare"].includes(k) || params.getAll(k).length !== 1 || !params.get(k))) {
        throw new Error("V3 回放链接参数有冲突，请仅选择一个研究版本。");
      }
      params.delete(trigger);
      params.delete("date");
      const data = await api("/api/adaptive/replay?"+params,{signal});
      if (signal.aborted || !root.isConnected || requestedPage() !== mode) return;
      if (data.research_only !== true || data.development_only !== true || data.fold !== "oos_2" ||
          data.curves[0]?.id !== "A0" || !selected(data) || !focus(data) ||
          ["run","arm","cost","offset"].some(k => params.has(k) && params.get(k)!==String(data[k==="run"?"run_id":k]))) {
        throw new Error("回放来源、方案或日期不匹配。");
      }
      render(root,mode,data,route.get("date"));
    } catch (error) {
      if (!signal.aborted) root.innerHTML = empty("V3 回放暂不可用",error.message)
        +`<a class="button" href="#${mode}?${new URLSearchParams(routes[mode])}">查看最新 V3 研究</a>
          <a class="button" href="#expert?tab=history">查看历史研究</a>`;
    }
  }

  function closeBacktest() {
    if (!replayHost) return;
    replayHost.remove();
    replayHost = null;
    page.classList.remove("avr-active");
  }

  function backtest(route) {
    closeBacktest();
    page.classList.add("avr-active");
    replayHost = document.createElement("div");
    replayHost.className = "avr-host";
    replayHost.innerHTML = `<div class="page-head avr-title"><div><h1>策略回测</h1><p>查看已核验的历史研究账本。</p></div>
      <a class="button" href="#backtest?selection=production">返回生产回测</a></div>`;
    page.append(replayHost);
    return open(replayHost,"backtest",route);
  }

  return {backtest,closeBacktest,allocation:(host,route)=>open(host,"allocation",route)};
})();
