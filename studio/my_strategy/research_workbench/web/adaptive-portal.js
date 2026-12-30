"use strict";

// A pinned V3 run never changes the execution selector or the active portfolio.
(() => {
  const params = () => new URLSearchParams(location.hash.split("?")[1]);
  const names = {knn:"连续近邻",multi:"多模态",rag:"RAG",trend:"趋势",momentum:"动量",
    breakout:"突破",reversal:"反转",volume:"量价",industry:"行业轮动",defense:"防御",liquidity:"流动性"};
  const criteria = {excess:"超额",drawdown:"回撤",sharpe:"夏普",calmar:"Calmar",stability:"起点",
    market:"市场",cost:"成本",recent:"近期",reliability:"证据"};
  const title = (a,b="") => `<div class="panel-head"><h2>${h(a)}</h2>${b ? `<small>${h(b)}</small>` : ""}</div>`;
  const note = s => `<p class="v3-note">${h(s)}</p>`;
  const link = (url,name) => `<a class="table-button" href="${h(url)}">${h(name)}</a>`;
  const numeric = name => [name,"numeric"];
  const isPinned = () => params().has("v3_run") || (requestedPage()==="adaptive" && params().has("run"));
  function label(model) {
    const raw = model?.label || "";
    const found = raw.match(/^KNN (\d+(?:\.\d+)?)% \+ 多模态 (\d+(?:\.\d+)?)% · RAG (\d+(?:\.\d+)?)%$/);
    if (!found) return raw;
    const r = Number(found[3])/100;
    return `名义分配　KNN ${pct((1-r)*Number(found[1])/100)}　多模态 ${pct((1-r)*Number(found[2])/100)}　RAG ${pct(r)}`;
  }
  function route(page, data, arm, view) {
    const p = params();
    const q = {run:data.run_id,arm:arm || p.get("arm") || "A18",cost:p.get("cost") || "double",offset:p.get("offset") || "0"};
    if (page==="backtest") q.selection="adaptive";
    if (page==="allocation") q.tab="adaptive";
    if (page==="adaptive") q.view=view || "ranking";
    if (page==="expert") {q.tab=view || "models"; q.v3_run=q.run; delete q.run;}
    return "#" + page + "?" + new URLSearchParams(q);
  }
  function actions(data,arm) {
    return `<div class="v3-actions">${link(route("backtest",data,arm),"回放账本")}${link(route("allocation",data,arm),"查看组合")}</div>`;
  }
  function distribution(d) {
    const keys=["knn","multi","rag","factors","base"];
    const labels=["KNN","多模态","RAG","策略因子","原分回退"];
    const row = (name,v) => `<div class="v3-compare"><b>${h(name)}</b><div class="v3-band" aria-hidden="true">${
      keys.map((key,i)=>`<i class="v3-c${i}" style="width:${Math.max(0,Math.min(1,v[key]||0))*100}%"></i>`).join("")}</div>
      ${keys.map((key,i)=>`<span><small>${labels[i]}</small>${pct(v[key])}</span>`).join("")}</div>`;
    return `<div class="v3-weights">
      <div class="v3-compare v3-caption"><b>选股评分</b><small>各项合计 100%</small>${
      labels.map((n,i)=>`<span><i class="v3-c${i}"></i>${n}</span>`).join("")}</div>
      ${row("A0 名义配方",d.nominal)}${row("A0 当日均值",d.effective)}${row("A18 当日均值",d.adaptive)}</div>
      ${note(`共 ${count(d.stats.pool)} 只可评股，${count(d.stats.pool-d.stats.with_rag)} 只缺少 RAG 案例，其权重按配方转给其他专家。资金占比见持仓明细。`)}`;
  }
  function overview(d) {
    const base=d.profiles.find(r=>r.id==="A0");
    return title("执行配方与研究配方",`${d.as_of} 收盘　模型修订 ${d.revision}`) + distribution(d) +
      `<div class="v3-footer"><span>${h(d.last.state)}　风险 ${decimals(d.last.risk*100,1)} / 100　前 20 名重合 ${count(d.overlap)} 只</span>
      ${link(route("adaptive",d,"A18","experts"),"查看调整依据")}${link("#expert?tab=observations","候选观察")}</div>` +
      (base?.affected_paths ? note(`开发复验中正式基准有 ${base.affected_paths} 条风险路径。V3 ${d.winner?"仅通过开发筛选":"尚无通过筛选的候选"}，不参与现有账户的自动接管。`) : "");
  }
  function observe(d) {
    const lookup=d.observations || {A18:d.forward};
    return title("独立模拟观察","与同版 A0 配对，收盘封存，次日开盘模拟") +
      scrollTable([["方案"],["状态"],["首个可采日"],["收盘进度"],["调仓周期"],numeric("双倍净收益"),numeric("相对 A0"),["核验说明"]],
        ["A17","KnnAdd","A18"].map(id=>{
          const o=lookup[id];
          const min=Math.max(o?.min_sessions||0,(o?.min_cycles||0)*d.period+1);
          return [link(route("backtest",d,id),id),h(o?.status||"该版未登记"),h(o?.first_session),
            o ? `${count(o.sessions)} / ${count(min)}` : "—",o?`${count(o.cycles)} / ${count(o.min_cycles)}`:"—",
            pct(o?.net_return),pct(o?.delta?.double),h(o?.message)];
        })) + note("每个方案独立封存。漏采不回填，换版不拼接。观察结果不自动更改执行账户。") +
      `<div class="v3-footer">${link(route("adaptive",d,"A18","ranking"),"开发筛选依据")}${link("#expert?tab=evolution","执行账户接管设置")}${link("#expert?tab=history","发布及回退记录")}</div>`;
  }
  function models(d, factors=false) {
    if (!d.diagnostics) return note("等待同版诊断。");
    const ids=Object.keys(names).filter((_,i)=>factors?i>=3:i<3);
    const row=d.last;
    const horizons=["5","14"];
    const table=scrollTable([["信号"],["参与状态"],numeric("平均权重"),numeric("覆盖"),numeric("最高同分"),
      ...horizons.flatMap(n=>[numeric(n+" 日 IC"),numeric(n+" 日 ICIR")]),...(factors?[["相关最高"],numeric("相关系数"),numeric("边际 IC · 5日")]:[numeric("置信度 / 相似度")])],
      ids.map(k=>{
        const r=d.diagnostics[k];
        return [h(names[k]),h(row.health[k]),pct(row.weights[k]),pct(row.coverage[k]),pct(row.ties[k]),
          ...horizons.flatMap(n=>[decimals(r.horizons[n].rank_ic,4),decimals(r.horizons[n].icir,3)]),
          ...(factors?[h(names[r.peer?.slice(2)]),decimals(r.correlation,3),decimals(r.ablation?.["5"]?.rank_ic_delta,4)]:[decimals(d.stats.confidence[k],3)])];
      }));
    const recent=scrollTable([["信号"],...horizons.flatMap(n=>[5,20,60,120].map(days=>numeric(`${n} 日 / ${days} 期`)))],
      ids.map(k=>[h(names[k]),...horizons.flatMap(n=>[5,20,60,120].map(days=>decimals(d.feedback[n]?.ic?.[days]?.[k],4)))]));
    return title(factors?"因子有效性与重叠":"专家模型与近期表现",`评分日 ${d.as_of}　开发复验截止 ${d.end}`)+table+
      note(factors?"边际 IC 为等权全因子与剔除该因子后的同池 Rank IC 差。高相关意味着可能重复计分。":
        `原近邻最大同分 ${count(d.stats.old_knn_ties)} 只，连续近邻有 ${count(d.stats.knn_unique)} 个不同分数。RAG 展示平均案例相似度。IC 和 ICIR 取第二开发折。`)+
      `<details class="v3-drawer"><summary>到期反馈与滚动 Rank IC　五日反馈截至 ${h(row.feedback_through)}</summary>
      ${recent}${note("列名表示预测期限 / 最近已到期的信号期数。未成熟或无法核验的退出价格不参与统计。")}</details>`;
  }
  function extensionPanel(d) {
    return `<details class="v3-drawer" data-extensions="${h(d.run_id)}"><summary>扩展因子 · 仅限开发期诊断</summary>
      <div aria-live="polite">${note("正在核对开发快照…")}</div></details>`;
  }
  document.addEventListener("toggle",async event=>{
    const el=event.target, run=el.dataset?.extensions;
    if (!run || !el.open || el.dataset.busy) return;
    el.dataset.busy="1";
    const target=el.querySelector("div");
    try {
      for(let attempt=0; attempt<8 && el.isConnected && el.open; ++attempt) {
        const x=await api("/api/adaptive/extensions?"+new URLSearchParams({run}));
        if (x.run_id!==run || !x.development_only || !x.research_only) throw new Error("开发快照不一致。");
        target.innerHTML=note(x.start+" 至 "+x.end+" · "+x.message)+note(x.p2.reason);
        if(x.status==="ready"){
          const horizons=["5","14"];
          target.insertAdjacentHTML("beforeend",scrollTable([["因子"],["算法"],numeric("覆盖"),numeric("5 日 IC"),numeric("14 日 IC"),
            ["最相关因子"],numeric("秩相关"),...["一","二"].flatMap(f=>horizons.map(n=>numeric("第"+f+"折 · "+n+" 日 IC")))],
            x.rows.map(r=>[h(r.label),h(r.formula),pct(r.coverage),...horizons.map(n=>decimals(r.horizons[n].rank_ic,4)),
              h(names[r.peer?.slice(2)] || r.peer),decimals(r.correlation,3),...["oos_1","oos_2"].flatMap(f=>horizons.map(n=>decimals(r.folds[f][n].rank_ic,4)))])));
          return;
        }
        if(x.status!=="pending") return;
        await new Promise(resolve=>setTimeout(resolve,2000));
      }
    } catch(err){target.innerHTML=note(err.message);}
    finally{delete el.dataset.busy;}
  },true);
  function recipes(d) {
    if (!d.profiles) return "";
    const arm=params().get("arm")||"A18";
    const list=[...d.profiles].sort((a,b)=>Number(b.id===arm)-Number(a.id===arm));
    const scores=d.ratings;
    return title("配方与组合验证","开发期 · 默认起点 · 双倍成本")+
      (d.search?.TPE && d.search?.NSGA ? note("第一折搜索 A8 至 A11、A17、A18、Ridge 与 A0 的混合，候选占比为 20% 至 100%，步长 20%。"+
        Object.entries(d.search).map(([id,r])=>id+" 选定 "+r.arm+" 占 "+pct(r.share)+"，A0 占 "+pct(1-r.share)).join("。")+"。"):"")+
      scrollTable([["配方"],["策略"],numeric("累计净收益"),numeric("最大回撤"),numeric("对照评分 / 100"),["关联账本"]],
      list.map(r=>[h(r.id),h(r.label),pct(r.net_return),pct(r.drawdown),decimals(scores?.[r.id]?.total,2),actions(d,r.id)]))+
      (scores?`<details class="v3-drawer"><summary>查看 100 分制各项得分</summary>${
        note("单独对照，不改变原排序、晋级条件或观察版本。超额等指标按与 A0 的差异缩放，近期取开发折最后 20 日。存在风险路径时扣减可靠性。")}
        ${scrollTable([["配方"],...Object.entries(criteria).map(([k,n])=>numeric(n+" / "+d.rating_weights[k]))],
          list.map(r=>[h(r.id),...Object.keys(criteria).map(k=>decimals(scores[r.id].points[k],2))]))}</details>`:"");
  }
  function history(data) {
    if (!data?.records) return note("暂无可核验的版本记录。");
    return title("V3 研究版本",`已完成 ${data.records.length} 次，未完成或未核验 ${data.incomplete} 次`)+
      scrollTable([["生成时间"],["评分日"],["模型修订"],["观察状态"],["版本及结果"]],
        data.records.map(d=>[h(d.created.slice(0,19).replace("T"," ")),h(d.as_of),h(d.revision),h(d.forward),
        link(route("adaptive",d,"A18","ranking"),d.run_id.slice(0,22))]))+
      note("固定版本只读。每个链接保留当时的评分、观察进度和费用口径。");
  }
  function controls(s) {
    if (!s) return note("V3 调度状态待核验。");
    const msg=arr(s.reasons).join("，");
    return title("V3 每日研究",s.automatic ? (s.dependencies_ready?"已开启":"等待前置任务"):"已暂停")+
      `<div class="v3-footer"><span>${h(msg || "收盘日结和 V2 评分就绪后按日运行，同版自动去重。")}</span>
      ${!readOnlyPreview && !isPinned() && s.can_configure?`<button type="button" class="button button-quiet" data-v3-enable="${!s.automatic}">${s.automatic?"暂停":"开启"} V3 每日研究</button>`:""}
      ${link("#adaptive","查看研究")}${link("#expert?tab=evaluation","机器学习研究设置")}</div>`+
      note("只控制 V3 后续研究。暂停将中断新收盘采集，遗漏的观察日不能事后补录。原模型训练与账户接管分别管理。");
  }
  function strip(d,page) {
    const r=d.last;
    const risk=d.profiles.find(a=>a.id==="A0");
    const txt={
      portfolio:"评分权重与资金仓位分别核算。对照前 20 名重合 "+d.overlap+" 只",
      risk:"基准开发回放有 "+risk?.affected_paths+" 条风险路径，独立观察不改变执行风控",
      recap:"对照开发回放的专家、因子和成本贡献",
      market:`${r.state}，风险值 ${decimals(r.risk*100,1)}，五日反馈截至 ${text(r.feedback_through)}`,
      quality:`连续近邻覆盖 ${pct(r.coverage.knn)}，RAG 覆盖 ${pct(r.coverage.rag)}，反馈截至 ${text(r.feedback_through)}`,
      intent:"个人意向组合独立保存，研究评分不改动持仓",watch:"研究评分用于对照，不改变自选股",
      daily:`${r.state}，KNN ${pct(r.weights.knn)}，多模态 ${pct(r.weights.multi)}，RAG ${pct(r.weights.rag)}，因子 ${pct(d.adaptive.factors)}`,
      "stock-chart": d.stock ? `${d.stock.stock}　A0 ${decimals(d.stock.base*100,2)} 分　A18 ${decimals(d.stock.score*100,2)} 分　第 ${count(d.stock.rank)} 名`:"该日无可核验的 V3 评分",
      backtest:"浏览 27 组开发回放、调仓起点与不同成本",allocation:"按同一回放查看候选持仓、行业分布和交易"
    };
    const view={risk:"observations",recap:"returns",quality:"experts",watch:"stock",intent:"stock","stock-chart":"stock"}[page]||"market";
    const url=route("adaptive",d,"A18",view)+(d.stock?"&stock="+encodeURIComponent(d.stock.stock):"");
    return `<div class="v3-brief"><strong>V3 研究　${h(d.as_of)}</strong><span>${h(txt[page])}</span>${link(url,"查看依据")}</div>`;
  }
  function matches(a,d) {
    return a?.as_of===d.as_of && a.package_id===d.package_id && a.model_id===d.model_id &&
      (a.lifecycle_revision==null || a.lifecycle_revision===d.revision) && (!a.ledger_run_id || a.ledger_run_id===d.ledger);
  }
  function compare(parent,symbols,account) {
    if (!parent || !symbols.length || symbols.length>100) return;
    const el=document.createElement("details");
    el.className="v3-drawer";
    el.innerHTML="<summary>对照同日 A0 与 A18 评分</summary><div aria-live='polite'></div>";
    parent.append(el);
    el.addEventListener("toggle",async()=>{
      if(!el.open || el.dataset.busy) return;
      el.dataset.busy="1";
      const body=el.querySelector("div");
      body.innerHTML=note("正在核对收盘版本…");
      try {
        const d=await api("/api/adaptive/summary?"+new URLSearchParams({symbols:symbols.join(",")}));
        if(!el.isConnected) return;
        if(d.status!=="ready" || !d.research_only || !matches(account,d)) {
          body.innerHTML=note("暂无与此账户同日、同包的研究评分。");
          return;
        }
        body.innerHTML=note(d.as_of+" · 按百分制显示选股评分。未入研究池的证券保留空值。")+
          scrollTable([["股票"],numeric("A0 分数"),numeric("A18 分数"),numeric("全池排名"),numeric("KNN 权重"),numeric("RAG 权重")],
            symbols.map(s=>{
              const row=d.stocks[s];
              if(!row) return [h(s),"—","—","—","—","—"];
              return [link(route("adaptive",d,"A18","stock")+"&stock="+encodeURIComponent(s),s),
                decimals(row.base*100,2),decimals(row.score*100,2),count(row.rank),pct(row.weights.knn),pct(row.weights.rag)];
            }));
      } catch(err){body.innerHTML=note(err.message);}
      finally{delete el.dataset.busy;}
    });
  }
  const box=document.createElement("div");
  box.className="v3-context";
  const observer=new MutationObserver(attach);
  let target, host, current, timer, saving=false, chart=null, account=null, market=null;
  function attach() {
    if (box.isConnected || !host || host.hidden) return;
    if (target==="expert") host.prepend(box);
    else {
      const head=host.querySelector(":scope > .page-head, :scope > .report-tools");
      if (head) head.after(box); else host.prepend(box);
    }
  }
  async function load() {
    clearTimeout(timer);
    current?.abort();
    observer.disconnect();
    box.remove();
    const page=target=requestedPage()||"daily";
    const p=params(), tab=p.get("tab")||"lifecycle";
    host=page==="expert"?$("#expert-view-"+(["models","observations","training","evaluation","history","evolution"].includes(tab)?tab:"lifecycle")):$("#page-"+page);
    const pin=page==="expert"?p.get("v3_run"):null;
    if (!host || host.hidden || page==="adaptive" || p.get("selection")==="adaptive" || tab==="adaptive") return;
    if (page==="expert" && p.has("v3_run") &&
        (!pin || p.getAll("v3_run").length!==1 || !["models","observations"].includes(tab))) {
      box.innerHTML=note("研究编号无效或页面不支持固定研究。请从历史版本重新选择。");
      attach();return;
    }
    if (["report_run","run","run_id","revision","backtest_run","candidate_run","study","source_run","market_run",
         "model_version","model_id","close_run","package_id","date","intent_run"].some(k=>p.has(k)) || p.get("mode")==="archive" ||
        p.get("account")==="research_best" || p.get("selection")==="research_best") return;
    if (page==="stock-chart" && (!chart?.symbol || chart.replay)) return;
    if (page==="market" && (!market || market.mode==="archive")) return;
    const daily=["daily","portfolio","risk","recap"].includes(page);
    if (daily && !account) return;
    const request=current=new AbortController();
    const detailed=page==="expert" && ["models","evaluation"].includes(tab);
    const suffix=pin?"?"+new URLSearchParams({run:pin}):page==="stock-chart"?"?"+new URLSearchParams({stock:chart.symbol}):"";
    const historyView=page==="expert" && tab==="history";
    const endpoint=historyView?"history":detailed?"diagnostics":"summary";
    box.className="v3-context";
    const panel=["settings","expert","data"].includes(page);
    if (panel) {box.innerHTML=note("正在核验 V3 研究版本…");attach();}
    try {
      const d=await api("/api/adaptive/"+endpoint+(historyView?"":suffix),{signal:request.signal});
      if (request.signal.aborted || (requestedPage()||"daily")!==page) return;
      let html="";
      if (historyView) html=history(d);
      else if (d.status!=="ready" || !d.research_only) {
        if (!panel && d.status!=="running") return;
        html=note(d.message || "暂无同版 V3 研究。")+(d.settings?controls(d.settings):"");
        if (d.status==="running") timer=setTimeout(load,8000);
      } else {
        if (pin && d.run_id!==pin) throw new Error("历史版本不匹配。");
        if (daily && !matches(account,d)) return;
        if (page==="market" && market.date!==d.as_of) return;
        if (page==="stock-chart" && (chart.end||chart.date)!==d.as_of) return;
        if (page==="expert") {
          html=({lifecycle:()=>overview(d),models:()=>models(d)+models(d,true)+extensionPanel(d),
            observations:()=>observe(d),evolution:()=>controls(d.settings),
            training:()=>title("V3 训练来源",d.as_of)+note(`当前研究由正式包修订 ${d.revision} 提供专家输入。岭回归、PyTorch 门控和因子树仅在第一开发折拟合。`)+link(route("adaptive",d,"A18","recipes"),"查看配方实验"),
            evaluation:()=>`<details class="v3-drawer"><summary>V3 配方评分与开发期核验</summary>${recipes(d)}</details>`
          }[tab] || (()=>overview(d)))();
          if (pin) html=note(`已固定研究 ${pin}。仅显示该版本的研究证据。`)+html;
          else if (tab!=="evolution" && d.settings?.reasons?.length)
            html=note("最近核验日 "+d.as_of+" · "+d.settings.reasons.join("，"))+html;
        } else if (["settings","data"].includes(page)) html=controls(d.settings);
        else html=strip(d,page);
      }
      box.innerHTML=panel?`<section class="panel v3-panel">${html}</section>`:html;
      attach();
      if (!panel || page==="data") observer.observe(host,{childList:true});
    } catch (error) {
      if (!request.signal.aborted && panel) {box.innerHTML=note(error.message);attach();}
    }
  }
  box.addEventListener("click",async event=>{
    const t=event.target.closest("[data-v3-enable]");
    if (!t || saving || isPinned() || readOnlyPreview) return;
    saving=true;t.disabled=true;
    try {
      await api("/api/adaptive/settings",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({automatic:t.dataset.v3Enable==="true"})});
      await load();
    } catch(err) {t.disabled=false;box.insertAdjacentHTML("beforeend",note(err.message));}
    finally {saving=false;}
  });
  window.AdaptivePortal={route,actions,distribution,models,observe,recipes,history,label,controls,extensionPanel,compare};
  window.addEventListener("hashchange",()=>{chart=null;account=null;market=null;load();});
  window.addEventListener("khquant:daily-context",e=>{account=e.detail;if (["daily","portfolio","risk","recap"].includes(requestedPage()||"daily")) load();});
  window.addEventListener("khquant:market-context",e=>{market=e.detail;if (requestedPage()==="market") load();});
  document.addEventListener("khquant:stock-chart-context",e=>{chart=e.detail;if (requestedPage()==="stock-chart") load();});
  $("#refresh").addEventListener("click",load);
  load();
})();
