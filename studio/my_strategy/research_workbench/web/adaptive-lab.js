"use strict";

// The form always creates a separate research job. Archived portfolios stay immutable.
(() => {
  const factors={knn:"KNN",multi:"多模态",rag:"RAG",trend:"趋势",momentum:"动量",breakout:"突破",
    reversal:"反转",volume:"量价",industry:"行业轮动",defense:"防御",liquidity:"流动性"};
  const seeds={knn:15,multi:45,rag:20,trend:5,momentum:5,industry:5,defense:5};
  const sizes={equal:"等权",score:"分数加权",rank:"排名加权",confidence:"置信度",inverse_vol:"波动率倒数",
    risk_parity:"风险平价",min_variance:"最小方差"};
  const numbers={top_n:["持仓上限",20,3,50],period:["调仓间隔 · 交易日",14,2,30],batches:["分批数",1,1,5],
    max_weight:["单股上限",13,2,35],max_industry_weight:["行业上限",40,5,100],
    max_board_weight:["板块上限",50,10,100],cash_buffer:["现金缓冲",5,0,50],exposure:["目标敞口",100,10,100]};
  const fraction=k=>!["top_n","period","batches","trials"].includes(k);
  const input=([key,[name,value,min,max]])=>`<label>${h(name)}${fraction(key)?" (%)":""}
    <input type="number" name="${h(key)}" value="${value}" min="${min}" max="${max}" step="${fraction(key)?0.01:1}" required></label>`;
  function select(key,name,values,chosen) {
    return `<label>${h(name)}<select name="${key}">${Object.entries(values).map(([k,v])=>
      `<option value="${h(k)}"${k===chosen?" selected":""}>${h(v)}</option>`).join("")}</select></label>`;
  }
  function describe(p) {
    return h([p.signal==="fixed"?"手动配比":p.signal,sizes[p.sizing],p.top_n+" 只",p.period+" 日",
      p.batches+" 批",p.risk==="market"?"市场控仓":"固定敞口"].join(" · "));
  }
  function details(p) {
    return `${describe(p)}<br>单股 ${pct(p.max_weight)} · 行业 ${pct(p.max_industry_weight)} · 板块 ${pct(p.max_board_weight)}
      · 现金 ${pct(p.cash_buffer)} · 敞口 ${pct(p.exposure)}${p.weights?"<br>"+Object.entries(p.weights)
        .filter(([,v])=>v>0).map(([k,v])=>h(factors[k])+" "+pct(v)).join(" · "):""}`;
  }
  function chart(points) {
    if (!points?.length) return "";
    const keys=["candidate","base","benchmark"], values=points.flatMap(p=>keys.map(k=>p[k]));
    const low=Math.min(...values), span=Math.max(...values)-low||1;
    const lines=keys.map((k,i)=>`<polyline fill="none" stroke="${["var(--teal)","#6489c2","#a0a9b0"][i]}"
       stroke-width="${i?1.6:2.4}" vector-effect="non-scaling-stroke" points="${points.map((p,j)=>
        `${800*j/Math.max(1,points.length-1)},${149-140*(p[k]-low)/span}`).join(" ")}"/>`).join("");
    return `<p class="v3-note">双倍成本净值　<b style="color:var(--teal)">● 方案</b>　<b style="color:#6489c2">● A0</b>　● 市场基准
     　区间 ${low.toFixed(3)} – ${(low+span).toFixed(3)}</p><svg viewBox="0 0 800 160" preserveAspectRatio="none"
      role="img" aria-label="方案、A0 与基准净值">${lines}</svg>`;
  }
  const pp=n=>Number.isFinite(n)?(100*n).toFixed(2)+" 个百分点":"—";
  function result(r) {
    const rows=Object.entries({normal:"常规",double:"双倍",stress:"三倍"}).flatMap(([k,name])=>
      [["方案",r.candidate[k]],["A0",r.baseline[k]]].map(([tag,x])=>[name,tag,pct(x.net_return),pct(x.excess_return),
        pct(x.drawdown),pct(x.turnover),decimals(x.sharpe,2),count(x.trade_count),decimals(x.fees,2),decimals(x.slippage,2)]));
    return `<hr><h3>第二开发折 · ${h(r.start)} 至 ${h(r.end)} · ${count(r.sessions)} 日</h3>
      <p>${details(r.selected)}</p>
      <p>双倍成本较 A0 <strong>${pp(r.delta)}</strong>　配对 95% 区间 ${pp(r.ci95_low)} 至 ${pp(r.ci95_high)}</p>
      <p class="v3-note">${h(r.reasons.join(" · ")||"仅作开发验证，未通过独立观察。")}</p>${chart(r.equity)}
      ${scrollTable(["成本","对照","净收益","较市场","回撤","日均换手","夏普","成交笔数","费用 / 元","滑点 / 元"].map(s=>[s]),rows)}
      ${r.trials.length?`<details class="v3-drawer"><summary>第一折搜索 · ${count(r.trials.length)} 个方案</summary>
        <p>${h(r.search_rule)}</p>${scrollTable([["序号"],["配方与约束"],["综合分"],["净收益"],["较 A0"],["回撤"],["日均换手"]],
        r.trials.map(t=>[h(t.id),details(t.params),decimals(t.score,2),pct(t.net_return),pp(t.delta),pct(t.drawdown),pct(t.turnover)]))}</details>`:""}
      <details class="v3-drawer"><summary>实验输入和版本</summary><p>${details(r.params)}</p>
      <small>实验 ${h(r.run_id)}<br>评分 ${h(r.score_run)}<br>来源 ${h(r.source_run)}</small></details>`;
  }
  window.addEventListener("khquant:adaptive-replay",({detail:d})=>{
    const root=document.querySelector("#av-lab");
    if (!root || !d?.run_id) return;
    const choices=Object.fromEntries(d.arms.filter(a=>/^(A([0-9]|1[0-8])|Ridge|KnnState|LightGBM|MultiSwap|KnnAdd)$/.test(a.id))
      .map(a=>[a.id,a.id+" · "+a.label]));
    choices.fixed="手动配比";
    root.innerHTML=`<details class="v3-drawer" id="v3-experiment"><summary>自定义回测与参数搜索</summary>
      <p class="v3-note">以本轮评分为起点，独立构建组合。使用两个开发折，固定从首日起算，保留三档成本。仅供研究，不会更改上方账本、观察名单或正式账户。</p>
      ${choices[d.arm]?"":'<p class="v3-note">此方案包含额外约束，实验默认从 A18 信号开始。</p>'}
      <form><div class="v3-fields">
      ${select("mode","实验方式",{single:"单次回测",search:"有限搜索"})}
      ${select("signal","信号来源",choices,choices[d.arm]?d.arm:"A18")}
      ${select("sizing","个股配置",sizes)}${select("risk","仓位管理",{none:"固定敞口",market:"市场控仓"})}</div>
      <fieldset hidden disabled data-search>${input(["trials",["搜索次数",8,2,24]])}
        <p class="v3-note">第一折搜索信号或配比、配置方法、持仓数、调仓周期与风险开关。第二折只做验证。五日因子树仅支持单次回测。</p></fieldset>
      <fieldset hidden disabled data-weights><legend>手动分配 · 合计 <output></output></legend><div class="v3-fields">
        ${Object.entries(factors).map(([k,n])=>input([k,[n,seeds[k]||0,0,100]])).join("")}</div></fieldset>
      <div class="v3-fields">${Object.entries(numbers).map(input).join("")}</div>
      <p class="v3-note">持仓数与调仓间隔均需能被分批数整除。手动配比须合计 100%。</p>
      <button type="submit" class="button button-primary" disabled>启动独立实验</button></form>
      <div class="v3-lab-status" aria-live="polite"></div><div role="alert"></div>
      <div data-history class="v3-fields"></div><div data-result></div><div data-other></div></details>`;
    const el=s=>root.querySelector(s), form=el("form"), fields=form.elements, btn=el("button"),
      error=el('[role="alert"]'), message=el(".v3-lab-status"), history=el("[data-history]");
    let token=0,timer,started=false;
    const alive=()=>root.isConnected && requestedPage()==="backtest" && new URLSearchParams(location.hash.split("?")[1]).get("selection")==="adaptive";
    const weightTotal=()=>Object.keys(factors).reduce((sum,k)=>sum+Number(fields[k].value),0);
    function adjust(){
      for(const [key,hide] of [["weights",fields.signal.value!=="fixed"],["search",fields.mode.value!=="search"]]){
        const group=el("[data-"+key+"]");group.hidden=group.disabled=hide;
      }
      el("output").textContent=weightTotal().toFixed(2)+"%";
    }
    form.addEventListener("input",adjust);adjust();
    async function refresh(id="") {
      if (!alive()) return;
      clearTimeout(timer);
      const seq=++token;
      btn.disabled=true;error.textContent="";
      try {
        const x=await api("/api/adaptive/lab"+(id?"?"+new URLSearchParams({run_id:id}):""));
        if (seq!==token || !alive()) return;
        const list=(x.history||[]).filter(t=>t.source_run===d.run_id);
        if (!id && x.status==="ready" && x.result?.source_run!==d.run_id && list.length) return refresh(list[0].run_id);
        const match=x.result?.source_run===d.run_id;
        message.textContent=x.status==="ready" && !match?"本轮还没有自定义实验。":x.message;
        if (readOnlyPreview) message.textContent+=" 预览只读。";
        history.innerHTML=list.length?select("past","本轮实验",Object.fromEntries(list.map(t=>[t.run_id,
          t.run_id.slice(0,15)+" · "+(t.signal==="fixed"?"手动配比":t.signal)+" · 双倍成本 "+pp(t.delta)])),match?x.result.run_id:""):"";
        if (list.length && !match) {
          const choice=history.querySelector("select");
          const placeholder=new Option("选择已完成的实验","",false,true);
          placeholder.disabled=true;
          choice.prepend(placeholder);
          choice.selectedIndex=0;
        }
        el("[data-result]").innerHTML=match?result(x.result):"";
        const others=[...new Set((x.history||[]).map(t=>t.source_run).filter(v=>v!==d.run_id))];
        el("[data-other]").innerHTML=others.length?`<details class="v3-drawer"><summary>其他研究版本的实验</summary>
          <p>切换到实验所属的收盘版本后，展开自定义实验查看当时的结果。</p>
          ${others.map(v=>`<p><a href="#backtest?selection=adaptive&amp;arm=A18&amp;run=${encodeURIComponent(v)}">${h(v)}</a></p>`).join("")}</details>`:"";
        btn.disabled=!x.can_run || readOnlyPreview;
        if (x.status==="running") timer=setTimeout(()=>refresh(),4000);
      } catch(e){if (seq===token) error.textContent=e.message;}
    }
    history.addEventListener("change",e=>refresh(e.target.value));
    el("details").addEventListener("toggle",e=>{
      if(e.target.open && !started) {started=true;refresh();}
    });
    form.addEventListener("submit",async e=>{
      e.preventDefault();
      if (btn.disabled || readOnlyPreview || !alive()) return;
      const body={source_run:d.run_id};
      error.textContent="";
      for (const k of ["mode","signal","sizing","risk"]) body[k]=fields[k].value;
      for (const k of Object.keys(numbers)) body[k]=Number(fields[k].value)/(fraction(k)?100:1);
      if (body.mode==="search") body.trials=Number(fields.trials.value);
      if (body.signal==="fixed") {
        if (Math.abs(weightTotal()-100)>1e-6) {error.textContent="手动权重之和须为 100%。"; return;}
        body.weights=Object.fromEntries(Object.keys(factors).map(k=>[k,Number(fields[k].value)/100]));
      }
      if (body.top_n%body.batches || body.period%body.batches) {error.textContent="持仓数和调仓间隔均需能被分批数整除。";return;}
      clearTimeout(timer);++token;btn.disabled=true;
      try {
        await api("/api/adaptive/lab",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
        await refresh();
      } catch(err){error.textContent=err.message;btn.disabled=false;}
    });
  });
})();
