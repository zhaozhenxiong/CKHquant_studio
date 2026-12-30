/* The published model, the independent price study and the account remain separately identified. */
(() => {
  "use strict";
  const {h,num,note,table,stats,wrap,color,lines}=window.ReviewUI;
  const host=document.getElementById("page-quality");
  const active=()=>location.hash.split("?")[0]==="#quality";
  const rate=x=>Number.isFinite(x)?num(100*x)+"%":"—";
  const alert=t=>'<div class="ip-alert">'+h(t)+'</div>';
  let seq=0,role="production",symbol="";
  const count=n=>num(n,0);
  function trend(t){
    const title = "V2 趋势专家 · 研究评分";
    if(!t?.history?.length)return wrap(title, note(t?.message || "暂无趋势专家记录。"));
    const rows=t.history, day=rows.at(-1);
    const matured=t.ic_end ? rows.filter(row=>row.date<=t.ic_end) : [];
    const mode={legacy:"历史固定配比",continuous:"连续近邻",guarded:"质量保护",multi:"仅多模态",off:"已停用"};
    const method={neighbor:"近邻预测",conditional_fallback:"条件分位回退",missing_features:"当日特征不全",
      insufficient_history:"成熟样本不足",unknown:"预测方法未记录",unavailable:"无可用预测"};
    const summary=day.pool ? stats([["趋势参与 / 上行池",count(day.active)+" / "+count(day.pool)],
      ["KNN 最大同分组",count(day.largest)+" / "+count(day.valid)],["同分组占比",rate(day.tie)],
      ["有效近邻预测率",rate(day.coverage)],["KNN 平均内部权重",rate(day.weight)]]) : alert("当日趋势明细未核验或没有参评股票。");
    const warning=t.high_streak>=t.limit ? alert("最近连续 "+count(t.high_streak)+" 个交易日，趋势 KNN 的最大同分组占比均达到 "+
      rate(t.threshold)+"。"+(day.mode==="legacy"?"历史模型仍沿用归档权重。":day.weight===0?"当日趋势 KNN 未计入融合。":"请核对当日权重。")) : "";
    const dist=day.valid ? '<div class="rv-bars" role="img" aria-label="当日 KNN 排名分分布">'+
      t.distribution.map((n,i)=>'<div><span>'+num(i/10,1)+' – '+num((i+1)/10,1)+'</span><span class="rv-axis">'+
      '<i style="left:0;background:var(--teal);width:'+100*n/day.valid+'%"></i></span><span>'+count(n)+' 只</span></div>').join("")+'</div>' : "";
    const evidence=Object.entries(t.reasons).map(([key,n])=>[h(method[key]||"其他记录"),count(n)]);
    return wrap(title+" · "+day.date,
        note("研究模型 "+t.model_id+" · "+(mode[day.mode]||"待核验")+" · 评分归档截至 "+t.source_end)+
        (t.trend_run?note("趋势选版 "+t.trend_run+" · 仅影响 V2 研究评分，模拟账户沿用已发布的策略。"):"")+
      (day.mode==="multi"?note("本版趋势分全部来自多模态，趋势 KNN 权重为 0%，仅供监测。同分比例仅描述趋势 KNN。"):"")+
      summary+warning+(day.known<day.pool?note((day.known?"当日仅 "+count(day.known)+" 只股票有完整的预测方法记录。":"当日归档未记录预测方法。")+"近邻覆盖率留空，同分数量单独核算。"):"")+
      lines(rows,[["tie","最大同分组"],["coverage","有效近邻预测率"],["weight","KNN 内部权重"],["outer","趋势融合权重"]],"趋势专家近 60 个交易日",rate)+
      note("同分比例按有效 KNN 排名分统计。近邻预测率和两项平均权重以趋势上行池为基数，曲线缺口表示未核验。")+
      '<details class="rv-trend-audit"><summary>评分分布、预测方法与近邻距离</summary><div class="rv-split">'+
      dist+table(["当日 KNN 预测方法或原因","股票数"],evidence,"趋势预测方法与回退原因")+'</div>'+
      lines(rows,[["distance","实际近邻的平均距离中位数"]],"每日近邻距离",v=>num(v,3))+'</details>'+
      '<details class="rv-trend-audit"><summary>Rank IC 与每日记录</summary>'+
      (matured.length ? lines(matured,[["ic","趋势 KNN Rank IC · "+t.ic_end],["rolling_ic","最近 20 个有效日均值"]],"按标签成熟日核验的排名相关性",v=>num(v,3)) : "")+
      note("以次日开盘起算的 5 日超额收益核对趋势 KNN 排名，按标签成熟日展示。排除未成熟、恒定分数及不足 3 个样本的日期。本区间共 "+count(t.ic_days)+" 个有效日"+
        (t.ic_end?"，截至 "+t.ic_end:"")+"。")+
      table(["交易日","趋势模式","参评","近邻预测率","同分组占比","回退数","内部权重","融合权重","成熟 Rank IC"],
        rows.slice().reverse().map(r=>[h(r.date),h(mode[r.mode]),count(r.pool),rate(r.coverage),rate(r.tie),
          count(r.fallback),rate(r.weight),rate(r.outer),num(r.ic,4)]),"趋势专家逐日证据")+'</details>');
  }
  function reconciliation(data){
    const p=data.portfolio_stage, c=data.rag_coverage;
    const portfolios=p?.status?wrap("个人组合核对 · "+p.date,
      (p.status==="completed"?note(p.message):alert(p.message))+
      (p.portfolios?.length?table(["组合","当日状态"],p.portfolios.map(row=>[
        '<a href="#intent?id='+h(row.id)+'">'+h(row.name)+'</a>',h(row.message)]),"个人组合评分核对"):"")):"";
    if(!c)return portfolios;
    return portfolios+wrap("RAG 证据窗口",stats([["证据索引",h(c.index_date)],["已纳入复权事件至",h(c.actions_date)],
      ["已核验复权数据至",h(c.tail_date)],["未纳入变动股数",count(c.unindexed_actions)]])+
      (c.status==="ready"?note(c.message):alert(c.message)));
  }
  function model(r,verified){
    if(r.status!=="ready")return alert(r.message);
    const k=r.metrics.find(m=>m.key==="knn_rank");
    return '<div class="ip-balance">'+stats([["当日评分样本",count(r.stocks)],["KNN 不同分值",count(k.unique)],
      ["最大同分组",count(k.largest)+" 只"],["占有效样本",rate(k.concentration)]])+'</div>'+
      (k.high_streak>=5?alert("KNN 连续 "+k.high_streak+" 个样本日的最大同分组占比达到 80%。该版本只对均线交叉事件查找近邻，其余股票共用训练分位数。请结合并列区间查看排名。"):"")+
      wrap("模型区分度 · "+r.date,
        table(["评分","有效 / 缺失","不同分值","最大同分组","当日占比","区间日均","同样本 Rank IC","成熟日数"],
        r.metrics.map(m=>[h(m.label),count(m.valid)+" / "+count(m.missing),count(m.unique),count(m.largest),rate(m.concentration),
          rate(m.mean),num(m.common_rank_ic,4),count(m.common_count)]),"专家区分度")+
        note("按未舍入分值统计。同组评分相同，展示顺序不代表模型能区分强弱。Rank IC 使用日报中已有后续表现的共同样本。")+
        lines(r.history,r.metrics.map(m=>[m.key,m.label]),"每日最大同分组占有效样本的比例",rate)+
        note(r.start+" 至 "+r.date+" · "+r.sessions+" 个样本日 · 模型 "+r.model_id)+
        note(!verified?"历史监测仅供复盘。":window.RoundWinner.enabled?"历史监测用于复盘，发布后观察结果可在自动进化中查看。":"此处为历史监测。候选晋级另行核验独立确认期的评分分布，不据此更改已发布模型。"));
  }
  const studyLink=(s,st)=>'<a href="#stock-chart?'+h(new URLSearchParams({symbol:s,start:st.start,end:st.end,research_v2:"1"}))+'">查看 V2 评分</a>';
  function detail(x,st){
    if(!x)return "";
    if(x.status!=="ready")return alert(x.message);
    const rows=x.rows;
    return wrap(x.stock+" · 逐日核对",stats([["样本天数",count(rows.length)],["原合格",count(rows.filter(i=>i.eligible_before).length)],
      ["修复报价",count(rows.filter(i=>i.repaired).length)],["复核后合格",count(rows.filter(i=>i.eligible_after).length)]])+
      table(["日期","原始状态","原收盘","参考价","独立报价","研究收盘","修复","复核后合格","独立规则分"],
        rows.map(i=>[h(i.date),h(i.reason_label),num(i.raw_close,3),num(i.reference_close,3),num(i.bao_close,3),
          num(i.research_close,3),i.repaired?"是":"—",i.eligible_after?"是":"否",num(i.score,4)]),"每日价格复核"),
      '<div class="ip-actions">'+studyLink(x.stock,st)+'</div>');
  }
  function audit(st,x){
    if(st.status!=="ready")return alert(st.message);
    const b=st.replay;
    return wrap("历史价格复核 · 独立研究",note(st.start+" 至 "+st.end+" · "+count(st.stocks)+" 只股票 · "+st.sessions+" 个交易日 · 每只股票每个样本日算一条")+
      stats([["原合格",count(st.eligible_before)],["修复报价",count(st.repaired_rows)],["恢复资格",count(st.restored_rows)],["仍缺资格",count(st.rows-st.eligible_after)]])+
      note("恢复资格包括报价修复后满足连续收益窗口的数据。原模型历史评分保持原样。")+
      table(["原始原因","股票日","恢复资格","仍待核对"],st.reasons.filter(i=>i.reason!=="eligible").map(i=>[h(i.label),count(i.count),count(i.restored),count(i.count-i.restored)]),"价格缺口")+
      '<form class="ip-search" id="quality-search"><label class="field">逐日核对股票<input required maxlength="9" name="symbol" value="'+h(symbol)+'" placeholder="003012.SZ"></label><button class="button button-primary">核对</button></form>'+
      table(["样例","样本日","原合格","修复报价","恢复资格","复核后合格","曲线"],st.examples.map(i=>[
        '<button class="button button-quiet" data-inspect="'+h(i.stock)+'">'+h(i.stock)+'</button>',count(i.rows),count(i.eligible_before),
        count(i.repaired_rows),count(i.restored_rows),count(i.eligible_after),studyLink(i.stock,st)]),"价格复核样例"))+
      '<div id="quality-detail">'+detail(x,st)+'</div>'+
      wrap(st.strategy.label,note(st.strategy.description)+note(b.message)+(b.status==="ready"?table(
        ["同规则模拟","净收益","最大回撤","沪深300","成交笔数","费用","滑点"],[b.before,b.after].map((i,j)=>[j?"复核后":"复核前",color(i.total_return),
          color(i.max_drawdown),color(i.benchmark_return),count(i.trade_count),num(i.fees),num(i.modeled_slippage_paid)]),"同口径双账户回放"):"")+
        st.limitations.map(note).join("")+note("研究版本 "+st.run_id));
  }
  async function load(inspect=false){
    if(!active())return;
    const token=++seq;
    // The initial false value does not identify a legacy two-account policy.
    if(state.refreshInFlight){
      host.innerHTML=note("正在核验账户策略…");
      await state.refreshInFlight;
      if(seq!==token||!active())return;
    }
    const verified=!state.overviewError && typeof state.overview?.direct?.enabled==="boolean";
    const single=!verified || window.RoundWinner.enabled;
    if(single)role="production";
    const head='<div class="page-head ip-head"><div><h1>数据与模型质量</h1><p>检查评分分布、历史缺口与价格修复证据</p></div>'+
      '<div class="ip-actions"><select id="quality-account" aria-label="复盘账户">'+
      (single?'<option value="production">'+h(verified?window.RoundWinner.title:"执行账户")+'</option>':'<option value="production">生产模拟</option><option value="research_best">研究优选</option>')+'</select>'+
      '<a href="#recap">策略复盘</a></div></div>'+
      (verified?"":alert("账户策略暂未核验，仅展示执行账户。请刷新重试。"));
    host.innerHTML=head+note("正在核验报告和价格快照…");
    host.querySelector("select").value=role;
    try{
      const data=await api("/api/quality?"+new URLSearchParams({account:role,...(symbol?{symbol}:{})}));
      if(seq!==token||!active())return;
      host.innerHTML=head+reconciliation(data)+trend(data.trend)+model(data,verified)+audit(data.study,data.stock);
      host.querySelector("select").value=role;
      if(inspect)host.querySelector("#quality-detail")?.scrollIntoView({block:"start"});
    }catch(e){
      if(seq!==token)return;
      host.innerHTML=head+alert(e.message)+'<div><button class="button button-quiet" data-inspect="">返回质量概览</button></div>';
      host.querySelector("select").value=role;
    }
  }
  host.addEventListener("change",e=>{if(e.target.id==="quality-account"){role=e.target.value;load();}});
  host.addEventListener("click",e=>{if(e.target.hasAttribute("data-inspect")){symbol=e.target.dataset.inspect;load(Boolean(symbol));}});
  host.addEventListener("submit",e=>{
    e.preventDefault();
    symbol=e.target.elements.symbol.value.trim().toUpperCase();
    if(/^\d{6}$/.test(symbol))symbol+=symbol.startsWith("6")?".SH":".SZ";
    load(true);
  });
  window.addEventListener("hashchange",()=>load());
  window.addEventListener("khquant:policy",()=>load());
  document.getElementById("refresh").addEventListener("click",()=>load());
  load();
})();
