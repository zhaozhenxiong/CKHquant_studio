/* Published-only review. The charts and tables use the same account and report as the toolbar. */
(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const h = v => String(v ?? "—").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const ok = x => typeof x === "number" && Number.isFinite(x);
  const num = (x,n=2) => ok(x) ? x.toLocaleString("zh-CN",{maximumFractionDigits:n,minimumFractionDigits:n}) : "—";
  const pct = x => ok(x) ? (x>0?"+":"") + num(x*100) + "%" : "—";
  const tone = x => !ok(x) || x===0 ? "" : x>0 ? "pos" : "neg";
  const color = (x,text=pct(x)) => '<span class="rv-'+tone(x)+'">'+h(text)+'</span>';
  const note = t => '<p class="rv-note">'+h(t)+'</p>';
  const choices = (key, pairs, current) => '<div class="rv-options">'+pairs.map(([k,t]) =>
    '<button type="button" data-review="'+key+'" data-value="'+h(k)+'" aria-pressed="'+(k===current)+'">'+h(t)+'</button>').join("")+'</div>';
  const wrap = (title,content,controls="") => '<section class="panel rv-panel"><header><h2>'+h(title)+'</h2>'+controls+'</header>'+content+'</section>';
  const table = (head, data, label="数据表") => !data?.length ? note("所选区间暂无可比样本。") :
    '<div tabindex="0" role="region" aria-label="'+h(label)+'" class="rv-scroll"><table><thead><tr>'+head.map(x=>'<th scope="col">'+h(x)+'</th>').join("")+
    '</tr></thead><tbody>'+data.map(row=>'<tr>'+row.map(x=>'<td>'+(x??"—")+'</td>').join("")+'</tr>').join("")+'</tbody></table></div>';
  const stats = pairs => '<dl class="rv-stats">'+pairs.map(([k,v])=>'<div><dt>'+h(k)+'</dt><dd>'+v+'</dd></div>').join("")+'</dl>';
  const duo = (a,b) => '<div class="rv-split">'+a+b+'</div>';
  const terms = {day:"日",week:"周",month:"月",quarter:"季"};
  const view = {period:"week",index:0,horizon:"5",tab:"performance",ic:"common_rank_ic"};
  let current, account;
  let fullHistory=null, pending=null, historyError="";

  function lines(data, series, caption, format=pct) {
    const all = data.flatMap(row=>series.map(([key])=>row[key])).filter(ok);
    if (!all.length) return note("可用数据不足。");
    const low=Math.min(0,...all), high=Math.max(.00001,...all);
    const x=i=>62+617*i/Math.max(1,data.length-1), y=v=>154-134*(v-low)/(high-low);
    const palette=["var(--teal)","var(--reference)","#8b74dc","var(--price-up)","#417cd0"];
    let svg='<svg class="rv-chart" viewBox="0 0 700 188" role="img" aria-label="'+h(caption)+'"><title>'+h(caption)+'</title>';
    for (let i=0;i<5;i++) {
      const value=high-i*(high-low)/4,py=y(value);
      svg+='<path d="M62 '+py+'H679" stroke="var(--rule)"/><text text-anchor="end" x="55" y="'+(py+4)+'">'+h(format(value))+'</text>';
    }
    svg+='<path d="M62 '+y(0)+'H679" stroke="var(--muted)" opacity=".5"/>';
    series.forEach(([key],i)=>{
      let move=true,d="";
      data.forEach((r,j)=>{
        if(!ok(r[key])) {move=true;return;}
        d+=(move?"M":"L")+x(j).toFixed(1)+" "+y(r[key]).toFixed(1);move=false;
      });
      svg+='<path d="'+d+'" fill="none" stroke="'+palette[i]+'" stroke-width="2" '+(i%2?'stroke-dasharray="5 3"':"")+'/>';
    });
    for(const i of new Set([0,Math.floor(data.length/2),data.length-1])) {
      svg+='<text x="'+x(i)+'" y="177" text-anchor="'+(i===0?"start":i===data.length-1?"end":"middle")+'">'+h(data[i].date)+'</text>';
    }
    return '<figure class="rv-curve"><figcaption>'+series.map(([key,label],i)=>'<b style="color:'+palette[i]+'">'+h(label)+' '+h(format(data.at(-1)[key]))+'</b>').join("")+
      '</figcaption><div class="rv-scroll" tabindex="0">'+svg+'</svg></div></figure>';
  }

  function bars(items, key, name, fmt=pct) {
    const max=Math.max(...items.map(r=>Math.abs(r[key]||0)),.00001);
    return '<div class="rv-bars">'+items.map(r=>{
      const v=r[key],w=Math.abs(v||0)/max*50;
      return '<div><span>'+h(name(r))+'</span><span class="rv-axis"><i class="rv-'+tone(v)+'" style="width:'+w+'%;left:'+(v<0?50-w:50)+'%"></i></span>'+
        color(v,fmt(v))+'</div>';
    }).join("")+'</div>';
  }

  function monthly(rows,partial) {
    const years=[...new Set(rows.map(r=>r.start.slice(0,4)))];
    return wrap("月度净收益",'<div class="rv-scroll" tabindex="0" aria-label="月度收益热力图"><div class="rv-heat"><span>年份</span>'+
      Array.from({length:12},(_,i)=>'<span>'+(i+1)+' 月</span>').join("")+years.map(year=>'<b>'+year+'</b>'+
        Array.from({length:12},(_,i)=>{
          const r=rows.find(row=>row.start.slice(0,7)===year+"-"+String(i+1).padStart(2,"0"));
          if(!r) return '<span>—</span>';
          const x=r.net_return;
          return '<button class="rv-'+tone(x)+'" title="'+h(r.start+" 至 "+r.end)+'" data-review="month" data-value="'+rows.indexOf(r)+'" style="--strength:'+
            Math.min(32,6+Math.abs(x)*120)+'%">'+pct(x)+'</button>';
        }).join("")).join("")+'</div></div>'+note("点击月份查看当期归因。首月和末月可能只覆盖部分交易日。"+
          (partial?"载入全部历史后查看更早的月份。":"空白代表该月无账本。")));
  }

  async function loadHistory() {
    if(pending||fullHistory)return;
    const role=account, run=current.run_id, origin=current.accounts[role];
    const request=pending=new AbortController();
    historyError="";
    draw();
    try {
      const q=new URLSearchParams({run,account:role});
      const result=await api("/api/recap-periods?"+q,{signal:request.signal});
      if(request!==pending)return;
      if(result.status!=="ready"||result.run_id!==run||result.account!==role||result.date!==current.date||
         result.ledger_run_id!==origin.ledger_run_id||result.model_id!==origin.model_id||
         result.sessions!==origin.history.length||result.start!==origin.history[0].date||
         Object.keys(terms).some(key=>{
           const rows=result.periods?.[key];
           return !Array.isArray(rows)||rows[0]?.end!==current.date||rows.at(-1)?.start!==result.start||
             rows.reduce((sum,row)=>sum+row.sessions,0)!==result.sessions;
         }))throw Error("历史区间与当前报告不一致，已保留原复盘。");
      fullHistory=result.periods;
    }catch(e){
      if(request===pending)historyError=e.message;
    }finally{
      if(request===pending){
        pending=null;draw();
        if(!historyError)$("rv-period")?.focus({preventScroll:true});
      }
    }
  }

  function performance(r) {
    const periods=fullHistory||r.periods, ledger=current.accounts[account].history||[];
    const list=periods[view.period], p=list[view.index] || list[0];
    const older=ledger.length>periods.day.length;
    const from=ledger[0]?.date;
    const history='<div class="rv-inline"><span>'+h(list.at(-1).start)+' 至 '+h(list[0].end)+
      ' · 已载入 '+list.length+' 个'+terms[view.period]+'区间</span>'+
      (older?'<button type="button" data-review="older" '+(pending?"disabled":"")+'>'+
        (pending?"正在核对账本…":"载入全部历史 · "+ledger.length+" 个交易日")+'</button>':"")+
      '</div>'+(historyError?note(historyError):"");
    const control=choices("period",Object.entries(terms),view.period)+
      '<select aria-label="复盘区间" id="rv-period">'+list.map((v,i)=>'<option value="'+i+'" '+(v===p?"selected":"")+'>'+h(v.start===v.end?v.end:v.start+" 至 "+v.end)+'</option>').join("")+'</select>';
    const ratio= p.orders ? p.fills+" / "+p.orders:"未下单";
    const pnlRows = [...p.leaders,...p.laggards].map(v=>[h(v.stock),color(v.pnl,num(v.pnl)),v.pnl>0?"正贡献":"负贡献"]);
    return wrap("区间复盘",history+stats([["扣费净收益",color(p.net_return)],["沪深300",color(p.benchmark)],["超额",color(p.excess_return)],
      ["损益 · 元",color(p.pnl,num(p.pnl))],["区间回撤",pct(p.max_drawdown)],["换手",num(p.turnover*100)+"%"]])+
      note(p.start+" 至 "+p.end+" · "+p.sessions+" 个交易日 · 成交 / 委托 "+ratio+" · 买入 "+p.buys+" 笔，卖出或减仓 "+p.sells+
        " 笔 · 费用 "+num(p.fees)+" 元 · 滑点 "+num(p.slippage)+" 元。"+r.notes),control)+
      duo(wrap("行业贡献 · 元",bars(p.sectors,"pnl",v=>v.name,x=>num(x))),wrap("主要贡献与拖累",table(["证券","区间损益 · 元","归因"],pnlRows)))+
      monthly(periods.month,from<periods.month.at(-1).start)+
      wrap("回撤区间",table(["前高","谷底","收复","回撤深度","水下交易日"],[...r.drawdowns].reverse().slice(0,10).map(a=>
        [h(a.peak),h(a.trough),h(a.recovery||"尚未收复"),color(a.depth),num(a.sessions,0)]))+
        note("最近十段。水下交易日从跌破前高起算，收复当日不计入。"))+
      wrap("不同市场环境",table(["前一日环境","交易日","日均收益","日均超额","超额胜率","日均换手"],r.regimes.map(x=>
        [h(x.regime),x.count,color(x.mean),color(x.excess),num(x.win_rate*100)+"%",num(x.turnover*100)+"%"]))+
        note("按前一交易日收盘环境分组，次日账本计收益。缺少环境信号的日期不参与分组。"));
  }

  function factors(rev) {
    const experts=rev.experts||[], rows=rev.buckets||[], metric=view.ic;
    const days=[...new Set(experts.flatMap(e=>e.trend.map(d=>d.date)))].sort();
    const series=experts.map((e,i)=>["v"+i,e.label]);
    const data=days.map(date=>Object.assign({date},Object.fromEntries(experts.map((e,i)=>
      ["v"+i,e.trend.find(r=>r.date===date)?.[metric]]))));
    const scoreRows=rows.map(x=>({bucket:x.decile,...x[view.horizon]}));
    const hControls=choices("horizon",["1","5","10","20"].map(k=>[k,k+" 日"]),view.horizon);
    const matrix=rev.factor_matrix||[];
    return wrap("评分分层 · 平均收益",bars(scoreRows,"mean",x=>"第 "+x.bucket+" 组")+
      note("每个交易日按评分从高到低等分十组。第 1 组最高，收益从次日开盘起算，未扣交易成本。")+
      table(["分层","有效样本","平均收益","上涨比例"],scoreRows.map(r=>[r.bucket,num(r.count,0),color(r.mean),num(r.hit*100)+"%"])),hControls)+
      wrap("专家预测能力 · Rank IC",lines(data,series,"五日成熟标签的每日横截面秩相关",x=>num(x,2))+
        table(["评分","全样本 IC","股票日","共同样本 IC","共同股票日","共同样本 95% 区间"],experts.map(e=>
          [h(e.label),color(e.rank_ic,num(e.rank_ic,3)),num(e.observations,0),color(e.common_rank_ic,num(e.common_rank_ic,3)),
            num(e.common_observations,0),e.interval?e.interval.map(x=>num(x,3)).join(" ~ "):"样本不足"]))+
        note("同股同日比较四项都有值的样本。区间按连续 5 个交易日分块、重复抽样 500 次估算，仅用于研究。"),
        choices("ic",[["common_rank_ic","共同样本"],["rank_ic","各自样本"]],metric))+
      wrap("专家评分相关矩阵",table(["来源",...matrix.map(x=>x.label)],matrix.map(r=>[h(r.label),...r.values.map(v=>
        '<span class="rv-matrix" style="--strength:'+(Math.abs(v||0)*32)+'%">'+num(v,3)+'</span>')]))+
        note("每日在共同样本内计算评分的秩相关，再按交易日取平均。深色代表绝对相关性高。"))+
      wrap("信号实现与缺口",table(["观察窗","前十表现","买入后","卖出后","成熟信号截至","有效","未到期","缺价"],
        rev.horizons.map(v=>[v.days+" 日",color(v.pick_return),color(v.buy_return),color(v.sell_return),h(v.mature_through),
          v.observations,v.immature,v.price_missing]))+note("末三列为前十评分样本。"+rev.note));
  }

  function regime(report) {
    const rotation=report.market.rotation||[], last=rotation.at(-1), s=report.shadow||{};
    let html=wrap("行业强度轮动",lines(rotation,[["turnover","领涨行业更替"]],"前十行业五日更替比例")+
      table(["行业","20 日相对强度","当前排名","五日前","名次变化"],(last?.leaders||[]).map(r=>[h(r.label),color(r.strength),r.rank,
        r.previous_rank||"—",r.previous_rank?color(r.previous_rank-r.rank,String(r.previous_rank-r.rank)):"新增样本"]))+
        note("按行业相对沪深300的 20 日收益强度排序，比较五个交易日前的前十名单。"));
    if(!report.direct?.enabled&&account!=="research_best")return html+note("动态仓位实验绑定研究最优账户，切换账户后可查看。");
    if(!s.history)return html+note(s.message||"该版本没有仓位实验。");
    const candidates=[{name:"固定仓位",...s.fixed},{name:"环境中点",...s.dynamic},...s.sensitivity.map(v=>({name:"中点 "+(v.offset>0?"+":"")+Math.round(100*v.offset)+" 个百分点",...v}))];
    return html+wrap("仓位实验 · 扣费累计收益",lines(s.history,[["fixed","固定"],["dynamic","动态"]],"两种模拟仓位累计收益")+
       table(["实验","收益","最大回撤","累计换手","费用 · 元"],candidates.map(r=>[h(r.name),color(r.net_return),color(r.max_drawdown),num(r.turnover*100)+"%",num(r.fees)]))+
       table(["窗口","固定","动态","动态减固定"],s.windows.map(v=>[v.days+" 日",color(v.fixed),color(v.dynamic),color(v.excess)]))+note(s.message));
  }

  function draw() {
    const root=$("recap-body");
    if(!root)return;
    const r=current?.recap?.[account], rev=current?.review?.[account];
    if(!r?.periods || r.model_id!==current.accounts[account]?.model_id || r.date!==current.date ||
      r.ledger_run_id!==current.accounts[account]?.ledger_run_id || Object.keys(terms).some(k=>!r.periods[k]?.length)) {
      root.innerHTML=note("该快照暂无匹配的区间复盘。可在数据与任务查看生成进度。");return;
    }
    root.innerHTML='<div class="rv-mode">'+choices("tab",[["performance","损益归因"],["factor","因子与信号"],["market","环境与仓位"],["versions","版本记录"]],view.tab)+
      '<span>'+h(r.date)+' · 模拟 · '+h(r.model_id)+'</span></div>'+
      (view.tab==="performance"?performance(r):view.tab==="factor"?(rev?.buckets?factors(rev):note("评分复盘尚未就绪。")):
        view.tab==="market"?regime(current):wrap("截至报告生成时的版本记录",table(["日期","变化"],r.versions.map(v=>[h(v.date),h(v.label)]))+
          note(current.direct?.enabled?"切换后沿用连续账户，历史记录保留当时的执行版本。":"历史模拟表现与独立确认进度分别记录。")));
  }
  document.addEventListener("click",e=>{
    const b=e.target.closest("#recap-body [data-review]");
    if(!b)return;
    const {review:key,value}=b.dataset;
    if(key==="older"){void loadHistory();return;}
    if(key==="month"){view.period="month";view.index=+value;}
    else {view[key]=value;if(key==="period") view.index=0;}
    draw();
    if(key==="month") $("rv-period")?.focus();
    else $("recap-body")?.querySelector('[data-review="'+key+'"][aria-pressed="true"]')?.focus({preventScroll:true});
  });
  document.addEventListener("change",e=>{if(e.target.id==="rv-period"){view.index=+e.target.value;draw();$("rv-period")?.focus({preventScroll:true});}});
  window.Recap={render(report,role){if(current?.run_id!==report?.run_id || account!==role){
    pending?.abort();pending=null;fullHistory=null;historyError="";view.index=0;
  }
    current=report;account=role;draw();}};
  window.ReviewUI={h,num,pct,tone,color,note,table,wrap,stats,lines,choices};
})();
