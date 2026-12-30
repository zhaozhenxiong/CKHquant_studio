/* Observations remain local to the browser. Per-stock facts come from the selected, frozen report. */
(() => {
  "use strict";
  const {h,num,pct,color,note,table,wrap,stats,lines,choices}=window.ReviewUI;
  const $=id=>document.getElementById(id);
  const page=()=>(location.hash.split("?")[0]||"").slice(1);
  const params=()=>new URLSearchParams(location.hash.split("?")[1]);
  const key="khquant.observations.v1";
  const valid=s=>/^[0-9]{6}\.(SH|SZ|BJ)$/.test(s);
  const roles=[["production","生产模拟"],["research_best","研究优选"]];
  const box=document.createElement("div");
  box.id="stock-lab";box.hidden=true;
  $("stock-chart-stage-workspace")?.after(box);
  let role="production",set=[],revision=0,watchRequest=0,active=null,view=null,storeIssue="";
  try {set=[...new Set(JSON.parse(localStorage.getItem(key)||"[]").filter(valid))].slice(0,30);}
  catch {storeIssue="浏览器无法读出自选记录。";}
  function save() {
    try {localStorage.setItem(key,JSON.stringify(set));storeIssue="";}
    catch {storeIssue="无法写入浏览器偏好，自选仅本次打开有效。";}
  }
  function button(symbol) {
    const selected=set.includes(symbol);
    return '<button type="button" data-follow="'+h(symbol)+'" aria-pressed="'+selected+'">'+(selected?"移除自选":"加入自选")+'</button>';
  }
  function choose(account,run) {
    if(!run&&window.RoundWinner?.enabled)return '<span class="pill">'+h(window.RoundWinner.title)+'</span>';
    return choices("stock-role",roles,account);
  }
  async function request(symbols,account,run) {
    const query=new URLSearchParams({symbols:symbols.join(","),account});
    if(run)query.set("run",run);
    const res=await fetch("/api/daily/stock?"+query,{cache:"no-store"});
    const result=await res.json();
    if(!res.ok || result.status!=="ready")throw Error(result.message||"该账户的收盘证据尚未发布。");
    if((run && run!==result.run_id)||account!==result.account)throw Error("报告或账户不一致，已停止展示。");
    return result;
  }
  function drawWatch(message="") {
    const host=$("page-watch");
    if(!host||page()!=="watch")return;
    const q=params(), run=q.get("run"), account=q.get("account");
    if(!run&&window.RoundWinner?.enabled)role="production";
    else if(roles.some(([v])=>v===account))role=account;
    host.innerHTML='<div class="page-head"><h1>自选与观察池</h1><div class="rv-inline"><div id="watch-account">'+choose(role,run)+'</div>'+
      '<button type="button" class="rv-action" data-intent-import="watch" '+(set.length?"":"disabled")+'>导入个人组合</button></div></div>'+
      (run?'<div class="score-origin">固定报告 · '+h(run)+' <a href="#watch?account='+role+'">查看最新</a></div>':"")+
      wrap("我的观察名单",'<form id="rv-watch-add" class="rv-inline"><label>股票代码 <input name="symbol" placeholder="例如 002436.SZ" required maxlength="9" autocomplete="off"></label>'+
      '<button class="rv-action">加入自选</button><span>'+set.length+' / 30</span></form>'+
      note("名单保存在本机浏览器。跟踪已核验收盘评分，加入名单不会修改模拟策略。")+
      '<div id="rv-watch-note" role="status">'+note([message,storeIssue].filter(Boolean).join(" "))+'</div><div id="rv-tracked"></div>')+
      '<div id="rv-observe"></div>';
    const id=++watchRequest;
    void (async()=>{
      try{
        const r=await fetch("/api/daily"+(run?"?run="+encodeURIComponent(run):""),{cache:"no-store"}), data=await r.json();
        if(id!==watchRequest)return;
        const report=data.report;
        if(run && report?.run_id!==run)throw Error("未找到指定报告，未切换到其他版本。");
        if(report?.direct?.enabled){
          role="production";
          $("watch-account").innerHTML='<span class="pill">'+(report.direct.state==="active"?"研究最优":"当前执行版本")+'</span>';
        }
        const a=report?.accounts?.[role];
        if(!a||a.status!=="ready"||a.as_of!==report.date)throw Error(a?.message||data.message||"等待最新可信日报。");
        const url=s=>"#stock-chart?"+new URLSearchParams({symbol:s,cost:a.cost,end:report.date,
          report_run:report.run_id,report_date:report.date,report_account:role,report_page:"watch"});
        const rows=(a.watchlist||[]).map(x=>[num(x.rank,0),'<a href="'+h(url(x.stock))+'">'+h(x.name)+' · '+h(x.stock)+'</a>',h(x.industry),num(x.score,4),button(x.stock)]);
        $("rv-observe").innerHTML=wrap("合格池评分前列",note(report.date+" · "+a.label+"。这里显示排名靠前的研究样本，最终持仓还受行业、现金及交易限制约束。")+
          table(["排名","证券","行业","组合评分","关注"],rows,"排名观察池"));
        if(!set.length){$("rv-tracked").innerHTML=note("尚未添加证券。可从下方观察池或个股研究页加入。");return;}
        const snap=await request(set,role,report.run_id);
        if(id!==watchRequest)return;
        if(snap.model_id!==a.model_id||snap.package_id!==a.package_id||snap.date!==report.date)
          throw Error("自选评分与所选账户版本不一致。");
        $("rv-tracked").innerHTML=note(snap.date+" · "+snap.label+
          (snap.comparison_date?" · 较 "+snap.comparison_date+(snap.comparison_basis==="same_model_replay"?"（换模日，同版本回放）":""):""))+
          table(["证券","评分","合格池排名","排名变化","分数变化","评分状态","行业内","持有股数","模拟预案","操作"],set.map(s=>{
            const item=snap.stocks[s],x=item.current;
            return ['<a href="'+h(url(s))+'">'+h(item.name)+' · '+s+'</a>',num(x?.score,4),h(ScoreContext.rank(x)),
              ScoreContext.change(x,"rank_change"),ScoreContext.change(x,"score_change"),h(x?x.score_label||"原报告无记录":"未入池")+
                (x?.window_warning?'<small class="score-window-warning">'+h(x.window_warning)+'</small>':""),
              x?.industry_rank?x.industry_rank+" / "+x.industry_count:"—",num(item.position?.shares||0,0),h(item.action?.action||"—"),button(s)];
          }),"自选收盘记录");
        if (!run && role==="production") window.AdaptivePortal?.compare($("rv-tracked"),set,a);
      }catch(e){if(id===watchRequest)$("rv-tracked").innerHTML=note(e.message);}
    })();
  }

  function cursor(date) {
    const el=$("rv-cursor");
    if(!el||!active)return;
    const x=active.history.find(r=>r.date===date);
    el.textContent=date?(Number.isFinite(x?.score)?date+" · 组合评分 "+num(x.score,4)+" · 合格池 "+ScoreContext.rank(x)+" / "+x.eligible+
      " · 行业内 "+(x.industry_rank||"—")+" / "+(x.industry_count||"—"):date+(date<active.coverage?.start||date>active.coverage?.end?
      " · 超出日报复盘窗口。":" · 该日无可比收盘评分。")):
      "移动上方日线光标查看对应日期的历史评分。";
  }
  let overlay=null;
  function toggle(checked){
    overlay=null;
    if(checked && active){
      const trades=new Map(active.trades.map(t=>[t.date,t]));
      const costs=new Map();
      for(const mark of active.marks){
        const t=active.trades.findLast(t=>t.date<=mark.date);
        if(t?.position_after>0 && !mark.mark_is_stale && mark.position_state==="listed")costs.set(mark.date,t.holding_cost_after);
      }
      overlay={symbol:view.symbol,costs,trades};
    }
    document.dispatchEvent(new CustomEvent("khquant:daily-overlay"));
  }
  function clear(){revision++;view=null;active=null;overlay=null;box.replaceChildren();box.hidden=true;}
  function show(symbol,context,range,bars=[]) {
    if(!valid(symbol))return clear();
    const query=params(),run=query.get("report_run"),source=query.get("report_account");
    const unbound=!run && (query.get("market_date") || query.get("report_date") ||
      (query.get("intent_id") && query.get("end")));
    const pinned=!run&&window.RoundWinner?.enabled?"production":roles.some(([v])=>v===source)?source:role;
    const header=()=>'<div class="rv-inline">'+button(symbol)+'<button class="rv-action" type="button" data-intent-add="'+h(symbol)+'">加入个人组合</button>'+(run||unbound?"":choose(role))+'</div>';
    const id=++revision;
    if(overlay)toggle(false);
    view={symbol,context,range,bars};
    active=null;
    box.hidden=false;
    if(unbound){
      box.innerHTML=wrap("日报持仓与成交",note("未绑定可核验的同日收盘日报，已跳过最新日报，保留独立的个股研究。"),header());
      return;
    }
    box.innerHTML=wrap("日报持仓与成交",note("正在核对账户…"),header());
    void (async()=>{
      try{
        const data=await request([symbol],pinned,run);
        if(id!==revision)return;
        const end=range?.end||context?.end||bars.at(-1)?.time;
        if((query.get("report_date") && query.get("report_date")!==data.date) || (end && data.date>end) || (range?.start && data.date<range.start)) {
          throw Error("所选图表区间不包含这份日报的收盘日。为避免引用后续数据，已隐藏相关评分。");
        }
        const item=data.stocks[symbol], latest=item.current;
        active=item;
        const position=item.position, plan=item.action;
        const planSummary=stats([["模拟预案",h(plan?.action||"未持仓")],["下一调仓信号",h(data.next_rebalance_date||"待核验")]]);
        const score=latest?stats([["日报评分",num(latest.score,4)],["合格池排名",ScoreContext.rank(latest)+" / "+latest.eligible],
          ["行业内排名",latest.industry_rank?latest.industry_rank+" / "+latest.industry_count:"—"]])+
          (latest.score_label?note(latest.score_label+(data.comparison_basis==="same_model_replay"?" · 换模日按同版本回放比较":"")):"")+
          (latest.window_warning?note(latest.window_warning):"")+
          table(["来源","当日分位","评分贡献"],[["KNN",num(latest.knn_rank,4),num(latest.knn_contribution,4)],
            ["多模态",num(latest.multimodal_rank,4),num(latest.multimodal_contribution,4)],
            ["RAG",num(latest.rag_rank,4),num(latest.rag_contribution,4)]],"同日专家贡献"):
            note("该日未进入有效评分样本，历史评分不会代替当日证据。");
        const desc=data.date+" · "+data.label+" · "+data.model_id+" · 双倍成本收盘模拟。该证据独立于上方个股回放和价格预测。";
        const trades=item.trades||[], marks=item.marks||[];
        const values=marks.filter(r=>!r.mark_is_stale && r.position_state==="listed").slice(-120).map(r=>{
          const last=trades.findLast(t=>t.date<=r.date);
          return {date:r.date,mark:r.mark_price,cost:last?.position_after?last.holding_cost_after:null};
        });
        const pnl=position?note("当前持有 "+num(position.shares,0)+" 股，成本 "+num(position.cost_price)+" 元。"+position.entry_reason+
          "。"+(position.risk_reason||"")+(plan?.reason?" "+plan.reason:"")):"";
        const fills=trades.length?'<details><summary>模拟持仓与成交 · '+trades.length+' 笔</summary>'+
          (values.length?lines(values,[["mark","持仓估值"],["cost","持仓成本"]],"最近 120 个有有效估值的持仓日",x=>num(x)):"")+
          note("仅绘制有在市估值的持仓日，按持仓日期排列，跳过空仓和沿用旧估值的日期。")+
          table(["信号日","成交日","操作","股数","成交价","费用"],trades.slice().reverse().map(t=>[h(t.signal_date),h(t.date),
            h(t.action==="BUY"?(t.position_after>t.shares?"加仓":"买入"):t.action==="REDUCE"?"减仓":"卖出"),num(t.shares,0),num(t.price),num(t.fee)]))+'</details>':"";
        const history=item.history.length?note(item.coverage.start+" 至 "+item.coverage.end+" · 有效评分 "+item.coverage.available+" / "+item.coverage.expected+" 日。缺失保留断点。")+lines(item.history,[["score","组合评分"],["knn_rank","KNN"],["multimodal_rank","多模态"],["rag_rank","RAG"]],
          "近 120 个交易日有效评分与专家分位",x=>num(x,3)):"";
        const calibration=item.walk_forward?.length?'<details><summary>1、5、10、20 日滚动校准 · 第 '+latest.decile+' 评分组</summary>'+
          note("按当日合格池排名分为十组。取同一分组此前最多 60 个已成熟交易日的上涨比例作研究基线，至少需要 20 日。逐日向前验证，数据不足留空。Brier 分数为概率误差平方均值，越低越好。该统计不代表个股价格预测。")+
          table(["窗口","最新历史频率","回测均值","实际上涨比例","验证股票日","Brier"],item.walk_forward.map(r=>[r.days+" 日",
            ...[r.latest,r.estimated,r.observed].map(v=>v==null?"—":num(100*v)+"%"),num(r.samples,0),num(r.brier,4)]))+
          '</details>':"";
        const similar=latest?'<details><summary>相似信号与后续表现</summary>'+
          note("在同股过去 120 个交易日中，按相同 RAG 使用状态和专家分位距离取最近 20 个信号。用次日开盘至第 N 个交易日收盘的复权变动做历史复核，仅统计已成熟且有价格的记录。波段可能重叠，不能视作未来概率。")+
          table(["窗口","有效 / 相似","平均变化","上涨比例"],item.calibration.map(r=>[r.days+" 日",r.count+" / "+r.total,color(r.mean),r.hit===null?"—":num(100*r.hit)+"%"]))+
          table(["最相近日期","距离","评分","1 日","5 日","10 日","20 日"],item.similar.map(r=>[h(r.date),num(r.distance,4),num(r.score,4),
            ...[1,5,10,20].map(n=>color(r["forward_"+n]))]))+'</details>':"";
        const control=trades.length && $("stock-chart-stage-workspace") && !$("stock-chart-price")?.hidden?
          '<div class="rv-inline"><label><input type="checkbox" id="rv-overlay" style="width:auto;min-height:0">在上方日线叠加此模拟账户的持仓成本与成交</label></div>':"";
        const archive='<details class="rv-report-evidence"><summary>原日报决策依据 · '+h(data.date)+'</summary>'+
          note("此处按原日报核对正式评分与账户决策。V2 市场状态融合单列为研究分。")+
          score+'<div class="rv-cursor" id="rv-cursor"></div>'+history+calibration+similar+'</details>';
        box.innerHTML=wrap("日报持仓与成交",note(desc)+planSummary+pnl+control+fills+archive,header());
        $("rv-overlay")?.addEventListener("change",e=>toggle(e.target.checked));
        cursor(data.date);
      }catch(e){if(id===revision)box.innerHTML=wrap("日报持仓与成交",note(e.message),header());}
    })();
  }
  document.addEventListener("submit",e=>{
    if(e.target.id!=="rv-watch-add")return;
    e.preventDefault();
    const input=e.target.elements.symbol;
    let s=input.value.trim().toUpperCase();
    if(/^\d{6}$/.test(s)) s+=/^(920|[48])/.test(s)?".BJ":/^[569]/.test(s)?".SH":".SZ";
    if(!valid(s)||set.includes(s)||set.length>=30){
      $("rv-watch-note").textContent="请输入未重复的股票代码，最多关注 30 只。";return;
    }
    set.push(s);save();drawWatch("已加入 "+s);
  });
  document.addEventListener("click",e=>{
    const b=e.target.closest("[data-follow], [data-review=stock-role]");
    if(!b)return;
    const s=b.dataset.follow;
    if(valid(s)){
      if(set.includes(s))set=set.filter(x=>x!==s);
      else if(set.length<30)set.push(s);
      else {b.textContent="最多关注 30 只";return;}
      save();
      if(page()==="watch")drawWatch(storeIssue);
      else {b.setAttribute("aria-pressed",String(set.includes(s)));b.textContent=storeIssue||(set.includes(s)?"移除自选":"加入自选");}
    } else if(roles.some(([v])=>v===b.dataset.value)){
      role=b.dataset.value;
      if(page()==="watch"){
        const p=params();p.set("account",role);
        if(location.hash!=="#watch?"+p)location.hash="#watch?"+p;
        else drawWatch();
      }
      if(page()==="stock-chart"&&view)show(view.symbol,view.context,view.range,view.bars);
    }
  });
  window.StockLab={show,clear,cursor,overlay: symbol=>overlay?.symbol===symbol?overlay:null};
  const enter=()=>{if(page()==="watch")drawWatch();else watchRequest++;};
  window.addEventListener("khquant:policy",()=>{
    if(page()==="watch")drawWatch();
    if(page()==="stock-chart"&&view&&!params().has("report_run"))show(view.symbol,view.context,view.range,view.bars);
  });
  window.addEventListener("hashchange",enter);
  $("refresh")?.addEventListener("click",enter);
  enter();
})();
