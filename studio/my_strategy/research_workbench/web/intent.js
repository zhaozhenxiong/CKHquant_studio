/* Personal portfolio history is immutable. All edits require an explicit save. */
(() => {
  "use strict";
  const {h,num,pct,note,stats,wrap,table,color,lines}=window.ReviewUI;
  const host=document.getElementById("page-intent");
  const el=id=>document.getElementById(id);
  const mode={track:"意向跟踪",manual:"模拟持仓",backtest:"历史试算"};
  const policy={equal:"等权分配",weight:"手动权重",model:"按模型排名配置"};
  const models={production:"生产模型",research_best:"研究优选"};
  const rotationModes={alert:"信号提醒",off:"手动管理",simulate:"独立模拟换仓",follow:"跟随已验证调仓"};
  const scopes={list:"仅个人名单",reserve:"个人名单及备用股",market:"全市场合格候选"};
  const levels={normal:"健康",watch:"观察",weak:"持续走弱",confirmed:"确认走弱",queued:"等待复核",missing:"评分缺失",restricted:"交易受限"};
  const tabs={overview:"组合概览",holdings:"持仓与预案",returns:"收益分析",ledger:"交易记录",events:"指令历史"};
  const periods={week:"周",month:"月",quarter:"季"};
  const nav=()=>new URLSearchParams(location.hash.split("?")[1]);
  const active=()=>location.hash.split("?")[0]==="#intent";
  const money=n=>num(n,2);
  const rate=n=>Number.isFinite(n)?num(n*100,2)+"%":"—";
  const btn=(key,t,primary=false)=>'<button type="button" class="button '+(primary?'button-primary':'button-quiet')+'" data-ip="'+key+'">'+h(t)+'</button>';
  const opts=(pairs,selected)=>pairs.map(([k,v])=>'<option value="'+h(k)+'" '+(String(k)===String(selected)?"selected":"")+'>'+h(v)+'</option>').join("");
  const field=(label,id,value,type="text",attr="")=>'<label class="field">'+h(label)+'<input id="ip-'+id+'" type="'+type+'" value="'+h(value??"")+'" '+attr+'></label>';
  const pick=(label,id,values,selected)=>'<label class="field">'+h(label)+'<select id="ip-'+id+'">'+opts(Object.entries(values),selected)+'</select></label>';
  function stockQuery(symbol) {
    const end=state.report?.date||state.target;
    const query=new URLSearchParams({symbol,end,report_page:"intent",intent_id:state.config.id});
    if(state.report?.run_id)query.set("intent_run",state.report.run_id);
    else if(state.revision)query.set("intent_revision",state.revision);
    const snap=state.report?.score_snapshot||state.score_snapshot;
    if(snap?.report_run && snap.date===end && snap.report_date===end && snap.account) {
      query.set("report_run",snap.report_run);
      query.set("report_date",end);
      query.set("report_account",snap.account);
    }
    return query;
  }
  const stockLink=s=>'<a href="#stock-chart?'+h(stockQuery(s))+'">'+h(s)+'</a>';
  function scoreLink(stock, snapshot, text, metric) {
    const query=stockQuery(stock);
    if(!query.has("report_run") || query.get("report_run")!==snapshot?.report_run)return h(text);
    query.set("score_metric",metric);
    return '<a href="#stock-chart?'+h(query)+'" aria-label="'+h(stock+" 查看历史"+(metric==="rank"?"排名":"评分"))+'">'+h(text)+'</a>';
  }
  function scoreInfo(row) {
    if(!row)return "";
    const candidate=row.selected==null?"非调仓日或无候选记录":row.selected?"进入候选名单":"未进入候选名单";
    const experts=[["KNN",row.knn_contribution],["多模态",row.multimodal_contribution],["RAG",row.rag_contribution]];
    return '<details class="ip-evidence"><summary>'+h(row.score_label)+(row.window_warning?" · 窗口待复核":"")+'</summary><div>'+h(candidate)+
      (row.window_warning?" · "+h(row.window_warning):"")+
      (Number.isFinite(row.previous_rank)?" · 上日第 "+num(row.previous_rank,0)+" 名，评分 "+num(row.previous_score,4):"")+
      (Number.isFinite(row.effective_rag_weight_pct)?" · RAG 实际权重 "+num(row.effective_rag_weight_pct,1)+"%":"")+
      (row.window_reset_date?" · 窗口自 "+h(row.window_reset_date)+" 起":"")+
      ScoreContext.contributions(experts.map(([key,v])=>[key,null,null,v]))+'</div></details>';
  }
  const actions=content=>'<div class="ip-actions">'+content+'</div>';
  const lastItems=cfg=>cfg?.events.findLast(e=>e.type==="allocation")?.items||[];
  let state,tab="overview",span="0",period="month",draft=null,request=0,searchReq=0,timer,busy=false,transfer=null;
  const historyMode=()=>nav().has("run")||nav().has("revision");
  const choiceKey="khquant.intent.selected";
  let refreshController;
  function stopRefresh(){
    clearTimeout(timer);
    ++request;
    refreshController?.abort();
    refreshController=null;
  }
  function go(id="",extra={}){
    const target="#intent"+(id?"?"+new URLSearchParams({id,...extra}):"");
    if(location.hash===target)load();else location.hash=target;
  }
  function message(msg) {
    const n=el("ip-note"); if(n){n.hidden=!msg;n.textContent=msg||"";}
  }
  function headline(){
    const cfg=state.config, current=nav().get("run")||nav().get("revision")||"";
    const list=state.portfolios.map(i=>[i.id,i.name+" · "+mode[i.mode]]);
    const versions=[["","当前版本"],...state.history.map(i=>[i.run,i.date+" · 第 "+i.revision+" 版 · "+i.run.slice(9,15)]),
      ...state.versions?.filter(i=>!state.history.some(x=>x.revision===i.revision)).map(i=>[String(i.revision),"指令 "+i.revision+" · "+i.saved.slice(0,10)])||[]];
    return '<div class="page-head ip-head"><div><h1>个人意向组合</h1><p>本机模拟 · 行情目标日 '+h(state.target)+' · 独立记录，未连接券商</p></div>'+
      actions((cfg?'<select id="ip-list" aria-label="切换组合">'+opts(list,cfg.id)+'</select><select id="ip-version" aria-label="组合历史">'+opts(versions,current)+'</select>':"")+
      btn("new","＋ 新建组合",true))+'</div><p role="status" id="ip-note" hidden></p>';
  }
  function listTable(items,report){
    const latest=new Map((report?.positions||[]).map(p=>[p.stock,p]));
    const names=state.config.events.filter(e=>e.items).flatMap(e=>e.items);
    const pending=state.quotes;
    const snap=report?.score_snapshot||state.score_snapshot, scores=snap?.rows;
    const supplement=report && state.config.mode==="backtest" && !Object.hasOwn(report,"score_snapshot");
    const evidence=supplement?note(scores && Object.keys(scores).length
      ?"历史试算补充核验 · 原报告未改写。":"未能核验原日报的评分明细，保留历史试算原值。"):"";
    const covered=items.filter(i=>Number.isFinite(scores?.[i.stock]?.score)).length;
    const compare=snap?.comparison_date?" · 较 "+snap.comparison_date+(snap.comparison_basis==="same_model_replay"?"（换模日，同版本回放）":""):"";
    const header=scores?'<div class="ip-score-summary"><strong>'+h(snap.label||snap.model_id)+'</strong><span>收盘评分 '+h(snap.date)+'</span><span>覆盖 '+covered+' / '+items.length+' 只'+h(compare)+'</span></div>':"";
    return header+evidence+(pending?note(state.target+" 收盘参考 · 未成交，不计入组合损益。缺少已核验数据的项目留空。"):"")+
      (report?.score_message?note(report.score_message):"")+
      table(["证券","名称","目标 / 录入","持有股数",pending?"参考收盘价":"最新估值价","评分","全池序位",
        ...(scores?["排名变化","分数变化","评分依据"]:[])],items.map(i=>{
      const p=latest.get(i.stock);
      const row=scores?.[i.stock];
      const ref=scores?row:pending?.[i.stock]||p||report?.plan?.items?.find(t=>t.stock===i.stock);
      const unavailable=report?.score_state==="pending"?"等待评分":scores?"未入池":pending?"待核验":"原报告无评分";
      const rank=ScoreContext.rank(ref)+(snap?.pool_size?" / "+num(snap.pool_size,0):"");
      return [stockLink(i.stock),h(i.name||names.find(x=>x.stock===i.stock)?.name),
        i.shares?num(i.shares,0)+" 股":state.config.policy==="model"?"按排名":rate(i.weight),
        p?num(p.shares,0):"—",num(p?.mark_price??pending?.[i.stock]?.close,3),
        Number.isFinite(ref?.score)?scoreLink(i.stock,snap,num(ref.score,4),"score"):unavailable,
        ref?.rank?scoreLink(i.stock,snap,rank,"rank"):unavailable,
        ...(scores?[ScoreContext.change(row,"rank_change"),ScoreContext.change(row,"score_change"),scoreInfo(row)]:[])];
    }),"组合证券");
  }
  let chartGroup="rotation";
  function growth(r){
    const hasTrial=r.comparisons.some(x=>x.key==="flexible"&&x.status==="ready");
    const group=hasTrial && chartGroup==="rotation"?["equal","flexible","fixed","hold","benchmark"]:["equal","model","full_pool","benchmark"];
    const series=r.comparisons.filter(x=>x.status==="ready"&&group.includes(x.key)&&x.history?.length);
    let rows=r.history.map(i=>({date:i.date,personal:i.total_return,benchmark:i.benchmark_return}));
    let keys=[["personal","我的组合"]];
    for(const x of series){
      const values=new Map(x.history.map(i=>[i.date,i.total_return]));
      for(const row of rows)row[x.key]=values.get(row.date);
      keys.push([x.key,x.label]);
    }
    if(!keys.some(x=>x[0]==="benchmark"))keys.push(["benchmark","沪深300"]);
    if(span!=="0"){
      if(span==="custom")rows=rows.filter(x=>x.date>=custom[0]&&x.date<=custom[1]);
      else if(span==="year")rows=rows.filter(x=>x.date.slice(0,4)===r.date.slice(0,4));
      else rows=rows.slice(-Number(span)-1);
      if(rows.length){
        for(const [key] of keys){
          const first=rows[0][key];
          for(const row of rows)row[key]=Number.isFinite(first)&&first>-1&&Number.isFinite(row[key])?(1+row[key])/(1+first)-1:null;
        }
      }
    }
    const control=actions((hasTrial?'<select id="ip-group" aria-label="组合曲线对照">'+opts([["rotation","调仓对照"],["model","模型对照"]],chartGroup)+'</select>':"")+
      '<select id="ip-span" aria-label="组合曲线区间">'+opts([["20","近 20 日"],["60","近 60 日"],["120","近 120 日"],["year","今年"],["0","全部"],["custom","自定义"]],span)+'</select>');
    return wrap("组合净值与基准收益", (span==="custom"?actions(field("开始","from",custom[0],"date")+field("结束","until",custom[1],"date")+btn("interval","应用")):"")+
      (rows.length>1?lines(rows,keys,"同期收益走势")+note(rows[0].date+" 至 "+rows.at(-1).date+" · "+rows.length+" 个交易日。"+(span!=="0"?"按所选首日收盘归零。":"按起始资金计算，出入金单独核算。")):note("至少需要两个有效收盘日绘制曲线。")),control);
  }
  let custom=[];
  function rotationFields(cfg){
    const current=cfg.rotation||{mode:"alert",scope:"list",reserve:[],limit:1};
    return '<div class="ip-form">'+pick("灵活调仓","rotation",rotationModes,current.mode)+
      pick("候选范围","scope",scopes,current.scope)+field("每日灵活换出上限 · 只","limit",current.limit,"number",'min="1" max="3" step="1" required')+
      field("备用代码 · 空格分隔","reserve",current.reserve.join(" "),"text",'placeholder="002436.SZ 600000.SH"')+
      '</div><p class="rv-note" id="ip-rotation-note"></p>';
  }
  function rotationRules(){
    if(!el("ip-rotation"))return;
    const m=el("ip-mode")?.value||state.config?.mode, model=el("ip-model")?.value||state.config?.model;
    const select=el("ip-rotation");
    for(const option of select.options){
      option.disabled=(m==="manual"&&["simulate","follow"].includes(option.value))||(option.value==="follow"&&model!=="production");
    }
    if(select.selectedOptions[0]?.disabled)select.value="alert";
    const off=select.value==="off", reserve=!off&&val("scope")==="reserve";
    for(const id of ["scope","limit"])el("ip-"+id).parentElement.hidden=off;
    el("ip-reserve").parentElement.hidden=!reserve;
    el("ip-reserve").required=reserve;
    el("ip-limit").disabled=off;
    el("ip-rotation-note").textContent=off?"仅保留个人指令和原有周期安排。":
      (m==="manual"?"手工录入只提供提醒。":select.value==="alert"?"记录收盘信号和替代候选，原账户不换仓。":
       "另建模拟账本，从组合起始日回看。采用相同出入金和费用，次日开盘复核，原账户保持不变。")+
      (select.value==="follow"?" 按日匹配开盘前已发布的评分与已接管规则，证据缺失时跳过。":"")+
      (val("scope")==="market"?" 允许在个人名单外筛选当日全池前 8 名。":"")+
      " 无合格替代股时，模拟退出后保留现金。";
  }
  function rotationValue(){
    const mode=val("rotation"), scope=mode==="off"?"list":val("scope");
    return {mode,scope,limit:mode==="off"?1:numeric("limit"),reserve:scope==="reserve"?
      val("reserve").trim().toUpperCase().split(/[，,、\s；;]+/).filter(Boolean):[]};
  }
  function rotationEditor(){
    stopRefresh();
    draft={kind:"rotation",request_id:crypto.randomUUID()};
    host.innerHTML=wrap("灵活调仓 · "+state.config.name,'<form id="ip-rotation-form">'+rotationFields(state.config)+
      '<div class="ip-foot"><p role="status" id="ip-note" hidden></p>'+actions(btn("cancel","取消")+
      '<button type="submit" class="button button-primary" '+(state.read_only?"disabled":"")+'>保存为新版本</button>')+'</div></form>');
    rotationRules();
    if(state.read_only)message("当前工作台仅预览，请在正式工作台保存。");
  }
  function rotationPanel(r){
    const v=r.rotation||state.rotation_preview;
    if(!v)return "";
    const cfg=v.options||{}, sim=v.simulation, health=v.health||[], policy=v.policy;
    const head='<div class="ip-score-summary"><strong>'+h(rotationModes[cfg.mode]||"待核验")+'</strong>'+
      (v.date?'<span>'+h(v.date)+" · "+h(scopes[cfg.scope])+" · 每日上限 "+num(policy.limit,0)+" 只</span>":"")+
      (v.preview?"<span>历史回看 · 未改写原账本</span>":"")+"</div>";
    const healthTable=health.length?table(["持仓","评分","全池序位","走弱 / 严重","状态","换仓观察"],health.map(row=>{
      const action=v.actions.find(a=>a.stock===row.stock&&!a.refill);
      const status=row.status==="confirmed"&&row.severe_days>=policy.severe_days?"严重走弱":levels[row.status];
      const details='<details class="ip-evidence"><summary class="ip-health ip-'+h(row.status)+'">'+h(status)+'</summary><div>'+
        h(row.reason)+"<br>"+row.history.map(p=>h(p.date)+" · "+num(p.score,4)+" · "+(p.rank?"第 "+num(p.rank,0)+" 名":"无序位")).join("<br>")+"</div></details>";
      return [stockLink(row.stock)+" "+h(row.name),num(row.score,4),row.rank?num(row.rank,0)+" / "+num(v.pool,0):"—",
        num(row.weak_days,0)+" / "+num(row.severe_days,0)+" 天",details,action?(action.replacement?
          stockLink(action.replacement)+" · 分差 "+num(action.gap,4):"无合格替代股"):row.status==="queued"?"次日重评":h(row.reason)];
    }),"灵活调仓持仓健康"):"";
    const summary=sim?'<div class="ip-simulation">'+stats([["模拟净收益",color(sim.total_return)],["较原组合",color(sim.total_return-r.total_return)],
      ["最大回撤",pct(sim.max_drawdown)],["累计费用",money(sim.fees)]])+
      '<details class="ip-meta"><summary>独立模拟 · 查看换仓与成交</summary>'+
      note("模拟持仓 "+(sim.positions.map(p=>p.name).join("、")||"无")+" · 现金 "+money(sim.cash)+" 元。仅用于对照，原账户不受影响。")+
      table(["信号日","原证券","替代证券","分差","原因"],sim.records.slice().reverse().flatMap(d=>d.actions.map(a=>[
        h(d.date),stockLink(a.stock),a.replacement?stockLink(a.replacement):"现金",num(a.gap,4),h(a.reason)])),"模拟换仓信号")+
      table(["成交日","股票","方向","委托","成交","原因"],sim.orders.slice().reverse().map(o=>[h(o.date),stockLink(o.stock),
        o.action==="BUY"?"买":"卖",num(o.shares,0),num(o.filled_shares,0),h(o.reason)]),"独立模拟成交")+"</details></div>":"";
    return wrap("灵活调仓 · 持仓健康",head+
      (cfg.mode==="follow"?note("逐日跟随当时已启用的规则。开发候选和并行观察不触发个人组合换仓。"):
       cfg.mode==="alert"?note("仅提醒，收盘信号不改变个人组合持仓。"):"")+
      (v.message?note(v.message):v.status==="off"?note("仅按原组合设置执行。"):!health.length?note("暂无已成交持仓。"):"")+
      (cfg.mode==="follow"&&v.records?.length?'<details class="ip-meta"><summary>逐日跟随依据 · 已接管 '+v.records.filter(d=>d.rule_version).length+
        ' 日 · 缺少依据 '+num(v.skipped||0,0)+' 日</summary>'+
        table(["交易日","模型","调仓版本","结果","日报"],v.records.slice().reverse().map(d=>[
          h(d.date),h(d.model_id),h(d.rule_version),h(d.message||"已按当日规则检查"),h(d.report_run)]),"逐日跟随依据")+"</details>":"")+
      healthTable+(policy?note("按原组合持仓观察，普通走弱 "+policy.weak_days+" 日或严重走弱 "+policy.severe_days+
        " 日确认。展开状态可查最近 5 日，提醒不改变持仓。"):"")+summary,
      !historyMode()&&state.config.mode!=="backtest"?btn("rotation","调仓设置"):"");
  }
  function overview(r) {
    const rows=r.attribution||[];
    const sector=new Map();
    for(const p of r.positions)sector.set(p.industry||"未分类",(sector.get(p.industry||"未分类")||0)+p.weight);
    const pnlTitle=historyMode()||state.config.mode==="backtest"||r.date!==state.today?"当日盈亏 · "+r.date:"今日盈亏";
    return '<section class="ip-balance">'+stats([["账户权益 · 元",money(r.equity)],[pnlTitle,color(r.pnl,money(r.pnl))],
      ["累计净收益",color(r.total_return)],["超额收益",color(r.excess_return)],["最大回撤",pct(r.max_drawdown)],
      ["可用现金",money(r.cash)],["当前仓位",rate(r.exposure)],["持有证券",num(r.positions.length,0)+" 只"]])+'</section>'+
      rotationPanel(r)+growth(r)+'<div class="rv-split">'+wrap("损益贡献",table(["股票","当日损益","收益贡献","累计损益"],
        rows.slice().sort((a,b)=>b.pnl-a.pnl).map(t=>[h(t.name||t.stock),color(t.pnl,money(t.pnl)),color(t.contribution),color(t.total_pnl,money(t.total_pnl))])))+
      wrap("行业分布",'<div class="ip-sectors">'+[...sector.entries(),["现金",r.cash/r.equity]].sort((a,b)=>b[1]-a[1]).map(([k,v])=>'<div>'+h(k)+'<b>'+rate(v)+'</b><meter min="0" max="1" value="'+v+'"></meter></div>').join("")+'</div>')+'</div>'+
      wrap("风险与操作预案",note(r.plan.message)+(r.risks.length?r.risks.map(x=>note(x.title+" · "+x.message)).join(""):note("当前没有新增组合风险提示。")),btn("plan","查看明细"));
  }
  function details(r){
    if(tab==="overview")return overview(r);
    if(tab==="holdings")return rotationPanel(r)+wrap("当前模拟持仓",table(["证券","名称","股数","成本","估值价","市值","仓位","收益率","评分","序位","状态"],
      r.positions.map(p=>[stockLink(p.stock),h(p.name),num(p.shares,0),num(p.cost_price,3),num(p.mark_price,3),money(p.market_value),rate(p.weight),color(p.return_pct),num(p.score,4),h(ScoreContext.rank(p)),h(p.status)])))+
      wrap("下一交易日预案",note(r.plan.message)+(r.plan.report_run && r.plan.report_run!==r.score_snapshot?.report_run
        ?note("本预案保留原信号模型 "+r.plan.model_id+"，上表为更新后的收盘评分。"):"")+table(["证券","动作","现有","目标","调整股数","金额","费用","原因"],r.plan.items.map(i=>[
        stockLink(i.stock),h(i.action),rate(i.weight),rate(i.target_weight),num(i.delta_shares,0),money(i.amount),money(i.estimated_fee),h(i.reason)])));
    if(tab==="returns")return growth(r)+wrap("同区间策略对照",table(["账户","扣费后收益 / 基准","最大回撤","说明"],
      r.comparisons.map(i=>[h(i.label),color(i.total_return),pct(i.max_drawdown),h(i.message)])))+
      wrap("分期复盘",table(["区间","损益","区间收益","沪深300","超额"],r.periods.filter(p=>p.period===period).map(i=>[h(i.start+" 至 "+i.end),
        color(i.pnl,money(i.pnl)),color(i.net_return),color(i.benchmark_return),color(i.excess_return)])),
        '<select id="ip-period" aria-label="收益周期">'+opts(Object.entries(periods),period)+'</select>')+
      wrap("每日资产",table(["日期","权益","现金","出入金","损益","日收益","回撤"],r.history.slice().reverse().map(i=>[
        h(i.date),money(i.equity),money(i.cash),money(i.flow),money(i.pnl),color(i.net_return),pct(i.drawdown)])));
    return wrap("模拟成交",stats([["累计费用",money(r.fees)],["累计滑点",money(r.slippage)],["累计损益",money(r.total_pnl)]])+
      table(["信号日","成交日","证券","操作","股数","价格","费用"],r.trades.slice().reverse().map(t=>[
        h(t.signal_date),h(t.date),stockLink(t.stock||t.symbol),h(t.action||t.side),num(t.shares,0),num(t.price,3),money(t.fee)])))+
      wrap("委托与受阻明细",table(["日期","证券","操作","计划","成交","状态","原因"],r.orders.slice().reverse().map(t=>[
        h(t.date),stockLink(t.stock),h(t.action),num(t.shares,0),num(t.filled_shares,0),h(t.status),h(t.reason)])));
  }
  function show(){
    const cfg=state.config, r=state.report;
    const snap=r?.score_snapshot||state.score_snapshot;
    if(!cfg){
      host.innerHTML=headline()+wrap("建立你的第一份组合",note("从回测关注股或自选观察导入，也可以搜索股票、新建组合。")+actions(btn("new","新建组合",true)+btn("example","导入三只关注股")+btn("watch","从自选导入")));
      return;
    }
    const edit=!historyMode() && cfg.mode!=="backtest";
    const trials=state.portfolios.filter(p=>p.mode==="backtest"&&p.id!==cfg.id).slice(0,3);
    const commands=(edit?btn("edit","添加 / 调整股票",true)+btn("flow","出入金")+(!r?btn("rotation","调仓设置"):""):"")+btn("copy","另存组合")+btn("trial","历史试算");
    const exports=r?["html","pdf","xlsx"].map(fmt=>'<a download href="/api/intent/export?'+h(new URLSearchParams({id:cfg.id,run:r.run_id,format:fmt}))+'">'+fmt.toUpperCase()+'</a>').join(""):"";
    let status=historyMode()?"历史快照 · 只读":state.failure?state.failure.message+"（已尝试 "+state.failure.tried+" 次）":
      state.status==="pending"?(cfg.events[0].date>state.target?"已保存，等待首个收盘核验。意向最早从下一交易日开盘模拟。":"等待行情核验与组合计算。"):"";
    if(r && r.date!==(cfg.end||state.target))status+=" 数据截至 "+r.date+"，行情目标 "+(cfg.end||state.target)+"。";
    if(state.score_refresh_pending)status+=" 正在同步最新日报，以下为上次核验结果。";
    if(cfg.events.at(-1).date>state.target && r)status+=" 有新指令待收盘后生效。";
    host.innerHTML=headline()+'<section class="ip-title"><div><h2>'+h(cfg.name)+'</h2><p>'+h(mode[cfg.mode])+" · "+h(cfg.mode==="manual"?"录入成本和股数":policy[cfg.policy])+
      " · "+h(window.RoundWinner?.enabled && cfg.model==="production" && !historyMode()?window.RoundWinner.title:models[cfg.model])+" · 第 "+state.revision+" 版 · "+h(cfg.events[0].date)+(r?" 至 "+h(r.date):" 起")+'</p></div>'+actions(commands)+'</section>'+
      (status?'<div class="ip-alert">'+h(status)+(state.failure&&!historyMode()?btn("retry","重新核验"):"")+'</div>':"")+
      '<div class="ip-bar"><div class="rv-options">'+Object.entries(tabs).filter(([k])=>r||k==="overview"||k==="events").map(([k,v])=>'<button data-ip-tab="'+k+'" aria-pressed="'+(tab===k)+'">'+v+'</button>').join("")+'</div>'+actions(exports)+'</div>'+
      (tab==="events"?wrap("指令记录",note("保存的目标按当时版本留档。同一交易日的最后一次调整决定当日目标。")+table(["日期","类型","内容"],cfg.events.slice().reverse().map(e=>[
        h(e.date),e.type==="flow"?"资金变动":"持仓安排",e.type==="flow"?money(e.amount):h(e.items.map(i=>i.name+" "+(i.shares?i.shares+" 股 · 成本 "+i.cost:cfg.policy==="model"?"按排名":rate(i.weight))).join("、")||"全现金")]))):
        r?details(r):wrap("等待核验",note("尚未生成收益账本。未成交的意向不计入收益。")+
          (trials.length?'<div class="ip-actions ip-search">查看独立历史试算 '+trials.map(p=>'<a href="#intent?id='+h(p.id)+'">'+h(p.name)+'</a>').join("")+'</div>':"")))+
      (tab==="overview"||!r?wrap("组合目标 · "+lastItems(cfg).length+" 只",listTable(lastItems(cfg),r),edit?btn("edit","添加股票"):""):"")+
      '<details class="ip-meta"><summary>组合参数与核验记录</summary>'+note(cfg.note||cfg.origin)+note("初始现金 "+money(cfg.initial_cash)+" 元 · 佣金 "+cfg.fee_bps+" 基点 · 滑点 "+cfg.slippage_bps+" 基点 · "+(cfg.rebalance?"每 "+cfg.rebalance+" 个交易日调仓":"仅按指令调整"))+
      note("单股上限 "+rate(cfg.max_weight)+" · 行业上限 "+rate(cfg.industry_limit)+" · 现金预留 "+rate(cfg.cash_buffer))+
      (r?note("报告 "+r.run_id)+" "+(r.notes||[]).map(note).join(""):"")+
      (snap?.report_run?note("收盘评分来源 "+snap.report_run+" · 模型 "+snap.model_id):"")+"</details>";
    if(edit && tab==="overview" && r?.date && cfg.model==="production" && snap?.package_id) {
      window.AdaptivePortal?.compare(host,lastItems(cfg).map(i=>i.stock),{...snap,as_of:r.date});
    }
  }
  const examples=[{stock:"002436.SZ",name:"兴森科技"},{stock:"002156.SZ",name:"通富微电"},{stock:"002579.SZ",name:"中京电子"}];
  function observe(){
    try{return JSON.parse(localStorage.getItem("khquant.observations.v1")||"[]").filter(s=>typeof s==="string").map(stock=>({stock,name:stock}));}
    catch{return [];}
  }
  function editor(kind,add=[]){
    const cfg=state.config, edit=kind==="edit", copy=edit||kind==="copy"||kind==="trial";
    if(edit&&(!cfg||cfg.mode==="backtest"||historyMode())){message("请选择可编辑的跟踪组合。");return;}
    const base=copy?cfg:{};
    const selected=kind==="trial"?"backtest":base.mode||"track";
    const items=copy?lastItems(cfg).map(i=>({...i})):kind==="example"?examples.map(i=>({...i})):kind==="watch"?observe():[];
    stopRefresh();
    draft={kind,items,add:[],origin:transfer?.label||base.origin||"个人新建",request_id:crypto.randomUUID()};
    const dates=state.sessions||[];
    const start=dates[Math.max(0,dates.length-61)]||state.target;
    const title=edit?"调整组合目标":kind==="trial"?"独立历史试算":"新建个人组合";
    const fixed=edit?' disabled':"";
    const input=(name,id,v,max,step="any")=>field(name,id,v,"number",'min="0" max="'+max+'" step="'+step+'" required'+fixed);
    host.innerHTML='<div class="page-head ip-head"><h1>'+title+'</h1>'+btn("cancel","返回组合")+'</div>'+
      '<form id="ip-form">'+wrap("组合设置",'<div class="ip-form">'+field("组合名称","name",edit?cfg.name:copy?cfg.name+(kind==="trial"?" · 试算":" · 副本"):"我的意向组合","text",'required maxlength="40"'+fixed)+
      pick("组合模式","mode",mode,selected)+pick("配置方式","policy",policy,base.policy||"equal")+
      input("初始资金（手工录入时为剩余现金）","cash",base.initial_cash??100000,1e10)+pick("参考模型","model",window.RoundWinner?.enabled&&!copy?{production:window.RoundWinner.title}:models,base.model||"production")+
      input("调仓间隔 · 0 为仅按指令","rebalance",base.rebalance||0,1000,1)+field("开始日 · 收盘建档","start",start,"date",'max="'+state.target+'"')+
      field("结束日","end",state.target,"date",'max="'+state.target+'"')+field("备注","memo",base.note,"text",'maxlength="240"'+fixed)+'</div><p id="ip-rule" class="rv-note"></p>'+
      '<details class="ip-meta"><summary>成本、仓位与现金限制</summary><div class="ip-form">'+input("佣金 · 基点","fee",base.fee_bps??3,500)+input("滑点 · 基点","slip",base.slippage_bps??5,500)+
      input("单股上限 %","cap",100*(base.max_weight??1),100)+input("行业上限 %","industry",100*(base.industry_limit??1),100)+input("现金预留 %","buffer",100*(base.cash_buffer??0),99)+'</div></details>')+
      (edit?"":wrap("持仓信号与换仓",rotationFields(base)))+
      wrap("选择股票",'<div class="ip-search">'+field("搜索名称或代码，可粘贴多只代码","query","","search",'autocomplete="off" placeholder="示例　002436  002156  002579"')+btn("lookup","批量添加")+btn("addWatch","导入自选")+'</div>'+
      '<div id="ip-matches"></div><div id="ip-items"></div>')+
      '<div class="ip-foot"><p id="ip-note" role="status" hidden></p>'+actions(btn("cancel","取消")+'<button class="button button-primary" type="submit" id="ip-submit">'+(edit?"保存调整":"保存并计算")+'</button>')+'</div></form>';
    if(edit)for(const key of ["mode","policy","model"])el("ip-"+key).disabled=true;
    if(state.read_only)el("ip-submit").disabled=true;
    rules();
    if(add.length)addMany(add);else drawItems();
    if(state.read_only)message("8126 仅预览，请在正式工作台保存。");
  }
  const val=id=>el("ip-"+id).value;
  const numeric=id=>el("ip-"+id).valueAsNumber;
  function rules(){
    rotationRules();
    const m=val("mode");
    for(const k of ["start","end"])el("ip-"+k).parentElement.hidden=m!=="backtest";
    for(const k of ["policy","rebalance"])el("ip-"+k).parentElement.hidden=m==="manual";
    el("ip-rule").textContent=m==="manual"?"按最近已核验收盘日录入现有股数与单位成本。初始资金只填剩余现金。后续数量变更按证券转入转出核算，区间收益从录入日收盘起算。":
      m==="backtest"?"用当前选定的名单独立试算，不计入个人持仓。开始日收盘设定，下一交易日开盘模拟。请使用有核验行情的交易日。":
      "以本次保存日记录意向，最早在下一交易日开盘模拟成交。只有实际模拟成交才进入持仓和收益。";
    drawItems();
  }
  function drawItems(){
    const manual=val("mode")==="manual",weighted=val("policy")==="weight";
    const control=(key,id,value)=>'<input aria-label="'+(key==="cost"?"成本":key==="weight"?"目标百分比":"股数")+id+'" min="0" type="number" step="'+(key==="shares"?"1":"any")+'" required data-key="'+key+'" data-stock="'+id+'" value="'+h(value??"")+'">';
    el("ip-items").innerHTML=table(["证券","名称",...(manual?["持有股数","单位成本"]:["配置"]),"操作"],draft.items.map(i=>{
      const code=h(i.stock);
      return [code,h(i.name||i.stock),...(manual?[control("shares",code,i.shares),control("cost",code,i.cost)]:
        [weighted?control("weight",code,i.weight==null?"":Number((i.weight*100).toFixed(7)))+" %":
        val("policy")==="model"?"按合格排名":rate((1-numeric("buffer")/100)/draft.items.length)]),
        '<button type="button" data-ip-remove="'+code+'">移除</button>'];
    }),"编辑证券")+'<p class="rv-note">已选 '+draft.items.length+' 只 · 可添加本地行情仓股票。模型池外或评分缺失会单独标明。'+
      (weighted&&!manual?" 权重未用部分保留现金。":"")+'</p>'+
      (draft.kind==="edit"&&!draft.items.length?'<label class="ip-confirm"><input type="checkbox" required id="ip-confirm"> 确认移出全部证券</label>':"");
  }
  function addMany(rows){
    let count=0;
    for(const i of rows){
      const code=i.stock||i.symbol;
      if(!code||draft.items.some(x=>x.stock===code))continue;
      draft.items.push({stock:code,name:i.name||code});count++;
    }
    drawItems();
    message(rows.length?"已加入 "+count+" 只，跳过 "+(rows.length-count)+" 只重复证券。":"名单为空，请先添加股票。");
  }
  async function search(batch){
    const query=val("query").trim(), id=++searchReq;
    if(!query){el("ip-matches").innerHTML="";return;}
    const parts=batch?[...new Set(query.toUpperCase().split(/[，,、\s；;]+/).filter(Boolean))]:[query];
    if(parts.length>100){message("一次最多录入 100 只。");return;}
    const found=[],unknown=[];
    for(const q of parts){
      const r=await api("/api/stock-chart/search?"+new URLSearchParams({q}));
      if(id!==searchReq||!draft)return;
      if(!batch){
        draft.add=r.symbols;
        el("ip-matches").innerHTML=actions(r.symbols.slice(0,8).map((i,n)=>'<button type="button" class="button button-quiet" data-ip-found="'+n+'">'+h(i.symbol+" "+i.name)+'</button>').join("")||note("未找到匹配证券。"));
        return;
      }
      const match=r.symbols.filter(i=>[i.symbol,i.symbol.slice(0,6),i.name].includes(q));
      if(match.length===1)found.push(match[0]);else unknown.push(q);
    }
    addMany(found);
    if(unknown.length)message("未精确匹配，未加入 "+unknown.join("、"));
    el("ip-matches").innerHTML="";el("ip-query").value="";
  }
  async function send(body){
    if(busy||state.read_only)return;
    stopRefresh();
    const token=request;
    busy=true;
    try{
      message("正在保存并校验组合…");
      const result=await api("/api/intent",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
      if(!active()||token!==request)return;
      draft=transfer=null;tab="overview";span="0";go(result.id);
    }catch(e){if(token===request&&active())message(e.message);}
    finally{busy=false;}
  }
  function submit(){
    if(!draft.items.length&&draft.kind!=="edit")return message("请先添加证券。");
    const body={request_id:draft.request_id,items:draft.items,origin:draft.origin};
    if(draft.kind==="edit")Object.assign(body,{action:"allocate",id:state.config.id,revision:state.revision,confirm_cash:!!el("ip-confirm")?.checked});
    else Object.assign(body,{action:"create",name:val("name").trim(),note:val("memo"),mode:val("mode"),policy:val("policy"),start:val("start"),end:val("end"),
      initial_cash:numeric("cash"),fee_bps:numeric("fee"),slippage_bps:numeric("slip"),model:val("model"),rebalance:numeric("rebalance"),
      max_weight:numeric("cap")/100,industry_limit:numeric("industry")/100,cash_buffer:numeric("buffer")/100,rotation:rotationValue()});
    return send(body);
  }
  function chooseTransfer(){
    const eligible=state.portfolios.filter(p=>p.mode!=="backtest");
    host.innerHTML=headline()+wrap(transfer.label+" · "+transfer.rows.length+" 只",note(transfer.rows.map(i=>i.name||i.stock||i.symbol).join("、"))+
      actions((eligible.length?'<select id="ip-target" aria-label="目标组合">'+opts(eligible.map(i=>[i.id,i.name]),"")+'</select>'+btn("merge","加入已有组合",true):"")+btn("import","新建组合")+btn("cancel","取消")));
  }
  async function load(){
    if(!active()||draft)return;
    stopRefresh();
    const token=request;
    const {signal}=refreshController=new AbortController();
    const current=()=>token===request&&active()&&!draft;
    try{
      const query=nav();
      let data=await api("/api/intent?"+query,{signal});
      if(!current())return;
      if(!query.size&&!transfer){
        let saved;
        try{saved=localStorage.getItem(choiceKey);}catch{ /* 私密浏览仍可使用默认组合 */ }
        if(saved&&saved!==data.config?.id&&data.portfolios.some(p=>p.id===saved)){
          data=await api("/api/intent?id="+encodeURIComponent(saved),{signal});
          if(!current())return;
        }
      }
      state=data;
      if(transfer){
        if(transfer.kind==="backtest")editor("new",transfer.rows);else chooseTransfer();
      }else{
        show();
        if((state.status==="pending"||state.report?.score_state==="pending"||state.score_refresh_pending)&&state.config.events[0].date<=state.target&&!historyMode())
          timer=setTimeout(load,state.status==="pending"?5000:30000);
      }
    }catch(e){if(current())host.innerHTML=wrap("个人意向组合",note(e.message)+actions('<a href="#intent">返回当前组合</a>'+btn("reload","重新读取")));}
  }
  function enter(){
    stopRefresh();++searchReq;draft=null;tab="overview";span="0";
    if(!active()){transfer=null;return;}
    host.innerHTML=note("正在读取个人组合和账本…");load();
  }
  host.addEventListener("input",e=>{
    const x=e.target;
    if(x.id==="ip-query"){clearTimeout(timer);++searchReq;timer=setTimeout(()=>search(false).catch(e=>message(e.message)),280);return;}
    if(x.dataset.key){
      const i=draft.items.find(i=>i.stock===x.dataset.stock);i[x.dataset.key]=x.valueAsNumber/(x.dataset.key==="weight"?100:1);
    }
  });
  host.addEventListener("keydown",e=>{if(e.target.id==="ip-query"&&e.key==="Enter"){e.preventDefault();clearTimeout(timer);search(true).catch(e=>message(e.message));}});
  host.addEventListener("submit",e=>{
    e.preventDefault();
    if(e.target.id==="ip-form")submit();
    if(e.target.id==="ip-rotation-form")send({action:"rotation",rotation:rotationValue(),id:state.config.id,revision:state.revision,request_id:draft.request_id});
    if(e.target.id==="ip-flow-form")send({action:"flow",amount:numeric("amount"),id:state.config.id,revision:state.revision,request_id:e.target.dataset.id});
  });
  host.addEventListener("change",e=>{
    const x=e.target;
    if(x.id==="ip-list"){
      try{localStorage.setItem(choiceKey,x.value);}catch{ /* 存储不可用时仍允许切换 */ }
      transfer=null;go(x.value);
    }
    else if(x.id==="ip-version")go(state.config.id,!x.value?{}:/^\d+$/.test(x.value)?{revision:x.value}:{run:x.value});
    else if(["ip-mode","ip-policy","ip-buffer"].includes(x.id))rules();
    else if(["ip-rotation","ip-scope","ip-model"].includes(x.id))rotationRules();
    else if(x.id==="ip-group"){chartGroup=x.value;show();}
    else if(x.id==="ip-span"){span=x.value;custom=[state.report.start,state.report.date];show();}
    else if(x.id==="ip-period"){period=x.value;show();}
  });
  document.addEventListener("click",async e=>{
    const b=e.target.closest("button");
    if(!b||busy)return;
    const d=b.dataset,k=d.ip;
    try{
      if(d.intentImport||d.intentAdd){
        const rows=d.intentAdd?[{stock:d.intentAdd}]:d.intentImport==="watch"?observe():window.KHIntentSources?.watchlist?.()||[];
        const label=d.intentAdd?"个股研究":d.intentImport==="watch"?"自选观察":"回测关注股";
        if(!rows.length){let t=b.parentElement.querySelector(".ip-empty");if(!t){t=document.createElement("span");t.className="ip-empty";b.parentElement.append(t);}t.textContent="请先选择股票。";return;}
        transfer={rows,kind:d.intentImport||"append",label};go();return;
      }
      if(!host.contains(b))return;
      if(d.ipTab){tab=d.ipTab;show();return;}
      if(d.ipRemove){draft.items=draft.items.filter(i=>i.stock!==d.ipRemove);drawItems();return;}
      if(d.ipFound){addMany([draft.add[Number(d.ipFound)]]);el("ip-query").value="";el("ip-matches").innerHTML="";return;}
      if(["new","example","edit","trial","copy","watch"].includes(k)){transfer=null;editor(k);}
      if(k==="rotation"&&!historyMode())rotationEditor();
      if(k==="plan"){tab="holdings";show();}
      if(k==="merge"){
        const selected=el("ip-target").value;
        const data=await api("/api/intent?id="+encodeURIComponent(selected));
        if(active()&&transfer){state=data;editor("edit",transfer.rows);}
      }
      if(k==="import")editor("new",transfer.rows);
      if(k==="lookup"){clearTimeout(timer);await search(true);}
      if(k==="addWatch")addMany(observe());
      if(k==="cancel"||k==="reload"){draft=transfer=null;enter();}
      if(k==="interval"){custom=[val("from"),val("until")];show();}
      if(k==="retry")await send({action:"retry",id:state.config.id,revision:state.revision});
      if(k==="flow"){
        stopRefresh();draft={kind:"flow"};
        host.innerHTML=wrap("资金变动 · "+state.config.name,'<form id="ip-flow-form" data-id="'+crypto.randomUUID()+'">'+
          actions(field("出入金额 · 负数为提取","amount","","number",'required step="0.01"')+btn("cancel","取消")+
          '<button type="submit" class="button button-primary" '+(state.read_only?"disabled":"")+'>记录出入金</button>')+
          note("资金变动按收盘后入账，单独记录，不计为策略损益。")+'<p id="ip-note" role="status" hidden></p></form>');
      }
    }catch(err){message(err.message);}
  });
  window.addEventListener("hashchange",enter);
  el("refresh").addEventListener("click",()=>{if(active()&&!draft&&!busy&&!transfer)load();});
  setInterval(()=>{if(active()&&!draft&&!document.hidden&&!historyMode()&&!busy&&!transfer)load();},60000);
  if(active())enter();
})();
