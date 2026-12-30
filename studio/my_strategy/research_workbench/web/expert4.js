"use strict";

// Preserve the existing forms, listeners and read-only preview protections across tabs.
(() => {
  const page = $("#page-expert");
  const tabs = [
    ["lifecycle", "策略总览", "#expert-lifecycle"],
    ["models", "专家模型"],
    ["training", "模型训练", "#expert-trend-context", ".expert-control", "#expert-trend-comparison",
      "#expert-trend-attribution", "#expert-result"],
    ["evolution", "自动进化", "#close-evolution"],
    ["evaluation", "模型评估", "#research-v2-expert"],
    ["observations", "发布与观察"],
    ["history", "历史版本", ".lifecycle-history", ".expert-source-details"],
  ];
  const nav = document.createElement("nav");
  nav.className = "expert-tabs";
  nav.setAttribute("role", "tablist");
  nav.setAttribute("aria-label", "模型与训练");
  page.querySelector(".page-head").after(nav);
  const views = new Map();
  for (const [id, title, ...targets] of tabs) {
    const tab = document.createElement("a");
    tab.id = "expert-tab-" + id;
    tab.setAttribute("role", "tab");
    tab.textContent = title;
    nav.append(tab);
    const view = document.createElement("div");
    view.id = "expert-view-" + id;
    view.className = "expert-view";
    view.setAttribute("role", "tabpanel");
    view.setAttribute("aria-labelledby", tab.id);
    tab.setAttribute("aria-controls", view.id);
    view.append(...targets.map(selector => page.querySelector(selector)));
    views.set(id, view);
    page.append(view);
  }
  const slot = (key, id) => {
    const node = document.createElement("div");
    node.id = id;
    views.get(key).prepend(node);
    return node;
  };
  const summary = slot("lifecycle", "expert-summary");
  const overview = slot("lifecycle", "production-overview");
  const review = slot("evolution", "expert-compare");
  const rotation = slot("evolution", "expert-rotation");
  const live = slot("evolution", "expert-production-flow");
  const drift = slot("evaluation", "expert-drift");
  const archive = slot("history", "expert-restore-status");
  const timeline = slot("history", "expert-version-timeline");
  const warning = document.createElement("p");
  warning.setAttribute("role", "status");
  warning.className = "expert-load-warning";
  warning.hidden = true;
  nav.after(warning);
  const history = page.querySelector(".lifecycle-history");
  history.classList.add("panel");
  history.open = true;
  const ruleTable = document.createElement("div");
  ruleTable.id = "expert-rule-table";
  $("#expert-lifecycle-models").after(ruleTable);
  const detail = document.createElement("details");
  detail.className = "expert-optimization";
  detail.innerHTML = "<summary>本轮任务与搜索记录</summary>";
  $("#expert-lifecycle").append(detail);
  detail.append($("#expert-lifecycle-optimization"));
  $("#expert-manual-mode").href = "#expert?tab=training";

  function select() {
    if (location.hash.split("?")[0] !== "#expert") return;
    const params = new URLSearchParams(location.hash.split("?")[1]);
    const explicit = params.get("tab");
    const selected = views.has(explicit) ? explicit :
      ["run","mode","study","rag_panel"].some(key => params.has(key)) ? "training" : "lifecycle";
    for (const [key, view] of views) {
      const active = key === selected;
      const tab = $("#expert-tab-" + key);
      const next = new URLSearchParams(params);
      if (next.has("v3_run") && !["models","observations"].includes(key)) {
        for (const param of ["v3_run","arm","cost","offset"]) next.delete(param);
      }
      next.set("tab", key);
      tab.href = "#expert?" + next;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      view.hidden = !active;
    }
    const pinned = params.has("report_run") && ["lifecycle","training","history"].includes(selected);
    page.querySelector(".page-head p").textContent = pinned ?
      "此处为当前版本与设置。原报告的评估结果保留在自动进化和评估页。" :
      "查看版本差异、发布进度与模型表现。";
  }
  nav.addEventListener("keydown", event => {
    const current = [...nav.children].indexOf(event.target);
    const next = {ArrowRight: current + 1, ArrowLeft: current - 1, Home: 0, End: tabs.length - 1}[event.key];
    if (next === undefined || current < 0) return;
    event.preventDefault();
    const tab = nav.children[(next + tabs.length) % tabs.length];
    tab.focus();
    tab.click();
  });
  window.addEventListener("hashchange", select);
  select();

  const field = (label, value, tail) => `<div><dt>${h(label)}</dt><dd>${h(value)}</dd><small>${h(tail)}</small></div>`;
  const card = (title, badge, body) => `<section class="panel expert-card"><div class="panel-head">
    <h2>${h(title)}</h2><span class="pill">${h(badge)}</span></div>${body}</section>`;
  const note = value => `<p class="expert-note">${h(value)}</p>`;
  const action = (key, title) => `<a class="table-button" data-expert-jump="${key}" href="#expert?tab=${key}">${h(title)} →</a>`;
  page.addEventListener("click", event => {
    const link = event.target.closest("[data-expert-jump]");
    if (!link) return;
    const key = link.dataset.expertJump;
    link.href = $("#expert-tab-" + key).href;
    if (key === "lifecycle") {
      event.preventDefault();
      location.hash = link.hash;
      select();
      $("#expert-lifecycle-restore").focus();
    }
  });

  function rules(model) {
    if (!model) return {};
    const manifest = model.manifest || {};
    const legacy = manifest.legacy_release || {};
    const params = model.params || manifest.candidate_receipt?.params || {};
    return {...(legacy.portfolio || manifest.portfolio), ...params,
      knn_weight_pct: params.knn_weight_pct ?? manifest.blend?.knn_weight_pct ?? legacy.blend_policy?.knn_weight_pct,
      rag_weight_pct: params.rag_weight_pct ?? manifest.rag?.weight_pct ?? (legacy.model_id ? 0 : null)};
  }
  function ruleDiff(data) {
    const candidate = data.latest_candidate ? {...data.latest_candidate,
      params:data.latest_candidate.params || data.confirmation?.selected?.params} : data.confirmation?.selected;
    if (!candidate && !data.direct?.enabled) return note("本轮尚未封存候选，生成后展示规则差异。");
    const current = rules(data.production), next = rules(candidate), research = rules(data.research_best);
    const rows = [
      ["最多持股", "top_n", v => count(v) + " 只"],
      ["调仓间隔", "rebalance_days", v => count(v) + " 日"],
      ["单股上限", "max_weight", pct], ["行业上限", "max_industry_weight", pct],
      ["专家内 KNN", "knn_weight_pct", v => count(v) + "%"], ["RAG 权重", "rag_weight_pct", v => count(v) + "%"],
    ].map(([label, key, fmt]) => {
      const value = (item, model) => key === "rebalance_days" && model?.rotation ? "四批轮动" :
        Number.isFinite(item[key]) ? fmt(item[key]) : "—";
      const before = value(current, data.production), after = value(next, candidate);
      const changed = before !== "—" && after !== "—" && before !== after;
      if (data.direct?.enabled) return [label, before];
      return [label, before, value(research, data.research_best), changed ? `<strong>${after}</strong>` : after];
    });
    if (data.direct?.enabled) return scrollTable([["组合规则"], ["当前执行参数"]], rows);
    return `<div class="expert-inline"><h3>组合规则对照</h3>${action("evolution", "查看候选评估")}</div>` +
      scrollTable([["规则"], ["当前生产"], ["研究最优"], ["本轮候选"]], rows);
  }

  let saving = false;
  let latestLifecycle, latestDaily;

  function productionSummary() {
    const model = latestLifecycle?.production;
    if (!model) return;
    const a = latestDaily?.accounts?.production;
    const agrees = a?.status === "ready" && a.package_id === model.package_id &&
      a.lifecycle_revision === model.revision && a.as_of === latestDaily.date;
    const monitor = latestDaily?.evolution?.monitoring?.production;
    const money = v => Number.isFinite(v) ? v.toLocaleString("zh-CN",{minimumFractionDigits:2,maximumFractionDigits:2}) : "—";
    const health = {stable:"稳定",watch:"需关注",review_retrain:"复核重训",review_rollback:"复核回退"};
    const direct = latestLifecycle.direct;
    overview.innerHTML = card(direct?.enabled ? "连续模拟账户" : "生产模拟账户",
      (direct?.enabled ? direct.state === "active" ? "研究最优 v" : "执行版本 v" : "生产 v")+model.revision,
      '<div class="expert-inline prod-channel"><strong>'+h(window.AdaptivePortal?.label(model) || model.label)+'</strong>'+
      '<a class="table-button" href="#portfolio?account=production">查看持仓 →</a></div>'+
      '<dl class="expert-facts prod-clocks">'+field("模型拟合至",text(model.model_fit_end),"已使用标签")+
      field("原始冻结",text(model.archive_end),"保留原始快照")+field("评分覆盖",text(model.score_end),"可回测至 "+text(model.replay_end))+
      field("收盘日结",text(model.account_end || (agrees ? a.as_of : null)),agrees ? "已匹配执行版本" : "等待同版日报")+'</dl>'+
      (agrees ? '<dl class="expert-facts prod-balance">'+field("模拟权益 · 元",money(a.equity),"现金 "+money(a.cash))+
        field("持仓记录",count(a.positions.length)+" 只",a.continuation ? "连续账户" : "交接前历史模拟")+
        field("当前回撤",pct(a.drawdown),"最大回撤 "+pct(a.max_drawdown))+
        field("模型监测",health[monitor?.status] || "待核验","历史表现监测")+'</dl>' : note("等待核对同一版本的收盘账户，暂不显示旧余额。"))+
      '<div class="expert-inline"><a class="table-button" href="#backtest?selection=production">策略回测</a>'+
      '<a class="table-button" href="#quality">质量与同分监测</a>'+action("evolution","查看进化进度")+action("history","版本及回退")+'</div>');
  }

  function steps(round, outcome) {
    const state = round.release?.state;
    const finished = ["activated","already_active"].includes(state);
    const halted = ["not_replaced","incumbent_changed","evidence_incomplete","duplicate","rolled_back"].includes(state)
      || ["blocked","invalidated"].includes(round.status);
    const current = finished ? 5 : !round.round_id ? 0 : round.status !== "completed" || state === "duplicate" ? 1 :
      ["preflight_pending","promotion_disabled"].includes(state) ? 3 : 2;
    return '<ol class="production-steps" aria-label="生产晋升进度">'+
      ["候选封存","独立确认","风险核验","持仓交接","发布生产"].map((name,i)=>
        '<li class="'+(i<current?"done":i===current?(halted?"stopped":"active"):"")+'"><span>'+
        (i<current?"✓":i+1)+'</span>'+h(name)+'</li>').join("")+'</ol>'+
      (outcome ? '<p class="expert-note '+(halted?"attention":"")+'">'+h(outcome)+'</p>' : "");
  }

  function queueRows(optimization) {
    const queue = arr(optimization?.queue);
    if (!queue.length) return "";
    const labels = {waiting:"等待封存",queued:"已排队",collecting:"确认中",blocked:"中断",invalidated:"对照已变更",
      activated:"已晋升",completed:"已结束",duplicate:"方案等价",not_replaced:"保留现任",evidence_incomplete:"未通过核验",
      preflight_pending:"交接待核验",promotion_disabled:"晋升暂停"};
    return '<details class="expert-more"><summary>候选队列与最近决定 · '+count(queue.length)+'</summary>'+
      scrollTable([["截至"],["状态"],["轮次或来源"],["说明"]],queue.map(row=>[
        h(row.through || "—"),h(labels[row.status] || row.status || "待核验"),
        h(row.round_id || row.source_pair?.standard_run_id || "训练已完成"),h(row.reason || "—")]))+'</details>';
  }
  function observations(direct) {
    const obs = direct.observation || {};
    const states = {waiting:"等待交易日", observing:"观察中", completed:"已完成", superseded:"提前换模", unavailable:"样本不足"};
    const rows = item => arr(item.windows).map(w => [
      h(item.day), h(item.label), count(w.sessions) + " / " + count(w.days) + " 日",
      h(states[w.state] || "待核验"), pct(w.net_return), pct(w.benchmark_return), pct(w.excess_return), pct(w.drawdown),
    ]);
    const columns = [["接管日"],["模型"],["观察进度"],["状态"],["净收益"],["沪深300"],["超额收益"],["回撤"]];
    const current = rows(obs), earlier = arr(obs.history).flatMap(rows);
    return card("接管后表现", states[obs.state] || "待观察",
      note("按连续账户收盘净值，从接管次日观察 5、10、20 个交易日。提前换模时截至交接日。结果供复盘，不影响下一轮发布。") +
      (current.length ? scrollTable(columns,current) : note("尚无可核验的交接后净值。")) +
      (earlier.length ? '<details class="close-fold"><summary>历次观察</summary>' + scrollTable(columns,earlier) + '</details>' : ""));
  }

  function productionFlow(data) {
    const model = data.production, round = data.confirmation || {}, policy = data.policy || {};
    const candidate = data.latest_candidate, training = data.training || {}, flags = data.automation;
    if (!model || !flags || !model.package_id) {
      live.innerHTML = card("生产自动进化","待核验",note("等待核验生产策略包及自动设置。"));
      return;
    }
    const ready = flags.enabled && flags.rag_round_enabled;
    const running = data.direct?.enabled ? ready && flags.promotion_enabled === true : policy.enabled === true;
    const complete = running && flags.training_enabled;
    const days = round.confirmation_sessions, done = round.observed_sessions ?? 0;
    const stage = round.release?.state;
    const outcome = round.release?.superseded ? "曾晋升，现已更换" :
      {activated:"已晋升生产",not_replaced:"保留原生产",incumbent_changed:"生产对照已变化",
      disabled:"自动晋升已暂停",blocked:"未通过晋升检查",promotion_disabled:"确认完成，晋升已暂停",
      evidence_incomplete:"晋升核验未通过",preflight_pending:"等待交接预检",already_active:"已是当前生产",
      rolled_back:"已回退，需要重新评估",duplicate:"方案等价，等待新候选"}[stage];
    const problems = [...arr(policy.disabled_reasons), round.source_warning, round.calendar_warning,
      round.incumbent_changed ? "生产版本已变化，不能按原对手晋升。" : null,
      round.missed_session ? "漏观测日 "+round.missed_session : null].filter(Boolean);
    const info = outcome || (round.status === "blocked" ? "独立确认受阻" : round.status === "completed" ? "本轮已结束" :
      round.next_session ? "下一观察日 "+round.next_session : "等待候选封存");
    const label = complete ? "自动晋升已开启" : running ? "晋升已开启 · 重训暂停" : "自动晋升未生效";
    const title = window.AdaptivePortal?.label(model) || model.label || model.backtest_model_id;
    const controls = (running ? '<button type="button" class="button button-quiet" data-evolve="pause">暂停自动晋升</button>' :
      ready ? '<button type="button" class="button button-quiet" data-evolve="unpause">恢复自动晋升</button>' : "")+
      (!ready ? '<button type="button" class="button button-quiet" data-evolve="resume">开启重训、联合优化、全量 RAG 与自动晋升</button>' : "");
    const archived = new URLSearchParams(location.hash.split("?")[1]).has("report_run");
    if (data.direct?.enabled) {
      const direct = data.direct;
      const latest = arr(direct.events)[0];
      const executionRound = model.run_id || model.manifest?.run_id || direct.observation?.round_id;
      const showCandidate = direct.round_id && direct.package_id && direct.package_id !== model.package_id &&
        candidate?.package_id === direct.package_id && candidate.round_id === direct.round_id;
      live.innerHTML = card("研究最优 · 自动进化", window.RoundWinner.status(direct),
        '<div class="expert-inline prod-channel"><strong>' + h(title) + '</strong>' +
        '<a class="table-button" href="#backtest?selection=production">回测执行版本 →</a></div>' +
        '<dl class="expert-facts">' + field("当前版本", "v"+model.revision, model.package_id.slice(0,12)) +
        field("最近交接",latest?.day, latest ? "预计成本 "+pct(latest.switch_cost) : "暂无发布记录") +
        field("执行轮次",executionRound || "待核验", "当前策略包") + field("自动重训",training.enabled ? "已开启" : "已暂停",training.next_run) + '</dl>' +
        (showCandidate ? '<dl class="expert-facts">' +
          field("执行模型", model.backtest_model_id || model.model_id, "回放至 " + (model.replay_end || "待核验")) +
          field("本轮第一名", candidate.backtest_model_id || candidate.model_id, "回放至 " + (candidate.replay_end || "待核验")) +
          field("待接管包", direct.package_id.slice(0,12), candidate.label) +
          (direct.state === "blocked" && direct.max_attempts ? field("接管尝试", count(direct.attempts) + " / " + count(direct.max_attempts) + " 次",
            direct.attempt_day) : "") + '</dl>' : "") +
        (direct.round_id && direct.round_id !== executionRound ? note("最新研究轮次 " + direct.round_id) : "") +
        note("每轮研究第一名通过数据、风险与持仓交接核验后直接接管。未通过时保留原有持仓和现金。开发期表现未经独立验证。") +
        (direct.reason ? '<p class="expert-note' + (direct.state === "active" ? "" : " attention") + '">' + h(direct.reason) + '</p>' : "") +
        (direct.state === "blocked" && Number.isFinite(Date.parse(direct.retry_at)) ? note("预计重试 " +
          new Date(direct.retry_at).toLocaleString("zh-CN",{timeZone:"Asia/Shanghai"}) + " 北京时间") : "") +
        queueRows(data.optimization) +
        '<div class="expert-inline prod-actions"><a class="table-button" href="#portfolio?account=production">持仓与预案</a>' +
        action("history","交接记录") + (readOnlyPreview ? "<span>预览只读</span>" :
          archived ? '<a href="#expert?tab=evolution">返回当前设置</a>' : controls.replaceAll("自动晋升","自动接管")) +
        '</div><p role="status" class="expert-note" id="prod-flow-message" hidden></p>') + observations(direct);
      live.querySelectorAll("button").forEach(b=>{b.disabled=saving;});
      return;
    }
    live.innerHTML = card("生产自动进化",label,
      '<div class="expert-inline prod-channel"><div><strong>当前生产 · '+h(title)+'</strong>'+
      '<small>回测模型 '+h(model.backtest_model_id || model.model_ref)+'　策略包 '+h(model.package_id.slice(0,12))+'　版本 '+h(model.revision)+'</small></div>'+
      '<a class="table-button" href="#backtest?selection=production">回测当前生产 →</a></div>'+
      '<dl class="expert-facts">'+field("生产可回测至",model.replay_end || "待核验","原始冻结 "+text(model.archive_end))+
      field("完整重训",training.completed_through || "待核验",flags.training_enabled ? "下次 "+text(training.next_run) : "已暂停")+
      field("本轮候选",candidate?.backtest_model_id || candidate?.model_id || "待生成",candidate?.label || "等待联合优化")+
      field("独立确认",days ? count(done)+" / "+count(days)+" 日" : "待开始",info)+'</dl>'+
      (days ? '<progress aria-label="独立确认交易日" max="'+h(days)+'" value="'+h(done)+'"></progress>' : "")+
      steps(round,outcome)+note(round.release ? expertConfirmationText(round) :
          round.source_warning || data.optimization?.message || policy.reason)+
      (data.optimization?.retry_at ? note("下次自动重试 "+new Date(1000*data.optimization.retry_at).toLocaleString("zh-CN",{timeZone:"Asia/Shanghai"})+" 北京时间") : "")+
      (problems.length ? '<p class="expert-note attention">'+h(problems.join("　"))+'</p>' : "")+
      note(policy.gates ? "新轮按封存规则核验。扣除交接成本后，双倍成本优势须超过 "+pct(policy.minimum_gain)+"，同时核验回撤、换手、分段与压力成本。" :
        "本轮使用原封存规则。独立确认、双倍成本收益和风险检查通过后，仍须核验持仓交接。")+
      queueRows(data.optimization)+
      (round.queued_source_pair ? note("新一轮专家已排队，当前确认仍使用封存时的版本。") : "")+
      '<div class="expert-inline prod-actions"><a class="table-button" href="#daily?account=production">生产持仓与预案</a>'+
      '<a class="table-button" href="#quality">模型质量</a>'+action("history","晋升记录")+
      (readOnlyPreview ? "<span>预览只读</span>" : archived ? '<a href="#expert?tab=evolution">返回当前设置</a>' : controls)+'</div>'+
      '<p role="status" class="expert-note" id="prod-flow-message" hidden></p>');
    live.querySelectorAll("button").forEach(b=>{b.disabled=saving;});
  }
  live.addEventListener("click", async event=>{
    const action=event.target.dataset.evolve;
    if(!action || saving || readOnlyPreview)return;
    const changes=action==="pause"?{promotion_enabled:false}:action==="unpause"?{promotion_enabled:true}:
      {enabled:true,training_enabled:true,rag_round_enabled:true,promotion_enabled:true};
    saving=true;
    live.querySelectorAll("button").forEach(b=>{b.disabled=true;});
    try{
      await api("/api/expert/evolution",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(changes)});
      window.dispatchEvent(new Event("expert-settings-changed"));
    }catch(error){
      const message=$("#prod-flow-message");
      if(message){message.hidden=false;message.textContent=error.message;}
      live.querySelectorAll("button").forEach(b=>{b.disabled=false;});
    }finally{saving=false;}
  });

  const modes = {auto:"通过验证后自动执行",observe:"暂停新增换仓，继续验证",fixed:"恢复定期调仓，仅看健康"};
  let rotationRequest = 0, rotationSaving = false, rotationInfo = null;
  function rotationPanel(data, saved = "") {
    const cfg = data.settings, v = cfg.values, g = data.progress, study = data.study, p = data.performance;
    const archived = new URLSearchParams(location.hash.split("?")[1]).has("report_run");
    const rows = arr(data.frozen).map(r => [h(r.model_id),h(r.date),count(r.progress?.days),count(r.progress?.events),
      pct(r.excess_return),h(({completed:"已结束",paused:"已暂停",observing:"观察中",waiting:"待重试"})[r.state]),h(r.message)]);
    const diagnostic = data.observation === "diagnostic";
    const research = study.status === "ready" ? study.eligible ? "入选 " + study.selected : "已完成 · 无入选" :
      study.status === "blocked" ? "核验失败" : study.status === "archived" ? "旧版归档" :
      ({starting:"正在启动",running:"正在复验",failed:"复验失败",interrupted:"已中断",
        stalled:"心跳超时",retrying:"等待重试",pending:"待恢复"})[data.queue.state] || "等待同版复验";
    const mode = ({active:"已启用混合调仓",shadow:diagnostic ? "定期调仓 · 规则观察" : "定期调仓 · 并行验证",fixed:"仅定期调仓",
      preview:"定期调仓 · 只读回看",blocked:"调仓验证暂停"})[data.mode] || "等待核验";
    const alerts = [!data.master.enabled && "策略总开关未允许自动接管",
      !data.training && "完整重训已暂停", !v.research && "已暂停发起新研究",
      !v.promotion && "已暂停新规则接管",v.mode !== "auto" && modes[v.mode],
      ["failed","retrying","stalled","interrupted","pending"].includes(data.queue.state) &&
        research + " · " + count(data.queue.attempt) + " / " + count(data.queue.max_attempts || 3) + " 次" +
        (data.queue.state === "failed" ? "，已达重试上限" : "") + (data.queue.message ? " · " + data.queue.message : "")].filter(Boolean);
    const log = arr(cfg.log).slice().reverse().map(r => [h(r.revision),h(new Date(r.at).toLocaleString("zh-CN",{timeZone:"Asia/Shanghai"})),
      h(modes[r.values.mode]),r.values.research ? "开启" : "暂停",r.values.promotion ? "开启" : "暂停"]);
    const body = '<div class="expert-inline prod-channel"><strong>执行模式 · '+h(mode)+'</strong>' +
      '<a class="table-button" href="#allocation?tab=rotation">查看方案与逐笔效果 →</a></div>' +
      '<dl class="expert-facts">' + field("收盘版本", data.date || "待发布", data.model_id || "无当日评分") +
      field("开发期对照",research,study.trials ? count(study.trials)+" 方案 · "+count(study.experiments)+" 组" : "固定与灵活同步复验") +
      field(diagnostic ? "试算观察" : "独立观察", g ? count(g.days)+(diagnostic ? "" : " / "+count(g.required_days))+" 日" : "未开始",data.version || "尚未开始结算") +
      field("完整退出",g ? count(g.events)+(diagnostic ? "" : " / "+count(g.required_events))+" 次" : "未开始",
        diagnostic ? "默认规则不累计接管进度" : g?.eligible ? "已满足验证条件" : "需扣费后改善且回撤不恶化") +
      '</dl>' + (data.message ? note(data.message) : "") +
      (p ? note("本期净收益差 "+pct(p.excess_return)+"，灵活与定期最大回撤 "+pct(p.drawdown)+" / "+pct(p.control_drawdown)+"。") : "") +
      note("评分模型和换仓规则分别更新。新调仓方案先通过同版历史对照，再完成独立观察。旧版结果不会加到新版。") +
      (alerts.length ? '<p class="expert-note attention">'+alerts.map(h).join(" · ")+'</p>' : "") +
      (archived || readOnlyPreview ? note(archived ? "以上为最新收盘状态。历史入口只读。" : "预览只读。") :
      '<form id="rotation-settings"><label>正式模拟账户<select name="mode">' + Object.entries(modes)
        .map(([k,t]) => '<option value="'+k+'"'+(v.mode===k?" selected":"")+'>'+h(t)+'</option>').join("") +
        '</select></label><label><input name="research" type="checkbox" '+(v.research?"checked":"")+'> 自动优化与对照回测</label>' +
        '<label><input name="promotion" type="checkbox" '+(v.promotion?"checked":"")+'> 允许新规则接管</label>' +
        '<button class="button button-quiet" type="submit">保存调仓设置</button>' +
        (log.length ? '<button class="table-button" type="button" data-restore-controls>载入上次设置</button>' : "") +
      '</form>' + note("下次生成新预案时生效，已封存委托仍按原版本结算。暂停接管保留已启用的规则，暂停新增换仓后需重新验证。")) +
      '<div class="expert-inline" role="status" id="rotation-status">'+(saved ? h(saved) : "")+'</div>' +
      (rows.length ? '<details class="close-fold"><summary>换模后的独立观察</summary>' +
        scrollTable(["原模型","截至","观察日","退出","收益差","状态","说明"].map(k=>[k]),rows)+'</details>' : "") +
      (log.length ? '<details class="close-fold"><summary>调仓设置记录 · 最近 '+count(log.length)+' 次</summary>' +
        scrollTable(["版本","北京时间","执行方式","自动研究","允许接管"].map(k=>[k]),log)+'</details>' : "");
    rotation.innerHTML = card("灵活调仓 · 自动进化","设置 v"+cfg.revision,body);
  }
  async function refreshRotation(message = "") {
    if (rotationSaving || rotation.querySelector("[data-edited]") || location.hash.split("?")[0] !== "#expert") return;
    const id = ++rotationRequest;
    try {
      const next = await api("/api/rotation?summary=1");
      if (id !== rotationRequest || rotation.querySelector("[data-edited]")) return;
      rotationInfo = next;
      rotationPanel(next, message);
    } catch(error) {
      if (id === rotationRequest) rotation.innerHTML = card("灵活调仓 · 自动进化","待核验",note(error.message));
    }
  }
  rotation.addEventListener("change", event => { if(event.target.form) event.target.form.dataset.edited = "1"; });
  rotation.addEventListener("click", event => {
    const button = event.target.closest("[data-restore-controls]");
    if (!button || rotationSaving) return;
    const values = rotationInfo.settings.log.at(-1).before;
    const form = button.form;
    form.elements.mode.value = values.mode;
    form.elements.promotion.checked = values.promotion;
    form.elements.research.checked = values.research;
    form.dataset.edited = "1";
    $("#rotation-status").textContent = "已载入上一版设置，保存后生效。";
  });
  rotation.addEventListener("submit", async event => {
    event.preventDefault();
    if (readOnlyPreview || rotationSaving || new URLSearchParams(location.hash.split("?")[1]).has("report_run")) return;
    const form = event.target, fields = form.elements;
    const values = {mode:fields.mode.value, research:fields.research.checked, promotion:fields.promotion.checked};
    rotationSaving = true;
    rotationRequest++;
    for(const field of fields) field.disabled = true;
    try {
      await api("/api/rotation",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({revision:rotationInfo.settings.revision,values})});
      delete form.dataset.edited;
      rotationSaving = false;
      await refreshRotation("已保存，下次生成新预案时生效。");
    } catch(error) {
      if (error.status === 409) delete form.dataset.edited;
      if ($("#rotation-status")) $("#rotation-status").textContent = error.message;
    } finally {
      rotationSaving = false;
      for(const field of fields) field.disabled = false;
    }
  });
  window.addEventListener("hashchange", () => {
    if (location.hash.split("?")[0] === "#expert") {
      const form = $("#rotation-settings");
      if (form) delete form.dataset.edited;
      refreshRotation();
    }
  });

  function lifecycle(data) {
    refreshRotation();
    warning.hidden = true;
    latestLifecycle = data;
    if (data.direct) window.RoundWinner?.apply(data.direct);
    productionSummary();
    const actions = {activated:"发布生产", selected:"更新研究", rolled_back:"生产回退", imported:"导入", import_corrected:"更正导入"};
    timeline.innerHTML = card("版本演化", "最近发布", '<ol class="prod-timeline">'+
      arr(data.events).slice(0,8).map(e=>'<li><time>'+h(e.created_at?.slice(0,10))+'</time><strong>'+
      h(actions[e.action] || e.action)+' · '+(e.channel==="production"?"生产":"研究")+' v'+h(e.revision)+
      '</strong><code>'+h(e.package_id?.slice(0,12))+'</code></li>').join("")+'</ol>');
    productionFlow(data);
    const train = data.training || {}, policy = data.policy || {}, round = data.confirmation || {};
    const observed = round.observed_sessions || 0, required = round.confirmation_sessions;
    const enabled = policy.enabled ? "生效中" : policy.configured ? "暂未生效" : "已关闭";
    const progress = required ? `${count(observed)} / ${count(required)} 日` : "未启动";
    const replay = data.candidate_replay || {};
    const reason = replay.decision?.reason || data.latest_candidate?.reason || replay.reason || policy.reason;
    const training = train.enabled ? `每 ${count(train.interval_sessions)} 个交易日` : "自动重训已关闭";
    const states = {selected: "已更新研究版", already_selected: "已是研究最优", not_replaced: "保留研究版",
      research_changed: "对手已变更", invalid_evidence: "证据待核验", comparison_pending: "待同窗比较",
      replay_pending: "回放待核验"};
    const decision = states[replay.decision?.state || replay.decision] ||
      (replay.status === "blocked" ? "回放受阻" : data.latest_candidate ? "已封存" : "待生成");
    const direct = data.direct;
    summary.innerHTML = direct?.enabled ? '<section class="panel"><dl class="expert-facts">' +
      field("研究最优",window.RoundWinner.status(direct),"本轮第一名直接接管") +
      field("自动接管",direct.state === "paused" ? "已暂停" : "已开启","保留原账户") +
      field("发布后观察",count(direct.observation?.sessions)+" 日","5 / 10 / 20 日") +
      field("下次完整重训",train.enabled ? train.next_run || train.next_due || "待安排" : "未安排", training) +
      '</dl>' + (direct.reason ? note(direct.reason) : "") + '</section>' :
      `<section class="panel"><dl class="expert-facts">` +
      field("研究候选", decision, data.latest_candidate?.rotation ? "四批轮动" : "开发期选优") +
      field("独立确认", progress, round.next_session ? "下一观察日 " + round.next_session : round.status === "blocked" ? "确认受阻" : "待更新") +
      field("自动晋升", enabled, policy.cost === "double" ? "双倍成本核验" : "查看晋升政策") +
      field("下次完整重训", train.enabled ? train.next_run || train.next_due || "待安排" : "未安排", training) +
      `</dl><div class="expert-inline expert-reason"><span>${h(reason || "等待本轮开发结果。")}</span>
        ${action("history","版本记录")}</div></section>`;
    ruleTable.innerHTML = ruleDiff(data);
    detail.hidden = $("#expert-lifecycle-optimization").hidden;
    const rollback = data.rollback || {};
    const allowed = rollback.allowed && rollback.target_package_id && data.production;
    archive.innerHTML = card("生产回退", allowed ? "存在可恢复版本" : "暂不可恢复",
      note(rollback.reason || (allowed ? "仅可恢复登记的上一版。请先核对版本编号。" : "没有已核验的上一版生产策略。")) +
      (allowed ? `<div class="expert-inline"><span>${h(rollback.label)} · ${h(rollback.target_package_id)}</span>${action("lifecycle","前往恢复入口")}</div>` : ""));
  }

  function compare(label, item) {
    if (!item) return "";
    const test = item.hurdle || {};
    const lineage = arr(item.lineage_changes);
    const rows = arr(item.checks).map(row => `<li class="${row.matched ? "" : "attention"}">
      <span>${h(row.label)}</span><strong>${row.matched ? "一致" : "有差异"}</strong></li>`);
    const detail = rows.length ? `<ul class="expert-checks">${rows.join("")}</ul>` +
      (lineage.length ? note(lineage.join("、") + "已变化，等价判断仅适用于已核验的开发期。") : "") +
      `<details class="expert-more"><summary>对照来源与摘要</summary>${[
        ["对照轮次",item.compared_round],["本轮专家",item.source_run_id],["评分批次",item.rag_panel_run_id],
        ["索引版本",item.rag_index_revision],["评分摘要",item.scores_sha256],
      ].map(([name,value]) => note(name + "　" + text(value))).join("")}${arr(item.different_tables).length ?
        note("差异文件　" + item.different_tables.join("、")) : ""}</details>` : "";
    const checks = arr(test.checks).map(rule => [h(rule.label), rule.unit === "days" ? count(rule.value) + " 日" :
      rule.unit === "ratio" ? pct(rule.value) : rule.unit === "return" ? (rule.value * 100).toFixed(2) + " 个百分点" : "—",
      rule.passed == null ? "样本不足" : rule.passed ? "达到" : "未达到"]);
    const gates = checks.length ? `<details class="expert-more"><summary>影子门槛 · ${h(({failed:"未达到", passed:"达到", insufficient:"样本不足"})[test.status])}</summary>
      ${scrollTable([["检查项"],["实测"],["结果"]],checks)}
      ${note("按双倍成本复核。剔除日 " + text(test.excluded_day) + "，邻近参数 " + count(test.neighbors) + " 组。")}</details>` : "";
    return card("候选与" + label, item.sessions ? count(item.sessions) + " 个交易日" : "待核验",
      note(item.message) + detail + gates);
  }

  function monitor(role, info) {
    const names = {production:"生产模拟", research_best:"研究模拟"};
    const statuses = {stable:"未触发漂移预警", watch:"留意变化", review_rollback:"复核回退", review_retrain:"复核重训",
      insufficient:"样本不足", unavailable:"无法核验"};
    const rows = arr(info.checks).map(item => {
      const fmt = v => item.key === "rank_ic" && Number.isFinite(v) ? v.toFixed(3) : pct(v);
      return [h(item.label),fmt(item.previous),fmt(item.recent),item.alert == null ? "样本不足" :
        item.alert ? '<strong class="attention">关注</strong>' : "未触发", h(item.rule)];
    });
    return card(names[role] || role, statuses[info.status] || "待核验", note(info.message) +
      (rows.length ? scrollTable([["指标"],["此前 20 日"],["近 20 日"],["状态"],["预警条件"]],rows) +
        note("近 5 日超额 " + pct(info.excess_5) + "，近 60 日超额 " + pct(info.excess_60) + "。账本截至 " + text(info.through) +
          "，Rank IC 和前十正收益比例仅用已成熟的五日标签，信号截至 " + text(info.mature_through) + "。") : ""));
  }

  function daily(report, run) {
    latestDaily = run ? null : report;
    productionSummary();
    const e = report?.evolution || {};
    const gate = e.shadow_gate;
    const search = e.search || {};
    const heading = run ? "历史收盘报告" : "收盘报告";
    const fallback = !report ? "暂无可用收盘报告。" : e.status === "ready" ?
      "本期报告未记录逐项对照，可查看下方封存结果。" : e.message || "等待模型进化评估。";
    const counts = Number.isFinite(search.unique_winners) ?
      `${count(search.winners)} 个入口，${count(search.unique_winners)} 个不同方案。` +
      (search.pruned_duplicates ? `搜索时另跳过 ${count(search.pruned_duplicates)} 次重复抽样。` : "") : "";
    const duplicates = arr(e.ranking).filter(r => r.duplicate_of).map(r => r.name + "与" + r.duplicate_of + "同源同参，排名仅计一次。");
    const direct = report?.direct?.enabled;
    const executionRound = e.execution_round_id || report?.direct?.observation?.round_id ||
      (report?.direct?.state === "active" && (!report.direct.active_package_id ||
        report.direct.active_package_id === report.direct.package_id) && report.direct.round_id);
    const sameRound = executionRound && executionRound === e.round_id && e.evaluation_scope !== "historical";
    review.innerHTML = direct ? card(sameRound ? "执行轮次研究结果" : e.round_id ? "历史研究结果" : "研究结果待核验", heading + " " + text(report.date),
      note("执行轮次 " + (executionRound || "待核验")) +
      (!sameRound && e.round_id ? note("归档研究轮次 " + e.round_id + "，沿用当时的评估规则。") : "") +
      note(counts || (e.round_id ? "按同一开发期和成本复算。" : fallback)) +
      note("接管后第 5、10、20 个交易日仅作观察。")) : card("升级价值 · 影子验证", heading + " " + text(report?.date),
      note(gate?.status==="unavailable" ? "缺少同一开发窗口的对照凭证，暂不评估升级价值。生产日结单独核验。" : gate?.message || fallback) + (gate ? note("此处仅作观察，自动晋升按封存的独立确认规则执行。") : "") +
      (counts ? note(counts + duplicates.join("")) : "")) +
      compare("现任生产",e.comparisons?.production) + compare("研究最优",e.comparisons?.research_best);
    const watches = Object.entries(e.monitoring || {}).filter(([role]) => !direct || role === "production");
    drift.innerHTML = card("模型漂移与失效监测", heading + " " + text(report?.date),
      note(watches.length ? "比较相邻两个 20 交易日窗口，组合风险另见风险中心。建议仅供复核，不会触发训练或回退。" :
        report ? "本期报告无漂移记录，保留已封存的评估。" : fallback)) +
      watches.map(([role,info]) => monitor(direct ? "连续账户" : role,info)).join("");
  }

  function failed(message) {
    latestLifecycle = null;
    overview.innerHTML = "";
    timeline.innerHTML = "";
    live.innerHTML = card("生产自动进化","待核验",note("状态读取失败，请刷新后核对当前生产版本。"));
    warning.textContent = "当前版本读取失败。" + message;
    warning.hidden = false;
    archive.innerHTML = card("生产回退", "待核验", note("刷新并核对当前生产版本后再检查回退资格。"));
  }

  window.ExpertConsole = {lifecycle, daily, failed};
  daily(null);
})();
