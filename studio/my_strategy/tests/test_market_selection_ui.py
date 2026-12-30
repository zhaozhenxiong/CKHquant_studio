"""Exercise the tab-local handoff used by the actual backtest and market scripts."""

from pathlib import Path
import shutil
import subprocess

import pytest


WEB = Path(__file__).parents[1] / "research_workbench" / "web"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the frontend contract")
def test_daily_score_cells_distinguish_missing_flat_and_direction():
    script = r"""
const fs = require("fs"),assert = require("assert/strict");
const src = fs.readFileSync(process.argv[1]+"/market-page.js","utf8");
const cell = new Function("h","num","count","decimals",src.slice(src.indexOf("  function cell("),
    src.indexOf("  function renderTableScope"))+"return cell")(String,x=>x==null?NaN:Number(x),String,(n,d)=>n.toFixed(d));
assert.equal(cell(0,{key:"rank_change"},{}),"持平");
assert.equal(cell(0,{key:"score_change"},{}),"0.0000");
assert.match(cell(null,{key:"rank_change"},{comparison_reason:"前日无有效评分"}), /前日无有效评分/);
assert.match(cell(994,{key:"rank_change"},{}), /up.*↑994/);
assert.match(cell(-10,{key:"rank_change"},{}), /down.*↓10/);
assert.match(cell(.3846453,{key:"score_change"},{}), /up.*\+0.3846/);
assert.match(cell("正常融合",{key:"score_label"},{score_status:"normal",effective_rag_weight_pct:5}), /正常融合 · RAG 5%/);
assert.match(cell("窗口 48\/60 日",{key:"score_label"},{score_status:"fallback"}), /48\/60/);
"""
    subprocess.run(["node", "-e", script, str(WEB)], check=True)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the frontend contract")
def test_single_replay_checks_expert_package_but_excludes_rag_market_origin():
    script = r"""
const fs = require("fs"), assert = require("assert/strict");
const src = fs.readFileSync(process.argv[1] + "/stock-chart.js", "utf8");
const key = "d".repeat(64);
const query = new URLSearchParams({package_id:key,source_run:"x",model_version:"y"});
let posted;
const ctx = {local:{viewRequest:1,pinned:true,model:{source_run_id:"x",model_version:"y"}},
  urlHash:()=>query,requestSettings:()=>({}),replayState(){},validRun:()=>true,stateToURL(){},
  followSingleReplay:async()=>{},api:async (url,req)=>{
    posted=JSON.parse(req.body);
    return {kind:"replay",job_id:"j",run_id:"j",replay_source:{package_id:"bad"}};
  }};
const replay = new Function(...Object.keys(ctx),src.slice(src.indexOf("  async function loadStockReplay"),
    src.indexOf("  function replayState"))+"return loadStockReplay")(...Object.values(ctx));
(async()=>{
  await assert.rejects(replay(1), /策略包/);
  assert.equal(posted.package_id,key);
  query.set("market_source_type","run");
  await replay(1);
  assert(!("package_id" in posted));
})().catch(error=>{console.error(error);process.exitCode=1});
"""
    subprocess.run(["node", "-e", script, str(WEB)], check=True)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the frontend contract")
def test_form_submission_preserves_package_and_distinguishes_alias_from_pinned():
    script = r"""
const fs = require("fs"), assert = require("assert/strict");
const src = fs.readFileSync(process.argv[1] + "/strategy-backtest.js", "utf8");
const start = src.indexOf('  form.addEventListener("submit", async (event)');
const code = src.slice(start, src.indexOf('  updateWatchlist();', start));
let callback, request;
const form = {addEventListener:(_,f)=>callback=f, reportValidity:()=>true};
const local = {ragConfig:{model_id:"8".repeat(16),package_id:"d".repeat(64),lifecycle_revision:2},
    selection:"research_best",request:1};
const ctx = {form,local,adaptiveRoute:()=>local.selection==="adaptive",submit:{disabled:false},excludedRag:[{symbol:"999999.SZ"}],
    readRotation:()=>({mode:"follow",version:"pinned-policy",compare:false,stress:false}),
    FormData:class{get(k){return ({start:"2026-03-02",end:"2026-12-11",cost:"normal"})[k]||""}},
    watchlist:new Map(),controls(){},renderProgress(){},feedback:{},requestOptions:x=>x,
    api:async (url,body)=>{request=body;throw new Error("offline")}};
new Function(...Object.keys(ctx),code)(...Object.values(ctx));
(async()=>{
  await callback({preventDefault(){}});
  assert.equal(request,undefined);
  assert.match(ctx.feedback.textContent,/未提交全池回测/);
  ctx.excludedRag.length=0;
  await callback({preventDefault(){}});
  assert.equal(request.package_id,local.ragConfig.package_id);
  assert.equal(request.selection,"research_best");
  assert.deepEqual(request.rebalance,ctx.readRotation());
  assert.equal(request.lifecycle_revision,2);
  local.selection="adaptive";
  request=undefined;
  await callback({preventDefault(){}});
  assert.equal(request,undefined);
  local.selection="pinned";
  await callback({preventDefault(){}});
  assert.equal(request.package_id,local.ragConfig.package_id);
  assert(!("lifecycle_revision" in request));
  const input = k=>({value:({cost:"normal", start:"2026-03-02", end:"2026-12-11"})[k] || "1"});
  const match = new Function("local","watchlist","arr","input","readRotation",
    src.slice(src.indexOf("  function currentRagSettings"),src.indexOf("  function renderReportBinding"))
      + "return [currentRagSettings(),matchesRagSettings]")(local,ctx.watchlist,x=>x,input,ctx.readRotation);
  assert(match[1](match[0]));
  assert(!match[1]({...match[0],rebalance:{...match[0].rebalance,version:"other"}}));
  delete match[0].package_id;
  assert(!match[1](match[0]));
})().catch(error=>{console.error(error); process.exitCode=1});
"""
    subprocess.run(["node", "-e", script, str(WEB)], check=True)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the frontend contract")
def test_real_selection_handoff_follows_aliases_and_pins_successful_runs():
    script = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert/strict');
const root = process.argv[1];
const app = fs.readFileSync(root + '/app.js', 'utf8');
const start = app.indexOf('window.StrategySelection =');
const end = app.indexOf('\n})();', start) + 6;
function tab() {
  const values = new Map(), events = [];
  const context = {window: {dispatchEvent: event => events.push(event)},
    sessionStorage: {getItem: key => values.get(key), setItem: (key, value) => values.set(key, value)},
    CustomEvent: class { constructor(type, args) { this.type = type; this.detail = args.detail; } }};
  vm.runInNewContext(app.slice(start, end), context);
  return {context, events, selection: context.window.StrategySelection};
}
const first = tab(), second = tab();
const backtest = fs.readFileSync(root + '/strategy-backtest.js', 'utf8');
const publisher = backtest.slice(backtest.indexOf('  function publishMarketSelection('), backtest.indexOf('  function resultFor('));
const local = {dirty: false, displayedRag: {kind: 'archived_rag', model_id: 'aaaaaaaaaaaaaaaa', cost: 'double', label: 'research'}, selection: 'research_best'};
const location = {hash: '#backtest'};
const publish = new Function('page', 'local', 'window', 'location', publisher + ';return publishMarketSelection;')({hidden:false}, local, first.context.window, location);
publish('candidate');
assert.equal(first.selection.read().follow_alias, true);
assert.equal(second.selection.read(), null, 'a second tab must not inherit this choice');
publish('candidate');
assert.equal(first.events.length, 1, 're-rendering the same result does not trigger repeated updates');
const market = fs.readFileSync(root + '/market-page.js', 'utf8');
const request = market.slice(market.indexOf('  function requestParams()'), market.indexOf('  function money('));
function query(hash, mode, tab=first) {
 return new Function('window','route','mode', request + ';return requestParams();')(tab.context.window, () => new URLSearchParams(hash), () => mode);
}
assert.equal(query('industry=A01', 'latest', second).get('selection'), 'production', 'a clean tab must use the daily production ledger');
let params = query('', 'latest');
assert.equal(params.get('selection'), 'research_best');
assert.equal(params.get('model_id'), null, 'an alias-following result must resolve the current alias on every refresh');
assert.equal(params.get('cost'), null);
assert.equal(params.get('account'), null);
location.hash = '#backtest?rag_model=bbbbbbbbbbbbbbbb';
local.displayedRag.model_id = 'bbbbbbbbbbbbbbbb';
publish('baseline');
params = query('', 'latest');
assert.equal(params.get('model_id'), 'bbbbbbbbbbbbbbbb');
assert.equal(params.get('account'), 'baseline');
local.displayedRag = {kind:'configured_rag', model_id:'cccccccccccccccc', run_id:'completed-run', cost:'normal'};
location.hash = '#backtest';
publish('watchlist');
params = query('', 'latest');
assert.equal(params.get('run'), 'completed-run');
assert.equal(params.get('account'), 'watchlist');
params = query('run=older-run&account=full_pool', 'archive');
assert.equal(params.get('run'), 'older-run');
assert.equal(params.get('account'), 'full_pool');
assert.equal(params.get('model_id'), null, 'an explicit history link ignores the latest tab choice');
local.dirty = true;
local.displayedRag.run_id = 'unfinished-run';
publish('candidate');
assert.equal(first.selection.read().run, 'completed-run', 'unexecuted edits must preserve the last successful result');
params = query('selection=production', 'latest');
assert.equal(params.get('selection'), 'production');
assert.equal(params.get('run'), null);
params = query('selection=production&cost=double&account=candidate&fold=x&package_id=old', 'latest');
assert.deepEqual(Object.fromEntries(params), {mode:'latest',selection:'production'});
params = query('run=report-ledger&report_run=close-1&report_account=production&date=2026-12-21', 'archive');
assert.equal(params.get('run'), 'report-ledger');
assert.equal(params.get('close_run'), 'close-1');
assert.equal(params.get('selection'), 'production');
const context = {query:'mode=archive&run=report-ledger&model_id=old&fold=f1',context:{date:'2026-12-21',strategy:{
  source_type:'run',run_id:'report-ledger',close_run:'close-1',package_id:'production-package',account:'baseline',selection:'production',cost:'normal'
}}};
const detail = market.slice(market.indexOf('  function detailParams()'),market.indexOf('  function signed('));
params = new Function('local',detail+';return detailParams();')(context);
assert.deepEqual(Object.fromEntries(params), {mode:'archive',date:'2026-12-21',close_run:'close-1',package_id:'production-package',account:'baseline',selection:'production',cost:'normal'});
"""
    subprocess.run([shutil.which("node"), "-e", script, str(WEB)], check=True)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the frontend contract")
def test_actual_legacy_return_and_rag_cross_page_links():
    script = r"""
const fs = require('fs'), assert = require('assert/strict');
const root = process.argv[1], market = fs.readFileSync(root + '/market-page.js', 'utf8');
const callback = market.slice(market.indexOf('  function industryChanged('), market.indexOf('  const sectorView ='));
const scroller = {scrollTop:0, scrollLeft:0};
const local = {run:'original-run', browseScroll:{run:'original-run',date:'2026-12-07',top:143,left:8}};
const back = new Function('rowsNode','local','sectorView','archiveDetails','requestAnimationFrame','syncLocation', callback + ';return industryChanged;')(
  {querySelector:()=>scroller}, local, {getDate:()=> '2026-12-07',getIndustry:()=>''}, {}, action=>action(), ()=>{});
back('');
assert.equal(scroller.scrollTop,143);
assert.equal(scroller.scrollLeft,8);
const source = market.slice(market.indexOf('  function stockLink('),market.indexOf('  function cell('));
const context = {context:{date:'2026-12-11',strategy:{legacy:false,source_type:'archive',run_id:'research-training-run',model_id:'aaaaaaaaaaaaaaaa',cost:'double',account:'candidate'}}};
const link = new Function('local','location',source + ';return stockLink;')(context,{hash:'#market?mode=archive&model_id=aaaaaaaaaaaaaaaa'});
const stock = fs.readFileSync(root + '/stock-chart.js','utf8');
const refresh = stock.slice(stock.indexOf('  async function refreshPortfolioLinks('),stock.indexOf('  function modelAvailable('));
async function resolve(href) {
 let links;
 const bar={hidden:true,replaceChildren:(...children)=>bar.children=children};
 const open = new Function('local','urlHash','document','validRun','overlayEvidence',refresh + ';return refreshPortfolioLinks;')(
  {portfolioRequest:0},()=>new URLSearchParams(href.split('?')[1]),{createElement:()=>({}),getElementById:()=>bar},value=>/^[a-z0-9][a-z0-9_.-]{0,127}$/i.test(value || ''),(message,value)=>links=value);
 await open();
 assert.equal(bar.hidden,false,'market source links must be visible outside closed settings');
 assert.equal(bar.children[1].href,links[0].href);assert.equal(bar.children[2].href,links[1].href);
 return links;
}
(async()=>{
 let href = link('600000.SH'), params = new URLSearchParams(href.split('?')[1]);
 assert.equal(params.get('market_run'),null,'a model archive run is not a configured replay');
 assert.equal(params.get('market_source_type'),'archive');
 let links = await resolve(href);
 assert.equal(new URLSearchParams(links[1].href.split('?')[1]).get('rag_model'),'aaaaaaaaaaaaaaaa');
 assert.equal(new URLSearchParams(links[1].href.split('?')[1]).get('cost'),'double');
 context.context.strategy.source_type='run'; context.context.strategy.run_id='configured-rag-run';
 href=link('600000.SH'); links=await resolve(href);
 assert.equal(new URLSearchParams(links[1].href.split('?')[1]).get('rag_run'),'configured-rag-run');
 assert.equal(new URLSearchParams(links[1].href.split('?')[1]).get('run'),null);
 assert.equal(links[0].href,'#market?mode=archive&model_id=aaaaaaaaaaaaaaaa');
 Object.assign(context.context.strategy,{close_run:'daily-report',date:'2026-12-07',package_id:'role-package',
   ledger_package_id:'native-package',ledger_model_id:'native-model',account:'baseline'});
 params=new URLSearchParams(link('600000.SH').split('?')[1]);
 assert.equal(params.get('market_run'),'configured-rag-run');
 assert.equal(params.get('market_date'),'2026-12-07');
 assert.equal(params.get('market_account'),'baseline');
 assert.equal(params.get('market_cost'),'double');
 assert.equal(params.get('package_id'),'native-package');
 assert.equal(params.get('market_model'),'native-model');
 delete context.context.strategy.ledger_package_id;
 assert.equal(new URLSearchParams(link('600000.SH').split('?')[1]).has('package_id'),false);
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
    subprocess.run([shutil.which("node"), "-e", script, str(WEB)], check=True, capture_output=True, text=True)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the frontend contract")
def test_pending_account_and_industry_requests_never_show_old_records():
    script = r"""
const fs=require('fs'),assert=require('assert/strict'),market=fs.readFileSync(process.argv[1]+'/market-page.js','utf8');
const nodes=new Map(),$=id=>{if(!nodes.has(id))nodes.set(id,{innerHTML:'OLD baseline rows',textContent:'OLD readout',hidden:false,setAttribute(){},removeAttribute(){},replaceChildren(){this.innerHTML='';}});return nodes.get(id);};
const buttons=[{disabled:false},{disabled:false}];
const local={generation:1,strategyRequest:0,table:'trades',context:{date:'2026-12-11',mode:'latest',market:{revision:'rev',industries:[{industry:'I65',label:'软件'}]}},controller:new AbortController(),industryPayload:{rows:['OLD']}};
let answer;
const api=()=>new Promise(resolve=>answer=resolve),empty=title=>title;
const source=market.slice(market.indexOf('  async function loadStrategy('),market.indexOf('  async function loadCatalog('));
const load=new Function('local','detailParams','$','api','current','empty','arr','page','count',source+';return loadStrategy;')(
 local,()=>new URLSearchParams(),$,api,()=>true,empty,x=>Array.isArray(x)?x:[],{querySelectorAll:()=>buttons,querySelector:()=>({})},String);
(async()=>{
 const pending=load();
 assert.equal($('#market-strategy-rows').innerHTML,'正在读取所选账户');
 assert.equal(buttons.every(b=>b.disabled),true);
 assert.equal($('#market-strategy-downloads').innerHTML,'');
 answer({status:'available',rows:[],columns:[],pagination:{page:1,pages:1,total:0}});await pending;
 const chartSource=market.slice(market.indexOf('  async function loadIndustry('),market.indexOf('  function stockLink('));
 let destroyed=false;
 const events=[];
 const chart=new Function('window','CustomEvent','local','renderIndustries','change','detailParams','$','empty','destroyChart','arr','api','current','renderChart','show',chartSource+';return loadIndustry;')(
 {dispatchEvent:e=>events.push(e)}, class {constructor(name,{detail}) {this.name=name;this.detail=detail;}},
 local,()=>{},()=>{},()=>new URLSearchParams(),$,empty,()=>{destroyed=true;},x=>Array.isArray(x)?x:[],api,()=>true,()=>{},()=>{});
 const waiting=chart('I65');
 assert.equal(events[0].name,'khquant:market-context');
 assert.equal(events[0].detail.date,'2026-12-11'); assert.equal(events[0].detail.industry,'I65');
 assert.equal(destroyed,true);assert.equal(local.industryPayload,null);
 assert.equal($('#market-live-chart').innerHTML,'正在读取行业走势');
 assert.equal($('#market-live-chart-title').textContent,'软件');
 assert.equal($('#market-live-readout').textContent,'');
 answer({revision:'rev',rows:[]});await waiting;
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
    subprocess.run([shutil.which("node"), "-e", script, str(WEB)], check=True, capture_output=True, text=True)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the frontend contract")
def test_unchanged_poll_preserves_inflight_details_and_catalog_rejects_old_page():
    script = r"""
const fs = require('fs'), assert = require('assert/strict');
const market=fs.readFileSync(process.argv[1]+'/market-page.js','utf8');
const showSource=market.slice(market.indexOf('  async function show({ quiet'),market.indexOf('  dateInput.addEventListener(',market.indexOf('  async function show({ quiet')));
const controller=new AbortController();
const local={generation:7,contextRequest:0,controller,contextController:null,busy:false,query:'mode=latest',context:{context_revision:'same'}};
const poll=new Function('local','visible','requestParams','current','api','schedule',showSource+';return show;')(
 local,()=>true,()=>new URLSearchParams('mode=latest'),g=>g===local.generation,async()=>({context_revision:'same'}),()=>{});
(async()=>{
 await poll({quiet:true});
 assert.equal(controller.signal.aborted,false,'an unchanged context must not cancel a slow strategy/industry request');
 assert.equal(local.generation,7);
 const visibility=market.slice(market.indexOf('  document.addEventListener("visibilitychange"'),market.indexOf('\n',market.indexOf('  document.addEventListener("visibilitychange"')));
 let shown=false, listener, resume;
 new Function('document','visible','show','local',visibility)({addEventListener:(name,action)=>listener=action},()=>shown,()=>{resume=poll({quiet:true});},local);
 listener();
 assert.equal(controller.signal.aborted,false,'hiding the window pauses polling without destroying its in-flight detail request');
 shown=true;listener();await resume;
 assert.equal(controller.signal.aborted,false);
 assert.equal(local.generation,7,'restoring the same revision leaves the detail request and generation intact');
 const catalogSource=market.slice(market.indexOf('  async function loadCatalog()'),market.indexOf('  function schedule()'));
 const state={generation:1,catalogRequest:0,catalogPage:1,context:{strategy:{}}}, pending=[], rendered=[];
 const dom=new Map(), $=id=>{if(!dom.has(id))dom.set(id,{});return dom.get(id);};
 const load=new Function('local','current','api','arr','route','options','$','mode','page',catalogSource+';return loadCatalog;')(
  state,()=>true,()=>new Promise(resolve=>pending.push(resolve)),x=>Array.isArray(x)?x:[],()=>new URLSearchParams(),(input,records)=>rendered.push(records),$,()=> 'archive',{querySelector:()=>({})});
 const first=load();state.catalogPage=2;const second=load();
 pending[1]({runs:[{run_id:'new-page-run',end:'2026-12-11'}],pagination:{page:2,pages:3}});await second;
 pending[0]({runs:[{run_id:'old-page-run',end:'2026-12-07'}],pagination:{page:1,pages:3}});await first;
 assert.equal(rendered.length,1);assert.equal(rendered[0][1].id,'new-page-run');assert.equal(state.catalogPage,2);
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
    subprocess.run([shutil.which("node"), "-e", script, str(WEB)], check=True, capture_output=True, text=True)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the frontend contract")
def test_market_daily_tabs_and_error_recovery():
    """Drive the real market IIFE with isolated DOM nodes and read-only API responses."""
    script = r"""
const fs=require('fs'), assert=require('assert/strict'), root=process.argv[1];
const market=fs.readFileSync(root+'/market-page.js','utf8');
const app=fs.readFileSync(root+'/app.js','utf8');
const nodes=new Map(), storage=new Map(), calls=[];
const location={hash:'#market?industry=A01'};
const history={replaceState:(_,unused,hash)=>location.hash=hash};
const sessionStorage={getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)};
function $(id){
 if(!nodes.has(id))nodes.set(id,{dataset:{},value:'',hidden:false,addEventListener(name,cb){this[name]=cb;},
   querySelector:$,querySelectorAll:()=>[],setAttribute(){},removeAttribute(){},closest(){return this;},
   replaceChildren(){},append(){},focus(){},scrollIntoView(){}});
 return nodes.get(id);
}
const document={querySelector:$,createElement:()=>({}),documentElement:{dataset:{}},addEventListener(){}};
const window={addEventListener(name,cb){this[name]=cb;},dispatchEvent(){}};
let failure=0;
const api=async path=>{
 const [url,qs]=path.split('?'), q=Object.fromEntries(new URLSearchParams(qs)), date=q.date||'2026-12-21';
 calls.push({url,q});
 if(failure) { const status=failure;failure=0;throw Object.assign(new Error('offline'),{status}); }
 if(url.endsWith('/context'))return {mode:q.mode,selection:q.selection,date,dates:['2026-12-14','2026-12-18','2026-12-21'],
   context_revision:'revision',market:{date,industry_date:date,industries:[{industry:'A01',label:'Agriculture'}]},
   strategy:{run_id:'ledger',close_run:'daily',account:'baseline',cost:'normal',selection:q.selection,
     date,ledger_end:'2026-12-21',signal_date:date,score_count:123,summary:{positions:0},synced:true,
     historical:date==='2026-12-14',archived_close:date==='2026-12-18',
     plan:date==='2026-12-14'?null:{status:'hold',signal_date:date},backtest_url:'#backtest?rag_run=ledger'}};
 return {rows:[],columns:[],pagination:{page:1,pages:3,total:60}};
};
const last=name=>calls.filter(c=>c.url.endsWith('/'+name)).at(-1).q;
const tick=()=>new Promise(resolve=>setImmediate(resolve));
const click=dataset=>$('#page-market').click({target:{closest:()=>({dataset})}});
const globals={window,document,location,history,sessionStorage,CustomEvent:class{},setTimeout(){},mockApi:api};
const boot=app.slice(0,app.indexOf('document.addEventListener("click"'))+'\napi=mockApi;\n';
new Function(...Object.keys(globals),boot+market)(...Object.values(globals));
(async()=>{
 await tick();
 assert.equal(last('context').selection,'production');
 assert.equal(last('strategy').close_run,'daily');
 assert.equal(last('strategy').run,undefined);
 assert.equal($('#market-portfolio-link').href,'#portfolio?account=production&run=daily');
 click({marketFilter:'industry'});await tick();assert.equal(last('strategy').industry,'A01');
 click({marketPage:'next'});await tick();assert.equal(last('strategy').page,'2');
 for (const table of ['positions','plan','targets','orders','trades','candidates']) {
   click({marketTable:table});await tick();
   const q=last('strategy');
   assert.equal(q.table,table);assert.equal(q.page,'1');
   assert.equal(q.industry,table==='candidates'?'A01':undefined);
 }
 $('#market-day-prev').click();await tick();
 assert.doesNotMatch($('#market-freshness').innerHTML,/2026-12-21/,'do not use ledger_end for historical valuation');
 assert.match($('#market-source').textContent,/历史日报/);
 click({marketJump:'plan'});await tick();assert.equal(last('strategy').table,'plan');
 $('#market-day-prev').click();await tick();
 assert.equal(last('strategy').date,'2026-12-14');
 assert.equal(last('strategy').table,'candidates','no subsequent plan on a replayed historical day');
 $('#market-follow-latest').click();await tick();assert.equal(last('context').date,undefined);
 failure=503;$('#refresh').click();await tick();
 assert.equal($('#page-market').dataset.switchingSource,undefined);
 assert.equal($('#page-market').dataset.marketError,'true');assert.equal($('#market-retry').hidden,false);
 $('#market-retry').click();await tick();assert.equal($('#page-market').dataset.marketError,undefined);
 location.hash='#market';window.StrategySelection.publish({source_type:'run',run:'retired'});
 failure=404;window.hashchange();await tick();
 assert.equal(window.StrategySelection.read(),null);assert.equal(last('context').selection,'production');
 location.hash='#market?mode=archive&run=retired';failure=404;window.hashchange();await tick();
 assert.equal(last('context').run,'retired','never replace an explicitly requested archive');
 assert.equal($('#market-retry').hidden,false);
})().catch(e=>{console.error(e);process.exitCode=1;});
"""
    subprocess.run(["node", "-e", script, str(WEB)], check=True)
