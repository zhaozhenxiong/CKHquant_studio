"""Market, close report and replay links must refer to the same immutable ledger."""

from pathlib import Path
import shutil
import subprocess

import pytest


WEB = Path(__file__).parents[1] / "research_workbench" / "web"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Requires Node")


def check_script(script):
    subprocess.run(["node", "-e", r"""
const fs = require("fs"), assert = require("assert/strict");
function section(file, start, end) {
  const js = fs.readFileSync(process.argv[1] + "/" + file + ".js", "utf8");
  const i = js.indexOf("  " + start), j = js.indexOf("  " + end, i);
  assert(i >= 0 && j > i, start);
  return js.slice(i, j);
}
const backtest = (start, end) => section("strategy-backtest", start, end);
const pack = "a".repeat(64), model = "b".repeat(16);
const run = "20261221-120000-123456-20261221-close-ledger-abcdef0";
const date = "2026-12-21", settings = {model_id:model, package_id:pack,cost:"double",start:date,end:date};
const result = {...settings, kind:"configured_rag",run_id:run,settings, metrics:{baseline:{},candidate:{}},
  performance:{series:["candidate","baseline"].map(id=>({id,points:[{date,nav:1}]}))}};
const route = new URLSearchParams({rag_run:run,date,package_id:pack,cost:"double",account:"baseline"});
const arr = value => Array.isArray(value) ? value : [];
(async () => {
""" + script + """
})().catch(error=>{console.error(error);process.exitCode=1});
""", str(WEB)], check=True)


def test_close_ledger_without_queue_job_and_manual_job_are_distinct():
    check_script(r"""
let report = result, calls = [], job = null, status = 404;
const api = async url=>{
  calls.push(url);
  if(url.includes("/jobs/")){
    if(job) return job;
    throw Object.assign(new Error("missing"), {status, code:"unknown_job"});
  }
  return report;
};
const read = new Function("api","runKey","archiveModelKey","modelVersionKey",
  backtest("async function readRagJob(", "async function openRagResult(") + "return readRagJob;")(
  api,/^[a-z0-9.-]+$/,/^[a-f0-9]{16}$/,/^[a-f0-9]{64}$/);
assert.equal((await read(run)).report, report);
assert.deepEqual(calls, ["/api/expert/backtest-runs/"+run]);
report = {...result,run_id:"old"};
assert.equal((await read("old")).report,report);
status=500;
await assert.rejects(read("old"),/missing/);
job={kind:"rag-replay",run_id:"manual",model_id:model,status:"running",settings};
assert.equal((await read("manual")).job, job);
for(const change of [{run_id:"other"},{model_id:"b"},{kind:"archived_rag"},{cost:"normal"},
                     {package_id:"c".repeat(64)},{settings:{...settings,model_id:"a".repeat(16)}}]){
  report={...result,...change};
  await assert.rejects(read(run));
}
""")


def test_linked_ledger_filters_survive_render_and_invalid_focus_is_rejected():
    check_script(r"""
const focus = new Function("backtestRoute","arr","isoDay",
  backtest("function replayAccounts(", "function ledgerDownload(") +
  backtest("function ragFocus(", "function renderProductionArchive(") +
  "return ragFocus;")(()=>route, arr,/^\d{4}-\d{2}-\d{2}$/);
const source = {start:date,end:date,focus:focus(result,true)};
assert.equal(source.focus.account,"baseline");
assert.equal(source.focus.date,date);
for(const [key,value] of [["date","2026-12-20"],["date","bad"],["cost","normal"],
                           ["account","watchlist"],["account","benchmark"]]){
  const saved = route.get(key);
  route.set(key,value);
  assert.throws(()=>focus(result,true));
  route.set(key,saved);
  route.append(key,saved);
  assert.throws(()=>focus(result,true));
  route.set(key,saved);
}
const select = {replaceChildren(){}}, field = {};
const ctx = {ledger:{removeAttribute(){}}, ledgerView:{}, ledgerRows:{removeAttribute(){}},
  ledgerField:key=>key==="account"?select:field,ledgerForm:{reset(){}},names:{},option:x=>x,
  setLedgerTable:table=>{assert.equal(table,"daily");assert.equal(select.value,"baseline");assert.equal(field.value,date)}};
const show = new Function(...Object.keys(ctx),
  backtest("function replayAccounts(", "function ledgerDownload(") +
  backtest("function showLedger(", "ledgerForm.addEventListener(") + "return showLedger;")(...Object.values(ctx));
show(source,result.metrics);
""")


def test_rendering_default_does_not_overwrite_explicit_successful_selection():
    check_script(r"""
const local={displayedRag:result,selection:"production"}, location={hash:"#backtest"};
let saved=null;
const win={StrategySelection:{publish:value=>saved=value,read:()=>saved}};
const publish=new Function("page","local","window","location",
  backtest("function publishMarketSelection(","function resultFor(")+"return publishMarketSelection;")(
  {},local,win,location);
publish("candidate",true);
assert.equal(saved.follow_alias,true);
location.hash="#backtest?"+route;
publish("baseline",true);
assert.equal(saved.follow_alias,true,"opening the daily ledger must not pin future markets");
location.hash="#backtest?rag_run=manual";
local.displayedRag={...result,run_id:"manual"};
publish("baseline",true);
assert.equal(saved.account,"baseline");
assert.equal(saved.follow_alias,false);
const fixed=saved;
location.hash="#backtest";
delete local.displayedRag;
local.report={source:{}};
local.portfolioRun="legacy";
publish("full_pool",true);
assert.equal(saved,fixed);
saved=null;
publish("full_pool",true);
assert.equal(saved.follow_alias,true);
""")


def test_stock_to_ledger_preserves_origin_cost_date_and_account():
    check_script(r"""
const origin={report_run:"daily",report_account:"production",report_page:"daily",report_date:date};
const query=new URLSearchParams({...origin,market_return:"#market?industry=A01",market_run:run,
  market_source_type:"run", market_account:"baseline",market_date:date, market_cost:"double",
  cost:"normal",package_id:pack});
let links;
const getLinks = new Function("local","urlHash","document","validRun","overlayEvidence",
  section("stock-chart","async function refreshPortfolioLinks(","function modelAvailable(")+
  "return refreshPortfolioLinks;")({portfolioRequest:0},()=>query,{getElementById(){},createElement(){return {}}},
  x=>x===run, (_,items)=>links=items);
await getLinks();
const linked=new URLSearchParams(links[1].href.split("?")[1]);
for(const [key,value] of Object.entries({...origin,...Object.fromEntries(route)})){
  assert.equal(linked.get(key),value,key);
}
query.delete("market_source_type");
query.delete("market_run");
query.set("backtest_run",run);
query.set("market_account","watchlist");
await getLinks();
const legacy=new URLSearchParams(links[1].href.split("?")[1]);
assert.equal(legacy.get("run"),run);
assert.equal(legacy.get("account"),"watchlist");
assert.equal(legacy.get("date"),date);
assert.equal(legacy.get("cost"),"double");
assert.equal(legacy.get("rag_run"),null);
""")


def test_native_expert_account_link_validation_and_legacy_full_pool():
    check_script(r"""
const location={hash:"#backtest?run=prev&account=watchlist&cost=double&date="+date};
const local={report:{source:{cost:"double"},accounts:{full_pool:{},watchlist:{}},actual_window:{dates:[date]}}};
const focus=new Function("location","local","arr",backtest("function locationContext(","function replaceRun(")
  +"return locationContext;")(location,local,arr);
assert.equal(focus().account,"watchlist");
assert.equal(focus().date,date);
delete local.report.accounts;
assert.throws(()=>focus());
location.hash=location.hash.replace("watchlist","full_pool");
assert.equal(focus().account,"full_pool");
location.hash=location.hash.replace("double","normal");
assert.throws(()=>focus());
""")


def test_latest_daily_nav_follows_the_alias_but_archived_daily_binds_the_exact_ledger():
    check_script(r"""
const market={}, expert={}, local={account:"production",prefs:{account:"production"},run:"",
  data:{report:{run_id:"daily-run",date,accounts:{production:{status:"ready",ledger_run_id:run,arm:"baseline",cost:"double"}}}}};
const ctx={local,pages:{daily:"day"},route:()=>"daily", reportPage:()=>true,location:{hash:"#daily"},
  arr: value => value || [], reportHash: page => "#"+page,
  $:()=>({}),document:{querySelector:s=>s.includes("market")?market:expert}};
const sync=new Function(...Object.keys(ctx),section("daily","function destination(","function message(")
  +"return syncLinks;")(...Object.values(ctx));
sync();
assert.equal(expert.href,"#expert");
assert.equal(market.href,"#market?mode=latest&selection=production");
local.run="daily-run";
sync();
assert.equal(market.href,"#market?mode=latest&selection=production");
local.data.history=[{run_id:"daily-run"}];
sync();
const link=new URLSearchParams(market.href.split("?")[1]);
for(const [key,value] of Object.entries({date,run,selection:"production",account:"baseline",cost:"double",
  report_run:"daily-run",report_page:"daily",report_account:"production",report_date:date})){
  assert.equal(link.get(key),value,key);
}
""")
