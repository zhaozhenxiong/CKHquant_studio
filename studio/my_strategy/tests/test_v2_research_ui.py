"""Smoke test the browser's read-only strategy research panels and request binding."""

from pathlib import Path
import shutil
import subprocess

import pytest


WEB = Path(__file__).parents[1] / "research_workbench" / "web"


def test_research_panels_are_opt_in_and_scoped_to_existing_pages():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert '<link rel="stylesheet" href="/research-v2.css">' in html
    assert html.index('src="/app.js"') < html.index('src="/research-v2.js"') < html.index('src="/stock-chart.js"')
    for key in ("expert", "backtest", "market", "stock"):
        panel = f'<details class="panel research-v2" id="research-v2-{key}">'
        assert html.count(panel) == 1
        page = "stock-chart" if key == "stock" else key
        assert html.split(panel)[0].rsplit('<section id="page-', 1)[1].startswith(page + '"')


@pytest.mark.skipif(shutil.which("node") is None, reason="frontend tests require node")
def test_research_panel_rendering_and_async_stock_changes():
    script = r"""
const fs = require("fs"), assert = require("assert/strict");
const app = fs.readFileSync(process.argv[1]+"/app.js","utf8");
const js = fs.readFileSync(process.argv[1]+"/score-context.js","utf8")
  + "\nconst ScoreContext=window.ScoreContext;\n"+fs.readFileSync(process.argv[1]+"/research-v2.js","utf8");
const listeners = {}, dispatched = [];
const document = {addEventListener: (key, fn) => listeners[key] = fn, dispatchEvent: (event) => dispatched.push(event)};
const onHash = [], location = {hash:"#stock-chart"};
const window = {addEventListener:(name,fn)=>{if(name==="hashchange")onHash.push(fn);else listeners[name]=fn;}};
const refresh = {addEventListener(){}};
function section(id) {
  const panel = {id:"research-v2-"+id, open:false, hidden:false, addEventListener(k,f){this[k]=f;},
    closest(){return this;}, querySelector(){return this.body;}, body:{innerHTML:"",setAttribute(){},querySelector(){return null;}}};
  return panel;
}
const panels = ["expert","backtest","market","stock"].map(section);
const stock = panels[3], options = [], pending = [];
document.querySelector = () => refresh;
document.querySelectorAll = () => panels;
const accounts = [];
let account = {status:"unavailable", message:"无已发布报告"};
const api = (path,opts) => {
  if(path.startsWith("/api/expert/account-scores?")) {
    accounts.push({path,opts});
    return Promise.resolve(account);
  }
  return new Promise(resolve=>{ options.push({path,opts});pending.push(resolve); });
};
const boot = app.slice(app.indexOf("const isoDate ="),app.indexOf("const pageRelease"))
  + app.slice(app.indexOf("const text ="),app.indexOf("window.StrategySelection ="))
  + app.slice(app.indexOf("function empty("),app.indexOf("function renderReplayEnd("))
  + app.slice(app.indexOf("function identityMetric"), app.indexOf('document.addEventListener("click"'));
const factory = new Function("document","window","api","$","location","CustomEvent",boot+js);
factory(document,window,api,()=>refresh,location,class {constructor(type, options){this.type=type;this.detail=options.detail;}});
const tick = () => new Promise(resolve=>setImmediate(resolve));
(async()=>{
  const setStock = (symbol,date,extra={}) => listeners["khquant:stock-chart-context"]({
    detail:{symbol,date,start:"2026-05-01",end:date,...extra}});
  setStock("002436.SZ","2026-05-12");
  assert.equal(options.length,0);
  stock.open = true;
  stock.toggle();
  assert.equal(options[0].path,"/api/expert/research-v2?symbol=002436.SZ&start=2026-05-01&date=2026-05-12&source=v2");
  setStock("002156.SZ","2026-05-13");
  assert.equal(accounts[0].path,"/api/expert/account-scores?symbol=002436.SZ&start=2026-05-01&date=2026-05-12");
  assert.equal(accounts[0].opts.signal, options[0].opts.signal);
  assert(accounts[0].opts.signal.aborted);
  const active = {status:"ready",source:"v2",stock:{stock:"002156.SZ",score:0,selected:false,
    date:"2026-05-13",reason:"<img src=x>",history:[],cases:[],structure:[]}};
  pending[1](active); await tick();
  pending[0]({...active,stock:{...active.stock,stock:"002436.SZ",date:"2026-05-12"}}); await tick();
  assert(!stock.body.innerHTML.includes("002436.SZ"));
  assert(stock.body.innerHTML.includes("002156.SZ"),stock.body.innerHTML);
  assert(!stock.body.innerHTML.includes("<img"));
  assert(!stock.body.innerHTML.includes("NaN"));
  setStock("002436.SZ","2026-05-12");
  pending[2](active); await tick();
  assert(!stock.body.innerHTML.includes("002156.SZ"));
  assert(stock.body.innerHTML.includes("重试"));
  const bt=panels[1];
  bt.open=true;bt.toggle();
  assert.equal(options[3].path,"/api/expert/research-v2");
  pending[3]({status:"ready",start:"2025-03-03",end:"2026-05-13",run_id:"verified-run",
    experiments:[{name:"固定 0%",cost:"double",mode:"fixed_0",net_return:0.01,curve:[{date:"2026-05-11",nav:1},{date:"2026-05-12",nav:1.01}],monthly:[]},
      {name:"置信度",cost:"double",mode:"confidence",net_return:0.02,curve:[],monthly:[{month:"2026-05",net_return:0.02}]}],
    stability:{start:"2026-03-02",end:"2026-12-11",period:2,
      rows:[{label:"测试偏移",cost:"double",offset:0,net_return:0.04,baseline_return:0.03},
        {label:"另一偏移",cost:"double",offset:1,net_return:-0.1,baseline_return:0.04},
        {label:"常规对照",cost:"normal",offset:1,net_return:0.9}]}});
  await tick();
  const html=bt.body.innerHTML;
  assert(html.includes("2026-05-13") && html.includes("2026-12-11"),html);
  assert(html.includes("测试偏移") && !html.includes("常规对照"));
  assert(html.includes("-3.00%") && html.includes("50.00%"));
  assert(html.includes("置信度") && html.includes("固定 0%"));
  assert(html.includes("verified-run") && html.includes("个百分点"));
  assert(!html.includes("NaN"));
  bt.body.querySelector = () => null;
  bt.change({target:{dataset:{rv:"offsetCost"},value:"normal"}});
  assert(!bt.body.innerHTML.includes("测试偏移") && bt.body.innerHTML.includes("常规对照"));
  assert(bt.body.innerHTML.includes("尚未齐全"));
  const market = panels[2];
  market.open=true;market.toggle();
  assert.equal(options.length,4);
  const setMarket = detail => listeners["khquant:market-context"]({detail});
  setMarket({date:"2026-05-13"});
  assert.equal(options[4].path,"/api/expert/research-v2?market_date=2026-05-13");
  pending[4]({status:"ready",run_id:"original",market:{date:"2026-05-13",top:[{stock:"002156.SZ",score:.8,rank:1}]}});
  await tick();
  assert(market.body.innerHTML.includes("symbol=002156.SZ&amp;end=2026-05-13&amp;research_v2=1&amp;research_run=original"));
  const expert = panels[0];
  expert.open=true;expert.toggle();
  pending[5]({status:"ready",health:[{name:"KNN",rank_ic:.023,quintiles:[null,.1,.2,.3,.4]}]});
  await tick();
  assert(expert.body.innerHTML.includes("0.0230") && expert.body.innerHTML.includes("40.00%"));
  expert.toggle();
  pending[6]({status:"unavailable",message:"工作台已更新，请重新载入页面。"});
  await tick();
  assert(expert.body.innerHTML.includes("data-rv-reload"));
  const manual = (start,date) => stock.submit({preventDefault(){},target:{querySelector:selector=>({
    value:selector.includes("start") ? start : date, setCustomValidity(error){this.error=error;},reportValidity(){return !this.error;}})}});
  manual("2025-12-20","2025-12-18");
  assert.equal(options.length,7);
  manual("2025-12-05","2025-12-18");
  assert(options[7].path.endsWith("symbol=002436.SZ&start=2025-12-05&date=2025-12-18&source=v2"));
  pending[7]({status:"ready",source:"v2",stock:{stock:"002436.SZ",date:"2025-12-19",score:.9228}});
  await tick();
  assert(stock.body.innerHTML.includes("重试") && !stock.body.innerHTML.includes("0.9228"));
  location.hash="#stock-chart?symbol=002156.SZ&research_v2=1&research_run=original";
  bt.hidden=expert.hidden=market.hidden=true;
  onHash.forEach(fn=>fn());
  setStock("002156.SZ","2026-05-13");
  assert(options[8].path.endsWith("&source=v2"));
  pending[8]({...active,source:"v2",run_id:"later"}); await tick();
  assert(stock.body.innerHTML.includes("研究版本已变化") && !stock.body.innerHTML.includes("002156.SZ"));
  stock.click({target:{closest:selector=>selector==="[data-rv-latest]"}});
  pending[9]({...active,source:"v2",run_id:"later"}); await tick();
  assert(stock.body.innerHTML.includes("002156.SZ") && stock.body.innerHTML.includes("later"));
  location.hash="#stock-chart?symbol=002436.SZ";
  onHash.forEach(fn=>fn());
  setStock("002436.SZ","2026-12-11",{start:"2026-09-11"});
  const participated = {trend_status:"active",trend:0,trend_weight:.4,trend_contribution:0};
  const excluded = {trend_status:"excluded",trend:null,trend_weight:0,trend_contribution:0,
    trend_reason:"未通过 SuperTrend 上行筛选。"};
  const interval = {source:"v2",status:"ready",run_id:"run-a",
    coverage:{expected:3, available:2, missing:["2026-12-10"], reason:"缺少 1 天",
      trend:{available:1,expected:3,excluded:1,unknown:0,last:"2026-12-09"},
      start:"2026-09-11",end:"2026-12-11",first:"2026-12-09",last:"2026-12-11",source_end:"2026-12-11",market_end:"2026-12-11"},
    stock:{...excluded,stock:"002436.SZ",date:"2026-12-11",score:.3912,rank:312,knn_contribution:.1234,
      history:[{...participated,date:"2026-12-09",score:.4222,close:19.5,knn_rank:.12,rank:212},
        {date:"2026-12-10",score:null,close:18.8,missing_reason:"停牌",trend_status:"missing"},
        {...excluded,date:"2026-12-11",score:.3912,close:18.4,knn_rank:.23,rank:312}]}};
  pending[10](interval); await tick();
  assert(stock.body.innerHTML.includes("V2 市场状态融合"));
  assert(!stock.body.innerHTML.includes('data-rv="source"') && !stock.body.innerHTML.includes("score-compare"));
  assert(stock.body.innerHTML.includes("V2 研究评分覆盖 2 / 3 日") && stock.body.innerHTML.includes("缺少 1 天"));
  assert(stock.body.innerHTML.includes("趋势参与 1 / 3 日"));
  assert(stock.body.innerHTML.includes("未通过 SuperTrend 上行筛选"));
  assert(stock.body.innerHTML.includes('data-score-day="2026-12-09"'));
  for(const status of ["active","missing","excluded"])
    assert(stock.body.innerHTML.includes('data-trend="'+status+'"'));
  assert(stock.body.innerHTML.includes("0.1234") && stock.body.innerHTML.includes('data-rv-line="knn_rank"'));
  assert(stock.body.innerHTML.includes("M3.00,6.00l0,0M597.00,122.00l0,0")); // missing score breaks the line
  const change = (rv,props) => stock.change({target:{dataset:{rv},...props}});
  const click = (selector, el) => stock.click({target:{closest:key=>key===selector?el:null}});
  click("[data-rv-line]", {dataset:{rvLine:"close"}});
  assert(stock.body.innerHTML.includes("rv-secondary") && stock.body.innerHTML.includes("18.40"));
  change("focus", {valueAsNumber:0});
  assert.equal(dispatched.at(-1).type,"khquant:score-day");
  assert.equal(dispatched.at(-1).detail.date,"2026-12-09");
  assert(options[11].path.endsWith("date=2026-12-11&source=v2&focus=2026-12-09"));
  pending[11]({...interval,stock:{...interval.stock,...participated,date:"2026-12-09",score:.4222}}); await tick();
  assert(stock.body.innerHTML.includes("2026-12-11") && stock.body.innerHTML.includes("0.4222"));
  assert(stock.body.innerHTML.includes("趋势分 0.0000") && stock.body.innerHTML.includes("权重 40.00%"));
  listeners["khquant:stock-day"]({detail:{symbol:"002436.SZ",date:"2026-12-10"}});
  assert(options[12].path.endsWith("focus=2026-12-10"));
  pending[12]({...interval,stock:{...interval.stock,date:"2026-12-10",score:null,reason:"缺失日期"}}); await tick();
  assert(stock.body.innerHTML.includes("缺失日期") && !stock.body.innerHTML.includes("0.1234"));
  change("follow",{checked:false});
  manual("2026-01-05","2026-02-03");
  assert(options[13].path.includes("start=2026-01-05&date=2026-02-03"));
  setStock("002436.SZ","2026-12-11",{start:"2026-09-01"});
  assert(options[13].opts.signal.aborted && options[14].path.includes("start=2026-01-05&date=2026-02-03"));
  change("follow",{checked:true});
  assert(options[15].path.includes("start=2026-09-01&date=2026-12-11"));
  change("source",{value:"candidate"});
  assert.equal(options.length,16);
  manual("2026-09-11","2026-12-11");
  pending[16]({...interval,source:"candidate"}); await tick();
  assert(stock.body.innerHTML.includes("重试") && !stock.body.innerHTML.includes("0.3912"));
  const priorCount=accounts.length;
  setStock("002436.SZ","2026-12-11",{replay:{replay:"linked",account:"full_pool",cost:"double"}});
  assert.equal(accounts.length,priorCount);
  assert(options[17].path.endsWith("source=v2"));
  pending[17]({...interval,source:"replay",run_id:"other"}); await tick();
  assert(stock.body.innerHTML.includes("重试"));
  setStock("002436.SZ","2026-12-11",{replay:{replay:"arch",fold:"oos_2",cost:"normal"},
    arms:[{id:"fixed",label:"固定"},{id:"tuned",label:"调优"}]});
  assert(options[18].path.endsWith("source=v2") && !stock.body.innerHTML.includes('data-rv="arm"'));
  change("arm",{value:"tuned"});
  assert.equal(options.length,19);
  location.hash="#stock-chart?symbol=002436.SZ&report_run=daily&score_metric=rank";
  account={status:"ready",report_run:"daily",report_account:"production",report_date:"2026-12-11",
    symbol:"002436.SZ", model_id:"published", ledger_run_id:"ledger",package_id:"package",label:"当前策略",history:[
      {date:"2026-12-09",score:.6234,rank:200,eligible:3900},
      {date:"2026-12-11",score:.9281,rank:23,eligible:3900,holding_shares:0,rebalance_target:false}]};
  setStock("002436.SZ","2026-12-11",{report:{run:"daily",account:"production",date:"2026-12-11"}});
  assert(accounts.at(-1).path.endsWith("report_run=daily&report_account=production&report_date=2026-12-11"));
  assert(options[19].path.endsWith("source=v2") && stock.body.innerHTML.includes('max="2026-12-11"'));
  const scores = {...interval,source:"v2",coverage:{...interval.coverage,start:"2026-05-01"}};
  pending[19](scores); await tick();
  assert(stock.body.innerHTML.includes('data-series="account_rank"') && stock.body.innerHTML.includes("rv-secondary"));
  assert(stock.body.innerHTML.includes('data-series="account_score"') && !stock.body.innerHTML.includes('data-series="score"'));
  assert(stock.body.innerHTML.includes('0.9281') && stock.body.innerHTML.includes('0.3912'));
  assert(stock.body.innerHTML.includes('未持有') && stock.body.innerHTML.includes('无调仓目标'));
  const publication = base_run_id => listeners["khquant:stock-score"]({
    detail:{base_run_id, model_id:"model", status:"completed", date:"2026-12-11"}});
  publication("version-a");
  assert.equal(options.length,21); // V2 updates also reach stocks opened from a report.
  publication("version-b");
  assert(options[20].opts.signal.aborted);
  assert.equal(options[20].path,options[21].path);
  pending[21]({...scores,run_id:"version-b"}); await tick();
  pending[20]({...scores,run_id:"version-a"}); await tick();
  assert(stock.body.innerHTML.includes("version-b") && !stock.body.innerHTML.includes("version-a"));
  stock.open=false;
  publication("version-c");
  assert.equal(options.length,22);
  market.hidden=false;
  setMarket({date:"2026-12-18",industry:"A01"});
  setMarket({date:"2026-12-21",industry:"A01"});
  assert(options[22].opts.signal.aborted);
  assert.equal(options[23].path,"/api/expert/research-v2?market_date=2026-12-21&industry=A01");
  const daily = {status:"ready",run_id:"same",extension_run_id:"f",tail_run_id:"t",source_end:"2026-12-21",
    market:{date:"2026-12-21",segment:"tail",industry:"A01",industry_name:"农业",
      industry_top:[{stock:"600598.SH",rank:498,industry_rank:1,name:"北大荒",score:.68,rank_change:1393}],
      top:[{stock:"002436.SZ",rank:1,score:.8}]}};
  pending[23](daily);await tick();
  pending[22]({...daily,market:{date:"2026-12-18"}});await tick();
  assert(market.body.innerHTML.includes("002436.SZ") && market.body.innerHTML.includes("research_tail=t"),market.body.innerHTML);
  assert(!market.body.innerHTML.includes("2026-12-18"));
  market.click({target:{closest:key=>key==="[data-rv-scope]"?{dataset:{rvScope:"industry"}}:null}});
  assert(market.body.innerHTML.includes("北大荒") && !market.body.innerHTML.includes("002436.SZ"));
  setMarket({date:"2026-12-22",industry:"A01"});
  pending[24](daily);await tick();
  assert(market.body.innerHTML.includes("不符") && !market.body.innerHTML.includes("002436.SZ"));
  setMarket(null);
  assert(market.body.innerHTML.includes("等待市场交易日"));
  stock.open=true;
  account={status:"unavailable",message:"尚无日报"};
  window.RoundWinner.enabled=window.RoundWinner.samePackage=true;
  window.RoundWinner.title="研究最优";
  location.hash="#stock-chart?symbol=002436.SZ&research_v2=1&research_run=same&research_extension=f&research_tail=t";
  setStock("002436.SZ","2026-12-11",{start:"2026-09-11"});
  pending[25]({...interval,run_id:"same",extension_run_id:"f",tail_run_id:"new"});await tick();
  assert(stock.body.innerHTML.includes("研究版本已变化"));
  stock.click({target:{closest:selector=>selector==="[data-rv-latest]"}});
  pending[26]({...interval,run_id:"same",extension_run_id:"f",tail_run_id:"new"});await tick();
  assert(stock.body.innerHTML.includes("V2 市场状态融合") && !stock.body.innerHTML.includes('value="candidate"'));
  location.hash="#stock-chart?symbol=002436.SZ&study=repair";
  setStock("002436.SZ","2026-12-11",{start:"2026-09-11"});
  assert(options[27].path.endsWith("source=v2"));
  pending[27]({...interval,source:"production"}); await tick();
  assert(stock.body.innerHTML.includes("重试") && !stock.body.innerHTML.includes("0.3912"));
  click("[data-rv-retry]",{});
  const unknown={date:"2026-12-11",trend_status:"unknown",trend_reason:"待核验 <img>",score:.5,trend_components:{}};
  pending[28]({...interval,coverage:{...interval.coverage,expected:1,available:1,missing:[],reason:"",
    trend:{expected:1,available:0,excluded:0,unknown:1,last:null}},
    stock:{...unknown,stock:"002436.SZ",history:[unknown]}}); await tick();
  assert(stock.body.innerHTML.includes("趋势参与 0 / 1 日") && stock.body.innerHTML.includes("区间内无趋势分"));
  assert(stock.body.innerHTML.includes("待核验 &lt;img&gt;") && !stock.body.innerHTML.includes("上行筛选"));
  assert(!stock.body.innerHTML.includes("趋势专家内部"));
  manual("2026-12-09","2026-12-11");
  const point={...participated,date:"2026-12-11",score:.7,knn_rank:.98,trend:.368,trend_contribution:.1472,
    trend_reason:"通过上行筛选。",trend_knn_rank:.4,trend_multimodal_rank:.3};
  pending[29]({...interval,coverage:{...interval.coverage,start:"2026-12-09",available:3,missing:[],reason:"",
    trend:{expected:3,available:2,excluded:1,unknown:0,last:"2026-12-11"}},
    stock:{...point,stock:"002436.SZ",trend_components:{knn_rank:.4,multimodal_rank:.3,tied:1778,pool:1830,
      knn_method:"conditional_fallback",knn_weight:.68,multimodal_weight:.32,knn_tie_share:1778/1830},
      history:[interval.stock.history[0],{...excluded,date:"2026-12-10",score:.5},point]}});
  await tick();
  assert(stock.body.innerHTML.includes("趋势专家内部"));
  assert(stock.body.innerHTML.includes("归档回退值 0.4000 × 68%") && stock.body.innerHTML.includes("多模态 0.3000 × 32%"));
  assert(stock.body.innerHTML.includes("KNN 同分 1,778 / 1,830 只") && stock.body.innerHTML.includes("条件分位回退"));
  assert(stock.body.innerHTML.includes("97.16%") && !stock.body.innerHTML.includes('data-rv-line="trend_knn_rank"'));
  click("[data-rv-line]",{dataset:{rvLine:"trend"}});
  assert(stock.body.innerHTML.includes("M3.00,122.00l0,0M597.00,61.02l0,0"));
  manual("2026-12-11","2026-12-11");
  pending[30]({...interval,coverage:{...interval.coverage,start:"2026-12-11",expected:1,available:1,missing:[],
    trend:{expected:1,available:1,excluded:0,unknown:0,last:"2026-12-11"}},
    stock:{...point,stock:"002436.SZ",trend:.3,trend_components:{knn_rank:.4,multimodal_rank:.3,
      knn_weight:0,multimodal_weight:1,reason:"knn_degraded",knn_method:"neighbor",knn_neighbor_count:24,
      knn_mean_distance:.2345,knn_sample_count:24000},history:[point]}});
  await tick();
  assert(stock.body.innerHTML.includes("KNN 0.4000 × 0%") && stock.body.innerHTML.includes("多模态 0.3000 × 100%"));
  assert(stock.body.innerHTML.includes("KNN 已停用") && stock.body.innerHTML.includes("24 个近邻"));
  assert(stock.body.innerHTML.includes("0.2345") && !stock.body.innerHTML.includes("68%"));
  assert(!stock.body.innerHTML.includes("NaN"));
  location.hash="#stock-chart?symbol=002436.SZ&report_run=stable";
  const pinned={run:"stable",date:"2026-12-11",account:"production"};
  const pinnedStock=()=>setStock("002436.SZ","2026-12-11",{report:pinned,start:"2026-09-11"});
  const ledger={status:"ready",symbol:"002436.SZ",report_run:"stable",report_account:"production",
    report_date:"2026-12-11",model_id:"published",ledger_run_id:"ledger",package_id:"package",history:[
      {date:"2026-12-09",score:0,rank:300},{date:"2026-12-10",score:null,rank:null},
      {date:"2026-12-11",score:.9754,rank:2,holding_shares:0,rebalance_target:false}]};
  account={...ledger,report_run:"other"};
  pinnedStock();
  pending[31](interval); await tick();
  assert(stock.body.innerHTML.includes("版本不符") && !stock.body.innerHTML.includes("0.9754"));
  assert(stock.body.innerHTML.includes("0.3912") && !stock.body.innerHTML.includes('data-series="account_score"'));
  account=ledger;
  pinnedStock();
  pending[32]({status:"unavailable",message:"等待 V2 评分"}); await tick();
  assert(stock.body.innerHTML.includes("等待 V2 评分") && stock.body.innerHTML.includes("0.9754"));
  assert(stock.body.innerHTML.includes('data-series="account_score"') && !stock.body.innerHTML.includes('data-series="score"'));
  assert(stock.body.innerHTML.includes("M3.00,122.00l0,0M597.00,6.00l0,0"));
  account={...ledger,model_id:"changed"};
  change("focus", {valueAsNumber:0});
  pending[33]({status:"unavailable"});await tick();
  assert(stock.body.innerHTML.includes("收盘报告版本已变化") && !stock.body.innerHTML.includes("0.9754"));
  const reads = accounts.length;
  location.hash="#stock-chart?symbol=002436.SZ&end=2026-12-11&intent_id=unbound";
  setStock("002436.SZ","2026-12-11",{start:"2026-12-09"});
  pending[34](interval); await tick();
  assert.equal(accounts.length,reads);
  assert(stock.body.innerHTML.includes("未绑定同日收盘报告") && !stock.body.innerHTML.includes("0.9754"));
  assert(options.every(x=>!x.opts?.method || x.opts.method==="GET"));
  for (const {path} of options.filter(x=>x.path.includes("?symbol="))) {
    const q=new URLSearchParams(path.split("?")[1]);
    assert.equal(q.get("source"),"v2");
    assert([...q.keys()].every(k=>["symbol","start","date","source","focus"].includes(k)));
  }
})().catch(error=>{console.error(error);process.exitCode=1});
"""
    subprocess.run(["node", "-e", script, str(WEB)], check=True)
