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
const js = fs.readFileSync(process.argv[1]+"/research-v2.js","utf8");
const listeners = {};
const document = {addEventListener: (key, fn) => listeners[key] = fn};
const onHash = [], location = {hash:"#stock-chart"};
const window = {addEventListener:(name,fn)=>{if(name==="hashchange")onHash.push(fn);}};
const refresh = {addEventListener(){}};
function section(id) {
  const panel = {id:"research-v2-"+id, open:false, hidden:false, addEventListener(k,f){this[k]=f;},
    closest(){return this;}, querySelector(){return this.body;}, body:{innerHTML:"",setAttribute(){}}};
  return panel;
}
const panels = ["expert","backtest","market","stock"].map(section);
const stock = panels[3], options = [], pending = [];
document.querySelector = () => refresh;
document.querySelectorAll = () => panels;
const api = (path,opts) => new Promise(resolve=>{ options.push({path,opts});pending.push(resolve); });
const boot = app.slice(app.indexOf("const isoDate ="),app.indexOf("const pageRelease"))
  + app.slice(app.indexOf("const text ="),app.indexOf("window.StrategySelection ="))
  + app.slice(app.indexOf("function empty("),app.indexOf("function renderReplayEnd("))
  + app.slice(app.indexOf("function identityMetric"), app.indexOf('document.addEventListener("click"'));
const factory = new Function("document","window","api","$","location",boot+js);
factory(document,window,api,()=>refresh,location);
const tick = () => new Promise(resolve=>setImmediate(resolve));
(async()=>{
  const setStock = (symbol,date) => listeners["khquant:stock-chart-context"]({detail:{symbol,date}});
  setStock("002436.SZ","2026-05-12");
  assert.equal(options.length,0);
  stock.open = true;
  stock.toggle();
  assert.equal(options[0].path,"/api/expert/research-v2?symbol=002436.SZ&date=2026-05-12");
  setStock("002156.SZ","2026-05-13");
  const active = {status:"ready",stock:{stock:"002156.SZ",score:0,selected:false,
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
  stock.submit({preventDefault(){},target:{querySelector:()=>({value:"2025-12-18"})}});
  assert(options[7].path.endsWith("symbol=002436.SZ&date=2025-12-18"));
  pending[7]({status:"ready",stock:{stock:"002436.SZ",date:"2025-12-19",score:.9228}});
  await tick();
  assert(stock.body.innerHTML.includes("重试") && !stock.body.innerHTML.includes("0.9228"));
  location.hash="#stock-chart?symbol=002156.SZ&research_v2=1&research_run=original";
  bt.hidden=expert.hidden=market.hidden=true;
  onHash.forEach(fn=>fn());
  setStock("002156.SZ","2026-05-13");
  pending[8]({...active,run_id:"later"}); await tick();
  assert(stock.body.innerHTML.includes("研究版本已变化") && !stock.body.innerHTML.includes("002156.SZ"));
  stock.click({target:{closest:selector=>selector==="[data-rv-latest]"}});
  pending[9]({...active,run_id:"later"}); await tick();
  assert(stock.body.innerHTML.includes("002156.SZ") && stock.body.innerHTML.includes("later"));
  assert(options.every(x=>!x.opts?.method || x.opts.method==="GET"));
})().catch(error=>{console.error(error);process.exitCode=1});
"""
    subprocess.run(["node", "-e", script, str(WEB)], check=True)
