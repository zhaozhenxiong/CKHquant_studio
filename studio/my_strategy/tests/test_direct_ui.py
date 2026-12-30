"""Single-account UI contracts, exercised against the shipped JavaScript."""

from pathlib import Path
import shutil
import subprocess

import pytest


WEB = Path(__file__).parents[1] / "research_workbench" / "web"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the frontend contract")


def run_node(test: str) -> None:
    script = r"""
const fs = require("fs"), assert = require("node:assert/strict");
function slice(name, start, end) {
  const source = fs.readFileSync(process.argv[1] + "/" + name + ".js", "utf8");
  const a = source.indexOf(start), b = source.indexOf(end, a);
  assert(a >= 0 && b > a, name + " " + start);
  return source.slice(a, b);
}
const window = {RoundWinner:{enabled:true}};
""" + test
    subprocess.run(["node", "-e", script, str(WEB)], check=True)


def test_live_aliases_collapse_without_rewriting_pinned_packages():
    run_node(r"""
const request = new Function("window","route","mode",
  slice("market-page","  function requestParams()", "  function money(") + ";return requestParams()");
function params(hash, mode="latest") {
  return request(window, () => new URLSearchParams(hash), () => mode);
}
assert.equal(params("selection=research_best").get("selection"), "production");
assert.equal(params("selection=research_best&close_run=archived").get("selection"), "research_best");
assert.equal(params("selection=research_best&run=archive","archive").get("selection"), "research_best");
const alias = new Function("window","route",
  slice("strategy-backtest","  function selectedAlias(", "  function syncSelection(")+";return selectedAlias(route)");
const route = new URLSearchParams("selection=research_best");
assert.equal(alias(window, route),"production");
assert.throws(()=>alias(window,new URLSearchParams("selection=invalid")));
window.RoundWinner.enabled=false;
assert.equal(alias(window,route),"research_best");
assert.equal(params("selection=research_best").get("selection"), "research_best");
""")


def test_daily_handoffs_and_report_pins():
    run_node(r"""
const local={account:"production",metric:"net",range:"0",data:{report:{direct:{enabled:true,state:"active",events:[
  {day:"2026-01-05", label:"outside"},
  {day:"2026-01-06", label:"<new>", switch_cost:0.01,previous_package_id:"aaa",package_id:"bbb"},
  {day:"2026-01-07", label:"latest", switch_cost:null},
]}}}};
const body = slice("app","const text = ", "// Live aliases") + slice("app","function panel(", "function renderReplayEnd") +
  slice("daily","  const accounts =", "  const labels =") + slice("daily","  const present =", "  function applyTheme") +
  slice("daily","  function toolbar(", "  function exposure(") + slice("daily","  function chart(", "  function bindChart(");
const [chart,toolbar] = new Function("window","local",body+";return [chart,toolbar];")(window,local);
const history=[{date:"2026-01-06",equity:100,benchmark:100},{date:"2026-01-07",equity:110,benchmark:100}];
const html=chart({history},{});
assert.equal(local.curve.changes.length,2);
assert.match(html,/模型交接 · 2 次/);
assert.match(html,/&lt;new&gt;/);
assert.match(html,/1\.00%/);
assert.match(html,/10\.00%/);
assert.doesNotMatch(html,/outside|<new>/);
assert.doesNotMatch(toolbar(local.data.report),/research_best/);
local.run="legacy";
assert.match(toolbar({}),/research_best/);
local.metric="model";
assert.doesNotMatch(chart({history,model_history:history,continuation:{}},{}),/模型交接/);
""")


def test_post_publication_observation_preserves_shortened_windows():
    run_node(r"""
const body = slice("app","const text = ", "// Live aliases") + slice("app","function table(", "function renderReplayEnd") +
  slice("expert4","  const card =", "  const action =") + slice("expert4","  function observations(", "  function productionFlow(");
const render = new Function(body+";return observations;")();
const html=render({observation:{day:"2026-01-06",state:"observing",label:"winner",
  windows:[{days:5,sessions:2,state:"observing",net_return:0.04}],
  history:[{day:"2026-01-03",label:"former",windows:[{days:10,sessions:3,state:"superseded"}]}]}});
assert.match(html,/提前换模/);
assert.match(html,/2 \/ 5 日/);
assert.match(html,/3 \/ 10 日/);
assert.match(html,/4\.00%/);
assert.match(html,/former/);
assert.doesNotMatch(html,/undefined|NaN/);
""")


def test_policy_switches_deduplicate_only_enabled_live_aliases():
    run_node(r"""
const nodes = new Map(), events = [];
const $ = key => {
  if (!nodes.has(key)) nodes.set(key,{value:"research_best", querySelector:sel=>$(key+sel)});
  return nodes.get(key);
};
const control = $("#strategy-model-selection");
const old = control.querySelector('[value="research_best"]');
window.dispatchEvent = e => events.push(e.type);
const policy = new Function("window","$",slice("app","window.RoundWinner =","// The user's selected account") +
  ";return window.RoundWinner;")(window,$);
policy.apply({enabled:true,state:"blocked",package_id:"next",active_package_id:"now"});
assert.equal(policy.samePackage,false);
assert.equal(policy.title,"当前执行版本");
assert.equal(control.value,"production");
assert(old.disabled && old.hidden);
policy.apply({enabled:true,state:"active",package_id:"next",active_package_id:"next"});
assert.equal(policy.samePackage,true);
assert.equal(policy.title,"研究最优");
policy.apply({enabled:true,state:"active"});
assert.equal(events.length,2);
policy.apply({enabled:false});
assert(!old.disabled && !old.hidden);
assert.equal(events.length,3);
""")


def test_direct_evolution_shows_actual_version_and_protects_archive_actions():
    run_node(r"""
const live = {querySelectorAll:()=>[]};
const location = {hash:"#expert?tab=evolution"};
window.RoundWinner.status = direct => direct.state === "blocked" ? "接管受阻" : "已接管";
const body = slice("app","const text = ", "// Live aliases") + slice("app","function table(", "function renderReplayEnd") +
  slice("expert4","  const field =", "  page.addEventListener(") +
  slice("expert4","  function queueRows(", "  live.addEventListener(");
const render = new Function("window","live","location","readOnlyPreview","saving",body+";return productionFlow;")(window,live,location,false,false);
const data = {
  production:{package_id:"old",revision:1,label:"原执行包"},
  direct:{enabled:true,state:"blocked",round_id:"r",reason:"持仓交接未通过",retry_at:"2026-01-02T10:00:00+00:00",
    events:[{day:"2026-01-01",switch_cost:0.02},{day:"2025-12-01",switch_cost:0.01}]},
  automation:{enabled:true,rag_round_enabled:true,promotion_enabled:true}
};
render(data);
assert.match(live.innerHTML,/原执行包/);
assert.match(live.innerHTML,/持仓交接未通过/);
assert.match(live.innerHTML,/预计重试/);
assert.match(live.innerHTML,/暂停自动接管/);
assert.match(live.innerHTML,/预计成本 2.00%/);
assert.doesNotMatch(live.innerHTML,/独立确认|undefined|NaN/);
location.hash="#expert?report_run=legacy";
render(data);
assert.doesNotMatch(live.innerHTML,/data-evolve/);
assert.match(live.innerHTML,/返回当前设置/);
""")
