"""Run the lifecycle render and click callbacks against synthetic API snapshots."""

from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the frontend contract")
def test_restore_posts_server_target_once_and_refreshes_after_conflict():
    script = r"""
const assert = require('assert/strict');
const js = require('fs').readFileSync(process.argv[1], 'utf8');
const end = js.indexOf('function expertRagPanelMetrics');
const controls = new Map();
function $(id) {
  if (!controls.has(id)) controls.set(id, {dataset:{}, elements:{namedItem:$}, querySelectorAll: () => [],
    addEventListener(type, callback) {this[type] = callback;}});
  return controls.get(id);
}
const current = {production:{package_id:'B', label:'B', revision:4, model_fit_end:'2026-07-28'},
  research_best:{package_id:'R', label:'R', score_end:'2026-12-11'}, training:{status:'completed'},
  latest_candidate:{package_id:'R', model_id:'abcdef0123456789', label:'R'},
  confirmation:{selected:{mode:'supertrend',params:{knn_weight_pct:68, rag_weight_pct:5}}, incumbent_changed:true,
    search_summary:{total_trials:16, unique_trials:13}, manual_queue:[{package_id:"new", state:"pending"}]},
  events:[{action:'rolled_back', channel:'production', revision:4, package_id:'B', previous_package_id:'C'}],
  rollback:{allowed:true, label:'first', target_package_id:'A'},
  policy:{configured:true, enabled:false, disabled_reasons:['优化已暂停'], calendar_warning:'日历不足'}};
let reads = 0;
const requests = [];
async function api(path, options) {
  if (!options) {
    reads++;
    return reads === 1 ? current : {...current, rollback:{allowed:false, reason:'没有可恢复版本'}};
  }
  requests.push(JSON.parse(options.body));
  throw Object.assign(new Error('版本冲突'), {payload:{state:'rollback_target_changed'}, status:409});
}
const stub = () => '';
const events = {addEventListener: stub};
new Function('$', 'api', 'window', 'document', 'location', 'h', 'arr', 'identityMetric', 'metricItems',
  'metrics', 'scrollTable', 'setTimeout', 'clearTimeout', js.slice(0, end))(
    $, api, events, events, {hash:'#expert'}, String, x => x || [], stub, JSON.stringify,
    JSON.stringify, stub, stub, stub);
setImmediate(() => {
  const button = $('#expert-lifecycle-restore');
  assert.match(button.textContent, /first/);
  assert.match($('#expert-lifecycle-models').innerHTML, /2026-07-28/);
  assert.match($('#expert-lifecycle-models').innerHTML, /2026-12-11/);
  assert.match($('#expert-lifecycle-models').innerHTML, /SuperTrend/);
  assert.match($('#expert-lifecycle-models').innerHTML, /package_id=R/);
  assert.match($('#expert-lifecycle-policy').innerHTML, /日历不足/);
  assert.match($('#expert-lifecycle-policy').innerHTML, /优化已暂停/);
  assert.match($('#expert-lifecycle-optimization').textContent, /现任.*变化/);
  assert.match($('#expert-lifecycle-optimization').textContent, /去重 13 组/);
  assert.match($('#expert-lifecycle-optimization').textContent, /待复验 1 组/);
  assert.doesNotMatch($('#expert-lifecycle-optimization').textContent, /undefined/);
  button.click();
  setImmediate(() => {
    assert.deepEqual(requests, [{expected_package_id:'B', expected_revision:4, expected_target_package_id:'A'}]);
    assert.equal(reads, 2);
    assert.equal(button.hidden, true);
    assert.match($('#expert-lifecycle-status').textContent, /版本冲突/);
  });
});
"""
    file = Path(__file__).parents[1] / "research_workbench" / "web" / "expert.js"
    subprocess.run(["node", "-e", script, str(file)], check=True)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the frontend contract")
def test_evolution_uses_release_state_and_effective_switch():
    script = r"""
const assert = require('assert/strict');
const js = require('fs').readFileSync(process.argv[1], 'utf8');
const helpers = js.slice(0, js.indexOf('(() => {'));
const render = js.slice(js.indexOf('  function renderEvolution('), js.indexOf('  async function refreshEvolution('));
const display = new Function(helpers + `
  const evolutionEnabled={}, evolutionRag={}, evolutionPromotion={}, evolutionRestore={}, evolutionRound={},
    evolutionStatus={}, evolutionPending=false;
  let evolutionView;
  ` + render + `
  return (view) => { evolutionView=view; renderEvolution(); return evolutionStatus.textContent; };
`)();
const view = {enabled:false, promotion_enabled:true, promotion_effective:false,
  promotion_disabled_reasons:['自动优化已暂停'], rag_round_enabled:true,
  rag_round:{status:'completed', release:{state:'incumbent_changed', decision:'activated'},
    search_summary:{trials_per_search:12,startup_trials:6,adaptive_trials:6,total_trials:60,unique_trials:47,
      manual_replayed:2,manual_skipped:1}}};
assert.match(display(view), /现任.*变化/);
assert.match(display(view), /自动优化已暂停/);
assert.match(display(view), /47/);
view.rag_round.release = {decision:'activated'};
assert.match(display(view), /已晋升生产/);
view.rag_round.release = {state:'evidence_incomplete',blockers:['cash']};
assert.match(display(view), /现金/);
view.direct_release={enabled:true,round_id:"executing"};
view.rag_round.round_id="historical";
view.rag_round.selected={mode:"standard",params:{rag_weight_pct:10}};
view.enabled=true;
view.promotion_effective=true;
assert.doesNotMatch(display(view), /47|现金|普通全样本/);
assert.match(display(view), /本轮第一名接管/);
view.direct_release.round_id="historical";
assert.match(display(view), /普通全样本.*47/);
"""
    file = Path(__file__).parents[1] / "research_workbench" / "web" / "expert.js"
    subprocess.run(["node", "-e", script, str(file)], check=True)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the frontend contract")
def test_daily_evaluation_does_not_relabel_an_older_round_as_the_execution_round():
    script = r"""
const assert = require("node:assert/strict");
const js = require("node:fs").readFileSync(process.argv[1], "utf8");
const draw = js.slice(js.indexOf("  function daily(report, run)"),js.indexOf("  function failed(message)"));
const review={},drift={},arr=x=>x||[],text=String,count=String,note=String,card=(title,_,body)=>title+" "+body;
const productionSummary=()=>{};
let latestDaily;
eval(draw + `
const report={date:"2026-12-23",direct:{enabled:true,round_id:"pending",observation:{round_id:"live"}},
  evolution:{round_id:"earlier",search:{winners:5,unique_winners:3}}};
daily(report);
assert.match(review.innerHTML,/历史研究结果.*live.*earlier/);
assert.doesNotMatch(review.innerHTML,/pending|本轮研究结果/);
report.evolution.execution_round_id="earlier";
report.evolution.evaluation_scope="same_round";
daily(report);
assert.match(review.innerHTML,/执行轮次研究结果.*earlier/);
report.evolution.evaluation_scope="historical";
daily(report);
assert.match(review.innerHTML,/历史研究结果/);
report.evolution={};
daily(report);
assert.match(review.innerHTML,/待核验/);
`);
"""
    file = Path(__file__).parents[1] / "research_workbench" / "web" / "expert4.js"
    subprocess.run(["node", "-e", script, str(file)], check=True)
