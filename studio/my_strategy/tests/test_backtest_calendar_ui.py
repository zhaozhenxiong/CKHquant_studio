"""Run the real date validation and button controls against calendar intervals."""

from pathlib import Path
import shutil
import subprocess

import pytest


WEB = Path(__file__).parents[1] / "research_workbench" / "web"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the frontend contract")
def test_production_uses_verified_replay_end_without_overwriting_manual_or_pinned_dates():
    script = r"""
const fs=require('fs'), assert=require('assert/strict');
const source=fs.readFileSync(process.argv[1]+'/strategy-backtest.js','utf8');
const code=source.slice(source.indexOf('  function productionDates('),source.indexOf('  function checkDates()'));
const fields={start:{value:'2025-03-03'},end:{value:'2026-11-20'}}, facts={}, note={};
let follow=true;
const local={model:{kind:'expert',as_of:'2026-11-20'},selection:'production'};
const deps={local,page:{hidden:false},state:{overview:{data:{latest_date:'2026-12-22'}}},
  active:()=>false, followsProduction:()=>follow,backtestRoute:()=>null, input:k=>fields[k],
  metricItems:JSON.stringify, isoDay:/^\d{4}-\d{2}-\d{2}$/,
  $:k=>k==='#strategy-model'?{querySelector:()=>facts}:note};
const apply=new Function(...Object.keys(deps),code+'return productionDates;')(...Object.values(deps));
assert(apply('2026-12-18'));
assert.equal(fields.end.value,'2026-12-18');
assert.match(facts.innerHTML,/2026-11-20/);
assert.match(facts.innerHTML,/2026-12-18/);
assert(!apply(null)); assert.match(facts.innerHTML,/待核验/);
local.manualEnd=true;fields.end.value='2026-10-29';
assert(!apply('2026-12-21'));assert.match(facts.innerHTML,/2026-12-21/);
local.manualEnd=false;follow=false;
assert(!apply('2026-12-22'));assert.doesNotMatch(facts.innerHTML,/2026-12-22/);
follow=true;local.selection='research_best';assert(!apply('2026-12-22'));
local.selection='production';local.rendered='saved-run';assert(!apply('2026-12-22'));
assert.equal(fields.end.value,'2026-10-29');
"""
    subprocess.run(["node", "-e", script, str(WEB)], check=True)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the frontend contract")
def test_calendar_intervals_keep_requested_dates_and_synchronize_readiness():
    script = r"""
const fs = require('fs'), assert = require('assert/strict');
const source = fs.readFileSync(process.argv[1] + '/strategy-backtest.js', 'utf8');
const validators = source.slice(source.indexOf('  function checkDates()'), source.indexOf('  useCoverage.addEventListener('));
const buttons = source.slice(source.indexOf('  function controls()'), source.indexOf('  function renderProgress('));
const days = ['2026-02-27','2026-03-02','2026-03-03','2026-03-04','2026-03-05','2026-03-06','2026-03-09','2026-03-10','2026-03-11'];
const config = {start:days[0], end:days.at(-1), runnable:true, dates:days,
  replay_basis:'historical_training_replay', folds:[{start:days[0],end:days.at(-1)}], coverage:{archive_end:days.at(-1)}};
const local = {dateRequest:0, ragView:true, ragConfig:config}, fields = {start:{},end:{}};
const submit = {}, coverageNote = {}, useCoverage = {}, feedback = {}, modelSelection = {};
const check = new Function('local','input','submit','coverageNote','useCoverage','feedback','modelSelection','active','arr',
 'count','ragProvenance','isTrainingReplay','clearTimeout','adaptiveRoute', validators + buttons + ';return checkDates;')(
 local, key=>fields[key], submit, coverageNote, useCoverage, feedback, modelSelection,
 job=>['queued','running'].includes(job?.status), value=>Array.isArray(value)?value:[], String, ()=>[],
 value=>value.replay_basis==='historical_training_replay', ()=>{}, ()=>false);
function interval(start,end) { fields.start.value=start; fields.end.value=end; check(); }
interval('2026-03-01','2026-03-11');
assert.equal(submit.disabled,false,'a Sunday start must not disable a multi-session replay');
assert.deepEqual(local.datePreview.effective,{start:'2026-03-02',end:'2026-03-11',sessions:8});
assert.equal(fields.start.value,'2026-03-01','retain the civil date for the audited request');
assert.match(coverageNote.textContent,/所选日历区间 2026-03-01/);
assert.match(feedback.textContent,/已就绪，实际交易日 2026-03-02 至 2026-03-11/);
interval('2026-03-01','2026-03-08');
assert.equal(submit.disabled,false);
assert.deepEqual(local.datePreview.effective,{start:'2026-03-02',end:'2026-03-06',sessions:5});
for (const pair of [['2026-03-07','2026-03-08'],['2026-03-06','2026-03-08'],
 ['2026-03-11','2026-03-02'],['2026-02-26','2026-03-11'],['2026-03-02','2026-03-12'],['','2026-03-11']]) {
 interval(...pair);
 assert.equal(submit.disabled,true,`invalid range ${pair} must disable submission`);
 assert.equal(local.datePreview.status,'invalid');
 assert.equal(feedback.textContent,local.datePreview.message,'the visible button explanation must match validation');
 assert.doesNotMatch(feedback.textContent,/已就绪/);
}
interval('2026-03-02','2026-03-11');
assert.equal(submit.disabled,false,'correcting the range restores submission');
assert.match(feedback.textContent,/已就绪/);
for (const state of [{pending:true},{importing:true},{job:{status:'running'}}]) {
 Object.assign(local,state); feedback.textContent='正在锁定或运行';
 interval('2026-03-01','2026-03-11');
 assert.equal(submit.disabled,true);
 assert.equal(feedback.textContent,'正在锁定或运行','date checks must not replace an active job status');
 Object.assign(local,{pending:false,importing:false,job:null});
}
config.replay_basis='archived_folds';
config.folds=[{start:'2026-02-27',end:'2026-03-03'},{start:'2026-03-05',end:'2026-03-11'}];
interval('2026-03-03','2026-03-11');
assert.equal(submit.disabled,true,'an independent fold with only one day still cannot execute a next-session order');
"""
    completed = subprocess.run([shutil.which("node"), "-e", script, str(WEB)], capture_output=True, text=True, encoding="utf-8")
    assert completed.returncode == 0, completed.stderr
