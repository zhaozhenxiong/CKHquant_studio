"""Exercise the live manual optimization form code against synthetic server constraints."""

from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the frontend contract")
def test_manual_rag_budget_and_position_fields_follow_backend():
    source = Path(__file__).parents[1] / "research_workbench/web/expert.js"
    script = r"""
const assert = require("assert/strict");
const js = require("fs").readFileSync(process.argv[1], "utf8");
const nodes = new Map();
const $ = id => {
  if (!nodes.has(id)) nodes.set(id, {value:"", get valueAsNumber(){return Number(this.value)},
      get validity(){return {valid:this.valueAsNumber <= Number(this.max)}},
      setCustomValidity(error){this.error=error}});
  return nodes.get(id);
};
const form = {elements:new Proxy({namedItem:$}, {get:(obj,id) => obj[id] ?? $(id)})};
const ragSelect = {value:"rag"};
const defaults = {defaults:{max_trials:46,trials:24,seed:42}};
const capAxes = ["max_weight","max_industry_weight"], capInputs = ["min_pct","max_pct","step_pct"];
const cap = {min_pct:10,max_pct:15,step_pct:5};
const optimization_limits = {
  blend_weight:{trials:24,max_trials:26,seed:42,max_seed:4294967295,startup_trials:6},
  portfolio:{trials:24,max_trials:120,seed:42,max_seed:4294967295,combinations_without_caps:98,
    position_caps:{max_weight:cap,max_industry_weight:cap}}
};
const ragCatalog = {optimization_limits};
let search = "blend_weight";
const expertBayesianSearch=()=>search, usesTrend=()=>false;
const selectedRag=()=>ragSelect.value ? {run_id:"rag",source_run_id:"source"} : null;
const selectedBlendStudy=()=>null, scopeSymbols=$("symbols-label"), scopeHint=$("hint");
const pending=new Set(), start={}, preview={}, modes={blend_weight:{}, portfolio:{}}, job=null;
const active=()=>false, arr=value=>value||[], renderTrendFields=()=>{}, previewPending=null;
const ragNote={}, scopeFields={}, trendFields={}, pause={}, resume={}, evolution={}, progress={};
const code=js.slice(js.indexOf("function configureTrialLimits("),js.indexOf("function clearScopePreview(")) +
           js.slice(js.indexOf("function renderJob("),js.indexOf("function renderTrendResult("));
eval(code + `
configureTrialLimits(search);
renderScopeFields();
assert.equal(Number(form.elements.trials.max),26);
assert.equal(Number(form.elements.seed.max),4294967295);
assert.equal(form.elements.start.disabled,true);
assert.equal(form.elements.max_weight_min_pct.disabled,true);
assert.equal(trialInputs(search).position_caps,undefined);
form.elements.trials.value=26;
renderJob();
assert.equal(preview.hidden,false);
assert.equal(preview.disabled,false);
assert.equal(start.disabled,false);
form.elements.trials.value=27;
renderJob();
assert.equal(preview.disabled,true);
assert.equal(start.disabled,true);
assert.match(ragNote.textContent,/26/);
form.elements.trials.value=4;
renderJob();
assert.match(ragNote.textContent,/仅启动采样/);
search = "portfolio";
configureTrialLimits(search);
renderScopeFields();
assert.equal(Number(form.elements.trials.max),120);
assert.equal(form.elements.max_weight_min_pct.disabled,false);
form.elements.max_weight_min_pct.value=9;
const body = trialInputs(search);
assert.equal(body.position_caps.max_weight.min_pct,9);
assert.equal(body.position_caps.max_industry_weight.max_pct,15);
assert.equal(body.pool,undefined);
assert.equal(body.start,undefined);
form.elements.max_weight_max_pct.value=9;
form.elements.max_industry_weight_max_pct.value=10;
form.elements.trials.value=99;
renderScopeFields();
renderJob();
assert.equal(Number(form.elements.trials.max),98);
assert.equal(start.disabled,true);
assert.match(ragNote.textContent,/98/);
ragSelect.value = "";
search = "blend_weight";
configureTrialLimits(search);
renderScopeFields();
assert.equal(Number(form.elements.trials.max),46);
assert.equal(form.elements.start.disabled,false);
`);
"""
    subprocess.run(["node", "-e", script, str(source)], check=True)
