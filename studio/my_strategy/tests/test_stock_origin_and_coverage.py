"""Historical links, archive-only export enrichment and isolated single-stock preflight."""

from copy import deepcopy
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from my_strategy.research_workbench import intent_api, score_snapshot


WEB = Path(__file__).parents[1] / "research_workbench" / "web"


def run_js(code):
    if not shutil.which("node"):
        pytest.skip("Node is required for frontend contracts")
    subprocess.run(["node", "-e", code, str(WEB)], check=True)


def test_stock_links_bind_selected_close_and_intent_edition():
    run_js(r"""
const fs=require('fs'),assert=require('node:assert/strict');
const read=file=>fs.readFileSync(process.argv[1]+'/'+file+'.js','utf8');
const market=read('market-page'),intent=read('intent');
const s={close_run:'dec22',date:'2026-12-22',valuation_date:'2026-12-22',account:'candidate',
  selection:'production',run_id:'ledger',historical:false};
const location={hash:'#market?industry=A01&date=2026-12-22'};
const link=new Function('local','location',market.slice(market.indexOf('  function stockLink('),
  market.indexOf('  function cell('))+'return stockLink')({context:{strategy:s}},location);
const q=()=>new URLSearchParams(link('600540.SH').split('?')[1]);
assert.equal(q().get('report_run'),'dec22');
assert.equal(q().get('report_date'),s.date);
assert.equal(q().get('report_account'),'production');
assert.equal(q().get('market_return'),location.hash);
location.hash='#market?mode=archive&report_page=daily&report_run=dec22&report_date=2026-12-22&report_account=production';
assert.equal(q().get('report_page'),'daily');
s.historical=true;
s.date='2026-12-18';
assert(!q().has('report_run'));
const snap={date:'2026-12-22',report_date:'2026-12-22',report_run:'dec22',account:'production'};
const state={config:{id:'a'.repeat(32)},report:{date:snap.date,run_id:'intent-edition'},score_snapshot:snap};
const code=intent.slice(intent.indexOf('  function stockQuery('),intent.indexOf('  function scoreInfo('));
const links=new Function('state','h',code+'return {stockLink,scoreLink}')(state,String);
for(const a of [links.stockLink('002436.SZ'),links.scoreLink('002436.SZ',snap,42,'rank')]){
  const query=new URLSearchParams(a.split('?')[1].split('"')[0]);
  assert.equal(query.get('intent_id'),state.config.id);
  assert.equal(query.get('intent_run'),'intent-edition');
  assert.equal(query.get('report_run'),'dec22');
}
snap.report_date='2026-12-23';
assert(!links.stockLink('002436.SZ').includes('report_run='));
assert.equal(links.scoreLink('002436.SZ',snap,42,'rank'),'42');
""")


def test_unbound_historical_origin_skips_latest_and_discards_pending_response():
    run_js(r"""
const fs=require('fs'),assert=require('node:assert/strict');
const src=fs.readFileSync(process.argv[1]+'/stock4.js','utf8');
const box={},location={hash:'#stock-chart?symbol=002436.SZ'},pending=[];
const ctx={location,document:{getElementById:()=>null,createElement:()=>box,addEventListener(){}},
  window:{ReviewUI:{h:String,wrap:(title,msg)=>msg,note:String,choices:()=>''},addEventListener(){}},
  localStorage:{getItem:()=>null},fetch:url=>new Promise(resolve=>pending.push({url,resolve}))};
new Function(...Object.keys(ctx),src)(...Object.values(ctx));
const show=()=>ctx.window.StockLab.show('002436.SZ',{},{});
(async()=>{
  show();
  assert.equal(pending.length,1);
  for(const origin of ['market_date=2026-12-22','intent_id=abc&end=2026-12-22']) {
    location.hash='#stock-chart?symbol=002436.SZ&'+origin;
    show();
    assert.equal(pending.length,1);
    assert.match(box.innerHTML,/同日.*日报/);
  }
  pending[0].resolve({ok:false,json:async()=>({message:'STALE'})});
  await new Promise(resolve=>setTimeout(resolve,0));
  assert.doesNotMatch(box.innerHTML,/STALE/);
  location.hash+='&report_run=dec22&report_date=2026-12-22&report_account=production';
  show();
  assert.equal(pending.length,2);
  assert.match(pending[1].url,/run=dec22/);
})().catch(e=>{console.error(e);process.exitCode=1});
""")


def test_replay_preflight_rejects_stale_responses_and_keeps_price_dates():
    run_js(r"""
const fs=require('fs'),assert=require('node:assert/strict');
const src=fs.readFileSync(process.argv[1]+'/stock-chart.js','utf8');
const checks=src.slice(src.indexOf('  let replayTicket'),src.indexOf('  replaySettings.addEventListener'));
const submit=src.slice(src.indexOf('  async function submitReplay('),src.indexOf('  function replayState('));
const pending=[],posted=[],model={source_run_id:'run',model_version:'version'};
const startInput={value:'2026-09-23'},endInput={value:'2026-12-23'};
const ctx={replayButton:{},replaySuggest:{},replayRetry:{},replayResult:{},replayCoverage:{},
  startInput,endInput,replaySettings:{open:true},readOnlyPreview:false,form:{checkValidity:()=>true},
  local:{model,viewRequest:1,view:{},appliedRange:{start:startInput.value,end:endInput.value}},
  accountFields:[],openPage:()=>true,sealedChart:()=>false,
  modelAvailable:()=>true,validRun:()=>true,controlsDisabled(){},
  urlHash:()=>new URLSearchParams('report_run=dec23&intent_id=abc'),
  replayPayload:()=>({symbol:'002436.SZ',start:startInput.value,end:endInput.value,cost:'normal'}),
  api:(path,opt)=>{
    const body=JSON.parse(opt.body);
    if(path==='/api/expert/replay-preflight')return new Promise(resolve=>pending.push({body,resolve}));
    assert.equal(path,'/api/expert/stock-replays');
    posted.push(body);
    return {kind:'replay',job_id:'job',run_id:'job',replay_source:model};
  }};
const api=new Function(...Object.keys(ctx),submit+checks+
  'return {checkReplay,submitSeparate,checked:()=>checkedReplay,next:()=>suggestion}')(...Object.values(ctx));
const tick=()=>new Promise(resolve=>setTimeout(resolve,0));
(async()=>{
  api.checkReplay();await tick();
  api.checkReplay();await tick();
  const [older,current]=pending;
  const suggestion={start:startInput.value,end:'2026-12-11'};
  current.resolve({...model,status:'blocked',requested:current.body,suggestion});await tick();
  older.resolve({...model,status:'ready',requested:older.body});await tick();
  assert(ctx.replayButton.disabled);
  assert.deepEqual(api.next(),suggestion);
  api.checkReplay(api.next());await tick();
  assert.equal(pending[2].body.end,suggestion.end);
  pending[2].resolve({...model,status:'ready',requested:pending[2].body});await tick();
  assert(!ctx.replayButton.disabled);
  await api.submitSeparate(api.checked());
  assert.deepEqual(posted,[pending[2].body]);
  assert.equal(endInput.value,'2026-12-23');
  assert.match(ctx.replayResult.href,/report_run=dec23&intent_id=abc/);
  assert.match(ctx.replayResult.href,/end=2026-12-11.*single_replay=job/);
  api.checkReplay();await tick();
  pending[3].resolve({...model,model_version:'different',status:'ready',requested:pending[3].body});await tick();
  assert(ctx.replayButton.disabled);
  assert(!ctx.replayRetry.hidden);
  endInput.value='2026-01-01';
  api.checkReplay();await tick();
  assert.equal(pending.length,4);
  assert(ctx.replayButton.disabled);
  endInput.value='2026-12-11';
  api.checkReplay();await tick();
  pending[4].resolve({...model,status:'ready',requested:pending[4].body});await tick();
  assert(api.checked().separate);
  assert.equal(ctx.local.appliedRange.end,'2026-12-23');
  ctx.local.appliedRange.end=endInput.value;
  api.checkReplay();await tick();
  pending[5].resolve({...model,status:'ready',requested:pending[5].body});await tick();
  assert(!api.checked().separate);
})().catch(e=>{console.error(e);process.exitCode=1});
""")


@pytest.mark.parametrize("verified", [False, True])
def test_archived_trial_export_preserves_origin_and_marks_evidence(monkeypatch, verified):
    report = dict(start="2026-12-21", date="2026-12-22", run_id="old", revision=1,
                  source={}, plan={"items": [], "message": ""}, positions=[], risks=[],
                  comparisons=[], attribution=[], periods=[], history=[], trades=[], orders=[])
    sealed = deepcopy(report)
    data = dict(config=dict(mode="backtest", name="trial"), report=report)
    snapshot = dict(date=report["date"], model_id="frozen", pool_size=100, report_run="dec22",
                    rows={"600540.SH": dict(score=.95, rank=3, rank_change=7, score_change=.05)})
    monkeypatch.setattr(intent_api.store, "payload", lambda *args: data)
    monkeypatch.setattr(score_snapshot, "archived_trial", lambda value: snapshot if verified else {})
    handler = SimpleNamespace(_send=lambda code, doc, mime, filename: doc.decode())
    html = intent_api.handle_get(handler, "/api/intent/export", "id=" + "a" * 32 + "&run=old&format=html")
    if verified:
        assert all(s in html for s in ["收盘评分", "排名变化", "分数变化", "dec22", "补充核验", "600540.SH"])
    else:
        assert "未能核验原日报" in html and "排名变化" not in html
    assert report == sealed
