"""Saved/finished scans use the transport view while preserving real UI context."""
import shutil
import subprocess

import pytest

from test_czsc_display_dates_ui import HARNESS, STATIC


def run_js(script):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node required for shipped scan interactions')
    harness = HARNESS.replace(
        'globalThis.workbench={state,bind,refreshLatestDates,',
        'globalThis.workbench={state,bind,openRun,refreshTasks,refreshRuns,renderScan,taskActions,refreshLatestDates,')
    result = subprocess.run([node, '-e', harness + '\n(async()=>{\n' + script +
        '\n})().catch(error=>{console.error(error);process.exitCode=1;});', str(STATIC)],
        capture_output=True, text=True, encoding='utf-8')
    assert result.returncode == 0, result.stderr


SCAN = r'''
const version='reference_position_v1';
const scan={analysis_mode:'reference',run_id:'final-scan',strategy_version:version,model_family:'current',research:true,
 model_run_id:'final-360',model_policy:'auto',calendar_run_id:'verified-calendar',
 account_start:'2023-01-01',account_initial_cash:100000,
 consensus_config:{version,max_stock_weight:.2},data_range:{start:'2026-01-01',end:'2026-10-12'},
 scan_view:{schema:'current_scan_view',compact:true,account_context_status:'consistent'},
 rows:[{symbol:'002675.SZ',name:'东诚药业',strategy_version:version,model_family:'current',category:'exit',analysis_mode:'reference',reference_action:'SELL',
  data_end:'2026-10-12',available_at:'2026-10-12T15:00:00+08:00',reason_codes:['actual_held'],
  account_context:{account_id:'research:real-held-prefix',account_start:'2023-01-01',initial_cash:100000},
  account_action:{action:'SELL',emitted:true,holding_shares:600},
  agents:{ma:{probabilities:{up:.2,down:.6,neutral:.2}},high_return:{status:'held',scored:false}}},
 {symbol:'000016.SZ',name:'缺行情样本',strategy_version:version,category:'excluded',
  reason_codes:['missing_expected_session'],account_action:{action:'WAIT',emitted:false}}]};
element('scan-filter').value='all';
'''


def test_saved_compact_scan_renders_search_and_drills_causal_reference():
    run_js(SCAN + r'''
const calls=[];global.fetch=async(url)=>{calls.push(url);return response(scan);};
await workbench.openRun('saved/final','scan');
assert.equal(calls[0],'/api/runs/saved%2Ffinal?view=scan&page=1&page_size=20');
assert.equal(element('scan-count').textContent,'2');
assert(element('scan-rows').innerHTML.includes('S · 参考减仓'));
element('scan-search').value='东诚';workbench.renderScan();
assert(element('scan-rows').innerHTML.includes('002675.SZ'));
assert(!element('scan-rows').innerHTML.includes('000016.SZ'));
await workbench.analyzeSymbol('002675.SZ','2026-10-12',workbench.state.scan);
assert.equal(lastAnalysisQuery.research,true);assert.equal(lastAnalysisQuery.analysis_method,'legacy_reference');
assert.equal(lastAnalysisQuery.model_family,'current');assert.equal(lastAnalysisQuery.consensus_version,'reference_position_v1');
assert.equal(lastAnalysisQuery.usage_mode,'historical');assert.equal(lastAnalysisQuery.model_policy,'auto');
assert.equal('model_run_id' in lastAnalysisQuery,false);assert.equal('calendar_run_id' in lastAnalysisQuery,false);
assert.equal('consensus_config' in lastAnalysisQuery,false);
assert.equal('account_start' in lastAnalysisQuery,false);
assert.equal('account_initial_cash' in lastAnalysisQuery,false);
assert.equal(lastAnalysisQuery.as_of,'2026-10-12');
assert.equal(scan.rows[0].account_context.account_id,'research:real-held-prefix');
''')


def test_partial_saved_request_drills_with_fixed_reference_context():
    run_js(SCAN + r'''
scan.request={start:'2026-01-01',research:true,model_family:'current',model_run_id:'final-360'};
scan.account_start='2021-01-01';scan.account_initial_cash=150000;
scan.model_policy='pinned';scan.model_fold='trend_2025Q2';
scan.consensus_config={version,max_stock_weight:.15};
scan.rows=scan.rows.slice(0,1);
scan.rows[0].account_context={account_id:'research:custom-real-prefix',account_start:scan.account_start,
 initial_cash:scan.account_initial_cash,model_identity:{model_run_id:'final-360',model_policy:'pinned',model_fold:'trend_2025Q2'}};
await workbench.analyzeSymbol('002675.SZ','2026-10-12',scan);
assert.equal(lastAnalysisQuery.start,'2026-01-01','saved window start still restores the display interval');
assert.equal(lastAnalysisQuery.research,true);assert.equal(lastAnalysisQuery.analysis_method,'legacy_reference');
assert.equal(lastAnalysisQuery.model_family,'current');assert.equal(lastAnalysisQuery.consensus_version,'reference_position_v1');
assert.equal(lastAnalysisQuery.usage_mode,'historical');assert.equal(lastAnalysisQuery.model_policy,'auto');
assert.equal('model_run_id' in lastAnalysisQuery,false);assert.equal('model_fold' in lastAnalysisQuery,false);
assert.equal('calendar_run_id' in lastAnalysisQuery,false);assert.equal('consensus_config' in lastAnalysisQuery,false);
assert.equal('account_start' in lastAnalysisQuery,false);
assert.equal('account_initial_cash' in lastAnalysisQuery,false);
''')


def test_finished_scan_task_reads_first_indexed_page_and_delivers_once():
    run_js(SCAN + r'''
const job={job_id:'finished scan',kind:'scan',status:'succeeded',run_id:'final-scan',result:null};
workbench.state.tracked.scan=job.job_id;
const calls=[];global.fetch=async(url)=>{calls.push(url);
 if(url==='/api/tasks')return response({tasks:[job]});
 if(url==='/api/runs/final-scan?view=scan&page=1&page_size=20')return response(scan);
 if(url==='/api/runs?limit=30')return response({runs:[]});
 throw new Error('unexpected full result request: '+url);};
await workbench.refreshTasks();await settle();
assert.equal(workbench.state.scan.run_id,'final-scan');
assert(element('scan-rows').innerHTML.includes('S · 参考减仓'));
assert.equal(calls.filter(url=>url.includes('?view=scan')).length,1);
await workbench.refreshTasks();await settle();
assert.equal(calls.filter(url=>url.includes('?view=scan')).length,1,'completed job must not redeliver a large result');
assert(workbench.taskActions(job).includes('data-run-kind="scan"'));
''')


def test_missing_saved_name_is_resolved_by_symbol_without_changing_analysis_options():
    run_js(SCAN + r'''
delete scan.rows[0].name;workbench.state.scan=scan;
element('symbol-options').innerHTML='retained analysis suggestions';
element('scan-search').value='东诚';
global.fetch=async(url)=>{
 assert.equal(url,'/api/symbols?q=%E4%B8%9C%E8%AF%9A&limit=200');
 return response({symbols:[{symbol:'002675.SZ',name:'东诚药业'},
  {symbol:'002676.SZ',name:'另一只股票'}]});};
await fire('scan-search','input');
assert(element('scan-rows').innerHTML.includes('002675.SZ'));
assert(element('scan-rows').innerHTML.includes('东诚药业'));
assert(!element('scan-rows').innerHTML.includes('002676.SZ'));
assert(!element('scan-rows').innerHTML.includes('000016.SZ'));
assert.equal(element('symbol-options').innerHTML,'retained analysis suggestions');
scan.rows[0].name='保存的原名称';element('scan-search').value='东诚';workbench.renderScan();
assert(!element('scan-rows').innerHTML.includes('002675.SZ'),'saved name remains authoritative when provided');
''')


def test_late_name_lookup_does_not_restore_an_old_search():
    run_js(SCAN + r'''
delete scan.rows[0].name;delete scan.rows[1].name;workbench.state.scan=scan;
const requests=pendingNetwork();
element('scan-search').value='东诚';const old=fire('scan-search','input');
element('scan-search').value='康佳';const current=fire('scan-search','input');
requests[1].resolve(response({symbols:[{symbol:'000016.SZ',name:'康佳样本'}]}));await current;
assert(element('scan-rows').innerHTML.includes('000016.SZ'));
requests[0].resolve(response({symbols:[{symbol:'002675.SZ',name:'东诚药业'}]}));await old;
assert.equal(element('scan-search').value,'康佳');
assert(element('scan-rows').innerHTML.includes('000016.SZ'));
assert(!element('scan-rows').innerHTML.includes('002675.SZ'));
''')


def test_newer_saved_scan_wins_and_unknown_kind_keeps_default_full_read():
    run_js(SCAN + r'''
const requests=pendingNetwork();
const earlier=workbench.openRun('earlier','scan'),later=workbench.openRun('later','scan');
requests[1].resolve(response({...scan,run_id:'later'}));await later;
requests[0].resolve(response({...scan,run_id:'earlier'}));await earlier;
assert.equal(workbench.state.scan.run_id,'later');
global.fetch=async(url)=>{assert.equal(url,'/api/runs/legacy-unknown');return response(scan);};
await workbench.openRun('legacy-unknown');
assert.equal(workbench.state.scan.run_id,'final-scan');
''')


def test_paged_scan_search_and_favorites_use_server_filter_and_ignore_stale_page():
    run_js(SCAN + r'''
scan.scan_view={...scan.scan_view,paged:true,page:1,page_size:100,total:201,total_rows:201};
workbench.state.scan=scan;workbench.renderScan();
assert.equal(element('scan-next').disabled,false);
const requests=pendingNetwork();
element('scan-search').value='东诚';const old=fire('scan-search','input');
element('scan-search').value='缺行情';const current=fire('scan-search','input');
assert(new URL(requests[0].url,'http://test').searchParams.get('q')==='东诚');
assert(new URL(requests[1].url,'http://test').searchParams.get('q')==='缺行情');
requests[1].resolve(response({...scan,rows:[scan.rows[1]],scan_view:{...scan.scan_view,total:1}}));await current;
requests[0].resolve(response({...scan,rows:[scan.rows[0]],scan_view:{...scan.scan_view,total:1}}));await old;
assert(element('scan-rows').innerHTML.includes('000016.SZ'));
assert(!element('scan-rows').innerHTML.includes('002675.SZ'));
workbench.state.favorites=new Set(['002675.SZ']);element('scan-filter').value='favorites';
const favorite=fire('scan-filter','change');
assert.equal(new URL(requests[2].url,'http://test').searchParams.get('symbols'),'002675.SZ');
requests[2].resolve(response({...scan,rows:[],scan_view:{...scan.scan_view,total:0}}));await favorite;
assert(element('scan-page-label').textContent.includes('0 条'));
''')
