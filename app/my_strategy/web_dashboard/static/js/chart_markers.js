/* Group dated evidence without changing its source identity or visibility. */
((root) => {
  'use strict';
  const day = (value) => String(value || '').slice(0,10);
  function periodKey(value, frequency) {
    const text = day(value);
    if (frequency === '日线') return text;
    if (frequency === '月线') return text.slice(0,7);
    const date = new Date(`${text}T00:00:00Z`);
    date.setUTCDate(date.getUTCDate() + 4 - (date.getUTCDay() || 7));
    const year = date.getUTCFullYear();
    const week = Math.ceil(((date - Date.UTC(year,0,1)) / 86400000 + 1) / 7);
    return `${year}-${String(week).padStart(2,'0')}`;
  }
  const groupId = (symbol, frequency, time, kind, action) =>
    ['khq-marker',symbol,frequency,time,kind,action].map((value) => encodeURIComponent(value || '')).join(':');
  function build({bars = [], dailyBars = [], frequency, events = [], symbol,
                  start = '', asOf, up, down, includeExcluded = false, consensusVersion = ''}) {
    const mappings = [], grouped = new Map(), seenEvents = new Set();
    const periodBars = new Map(bars.map((bar) => [periodKey(bar.time,frequency),bar]));
    const byPeriod = new Map(bars.filter((bar) => bar.is_closed !== false)
      .map((bar) => [periodKey(bar.time,frequency),day(bar.time)]));
    const observedDaily = dailyBars.map((bar) => day(bar.time)).filter(Boolean).sort();
    let intentCount = 0, deferredCount = 0, ignoredCount = 0, formingProjectedCount = 0;
    const add = (row) => {
      const execution = false, method = row.reference_layer === 'method';
      if (row.symbol && symbol && row.symbol !== symbol) return;
      const firstAvailableAt = execution ? row.date : (method ? row.market_cutoff_at : null) || row.first_available_at || row.available_at || row.evidence_date || row.signal_at || row.time || row.date;
      const original = day(execution ? row.date : row.evidence_date || firstAvailableAt);
      if (asOf && day(firstAvailableAt) > asOf) return;
      if (!original || original < start || (asOf && original > asOf)) return;
      const action = row.action || row.side || '';
      const buying = /buy|open|买|开/i.test(action);
      const selling = /sell|close|卖|平/i.test(action);
      if (!buying && !selling) return;
      const rowSymbol = row.symbol || symbol || '';
      // Only identical source event identities are duplicates. Distinct events
      // from one agent, and every actual fill, remain separate evidence rows.
      if (!execution && row.event_id) {
        const identity = `${rowSymbol}:${row.event_id}`;
        if (seenEvents.has(identity)) return;
        seenEvents.add(identity);
      }
      const exclusionReasons = execution ? [] : [
        ...(row.evidence_visible === false ? ['evidence_not_visible'] : []),
        ...(row.candidate_eligible === false ? ['candidate_ineligible'] : []),
      ];
      const excluded = exclusionReasons.length > 0;
      const displayed = !excluded || includeExcluded;
      if (excluded) ignoredCount++;
      const version = consensusVersion || row.version || row.consensus_version;
      const sourceFrequency = row.source_frequency || row.signal_frequency || row.frequency || '日线';
      const nativePeriodSignal = !execution && ['consensus','reference_consensus'].includes(row.source) && ['trend_consensus','reference_position_v1'].includes(version)
        && sourceFrequency !== '日线' && sourceFrequency === frequency;
      const bucketDate = nativePeriodSignal ? day(row.source_period_date || row.period_end || row.time || row.date) : original;
      const key = periodKey(bucketDate,frequency), bar = periodBars.get(key);
      // Daily final decisions are already known facts. A forming weekly/monthly
      // display bucket must not defer them as if they were native period signals.
      const dailyProjection = method && sourceFrequency === '日线' && frequency !== '日线' || !execution && (row.reference_layer === 'source' || ['consensus','reference_consensus'].includes(row.source)) && ['trend_consensus','reference_position_v1'].includes(version)
        && sourceFrequency === '日线' && frequency !== '日线';
      const time = dailyProjection && bar ? day(bar.time) : byPeriod.get(key);
      const closedAt = frequency === '日线' ? time : observedDaily.find((date) => periodKey(date,frequency) > key);
      const periodClosed = bar?.is_closed !== false && Boolean(closedAt) && (!asOf || closedAt <= asOf);
      if (!time || (!nativePeriodSignal && time < original) || (asOf && time > asOf)
          || (!dailyProjection && (!closedAt || (asOf && closedAt > asOf)))
          || (nativePeriodSignal && day(firstAvailableAt) < closedAt)) {
        if (displayed) deferredCount++;
        return;
      }
      const kind = method ? 'method_reference' : row.reference_layer === 'source' ? 'source_reference' : 'intention', side = buying ? 'BUY' : 'SELL';
      const periodId = `${frequency}:${key}`;
      const id = groupId(rowSymbol,frequency,['trend_consensus','reference_position_v1'].includes(version) ? periodId : time,kind === 'source_reference' ? `${kind}:${row.source}` : kind,side);
      const entryId = [id,row.event_id || '',firstAvailableAt || ''].map(encodeURIComponent).join(':');
      const source = row.source || (execution ? 'broker' : null);
      const mapping = {...row, row, group_id:id, kind, symbol:rowSymbol, action:side, side,
        source, consensus_version:version, entry_id:entryId, event_id:row.event_id || null, event_type:row.event_type || row.signal || null,
        period_id:periodId, first_available_at:method ? null : firstAvailableAt || null, source_frequency:sourceFrequency,
        daily_confirmed:dailyProjection, period_status:periodClosed ? 'closed' : 'forming',
        original_date:original, event_date:day(row.date || row.time || row.signal_at || original),
        bar_date:time, closed_at:periodClosed ? closedAt : null, excluded, displayed, exclusion_reasons:exclusionReasons};
      mappings.push(mapping);
      if (!grouped.has(id)) grouped.set(id, {id, group_id:id, symbol:rowSymbol, frequency,
        time, bar_date:time, period_id:periodId, consensus_version:version, period_status:periodClosed ? 'closed' : 'forming',
        closed_at:periodClosed ? closedAt : null, kind, source_label:row.source_label || row.source, action:side, side, entries:[], events:[]});
      const group = grouped.get(id);
      group.entries.push(mapping);
      group.events.push(row);
      if (displayed) {
        intentCount++;
        if (dailyProjection && !periodClosed) formingProjectedCount++;
      }
    };
    events.forEach((event) => add(event));
    const groups = [...grouped.values()].sort((a,b) => a.time.localeCompare(b.time)
      || (a.action === b.action ? 0 : a.action === 'BUY' ? -1 : 1)
      || (a.kind === b.kind ? 0 : a.kind === 'intention' ? -1 : 1));
    const markers = [];
    for (const group of groups) {
      group.entries.sort((a,b) => a.original_date.localeCompare(b.original_date));
      group.events = group.entries.map((entry) => entry.row);
      const visible = group.entries.filter((entry) => entry.displayed);
      group.sources = [...new Set(visible.map((entry) => entry.source).filter(Boolean))].sort();
      group.source_count = group.sources.length;
      group.event_count = visible.length;
      group.total_count = group.entries.length;
      group.excluded_count = group.entries.filter((entry) => entry.excluded).length;
      group.event_ids = visible.map((entry) => entry.event_id).filter(Boolean);
      group.first_available_at = visible.map((entry) => entry.first_available_at).filter(Boolean).sort()[0] || null;
      group.daily_confirmed = visible.some((entry) => entry.daily_confirmed);
      group.visible = visible.length > 0;
      if (!group.visible) continue;
      const buying = group.action === 'BUY', source = group.kind === 'source_reference';
      const letter = buying ? 'B' : 'S';
      markers.push({id:group.id, time:group.time, position:buying ? 'belowBar' : 'aboveBar',
        color:buying ? up : down,
        shape:buying ? 'arrowUp' : 'arrowDown',
        text:group.kind === 'method_reference' ? `法${letter}` : source ? `${({structure:'结',wyckoff:'量',ict:'ICT',ma:'均'})[group.sources[0]] || '源'}${letter}` : `${group.consensus_version === 'reference_position_v1' ? '参' : '共'}${letter}`,
        size:source ? .7 : 1});
    }
    return {markers,mappings,groups,intentCount,deferredCount,ignoredCount,formingProjectedCount,
      intentMarkerCount:groups.filter((group) => group.visible).length};
  }
  function describe(mappings, time, frequency) {
    if (!time) return '点击来源或参考 B/S 及对应 K 线，查看模型与规则依据；悬浮只切换指标与筹码。';
    const items = mappings.filter((item) => item.bar_date === time && item.displayed !== false);
    if (!items.length) return `${time} · 该K线无买卖标记`;
    return items.map((item) => `${item.action === 'BUY' ? '买入' : '卖出'}${item.reference_layer === 'method' ? `${item.row.label || '所选方法'}截止日方向参考（非首次触发、非成交）` : item.reference_layer === 'source' ? `${item.row.source_label || item.source}来源参考` : item.consensus_version === 'reference_position_v1' ? '参考目标变化' : '最终共识参考'} ${item.original_date}${frequency === '日线' ? '' : item.daily_confirmed && item.period_status === 'forming' ? ` · 日线已确认／${frequency}周期形成中` : ` · ${frequency}闭合 ${item.closed_at || '时间待核验'}`}`).join('；');
  }
  const api = {periodKey,build,describe};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.KHQuantMarkers = api;
})(globalThis);
