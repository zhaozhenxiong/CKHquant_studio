/* Point-in-time controls shared by the price chart and the score panel. */
"use strict";
window.ScoreContext = (() => {
  function report(q) {
    if (!q.get("report_run")) return null;
    return {run:q.get("report_run"), account:q.get("report_account"), date:q.get("report_date")};
  }
  function rank(r) {
    if (!Number.isFinite(r?.rank)) return "—";
    return r.rank_to > r.rank_from ? r.rank + "（并列 " + r.rank_from + "–" + r.rank_to + "）" : String(r.rank);
  }
  function change(row, key) {
    const value=row?.[key];
    if (!Number.isFinite(value)) return '<span class="score-missing">'+h(row?.comparison_reason||"暂无对照")+'</span>';
    if (!value) return "持平";
    const up=value>0;
    const amount=key==="rank_change" ? (up?"↑":"↓")+Math.abs(value).toLocaleString("zh-CN")
      : (up?"+":"−")+(Math.abs(value)<.00005?"&lt;0.0001":Math.abs(value).toFixed(4));
    return '<span class="'+(up?"rv-pos":"rv-neg")+'">'+amount+'</span>';
  }
  function calendar(data, date, describeDay) {
    const c=data.coverage;
    if (!c?.sessions?.length) return "";
    const gaps=new Map((c.gaps||[]).map(v=>[v.date,v]));
    const categories={valid:"已评分",verification:"价格或成交校验",warmup:"预热",no_close:"无收盘",outside:"窗口外",other:"其他"};
    const counts={},months=new Map();
    for(const d of c.sessions){
      const missing=gaps.get(d),key=missing?.kind||"valid",month=d.slice(0,7);
      counts[key]=(counts[key]||0)+1;
      if(!months.has(month))months.set(month,[]);
      const text=[d,missing?.label||"已评分",describeDay?.(d)].filter(Boolean).join(" · ");
      months.get(month).push('<button type="button" data-score-day="'+h(d)+'" data-kind="'+h(key)+'" aria-pressed="'+
        (d===date)+'" title="'+h(text)+'" aria-label="'+h(text)+'">'+h(d.slice(-2))+'</button>');
    }
    const legend=Object.entries(categories).filter(([k])=>counts[k]).map(([k,v])=>
      '<span data-kind="'+k+'">'+v+' '+counts[k]+'</span>').join("");
    const sections=[...months].map(([m,days])=>'<div class="score-month"><time>'+h(m)+'</time><div>'+days.join("")+'</div></div>').join("");
    const audit=data.price_audit;
    return '<details class="score-calendar"><summary>交易日覆盖日历 · '+c.expected+' 日</summary>'+
      '<div class="score-legend">'+legend+'</div><div class="score-months">'+sections+'</div>'+
      (audit?'<p class="rv-note">独立价格核验仅说明缺口，不替换归档评分。核验版本 '+h(audit.snapshot_id)+'</p>':"")+'</details>';
  }
  function contributions(factors) {
    const series=factors.map(([name,value,weight,contribution])=>[name,Number.isFinite(contribution)?contribution:
      weight===0?0:Number.isFinite(weight)&&Number.isFinite(value)?weight*value:null]).filter(([,n])=>Number.isFinite(n));
    if (!series.length) return "";
    return '<div class="score-contribution">'+series.map(([name,v])=>
      '<div><span>'+h(name)+'</span><meter min="0" max="1" value="'+Math.abs(v)+'" aria-label="'+h(name)+'贡献绝对值"></meter><b>'+decimals(v,4)+'</b></div>').join("")+'</div>';
  }
  return {report,rank,change,calendar,contributions};
})();
