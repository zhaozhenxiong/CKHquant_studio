"use strict";

// Loaded before app.js. Resolve the workbench formatters only after the first render.
window.CloseDiagnostics = (() => {
  const phases = {raw:"行情", tail:"成交参考", structure:"结构证据", replay:"评分回放", ledger:"交易账本",
    market:"市场", daily:"收盘报告", delivery:"报告交付", personal:"意向组合", stock_score:"个股评分",
    evidence:"结构证据", shadow:"影子策略", fusion:"融合策略", evolution:"自动进化",
    retraining:"专家重训", optimization:"联合优化", confirmation:"独立确认", publication:"策略接管"};
  const states = {ready:"就绪", partial:"部分就绪", blocked:"受阻", missing:"缺记录", pending:"待发布", failed:"失败"};
  function seconds(n) {
    if (!Number.isFinite(n)) return "—";
    if (n >= 3600) return Math.floor(n/3600) + " 小时 " + Math.floor(n%3600/60) + " 分";
    return (n >= 60 ? Math.floor(n/60) + " 分 " : "") + (n%60) + " 秒";
  }
  const memo = new WeakMap();
  const requests = new WeakMap();

  function render(host, html) {
    if (!host?.isConnected || memo.get(host) === html) return;
    const previous = [...host.querySelectorAll("details")].map(d => d.open);
    memo.set(host, html);
    host.innerHTML = html;
    host.querySelectorAll("details").forEach((d,i) => { if (previous[i]) d.open = true; });
    host.hidden = false;
  }

  const card = (title, tag, body, warn=false) =>
    `<div class="panel-head"><h2>${h(title)}</h2><span class="pill${warn ? " warn" : ""}">${h(tag)}</span></div>
    <div class="panel-inset close-review">${body}</div>`;
  const table = (titles, rows) => `<div class="close-scroll" tabindex="0"><table><thead><tr>${
    titles.map(t => `<th>${h(t)}</th>`).join("")}</tr></thead><tbody>${rows.map(cols =>
    `<tr>${cols.map(c => `<td>${h(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;

  function health(data) {
    if (!data?.windows?.length) return card("自动收盘核验","暂无记录","尚无可核验的收盘窗口。",true);
    const metrics = data.windows.map(w => `<div>
      <strong>近 ${count(w.size)} 个交易日 · ${w.passed == null ? "观察中" : w.passed ? "自动完成达标" : "自动完成未达标"}</strong>
      <span>新版已观察 ${count(w.observed)} / ${count(w.size)} 天</span>
      <span>日报就绪 ${count(w.ready)} 天 · 自动 ${count(w.automatic)} 天 · 人工 ${count(w.manual)} 天</span>
      <span>自动重试 ${count(w.retries)} 次 · 失败 ${count(w.failures)} 次</span>
      <span>平均 ${seconds(w.mean_seconds)} · 15 分钟内 ${count(w.timely)} / ${count(w.timed)}</span></div>`).join("");
    const late = data.unaligned?.map(k => phases[k] || k).join("、");
    const times = Object.entries(data.windows.at(-1).durations || {}).map(([k,v]) => h(phases[k] || k) + " " + seconds(v));
    return card("自动收盘核验", data.synchronized ? "当日已对齐" : "当日待核验",
      (late ? `<p>尚待对齐 · ${h(late)}</p>` : "") + `<div class="close-windows">${metrics}</div>
      <p>耗时从成交参考核验到首次完整发布。窗口包含历史记录。新版样本满 5 天后要求全部自动完成，满 20 天后要求至少 19 天自动完成。</p>
      <details><summary>逐日记录与阶段平均耗时</summary>${times.length ? `<p>${times.join(" · ")}</p>` : ""}
      ${table(["交易日","日报","首次耗时","自动任务","人工","其中发布后","恢复","失败","版本数","观察范围","最近异常"],
        data.days.map(d => [d.date,states[d.state] || d.state,seconds(d.latency),count(d.scheduled),count(d.manual),
          count(d.manual_after),count(d.resumed),count(d.failures),count(d.editions),d.monitored ? "新版" : "历史",d.error || "—"]))}</details>`, !data.synchronized);
  }

  function riskCard(r) {
    const total = r?.totals;
    if (!total) return card("ST 历史证据",r?.status === "unverified" ? "核验失败" : "待核验","当前执行版本暂无可核验的证据清单。",true);
    const rows = [["定期调仓",total],["灵活调仓额外日期",r.flexible_coverage],["开盘委托",r.execution_coverage]];
    return card("ST 历史证据",r.status === "completed" ? "对照完成" : "对照受阻",
      `<p>定期调仓缺 ${count(total.unknown)} 条证明，共 ${count(total.batches)} 个沪深批次。只影响风险对照实验。</p>` +
      table(["检查范围","待证明","已警示","普通","应查"],rows.map(([name, row]) => row?.required == null
        ? [name,"待信号核验","—","—","—"] : [name,count(row.unknown),count(row.warning),count(row.ordinary),count(row.required)])) +
      `<p>收盘信号按 15:00 核验，次日开盘委托按 09:30 核验。未知状态不推定为普通股。</p>
       <details><summary>分交易日查看缺口</summary>
       ${table(["日期","市场","待证明","已警示","普通","应查"],r.batches.map(b =>
         [b.date, b.exchange === "SH" ? "沪市" : "深市",count(b.unknown),count(b.warning),count(b.ordinary),count(b.required)]))}
       <p>${h(r.reason || "")}</p><p>研究运行 · ${h(r.run_id)}</p></details>`,r.status !== "completed");
  }

  async function read(host, build, label) {
    if (!host) return;
    const token = {};
    requests.set(host,token);
    try {
      const result = await api("/api/data/diagnostics", {signal: AbortSignal.timeout(12000)});
      if (requests.get(host) === token) render(host, build(result));
    } catch (e) {
      if (requests.get(host) === token) render(host,card(label,"暂不可用",h(e.message),true));
    }
  }

  function monitor(payload) {
    const host = document.getElementById("close-monitor");
    if (!host || !payload || !("close_health" in payload)) return;
    render(host,health(payload.close_health));
    return read(document.getElementById("risk-evidence"),v => riskCard(v.risk),"ST 历史证据");
  }

  function rotation(host, status) {
    const title = "调仓规则对照";
    return read(host, v => {
      const lab = v.lab;
      if (!status?.model_id || !status.package_id || status.model_id !== v.model_id || status.package_id !== v.package_id
          || lab?.status !== "ready") return card(title,"待核验","暂无同版、已核验的对照结果。",true);
      return card(title,"仅开发复验",`<p>${count(lab.profiles.length)} 套规则 · ${count(lab.experiments)} 组实验 ·
        ${count(lab.unique)} 条不同的委托与成交路径。共用冻结评分，独立于接管评估。</p>
        <details><summary>核对收益、换手和重复路径</summary>
        <p>常规与双倍费用均列默认起点。中位收益取双倍费用下 ${count(lab.period)} 个调仓起点。回撤和换手按双倍费用默认起点统计。</p>
        ${table(["规则","常规净收益","双倍净收益","中位收益","回撤","日均换手","退出","成交路径"],lab.profiles.map(r =>
          [r.id + " · " + r.label,...(r.valid ? [pct(r.normal_return),pct(r.net_return),pct(r.median_return),pct(r.drawdown),
           pct(r.turnover),count(r.exits),r.same_as ? "同 " + r.same_as + (r.signals_match ? " · 信号相同" : " · 信号不同") : "独立"] :
          ["未核验","—","—","—","—","—","—"])]))}
        <p>研究运行 · ${h(lab.run_id)}</p></details>`);
    },title);
  }
  return { monitor, rotation };
})();
