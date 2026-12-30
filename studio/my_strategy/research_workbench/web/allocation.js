"use strict";

(() => {
  const host = document.getElementById("page-allocation");
  const active = () => requestedPage() === "allocation";
  const modes = [["multi", "B · 趋势多模态"], ["continuous", "D · 连续趋势融合"]];
  const tabs = [["decay", "评分有效期"], ["returns", "收益归因"], ["decisions", "持仓决策"], ["evolution", "组合进化"]];
  const states = { pending: "等待观察", observing: "观察中", blocked: "观察受阻", ready: "待核验", completed: "观察完成" };
  const action = key => h(({ BUY:"增持", SELL:"卖出", HOLD:"持有" })[key] || key);
  const note = value => `<div class="panel-inset">${h(value)}</div>`;
  const tag = value => `<span class="pill">${h(value)}</span>`;
  const cash = x => Number.isFinite(x) ? x.toLocaleString("zh-CN", {minimumFractionDigits:2, maximumFractionDigits:2}) : "—";
  const rate = value => Number.isFinite(value)
    ? `<span class="alloc-rate" data-dir="${Math.sign(value)}">${value > 0 ? "+" : ""}${pct(value)}</span>` : "—";
  const grid = (cols, rows, plain = 1) => scrollTable(cols.map((c, i) => [c, i < plain ? "nowrap" : "numeric"]), rows);
  const caption = (key, label, options, value) => `<label class="alloc-field">${h(label)}
    <select data-field="${key}">${options.map(([v, t]) =>
      `<option value="${h(v)}"${value === v ? " selected" : ""}>${h(t)}</option>`).join("")}</select></label>`;
  let seq = 0, data, tab = "decay", n = 8, period = "", day = "", stock = "";
  const rotationTab = () => new URLSearchParams(location.hash.split("?")[1]).get("tab") === "rotation";
  const header = (rotation, adaptive = false) => `<div class="page-head alloc-line"><div><h1>组合研究</h1>
    <p>开发期模拟与执行账户分开记录。仅供研究复盘，不提供实盘下单。</p></div>
    <a class="table-button" href="#portfolio">查看执行账户持仓</a></div>
    <nav class="alloc-nav" aria-label="选择研究来源">
      <a class="button" href="#allocation" aria-current="${rotation || adaptive ? "false" : "page"}">持仓构建 · V2</a>
      <a class="button" href="#allocation?tab=rotation" data-report="rotation" aria-current="${rotation ? "page" : "false"}">灵活调仓</a>
      <a class="button" href="#allocation?tab=adaptive" aria-current="${adaptive ? "page" : "false"}">自适应组合 · V3</a>
    </nav>`;
  const head = header(false);
  let study, rotationStatus, arm = "";

  function summary(a, e) {
    const src = e.run_id ? e : a;
    const row = e.selected, obs = e.observation || {}, checks = e.execution_checks;
    const q = e.queue || {};
    const phase = { starting:"正在启动", running:"运行中", stalled:"心跳超时", failed:"重试已用尽",
      pending:"待恢复", interrupted:"已中断", retrying:"等待重试" }[q.state];
    const task = q.action === "advance" ? "推进观察" : "开发实验";
    const queue = phase ? note(task + " · " + phase + " · " + count(q.attempt) + " / " + count(q.max_attempts) +
      " 次" + (q.message ? " · " + q.message : "")) : "";
    const numbers = row ? [["默认起点净收益", pct(row.net_return)], ["默认起点超额", pct(e.proof?.excess)],
      ["默认最大回撤", pct(row.default_drawdown)], ["起点收益中位数", pct(row.median_return)],
      ["超额收益中位数", pct(row.excess)], ["最差起点收益", pct(row.worst_return)]]
      : [["交易日", count(a.sessions)], ["调仓次数", count(a.rebalance_count)],
        ["目标不同", count(a.changed_count) + " 次"], ["替换名额", count(a.replaced_slots) + " / " + count(a.total_slots)]];
    return `<section class="panel alloc-summary"><div class="panel-head">
      <h2>${h(row ? "开发选优 · " + row.name : "趋势方案对照")}</h2>${tag(src.start + " 至 " + src.end)}</div>
      ${metrics(numbers)}
      ${row ? note("双倍成本 · " + count(row.phases) + " 个调仓起点 · 超额以各起点同期沪深 300 为基准。") : ""}
      ${checks ? note("默认起点 " + count(checks.trade_count) + " 笔模拟成交中，风险警示状态未知 "
        + count(checks.fills_with_unknown_risk_warning_status) + " 笔，可能涉及价格边界 "
        + count(checks.fills_at_possible_risk_warning_boundary) + " 笔。两段期末估值滞后合计 "
        + count(checks.stale_positions_at_end) + " 条。") : ""}
      ${row ? `<div class="alloc-watch alloc-line"><strong>独立观察 · ${h(states[obs.status] || "尚未开始")}</strong>
        <span>${count(obs.sessions)} / ${count(obs.required_sessions)} 个交易日</span>
        <span>${count(obs.cycles)} / ${count(obs.required_cycles)} 个调仓周期</span>
        ${obs.first_possible_session ? `<span>最早第 ${count(obs.first_possible_session)} 个交易日完成</span>` : ""}
        ${Number.isFinite(obs.net_return) ? `<span>前向双倍成本 · 入选 ${pct(obs.net_return)} · 原方案 ${pct(obs.baseline_return)}</span>` : ""}
        ${obs.start ? `<span>${h(obs.start)} 起${obs.end ? "，截至 " + h(obs.end) : ""}</span>` : ""}
        ${obs.message ? `<span>${h(obs.message)}</span>` : ""}</div>${queue}` : ""}</section>`;
  }

  // Both arms use the same signed scale, with a visible zero line. Missing points stay missing.
  function decay(a) {
    const decayRows = modes.map(([key]) => arr(a.decay[key]));
    const top = row => arr(row?.top).find(t => t.n === n) || {};
    const options = [...new Set(decayRows.flat().flatMap(r => arr(r.top).map(t => t.n)))].sort((x, y) => x - y);
    if (!options.length) return empty("暂无评分对照", "未找到可核验的前列股票收益。");
    if (!options.includes(n)) n = options[0];
    const horizons = [...new Set(decayRows.flat().map(r => r.horizon))].sort((x, y) => x - y);
    const scale = Math.max(1e-8, ...decayRows.flat().map(r => Math.abs(top(r).excess || 0)));
    const bars = horizons.map(d => `<div class="alloc-bars"><b>${count(d)} 日</b>${decayRows.map((rows, i) => {
      const v = top(rows.find(r => r.horizon === d)).excess;
      const width = Number.isFinite(v) ? 50 * Math.abs(v) / scale : 0;
      return `<span>${i ? "D" : "B"}</span><div><i style="left:${v < 0 ? 50 - width : 50}%;width:${width}%"></i></div>
        <strong>${rate(v)}</strong>`;
    }).join("")}</div>`).join("");
    const control = caption("n", "候选范围", options.map(v => [v, "前 " + count(v) + " 名"]), n);
    const details = horizons.flatMap(d => decayRows.map((rows, i) => {
      const r = rows.find(row => row.horizon === d), t = top(r);
      return [count(d) + " 日", i ? "D" : "B", decimals(r?.rank_ic, 4), decimals(r?.icir), decimals(r?.rank_stability),
        count(r?.ic_days), rate(t.excess), rate(t.vs_index), pct(t.win_rate), count(t.count), count(t.missing)];
    }));
    const arms = {legacy:"A · 旧版", multi:"B · 多模态", guarded:"C · 质量控制", continuous:"D · 连续融合", off:"E · 关闭趋势"};
    const grouped = Object.entries(arms).filter(([k]) => arr(a.decay[k]).length).map(([k, label]) =>
      [label, ...horizons.map(d => rate(top(a.decay[k].find(r => r.horizon === d)).excess))]);
    const regimes = modes.flatMap(([key, label]) => arr(a.decay[key]).flatMap(r =>
      Object.entries(r.by_state || {}).map(([state, result]) =>
        [label, state, count(r.horizon), count(result.days), decimals(result.ic, 4), rate(result.top8)])));
    return panel("原始评分 · 前列股票平均超额收益",
      `<div class="alloc-keys">${modes.map(([, label]) => `<b>${label}</b>`).join("")}</div>
       <div class="alloc-chart">${bars}</div>` +
      note("以次日开盘为起点，按所示交易日数持有至开盘。相对当日同池均值，未扣费。中线为零，左负右正。"), control)
      + panel("五组前列超额对照", grid(["方案", ...horizons.map(d => count(d)+" 日")], grouped), tag("前 " + count(n) + " 名"))
      + panel("排名与收益明细", grid(["持有期","方案","Rank IC","ICIR","排名稳定性","IC 天数","较同池","较基准","胜率","有效股票日","缺标签"],
        details, 2) + note("胜率统计前列股票跑赢当日同池均值的比例。排名稳定性衡量间隔相应交易日的评分排序相关性。"), tag("前 " + count(n) + " 名"))
      + (regimes.length ? panel("不同市场状态下的评分表现", grid(["方案","市场状态","持有期（日）","有效天数","Rank IC","前 8 超额"], regimes, 2),
        tag("固定前 8 名")) : "");
  }

  function layers(arms) {
    const legs = [["top","前 8 名理论贡献"],["selection","限额筛选"],["weight","权重与留现"],["execution","隔夜与执行"],
      ["fees_return","交易费用"],["slippage_return","模拟滑点"]];
    const split = [["overnight","原持仓隔夜"],["rejected","拒单"],["partial","部分成交"],["unpriced","目标缺价"],["residual","取整与开盘价差等"]];
    const values = (key, attr) => modes.map(([mode]) => arms[mode]?.[attr]?.[key]);
    const row = (name, [b,d]) => [name,rate(b),rate(d),rate(Number.isFinite(b) && Number.isFinite(d) ? d - b : null)];
    const table = rows => grid(["收益分项","B · 趋势多模态","D · 连续趋势融合","D − B"], rows);
    return table([...legs.map(([k, name]) => row(name, values(k, "layers"))),
      row("<b>模拟净收益</b>", modes.map(([mode]) => arms[mode]?.net_return))]) +
      (arms.multi?.execution_breakdown ? `<details class="alloc-split"><summary>查看隔夜与执行分项</summary>
        ${table(split.map(([k, name]) => row(name, values(k, "execution_breakdown"))))}</details>` : "");
  }

  function attribution(a) {
    const stats = modes.map(([key, label]) => {
      const r = a.arms[key] || {};
      return [label, rate(r.net_return), pct(r.target_exposure), pct(r.actual_exposure), count(r.underinvested),
        cash(r.fees), cash(r.slippage), count(r.rejected), count(r.partial), count(r.boundary_fills), count(r.stale_end)];
    });
    const summary = panel("原始 B、D 方案 · 从前列股票到净收益",
      note("归因使用两套原始趋势方案的固定组合规则。" + (data.evolution?.run_id ? "上方入选方案的模拟持仓见「持仓决策」。" : "")) + layers(a.arms)
      + note("全期按各调仓段期初净值加权。前 8 名按 95% 等权预算以次日开盘至区间收盘原价估算，仅供归因。缺价部分按留现处理。"), tag("双倍成本"))
      + panel("仓位与成交", metrics([["调仓次数",count(a.rebalance_count)],
      ["目标不同",count(a.changed_count) + " 次"], ["替换名额",count(a.replaced_slots) + " / " + count(a.total_slots)]])
      + grid(["方案","净收益","平均目标仓位","平均实际仓位","目标未满次数","费用（元）","滑点（元）","拒单","部分成交","警示边界成交","期末滞后估值"],stats)
      + note("两组均使用双倍成本。费用和滑点已计入净收益。风险警示边界与估值滞后按方案列示。"), tag("B 与 D 对照"));
    const periods = arr(a.periods);
    const r = periods.find(p => p.signal_date === period) || periods.find(p => p.added?.length) || periods[0];
    if (!r) return summary + empty("暂无调仓记录", "未找到该开发期两组方案的目标持仓。");
    period = r.signal_date;
    const labels = periods.map(p => [p.signal_date, p.signal_date + (p.added?.length ? " · 新增 " + count(p.added.length) + " 只" : p.changed ? " · 目标调整" : " · 相同")]);
    const targets = modes.map(([key]) => arr(r[key]?.targets));
    const symbols = [...new Set(targets.flat().map(t => t.stock))];
    const compared = symbols.map(s => {
      const [b, d] = targets.map(ts => ts.find(t => t.stock === s));
      return [h(s), !b ? tag("D 新增") : !d ? tag("D 移出") : "共同",
        ...[b, d].flatMap(t => [count(t?.rank), decimals(t?.score, 4), pct(t?.weight), cash(t?.pnl)])];
    });
    const missing = [...new Set(modes.flatMap(([key]) => arr(r[key]?.unpriced)))];
    return summary + panel("逐期调仓对照", metrics([["区间结束", r.end_date],
      ["B 区间净收益", pct(r.multi?.net_return)],["D 区间净收益", pct(r.continuous?.net_return)]])
      + `<details class="alloc-split"><summary>查看本期收益分项</summary>${layers(r)}</details>`
      + (missing.length ? note("理论对照缺价 · " + missing.join("、")) : "")
      + grid(["股票","目标变化","B 排名","B 评分","B 权重","B 损益（元）","D 排名","D 评分","D 权重","D 损益（元）"], compared, 2)
      + note("比较信号日收盘确定的目标，最早次日开盘成交。个股损益包含区间内隔夜、费用和浮动盈亏，仅展示两组目标的并集。"),
      caption("period", "调仓信号日", labels, period));
  }
  function decisions(e) {
    const all = arr(e.decisions).length ? e.decisions : arr(e.holdings);
    const ledger = e.settlements || {};
    const dates = [...new Set([...all.map(row => row.date), ...Object.keys(ledger)])].sort().reverse();
    if (!dates.length) return empty("暂无持仓决策", "该研究方案尚未生成可核验的模拟持仓。");
    if (!dates.includes(day)) day = dates[0];
    const visible = all.filter(row => row.date === day);
    const button = code => `<button type="button" class="table-button" data-stock="${h(code)}"
      aria-pressed="${stock === code}" aria-label="复盘 ${h(code)}">${h(code)}</button>`;
    const records = arr(ledger[day]);
    const settled = (d, s) => arr(ledger[d]).find(row => row.stock === s);
    const fills = records.filter(r => r.quantity);
    const signed = quantity => quantity ? (quantity > 0 ? "+" : "") + count(quantity) : "—";
    const rows = visible.map(row => [button(row.stock), action(row.action), count(row.entry_rank), count(row.rank),
      decimals(row.score, 4), count(row.days), count(row.shares), pct(row.weight), pct(row.target_weight),
      cash(settled(day, row.stock)?.pnl), h(row.reason)]);
    const entries = fills.length ? grid(["股票","信号日","成交变动（股）","成交价","费用（元）","日末股数","当日损益（元）"],
      fills.map(r => [button(r.stock), h(r.signal_date), signed(r.quantity), decimals(r.price,4), cash(r.fee), count(r.shares), cash(r.pnl)]), 2)
      : note("当日无模拟成交。");
    const table = panel("开发期模拟持仓",
      note("默认起点 · 双倍成本。点击代码复盘近 30 个开发交易日，收盘决策最早次日开盘执行。") +
      grid(["股票","决策","买入排名","当日排名","评分","持有天数","股数","实际仓位","目标仓位","当日损益（元）","依据"], rows, 2) +
      (visible.some(row => row.score == null || row.rank == null) ? note("评分或排名为 — 表示当日没有对应记录，不沿用旧值。") : ""),
      caption("day", "记录日期", dates.map(d => [d,d]), day))
      + (ledger[day] ? panel("当日成交与结算", entries + note("股数增加为买入，减少为卖出。当日损益含市值变化和交易现金流，包含已卖清的持仓。"),
        tag("全组合当日损益 " + cash(records.reduce((sum, r) => sum + r.pnl, 0)) + " 元")) : "");
    if (!stock) return table;
    const recent = dates.filter(d => d <= day).map(d =>
      [d, all.find(row => row.stock === stock && row.date === d), settled(d, stock)]).filter(([,row,fill]) => row || fill);
    const entry = recent.find(([,row]) => row?.entry_date)?.[1].entry_date;
    return table + panel(stock + " · 截至 " + day,
      grid(["日期","收盘决策","评分","排名","当日成交（股）","收盘股数","实际仓位","目标仓位","当日损益（元）","估值日","依据"],
        recent.map(([d,row,fill]) => [h(d),action(row?.action),decimals(row?.score, 4),count(row?.rank),signed(fill?.quantity),
          count(fill?.shares ?? row?.shares),pct(row?.weight),pct(row?.target_weight), cash(fill?.pnl),h(fill?.mark_date),h(row?.reason)]), 2)
      + note("仅显示归档中包含该股票的记录。估值日早于记录日时使用账本内的滞后估值。"), entry ? tag("最近买入日 " + entry) : "");
  }

  function evolution(e) {
    const leader = e.selected, baseline = e.baseline;
    const recipe = r => {
      const p = r?.params || {}, policy = p.policy || {};
      const weights = {W0:"等权", W1:"等权递补", W2:"排名加权", W3:"置信度加权", W4:"逆波动率", W5:"排名与逆波动率"};
      const exit = {rank:"连续两日跌出前 " + count(policy.exit_rank) + " 名", score:"连续两日低于 " + decimals(policy.score_floor),
        trend:"评分下降且趋势分低于 " + decimals(policy.trend_floor), time:"持有满 " + count(policy.exit_days) + " 日",
        trailing:"峰值回撤达 " + pct(policy.drawdown_limit), volatility:"波动率达 " + pct(policy.volatility_limit), risk:"高波动普跌"};
      const proceeds = {cash:"保留现金", replace:"补入候选", redistribute:"分配给其余持仓"};
      const name = r?.description || p.description || r?.name;
      return [text(name).replace(/W[0-5]$/, w => weights[w]), p.retain && "优先保留前 " + count(p.retain) + " 名",
        policy.trend_action === "retain" && "趋势分低于 " + decimals(policy.trend_floor, 2) + " 时取消留仓优先",
        exit[policy.exit_rule] && exit[policy.exit_rule] + " 时减持 " + pct(policy.exit_fraction),
        exit[policy.exit_rule] && proceeds[policy.proceeds]].filter(Boolean).join(" · ");
    };
    const comparison = [baseline, leader].map((r, i) => r && [i ? "开发入选" : "开发基线", h(r.name),
      rate(r.normal_return), rate(r.net_return), pct(r.drawdown), pct(r.worst_drawdown), pct(r.turnover), decimals(r.sharpe, 2),
      rate(r.median_return), rate(r.worst_return)]).filter(Boolean);
    const history = arr(e.history).map(row => [h(row.end), h(row.name), rate(row.net_return), h(row.run_id)]);
    const dimensions = {excess:"超额收益",drawdown:"回撤",sharpe:"夏普",calmar:"卡玛",stability:"起点稳定性",
      regime_win:"市场环境胜率",efficiency:"换手与成本",execution:"成交可执行性"};
    const weights = Object.entries(e.weights || {}).map(([key,v]) => (dimensions[key] || key) + " " + count(v) + "%");
    return panel("参数与成本对照", grid(["角色","方案","常规净收益","双倍净收益","回撤中位","最差回撤","日均换手","夏普中位","起点中位","最差起点"],comparison, 2)
      + note("开发基线 · " + text(recipe(baseline))) + note("开发入选 · " + text(recipe(leader)))
      + note("净收益与换手取默认调仓起点。其余风险和收益分布按双倍成本的各调仓起点统计。开发期选优与独立观察分开核验。"),
      tag(count(e.trials) + " 个方案 · " + count(e.phase_count) + " 次起点试验"))
      + panel("候选方案",
        grid(["方案","资格","综合得分","双倍净收益","超额中位","回撤中位","日均换手","起点数","起点中位","最差起点"],
          arr(e.leaderboard).map(r => [`<details><summary>${h(r.name)}</summary>${h(recipe(r))}</details>`,
            r.eligible ? "合格" : "未通过", decimals(r.score, 2), rate(r.net_return), rate(r.excess), pct(r.drawdown),
            pct(r.turnover), count(r.phases), rate(r.median_return), rate(r.worst_return)]), 2)
        + (weights.length ? note("排名权重 · " + weights.join("，")) : ""), tag("进入复验的方案"))
      + panel("开发选优记录", grid(["开发截至","方案","双倍净收益","运行编号"], history, 2),
        `<a class="table-button" href="#expert">查看模型与训练</a>`);
  }

  function rotationName(r) {
    const ablation = ["固定调仓","仅评分 · 2 日","仅评分 · 3 日","叠加严重走弱","叠加全池排名",
      "叠加前日候选","叠加价格确认","弱市提前确认","标准混合调仓"];
    if (r.id.startsWith("A")) return ablation[Number(r.id.slice(1))];
    if (r.id.startsWith("P")) return "每 " + count(r.period) + " 日定期调整";
    const labels = {weak_score:"一般分", severe_score:"严重分", weak_rank:"一般排名", severe_rank:"严重排名",
      weak_days:"一般天数", severe_days:"严重天数", limit:"每日上限", cooldown:"冷却期", min_hold:"最短持有",
      gap:"最低分差", trend:"价格确认", adaptive:"弱市提前确认"};
    const defaults = study.leaderboard.find(row => row.id === "A8").policy;
    return Object.entries(labels).filter(([k]) => defaults[k] !== r.policy[k]).map(([k,label]) =>
      label + (r.policy[k] === true ? "" : " " + (k.endsWith("_rank") ? pct(r.policy[k]) : r.policy[k]))).join(" · ");
  }

  function rotationRule(r) {
    const p = r.policy;
    if (!p) return "固定基准每 " + count(r.period) + " 个交易日整体调整。";
    const weak = (label,key) => label + "连续 " + count(p[key+"_days"]) + " 日低于 " + decimals(p[key+"_score"],2)
      + (p.use_rank ? " 且排名落在全池前 " + pct(p[key+"_rank"]) + " 之外" : "");
    return [weak("一般走弱", "weak"), p.use_severe && weak("严重走弱", "severe"),
      p.trend && "需收盘价低于前一日", p.adaptive && "上涨占比低于 40% 时一般确认期缩短一天，最少两日",
      "最短持有 " + count(p.min_hold) + " 日", "每日最多换 " + count(p.limit) + " 只",
      "冷却 " + count(p.cooldown) + " 日", "替代股最低分差 " + decimals(p.gap, 2),
      p.prior_fraction < 1 && "替代股前日须在全池前 " + pct(p.prior_fraction)].filter(Boolean).join("。") + "。";
  }

  function verdict(r,b) {
    if (!r.policy) return "原策略对照";
    if (study.status === "archived") return "历史研究仅供复盘，未用于当前接管。";
    if (r.eligible) return r.id === study.selected ? "开发入选，接管另需独立验证" : "通过开发对照，未入选";
    const tests = {net_return:"双倍净收益", normal_return:"常规净收益", median_return:"收益中位",
      worst_return:"最差收益", drawdown:"回撤中位", default_drawdown:"默认起点回撤"};
    const worse = Object.entries(tests).filter(([key]) => r[key] < b[key]).map(([,name]) => name);
    return [!r.valid && "执行核验未通过", !r.exits && "没有完整退出",
      (r.period !== b.period || r.policy.weak_days > 3 || r.policy.severe_days !== 2) && "仅供敏感性分析",
      r.score <= b.score && "综合得分未超过基准", worse.length && worse.join("、") + "弱于基准"].filter(Boolean).join("。");
  }

  function rotationDetail(r,b) {
    const select = caption("arm", "对照方案", study.leaderboard.filter(x => x.policy)
      .map(x => [x.id, x.id + " · " + rotationName(x)]), r.id);
    const link = new URLSearchParams({rag_model:study.model_id, rebalance:"hybrid", compare:"1",
      period:String(r.period), policy:JSON.stringify(r.policy)});
    const both = [b,r];
    const titles = ["方案","周期","常规净收益","双倍净收益","收益中位","最差收益","回撤中位","夏普中位","完整退出"];
    const compare = both.map(x => [h(x.id), count(x.period)+" 日", rate(x.normal_return), rate(x.net_return),
      rate(x.median_return), rate(x.worst_return), pct(x.drawdown), decimals(x.sharpe,2), count(x.exits)]);
    const risk = both.map(x => [h(x.id), pct(x.default_drawdown), pct(x.worst_drawdown), pct(x.turnover),
      cash(x.fees), cash(x.slippage), pct(x.execution), count(x.exit_requests - x.exits)]);
    const lines = r.returns.map((v,i) => [count(i), rate(b.returns[i]), rate(v),
      rate(Number.isFinite(b.returns[i]) && r.period === b.period ? v - b.returns[i] : null)]);
    if (r.period < b.period) b.returns.slice(r.period).forEach((v,i) => lines.push([count(i+r.period),rate(v),"—","—"]));
    const regimes = {up:"上涨", sideways:"震荡", down:"下跌", unclassified:"未分类"};
    const market = Object.keys(r.regimes).map(k => [h(regimes[k] || k),count(r.regimes[k].sessions),
      rate(b.regimes[k]?.net_return), rate(r.regimes[k].net_return)]);
    const difference = key => {
      const points = (r[key] - b[key]) * 100;
      return (points > 0 ? "+" : "") + decimals(points, 2) + " 个百分点";
    };
    const changes = metrics([["双倍净收益差",difference("net_return")],["起点收益中位差",difference("median_return")],
      ["最大回撤中位差",difference("drawdown")],["日均换手差",difference("turnover")]]);
    return panel("灵活调仓对照", changes + grid(titles,compare)
      + note("双倍成本下遍历每个起点，常规成本只核对默认起点。中位和最差值按双倍成本统计。")
      + `<details class="alloc-split"><summary>查看各起点收益</summary>${grid(["起点偏移（日）","A0","对照方案","同周期收益差"],lines)}</details>`
      + note(rotationRule(r))
      + `<div class="alloc-watch alloc-line"><strong>${h(verdict(r,b))}</strong>
        <a class="table-button" href="#backtest?${h(link.toString())}">带入回测</a></div>`, select)
      + panel("风险控制与执行成本",grid(["方案","默认回撤","最差回撤","日均换手","费用（元）","滑点（元）","成交率中位","未完全退出"],risk)
        + note("回撤取各起点的最大回撤。费用和模拟滑点已计入净收益。换手、费用和退出次数取双倍成本默认起点。"))
      + (market.length ? panel("不同市场状态的净收益",grid(["市场状态","交易日","固定调仓","对照方案"],market)
        + note("按上一交易日已知的沪深 300 近 20 日涨跌幅划分，上下边界为 ±5%。仅复合各状态出现当日的净收益。")) : "");
  }

  function rotationResults(r) {
    const scale = Math.max(1e-8, ...r.horizons.map(x => Math.abs(x.mean_excess || 0)));
    const effect = value => {
      if (!Number.isFinite(value)) return "—";
      const width = Math.abs(value) / scale * 50;
      return `<span class="alloc-effect"><span aria-hidden="true"><i data-dir="${Math.sign(value)}"
        style="left:${value < 0 ? 50 - width : 50}%;width:${width}%"></i></span>${rate(value)}</span>`;
    };
    const rows = r.horizons.map(x => [count(x.days)+" 日",effect(x.mean_excess),pct(x.rebound_rate),count(x.improved),
      count(x.count),count(x.missing),count(x.immature)]);
    const status = key => h(({filled:"成交",partial:"部分成交",rejected:"拒单",pretrade_rejected:"交易前拦截"})[key] || key);
    const days = r.horizons.map(x => x.days);
    const detail = r.id === study.focus && study.events.length ? `<details class="alloc-split"><summary>
      查看 ${count(study.events.length)} 次主动退出请求</summary>${grid(["信号日","卖出","结果","计划换入","结果","执行日","触发原因",
        ...days.map(n => n+" 日差")],study.events.map(e => [h(e.date),h(e.stock),status(e.sale),e.replacement ? h(e.replacement) : "留现",
          status(e.buy),h(e.settlement),h(e.reason),...days.map(n => rate(e.outcomes[n]))]),7)}</details>` : "";
    return panel("换仓有效性",metrics([["退出请求",count(r.exit_requests)],["计划替代",count(r.replacement_requests)],
      ["完整退出",count(r.exits)],["未完全退出",count(r.exit_requests-r.exits)]])
      + grid(["退出后","平均收益差","原股反弹率","改善次数","有效样本","缺价","未到期"], rows)
      + note("仅统计非定期调仓日完整退出。按实际成交价至第 N 个交易日收盘，比较替代股与原股的原价收益，未单独扣费。未买入按现金收益 0 计算。未跨折补价。")
      + detail,tag(r.id+" · 双倍成本"));
  }

  function developmentGates(g) {
    if (!g?.metrics?.length) return "";
    return panel("开发期接管门槛", metrics([["同周期可比较",count(g.comparable)],
      ["仅供诊断或证据不足",count(g.diagnostic)],["全部通过",count(g.qualified)]]) +
      note("排除定期基准 A0。可比较方案须与基准同周期、执行核验通过、有完整退出、一般确认不超过 3 日、严重确认 2 日。各项独立计数，未通过数不可相加。") +
      grid(["指标","要求","A0 基准","通过","未通过"],g.metrics.map(m =>
        [h(m.label),m.strict ? "高于基准" : "不低于基准",m.key === "score" ? decimals(m.baseline,2) :
          pct(m.baseline),count(m.passed),count(m.failed)]),2));
  }

  function renderRotation() {
    const prefix = header(true);
    if (!study?.leaderboard?.length) {
      host.innerHTML = prefix + empty(study?.status === "blocked" ? "调仓核验未通过" : "调仓研究进度", rotationStatus?.message || study?.message || "暂无已发布的同版研究。")
        + '<a href="#expert?tab=evolution">查看模型与训练</a>';
      return;
    }
    const rows = study.leaderboard, b = rows.find(r => r.id === "A0");
    const r = rows.find(x => x.id === arm && x.policy) || rows.find(x => x.id === study.focus);
    arm = r.id;
    const archived = study.status === "archived";
    const decision = archived ? "旧版归档 · 待重新验证" : study.eligible ? "开发入选 " + study.selected : "已完成 · 无入选";
    const execution = ({fixed:"定期调仓",hybrid:"混合调仓"})[rotationStatus.execution] || "待核验";
    const leaderboard = rows.map(x => [x.policy ? `<button type="button" class="table-button" data-arm="${h(x.id)}"
        aria-pressed="${x.id === arm}">${h(x.id)}</button>` : h(x.id), h(rotationName(x)),
      !x.policy ? "基准" : archived ? "归档" : x.id === study.selected ? "入选" : x.eligible ? "通过" :
        x.period !== b.period || x.policy.weak_days > 3 || x.policy.severe_days !== 2 ? "仅诊断" : "未通过",decimals(x.score,2),rate(x.net_return),
      rate(x.median_return),pct(x.drawdown),pct(x.turnover),count(x.phases)]);
    host.innerHTML = prefix + panel("执行策略 · 开发复验",
      metrics([["评分版本",study.model_id],["研究方案",count(study.trials)],["起点与费用试验",count(study.experiments)],
        ["开发区间",study.start && study.end ? study.start+" 至 "+study.end : "两个开发折"]])
      + note("收盘账户执行 " + execution + "。" + (rotationStatus.message || "") +
        (!archived && !study.eligible ? "默认展示 " + study.focus + " 作为诊断对照，未入选。" : ""))
      + note("使用正式策略冻结的评分和交易成本。与 V2 持仓构建实验分开评估。通过开发复验后仍需独立观察。"),tag(decision))
      + (archived ? "" : developmentGates(study.gates))
      + '<div id="rotation-lab" hidden></div>'
      + rotationDetail(r,b) + rotationResults(r)
      + panel("综合策略与参数实验",note("点击方案编号切换上方对照。A 逐项拆分规则，S 检查参数敏感性，P 改变周期，J 联合测试。")
        + grid(["方案","与标准方案的差异","开发核验","得分","双倍净收益","收益中位","回撤中位","日均换手","起点数"],leaderboard,3)
        + note("综合得分按超额、回撤、夏普、卡玛、起点稳定性、市场状态胜率、交易效率和可执行性加权。第一名仍须通过历史验证门槛。"))
      + `<div class="alloc-source">研究运行 · ${h(study.run_id)} · <a href="#expert?tab=evolution">查看自动验证</a></div>`;
    if (!archived) window.CloseDiagnostics?.rotation?.(document.getElementById("rotation-lab"), rotationStatus);
  }

  function render() {
    const a = data.attribution || {}, e = data.evolution || {};
    const message = arr(data.warnings).map(w => `<div role="status" class="notification error">${h(w)}</div>`).join("");
    if (!a.run_id && !e.run_id) {
      host.innerHTML = head + message + empty("暂无可展示的开发结果", "完成组合归因或组合选优后，刷新此页即可查看。");
      return;
    }
    const allowed = key => ["decay", "returns"].includes(key) ? a.run_id : e.run_id;
    if (!allowed(tab)) tab = a.run_id ? "decay" : "evolution";
    const controls = tabs.map(([key, label]) => `<button type="button" class="button" data-report="${key}"
      aria-pressed="${tab === key}" ${allowed(key) ? "" : "disabled"}>${label}</button>`).join("");
    const missing = !a.run_id ? "同一开发轮次的归因结果尚不可用。" : !e.run_id ? "组合选优尚未发布，持仓决策和组合进化待核验。" : "";
    const src = `<details class="alloc-source"><summary>研究来源</summary>
      <p>开发运行 · ${h(e.development_id || a.development_id)}</p>
      <p>归因运行 · ${h(a.run_id)}</p><p>选优运行 · ${h(e.run_id)}</p></details>`;
    const content = {decay, returns:attribution, decisions, evolution}[tab](["decay","returns"].includes(tab) ? a : e);
    host.innerHTML = head + message + summary(a, e)
      + `<div class="alloc-nav" role="group" aria-label="组合研究报告">${controls}${h(missing || " ")}</div>` + content + src;
  }

  async function load() {
    if (!active()) return;
    const token = ++seq;
    const route = new URLSearchParams(location.hash.split("?")[1]);
    if (route.getAll("tab").includes("adaptive") || route.has("arm")
        || route.getAll("run").some(id => id.includes("-adaptive-evolution-"))) {
      host.innerHTML = header(false, true);
      return window.AdaptiveReplay.allocation(host, route);
    }
    const rotation = rotationTab();
    if (route.get("tab") === "evolution") tab = "evolution";
    host.innerHTML = header(rotation) + '<p role="status">正在核对开发期账本与研究版本…</p>';
    try {
      if (rotation) {
        const next = await api("/api/rotation");
        if (token !== seq || !active() || !rotationTab()) return;
        if (study?.run_id !== next.study?.run_id) arm = "";
        rotationStatus = next;
        study = next.study;
        renderRotation();
        return;
      }
      const next = await api("/api/allocation");
      if (token !== seq || !active()) return;
      if (data?.evolution?.run_id !== next.evolution?.run_id) day = stock = "";
      if (data?.attribution?.run_id !== next.attribution?.run_id) period = "";
      data = next;
      render();
    } catch (error) {
      if (token === seq && active()) host.innerHTML = header(rotation) + empty("组合研究暂时不可用", error.message);
    }
  }

  host.addEventListener("change", event => {
    const {value, dataset} = event.target;
    if (dataset.field === "arm") {
      arm = value;
      renderRotation();
      host.querySelector('[data-field="arm"]')?.focus({preventScroll:true});
      return;
    }
    if (dataset.field === "n") n = Number(value);
    else if (dataset.field === "period") period = value;
    else if (dataset.field === "day") { day = value; stock = ""; }
    else return;
    render();
    host.querySelector(`[data-field="${dataset.field}"]`)?.focus({preventScroll:true});
  });
  host.addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button) return;
    if (button.dataset.arm) {
      arm = button.dataset.arm;
      renderRotation();
      const select = host.querySelector('[data-field="arm"]');
      select?.focus({preventScroll:true});
      select?.closest(".panel")?.scrollIntoView({block:"start"});
      return;
    }
    const {report, stock: code} = button.dataset;
    if (report) tab = report;
    else if (code) stock = stock === code ? "" : code;
    else return;
    render();
    host.querySelector(report ? `[data-report="${tab}"]` : `[data-stock="${CSS.escape(code)}"]`)?.focus({preventScroll:true});
    if (stock && code) host.querySelector(".panel:last-of-type")?.scrollIntoView({block:"start"});
  });
  window.addEventListener("hashchange", load);
  document.getElementById("refresh").addEventListener("click", load);
  load();
})();
