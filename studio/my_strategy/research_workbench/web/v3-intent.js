/* Versioned personal accounts, separate from V3 execution. Loaded before the shared workbench. */
(() => {
  "use strict";
  const endpoint = "/api/v3/intent";
  const modes = {track:"模拟跟踪", manual:"手工持仓", backtest:"历史试算"};
  const policies = {equal:"等权", weight:"指定权重", model:"按正式评分排名"};
  const actionLabels = {create:"新建组合", allocate:"调整持仓", flow:"出入金", rename:"修改名称",
                        archive:"归档组合", restore:"恢复组合"};
  const screens = new Map();
  let viewNumber = 0;
  let notice = "";
  const val = (n, fn = num) => n == null || !Number.isFinite(+n) ? "—" : fn(+n);
  const score = n => val(n, x => num(x * 100));
  const button = (key, text, primary = false) =>
    `<button type="button" data-iv="${key}" class="${primary ? "primary" : ""}">${h(text)}</button>`;
  const opt = (value, label, selected) =>
    `<option value="${h(value)}"${value === selected ? " selected" : ""}>${h(label)}</option>`;
  const link = (id, run = "") => "#intent?" + new URLSearchParams({id, ...(run ? {run} : {})});
  const lastItems = c => (c?.events || []).filter(e => e.type === "allocation").at(-1)?.items || [];
  const field = (name, title, value, attrs = "") =>
    `<label>${h(title)} <input name="${name}" value="${h(value)}" ${attrs}></label>`;
  const number = (name, title, value, min, max, step = "any") =>
    field(name, title, value, `required type="number" min="${min}" max="${max}" step="${step}"`);
  const body = (title, headers, rows, empty) => card(title, rows.length ? table(headers, rows) : note(empty));
  const safeStock = r => stockLink(r.stock, r.name || r.stock);

  function controls(data, pinned, readOnly) {
    const c = data.config;
    const current = data.portfolios.find(p => p.id === c?.id);
    const list = data.portfolios.map(p =>
      opt(p.id, p.name + " · " + modes[p.mode] + (p.archived && p.mode !== "backtest" ? " · 已归档" : ""), c?.id)
    ).join("");
    const history = data.history.map(row =>
      opt(row.run, `${row.date} · 第 ${row.revision} 版 · ${row.run.slice(9, 15)}`, pinned)
    ).join("");
    const editable = c && !readOnly && !pinned && c.mode !== "backtest";
    const actions = editable ? current?.archived ? button("restore", "恢复组合")
        : [button("allocate", c.mode === "manual" ? "录入持仓" : "调整持仓"),
           button("flow", "出入金"), button("rename", "修改名称"), button("archive", "归档")].join("") : "";
    return `<div class="toolbar">
      ${list ? `<label>个人组合 <select data-iv-account>${list}</select></label>` : ""}
      ${history ? `<label>账本版本 <select data-iv-history><option value="">最新版本</option>${history}</select></label>` : ""}
      ${pinned ? `<a href="${h(link(c.id))}">返回最新版本</a>` : ""}
      ${!readOnly ? button("create", "新建组合", true) : ""}${actions}
    </div>`;
  }

  function chart(history) {
    const rows = history.filter(x => [x.total_return, x.benchmark_return].every(Number.isFinite));
    if (rows.length < 2) return note("两个收盘日后可查看累计收益曲线。");
    const values = rows.flatMap(x => [x.total_return, x.benchmark_return]);
    const lo = Math.min(0, ...values), hi = Math.max(.001, ...values);
    const y = n => 120 - (n - lo) * 105 / (hi - lo);
    const line = key => rows.map((x,i) =>
      `${(i*692/(rows.length-1)+8).toFixed(2)},${y(x[key]).toFixed(2)}`).join(" ");
    return `<p class="muted">${h(rows[0].date)} 至 ${h(rows.at(-1).date)}　组合实线 · 沪深 300 虚线</p>
      <svg viewBox="0 0 708 130" width="100%" role="img" aria-label="组合和沪深300的累计收益曲线">
        <path d="M8 ${y(0)}H700" stroke="currentColor" opacity=".2"/>
        <polyline points="${line("benchmark_return")}" stroke="currentColor" opacity=".6" stroke-dasharray="6 4" fill="none" stroke-width="1.5"/>
        <polyline points="${line("total_return")}" stroke="var(--main)" stroke-width="2.5" fill="none"/>
      </svg>`;
  }

  function ledger(data, pinned) {
    const c = data.config, r = data.report;
    const failed = data.failure ? note(data.failure.message) : "";
    if (!c) return note(ro ? "暂无个人组合。" : "新建个人组合后，可按收盘价跟踪持仓或录入实际股数。");
    const pending = data.status === "pending" || r && !pinned && data.revision !== r.revision;
    const intro = `<p class="muted">${h(modes[c.mode])} · ${c.mode === "manual" ? "按持仓估值" : h(policies[c.policy])}
      · 第 ${h(data.revision)} 版 · ${c.rebalance ? h(c.rebalance) + " 个交易日调仓" : "按个人指令调整"}
      ${c.note ? "　" + h(c.note) : ""}</p>`;
    const status = failed + (pending ? note("新指令已保存，等待对应交易日核验。已有账本仍显示上次结算结果。") : "");
    if (!r) return intro + status;
    const historical = r.schema !== "v3-personal";
    const context = historical ? "历史封存试算，分数和成交归属于当时版本。"
        : r.protected ? "正式账户处于保护期。V3-04 分数仅供研究，不触发模型调仓。"
        : `参考正式策略 ${r.arm}。个人组合独立模拟，持仓按个人配置管理。`;
    const version = (pinned || data.status === "archived") ? "只读历史 · " : "";
    const summary = metrics([
      ["组合权益", money(r.equity), r.date + " 收盘"],
      ["可用现金", money(r.cash), "仓位 " + pct(r.exposure)],
      ["当日盈亏", money(r.pnl), "当日收益 " + pct(r.net_return)],
      ["累计收益", pct(r.total_return), "最大回撤 " + pct(r.max_drawdown)]
    ]);
    const positions = body("持仓 · " + (r.positions || []).length + " 只",
      ["证券","股数","持仓成本","收盘估值","市值","权重","浮动盈亏",
       historical ? "历史评分" : r.protected ? "V3-04 参考分" : "正式评分", "全池排名"],
      (r.positions || []).map(p => [safeStock(p),h(p.shares),val(p.cost_price),val(p.mark_price),
        money(p.market_value),pct(p.weight),money(p.pnl),score(r.protected ? p.reference_score : p.score),
        h((r.protected ? p.reference_rank : p.rank) ?? "—")]), "当前没有持仓。");
    const plan = r.plan || {};
    const instructions = card(historical || pinned ? "当日预案" : "下一交易日预案",
        note(plan.message || "暂无调仓指令。") + ((plan.items || []).length ?
        table(["证券","动作","当前权重","目标权重","变动股数","依据"],
          plan.items.map(t => [safeStock(t),h(t.action),val(t.weight,pct),val(t.target_weight,pct),
            h(t.delta_shares),h(t.reason || "—")])) : ""));
    const curve = card("累计收益",chart(r.history || []));
    const detail = card("账户核对",table(["项目","金额或收益"],[
      ["持仓市值",money(r.market_value)],["累计盈亏",money(r.total_pnl)],
      ["累计费用",money(r.fees)],["累计滑点",money(r.slippage)],
      ["沪深 300",pct(r.benchmark_return)],["相对沪深 300",pct(r.excess_return)]
    ]));
    const trades = body("模拟成交",["成交日","信号日","证券","方向","数量","成交价","费用"],
        [...(r.trades || [])].reverse().map(t => [h(t.date),h(t.signal_date),safeStock({...t,stock:t.stock||t.symbol}),
          h(({BUY:"买入",SELL:"卖出",REDUCE:"减仓"})[t.action] || t.action),h(t.shares),val(t.price),money(t.fee)]),
        "尚无模拟成交。");
    const history = body("逐日核对", ["交易日","权益","现金","出入金及持仓变动","当日盈亏","当日收益","累计收益"],
        [...(r.history || [])].reverse().map(row => [h(row.date),money(row.equity),money(row.cash),money(row.flow),
          money(row.pnl),pct(row.net_return),pct(row.total_return)]), "尚无日结记录。");
    return intro + status + note(version + context) + summary + positions + instructions +
      `<div class="grid2">${curve}${detail}</div>` + trades + history;
  }

  function holding(item = {}) {
    return `<div class="toolbar" data-iv-row>
      ${field("stock", "证券代码", item.stock || "", 'required pattern="[0-9]{6}[.](SH|SZ|BJ|sh|sz|bj)" placeholder="600000.SH" maxlength="9"')}
      <span data-iv-weight>${number("weight", "权重 %", item.weight == null ? "" : +(item.weight * 100).toFixed(6), .0001, 100)}</span>
      <span data-iv-manual>${number("shares", "股数", item.shares ?? "", 1, 1e9, 1)}
        ${number("cost", "成本价", item.cost ?? "", .000001, 1e7)}</span>
      ${button("remove", "移除")}
    </div>`;
  }

  function fields(form) {
    const manual = (form.elements.mode?.value || form.dataset.mode) === "manual";
    const weighted = !manual && (form.elements.policy?.value || form.dataset.policy) === "weight";
    for (const [key, enabled] of [["weight",weighted],["manual",manual],["policy",!manual]]) {
      form.querySelectorAll("[data-iv-" + key + "]").forEach(el => {
        el.hidden = !enabled;
        el.querySelectorAll("input,select").forEach(input => { input.disabled = !enabled; });
      });
    }
    const cash = form.elements.initial_cash;
    if (cash) cash.min = manual ? "0" : ".01";
  }

  function editor(c, action) {
    const isNew = action === "create";
    let contents = "";
    if (isNew || action === "rename") {
      contents += field("name","组合名称",isNew ? "" : c.name,'required maxlength="40"');
    }
    if (isNew) {
      contents += `<div class="toolbar">
        <label>账户类型 <select name="mode"><option value="track">模拟跟踪</option><option value="manual">手工持仓</option></select></label>
        <span data-iv-policy><label>配置方法 <select name="policy">
          <option value="equal">等权</option><option value="weight">指定权重</option><option value="model">按正式评分排名</option>
        </select></label></span>
        ${number("initial_cash","初始现金（手工账户填剩余现金）",100000,.01,1e10)}
      </div>
      <details><summary>调仓、费用和集中度</summary><div class="toolbar">
        ${number("rebalance","调仓间隔（0 为仅按个人指令）",0,0,1000,1)}
        ${number("fee_bps","佣金（基点）",3,0,500)}
        ${number("slippage_bps","滑点（基点）",5,0,500)}
        ${number("max_weight","单股上限 %",100,.1,100)}
        ${number("industry_limit","行业上限 %",100,.1,100)}
        ${number("cash_buffer","现金预留 %",0,0,99)}
      </div></details>`;
    }
    if (isNew || action === "allocate") {
      const list = isNew ? [{}] : lastItems(c);
      contents += `<p class="muted">填写完整的目标名单。证券代码需要交易所后缀，如 600000.SH。</p>
        <div data-iv-rows>${list.map(holding).join("")}</div>${button("add", "添加证券")}`;
    }
    if (action === "flow") contents += number("amount","金额（转入为正，转出为负）","",-1e10,1e10);
    if (action === "archive") contents += note("归档后停止结算，保留全部历史。恢复时若存在缺失交易日，将暂停续算。");
    if (action === "restore") contents += note("恢复后继续按既有个人配置核对，缺失的交易日不会补做交易。");
    return card(actionLabels[action],
      `<form data-iv-form="${action}" data-mode="${h(c?.mode || "")}" data-policy="${h(c?.policy || "")}">
        ${contents}<p data-iv-error role="alert"></p>
        <div class="toolbar"><button class="primary" type="submit">${isNew ? "创建组合" : "确认" + actionLabels[action]}</button>
        ${button("cancel","取消")}</div>
      </form>`);
  }

  function readForm(form, data) {
    const action = form.dataset.ivForm;
    const c = data.config;
    const body = {action};
    const entries = new FormData(form);
    if (action !== "create") Object.assign(body,{id:c.id,revision:data.revision});
    if (action === "create" || action === "rename") body.name = entries.get("name").trim();
    if (action === "create") {
      body.mode = entries.get("mode");
      body.policy = entries.get("policy") || "equal";
      for (const key of ["initial_cash","rebalance","fee_bps","slippage_bps"]) body[key] = +entries.get(key);
      for (const key of ["cash_buffer","industry_limit","max_weight"]) body[key] = +entries.get(key)/100;
    }
    if (action === "allocate" || action === "create") {
      body.items = [...form.querySelectorAll("[data-iv-row]")].map(row => {
        const item = {stock:row.querySelector("[name=stock]").value.trim().toUpperCase()};
        for (const input of row.querySelectorAll("input[type=number]:enabled")) {
          item[input.name] = +input.value/(input.name === "weight" ? 100 : 1);
        }
        return item;
      });
      if (!body.items.length) {
        if (action === "create") throw Error("至少需要一只证券。");
        if (!window.confirm("本次调整将移出全部证券，确定保留全现金组合吗？")) return null;
        body.confirm_cash = true;
      }
    }
    if (action === "flow") body.amount = +entries.get("amount");
    const signature = JSON.stringify(body);
    if (form.dataset.signature !== signature) {
      form.dataset.request = Array.from(crypto.getRandomValues(new Uint8Array(16)),
        b => b.toString(16).padStart(2,"0")).join("");
      form.dataset.signature = signature;
    }
    body.request_id = form.dataset.request;
    return body;
  }

  function view(el) {
    const root = el.closest("[data-iv-view]");
    const state = root && screens.get(root.dataset.ivView);
    if (!state || !root.isConnected || state.hash !== location.hash) return null;
    return {...state,root};
  }

  document.addEventListener("change", event => {
    const ctx = view(event.target);
    if (!ctx) return;
    const el = event.target;
    if (el.matches("[data-iv-account]")) location.hash = link(el.value);
    if (el.matches("[data-iv-history]")) location.hash = link(ctx.data.config.id, el.value);
    if (el.matches("select[name=policy],select[name=mode]")) fields(el.closest("form"));
  });

  document.addEventListener("click", event => {
    const trigger = event.target.closest("[data-iv]");
    if (!trigger) return;
    const ctx = view(trigger);
    if (!ctx || ctx.readOnly || ro) return;
    const key = trigger.dataset.iv;
    const host = ctx.root.querySelector("[data-iv-editor]");
    const form = host.querySelector("form");
    if (form?.dataset.submitting) return;
    if (key === "cancel") {
      host.replaceChildren();
    } else if (key === "remove") {
      trigger.closest("[data-iv-row]").remove();
    } else if (key === "add") {
      const rows = host.querySelector("[data-iv-rows]");
      if (rows.children.length >= 100) {
        form.querySelector("[data-iv-error]").textContent = "一个组合最多 100 只证券。";
        return;
      }
      rows.insertAdjacentHTML("beforeend", holding());
      fields(form);
      rows.lastElementChild.querySelector("input").focus();
    } else if (Object.hasOwn(actionLabels,key)) {
      host.innerHTML = editor(ctx.data.config, key);
      const active = host.querySelector("form");
      fields(active);
      active.querySelector("input:not([disabled]), button")?.focus();
    }
  });

  document.addEventListener("submit", async event => {
    const form = event.target;
    if (!form.matches("[data-iv-form]")) return;
    event.preventDefault();
    const ctx = view(form);
    if (!ctx || ctx.readOnly || ro || form.dataset.submitting) return;
    const submit = form.querySelector("[type=submit]");
    const error = form.querySelector("[data-iv-error]");
    try {
      const payload = readForm(form, ctx.data);
      if (!payload) return;
      form.dataset.submitting = "true";
      submit.disabled = true;
      error.textContent = "正在保存并核验账户…";
      const result = await api(endpoint, payload);
      if (!view(form)) return;
      notice = "已保存第 " + result.revision + " 版。";
      const target = link(result.id);
      if (target === location.hash) await render();
      else location.hash = target;
    } catch (err) {
      error.textContent = err.message || "保存失败，请核对组合参数。";
    } finally {
      delete form.dataset.submitting;
      submit.disabled = false;
    }
  });

  window.intentView = async function intentView() {
    const q = params(), hash = location.hash;
    const args = new URLSearchParams();
    for (const key of ["id","run"]) if (q.get(key)) args.set(key,q.get(key));
    const pinned = args.get("run") || "";
    const data = await api(endpoint + (args.size ? "?" + args : ""));
    const id = String(++viewNumber);
    const readOnly = Boolean(ro);
    screens.set(id, {hash,data,readOnly});
    if (screens.size > 4) screens.delete(screens.keys().next().value);
    const success = notice;
    notice = "";
    return `<div data-iv-view="${id}">
      ${controls(data, pinned, readOnly)}
      ${success ? note(success) : ""}
      <div data-iv-editor></div>
      ${ledger(data, pinned)}
    </div>`;
  };
})();
