"use strict";

const expertParams = () => new URLSearchParams(location.hash.split("?")[1]);
const expertBayesianMode = () => expertParams().get("mode") === "bayesian";
const expertTrendMode = () => expertParams().get("mode") === "trend";
const expertRerankMode = () => expertParams().get("mode") === "trend_rerank";
const expertStudyMode = () => expertTrendMode() ? "conditioned" : expertRerankMode() ? "rerank" : "off";
const bayesianSearchKind = (kind) => ["joint", "blend_weight"].includes(kind) ? kind : "portfolio";
const expertBayesianSearch = () => bayesianSearchKind(expertParams().get("search"));
const expertTrendKeys = ["atr_period", "multiplier", "atr_method", "ema_period"];
const expertLegacyIndicators = { atr_method: "sma", ema_period: 0 };
const expertRagPanelsEndpoint = "/api/expert/rag-panels";
const expertRagSourceMode = (item) => item.mode === "supertrend" ? "SuperTrend 上行样本" : "普通全样本";
const expertRagScope = (item) => ({main_star: "沪深主板＋科创板", shsz: "沪深主板＋科创板＋创业板", full: "全部合格股"}[item.scope] || item.scope);
const expertRagPeriod = (item) => item.start && item.end ? `${item.start} 至 ${item.end}` : "";
const expertStrategyLabel = (label) => String(label || "").replace(/^RAG · (single|trend|blend_weight|portfolio|joint)(?=[（\s]|$)/,
  (_, variant) => `RAG · ${{single: "单次试验", trend: "趋势训练", blend_weight: "混合权重", portfolio: "组合参数", joint: "联合优化"}[variant]}`);
const expertRagStudyLink = (id, search, blendStudyId) => {
  const query = new URLSearchParams({mode: "bayesian", search, rag_panel: id});
  if (blendStudyId && search === "portfolio") query.set("blend_study", blendStudyId);
  return `#expert?${query}`;
};

function expertPromotionText(configured, enabled, reasons) {
  if (enabled) return "自动晋升已生效";
  const status = configured ? "已勾选，暂未生效" : "自动晋升已关闭";
  return [status, ...(reasons || [])].join(" · ");
}

function expertComparisonText(comparison) {
  if (!comparison) return "";
  const windows = Object.values(comparison.windows || {});
  const first = comparison.start || windows.map(item => item.start).sort()[0];
  const last = comparison.end || windows.map(item => item.end).sort().at(-1);
  const returns = [comparison.candidate_net_return, comparison.incumbent_net_return];
  return [first && last && `${first} 至 ${last}`, comparison.cost === "double" && "双倍成本",
    comparison.compared_incumbent_id && `对手 ${comparison.compared_incumbent_id.slice(0, 12)}`,
    returns.every(Number.isFinite) && `候选 / 对手净收益 ${returns.map(value => (value * 100).toFixed(2) + "%").join(" / ")}`]
    .filter(Boolean).join(" · ");
}

function expertConfirmationText(round) {
  if (!round) return "";
  const release = round.release;
  const state = release?.state || release?.decision;
  if (release?.superseded) return "本轮曾晋升，之后生产已切换版本。";
  if (state) {
    const decision = {activated: "已晋升生产", already_active: "已是当前生产版本", not_replaced: "未达到晋升条件，保留现任",
      preflight_pending:"等待生产交接预检", duplicate:"与现有策略等价，等待新方案",
      promotion_disabled: "确认结束时自动晋升未生效", incumbent_changed: "现任版本已变化，需重新确认", retired: "候选已退役",
      legacy_evidence_only: "旧版证据不能用于晋升", migration_required: "生产策略待迁移", evidence_incomplete: "独立证据不全",
      rolled_back: "已回滚的策略需要重新评估"}[state] || `待核对晋升结果 ${state}`;
    const checks = {cash: "现金", equity: "净值", next_session: "次日成交", no_leakage: "信息时点",
      independent_oos: "独立样本外", risk_constraints: "组合风险"};
    return [decision, release.reason, release.blockers?.map(key => checks[key] || key).join("、"),
      expertComparisonText(release.comparison)].filter(Boolean).join(" · ");
  }
  const observed = round.observed_sessions ?? (typeof round.sessions === "number" ? round.sessions : 0);
  return [round.incumbent_changed && "现任版本已变化，本轮证据不能替换新现任", round.status === "blocked" && "确认受阻",
    round.confirmation_sessions && `独立确认 ${observed}／${round.confirmation_sessions} 日`,
    round.first_session && `首日 ${round.first_session}`, round.through && `记录至 ${round.through}`,
    round.next_session && `下次 ${round.next_session}`,
    round.incumbent_id && `冻结对手 ${round.incumbent_id.slice(0, 12)}`].filter(Boolean).join(" · ");
}

function expertSearchSummary(summary) {
  if (!summary) return "";
  return [Number.isFinite(summary.trials_per_search) && `每次贝叶斯搜索 ${summary.trials_per_search} 组（启动期 ${summary.startup_trials} 组）`,
    `全轮 ${summary.total_trials} 组，去重 ${summary.unique_trials} 组`,
    summary.pruned_duplicates > 0 && `跳过重复抽样 ${summary.pruned_duplicates} 次`,
    Number.isFinite(summary.adaptive_trials) && `累计自适应采样 ${summary.adaptive_trials} 组`,
    Number.isFinite(summary.manual_replayed) && `手动参数复验 ${summary.manual_replayed} 组，跳过 ${summary.manual_skipped} 组`]
    .filter(Boolean).join(" · ");
}

(() => {
  const root = $("#expert-lifecycle");
  const state = $("#expert-lifecycle-state");
  const status = $("#expert-lifecycle-status");
  const controls = $("#expert-lifecycle-controls");
  const trainingEnabled = controls.elements.namedItem("training_enabled");
  const trainingInterval = controls.elements.namedItem("training_interval_sessions");
  const retrain = $("#expert-lifecycle-retrain");
  const recoverReplay = $("#expert-lifecycle-recover-replay");
  const restore = $("#expert-lifecycle-restore");
  const stages = { production: "当前生产", research_only: "研究候选", candidate: "研究候选", validated: "已核验", champion: "生产版本", approved: "已发布", retired: "历史版本",
    production_fallback: "生产回退", blocked: "受阻", failed: "失败", running: "运行中", queued: "已排队", completed: "完成", waiting: "等待资源", idle: "就绪", disabled: "已关闭",
    snapshot: "准备训练快照", freezing: "封存训练数据", training: "完整重训中", scoring: "生成 RAG 评分", preparing: "准备候选",
    waiting_confirmation: "等待独立确认", confirming: "独立确认中", collecting: "收集确认数据", interrupted: "已中断", paused: "已暂停" };
  const actions = { activate: "晋升", activated: "晋升", rollback: "回滚", rolled_back: "回滚", restored: "回滚", migrate: "兼容迁移", imported: "兼容迁移", import_corrected: "迁移身份校正", bootstrap: "初始登记", selected: "研究选优", research_best: "更新研究最优" };
  let timer, request = 0, loaded = false, pending = false, intervalEdited = false, current;
  const visible = () => location.hash.split("?")[0] === "#expert" && !document.hidden;
  const dateText = (value) => typeof value === "string" && value ? value.replace("T", " ") : "—";

  function historyReason(event) {
    const detail = event.details || {};
    const reason = event.reason || detail.reason;
    if (reason === "explicit_initial_import_correction") return "更正初次导入的生产版本身份";
    if (reason) return reason;
    if (detail.policy_version === "round_winner_v1") return "本轮研究第一名通过交接核验";
    if (event.action === "selected" && detail.comparison_id) {
      return event.previous_package_id ? "同口径开发净收益超过原研究版" : "首次通过开发期选优";
    }
    if (event.action === "activated" && detail.comparison_id) return "独立确认通过，双倍成本净收益提高";
    if (event.action === "rolled_back") return "恢复上一版生产策略";
    return {legacy_research: "导入历史研究版", legacy_operational: "导入原生产策略"}[detail.evidence_level]
      || detail.policy_version || detail.evidence_level || "未记录原因";
  }

  function versionCell(title, value) {
    return value ? `<dl class="current-model-identity">${identityMetric(title, value)}</dl>` : "—";
  }

  function modelCard(title, model, selection, note = "") {
    if (!model) return `<div class="lifecycle-model"><span class="lifecycle-label">${h(title)}</span><strong>尚未登记</strong></div>`;
    const id = model.package_id || model.model_id;
    const pinned = selection === "pinned";
    const url = `#backtest?${new URLSearchParams(pinned ? {rag_model: model.model_id, package_id: id} : {selection})}`;
    const link = pinned && !model.model_id ? "回放待就绪" : `<a class="table-button" href="${h(url)}">查看策略回测</a>`;
    const manifest = model.manifest || {};
    const params = manifest.candidate_receipt?.params || model.params || {};
    const legacy = manifest.legacy_release || {};
    const mode = manifest.candidate_receipt?.mode || model.mode || legacy.mode;
    const source = {supertrend: "SuperTrend 上行样本", standard: "普通全样本"}[mode];
    const knn = manifest.blend?.knn_weight_pct ?? params.knn_weight_pct ?? legacy.blend_policy?.knn_weight_pct;
    const rag = manifest.rag?.weight_pct ?? params.rag_weight_pct ?? (legacy.model_id ? 0 : null);
    const portfolio = manifest.portfolio || legacy.portfolio || params;
    const details = [source, Number.isFinite(knn) && `专家内 KNN ${knn}% / 多模态 ${100-knn}%`,
      Number.isFinite(rag) && `RAG ${rag}%`, portfolio.top_n && `最多 ${portfolio.top_n} 只`,
      model.rotation ? "每 5 日轮换 2 个名额，容差 2 个百分点" : portfolio.rebalance_days && `每 ${portfolio.rebalance_days} 交易日调仓`].filter(Boolean).join(" · ");
    const dates = [`${model.rotation ? "原专家" : ""}拟合标签至 ${dateText(model.model_fit_end)}`,
      model.multimodal_fit_end && `多模态拟合标签至 ${dateText(model.multimodal_fit_end)}`, `评分至 ${dateText(model.score_end)}`,
      model.replay_end && model.replay_end !== model.score_end && `可回测至 ${model.replay_end}`].filter(Boolean).join(" · ");
    const stage = stages[model.status || model.stage] || model.status || model.stage || "已登记";
    return `<div class="lifecycle-model"><span class="lifecycle-label">${h(title)}${stage !== title ? `<small>${h(stage)}</small>` : ""}</span>
      <strong>${h(expertStrategyLabel(window.AdaptivePortal?.label(model) || model.label || model.name || id))}</strong>
      ${details ? `<span class="field-help">${h(details)}</span>` : ""}
      <span class="field-help">${h(dates)}</span>
      ${model.coverage_reason ? `<span class="field-help">${h(model.coverage_reason)}</span>` : ""}
      <div class="lifecycle-model-actions">${link}${id ? `<dl class="current-model-identity">${identityMetric("版本", id)}</dl>` : ""}</div>
      ${note ? `<p class="field-help">${h(note)}</p>` : ""}</div>`;
  }

  function render(data) {
    current = data;
    const training = data.training || {};
    const policy = data.policy || {};
    const source = data.source_expert || {};
    const optimization = data.optimization || {};
    const candidate = data.latest_candidate;
    const round = data.confirmation || {};
    const confirmation = expertConfirmationText(round);
    const direct = data.direct?.enabled ? data.direct : null;
    const promotion = direct ? "研究最优 · " + window.RoundWinner.status(direct) : expertPromotionText(policy.configured, policy.enabled, policy.disabled_reasons);
    const queue = arr(round.manual_queue);
    const pendingTrials = queue.filter(item => item.state === "pending").length;
    const decision = data.candidate_replay?.decision;
    const researchDecision = {selected: "已选为研究最优", already_selected: "已是研究最优", not_replaced: "研究最优保留原版",
      invalid_evidence: "开发证据不全", research_changed: "研究对手已变化", comparison_pending: "等待同口径比较",
      replay_pending: "等待候选回放"}[decision?.state || decision];
    const candidateNote = [decision?.reason || data.candidate_replay?.reason || researchDecision,
      expertComparisonText(decision?.comparison)].filter(Boolean).join(" · ");
    $("#expert-lifecycle-models").innerHTML = direct
      ? modelCard(direct.state === "active" ? "研究最优" : "当前执行版本", data.production, "production", direct.reason)
      : modelCard("当前生产", data.production, "production")
      + modelCard("研究最优", data.research_best, "research_best")
      + (candidate ? modelCard(candidate.rotation ? "重点确认候选" : "本轮确认候选", {...candidate, params: candidate.params || round.selected?.params,
          mode: candidate.mode || round.selected?.mode}, "pinned", candidateNote) : "");
    $("#expert-lifecycle-dates").innerHTML = metricItems([
      ["行情截止", training.market_date], ["训练快照", training.snapshot_date || training.research_snapshot_date],
      ["标签已成熟的信号日", training.label_maturity_date || training.label_maturity_end],
      ["上次重训覆盖至", dateText(training.last_run || training.last_trained_at)],
      ["下次完整训练", dateText(training.next_run || training.next_due)],
    ]);
    const name = stages[training.status] || training.status || "就绪";
    state.textContent = name;
    root.dataset.state = ["blocked", "failed", "interrupted"].includes(training.status) ? "attention" : "ready";
    status.textContent = [training.reason || training.message, training.snapshot_warning,
      source.label ? `生产来源专家 ${source.label}` : "", promotion].filter(Boolean).join(" · ");
    const optimizationNote = $("#expert-lifecycle-optimization");
    const optimizationStates = {preparing: "准备融合候选", submitted: "候选优化已提交", confirming: "融合候选确认中",
      waiting_confirmation: "融合候选待确认", rag_blocked: "融合候选确认受阻", decided: "融合候选已完成比较",
      waiting_publication:"已确认，等待发布", retrying:"等待同日重试", invalidated:"原确认失效，等待新一轮"};
    const progress = optimization.progress;
    optimizationNote.textContent = [optimization.state && (optimizationStates[optimization.state] || stages[optimization.state] || "优化状态待核验"),
      Number.isFinite(progress?.completed) && Number.isFinite(progress?.total) ? `${count(progress.completed)}／${count(progress.total)}` : "",
      optimization.message, confirmation, policy.calendar_warning, round.source_warning,
      round.queued_source_pair && "新重训来源等待下一轮，本轮候选保持冻结", expertSearchSummary(round.search_summary),
      pendingTrials > 0 && `手动参数待复验 ${pendingTrials} 组`].filter(Boolean).join(" · ");
    const executionRound = data.production?.run_id || data.production?.manifest?.run_id;
    const sameRound = Boolean(executionRound && round.round_id === executionRound);
    if (direct) optimizationNote.textContent = [direct.reason, optimization.message !== direct.reason && optimization.message,
      Number.isFinite(progress?.completed) && Number.isFinite(progress?.total) ? `${count(progress.completed)}／${count(progress.total)}` : "",
      sameRound && expertSearchSummary(round.search_summary)]
      .filter(Boolean).join(" · ");
    optimizationNote.hidden = !optimizationNote.textContent;
    $("#expert-lifecycle-policy").innerHTML = direct ? metrics([
      ["自动进化", "本轮第一名接管"], ["状态", window.RoundWinner.status(direct)],
      ["执行轮次", executionRound || "待核验"], ["发布后观察", "5 / 10 / 20 交易日"],
    ]) + '<p class="field-help">通过数据、风险和持仓交接核验后直接发布。观察结果仅用于复盘，未经独立样本验证。</p>' : metrics([
      ["晋升政策", policy.id === "quality_rank_v2" ? "质量与风险 v2" : policy.id === "comparable_net_return_v1" ? "同口径净收益 v1" : policy.id || policy.policy_id || policy.version],
      ["晋升设置", policy.configured ? "已勾选" : "已关闭"], ["实际状态", promotion],
      ["比较成本", {normal: "常规成本", double: "双倍成本"}[policy.cost] || policy.cost],
      ["最小收益提升", policy.minimum_gain === 0 ? "严格提高即可" : Number.isFinite(policy.minimum_gain) ? pct(policy.minimum_gain)+" + 交接成本" : "待核验"],
    ]) + [policy.reason, confirmation, policy.calendar_warning, data.rollback?.reason].filter(Boolean)
      .map(line => `<p class="field-help">${h(line)}</p>`).join("");
    if (queue.length) {
      const labels = {pending: "待复验", replayed: "已复验", duplicate: "同源同参数合并复验", rejected: "未纳入"};
      $("#expert-lifecycle-policy").innerHTML += scrollTable([["手动策略包"], [direct && !sameRound ? "历史复验" : "本轮复验"], ["原因"]], queue.map(item => [
        h(item.package_id), h(labels[item.state] || "待核对"), h(item.reason || "—"),
      ]));
    }
    const events = arr(data.events).slice(0, 20);
    $("#expert-lifecycle-events").innerHTML = events.length ? scrollTable([["时间"], ["通道"], ["操作"], ["原版本"], ["新版本"], ["原因或政策"]], events.map((event) => [
      h(dateText(event.created_at || event.at).slice(0,19)), h(event.channel === "production" ? "生产" : "研究"),
      h(actions[event.action] || event.action), versionCell("原版本", event.previous_package_id || event.previous_model_id),
      versionCell("新版本", event.package_id || event.model_id), h(historyReason(event)),
    ])) : '<p class="field-help">尚无生产替换记录。</p>';
    trainingEnabled.checked = training.enabled === true;
    if (!intervalEdited) trainingInterval.value = training.interval_sessions || 5;
    const activeTraining = ["queued", "running", "training", "preparing"].includes(training.status);
    controls.querySelectorAll("input, button").forEach((node) => { node.disabled = pending; });
    retrain.disabled = pending || activeTraining;
    const replay = data.candidate_replay;
    recoverReplay.hidden = !replay?.round_id || !["pending", "blocked"].includes(replay.status);
    recoverReplay.title = replay?.message || replay?.reason || "复用已封存候选，恢复历史回放。";
    const previous = data.rollback;
    restore.hidden = !(previous?.allowed && previous.target_package_id && data.production);
    restore.textContent = restore.hidden ? "恢复上一版生产" : `恢复上一版 · ${previous.label} · ${previous.target_package_id.slice(0, 12)}`;
    restore.title = restore.hidden ? previous?.reason || "" : `恢复 ${previous.target_package_id}`;
    window.ExpertConsole?.lifecycle(data);
    loaded = true;
  }

  async function change(path, body) {
    if (pending) return;
    pending = true;
    clearTimeout(timer);
    controls.querySelectorAll("input, button").forEach((node) => { node.disabled = true; });
    status.textContent = "正在提交设置…";
    try {
      const result = await api(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
      if (body.training_interval_sessions !== undefined) intervalEdited = false;
      await show();
      if (visible() && result.state === "rolled_back") status.textContent = `已恢复生产版本 ${result.label || result.package_id}。`;
    } catch (error) {
      if (error.status === 409) await show();
      else if (current?.training) render(current);
      root.dataset.state = "attention";
      status.textContent = error.payload?.message || error.message;
    } finally {
      pending = false;
      if (current?.training) {
        controls.querySelectorAll("input, button").forEach((node) => { node.disabled = false; });
        retrain.disabled = ["queued", "running", "training", "preparing"].includes(current.training?.status);
      } else if (current?.rollback?.allowed) {
        restore.disabled = typeof readOnlyPreview !== "undefined" && readOnlyPreview;
      }
    }
  }

  async function show() {
    clearTimeout(timer);
    const version = ++request;
    if (!visible()) return;
    try {
      const data = await api("/api/expert/lifecycle");
      if (version !== request || !visible()) return;
      render(data);
    } catch (error) {
      if (version !== request || !visible()) return;
      root.dataset.state = "attention";
      state.textContent = loaded ? "状态待刷新" : "读取失败";
      status.textContent = `${loaded ? "页面保留上次核验的版本信息。" : ""}${error.message}`;
      window.ExpertConsole?.failed(status.textContent);
      restore.hidden = true;
      current = null;
      controls.querySelectorAll("input, button").forEach(node => {node.disabled = true;});
      try {
        const recovery = await api("/api/expert/lifecycle/recovery");
        if (version !== request || !visible()) return;
        if (recovery.production && recovery.rollback?.allowed && recovery.rollback.target_package_id) {
          current = recovery;
          restore.hidden = false;
          restore.disabled = pending || typeof readOnlyPreview !== "undefined" && readOnlyPreview;
          restore.textContent = "核验并恢复上一版 · "+recovery.rollback.target_package_id.slice(0,12);
          restore.title = recovery.rollback.target_package_id;
          status.textContent += " 已单独核对回退目标。当前生产 v"+recovery.production.revision+"。";
        } else {
          status.textContent += " "+(recovery.rollback?.reason || "无可用回退目标。");
        }
      } catch (failure) {
        if (version === request) status.textContent += " 回退目标也无法核验。"+failure.message;
      }
    } finally {
      if (version === request && visible()) timer = setTimeout(show, 30000);
    }
  }
  // A tab switch changes only the view. Keep the in-flight read or its refresh timer.
  window.addEventListener("hashchange", event => {
    if (visible() && event.oldURL?.split("#")[1]?.split("?")[0] === "expert") return;
    show();
  });
  window.addEventListener("expert-settings-changed", show);
  document.addEventListener("visibilitychange", show);
  $("#refresh").addEventListener("click", show);
  trainingEnabled.addEventListener("change", () => void change("/api/expert/evolution", {training_enabled: trainingEnabled.checked}));
  trainingInterval.addEventListener("input", () => { intervalEdited = true; });
  controls.addEventListener("submit", (event) => {
    event.preventDefault();
    if (controls.reportValidity()) void change("/api/expert/evolution", {training_interval_sessions: trainingInterval.valueAsNumber});
  });
  retrain.addEventListener("click", () => void change("/api/expert/retraining", {force: true}));
  recoverReplay.addEventListener("click", () => {
    if (!recoverReplay.hidden && current?.candidate_replay?.round_id) void change("/api/expert/replay-recovery", {
      expected_round_id: current.candidate_replay.round_id,
    });
  });
  restore.addEventListener("click", () => {
    if (!restore.hidden && current?.rollback?.allowed) void change("/api/expert/evolution/restore", {
      expected_package_id: current.production.package_id, expected_revision: current.production.revision,
      expected_target_package_id: current.rollback.target_package_id,
    });
  });
  show();
})();

function expertRagPanelMetrics(item) {
  const info = item.coverage || {};
  const eligible = info.eligible_rows ?? info.eligible_stock_days ?? info.candidate_stock_days;
  const covered = info.rag_stock_days ?? info.scored_rows ?? info.available ?? info.mixed_available;
  const version = item.index_revision || item.index?.revision || info.index_revision;
  return metrics([["RAG 归档", item.run_id], ["专家来源", item.source_run_id], ["训练分支", expertRagSourceMode(item)],
    ["候选股票池", expertRagScope(item)], ["样本外日期", expertRagPeriod(item)], ["合格股票日", count(eligible)],
    ["RAG 有效股票日", count(covered)], ["RAG 有效覆盖", eligible > 0 && Number.isFinite(covered) ? pct(covered / eligible) : "—"],
    ["案例索引版本", version]]);
}

function expertRagPanelResult(item, blendStudyId) {
  const boards = {sh_main: "沪市主板", sz_main: "深市主板", star: "科创板", chinext: "创业板", bse: "北交所"};
  const coverage = Object.entries(item.coverage?.by_board || {}).map(([board, rows]) => [h(boards[board] || board),
    count(rows.eligible_stocks), count(rows.eligible_rows), count(rows.scored_rows),
    rows.eligible_rows > 0 ? pct(rows.scored_rows / rows.eligible_rows) : "—"]);
  return panel("全量合格股 RAG 归档", expertRagPanelMetrics(item) + `<div class="panel-inset expert-downloads">${[
    ["joint", "联合优化"], ["portfolio", "组合参数优化"], ["blend_weight", "混合权重优化"],
  ].map(([search, label]) => `<a class="table-button" href="${h(expertRagStudyLink(item.run_id, search, blendStudyId))}">${label}</a>`).join("")}</div>` +
    (coverage.length ? scrollTable([["板块"], ["合格股票", "numeric"], ["合格股票日", "numeric"], ["有效 RAG 股票日", "numeric"],
      ["有效覆盖", "numeric"]], coverage) : ""));
}

const expertTrendInputs = (form) => Object.fromEntries(expertTrendKeys.map((key) => {
  const input = form.elements.namedItem(`trend_${key}`);
  return [key, key === "atr_method" ? input.value : input.valueAsNumber];
}));
const expertTrendLabel = (trend) => {
  const atr = trend.atr_method === "wilder" ? "Wilder ATR" : "简单平均 ATR";
  return `${atr} ${trend.atr_period} × ${trend.multiplier}${trend.ema_period ? ` · EMA${trend.ema_period}` : ""}`;
};


(() => {
  const contextPanel = $("#expert-trend-context");
  const oldModel = $("#expert-current-model");
  const trainingForm = $("#expert-form");
  const trainingDates = $("#expert-trend-training-dates");
  const comparison = $("#expert-trend-comparison");
  const compareForm = $("#expert-trend-comparison-form");
  const compareStatus = $("#expert-trend-comparison-status");
  const compareResult = $("#expert-trend-comparison-result");
  const compareEndpoint = "/api/expert/trend-comparison";
  const attribution = $("#expert-trend-attribution");
  const attribForm = $("#expert-trend-attribution-form");
  const attribStatus = $("#expert-trend-attribution-status");
  const attribSummary = $("#expert-trend-attribution-summary");
  const attribRows = $("#expert-trend-attribution-rows");
  const attribPages = $("#expert-trend-attribution-pages");
  const campaign = { waiting: "等待独立复验", observing: "独立复验观察中", running: "独立复验中",
    confirming: "核验独立复验", approved: "已通过", promoted: "已晋升", rejected: "复验未通过", failed: "复验失败" };
  const armTitles = { baseline: "原 68/32", filter_only: "只加 SuperTrend 筛选",
    conditioned: "上行样本重训", conditioned_rag: "上行重训加 RAG" };
  const costNames = { normal: "常规成本", double: "双倍成本" };
  const ledgerNames = {daily: "逐日", orders: "订单", trades: "成交", positions: "持仓", selection_daily: "选股记录"};
  const compareField = (name) => compareForm.elements.namedItem(name);
  const attribField = (name) => attribForm.elements.namedItem(name);
  const active = (job) => ["queued", "running"].includes(job?.status);
  const visible = () => location.hash.startsWith("#expert?") && expertTrendMode();
  const reportRange = (start, end) => [start, end].filter(Boolean).join(" 至 ");
  let view = 0;
  let context;
  let sources = [];
  let compareJob;
  let compareTimer;
  let submitting = false;
  let attributionRequest = 0;
  let attributionPage = 1;

  function modelLink(item, cost) {
    const name = h(item?.label);
    if (!/^[a-z0-9_-]+$/i.test(item?.model_id || "")) return name;
    const params = new URLSearchParams({rag_model: item.model_id, cost});
    return `<a class="table-button" href="#backtest?${h(params)}">${name}</a>`;
  }

  function showTrainingDates() {
    if (!visible() || !context) return;
    const rag = trainingForm.elements.namedItem("rag_full");
    const useRag = context.rag?.index_ready !== true ? "案例索引未就绪" : rag.checked
      ? "生成 RAG 样本外归档，供融合复验" : "未选择生成 RAG 归档";
    trainingDates.innerHTML = metricItems([
      ["行情截止", context.market_date],
      ["研究数据冻结", context.research_snapshot_date],
      ["最晚可评估日期", context.evaluation?.max],
      ["本次训练的 RAG 口径", useRag],
    ]);
    trainingDates.hidden = false;
  }

  function showContext(data) {
    context = data;
    const fallback = data.expert_fallback;
    const registered = data.registered_rag;
    const candidate = data.candidate;
    const ttl = data.promotion || {};
    const direct = data.direct?.enabled ? data.direct : null;
    const rows = [
      ["来源专家", h(fallback?.label), h(fallback?.as_of ? `冻结至 ${fallback.as_of}` : "")],
      ["已登记 RAG 归档", modelLink(registered, "normal"), h(registered ? "封存版本，当前生产见上方" : "")],
      [direct ? "全量 RAG 历史复验" : "当前全量 RAG 候选", modelLink(candidate, ttl.cost || "double"),
        h([reportRange(candidate?.start, candidate?.end),
          candidate?.scope_count ? `${count(candidate.scope_count)} 股` : "",
          !direct && campaign[candidate?.confirmation_status]].filter(Boolean).join(" · "))],
    ];
    $("#expert-trend-models").innerHTML = scrollTable([["用途"], ["模型"], ["冻结数据或复验范围"]], rows.map(([label, name, status]) =>
      [h(label), name, status]));
    const detail = [
      ttl.enabled === true ? "本轮自动确认已开启" : ttl.enabled === false ? "本轮自动确认已关闭" : "",
      campaign[ttl.status],
      ttl.first_session && `首个独立观察日 ${ttl.first_session}`,
      Number.isInteger(ttl.confirmation_sessions) && `已观察 ${count(ttl.observed_sessions ?? 0)}／${count(ttl.confirmation_sessions)} 日`,
    ].filter(Boolean);
    if (ttl.enabled === true && ttl.minimum_gain === 0) {
      detail.push(`证据核验通过后，以${costNames[ttl.cost] || "同档成本"}扣费净收益较高者晋升`);
    }
    $("#expert-trend-promotion").textContent = direct ?
      (direct.state === "paused" ? "自动接管已暂停。" : "每轮研究第一名通过数据、风险与持仓交接核验后接管。") +
      "接管后第 5、10、20 个交易日仅作观察。历史复验沿用归档时的规则。" : detail.join(" · ");
    oldModel.hidden = true;
    attribution.hidden = !data.attribution_model?.model_id;
    showTrainingDates();
  }

  function syncBounds() {
    const source = sources[Number(compareField("source").value)];
    const start = compareField("start");
    const end = compareField("end");
    start.min = source?.start || "";
    start.max = end.value || source?.end || "";
    end.min = start.value || source?.start || "";
    end.max = source?.end || "";
  }

  function showSource() {
    const source = sources[Number(compareField("source").value)];
    compareField("start").value = source?.start || "";
    compareField("end").value = source?.end || "";
    syncBounds();
    $("#expert-trend-comparison-source").textContent = source
      ? [expertRagScope(source), `${count(source.sessions)} 个交易日`, source.trend && expertTrendLabel(source.trend),
        "固定 KNN 68%＋多模态 32% 与 RAG 5%，使用相同调仓规则和两档成本"].filter(Boolean).join(" · ")
      : "";
  }

  function compareControls() {
    const blocked = submitting || active(compareJob);
    compareField("source").disabled = blocked || !sources.length;
    compareField("start").disabled = compareField("end").disabled = blocked || !sources.length;
    compareForm.querySelector("button[type=submit]").disabled = blocked || !sources.length;
  }

  function ledgerLinks(report) {
    const reportUrl = /^\/api\/expert\/trend-comparison\//.test(report.report_url || "") ? report.report_url : "";
    const links = arr(report.downloads).filter((file) => /^\/api\/expert\/trend-comparison\//.test(file.url || ""));
    if (!reportUrl && !links.length) return "";
    return `<div class="panel-inset">${reportUrl ? `<a class="table-button" href="${h(reportUrl)}">查看完整对照报告</a>` : ""}
      ${links.length ? `<details class="expert-trend-ledgers"><summary>下载对照账本</summary>
        <div class="expert-downloads">${links.map((file) => `<a class="table-button" href="${h(file.url)}"
          download>${h([armTitles[file.arm] || file.arm, costNames[file.cost], file.fold, ledgerNames[file.table]].filter(Boolean).join(" · "))}</a>`).join("")}</div>
      </details>` : ""}</div>`;
  }

  function renderComparison(report) {
    const columns = [["对照组"], ["扣费净收益", "numeric"], ["上一步增量", "numeric"],
      ["最大回撤", "numeric"], ["费用（元）", "numeric"], ["滑点（元）", "numeric"], ["换手", "numeric"], ["成交笔数", "numeric"]];
    const titles = ["normal", "double"].map((cost) => {
      const changes = arr(report.contrasts?.[cost]);
      const rows = arr(report.arms).map((arm) => {
        const values = arm.metrics?.[cost] || {};
        const delta = changes.find((change) => change.to === arm.id)?.net_return_delta;
        return [h(armTitles[arm.id] || arm.label), pct(values.net_return), Number.isFinite(delta) ? `${decimals(delta * 100, 2)} 个百分点` : "—",
          pct(values.max_drawdown), decimals(values.fees, 2), decimals(values.slippage, 2), pct(values.turnover),
          count(values.trade_count)];
      });
      return `<section class="expert-trend-costs"><h3>${h(costNames[cost])}</h3>${scrollTable(columns, rows)}</section>`;
    });
    compareResult.innerHTML = metrics([
      ["实际比较区间", reportRange(report.start, report.end)], ["覆盖交易日", count(report.sessions)],
      ["共同股票池", `${count(report.scope_count)} 股`],
      ["SuperTrend", report.trend ? expertTrendLabel(report.trend) : ""],
      ["RAG 权重", Number.isFinite(report.rag_weight_pct) ? `${report.rag_weight_pct}%` : ""],
    ]) + titles.join("") + ledgerLinks(report);
  }

  async function followComparison(job, current) {
    if (current !== view || !visible()) return;
    compareJob = job;
    compareControls();
    try {
      if (job.status === "completed") {
        const url = job.result_url || `${compareEndpoint}/${encodeURIComponent(job.run_id)}`;
        const report = await api(url);
        if (current !== view) return;
        renderComparison(report);
        compareStatus.textContent = "四组复验已完成。";
      } else if (active(job)) {
        const progress = job.progress || {};
        compareStatus.textContent = [job.message || "正在对照四组样本外账本…",
          Number.isInteger(progress.total) && Number.isInteger(progress.completed)
            ? `${count(progress.completed)}／${count(progress.total)} 组分段账本` : ""
        ].filter(Boolean).join(" · ");
        compareTimer = setTimeout(async () => {
          try {
            const next = await api(job.status_url || `/api/expert/jobs/${encodeURIComponent(job.run_id)}`);
            void followComparison(next, current);
          } catch (error) {
            if (current !== view || !visible()) return;
            compareStatus.textContent = `暂未读取到进度。${error.message}`;
            compareTimer = setTimeout(() => void followComparison(job, current), 3500);
          }
        }, 2000);
      } else {
        compareStatus.textContent = job.message || job.error || "对照未完成。";
      }
    } catch (error) {
      if (current === view && visible()) compareStatus.textContent = error.message;
    }
  }

  async function showCatalog(current) {
    try {
      const catalog = await api(compareEndpoint);
      if (current !== view || !visible()) return;
      const previous = sources[Number(compareField("source").value)]?.trend_run_id;
      sources = arr(catalog.items);
      compareField("source").replaceChildren(...sources.map((source, index) =>
        option(String(index), [reportRange(source.start, source.end), source.trend && expertTrendLabel(source.trend),
          source.trend_run_id].filter(Boolean).join(" · "))));
      const selected = sources.findIndex((source) => source.trend_run_id === (previous || catalog.default?.trend_run_id));
      if (selected >= 0) compareField("source").value = String(selected);
      showSource();
      if (catalog.latest_job) void followComparison(catalog.latest_job, current);
      else compareStatus.textContent = sources.length ? "" : "尚无可用于同池对照的同口径归档。";
    } catch (error) {
      if (current === view && visible()) compareStatus.textContent = error.message;
    } finally {
      if (current === view && visible()) compareControls();
    }
  }

  compareField("source").addEventListener("change", showSource);
  for (const name of ["start", "end"]) compareField(name).addEventListener("input", syncBounds);
  compareForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!visible() || active(compareJob) || submitting || !compareForm.reportValidity()) return;
    const source = sources[Number(compareField("source").value)];
    if (!source) return;
    const current = view;
    submitting = true;
    compareControls();
    compareResult.replaceChildren();
    compareStatus.textContent = "正在提交四组对照…";
    const {standard_run_id, trend_run_id, rag_panel_run_id} = source;
    try {
      const job = await api(compareEndpoint, {method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({standard_run_id, trend_run_id, rag_panel_run_id, rag_weight_pct: 5,
          start: compareField("start").value, end: compareField("end").value})});
      if (current === view) void followComparison(job, current);
    } catch (error) {
      if (current === view) compareStatus.textContent = error.message;
    } finally {
      submitting = false;
      if (visible()) compareControls();
    }
  });

  function orderCell(order) {
    if (!order) return "—";
    const statuses = {filled: "已成交", partial: "部分成交", rejected: "拒单", pretrade_rejected: "下单前拦截"};
    const parts = [
      `委托 ${count(order.requested_shares)} 股／成交 ${count(order.filled_shares)} 股`,
      Number.isFinite(order.price) && `成交价 ${decimals(order.price, 4)}`,
      [statuses[order.status] || order.status, order.reason].filter(Boolean).join(" · "),
      Number.isFinite(order.position_before) && Number.isFinite(order.position_after)
        && `持仓 ${count(order.position_before)} → ${count(order.position_after)} 股`,
      Number.isFinite(order.target_weight) && `目标权重 ${pct(order.target_weight)}`,
    ].filter(Boolean);
    return parts.map((part) => `<div>${h(part)}</div>`).join("");
  }

  function renderAttribution(result) {
    const period = result.period || {};
    const summary = result.summary || {};
    const headers = [["账户"], ["扣费净收益", "numeric"], ["费用（元）", "numeric"], ["滑点（元）", "numeric"],
      ["委托数", "numeric"], ["成交数", "numeric"]];
    const totals = [["candidate", "全量 RAG"], ["baseline", "同池基线"], ["difference", "RAG − 基线"]]
      .map(([arm, name]) => {
        const row = summary[arm] || {};
        const returns = arm === "difference" && Number.isFinite(row.net_return)
          ? `${decimals(row.net_return * 100, 2)} 个百分点` : pct(row.net_return);
        return [h(name), returns, decimals(row.fees, 2), decimals(row.slippage, 2), count(row.orders), count(row.fills)];
      });
    const rebalanceDates = new Set(arr(result.rebalance_dates));
    const sessions = arr(result.sessions).filter((row) => rebalanceDates.has(row.date));
    const selectedDate = attribField("date").value;
    const showSessions = $("#expert-trend-attribution-sessions")?.open;
    const sections = scrollTable([["交易日"], ["RAG 当日净收益"], ["基线当日净收益"],
      ["费用差（元）", "numeric"], ["滑点差（元）", "numeric"]], sessions.map((row) => [
      `<button class="table-button" type="button" data-date="${h(row.date)}"
        aria-pressed="${String(row.date === selectedDate)}">${h(row.date)}</button>`,
      pct(row.candidate?.net_return), pct(row.baseline?.net_return), decimals(row.difference?.fees, 2), decimals(row.difference?.slippage, 2),
    ]));
    attribField("date").min = period.start || "";
    attribField("date").max = period.end || "";
    attribSummary.innerHTML = metrics([["历史补算区间", reportRange(period.start, period.end)],
      ["交易日", count(period.sessions)], ["有委托的调仓日", count(summary.rebalance_sessions)],
      ["差异订单", count(summary.changed_orders)]]) + scrollTable(headers, totals) +
      `<div class="panel-inset"><p>${h(result.price_basis)} 个股价格变动与账户盈亏分开显示。</p>
        <p>收益和费用汇总覆盖整个补算区间。日期和股票筛选用于下方差异订单。</p>
        <a class="table-button" href="#backtest?${h(new URLSearchParams({rag_model: result.context.model_id, cost: result.context.cost}))}">查看对应封存回测与完整账本</a></div>` +
      (sessions.length ? `<details class="expert-trend-ledgers" id="expert-trend-attribution-sessions" ${showSessions ? "open" : ""}>
        <summary>按调仓日查看差异订单</summary>${sections}</details>` : "");
    const sides = {BUY: "买入", SELL: "卖出"};
    const changes = {candidate_only: "仅 RAG 委托", baseline_only: "仅基线委托", different: "两组委托有差异"};
    const lines = arr(result.rows).map((row) => {
      const price = row.subsequent_return;
      return [h(row.date), h(row.signal_date), h(row.symbol), h(sides[row.side] || row.side), h(changes[row.change] || row.change),
        orderCell(row.candidate), orderCell(row.baseline), decimals(row.difference?.fees, 2), decimals(row.difference?.slippage, 2),
        price ? `<div>${pct(price.price_return)}</div><small>${h(reportRange(price.start_date, price.end_date))}</small>` : "—"];
    });
    attribRows.innerHTML = lines.length ? scrollTable([["委托日期"], ["信号日"], ["股票"], ["方向"], ["差异类型"], ["RAG 委托和成交"],
      ["基线委托和成交"], ["费用差（元）", "numeric"], ["滑点差（元）", "numeric"], ["个股区间价格变化"]], lines) :
      empty("暂无差异订单", "可调整日期或股票代码。");
    const paging = result.filtered || {};
    attributionPage = paging.page || 1;
    attribPages.hidden = !(paging.pages > 1);
    attribPages.querySelector("span").textContent = `第 ${attributionPage}／${paging.pages || 1} 页`;
    attribPages.querySelector('button[value="prev"]').disabled = attributionPage <= 1;
    attribPages.querySelector('button[value="next"]').disabled = attributionPage >= (paging.pages || 1);
    attribStatus.textContent = `当前筛选有 ${count(paging.total)} 条差异订单。`;
  }

  async function loadAttribution(page = 1) {
    const model = context?.attribution_model;
    if (!visible() || !attribution.open || !model?.model_id) return;
    const request = ++attributionRequest;
    const params = new URLSearchParams({model_id: model.model_id, cost: attribField("cost").value, page: String(page)});
    for (const name of ["date", "symbol"]) {
      const value = attribField(name).value.trim();
      if (value) params.set(name, value);
    }
    attribStatus.textContent = "正在核对归档差异账本…";
    attribRows.setAttribute("aria-busy", "true");
    attribPages.hidden = true;
    try {
      const result = await api(`/api/expert/backtest-archive/attribution?${params}`);
      if (request === attributionRequest && visible()) renderAttribution(result);
    } catch (error) {
      if (request === attributionRequest && visible()) {
        attribRows.replaceChildren();
        attribStatus.textContent = error.message;
      }
    } finally {
      if (request === attributionRequest) attribRows.removeAttribute("aria-busy");
    }
  }

  attribution.addEventListener("toggle", () => {
    if (attribution.open) void loadAttribution();
  });
  attribForm.addEventListener("submit", (event) => {
    event.preventDefault();
    void loadAttribution();
  });
  attribField("cost").addEventListener("change", () => void loadAttribution());
  attribSummary.addEventListener("click", (event) => {
    const day = event.target.closest("button[data-date]")?.dataset.date;
    if (day) {
      attribField("date").value = day;
      void loadAttribution();
    }
  });
  attribPages.addEventListener("click", (event) => {
    const direction = event.target.closest("button")?.value;
    if (direction) void loadAttribution(attributionPage + (direction === "next" ? 1 : -1));
  });

  async function show() {
    const current = ++view;
    attributionRequest += 1;
    clearTimeout(compareTimer);
    const here = visible();
    contextPanel.hidden = comparison.hidden = !here;
    oldModel.hidden = !contextPanel.hidden && Boolean(context);
    trainingDates.hidden = !here || !context;
    attribution.hidden = !here || !context?.attribution_model?.model_id;
    if (!here) return;
    void showCatalog(current);
    try {
      const data = await api("/api/expert/training-context");
      if (current !== view || !visible()) return;
      showContext(data);
      if (attribution.open) void loadAttribution();
    } catch (error) {
      if (current !== view || !visible()) return;
      context = undefined;
      oldModel.hidden = false;
      trainingDates.hidden = true;
      attribution.hidden = true;
      $("#expert-trend-models").replaceChildren();
      $("#expert-trend-promotion").textContent = error.message;
    }
  }

  trainingForm.addEventListener("input", showTrainingDates);
  window.addEventListener("hashchange", show);
  $("#refresh").addEventListener("click", show);
  show();
})();

(() => {
  const page = $("#page-expert");
  const form = $("#expert-form");
  const button = $("#expert-run");
  const previewButton = $("#expert-preview");
  const setup = $("#expert-setup");
  const ragArchives = $("#expert-rag-archives");
  const ragSource = $("#expert-rag-archive-source");
  const ragStart = $("#expert-rag-archive-start");
  const ragStatus = $("#expert-rag-archive-status");
  const ragResult = $("#expert-rag-archive-result");
  const output = $("#expert-result");
  const status = $("#expert-status");
  const progress = $("#expert-progress");
  const progressBar = $("#expert-progress-bar");
  const progressPhase = $("#expert-progress-phase");
  const progressPercent = $("#expert-progress-percent");
  const progressMessage = $("#expert-progress-message");
  const retryRegistration = $("#expert-retry-registration");
  const states = {
    loading_inputs: "核对冻结输入", gpu_resource_pilot: "校验 GPU 资源", sector_artifacts: "封存板块与行业证据",
    historical_replay: "单独历史复核", finalizing: "封存研究结果",
    oos_1: "训练窗口 1", oos_2: "训练窗口 2", oos_3: "训练窗口 3",
  };
  const labels = { historical_quantiles: "历史分位数", supertrend_atr: "SuperTrend＋ATR", domestic_fixed: "原参数国内 GPU",
    domestic_gpu: "国内量价 GPU", sector_gpu: "板块共振 GPU",
    overseas_gpu: "海外事件专家 GPU", fusion: "多模态融合", online_knn_volume_trend: "纯在线 KNN",
    knn60_multimodal40: "KNN 60%＋多模态 40%" };
  const actions = { BUY: "买入", ADD: "加仓", HOLD: "持有", REDUCE: "减仓", SELL: "卖出", OBSERVE: "观望" };
  let overview, latestJob, job, displayed, timer, currentModel, rerankView;
  let viewRevision = 0;
  let configured = false;
  let configuredMode = null;
  let pending = false;
  let submitting = false;
  let validated = "";
  let revision = 0;
  let startEdited = false;
  let endEdited = false;
  let ragCatalog, ragCatalogError, ragJob, ragTimer, ragSubmitting, completedRagId;

  const field = (name) => form.elements.namedItem(name);
  const isActive = (current) => ["queued", "running"].includes(current?.status);
  const showText = (node, value) => {
    if (node.textContent !== value) node.textContent = value;
  };

  function inputs() {
    const data = new FormData(form);
    if (expertRerankMode()) {
      const body = {search_kind: "joint", source_run_id: rerankView?.source_run_id, trials: 1, seed: 42,
        start: data.get("start"), end: data.get("end"), pool: data.get("pool"),
        trend: {mode: "rerank", ...expertTrendInputs(form)}};
      if (body.pool === "manual") body.symbols = [...new Set(String(data.get("symbols")).toUpperCase().split(/[\s,，、;；]+/).filter(Boolean))];
      return body;
    }
    const result = Object.fromEntries(["start", "end", "pool", "commission_bps", "knn_device"].map((name) => [name, data.get(name)]));
    if (expertTrendMode()) {
      result.pool = "full";
      result.trend_training = true;
      for (const [key, value] of Object.entries(expertTrendInputs(form))) result[`trend_${key}`] = value;
    }
    if (result.pool === "full" && !field("rag_full").disabled && field("rag_full").checked) result.rag_full = true;
    const sectorView = data.get("sector_view") === "true";
    if (sectorView) result.sector_view = true;
    result.sector_provider = sectorView || result.trend_training ? "capco" : "ths_fuyao";
    for (const name of ["seed", "rebalance_days", "top_n", "knn_query_chunk"]) result[name] = Number(data.get(name));
    for (const name of ["max_weight", "max_industry_weight"]) result[name] = Number(data.get(name)) / 100;
    if (result.pool === "board") {
      result.boards = data.getAll("board");
      result.stock_cap = Number(data.get("stock_cap"));
    } else if (result.pool === "manual") {
      result.symbols = [...new Set(String(data.get("symbols")).split(/[\s,，、;；]+/).filter(Boolean).map((item) => item.toUpperCase()))];
    }
    return result;
  }

  function showFields() {
    const trend = expertTrendMode();
    const rerank = expertRerankMode();
    field("pool").disabled = trend;
    for (const key of ["frozen_120", "board"]) field("pool").querySelector(`option[value="${key}"]`).disabled = rerank;
    const trendSettings = $("#expert-trend-settings");
    trendSettings.hidden = trendSettings.disabled = !trend && !rerank;
    showText($("#expert-trend-name"), rerank ? "SuperTrend 上行池内重排" : "SuperTrend 上行样本训练");
    showText($("#expert-trend-note"), rerank
      ? "信号日 SuperTrend 向上且收盘价高于 EMA 后参与重排。EMA 周期填 0 可关闭该筛选。"
      : "信号日 SuperTrend 向上且收盘价高于 EMA 的股票可参与训练、校准和选股。EMA 周期填 0 可关闭该筛选。首轮融合权重为 KNN 68%＋多模态 32%。");
    showText(button, rerank ? "运行一次同池重排" : trend ? "启动上行样本训练" : "启动混合训练");
    $("#expert-training-cost").hidden = $("#expert-training-sector").hidden = $("#expert-training-options").hidden = rerank;
    for (const name of ["commission_bps", "sector_view", "seed", "rebalance_days", "top_n", "max_weight", "max_industry_weight", "knn_device", "knn_query_chunk"]) {
      field(name).disabled = rerank;
    }
    const pool = field("pool").value;
    $("#expert-training-rag").hidden = rerank;
    field("rag_full").disabled = rerank || pool !== "full" || !ragCatalog?.index_ready;
    showText($("#expert-training-rag-note"), pool !== "full" ? "请选择全部合格股票。" : ragCatalog?.index_ready
      ? "归档供三个优化入口复用。缺少案例分数的股票沿用原混合排名。" : ragCatalogError || "RAG 案例索引尚未就绪。");
    const limits = rerank ? rerankView?.trend_limits : overview?.study_defaults?.date_limits;
    const start = field("start");
    const end = field("end");
    const earliest = pool === "frozen_120" ? overview?.study_defaults?.frozen_start : limits?.first_possible_evaluation;
    start.min = earliest || limits?.min || "";
    start.max = [end.value, limits?.max].filter(Boolean).sort()[0] || "";
    end.min = [start.value, limits?.min].filter(Boolean).sort().at(-1) || "";
    end.max = limits?.max || "";
    const dateHint = $("#expert-date-hint");
    showText(dateHint, rerank ? (limits?.min ? `可评估开发窗 ${limits.min} 至 ${limits.max}。` : "") :
      limits?.reason ? `${limits.reason}${earliest ? ` 当前日历的最早评估下界 ${earliest}。` : ""}` : "");
    dateHint.hidden = !dateHint.textContent;
    const board = $("#expert-board");
    board.hidden = board.disabled = pool !== "board";
    field("stock_cap").required = pool === "board";
    $("#expert-manual").hidden = field("symbols").disabled = pool !== "manual";
    field("symbols").required = pool === "manual";
    const fee = Number(field("commission_bps").value);
    const base = overview?.study_defaults?.base_cost;
    if (base) {
      $("#expert-fee-hint").textContent = `常规 ${(fee / 100).toLocaleString("zh-CN", { maximumFractionDigits: 8 })}% · 压力 ${(fee / 50).toLocaleString("zh-CN", { maximumFractionDigits: 8 })}% · 最低佣金 ${base.min_commission}／${base.min_commission * 2} 元`;
    }
  }

  function initialize(settings) {
    if (expertTrendMode()) settings = { ...settings, ...settings.trend_training_defaults };
    if (expertRerankMode()) settings = { ...settings, pool: "full",
      start: rerankView?.trend_limits?.min || "", end: rerankView?.trend_limits?.max || "",
      ...Object.fromEntries(expertTrendKeys.map((key) => [`trend_${key}`, rerankView?.defaults?.[key]
        ?? settings.trend_training_defaults?.[`trend_${key}`]])) };
    field("experiment_mode").value = expertStudyMode();
    for (const name of ["start", "end", "pool", "commission_bps", "seed", "stock_cap", "rebalance_days", "top_n", "knn_device", "knn_query_chunk"]) {
      field(name).value = settings[name];
    }
    if (expertTrendMode() || expertRerankMode()) {
      for (const key of expertTrendKeys) field(`trend_${key}`).value = settings[`trend_${key}`];
    }
    field("sector_view").checked = settings.sector_view === true;
    for (const name of ["max_weight", "max_industry_weight"]) field(name).value = settings[name] * 100;
    startEdited = endEdited = false;
    validated = "";
    configuredMode = expertStudyMode();
    renderPreview();
    configured = true;
  }

  function controls() {
    const rerank = expertRerankMode();
    const available = configured && (!rerank || rerankView?.available);
    button.disabled = !available || pending || validated !== JSON.stringify(inputs()) || (!rerank && (isActive(latestJob) || isActive(job)));
    previewButton.disabled = !available || pending;
    retryRegistration.disabled = pending;
  }

  function showRagArchives() {
    const sources = arr(ragCatalog?.sources).filter((item) => expertTrendMode() === (item.mode === "supertrend"));
    const previous = ragSource.value;
    ragSource.replaceChildren(...sources.map((item) => option(item.source_run_id,
      [item.source_run_id, expertRagScope(item), expertRagPeriod(item)].filter(Boolean).join(" · "))));
    if (sources.some((item) => item.source_run_id === previous)) ragSource.value = previous;
    const busy = ragSubmitting || isActive(ragJob);
    ragSource.disabled = busy || !sources.length;
    ragStart.disabled = busy || !ragCatalog?.index_ready || !ragSource.value;
    const archived = arr(ragCatalog?.items).find((item) => item.source_run_id === ragSource.value);
    ragResult.innerHTML = archived ? expertRagPanelResult(archived) : "";
    ragStatus.textContent = ragCatalogError || (ragSubmitting ? "正在提交归档任务…" : isActive(ragJob) ?
      [ragJob.run_id, ragJob.message || "正在生成 RAG 归档…"].filter(Boolean).join(" · ") :
      ragJob?.status === "failed" ? ragJob.message || ragJob.error || "RAG 归档生成失败。" :
      !sources.length ? "此训练分支尚无可用的全量样本外来源。" : archived ? "已生成可复用 RAG 归档。" : "");
  }

  async function refreshRagArchive(view) {
    clearTimeout(ragTimer);
    if (!inView(view) || expertRerankMode() || !ragJob) return;
    if (isActive(ragJob)) {
      try {
        const current = await api(ragJob.status_url);
        if (!inView(view)) return;
        ragJob = current;
      } catch (error) {
        if (!inView(view)) return;
        ragStatus.textContent = error.message;
        ragTimer = setTimeout(() => void refreshRagArchive(view), 3000);
        return;
      }
    }
    if (ragJob.status === "completed" && completedRagId !== ragJob.run_id) {
      try {
        const catalog = await api(expertRagPanelsEndpoint);
        if (!inView(view)) return;
        ragCatalog = catalog;
        ragCatalogError = "";
        completedRagId = ragJob.run_id;
      } catch (error) {
        if (inView(view)) ragStatus.textContent = error.message;
        return;
      }
    }
    showRagArchives();
    if (isActive(ragJob)) ragTimer = setTimeout(() => void refreshRagArchive(view), 2000);
  }

  ragSource.addEventListener("change", showRagArchives);
  ragStart.addEventListener("click", async () => {
    if (ragStart.disabled) return;
    const source = ragSource.value;
    const view = viewRevision;
    ragSubmitting = true;
    showRagArchives();
    try {
      ragJob = await api(expertRagPanelsEndpoint, {method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({source_run_id: source})});
    } catch (error) {
      ragJob = {status: "failed", message: error.message};
    } finally {
      ragSubmitting = false;
      if (inView(view)) {
        showRagArchives();
        void refreshRagArchive(view);
      }
    }
  });

  function renderProgress(current, pollError = "") {
    progress.hidden = !current;
    retryRegistration.hidden = !current?.registration_retryable;
    if (!current) return;
    const { status: state, phase, message, run_id: runId } = current;
    const stage = {
      submitting: "正在提交训练", queued: "训练已排队", completed: "训练完成",
      failed: current.registration_retryable ? "结果已封存，登记待重试" : "训练失败",
      submit_failed: "训练提交失败",
    }[state] || (current.reused_predictions_from ? "复用冻结预测并重算模拟账本" : states[phase] || "正在执行滚动验收");
    const percent = state === "completed" || current.registration_retryable ? 100 : current.progress?.percent;
    const determinate = Number.isFinite(percent) && percent >= 0 && percent <= 100;
    progress.dataset.state = state === "submit_failed" ? "failed" : state;
    if (determinate || progress.dataset.state === "failed") progressBar.value = determinate ? percent : 0;
    else progressBar.removeAttribute("value");
    showText(progressPhase, stage);
    showText(progressPercent, determinate ? `${percent.toLocaleString("zh-CN", { maximumFractionDigits: 1 })}%` : "");
    showText(progressMessage, [message || current.error, runId && `运行 ${runId}`, pollError].filter(Boolean).join(" · "));
    progressMessage.hidden = !progressMessage.textContent;
  }

  retryRegistration.addEventListener("click", async () => {
    if (!job?.registration_retryable || pending) return;
    const view = viewRevision;
    const target = job;
    pending = true;
    controls();
    try {
      const completed = await api(`/api/expert/jobs/${encodeURIComponent(target.run_id)}/retry-registration`, {
        method: "POST", headers: {"Content-Type": "application/json"}, body: "{}",
      });
      if (!inView(view) || target !== job) return;
      job = completed;
      const query = new URLSearchParams({ ...(expertTrendMode() ? {mode:"trend"} : {}), run: job.run_id });
      history.replaceState(null, "", `#expert?${query}`);
      await show();
    } catch (error) {
      if (inView(view) && target === job) renderProgress(job, error.message);
    } finally {
      pending = false;
      controls();
    }
  });

  const dateOnly = (value) => String(value || "").slice(0, 10);
  const blendLabel = (trend) => trend?.knn_weight_pct == null ? "KNN 60%＋多模态 40%" :
    `KNN ${trend.knn_weight_pct}%＋多模态 ${100 - trend.knn_weight_pct}%`;

  function trendSampleTable(windows) {
    const rows = windows.filter((win) => win.trend_samples).map((win) => [h(win.id),
      ...["train", "validation", "calibration", "evaluation"].map((part) =>
        `${count(win.trend_samples[part].before_rows)} → ${count(win.trend_samples[part].after_rows)}`),
      count(win.trend_samples.evaluation.mature_rows)]);
    return rows.length ? `<p class="field-help">筛选前 → 上行筛选后（股票日）</p>${scrollTable(
      [["窗口"], ["训练", "numeric"], ["验证", "numeric"], ["校准", "numeric"], ["评估候选", "numeric"], ["成熟评估标签", "numeric"]], rows,
    )}` : "";
  }

  function trendComparison(report) {
    const comparison = arr(report.trend_comparisons)[0];
    if (!comparison) return panel("三组同口径对照", '<p class="panel-inset">此版本的策略对照待运行或封存。</p>');
    const labels = [["incumbent", "当前策略"], ["same_pool", "同池对照"], ["conditioned", "上行重训"]];
    const rows = [["double", "双倍成本"], ["normal", "常规成本"]].flatMap(([cost, costLabel]) =>
      labels.flatMap(([name, label]) => {
        const metrics = comparison.costs?.[cost]?.combined?.[name]?.metrics;
        return metrics ? [[costLabel, label, pct(metrics.total_return), pct(metrics.excess_return),
          pct(metrics.max_drawdown), count(metrics.trade_count)]] : [];
      }));
    const effective = comparison.effective || {};
    const gate = comparison.research_gate;
    const gateLabel = !gate ? "待核验" : gate.advance_to_joint_tuning ? "通过历史门槛" :
      !gate.complete_development_folds ? "开发折覆盖不足" : !gate.development_passed ? "开发窗未达门槛" :
        gate.confirmation_excess_delta == null ? "等待历史复核" : "历史复核未达门槛";
    const paired = comparison.costs?.double?.paired;
    const delta = paired?.development_same_pool_delta_median;
    return panel("三组同口径对照", `<dl class="coverage">${metricItems([
      ["匹配区间", `${effective.start} 至 ${effective.end} · ${count(effective.sessions)} 个交易日`],
      ["双倍成本较同池对照超额差中位数", Number.isFinite(num(delta)) ? `${decimals(delta * 100, 2)} 个百分点` : "—"],
      ["历史门槛", gateLabel], ["对照运行", comparison.run_id],
    ])}</dl>${scrollTable([["开发窗汇总"], ["策略"], ["扣费收益", "numeric"], ["超额收益", "numeric"],
      ["最大回撤", "numeric"], ["成交笔数", "numeric"]], rows)}`);
  }

  function renderPreview(preflight = null) {
    if (!preflight) {
      setup.replaceChildren();
      return;
    }
    if (expertRerankMode()) {
      const data = preflight.scope || {};
      const rows = Object.entries(preflight.windows || {}).map(([key, window]) => [h(key),
        `${h(window.start)} 至 ${h(window.end)}`, count(window.sessions)]);
      setup.innerHTML = `<dl class="coverage">${metricItems([["请求区间", `${data.request_start} 至 ${data.request_end}`],
        ["实际交易日数", count(data.sessions)], ["预计重训", count(preflight.estimated_retrains)]])}</dl>` +
        scrollTable([["开发窗"], ["交易日期"], ["交易日", "numeric"]], rows);
      return;
    }
    const windows = arr(preflight.windows).map((win) => [h(win.id), h(`${dateOnly(win.evaluation_start)} 至 ${dateOnly(win.evaluation_end)}`),
      count(win.evaluation_sessions), count(win.maturity?.train_sessions), count(win.maturity?.validation_sessions),
      count(win.maturity?.calibration_sessions), h(win.blocked_reason || "")]);
    const tableHtml = windows.length ? scrollTable([["窗口"], ["评估日期"], ["交易日", "numeric"], ["成熟训练日", "numeric"], ["成熟验证日", "numeric"], ["成熟校准日", "numeric"], ["阻塞"]], windows) : "";
    const trendHtml = trendSampleTable(arr(preflight.windows));
    const notes = [...arr(preflight.blockers), ...Object.entries(preflight.rejections || {}).map(([stock, note]) => `${stock} · ${note}`),
      ...arr(preflight.warnings)];
    const symbols = arr(preflight.selected_symbols);
    const bySymbol = preflight.coverage?.by_symbol || {};
    const basis = preflight.coverage?.basis === "frozen_signal_eligible_days" ? "合格信号日" : "核验复权日（预热前）";
    const selected = symbols.length ? `<details><summary>入选名单 ${count(symbols.length)} 只</summary>${scrollTable(
      [["股票代码"], [basis, "numeric"]], symbols.slice(0, 60).map((stock) => [h(stock), count(bySymbol[stock])]),
    )}${symbols.length > 60 ? "<p>预览显示前 60 只，完整名单可在运行报告核对。</p>" : ""}</details>` : "";
    setup.innerHTML = `<dl class="coverage">${metricItems([["预检结果", {ready: "可提交", partial: "部分覆盖", blocked: "资料不足"}[preflight.status] || "—"],
      ["窗口模式", {frozen_sample: "冻结样本", canonical_full: "固定全池折与历史复核", custom_rolling: "自选日期重新切折"}[preflight.window_mode]],
      ["训练输入起点", preflight.first_training_input],
      ["股票池口径", preflight.scope_label || "按研究配置"], ["实际交易日期", `${preflight.first_trade_session} 至 ${preflight.last_trade_session}`], ["样本数量", `${count(preflight.selected_stocks)} 只`],
      [preflight.membership ? "股票池按日更新" : "名单锚定日", preflight.membership ? "上市至退市前" : preflight.anchor_session]])}</dl>${tableHtml}${trendHtml}${selected}` +
      (notes.length ? `<ul class="latent-blockers">${notes.map((note) => `<li>${h(note)}</li>`).join("")}</ul>` : "");
  }

  function foldTable(summary) {
    const rows = [];
    const arm = summary.final_portfolio?.arm || "fusion";
    const hybrid = arm === "knn60_multimodal40";
    for (const fold of [...arr(summary.folds), ...[summary.historical_review].filter(Boolean)]) {
      const name = fold.period === "historical_replay" ? "历史复核" : fold.fold || fold.period;
      for (const selected of hybrid ? [arm, "online_knn_volume_trend", "fusion"] : [arm]) {
        const model = fold.arms?.[selected];
        for (const code of ["normal", "double"]) {
          const metrics = model?.execution?.[code];
          if (metrics) rows.push([h(name), ...(hybrid ? [h(selected === arm ? blendLabel(summary.trend_training) : labels[selected] || selected)] : []),
            code === "normal" ? "常规" : "双倍佣金／滑点", pct(metrics.total_return),
            pct(metrics.max_drawdown), pct(metrics.turnover), pct(metrics.reject_rate), decimals(model.prediction?.pinball, 6)]);
        }
      }
    }
    return rows.length ? scrollTable([["滚动窗口"], ...(hybrid ? [["策略"]] : []), ["成本"], ["净收益", "numeric"], ["最大回撤", "numeric"],
      ["换手", "numeric"], ["拒单率", "numeric"], ["Pinball loss（混合分不适用）", "numeric"]], rows) : "";
  }

  function scoreHealthPanel(evidence) {
    const folds = arr(evidence?.folds);
    if (!folds.length) return "";
    if (evidence.mode === "knn60_multimodal40") {
      const rows = folds.map((fold) => [
        h(fold.period), decimals(fold.raw_q50?.median, 6), decimals(fold.calibrated_q50?.median, 6),
        decimals(fold.multimodal_q50?.median, 6), decimals(fold.hybrid_score?.median, 6),
        count(fold.coverage?.full_60_40_rows), count(fold.coverage?.knn_fallback_rows), count(fold.coverage?.invalid_knn_rows),
        h(`${fold.knn_backend?.actual_device || "—"} · ${fold.knn_backend?.backend || "—"}`),
      ]);
      const notes = folds.flatMap((fold) => arr(fold.concerns).map((note) => `<li>${h(fold.period)}：${h(note)}</li>`)).join("");
      return panel("混合分数、实际权重与 GPU 诊断", `<div class="panel-inset"><p>${h(evidence.summary)}</p>
        <p>原始与校准 q50 分属各模型，量纲不直接相加；混合列仅用于同日横截面选股。多模态无效股日明确按 KNN 100% 兜底。</p>
        ${notes ? `<ul class="latent-blockers">${notes}</ul>` : ""}</div>` + scrollTable([
        ["窗口"], ["KNN 原始 q50 中位数", "numeric"], ["KNN 校准 q50 中位数", "numeric"],
        ["多模态 q50 中位数", "numeric"], ["混合分中位数", "numeric"], ["完整 60/40 股日", "numeric"],
        ["KNN 兜底股日", "numeric"], ["KNN 无效股日", "numeric"], ["KNN 实际后端"],
      ], rows));
    }
    const threshold = folds[0]?.entry?.min_score;
    const ranked = folds[0]?.entry?.selection_mode === "cross_sectional_rank";
    const rows = folds.map((fold) => {
      const fitted = arr(fold.contributing_models).filter((item) => Number.isFinite(num(item.q50_tree_count)));
      const raw = fold.raw_q50;
      const calibrated = fold.calibrated_q50 || {};
      const model = ranked ? "纯在线 KNN" : fitted.map((item) => `${labels[item.arm] || item.arm} ${pct(item.weight)}／${item.q50_tree_count} 树`).join("；") || "—";
      return [
        h(fold.period), h(model),
        decimals(raw?.median, 6), decimals(calibrated.median, 6), count(raw?.unique), count(calibrated.unique),
        count(fold.raw_qualified_rows), count(fold.qualified_rows), h(arr(fold.concerns).join("；") || "未发现塌缩"),
      ];
    });
    const notes = folds.flatMap((fold) => arr(fold.concerns).map((note) => `<li>${h(fold.period)}：${h(note)}</li>`)).join("");
    const explanation = ranked
      ? "纯在线 KNN 按同一信号日的校准 q50 做全市场横截面排名，不设 q50 大于零的绝对门槛；原始分数仅用于历史诊断。"
      : `入场分数是校准后的 q50，必须严格大于 ${pct(threshold)}。原始分数对照只用于历史诊断，不能据此反调门槛或晋升模型。`;
    return panel("分数与空仓诊断", `<div class="panel-inset"><p>${explanation}</p>
      ${notes ? `<ul class="latent-blockers">${notes}</ul>` : ""}</div>` + scrollTable([
        ["窗口"], [ranked ? "在线 KNN 模型" : "参与融合的学习模型／权重／q50 树数"], ["原始 q50 中位数", "numeric"], ["校准 q50 中位数", "numeric"],
        ["原始不同值", "numeric"], ["校准不同值", "numeric"], ["原始达标股日", "numeric"], ["校准达标股日", "numeric"], ["诊断"],
      ], rows));
  }

  function decisionActions(result) {
    const recent = arr(result.latest_actions);
    if (!recent.length) return '<div class="panel-inset">该窗口暂无可展示的最终委托。</div>';
    const rows = recent.map((item) => {
      const side = String(item.action || item.side || "").toUpperCase();
      const color = ["BUY", "ADD"].includes(side) ? "expert-action-buy" : ["SELL", "REDUCE"].includes(side) ? "expert-action-sell" : "";
      return [h(item.symbol), h(item.signal_date), h(item.execution_date), `<strong class="${color}">${h(actions[side] || side)}</strong>`,
        pct(item.target_weight), h(item.reason)];
    });
    return scrollTable([["股票"], ["信号日"], ["模拟执行日"], ["最终动作"], ["目标权重", "numeric"], ["依据"]], rows);
  }

  function diagnostics(report) {
    const names = Object.entries(report.experts || {}).map(([id, value]) => [
      h(id === "knn60_multimodal40" ? blendLabel(report.trend_training) : labels[id] || id),
      h({ active: "已参与", abstain: "弃权" }[value?.status] || value?.status || value?.state),
      h(value?.reason || value?.training_device || value?.device),
    ]);
    const coverage = report.input_coverage || {};
    const windows = [...arr(report.folds), ...[report.historical_review].filter(Boolean)];
    const knn = report.training_engine === "online_knn_volume_trend";
    const hybrid = report.training_engine === "knn60_multimodal40";
    const parameters = windows.flatMap((fold) => Object.entries(fold.models?.arms || {}).map(([id, entry]) => [
      h(fold.period), h(labels[id] || id),
      ...(knn ? [h(arr(entry.features).join("、")), h(entry.training_device)] : [
        h(entry.winner?.depth), h(entry.winner?.learning_rate), h(arr(entry.features).join("、")), h(arr(entry.candidates).length),
      ]),
    ]));
    const contrasts = windows.flatMap((fold) => Object.entries(fold.contrasts || {}).map(([id, value]) => {
      const name = { fusion_vs_historical: "融合 − 历史分位", fusion_vs_domestic: "融合 − 国内量价" }[id] || id;
      return [h(fold.period), h(name), pct(value.normal?.net_return_difference), pct(value.double?.net_return_difference)];
    }));
    const content = metrics([["行情行数", count(coverage.rows)], ["合格特征行", count(coverage.signal_eligible_rows)],
      ["成熟标签行", count(coverage.eligible_labeled_rows)], ["特征宽度口径", coverage.breadth_scope]]) +
      (hybrid ? `<dl class="metrics">${metricItems([["固定决策权重", blendLabel(report.trend_training)],
        ["KNN 特征", arr(report.knn?.features || coverage.model_features).join("、")],
        ["KNN 请求设备", report.knn?.requested_device || report.experts?.online_knn_volume_trend?.requested_device]])}</dl>` : "") +
      (names.length ? scrollTable([["专家"], ["状态"], ["设备或原因"]], names) : "") +
      (parameters.length ? `<h3>${knn ? "分折 KNN 参数" : "分折调参"}</h3>${scrollTable(knn ? [["窗口"], ["模型"], ["特征"], ["训练设备"]] : [["窗口"], ["模型"], ["树深"], ["学习率"], ["特征"], ["候选数"]], parameters)}` : "") +
      (contrasts.length ? `<h3>专家净收益差</h3>${scrollTable([["窗口"], ["对照"], ["常规成本"], ["双倍成本"]], contrasts)}` : "");
    return `<details class="panel panel-inset"><summary>${knn ? "因子覆盖、KNN 参数与运行诊断" : "因子覆盖、模型调参与专家对照"}</summary>${content}</details>`;
  }

  function explanation(runId) {
    return `<details class="panel panel-inset"><summary>模型依据与 SHAP</summary>
      <p>按窗口解释各模型的原始中位数预测，并显示融合权重。</p>
      <button class="button button-quiet" type="button" data-expert-explain="${h(runId)}">计算归因</button>
      <div class="expert-explain-output" role="status"></div></details>`;
  }

  function championPanel(champion, runId) {
    if (!champion) return "";
    const rows = arr(champion.ranking).map((item) => [h(labels[item.arm] || item.arm), item.historical_gate ? "通过" : "未通过",
      item.risk_pass ? "通过" : "未通过", pct(item.minimum_double_cost_ci_lower), decimals(item.mean_pinball, 6)]);
    const label = labels[champion.selected_arm] || champion.selected_arm;
    return panel("唯一候选选择", `<div class="panel-inset"><p>当前选择 <strong>${h(label)}</strong> · ${champion.state === "historical_candidate" ? "等待前瞻" : "研究候选"}</p>
      <button class="button button-quiet" type="button" data-expert-forward="${h(runId)}">查看前瞻状态</button>
      <div class="expert-forward-output" role="status"></div></div>` +
      scrollTable([["候选"], ["历史验收"], ["风险验收"], ["双费收益差区间下界", "numeric"], ["平均 Pinball loss", "numeric"]], rows));
  }

  function acceptancePanel(report, runId) {
    const decision = report.decision || {};
    const risk = decision.risk_acceptance || {};
    const passed = (value) => value === true ? "通过" : value === false ? "未通过" : "—";
    const effective = decision.historical_numerical_gate === true && decision.median_model_health_gate === true && risk.passed === true;
    const release = currentModel?.publication || {};
    const thresholds = risk.thresholds || {};
    const riskRows = Object.entries(risk.folds || {}).flatMap(([fold, costs]) => ["normal", "double"].map((cost) => {
      const row = costs[cost] || {};
      return [h(fold), cost === "normal" ? "常规" : "双倍", passed(row.drawdown_pass), passed(row.turnover_pass),
        passed(row.reject_rate_pass), passed(row.passed)];
    }));
    const comparisons = Object.entries(decision.comparisons || {}).map(([id, row]) => [
      h({ fusion_vs_historical: "历史分位数", fusion_vs_fixed: "固定国内单专家" }[id] || id),
      count(row.pinball_wins), count(row.double_cost_wins), pct(row.double_cost_ci_lower),
    ]);
    const content = metrics([
      ["工程工件", report.unified?.model_version ? "统一模型包已封存" : "缺统一模型包"],
      ["策略有效性", effective ? "历史门通过" : "未通过／不可评价"],
      ["历史数值门", passed(decision.historical_numerical_gate)], ["中位模型健康门", passed(decision.median_model_health_gate)],
      ["点时核验", passed(decision.point_in_time_verified)], ["风险验收", passed(risk.passed)],
      ["独立前瞻", passed(decision.qualified_forward_results)], ["当前发布状态", release.status === "approved" ? "已批准" : "未发布"],
    ]) + `<p>回撤上限 ${pct(thresholds.maximum_drawdown)}；日均换手上限 ${pct(thresholds.maximum_mean_daily_turnover)}；比较基线 ${h(labels[thresholds.reference] || thresholds.reference)}。</p>
      ${release.reason ? `<p class="warn-text">发布阻塞：${h(release.reason)}</p>` : ""}
      <div data-expert-forward-summary="${h(runId)}" role="status">正在只读核验前瞻进度…</div>
      ${riskRows.length ? `<h3>逐折风险门</h3>${scrollTable([["窗口"], ["成本"], ["回撤"], ["换手"], ["拒单率"], ["整折"]], riskRows)}` : ""}
      ${comparisons.length ? `<h3>历史比较与区间</h3>${scrollTable([["比较基线"], ["Pinball 胜折", "numeric"], ["双倍成本胜折", "numeric"], ["双倍成本收益差 CI 下界", "numeric"]], comparisons)}` : ""}`;
    return panel("验收门与发布差距", content);
  }

  function packagePanel(report) {
    const receipt = report.package_receipt;
    const registered = receipt?.status === "registered" && receipt.verified === true;
    const names = {registered: "完整策略包已登记", failed: "完整策略包登记失败", unverified: "完整策略包证据待核验",
      legacy_unmanaged: "旧归档未纳入完整策略包登记"};
    const state = registered ? "registered" : receipt?.status || "unregistered";
    const fields = [["cash", "现金对账"], ["equity", "权益对账"], ["next_session", "次日成交"],
      ["no_leakage", "时点与泄露核验"], ["risk_constraints", "风险与仓位约束"], ["independent_oos", "独立同窗确认"]];
    const checks = receipt?.checks || {};
    const rows = fields.map(([key, label]) => [h(label), key === "independent_oos" && checks[key] === false
      ? "待独立确认" : checks[key] === true ? "通过" : checks[key] === false ? "未通过" : "待核验"]);
    return panel("完整策略包登记记录", `<div class="panel-inset" data-expert-package-state="${h(state)}">
      <p class="field-help">以下为登记时的研究状态。当前执行版本及接管规则见自动进化。</p>
      <dl class="metrics">${metricItems([["工程工件", registered ? names.registered : names[state] || "尚无完整策略包登记收据"],
        ["发布阶段", "研究候选"], ["晋升政策", receipt?.policy_version],
        ["专家内部权重", receipt?.blend ? blendLabel(receipt.blend) : "—"]])}</dl>
      ${receipt?.package_id ? `<dl class="current-model-identity">${identityMetric("完整策略版本", receipt.package_id)}${identityMetric("核验记录", receipt.evaluation_id)}</dl>` : ""}
      <p>${h(receipt?.error || receipt?.reason || receipt?.research_selection?.reason
        || "登记结果仅说明该次训练的研究候选状态。")}</p>
      ${scrollTable([["检查"], ["结果"]], rows)}</div>`);
  }

  async function loadForwardStatus(runId) {
    const target = output.querySelector(`[data-expert-forward-summary="${CSS.escape(runId)}"]`);
    if (!target) return;
    try {
      const progress = await api(`/api/expert/runs/${encodeURIComponent(runId)}/forward-status`);
      if (!target.isConnected) return;
      target.innerHTML = `<dl class="metrics">${metricItems([
        ["前瞻状态", progress.state], ["有效捕获", `${count(progress.valid_captures)}／${count(progress.required_captures)}`],
        ["下一捕获日", progress.next_capture], ["已知前瞻日历日", count(progress.calendar_sessions_known)],
      ])}</dl>${arr(progress.blockers).length ? `<ul class="latent-blockers">${progress.blockers.map((reason) => `<li>${h(reason)}</li>`).join("")}</ul>` : ""}`;
    } catch (error) {
      if (target.isConnected) target.textContent = `前瞻状态不可读：${error.message}`;
    }
  }

  function render(report, runId) {
    const result = report.final_portfolio || {};
    const decision = report.decision || {};
    const aggregate = result.metrics || {};
    const normal = aggregate.normal || {};
    const double = aggregate.double || {};
    const knn = result.arm === "online_knn_volume_trend";
    const hybrid = result.arm === "knn60_multimodal40";
    const trend = report.trend_training;
    const reasons = arr(decision.reasons).filter((reason) => !hybrid || !/可封存最终模型|缺统一模型包|最终拟合|final.?fit/i.test(reason))
      .map((reason) => `<li>${h(reason)}</li>`).join("");
    const base = `/api/expert/runs/${encodeURIComponent(runId)}/downloads/`;
    const arm = ["fusion", "domestic_gpu", "online_knn_volume_trend", "knn60_multimodal40"].includes(result.arm) ? result.arm : "fusion";
    const ledger = typeof result.fold === "string" && /^(?:oos_[1-3]|historical_replay)$/.test(result.fold)
      ? `<a class="table-button" href="${base}${result.fold}--${arm}_normal_trades.parquet" download>下载最新折成交账本</a>` : "";
    const runQuery = new URLSearchParams({ ...(trend ? { mode: "trend" } : {}), run: runId });
    const manifest = /^\d[0-9a-z_.-]{1,119}$/i.test(runId)
      ? `<a class="table-button" href="#expert?${runQuery}">此次研究链接</a>` : "";
    const symbol = arr(report.input_coverage?.selected_symbols)[0] || arr(report.model_spec?.symbols)[0] || "002436.SZ";
    const linked = new URLSearchParams({ source_run: runId });
    const replayVersion = report.historical_replay?.model_version || report.unified?.model_version;
    if (replayVersion) linked.set("model_version", replayVersion);
    const stockQuery = new URLSearchParams(linked);
    stockQuery.set("symbol", symbol);
    const preview = `<a class="table-button" href="#stock-chart?${stockQuery}">查看此${hybrid ? "混合" : knn ? " KNN" : "统一"}候选的个股证据</a>`;
    const backtest = replayVersion
      ? `<a class="button" href="#backtest?${linked}">回测此${hybrid ? "混合" : knn ? " KNN" : "统一"}候选</a>`
      : `<span class="field-help">${h(report.historical_replay?.reason || "此研究暂无可核验的回放版本。")}</span>`;
    const spec = report.model_spec;
    const costs = report.execution_costs;
    const poolName = { full: "沪深主板＋科创板全池", frozen_120: "原 120 股", manual: "手选股票", board: "板块抽样" };
    const firstDay = dateOnly(report.folds?.[0]?.evaluation_start);
    const lastDay = dateOnly(report.folds?.at(-1)?.evaluation_end);
    const used = spec || costs ? `<dl class="metrics">${metricItems([
      ["样本外交易日", firstDay && lastDay ? `${firstDay} 至 ${lastDay}` : "—"], ["股票池", poolName[spec?.pool] || "—"],
      ["常规佣金（万分之）", report.commission_bps], ["压力佣金（万分之）", Number.isFinite(num(costs?.double?.commission)) ? decimals(costs.double.commission * 10000, 4) : "—"],
      ["预测计算", report.reused_predictions_from ? "复用冻结预测" : hybrid ? `KNN ${report.folds?.[0]?.hybrid?.knn_backend?.actual_device || "—"}＋多模态 GPU` : knn ? "CPU 在线 KNN 重训" : "GPU 训练"]])}</dl>` : "";
    const body = `<div class="panel-inset">
      <dl class="metrics">${metricItems([["模型类型", hybrid ? blendLabel(trend) : knn ? "纯在线 KNN" : report.unified?.model_version || "多模态本运行候选"],
        ...(trend ? [["样本条件", `信号日 SuperTrend 向上${trend.ema_period ? `，且收盘价高于 EMA${trend.ema_period}` : ""}`],
          ["趋势口径", expertTrendLabel(trend)]] : []),
        ["封存状态", hybrid ? "双方原生分位数、实际权重与混合预测已封存" : knn ? "逐折 KNN 参数与预测已封存" : report.unified ? "统一模型已封存" : "旧研究无最终拟合包"],
        ["常规成本净收益", pct(normal.total_return)], ["双倍成本净收益", pct(double.total_return)],
        ["前瞻验收", decision.qualified_forward_results ? "通过" : "未完成"], ["运行编号", runId]])}</dl>
      ${used}
      ${reasons ? `<ul class="latent-blockers">${reasons}</ul>` : ""}
      <div class="expert-downloads"><a class="table-button" href="${base}report.json" download>下载报告</a>
      <a class="table-button" href="${base}costs.csv" download>下载分折成本表</a>
      <a class="table-button" href="${base}parameters.json" download>下载${hybrid ? "混合与原生参数" : knn ? " KNN 参数" : "调优记录"}</a>${ledger}${manifest}${preview}${backtest}</div></div>`;
    const title = trend ? "SuperTrend 上行样本训练结果" : hybrid ? `${blendLabel(trend)} 研究结果` : knn ? "纯在线 KNN 研究结果" : decision.qualified_forward_results ? "多模态专家验收结果" : "多模态专家候选结果";
    const trendEvidence = trend ? trendSampleTable([...arr(report.folds), ...[report.historical_review].filter(Boolean)]
      .map((fold) => ({ id: fold.period, trend_samples: fold.trend_training }))) : "";
    const rag = typeof report.rag_panel === "string" ? {run_id: report.rag_panel} : report.rag_panel;
    const ragItem = arr(ragCatalog?.items).find((item) => item.run_id === rag?.run_id) || rag;
    output.innerHTML = panel(title, body) + (hybrid ? packagePanel(report)
      : knn || trend ? "" : acceptancePanel(report, runId) + championPanel(report.single_champion, runId)) +
      (ragItem?.run_id ? expertRagPanelResult(ragItem) : "") +
      (trendEvidence ? panel("上行样本覆盖", trendEvidence) : "") + (trend ? trendComparison(report) : "") +
      scoreHealthPanel(report.score_health) + panel("最新历史模拟委托", decisionActions(result)) +
      (report.folds?.length ? panel("分折验收", foldTable(report)) : "") + diagnostics(report) + (knn ? "" : explanation(runId));
    loadForwardStatus(runId);
  }

  output.addEventListener("click", async (event) => {
    const forward = event.target.closest("[data-expert-forward]");
    if (forward) {
      const result = forward.parentElement.querySelector(".expert-forward-output");
      forward.disabled = true;
      result.textContent = "正在读取前瞻状态…";
      try {
        const progress = await api(`/api/expert/runs/${encodeURIComponent(forward.dataset.expertForward)}/forward-status`);
        result.innerHTML = `<p>已核验记录 ${count(progress.valid_captures)}／${count(progress.required_captures)} 个交易日</p>` +
          arr(progress.blockers).map((reason) => `<p>${h(reason)}</p>`).join("");
      } catch (error) {
        result.textContent = error.message;
      } finally {
        forward.disabled = false;
      }
      return;
    }
    const target = event.target.closest("[data-expert-explain]");
    if (!target || !/^[a-z0-9][a-z0-9_.-]{0,119}$/i.test(target.dataset.expertExplain)) return;
    const result = target.parentElement.querySelector(".expert-explain-output");
    result.textContent = "正在计算归因…";
    target.disabled = true;
    try {
      const evidence = await api(`/api/expert/runs/${encodeURIComponent(target.dataset.expertExplain)}/explain`);
      const rows = arr(evidence.folds).flatMap((fold) => Object.entries(fold.experts || {}).map(([arm, expert]) => [
        h(fold.period), h(labels[arm] || arm), pct(fold.fusion?.weights?.[arm] || 0), count(expert.sample_rows || fold.sample_rows),
        h(arr(expert.top5).map((item) => item.feature).join("、") || expert.reason),
      ]));
      if (rows.length) result.innerHTML = scrollTable([["窗口"], ["模型"], ["融合权重", "numeric"], ["样本", "numeric"], ["主要贡献特征"]], rows);
      else result.textContent = evidence.reason || "当前模型缺少可解释样本。";
    } catch (error) {
      result.textContent = error.message;
    } finally {
      target.disabled = false;
    }
  });

  const inView = (view) => view === viewRevision && !page.hidden && !expertBayesianMode();
  const pollingJob = () => isActive(job) || job?.status === "completed" && displayed !== job.run_id
    ? job : isActive(latestJob) ? latestJob : null;

  function schedulePoll() {
    clearTimeout(timer);
    if (pollingJob() && !page.hidden) timer = setTimeout(refreshStatus, 1500);
  }

  async function refreshStatus() {
    const activeJob = pollingJob();
    const view = viewRevision;
    if (!activeJob || page.hidden) return;
    try {
      const current = await api(activeJob.status_url);
      if (!inView(view)) return;
      if (latestJob === activeJob) latestJob = current;
      if (job === activeJob) {
        job = current;
        renderProgress(current);
      }
      controls();
      if (job !== current || current.status !== "completed" || displayed === current.run_id) return;
      const [result, model, catalog] = await Promise.all([api(current.result_url), readCurrentModel({ refresh: true }).catch(() => currentModel),
        api(expertRagPanelsEndpoint).catch(() => ragCatalog)]);
      if (!inView(view) || job !== current) return;
      currentModel = model;
      ragCatalog = catalog;
      showRagArchives();
      renderCurrentModel($("#expert-current-model"), model);
      render(result, current.run_id);
      displayed = current.run_id;
      status.textContent = model?.status === "production_fallback" && model.run_id === current.run_id
        ? "本次研究已登记为当前生产回退。" : "研究报告已就绪。";
    } catch (error) {
      if (!inView(view)) return;
      if (job === activeJob) renderProgress(job, job.status === "completed"
        ? `任务已结束，完成报告暂不可读，正在重试。${error.message}` : `进度读取暂时失败，正在重试。${error.message}`);
      else if (job?.run_id === activeJob.run_id) status.textContent = job.status === "completed" && error.code === "unknown_result"
        ? "训练已结束，完成报告正在封存，稍后自动重试。" : error.message;
    } finally {
      if (inView(view)) schedulePoll();
    }
  }

  async function show() {
    const view = ++viewRevision;
    clearTimeout(timer);
    clearTimeout(ragTimer);
    if (page.hidden) return;
    const bayesian = expertBayesianMode();
    const trend = expertTrendMode();
    const rerank = expertRerankMode();
    for (const node of [form, setup, output, status]) node.hidden = bayesian;
    ragArchives.hidden = bayesian || rerank;
    $("#expert-bayesian").hidden = !bayesian;
    for (const [node, selected] of [[$("#expert-manual-mode"), !bayesian && !trend], [$("#expert-trend-mode"), trend],
      [$("#expert-bayesian-mode"), bayesian && expertBayesianSearch() === "portfolio"],
      [$("#expert-weight-mode"), bayesian && expertBayesianSearch() === "blend_weight"],
      [$("#expert-joint-mode"), bayesian && expertBayesianSearch() === "joint"]]) {
      if (selected) node.setAttribute("aria-current", "page");
      else node.removeAttribute("aria-current");
    }
    if (bayesian) {
      readCurrentModel({ refresh: true }).then((model) => {
        if (view === viewRevision && !page.hidden) renderCurrentModel($("#expert-current-model"), model);
      }).catch(() => {});
      return;
    }
    const requested = new URLSearchParams(location.hash.split("?")[1]).get("run");
    const selectedRun = /^[a-z0-9][a-z0-9_.-]{0,127}$/i.test(requested || "") ? requested : null;
    try {
      const [settings, model, optimizer, catalog] = await Promise.all([api("/api/expert/overview"),
        readCurrentModel({ refresh: true }).catch((error) => ({ reason: error.message })),
        rerank ? api("/api/expert/bayesian?search_kind=joint") : null,
        rerank ? null : api(expertRagPanelsEndpoint).catch((error) => ({error: error.message}))]);
      if (!inView(view)) return;
      overview = settings;
      currentModel = model;
      rerankView = optimizer?.trend_optimization;
      ragCatalogError = catalog?.error;
      ragCatalog = catalog;
      renderCurrentModel($("#expert-current-model"), model);
      if (!configured || configuredMode !== expertStudyMode()) {
        revision += 1;
        initialize(overview.study_defaults);
      }
      showFields();
      if (rerank) {
        job = latestJob = null;
        displayed = null;
        output.replaceChildren();
        renderProgress(null);
        controls();
        status.textContent = rerankView?.available ? "请先预览开发窗，再运行一次同池重排。" : rerankView?.reason || "暂缺开发窗评分。";
        return;
      }
      showRagArchives();
      void refreshRagArchive(view);
      const standardJob = Object.hasOwn(settings, "latest_standard_job") ? settings.latest_standard_job
        : settings.latest_job?.trend_training ? null : settings.latest_job;
      latestJob = trend ? settings.latest_job : standardJob;
      let selectedJob = trend ? settings.latest_trend_job : latestJob;
      if (selectedRun && latestJob?.run_id !== selectedRun) {
        selectedJob = await api(`/api/expert/jobs/${encodeURIComponent(selectedRun)}`).catch((error) => {
          if (error.code !== "unknown_job") throw error;
          return null;
        });
        if (!inView(view)) return;
        if (selectedJob && selectedJob.kind !== "research") selectedJob = null;
      }
      job = selectedJob;
      if (!submitting) renderProgress(job);
      controls();
      schedulePoll();

      const selected = selectedRun || (trend || selectedJob?.registration_retryable || selectedJob?.status === "completed"
        ? selectedJob?.run_id : model.source_run_id || model.run_id);
      const resumeOnly = selected && selected === job?.run_id && job.status !== "completed";
      if (displayed && (displayed !== selected || resumeOnly)) {
        output.replaceChildren();
        displayed = null;
      }
      if (resumeOnly) {
        status.textContent = job.status === "failed" ? (job.error || job.message || "本次训练失败，请查看进度详情。")
          : "本次训练尚未完成，完成后自动载入报告。";
        return;
      }
      if (selected && displayed !== selected) {
        const result = await api(`/api/expert/runs/${encodeURIComponent(selected)}`);
        if (!inView(view) || (displayed && displayed !== selected)) return;
        render(result, selected);
        displayed = selected;
      }
      status.textContent = selected
        ? (isActive(job) ? "新训练进行中，下方展示已完成的来源研究报告。"
          : selected === model.source_run_id || selected === model.run_id ? "已载入来源专家研究报告。" : "已载入此运行的研究报告。")
        : job ? "" : trend ? "请先预览筛选后的成熟样本，再启动训练。" : "请先预览研究口径，再启动混合训练。";
    } catch (error) {
      if (inView(view)) status.textContent = job?.status === "completed" && error.code === "unknown_result"
        ? "训练已结束，完成报告正在封存，稍后自动重试。" : error.message;
    }
  }

  form.addEventListener("input", (event) => {
    if (event.target === field("start")) startEdited = true;
    if (event.target === field("end")) endEdited = true;
    revision += 1;
    validated = "";
    showFields();
    renderPreview();
    if (!pending) status.textContent = "配置已变更，请重新预览口径。";
    controls();
  });
  field("experiment_mode").addEventListener("change", (event) => {
    const route = {off: "#expert?tab=training", conditioned: "#expert?mode=trend", rerank: "#expert?mode=trend_rerank"}[event.target.value];
    if (route && location.hash !== route) location.hash = route;
  });
  field("pool").addEventListener("change", () => {
    if (expertRerankMode()) return;
    const defaults = overview?.study_defaults;
    if (!defaults) return;
    const frozen = field("pool").value === "frozen_120";
    if (!startEdited) field("start").value = frozen ? defaults.frozen_start : defaults.start;
    if (!endEdited) field("end").value = frozen ? defaults.frozen_end : defaults.end;
    showFields();
  });

  previewButton.addEventListener("click", async () => {
    if (!form.reportValidity()) return;
    const request = revision;
    pending = true;
    controls();
    status.textContent = "正在核对交易日与股票覆盖…";
    const rerank = expertRerankMode();
    try {
      const result = await api(rerank ? "/api/expert/bayesian/preflight" : "/api/expert/preflight", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(inputs()),
      });
      if (request === revision) {
        renderPreview(result);
        validated = result.status === "blocked" ? "" : JSON.stringify(inputs());
      }
      status.textContent = request !== revision ? "配置已变更，可重新预览。" : result.status === "blocked" ? "预检发现资料不足。" :
        rerank ? "开发窗与资金口径已核对，可运行同池重排。" : inputs().rag_full ? "训练口径已核对。本次将生成可复用的 RAG 归档。" :
          expertTrendMode() ? "上行样本与成熟标签已核对，可启动训练。" :
          "研究口径已核对，可启动 KNN 60%＋多模态 40% 训练。";
    } catch (error) {
      status.textContent = error.message;
    } finally {
      pending = false;
      controls();
    }
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (button.disabled || !form.reportValidity()) return;
    submitting = pending = true;
    controls();
    const route = location.hash;
    status.textContent = "";
    renderProgress({ status: "submitting" });
    clearTimeout(timer);
    const rerank = expertRerankMode();
    try {
      const created = await api(rerank ? "/api/expert/bayesian" : "/api/expert/runs", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(inputs()),
      });
      if (rerank) {
        if (!page.hidden && location.hash === route) location.hash = `#expert?mode=bayesian&search=joint&study=${encodeURIComponent(created.run_id)}`;
        return;
      }
      latestJob = created;
      if (page.hidden || location.hash !== route) {
        schedulePoll();
        return;
      }
      viewRevision += 1;
      job = created;
      if (displayed !== job.run_id) {
        output.replaceChildren();
        displayed = null;
      }
      const query = new URLSearchParams({ ...(expertTrendMode() ? { mode: "trend" } : {}), run: job.run_id });
      history.replaceState(null, "", `#expert?${query}`);
      renderProgress(job);
      if (job.status === "completed") await show();
      else schedulePoll();
    } catch (error) {
      if (!page.hidden && location.hash === route) renderProgress({ status: "submit_failed", message: error.message });
    } finally {
      submitting = pending = false;
      controls();
    }
  });
  window.addEventListener("hashchange", show);
  $("#refresh").addEventListener("click", show);
  show();
})();

(() => {
  const page = $("#page-expert");
  const bayesianPage = $("#expert-bayesian");
  const form = $("#expert-bayesian-form");
  const scopeFields = $("#expert-bayesian-scope");
  const scopeHint = $("#expert-bayesian-date-hint");
  const scopeSymbols = $("#expert-bayesian-symbols");
  const trendFields = $("#expert-bayesian-trend");
  const trendModes = {off: "关闭", rerank: "上行池内重排", conditioned: "上行样本模型", compare: "三种趋势口径对照"};
  const preview = $("#expert-bayesian-preview");
  const scopePreview = $("#expert-bayesian-scope-preview");
  const start = $("#expert-bayesian-start");
  const pause = $("#expert-bayesian-pause");
  const resume = $("#expert-bayesian-resume");
  const status = $("#expert-bayesian-status");
  const progress = $("#expert-bayesian-progress");
  const bar = $("#expert-bayesian-bar");
  const output = $("#expert-bayesian-result");
  const ragSelect = form.elements.namedItem("rag_panel_run_id");
  const ragNote = $("#expert-bayesian-rag-status");
  const evolution = $("#expert-evolution");
  const evolutionEnabled = $("#expert-evolution-enabled");
  const evolutionPromotion = $("#expert-evolution-promotion");
  const evolutionRag = $("#expert-evolution-rag");
  const evolutionRound = $("#expert-evolution-round");
  const evolutionRestore = $("#expert-evolution-restore");
  const evolutionStatus = $("#expert-evolution-status");
  const evolutionEndpoint = "/api/expert/evolution";
  const endpoint = "/api/expert/bayesian";
  const portfolioLabels = {rebalance_days: "调仓间隔", top_n: "Top-N 候选", max_weight: "单股上限", max_industry_weight: "行业上限"};
  const capAxes = ["max_weight", "max_industry_weight"];
  const capInputs = ["min_pct", "max_pct", "step_pct"];
  const weightLabels = {knn_weight_pct: "KNN／多模态"};
  const periodLabels = {oos_1: "开发窗 1", oos_2: "开发窗 2", oos_3: "历史诊断窗 1", historical_replay: "历史诊断窗 2"};
  const modes = {
    portfolio: { tab: $("#expert-bayesian-mode"), labels: portfolioLabels, action: "启动组合参数优化" },
    blend_weight: { tab: $("#expert-weight-mode"), labels: weightLabels, action: "启动混合权重优化" },
    joint: { tab: $("#expert-joint-mode"), labels: {...weightLabels, ...portfolioLabels}, action: "启动联合优化" },
  };
  let defaults, job, timer, shown, configuredSearch, evolutionView, evolutionPending, epoch = 0;
  let scopeRoute, previewPending, previewedTrend = "";
  let ragCatalog, rememberedRagId = "";
  const pending = new Set();

  const active = (task) => ["queued", "running"].includes(task?.status);
  const inView = (version, search) => version === epoch && !page.hidden && !bayesianPage.hidden && expertBayesianMode() && expertBayesianSearch() === search;
  const taskSearch = (task) => bayesianSearchKind(task?.search_kind || task?.settings?.search_kind);
  const viewUrl = (search) => search === "portfolio" ? endpoint : `${endpoint}?search_kind=${search}`;
  const selectedRag = () => arr(ragCatalog?.items).find((item) => item.run_id === ragSelect.value);
  const selectedBlendStudy = () => expertParams().get("rag_panel") === ragSelect.value ? expertParams().get("blend_study") : null;
  function value(key, number) {
    if (!Number.isFinite(number)) return "—";
    if (key === "knn_weight_pct") return `${number}%／${100 - number}%`;
    return key.startsWith("max_") ? pct(number) : String(number);
  }
  function studyRoute(search, id) {
    const query = new URLSearchParams({ mode: "bayesian" });
    if (search !== "portfolio") query.set("search", search);
    if (id) query.set("study", id);
    return `#expert?${query}`;
  }
  function setLink(search, id) {
    const ragId = job?.settings?.rag_panel_run_id;
    const route = ragId ? `${expertRagStudyLink(ragId, search, job.settings?.blend_study_run_id)}&study=${encodeURIComponent(id)}` : studyRoute(search, id);
    if (search !== "joint") modes[search].tab.setAttribute("href", route);
    if (location.hash !== route) history.replaceState(null, "", route);
  }
  const submit = (path, body) => api(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const usesTrend = () => form.elements.trend_mode.value !== "off";
  const scopeKey = (search, id) => `${search}:${id || ""}`;

  function loadRagChoices(task, explicitStudy) {
    const items = arr(ragCatalog?.items);
    const selected = (explicitStudy ? task?.settings?.rag_panel_run_id : expertParams().get("rag_panel") ?? rememberedRagId) || "";
    const choices = items.map((item) => option(item.run_id,
      [expertRagSourceMode(item), expertRagPeriod(item), item.run_id].filter(Boolean).join(" · ")));
    if (selected && !items.some((item) => item.run_id === selected)) choices.push(option(selected, `归档暂不可用 · ${selected}`));
    ragSelect.replaceChildren(option("", "KNN＋多模态（旧版手动基线）"), ...choices);
    ragSelect.value = selected;
  }

  function configureTrialLimits(search, settings) {
    const fields = form.elements;
    const limits = ragSelect.value ? ragCatalog?.optimization_limits?.[search] : defaults?.defaults;
    if (!limits) return;
    fields.trials.max = limits.max_trials;
    fields.seed.max = limits.max_seed ?? 2147483647;
    fields.trials.value = settings?.trials ?? limits.trials;
    fields.seed.value = settings?.seed ?? limits.seed;
    for (const axis of capAxes) {
      const range = settings?.position_caps?.[axis] || limits.position_caps?.[axis];
      if (range) for (const key of capInputs) fields.namedItem(`${axis}_${key}`).value = range[key];
    }
  }

  function positionCaps() {
    return Object.fromEntries(capAxes.map((axis) => [axis, Object.fromEntries(capInputs.map((key) =>
      [key, form.elements.namedItem(`${axis}_${key}`).valueAsNumber]))]));
  }

  function trialInputs(search) {
    const fields = form.elements;
    const rag = selectedRag();
    if (rag) {
      const body = {search_kind: search, source_run_id: rag.source_run_id, rag_panel_run_id: rag.run_id,
        trials: fields.trials.valueAsNumber, seed: fields.seed.valueAsNumber};
      if (search === "portfolio" && selectedBlendStudy()) body.blend_study_run_id = selectedBlendStudy();
      if (search !== "blend_weight") body.position_caps = positionCaps();
      return body;
    }
    const trend = usesTrend();
    const source = trend ? defaults.trend_optimization : defaults;
    const body = {source_run_id: source.source_run_id, trials: fields.trials.valueAsNumber, seed: fields.seed.valueAsNumber};
    if (search !== "portfolio") body.search_kind = search;
    if (search === "joint" || trend) {
      Object.assign(body, {start: fields.start.value, end: fields.end.value, pool: fields.pool.value});
      if (body.pool === "manual") {
        body.symbols = [...new Set(fields.symbols.value.toUpperCase().split(/[\s,，、;；]+/).filter(Boolean))];
      }
    }
    if (search === "joint") body.position_caps = positionCaps();
    if (trend) {
      const mode = fields.trend_mode.value;
      body.trend = {mode, ...expertTrendInputs(form),
        search_atr: search === "joint" && fields.trend_search_atr.checked,
        variant_budget: fields.trend_variant_budget.valueAsNumber, confidence_mode: fields.trend_confidence_mode.value};
      if (mode === "compare" || mode === "conditioned") {
        for (const key of ["conditioned_run_id", "conditioned_model_version"]) {
          const value = fields.namedItem(key).value.trim();
          if (value) body.trend[key] = value;
        }
      }
    }
    return body;
  }

  function renderScopeFields() {
    const fields = form.elements;
    const search = expertBayesianSearch();
    const rag = Boolean(ragSelect.value);
    const editableCaps = search === "joint" || (rag && search === "portfolio");
    $("#expert-bayesian-editable-scope").hidden = scopeHint.hidden = rag;
    fields.start.disabled = fields.end.disabled = fields.pool.disabled = rag;
    const trend = usesTrend();
    const limits = trend ? defaults?.trend_optimization?.trend_limits : defaults?.date_limits;
    fields.start.min = limits?.min || "";
    fields.start.max = [fields.end.value, limits?.max].filter(Boolean).sort()[0] || "";
    fields.end.min = [fields.start.value, limits?.min].filter(Boolean).sort().at(-1) || "";
    fields.end.max = limits?.max || "";
    const manual = !rag && fields.pool.value === "manual";
    scopeSymbols.hidden = fields.symbols.disabled = !manual;
    fields.symbols.required = manual;
    $("#expert-bayesian-position-caps").hidden = $("#expert-bayesian-cap-hint").hidden = !editableCaps;
    const budget = rag && ragCatalog?.optimization_limits?.[search];
    let combinations = budget?.combinations_without_caps;
    for (const axis of capAxes) {
      for (const name of capInputs) fields.namedItem(`${axis}_${name}`).disabled = !editableCaps;
      const minimum = fields.namedItem(`${axis}_min_pct`).valueAsNumber;
      const maximum = fields.namedItem(`${axis}_max_pct`);
      maximum.setCustomValidity(maximum.valueAsNumber < minimum ? "最高值须大于或等于最低值。" : "");
      const step = fields.namedItem(`${axis}_step_pct`).valueAsNumber;
      if (budget && editableCaps && maximum.valueAsNumber >= minimum && step > 0) {
        combinations *= 1 + Math.floor((maximum.valueAsNumber - minimum) / step);
      }
    }
    if (budget && combinations > 0) fields.trials.max = Math.min(budget.max_trials, combinations);
    const bounds = limits?.min && limits?.max ? `可评估 ${limits.min} 至 ${limits.max}。` : "";
    scopeHint.textContent = trend ? `${bounds}使用已封存的开发窗口。本次优化仅用于研究。` :
      `${bounds}完整区间的全池任务可参与自动升级，自定义区间和手选股票用于研究。`;
  }

  function clearScopePreview() {
    previewedTrend = "";
    scopePreview.replaceChildren();
    scopePreview.hidden = true;
  }

  function loadScope(view, task, search, id) {
    const route = scopeKey(search, id || ragSelect.value);
    if (scopeRoute !== route) {
      const settings = id ? task?.settings : null;
      const fields = form.elements;
      const trend = settings?.trend;
      const trail = view.trend_optimization;
      const dateDefaults = trend || search !== "joint" ? trail?.trend_limits : view.date_limits;
      fields.trend_mode.value = trend?.mode || "off";
      fields.trend_mode.querySelector('option[value="compare"]').disabled = search !== "joint";
      for (const key of [...expertTrendKeys, "variant_budget"]) {
        fields.namedItem(`trend_${key}`).value = (trend && (trend[key] ?? expertLegacyIndicators[key])) ?? trail?.defaults?.[key] ?? "";
      }
      fields.trend_search_atr.checked = trend?.search_atr === true;
      fields.trend_confidence_mode.value = trend?.confidence_mode || "fixed";
      fields.conditioned_run_id.value = trend?.conditioned_run_id || "";
      fields.conditioned_model_version.value = trend?.conditioned_model_version || "";
      $("#expert-bayesian-trend-candidates").innerHTML = arr(trail?.conditioned_candidates).map((candidate) =>
        `<option value="${h(candidate.run_id)}">${h(`${candidate.start} 至 ${candidate.end} · ${expertTrendLabel(candidate)}${candidate.knn_provenance ? " · 含近邻证据" : ""}`)}</option>`).join("");
      fields.start.value = settings?.start || dateDefaults?.min || "";
      fields.end.value = settings?.end || dateDefaults?.max || "";
      fields.pool.value = settings?.pool || view.defaults?.pool || "full";
      fields.symbols.value = arr(settings?.symbols).join("\n");
      configureTrialLimits(search, settings);
      scopeRoute = route;
      clearScopePreview();
    }
    renderScopeFields();
  }

  function renderTrendFields(search, submitting) {
    const fields = form.elements;
    const joint = search === "joint";
    const enabled = usesTrend();
    const method = fields.trend_mode.value;
    const conditioned = enabled && method !== "rerank";
    trendFields.hidden = !enabled;
    trendFields.disabled = !enabled || !defaults?.trend_optimization?.available || submitting;
    if (method === "rerank") fields.trend_confidence_mode.value = "fixed";
    fields.trend_confidence_mode.disabled = method === "rerank";
    $("#expert-bayesian-trend-search").hidden = fields.trend_search_atr.disabled = !joint;
    $("#expert-bayesian-trend-budget").hidden = fields.trend_variant_budget.disabled = !joint || !fields.trend_search_atr.checked;
    $("#expert-bayesian-trend-model").hidden = fields.conditioned_run_id.disabled = fields.conditioned_model_version.disabled = !conditioned;
    const note = $("#expert-bayesian-trend-model-note");
    note.hidden = !conditioned;
    note.textContent = joint ? "留空会先匹配已封存的同口径模型，再训练缺少的 ATR 组合。" : "留空会匹配已封存的同口径模型。";
  }

  function scopeEvidence(scope, windows, development, confirmation) {
    const requestedStart = scope?.request_start || scope?.start;
    const requestedEnd = scope?.request_end || scope?.end;
    const requested = requestedStart && requestedEnd
      ? `<p class="field-help">请求区间 ${h(requestedStart)} 至 ${h(requestedEnd)}</p>` : "";
    const symbols = arr(scope?.symbols);
    const pool = scope?.pool === "manual" ? `<details class="expert-bayesian-range expert-bayesian-symbol-list"><summary>手选股票 ${count(symbols.length)} 只</summary><p>${h(symbols.join("、"))}</p></details>`
      : scope?.pool === "full" ? '<p class="field-help">股票池 全部合格股票</p>' : "";
    const dates = [...arr(development).map((key, index) => [key, `开发窗 ${index + 1}`]), ...arr(confirmation).map((key) => [key, "保留窗"])]
      .filter(([key]) => windows?.[key]).map(([key, label]) => {
        const {start: from, end: through, sessions} = windows[key];
        return [label, `${h(from)} 至 ${h(through)}`, count(sessions)];
      });
    const use = scope?.production_eligible === false || scope?.research_only === true ? '<p class="field-help">用途 自定义口径研究</p>' : "";
    return requested + use + pool + (dates.length ? scrollTable([["评估窗口"], ["实际交易日期"], ["交易日", "numeric"]], dates) : "");
  }

  function capEvidence(space) {
    return capAxes.map((axis) => {
      const points = arr(space?.[axis]).filter(Number.isFinite).map((item) => Math.round(item * 100));
      if (!points.length) return "";
      const range = points.length === 1 ? `${points[0]}% 固定`
        : `${points[0]}% 至 ${points.at(-1)}%，每档 ${points[1] - points[0]} 个百分点`;
      return `<p class="field-help">${h(portfolioLabels[axis])}搜索 ${h(range)}</p>`;
    }).join("");
  }

  function trendPreviewEvidence(result) {
    const trend = result.trend;
    if (!trend) return "";
    const variants = Object.entries(result.trend_variants || {}).map(([id, item]) => [
      h(id), h(trendModes[item.mode] || item.mode || "—"),
      item.atr_period == null ? "—" : h(expertTrendLabel(item)),
      h(item.archive?.source_run_id || (item.fit ? "训练新版本" : "—")),
    ]);
    const grid = result.atr_search_space;
    const sampleRows = Object.entries(result.samples || {}).flatMap(([id, folds]) => Object.entries(folds).map(([key, fold]) => [
      h(id), h(key), ...["train", "validation", "calibration", "evaluation"].map((part) => count(fold[part]?.after_rows)),
    ]));
    return `<dl class="coverage">${metricItems([["SuperTrend", trendModes[trend.mode]],
      ["融合方式", trend.confidence_mode === "distance" ? "按 KNN 邻居距离调整" : "固定混合权重"],
      ["预计重训", count(result.estimated_retrains)],
      ...(grid ? [["周期搜索范围", arr(grid.period).join("／")], ["倍数搜索范围", arr(grid.multiplier).join("／")]] : []),
    ])}</dl>` + (variants.length ? scrollTable([["版本"], ["趋势口径"], ["ATR 与 EMA"], ["来源研究"]], variants) : "") +
      (sampleRows.length ? `<details class="expert-bayesian-range"><summary>上行样本与评估覆盖</summary>${scrollTable(
        [["版本"], ["窗口"], ["成熟训练股日", "numeric"], ["成熟验证股日", "numeric"], ["成熟校准股日", "numeric"], ["评估股日", "numeric"]], sampleRows,
      )}</details>` : "");
  }

  function ragEffectiveSettings(result) {
    const settings = result.settings;
    const limits = result.limits;
    const expense = result.expense_model;
    const fixed = result.fixed_blend;
    const search = result.search_space;
    const rate = (amount) => Number.isFinite(amount) ? `万分之 ${decimals(amount * 10000, 2)}` : "—";
    const rows = [
      ["来源专家", settings.source_run_id],
      ["试验组数", `${count(settings.trials)} / ${count(limits.independent_combinations)} 个独立组合`],
      ["随机种子", settings.seed],
      ["初始资金", `${count(result.initial_cash)} 元`],
      ["常规佣金", rate(expense.commission)],
      ["常规滑点", rate(expense.slippage)],
    ];
    if (fixed) {
      const expert = 100 - fixed.rag_weight_pct;
      const knn = expert * fixed.knn_weight_pct / 100;
      rows.push(["固定权重", `KNN ${decimals(knn, 2)}% · 多模态 ${decimals(expert - knn, 2)}% · RAG ${fixed.rag_weight_pct}%`]);
    }
    for (const [key, label] of Object.entries(portfolioLabels)) {
      if (result.fixed_portfolio) rows.push([`${label}（固定）`, value(key, result.fixed_portfolio[key])]);
      else if (search[key] && !capAxes.includes(key)) rows.push([label, search[key].join("、")]);
    }
    return `<dl class="coverage">${metricItems(rows)}</dl><p class="field-help">开发窗按双倍成本比较。收盘后评分，下一交易日开盘模拟成交。</p>`;
  }

  async function previewScope() {
    const version = epoch;
    const search = expertBayesianSearch();
    if (preview.disabled || !form.reportValidity()) return;
    const body = trialInputs(search);
    previewPending = body;
    scopePreview.hidden = false;
    scopePreview.textContent = "正在核对日期、股票池和仓位上限…";
    renderJob();
    const current = () => inView(version, search) && JSON.stringify(body) === JSON.stringify(trialInputs(search));
    try {
      const result = await submit(`${endpoint}/preflight`, body);
      if (current()) {
        previewedTrend = body.trend ? JSON.stringify(body) : "";
        scopePreview.innerHTML = scopeEvidence(result.scope || result.settings, result.windows, result.development_folds, result.confirmation_folds) +
          (result.rag_panel ? ragEffectiveSettings(result) : "") + capEvidence(result.search_space) + trendPreviewEvidence(result);
      }
    } catch (error) {
      if (current()) {
        scopePreview.hidden = false;
        scopePreview.textContent = error.message;
      }
    } finally {
      if (previewPending === body) previewPending = null;
      if (inView(epoch, search)) renderJob();
    }
  }

  function renderEvolution(note) {
    const view = evolutionView;
    evolutionEnabled.checked = !!view?.enabled;
    evolutionPromotion.checked = !!view?.promotion_enabled;
    evolutionRag.checked = !!view?.rag_round_enabled;
    evolutionEnabled.disabled = evolutionRag.disabled = evolutionPromotion.disabled = !view || !!evolutionPending;
    evolutionRestore.hidden = !(view?.restorable_rag_model_id || view?.restorable_release_id);
    evolutionRestore.disabled = !!evolutionPending;
    const state = view?.job?.status;
    const jobNote = {queued: "自动试验已排队", running: "自动试验运行中", paused: "自动试验已暂停",
      completed: "上次自动试验已完成", failed: "上次自动试验中断"}[state];
    const dateNote = view?.submitted_date && jobNote ? `${jobNote} · 截至 ${view.submitted_date}` : jobNote;
    const message = view?.enabled ? dateNote && view.state === "submitted" ? dateNote : view.message || "等待合格的盘后数据更新。"
      : "自动联合优化已暂停。";
    const promotion = expertPromotionText(view?.promotion_enabled, view?.promotion_effective, view?.promotion_disabled_reasons);
    const round = view?.rag_round;
    evolutionRound.hidden = !round?.round_id;
    if (round?.round_id) evolutionRound.href = `/api/expert/rag-rounds/${encodeURIComponent(round.round_id)}/development.json`;
    const modes = {single: "单次试验", trend: "SuperTrend", blend_weight: "混合权重", portfolio: "组合参数",
      joint: "联合优化", rotation: "重点候选 P7 四批容差 2 点"};
    const chosen = round?.selected ? [modes[round.selected.entrypoint] || "本轮候选",
      {standard: "普通全样本", supertrend: "SuperTrend 上行样本"}[round.selected.mode],
      `RAG ${round.selected.params?.rag_weight_pct}%`].filter(Boolean).join(" · ") : "";
    const direct = view?.direct_release;
    const directMode = direct?.enabled || (typeof window !== "undefined" && window.RoundWinner?.enabled);
    const archived = directMode && round?.round_id && round.round_id !== direct?.round_id;
    evolutionRound.textContent = archived ? "查看历史研究报告" : "查看本轮训练报告";
    if (directMode && view) {
      evolutionStatus.textContent = note || [message, !archived && chosen,
        view.promotion_effective ? "按本轮第一名接管" : "自动接管已暂停",
        !archived && expertSearchSummary(round?.search_summary)].filter(Boolean).join(" · ");
      return;
    }
    evolutionStatus.textContent = note || (view ? [message, chosen, expertConfirmationText(round), promotion,
      round?.calendar_warning, expertSearchSummary(round?.search_summary)].filter(Boolean).join(" · ") : "读取自动优化设置…");
  }

  async function refreshEvolution(version) {
    try {
      const view = await api(evolutionEndpoint);
      if (!inView(version, "joint") || evolutionPending) return;
      evolutionView = view;
      renderEvolution();
      if (view.enabled && !ragSelect.value && !usesTrend() && !expertParams().has("study") && !active(job) && !pending.has("joint")
          && view.job?.run_id !== job?.run_id && view.job?.kind === "bayesian" && taskSearch(view.job) === "joint"
          && (!job || view.job.created_at > job.created_at)) {
        job = view.job;
        output.replaceChildren();
        shown = null;
        renderJob();
        await refreshResult(version, "joint");
      }
    } catch (error) {
      if (inView(version, "joint")) renderEvolution(error.message);
    }
  }

  function renderBaseline(view, search) {
    const root = $("#expert-bayesian-baseline");
    const rag = selectedRag();
    if (ragSelect.value) {
      const limits = ragCatalog?.optimization_limits?.[search];
      if (!rag || !limits) {
        root.textContent = "请刷新并选择可用的 RAG 归档。";
        return;
      }
      const points = limits.rag_weights_pct;
      const weight = search === "portfolio"
        ? selectedBlendStudy() ? `复用权重研究 ${selectedBlendStudy()} 的 RAG 比例` : `RAG 固定 ${limits.default_blend.rag_weight_pct}%`
        : `RAG 按 ${points[0]}% 至 ${points.at(-1)}% 搜索，共 ${points.length} 档`;
      const locked = search === "blend_weight" ? "固定持仓、行业上限和调仓间隔。" : "搜索持仓、行业上限和调仓间隔。";
      root.innerHTML = expertRagPanelMetrics(rag) + `<div class="panel-inset"><p class="field-help">${h(weight)}，剩余权重始终按 KNN 68% 和多模态 32% 分配。${locked}</p>
        <p class="field-help">股票池、日期、趋势口径及费用随归档锁定。对照为同一归档的 RAG 0%。</p></div>`;
      return;
    }
    if (usesTrend()) {
      const source = view.trend_optimization;
      if (!source?.available) {
        root.textContent = source?.reason || "SuperTrend 研究基线暂不可用。";
        return;
      }
      const limits = source.trend_limits;
      root.innerHTML = `<div class="stock-chart-note">趋势研究对照 ${h(source.source_run_id)} · 开发窗 ${h(limits.min)} 至 ${h(limits.max)}</div>
        <dl class="coverage">${metricItems([["线上 KNN／多模态", value("knn_weight_pct", source.baseline?.knn_weight_pct)],
        ...Object.entries(portfolioLabels).map(([key, label]) => [label, value(key, source.baseline?.[key])])])}</dl>`;
      return;
    }
    if (!view.available) {
      root.textContent = view.reason;
      return;
    }
    const weight = search === "blend_weight";
    const joint = search === "joint";
    const settings = Object.entries(portfolioLabels).map(([key, label]) => [label, value(key, (weight ? view.fixed_portfolio : view.baseline)?.[key])]);
    if (weight) settings.unshift(["冻结对照 KNN／多模态", value("knn_weight_pct", view.baseline?.knn_weight_pct)]);
    if (joint) settings.unshift(["线上 KNN／多模态", value("knn_weight_pct", view.baseline?.knn_weight_pct)]);
    const ranges = Object.entries(modes[search].labels).map(([key, label]) => {
      if (joint && capAxes.includes(key)) return "";
      const entries = arr(view.search_space?.[key]).map((item) => value(key, item));
      const range = key === "knn_weight_pct" && entries.length ? `${entries[0]} 至 ${entries.at(-1)}，KNN 权重每档 1 个百分点` : entries.join("／");
      return `<dt>${h(label)}</dt><dd>${h(range)}</dd>`;
    }).join("");
    const hardware = view.gpu_profile;
    const gpu = search !== "portfolio" ? "" : hardware?.recommended_chunk ? `<p class="field-help">CUDA 实测建议分块 ${count(hardware.recommended_chunk)} · 冻结 ${count(hardware.evaluation_rows)} 行对账通过 · 当前生产使用分块 ${count(view.query_chunk)}</p>` : h(view.gpu_profile_issue || "");
    if (search === "portfolio") settings.push(["CUDA 查询分块", count(view.query_chunk)]);
    const evidence = joint && window.RoundWinner?.enabled ? "贝叶斯 TPE 搜索混合权重与组合参数。全池方案按同一窗口、股票池与成本复算，本轮第一名通过核验后接管。" : joint ? "用贝叶斯 TPE 同时搜索混合权重与组合参数。领先候选和线上策略使用相同交易日、股票池与成本复算。完整区间的全池任务先登记候选，再由共同策略轮完成独立同窗比较和生产替换。"
      : weight ? "固定冻结对照的组合和费用，复用两路日排名。每组按双倍成本重跑开发窗账本，另用已披露历史窗口复核领先候选。"
      : "复用冻结混合评分。先核验前 12 组，再继续剩余搜索。GPU 分块另行核对吞吐与结果一致性。";
    const activeTuned = view.active_tuned_run_id ? `<p class="field-help">当前生产回退采用优化运行 ${h(view.active_tuned_run_id)}。</p>` : "";
    const source = joint ? `两路评分冻结于 ${h(view.model_as_of)} · 可比数据截至 ${h(view.latest_scoreable_date)} · ${h(view.source_run_id)}`
      : `冻结对照 ${h(view.source_run_id)} · 冻结于 ${h(view.model_as_of)}`;
    root.innerHTML = `<div class="stock-chart-note">${source}</div>${activeTuned}` +
      `<dl class="coverage">${metricItems(settings)}</dl>${gpu}` +
      `<details class="expert-bayesian-range"><summary>${joint ? "搜索范围与升级规则" : "搜索范围与验收口径"}</summary><dl class="coverage">${ranges}</dl>` +
      `<p class="field-help">${h(evidence)}</p></details>`;
  }

  function renderJob() {
    const search = expertBayesianSearch();
    const submitting = pending.has(search);
    start.textContent = modes[search].action;
    const joint = search === "joint";
    const trend = usesTrend();
    const rag = Boolean(ragSelect.value);
    const limits = ragCatalog?.optimization_limits?.[search];
    const available = rag ? Boolean(defaults && selectedRag() && limits) : trend ? defaults?.trend_optimization?.available : defaults?.available;
    const trials = form.elements.trials;
    const invalidBudget = rag && available && !trials.validity.valid;
    ragSelect.disabled = !defaults || submitting || active(job);
    ragNote.textContent = (rag && !available ? "这份 RAG 归档暂不可用，请重新选择。" : ragCatalog?.error ||
      (!arr(ragCatalog?.items).length ? "可在单次试验或 SuperTrend 上行样本训练生成全量 RAG 归档。" : ""));
    if (joint && defaults && !available && (rag || !trend)) {
      const reason = rag ? "所选 RAG 归档暂不可用。" : defaults.reason || "混合策略基线暂不可用。";
      const items = arr(ragCatalog?.items).filter(item => item.run_id && item.source_run_id &&
        item.start && item.end && item.start <= item.end && ["standard", "supertrend"].includes(item.mode))
        .sort((a, b) => b.end.localeCompare(a.end));
      const source = items.find(item => item.mode === "standard") || items[0];
      if (ragCatalog?.error || (source && !limits)) {
        ragNote.textContent = reason + (ragCatalog?.error || "归档优化参数缺失。") + " 请刷新后重试。";
      } else if (!source) {
        ragNote.textContent = reason + "请先通过单次试验或 SuperTrend 上行样本训练生成全量 RAG 归档。";
      } else {
        ragNote.textContent = reason + "可改用全量 RAG 归档，选择后锁定股票池、日期和费用。 ";
        const choose = document.createElement("button");
        choose.type = "button";
        choose.className = "table-button";
        choose.textContent = `选择${expertRagSourceMode(source)} · ${expertRagPeriod(source)}`;
        choose.disabled = ragSelect.disabled || !!previewPending;
        choose.addEventListener("click", () => {
          ragSelect.value = source.run_id;
          ragSelect.dispatchEvent(new Event("input", {bubbles:true}));
        });
        ragNote.append(choose);
      }
    }
    if (rag && available) {
      ragNote.textContent = invalidBudget ? `试验组数须为 1 至 ${trials.max} 的整数。` :
        `当前范围最多 ${trials.max} 组。` + (trials.valueAsNumber <= limits.startup_trials ?
          `仅启动采样。前 ${limits.startup_trials} 组用于初始化。` : "");
    }
    scopeFields.hidden = rag ? search === "blend_weight" : !joint && !trend;
    preview.hidden = !rag && scopeFields.hidden;
    scopeFields.disabled = !available || scopeFields.hidden || submitting;
    preview.disabled = !available || preview.hidden || submitting || !!previewPending || invalidBudget;
    start.disabled = submitting || !available || active(job) || !!previewPending || invalidBudget ||
      (!rag && trend && previewedTrend !== JSON.stringify(trialInputs(search)));
    $("#expert-bayesian-trend-choice").hidden = rag;
    form.elements.trend_mode.disabled = !defaults || submitting || rag;
    evolution.hidden = !joint || ((trend || rag) && !globalThis.RoundWinner?.enabled);
    renderTrendFields(search, submitting);
    if (rag) trendFields.hidden = trendFields.disabled = true;
    pause.hidden = !active(job) || job?.phase === "production_comparison";
    pause.disabled = submitting || !!job?.pause_requested;
    resume.hidden = !["paused", "failed"].includes(job?.status);
    resume.textContent = job?.registration_retryable ? "仅重试登记" : "恢复原任务";
    resume.disabled = submitting;
    progress.hidden = !job;
    if (!job) return;
    const state = job.status;
    const phase = {verify_inputs: "核对评分与行情证据", baseline: "复算生产对照", bayesian_trials: {
      joint: "联合搜索权重与组合参数", blend_weight: "搜索混合权重", portfolio: "搜索组合参数",
    }[search],
      historical_confirmation: search === "joint" ? "保留区间回测" : "执行历史诊断对照",
      production_comparison: "与线上策略比较", finalizing: "封存优化结果"}[job.phase];
    $("#expert-bayesian-phase").textContent = job.registration_retryable ? "结果已封存，登记待重试" :
      {queued: "试验已排队", paused: "试验已暂停", failed: "任务中断", completed: "试验已完成"}[state] || phase || "正在运行";
    const done = state === "completed" && !job.settings?.trend ? job.settings?.trials : job.progress?.completed;
    const total = job.progress?.total ?? job.settings?.trials;
    const fraction = Number.isFinite(done) && total > 0 ? done / total : null;
    if (fraction !== null) bar.value = fraction * 100;
    else bar.removeAttribute("value");
    $("#expert-bayesian-count").textContent = fraction === null ? "" : `${done}／${total} 组`;
    const params = job.leader?.params;
    const lead = params ? `当前领先 第 ${job.leader.number} 组 · ${Object.keys(modes[search].labels).map((key) => value(key, params[key])).join("／")}` : "";
    const settings = joint || job.settings?.trend ? job.settings : null;
    const period = settings?.start && settings?.end ? `${settings.start} 至 ${settings.end}`
      : settings?.end ? `比较截至 ${settings.end}` : "";
    const pool = settings?.pool === "manual" ? `手选 ${count(arr(settings.symbols).length)} 只` : settings?.pool === "full" ? "全部合格股票" : "";
    $("#expert-bayesian-job-note").textContent = [job.pause_requested ? "本组结束后暂停。" : job.message,
      settings?.trend && trendModes[settings.trend.mode], lead, period, pool, job.run_id].filter(Boolean).join(" · ");
  }

  function renderTrendResult(result, id, search) {
    const trend = result.trend;
    const labels = modes[search].labels;
    const params = result.selected?.params || {};
    const trialValue = (key, values) => value(key, key.startsWith("max_") && Number.isFinite(values?.[`${key}_pct`])
      ? values[`${key}_pct`] / 100 : values?.[key]);
    const groupLabels = {incumbent: "当前策略", same_pool: "上行池内重排",
      conditioned: trend.confidence_mode === "distance" ? "上行样本模型 · 距离融合" : "上行样本模型",
      conditioned_fixed: "上行样本模型 · 固定权重"};
    const groups = Object.entries(result.comparisons || {}).filter(([key]) => Object.hasOwn(groupLabels, key));
    const rows = groups.flatMap(([key, row]) => [["double", "双倍成本"], ["normal", "常规成本"]].flatMap(([cost, label]) => {
      const summary = row.development?.[cost];
      const metrics = summary?.aggregate;
      return metrics ? [[groupLabels[key], label, pct(metrics.total_return ?? metrics.compounded_return),
        pct(summary.median_excess_return ?? metrics.median_excess_return),
        pct(metrics.max_drawdown ?? metrics.worst_drawdown), pct(metrics.mean_daily_turnover),
        pct(summary.scoring?.mean_effective_knn_weight)]] : [];
    }));
    const variants = result.search_identity?.variants || {};
    const chosenVariant = variants[params.variant];
    const chosenArchive = result.model_versions?.[params.variant];
    const scoring = result.selected?.development?.double?.scoring;
    const trials = arr(result.trials).map((trial) => [count(trial.number),
      h(trendModes[variants[trial.params?.variant]?.mode] || trial.params?.variant || "—"),
      h(variants[trial.params?.variant]?.atr_period == null ? "—" : expertTrendLabel(variants[trial.params.variant])),
      ...Object.keys(labels).map((key) => h(trialValue(key, trial.params))), pct(trial.objective),
      h(trial.error || (trial.state === "failed" ? "失败" : trial.drawdown_eligible === false ? "回撤超限" : "完成"))]);
    const comparisons = rows.length ? scrollTable([["策略"], ["成本"], ["复合净收益", "numeric"], ["超额中位数", "numeric"],
      ["最大回撤", "numeric"], ["日均换手", "numeric"], ["平均实际 KNN 权重", "numeric"]], rows) : "";
    const windows = result.windows || result.search_identity?.windows;
    const scope = scopeEvidence(result.scope, windows, result.development_folds || Object.keys(windows || {}), []);
    output.innerHTML = `<section class="panel"><div class="panel-head"><h3>SuperTrend ${h(trendModes[trend.mode] || "优化")}结果</h3>
      <a class="button button-quiet" href="${endpoint}/${encodeURIComponent(id)}/report.json">下载完整结果</a>
      ${chosenArchive ? `<a class="button button-quiet" href="#expert?${new URLSearchParams({mode: "trend", run: chosenArchive.source_run_id})}">评分来源</a>` : ""}</div>
      <div class="panel-inset">${scope}<dl class="coverage">${metricItems([
      ["用途", "开发窗研究"], ["趋势口径", expertTrendLabel(trend)],
      ["领先趋势方案", chosenVariant ? `${trendModes[chosenVariant.mode]}${chosenVariant.atr_period == null ? "" : ` · ${expertTrendLabel(chosenVariant)}`}` : "—"],
      ["开发窗回撤约束", result.drawdown_qualified ? "通过" : "未达到"],
      ...(scoring ? [["平均实际 KNN 权重", pct(scoring.mean_effective_knn_weight)],
        ...(scoring.score_origins ? [["原生近邻股日", count(scoring.score_origins.neighbor || 0)],
          ["条件分位数股日", count(scoring.score_origins.conditional_fallback || 0)]] : [])] : []),
      ...Object.entries(labels).map(([key, label]) => [label, trialValue(key, params)]),
    ])}</dl>${comparisons}${trials.length ? `<details class="expert-bayesian-range"><summary>完整试验记录</summary>${scrollTable(
      [["组次"], ["策略"], ["ATR 与 EMA"], ...Object.values(labels).map((label) => [label, "numeric"]), ["开发目标", "numeric"], ["状态"]], trials,
    )}</details>` : ""}</div></section>`;
  }

  function renderRagResult(result, id, search) {
    const item = arr(ragCatalog?.items).find((entry) => entry.run_id === result.rag_panel_run_id) || result.rag_panel;
    const comparison = result.holdout?.double;
    const baseline = result.baseline?.params || {};
    const selected = result.selected?.params || {};
    const identity = result.search_identity || {};
    const fixedExpert = identity.expert_mix === "fixed_68_32";
    const space = identity.search_space || result.search_space || {};
    const blends = arr(space.blend);
    const searchDetails = [
      ["随机种子", identity.seed ?? "—"], ["试验预算", count(identity.trials ?? result.total_trials)],
      ["权重档数", blends.length ? count(blends.length) : "固定"],
      ["候选数量", arr(space.top_n).join("、") || "固定"], ["调仓间隔", arr(space.rebalance_days).join("、") || "固定"],
    ];
    if (fixedExpert && blends.length) searchDetails.push(["RAG 比例（%）", blends.map((pair) => String(pair).split(":")[1]).join("、")]);
    const weight = (params, key) => Number.isFinite(params[key]) ? `${decimals(params[key], 2)}%` : "—";
    const paramsWithMultimodal = (params) => {
      const expert = 100 - params.rag_weight_pct;
      const knn = fixedExpert ? expert * params.knn_weight_pct / 100 : params.knn_weight_pct;
      return {...params, knn_weight_pct: knn, multimodal_weight_pct: expert - knn};
    };
    const settings = [["KNN", "knn_weight_pct"], ["多模态", "multimodal_weight_pct"], ["RAG", "rag_weight_pct"]]
      .map(([label, key]) => [label, weight(paramsWithMultimodal(baseline), key), weight(paramsWithMultimodal(selected), key)])
      .concat(Object.entries(portfolioLabels).map(([key, label]) => [h(label), value(key, baseline[key]), value(key, selected[key])]));
    const returns = [["常规成本", "normal"], ["双倍成本", "double"]].map(([label, key]) => {
      const row = result.holdout?.[key] || {};
      return [label, pct(row.baseline_net_return), pct(row.candidate_net_return),
        Number.isFinite(row.net_return_improvement) ? `${decimals(100 * row.net_return_improvement, 2)} 个百分点` : "—"];
    });
    const coverage = Object.entries(result.coverage || {}).map(([fold, row]) => [h(fold === "oos_3" ? "保留窗" : periodLabels[fold] || fold),
      count(row.eligible_stocks), count(row.candidate_stock_days), count(row.rag_stock_days), count(row.fallback_stock_days)]);
    const rows = arr(result.trials).map((trial) => {
      const params = paramsWithMultimodal(trial.params || {});
      return [count(trial.number), ...["knn_weight_pct", "multimodal_weight_pct", "rag_weight_pct"].map((key) => weight(params, key)),
        ...Object.keys(portfolioLabels).map((key) => value(key, params[key])),
        pct(trial.objective), h(trial.error || (trial.state === "failed" ? "失败" : "完成"))];
    });
    const downloads = arr(result.artifacts).map((file) => [h(file.path), h(file.sha256)]);
    const reserved = result.evaluation_window || {};
    const holdoutMetric = (arm, key) => arm?.historical_confirmation?.double?.aggregate?.[key];
    const diagnostics = [["最大回撤", "worst_drawdown"], ["日均换手", "mean_daily_turnover"]].map(([label, key]) =>
      [label, pct(holdoutMetric(result.baseline, key)), pct(holdoutMetric(result.selected, key))]);
    const decision = !comparison ? "保留窗对比暂不可用。" : comparison.better_comparable_net_return ?
      "候选的双倍成本净收益高于同口径对照。" : "候选的双倍成本净收益未超过同口径对照。";
    output.innerHTML = panel("全量 RAG 优化复验", metrics([["优化运行", id], ["RAG 归档", result.rag_panel_run_id],
      ["保留窗", expertRagPeriod(reserved)], ["保留窗交易日", count(reserved.sessions)]]) +
      `<div class="panel-inset"><p>${h(decision)}</p><a class="table-button" href="${endpoint}/${encodeURIComponent(id)}/report.json" download>下载复验报告</a></div>` +
      scrollTable([["保留窗"], ["对照净收益", "numeric"], ["候选净收益", "numeric"], ["净收益变化", "numeric"]], returns) +
      scrollTable([["保留窗 · 双倍成本"], ["对照", "numeric"], ["候选", "numeric"]], diagnostics) +
      scrollTable([["设置"], ["对照", "numeric"], ["候选", "numeric"]], settings)) +
      (coverage.length ? panel("各窗口的评分覆盖", scrollTable([["窗口"], ["合格股票", "numeric"], ["候选股票日", "numeric"],
        ["有效 RAG 股票日", "numeric"], ["回退股票日", "numeric"]], coverage)) : "") +
      (item?.run_id ? expertRagPanelResult(item, search === "blend_weight" ? id : null) : "") +
      (rows.length ? `<details class="panel"><summary>搜索范围和开发窗试验记录</summary>${metrics(searchDetails)}${capEvidence(space)}
        ${scrollTable([["组次", "numeric"], ["KNN 权重", "numeric"], ["多模态权重", "numeric"], ["RAG 权重", "numeric"],
          ...Object.values(portfolioLabels).map((label) => [label, "numeric"]), ["双倍成本净收益", "numeric"], ["状态"]], rows)}</details>` : "") +
      (downloads.length ? `<details class="panel"><summary>归档账本及校验摘要</summary>${scrollTable([["运行相对路径"], ["SHA-256"]], downloads)}</details>` : "");
  }

  function prependPackageSummary(result) {
    const receipt = result.package_receipt;
    if (!receipt) return;
    const registered = receipt.status === "registered" && receipt.verified === true;
    const state = registered ? "registered" : receipt.status;
    const labels = {failed: "登记失败", unverified: "登记证据待核验", legacy_unmanaged: "旧归档未纳入完整包登记"};
    const checks = [["cash", "现金"], ["equity", "权益"], ["next_session", "次日成交"],
      ["no_leakage", "时点核验"], ["risk_constraints", "风险约束"]].map(([key, label]) =>
      `${label}：${receipt.checks?.[key] === true ? "通过" : receipt.checks?.[key] === false ? "未通过" : "待核验"}`).join(" · ");
    output.insertAdjacentHTML("afterbegin", panel("完整策略包登记记录", `<div class="panel-inset" data-expert-package-summary="${h(state)}">
      <p class="field-help">以下为登记时的研究状态。当前执行版本及接管规则见自动进化。</p>
      <p><strong>${h(registered ? "完整策略包已登记" : labels[state] || "完整策略包待核验")}</strong> · 研究候选</p>
      <p>${h(receipt.error || receipt.reason || receipt.research_selection?.reason || "登记结果仅说明该次优化的研究候选状态。")}</p>
      <p class="field-help">${h(checks)} · 独立同窗确认：${receipt.checks?.independent_oos === true ? "已核验" : "待确认"}</p>
      ${receipt.package_id ? `<dl class="current-model-identity">${identityMetric("完整策略版本", receipt.package_id)}${identityMetric("核验记录", receipt.evaluation_id)}</dl>` : ""}</div>`));
  }

  function renderResult(result, id, search) {
    if (result.schema === "khquant_expert_full_rag_study_v1") {
      renderRagResult(result, id, search);
      prependPackageSummary(result);
      return;
    }
    if (result.trend) {
      renderTrendResult(result, id, search);
      prependPackageSummary(result);
      return;
    }
    const production = result.package_receipt ? {} : result.publication || {};
    const automatic = result.package_receipt ? {} : result.automatic_fallback || {};
    const baseline = result.baseline || {};
    const selected = result.selected || {};
    const weight = search === "blend_weight";
    const joint = search === "joint";
    const labels = modes[search].labels;
    const candidateLabel = joint ? "领先候选" : weight ? "研究领先权重" : "研究领先组合";
    const baselineLabel = joint ? "启动时线上策略" : "冻结对照";
    const params = Object.entries(labels).map(([key, label]) => [h(label), h(value(key, baseline.params?.[key])), h(value(key, selected.params?.[key]))]);
    const metric = (side, period, cost, key) => side?.[period]?.[cost]?.aggregate?.[key];
    const compare = [
      joint ? ["开发窗 · 双倍成本复合净收益", "development", "double", "compounded_return"]
        : ["开发窗 · 双倍成本超额中位数", "development", "double", "median_excess_return"],
      [joint ? "保留窗 · 常规成本复合净收益" : "历史诊断 · 常规成本复合净收益", "historical_confirmation", "normal", "compounded_return"],
      [joint ? "保留窗 · 双倍成本复合净收益" : "历史诊断 · 双倍成本复合净收益", "historical_confirmation", "double", "compounded_return"],
      [joint ? "保留窗 · 双倍成本最大回撤" : "历史诊断 · 双倍成本最差回撤", "historical_confirmation", "double", "worst_drawdown"],
      [joint ? "保留窗 · 双倍成本日均换手" : "历史诊断 · 双倍成本日均换手", "historical_confirmation", "double", "mean_daily_turnover"],
    ].map(([name, ...fields]) => [h(name), pct(metric(baseline, ...fields)), pct(metric(selected, ...fields))]);
    const rows = arr(result.trials).map((trial) => [count(trial.number), ...Object.keys(labels).map((key) => h(value(key, trial.params?.[key]))),
      pct(trial.objective), ...(weight ? ["worst_drawdown", "mean_daily_turnover"].map((key) => pct(metric(trial, "development", "double", key))) : []),
      h(trial.error || (trial.state === "failed" ? "失败" : "完成"))]);
    const coverage = Object.entries(result.coverage || {}).map(([period, row]) => {
      const fallback = row.eligible_stock_days > 0 && Number.isFinite(row.knn_fallback)
        ? `${count(row.knn_fallback)}（${pct(row.knn_fallback / row.eligible_stock_days)}）` : count(row.knn_fallback);
      return [h(periodLabels[period] || period), count(row.sessions), count(row.eligible_stock_days), count(row.both_valid), fallback, count(row.abstained)];
    });
    const sensitivity = arr(result.sensitivity).map((row) => [h(value("knn_weight_pct", row.params?.knn_weight_pct)), pct(row.objective),
      pct(metric(row, "development", "double", "worst_drawdown")), pct(metric(row, "development", "double", "mean_daily_turnover"))]);
    const riskFields = {max_drawdown: "最大回撤", mean_daily_turnover: "日均换手", reject_rate: "拒单率",
      max_single_closing_exposure: "实际最大单股权重", max_industry_closing_exposure: "实际最大行业权重"};
    const window = result.evaluation_window;
    const windows = joint ? Object.fromEntries([
      ...arr(result.development_folds).map((key, index) => [key, `开发窗 ${index + 1}`]),
      ...arr(result.confirmation_folds).map((key) => [key, "保留窗"]),
    ]) : periodLabels;
    const development = joint ? arr(result.development_folds) : ["oos_1", "oos_2"];
    const risk = Object.entries(windows).flatMap(([key, label]) => ["normal", "double"].map((cost) => {
      const period = development.includes(key) ? "development" : "historical_confirmation";
      const base = baseline?.[period]?.[cost]?.folds?.[key];
      const lead = selected?.[period]?.[cost]?.folds?.[key];
      if (!base && !lead) return null;
      return [h(label), cost === "double" ? "双倍" : "常规", ...Object.keys(riskFields).map((name) => `${pct(base?.[name])}／${pct(lead?.[name])}`)];
    })).filter(Boolean);
    const notes = arr(production.blockers).map((item) => item.message).filter(Boolean);
    if (!result.package_receipt && !notes.length && !production.production_eligible) notes.push(...arr(result.production_block_reasons));
    const prospective = production.prospective;
    const prospect = weight && Number.isFinite(prospective?.required_captures)
      ? `<p class="field-help">独立前瞻 ${count(prospective.valid_captures)}／${count(prospective.required_captures)} 个交易日</p>` : "";
    const autoStatus = { activated: "本次已自动升级生产回退", already_active: "本次候选已是当前生产回退",
      not_replaced: "本次未触发自动升级", not_compared: "本次无法完成自动比较",
      promotion_disabled: "本次结果已保存，生产自动升级已关闭", research_scope: "本次自定义研究已封存" }[automatic.state];
    const autoReturns = Number.isFinite(automatic.candidate_return) && Number.isFinite(automatic.previous_return)
      ? `比较时的线上回退 ${pct(automatic.previous_return)}，本次候选 ${pct(automatic.candidate_return)}。指标为双倍成本复合净收益。` : "";
    const autoDetail = autoStatus ? `<p class="expert-bayesian-result-note">${h(autoStatus)}</p>` +
      (autoReturns || automatic.reason ? `<p class="field-help">${h([autoReturns, automatic.reason].filter(Boolean).join(" "))}</p>` : "") : "";
    const identity = result.search_identity;
    const scopeDetails = joint ? scopeEvidence(result.scope || identity?.scope, identity?.windows,
      result.development_folds, result.confirmation_folds) : "";
    const capDetails = joint ? capEvidence(result.search_space || identity?.search_space) : "";
    const windowDetail = joint && !scopeDetails && window ? `<p class="field-help">保留区间 ${h(window.start)} 至 ${h(window.end)} · ${count(window.sessions)} 个交易日</p>` : "";
    const formalDetail = joint || result.package_receipt ? "" : `<p class="expert-bayesian-result-note">${h(production.production_eligible ? "已通过正式发布资格检查" : "待完成正式发布验收")}</p>`;
    output.innerHTML = `<section class="panel"><div class="panel-head"><h3>${joint ? "联合优化结果" : weight ? "混合权重研究结果" : "最优研究组合"}</h3>` +
      `<a class="button button-quiet" href="${endpoint}/${encodeURIComponent(id)}/report.json">下载完整结果</a></div>` +
      `<div class="panel-inset">${autoDetail}${windowDetail}${formalDetail}${scopeDetails}${capDetails}` +
      scrollTable([["参数"], [baselineLabel], [candidateLabel]], params) +
      scrollTable([["比较指标"], [baselineLabel, "numeric"], [candidateLabel, "numeric"]], compare) + prospect +
      (!joint && notes.length ? `<ul class="latent-blockers">${notes.map((note) => `<li>${h(note)}</li>`).join("")}</ul>` : "") +
      ((joint || weight) && risk.length ? `<details class="expert-bayesian-range"><summary>各窗口执行风险（基线／候选）</summary>${scrollTable(
        [["窗口"], ["成本"], ...Object.values(riskFields).map((label) => [label, "numeric"])], risk)}</details>` : "") +
      (weight && coverage.length ? `<details class="expert-bayesian-range"><summary>两路评分覆盖与回退</summary>${scrollTable(
        [["窗口"], ["交易日", "numeric"], ["合格股日", "numeric"], ["两路有效", "numeric"], ["KNN 兜底", "numeric"], ["弃权", "numeric"]], coverage)}</details>` : "") +
      (weight && sensitivity.length ? `<details class="expert-bayesian-range"><summary>相邻权重复测 · 开发窗双倍成本</summary>${scrollTable(
        [["KNN／多模态"], ["超额中位数", "numeric"], ["最差回撤", "numeric"], ["日均换手", "numeric"]], sensitivity)}</details>` : "") +
      `</div></section>` + (rows.length ? `<details><summary>试验记录 ${count(rows.length)} 组</summary>` +
        scrollTable([["组次"], ...Object.values(labels).map((name) => [name, "numeric"]), [joint ? "双倍成本开发净收益" : "双倍成本超额", "numeric"],
          ...(weight ? [["最差回撤", "numeric"], ["日均换手", "numeric"]] : []), ["状态"]], rows) +
        "</details>" : "");
    prependPackageSummary(result);
  }

  async function refreshResult(version, search) {
    const task = job;
    if (task?.status !== "completed" || shown === task.run_id) return;
    const result = await api(task.result_url);
    if (!inView(version, search) || task !== job) return;
    renderResult(result, task.run_id, search);
    shown = task.run_id;
    if (!result.package_receipt && ["activated", "already_active"].includes(result.automatic_fallback?.state)) {
      const [model, view] = await Promise.all([
        readCurrentModel({ refresh: true }).catch(() => null),
        api(viewUrl(search)).catch(() => null),
      ]);
      if (!inView(version, search) || task !== job) return;
      if (model) renderCurrentModel($("#expert-current-model"), model);
      if (view) {
        defaults = view;
        renderBaseline(view, search);
        if (search === "joint" || usesTrend()) renderScopeFields();
        renderJob();
      }
    }
  }

  function schedule(version, search) {
    if (!inView(version, search)) return;
    clearTimeout(timer);
    if (pending.has(search)) return;
    if (!active(job)) {
      if (search === "joint" && !evolution.hidden && evolutionView?.enabled) {
        timer = setTimeout(async () => {
          await refreshEvolution(version);
          schedule(version, search);
        }, 9000);
      }
      return;
    }
    timer = setTimeout(async () => {
      const task = job;
      try {
        const latest = await api(task.status_url);
        if (!inView(version, search) || pending.has(search) || job !== task) return;
        job = latest;
        status.textContent = "";
        renderJob();
        await refreshResult(version, search);
        if (search === "joint" && !active(job)) await refreshEvolution(version);
      } catch (error) {
        if (inView(version, search)) status.textContent = error.message;
      } finally {
        schedule(version, search);
      }
    }, 1800);
  }

  async function show() {
    const version = ++epoch;
    clearTimeout(timer);
    const search = expertBayesianSearch();
    if (!inView(version, search)) return;
    const id = expertParams().get("study");
    evolution.hidden = search !== "joint";
    if (search !== "joint") clearScopePreview();
    if (search === "joint") renderEvolution();
    defaults = null;
    job = null;
    if (configuredSearch !== search || (id && id !== shown)) {
      output.replaceChildren();
      shown = null;
    }
    if (configuredSearch !== search) {
      $("#expert-bayesian-baseline").replaceChildren();
    }
    status.textContent = "读取优化基线…";
    renderJob();
    try {
      if (id && !/^[a-z0-9][a-z0-9_.-]{0,127}$/i.test(id)) throw new Error("优化任务编号无效。");
      const [view, catalog] = await Promise.all([api(viewUrl(search)),
        api(expertRagPanelsEndpoint).catch((error) => ({error: error.message}))]);
      if (!inView(version, search)) return;
      const task = id && view.latest_job?.run_id !== id ? await api(`/api/expert/jobs/${encodeURIComponent(id)}`) : view.latest_job;
      if (!inView(version, search)) return;
      if (task && task.kind !== "bayesian") throw new Error("此链接没有对应的贝叶斯优化任务。");
      if (task && taskSearch(task) !== search) {
        if (!id) throw new Error("所选优化类型与任务不一致。");
        location.replace(studyRoute(taskSearch(task), id));
        return;
      }
      defaults = view;
      ragCatalog = catalog;
      configuredSearch = search;
      loadRagChoices(task, id);
      job = ragSelect.value && !id ? ragCatalog.latest_optimizations?.[ragSelect.value]?.[search] : task;
      loadScope(view, job, search, id || (!ragSelect.value && search !== "joint" ? job?.run_id : null));
      renderBaseline(view, search);
      if (job && (id || (search !== "joint" && !ragSelect.value))) setLink(search, job.run_id);
      if (shown !== job?.run_id) { output.replaceChildren(); shown = null; }
      status.textContent = "";
      renderJob();
      await refreshResult(version, search);
    } catch (error) {
      if (inView(version, search)) status.textContent = error.message;
    } finally {
      if (search === "joint" && inView(version, search)) await refreshEvolution(version);
      schedule(version, search);
    }
  }

  async function act(path, body) {
    const version = epoch;
    const search = expertBayesianSearch();
    if (pending.has(search)) return;
    pending.add(search);
    clearTimeout(timer);
    status.textContent = "正在提交…";
    renderJob();
    let result;
    try {
      result = await submit(path, body);
      if (!inView(version, search)) return;
      if (taskSearch(result) !== search) throw new Error("返回的优化任务类型与当前页面不一致。");
      if (shown !== result.run_id) { output.replaceChildren(); shown = null; }
      job = result;
      if (path === endpoint) scopeRoute = scopeKey(search, job.run_id);
      setLink(search, job.run_id);
      status.textContent = "";
      await refreshResult(version, search);
    } catch (error) {
      if (inView(version, search)) status.textContent = error.message;
    } finally {
      pending.delete(search);
      if (inView(version, search)) {
        renderJob();
        schedule(version, search);
      } else if (inView(epoch, search)) {
        if (result) void show();
        else renderJob();
      }
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const search = expertBayesianSearch();
    if (!start.disabled && form.reportValidity()) void act(endpoint, trialInputs(search));
  });
  form.addEventListener("input", (event) => {
    const search = expertBayesianSearch();
    if (!defaults) return;
    const fields = form.elements;
    const trend = defaults.trend_optimization;
    if (event.target === ragSelect) {
      rememberedRagId = ragSelect.value;
      const query = expertParams();
      query.delete("blend_study");
      query.delete("study");
      if (rememberedRagId) query.set("rag_panel", rememberedRagId);
      else query.delete("rag_panel");
      history.replaceState(null, "", `#expert?${query}`);
      job = rememberedRagId ? ragCatalog.latest_optimizations?.[rememberedRagId]?.[search] : defaults.latest_job;
      output.replaceChildren();
      shown = null;
      scopeRoute = scopeKey(search, rememberedRagId);
      configureTrialLimits(search);
      renderBaseline(defaults, search);
      void refreshResult(epoch, search).catch((error) => {status.textContent = error.message;});
      schedule(epoch, search);
    }
    if (event.target === fields.trend_mode) {
      const before = usesTrend() ? defaults.date_limits : trend?.trend_limits;
      const after = usesTrend() ? trend?.trend_limits : defaults.date_limits;
      if (!fields.start.value || fields.start.value === before?.min) fields.start.value = after?.min || "";
      if (!fields.end.value || fields.end.value === before?.max) fields.end.value = after?.max || "";
      renderBaseline(defaults, search);
    }
    if (event.target === fields.conditioned_run_id) {
      const candidate = arr(trend?.conditioned_candidates).find((item) => item.run_id === fields.conditioned_run_id.value.trim());
      fields.conditioned_model_version.value = candidate?.model_version || "";
      if (candidate) {
        for (const key of expertTrendKeys) fields.namedItem(`trend_${key}`).value = candidate[key] ?? expertLegacyIndicators[key];
        const limits = trend.trend_limits;
        if (!fields.start.value || fields.start.value === limits.min) fields.start.value = [limits.min, candidate.start].filter(Boolean).sort().at(-1);
        if (!fields.end.value || fields.end.value === limits.max) fields.end.value = [limits.max, candidate.end].filter(Boolean).sort()[0];
      }
    }
    renderScopeFields();
    clearScopePreview();
    renderJob();
  });
  preview.addEventListener("click", () => void previewScope());
  async function changeEvolution(path, body) {
    const version = epoch;
    if (evolutionPending || !inView(version, "joint")) return;
    evolutionPending = true;
    renderEvolution("正在保存…");
    let note;
    try {
      const result = await submit(path, body);
      window.dispatchEvent(new Event("expert-settings-changed"));
      if (path === evolutionEndpoint) evolutionView = result;
      else {
        const [model, view, automation] = await Promise.all([
          readCurrentModel({refresh: true}),
          api(viewUrl("joint")),
          api(evolutionEndpoint),
        ]);
        if (!inView(version, "joint")) return;
        evolutionView = automation;
        defaults = view;
        renderCurrentModel($("#expert-current-model"), model);
        renderBaseline(view, "joint");
        renderScopeFields();
        renderJob();
        note = `已恢复 ${result.label || "上一版生产"}。`;
      }
    } catch (error) {
      if (error.status === 409 && path !== evolutionEndpoint) {
        window.dispatchEvent(new Event("expert-settings-changed"));
        evolutionView = null;
      }
      note = error.payload?.message || error.message;
    } finally {
      evolutionPending = false;
      if (inView(version, "joint")) {
        renderEvolution(note);
        schedule(version, "joint");
      }
    }
  }
  evolutionEnabled.addEventListener("change", () => void changeEvolution(evolutionEndpoint, {enabled: evolutionEnabled.checked}));
  evolutionRag.addEventListener("change", () => void changeEvolution(evolutionEndpoint, {rag_round_enabled: evolutionRag.checked}));
  evolutionPromotion.addEventListener("change", () => void changeEvolution(evolutionEndpoint, {promotion_enabled: evolutionPromotion.checked}));
  evolutionRestore.addEventListener("click", () => {
    const fullModel = evolutionView?.restorable_rag_model_id;
    const expected = evolutionView?.restorable_release_id;
    if (fullModel) void changeEvolution(`${evolutionEndpoint}/restore`, {expected_model_id: fullModel});
    else if (expected) void changeEvolution(`${evolutionEndpoint}/restore`, {expected_release_id: expected});
  });
  pause.addEventListener("click", () => { if (job) void act(`${endpoint}/${encodeURIComponent(job.run_id)}/pause`, {}); });
  resume.addEventListener("click", () => {
    if (!job) return;
    const id = encodeURIComponent(job.run_id);
    void act(job.registration_retryable ? `/api/expert/jobs/${id}/retry-registration` : `${endpoint}/${id}/resume`, {});
  });
  window.addEventListener("hashchange", show);
  $("#refresh").addEventListener("click", show);
  show();
})();
