/* Research health is independent of the close report and of strategy eligibility. */
(() => {
  "use strict";
  const labels = {idle:"尚无任务",pending:"待核验",starting:"等待认领",running:"运行中",stalled:"心跳超时",
    retrying:"等待重试",failed:"执行失败",completed:"已完成",interrupted:"进程中断"};
  const time = seconds => Number.isFinite(seconds) && seconds > 0 ?
    new Date(seconds * 1000).toLocaleString("zh-CN", {timeZone:"Asia/Shanghai",hour12:false}) : "";
  function row(item, title, link) {
    if (!item) return "";
    const otherFailures = item.state !== "failed" && item.exhausted?.length;
    const alert = ["failed","interrupted","stalled"].includes(item.state) || otherFailures;
    const exhausted = item.state === "failed" && item.attempt >= item.max_attempts;
    const details = [
      item.action === "advance" && "观察推进", item.action === "study" && "历史实验", item.target,
      item.model_id && "模型 "+item.model_id,
      item.state === "running" && item.stage,
      item.attempt > 0 && `尝试 ${item.attempt} / ${item.max_attempts}`,
      item.state === "running" && time(item.heartbeat_at) && "心跳 "+time(item.heartbeat_at),
      item.state === "retrying" && time(item.retry_at) && "预计重试 "+time(item.retry_at),
      (alert || ["retrying","pending"].includes(item.state)) && item.message,
      otherFailures && `另有 ${otherFailures} 项重试耗尽，${item.exhausted[0].message}`
    ].filter(Boolean);
    return `<div class="research-health-row"><a href="${link}">${title} →</a>
      <span class="pill${alert?" warn":""}">${exhausted?"重试耗尽":labels[item.state] || "待核验"}</span>
      ${details.length?`<small>${h(details.join(" · "))}</small>`:""}</div>`;
  }
  window.ResearchJobs = {render(jobs) {
    if (!jobs?.allocation && !jobs?.flexible && !jobs?.ml && !jobs?.adaptive) return "";
    return '<strong>后台研究</strong><small>独立运行，不计入收盘进度</small>' +
      row(jobs.adaptive, "V3 自适应进化", "#adaptive") +
      row(jobs.ml, "机器学习研究", "#expert?tab=evaluation") +
      row(jobs.flexible, "灵活调仓", "#expert?tab=evolution") +
      row(jobs.allocation, "组合研究", "#allocation?tab=evolution");
  }};
})();
